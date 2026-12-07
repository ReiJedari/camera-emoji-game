"""
expression_engine.py
Camera capture, face detection and facial-expression analysis for
Raspberry Pi 5 + Camera Module 3.

Why this version is fast (60 FPS video)
  The old engine did everything in ONE loop: grab frame -> run MediaPipe
  (30-50 ms on a Pi) -> draw -> JPEG encode. The video could never be faster
  than the slowest step, so it sat at roughly 15-25 FPS.

  Now there are two independent threads:

    VIDEO thread   grab frame -> mirror -> draw the latest boxes -> JPEG -> stream
                   Runs at the camera rate (60 FPS). Never waits for the AI.

    DETECT thread  always takes the NEWEST frame, runs MediaPipe, publishes
                   faces/expressions. Runs as fast as the Pi allows (~20-30/s).
                   Skipped frames are simply dropped, never queued.

  The picture is smooth because it never waits for detection; the face boxes
  and scores update at the detection rate. The camera is also asked for a fixed
  60 FPS using the Camera Module 3's 1536x864 sensor mode (120 FPS capable).

Both web_app.py and gui_app.py use this one engine.
"""

import os
import threading
import time
import traceback
import urllib.request
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

EXPRESSIONS = ["happy", "surprised", "sad", "angry", "disgust", "neutral"]

COLORS_HEX = {
    "happy": "#E3A008",
    "surprised": "#7A5AF8",
    "sad": "#2F7FC1",
    "angry": "#D64545",
    "disgust": "#3E9B64",
    "neutral": "#8693A1",
}


def hex_to_bgr(h):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


COLORS_BGR = {k: hex_to_bgr(v) for k, v in COLORS_HEX.items()}


def ensure_model():
    """Download the MediaPipe face model once (about 4 MB)."""
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("Downloading face model (one time only)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


# --------------------------------------------------------------------------
# Expression scoring
# --------------------------------------------------------------------------
def _avg(bs, *names):
    return sum(bs.get(n, 0.0) for n in names) / len(names)


def _clip(v):
    return max(0.0, min(1.0, v))


def score_expressions(bs):
    """Map MediaPipe blendshape scores (0..1) to six expression scores (0..1)."""
    smile = _avg(bs, "mouthSmileLeft", "mouthSmileRight")
    cheek = _avg(bs, "cheekSquintLeft", "cheekSquintRight")
    frown = _avg(bs, "mouthFrownLeft", "mouthFrownRight")
    brow_down = _avg(bs, "browDownLeft", "browDownRight")
    brow_inner = bs.get("browInnerUp", 0.0)
    brow_outer = _avg(bs, "browOuterUpLeft", "browOuterUpRight")
    jaw = bs.get("jawOpen", 0.0)
    eye_wide = _avg(bs, "eyeWideLeft", "eyeWideRight")
    squint = _avg(bs, "eyeSquintLeft", "eyeSquintRight")
    sneer = _avg(bs, "noseSneerLeft", "noseSneerRight")
    up_lip = _avg(bs, "mouthUpperUpLeft", "mouthUpperUpRight")
    press = _avg(bs, "mouthPressLeft", "mouthPressRight")
    shrug = bs.get("mouthShrugLower", 0.0)

    happy = _clip(smile * 1.7 + cheek * 0.3)
    surprised = _clip(0.45 * jaw + 0.45 * eye_wide + 0.5 * max(brow_outer, brow_inner) - 0.5 * smile)
    sad = _clip(frown * 1.3 + brow_inner * 0.45 + shrug * 0.3 - smile)
    angry = _clip(brow_down * 1.2 + squint * 0.35 + press * 0.4 - smile * 0.5)
    disgust = _clip(sneer * 1.4 + up_lip * 0.6 - smile * 0.3)

    scores = {
        "happy": happy,
        "surprised": surprised,
        "sad": sad,
        "angry": angry,
        "disgust": disgust,
    }
    # Neutral wins when no expression is clearly active.
    scores["neutral"] = _clip(1.0 - max(scores.values()) * 2.2)
    return scores


def derive_features(bs):
    """Compact face-movement features (0..1) used by the emoji game."""
    g = lambda n: bs.get(n, 0.0)
    sl, sr = g("mouthSmileLeft"), g("mouthSmileRight")
    bl, br = g("eyeBlinkLeft"), g("eyeBlinkRight")
    return {
        "smile": (sl + sr) / 2,
        "smile_asym": abs(sl - sr),
        "cheek": _avg(bs, "cheekSquintLeft", "cheekSquintRight"),
        "frown": _avg(bs, "mouthFrownLeft", "mouthFrownRight"),
        "brow_down": _avg(bs, "browDownLeft", "browDownRight"),
        "brow_inner": g("browInnerUp"),
        "brow_up": max(g("browInnerUp"), _avg(bs, "browOuterUpLeft", "browOuterUpRight")),
        "jaw": g("jawOpen"),
        "eye_wide": _avg(bs, "eyeWideLeft", "eyeWideRight"),
        "squint": _avg(bs, "eyeSquintLeft", "eyeSquintRight"),
        "sneer": _avg(bs, "noseSneerLeft", "noseSneerRight"),
        "up_lip": _avg(bs, "mouthUpperUpLeft", "mouthUpperUpRight"),
        "press": _avg(bs, "mouthPressLeft", "mouthPressRight"),
        "pucker": g("mouthPucker"),
        "tongue": g("tongueOut"),
        "blink": (bl + br) / 2,
        "wink": abs(bl - br),
    }


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class ExpressionEngine:
    def __init__(self, size=(960, 540), mirror=True, max_faces=2,
                 snapshot_dir=None, smoothing=0.35, fps=60,
                 detect_width=512, jpeg_quality=75):
        self.size = size
        self.mirror = mirror
        self.max_faces = max_faces
        self.smoothing = smoothing
        self.fps = fps
        self.detect_width = detect_width
        self.jpeg_quality = jpeg_quality
        self.tag_players = False          # game sets this: draws P1 / P2 on faces
        self.snapshot_dir = snapshot_dir or os.path.join(BASE_DIR, "snapshots")

        self._cond = threading.Condition()       # guards _jpeg / _frame / _seq
        self._seq = 0
        self._jpeg = None
        self._frame = None

        self._raw_cond = threading.Condition()   # newest clean frame for detection
        self._raw = None
        self._raw_seq = 0

        self._lock = threading.Lock()            # guards _state
        self._state = self._empty_state()
        self._faces = []
        self._primary = None
        self._smooth = {}
        self._session = {e: 0.0 for e in EXPRESSIONS}
        self._listeners = []
        self._vfps = 0.0
        self._dfps = 0.0
        self._error = None

        self.running = False
        self._threads = []
        self._landmarker = None
        self._read = None
        self._close_cam = None

    # ---- lifecycle -------------------------------------------------------
    def add_listener(self, fn):
        """fn(faces, clean_frame) is called from the detection thread."""
        self._listeners.append(fn)

    def start(self):
        if self.running:
            return
        self._open_camera()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.max_faces,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self.running = True
        self._threads = [
            threading.Thread(target=self._video_loop, daemon=True),
            threading.Thread(target=self._detect_loop, daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self):
        self.running = False
        with self._raw_cond:
            self._raw_cond.notify_all()
        for t in self._threads:
            t.join(timeout=3)
        if self._close_cam:
            try:
                self._close_cam()
            except Exception:
                pass
        if self._landmarker:
            self._landmarker.close()

    # ---- camera ----------------------------------------------------------
    def _open_camera(self):
        try:
            from picamera2 import Picamera2
            from libcamera import controls
            have_pi = True
        except ImportError:
            have_pi = False

        if have_pi:
            cam = Picamera2()
            frame_us = int(1_000_000 / self.fps)
            kwargs = dict(
                main={"size": self.size, "format": "RGB888"},
                # Pin the frame time so the camera really delivers `fps` frames/s.
                controls={"FrameDurationLimits": (frame_us, frame_us)},
                buffer_count=6,
            )
            configured = False
            if self.fps > 30:
                try:
                    # Camera Module 3 binned mode: 1536x864 @ up to 120 FPS.
                    cam.configure(cam.create_video_configuration(
                        sensor={"output_size": (1536, 864), "bit_depth": 10}, **kwargs))
                    configured = True
                except Exception as exc:
                    print("Fast sensor mode unavailable (%s); using default mode." % exc)
            if not configured:
                cam.configure(cam.create_video_configuration(**kwargs))
            cam.start()
            try:
                # Camera Module 3 has autofocus: keep the face sharp.
                cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})
            except Exception:
                pass
            try:
                mode = cam.camera_configuration()["sensor"]["output_size"]
                print("Camera: Raspberry Pi Camera, sensor mode %s, target %d fps" % (mode, self.fps))
            except Exception:
                print("Camera: Raspberry Pi Camera (Picamera2)")

            # Picamera2's "RGB888" is stored as B,G,R, which is what OpenCV wants.
            self._read = cam.capture_array

            def close():
                cam.stop()
                cam.close()

            self._close_cam = close
            return

        print("Picamera2 not found, falling back to a USB webcam.")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError(
                "No camera found. Check the ribbon cable and run: rpicam-hello"
            )
        # MJPG is what lets most USB webcams go above 30 FPS.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        def read():
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            if (frame.shape[1], frame.shape[0]) != tuple(self.size):
                frame = cv2.resize(frame, self.size)
            return frame

        self._read = read
        self._close_cam = cap.release
        print("Camera: USB webcam (OpenCV)")

    # ---- VIDEO thread: runs at camera speed ------------------------------
    def _video_loop(self):
        last = time.monotonic()
        fps = 0.0
        while self.running:
            try:
                frame = self._read()
            except Exception as exc:  # camera unplugged etc.
                self._error = str(exc)
                time.sleep(0.5)
                continue
            self._error = None

            if frame.shape[2] != 3:
                frame = np.ascontiguousarray(frame[:, :, :3])
            frame = cv2.flip(frame, 1) if self.mirror else np.ascontiguousarray(frame)

            # Hand the clean frame to the detector (it only ever wants the newest).
            with self._raw_cond:
                self._raw = frame
                self._raw_seq += 1
                self._raw_cond.notify_all()

            out = frame.copy()
            self._annotate(out, self._faces, self._primary)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])

            now = time.monotonic()
            dt = now - last
            last = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
            self._vfps = fps

            with self._cond:
                self._frame = out
                if ok:
                    self._jpeg = buf.tobytes()
                self._seq += 1
                self._cond.notify_all()

    # ---- DETECT thread: runs as fast as the AI allows --------------------
    def _detect_loop(self):
        t0 = time.monotonic()
        last_ts = -1
        last_t = t0
        seen = -1
        fps = 0.0

        while self.running:
            with self._raw_cond:
                self._raw_cond.wait_for(
                    lambda: self._raw_seq != seen or not self.running, timeout=1.0)
                if self._raw_seq == seen or self._raw is None:
                    continue
                seen = self._raw_seq
                frame = self._raw

            h, w = frame.shape[:2]
            dw = self.detect_width
            small = cv2.resize(frame, (dw, int(h * dw / w)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            now = time.monotonic()
            ts = max(int((now - t0) * 1000), last_ts + 1)
            last_ts = ts
            result = self._landmarker.detect_for_video(mp_img, ts)

            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
            self._dfps = fps

            faces = self._analyse(result, w, h)
            primary = self._primary_index(faces)
            if primary is not None:
                self._session[faces[primary]["expression"]] += dt

            self._faces, self._primary = faces, primary
            state = {
                "face_count": len(faces),
                "primary": primary,
                "faces": faces,
                "session": self._session_percent(),
                "time": time.time(),
            }
            with self._lock:
                self._state = state

            for fn in list(self._listeners):
                try:
                    fn(faces, frame)
                except Exception:
                    traceback.print_exc()

    # ---- analysis --------------------------------------------------------
    def _analyse(self, result, W, H):
        raw_faces = []
        for i, lms in enumerate(result.face_landmarks or []):
            xs = [p.x for p in lms]
            ys = [p.y for p in lms]
            bs = {c.category_name: c.score for c in result.face_blendshapes[i]}
            raw_faces.append({
                "box": (min(xs), min(ys), max(xs), max(ys)),
                "nose_x": lms[1].x,
                "scores": score_expressions(bs),
                "features": derive_features(bs),
                "blink": _avg(bs, "eyeBlinkLeft", "eyeBlinkRight"),
                "jaw": bs.get("jawOpen", 0.0),
            })

        # Left-to-right order keeps each person's smoothing slot fairly stable.
        raw_faces.sort(key=lambda f: f["box"][0])
        self._smooth = {k: v for k, v in self._smooth.items() if k < len(raw_faces)}

        faces = []
        a = self.smoothing
        for i, f in enumerate(raw_faces):
            prev = self._smooth.get(i, f["scores"])
            sm = {e: prev[e] + a * (f["scores"][e] - prev[e]) for e in EXPRESSIONS}
            self._smooth[i] = sm

            total = sum(sm.values()) or 1.0
            pct = {e: round(sm[e] / total, 3) for e in EXPRESSIONS}
            dominant = max(sm, key=sm.get)

            x0, y0, x1, y1 = f["box"]
            ratio = (f["nose_x"] - x0) / max(x1 - x0, 1e-6)
            if ratio < 0.40:
                gaze = "Looking left"
            elif ratio > 0.60:
                gaze = "Looking right"
            else:
                gaze = "Facing camera"

            pad_x, pad_y = (x1 - x0) * 0.06, (y1 - y0) * 0.10
            bx0, by0 = max(0.0, x0 - pad_x), max(0.0, y0 - pad_y)
            bx1, by1 = min(1.0, x1 + pad_x), min(1.0, y1 + pad_y)

            faces.append({
                "id": i,
                "expression": dominant,
                "confidence": pct[dominant],
                "scores": pct,
                "features": {k: round(v, 3) for k, v in f["features"].items()},
                "eyes": "Closed" if f["blink"] > 0.5 else "Open",
                "mouth": "Open" if f["jaw"] > 0.25 else "Closed",
                "gaze": gaze,
                "box": [int(bx0 * W), int(by0 * H),
                        int((bx1 - bx0) * W), int((by1 - by0) * H)],
            })
        return faces

    @staticmethod
    def _primary_index(faces):
        if not faces:
            return None
        return max(range(len(faces)), key=lambda i: faces[i]["box"][2] * faces[i]["box"][3])

    def _session_percent(self):
        total = sum(self._session.values())
        if total <= 0:
            return {e: 0.0 for e in EXPRESSIONS}
        return {e: round(v / total, 3) for e, v in self._session.items()}

    # ---- drawing ---------------------------------------------------------
    def _annotate(self, frame, faces, primary):
        for i, f in enumerate(faces):
            x, y, w, h = f["box"]
            color = COLORS_BGR[f["expression"]]
            thick = 3 if i == primary else 2
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thick)

            label = "%s %d%%" % (f["expression"].capitalize(), round(f["confidence"] * 100))
            if self.tag_players:
                label = "P%d" % (i + 1)
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), base = cv2.getTextSize(label, font, 0.7, 2)
            ly = y - 8 if y - th - base - 8 > 0 else y + h + th + 8
            cv2.rectangle(frame, (x, ly - th - 6), (x + tw + 12, ly + base), color, -1)
            cv2.putText(frame, label, (x + 6, ly - 2), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # ---- shared output ---------------------------------------------------
    @staticmethod
    def _empty_state():
        return {
            "face_count": 0, "primary": None, "faces": [],
            "session": {e: 0.0 for e in EXPRESSIONS}, "time": time.time(),
        }

    def get_state(self):
        with self._lock:
            s = dict(self._state)
        s["error"] = self._error
        s["fps"] = round(self._vfps, 1)            # video frames per second
        s["detect_fps"] = round(self._dfps, 1)     # AI updates per second
        return s

    def get_frame(self):
        """Latest annotated BGR frame (numpy array) or None."""
        with self._cond:
            return None if self._frame is None else self._frame.copy()

    def wait_jpeg(self, last_seq, timeout=2.0):
        """Block until a newer frame exists. Returns (seq, jpeg_bytes)."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq, timeout)
            return self._seq, self._jpeg

    def reset_session(self):
        self._session = {e: 0.0 for e in EXPRESSIONS}

    def save_snapshot(self):
        frame = self.get_frame()
        if frame is None:
            return None
        os.makedirs(self.snapshot_dir, exist_ok=True)
        path = os.path.join(
            self.snapshot_dir, datetime.now().strftime("face_%Y%m%d_%H%M%S.jpg")
        )
        cv2.imwrite(path, frame)
        return path
