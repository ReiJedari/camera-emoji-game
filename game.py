"""
game.py
Emoji Face-Off: two players copy an emoji, the closer face wins the round.

Modes
  practice     Any number of faces (1-2 scored). Copy the emoji, hit 85+ to
               "nail it", then the next emoji appears. No rounds, no winner.
  tournament   Two players, N rounds (3 / 5 / 7). Each round:
                 ready  3 s   emoji is shown, get your face ready
                 go     5 s   make the face - your BEST moment counts
                 result 5 s   scores, best-moment photos, round winner
               Highest score takes the point. After the last round the player
               with more points wins; a tie goes to sudden-death rounds.

Player 1 is the face on the LEFT of the picture, Player 2 on the RIGHT.

Scoring: each emoji is a "recipe" of face-movement features (EMOJIS below).
A face scores 0-100 by how close its features are to the recipe, with a small
penalty for unrelated movement. Tune TOL or the recipes to make it easier or
harder.
"""

import random
import threading
import time

READY_S = 3.0      # countdown before the face-off
GO_S = 5.0         # time to make the face
RESULT_S = 5.0     # time the round result stays on screen
LOBBY_HOLD_S = 1.5 # both faces must be visible this long to start
NAIL_SCORE = 85    # practice: score that counts as "nailed it"
TOL = 0.5          # how far a feature may be from its target before scoring 0

# Feature recipes. Keys come from expression_engine.derive_features().
EMOJIS = [
    {"id": "grin",   "emoji": "\U0001F600", "name": "Big grin",
     "target": {"smile": 0.8, "cheek": 0.5, "jaw": 0.3}},
    {"id": "shock",  "emoji": "\U0001F62E", "name": "Shocked",
     "target": {"jaw": 0.6, "eye_wide": 0.6, "brow_up": 0.7, "smile": 0.0}},
    {"id": "sad",    "emoji": "\U0001F622", "name": "Sad",
     "target": {"frown": 0.6, "brow_inner": 0.7, "smile": 0.0}},
    {"id": "angry",  "emoji": "\U0001F620", "name": "Angry",
     "target": {"brow_down": 0.8, "squint": 0.4, "press": 0.4, "smile": 0.0}},
    {"id": "gross",  "emoji": "\U0001F922", "name": "Disgusted",
     "target": {"sneer": 0.7, "up_lip": 0.6, "brow_down": 0.3}},
    {"id": "wink",   "emoji": "\U0001F609", "name": "Wink",
     "target": {"wink": 0.8, "smile": 0.5}},
    {"id": "tongue", "emoji": "\U0001F61B", "name": "Tongue out",
     "target": {"tongue": 0.6, "jaw": 0.3, "smile": 0.3}},
    {"id": "kiss",   "emoji": "\U0001F617", "name": "Kiss",
     "target": {"pucker": 0.7, "jaw": 0.1, "smile": 0.0}},
    {"id": "sleepy", "emoji": "\U0001F634", "name": "Sleepy",
     "target": {"blink": 0.9, "wink": 0.0, "jaw": 0.0}},
    {"id": "smirk",  "emoji": "\U0001F60F", "name": "Smirk",
     "target": {"smile": 0.3, "smile_asym": 0.4, "brow_down": 0.1}},
    {"id": "plead",  "emoji": "\U0001F97A", "name": "Pleading",
     "target": {"brow_inner": 0.8, "eye_wide": 0.3, "frown": 0.2, "jaw": 0.1}},
]

FEATURE_KEYS = [
    "smile", "smile_asym", "frown", "brow_down", "brow_up", "jaw", "eye_wide",
    "squint", "sneer", "up_lip", "press", "pucker", "tongue", "blink", "wink",
]


def match_score(features, target):
    """0-100: how closely a face matches an emoji recipe."""
    sims = [max(0.0, 1.0 - abs(features.get(k, 0.0) - t) / TOL) for k, t in target.items()]
    base = sum(sims) / len(sims)
    extras = [features.get(k, 0.0) for k in FEATURE_KEYS if k not in target]
    penalty = min(0.4, 0.5 * (sum(extras) / len(extras))) if extras else 0.0
    # A face that isn't doing the key movements can't score well just because
    # the rest of the recipe is "zero" (a blank face must never win).
    key = [(k, t) for k, t in target.items() if t >= 0.3]
    activity = sum(min(1.0, features.get(k, 0.0) / t) for k, t in key) / len(key) if key else 1.0
    return 100.0 * base * (1.0 - penalty) * min(1.0, activity * 1.25)


class Game:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.RLock()
        self.mode = "menu"
        self.phase = "menu"          # menu | lobby | ready | go | result | final | practice
        self.rounds = 5
        self.phase_start = time.monotonic()

        self._players = []           # up to two faces, left to right
        self._seen = 0.0             # last time faces were reported
        self._two_since = None
        self._bag = []
        self.emoji = None
        self._reset_match()
        engine.add_listener(self.on_faces)

    # ---------------------------------------------------------------- setup
    def _reset_match(self):
        self.points = [0, 0]
        self.history = []
        self.sudden = False
        self.round_winner = None
        self.final_winner = None
        self._reset_round()

    def _reset_round(self):
        self.live = [None, None]
        self.best = [0.0, 0.0]
        self.shot = [None, None]
        self.shot_score = [-10.0, -10.0]
        self._nail_since = None
        self._nailed = False
        self._nailed_at = 0.0
        self._nailed_by = None

    def _next_emoji(self):
        if not self._bag:
            self._bag = EMOJIS[:]
            random.shuffle(self._bag)
            if self.emoji and self._bag[-1]["id"] == self.emoji["id"]:
                self._bag.insert(0, self._bag.pop())   # avoid an instant repeat
        self.emoji = self._bag.pop()

    # ------------------------------------------------------------- commands
    def start(self, mode, rounds=5):
        with self.lock:
            now = time.monotonic()
            self.mode = "practice" if mode == "practice" else "tournament"
            self.rounds = max(1, min(15, int(rounds)))
            self._reset_match()
            self._bag = []
            self.emoji = None
            self.engine.tag_players = True
            self.phase_start = now
            if self.mode == "practice":
                self._next_emoji()
                self.phase = "practice"
            else:
                self.phase = "lobby"

    def again(self):
        with self.lock:
            self.start(self.mode if self.mode in ("practice", "tournament") else "tournament", self.rounds)

    def menu(self):
        with self.lock:
            self.mode = self.phase = "menu"
            self.engine.tag_players = False
            self._reset_match()

    def next_emoji(self):
        with self.lock:
            if self.phase == "practice":
                self._next_emoji()
                self._reset_round()

    # ---------------------------------------------------- engine -> game feed
    @staticmethod
    def _pick_players(faces):
        biggest = sorted(faces, key=lambda f: f["box"][2] * f["box"][3], reverse=True)[:2]
        return sorted(biggest, key=lambda f: f["box"][0])

    def on_faces(self, faces, frame):
        now = time.monotonic()
        with self.lock:
            self._players = self._pick_players(faces)
            self._seen = now
            if len(self._players) == 2:
                self._two_since = self._two_since or now
            else:
                self._two_since = None

            if self.phase in ("go", "practice") and self.emoji:
                self._update_scores(now, frame)
            self._advance(now)

    def _n_present(self, now):
        return len(self._players) if now - self._seen < 0.6 else 0

    def _update_scores(self, now, frame):
        target = self.emoji["target"]
        n = self._n_present(now)
        for i in range(2):
            if i >= n:
                self.live[i] = None
                continue
            f = self._players[i]
            s = match_score(f["features"], target)
            prev = self.live[i]
            sm = s if prev is None else 0.5 * prev + 0.5 * s
            self.live[i] = sm
            if sm > self.best[i]:
                self.best[i] = sm
            if self.phase == "go" and sm >= self.shot_score[i] + 3:
                self.shot[i] = self._crop(frame, f["box"])
                self.shot_score[i] = sm

        if self.phase == "practice":
            vals = [(s, i) for i, s in enumerate(self.live) if s is not None]
            top = max(vals, default=(0, None))
            if top[0] >= NAIL_SCORE:
                if self._nail_since is None:
                    self._nail_since = now
                elif not self._nailed and now - self._nail_since >= 0.8:
                    self._nailed, self._nailed_at, self._nailed_by = True, now, top[1]
            else:
                self._nail_since = None

    @staticmethod
    def _crop(frame, box):
        """Small JPEG of a player's face at their best moment."""
        import cv2
        x, y, w, h = box
        H, W = frame.shape[:2]
        px, py = int(w * 0.15), int(h * 0.15)
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(W, x + w + px), min(H, y + h + py)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        scale = 220.0 / max(crop.shape[0], 1)
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), 220))
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None

    # --------------------------------------------------------- state machine
    def _advance(self, now):
        ph, elapsed = self.phase, now - self.phase_start
        if ph == "lobby":
            if self._two_since and now - self._two_since >= LOBBY_HOLD_S and self._n_present(now) == 2:
                self._start_round(now)
        elif ph == "ready":
            if self._n_present(now) < 2:
                self.phase_start = now                # hold the countdown
            elif elapsed >= READY_S:
                self.phase, self.phase_start = "go", now
        elif ph == "go":
            if elapsed >= GO_S:
                self._end_round(now)
        elif ph == "result":
            if elapsed >= RESULT_S:
                self._after_result(now)
        elif ph == "practice":
            if self._nailed and now - self._nailed_at >= 2.2:
                self._next_emoji()
                self._reset_round()

    def _start_round(self, now):
        self._next_emoji()
        self._reset_round()
        self.phase, self.phase_start = "ready", now

    def _end_round(self, now):
        a, b = round(self.best[0]), round(self.best[1])
        winner = 0 if a > b else 1 if b > a else -1
        if winner >= 0:
            self.points[winner] += 1
        self.round_winner = winner
        self.history.append({
            "emoji": self.emoji["emoji"], "name": self.emoji["name"],
            "scores": [a, b], "winner": winner, "shots": list(self.shot),
        })
        self.phase, self.phase_start = "result", now

    def _after_result(self, now):
        if len(self.history) < self.rounds or self.points[0] == self.points[1]:
            self.sudden = len(self.history) >= self.rounds
            self._start_round(now)
        else:
            self.final_winner = 0 if self.points[0] > self.points[1] else 1
            self.phase, self.phase_start = "final", now

    # ------------------------------------------------------------- read side
    def _message(self, n):
        ph = self.phase
        if ph == "lobby":
            return "Stand side by side. Waiting for 2 players (%d/2)" % n
        if ph == "ready":
            return "Waiting for both players..." if n < 2 else "Get ready to copy the emoji!"
        if ph == "go":
            return "Make the face! Your best moment counts."
        if ph == "result":
            w = self.round_winner
            return "Tie. No point this round." if w == -1 else "Player %d takes the round!" % (w + 1)
        if ph == "practice":
            if self._nailed:
                return "Nailed it! Player %d" % (self._nailed_by + 1) if self._nailed_by is not None else "Nailed it!"
            return "Copy the emoji. Score %d+ to nail it." % NAIL_SCORE
        return ""

    def snapshot(self):
        now = time.monotonic()
        eng = self.engine.get_state()
        with self.lock:
            self._advance(now)
            n = self._n_present(now)
            total = {"ready": READY_S, "go": GO_S, "result": RESULT_S}.get(self.phase)
            remaining = max(0.0, total - (now - self.phase_start)) if total else 0.0
            in_round = self.phase in ("ready", "go")
            last = None
            if self.phase == "result" and self.history:
                h = self.history[-1]
                last = {"index": len(self.history) - 1, "scores": h["scores"], "winner": h["winner"]}
            show_shots = self.phase in ("result", "final")
            players = []
            for i in range(2):
                players.append({
                    "present": i < n,
                    "points": self.points[i],
                    "live": None if self.live[i] is None else round(self.live[i]),
                    "best": round(self.best[i]),
                })
            return {
                "mode": self.mode,
                "phase": self.phase,
                "message": self._message(n),
                "emoji": None if not self.emoji else {
                    "emoji": self.emoji["emoji"], "name": self.emoji["name"]},
                "round": len(self.history) + (1 if in_round else 0),
                "rounds_total": self.rounds,
                "sudden_death": self.sudden,
                "remaining": round(remaining, 2),
                "total": total or 0,
                "players": players,
                "players_present": n,
                "last": last,
                "show_shots": show_shots,
                "final_winner": self.final_winner,
                "history": [{k: h[k] for k in ("emoji", "name", "scores", "winner")}
                            for h in self.history],
                "nailed": self._nailed,
                "video_fps": eng.get("fps", 0),
                "detect_fps": eng.get("detect_fps", 0),
                "error": eng.get("error"),
            }

    def shot_jpeg(self, round_index, player):
        with self.lock:
            try:
                return self.history[round_index]["shots"][player]
            except (IndexError, KeyError):
                return None
