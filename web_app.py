"""
web_app.py
Serves the live camera view, the Emoji Face-Off game and the expression monitor.

Run:    python web_app.py
Open:   http://<pi-address>:5000            the game
        http://<pi-address>:5000/monitor    the original expression monitor
"""

import argparse
import os
import socket

from flask import Flask, Response, jsonify, request, send_file, send_from_directory

from expression_engine import ExpressionEngine
from game import Game

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def create_app(engine):
    app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"))
    game = Game(engine)

    @app.route("/")
    def index():
        return send_from_directory(app.static_folder, "game.html")

    @app.route("/monitor")
    def monitor():
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/video")
    def video():
        def stream():
            seq = 0
            while engine.running:
                new_seq, jpeg = engine.wait_jpeg(seq, timeout=2.0)
                if new_seq == seq or jpeg is None:
                    continue
                seq = new_seq
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")

        resp = Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/api/state")
    def state():
        resp = jsonify(engine.get_state())
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/api/snapshot")
    def snapshot():
        path = engine.save_snapshot()
        if not path:
            return jsonify(error="No frame yet"), 503
        return send_file(path, as_attachment=True)

    @app.route("/api/reset", methods=["POST"])
    def reset():
        engine.reset_session()
        return jsonify(ok=True)

    @app.route("/api/mirror", methods=["POST"])
    def mirror():
        engine.mirror = not engine.mirror
        return jsonify(mirror=engine.mirror)

    @app.route("/api/mirror", methods=["GET"])
    def mirror_state():
        return jsonify(mirror=engine.mirror)

    # ---- game ------------------------------------------------------------
    @app.route("/api/game")
    def game_state():
        resp = jsonify(game.snapshot())
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/api/game/start", methods=["POST"])
    def game_start():
        body = request.get_json(silent=True) or {}
        game.start(body.get("mode", "tournament"), body.get("rounds", 5))
        return jsonify(ok=True)

    @app.route("/api/game/next", methods=["POST"])
    def game_next():
        game.next_emoji()
        return jsonify(ok=True)

    @app.route("/api/game/again", methods=["POST"])
    def game_again():
        game.again()
        return jsonify(ok=True)

    @app.route("/api/game/menu", methods=["POST"])
    def game_menu():
        game.menu()
        return jsonify(ok=True)

    @app.route("/api/game/shot/<int:round_index>/<int:player>")
    def game_shot(round_index, player):
        jpeg = game.shot_jpeg(round_index, player)
        if not jpeg:
            return Response(status=404)
        resp = Response(jpeg, mimetype="image/jpeg")
        resp.headers["Cache-Control"] = "no-store"
        return resp

    return app


def serve(engine, host="0.0.0.0", port=5000):
    app = create_app(engine)
    ip = "localhost"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
    except OSError:
        pass
    print("\nPlay the game:       http://%s:%d" % (ip, port))
    print("Expression monitor:  http://%s:%d/monitor\n" % (ip, port))
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Emoji Face-Off web interface")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--fps", type=int, default=60, help="camera/video frame rate (default 60)")
    parser.add_argument("--size", default="960x540", help="video size, e.g. 960x540 or 640x360")
    parser.add_argument("--detect-width", type=int, default=512,
                        help="width the AI sees; smaller = faster detection (default 512)")
    parser.add_argument("--jpeg-quality", type=int, default=75)
    args = parser.parse_args()

    w, h = (int(v) for v in args.size.lower().split("x"))
    engine = ExpressionEngine(size=(w, h), fps=args.fps,
                              detect_width=args.detect_width,
                              jpeg_quality=args.jpeg_quality)
    engine.start()
    try:
        serve(engine, args.host, args.port)
    finally:
        engine.stop()
