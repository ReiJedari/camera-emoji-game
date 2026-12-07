# Emoji Face-Off (Raspberry Pi 5 + Camera Module 3)

    ./setup.sh                       # once
    ./venv/bin/python web_app.py     # then open http://<pi-address>:5000
    ./venv/bin/python web_app.py --size 640x360   # lighter, for slower Pis

`/` is the game, `/monitor` is the original expression monitor (static/index.html).

## Files changed / added
- expression_engine.py  replaced (two-thread engine, 60 FPS video)
- game.py               new (emoji recipes, scoring, practice + tournament)
- web_app.py            replaced (game routes, --fps / --size / --detect-width)
- static/game.html      new (game UI)
- setup.sh              replaced (adds the colour emoji font)
- gui_app.py, requirements.txt, static/index.html: unchanged

## Getting 60 FPS
1. Video and AI run in separate threads. The picture never waits for MediaPipe.
2. The camera is pinned to 60 FPS (FrameDurationLimits) in the 1536x864 sensor mode.
3. The AI sees a 512 px wide copy. Try --detect-width 384 for faster detection.
4. Light matters: at 60 FPS the exposure is capped at 16 ms, so dim rooms look darker.
5. View the page on a different device than the Pi if you can, and keep the Pi cooled.
The status line on the page shows "Video N fps, detection N per second".

## Playing
Player 1 = left of the picture, Player 2 = right. Tune difficulty in game.py:
TOL (bigger = easier), the EMOJIS recipes, READY_S / GO_S / RESULT_S.
