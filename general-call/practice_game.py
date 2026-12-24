"""A pretend army, to rehearse the voice call and the army window without the game.

    practice_game.py [port] [--window]    --window: stop when the program that started this goes

It answers like the real one (/order, /control, /touch, /cover, /status) and plays a short
story that starts over every four minutes: an attack, a new age, a pause and a change of lead.
Refuses to start if the real agent already has the port.
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = next((int(a) for a in sys.argv[1:] if a.isdigit()), 8765)
START = time.time()
PLAN_DELAY = 12
goals = [{"name": "Train more villagers", "progress": 0.4}, {"name": "Build houses", "progress": 0.1}]
orders: list[str] = []
planned_at = 0.0
touched_at = 0.0
who = "ai"
lock = threading.Lock()


def replan(text: str) -> None:
    global planned_at
    with lock:
        if text.lower().startswith("cancel"):
            orders.clear()
        else:
            goals.insert(0, {"name": text, "progress": 0.0})
            del goals[4:]
        planned_at = time.time()
    print(f"  new plan: {[g['name'] for g in goals]}", flush=True)


def story(t: int) -> dict:
    """What the pretend match looks like t seconds in."""
    s = t % 240
    attack = 40 <= s < 65
    return {
        "hud": {"food": 200 + t % 600, "wood": 150 + t % 400, "gold": 100 + t // 3, "stone": 200,
                "population": f"{min(20 + t // 20, 70)}/75", "idle_count": 1},
        "age": "Feudal Age" if t < 100 else "Castle Age",
        "clock_seconds": 600 + 2 * t,
        "scores": [
            {"name": "Dad", "color": "blue", "score": 1000 + 8 * t, "side": "own",
             "civilization": "Britons", "age": "Feudal Age" if t < 100 else "Castle Age"},
            {"name": "Brother", "color": "green", "score": 1400 + 2 * t, "side": "ally",
             "civilization": "Vikings", "age": "Feudal Age"},
            {"name": "Alex", "color": "red", "score": 1500 + 3 * t, "side": "enemy",
             "civilization": "Mongols", "age": "Castle Age"},
        ],
        "alarm": attack, "threats": 7 if attack else 0,
        "match": "paused" if 150 <= s < 165 else "playing",
    }


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        global touched_at, who
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/touch":
            touched_at = time.time()
            self.reply({"ok": True})
            return
        if self.path == "/cover":
            self.reply({"ok": True})
            return
        if self.path == "/control":
            time.sleep(1 if body["who"] == "player" else 6)  # About what the real one needs.
            who = body["who"]
            print("NOW PLAYING: " + ("you (mouse and keyboard are yours)" if who == "player" else "the army"), flush=True)
            self.reply({"ok": True, "who": who, "problem": None})
            return
        text = body["text"]
        print(f"ORDER: {text}", flush=True)
        with lock:
            orders.append(text)
        threading.Timer(PLAN_DELAY, replan, (text,)).start()
        self.reply({"ok": True, "order": text, "who_plays": who})

    def do_GET(self) -> None:
        with lock:
            self.reply(story(int(time.time() - START)) | {
                "who_plays": who, "touching": time.time() - touched_at < 1.5, "goals": list(goals),
                "orders": orders[-5:], "orders_planned_at": planned_at, "updated": time.time()})

    def log_message(self, *_: object) -> None:
        return


class Server(HTTPServer):
    allow_reuse_address = False  # on Windows, reuse would let two programs share the port


def stop_with_parent() -> None:
    while sys.stdin.buffer.read(1):
        pass
    os._exit(0)


if __name__ == "__main__":
    try:
        httpd = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit("The real agent (or another practice game) is already running.")
    if "--window" in sys.argv:
        threading.Thread(target=stop_with_parent, daemon=True).start()
    print("Practice game running. Orders from the call appear here. Close this window to stop.", flush=True)
    httpd.serve_forever()
