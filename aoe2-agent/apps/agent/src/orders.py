"""Orders from the human player: a voice front end tells the agent what to do.

Any voice agent (The General, Claude, Antigravity, a phone shortcut) hands the
player's words to the running agent in one of two ways, and both end up in the
same place:

  - append a line to the inbox file (``logs/orders.jsonl`` by default):
    ``{"text": "build knights and attack red"}`` or just the plain words;
  - ``POST http://127.0.0.1:8765/order`` with that JSON, or the plain words as
    the body.

``GET /status`` (and ``logs/status.json``) gives back what the agent is doing:
resources, age, goals, standing orders. The voice agent reads it to answer the
player ("what are you doing?") and to confirm an order was taken.

``POST /control`` with ``{"who": "player"}`` gives the player the mouse and keyboard
(the agent goes on reading the game); ``{"who": "ai"}`` has the agent take over again.
It answers once that is done, or with the ``problem``. See `control`.

A new order makes the strategist replan at once. Orders then stand, newest first,
in every strategist prompt until they are ``AOE2_ORDER_KEEP_SECONDS`` old (30 min)
or the player says to drop them ("cancel orders", "your call").
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from .control import Control

log = structlog.stdlib.get_logger()

_ROOT = Path(__file__).resolve().parents[3]
INBOX_PATH = Path(os.environ.get("AOE2_ORDERS_FILE", _ROOT / "logs" / "orders.jsonl"))
STATUS_PATH = Path(os.environ.get("AOE2_STATUS_FILE", _ROOT / "logs" / "status.json"))
_KEEP_SECONDS = float(os.environ.get("AOE2_ORDER_KEEP_SECONDS", "1800"))
_MAX_STANDING = 5
_RETRY_SECONDS = 5.0  # between tries at planning an order after a failed one
_CLEAR = re.compile(
    r"\b(cancel|forget|drop|clear|scrap)\b.*\b(orders?|that|everything|all)\b"
    r"|\byour (call|choice)\b|\bdo what you (think|want)\b|\bplay (it )?(normally|yourself)\b",
    re.IGNORECASE,
)
_WRITE_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class Order:
    text: str
    at: float  # wall-clock seconds


def submit(text: str, path: Path = INBOX_PATH) -> None:
    """Append one order to the inbox (what the HTTP endpoint and any script call)."""
    text = " ".join(text.split())
    if not text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"text": text, "ts": time.time()}, ensure_ascii=False)
    with _WRITE_LOCK, path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


class OrderInbox:
    """Reads new orders from the inbox file and keeps the ones still standing."""

    def __init__(self, path: Path = INBOX_PATH, keep_seconds: float = _KEEP_SECONDS) -> None:
        self.path = path
        self.keep_seconds = keep_seconds
        self.standing: list[Order] = []
        self.pending = False  # orders the strategist has not been launched with yet
        self.planned_at = 0.0  # when a strategist run carrying the latest orders finished
        self._carrier: object | None = None  # that run's asyncio task, while it runs
        self._retry_at = 0.0
        # Start at the end: orders written before this game are stale.
        self._offset = path.stat().st_size if path.exists() else 0

    def poll(self, now: float | None = None) -> bool:
        """Read orders appended since the last poll. True when any arrived."""
        now = time.time() if now is None else now
        self.standing = [o for o in self.standing if now - o.at < self.keep_seconds]
        if not self.path.exists():
            return False
        size = self.path.stat().st_size
        if size < self._offset:  # truncated or replaced
            self._offset = 0
        if size == self._offset:
            return False
        with self.path.open("rb") as fh:
            fh.seek(self._offset)
            chunk = fh.read()
        complete = chunk[: chunk.rfind(b"\n") + 1]  # leave a half-written line for next time
        self._offset += len(complete)
        arrived = False
        for raw in complete.decode("utf-8", errors="replace").splitlines():
            text = _order_text(raw)
            if not text:
                continue
            arrived = True
            log.info("order_received", text=text)
            if _CLEAR.search(text):
                self.standing = []
            self.standing.append(Order(text, now))
        self.standing = self.standing[-_MAX_STANDING:]
        if arrived:
            self.pending = True
            self._retry_at = 0.0
        return arrived

    def due(self, now: float | None = None) -> bool:
        """Whether waiting orders should make the strategist plan now."""
        return self.pending and (time.time() if now is None else now) >= self._retry_at

    def launched(self, task: object) -> None:
        """A strategist run started with the pending orders in its prompt."""
        self.pending = False
        self._carrier = task

    def settle(self, now: float | None = None) -> None:
        """Note when the run carrying the orders has set its goals; retry a failed one."""
        task = self._carrier
        if not isinstance(task, asyncio.Future) or not task.done():
            return
        self._carrier = None
        now = time.time() if now is None else now
        if task.cancelled() or task.exception() is not None or task.result() is False:
            self.pending = True
            self._retry_at = now + _RETRY_SECONDS
            return
        self.planned_at = now

    def prompt_section(self, now: float | None = None) -> str:
        """The strategist's view of the standing orders ("" when there are none)."""
        if not self.standing:
            return ""
        now = time.time() if now is None else now
        lines = "\n".join(
            f"- [{_ago(now - o.at)}] {o.text}" for o in reversed(self.standing)
        )
        return f"""
## Commander's orders (the human player you play for, by voice; newest first)
{lines}
Carry these out ahead of your own plan: turn each into goals, priority 9-10. A newer
order overrides an older one it contradicts; "cancel"/"your call" means the earlier
orders no longer stand. Only refuse what would clearly lose the game, and then set the
closest safe goal. Express orders with the goal metrics: "unit" (target e.g. "knight",
"archer", "spearman"), "enemy" (target the enemy's colour, e.g. "red", to attack it),
"building", "research", "age", and the resource and worker metrics.
"""


def _order_text(raw: str) -> str:
    raw = raw.strip()
    if not raw:
        return ""
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        return " ".join(str(data.get("text") or data.get("order") or "").split())
    return " ".join(raw.split())


def _ago(seconds: float) -> str:
    return f"{int(seconds)}s ago" if seconds < 90 else f"{int(seconds // 60)} min ago"


# -- status for the voice agent ------------------------------------------------

_status: dict[str, object] = {}
_status_lock = threading.Lock()


def publish_status(status: dict[str, object], path: Path = STATUS_PATH) -> None:
    """Record what the agent is doing, for GET /status and the status file."""
    status = {**status, "updated": time.time()}
    with _status_lock:
        _status.clear()
        _status.update(status)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:  # a locked file (Windows) must never stop the game
        log.debug("status_write_failed", error=str(exc))


# -- HTTP endpoint ---------------------------------------------------------------


# Longest the player waits for an answer; see `control` for what happens meanwhile.
_SETTLE_SECONDS = {"player": 10.0, "ai": 45.0}


def _cover_game(body: str) -> bool:
    """Keep clicks off the army window: {"area": [left, top, right, bottom]} on the screen,
    and "map" the same for its map window when that is open."""
    from .hud_layout import Rect, cover
    from .window import get_game_window_rect

    game = get_game_window_rect()
    left, top = (game[0], game[1]) if game else (0, 0)
    try:
        asked = json.loads(body)
        areas = [
            Rect(x0 - left, y0 - top, x1 - left, y1 - top)
            for x0, y0, x1, y1 in (
                [int(value) for value in area]
                for area in (asked.get("area"), asked.get("map")) if area is not None
            )
        ]
    except (AttributeError, TypeError, ValueError):
        areas = []
    cover(*areas)
    return bool(areas)


class _Server(ThreadingHTTPServer):
    control: Control | None = None


class _Handler(BaseHTTPRequestHandler):
    def _reply(self, code: int, body: dict[str, object]) -> None:
        data = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        path = self.path.rstrip("/")
        if path not in ("/order", "/control", "/touch", "/cover"):
            self._reply(404, {"error": "POST /order, /control, /touch or /cover"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(length, 10_000)).decode("utf-8", errors="replace")
        if path == "/control":
            self._change_control(body)
            return
        if path == "/touch":
            if (control := self._control()) is not None:
                control.touch()
            self._reply(200, {"ok": control is not None})
            return
        if path == "/cover":
            self._reply(200, {"ok": _cover_game(body)})
            return
        text = _order_text(body)
        if not text:
            self._reply(400, {"error": "empty order"})
            return
        submit(text)
        control = self._control()
        who = control.who if control is not None else "ai"
        self._reply(200, {"ok": True, "order": text, "who_plays": who})

    def _control(self) -> Control | None:
        return self.server.control if isinstance(self.server, _Server) else None

    def _change_control(self, body: str) -> None:
        control = self._control()
        try:
            who = json.loads(body).get("who")
        except (json.JSONDecodeError, AttributeError):
            who = None
        if control is None or who not in _SETTLE_SECONDS:
            self._reply(400, {"error": 'send {"who": "player"} or {"who": "ai"}'})
            return
        log.info("control_asked", who=who)
        control.ask(who)
        settled = control.settle(_SETTLE_SECONDS[who])
        ok = settled and control.who == who
        self._reply(200, {"ok": ok, "who": control.who, "problem": control.problem})

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("/status", ""):
            with _status_lock:
                status = dict(_status)
            if (control := self._control()) is not None:  # As of now, not of the last frame.
                status["who_plays"] = control.who
                status["touching"] = control.touching
            from .hud_layout import aside_wanted

            status["step_aside"] = aside_wanted()
            self._reply(200, status)
        else:
            self._reply(404, {"error": "GET /status"})

    def log_message(self, *_args: object) -> None:  # keep the game log clean
        return


def start_server(
    port: int | None = None, *, control: Control | None = None
) -> ThreadingHTTPServer | None:
    """Serve POST /order, POST /control and GET /status on localhost. 0 disables it."""
    port = int(os.environ.get("AOE2_ORDERS_PORT", "8765")) if port is None else port
    if port <= 0:
        return None
    try:
        server = _Server(("127.0.0.1", port), _Handler)
        server.control = control
    except OSError as exc:
        log.warning("orders_server_unavailable", port=port, error=str(exc))
        return None
    threading.Thread(target=server.serve_forever, name="orders-http", daemon=True).start()
    log.info("orders_server_started", url=f"http://127.0.0.1:{port}", inbox=str(INBOX_PATH))
    return server


__all__ = ["INBOX_PATH", "STATUS_PATH", "OrderInbox", "publish_status", "start_server", "submit"]
