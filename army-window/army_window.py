"""The army window: start the army, see how it is doing, and take the controls.

    python army_window.py               plays the real game
    python army_window.py --practice    a pretend game: no mouse, no keyboard

Closing this window stops the army, and so does a crash of it (`--window` in the agent).
Pressing Start in a running match picks it up from there.
"""
from __future__ import annotations

import collections
import contextlib
import ctypes
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from announcer import Announcer, Said, people, ranking, us_and_them, why
from map_view import MapWindow
from pictures import Pictures
from real_input import Hands, game_in_front
from voice import Voice

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent / "aoe2-agent"
FIRST_PORT = int(os.environ.get("AOE2_ORDERS_PORT", "8765"))
RUNNING = HERE / "running.json"  # Where the voice call finds this window and its army.
ERRORS = HERE / "errors.log"
START = HERE / "start.now"  # The voice call asks this window to press Start.
PLACE = HERE / "place.json"
# Never pay-per-use: the agent's Claude calls go through the subscription login.
_NO_KEYS = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
            "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX"}
ASK_AFTER = 1.5  # seconds of the player's hand on the mouse before asking
STOP_SECONDS = 6.0
GETTING_READY = "Getting ready. This takes up to half a minute."

BACK, PANEL, TEXT, DIM, GOLD = "#1b1713", "#2a231c", "#f4ecdc", "#a89a84", "#e2b44c"
WIDE = 450
PLAYER_COLORS = {"blue": "#4d7dff", "red": "#ff4d4d", "green": "#35d04a", "yellow": "#ffe14d", "cyan": "#3fe0d8",
                 "purple": "#d36bea", "gray": "#b0b0b0", "orange": "#ff9d2e"}
NUMERALS = {"Dark Age": "I", "Feudal Age": "II", "Castle Age": "III", "Imperial Age": "IV"}
ROWS = 8
GREEN, BLUE, AMBER, RED, GREY = "#2f8f46", "#2f6fc4", "#b97a10", "#c42f2f", "#544b40"


def free_port(first: int = FIRST_PORT) -> int:
    """The usual port, or the next one nobody listens on (an old practice game may have it)."""
    for port in range(first, first + 10):
        with socket.socket() as probe:
            probe.settimeout(0.3)
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return first


_port = FIRST_PORT


def call(path: str, body: dict | None = None, timeout: float = 2.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    url = f"http://127.0.0.1:{_port}{path}"
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=timeout) as reply:
        return json.loads(reply.read())


def post(path: str, body: dict) -> None:
    """Tell the army something, without waiting for it."""
    def send() -> None:
        with contextlib.suppress(OSError, ValueError):
            call(path, body, 1.0)
    threading.Thread(target=send, daemon=True).start()


def over_the_base(x: int, y: int, size: tuple[int, int], screen: tuple[int, int]) -> bool:
    """Whether a window there covers ground around the Town Center, which stands in the
    middle of the game's view."""
    reach = 0.23 * screen[0], 0.37 * screen[1]
    return all(
        at < side / 2 + r and at + length > side / 2 - r
        for at, length, side, r in zip((x, y), size, screen, reach, strict=True)
    )


class Army:
    """The program that plays: started here, and never outliving this window."""

    def __init__(self, practice: bool) -> None:
        self.practice = practice
        self.process: subprocess.Popen | None = None
        self.started_at = 0.0
        self.status_file = AGENT / "logs" / "status.json"
        self.log = (HERE if practice else AGENT / "logs") / "window-run.log"

    def start(self) -> str | None:
        """Start playing. Returns what is in the way, or None."""
        global _port
        if self.other_army():
            return "Another army is already playing. Close it first."
        _port = free_port()
        with contextlib.suppress(OSError):
            RUNNING.write_text(json.dumps({"port": _port, "window": os.getpid()}), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in _NO_KEYS}
        env |= {"AOE2_ORDERS_PORT": str(_port), "AOE2_LLM_WIRE": "claude_cli", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        if self.practice:
            command = [sys.executable, str(HERE.parent / "general-call" / "practice_game.py"), str(_port), "--window"]
        else:
            command = [str(AGENT / ".venv" / "Scripts" / "python.exe"), "-m", "gameplay_agent.main", "--window"]
        self.started_at = time.time()
        self.log.parent.mkdir(parents=True, exist_ok=True)  # A fresh install has no logs folder yet.
        with self.log.open("w", encoding="utf-8") as out:
            self.process = subprocess.Popen(
                command, cwd=HERE if self.practice else AGENT, env=env, stdin=subprocess.PIPE,
                stdout=out, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        return None

    def other_army(self) -> bool:
        """Whether a real army that this window did not start is playing (two would fight over the mouse)."""
        if self.practice or self.alive:
            return False
        try:
            last = json.loads(self.status_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return not last.get("stopped") and time.time() - last.get("updated", 0) < 5

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def status(self) -> dict | None:
        """The latest status of this run, or None when there is none yet."""
        try:
            return call("/status", timeout=1.0) or None
        except (OSError, ValueError):
            pass
        if self.practice:
            return None
        try:  # Its last words, once it has stopped listening.
            found = json.loads(self.status_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return found if found.get("updated", 0) >= self.started_at else None

    def let_go(self) -> None:
        """Ask it to stop. It lets go of the mouse at once, then writes its review."""
        if self.process is not None and self.process.stdin is not None:
            with contextlib.suppress(OSError):
                self.process.stdin.close()

    def stop(self) -> None:
        """Make sure nothing touches the mouse any more, by force if it must be."""
        self.let_go()
        until = time.time() + STOP_SECONDS
        while self.alive and time.time() < until:
            if (self.status() or {}).get("stopped"):
                return  # Only the review of the game is left.
            time.sleep(0.1)
        if self.alive:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)],
                           capture_output=True, check=False, creationflags=subprocess.CREATE_NO_WINDOW)

    def complaints(self) -> str:
        """Why it would not start, from what it printed."""
        try:
            lines = self.log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        must = [line.strip() for line in lines if "MUST FIX" in line and "start with" not in line]
        return "\n".join(must[:3]) or (lines[-1].strip()[:200] if lines else "")


class Touches:
    """Whether the player keeps his hand on the mouse, rather than knocking it once."""

    def __init__(self) -> None:
        self.first = self.last = -1e9

    def add(self, now: float) -> bool:
        if now - self.last > 2.5:
            self.first = now
        self.last = now
        return now - self.first >= ASK_AFTER


class Window:
    def __init__(self, practice: bool) -> None:
        self.army = Army(practice)
        self.announcer, self.voice, self.touches = Announcer(), Voice(), Touches()
        self.before: dict = {}
        self.now: dict = {}
        self.running = False
        self.asking_until = 0.0
        self.asked_control_at = 0.0
        self.last_error = ""
        self.note = "Start the game and get into the match, then press Start."
        if practice:
            self.note = "Practice: a pretend game. Nothing touches your mouse."
        self.said: collections.deque[str] = collections.deque(maxlen=2)
        self.todo: queue.SimpleQueue = queue.SimpleQueue()
        self.closing = False
        self.aside: tuple[int, int] | None = None  # Where to come back to.
        self._build()
        self.hands = Hands(lambda: self.todo.put(self._touched), lambda: self.todo.put(self._toggle))
        self.hands.start()
        threading.Thread(target=self._watch, daemon=True).start()
        self.root.after(50, self._tick)

    # -- looks -------------------------------------------------------------

    def _build(self) -> None:
        self.root = root = tk.Tk()
        root.title("The Army" + (" (practice)" if self.army.practice else ""))
        root.configure(bg=BACK)
        root.attributes("-topmost", True)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)

        def label(parent: tk.Misc, size: int, *, bold: bool = False, color: str = TEXT, **more: object) -> tk.Label:
            made = tk.Label(parent, bg=more.pop("bg", BACK), fg=color, justify="left", anchor="w",
                            font=("Segoe UI", size, "bold" if bold else "normal"), **more)
            return made

        self.pictures = Pictures(root)
        self.head = label(root, 17, bold=True, bg=GREY, padx=12, pady=8)
        self.head.pack(fill="x")
        tk.Frame(root, bg=GOLD, height=2, width=WIDE).pack(fill="x")
        self.alarm_at = tk.Frame(root, bg=BACK, height=1)
        self.alarm_at.pack(fill="x")
        self.alarm = label(self.alarm_at, 14, bold=True, bg=RED, padx=12, pady=4, text="\u2694  UNDER ATTACK!")
        self.values: dict[str, tk.Label] = {}

        def stat(parent: tk.Misc, name: str, picture: str, column: int, row: int = 0) -> None:
            cell = tk.Frame(parent, bg=PANEL)
            cell.grid(row=row, column=column, sticky="w", padx=(8, 0), pady=5)
            icon = tk.Label(cell, bg=PANEL, fg=GOLD, font=("Segoe UI Emoji", 14))
            self.pictures.put(icon, picture, 28)
            icon.grid(row=0, column=0, rowspan=2, padx=(0, 6))
            label(cell, 9, color=DIM, bg=PANEL, text=name).grid(row=0, column=1, sticky="w")
            value = label(cell, 13, bold=True, bg=PANEL, text="-")
            value.grid(row=1, column=1, sticky="w")
            self.values[name] = value

        stats = tk.Frame(root, bg=PANEL)
        stats.pack(fill="x", padx=8, pady=(8, 4))
        for column in range(4):
            stats.columnconfigure(column, weight=1, uniform="stat", minsize=(WIDE - 16) // 4)
        for i, name in enumerate(("Food", "Wood", "Gold", "Stone", "People", "Idle", "Age", "Time")):
            stat(stats, name, name.lower(), i % 4, i // 4)

        self.leader = label(root, 11, bold=True, color=GOLD, padx=10, pady=2)
        self.leader.pack(fill="x")
        table = tk.Frame(root, bg=PANEL)
        table.pack(fill="x", padx=8, pady=(0, 6))
        table.columnconfigure(2, weight=1)
        table.columnconfigure(3, weight=1)
        self.table: list[dict[str, tk.Label]] = []
        for row in range(ROWS):
            cells = {
                "crown": tk.Label(table, bg=PANEL, fg=GOLD, font=("Segoe UI Emoji", 11), width=2),
                "emblem": tk.Label(table, bg=PANEL, width=28),
                "name": label(table, 11, bold=True, bg=PANEL),
                "civilization": label(table, 10, bg=PANEL),
                "age": tk.Label(table, bg=PANEL, fg=TEXT, font=("Georgia", 10, "bold"), width=3),
                "score": tk.Label(table, bg=PANEL, fg=TEXT, font=("Segoe UI", 11, "bold"), anchor="e", width=6),
            }
            for column, cell in enumerate(cells.values()):
                cell.grid(row=row, column=column, sticky="nsew", ipadx=4, ipady=3)
                cell.grid_remove()
            self.table.append(cells)
        self.doing = label(root, 10, color=TEXT, wraplength=WIDE - 24, padx=10)
        self.doing.pack(fill="x")
        self.talk = label(root, 10, color="#ffd479", wraplength=WIDE - 24, padx=10, pady=4)
        self.talk.pack(fill="x")
        self.button = tk.Button(root, font=("Segoe UI", 15, "bold"), fg="white", bd=0, pady=10,
                                activeforeground="white", command=self._press, takefocus=0, wraplength=WIDE - 30)
        self.button.pack(fill="x", padx=8, pady=4)
        row = tk.Frame(root, bg=BACK)
        row.pack(fill="x", padx=8, pady=(0, 6))
        self.aloud, self.banter = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        for text, var in (("Speak", self.aloud), ("Trash talk", self.banter)):
            tk.Checkbutton(row, text=text, variable=var, command=self._switches, bg=BACK, fg=TEXT, takefocus=0,
                           selectcolor=PANEL, activebackground=BACK, activeforeground=TEXT,
                           font=("Segoe UI", 10)).pack(side="left")
        self.map = MapWindow(root)
        tk.Button(row, text="Map", command=self.map.toggle, bg=PANEL, fg=TEXT, bd=0, padx=10, takefocus=0,
                  activebackground=GREY, activeforeground=TEXT, font=("Segoe UI", 10)).pack(side="left", padx=8)
        label(row, 9, color=DIM, text="Closing this stops the army").pack(side="right")
        root.update_idletasks()
        self._place()
        self._float()

    def _place(self) -> None:
        """Where it was left last time, else top right, clear of the game's own panels.

        Not over the middle: the army can't click through it. Left beside the Town Center
        it kept the mill from the berries and farms from their places (23 December)."""
        screen = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        size = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
        x, y = screen[0] - size[0], 60
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            kept = json.loads(PLACE.read_text())
            left, top = (ctypes.windll.user32.GetSystemMetrics(i) for i in (76, 77))
            wide, high = (ctypes.windll.user32.GetSystemMetrics(i) for i in (78, 79))
            seen = left <= kept["x"] <= left + wide - 200 and top <= kept["y"] <= top + high - 200
            if seen and not over_the_base(kept["x"], kept["y"], size, screen):
                x, y = kept["x"], kept["y"]
            if kept.get("map"):
                self.map.toggle()  # It was open last time.
        self.root.geometry(f"+{x}+{y}")

    def _float(self) -> None:
        """Clicks here leave the game in front, and the army's screenshots look through it."""
        self.root.update()
        self.handle = ctypes.windll.user32.GetAncestor(self.root.winfo_id(), 2)
        user = ctypes.windll.user32
        user.SetWindowLongPtrW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t)
        user.GetWindowLongPtrW.argtypes = (ctypes.c_void_p, ctypes.c_int)
        user.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        user.SetWindowDisplayAffinity.argtypes = (ctypes.c_void_p, ctypes.c_uint)
        style = user.GetWindowLongPtrW(self.handle, -20)
        user.SetWindowLongPtrW(self.handle, -20, style | 0x08000000)  # never takes the focus
        self.see_through = bool(user.SetWindowDisplayAffinity(self.handle, 0x11))  # not in captures

    # -- what happens ------------------------------------------------------

    def _switches(self) -> None:
        self.voice.on, self.announcer.banter = self.aloud.get(), self.banter.get()
        if not self.voice.on:
            self.voice.close()

    def _tell(self, lines: list[Said]) -> None:
        for said in lines:
            self.said.append(said.text)
            self.voice.say(said.text, urgent=said.serious)

    def _press(self) -> None:
        if not self.running:
            self._start()
        else:
            self._toggle()

    def _start(self) -> None:
        self.note = self.army.start() or GETTING_READY
        if self.army.alive:
            self.running, self.before, self.now = True, {}, {}
            self.announcer = Announcer(banter=self.banter.get())
            self.said.clear()

    def _toggle(self) -> None:
        """F9 or the big button: whoever plays hands over to the other."""
        if not self.running or not self.now or time.time() - self.asked_control_at < 1:
            return
        who = self.now.get("who_plays", "ai")
        if who not in ("ai", "player") or self.now.get("match") == "starting":
            return  # Already changing over, or not listening yet.
        self.asked_control_at, self.asking_until = time.time(), 0.0
        self.now = self.now | {"who_plays": "changing_over"}  # Seen at once; the next status tells how it went.

        def ask() -> None:
            try:
                reply = call("/control", {"who": "player" if who == "ai" else "ai"}, 50)
                problem = reply.get("problem")
            except (OSError, ValueError):
                problem = "the army did not answer"
            self.todo.put(lambda: setattr(self, "note", f"That didn't work: {problem}." if problem else ""))
        threading.Thread(target=ask, daemon=True).start()

    def _touched(self) -> None:
        if not self.running or self.now.get("who_plays") != "ai" or self.now.get("match") != "playing":
            return
        if not (self.army.practice or game_in_front()):
            return
        post("/touch", {})
        now = time.time()
        if self.touches.add(now):
            self.asking_until = now + 12
            self._tell(self.announcer.touched(now))

    def _watch(self) -> None:
        """Ask the army how it is doing, away from the window's own thread."""
        while not self.closing:
            if self.running:
                status, alive = self.army.status(), self.army.alive
                self.todo.put(lambda status=status, alive=alive: self._news(status, alive))
            time.sleep(0.5)

    def _news(self, status: dict | None, alive: bool) -> None:
        if not self.running:
            return
        if status is not None:
            self.before, self.now = self.now, status
            if self.note == GETTING_READY and status.get("match") != "starting":
                self.note = ""
            self._tell(self.announcer.look(self.before, status, time.time()))
            self._step_aside(bool(status.get("step_aside")) and not status.get("stopped"))
            if not status.get("stopped"):
                post("/cover", {"area": None if self.aside else self._area(), "map": self.map.area()})
        if (status or {}).get("stopped"):
            self._ended(why(status["stopped"]))
        elif not alive:
            self._ended(self.army.complaints() or why(None))
            self._tell([Said("stopped", "Serious one: I've stopped playing. Have a look at the window.")])

    def _step_aside(self, wanted: bool) -> None:
        """Leave the game's view while the agent draws where this window lies."""
        if wanted and self.aside is None:
            self.aside = (self.root.winfo_x(), self.root.winfo_y())
            self.root.geometry(f"+{self.root.winfo_screenwidth() * 3}+{self.aside[1]}")
            self.map.hide(True)
        elif not wanted and self.aside is not None:
            x, y = self.aside
            self.aside = None
            self.root.geometry(f"+{x}+{y}")
            self.map.hide(False)
        self.root.update_idletasks()

    def _ended(self, note: str) -> None:
        self._step_aside(False)
        self.running, self.note, self.asking_until = False, note, 0.0
        self.army.let_go()

    def _area(self) -> list[int]:
        x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
        return [x - 12, y - 44, x + self.root.winfo_width() + 12, y + self.root.winfo_height() + 12]

    def _tick(self) -> None:
        # The next round is booked first, and each step stands alone: one odd reading must
        # never freeze the window. It once did, mid-game: F9 went dead and the display stood still.
        self.root.after(100, self._tick)
        while not self.todo.empty():
            self._safely(self.todo.get())
        if START.exists():
            START.unlink(missing_ok=True)
            if not self.running:
                self._safely(self._start)
        self._safely(self._draw)

    def _safely(self, step: Callable[[], object]) -> None:
        try:
            step()
        except Exception:
            text = traceback.format_exc()
            if text != self.last_error:  # The same one ten times a second says nothing new.
                self.last_error = text
                with contextlib.suppress(OSError), ERRORS.open("a", encoding="utf-8") as log:
                    log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}\n{json.dumps(self.now)}\n\n")

    def _draw(self) -> None:
        now, hud = self.now, self.now.get("hud") or {}
        who, match = now.get("who_plays", "ai"), now.get("match", "playing")
        asking = self.running and who == "ai" and time.time() < self.asking_until
        if not self.running:
            head, color = "STOPPED", GREY
        elif not now or match == "starting":
            head, color = "GETTING READY...", AMBER
        elif match != "playing":
            head, color = {"paused": "GAME PAUSED", "waiting": "WAITING FOR A PLAYER", "out_of_sync": "OUT OF SYNC",
                           "dropped": "DROPPED FROM THE GAME"}.get(match, "GAME STOPPED"), AMBER
        elif who == "player":
            head, color = "YOU ARE PLAYING", BLUE
        elif who == "ai":
            head, color = ("HOLDING: YOUR HAND'S ON IT", AMBER) if now.get("touching") else ("THE ARMY IS PLAYING", GREEN)
        else:
            head, color = "CHANGING OVER...", AMBER
        self.head.configure(text=head, bg=color)
        if self.running and now.get("alarm"):
            self.alarm.pack(fill="x")
        else:
            self.alarm.pack_forget()
            self.alarm_at.configure(height=1)
        clock, room = now.get("clock_seconds"), people(now)
        shown = {
            "Food": hud.get("food"), "Wood": hud.get("wood"), "Gold": hud.get("gold"), "Stone": hud.get("stone"),
            "People": f"{room[0]}/{room[1]}" if room else None, "Idle": hud.get("idle_count"),
            "Age": (now.get("age") or "").removesuffix(" Age") or None,
            "Time": f"{clock // 60}:{clock % 60:02d}" if clock is not None else None,
        }
        for name, value in shown.items():
            self.values[name].configure(text="-" if value is None else str(value))
        self.values["Idle"].configure(fg=GOLD if int(hud.get("idle_count") or 0) >= 6 else TEXT)
        self.values["People"].configure(fg=GOLD if room and room[0] >= room[1] else TEXT)
        self._draw_players(now)
        self.map.show(now.get("map"))
        lines = []
        if self.running and now.get("goals"):
            lines.append("Doing: " + "; ".join(str(g.get("name")) for g in now["goals"][:2]))
        if self.running and now.get("orders"):
            lines.append("Your orders: " + "; ".join(now["orders"][-2:]))
        if self.note:
            lines.append(self.note)
        self.doing.configure(text="\n".join(lines))
        self.talk.configure(text="\n".join(f"“{text}”" for text in self.said))
        key = "  (F9)" if self.hands.hotkey_works else ""
        if not self.running:
            text, color = "START", GREEN
        elif asking:
            text, color = f"YES, LET ME PLAY{key}", RED
        elif who == "player":
            text, color = f"ARMY, TAKE OVER{key}", GREEN
        elif who == "ai":
            text, color = f"PAUSE THE ARMY, I'LL PLAY{key}", BLUE
        else:
            text, color = "ONE MOMENT...", GREY
        self.button.configure(text=text, bg=color, activebackground=color)

    def _draw_players(self, now: dict) -> None:
        ranked = ranking(now)[:ROWS]
        us, them = us_and_them(now)
        if not ranked:
            text = ""
        elif us is not None and them is not None and us["score"] > them["score"]:
            text = f"We're beating {them['name']} by {us['score'] - them['score']} points!"
        elif them is not None and us is not None:
            text = f"{them['name']} is {them['score'] - us['score']} points ahead of us"
        else:
            text = f"{ranked[0]['name']} is in front"
        self.leader.configure(text=text)
        for cells, player in zip(self.table, ranked + [None] * (ROWS - len(ranked)), strict=True):
            if player is None:
                for cell in cells.values():
                    cell.grid_remove()
                continue
            civ, side = player.get("civilization"), player.get("side")
            cells["crown"].configure(text="\U0001F451" if player is ranked[0] else "")
            self.pictures.put(cells["emblem"], f"civ:{civ}" if civ else "", 24)
            whose = {"own": "  (us)", "ally": "  (ally)"}.get(side, "")
            cells["name"].configure(text=f"{player['name'][:16]}{whose}", fg=PLAYER_COLORS.get(player.get("color"), TEXT))
            cells["civilization"].configure(text=civ or "?")
            cells["age"].configure(text=NUMERALS.get(player.get("age"), "?"))
            cells["score"].configure(text=str(player.get("score", "-")))
            for cell in cells.values():
                cell.configure(bg="#3a3024" if side == "own" else PANEL)
                cell.grid()

    def close(self) -> None:
        if self.closing:
            return
        self.closing = True
        self.running = False
        with contextlib.suppress(OSError):
            x, y = self.aside or (self.root.winfo_x(), self.root.winfo_y())
            PLACE.write_text(json.dumps({"x": x, "y": y, "map": self.map.shown}))
        self.army.let_go()  # Before anything else.
        self.map.close()
        self.voice.close()
        self.hands.stop()
        self.root.withdraw()
        self.root.update()
        self.army.stop()
        RUNNING.unlink(missing_ok=True)
        self.root.destroy()


if __name__ == "__main__":
    with contextlib.suppress(AttributeError, OSError):
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    RUNNING.write_text(json.dumps({"port": None, "window": os.getpid()}), encoding="utf-8")
    with contextlib.suppress(OSError):
        if time.time() - START.stat().st_mtime > 60:  # Asked for long ago: not any more.
            START.unlink()
    window = Window(practice="--practice" in sys.argv)
    window.root.mainloop()
