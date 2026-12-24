"""The first window: is this PC ready, what is still missing, and the way into the game.

    python setup_window.py            the window
    python setup_window.py --check    the same checks as text (exit code 0 when ready)

Each line is one thing the army needs, with a button that does it or shows how. Nothing
here changes the game's settings: it says what to change and where.
"""
from __future__ import annotations

import contextlib
import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import traceback
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox

ROOT = Path(__file__).resolve().parent.parent
AGENT = ROOT / "aoe2-agent"
CALL = ROOT / "general-call"
PLAYERS = CALL / "players.json"
GUIDE_URL = "https://github.com/PatrickDeTomasi/aoe2-general/blob/main/START-HERE.md"
CLAUDE_DOWNLOAD = "https://claude.ai/download"
INSTALL_CLAUDE_CODE = "irm https://claude.ai/install.ps1 | iex"
COLOURS = ("blue", "red", "green", "yellow", "cyan", "purple", "grey", "orange")  # The lobby's 1 to 8.

BACK, PANEL, TEXT, DIM, GOLD = "#1b1713", "#2a231c", "#f4ecdc", "#b5a78f", "#e2b44c"
GREEN, AMBER, RED, BLUE, GREY = "#2f8f46", "#e0a030", "#e05a4a", "#2f6fc4", "#544b40"
WIDE = 640
# ok: ready. warn: it plays, but better to fix. bad: it can't play. wait: still looking.
MARKS = {"ok": ("\u2714", "#4fc36a"), "warn": ("!", AMBER), "bad": ("\u2716", RED), "wait": ("\u2026", DIM)}


@dataclass(frozen=True)
class Result:
    state: str
    text: str
    details: str = ""


def _hidden(command: list[str], timeout: float = 40) -> subprocess.CompletedProcess[str]:
    from gameplay_agent.providers.wire_claude_cli import _STRIP_ENV

    env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          check=False, env=env, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


def claude_program() -> str | None:
    from gameplay_agent.providers import wire_claude_cli as wire

    wire._claude.cache_clear()  # It may have been installed since the last look.
    try:
        return wire._claude()
    except wire.ClaudeCliError:
        return None


# -- the checks: each runs away from the window's thread ------------------------


def check_game() -> Result:
    from gameplay_agent import emblems, game_files

    if emblems.game_folder() is None:
        return Result("bad", "Not found on this PC. Install it from Steam.")
    if game_files.profile_folder() is None:
        return Result("warn", "Installed. Start it once, so it makes its settings.")
    return Result("ok", "Installed.")


def check_claude() -> Result:
    exe = claude_program()
    if exe is None:
        return Result("bad", "Claude Code is not installed yet. It is the part that thinks.")
    try:
        found = json.loads(_hidden([exe, "auth", "status"]).stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return Result("warn", "Installed, but I can't tell whether you are signed in. Press Sign in to be sure.")
    if not found.get("loggedIn"):
        return Result("bad", "Installed. Now sign in with your Claude account.")
    if found.get("authMethod") != "claude.ai":
        return Result("warn", "Signed in without a subscription, so games could cost money per use. Sign in again "
                              "and choose your Claude subscription.")
    return Result("ok", f"Signed in, on your Claude {str(found.get('subscriptionType') or '').title()} subscription.")


def check_settings() -> Result:
    from gameplay_agent import game_files, startup_check

    if game_files.profile_folder() is None:
        return Result("warn", "Can't be checked before the game has been started once.")
    findings = startup_check.check_game()
    if not findings:
        return Result("ok", "All as the army needs them.")
    must = sum(f.level == "must" for f in findings)
    details = startup_check.report(findings)
    if must:
        return Result("bad", f"{must} must be changed first. Press Show me.", details)
    return Result("warn", f"Good enough to play. {len(findings)} could be better.", details)


def check_screen() -> Result:
    user = ctypes.windll.user32
    size = user.GetSystemMetrics(0), user.GetSystemMetrics(1)
    if size == (1920, 1080):
        return Result("ok", "1920 x 1080, the size the army knows best.")
    if size in ((1366, 768), (2560, 1440), (3840, 2160)):
        return Result("warn", f"{size[0]} x {size[1]}. Should work; if it reads numbers wrong, set Windows to 1920 x 1080.")
    return Result("warn", f"{size[0]} x {size[1]} has not been tried. 1920 x 1080 is safest.")


def check_players() -> Result:
    names = load_players()
    if not names:
        return Result("warn", "Optional: tell the General who is who, so you can say a name instead of a colour.")
    return Result("ok", ", ".join(f"{name.title()} is {COLOURS[number - 1]}" for name, number in names.items()))


def check_voice() -> Result:
    packages = Path(os.environ.get("LOCALAPPDATA", "")) / "Packages"
    old = Path(os.environ.get("LOCALAPPDATA", "")) / "AnthropicClaude"
    if old.exists() or any(packages.glob("Claude_*")):
        return Result("ok", "The Claude app is installed. Press How to see how to call the General.")
    return Result("warn", "Install the Claude app to talk to the General. The army plays without it too.")


def load_players() -> dict[str, int]:
    try:
        listed = json.loads(PLAYERS.read_text(encoding="utf-8"))["players"]
        return {str(name): int(number) for name, number in listed.items() if 1 <= int(number) <= len(COLOURS)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def save_players(names: dict[str, int]) -> None:
    PLAYERS.write_text(json.dumps({"players": names}, indent=2, ensure_ascii=False), encoding="utf-8")


CHECKS: tuple[tuple[str, str, Callable[[], Result]], ...] = (
    ("game", "Age of Empires II: Definitive Edition", check_game),
    ("claude", "The brain: Claude", check_claude),
    ("settings", "The game's settings", check_settings),
    ("screen", "Your screen", check_screen),
    ("players", "Who is playing", check_players),
    ("voice", "Talking to the General", check_voice),
)


def run_check(check: Callable[[], Result]) -> Result:
    try:
        return check()
    except Exception:  # One odd PC must not take the whole window down.
        return Result("warn", "This could not be checked.", traceback.format_exc())


class SetupWindow:
    def __init__(self) -> None:
        self.todo: queue.SimpleQueue[Callable[[], object]] = queue.SimpleQueue()
        self.results: dict[str, Result] = {}
        self.busy = False
        self.rows: dict[str, tuple[tk.Label, tk.Label, tk.Button]] = {}
        self._build()
        self.root.after(50, self._tick)
        self.look()

    def _build(self) -> None:
        self.root = root = tk.Tk()
        root.title("AoE2 General")
        root.configure(bg=BACK, padx=18, pady=14)
        root.resizable(False, False)
        with contextlib.suppress(tk.TclError):
            root.iconbitmap(str(ROOT / "setup" / "general.ico"))
        self._text(root, "Your army is waiting, Commander", 19, bold=True, color=GOLD).pack(anchor="w")
        self._text(root, "An AI plays your civilization. You tell it what you want, out loud. Get every line below "
                         "to a tick, then open the army.", 11, color=DIM).pack(anchor="w", pady=(2, 10))
        act = {"game": ("Open the game", lambda: webbrowser.open("steam://run/813780")), "claude": ("Sign in", self.claude),
               "settings": ("Show me", self.show_settings), "screen": ("Change", lambda: os.startfile("ms-settings:display")),
               "players": ("Set names", self.ask_players), "voice": ("How to", self.voice_help)}
        for key, title, _check in CHECKS:
            row = tk.Frame(root, bg=PANEL, padx=10, pady=8)
            row.pack(fill="x", pady=3)
            row.columnconfigure(1, weight=1, minsize=WIDE - 190)
            mark = tk.Label(row, bg=PANEL, width=2, font=("Segoe UI", 17, "bold"))
            mark.grid(row=0, column=0, rowspan=2, padx=(0, 8))
            self._text(row, title, 12, bold=True, bg=PANEL).grid(row=0, column=1, sticky="w")
            says = self._text(row, "", 10, color=DIM, bg=PANEL, wrap=WIDE - 200)
            says.grid(row=1, column=1, sticky="w")
            name, do = act[key]
            button = self._button(row, name, do, GREY, 10)
            button.grid(row=0, column=2, rowspan=2, padx=(8, 0))
            self.rows[key] = (mark, says, button)
        self.verdict = self._text(root, "", 11, bold=True)
        self.verdict.pack(anchor="w", pady=(10, 4))
        self.play = self._button(root, "OPEN THE ARMY", self.open_army, GREEN, 15)
        self.play.pack(fill="x", ipady=6)
        foot = tk.Frame(root, bg=BACK)
        foot.pack(fill="x", pady=(8, 0))
        for name, do in (("Practise without the game", self.practise), ("Check again", self.look), ("Read the guide", self.guide)):
            self._button(foot, name, do, GREY, 10).pack(side="left", padx=(0, 8))

    @staticmethod
    def _text(parent: tk.Misc, text: str, size: int, *, bold: bool = False, color: str = TEXT, bg: str = BACK,
              wrap: int = WIDE) -> tk.Label:
        return tk.Label(parent, text=text, bg=bg, fg=color, justify="left", anchor="w", wraplength=wrap,
                        font=("Segoe UI", size, "bold" if bold else "normal"))

    @staticmethod
    def _button(parent: tk.Misc, text: str, do: Callable[[], object], color: str, size: int) -> tk.Button:
        return tk.Button(parent, text=text, command=do, bg=color, fg="white", activebackground=color, bd=0, padx=12, pady=5,
                         activeforeground="white", disabledforeground="#cfc4b0", font=("Segoe UI", size, "bold"), cursor="hand2")

    # -- looking ---------------------------------------------------------------

    def look(self) -> None:
        if self.busy:
            return
        self.busy = True
        self.results = {}
        for key, _title, _check in CHECKS:
            self._show(key, Result("wait", "Looking..."))
        self._judge()

        def work() -> None:
            for key, _title, check in CHECKS:
                result = run_check(check)
                self.todo.put(lambda key=key, result=result: self._found(key, result))
            self.todo.put(lambda: setattr(self, "busy", False))
        threading.Thread(target=work, daemon=True).start()

    def _found(self, key: str, result: Result) -> None:
        self.results[key] = result
        self._show(key, result)
        self._judge()

    def _show(self, key: str, result: Result) -> None:
        mark, says, button = self.rows[key]
        sign, color = MARKS[result.state]
        mark.configure(text=sign, fg=color)
        says.configure(text=result.text)
        if key == "claude" and result.state != "wait":
            button.configure(text="Install" if "not installed" in result.text else "Sign in")
        elif key == "game" and result.state != "wait":
            button.configure(text="Open Steam" if result.state == "bad" else "Open the game")

    def _judge(self) -> None:
        states = [r.state for r in self.results.values()]
        ready = len(states) == len(CHECKS) and "bad" not in states
        if len(states) < len(CHECKS):
            text, color = "Checking this PC...", DIM
        elif ready:
            text, color = "Ready. Get into the match first, then press START in the army window.", "#4fc36a"
        else:
            text, color = "Not yet: fix the lines with a red cross, then press Check again.", RED
        self.verdict.configure(text=text, fg=color)
        self.play.configure(state="normal" if ready else "disabled", bg=GREEN if ready else GREY)

    def _tick(self) -> None:
        self.root.after(100, self._tick)
        while not self.todo.empty():
            self.todo.get()()

    # -- the buttons -----------------------------------------------------------

    def claude(self) -> None:
        """Install Claude Code or sign in, in a window he can see: it opens the browser itself."""
        exe = claude_program()
        if exe is None:
            if not messagebox.askokcancel("Install Claude Code", "This downloads Claude Code from claude.ai, made by "
                                          "Anthropic. A black window opens; wait until it says it is done, close it, and "
                                          "press Check again.", parent=self.root):
                return
            command = INSTALL_CLAUDE_CODE
        else:
            command = f"& '{exe.replace(chr(39), chr(39) * 2)}' auth login --claudeai"
        subprocess.Popen(["powershell", "-NoProfile", "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", command],
                         creationflags=subprocess.CREATE_NEW_CONSOLE)

    def show_settings(self) -> None:
        found = self.results.get("settings")
        text = (found and (found.details or found.text)) or "Still looking."
        self._page("The game's settings", "Change these inside the game. MUST FIX comes first; the rest can wait. "
                                          "The game saves them when you leave the menu. Then press Check again.", text)

    def voice_help(self) -> None:
        self._page("Talking to the General", "The General answers through the Claude app, on your subscription.",
                          "1. Install the Claude app and sign in: claude.ai/download\n"
                          "2. In the Claude app, open the Code tab and start a new session.\n"
                          "3. Choose \"Local\" (this computer) and this folder:\n\n"
                          f"       {CALL}\n\n"
                          "4. If it asks whether you trust the folder, say yes.\n"
                          "5. Press \"Talk to Claude\" in the message box, and talk.\n\n"
                          "Things to say:\n"
                          "   \"How are we doing?\"          \"Attack the red player.\"\n"
                          "   \"Build more farms.\"          \"Let me play for a bit.\"\n"
                          "   \"You take over.\"             \"Cancel that.\"\n\n"
                          "Wear headphones, so he doesn't hear the game.",
                          ("Copy the folder", lambda: self._copy(str(CALL))),
                          ("Get the Claude app", lambda: webbrowser.open(CLAUDE_DOWNLOAD)))

    def _copy(self, text: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    def _page(self, title: str, intro: str, text: str, *buttons: tuple[str, Callable[[], object]]) -> tk.Toplevel:
        page = tk.Toplevel(self.root, bg=BACK, padx=14, pady=12)
        page.title(title)
        page.transient(self.root)
        self._text(page, intro, 11).pack(anchor="w", pady=(0, 8))
        foot = tk.Frame(page, bg=BACK)
        foot.pack(side="bottom", fill="x", pady=(8, 0))
        for name, do in (*buttons, ("Close", page.destroy)):
            self._button(foot, name, do, GREY, 10).pack(side="left", padx=(0, 8))
        bar = tk.Scrollbar(page)
        bar.pack(side="right", fill="y")
        box = tk.Text(page, width=88, height=min(26, text.count("\n") + 3), bg=PANEL, fg=TEXT, wrap="word", bd=0, padx=10,
                      pady=8, font=("Segoe UI", 11), yscrollcommand=bar.set)
        box.insert("1.0", text)
        box.configure(state="disabled")
        box.pack(fill="both", expand=True)
        bar.configure(command=box.yview)
        return page

    def ask_players(self) -> None:
        page = tk.Toplevel(self.root, bg=BACK, padx=16, pady=12)
        page.title("Who is playing")
        page.transient(self.root)
        self._text(page, "Write the names as you say them. Take the colours from the lobby, before the match starts.",
                   11, wrap=380).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        known = list(load_players().items())
        lines = []
        for i in range(7):
            name, number = known[i] if i < len(known) else ("", i + 2)
            word, colour = tk.StringVar(value=name.title()), tk.StringVar(value=COLOURS[min(number, 8) - 1])
            tk.Entry(page, textvariable=word, width=24, font=("Segoe UI", 12)).grid(row=i + 1, column=0, pady=2, sticky="w")
            menu = tk.OptionMenu(page, colour, *COLOURS)
            menu.configure(bg=PANEL, fg=TEXT, width=8, highlightthickness=0, font=("Segoe UI", 10))
            menu.grid(row=i + 1, column=1, padx=8)
            lines.append((word, colour))

        def save() -> None:
            save_players({w.get().strip().lower(): COLOURS.index(c.get()) + 1 for w, c in lines if w.get().strip()})
            page.destroy()
            self._found("players", run_check(check_players))
        self._button(page, "Save", save, GREEN, 12).grid(row=9, column=0, columnspan=2, sticky="ew", pady=(10, 0))

    def open_army(self) -> None:
        self._army()

    def practise(self) -> None:
        self._army("--practice")

    def _army(self, *more: str) -> None:
        subprocess.Popen([str(AGENT / ".venv" / "Scripts" / "pythonw.exe"), "army_window.py", *more], cwd=ROOT / "army-window")

    def guide(self) -> None:
        webbrowser.open(GUIDE_URL)


def main() -> int:
    if "--check" in sys.argv:
        sys.stdout.reconfigure(encoding="utf-8")
        found = {title: run_check(check) for _key, title, check in CHECKS}
        for title, result in found.items():
            print(f"[{result.state}] {title}: {result.text}")
        return int(any(r.state == "bad" for r in found.values()))
    with contextlib.suppress(AttributeError, OSError):
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    SetupWindow().root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
