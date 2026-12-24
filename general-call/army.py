"""What the General can do: give an order, read the battle, hear the new plan, start the army, and
pass the mouse and keyboard to the commander and back.

    army.py report | order "attack red" | plan | start | commander-plays | army-plays

Standard library only, so it answers in under a second as a command (Antigravity runs it that way).
army_tools.py offers the same to Claude as an MCP server. It talks to aoe2-agent on this PC only
(POST /order, POST /control, GET /status), or to practice_game.py for a rehearsal.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WINDOW = Path(__file__).resolve().parent.parent / "army-window"
RUNNING, START = WINDOW / "running.json", WINDOW / "start.now"
CONFIG = Path(__file__).resolve().parent / "players.json"  # Written by the setup window.
COLOURS = {1: "blue", 2: "red", 3: "green", 4: "yellow", 5: "cyan", 6: "purple", 7: "grey", 8: "orange"}
OFFLINE = ("The army isn't playing: its program isn't running. Nothing was sent. If the match is open, start the "
           "army yourself, now, then tell him.")
STALE_SECONDS = 30
STOPPED = {
    "paused": "The game is paused.",
    "waiting": "The game is waiting for a player to reconnect.",
    "out_of_sync": "The game went out of sync and is waiting to be restored.",
    "dropped": "We were dropped from the game.",
    "won": "We won!",
    "lost": "We lost.",
}

_last_order = 0.0


def _url() -> str:
    """Where the army listens. The army window writes down which port it got."""
    if fixed := os.environ.get("AOE2_AGENT_URL"):
        return fixed
    try:
        port = json.loads(RUNNING.read_text(encoding="utf-8"))["port"]
    except (OSError, ValueError, KeyError, TypeError):
        return "http://127.0.0.1:8765"
    if port is None:  # The window is open, but its army hasn't started: don't ask some other program.
        raise ConnectionError("the army has not started")
    return f"http://127.0.0.1:{port}"


def _call(path: str, body: dict | None = None, timeout: float = 3) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(_url() + path, data=data), timeout=timeout) as resp:
        return json.loads(resp.read())


def _players() -> dict[str, str]:
    """Name -> colour, from players.json."""
    try:
        listed = json.loads(CONFIG.read_text(encoding="utf-8")).get("players") or {}
        return {name.lower(): COLOURS[int(n)] for name, n in listed.items() if int(n) in COLOURS}
    except (OSError, ValueError):
        return {}


def with_colours(text: str) -> str:
    """The army knows players by colour: "attack Alex" -> "attack red (Alex)"."""
    names = _players()
    if not names:
        return text
    pattern = r"\b(" + "|".join(map(re.escape, names)) + r")\b"
    return re.sub(pattern, lambda m: f"{names[m[0].lower()]} ({m[0]})", text, flags=re.I)


def urgent(st: dict) -> list[str]:
    """What he must hear before anything else."""
    found = []
    if st.get("stopped"):
        found.append("URGENT: the army has stopped playing. The army window says why; press Start there.")
    if st.get("alarm"):
        count = st.get("threats") or 0
        found.append("URGENT: WE ARE UNDER ATTACK" + (f" by {count} enemy soldiers in view" if count > 1 else "")
                     + (f" ({st['attack']})" if st.get("attack") else "") + ". The army defends by itself.")
    if (match := st.get("match", "playing")) not in ("playing", "starting"):
        found.append("URGENT: " + STOPPED.get(match, "The game has stopped."))
    if st.get("touching") and st.get("who_plays", "ai") == "ai":
        found.append("The commander is touching the mouse, so the army holds still. Ask whether he wants to play himself.")
    return found


def _news() -> str:
    try:
        return "".join("\n" + line for line in urgent(_call("/status")))
    except (OSError, ValueError):
        return ""


def describe(st: dict) -> str:
    lines = urgent(st)
    if st.get("match") == "starting":
        lines.append("The army is still getting ready.")
    playing = st.get("who_plays", "ai") != "ai"
    if playing:
        lines.append("The commander has the mouse and keyboard; the army only watches.")
    updated = st.get("updated")
    if updated and time.time() - updated > STALE_SECONDS and playing:
        lines.append(f"This is {int(time.time() - updated)} seconds old: another window may cover the game.")
    elif updated and time.time() - updated > STALE_SECONDS:
        lines.append(f"Warning: this is {int(time.time() - updated)} seconds old; the army may be stuck.")
    hud = {k: v for k, v in (st.get("hud") or {}).items() if v not in (None, "")}
    if st.get("age"):
        hud = {"age": st["age"]} | hud
    if st.get("clock_seconds") is not None:
        hud["minutes played"] = st["clock_seconds"] // 60
    if hud:
        lines.append("Now: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in hud.items()))
    goals = st.get("goals") or []
    if goals:
        lines.append("Working on, most important first: " + "; ".join(
            f"{g['name']} ({round(100 * float(g.get('progress') or 0))}% done)" for g in goals[:5]))
    if st.get("completed"):
        lines.append("Recently finished: " + "; ".join(st["completed"]))
    if st.get("orders"):
        lines.append("Standing orders from the commander: " + "; ".join(st["orders"]))
    if st.get("scores"):
        side = {"own": "the commander", "ally": "our ally", "enemy": "enemy"}
        lines.append("Scores, best first: " + "; ".join(
            f"{p['name']} ({side.get(p['side'], p['side'])}, {p['color']}) {p['score']}"
            + (f", plays the {p['civilization']}" if p.get("civilization") else "")
            + (f", in the {p['age']}" if p.get("age") else "")
            for p in sorted(st["scores"], key=lambda p: -p["score"])))
    if names := _players():
        lines.append("Players: " + ", ".join(f"{n.title()} is {c}" for n, c in names.items()))
    return "\n".join(lines) or "The army is there but has nothing to report yet."


def _window_open() -> bool:
    try:
        pid = int(json.loads(RUNNING.read_text(encoding="utf-8"))["window"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, check=False)
    return "python" in listed.stdout.lower()


def start_army() -> str:
    """Start the army (the AI that plays his civilisation), or start it again after a crash. The match must be open."""
    if _window_open():
        try:
            if not _call("/status").get("stopped"):
                return "The army is already playing."
        except (OSError, ValueError):
            pass
        START.write_text("", encoding="utf-8")
    else:
        # Through Explorer, so the window belongs to the desktop: the app that runs this command
        # may close everything the command started as soon as it is done.
        START.write_text("", encoding="utf-8")
        subprocess.Popen(["explorer.exe", str(WINDOW.parent / "Start the army.bat")],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        end = time.time() + 12
        while not _window_open():
            if time.time() > end:
                return "The army window could not be opened from here. Ask him to double-click 'Start the army'; it starts by itself then."
            time.sleep(0.5)
    return "The army is starting. It takes up to half a minute to get ready; check battle_report then."


def give_order(order: str) -> str:
    """Tell the army what the commander wants, as one clear instruction in plain words."""
    global _last_order
    sent_at = time.time()
    try:
        reply = _call("/order", {"text": with_colours(order)})
    except (OSError, ValueError):
        return OFFLINE
    if not reply.get("ok"):
        return "The army did not accept that order."
    _last_order = sent_at
    if reply.get("who_plays", "ai") != "ai":
        return "Order noted. The commander is playing himself, so it starts once the army takes over again."
    return "Order received. The army changes its plan in 10 to 20 seconds." + _news()


def battle_report() -> str:
    """What is happening in the game right now: resources, age, plan, whether we're under attack."""
    try:
        return describe(_call("/status"))
    except (OSError, ValueError):
        return OFFLINE


def new_plan() -> str:
    """Wait (up to 25 seconds) for the plan that includes the latest order, then return it."""
    end = time.time() + 25
    while True:
        try:
            st = _call("/status")
        except (OSError, ValueError):
            return OFFLINE
        if (st.get("orders_planned_at") or 0) >= _last_order:
            return describe(st)
        if time.time() >= end:
            return "The army is still working the order into its plan.\n" + describe(st)
        time.sleep(1)


def _pass_controls(who: str, done: str) -> str:
    try:
        reply = _call("/control", {"who": who}, timeout=50)
    except (OSError, ValueError):
        return OFFLINE
    if reply.get("ok"):
        return done
    return f"That did not work: {reply.get('problem') or 'it is taking too long'}. Now playing: {reply.get('who')}."


def commander_plays() -> str:
    """Give the commander the mouse and keyboard: the army stops acting and only watches."""
    return _pass_controls("player", "Done. The commander has the mouse and keyboard, and the army only watches.")


def army_plays() -> str:
    """The army takes over again from however the commander left the game (5 to 15 seconds)."""
    return _pass_controls("ai", "Done. The army is playing again and plans from how things are now.")


COMMANDS = {"report": battle_report, "plan": new_plan, "start": start_army,
            "commander-plays": commander_plays, "army-plays": army_plays}


def main(words: list[str]) -> str:
    if words[:1] == ["order"] and len(words) > 1:
        return give_order(" ".join(words[1:]))
    if len(words) == 1 and words[0] in COMMANDS:
        return COMMANDS[words[0]]()
    return "Use one of: order \"what he wants\", " + ", ".join(COMMANDS)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(main(sys.argv[1:]))
