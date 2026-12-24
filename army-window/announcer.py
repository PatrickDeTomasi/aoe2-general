"""What the General shouts on his own, from two looks at the army's status.

Serious news comes first and in plain words, with the banter after it: dad must get the
facts even if he misses the joke. Everything here is plain code: no model, no waiting.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

BANTER_EVERY = 240.0  # seconds of quiet before a bit of trash talk
AGAIN = {"attack": 60.0, "housed": 180.0, "idle": 180.0, "touch": 40.0, "stale": 60.0}

LINES = {
    "attack": [
        "We're under attack! {who} at our base. I'm sending the boys. They picked the wrong house!",
        "Heads up, we're being attacked! {who} at our base. Time to send them home crying.",
        "Incoming! {who} at our base. Defending now. Come get some!",
    ],
    "attack_over": [
        "Attack's over, base is safe. Get wrecked!",
        "They're gone. Is that all they've got?",
        "All clear at home. Too easy.",
    ],
    "age": [
        "We've reached the {age}! Better toys for us, bad news for the noobs.",
        "{age}, baby! Now it gets spicy.",
    ],
    "ahead": [
        "We just took the lead on the scoreboard. Somebody screenshot that!",
        "We're winning on points! {name} is sweating now.",
    ],
    "behind": ["{name} has gone ahead of us on points. Enjoy it while it lasts, noob."],
    "housed": ["We're out of housing, so I can't train anybody until more houses go up. On it."],
    "idle": ["{n} of our villagers are standing around doing nothing. I'm finding them jobs."],
    "touch": [
        "Oi, is that you on the mouse? If you want to play, press the big button, or F9. Otherwise hands off and I'll keep smashing.",
        "I felt that mouse move! Want to drive? Hit the big button, or F9. If not, let go and I'll carry on.",
    ],
    "you_play": ["You've got the controls. Go show those noobs how it's done! Press F9 when you want me back."],
    "army_plays": ["I'm back on the sticks. Let's farm some noobs."],
    "paused": ["The game's paused. Perfect time for a snack."],
    "waiting": ["The game is waiting for a player to reconnect. Somebody's internet is a noob."],
    "out_of_sync": ["The game went out of sync. That's not us. It needs to be restored from the menu, and then I carry on."],
    "dropped": ["Serious one: we got dropped from the game. Get back in, then press start again."],
    "resumed": ["And we're back. Let's go!"],
    "won": ["We won! Get absolutely wrecked! G G, easy!"],
    "lost": ["We lost that one. They got lucky. Rematch!"],
    "stale": ["Something's wrong: I can't see the game. Is another window in front of it?"],
    "stopped": ["Serious one: I've stopped playing. {why}"],
    "banter": [
        "We are going to smash those noobs.",
        "They have no idea what's coming.",
        "Somebody tell the boys to uninstall.",
        "Skill issue on their side, I reckon.",
        "I've seen better bases built by goats.",
        "Your sons are about to get schooled by their old man.",
        "This is what peak performance looks like.",
        "Built different, commander. Built different.",
        "Free lunch over there. Shall we go and collect?",
        "Tell them I said good luck. They'll need it.",
    ],
}
SERIOUS = {"attack", "stopped", "dropped", "out_of_sync", "stale", "lost", "won", "touch", "you_play"}

WHY = {  # the agent's end reasons, for people
    "game_not_found": "The game closed. Open it, load the match, then press start.",
    "lost_focus": "Another window kept covering the game. Bring the game to the front, then press start.",
    "menu_open": "A menu is open in the game. Close it, then press start.",
    "victory": "We won!",
    "defeat": "We lost.",
    "window_closed": "The window was closed.",
    "essential_progress_unverified": "I got stuck. Press start and I'll have another go.",
    "error": "Something broke. Press start and I'll have another go.",
}


def why(reason: str | None) -> str:
    return WHY.get(reason or "", "Press start and I'll pick up where we are.")


@dataclass(frozen=True)
class Said:
    kind: str
    text: str

    @property
    def serious(self) -> bool:
        return self.kind in SERIOUS


def ranking(status: dict) -> list[dict]:
    """Everybody whose score could be read, the best first."""
    read = [p for p in status.get("scores") or [] if isinstance(p.get("score"), int)]
    return sorted(read, key=lambda p: -p["score"])


def us_and_them(status: dict) -> tuple[dict | None, dict | None]:
    """Our row and the best enemy's."""
    ranked = ranking(status)
    return tuple(next((p for p in ranked if p.get("side") == side), None) for side in ("own", "enemy"))


def people(status: dict) -> tuple[int, int] | None:
    now, _, room = str((status.get("hud") or {}).get("population") or "").partition("/")
    return (int(now), int(room)) if now.isdigit() and room.isdigit() else None


def _lead(status: dict) -> int:
    """1 ahead, -1 behind, 0 about even or unknown: a margin stops it flickering."""
    us, them = us_and_them(status)
    if us is None or them is None:
        return 0
    own, enemy = us["score"], them["score"]
    if abs(own - enemy) <= 0.05 * max(own, enemy, 1):
        return 0
    return 1 if own > enemy else -1


@dataclass
class Announcer:
    pick: random.Random = field(default_factory=random.Random)
    banter: bool = True
    _said_at: dict[str, float] = field(default_factory=dict)
    _last_line: dict[str, str] = field(default_factory=dict)
    _since: dict[str, float] = field(default_factory=dict)
    _lead: int = 0
    _quiet_from: float | None = None
    _alarmed: bool = False
    _safe_from: float | None = None

    def _say(self, kind: str, now: float, **facts: object) -> list[Said]:
        if now - self._said_at.get(kind, -1e9) < AGAIN.get(kind, 0):
            return []
        self._said_at[kind] = now
        lines = LINES[kind]
        fresh = [line for line in lines if line != self._last_line.get(kind)] or lines
        self._last_line[kind] = line = self.pick.choice(fresh)
        self._quiet_from = now
        return [Said(kind, line.format(**facts))]

    def _lasts(self, what: str, true: bool, now: float, seconds: float) -> bool:
        """Whether something has been so for a while, so that a blip isn't news."""
        if not true:
            self._since.pop(what, None)
            return False
        return now - self._since.setdefault(what, now) >= seconds

    def touched(self, now: float) -> list[Said]:
        """The player keeps moving the mouse while the army plays."""
        return self._say("touch", now)

    def look(self, before: dict, status: dict, now: float) -> list[Said]:
        """What to say now that `before` has become `status`, most important first."""
        if status.get("stopped"):
            if before.get("stopped"):
                return []
            reason = status["stopped"]
            kind = {"victory": "won", "defeat": "lost"}.get(reason, "stopped")
            return [] if reason == "window_closed" else self._say(kind, now, why=why(reason))
        match, was = status.get("match", "playing"), before.get("match", "playing")
        if match in ("starting", "stopped"):  # A clock that stands still says no reason yet.
            return []
        found: list[Said] = []
        if match != was and match in LINES:
            found += self._say(match, now)
        elif match == "playing" and was in ("paused", "waiting", "out_of_sync", "dropped"):
            found += self._say("resumed", now)
        found += self._attack(status, now)
        who, had = status.get("who_plays", "ai"), before.get("who_plays", "ai")
        if who != had and who == "player":
            found += self._say("you_play", now)
        elif who == "ai" and had != "ai" and self._since.pop("away", None) is not None:
            found += self._say("army_plays", now)
        if who == "player":
            self._since["away"] = now
        if match != "playing" or not status.get("hud"):
            return found
        if self._lasts("stale", now - (status.get("updated") or now) > 20 and who == "ai", now, 3):
            return found + self._say("stale", now)
        age, old = status.get("age"), before.get("age")
        if age and old and age != old and age != "Dark Age":
            found += self._say("age", now, age=age)
        lead = _lead(status)
        if lead and lead != self._lead:
            if self._lead:
                found += self._say("ahead" if lead > 0 else "behind", now, name=us_and_them(status)[1]["name"])
            self._lead = lead
        room = people(status)
        if self._lasts("housed", bool(room and room[0] >= room[1] < 200), now, 25):
            found += self._say("housed", now)
        idle = (status.get("hud") or {}).get("idle_count") or 0
        if self._lasts("idle", idle >= 6 and who == "ai", now, 30):
            found += self._say("idle", now, n=idle)
        if self._quiet_from is None:
            self._quiet_from = now
        if (
            self.banter and not found and who == "ai" and not self._alarmed
            and now - self._quiet_from >= BANTER_EVERY
        ):
            found += self._say("banter", now)
        return sorted(found, key=lambda said: not said.serious)

    def _attack(self, status: dict, now: float) -> list[Said]:
        if status.get("alarm"):
            self._alarmed, self._safe_from = True, None
            count = status.get("threats") or 0
            who = f"{count} enemy soldiers" if count > 1 else "Enemy soldiers"
            return self._say("attack", now, who=who)
        if not self._alarmed:
            return []
        # The alarm flickers while soldiers move in and out of sight.
        if self._safe_from is None:
            self._safe_from = now
        if now - self._safe_from < 10:
            return []
        self._alarmed, self._safe_from = False, None
        return self._say("attack_over", now)
