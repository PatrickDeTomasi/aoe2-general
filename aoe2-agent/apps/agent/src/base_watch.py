"""Whether the own base is under attack, from several cheap signs.

The detector knows few soldiers: while a base of 117 people was destroyed on 22 December
it named three enemy soldiers in 1449 views, and the alarm stayed silent. These signs were
there all along: villagers died within seconds, the game wrote that an enemy attacks, and
a little of his colour stood among the own buildings on the minimap. That warning and dead
soldiers also come from an attack of our own, so they count only with a sign of home.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from .players import PlayerGroup, own_base, raid

if TYPE_CHECKING:
    from .players import EnemyColor

# How far back a fall in numbers is looked for, in seconds.
_WINDOW: Final = 15.0
# Villagers die at home. Only a fall in steps counts: an 8 read as a 0 is one jump
# (38 -> 30, seen in two games).
_VILLAGERS_LOST = 3
_LEAST_STEPS = 2
# So many are enough while an enemy stands near: three horsemen killed eleven of 25 in two
# minutes, and three were dead before anybody was told (24 December).
_LOST_TO_A_NEIGHBOUR = 2
_NEIGHBOUR_SECONDS = 10.0
_PEOPLE_LOST = 3
# Longer than this after the army was sent out, dead soldiers died at home.
_ARMY_AWAY_SECONDS = 180.0
# How long a warning counts after the last frame that showed it.
_WARNING_SECONDS = 5.0
# Map widths from the base's middle within which an enemy is near. The raiders of
# 22 December stood at 0.10 to 0.27 of it, the enemies' own bases at 0.5 and more.
_NEAR_BASE = 0.3
# A troop this near is on its way. On 489 pictures of 22 December one of 24 pixels or more
# stood within it three times, all of them minutes after an attack.
_ON_THE_WAY = 0.4
# Unseen this long, the next one counts as another troop.
_FORGET_TROOP_SECONDS = 20.0
# An alarm stays this long after its last sign, so that orders are not given and taken back.
_HOLD_SECONDS = 12.0
# Enemies seen in the base are taken to be there this long after the last look that showed
# them. Their colour alone counts until this long after the last sign of a fight: a tower
# of theirs may stand there for the rest of the game.
_STAND_SECONDS = 8.0
_COLOUR_COUNTS_SECONDS = 90.0


@dataclass(slots=True)
class _Count:
    """One number's readings over the last seconds."""

    readings: deque[tuple[float, int]] = field(default_factory=deque)

    def note(self, now: float, value: int) -> None:
        self.readings.append((now, value))
        while now - self.readings[0][0] > _WINDOW:
            self.readings.popleft()

    def lost(self, now: float) -> int:
        """How many went in the window, in steps; 0 when the numbers don't show that."""
        values = [value for at, value in self.readings if now - at <= _WINDOW]
        if len(values) < 3:
            return 0
        # The highest number read twice: one reading alone may be wrong. The same goes
        # for the numbers now.
        start = max((v for v in values if values.count(v) >= 2), default=max(values[:-2]))
        end = max(values[-2:])
        # Only what came after it: 37 villagers, then 38, misread as 30, are no two steps.
        last = max((n for n, value in enumerate(values) if value >= start), default=0)
        steps = set(values[last + 1 :])
        return start - end if len(steps) >= _LEAST_STEPS else 0


@dataclass(slots=True)
class BaseWatch:
    """The signs of an attack on the base, and the alarm they add up to."""

    villagers: _Count = field(default_factory=_Count)
    people: _Count = field(default_factory=_Count)
    attacker: EnemyColor | None = None
    # No attack is known yet: long ago, on a clock that may start near zero.
    warned_time: float = -1e9
    signed_time: float = -1e9
    reason: str = ""
    troop_seen: float = -1e9
    # When enemies were last seen in the base, not only signs of them.
    seen_in_base: float = -1e9
    # The same for a troop, large enough to be one on the minimap.
    troop_in_base: float = -1e9
    # When any enemy colour, a lone rider too, last showed near the base.
    near_seen: float = -1e9

    def note_counts(self, now: float, villagers: int | None, people: int | None) -> None:
        if villagers is not None:
            self.villagers.note(now, villagers)
        if people is not None:
            self.people.note(now, people)

    def note_warning(self, now: float, color: EnemyColor) -> None:
        self.attacker = color
        self.warned_time = now

    def troop_comes(
        self, now: float, groups: tuple[PlayerGroup, ...], min_area: float
    ) -> PlayerGroup | None:
        """An enemy troop on its way to the base, once when it is first seen.

        Only recorded for now: how long before an attack one shows is not known yet.
        """
        base = own_base(groups)
        if base is None:
            return None
        if raid(groups, min_area) is not None:
            self.seen_in_base = self.troop_in_base = now
        near = [
            g for g in groups
            if g.is_enemy and g.area >= min_area and base.distance_to(g) <= _ON_THE_WAY
        ]
        if not near:
            return None
        new = now - self.troop_seen > _FORGET_TROOP_SECONDS
        self.troop_seen = now
        return min(near, key=base.distance_to) if new else None

    def villagers_dying(self, now: float) -> bool:
        """Whether villagers were lost, and the population says so too: "52 villagers lost"
        was once a misread count, and called an attack home."""
        lost = self.villagers.lost(now)
        confirmed = len(self.people.readings) < 3 or self.people.lost(now) * 2 >= lost
        near = now - self.near_seen <= _NEIGHBOUR_SECONDS
        return lost >= (_LOST_TO_A_NEIGHBOUR if near else _VILLAGERS_LOST) and confirmed

    def many_dying(self, now: float) -> bool:
        """Whether so many villagers died within seconds that no wall can be closed."""
        return self.villagers_dying(now) and self.villagers.lost(now) >= _VILLAGERS_LOST

    def look(
        self, now: float, groups: tuple[PlayerGroup, ...], army_sent_at: float | None
    ) -> bool:
        """Whether the base is attacked now, or was a moment ago."""
        if near_base(groups) is not None:
            self.near_seen = now
        if reason := self._sign(now, groups, army_sent_at):
            self.signed_time, self.reason = now, reason
        return self.active(now)

    def active(self, now: float) -> bool:
        return now - self.signed_time <= _HOLD_SECONDS

    def enemies_stand(self, now: float) -> bool:
        """Whether enemies are in the base, as far as the last seconds show."""
        in_sight = now - self.seen_in_base <= _STAND_SECONDS
        return self.active(now) or (
            in_sight and now - self.signed_time <= _COLOUR_COUNTS_SECONDS
        )

    def raided(self, now: float) -> bool:
        """Whether a troop is in the base right now: seen there, and the game says that it
        attacks. Two scouts are none: the bell for them stopped 27 villagers for 40 s."""
        return self.active(now) and now - self.troop_in_base <= _WARNING_SECONDS

    def _sign(
        self, now: float, groups: tuple[PlayerGroup, ...], army_sent_at: float | None
    ) -> str:
        if self.villagers_dying(now):
            return f"{self.villagers.lost(now)} villagers lost"
        if now - self.warned_time > _WARNING_SECONDS:
            return ""
        if near_base(groups) is not None:
            self.seen_in_base = now
            return f"attacked by {self.attacker}, who stands near the base"
        army_away = army_sent_at is not None and now - army_sent_at < _ARMY_AWAY_SECONDS
        if not army_away and self.people.lost(now) >= _PEOPLE_LOST:
            return f"attacked by {self.attacker}, {self.people.lost(now)} people lost"
        return ""


def near_base(groups: tuple[PlayerGroup, ...]) -> PlayerGroup | None:
    """The enemy group nearest to the middle of the own base, if one is near it."""
    base = own_base(groups)
    if base is None:
        return None
    near = [g for g in groups if g.is_enemy and base.distance_to(g) <= _NEAR_BASE]
    return min(near, key=base.distance_to, default=None)


__all__ = ["BaseWatch", "near_base"]
