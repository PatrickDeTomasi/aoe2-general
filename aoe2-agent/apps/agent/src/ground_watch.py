"""Which building is needed once more because the ground around the first is used up.

Around the Town Center and the mill there is room for sixteen farms, and in a good game
it was taken at minute 6: the next farms went wherever ground was free. Woodcutters walk
farther with every tree they fell until a camp stands at the new edge of the forest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

# A look every so often, and this many that agree: a villager on a field hides it once.
_LOOK_GAP_SECONDS = 6.0
_LOOKS = 3
_MOST_LOOKS = 5
# Farms the game refused in a row that show there is no ground left, whatever the view says.
_REFUSED = 2


@dataclass(slots=True)
class GroundWatch:
    """What the views of the Town Center show, looked at every few seconds."""

    wanted: frozenset[str] = frozenset()
    _agreed: dict[str, int] = field(default_factory=dict)
    _standing: dict[str, int] = field(default_factory=dict)
    _next_look: float = 0.0
    _refused: dict[str, int] = field(default_factory=dict)

    def due(self, now: float) -> bool:
        return now >= self._next_look

    def placed(self, building: str, *, accepted: bool) -> bool:
        """Note whether the game took a place for what stands around `building`; whether
        one more `building` is wanted by now. With 800 wood in the bank farms were refused
        for ten minutes before a second mill was asked for (23 December)."""
        self._refused[building] = 0 if accepted else self._refused.get(building, 0) + 1
        if self._refused[building] < _REFUSED:
            return False
        self.wanted |= {building}
        return True

    def look(self, used_up: Collection[str], standing: Mapping[str, int], now: float) -> bool:
        """Note the buildings whose ground this view shows used up; whether `wanted` changed.

        One built since the last look is counted anew: it may have been all that was needed.
        """
        self._next_look = now + _LOOK_GAP_SECONDS
        wanted = before = self.wanted
        # One look that disagrees takes back one: the need for a camp was known at 14:46,
        # gone 20 s later, and nine cutters walked to the Town Center for minutes.
        agreed: dict[str, int] = {}
        for name in {*used_up, *self._agreed}:
            same = standing.get(name, 0) == self._standing.get(name, 0)
            before = before if same else before - {name}
            looks = self._agreed.get(name, 0) if same else 0
            looks = min(looks + 1, _MOST_LOOKS) if name in used_up else looks - 1
            if looks > 0:
                agreed[name] = looks
        self._agreed = agreed
        for name in [n for n in self._refused if standing.get(n, 0) > self._standing.get(n, 0)]:
            del self._refused[name]
        self._standing = dict(standing)
        self.wanted = frozenset(
            name for name, looks in self._agreed.items() if looks >= _LOOKS or name in before
        ) | {
            name for name, times in self._refused.items() if times >= _REFUSED
        }
        return self.wanted != wanted


__all__ = ["GroundWatch"]
