"""The own sheep that stand out of view, as dots on the minimap.

The scout finds sheep; they turn ours and stay where they are. A dot tells nothing about
what it is: the scout is told apart because it moves, and a place that turned out to be
no sheep is not looked at again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .minimap import ResourcePlace

# A dot this near, in map widths, is the same one: about a pixel and a half at 1080p.
_SAME_DOT = 0.007
# It stands still once it was there this long. The scout rides twice that far in a second.
_STILL_SECONDS = 3.0
# A dot not seen for this long is gone.
_GONE_SECONDS = 5.0
# Around a place already looked at, in map widths: a view shows about this much.
_LOOKED_AT = 0.06
# One look at the minimap takes about 40 ms: no more often than this.
_LOOK_SECONDS = 0.8
# Trips in one match.
_MOST_TRIPS = 4


@dataclass(slots=True)
class _Dot:
    place: tuple[float, float]  # Where it was first seen: one that moves leaves it.
    since: float
    seen: float


@dataclass
class FarSheep:
    """The dots out of view, how long each stands there, and the places looked at."""

    dots: list[_Dot] = field(default_factory=list)
    done: list[tuple[float, float]] = field(default_factory=list)
    trips: int = 0
    looked: float | None = None

    @property
    def over(self) -> bool:
        """Whether this match had all its trips."""
        return self.trips >= _MOST_TRIPS

    def look_due(self, at: float) -> bool:
        return self.looked is None or at - self.looked >= _LOOK_SECONDS

    def look(self, found: Sequence[ResourcePlace], at: float) -> None:
        """Take in one reading of the minimap."""
        self.looked = at
        for spot in found:
            known = next((d for d in self.dots if math.dist(d.place, spot.place) <= _SAME_DOT), None)
            if known is None:
                self.dots.append(_Dot(spot.place, at, at))
            else:
                known.seen = max(known.seen, at)
        self.dots = [d for d in self.dots if at - d.seen < _GONE_SECONDS]

    def waiting(self) -> bool:
        """Whether a dot stands still at a place not looked at yet."""
        return not self.over and any(self._new(d) for d in self.dots)

    def choose(self, found: Sequence[ResourcePlace]) -> ResourcePlace | None:
        """The first of the dots seen now that stands still and wasn't looked at."""
        still = [d.place for d in self.dots if self._new(d)]
        return next(
            (s for s in found if any(math.dist(s.place, p) <= _SAME_DOT for p in still)), None
        )

    def note_place(self, place: tuple[float, float]) -> None:
        """No trip there any more: it was made, or villagers work there."""
        self.done.append(place)

    def _new(self, dot: _Dot) -> bool:
        return dot.seen - dot.since >= _STILL_SECONDS and all(
            math.dist(dot.place, place) > _LOOKED_AT for place in self.done
        )


__all__ = ["FarSheep"]
