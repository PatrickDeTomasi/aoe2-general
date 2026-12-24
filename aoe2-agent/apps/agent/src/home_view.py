"""The view of the Town Center, remembered.

The "Go to Town Center" key puts the camera on the same spot every time. What stands there
hardly changes in a minute, and the game's own preview judges each place for a building. So
an order at home needs no new detection: in the match of 24 December 38 farm and 18 house
orders waited 190 s for views of a town the agent had seen moments before.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .camera_motion import MOBILE_CLASSES
from .home_food import town_center_in_the_middle

if TYPE_CHECKING:
    from collections.abc import Sequence

_SERVES_SECONDS = 75.0


@dataclass
class HomeView:
    """What stands around the only Town Center, as last seen from above it."""

    camera: int = -1  # The camera revision the "Go to" key left.
    still: list[dict] = field(default_factory=list)
    seen_at: float = float("-inf")

    def look(self, entities: Sequence[dict], camera: int, size: tuple[int, int], now: float) -> None:
        """Keep what doesn't move, if this is that view."""
        if camera != self.camera or not town_center_in_the_middle(entities, size):
            return
        if any(e.get("camera_revision", camera) != camera for e in entities):
            return
        self.still = [dict(e) for e in entities if e.get("class") not in MOBILE_CLASSES]
        self.seen_at = now

    def serves(self, now: float) -> bool:
        return bool(self.still) and now - self.seen_at <= _SERVES_SECONDS

    def recalled(self, camera: int, now: float) -> list[dict]:
        """The remembered view as one of now, empty when it is too old."""
        if camera != self.camera or not self.serves(now):
            return []
        taken = time.monotonic()
        return [{**e, "captured_at": taken, "camera_revision": camera} for e in self.still]


__all__ = ["HomeView"]
