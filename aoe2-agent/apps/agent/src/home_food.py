"""The sheep and berries at the Town Center, remembered while the view is elsewhere.

The build order asked only what was in view: with the camera at the forest the sheep
counted as eaten, and farms were paid for with 8 to 11 villagers (22 December).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import structlog

from .entity_utils import GATHER_CLASSES_BY_KIND

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

Box = tuple[float, float, float, float]
log = structlog.stdlib.get_logger()

_BERRIES = frozenset({"berry_bush"})
FREE_FOOD = GATHER_CLASSES_BY_KIND["food"] | {"turkey"}
# The Town Center must stand in this middle part of the view, or its food may lie outside.
_MIDDLE = (0.25, 0.75)
# Food is gone after this many looks in a row without any, over at least this long: the
# detector misses a sheep now and then.
_EMPTY_LOOKS = 3
_EMPTY_SECONDS = 8.0
# Faint bushes were forgotten 12 s after they were found, and the camp came first again.
_NO_BERRIES_SECONDS = 30.0
# A view with much less forest than the last missed a part of it, unless it stays so.
_MUCH_LESS = 0.6
_FOREST_SECONDS = 40.0
# Animals this near the Town Center's middle, in widths of it, are being eaten there. One
# lasts its eaters a minute, while the detector misses it under them.
_HERD_REACH = 0.8
_HERD_SECONDS = 30.0
_HERD = frozenset({"sheep", "goose", "goat", "cow", "buffalo", "turkey"})
_TREES = GATHER_CLASSES_BY_KIND["wood"]


@dataclass
class HomeFood:
    """What free food the Town Center's view showed. `kinds` is None before the first look
    and empty once it is eaten."""

    kinds: frozenset[str] | None = None
    capture: int | None = None
    empty_looks: int = 0
    empty_since: float = 0.0
    # The boxes of the bushes when last seen, from the middle of the Town Center.
    bushes: tuple[Box, ...] = ()
    trees: tuple[Box, ...] = ()  # The same for the trees around.
    trees_at: float = 0.0
    # Where the herd at the Town Center was last seen, from its middle.
    herd: tuple[tuple[float, float], ...] = ()
    herd_at: float = 0.0

    def herd_spot(self, now: float) -> tuple[float, float] | None:
        """Where an animal lay at the Town Center a moment ago, from its middle: three
        buffalo lay there, and four orders in three minutes found no food (25 December)."""
        return self.herd[0] if self.herd and now - self.herd_at <= _HERD_SECONDS else None

    def look(
        self, entities: Sequence[Mapping[str, object]], size: tuple[int, int],
        capture: int | None, now: float,
    ) -> None:
        """Take in one view, if the Town Center stands in the middle of it."""
        if capture is not None and capture == self.capture:
            return
        home = next(
            (e for e in entities if e.get("class") == "town_center" and _central(e, size)), None
        )
        if home is None:
            return
        self.capture = capture
        found = FREE_FOOD & {str(e.get("class", "")) for e in entities}
        trees = _boxes_from(home, entities, _TREES)
        if not less_forest(trees, self.trees) or now - self.trees_at >= _FOREST_SECONDS:
            self.trees, self.trees_at = trees, now
        if herd := _herd_at(home, entities):
            self.herd, self.herd_at = herd, now
        if bushes := _boxes_from(home, entities, _BERRIES):
            self.bushes = bushes
        if found:
            # Bushes at the edge of the view are missed in every other look: once seen they
            # stay known, or the camp is built before their mill (23 December).
            found |= _BERRIES & (self.kinds or frozenset())
            if found != self.kinds:
                log.info("home_food", kinds=sorted(found))
            self.kinds, self.empty_looks = found, 0
            return
        if self.empty_looks == 0:
            self.empty_since = now
        self.empty_looks += 1
        patience = _NO_BERRIES_SECONDS if _BERRIES & (self.kinds or frozenset()) else _EMPTY_SECONDS
        if self.empty_looks >= _EMPTY_LOOKS and now - self.empty_since >= patience:
            self.kinds, self.bushes = frozenset(), ()


def less_forest(seen: Sequence[Box], known: Sequence[Box]) -> bool:
    """Whether a view shows much less forest than is known. One that had missed it all but
    for a single tree put the camp at that tree, and wood came at half speed (23 December)."""

    def area(boxes: Sequence[Box]) -> float:
        return sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)

    return area(seen) < _MUCH_LESS * area(known)


def _boxes_from(
    home: Mapping[str, object], entities: Sequence[Mapping[str, object]], classes: frozenset[str]
) -> tuple[Box, ...]:
    x, y = cast("tuple[float, float]", home["center"])
    boxes = (e.get("bbox") for e in entities if e.get("class") in classes)
    found = [cast("Box", tuple(box)) for box in boxes if isinstance(box, (tuple, list))]
    return tuple((x0 - x, y0 - y, x1 - x, y1 - y) for x0, y0, x1, y1 in found)


def _herd_at(
    home: Mapping[str, object], entities: Sequence[Mapping[str, object]]
) -> tuple[tuple[float, float], ...]:
    """The middles of the herd animals at the Town Center, the nearest first."""
    box = home.get("bbox")
    if not isinstance(box, (tuple, list)):
        return ()
    reach = _HERD_REACH * (float(box[2]) - float(box[0]))
    middles = (((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in _boxes_from(home, entities, _HERD))
    return tuple(sorted((m for m in middles if math.hypot(*m) <= reach), key=lambda m: math.hypot(*m)))


def town_center_in_the_middle(
    entities: Sequence[Mapping[str, object]], size: tuple[int, int]
) -> bool:
    """Whether this view shows the town around its Town Center."""
    return any(e.get("class") == "town_center" and _central(e, size) for e in entities)


def _central(entity: Mapping[str, object], size: tuple[int, int]) -> bool:
    center = entity.get("center")
    if not isinstance(center, (tuple, list)) or len(center) != 2:
        return False
    return all(
        _MIDDLE[0] * side <= float(at) <= _MIDDLE[1] * side
        for at, side in zip(center, size, strict=True)
    )


__all__ = ["FREE_FOOD", "HomeFood", "less_forest", "town_center_in_the_middle"]
