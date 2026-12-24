"""Farms that stand without a farmer.

After a raid the farms of the dead stood empty: 14 around the Town Center with four
farmers, while new ones were paid for and 19 villagers cut wood (23 December).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .entity_snapshot import EntitySnapshot, snapshot_entities
from .home_food import town_center_in_the_middle

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# Ground misread as a farm once stranded a villager, so a farm must be seen well.
_SURE_FARM = 0.55
_SURE_VILLAGER = 0.25
# A farmer at the edge of the field still works it; the box's diamond is a little small.
_FIELD = 1.1
# A farmer's feet, as a share of the box's height from the top.
_FEET = 0.85
# The view of the Town Center tells the empty farms for this long.
_KNOWN_SECONDS = 45.0


def empty_farms(entities: Sequence[object], farmers: int | None) -> list[EntitySnapshot]:
    """The farms in view nobody works, the surest first.

    A farmer carrying food home leaves the field for a moment. So no more are returned
    than there are farms in view beyond the farmers the HUD counts. As many are returned
    also when people stand on them: after the bell ten crossed the fields, two of nine
    empty farms looked empty, and the town starved (24 December).
    """
    if farmers is None:
        return []
    scene = snapshot_entities(list(entities))
    farms = [
        e for e in scene if e.class_name == "farm" and e.bbox and e.confidence >= _SURE_FARM
    ]
    feet = [
        ((e.bbox[0] + e.bbox[2]) / 2, e.bbox[1] + (e.bbox[3] - e.bbox[1]) * _FEET)
        for e in scene
        if e.class_name == "villager" and e.bbox and e.confidence >= _SURE_VILLAGER
    ]
    spare = max(len(farms) - farmers, 0)
    return sorted(
        farms, key=lambda farm: (any(_on_field(farm, spot) for spot in feet), -farm.confidence)
    )[:spare]


# Half a farm's box, as shares of the Town Center's width: three tiles where that has 3.9.
_HALF_FARM = (0.39, 0.195)
# A box this much wider than one farm covers several.
_SEVERAL = 1.4


def with_known_farms(
    entities: Sequence[dict], offsets: Sequence[tuple[int, int]], size: tuple[int, int]
) -> list[dict]:
    """This view with every farm paid for in its place beside the Town Center.

    Farms side by side look like one field: of thirteen two or three were seen, idle
    villagers found "no food in reach" beside eight empty ones, and five farmed for 45
    villagers with 1,400 gold unspent (24 December).
    """
    home = max(
        (e for e in entities if e.get("class") == "town_center" and e.get("bbox")),
        key=lambda e: e.get("confidence") or 0.0, default=None,
    )
    if home is None or not offsets:
        return list(entities)
    x0, _y0, x1, _y1 = home["bbox"]
    across, down = (_HALF_FARM[0] * (x1 - x0), _HALF_FARM[1] * (x1 - x0))
    x, y = home["center"]
    known = [
        (x + dx, y + dy) for dx, dy in offsets
        if 0 < x + dx < size[0] and 0 < y + dy < size[1]
    ]

    def replaced(entity: dict) -> bool:
        if entity.get("class") != "farm" or not (box := entity.get("bbox")):
            return False
        a, b = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if any(abs(a - i) / across + abs(b - j) / down < 1 for i, j in known):
            return True
        inside = sum(box[0] < i < box[2] and box[1] < j < box[3] for i, j in known)
        return inside >= 1 and box[2] - box[0] > _SEVERAL * 2 * across

    fields = [
        {
            **home, "id": f"known_farm_{number}", "class": "farm", "raw_class_name": "farm",
            "class_agreement": None, "center": (i, j), "confidence": 0.9,
            "bbox": [i - across, j - down, i + across, j + down],
        }
        for number, (i, j) in enumerate(known)
    ]
    return [e for e in entities if not replaced(e)] + fields


def _on_field(farm: EntitySnapshot, spot: tuple[float, float]) -> bool:
    assert farm.bbox is not None
    x0, y0, x1, y1 = farm.bbox
    across, down = (x1 - x0) / 2, (y1 - y0) / 2
    off = abs(spot[0] - (x0 + x1) / 2) / max(across, 1) + abs(spot[1] - (y0 + y1) / 2) / max(down, 1)
    return off <= _FIELD


@dataclass
class FarmWatch:
    """How many farms stood empty when the Town Center was last in view."""

    empty: int = 0
    standing: int = 0  # The most farms one view showed lately.
    at: float = 0.0
    capture: int | None = None
    standing_at: float = 0.0

    def look(
        self, entities: Sequence[Mapping[str, object]], size: tuple[int, int],
        capture: int | None, farmers: int | None, now: float,
    ) -> None:
        """Take in one view, if the Town Center stands in the middle of it."""
        if capture is not None and capture == self.capture:
            return
        if not town_center_in_the_middle(entities, size):
            return
        self.capture, self.at = capture, now
        self.empty = len(empty_farms(entities, farmers))
        seen = len(empty_farms([e for e in entities if e.get("class") == "farm"], 0))
        if seen >= self.standing or now - self.standing_at > _KNOWN_SECONDS:
            self.standing, self.standing_at = seen, now

    def known(self, now: float) -> int:
        """The empty farms, or 0 when the last look is too old."""
        return self.empty if now - self.at <= _KNOWN_SECONDS else 0


__all__ = ["FarmWatch", "empty_farms", "with_known_farms"]
