"""A ring of walls around the base, in straight lines along the map's tiles.

In every match of 23 December both enemies came together between 21:00 and 24:00, and
twenty soldiers met forty. Archers and militia can hardly harm a stone wall, and the 200
stone of the start had no other use. A wall is one drag of the mouse: the game leaves out
every tile that is taken, by a tree, a building or the wall that stands already. So a line
closes itself against what is in its way, and the same lines once more fill the gaps.

The ring is seen in four views, one for each corner, with the Town Center at the opposite
edge; at 1920x1080 one view shows ten tiles to each side of it, and the ring is wider.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Set as AbstractSet

    from .base_plan import Tile

Material = Literal["stone", "palisade"]
RADIUS = 13
# Lines from two views meet in the middle of a side; hills shift them by a tile or two.
_OVERLAP = 2
_LEAST_TILES = 3
STONE_PRICE, PALISADE_PRICE = 5, 3
GATE_TILES, GATE_PRICE = 4, 30  # Wood for one in a palisade.

CORNERS: tuple[Tile, ...] = ((-1, -1), (1, -1), (-1, 1), (1, 1))  # Top, right, left, bottom.


@dataclass(frozen=True, slots=True)
class Leg:
    """Half a side: from its middle to the corner, or back."""

    start: Tile
    end: Tile
    outward: Tile

    @property
    def tiles(self) -> list[tuple[int, int]]:
        (x0, y0), (x1, y1) = self.start, self.end
        steps = round(max(abs(x1 - x0), abs(y1 - y0)))
        return [
            (round(x0 + (x1 - x0) * i / steps), round(y0 + (y1 - y0) * i / steps))
            for i in range(steps + 1)
        ]

    def free(self, blocked: AbstractSet[tuple[int, int]]) -> int:
        """How many tiles are still to be paid, as far as the view tells."""
        return sum(tile not in blocked for tile in self.tiles)


def in_view(leg: Leg, seen: Callable[[tuple[int, int]], bool]) -> Leg | None:
    """The longest stretch of `leg` that can be clicked, or None if it is hardly any."""
    best: list[tuple[int, int]] = []
    run: list[tuple[int, int]] = []
    for tile in leg.tiles:
        run = [*run, tile] if seen(tile) else []
        best = max(best, run, key=len)
    if len(best) < _LEAST_TILES:
        return None
    return Leg(best[0], best[-1], leg.outward)


def opened(
    leg: Leg, held: AbstractSet[tuple[int, int]], blocked: AbstractSet[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Tiles of `leg` where a tree, a mine or a building closed the ring and now nothing does."""
    return [tile for tile in leg.tiles if tile in held and tile not in blocked]


def spots_on(leg: Leg, blocked: AbstractSet[tuple[int, int]]) -> list[tuple[int, int]]:
    """Up to three tiles along `leg` to send builders to, none with a tree on it: they would
    fell it and never go on to the wall."""
    tiles = [tile for tile in leg.tiles if tile not in blocked]
    if not tiles:
        return []
    return list(dict.fromkeys(tiles[len(tiles) * part // 4] for part in (1, 2, 3)))


def gate_at(leg: Leg, blocked: AbstractSet[tuple[int, int]]) -> Tile | None:
    """The middle of the longest free stretch of `leg`, if a gate of four tiles fits there.

    Without gates the ring shut the cutters out: 28 of them walked around it at 23:00 and
    brought 0.08 wood a second each, not 0.30 (match PP)."""
    best: list[tuple[int, int]] = []
    run: list[tuple[int, int]] = []
    for tile in leg.tiles:
        run = [] if tile in blocked else [*run, tile]
        best = max(best, run, key=len)
    if len(best) < GATE_TILES + 1:
        return None
    (x0, y0), (x1, y1) = best[0], best[-1]
    return (x0 + x1) / 2, (y0 + y1) / 2


def legs_at(corner: Tile) -> tuple[Leg, Leg]:
    """The two half sides that meet in `corner`, in one line around it."""
    a, b = corner
    edge = (a * RADIUS, b * RADIUS)
    return (
        Leg((-a * _OVERLAP, b * RADIUS), edge, (0, b)),
        Leg(edge, (a * RADIUS, -b * _OVERLAP), (a, 0)),
    )


def corners_from(enemy: Tile | None) -> list[Tile]:
    """The corners, the one towards the enemy first."""
    if enemy is None:
        return list(CORNERS)
    return sorted(CORNERS, key=lambda c: -(c[0] * enemy[0] + c[1] * enemy[1]))


def material(leg: Leg, enemy: Tile | None, free: int, stone: int, wood: int) -> Material | None:
    """Stone where the enemy comes from, while it lasts; palisades elsewhere."""
    faces = enemy is None or leg.outward[0] * enemy[0] + leg.outward[1] * enemy[1] > 0
    if faces and stone >= free * STONE_PRICE:
        return "stone"
    if wood >= free * PALISADE_PRICE:
        return "palisade"
    return "stone" if stone >= free * STONE_PRICE else None


__all__ = [
    "CORNERS", "GATE_PRICE", "GATE_TILES", "PALISADE_PRICE", "RADIUS", "STONE_PRICE", "Leg", "Material", "corners_from",
    "gate_at",
    "in_view", "legs_at", "material",
]
