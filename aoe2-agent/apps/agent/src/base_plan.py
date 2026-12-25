"""Where each building of the base goes: a plan on the map's own tiles.

Buildings stood wherever ground was free, on the best places for farms too. As good
players build: farms edge to edge around the Town Center and then around mills, that
ground kept free of all else; camps touching what they serve; houses and military
buildings side by side as a wall towards the enemy; the rest behind the Town Center.

Tiles are counted from the Town Center's middle, x to the lower right and y to the lower
left, as on the minimap. The plan is made anew from every view, in a few milliseconds:
so it always knows the obstacles found since, and what the last age added.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from functools import cached_property
from itertools import product
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .entity_snapshot import Box

Tile = tuple[float, float]

# The detected box of a Town Center is a little narrower than its four tiles. Measured
# on 46 screenshots: farms, three tiles wide, are 145 pixels high beside a box of 368.
_BOX_TILES = 3.85
# How far, in tile widths, the middle of its ground lies above the box's lower edge: the
# outline of a selected one showed 0.63 to 0.81 on 12 pictures. With 1.0 the plan lay a
# third of a tile off, and farms had gaps between them or were refused.
_MIDDLE_ABOVE_EDGE = 0.76
# Farms around a building of four tiles and of two: first the four that touch it, turned
# so that they fit together, then those at the corners.
_AROUND_TOWN_CENTER: tuple[Tile, ...] = (
    (-0.5, 3.5), (3.5, 0.5), (0.5, -3.5), (-3.5, -0.5),
    (3.5, 3.5), (-3.5, 3.5), (-3.5, -3.5), (3.5, -3.5),
)
_AROUND_MILL: tuple[Tile, ...] = (
    (2.5, 0.5), (-0.5, 2.5), (-2.5, -0.5), (0.5, -2.5),
    (2.5, 3.5), (-3.5, 2.5), (-2.5, -3.5), (3.5, -2.5),
)
_FARM = 3
# Farms reach this far from the middle of the building they belong to.
_FARM_REACH = 5
# Farmers walk at most so far when no field beside a drop-off is left.
_SPARE_REACH = 8
_MILL_DISTANCES = (10, 11, 12, 13)
# Beyond the walls once no ground inside is left, for a mill with room for more farms.
_MILL_OUTSIDE = (14, 15, 16, 17, 18, 19, 20)
_LEAST_FIELDS, _LEAST_FIELDS_OUTSIDE = 4, 6
_OUTSIDE_COST = 20.0
_WALL_RADIUS = 10.5
# The ring of walls (walls.py) stands at 13.
_WALL_NEAREST, _WALL_FARTHEST = 7.0, 12.0
# The wall spans this much to each side of the enemy's direction, with a way out.
_WALL_HALF_ANGLE = math.radians(75)
_EXIT_HALF_WIDTH = 1.0
# The raid came in where the cutters of a camp outside had kept the ring open (23 December).
_BEYOND_WALLS_COST = 8.0
# How far camps look for what they serve, in tiles beyond their edge.
_CAMP_REACH = 3
# A villager this near a tree cuts wood, and beyond the second distance from every camp he
# walks for most of the time. With one camp good and one four tiles off behind the houses 21
# cutters brought half the wood (23 December); so many of them are worth another camp.
_AT_TREE = 2
_FAR_FROM_CAMP = 5.5
_CUTTERS_FOR_CAMP = 3
# Three camps went up side by side: the next stands this far from the others, and this near
# to the cutters it is for (23 December).
_CAMPS_APART = 5.0
# After a receding forest the next camp follows it at least so far, and only once no tree
# stands within two tiles of the last. The second one stood wall to wall with the first at
# 7:20, and took the wood of a farm and a house (23 December).
_FOLLOWS_FOREST = 3.5
_STILL_NEAR = 2
_NEAR_CUTTERS = 4.0
# A mill filled the two tiles between a house and the berries. Both builders stood behind it,
# shut in until the berries were gone: five paid houses were never begun, and the town stayed
# at 10/10 from 3:20 to 9:30 (24 December).
_SHUTS_IN_COST = 30.0
_POCKET_REACH = 7
_MILL_GROUND = 2  # Tiles beside the berries that are kept for their mill.
# Tiles of trees near a lumber camp that make a forest; a single tree is soon gone.
# Four loose ones beside the Town Center counted 8 and got the first camp, forests 14 to 20.
_FOREST_TILES = 12
_CROWN = 0.9  # In tiles.
_LONE_TREE_COST = 20.0
_SEARCH = 16
# A box this much wider than its building shows several as one: all under it is taken.
_MERGED = 1.4

WALL = frozenset({"house", "barracks", "archery_range", "stable", "siege_workshop", "castle", "tower"})
_CAMPS = frozenset({"lumber_camp", "mining_camp"})


@dataclass(frozen=True, slots=True)
class Grid:
    """Map tiles on the screen."""

    middle: tuple[float, float]  # The Town Center's, on the ground.
    tile_width: float

    def point(self, tile: Tile) -> tuple[int, int]:
        x, y = tile
        return (
            round(self.middle[0] + (x - y) * self.tile_width / 2),
            round(self.middle[1] + (x + y) * self.tile_width / 4),
        )

    def tile(self, point: tuple[float, float]) -> Tile:
        across = (point[0] - self.middle[0]) / (self.tile_width / 2)
        down = (point[1] - self.middle[1]) / (self.tile_width / 4)
        return (across + down) / 2, (down - across) / 2


def grid_of(town_center: Box) -> Grid:
    """The tiles around a detected Town Center. Its picture rises above its ground, so
    the ground is measured from the lower edge."""
    x0, _y0, x1, y1 = town_center
    tile_width = (x1 - x0) / _BOX_TILES
    return Grid(((x0 + x1) / 2, y1 - _MIDDLE_ABOVE_EDGE * tile_width), tile_width)


@dataclass(frozen=True)
class Site:
    """What is known of the ground when a building is to be placed."""

    grid: Grid
    # Buildings in view: name, edge in tiles and box. The Town Center is left out.
    buildings: Sequence[tuple[str, int, Box]]
    # Trees, mines and bushes: name and box.
    resources: Sequence[tuple[str, Box]]
    enemy: Tile | None = None  # The direction of the nearest enemy, of any length.
    others_blocked: frozenset[tuple[int, int]] = field(default=frozenset())
    villagers: Sequence[Tile] = ()  # Where they stand, those at the edge of the view left out.

    @cached_property
    def placed(self) -> tuple[tuple[str, int, Tile], ...]:
        return tuple(
            (name, edge, _middle(self.grid, box, edge))
            for name, edge, box in self.buildings
            if not self._merged(edge, box)
        )

    def _merged(self, edge: int, box: Box) -> bool:
        return box[2] - box[0] > _MERGED * edge * self.grid.tile_width

    @cached_property
    def resource_tiles(self) -> dict[tuple[int, int], str]:
        found: dict[tuple[int, int], str] = {}
        for name, box in self.resources:
            for tile in _under(self.grid, self._trunks(box) if name == "tree" else box):
                found[tile] = name
        return found

    def _trunks(self, box: Box) -> Box:
        """The ground of a forest's box: the crowns at its sides hang over free ground, and a
        camp kept clear of them stood two tiles from the trees."""
        x0, y0, x1, y1 = box
        crown = _CROWN * self.grid.tile_width
        return (x0 + crown, y0, x1 - crown, y1) if x1 - x0 > 3 * crown else box

    @cached_property
    def blocked(self) -> frozenset[tuple[int, int]]:
        taken = set(_cells((0.0, 0.0), 4)) | set(self.resource_tiles) | self.others_blocked
        for _name, edge, middle in self.placed:
            taken.update(_cells(middle, edge))
        for _name, edge, box in self.buildings:
            if self._merged(edge, box):
                taken.update(_under(self.grid, box))
        return frozenset(taken)

    @cached_property
    def mills(self) -> tuple[Tile, ...]:
        """Mills with farms around them. One among berries is not kept free for farms."""
        return tuple(middle for name, _edge, middle in self.placed if name == "mill")

    def free(self, middle: Tile, edge: int) -> bool:
        return self.blocked.isdisjoint(_cells(middle, edge))

    def by_berries(self, middle: Tile, edge: int) -> bool:
        """Whether a building would take the ground of the mill at the berries. A house stood
        there, the mill four tiles off, and 11 villagers gathered at half speed."""
        near = _cells(middle, edge + 2 * _MILL_GROUND)
        return any(self.resource_tiles.get(tile) == "berry_bush" for tile in near)

    @cached_property
    def far_cutters(self) -> tuple[Tile, ...]:
        """Villagers among trees with no place near where they could leave the wood."""
        drops = [(0.0, 0.0), *(m for name, _edge, m in self.placed if name == "lumber_camp")]
        return tuple(
            spot for spot in self.villagers
            if any(
                self.resource_tiles.get(tile) == "tree" for tile in _cells(spot, 1 + 2 * _AT_TREE)
            )
            and min(math.dist(spot, drop) for drop in drops) > _FAR_FROM_CAMP
        )

    def in_farm_zone(self, middle: Tile, edge: int) -> bool:
        """Whether a building would take ground meant for farms."""
        reach = _FARM_REACH + edge / 2
        return any(
            max(abs(middle[0] - x), abs(middle[1] - y)) < reach for x, y in ((0.0, 0.0), *self.mills)
        )


def spots(site: Site, building: str, edge: int, allowed: Callable[[tuple[int, int]], bool],
          serves: frozenset[str] = frozenset()) -> list[tuple[int, int]]:
    """Screen points for `building`, best first; none when the plan has no place for it.

    `allowed` judges a point by what only the screen shows: explored, clear of the panels,
    not refused lately. `serves` names the resources a camp must touch.
    """
    if building == "farm":
        ranked: Iterable[Tile] = _farms(site, allowed)
    elif serves:
        ranked = _beside(site, edge, serves)
    elif building in _CAMPS:
        return []
    elif building == "mill":
        ranked = _for_mill(site, allowed)
    else:
        ranked = _ranked_around(site, building, edge)
    points = (site.grid.point(tile) for tile in ranked)
    return [point for point in points if allowed(point)]


def _farms(site: Site, allowed: Callable[[tuple[int, int]], bool]) -> list[Tile]:
    """Every free place for a farm beside the Town Center, then beside the mills, then
    anywhere near them. None overlaps another, so all can be clicked down in one go.

    A place that isn't `allowed` holds no ground: the game refused six, and the open
    grass a tile beside each was never tried."""
    wanted = [*fields(site), *_spare_fields(site)]
    taken: set[tuple[int, int]] = set()
    chosen: list[Tile] = []
    for middle in wanted:
        cells = _cells(middle, _FARM)
        if not site.free(middle, _FARM) or not taken.isdisjoint(cells):
            continue
        if allowed(site.grid.point(middle)):
            taken.update(cells)
            chosen.append(middle)
    return chosen


def fields(site: Site) -> list[Tile]:
    """The places for farms that touch the Town Center or a mill, taken or not."""
    around_mills = [(mx + x, my + y) for mx, my in site.mills for x, y in _AROUND_MILL]
    return [*_AROUND_TOWN_CENTER, *around_mills]


def mill_fields(middle: Tile) -> list[Tile]:
    """The places for farms around a mill at `middle`."""
    return [(middle[0] + x, middle[1] + y) for x, y in _AROUND_MILL]


def _spare_fields(site: Site) -> list[Tile]:
    """Every other place a short walk from the Town Center or a mill, the nearest first.

    Two farms a tile off their places blocked the rest: the plan had none left, 800 wood
    lay idle and the Feudal Age came at 17:30, with open grass beside the Town Center.
    """
    homes = [(0.0, 0.0), *site.mills]
    ranked = sorted(
        (min(math.dist((hx + x, hy + y), home) for home in homes), (hx + x, hy + y))
        for hx, hy in homes
        for x, y in _middles(_FARM, _SPARE_REACH)
    )
    return [middle for away, middle in ranked if away <= _SPARE_REACH]


def fields_left(site: Site, allowed: Callable[[tuple[int, int]], bool]) -> int:
    """How many of the places that touch the Town Center or a mill are free."""
    return sum(
        site.free(middle, _FARM) and allowed(site.grid.point(middle)) for middle in fields(site)
    )


def _beside(site: Site, edge: int, serves: frozenset[str]) -> list[Tile]:
    """Ground touching the resource: near the cutters who walk far, or else where much of
    it is. With the cutters at both ends of the town there was no spot near them all, and
    the camp went up away from every tree (23 December)."""
    far = "tree" in serves and len(site.far_cutters) >= _CUTTERS_FOR_CAMP
    return (far and _touching(site, edge, serves, far=True)) or _touching(site, edge, serves)


def _touching(site: Site, edge: int, serves: frozenset[str], *, far: bool = False) -> list[Tile]:
    wanted = {tile for tile, name in site.resource_tiles.items() if name in serves}
    # The next lumber camp goes to the cutters of the last: they use whichever is nearer.
    camps = [m for name, _edge, m in site.placed if name == "lumber_camp"]
    homes = camps if "tree" in serves and camps else [(0.0, 0.0)]
    if far:
        homes = list(site.far_cutters)
    ranked: list[tuple[float, Tile]] = []
    for middle in _middles(edge, _SEARCH):
        if not site.free(middle, edge) or not wanted.intersection(_cells(middle, edge + 2)):
            continue
        near = len(wanted.intersection(_cells(middle, edge + 2 * _CAMP_REACH)))
        if max(abs(middle[0]), abs(middle[1])) < 2 + edge / 2 + 1:
            continue  # The Town Center itself is as near.
        if "tree" in serves and any(math.dist(middle, c) < _FOLLOWS_FOREST for c in camps):
            continue
        cost = 6.0 if site.in_farm_zone(middle, edge) else 0.0
        if max(abs(middle[0]), abs(middle[1])) + edge / 2 > _WALL_FARTHEST:
            cost += _BEYOND_WALLS_COST
        if "tree" in serves and near < _FOREST_TILES:
            cost += _LONE_TREE_COST
        if "berry_bush" in serves and _shuts_in(site, middle, edge):
            cost += _SHUTS_IN_COST
        away = min(math.dist(middle, home) for home in homes)
        if far:  # Good for most of them, not for the nearest.
            away = sum(math.dist(middle, home) for home in homes) / len(homes)
            if away > _NEAR_CUTTERS or any(math.dist(middle, c) < _CAMPS_APART for c in camps):
                continue
        ranked.append((away - 0.5 * min(near, 16) + cost, middle))
    return [middle for _score, middle in sorted(ranked)]


def _shuts_in(site: Site, middle: Tile, edge: int) -> bool:
    """Whether villagers could be shut in by a building here: it stands wall to wall with
    another, or leaves free ground beside it that no way leads out of."""
    others: set[tuple[int, int]] = set(_cells((0.0, 0.0), 4))
    for _name, other, spot in site.placed:
        others.update(_cells(spot, other))
    beside = set(_cells(middle, edge + 2))
    if others & beside:
        return True
    taken = site.blocked | set(_cells(middle, edge))
    window = set(_cells(middle, edge + 2 * _POCKET_REACH))
    rim = window - set(_cells(middle, edge + 2 * (_POCKET_REACH - 1)))
    outside = [tile for tile in rim if tile not in taken]
    reached = set(outside)
    while outside:
        x, y = outside.pop()
        for tile in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if tile in window and tile not in taken and tile not in reached:
                reached.add(tile)
                outside.append(tile)
    return not (beside - taken) <= reached


def forest_receded(site: Site, edge: int, camps: int, trees: frozenset[str]) -> bool:
    """Whether no lumber camp touches trees any more, while a forest stands near.

    With trees two or three tiles off, 22 cutters brought 200 wood a minute instead of
    400 (23 December).

    `camps` is how many there are: one out of view may still have its trees.
    """
    standing = [middle for name, _edge, middle in site.placed if name == "lumber_camp"]
    if camps and len(site.far_cutters) >= _CUTTERS_FOR_CAMP and _beside(site, edge, trees):
        return True
    if not standing or len(standing) < camps:
        return False
    wood = {tile for tile, name in site.resource_tiles.items() if name in trees}

    if any(wood.intersection(_cells(middle, edge + 2 * _STILL_NEAR)) for middle in standing):
        return False

    def near(middle: Tile) -> int:
        return len(wood.intersection(_cells(middle, edge + 2 * _CAMP_REACH)))

    return any(near(middle) >= _FOREST_TILES for middle in _beside(site, edge, trees)[:1])


def _for_mill(site: Site, allowed: Callable[[tuple[int, int]], bool]) -> list[Tile]:
    """A mill for farms: where most of its eight fit, away from the enemy.

    Four mills went into gaps of the town where hardly a farm fits. From minute 22 on 12
    farmed and 36 cut wood, with 650 of it in the bank (25 December)."""
    ranked: list[tuple[float, Tile]] = []

    @functools.cache  # Mills side by side share most of their fields.
    def is_field(farm: Tile) -> bool:
        return site.free(farm, _FARM) and allowed(site.grid.point(farm))

    for middle in _middles(2, _MILL_OUTSIDE[-1]):
        away = max(abs(middle[0]), abs(middle[1]))
        outside = away in _MILL_OUTSIDE
        if not (outside or away in _MILL_DISTANCES) or not site.free(middle, 2):
            continue
        fit = sum(map(is_field, mill_fields(middle)))
        if fit >= (_LEAST_FIELDS_OUTSIDE if outside else _LEAST_FIELDS):
            score = math.hypot(*middle) - 2 * fit + 0.5 * _towards(site.enemy, middle)
            score += _OUTSIDE_COST if outside else 0.0
            ranked.append((score, middle))
    return [middle for _score, middle in sorted(ranked)]


def _ranked_around(site: Site, building: str, edge: int) -> list[Tile]:
    """The wall towards the enemy, or for other buildings the ground behind the base."""
    in_wall = building in WALL
    neighbours = [
        (middle, other) for name, other, middle in site.placed if (name in WALL) == in_wall
    ]
    ranked: list[tuple[float, Tile]] = []
    for middle in _middles(edge, _SEARCH):
        away = math.hypot(*middle)
        if (
            not _WALL_NEAREST <= away <= _WALL_FARTHEST
            or site.in_farm_zone(middle, edge)
            or not site.free(middle, edge)
            or site.by_berries(middle, edge)
        ):
            continue
        score = abs(away - _WALL_RADIUS)
        if site.enemy is not None:
            score += _side_cost(site.enemy, middle, edge, in_wall=in_wall)
        if any(_touch(middle, edge, *other) for other in neighbours):
            score -= 2.0  # Edge to edge leaves no gap, and no lost ground.
        ranked.append((score, middle))
    return [middle for _score, middle in sorted(ranked)]


def _side_cost(enemy: Tile, middle: Tile, edge: int, *, in_wall: bool) -> float:
    """How badly a place lies on its side of the base."""
    ahead = _towards(enemy, middle)
    if not in_wall:
        return max(ahead, 0.0)
    angle = math.acos(max(-1.0, min(1.0, ahead / math.hypot(*middle))))
    if angle > _WALL_HALF_ANGLE:
        return 8.0 + angle
    length = math.hypot(*enemy)
    aside = abs(middle[0] * enemy[1] - middle[1] * enemy[0]) / length
    blocks_exit = aside < _EXIT_HALF_WIDTH + edge / 2
    return 6.0 if blocks_exit else 2.0 * angle


def _towards(enemy: Tile | None, middle: Tile) -> float:
    """How many tiles nearer to the enemy a place is than the Town Center."""
    if enemy is None or not (length := math.hypot(*enemy)):
        return 0.0
    return (middle[0] * enemy[0] + middle[1] * enemy[1]) / length


def _touch(a: Tile, edge_a: int, b: Tile, edge_b: int) -> bool:
    """Whether two buildings stand edge to edge."""
    reach = (edge_a + edge_b) / 2
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dx == reach and dy < reach) or (dy == reach and dx < reach)


def _middles(edge: int, reach: int) -> Iterable[Tile]:
    """Every middle a building of this edge can have: on a corner of tiles, or in one."""
    shift = 0.5 if edge % 2 else 0.0
    span = range(-reach, reach + 1)
    return ((x + shift, y + shift) for x, y in product(span, span))


def _cells(middle: Tile, edge: int) -> list[tuple[int, int]]:
    """The tiles a building covers; tile (0, 0) lies between 0 and 1."""
    left, top = math.floor(middle[0] - edge / 2 + 0.01), math.floor(middle[1] - edge / 2 + 0.01)
    return [(left + i, top + j) for i, j in product(range(edge), range(edge))]


def _middle(grid: Grid, box: Box, edge: int) -> Tile:
    """The middle of a building seen with `box`, on the tiles it must stand on."""
    x0, _y0, x1, y1 = box
    x, y = grid.tile(((x0 + x1) / 2, y1 - edge * grid.tile_width / 4))
    shift = 0.5 if edge % 2 else 0.0
    return round(x - shift) + shift, round(y - shift) + shift


def _under(grid: Grid, box: Box) -> list[tuple[int, int]]:
    """The tiles whose middle lies in a box."""
    x0, y0, x1, y1 = box
    corners = [grid.tile(corner) for corner in product((x0, x1), (y0, y1))]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    reach = _SEARCH + _FARM_REACH + 1  # Nothing is planned farther out.
    found = [
        (i, j)
        for i in range(max(math.floor(min(xs)), -reach), min(math.ceil(max(xs)), reach) + 1)
        for j in range(max(math.floor(min(ys)), -reach), min(math.ceil(max(ys)), reach) + 1)
        if x0 <= (p := grid.point((i + 0.5, j + 0.5)))[0] <= x1 and y0 <= p[1] <= y1
    ]
    if found:
        return found
    x, y = grid.tile(((x0 + x1) / 2, y1 - grid.tile_width / 4))  # Smaller than a tile.
    return [(math.floor(x), math.floor(y))]


# Shared with the map of the whole match and its planner (world_map.py, build_planner.py).
FARM, FARM_REACH = _FARM, _FARM_REACH
cells_of, middle_of, middles, shuts_in = _cells, _middle, _middles, _shuts_in
farm_middles, beside, for_mill, ranked_around = _farms, _beside, _for_mill, _ranked_around

__all__ = [
    "FARM", "FARM_REACH", "WALL", "Grid", "Site", "beside", "cells_of", "farm_middles", "fields",
    "fields_left", "for_mill", "forest_receded", "grid_of", "middle_of", "middles", "mill_fields",
    "ranked_around", "shuts_in", "spots",
]
