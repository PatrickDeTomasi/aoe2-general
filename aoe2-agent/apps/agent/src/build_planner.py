"""What to build next and where, decided beforehand from the match's map (`world_map`).

Buildings went up wherever the ground of one view looked free. A plan is made here from the
whole map instead: the farms round the Town Center and the mills, the next houses, camps at
their resources, the military buildings, the next Town Center by mines and forest, and the
tiles the ring of walls still lacks. Each place is reserved, so none overlaps another, and
none leaves villagers without a way out. Its rules are those of `base_plan`, applied to what
the map holds rather than to one view.

The plan is made beside the game (`map_keeper`) and read in passing. Where it has nothing for
a building, the same rules decide from the map at that moment.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from functools import cached_property
from itertools import product
from types import MappingProxyType
from typing import TYPE_CHECKING

from . import base_plan, walls
from .world_map import FOOTPRINT_TILES, Cell, MapSnapshot

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from .base_plan import Tile

# The drop-off camps and what they serve.
SERVES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "lumber_camp": frozenset({"tree"}),
        "mining_camp": frozenset({"gold_mine", "stone_mine"}),
        "mill": frozenset({"berry_bush"}),
    }
)
_GRID = base_plan.Grid((0.0, 0.0), 96.0)  # Any will do: the rules rank tiles.
# Resources this far from the Town Center take part in planning the base.
_HOME_REACH = 30
_FARMS_PLANNED = 12
_HOUSES_PLANNED = 6
_FARMS_BEFORE_NEXT_MILL = 6  # With fewer fields left the next mill is planned.
_ALTERNATES = 8
_CAMP_NEAR = 4  # A camp within so many tiles of a resource serves it.
_BERRIES_NEAR = 14
# How far a Town Center lights the ground up from the start, surely.
_TOWN_SIGHT = 6.0
# The rest of the base, in the order it is mostly built.
_ONCE = (
    "barracks", "blacksmith", "market", "archery_range", "stable", "monastery", "university",
    "siege_workshop", "castle",
)
# Spots of a ranking that are checked for shutting villagers in before one is reserved.
_CHECKED_FOR_POCKETS = 12
_POCKET_REACH = 7
# The next Town Center: at least so far from the others, at most so far from the first.
_TOWN_APART, _TOWN_REACH = 16, 60
_TOWN_SERVES = 12  # Mines and trees this near a Town Center are its already.
_TOWN_MINES, _TOWN_WOOD = 8, 9  # Tiles from its middle where they still count.
# A view farther than this from the Town Center is at resources of its own: the rules count
# from the Town Center and search only so far.
_FAR_CAMP = 11
_CAMP_SEARCH = 8


@dataclass(frozen=True, slots=True)
class Spot:
    number: int  # The order the plan would build them in.
    building: str
    tile: Tile
    edge: int
    reason: str


@dataclass(frozen=True, slots=True)
class Plan:
    spots: tuple[Spot, ...] = ()
    # For each kind of building, the next best places should the game refuse the first.
    alternates: Mapping[str, tuple[Tile, ...]] = field(default_factory=dict)
    walls: frozenset[Cell] = frozenset()  # Tiles of the ring that stand open.
    version: int = -1  # The map's, that it was made from.
    took_ms: float = 0.0

    def tiles_for(self, building: str) -> list[Tile]:
        queued = [spot.tile for spot in self.spots if spot.building == building]
        return [*queued, *(t for t in self.alternates.get(building, ()) if t not in queued)]


@dataclass(frozen=True)
class MapSite(base_plan.Site):
    """`base_plan`'s view of the ground, filled from the map instead of one capture."""

    standing: tuple[tuple[str, int, Tile], ...] = ()
    cells: Mapping[Cell, str] = field(default_factory=dict)

    @cached_property
    def placed(self) -> tuple[tuple[str, int, Tile], ...]:
        return self.standing

    @cached_property
    def resource_tiles(self) -> dict[Cell, str]:
        return dict(self.cells)


def site_of(
    snapshot: MapSnapshot,
    *,
    around: Tile = (0.0, 0.0),
    standing: Sequence[tuple[str, int, Tile]] = (),
    taken: AbstractSet[Cell] = frozenset(),
    cells: Mapping[Cell, str] | None = None,
    enemy: Tile | None = None,
    villagers: Sequence[Tile] = (),
) -> MapSite:
    """The ground around the Town Center at `around`, in tiles counted from it, with more
    `standing` buildings, `taken` tiles and resource `cells` (in the map's tiles) than the
    map holds."""
    x, y = around
    ox, oy = round(x), round(y)

    def near(cell: Cell) -> bool:
        return abs(cell[0] - x) <= _HOME_REACH and abs(cell[1] - y) <= _HOME_REACH

    def local(cell: Cell) -> Cell:
        return cell[0] - ox, cell[1] - oy

    resources = {local(c): name for c, name in snapshot.far.items() if near(c)}
    resources.update((local(c), name) for c, name in snapshot.resources.items() if near(c))
    resources.update((local(c), name) for c, name in (cells or {}).items())
    known = [
        (b.name, b.edge, (b.tile[0] - x, b.tile[1] - y))
        for b in snapshot.buildings
        # The Town Center the rules count from is added by them.
        if not (b.name == "town_center" and b.tile == around)
    ]
    known += [(name, edge, (t[0] - x, t[1] - y)) for name, edge, t in standing]
    blocked = {local(c) for c in (*taken, *snapshot.walls, *snapshot.clutter)}
    blocked.update(local(c) for c in snapshot.water if near(c))
    blocked.update(base_plan.cells_of((0.0, 0.0), 4))
    return MapSite(
        _GRID, (), (), enemy, others_blocked=frozenset(blocked),
        villagers=tuple((v[0] - x, v[1] - y) for v in villagers),
        standing=tuple(known), cells=resources,
    )


def _explored(snapshot: MapSnapshot, tile: Tile, edge: int) -> bool:
    if not snapshot.explored:
        return True
    cells = base_plan.cells_of(tile, edge)
    seen = sum(cell in snapshot.explored for cell in cells)
    if any(
        b.name == "town_center" and math.dist(b.tile, tile) <= _TOWN_SIGHT
        for b in snapshot.buildings
    ):
        return 2 * seen >= len(cells)  # Never black, though a panel may have hidden some.
    # The whole of it: over the black edge the game's preview can't be seen, and the first
    # house came 11 s late (25 December).
    return seen == len(cells)


def open_ground(snapshot: MapSnapshot, tile: Tile, edge: int) -> bool:
    """Ground on the map, explored, that the game hasn't refused lately."""
    return (
        snapshot.within(*tile)
        and not snapshot.refused_at(tile, edge)
        and _explored(snapshot, tile, edge)
    )


def traps(site: base_plan.Site, tile: Tile, edge: int) -> bool:
    """Whether a building here would leave free ground beside it that no way leads out of.

    Two builders were shut in between a mill, a house and the berries (24 December). Unlike
    `base_plan.shuts_in`, standing wall to wall is no fault: the houses make a wall so."""
    taken = site.blocked | set(base_plan.cells_of(tile, edge))
    window = set(base_plan.cells_of(tile, edge + 2 * _POCKET_REACH))
    rim = window - set(base_plan.cells_of(tile, edge + 2 * (_POCKET_REACH - 1)))
    outside = [cell for cell in rim if cell not in taken]
    reached = set(outside)
    while outside:
        x, y = outside.pop()
        for cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if cell in window and cell not in taken and cell not in reached:
                reached.add(cell)
                outside.append(cell)
    beside = set(base_plan.cells_of(tile, edge + 2))
    return not (beside - taken) <= reached


def _without_traps(site: base_plan.Site, ranked: list[Tile], edge: int) -> list[Tile]:
    """The ranking with its first good place first; those that shut villagers in go last."""
    bad: list[Tile] = []
    for index, tile in enumerate(ranked[:_CHECKED_FOR_POCKETS]):
        if not traps(site, tile, edge):
            return [tile, *ranked[index + 1 :], *bad]
        bad.append(tile)
    return ranked[len(bad) :] + bad


def rank(
    snapshot: MapSnapshot,
    site: base_plan.Site,
    building: str,
    *,
    serves: frozenset[str] = frozenset(),
    seen: Callable[[Tile, int], bool] | None = None,
    around: Tile = (0.0, 0.0),
    also: Callable[[Tile], bool] | None = None,
) -> list[Tile]:
    """Places for `building`, best first, those in the Town Center's view before the rest.

    `site` and the places are counted from the Town Center at `around`; `also` judges a
    place in the map's own tiles."""
    edge = FOOTPRINT_TILES.get(building, 3)

    def fits(tile: Tile) -> bool:
        there = (tile[0] + around[0], tile[1] + around[1])
        return open_ground(snapshot, there, edge) and (also is None or also(there))

    def allowed(point: tuple[int, int]) -> bool:
        x, y = site.grid.tile(point)
        return fits((round(x * 2) / 2, round(y * 2) / 2))

    def open_field(point: tuple[int, int]) -> bool:
        # Only the mill has to lie in the view: its fields beyond the edge counted for
        # nothing, and three mills in a row were refused (25 December).
        x, y = site.grid.tile(point)
        there = (round(x * 2) / 2 + around[0], round(y * 2) / 2 + around[1])
        return open_ground(snapshot, there, 3)

    if building == "town_center":
        return town_center_spots(snapshot)
    if building == "farm":
        return base_plan.farm_middles(site, allowed)
    if serves:
        ranked = base_plan.beside(site, edge, serves)
    elif building in ("lumber_camp", "mining_camp"):
        return []
    elif building == "mill":
        ranked = base_plan.for_mill(site, open_field)
    else:
        ranked = base_plan.ranked_around(site, building, edge)
    ranked = [tile for tile in ranked if fits(tile)]
    if seen is not None:
        ranked.sort(key=lambda tile: not seen(tile, edge))  # Stable: the ranking holds.
    return _without_traps(site, ranked, edge)


def any_ground(
    snapshot: MapSnapshot,
    site: base_plan.Site,
    building: str,
    *,
    around: Tile = (0.0, 0.0),
    also: Callable[[Tile], bool] | None = None,
) -> list[Tile]:
    """Free ground near the Town Center, off the farms' if it can be, when no rule offers a
    place: still a choice from the map, not from what one picture shows."""
    edge = FOOTPRINT_TILES.get(building, 3)
    found = [
        tile
        for tile in base_plan.middles(edge, 20)
        if 4 <= math.hypot(*tile) <= 20
        and site.free(tile, edge)
        and open_ground(snapshot, (tile[0] + around[0], tile[1] + around[1]), edge)
        and (also is None or also((tile[0] + around[0], tile[1] + around[1])))
    ]
    found.sort(key=lambda t: (site.in_farm_zone(t, edge), math.hypot(*t)))
    return _without_traps(site, found, edge)[: 4 * _ALTERNATES]


@dataclass(frozen=True, slots=True)
class Choice:
    """Where an order may put its building, best first, in the map's tiles."""

    tiles: list[Tile]
    source: str  # "queue": decided beforehand; "on_demand": decided now, from the map.


def camp_spots(
    snapshot: MapSnapshot,
    building: str,
    serves: frozenset[str],
    near: Tile,
    *,
    standing: Sequence[tuple[str, int, Tile]] = (),
    cells: Mapping[Cell, str] | None = None,
    also: Callable[[Tile], bool] | None = None,
) -> list[Tile]:
    """Places for a camp at resources far from every Town Center, around `near`: touching
    what it serves, where the most of it lies close."""
    edge = FOOTPRINT_TILES.get(building, 3)
    holds = _ground_test(snapshot, edge, standing, cells, also)
    name_at = _resource_at(snapshot, cells)
    ox, oy = round(near[0]), round(near[1])
    found: list[tuple[float, Tile]] = []
    for x, y in base_plan.middles(edge, _CAMP_SEARCH):
        tile = (x + ox, y + oy)
        if not holds(tile) or not any(
            name_at(cell) in serves for cell in base_plan.cells_of(tile, edge + 2)
        ):
            continue
        much = sum(name_at(cell) in serves for cell in base_plan.cells_of(tile, edge + 6))
        found.append((math.dist(tile, near) - 0.5 * min(much, 16), tile))
    return [tile for _score, tile in sorted(found)][: 4 * _ALTERNATES]


def _resource_at(
    snapshot: MapSnapshot, cells: Mapping[Cell, str] | None
) -> Callable[[Cell], str | None]:
    """What lies on a tile: as the view shows it, else as the map holds it."""
    seen = cells or {}

    def name(cell: Cell) -> str | None:
        return seen.get(cell) or snapshot.resources.get(cell) or snapshot.far.get(cell)

    return name


def trees_near(snapshot: MapSnapshot, tile: Tile, cells: Mapping[Cell, str] | None = None) -> int:
    """How many tiles of trees a lumber camp at `tile` would have close by."""
    name_at = _resource_at(snapshot, cells)
    return sum(name_at(cell) == "tree" for cell in base_plan.cells_of(tile, 8))


def _ground_test(
    snapshot: MapSnapshot,
    edge: int,
    standing: Sequence[tuple[str, int, Tile]],
    cells: Mapping[Cell, str] | None,
    also: Callable[[Tile], bool] | None,
) -> Callable[[Tile], bool]:
    """Whether nothing is where a building of `edge` tiles would stand. It asks only about
    that ground, so a place decided beforehand is read in well under a millisecond."""
    built = [(b.tile, b.edge) for b in snapshot.buildings]
    built += [(tile, other) for _name, other, tile in standing]
    name_at = _resource_at(snapshot, cells)

    def holds(tile: Tile) -> bool:
        x, y = tile
        if any(max(abs(x - a), abs(y - b)) < (edge + other) / 2 for (a, b), other in built):
            return False
        if any(
            name_at(cell) is not None or cell in snapshot.walls or cell in snapshot.clutter
            or cell in snapshot.water
            for cell in base_plan.cells_of(tile, edge)
        ):
            return False
        return open_ground(snapshot, tile, edge) and (also is None or also(tile))

    return holds


def choose(
    snapshot: MapSnapshot,
    plan: Plan,
    building: str,
    *,
    around: Tile = (0.0, 0.0),
    view: Tile | None = None,
    standing: Sequence[tuple[str, int, Tile]] = (),
    cells: Mapping[Cell, str] | None = None,
    serves: frozenset[str] = frozenset(),
    also: Callable[[Tile], bool] | None = None,
    enemy: Tile | None = None,
    villagers: Sequence[Tile] = (),
) -> Choice:
    """The plan's places for `building` that still hold, else what the rules say of the map
    as it is now. `standing` and `cells` are what the view shows just now, `around` the Town
    Center it is of, `view` its middle; all in the map's tiles."""
    edge = FOOTPRINT_TILES.get(building, 3)
    free = _ground_test(snapshot, edge, standing, cells, also)
    name_at = _resource_at(snapshot, cells)

    def holds(tile: Tile) -> bool:
        if not free(tile):
            return False
        if not serves and building != "mill":
            return True
        touched = (name_at(cell) for cell in base_plan.cells_of(tile, edge + 2))
        if serves:  # A camp queued for another resource is not for this order.
            return any(name in serves for name in touched)
        return "berry_bush" not in touched  # A mill among berries feeds no farms.

    queued = [t for t in plan.tiles_for(building) if holds(t)]
    if queued:
        return Choice(queued, "queue")
    if building == "town_center":
        spots = town_center_spots(snapshot, also=also)
        return Choice(spots, "on_demand")
    if serves and view is not None and math.dist(view, around) > _FAR_CAMP:
        found = camp_spots(
            snapshot, building, serves, view, standing=standing, cells=cells, also=also
        )
        return Choice(found, "on_demand")
    site = site_of(
        snapshot, around=around, standing=standing, cells=cells, enemy=enemy,
        villagers=villagers,
    )
    ranked = rank(snapshot, site, building, serves=serves, around=around, also=also)
    # A mill in just any gap feeds no farms.
    anywhere = building not in ("farm", "mill") and not building.endswith("_camp")
    if not ranked and not serves and anywhere:
        ranked = any_ground(snapshot, site, building, around=around, also=also)
    return Choice([(x + around[0], y + around[1]) for x, y in ranked], "on_demand")


def town_center_spots(
    snapshot: MapSnapshot, *, limit: int = 6, also: Callable[[Tile], bool] | None = None
) -> list[Tile]:
    """Where the next Town Center serves the most: by gold, stone and forest, with room for
    its farms, away from the others. `also` judges each place before the best are taken: of
    the map's six best none lay in the view that had been moved to the first (25 December)."""
    towns = [b.tile for b in snapshot.buildings if b.name == "town_center" and not b.enemy]

    def new(cell: Cell) -> bool:
        return all(max(abs(cell[0] - x), abs(cell[1] - y)) > _TOWN_SERVES for x, y in towns)

    foes = [b.tile for b in snapshot.buildings if b.enemy]
    by_kind: dict[str, set[Cell]] = {}
    for cells in (snapshot.far, snapshot.resources):
        for cell, name in cells.items():
            by_kind.setdefault(name, set()).add(cell)
    fresh = {name: {c for c in cells if new(c)} for name, cells in by_kind.items()}
    mines = by_kind.get("gold_mine", set()) | by_kind.get("stone_mine", set())
    # One seed for each patch of 6 by 6 tiles that holds a mine, or else a forest.
    seeds = {(i // 6, j // 6): (i, j) for i, j in sorted(mines or by_kind.get("tree", set()))}
    candidates = {
        (float(i + a), float(j + b))
        for i, j in seeds.values()
        for a, b in product(range(-8, 9, 2 if also is None else 1), repeat=2)
    }
    if also is not None:
        candidates = {tile for tile in candidates if also(tile)}
    base = site_of(snapshot)
    blocked = set(base.blocked) | snapshot.water
    for cells in by_kind.values():
        blocked |= cells

    def count(cells: AbstractSet[Cell], tile: Tile, reach: int, most: int) -> int:
        x, y = int(tile[0]), int(tile[1])
        found = sum(
            (x + a, y + b) in cells for a in range(-reach, reach + 1) for b in range(-reach, reach + 1)
        )
        return min(found, most)

    scored: list[tuple[float, Tile]] = []
    for tile in sorted(candidates):
        away = math.hypot(*tile)
        if away > _TOWN_REACH or any(
            max(abs(tile[0] - x), abs(tile[1] - y)) < _TOWN_APART for x, y in towns
        ):
            continue
        ground = base_plan.cells_of(tile, 6)  # A tile of room all round.
        if not blocked.isdisjoint(ground) or not open_ground(snapshot, tile, 4):
            continue
        if not all(cell in snapshot.explored for cell in base_plan.cells_of(tile, 4)):
            continue
        gold = count(fresh.get("gold_mine", set()), tile, _TOWN_MINES, 12)
        stone = count(fresh.get("stone_mine", set()), tile, _TOWN_MINES, 8)
        wood = count(fresh.get("tree", set()), tile, _TOWN_WOOD, 40)
        if gold + stone + wood < 8:
            continue
        farms = sum(
            blocked.isdisjoint(base_plan.cells_of((tile[0] + x, tile[1] + y), base_plan.FARM))
            for x, y in base_plan.fields(MapSite(_GRID, (), ()))
        )
        score = 2 * gold + 1.5 * stone + 0.4 * wood + 3 * farms - 0.3 * away
        if any(math.dist(tile, foe) < 25 for foe in foes):
            score -= 40
        scored.append((score, tile))
    chosen: list[Tile] = []
    for _score, tile in sorted(scored, key=lambda pair: (-pair[0], pair[1])):
        if all(math.dist(tile, other) >= 5 for other in chosen):
            chosen.append(tile)
        if len(chosen) == limit:
            break
    return chosen


def ring_gaps(snapshot: MapSnapshot, site: base_plan.Site) -> frozenset[Cell]:
    """The tiles of the ring of walls (walls.py) that nothing closes yet."""
    r = walls.RADIUS
    ring = {
        cell
        for i in range(-r, r + 1)
        for cell in ((i, -r), (i, r), (-r, i), (r, i))
        if snapshot.within(*cell)
    }
    return frozenset(ring - site.blocked)


def _near_one(name: str, tiles: Iterable[Cell], standing: Sequence[tuple[str, int, Tile]]) -> bool:
    """Whether a building called `name` serves some of the `tiles`."""
    spots = [tile for other, _edge, tile in standing if other == name]
    return any(
        abs(x - i - 0.5) <= _CAMP_NEAR and abs(y - j - 0.5) <= _CAMP_NEAR
        for i, j in tiles
        for x, y in spots
    )


def make_plan(
    snapshot: MapSnapshot,
    *,
    enemy: Tile | None = None,
    seen: Callable[[Tile, int], bool] | None = None,
) -> Plan:
    """The next places, in order, none on another. `seen` says which the Town Center's view
    shows."""
    started = time.perf_counter()
    if not snapshot.anchored:
        return Plan(version=snapshot.version)
    spots: list[Spot] = []
    reserved: list[tuple[str, int, Tile]] = []
    fields: set[Cell] = set()

    def site() -> MapSite:
        return site_of(snapshot, standing=reserved, taken=fields, enemy=enemy)

    def reserve(building: str, tile: Tile, reason: str) -> None:
        edge = FOOTPRINT_TILES.get(building, 3)
        spots.append(Spot(len(spots) + 1, building, tile, edge, reason))
        if building == "farm":
            fields.update(base_plan.cells_of(tile, edge))
        else:
            reserved.append((building, edge, tile))

    def first(building: str, reason: str, serves: frozenset[str] = frozenset()) -> None:
        if ranked := rank(snapshot, site(), building, serves=serves, seen=seen):
            reserve(building, ranked[0], reason)

    def spots_of(building: str) -> list[Tile]:
        return [spot.tile for spot in spots if spot.building == building]

    start = site()
    standing = start.placed
    counts: dict[str, int] = {}
    for name, _edge, _tile in standing:
        counts[name] = counts.get(name, 0) + 1
    found: dict[str, list[Cell]] = {}
    for cell, name in start.resource_tiles.items():
        found.setdefault(name, []).append(cell)

    for tile in rank(snapshot, start, "farm", seen=seen)[:_FARMS_PLANNED]:
        reserve("farm", tile, "a field by the Town Center or a mill")
    berries = [
        c for c in found.get("berry_bush", []) if max(abs(c[0]), abs(c[1])) <= _BERRIES_NEAR
    ]
    if berries and not _near_one("mill", berries, standing):
        first("mill", "at the berries", SERVES["mill"])
    trees = found.get("tree", [])
    if trees and not _near_one("lumber_camp", trees, standing):
        first("lumber_camp", "at the forest", SERVES["lumber_camp"])
    # The next mill's ground is kept before the houses take it.
    if counts.get("mill") and len(spots_of("farm")) < _FARMS_BEFORE_NEXT_MILL:
        first("mill", "for more farms")
        for mill in spots_of("mill")[-1:]:
            for ground in base_plan.mill_fields(mill):
                fields.update(base_plan.cells_of(ground, 3))
    for _ in range(_HOUSES_PLANNED):
        first("house", "in the wall of houses")
    for mine in ("gold_mine", "stone_mine"):
        if (cells := found.get(mine)) and not _near_one("mining_camp", cells, standing):
            first("mining_camp", f"at the {mine.split('_')[0]}", frozenset({mine}))
    if not counts.get("mill"):
        first("mill", "for more farms")
    for building in _ONCE:
        if not counts.get(building):
            first(building, "in the base")
    for tile in town_center_spots(snapshot, limit=1):
        reserve("town_center", tile, "by gold, stone and forest")

    alternates: dict[str, tuple[Tile, ...]] = {}
    last = site()
    for building in dict.fromkeys(spot.building for spot in spots):
        if building in ("farm", "town_center"):
            continue
        ranked = rank(snapshot, last, building, serves=SERVES.get(building, frozenset()), seen=seen)
        if not ranked and building == "mill":
            ranked = rank(snapshot, last, building, seen=seen)
        alternates[building] = tuple(ranked[:_ALTERNATES])
    if any(spot.building == "town_center" for spot in spots):
        alternates["town_center"] = tuple(town_center_spots(snapshot))
    return Plan(
        tuple(spots), MappingProxyType(alternates), ring_gaps(snapshot, start),
        snapshot.version, round((time.perf_counter() - started) * 1000, 1),
    )


__all__ = [
    "SERVES", "Choice", "MapSite", "Plan", "Spot", "any_ground", "camp_spots", "choose",
    "make_plan",
    "open_ground", "rank", "ring_gaps", "site_of", "town_center_spots", "traps",
    "trees_near",
]
