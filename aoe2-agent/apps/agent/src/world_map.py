"""The match's map, tile by tile, patched together from every view.

The plan was made anew from the view in front of the agent: whatever lay off screen, or the
detector missed for one frame, was forgotten, and buildings went up wherever the ground
looked free. Here everything seen stays, in tiles counted from the first Town Center, x to
the lower right and y to the lower left as on the minimap (see `base_plan`).

Detections are noisy, so a thing is believed only once two captures showed it, and is taken
off the map only after several captures that show its ground clearly without it. A view whose
position isn't certain adds nothing. The minimap gives a second, coarse layer of the whole
explored map: forests, mines, stone, water.

No input, output or clock of its own: the caller gives the time and what is visible.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, deque
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from . import base_plan

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from .base_plan import Tile
    from .entity_snapshot import Box

Cell = tuple[int, int]
Status = Literal["candidate", "placed", "foundation", "standing"]

# Footprint edges in tiles.
FOOTPRINT_TILES: Mapping[str, int] = MappingProxyType(
    {
        "town_center": 4,
        "house": 2,
        "mill": 2,
        "lumber_camp": 2,
        "mining_camp": 2,
        "farm": 3,
        "barracks": 3,
        "archery_range": 3,
        "stable": 3,
        "blacksmith": 3,
        "monastery": 3,
        "market": 4,
        "university": 4,
        "siege_workshop": 4,
        "castle": 4,
        "tower": 1,
    }
)
RESOURCES = frozenset({"tree", "gold_mine", "stone_mine", "berry_bush"})

# A whole Town Center's box, height by width. One cut by the edge of the view or by a
# foundation would put every tile in the wrong place; a Castle Age one reaches 0.85.
_WHOLE = (0.57, 0.9)
# The tile's width comes from a Town Center of this shape; the taller ones are too narrow.
_MEASURES = (0.57, 0.78)
_BOX_TILES = 3.85  # As in base_plan.
_WIDTHS_KEPT = 40
# A box this much wider than its building shows several as one.
_MERGED = 1.4
# Captures that show a thing before it is believed, and that show its ground without it
# before it is dropped.
_BELIEVE = 2
_MOST_SIGHTINGS = 12  # So that a wrong name can still be outvoted.
_DROP_CANDIDATE = 2
_DROP_BUILDING = 8
_DROP_RESOURCE = 4
_DROP_PLACEMENT = 6
# A building behind another is missed for many captures; so long it must stay missed.
_GONE_SECONDS = 20.0
# A paid building isn't detected while it is a bare foundation.
_UNSEEN_SECONDS = 90.0
_REFUSED_SECONDS = 300.0
_CLUTTER_SECONDS = 30.0
_CANDIDATE_SECONDS = 60.0  # Shown once and not again: noise, wherever it lay.
# How far a view may lie from what the minimap says, in tiles.
_TOWN_CENTER_AGREES = 3.5
_MATCH_AGREES = 4.0
_ONE_MATCH_AGREES = 2.0
_SAME_OFFSET = 0.6  # In tile widths.
# Resources that must line up before a view without a building is placed by them.
_LINED_UP = 6


@dataclass(frozen=True, slots=True)
class Sighting:
    """One thing the detector showed, in frame pixels."""

    name: str
    box: Box
    enemy: bool = False


@dataclass(frozen=True, slots=True)
class Fix:
    """Where a view lies on the map: the screen's tiles, and how that is known."""

    grid: base_plan.Grid  # Its middle is where tile (0, 0) lies on the screen.
    how: str  # "anchor", "town_center", "matched", "resources" or "minimap".

    @property
    def certain(self) -> bool:
        return self.how != "minimap"


@dataclass(slots=True)
class Building:
    name: str
    tile: Tile
    edge: int
    status: Status
    first_seen: float
    last_seen: float
    sightings: int = 0
    misses: int = 0
    missed_since: float | None = None
    ours: bool = False  # Placed by the agent.
    enemy_sightings: int = 0
    spots: Counter[Tile] = field(default_factory=Counter)
    number: int = 0  # Its own, to tell two apart that were seen at once.
    beside: set[int] = field(default_factory=set)  # Numbers of those seen in one capture.

    @property
    def enemy(self) -> bool:
        return self.enemy_sightings * 2 > self.sightings


@dataclass(slots=True)
class Resource:
    name: str
    sightings: int = 0
    misses: int = 0


@dataclass(frozen=True, slots=True)
class Known:
    """A building as the snapshot holds it."""

    name: str
    tile: Tile
    edge: int
    status: Status
    enemy: bool = False


@dataclass(frozen=True)
class MapSnapshot:
    """The map at one moment, never changed afterwards: what the planner and the GUI read."""

    version: int
    anchored: bool
    tile_width: float
    buildings: tuple[Known, ...]
    resources: Mapping[Cell, str]  # Seen by the detector.
    far: Mapping[Cell, str]  # Seen on the minimap only: coarse.
    water: frozenset[Cell]
    walls: frozenset[Cell]
    explored: frozenset[Cell]
    refused: tuple[tuple[Tile, int], ...]  # Middle and edge of what the game refused.
    clutter: frozenset[Cell]
    bounds: tuple[float, float, float, float] | None = None  # The map's edges, in tiles.

    def refused_at(self, tile: Tile, edge: int) -> bool:
        """Whether the game refused this ground for a building of this edge lately.

        One tile aside it may be good: farms lie a tile apart."""
        reach = 0.5 if edge == base_plan.FARM else 1.0
        return any(
            max(abs(tile[0] - x), abs(tile[1] - y)) <= reach and other >= edge - 1
            for (x, y), other in self.refused
        )

    def within(self, x: float, y: float) -> bool:
        if self.bounds is None:
            return True
        left, top, right, bottom = self.bounds
        return left <= x <= right and top <= y <= bottom


EMPTY = MapSnapshot(
    0, False, 0.0, (), MappingProxyType({}), MappingProxyType({}),
    frozenset(), frozenset(), frozenset(), (), frozenset(),
)


def whole_town_center(box: Box, shape: tuple[float, float] = _WHOLE) -> bool:
    low, high = shape
    return low <= (box[3] - box[1]) / max(box[2] - box[0], 1) <= high


def screen_point(grid: base_plan.Grid, tile: Tile) -> tuple[float, float]:
    x, y = tile
    return (
        grid.middle[0] + (x - y) * grid.tile_width / 2,
        grid.middle[1] + (x + y) * grid.tile_width / 4,
    )


def grid_at(point: tuple[float, float], tile: Tile, width: float) -> base_plan.Grid:
    """The grid in which `tile` lies at `point`."""
    x, y = tile
    return base_plan.Grid(
        (point[0] - (x - y) * width / 2, point[1] - (x + y) * width / 4), width
    )


def ground_point(box: Box, edge: int, width: float) -> tuple[float, float]:
    """Where the middle of a building's ground lies, as `base_plan` reads it from a box."""
    return (box[0] + box[2]) / 2, box[3] - edge * width / 4


def cells_under(grid: base_plan.Grid, box: Box) -> list[Cell]:
    """The tiles whose middle lies in a box; unlike base_plan's, as far out as it is."""
    x0, y0, x1, y1 = box
    corners = [grid.tile((x, y)) for x in (x0, x1) for y in (y0, y1)]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    found = [
        (i, j)
        for i in range(math.floor(min(xs)), math.ceil(max(xs)) + 1)
        for j in range(math.floor(min(ys)), math.ceil(max(ys)) + 1)
        if x0 <= (p := screen_point(grid, (i + 0.5, j + 0.5)))[0] <= x1 and y0 <= p[1] <= y1
    ]
    if found:
        return found
    x, y = grid.tile(((x0 + x1) / 2, y1 - grid.tile_width / 4))  # Smaller than a tile.
    return [(math.floor(x), math.floor(y))]


def trunks(box: Box, width: float) -> Box:
    """The ground of a forest's box: the crowns at its sides hang over free ground."""
    x0, y0, x1, y1 = box
    crown = 0.9 * width
    return (x0 + crown, y0, x1 - crown, y1) if x1 - x0 > 3 * crown else box


class WorldMap:
    """Everything known of the match's map. Not thread-safe: its keeper holds a lock."""

    def __init__(self) -> None:
        self.buildings: list[Building] = []
        self.resources: dict[Cell, Resource] = {}
        self.far: dict[Cell, str] = {}
        self.water: frozenset[Cell] = frozenset()
        self.walls: set[Cell] = set()
        self.explored: set[Cell] = set()
        self.far_explored: frozenset[Cell] = frozenset()
        self.refused: list[tuple[Tile, int, float]] = []  # Middle, edge, until when.
        self.clutter: dict[Cell, float] = {}  # Until when.
        self.bounds: tuple[float, float, float, float] | None = None
        self.version = 0
        self._numbers = 0
        self._widths: deque[float] = deque(maxlen=_WIDTHS_KEPT)

    @property
    def anchored(self) -> bool:
        return any(b.name == "town_center" for b in self.buildings)

    @property
    def tile_width(self) -> float:
        return statistics.median(self._widths) if self._widths else 0.0

    # -- where a view lies ---------------------------------------------------

    def locate(
        self, things: Sequence[Sighting], size: tuple[int, int], view: Tile | None
    ) -> Fix | None:
        """Where the view lies on the map; `view` is the tile the minimap puts in the
        middle of the screen. None when nothing tells."""
        width, height = size
        centre = (width / 2, height / 2)
        centers = [s for s in things if s.name == "town_center" and whole_town_center(s.box)]
        if not self.anchored:
            # The first Town Center, seen whole near the middle of the screen, is the anchor.
            near = [
                s for s in centers
                if not s.enemy
                and abs((s.box[0] + s.box[2]) / 2 - centre[0]) < 0.2 * width
                and abs((s.box[1] + s.box[3]) / 2 - centre[1]) < 0.3 * height
            ]
            if not near:
                return None
            best = min(near, key=lambda s: math.dist(ground_point(s.box, 0, 0), centre))
            return Fix(base_plan.grid_of(best.box), "anchor")
        tile_width = self.tile_width or (
            (centers[0].box[2] - centers[0].box[0]) / _BOX_TILES if centers else 0.0
        )
        if not tile_width:
            return None
        if fix := self._by_town_center(centers, centre, view, tile_width):
            return fix
        if fix := self._by_buildings(things, centre, view, tile_width):
            return fix
        if view is None:
            return None
        rough = grid_at(centre, view, tile_width)
        if fix := self._by_resources(things, rough):
            return fix
        return Fix(rough, "minimap")

    def _by_town_center(
        self, centers: Sequence[Sighting], centre: tuple[float, float], view: Tile | None,
        width: float,
    ) -> Fix | None:
        known = [b for b in self.buildings if b.name == "town_center" and not b.enemy]
        best: tuple[float, base_plan.Grid] | None = None
        for seen in centers:
            if seen.enemy:
                continue
            middle = base_plan.grid_of(seen.box).middle
            # The box's own width is off by a few percent; the measured one is steadier.
            middle = (middle[0], seen.box[3] - 0.76 * width)
            for town in known:
                grid = grid_at(middle, town.tile, width)
                if view is None:
                    if len(known) == 1:
                        return Fix(grid, "town_center")
                    continue
                away = math.dist(grid.tile(centre), view)
                if away <= _TOWN_CENTER_AGREES and (best is None or away < best[0]):
                    best = (away, grid)
        return None if best is None else Fix(best[1], "town_center")

    def _by_buildings(
        self, things: Sequence[Sighting], centre: tuple[float, float], view: Tile | None,
        width: float,
    ) -> Fix | None:
        """The offset that lays most of the buildings seen on buildings known. Farms are
        left out: a row of them fits at every third tile."""
        votes: list[tuple[tuple[float, float], int, int]] = []  # Origin, seen, known.
        for number, seen in enumerate(things):
            edge = FOOTPRINT_TILES.get(seen.name)
            if edge is None or seen.name in ("farm", "town_center"):
                continue
            if seen.box[2] - seen.box[0] > _MERGED * edge * width:
                continue
            point = ground_point(seen.box, edge, width)
            for other, building in enumerate(self.buildings):
                if building.name != seen.name or building.status == "candidate":
                    continue
                origin = grid_at(point, building.tile, width).middle
                if view is None or math.dist(
                    base_plan.Grid(origin, width).tile(centre), view
                ) <= _MATCH_AGREES:
                    votes.append((origin, number, other))
        best: list[tuple[tuple[float, float], int, int]] = []
        for origin, _, _ in votes:
            together: dict[int, tuple[tuple[float, float], int, int]] = {}
            taken: set[int] = set()
            for vote in sorted(votes, key=lambda v: math.dist(v[0], origin)):
                if math.dist(vote[0], origin) > _SAME_OFFSET * width:
                    break
                if vote[1] not in together and vote[2] not in taken:
                    together[vote[1]] = vote
                    taken.add(vote[2])
            if len(together) > len(best):
                best = list(together.values())
        if not best:
            return None
        middle = (
            sum(v[0][0] for v in best) / len(best),
            sum(v[0][1] for v in best) / len(best),
        )
        grid = base_plan.Grid(middle, width)
        if len(best) >= 2 or (
            view is not None and math.dist(grid.tile(centre), view) <= _ONE_MATCH_AGREES
        ):
            return Fix(grid, "matched")
        return None

    def _by_resources(self, things: Sequence[Sighting], rough: base_plan.Grid) -> Fix | None:
        """Shift the minimap's guess by up to two tiles until the trees and mines seen lie
        on those known."""
        seen: dict[str, set[Cell]] = {}
        for thing in things:
            if thing.name in RESOURCES:
                box = trunks(thing.box, rough.tile_width) if thing.name == "tree" else thing.box
                seen.setdefault(thing.name, set()).update(cells_under(rough, box))
        total = sum(len(cells) for cells in seen.values())
        if total < _LINED_UP:
            return None
        known: dict[str, set[Cell]] = {name: set() for name in seen}
        for cell, resource in self.resources.items():
            if resource.sightings >= _BELIEVE and resource.name in known:
                known[resource.name].add(cell)

        def lined_up(shift: Cell) -> int:
            return sum(
                (i + shift[0], j + shift[1]) in known[name]
                for name, cells in seen.items()
                for i, j in cells
            )

        shifts = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
        best = max(shifts, key=lambda s: (lined_up(s), -abs(s[0]) - abs(s[1])))
        hits = lined_up(best)
        if hits < _LINED_UP or hits * 2 < total:
            return None
        # A shift of the seen tiles by `best` moves the screen's origin the other way.
        middle = screen_point(rough, (-best[0], -best[1]))
        return Fix(base_plan.Grid(middle, rough.tile_width), "resources")

    # -- what a view shows ---------------------------------------------------

    def measure(self, things: Sequence[Sighting]) -> None:
        for thing in things:
            if thing.name == "town_center" and not thing.enemy and whole_town_center(
                thing.box, _MEASURES
            ):
                self._widths.append((thing.box[2] - thing.box[0]) / _BOX_TILES)

    def merge(
        self, fix: Fix, things: Sequence[Sighting], size: tuple[int, int],
        visible: AbstractSet[Cell], now: float,
    ) -> None:
        """Add what one capture showed. `visible` are the tiles it shows clearly: only
        there does a thing count as missing."""
        if not fix.certain:
            return
        self.measure(things)
        width = self.tile_width or fix.grid.tile_width
        grid = base_plan.Grid(fix.grid.middle, width)
        if fix.how == "anchor" and not self.anchored:
            self.buildings.append(
                Building("town_center", (0.0, 0.0), 4, "standing", now, now, _BELIEVE)
            )
        seen_buildings = self._merge_buildings(grid, things, size, now)
        self._merge_resources(grid, things, visible)
        self._miss_buildings(seen_buildings, visible, now)
        self.explored.update(visible)
        self.clutter = {cell: until for cell, until in self.clutter.items() if until > now}
        self.refused = [r for r in self.refused if r[2] > now]
        self.version += 1

    def _merge_buildings(
        self, grid: base_plan.Grid, things: Sequence[Sighting], size: tuple[int, int], now: float
    ) -> set[int]:
        width, height = size
        seen: set[int] = set()
        for thing in things:
            edge = FOOTPRINT_TILES.get(thing.name)
            if edge is None:
                continue
            box = thing.box
            if box[2] - box[0] > _MERGED * edge * grid.tile_width:
                until = now + _CLUTTER_SECONDS
                self.clutter.update((cell, until) for cell in cells_under(grid, box))
                continue
            tile = base_plan.middle_of(grid, box, edge)
            cut = box[0] <= 2 or box[1] <= 2 or box[2] >= width - 2 or box[3] >= height - 2
            found = self._matching(thing.name, tile, edge)
            if found is None:
                if cut:
                    continue  # Where it stands can't be read from a part of it.
                self._numbers += 1
                found = Building(
                    thing.name, tile, edge, "candidate", now, now, number=self._numbers
                )
                self.buildings.append(found)
            if id(found) in seen:
                continue
            seen.add(id(found))
            found.sightings += 1
            found.misses, found.missed_since, found.last_seen = 0, None, now
            found.enemy_sightings += thing.enemy
            if not cut and found.name == thing.name and found.name != "town_center":
                found.spots[tile] += 1
                common, times = found.spots.most_common(1)[0]
                # The click's tile holds until the detector disagrees three times.
                if times >= (3 if found.ours else 1) and times > found.spots[found.tile]:
                    found.tile = common
            if (
                found.status == "candidate"
                and found.sightings >= _BELIEVE
                and not self._taken_by_another(found)
            ):
                found.status = "standing"
                self._clear_ground(found)
            elif found.status in ("placed", "foundation") and found.sightings >= 3:
                found.status = "standing"
        self._join_doubles(seen)
        return seen

    def _join_doubles(self, seen: set[int]) -> None:
        """One building read a tile or two apart in turns, as a mill with its sails: two of a
        name so near, never seen in the same capture, are one."""
        together = [b for b in self.buildings if id(b) in seen]
        for building in together:
            building.beside.update(b.number for b in together if b is not building)
        for building in list(self.buildings):
            if id(building) not in seen:
                continue
            for other in list(self.buildings):
                if (
                    other is building
                    or other.name != building.name
                    or other.number in building.beside
                    or building.number in other.beside
                    or max(abs(other.tile[0] - building.tile[0]), abs(other.tile[1] - building.tile[1]))
                    > building.edge
                    or (other.ours, other.sightings) > (building.ours, building.sightings)
                ):
                    continue
                building.sightings += other.sightings
                building.spots.update(other.spots)
                building.beside.update(other.beside)
                if other.status == "standing":
                    building.status = "standing"
                self.buildings.remove(other)

    def _matching(self, name: str, tile: Tile, edge: int) -> Building | None:
        near = [
            (max(abs(b.tile[0] - tile[0]), abs(b.tile[1] - tile[1])), b)
            for b in self.buildings
        ]
        same = [(away, b) for away, b in near if b.name == name and away <= 0.75 * edge]
        if same:
            return min(same, key=lambda pair: pair[0])[1]
        # The detector calls a building by another's name now and then: what covers half of
        # it is that building.
        cells = set(base_plan.cells_of(tile, edge))
        for _away, building in near:
            if building.status == "candidate":
                continue
            shared = len(cells.intersection(base_plan.cells_of(building.tile, building.edge)))
            if shared * 2 >= min(len(cells), building.edge**2):
                return building
        return None

    def _taken_by_another(self, building: Building) -> bool:
        """Whether a building seen twice as often stands on half of its ground: the
        detector took one for another."""
        cells = set(base_plan.cells_of(building.tile, building.edge))
        return any(
            other is not building
            and other.status != "candidate"
            and other.sightings >= 2 * building.sightings
            and 2 * len(cells.intersection(base_plan.cells_of(other.tile, other.edge)))
            >= min(len(cells), other.edge**2)
            for other in self.buildings
        )

    def _miss_buildings(self, seen: set[int], visible: AbstractSet[Cell], now: float) -> None:
        kept = []
        for building in self.buildings:
            if building.status == "candidate" and now - building.last_seen > _CANDIDATE_SECONDS:
                continue
            cells = base_plan.cells_of(building.tile, building.edge)
            if id(building) in seen or not all(cell in visible for cell in cells):
                kept.append(building)
                continue
            building.misses += 1
            if building.missed_since is None:
                building.missed_since = now
            if not self._gone(building, now):
                kept.append(building)
        self.buildings = kept

    @staticmethod
    def _gone(building: Building, now: float) -> bool:
        if building.name == "town_center" and building.tile == (0.0, 0.0):
            return False  # The anchor.
        missed_for = now - (building.missed_since or now)
        match building.status:
            case "candidate":
                return building.misses >= _DROP_CANDIDATE
            case "placed":
                return building.misses >= _DROP_PLACEMENT and now - building.first_seen >= _UNSEEN_SECONDS
            case "foundation":
                return building.misses >= _DROP_BUILDING and now - building.first_seen >= _UNSEEN_SECONDS
            case _:
                return building.misses >= _DROP_BUILDING and missed_for >= _GONE_SECONDS

    def _merge_resources(
        self, grid: base_plan.Grid, things: Sequence[Sighting], visible: AbstractSet[Cell]
    ) -> None:
        under: dict[Cell, str] = {}
        for thing in things:
            if thing.name in RESOURCES:
                box = trunks(thing.box, grid.tile_width) if thing.name == "tree" else thing.box
                under.update((cell, thing.name) for cell in cells_under(grid, box))
        built = self._built_cells()
        for cell, name in under.items():
            if cell in built:
                continue
            resource = self.resources.get(cell)
            if resource is not None and resource.name != name and resource.sightings > 1:
                # One misread doesn't rename a mine: what was seen more often holds.
                resource.sightings -= 1
                resource.misses = 0
                continue
            if resource is None or resource.name != name:
                resource = self.resources[cell] = Resource(name)
            resource.sightings = min(resource.sightings + 1, _MOST_SIGHTINGS)
            resource.misses = 0
        # A tile beside one seen is not missing: the boxes move by part of a tile.
        near = {(i + a, j + b) for i, j in under for a in (-1, 0, 1) for b in (-1, 0, 1)}
        for cell, resource in list(self.resources.items()):
            if cell not in visible or cell in near:
                continue
            resource.misses += 1
            limit = _DROP_RESOURCE if resource.sightings >= _BELIEVE else _DROP_CANDIDATE
            if resource.misses >= limit:
                del self.resources[cell]

    def _built_cells(self) -> set[Cell]:
        return {
            cell
            for b in self.buildings
            if b.status != "candidate"
            for cell in base_plan.cells_of(b.tile, b.edge)
        }

    def _clear_ground(self, building: Building) -> None:
        """No tree or mine stands where a building does."""
        for cell in base_plan.cells_of(building.tile, building.edge):
            self.resources.pop(cell, None)

    # -- what the agent did --------------------------------------------------

    def at(self, name: str, tile: Tile) -> Building | None:
        found = [
            b for b in self.buildings
            if b.name == name and max(abs(b.tile[0] - tile[0]), abs(b.tile[1] - tile[1])) <= 1
        ]
        return min(found, key=lambda b: math.dist(b.tile, tile), default=None)

    def record_placed(self, name: str, tile: Tile, now: float) -> None:
        """A placement clicked: it holds its ground before the detector sees it."""
        edge = FOOTPRINT_TILES.get(name, 3)
        building = self.at(name, tile)
        if building is None:
            self._numbers += 1
            building = Building(name, tile, edge, "placed", now, now, ours=True, number=self._numbers)
            self.buildings.append(building)
            self._clear_ground(building)
        elif building.status == "candidate":
            building.status, building.ours, building.first_seen = "placed", True, now
        self.version += 1

    def record_status(self, name: str, tile: Tile, status: Status) -> None:
        if (building := self.at(name, tile)) is not None and building.status != "standing":
            building.status = status
            self.version += 1

    def refuse(self, name: str, tile: Tile, now: float) -> None:
        """The game would not have it there: nothing stands, and the ground is avoided."""
        building = self.at(name, tile)
        if building is not None and building.status == "placed":
            self.buildings.remove(building)
        self.refused.append((tile, FOOTPRINT_TILES.get(name, 3), now + _REFUSED_SECONDS))
        self.version += 1

    def unplace(self, name: str, tile: Tile) -> None:
        """A click that paid for nothing: what was noted there comes off, the ground stays open."""
        building = self.at(name, tile)
        if building is not None and building.status == "placed":
            self.buildings.remove(building)
            self.version += 1

    def forget(self, name: str) -> None:
        """A building the game no longer has: the one missed longest of its kind."""
        standing = [b for b in self.buildings if b.name == name]
        if standing:
            self.buildings.remove(max(standing, key=lambda b: (b.misses, -b.last_seen)))
            self.version += 1

    def add_walls(self, cells: Iterable[Cell]) -> None:
        self.walls.update(cells)
        self.version += 1

    def set_far(
        self, far: Mapping[Cell, str], water: frozenset[Cell], explored: frozenset[Cell],
        bounds: tuple[float, float, float, float] | None,
    ) -> None:
        """Take what the minimap shows now: it drops what was mined out or felled."""
        self.far, self.water, self.far_explored = dict(far), water, explored
        self.bounds = bounds
        self.version += 1

    def snapshot(self, now: float) -> MapSnapshot:
        resources = {
            cell: r.name for cell, r in self.resources.items() if r.sightings >= _BELIEVE
        }
        # The minimap's view of a mine or bush the detector has placed is dropped: it lies a
        # tile off now and then, and doubled it.
        doubled = {
            (name, i + a, j + b)
            for (i, j), name in resources.items()
            if name != "tree"
            for a in range(-4, 5)
            for b in range(-4, 5)
        }
        far = {
            cell: name
            for cell, name in self.far.items()
            if cell not in resources and (name, *cell) not in doubled
        }
        built = self._built_cells()
        for cell in built:
            far.pop(cell, None)
        return MapSnapshot(
            self.version,
            self.anchored,
            self.tile_width,
            tuple(
                Known(b.name, b.tile, b.edge, b.status, b.enemy)
                for b in self.buildings
                if b.status != "candidate"
            ),
            MappingProxyType(resources),
            MappingProxyType(far),
            self.water,
            frozenset(self.walls),
            frozenset(self.explored) | self.far_explored,
            tuple((tile, edge) for tile, edge, until in self.refused if until > now),
            frozenset(cell for cell, until in self.clutter.items() if until > now),
            self.bounds,
        )


__all__ = [
    "EMPTY", "FOOTPRINT_TILES", "RESOURCES", "Building", "Cell", "Fix", "Known", "MapSnapshot",
    "Sighting", "Status", "WorldMap", "cells_under", "grid_at", "ground_point", "screen_point",
    "trunks", "whole_town_center",
]
