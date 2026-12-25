"""Keeps the match's map and building plan up to date, beside the game.

`world_map` holds what is known and `build_planner` decides what goes where; neither reads a
picture. Here each capture is read: where its view lies (a Town Center, buildings known, or
the minimap's frame around the view), which tiles it shows clearly, and what the minimap
says of the rest of the map. That runs on a thread of its own, on the latest capture only, so
no order ever waits for it; an order reads the ready snapshot and plan.

Without `start` (tests, scenarios) each capture is merged where it is handed over, and no plan
is made beforehand: an order then decides from the map at that moment.
"""

from __future__ import annotations

import io
import math
import statistics
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import structlog
from PIL import Image

from . import build_planner, minimap, world_map
from .base_plan import Grid
from .camera_motion import MOBILE_CLASSES
from .hud_layout import Rect

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from numpy.typing import NDArray

    from .base_plan import Tile
    from .hud_layout import HudLayout
    from .world_map import Cell, Fix, MapSnapshot, Sighting

log = structlog.stdlib.get_logger()

# The map's side in tiles, as far as the minimap's scale shows it: measured on a 120 or 144
# map of 24 December it was 133, so it is measured, not taken from the game's sizes.
_SIDES = (90.0, 280.0)
# Views this far apart, in map widths, measure the side better than the view's frame does.
_FAR_ENOUGH = 0.04
_SIDES_KEPT = 15
_TERRAIN_SECONDS = 5.0
_REPLAN_SECONDS = 10.0
_COMPACT_SECONDS = 1.0
# A capture without a change of note replans only now and then.
_MATERIAL_RESOURCES = 12
_UNEXPLORED_LUMA = 70.0  # As the executor judges black ground.
_LUMA_STEP = 8


@dataclass(frozen=True, slots=True)
class _Capture:
    things: tuple[Sighting, ...]
    frame: bytes
    camera: int
    layout: HudLayout
    size: tuple[int, int]
    at: float


def sightings(
    entities: Iterable[Mapping[str, object]], enemies: frozenset[str] = frozenset()
) -> list[Sighting]:
    """What stands still in a set of detections; what the agent added itself is left out."""
    found = []
    for entity in entities:
        name, box = entity.get("seen_as", entity.get("class")), entity.get("bbox")
        identifier = str(entity.get("id", ""))
        if (
            not isinstance(name, str)
            or name in MOBILE_CLASSES
            or identifier.startswith(("known_farm_", "ordered_"))
            or not isinstance(box, (list, tuple))
            or len(box) != 4
        ):
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        found.append(world_map.Sighting(name, (x0, y0, x1, y1), identifier in enemies))
    return found


def decode(frame: bytes) -> NDArray[np.uint8] | None:
    if not frame:
        return None
    try:
        with Image.open(io.BytesIO(frame)) as image:
            return np.asarray(image.convert("RGB"))
    except (OSError, ValueError) as error:
        log.debug("map_frame_unreadable", error=str(error))
        return None


class MapKeeper:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.map = world_map.WorldMap()
        self.enemy: tuple[float, float] | None = None  # Its direction from the base.
        self.plan = build_planner.Plan()
        self.snapshot: MapSnapshot = world_map.EMPTY
        self._clock = clock
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._pending: _Capture | None = None
        self._thread: threading.Thread | None = None
        self._stopping = False
        self._fix: tuple[int, Fix] | None = None  # Camera revision, and where its view lay.
        # The tile in the screen's middle and the minimap's view frame there, last seen with
        # a Town Center in view; the map's side in tiles.
        self._calibration: tuple[Tile, tuple[float, float]] | None = None
        self._side = 0.0
        self._sides: deque[float] = deque(maxlen=_SIDES_KEPT)
        self._terrain_at = float("-inf")
        self._planned_at = float("-inf")
        self._planned_for: tuple[object, ...] = ()
        self._compact: dict[str, object] | None = None
        self._compact_at = float("-inf")
        self._layout: tuple[HudLayout, tuple[int, int]] | None = None
        self.fixes: Counter[str] = Counter()

    # -- the thread ----------------------------------------------------------

    def start(self) -> None:
        if self._thread is None:
            self._stopping = False
            self._thread = threading.Thread(target=self._run, name="map-planner", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        while not self._stopping:
            self._wake.wait(timeout=_REPLAN_SECONDS)
            self._wake.clear()
            try:
                capture, self._pending = self._pending, None
                if capture is not None:
                    self._merge(capture)
                self._replan_if_due()
            except Exception as exc:  # The map is an aid: it must never end a game.
                log.warning("planner_failed", error_type=type(exc).__name__, error=repr(exc))

    # -- what comes in -------------------------------------------------------

    def observe(
        self,
        entities: Sequence[Mapping[str, object]],
        frame: bytes,
        camera: int,
        layout: HudLayout,
        size: tuple[int, int],
        enemies: frozenset[str] = frozenset(),
    ) -> None:
        """A new capture: its detections and its picture. Returns at once with the thread."""
        capture = _Capture(
            tuple(sightings(entities, enemies)), frame, camera, layout, size, self._clock()
        )
        self._layout = layout, size
        if self._thread is None:
            self._merge(capture)
        else:
            self._pending = capture
            self._wake.set()

    def _view_tile(self, rgb: NDArray[np.uint8] | None) -> Tile | None:
        """The tile the minimap puts in the middle of the screen."""
        if rgb is None or self._calibration is None or not self._side:
            return None
        rect = minimap.view_rect(rgb)
        if rect is None:
            return None
        tile, ref = self._calibration
        now = minimap.place_of(rgb, (round((rect.x0 + rect.x1) / 2), round((rect.y0 + rect.y1) / 2)))
        then = minimap.place_of(rgb, (round(ref[0]), round(ref[1])))
        return (
            tile[0] + (now[0] - then[0]) * self._side,
            tile[1] + (now[1] - then[1]) * self._side,
        )

    def _calibrate(self, rgb: NDArray[np.uint8], fix: Fix, size: tuple[int, int]) -> None:
        rect = minimap.view_rect(rgb)
        width = self.map.tile_width or fix.grid.tile_width
        if rect is None or not width:
            return
        x, y = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
        tile = fix.grid.tile((size[0] / 2, size[1] / 2))
        previous, self._calibration = self._calibration, (tile, (x, y))
        if not self._side:
            left = minimap.place_of(rgb, (round(rect.x0), round(y)))
            right = minimap.place_of(rgb, (round(rect.x1), round(y)))
            across = (right[0] - left[0]) - (right[1] - left[1])  # x less y, in map sides.
            if across > 0:
                self._side = min(max(2 * size[0] / (width * across), _SIDES[0]), _SIDES[1])
                log.info("map_side_measured", side=round(self._side))
        elif previous is not None:
            now = minimap.place_of(rgb, (round(x), round(y)))
            then = minimap.place_of(rgb, (round(previous[1][0]), round(previous[1][1])))
            moved = (now[0] - then[0], now[1] - then[1])
            if (far := math.hypot(*moved)) >= _FAR_ENOUGH:
                along = (tile[0] - previous[0][0]) * moved[0] + (tile[1] - previous[0][1]) * moved[1]
                if _SIDES[0] <= along / far**2 <= _SIDES[1]:
                    self._sides.append(along / far**2)
                    self._side = statistics.median(self._sides)

    def locate(
        self, entities: Sequence[Mapping[str, object]], frame: bytes, size: tuple[int, int]
    ) -> Fix | None:
        """Where a view lies, without merging it."""
        rgb = decode(frame)
        with self._lock:
            return self.map.locate(sightings(entities), size, self._view_tile(rgb))

    def _visible(self, capture: _Capture, rgb: NDArray[np.uint8] | None, fix: Fix) -> set[Cell]:
        """The tiles this capture shows clearly: on the map's part of the screen, explored,
        and behind no building."""
        width, height = capture.size
        grid = Grid(fix.grid.middle, self.map.tile_width or fix.grid.tile_width)
        margin = grid.tile_width / 4
        corners = [grid.tile((x, y)) for x in (0, width) for y in (0, height)]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        hiding = [
            Rect(*s.box) for s in capture.things if s.name in world_map.FOOTPRINT_TILES
        ]
        luma = None if rgb is None else rgb[::_LUMA_STEP, ::_LUMA_STEP].mean(axis=2)
        found: set[Cell] = set()
        for i in range(math.floor(min(xs)), math.ceil(max(xs))):
            for j in range(math.floor(min(ys)), math.ceil(max(ys))):
                x, y = world_map.screen_point(grid, (i + 0.5, j + 0.5))
                area = Rect(x - 2 * margin, y - margin, x + 2 * margin, y + margin)
                if not capture.layout.clear_of_panels(area):
                    continue
                if any(box.contains((x, y)) for box in hiding):
                    continue
                if luma is not None:
                    row, column = int(y) // _LUMA_STEP, int(x) // _LUMA_STEP
                    patch = luma[max(row - 2, 0) : row + 3, max(column - 4, 0) : column + 5]
                    if not patch.size or float(patch.mean()) < _UNEXPLORED_LUMA:
                        continue
                found.add((i, j))
        return found

    def _merge(self, capture: _Capture) -> None:
        started = time.perf_counter()
        rgb = decode(capture.frame)
        view = self._view_tile(rgb)
        with self._lock:
            fix = self.map.locate(capture.things, capture.size, view)
        if fix is None:
            self.fixes["unplaced"] += 1
            self._fix = None
            return
        self.fixes[fix.how] += 1
        self._fix = capture.camera, fix
        if not fix.certain:
            return
        visible = self._visible(capture, rgb, fix)
        with self._lock:
            self.map.merge(fix, capture.things, capture.size, visible, capture.at)
            if rgb is not None and fix.how in ("anchor", "town_center"):
                self._calibrate(rgb, fix, capture.size)
        if rgb is not None and capture.at - self._terrain_at >= _TERRAIN_SECONDS:
            self._read_terrain(rgb, capture.at)
        self._publish(capture.at)
        log.debug(
            "map_merged", how=fix.how, visible=len(visible), things=len(capture.things),
            ms=round((time.perf_counter() - started) * 1000, 1),
        )

    def _read_terrain(self, rgb: NDArray[np.uint8], now: float) -> None:
        """The minimap's forests, mines, stone and water, in the map's tiles."""
        if self._calibration is None or not self._side:
            return
        self._terrain_at = now
        tile, ref = self._calibration
        then = np.array(minimap.place_of(rgb, (round(ref[0]), round(ref[1]))))
        side = self._side
        low = -then * side + tile
        # Every tile of the map is looked up where it lies on the minimap, so none is skipped.
        across = np.arange(math.floor(low[0]), math.ceil(low[0] + side))
        down = np.arange(math.floor(low[1]), math.ceil(low[1] + side))
        tiles = np.stack(np.meshgrid(across, down, indexing="ij"), axis=-1).reshape(-1, 2)
        layers = minimap.terrain(rgb, (tiles + 0.5 - tile) / side + then)

        def cells(name: str) -> set[Cell]:
            return set(map(tuple, tiles[layers[name]].tolist()))

        far: dict[Cell, str] = {}
        for name in ("tree", "stone_mine", "gold_mine"):
            far.update(dict.fromkeys(cells(name), name))
        bounds = (float(low[0]), float(low[1]), float(low[0]) + side, float(low[1]) + side)
        with self._lock:
            self.map.set_far(
                far, frozenset(cells("water")), frozenset(cells("explored")), bounds
            )

    # -- what the agent did --------------------------------------------------

    def placed(self, name: str, tile: Tile) -> None:
        with self._lock:
            self.map.record_placed(name, tile, self._clock())
        self._changed()

    def paid(self, name: str, tile: Tile) -> None:
        with self._lock:
            self.map.record_status(name, tile, "foundation")
        self._changed()

    def refused(self, name: str, tile: Tile) -> None:
        with self._lock:
            self.map.refuse(name, tile, self._clock())
        log.info("placement_refused", building=name, tile=list(tile))
        self._changed()

    def unplaced(self, name: str, tile: Tile) -> None:
        with self._lock:
            self.map.unplace(name, tile)
        self._changed()

    def gone(self, name: str) -> None:
        with self._lock:
            self.map.forget(name)
        self._changed()

    def walled(self, cells: Iterable[Cell]) -> None:
        with self._lock:
            self.map.add_walls(cells)
        self._changed()

    def _changed(self) -> None:
        """Show what the agent did at once, and plan anew soon."""
        self._publish(self._clock())
        self._planned_for = ()
        self._wake.set()

    # -- what goes out -------------------------------------------------------

    def _publish(self, now: float) -> None:
        with self._lock:
            self.snapshot = self.map.snapshot(now)

    def fix_for(self, camera: int) -> Fix | None:
        """Where the view of camera revision `camera` lies, if that is known for certain."""
        found = self._fix
        if found is None or found[0] != camera or not found[1].certain:
            return None
        return found[1]

    def seen_from_home(self) -> Callable[[Tile, int], bool] | None:
        """Whether a building would be clickable in the Town Center's view."""
        if self._layout is None or not self.map.tile_width:
            return None
        layout, (width, height) = self._layout
        grid = Grid((width / 2, 0.49 * height), self.map.tile_width)

        def seen(tile: Tile, edge: int) -> bool:
            x, y = world_map.screen_point(grid, tile)
            half = edge * grid.tile_width / 2
            return layout.clear_of_panels(Rect(x - half, y - half / 2, x + half, y + half / 2))

        return seen

    def _replan_if_due(self) -> None:
        snapshot = self.snapshot
        if not snapshot.anchored:
            return
        key = (
            tuple(sorted((b.name, b.tile) for b in snapshot.buildings)),
            len(snapshot.refused),
            (len(snapshot.resources) + len(snapshot.far)) // _MATERIAL_RESOURCES,
        )
        now = self._clock()
        if key == self._planned_for and now - self._planned_at < _REPLAN_SECONDS:
            return
        self._planned_for = key
        self.replan()

    def replan(self) -> build_planner.Plan:
        snapshot, now = self.snapshot, self._clock()
        self.plan = build_planner.make_plan(snapshot, enemy=self.enemy, seen=self.seen_from_home())
        self._planned_at = now
        counts = Counter(b.name for b in snapshot.buildings)
        log.info(
            "planner_updated", spots=len(self.plan.spots), ms=self.plan.took_ms,
            buildings=dict(counts), resources=len(snapshot.resources), minimap=len(snapshot.far),
            refused=len(snapshot.refused), views=dict(self.fixes),
            next=[(s.building, *s.tile) for s in self.plan.spots if s.building != "farm"][:4],
        )
        return self.plan

    def compact(self) -> dict[str, object] | None:
        """The map for the window: small, and made at most once a second."""
        now = self._clock()
        if now - self._compact_at >= _COMPACT_SECONDS:
            self._compact_at = now
            self._compact = compact_map(self.snapshot, self.plan)
        return self._compact


def runs(cells: Iterable[Cell]) -> list[list[int]]:
    """Tiles as rows: [y, first x, last x] for each stretch without a gap."""
    found: list[list[int]] = []
    for y, x in sorted((j, i) for i, j in cells):
        if found and found[-1][0] == y and found[-1][2] == x - 1:
            found[-1][2] = x
        else:
            found.append([y, x, x])
    return found


def compact_map(snapshot: MapSnapshot, plan: build_planner.Plan) -> dict[str, object] | None:
    if not snapshot.anchored:
        return None
    kinds: dict[str, set[Cell]] = {}
    for layer in (snapshot.far, snapshot.resources):
        for cell, name in layer.items():
            kinds.setdefault(name, set()).add(cell)
    return {
        "version": snapshot.version,
        "bounds": None if snapshot.bounds is None else [round(v) for v in snapshot.bounds],
        "explored": runs(snapshot.explored),
        "water": runs(snapshot.water),
        "resources": {name: runs(cells) for name, cells in kinds.items()},
        "walls": runs(snapshot.walls),
        "ring": runs(plan.walls),
        "buildings": [
            [b.name, b.tile[0], b.tile[1], b.edge, b.status, int(b.enemy)]
            for b in snapshot.buildings
        ],
        "planned": [[s.number, s.building, s.tile[0], s.tile[1], s.edge] for s in plan.spots],
    }


__all__ = ["MapKeeper", "compact_map", "decode", "runs", "sightings"]
