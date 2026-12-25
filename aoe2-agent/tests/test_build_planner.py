"""The plan of what to build where, and the orders that follow it.

Buildings are decided beforehand from the match's map: farms round the Town Center, camps at
their resources, the next Town Center by mines and forest. No building goes up by chance.
"""

from __future__ import annotations

import asyncio
import io
import itertools
import math
import time
from types import MappingProxyType

import pytest
from gameplay_agent import base_plan, build_planner, hud_layout, orders
from gameplay_agent import executor as ex
from gameplay_agent.world_map import FOOTPRINT_TILES, Known, MapSnapshot
from PIL import Image
from structlog.testing import capture_logs

from tests.test_executor import fake_pyautogui  # noqa: F401


def _patch(name, x0, y0, size):
    return {(x0 + i, y0 + j): name for i in range(size) for j in range(size)}


_RESOURCES = {
    **_patch("tree", -14, -4, 6),
    **_patch("gold_mine", 7, -10, 3),
    **_patch("berry_bush", -4, 8, 2),
    **_patch("gold_mine", 26, 3, 4),
    **_patch("stone_mine", 30, -4, 3),
    **_patch("tree", 22, 8, 7),
}
_EXPLORED = frozenset((i, j) for i in range(-45, 45) for j in range(-45, 45))


def _snapshot(resources=_RESOURCES, buildings=(), refused=()):
    known = (
        Known("town_center", (0.0, 0.0), 4, "standing", enemy=False),
        *(Known(name, tile, FOOTPRINT_TILES[name], "standing", enemy=False) for name, tile in buildings),
    )
    return MapSnapshot(
        1, True, 96.0, known, MappingProxyType(dict(resources)), MappingProxyType({}),
        frozenset(), frozenset(), _EXPLORED, tuple(refused), frozenset(), (-60, -60, 60, 60),
    )


def _cells(tile, edge):
    return set(base_plan.cells_of(tile, edge))


def test_no_two_places_of_the_plan_overlap_or_lie_on_anything():
    plan = build_planner.make_plan(_snapshot())
    ground = [_cells(spot.tile, spot.edge) for spot in plan.spots]
    assert len(plan.spots) > 15
    assert [spot.number for spot in plan.spots] == list(range(1, len(plan.spots) + 1))
    for one, other in itertools.combinations(ground, 2):
        assert not one & other
    for cells in ground:
        assert not cells & set(_RESOURCES)
        assert not cells & _cells((0.0, 0.0), 4)


def test_the_first_farms_lie_against_the_town_center():
    farms = [s.tile for s in build_planner.make_plan(_snapshot()).spots if s.building == "farm"]
    assert len(farms) >= 8
    assert all(max(abs(x), abs(y)) == 3.5 for x, y in farms[:8])


def test_camps_and_the_next_town_center_go_by_their_resources():
    plan = build_planner.make_plan(_snapshot())
    lumber = plan.tiles_for("lumber_camp")[0]
    assert any(
        _RESOURCES.get(cell) == "tree" for cell in base_plan.cells_of(lumber, 4)
    )
    town = plan.tiles_for("town_center")[0]
    assert math.hypot(*town) >= 16
    assert math.dist(town, (28.0, 2.0)) <= 14  # The far gold, stone and forest.


def test_a_refused_place_gives_way_to_the_next():
    before = _snapshot()
    plan = build_planner.make_plan(before)
    first = build_planner.choose(before, plan, "house")
    assert first.source == "queue"
    after = _snapshot(refused=[(first.tiles[0], 2)])
    second = build_planner.choose(after, plan, "house")
    assert second.tiles and second.tiles[0] != first.tiles[0]
    assert first.tiles[0] not in second.tiles
    assert first.tiles[0] not in build_planner.make_plan(after).tiles_for("house")


def test_a_queued_place_built_on_meanwhile_is_not_offered():
    plan = build_planner.make_plan(_snapshot())
    first = plan.tiles_for("house")[0]
    chosen = build_planner.choose(_snapshot(buildings=[("house", first)]), plan, "house")
    assert first not in chosen.tiles


def test_a_camp_is_planned_anew_once_its_forest_is_gone():
    plan = build_planner.make_plan(_snapshot())
    felled = {cell: name for cell, name in _RESOURCES.items() if not (name == "tree" and cell[0] < 0)}
    chosen = build_planner.choose(
        _snapshot(felled), plan, "lumber_camp", serves=frozenset({"tree"}), view=(25.0, 11.0)
    )
    assert chosen.tiles and chosen.source == "on_demand"
    assert all(tile[0] > 10 for tile in chosen.tiles)  # At the forest that is left.


def test_a_building_nobody_planned_is_still_placed_from_the_map():
    chosen = build_planner.choose(_snapshot(), build_planner.Plan(), "market")
    assert chosen.source == "on_demand" and chosen.tiles
    assert not _cells(chosen.tiles[0], 4) & set(_RESOURCES)


def test_an_order_reads_the_ready_plan_in_no_time_and_a_plan_is_made_quickly():
    snapshot = _snapshot()
    started = time.perf_counter()
    plan = build_planner.make_plan(snapshot)
    assert time.perf_counter() - started < 2.0
    best = math.inf
    for _ in range(20):
        started = time.perf_counter()
        assert build_planner.choose(snapshot, plan, "house").source == "queue"
        best = min(best, time.perf_counter() - started)
    assert best < 0.002


# -- the orders ---------------------------------------------------------------

_TILE = 150.0


def _entity(name, x, y, width, height):
    return {
        "id": f"{name}-{round(x)}-{round(y)}", "class": name, "raw_class_name": name,
        "center": (x, y), "bbox": [x - width / 2, y - height, x + width / 2, y],
    }


def _see_home():
    """A frame with the Town Center in the middle of the screen, as perception hands it over."""
    width, height = ex._window_size()
    town = 3.85 * _TILE
    x, foot = width / 2, height / 2 + 0.76 * _TILE
    picture = io.BytesIO()
    Image.new("RGB", (width, height), (100, 105, 80)).save(picture, format="PNG")
    ex.set_detected_entities([_entity("town_center", x, foot, town, 0.65 * town)])
    ex.set_ground_frame(picture.getvalue())


@pytest.mark.usefixtures("fake_pyautogui")
def test_an_order_is_placed_where_the_map_says_and_noted_on_it():
    _see_home()
    keeper = ex.current_ledger().keeper
    assert keeper.snapshot.anchored
    keeper.replan()
    with capture_logs() as logs:
        points = ex.placement_candidates("q")  # A house.
        assert points
        tile = ex._note_on_map("house", points[0])
    assert tile == keeper.plan.tiles_for("house")[0] or tile in keeper.plan.tiles_for("house")
    placed = next(entry for entry in logs if entry["event"] == "planned_placement")
    assert placed["building"] == "house" and placed["source"] == "queue"
    assert ("house", tile) in {(b.name, b.tile) for b in keeper.snapshot.buildings}
    assert not any(entry["event"] == "unplanned_placement" for entry in logs)
    # The next house goes elsewhere, and so does the one after a refusal.
    second = ex._tile_of("house", ex.placement_candidates("q")[0])
    assert second != tile
    keeper.refused("house", second)
    assert ex._tile_of("house", ex.placement_candidates("q")[0]) not in (tile, second)


@pytest.mark.usefixtures("fake_pyautogui")
def test_a_click_the_planner_did_not_choose_says_so():
    with capture_logs() as logs:
        assert ex._note_on_map("house", (600, 600)) is None
    assert logs[-1]["event"] == "unplanned_placement" and logs[-1]["reason"] == "no map yet"
    _see_home()
    with capture_logs() as logs:
        assert ex._note_on_map("house", (600, 600)) is not None
    assert logs[-1]["event"] == "unplanned_placement" and logs[-1]["reason"] == "not from the planner"


@pytest.mark.usefixtures("fake_pyautogui")
def test_farms_come_from_the_map_alone():
    _see_home()
    keeper = ex.current_ledger().keeper
    keeper.replan()
    footprint = ex._footprint("farm")
    spots = ex._farm_spots(footprint, 6)
    assert len(spots) == 6
    grid = ex._map_fix().grid
    for point in spots:
        x, y = grid.tile(point)
        assert max(abs(x), abs(y)) == pytest.approx(3.5, abs=0.2)


@pytest.mark.usefixtures("fake_pyautogui")
def test_the_view_moves_to_the_planned_town_center(monkeypatch):
    _see_home()
    keeper = ex.current_ledger().keeper
    keeper.map.far = {cell: name for cell, name in _RESOURCES.items() if cell[0] > 20}
    keeper.map.explored.update(_EXPLORED)
    keeper._publish(1.0)
    keeper.replan()
    moved = []

    async def bring(point, _capture):
        moved.append(point)
        return False

    monkeypatch.setattr(ex, "_bring_to_centre", bring)
    monkeypatch.setattr(ex, "_preview_capture_fn", object())
    town = next(spec for spec in ex.BUILDINGS.values() if spec.subject == "town_center")
    asyncio.run(ex._bring_planned_spot(ex.ECON_MENU, town.key))
    tile = keeper.plan.tiles_for("town_center")[0]
    assert moved == [ex._map_fix().grid.point(tile)]
    moved.clear()
    asyncio.run(ex._bring_planned_spot(ex.ECON_MENU, "q"))  # A house: room is in view.
    assert not moved


@pytest.mark.usefixtures("fake_pyautogui")
def test_a_placement_the_game_refused_marks_the_map():
    _see_home()
    keeper = ex.current_ledger().keeper
    keeper.replan()
    point = ex.placement_candidates("q")[0]
    tile = ex._note_on_map("house", point)
    pending = ex._PendingPlacement("house", "wood", 25, 200, 1, map_tile=tile)
    with capture_logs() as logs:
        ex._refuse_placement(pending)
    assert any(entry["event"] == "placement_refused" for entry in logs)
    assert keeper.snapshot.refused_at(tile, 2)
    assert ("house", tile) not in {(b.name, b.tile) for b in keeper.snapshot.buildings}


@pytest.mark.usefixtures("fake_pyautogui")
def test_the_first_lumber_camp_goes_to_a_forest_and_never_to_a_single_tree():
    _see_home()
    keeper = ex.current_ledger().keeper
    ex.observe_age("Dark Age")
    ex.current_ledger().population = (8, 15)
    keeper.map.explored.update(_EXPLORED)
    trees = frozenset({"tree"})

    def tiles(cells):
        keeper.map.far = dict.fromkeys(cells, "tree")
        keeper._publish(1.0)
        keeper.replan()
        return ex._choice("lumber_camp", ex._map_fix().grid, trees, None).tiles

    lone, forest = [(7, 3)], [(i, j) for i in range(-6, -2) for j in range(-14, -11)]
    assert not tiles(lone)  # The scout has yet to find the forest.
    found = tiles([*lone, *forest])
    assert found and all(tile[1] < -5 for tile in found)
    ex.current_ledger().population = (20, 25)
    assert tiles(lone)  # There is nothing better.


@pytest.mark.usefixtures("fake_pyautogui")
def test_food_the_detector_misses_is_taken_from_the_map():
    _see_home()
    keeper = ex.current_ledger().keeper
    keeper.map.explored.update(_EXPLORED)
    berries = {(i, j): "berry_bush" for i in range(5, 7) for j in (3, 4)}
    known = _snapshot(resources=berries)
    keeper.snapshot = known
    middle = tuple(side / 2 for side in ex._window_size())
    assert asyncio.run(ex._gather_target_in_reach("food", middle)) is None  # No mill there.
    keeper.snapshot = _snapshot(resources=berries, buildings=[("mill", (4.0, 6.0))])
    target = asyncio.run(ex._gather_target_in_reach("food", middle))
    assert target is not None and target.class_name == "berry_bush"
    x, y = ex._map_fix().grid.tile(target.point)
    assert (math.floor(x), math.floor(y)) in berries


@pytest.mark.usefixtures("fake_pyautogui")
def test_the_view_moves_to_berries_out_of_sight_before_a_mill_is_placed(monkeypatch):
    _see_home()
    keeper = ex.current_ledger().keeper
    # Far below the view: the mill once went up for farms instead, across the town.
    keeper.map.far = dict.fromkeys(((i, j) for i in range(11, 14) for j in (11, 12)), "berry_bush")
    keeper.map.explored.update(_EXPLORED)
    keeper._publish(1.0)
    keeper.replan()
    moved = []

    async def bring(point, _capture):
        moved.append(point)
        return False

    monkeypatch.setattr(ex, "_bring_to_centre", bring)
    monkeypatch.setattr(ex, "_preview_capture_fn", object())
    mill = next(spec for spec in ex.BUILDINGS.values() if spec.subject == "mill")
    assert not ex._planned_spots(ex.ECON_MENU, mill.key)
    asyncio.run(ex._bring_planned_spot(ex.ECON_MENU, mill.key))
    assert moved


def test_orders_keep_off_the_map_window_too(monkeypatch):
    monkeypatch.setattr("gameplay_agent.window.get_game_window_rect", lambda: None)
    try:
        assert orders._cover_game('{"area": [1400, 0, 1900, 500], "map": [0, 200, 460, 560]}')
        layout = hud_layout.hud_layout_for(1920, 1080)
        assert not layout.on_map((1600, 250)) and not layout.on_map((200, 400))
        assert layout.on_map((960, 540))
        assert orders._cover_game('{"area": null, "map": [0, 200, 460, 560]}')
        assert hud_layout.hud_layout_for(1920, 1080).on_map((1600, 250))
        assert not orders._cover_game('{"area": null}') and not hud_layout.covered()
    finally:
        hud_layout.cover(None)


def test_a_mill_for_farms_goes_where_farms_fit_or_nowhere():
    """Four went into gaps of the town, and 12 farmed from minute 22 to 33 (25 December)."""
    ring = [("house", (float(x), float(y))) for x in range(-13, 14, 3) for y in range(-13, 14, 3)
            if max(abs(x), abs(y)) >= 7]
    full = _snapshot(resources={}, buildings=ring)
    x, y = build_planner.choose(full, build_planner.Plan(), "mill").tiles[0]
    ground = build_planner.site_of(full)
    assert sum(ground.free((x + i, y + j), 3) for i, j in base_plan._AROUND_MILL) >= 4
    forest = {(i, j): "tree" for i in range(-30, 31) for j in range(-30, 31)
              if max(abs(i), abs(j)) > 6}
    closed = _snapshot(resources=forest)
    assert not build_planner.choose(closed, build_planner.Plan(), "mill").tiles


def _full_town():
    """The Town Center's fields and the first mill's are all taken."""
    mill = (0.0, 11.0)
    taken = [("farm", tile) for tile in base_plan._AROUND_TOWN_CENTER]
    taken += [("farm", tile) for tile in base_plan.mill_fields(mill) if abs(tile[1]) > 5.5]
    return [("mill", mill), *taken]


def test_the_next_mill_is_planned_and_its_fields_are_kept_free(monkeypatch):
    monkeypatch.setattr(build_planner, "_FARMS_BEFORE_NEXT_MILL", 99)
    plan = build_planner.make_plan(_snapshot(buildings=_full_town()))
    mills = [spot.tile for spot in plan.spots if spot.building == "mill"]
    assert len(mills) == 1
    kept = {cell for field in base_plan.mill_fields(mills[0]) for cell in _cells(field, 3)}
    for spot in plan.spots:
        if spot.building not in ("mill", "farm", "town_center"):
            assert not kept & _cells(spot.tile, spot.edge), spot


def test_no_second_mill_is_planned_while_fields_are_left():
    plan = build_planner.make_plan(_snapshot(buildings=[("mill", (0.0, 11.0))]))
    assert not plan.tiles_for("mill") or "mill" not in {s.building for s in plan.spots}


def test_a_mill_in_view_counts_its_fields_beyond_the_edge():
    snapshot = _snapshot(resources={})
    plan = build_planner.Plan()
    spot = build_planner.choose(snapshot, plan, "mill").tiles[0]
    seen = build_planner.choose(snapshot, plan, "mill", also=lambda tile: tile == spot)
    assert seen.tiles == [spot]


@pytest.mark.usefixtures("fake_pyautogui")
def test_berries_on_a_known_mine_are_taken_for_the_mine():
    _see_home()
    keeper = ex.current_ledger().keeper
    town = dict(ex.get_detected_entities()[0])
    grid = ex._map_fix().grid

    def look(name):
        x, y = grid.point((6.5, 3.5))
        ex.set_detected_entities([town, _entity(name, x, y + 30, 60, 60)])
        return {e["class"] for e in ex.get_detected_entities()} - {"town_center"}

    assert look("berry_bush") == {"berry_bush"}  # Real berries stay berries.
    mine = {(i, j): "gold_mine" for i in range(4, 9) for j in range(1, 6)}
    keeper.snapshot = _snapshot(resources=mine)
    assert look("berry_bush") == {"gold_mine"}
    assert look("tree") == {"tree"}


def test_a_town_center_is_found_in_the_view_that_went_there():
    """None of the map's six best places lay in the view, though there was room."""
    best = build_planner.town_center_spots(_snapshot())
    free = [t for t in build_planner.town_center_spots(_snapshot(), limit=99) if t not in best]
    aside = free[-1]

    def in_view(tile):
        return math.dist(tile, aside) <= 1.5

    assert not any(map(in_view, best))
    found = build_planner.choose(_snapshot(), build_planner.Plan(), "town_center", also=in_view)
    assert found.tiles and all(map(in_view, found.tiles))


@pytest.mark.usefixtures("fake_pyautogui")
def test_a_camp_the_map_offers_needs_no_tree_seen_by_the_detector():
    _see_home()
    ledger = ex.current_ledger()
    ex.observe_age("Dark Age")
    ledger.resources = {"food": 200, "wood": 400, "gold": 100, "stone": 200}
    ledger.selected_unit = "villager"
    assert "no tree" in ex.build_rejection("r", "camp")
    ledger.map_offers = {(500, 500): ("lumber_camp", (10.0, 4.0), "queue")}
    assert "no tree" not in (ex.build_rejection("r", "camp") or "")
