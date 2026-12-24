"""Farms edge to edge around the Town Center, camps at the trees, a wall to the enemy.

On 22 December buildings stood wherever ground was free: houses on the best places for
farms, and farms far from the Town Center.
"""

from __future__ import annotations

import math
import time

import pytest
from gameplay_agent import base_plan
from gameplay_agent import executor as ex
from gameplay_agent.base_plan import Grid, Site, grid_of, spots

from tests.test_executor import fake_pyautogui  # noqa: F401

_GRID = Grid((960.0, 500.0), 96.0)


def _box(tile, edge, height=1.0):
    """The box of an object standing on these tiles, `height` tiles of picture above."""
    x, y = _GRID.point(tile)
    half = edge * 48
    return (x - half, y - half / 2 - height * 48, x + half, y + half / 2)


def _site(buildings=(), resources=(), enemy=None):
    return Site(
        _GRID,
        [(name, edge, _box(tile, edge)) for name, edge, tile in buildings],
        [(name, _box(tile, 1)) for name, tile in resources],
        enemy,
    )


def _spots(site, name, edge, serves=frozenset(), allowed=lambda _: True):
    return [
        tuple(round(v * 2) / 2 for v in _GRID.tile(p))
        for p in spots(site, name, edge, allowed, serves)
    ]


def _overlap(a, b, edge_a, edge_b):
    reach = (edge_a + edge_b) / 2
    return abs(a[0] - b[0]) < reach and abs(a[1] - b[1]) < reach


def test_the_grid_is_the_one_measured_on_screenshots():
    grid = grid_of((776, 370, 1145, 631))  # A Town Center at 1920x1080.
    assert grid.tile_width == pytest.approx(96, abs=1)
    for tile in ((0.0, 0.0), (3.5, -2.5), (-7.0, 4.0)):
        assert grid.tile(grid.point(tile)) == pytest.approx(tile, abs=0.05)


def test_eight_farms_fit_around_the_town_center():
    every = _spots(_site(), "farm", 3)
    assert not any(_overlap(a, b, 3, 3) for i, a in enumerate(every) for b in every[:i])
    farms = every[:8]
    assert not any(_overlap(f, (0, 0), 3, 4) for f in farms)
    assert not any(_overlap(a, b, 3, 3) for i, a in enumerate(farms) for b in farms[:i])
    assert all(max(map(abs, farm)) == 3.5 for farm in farms)  # All of them touch it.


def test_the_next_farms_go_around_the_mill():
    around_center = [("farm", 3, tile) for tile in _spots(_site(), "farm", 3)[:8]]
    farms = _spots(_site([*around_center, ("mill", 2, (10, 0))]), "farm", 3)[:8]
    assert len(farms) == 8 and all(math.dist(farm, (10, 0)) < 5 for farm in farms)


def test_no_farm_on_a_house_or_on_a_tree():
    site = _site([("house", 2, (4, 0))], [("tree", (0.5, -3.5))])
    farms = _spots(site, "farm", 3)
    assert len(farms) >= 4
    assert not any(_overlap(farm, (4, 0), 3, 2) for farm in farms)
    assert not any(_overlap(farm, (0.5, -3.5), 3, 1) for farm in farms)


@pytest.mark.parametrize(("name", "edge"), [("house", 2), ("barracks", 3), ("blacksmith", 3), ("market", 4)])
def test_other_buildings_leave_the_ground_of_farms_free(name, edge):
    site = _site([("mill", 2, (-10, 0))], enemy=(1, 0))
    farms = _spots(site, "farm", 3)[:14]
    for place in _spots(site, name, edge)[:20]:
        assert not any(_overlap(place, farm, edge, 3) for farm in farms)


def test_houses_and_barracks_make_a_wall_towards_the_enemy():
    enemy = (1.0, 0.0)
    built = []
    for name, edge in [("house", 2)] * 4 + [("barracks", 3), ("archery_range", 3)]:
        built.append((name, edge, _spots(_site(built, enemy=enemy), name, edge)[0]))
    assert all(x > 0 for _, _, (x, _y) in built)
    touching = sum(
        any(base_plan._touch(tile, edge, *other[:0:-1]) for other in built if other[2] != tile)
        for _, edge, tile in built
    )
    assert touching >= 4
    # The way out stays open.
    assert not any(abs(y) < 1 for _, _, (_x, y) in built)


def test_the_blacksmith_stands_behind_the_town_center():
    x, _y = _spots(_site(enemy=(1.0, 0.0)), "blacksmith", 3)[0]
    assert x < 0


def test_the_lumber_camp_touches_the_forest_and_not_a_single_tree():
    forest = [("tree", (-10.5 - i, 0.5 + j)) for i in range(4) for j in range(4)]
    site = _site(resources=[("tree", (6.5, 0.5)), *forest])
    x, y = _spots(site, "lumber_camp", 2, frozenset({"tree"}))[0]
    # On the base's side of it, edge to edge with the trees.
    assert -10 <= x <= -8 and -1 <= y <= 5


def test_farms_seen_as_one_and_a_forest_wider_than_the_view_are_in_the_way():
    # Two farms side by side came as one box of 576 by 314 pixels on a screenshot.
    merged = Site(_GRID, [("farm", 3, (380.0, 420.0, 956.0, 734.0))], [])
    free = {_GRID.point(tile) for tile in _spots(merged, "farm", 3)}
    assert _GRID.point((-0.5, 3.5)) not in free and free
    forest = Site(_GRID, [], [("tree", (0.0, 0.0, 9000.0, 9000.0))])
    assert not {(3.5, 0.5), (3.5, 3.5)} & set(_spots(forest, "farm", 3))


def test_no_camp_without_its_resource():
    assert _spots(_site(), "lumber_camp", 2) == []
    assert _spots(_site(), "mining_camp", 2, frozenset({"gold_mine"})) == []


def test_a_mill_for_farms_leaves_room_for_eight():
    site = _site(enemy=(0.0, 1.0))
    mill = _spots(site, "mill", 2)[0]
    assert mill[1] < 0  # Away from the enemy.
    assert base_plan.fields_left(_site([("mill", 2, mill)]), lambda _: True) == 16


def test_a_refused_field_leaves_the_grass_beside_it_free():
    """In match I two reds on 23 December left no place for a farm, with grass all around."""
    site = _site()
    first = base_plan.spots(site, "farm", 3, lambda _: True)[0]
    others = base_plan.spots(site, "farm", 3, lambda point: point != first)
    beside = _GRID.tile_width  # Overlapping the refused one, a tile or so away.
    assert any(math.dist(first, other) <= beside for other in others)


def test_farms_a_tile_off_their_places_leave_others_near():
    """On 23 December two of them left the plan without a place, with grass all around."""
    crooked = [("farm", 3, (x, y)) for x in (-4.5, 0.5, 5.5) for y in (-4.5, 4.5)]
    site = _site([*crooked, ("farm", 3, (4.5, 0.5)), ("farm", 3, (-4.5, 0.5))])
    assert base_plan.fields_left(site, lambda _: True) == 0
    farms = _spots(site, "farm", 3)
    assert farms and all(math.dist(farm, (0, 0)) <= 8 for farm in farms)


def test_ground_the_screen_refuses_is_left_out():
    refused = _GRID.point((-0.5, 3.5))
    assert base_plan.fields_left(_site(), lambda point: point != refused) == 7


def test_a_plan_takes_a_moment_only():
    forest = [("tree", (-14.5 + i % 12, -14.5 + i // 12)) for i in range(60)]
    site = _site([("house", 2, (9, i * 2)) for i in range(5)], forest, (1, 1))
    start = time.perf_counter()
    assert _spots(site, "barracks", 3)
    assert time.perf_counter() - start < 0.5


# --- With the executor ----------------------------------------------------------------


def _seen(name, cls, box):
    return {
        "id": name, "class": cls, "confidence": 0.9, "camera_revision": 0,
        "center": ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), "bbox": box,
    }


@pytest.fixture
def base(monkeypatch, ledger, fake_pyautogui):  # noqa: F811
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "_ground_frame", b"")

    def show(*entities, town_center=(776, 370, 1145, 631)):
        ex.set_detected_entities([_seen("tc", "town_center", town_center), *entities])

    return show


def test_farms_are_clicked_where_the_plan_puts_them(base):
    base()
    farms = ex._farm_spots(ex._footprint("farm"), 4)
    grid = ex._site().grid
    tiles = [grid.tile(point) for point in farms]
    assert len(farms) == 4 and all(3.2 < max(map(abs, tile)) < 3.8 for tile in tiles)


def test_a_house_is_tried_outside_the_farms_first(base):
    base()
    site = ex._site()
    points = ex.placement_candidates("q")
    assert points and all(not site.in_farm_zone(site.grid.tile(p), 1) for p in points[:5])


def test_half_a_town_center_gives_no_plan(base):
    base(town_center=(0, 370, 140, 591))
    assert ex._site() is None
    assert ex.placement_candidates("q")  # As before, from the free ground in view.


@pytest.mark.parametrize("farms", [2, 8])
def test_full_fields_ask_for_a_mill_that_ignores_the_berries(monkeypatch, farms):
    """At minute 6 of a good game the plan had no place left for a farm."""
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    ledger = ex.current_ledger()
    ledger.buildings_confirmed.add("mill")
    ledger.building_counts["farm"] = farms
    monkeypatch.setattr(ex.base_plan, "fields", lambda _site: [])
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr(ex, "_now", lambda: float(next(clock)))
    town_center = {"id": "tc", "class": "town_center", "center": (960, 500), "confidence": 0.9,
                   "bbox": (776, 370, 1145, 631)}
    for _ in range(4):
        ex.set_detected_entities([town_center])
    # With two farms the ground can't be full: something was seen wrongly.
    assert ledger.ground_watch.wanted == ({"mill"} if farms == 8 else set())
    assert ("mill" in ex.ledger_policy_state().used_up) is (farms == 8)


def test_a_view_that_missed_the_forest_keeps_the_one_known():
    from gameplay_agent.home_food import HomeFood

    center = {"class": "town_center", "center": (960, 540), "bbox": (860, 480, 1060, 600)}
    forest = {"class": "tree", "center": (150, 400), "bbox": (0, 150, 300, 650)}
    lone = {"class": "tree", "center": (700, 480), "bbox": (680, 440, 720, 520)}
    home = HomeFood()
    home.look([center, forest], (1920, 1080), 1, 0.0)
    home.look([center, lone], (1920, 1080), 2, 5.0)
    assert home.trees == ((-960, -390, -660, 110),)
    home.look([center, lone], (1920, 1080), 3, 60.0)  # Felled, by now.
    assert home.trees == ((-280, -100, -240, -20),)


def test_cutters_far_from_every_camp_get_one_of_their_own():
    from dataclasses import replace

    from gameplay_agent.base_plan import forest_receded

    trees = frozenset({"tree"})
    site = _site(
        buildings=[("lumber_camp", 2, (-9.0, 0.0))],
        resources=[
            ("tree", (-10.5, 0.5)),
            *(("tree", (-3.5 + i, 8.5 + j)) for i in range(8) for j in range(3)),
        ],
    )
    assert not forest_receded(site, 2, 1, trees)  # Its camp stands at the trees.
    far = replace(site, villagers=[(-2.5, 7.5), (-0.5, 7.5), (1.5, 7.5), (3.5, 7.5)])
    assert len(far.far_cutters) == 4 and forest_receded(far, 2, 1, trees)
    x, y = _spots(far, "lumber_camp", 2, trees)[0]
    assert abs(x - 0.5) <= 4 and 5 <= y <= 9
    near = replace(site, villagers=[(-10.5, 1.5)] * 6)
    assert near.far_cutters == ()


def test_the_next_camp_waits_for_the_forest_to_recede_and_follows_it():
    """The second one stood wall to wall with the first at 7:20 (23 December)."""
    from gameplay_agent.base_plan import forest_receded

    trees = frozenset({"tree"})

    def felled(tiles):
        return _site(
            buildings=[("lumber_camp", 2, (-9.0, 0.0))],
            resources=[
                ("tree", (-10.5 - tiles - i, -3.5 + j)) for i in range(4) for j in range(8)
            ],
        )

    assert not forest_receded(felled(1), 2, 1, trees)  # Only what touched it is gone.
    assert forest_receded(felled(3), 2, 1, trees)
    assert all(math.dist(s, (-9.0, 0.0)) >= 3.5 for s in _spots(felled(3), "lumber_camp", 2, trees))


def test_a_lumber_camp_stays_inside_the_ring_of_walls():
    trees = [("tree", (x, y)) for x in range(-13, -9) for y in range(-3, 4)]
    trees += [("tree", (x, y)) for x in range(-3, 4) for y in range(15, 19)]
    best = _spots(_site(resources=trees), "lumber_camp", 2, frozenset({"tree"}))[0]
    assert max(abs(best[0]), abs(best[1])) <= 11


def test_a_lumber_camp_is_found_when_the_far_cutters_are_too_spread(monkeypatch):
    trees = [("tree", (x, y)) for x in range(-13, -9) for y in range(-3, 4)]
    site = _site(resources=trees)
    monkeypatch.setitem(site.__dict__, "far_cutters", ((-10.0, 0.0), (12.0, 0.0), (0.0, 12.0)))
    assert _spots(site, "lumber_camp", 2, frozenset({"tree"}))


def test_the_mill_leaves_the_villagers_at_the_berries_a_way_out():
    """It filled the gap between a house and the berries, with both builders behind it: five
    paid houses were never begun (24 December)."""
    bushes = [("berry_bush", (9.5 + x, 1.5 + y)) for x in range(2) for y in range(3)]
    house = ("house", 2, (4.0, 1.0))
    berries = frozenset({"berry_bush"})
    assert _spots(_site((), bushes), "mill", 2, berries)[0] == (6.0, 1.0)  # Wall to wall.
    for best in _spots(_site((house,), bushes), "mill", 2, berries)[:3]:
        assert not _overlap(best, house[2], 2 + 2, 2)


def test_ground_with_no_way_out_is_seen():
    # Open to the top only, three tiles wide.
    ring = {(7, 0), (7, 1), (7, 2), (8, 3), (9, 3), (10, 3), (11, 0), (11, 1), (11, 2)}
    site = Site(_GRID, [], [], None, frozenset(ring | {(7, 3), (11, 3)}))
    assert base_plan._shuts_in(site, (9.5, -0.5), 3)
    assert not base_plan._shuts_in(site, (9.5, 6.5), 3)
