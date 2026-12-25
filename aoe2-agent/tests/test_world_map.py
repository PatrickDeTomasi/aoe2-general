"""The match's map: every detection frame merged into one, tile by tile.

Buildings stood wherever one view had room, and nothing knew where the others were once the
view had moved (25 December).
"""

from __future__ import annotations

import pytest
from gameplay_agent import base_plan, world_map
from gameplay_agent.world_map import FOOTPRINT_TILES, Fix, Sighting, WorldMap, grid_at, screen_point

_SIZE = (1920, 1080)
_CENTRE = (960.0, 540.0)
_WIDTH = 96.0


def _grid(camera=(0.0, 0.0)):
    """The grid of a view with the tile `camera` in the middle of the screen."""
    return grid_at(_CENTRE, camera, _WIDTH)


def _sighting(name, tile, camera=(0.0, 0.0), nudge=(0.0, 0.0), enemy=False):
    """What the detector would box for a thing standing at `tile`."""
    x, y = screen_point(_grid(camera), tile)
    x, y = x + nudge[0], y + nudge[1]
    if name == "town_center":
        width = 3.85 * _WIDTH
        foot = y + 0.76 * _WIDTH
        return Sighting(name, (x - width / 2, foot - 0.65 * width, x + width / 2, foot), enemy)
    edge = FOOTPRINT_TILES.get(name, 1)
    half = edge * _WIDTH / 2
    return Sighting(name, (x - half, y - half, x + half, y + half / 2), enemy)


def _seen(camera=(0.0, 0.0), reach=10):
    """The tiles a view around `camera` shows clearly."""
    x, y = round(camera[0]), round(camera[1])
    return {(x + i, y + j) for i in range(-reach, reach) for j in range(-reach, reach)}


def _merge(world, things, now, camera=(0.0, 0.0), visible=None, how="town_center"):
    fix = Fix(_grid(camera), how)
    world.merge(fix, things, _SIZE, _seen(camera) if visible is None else visible, now)


def _town(*things, camera=(0.0, 0.0)):
    world = WorldMap()
    first = [_sighting("town_center", (0.0, 0.0)), *things]
    _merge(world, first, 0.0, how="anchor")
    _merge(world, first, 1.0)
    return world


def _buildings(world, now=1.0):
    return {(b.name, b.tile) for b in world.snapshot(now).buildings}


def test_a_tile_goes_to_the_screen_and_back():
    grid = base_plan.Grid((700.0, 400.0), 90.0)
    for tile in ((0.0, 0.0), (7.5, -3.5), (-20.0, 14.0)):
        assert grid.tile(screen_point(grid, tile)) == pytest.approx(tile, abs=0.03)
        assert grid_at((300.0, 200.0), tile, 90.0).tile((300.0, 200.0)) == pytest.approx(tile)


def test_the_first_whole_town_center_is_the_middle_of_the_map():
    world = WorldMap()
    assert world.locate([_sighting("house", (5.0, 0.0))], _SIZE, None) is None
    fix = world.locate([_sighting("town_center", (0.0, 0.0))], _SIZE, None)
    assert fix is not None and fix.how == "anchor" and fix.certain
    assert fix.grid.tile(_CENTRE) == pytest.approx((0.0, 0.0), abs=0.1)


def test_a_house_seen_again_with_shaking_boxes_stays_one_house():
    world = _town(_sighting("house", (5.0, 3.0)))
    for number, nudge in enumerate(((20, -10), (-25, 8), (12, 15), (-8, -18))):
        things = [_sighting("town_center", (0.0, 0.0)), _sighting("house", (5.0, 3.0), nudge=nudge)]
        _merge(world, things, 2.0 + number)
    assert _buildings(world) == {("town_center", (0.0, 0.0)), ("house", (5.0, 3.0))}


def test_one_sighting_is_not_yet_a_building():
    world = _town()
    _merge(world, [_sighting("market", (6.0, -6.0))], 2.0)
    assert _buildings(world) == {("town_center", (0.0, 0.0))}


def test_what_stands_off_the_screen_stays_on_the_map():
    world = _town(_sighting("house", (5.0, 3.0)), _sighting("gold_mine", (-6.0, 2.0)))
    for number in range(20):
        _merge(world, [], 10.0 + 5 * number, camera=(40.0, 0.0))
    snapshot = world.snapshot(200.0)
    assert ("house", (5.0, 3.0)) in _buildings(world)
    assert "gold_mine" in snapshot.resources.values()


def test_a_building_is_gone_only_after_it_was_missed_where_it_clearly_shows():
    world = _town(_sighting("house", (5.0, 3.0)))
    home = [_sighting("town_center", (0.0, 0.0))]
    # Behind a panel or in the dark: its tiles are not among the clear ones.
    for number in range(20):
        _merge(world, home, 10.0 + 5 * number, visible=_seen() - _seen((5.0, 3.0), reach=2))
    assert ("house", (5.0, 3.0)) in _buildings(world)
    for number in range(3):  # A few misses are the detector's.
        _merge(world, home, 200.0 + number)
    assert ("house", (5.0, 3.0)) in _buildings(world)
    for number in range(8):
        _merge(world, home, 205.0 + 5 * number)
    assert ("house", (5.0, 3.0)) not in _buildings(world)
    assert ("town_center", (0.0, 0.0)) in _buildings(world)


def test_a_mine_that_is_used_up_disappears():
    mine = _sighting("gold_mine", (-6.0, 2.0))
    world = _town(mine)
    assert "gold_mine" in world.snapshot(1.0).resources.values()
    for number in range(4):
        _merge(world, [_sighting("town_center", (0.0, 0.0))], 10.0 + number)
    assert "gold_mine" not in world.snapshot(20.0).resources.values()


def test_a_view_without_the_town_center_is_placed_by_the_buildings_in_it():
    known = [("house", (7.0, 3.0)), ("barracks", (9.5, -3.5))]
    world = _town(*(_sighting(name, tile) for name, tile in known))
    camera = (9.0, 1.0)
    fix = world.locate([_sighting(name, tile, camera) for name, tile in known], _SIZE, None)
    assert fix is not None and fix.how == "matched"
    assert fix.grid.tile(_CENTRE) == pytest.approx(camera, abs=0.3)


def test_the_minimap_alone_is_not_certain_enough_to_merge():
    world = _town()
    fix = world.locate([_sighting("house", (30.0, 0.0), (30.0, 0.0))], _SIZE, (30.0, 0.0))
    assert fix is not None and fix.how == "minimap" and not fix.certain
    world.merge(fix, [_sighting("house", (30.0, 0.0), (30.0, 0.0))], _SIZE, _seen((30.0, 0.0)), 9.0)
    assert _buildings(world) == {("town_center", (0.0, 0.0))}


def test_a_building_clicked_holds_its_ground_and_a_refused_one_leaves():
    world = _town()
    world.record_placed("house", (6.0, 0.0), 2.0)
    assert ("house", (6.0, 0.0)) in _buildings(world)
    world.refuse("house", (6.0, 0.0), 3.0)
    snapshot = world.snapshot(4.0)
    assert ("house", (6.0, 0.0)) not in _buildings(world)
    assert snapshot.refused_at((6.0, 0.0), 2)
    assert not world.snapshot(4.0 + world_map._REFUSED_SECONDS).refused_at((6.0, 0.0), 2)


def test_a_click_that_paid_for_nothing_leaves_the_ground_open():
    world = _town()
    world.record_placed("farm", (3.5, 0.5), 2.0)
    world.unplace("farm", (3.5, 0.5))
    assert ("farm", (3.5, 0.5)) not in _buildings(world)
    assert not world.snapshot(3.0).refused_at((3.5, 0.5), 3)


def test_one_misread_does_not_rename_a_mine_but_many_do():
    """The gold mine was once read as berries, and six hungry villagers went there."""
    gold, berries = _sighting("gold_mine", (6.0, 2.0)), _sighting("berry_bush", (6.0, 2.0))
    world = _town(gold)
    for now in range(2, 6):
        _merge(world, [gold], float(now))
    _merge(world, [berries], 6.0)
    assert set(world.snapshot(6.0).resources.values()) == {"gold_mine"}
    for now in range(7, 20):
        _merge(world, [berries], float(now))
    assert set(world.snapshot(20.0).resources.values()) == {"berry_bush"}
