"""Sheep out of view: found as dots on the minimap and sent to the Town Center."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent import live_tests
from gameplay_agent.far_sheep import FarSheep
from gameplay_agent.minimap import ResourcePlace, far_dots, place_of

_VIEW = (1681, 1018, 1734, 1052)  # As in the opening of 22 December, around the Town Center.
_SHEEP = (1710, 1012)


def _frame(*dots, view=_VIEW):
    """A Windows frame's minimap: units are squares of 3 pixels in pure blue."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    if view:
        x0, y0, x1, y1 = view
        frame[[y0, y1 - 1], x0:x1] = 255
        frame[y0:y1, [x0, x1 - 1]] = 255
    for x, y in dots:
        frame[y - 1 : y + 2, x - 1 : x + 2] = (0, 0, 255)
    return frame


def test_only_own_units_out_of_view_and_near_it_are_dots():
    home, far_away = (1705, 1035), (1720, 925)
    found = far_dots(_frame(_SHEEP, home, far_away))
    assert [spot.point for spot in found] == [_SHEEP]
    assert far_dots(_frame(_SHEEP, view=None)) == ()


def _spot(x, y):
    return ResourcePlace((0, 0), (x, y))


def test_the_scout_is_told_apart_because_it_moves():
    far = FarSheep()
    for second in range(5):
        far.look([_spot(0.5, 0.5), _spot(0.6 + 0.017 * second, 0.7)], float(second))
        assert far.waiting() is (second >= 3)
    seen = [_spot(0.6 + 0.017 * 4, 0.7), _spot(0.5, 0.5)]
    assert far.choose(seen) == seen[1]


def test_the_minimap_is_not_searched_with_every_frame():
    far = FarSheep()
    assert far.look_due(10.0)
    far.look([], 10.0)
    assert not far.look_due(10.5) and far.look_due(11.0)


def test_a_place_is_looked_at_once_and_a_match_has_few_trips():
    far = FarSheep()
    for second in range(5):
        far.look([_spot(0.5, 0.5)], float(second))
    far.note_place((0.51, 0.5))
    assert not far.waiting() and far.choose([_spot(0.5, 0.5)]) is None
    far.done.clear()
    assert far.waiting()
    far.trips = 4
    assert far.over and not far.waiting()


@pytest.fixture
def town(monkeypatch, ledger):
    """The Town Center in view, a villager just begun, and one dot that stands still."""
    monkeypatch.setattr(ex, "PANEL_SETTLE_DELAY", 0.0)
    monkeypatch.setattr(ex, "_PANEL_SECOND_LOOK_SECONDS", 0.0)
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    ledger.current_age, ledger.villagers = "Dark Age", 6
    ledger.queued_training = [ex._QueuedTraining("villager", 1)]
    ledger.tc_progress_at = ex._now()
    frame = _frame(_SHEEP)
    for second in (0.0, 4.0):
        ledger.far_sheep.look(far_dots(frame), second)
    ex.set_detected_entities([_box("tc", "town_center", 960, 540, 150)])

    async def capture(_at):
        return frame

    monkeypatch.setattr(ex, "_preview_capture_fn", capture)
    monkeypatch.setattr(ex, "_fresh_spatial_cache", lambda **_: True)
    yield ledger
    ex.set_detected_entities([])


def _box(name, cls, x, y, half):
    return {
        "id": name, "class": cls, "center": (x, y), "confidence": 0.9, "camera_revision": 0,
        "bbox": (x - half, y - half, x + half, y + half),
    }


def _trip(monkeypatch, ledger, there, panel):
    clicks, shown = [], []

    async def click(x, y, button):
        clicks.append((x, y, button))

    async def show(spot):
        shown.append(spot)
        ex.set_detected_entities(there)
        return True

    async def look():
        ledger.selected_unit = panel
        return True

    monkeypatch.setattr(ex, "_mouse_click", click)
    monkeypatch.setattr(ex, "_show_on_minimap", show)
    monkeypatch.setattr(ex, "_selection_refresh", look)
    result = asyncio.run(ex._handle_fetch_sheep({}, "test"))
    return result, clicks, shown


_FLOCK = [_box("a", "sheep", 1000, 560, 15), _box("b", "sheep", 1300, 300, 15)]


def test_all_sheep_there_go_home_and_the_view_comes_back(monkeypatch, town):
    result, clicks, shown = _trip(monkeypatch, town, _FLOCK, "sheep")
    assert result.success and shown == [_SHEEP]
    picked, order, back = clicks[:3], clicks[3], clicks[4]
    # One click to know the kind, a double-click for every one of it in view.
    assert [c[2] for c in picked] == ["left"] * 3
    assert all(abs(x - 1000) <= 15 and abs(y - 560) <= 15 for x, y, _ in picked)
    assert order[2] == ex._command_button and back[2] == "left" and len(clicks) == 5
    for x, y, _ in (order, back):  # The Town Center in the middle of the view's frame.
        assert abs(x - 1707) <= 2 and 1033 <= y <= 1042
    assert not town.spatial_valid and town.far_sheep.trips == 1


@pytest.mark.parametrize(
    ("there", "panel", "picks"),
    [([], None, 0), ([_box("v", "villager", 1000, 560, 20)], "villager", 0), (_FLOCK, "villager", 1)],
)
def test_nobody_else_is_called_along(monkeypatch, town, there, panel, picks):
    result, clicks, _shown = _trip(monkeypatch, town, there, panel)
    assert not result.success
    assert len(clicks) == picks + 1 and clicks[-1][2] == "left"  # The last one: back home.
    assert not town.far_sheep.waiting()


def test_a_slow_look_ends_the_trip(monkeypatch, town):
    monkeypatch.setattr(ex, "_TRIP_LOOK_SECONDS", -1.0)
    result, clicks, _shown = _trip(monkeypatch, town, _FLOCK, "sheep")
    assert not result.success and len(clicks) == 1


def test_there_is_time_only_right_after_a_villager_came_out(town):
    now = ex._now()
    assert ex._time_for_far_sheep(town, now)
    assert not ex._time_for_far_sheep(town, now + 9)
    town.queued_training *= 2
    assert ex._time_for_far_sheep(town, now + 9)
    town.queued_training = []
    assert not ex._time_for_far_sheep(town, now)
    town.queued_training = [ex._QueuedTraining("villager", 1)]
    town.villagers = 12
    assert not ex._time_for_far_sheep(town, now)


def test_villagers_sent_to_a_forest_are_no_sheep(town):
    town.far_sheep.note_place(place_of(_frame(), (_SHEEP[0] + 3, _SHEEP[1])))
    assert not town.far_sheep.waiting()


def test_the_live_checks():
    trip = {"event": "far_sheep_trip", "sent": True, "seconds": 2.9, "reason": ""}
    lost = {**trip, "sent": False, "reason": "no sheep there"}
    assert live_tests._far_sheep([]) is None
    assert live_tests._far_sheep([trip, lost])[0]
    assert not live_tests._far_sheep([lost])[0]
    assert not live_tests._far_sheep([{**trip, "seconds": 6.0}])[0]

    def point(at, misses, wanted="food"):
        return {"event": "gather_points_set", "at": at, "misses": misses, "wanted": wanted}

    assert live_tests._gather_rests([]) is None
    assert live_tests._gather_rests([point(0, 1), point(20, 2), point(115, 3)])[0]
    assert live_tests._gather_rests([point(0, 2), point(20, 0, "wood")])[0]
    assert not live_tests._gather_rests([point(0, 2), point(20, 3)])[0]

    chosen = {"event": "villager_target_chosen", "job": "idle", "at": 1}
    move = {"event": "act_execution_outcome", "action": "reassign_to_food", "at": 2}
    assert live_tests._unplaced_workers([{**move, "success": True}]) is None
    assert live_tests._unplaced_workers([chosen, {**move, "success": True}])[0]
    assert not live_tests._unplaced_workers([chosen, {**move, "success": False}])[0]
