"""New villagers walk to work by themselves, and new soldiers to one place."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent.minimap import _diamond
from gameplay_agent.policy.allocation import Allocation
from gameplay_agent.policy.gather import GATHER_POINTS, GatherPoints, gather_points_due
from gameplay_agent.policy.reading import due_reading
from gameplay_agent.policy.state import PolicyState

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401

_WANTED = Allocation(targets={"food": 2, "wood": 1, "gold": 1, "stone": 0})
_TOWN = PolicyState(
    age="Feudal Age", villagers=20, population=20, population_cap=50, allocation=_WANTED,
    villager_jobs={"food": 10, "wood": 1, "gold": 5, "stone": 0},
    gather_points=GatherPoints(), captured_at=1000.0,
)


def _set(seconds_ago, wanted="food", kind="food", buildings=0):
    return GatherPoints(wanted, kind, 1000.0 - seconds_ago, buildings)


def test_the_first_points_are_set_at_once():
    order = due_reading(_TOWN)
    assert order.id == GATHER_POINTS
    assert order.render() == [
        {"type": GATHER_POINTS, "resource": "wood", "intent": GATHER_POINTS}
    ]


@pytest.mark.parametrize(
    ("points", "change", "due"),
    [
        (_set(100), {}, True),  # Wood lacks three villagers.
        (_set(60), {}, False),  # Too soon after the last time.
        (_set(100, "wood", "wood"), {}, False),
        (_set(100, "wood", "gold"), {}, False),  # No wood was in reach.
        (_set(100), {"villager_jobs": {"food": 8, "wood": 3, "gold": 4}}, False),
        (_set(250, "wood", "wood"), {}, True),  # The trees may be gone.
        (_set(5, "wood", "wood"), {"buildings_seen": frozenset({"barracks"})}, True),
        (_set(5, "wood", "wood", 1), {"buildings_seen": frozenset({"barracks"})}, False),
        (GatherPoints(), {"under_attack": True}, False),
        (GatherPoints(), {"suppressed_actions": frozenset({GATHER_POINTS})}, False),
        (None, {}, False),
    ],
)
def test_when_the_points_are_set_again(points, change, due):
    assert (gather_points_due(replace(_TOWN, gather_points=points, **change)) is not None) is due


class _Base:
    """The Town Center in view, with a tree beside it."""

    def __init__(self, fake, monkeypatch, *, view, barracks=False, selects=None):
        self.fake, self.view, self.selects = fake, view, selects
        for name in ("RESCAN_SETTLE_DELAY", "PANEL_SETTLE_DELAY", "_PANEL_SECOND_LOOK_SECONDS"):
            monkeypatch.setattr(ex, name, 0.0)
        monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
        ex.set_rescan_fn(self.look)
        ex.set_selection_refresh_fn(self.look)
        ex.set_preview_capture_fn(self.capture)
        ex.observe_age("Feudal Age")
        ex.observe_hud(20, 50, {"food": 200, "wood": 200, "gold": 0, "stone": 0}, villagers=20)
        if barracks:
            ex.current_ledger().buildings_confirmed.add("barracks")

    async def look(self):
        ledger = ex.current_ledger()
        ex.set_detected_entities(
            [{**e, "camera_revision": ledger.camera_revision} for e in self.view]
        )
        keys = [args for name, args, _ in self.fake.calls if name in ("press", "hotkey")]
        ledger.selected_unit = self.selects if keys[-1][-1] == "space" else "town_center"
        ledger.selected_at_revision = ledger.input_revision
        return True

    async def capture(self, _after):
        return np.zeros((1080, 1920, 3), np.uint8)

    def clicks(self):
        return [args for name, args, _ in self.fake.calls if name == "rightClick"]


def _box(name, cls, x, y, half):
    return {
        "id": name, "class": cls, "center": (x, y),
        "bbox": (x - half, y - half, x + half, y + half), "confidence": 0.9,
    }


_TC = _box("tc", "town_center", 960, 500, 150)
_OAK = _box("oak", "tree", 1350, 500, 30)


def _order(kind="wood"):
    return _run(ex.execute_action({"type": GATHER_POINTS, "resource": kind}))


def test_new_villagers_are_sent_to_the_resource(fake_pyautogui, monkeypatch):  # noqa: F811
    base = _Base(fake_pyautogui, monkeypatch, view=[_TC, _OAK])
    assert _order().success
    ((x, y),) = base.clicks()
    assert abs(x - 1350) <= 30 and abs(y - 500) <= 30
    points = ex.current_ledger().gather_points
    assert (points.wanted, points.kind) == ("wood", "wood") and points.at <= max(time.monotonic(), 1000.0)


def test_wood_does_where_the_wanted_is_out_of_view(fake_pyautogui, monkeypatch):  # noqa: F811
    _Base(fake_pyautogui, monkeypatch, view=[_TC, _OAK])
    ex.observe_age("Castle Age")
    assert _order("gold").success
    points = ex.current_ledger().gather_points
    assert (points.wanted, points.kind) == ("gold", "wood")


@pytest.mark.parametrize("before", [None, "wood"])
def test_villagers_for_sheep_out_of_view_never_go_to_wood(
    fake_pyautogui, monkeypatch, before  # noqa: F811
):
    base = _Base(fake_pyautogui, monkeypatch, view=[_TC, _OAK])
    ex.current_ledger().gather_points = GatherPoints("wood", before, 1.0)
    assert not _order("food").success
    points = ex.current_ledger().gather_points
    assert (points.wanted, points.kind, points.misses) == ("food", None, 1)
    if before is None:
        assert not base.clicks()
    else:  # The old point is taken back to the foot of the Town Center.
        ((x, y),) = base.clicks()
        assert 810 < x < 960 and 650 < y < 720  # Below the building, not on it.


def test_a_forest_out_of_view_is_found_by_the_minimap(fake_pyautogui, monkeypatch):  # noqa: F811
    from gameplay_agent.minimap import ResourcePlace

    base = _Base(fake_pyautogui, monkeypatch, view=[_TC])
    monkeypatch.setattr(ex, "resource_places", lambda *_: (ResourcePlace((1700, 950), (0.5, 0.5)),))
    monkeypatch.setattr(ex, "_places_in_reach", lambda found: [p.point for p in found])
    shown = []

    async def show(spot):
        shown.append(spot)
        base.view = [_OAK]
        return await base.look()

    monkeypatch.setattr(ex, "_show_on_minimap", show)
    assert _order("wood").success
    ((x, _y),) = base.clicks()
    assert shown == [(1700, 950)] and abs(x - 1350) <= 30
    assert ex.current_ledger().gather_points.kind == "wood"


@pytest.mark.parametrize("selects", ["barracks", None])  # One building, or several.
def test_soldiers_get_one_place_on_open_ground(
    fake_pyautogui, monkeypatch, selects  # noqa: F811
):
    base = _Base(fake_pyautogui, monkeypatch, view=[_TC, _OAK], barracks=True, selects=selects)
    assert _order().success
    _tree, (x, y) = base.clicks()
    assert not (810 <= x <= 1110 and 350 <= y <= 650)  # Not on the Town Center.
    assert ("hotkey", ("ctrl", "shift", "space")) in [c[:2] for c in fake_pyautogui.calls]
    assert ex.current_ledger().gather_points.military_buildings == 1


def test_the_army_waits_on_open_ground_towards_the_enemy():
    from gameplay_agent.minimap import army_ground, read_minimap
    from gameplay_agent.players import own_base

    from tests.test_idle_crowd import _frame

    frame = _frame()
    groups = read_minimap(frame)
    home = own_base(groups)
    enemy = min(
        (g for g in groups if g.color != home.color), key=lambda g: math.dist(g.place, home.place)
    )
    x, y = army_ground(frame, home.place, enemy.place)
    there = _diamond(1280, 720).place(x, y)
    assert 0.08 <= math.dist(there, home.place) <= 0.23
    assert math.dist(there, enemy.place) < math.dist(home.place, enemy.place)
    dark = np.zeros_like(frame)
    assert army_ground(dark, home.place, enemy.place) is None  # Not explored.


def test_a_place_on_the_map_and_its_point_belong_together():
    diamond = _diamond(1920, 1080)
    assert diamond.place(*diamond.point_at(0.3, 0.8)) == pytest.approx((0.3, 0.8))


def test_soldiers_are_sent_there_by_the_minimap(fake_pyautogui, monkeypatch):  # noqa: F811
    async def ground():
        return 1650, 950

    base = _Base(fake_pyautogui, monkeypatch, view=[_TC, _OAK], barracks=True)
    monkeypatch.setattr(ex, "_army_ground", ground)
    assert _order().success
    assert base.clicks()[-1] == (1650, 950)


def test_the_town_center_s_point_stays_when_nothing_else_was_selected(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    base = _Base(
        fake_pyautogui, monkeypatch, view=[_TC, _OAK], barracks=True, selects="town_center"
    )
    assert not _order().success
    assert len(base.clicks()) == 1  # Else the villagers would gather with the soldiers.


def test_no_click_without_the_town_center(fake_pyautogui, monkeypatch):  # noqa: F811
    base = _Base(fake_pyautogui, monkeypatch, view=[_TC, _OAK])

    async def something_else():
        ledger = ex.current_ledger()
        ledger.selected_unit, ledger.selected_at_revision = "villager", ledger.input_revision
        return True

    ex.set_rescan_fn(something_else)
    ex.set_selection_refresh_fn(something_else)
    assert not _order().success
    assert not base.clicks()
