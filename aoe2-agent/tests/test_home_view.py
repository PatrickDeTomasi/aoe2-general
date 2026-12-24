"""Orders at home without a new look, and queues kept full beside slow orders."""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.home_view import HomeView
from gameplay_agent.loops import act
from gameplay_agent.policy.candidates import feasible_candidates, find_candidate
from gameplay_agent.policy.opening import _feudal_steps

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401
from tests.test_opening import _state

_SIZE = (1920, 1080)


def _entity(name, x, y, camera, half=(180, 130)):
    return {
        "id": f"{name}_{x}", "class": name, "center": (x, y), "confidence": 0.9, "capture_id": 7,
        "bbox": [x - half[0], y - half[1], x + half[0], y + half[1]],
        "camera_revision": camera, "captured_at": time.monotonic(),
    }


def test_only_what_stands_still_is_remembered_and_only_at_home():
    view = HomeView(camera=4)
    town = [_entity("town_center", 950, 520, 4), _entity("villager", 700, 600, 4)]
    view.look(town, 5, _SIZE, 100.0)
    assert not view.serves(100.0)
    view.look(town, 4, _SIZE, 100.0)
    view.camera = 9  # The key was pressed again.
    assert [e["class"] for e in view.recalled(9, 110.0)] == ["town_center"]
    assert all(e["camera_revision"] == 9 for e in view.recalled(9, 110.0))
    assert view.recalled(8, 110.0) == [] and view.recalled(9, 300.0) == []


@pytest.fixture
def home(monkeypatch, fake_pyautogui):  # noqa: F811
    """A town seen a moment ago; the panel shows `shown` after a selection."""
    ledger = ex.current_ledger()
    ex.observe_hud(20, 40, {"food": 90, "wood": 300, "gold": 0, "stone": 0}, villagers=20)
    monkeypatch.setattr(ex, "_window_size", lambda: _SIZE)
    ledger.home_view = HomeView(
        ledger.camera_revision, [_entity("town_center", 950, 520, ledger.camera_revision)],
        ex._now(),
    )
    panel = SimpleNamespace(shown="villager")

    async def refresh():
        ledger.selected_unit = panel.shown
        ledger.selected_at_revision = ledger.hud_revision = ledger.input_revision
        return True

    async def look():
        raise AssertionError("no detection is needed")

    async def capture(_after):
        raise AssertionError("nothing is captured")

    ex.set_selection_refresh_fn(refresh)
    ex.set_rescan_fn(look)
    ex.set_preview_capture_fn(capture)
    yield panel
    ex.clear_refresh_callbacks()


def test_a_free_builder_is_ready_at_home_without_a_look(home):
    ledger = ex.current_ledger()
    ledger.builders["6"] = 0.0
    assert _run(ex._hands_at_home("house", "test")) == (True, "6")
    assert ex._view_serves_placement() and ex._site() is not None


def test_a_builder_who_died_is_forgotten(home):
    ledger = ex.current_ledger()
    ledger.builders["6"], home.shown = 0.0, "town_center"
    assert _run(ex._hands_at_home("house", "test")) == (False, None)
    assert "6" not in ledger.builders


def test_a_house_ordered_since_the_look_keeps_its_ground(home):
    ledger = ex.current_ledger()
    ledger.home_view.camera = ledger.camera_revision
    ledger.pending_placements.append(
        SimpleNamespace(home_offset=(300, 100), building_class="house")
    )
    try:
        assert ex._recall_home()
        site = ex._site()
        assert [name for name, _edge, _box in site.buildings] == ["house"]
    finally:
        ledger.pending_placements.clear()


@pytest.mark.parametrize(("slow", "sides"), [("build_farm", ["queue_villager"]), ("research_loom", [])])
def test_villagers_are_queued_before_a_slow_order(monkeypatch, slow, sides):
    monkeypatch.setattr(act, "opening_decides", lambda *_: True)
    monkeypatch.setattr(act.game_clock, "last_seconds", lambda: 500)
    state = _state(
        villagers=18, population=18, population_cap=30, food=120, wood=300, pending_villagers=0,
        buildings_seen=frozenset({"mill", "lumber_camp", "town_center"}),
    )
    candidates = feasible_candidates(state)
    known = find_candidate(candidates, "research_loom")
    selected = replace(known, id=slow, cost={"wood": 60} if slow == "build_farm" else known.cost)
    ctx = SimpleNamespace(fixed_opening=True, ledger=object())
    assert [s.id for s in act._side_orders(ctx, state, candidates, selected)] == sides


def test_idle_gold_pays_for_a_market():
    state = _state(
        age="Feudal Age", villagers=36, population=45, population_cap=60, food=150, wood=100,
        gold=800, buildings_seen=frozenset({"mill", "lumber_camp", "barracks", "archery_range"}),
        villager_jobs={"food": 10, "wood": 14, "gold": 8},
    )
    steps = _feudal_steps(state, ())
    assert steps.index("build_market") < steps.index("build_house")
    assert "build_mining_camp" not in steps
