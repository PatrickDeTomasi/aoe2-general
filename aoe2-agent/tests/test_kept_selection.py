"""Nothing is selected twice, and a villager in view needs no new look.

On 22 December "villager selection unverified" was the most frequent failure: the click
came up to 1.3 s after the picture, and the villager had walked on.
"""

from __future__ import annotations

import time

import pytest
from gameplay_agent import control
from gameplay_agent import executor as ex

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401
from tests.test_quick_actions import _RICH, _Town, _train


def _paid():
    """The order before is settled, and the bank is read again."""
    ex.observe_hud(60, 200, dict(_RICH), idle_present=False, villagers=40)
    ex.current_ledger().pending_training.clear()


def test_the_same_building_is_not_selected_twice(fake_pyautogui, monkeypatch):  # noqa: F811
    town = _Town(fake_pyautogui, monkeypatch)
    assert _train().success
    _paid()
    fake_pyautogui.calls.clear()
    looks = town.looks
    assert _train().success
    assert set(town.pressed()) == {"w"} and town.looks == looks


def test_several_buildings_stay_selected_as_several(fake_pyautogui, monkeypatch):  # noqa: F811
    town = _Town(fake_pyautogui, monkeypatch, barracks=3)
    assert _train().success
    _paid()
    fake_pyautogui.calls.clear()
    assert _train().success
    assert set(town.pressed()) == {"w"} and town.pressed().count("w") == 10


@pytest.mark.parametrize("doubt", ["click", "key", "menu", "failed", "other", "player", "old", "bank"])
def test_in_doubt_the_building_is_selected_again(fake_pyautogui, monkeypatch, doubt):  # noqa: F811
    town = _Town(fake_pyautogui, monkeypatch)
    assert _train().success
    _paid()
    ledger = ex.current_ledger()
    if doubt == "click":
        ledger.note_selection_input()
    elif doubt == "key":
        ledger.note_view_key()
    elif doubt == "menu":
        ledger.note_menu_key()
    elif doubt == "failed":
        ledger.record_outcome(ex.ActionOutcome(99, "train_spearman", "failed", "missing"))
    elif doubt == "other":
        ledger.selected_unit, ledger.selected_at_revision = "villager", ledger.input_revision
    elif doubt == "player":
        control.start_afresh(ledger)
    elif doubt == "old":
        monkeypatch.setattr(ex, "_now", lambda real=ex._now: real() + 60)
    else:
        ledger.hud_revision = ledger.input_revision - 1
    assert not ex._still_selected("barracks")
    assert town.looks


def _town_with(fake, monkeypatch, *seen):
    """A town with villagers in view, each given as (name, x, x a moment before)."""
    town = _Town(fake, monkeypatch)
    ledger = ex.current_ledger()

    async def panel():
        ledger.selected_unit = "villager"
        ledger.selected_at_revision = ledger.hud_revision = ledger.input_revision
        return True

    async def full():
        town.detections += 1
        return False

    def view(at, place):
        return [
            {
                "id": name, "class": "villager", "confidence": 0.9, "captured_at": at,
                "camera_revision": ledger.camera_revision, "capture_id": 2 - place,
                "center": (xs[place], 500), "bbox": (xs[place] - 15, 475, xs[place] + 15, 525),
            }
            for name, *xs in seen
        ]

    town.detections = 0
    ex.set_selection_refresh_fn(panel)
    ex.set_rescan_full_fn(full)
    monkeypatch.setattr(ex, "build_rejection", lambda *_a, **_k: None)
    monkeypatch.setattr(ex, "_view_serves_placement", lambda: True)
    now = time.monotonic()
    ex.set_detected_entities(view(now - 0.4, 1))
    ex.set_detected_entities(view(now, 0))
    ledger.spatial_valid = True
    ledger.population = (195, 200)
    return town


def _mill():
    return _run(ex._handle_build({"building_key": "w"}, "mill"))


def test_a_villager_standing_still_in_view_builds_without_a_new_look(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    town = _town_with(fake_pyautogui, monkeypatch, ("walks", 700, 500), ("still", 1100, 1100))
    _mill()
    assert town.detections == 0
    clicked = [args for name, args, _ in fake_pyautogui.calls if name in ("click", "leftClick")]
    assert clicked and abs(clicked[0][0] - 1100) <= 15
    # He is kept on a control group: the next building needs no click at all.
    assert town.pressed()[:3] == ["ctrl+6", "q", "w"]


def test_a_walking_villager_needs_a_new_look(fake_pyautogui, monkeypatch):  # noqa: F811
    town = _town_with(fake_pyautogui, monkeypatch, ("walks", 700, 500))
    assert not _mill().success
    assert town.detections == 1 and not town.pressed()


@pytest.mark.parametrize("modifiers", [["ctrl"], ["shift"], ["ctrl", "shift"]])
def test_the_player_s_control_groups_are_never_written(
    fake_pyautogui, monkeypatch, modifiers  # noqa: F811
):
    town = _Town(fake_pyautogui, monkeypatch)
    for key in "0123456789":
        order = {"type": "press", "key": key, "modifiers": modifiers}
        assert not _run(ex.execute_action(order)).success
    assert not town.pressed()


def _two_town_centers(fake, monkeypatch, *, finished):
    """Another Town Center is paid for; "Select all" shows no name once it stands."""
    town = _Town(fake, monkeypatch)
    ledger = ex.current_ledger()
    ledger.buildings_confirmed.discard("town_center")
    now = ex._now()
    ledger.building_purchases["town_center"] = ex._PurchasedBuilding(
        1, frozenset({"old"}), 0, now - (500 if finished else 5)
    )

    async def panel():
        name = None if town.pressed()[-1] == "ctrl+shift+h" else "town_center"
        ledger.selected_unit, ledger.selected_at_revision = name, ledger.input_revision
        ledger.hud_revision = ledger.input_revision
        return True

    ex.set_selection_refresh_fn(panel)
    return town, ledger


@pytest.mark.parametrize("finished", [True, False])
def test_another_town_center_counts_once_it_stands(fake_pyautogui, monkeypatch, finished):  # noqa: F811
    _, ledger = _two_town_centers(fake_pyautogui, monkeypatch, finished=finished)
    # The first one under a new ID, as after every move of the view, proves nothing.
    ex.record_observed_buildings([("new", "town_center")])
    assert not ledger.building_counts.get("town_center")
    assert _run(ex._show_panel("town_center", "h", (), "test")) is None
    assert ledger.building_counts.get("town_center", 0) == int(finished)
    assert ("town_center" in ledger.building_purchases) is not finished


def test_town_centers_are_ordered_from_together(fake_pyautogui, monkeypatch):  # noqa: F811
    town, _ = _two_town_centers(fake_pyautogui, monkeypatch, finished=True)
    assert _run(ex.execute_action({"type": "queue_villager"})).success
    assert town.pressed()[:3] == ["ctrl+shift+h", "h", "ctrl+shift+h"]  # Several, proven.
    assert town.pressed()[3:] == ["q"] * 4


def test_the_first_lumber_camp_comes_before_more_farms():
    from gameplay_agent.policy.candidates import feasible_candidates
    from gameplay_agent.policy.fallback import select_fallback
    from gameplay_agent.policy.state import PolicyState

    facts = {
        "wood": 90, "food": 100, "idle_present": True, "idle_count": 1, "population": 12,
        "population_cap": 25, "buildings_seen": frozenset({"mill", "farm", "house"}),
        "building_counts": {"farm": 2}, "visible_classes": frozenset({"tree", "villager"}),
    }

    def ids(**change):
        return {c.id for c in feasible_candidates(PolicyState(**{**facts, **change}))}

    assert "build_farm" not in ids()  # It would take the camp's wood.
    assert "build_farm" in ids(building_counts={"farm": 1})
    assert "build_farm" in ids(suppressed_actions=frozenset({"build_lumber_camp"}))
    state = PolicyState(**{**facts, "wood": 170})
    assert select_fallback(feasible_candidates(state), state, None).id == "build_lumber_camp"
