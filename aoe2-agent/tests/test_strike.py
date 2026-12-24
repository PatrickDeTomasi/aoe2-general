"""The army breaks the monastery or Wonder by which an enemy is about to win."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.players import AttackOrder, MinimapReading, PlayerGroup
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.policy.strike import STRIKE, strike_due
from gameplay_agent.wonder import Countdown

from tests.test_executor import fake_pyautogui  # noqa: F401

_RED = Countdown("red", 143, 1000.0, relics=True)
_STATE = PolicyState(
    age="Imperial Age", population=100, population_cap=200, villagers=60, captured_at=1000.0,
    countdowns=(_RED,), last_attack=AttackOrder("red", 900.0, 100),
)
_BASE = PlayerGroup("red", (1731, 936), 200, (0.8, 0.2))
_OUTPOST = PlayerGroup("red", (1700, 900), 40, (0.6, 0.2))


def test_the_strike_comes_once_the_army_had_time_to_arrive():
    due = strike_due(_STATE)
    assert due is not None
    assert (due.actions[0]["color"], due.actions[0]["building"]) == ("red", "monastery")
    for waits in (
        {"last_attack": AttackOrder("red", 990.0, 100)},
        {"last_attack": AttackOrder("green", 900.0, 100)},
        {"last_attack": None},
        {"countdowns": ()},
        {"villagers": 100},
        {"suppressed_actions": frozenset({STRIKE})},
    ):
        assert strike_due(replace(_STATE, **waits)) is None
    wonder = strike_due(replace(_STATE, countdowns=(replace(_RED, relics=False),)))
    assert wonder is not None and wonder.actions[0]["building"] == "wonder"


def _strike(monkeypatch, ledger, shown_at, *, groups=("0", "9"), confidence=0.8):
    """A monastery stands in the view at `shown_at`; what was looked at and pressed."""
    ledger.minimap = MinimapReading((_BASE, _OUTPOST), ex._now())
    ledger.army_groups = list(groups)
    views, keys = [], []

    async def show(spot):
        views.append(spot)
        ledger.note_view_key()
        ledger.spatial_valid = True
        there = [{
            "id": "m", "class": "monastery", "center": (900, 500), "confidence": confidence,
            "bbox": (800, 400, 1000, 600), "camera_revision": ledger.camera_revision,
        }]
        ex.set_detected_entities(there if spot == shown_at else [])
        return True

    async def select(_capture, modifier, _intent, _looks=3, *, key=","):
        keys.append("+".join(filter(None, (modifier, key))))
        return ex._IdleSelection(soldiers=True)

    monkeypatch.setattr(ex, "_show_on_minimap", show)
    monkeypatch.setattr(ex, "_select_soldiers", select)
    monkeypatch.setattr(ex, "_preview_capture_fn", object())
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    result = asyncio.run(
        ex.execute_action({"type": "strike_holding", "color": "red", "building": "monastery"})
    )
    return result, views, keys


def test_the_army_groups_are_ordered_at_the_monastery(
    fake_pyautogui, monkeypatch, ledger  # noqa: F811
):
    result, views, keys = _strike(monkeypatch, ledger, _OUTPOST.point)
    assert result.success, result.detail
    assert views == [_BASE.point, _OUTPOST.point]
    assert keys == ["0", "9"]
    assert fake_pyautogui.names().count("rightClick") == 2
    assert ledger.holding_seen == _OUTPOST.point  # Looked at first the next time.
    assert STRIKE in ex.ledger_policy_state().suppressed_actions


def test_without_groups_all_soldiers_go(fake_pyautogui, monkeypatch, ledger):  # noqa: F811
    result, _views, keys = _strike(monkeypatch, ledger, _BASE.point, groups=())
    assert result.success and keys == ["shift+,"]


@pytest.mark.parametrize(("place", "confidence"), [((0, 0), 0.8), (_BASE.point, 0.3)])
def test_nothing_is_ordered_when_no_monastery_shows(
    fake_pyautogui, monkeypatch, ledger, place, confidence  # noqa: F811
):
    result, _views, keys = _strike(monkeypatch, ledger, place, confidence=confidence)
    assert not result.success and not keys
    assert "rightClick" not in fake_pyautogui.names()
