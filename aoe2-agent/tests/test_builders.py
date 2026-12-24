"""Two villagers on control groups build what isn't a farm: a key selects them.

On 23 December 7 of 20 building orders in the Feudal Age failed because the click missed a
villager who walked, at 3 to 5 s each.
"""

from __future__ import annotations

import pytest
from gameplay_agent import executor as ex

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401


def test_a_builder_is_free_again_when_his_building_can_stand(ledger, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: now[0])
    assert ex._free_builder() is None
    ledger.builders.update({"6": 130.0, "5": 120.0})
    assert ex._free_builder() is None
    now[0] = 121.0
    assert ex._free_builder() == "5"


@pytest.mark.parametrize("key", ["1", "2", "3"])
def test_the_player_s_groups_are_never_written(fake_pyautogui, key):  # noqa: F811
    refused = _run(ex._handle_press({"key": key, "modifiers": ["ctrl"], "own_group": True}, "x"))
    assert not refused.success


def test_a_third_villager_replaces_the_builder_done_soonest(fake_pyautogui, ledger):  # noqa: F811
    assert [_run(ex._keep_as_builder("house")) for _ in range(2)] == ["6", "5"]
    ledger.builders.update({"6": 130.0, "5": 120.0})
    assert _run(ex._keep_as_builder("house")) == "5"
    assert set(ledger.builders) == {"6", "5"}


def test_farms_and_houses_are_tried_again_soon(ledger, monkeypatch):
    monkeypatch.setattr(ex, "_now", lambda: 100.0)
    for _ in range(8):
        ledger.hold_after_failure("build_farm")
        ledger.hold_after_failure("build_market")
    assert ledger.retry_after["build_farm"] == 112.0 < ledger.retry_after["build_market"]


def test_a_woodcutter_builds_before_a_farmer(ledger, monkeypatch):
    asked = []

    def target(job=None, *, skip=None, sure=False):
        asked.append(job)
        return ("farmer", (1, 1)) if job is None else None

    monkeypatch.setattr(ex, "_verified_villager_target", target)
    assert ex._builder_target() == ("farmer", (1, 1))
    assert asked == ["wood", "idle", None]


def test_a_villager_is_taken_by_a_box():
    """The flag was lost where actions are validated, and every order still clicked."""
    from gameplay_agent.models import ClickAction

    action = ClickAction(type="click", x=5, y=5, box=True, intent="x").model_dump()
    assert action["box"] is True


def test_the_box_is_drawn_and_let_go(monkeypatch, ledger):
    import asyncio

    did = []

    class Mouse:
        def moveTo(self, x, y): did.append((x, y))
        def mouseDown(self, button): did.append("down")
        def mouseUp(self, button): did.append("up")

    monkeypatch.setattr(ex, "pyautogui", Mouse())
    asyncio.run(ex._box_around(100, 100))
    assert did == [(70, 65), "down", (100, 100), (130, 135), "up"]
