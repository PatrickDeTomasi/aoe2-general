"""The army's control groups: 0 for the main army, then 9, 8 and 7; 1 and 2 are the player's."""

from __future__ import annotations

import pytest
from gameplay_agent import executor as ex
from gameplay_agent import live_tests

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401

_HOME = (1700, 900)


@pytest.fixture
def army(monkeypatch):
    """Soldiers by key press: `army.idle` selections of idle ones, `army.alive` groups."""

    class Army:
        def __init__(self):
            self.idle, self.selected = 0, False
            self.alive = {"0", "9", "8", "7"}
            self.keys, self.points = [], []

    game = Army()

    async def execute(action):
        key = "+".join([*(action.get("modifiers") or []), action["key"]])
        game.keys.append(key)
        if key == "ctrl+,":
            game.selected, game.idle = game.idle > 0, max(game.idle - 1, 0)
        elif key == "shift+,":
            game.selected = True
        elif key.isdigit():
            game.selected = key in game.alive
        return ex.ActionResult(True, "ok")

    async def grid(_icon, _capture, _looks=3):
        return game.selected

    async def attack(point, _capture):
        game.points.append(point)

    monkeypatch.setattr(ex, "execute_action", execute)
    monkeypatch.setattr(ex, "_grid_shows", grid)
    monkeypatch.setattr(ex, "_attack_move", attack)
    monkeypatch.setattr(ex, "_preview_capture_fn", object())
    return game


def test_the_idle_army_goes_to_group_0_and_later_soldiers_are_added(army):
    army.idle = 1
    _run(ex._handle_read_army({}, ""))
    army.idle = 1
    _run(ex._handle_read_army({}, ""))
    _run(ex._handle_read_army({}, ""))  # Nobody is idle: nothing is written.
    assert army.keys == ["ctrl+,", "ctrl+0", "ctrl+,", "shift+0", "ctrl+,"]


def test_an_attack_puts_each_selection_in_its_own_group(army):
    army.idle = 5
    assert _run(ex._order_idle_army(_HOME, object())).selections == 4
    assert [k for k in army.keys if k[-1].isdigit()] == ["ctrl+0", "ctrl+9", "ctrl+8", "ctrl+7"]


def test_the_army_comes_home_by_its_groups_and_a_dead_one_is_made_anew(army):
    ledger = ex.current_ledger()
    ledger.army_groups = ["0", "9"]
    army.alive = {"0"}
    assert _run(ex._recall_army(_HOME, object())).selections == 1
    assert army.keys == ["0", "9"] and army.points == [_HOME]
    assert ledger.army_groups == ["0"] and ledger.army_recalled_at is not None
    _run(ex._add_to_army_group("9"))
    assert army.keys[-1] == "ctrl+9"


def test_without_groups_all_soldiers_come_home(army):
    ex.current_ledger().army_groups = ["0"]
    army.alive = set()
    assert _run(ex._recall_army(_HOME, object())).selections == 1
    assert army.keys == ["0", "shift+,"] and army.points == [_HOME]


def test_only_the_agent_s_own_groups_can_be_written(fake_pyautogui):  # noqa: F811
    for key in "0123456789":
        order = {"type": "press", "key": key, "modifiers": ["ctrl"], "own_group": True}
        assert _run(ex.execute_action(order)).success is (
            key in ex.ARMY_GROUPS + ex.BUILDER_GROUPS or key in {ex._WALL_GROUP, ex._HANDS_GROUP}
        )
    assert not {"1", "2"} & {*ex.ARMY_GROUPS, *ex.BUILDER_GROUPS, ex._WALL_GROUP}


def test_the_live_check_wants_every_recall_to_find_its_group():
    recalls = [{"event": "army_recalled", "groups": n} for n in (2, 1)]
    added = {"event": "army_group", "new": False}
    assert live_tests._army_group([added]) is None
    assert live_tests._army_group([*recalls, added])[0]
    assert not live_tests._army_group([*recalls, {"event": "army_recalled", "groups": 0}])[0]
