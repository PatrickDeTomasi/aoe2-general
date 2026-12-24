"""The player takes the mouse and keyboard, and the agent takes over again."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from gameplay_agent import control as control_module
from gameplay_agent import executor as ex
from gameplay_agent import orders, take_stock
from gameplay_agent.control import Control, follow_control
from gameplay_agent.goal_logger import GoalLogger
from gameplay_agent.goals import GoalManager
from gameplay_agent.loops import act
from gameplay_agent.loops.context import LoopContext
from gameplay_agent.loops.snapshot import Perception
from gameplay_agent.memory import AgentMemory

from tests.loop_fakes import FakeActuator


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(control_module, "_POLL_SECONDS", 0.001)
    ledger = ex.ActionLedger()
    token = ex.bind_ledger(ledger)
    yield LoopContext(
        memory=AgentMemory(), goal_manager=GoalManager(), goal_logger=GoalLogger(tmp_path),
        source=None, actuator=FakeActuator(), ledger=ledger,
    )
    ex.unbind_ledger(token)


async def _until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.002)


def _drive(ctx, script, come_back):
    async def run():
        task = asyncio.create_task(follow_control(ctx, come_back))
        try:
            await script()
        finally:
            ctx.stop.set()
            await task
    asyncio.run(run())


async def _fine():
    return None


def test_there_and_back(ctx):
    ledger = ctx.ledger
    ledger.retry_after["build_house"] = time.monotonic() + 60
    ledger.failures_in_a_row["build_house"] = 4
    ledger.building_purchases["mill"] = ex._PurchasedBuilding(1, frozenset())
    ledger.food_progress_at = 1000.0

    async def script():
        ctx.control.ask("player")
        await _until(lambda: ctx.control.who == "player")
        assert ledger.player_plays and ctx.hands_off
        await asyncio.sleep(0.05)
        ctx.memory.game_state.resources["wood"] = 777
        ctx.control.ask("ai")
        await _until(lambda: ctx.control.ai_plays)

    _drive(ctx, script, _fine)
    assert not ledger.player_plays
    assert not ledger.retry_after and not ledger.failures_in_a_row
    assert not ledger.building_purchases
    assert ledger.food_progress_at > 1000.04  # The time he played is no stall.
    before, now = ctx.control.news.split("Now:")
    assert "777" in now and "777" not in before


def test_the_action_under_way_finishes_first(ctx):
    async def script():
        async with ctx.input_lock:
            ctx.control.ask("player")
            await asyncio.sleep(0.03)
            assert ctx.control.who == "handing_over" and ctx.hands_off
            assert not ctx.ledger.player_plays
        await _until(lambda: ctx.control.who == "player")

    _drive(ctx, script, _fine)


def test_an_endless_action_is_cut_off(ctx, monkeypatch):
    monkeypatch.setattr(control_module, "_FINISH_SECONDS", 0.02)

    async def script():
        async with ctx.input_lock:
            ctx.control.ask("player")
            await _until(lambda: ctx.control.who == "player")
            assert ctx.ledger.player_plays

    _drive(ctx, script, _fine)


@pytest.mark.parametrize("failure", ["a menu is open", None])
def test_a_failed_return_leaves_the_player_in_control(ctx, failure):
    async def come_back():
        if failure is None:
            raise RuntimeError("boom")
        return failure

    async def script():
        ctx.control.ask("player")
        await _until(lambda: ctx.control.who == "player")
        ctx.control.ask("ai")
        await _until(lambda: ctx.control.problem is not None)
        assert ctx.control.who == ctx.control.wanted == "player"
        assert ctx.ledger.player_plays

    _drive(ctx, script, come_back)


def test_no_input_of_any_kind_while_the_player_plays(ctx, monkeypatch):
    class Refuse:
        def __getattr__(self, name):
            raise AssertionError(f"pyautogui.{name} was used")

    def no_focus(*_):
        raise AssertionError("the game was pulled to the front")

    monkeypatch.setattr(ex, "pyautogui", Refuse())
    monkeypatch.setattr(ex, "ensure_game_focused", no_focus)
    ctx.ledger.player_plays = True
    actions = [
        {"type": "press", "key": "h"}, {"type": "click", "x": 5, "y": 5},
        {"type": "right_click", "x": 5, "y": 5}, {"type": "scroll", "clicks": 3},
        {"type": "drag", "start_x": 1, "start_y": 1, "end_x": 9, "end_y": 9},
        {"type": "queue_villager"}, {"type": "build", "building_key": "q"},
    ]

    async def run():
        for action in actions:
            result = (await ex.execute_actions([action]))[0]
            assert not result.success, action
            assert not (await ex.execute_action(action)).success, action
        with pytest.raises(PermissionError):
            await ex._mouse_click(1, 1, "left")

    asyncio.run(run())


def test_what_was_researched_is_known_after_the_player_played(ctx):
    ctx.ledger.research_purchases["wheelbarrow"] = 100.0
    ctx.ledger.building_purchases["stable"] = object()
    control_module.start_afresh(ctx.ledger)
    assert ctx.ledger.research_purchases == {"wheelbarrow": 100.0}
    assert not ctx.ledger.building_purchases


def test_a_match_rejoined_with_the_age_unread_is_searched_for_every_building(ctx):
    pressed = []

    class Actuator:
        async def execute(self, actions):
            pressed.extend(action.key for action in actions)
            return [ex.ActionResult(True, "ok") for _ in actions]

    object.__setattr__(ctx, "actuator", Actuator())
    asyncio.run(take_stock.find_buildings(ctx))
    assert "v" in pressed  # The castle or university, which the Dark Age has not.


def test_the_actor_waits_while_the_player_plays(ctx):
    ctx.control.who = "player"
    assert asyncio.run(act.act_once(ctx, None, Perception(), tick=1)) == 0
    assert ctx.actuator.actions == []


def test_find_buildings_notes_what_stands(ctx):
    standing = {"b": "barracks", "l": "stable", "m": "market"}
    ctx.memory.update_age("Feudal Age")
    ctx.ledger.buildings_confirmed.add("mill")
    pressed = []

    class Actuator:
        async def execute(self, actions):
            for action in actions:
                pressed.append(action.key)
                if action.modifiers:  # With none standing the selection stays as it was.
                    ctx.ledger.selected_unit = standing.get(action.key, ctx.ledger.selected_unit)
            return [ex.ActionResult(True, "ok") for _ in actions]

    object.__setattr__(ctx, "actuator", Actuator())
    found = asyncio.run(take_stock.find_buildings(ctx))
    assert set(found) == {"barracks", "stable", "market"}
    assert {"barracks", "stable", "market", "mill"} <= ctx.ledger.buildings_confirmed
    assert "i" not in pressed and "v" not in pressed  # Known already; needs a later age.
    assert pressed[-1] == "h"


def test_controls_over_http(monkeypatch):
    control = Control()
    server = orders.start_server(port=18766, control=control)
    assert server is not None

    def post(body):
        request = urllib.request.Request("http://127.0.0.1:18766/control", data=json.dumps(body).encode())
        with urllib.request.urlopen(request, timeout=5) as reply:
            return json.loads(reply.read())

    def settle():
        time.sleep(0.1)
        control.who = control.wanted

    try:
        threading.Thread(target=settle).start()
        assert post({"who": "player"}) == {"ok": True, "who": "player", "problem": None}
        with urllib.request.urlopen("http://127.0.0.1:18766/status", timeout=5) as reply:
            assert json.loads(reply.read())["who_plays"] == "player"
        monkeypatch.setitem(orders._SETTLE_SECONDS, "ai", 0.05)
        assert post({"who": "ai"})["ok"] is False
        with pytest.raises(urllib.error.HTTPError):
            post({"who": "cat"})
    finally:
        server.shutdown()
