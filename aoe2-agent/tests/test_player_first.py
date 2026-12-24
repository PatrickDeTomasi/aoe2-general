"""The player's hand and window come first: no pulling to the front, and no key after the
army window closed, setup included."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent import game_loop as gl
from gameplay_agent import window_link
from gameplay_agent.loops import act, perceive
from gameplay_agent.memory import AgentMemory

from tests.loop_fakes import FakeActuator
from tests.test_control import ctx  # noqa: F401  # The same loop context.


@pytest.fixture
def front(monkeypatch):
    """Another window is in front; `pulled` notes when the game was pulled over it."""
    state = SimpleNamespace(pulled=[], game=False)

    def focus(*_args):
        state.pulled.append(time.monotonic())
        return True

    monkeypatch.setattr(perceive, "is_game_running", lambda: True)
    monkeypatch.setattr(perceive, "_HAND_POLL_SECONDS", 0.001)
    for module in (perceive, ex):
        monkeypatch.setattr(module, "ensure_game_focused", focus)
    for module in (perceive, ex, act):
        monkeypatch.setattr(module, "game_in_front", lambda: state.game)
    monkeypatch.setattr(ex, "game_platform", lambda: "windows")
    return state


def test_the_game_waits_behind_while_the_player_is_busy(ctx, front):  # noqa: F811
    ctx.control.touch()

    async def run():
        waiting = asyncio.create_task(perceive._wait_until_playable(ctx))
        await asyncio.sleep(0.05)
        assert not front.pulled and not waiting.done()
        ctx.control.touched_at = time.monotonic() - 2  # Still, but only just.
        await asyncio.sleep(0.05)
        assert not front.pulled
        ctx.control.touched_at = time.monotonic() - 5
        assert await asyncio.wait_for(waiting, 2)

    asyncio.run(run())
    assert len(front.pulled) == 1
    assert not ctx.stopping  # Waiting is no focus failure.


def test_the_game_is_not_pulled_forward_while_the_player_plays(ctx, front):  # noqa: F811
    ctx.control.who = "player"

    async def run():
        waiting = asyncio.create_task(perceive._wait_until_playable(ctx))
        await asyncio.sleep(0.05)
        assert not waiting.done()
        front.game = True  # He brought it forward himself.
        return await asyncio.wait_for(waiting, 2)

    assert asyncio.run(run())


def test_no_action_is_chosen_while_the_player_is_in_another_window(ctx, front):  # noqa: F811
    ctx.control.touched_at = time.monotonic() - 2
    assert act._hands_off_reason(ctx) == "player_elsewhere"
    front.game = True
    assert act._hands_off_reason(ctx) is None
    front.game = False
    ctx.control.touched_at = time.monotonic() - 5
    assert act._hands_off_reason(ctx) is None


def test_a_batch_does_not_pull_the_game_forward_either(ctx, front):  # noqa: F811
    ctx.ledger.may_take_front = lambda: False
    results = asyncio.run(ex.execute_actions([{"type": "press", "key": "h"}]))
    assert [r.success for r in results] == [False]
    assert not front.pulled


class _Actuator(FakeActuator):
    """Counts the batches that would have reached the game."""

    def __init__(self):
        super().__init__()
        self.sent = 0
        self.after = lambda: None

    async def execute(self, actions):
        self.sent += 1
        self.after()
        return []


@pytest.fixture
def setup(monkeypatch, tmp_path):
    """`game_loop` with nothing real behind it."""
    monkeypatch.setattr(window_link, "_closed", threading.Event())
    state = SimpleNamespace(actuator=_Actuator(), focused=0, closed=window_link._closed)

    def focus():
        state.focused += 1
        return True

    async def look():
        return np.zeros((8, 8, 3), np.uint8)

    async def no_clocks(*args):
        if args[-1] is not None:
            args[-1].close()

    monkeypatch.setattr(gl, "GameActuator", lambda: state.actuator)
    monkeypatch.setattr(gl, "publish_status", lambda _status: None)
    monkeypatch.setattr(gl, "last_status", dict)
    monkeypatch.setattr(gl, "_start_warm_ups", lambda _provider: [])
    monkeypatch.setattr(gl, "game_platform", lambda: "windows")
    monkeypatch.setattr(gl, "is_game_running", lambda: True)
    monkeypatch.setattr(gl, "ensure_game_focused", focus)
    monkeypatch.setattr(gl, "log_run_info", lambda: None)
    monkeypatch.setattr(gl, "_look", look)
    monkeypatch.setattr(gl, "_run_clocks", no_clocks)
    monkeypatch.setattr(gl.config, "log_dir", str(tmp_path))
    monkeypatch.setattr(gl.config, "game_profile_path", None)

    async def advisor_close():
        return None

    def play():
        memory = AgentMemory()
        asyncio.run(gl.game_loop(
            SimpleNamespace(loaded_memory_titles=[]), SimpleNamespace(aclose=advisor_close),
            memory=memory, use_detection=False,
        ))
        return memory.game_end_reason

    state.play = play
    return state


async def _no_menu(_look, _seconds=0.0):
    return True


def test_setup_sends_its_keys_while_the_window_is_open(setup, monkeypatch):
    monkeypatch.setattr(gl, "wait_for_play", _no_menu)
    setup.play()
    assert setup.focused and setup.actuator.sent == 3


def test_a_window_closed_before_setup_leaves_the_game_alone(setup, monkeypatch):
    monkeypatch.setattr(gl, "log_run_info", setup.closed.set)
    assert setup.play() == "window_closed"
    assert not setup.focused and not setup.actuator.sent


def test_a_window_closed_while_setup_waits_for_a_menu_ends_it(setup, monkeypatch):
    async def forever(_look):
        setup.closed.set()
        await asyncio.sleep(30)
        return True

    monkeypatch.setattr(gl, "wait_for_play", forever)
    started = time.monotonic()
    assert setup.play() == "window_closed"
    assert time.monotonic() - started < 5
    assert not setup.actuator.sent


def test_a_window_closed_between_two_setup_keys_stops_the_second(setup, monkeypatch):
    monkeypatch.setattr(gl, "wait_for_play", _no_menu)
    setup.actuator.after = setup.closed.set
    assert setup.play() == "window_closed"
    assert setup.actuator.sent == 1
