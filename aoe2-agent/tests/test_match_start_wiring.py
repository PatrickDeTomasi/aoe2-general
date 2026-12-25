"""`game_loop` waits for the match, opens a fresh one blind and looks at any other."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from gameplay_agent import game_loop as gl
from gameplay_agent.match_start import MatchStart
from gameplay_agent.opening_burst import OpeningResult

from tests.test_player_first import setup  # noqa: F401 - the fixture


@pytest.fixture
def opening(setup, monkeypatch):  # noqa: F811
    """`game_loop` with detection, a match to be found and the burst recorded."""
    seen = SimpleNamespace(bursts=0, fresh=True, found=True, detector=object(), used=[])

    async def wait(_stopping):
        if not seen.found:
            return None
        reason = "" if seen.fresh else "the game clock reads 600 s"
        return MatchStart(time.monotonic(), True, {}, seen.fresh, reason)

    async def burst(ctx, _start, detector_ready):
        seen.bursts += 1
        await detector_ready()
        return OpeningResult(zoomed=True)

    async def no_menu(_look, _seconds=0.0):
        return True

    monkeypatch.setattr(gl.match_start, "wait_for_match", wait)
    monkeypatch.setattr(gl.match_start, "warm_up", lambda: None)
    monkeypatch.setattr(gl, "play_opening", burst)
    monkeypatch.setattr(gl, "wait_for_play", no_menu)
    monkeypatch.setattr(gl.GameSource, "use_detector", lambda _self, found: seen.used.append(found))

    async def close():
        return None

    def play():
        from gameplay_agent.memory import AgentMemory

        memory = AgentMemory()
        asyncio.run(gl.game_loop(
            SimpleNamespace(loaded_memory_titles=[]), SimpleNamespace(aclose=close),
            memory=memory, detector_factory=lambda: seen.detector,
        ))
        return memory.game_end_reason

    seen.play, seen.setup = play, setup
    return seen


def test_a_fresh_match_is_opened_blind_and_nothing_is_pressed_twice(opening):
    opening.play()
    assert opening.bursts == 1
    assert opening.setup.actuator.sent == 0  # No zoom or scout keys a second time.
    assert opening.used and set(opening.used) == {opening.detector}


def test_a_match_under_way_gets_no_blind_keys(opening):
    opening.fresh = False
    opening.play()
    assert opening.bursts == 0
    assert opening.setup.actuator.sent >= 2  # The looked-at way: select, zoom, scout.
    assert opening.used == [opening.detector]


def test_without_a_match_no_key_is_pressed(opening):
    opening.found = False
    assert opening.play() == "no_match"
    assert opening.bursts == 0 and opening.setup.actuator.sent == 0
