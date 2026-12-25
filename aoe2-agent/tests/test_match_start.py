"""The start signal: not on menus, loading screens or a match under way."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from gameplay_agent import hud_scale
from gameplay_agent.match_start import Eyes, not_fresh, wait_for_match

_START = {
    "food": 200, "wood": 200, "gold": 100, "stone": 200, "population": "4/5",
    "villagers": 3, "idle_present": True, "idle_count": 3,
}
_ICON_LEFT = {"food": 108, "gold": 209, "stone": 309}


@pytest.fixture(autouse=True)
def _default_hud_size():
    hud_scale.forget()
    yield
    hud_scale.forget()


def _screen(value: int = 0) -> np.ndarray:
    return np.full((1080, 1920, 3), value, np.uint8)


def _hud(value: int = 120) -> np.ndarray:
    """A match on screen: the three resource icons where a 1080p HUD has them."""
    frame = _screen(value)
    for name, left in _ICON_LEFT.items():
        icon = hud_scale._icon(name)
        frame[8 : 8 + icon.shape[0], left : left + icon.shape[1]] = icon
    return frame


class _Eyes:
    """Shows `frames` one by one, then the last for good."""

    def __init__(self, frames, readings=_START, clock=None):
        self.frames = list(frames)
        self.shown = 0
        self.readings = readings
        self.clock_seconds = clock
        self.reads = self.clock_reads = 0
        self.current = self.frames[0]

    async def top(self):
        self.current = self.frames[min(self.shown, len(self.frames) - 1)]
        self.shown += 1
        return self.current, time.monotonic()

    async def full(self):
        return self.current, time.monotonic()

    async def read(self, _frame):
        self.reads += 1
        return dict(self.readings)

    async def clock(self, _frame):
        self.clock_reads += 1
        return self.clock_seconds

    def eyes(self):
        return Eyes(self.top, self.full, self.read, self.clock)


def _wait(seen: _Eyes, polls: int = 200, **kwargs):
    return asyncio.run(
        wait_for_match(lambda: seen.shown >= polls, seen.eyes(), poll=0.001, **kwargs)
    )


def test_the_bar_is_found_only_where_the_icons_are():
    assert hud_scale.bar_visible(_hud(), 1920, 1080)
    assert hud_scale.bar_visible(_hud()[:70, :460], 1920, 1080)
    noise = np.random.default_rng(1).integers(0, 255, (1080, 1920, 3), np.uint8)
    for frame in (_screen(0), _screen(200), noise):
        assert not hud_scale.bar_visible(frame, 1920, 1080)


def test_no_signal_on_a_menu_or_loading_screen():
    seen = _Eyes([_screen(0), _screen(60), _screen(200)])
    assert _wait(seen, polls=40) is None
    assert seen.reads == 0  # Nothing slow while there is no bar.


def test_a_match_that_appears_is_fresh_without_reading_the_clock():
    seen = _Eyes([_screen()] * 3 + [_hud()])
    before = time.monotonic()
    found = _wait(seen)
    assert found is not None and found.witnessed and found.fresh
    assert found.signal_at >= before
    assert seen.shown == 4  # Signalled by the first picture that has the bar.
    assert seen.clock_reads == 0


def test_a_match_already_running_is_not_fresh():
    seen = _Eyes([_hud()], clock=600)
    found = _wait(seen)
    assert found is not None and not found.witnessed and not found.fresh
    assert "600" in found.reason


def test_a_running_town_without_a_clock_is_not_fresh():
    town = dict(_START, food=640, population="31/35", villagers=28, idle_present=False)
    found = asyncio.run(wait_for_match(lambda: False, _Eyes([_hud()], town).eyes(), poll=0.001))
    assert found is not None and not found.fresh


def test_a_dimmed_match_waits_for_its_menu_to_close():
    dim = _hud(120)
    dim[:80, :1288] //= 6
    dim[-258:, 430:1400] //= 6
    # The icons are kept bright, so only the dimming holds the signal back.
    for name, left in _ICON_LEFT.items():
        icon = hud_scale._icon(name)
        dim[8 : 8 + icon.shape[0], left : left + icon.shape[1]] = icon
    seen = _Eyes([dim, dim, _hud()])
    found = _wait(seen)
    assert found is not None and seen.shown >= 3


@pytest.mark.parametrize(
    "readings",
    [
        _START,
        dict(_START, population="5/10", villagers=4, idle_count=4),  # Mayans.
        dict(_START, food=0, population="7/10", villagers=6, idle_count=6),  # Chinese.
        dict(_START, population="4/200"),  # Huns.
    ],
)
def test_each_civilization_s_start_is_fresh(readings):
    assert not_fresh(readings, None) == ""


@pytest.mark.parametrize(
    "changed",
    [
        {"idle_present": False},
        {"idle_count": 1},
        {"villagers": 9, "population": "10/15"},
        {"population": "8/15"},  # Soldiers beside three villagers.
        {"food": None},
        {"population": "2/0", "villagers": 2, "idle_count": 2},
        {"population": None},
    ],
)
def test_a_town_under_way_is_not(changed):
    assert not_fresh(dict(_START, **changed), None)


def test_a_late_clock_alone_settles_it():
    assert not_fresh(_START, 41)
    assert not not_fresh(_START, 12)


def test_it_gives_up_and_stops():
    seen = _Eyes([_screen()])
    assert asyncio.run(wait_for_match(lambda: False, seen.eyes(), give_up_after=0.05, poll=0.001)) is None
