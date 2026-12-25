"""The start signal: know within a few hundredths of a second that a match is on screen.

The agent may be started before the match has loaded. It then only watches the few
pixels where the resource icons appear, so that the first key follows the first picture
of the match, with no detector, no OCR of the whole screen and no model in the way.

It also tells a match that has just begun from one already running: the opening is
keys pressed blind, and in a running town they would train, herd and build at random.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import structlog

from . import game_clock, hud_scale
from .game_screen import popup_open
from .providers.strategist import read_hud_pixels
from .resource_ocr import calibration_for
from .screen import capture_native, capture_parts
from .window import get_game_window_rect

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from numpy.typing import NDArray

    from .resource_ocr import ResourceReadings

log = structlog.stdlib.get_logger()

# Between two looks at the icons while no match is on screen. A look takes 6 ms.
_POLL_SECONDS = 0.02
# How often the HUD's size is measured anew while nothing shows (another UI scale setting).
_MEASURE_EVERY = 2.0
# Without the icons for this long, the whole bar is read now and then: another HUD skin.
_READ_WITHOUT_ICONS_AFTER = 8.0
_READ_WITHOUT_ICONS_EVERY = 3.0
# A lobby can stand open for long. Past this no key is ever pressed.
_GIVE_UP_SECONDS = 1800.0
# The bar is drawn before its numbers are: so long it may take to show a plausible start.
_SETTLE_SECONDS = 1.0
# A menu left open over a match, as long as `wait_for_play` gave it.
_MENU_SECONDS = 60.0
_CLOCK_SECONDS = 2.0
# What a match that has just begun looks like. Chinese start with 6 villagers, Mayans 4.
_FRESH_CLOCK_SECONDS = 40
_MOST_VILLAGERS = 7
_MOST_POPULATION = 8


@dataclass(frozen=True, slots=True)
class MatchStart:
    """A match found on screen. `fresh` allows the opening's blind keys."""

    signal_at: float  # Monotonic: when the picture that showed it was taken.
    witnessed: bool  # The HUD was seen to appear, so this is no old match.
    readings: ResourceReadings
    fresh: bool
    reason: str  # Why it is not fresh; empty when it is.


@dataclass(frozen=True, slots=True)
class Eyes:
    """What the wait looks through; replaced in tests."""

    top: Callable[[], Awaitable[tuple[NDArray[np.uint8], float]]]  # The icons' strip.
    full: Callable[[], Awaitable[tuple[NDArray[np.uint8], float]]]
    read: Callable[[NDArray[np.uint8]], Awaitable[ResourceReadings]]
    clock: Callable[[NDArray[np.uint8]], Awaitable[int | None]]


def population_of(readings: ResourceReadings) -> tuple[int, int] | None:
    """Population and cap from the bar's "4/5", or None unread."""
    text = readings.get("population")
    if not isinstance(text, str) or "/" not in text:
        return None
    used, _, cap = text.partition("/")
    return (int(used), int(cap)) if used.isdigit() and cap.isdigit() else None


def not_fresh(readings: ResourceReadings, clock_seconds: int | None) -> str:
    """Why the opening's blind keys must not be pressed; empty when they may.

    Without a clock the town itself has to say so: the villagers of a match under way
    are at work, and there are more of them than any match starts with.
    """
    if clock_seconds is not None and clock_seconds > _FRESH_CLOCK_SECONDS:
        return f"the game clock reads {clock_seconds} s"
    population = population_of(readings)
    if population is None or not isinstance(readings.get("food"), int):
        return "food or population unread"
    used, cap = population
    if cap == 0:  # Every building is gone: the last picture of a lost match.
        return "no room at all"
    villagers = readings.get("villagers")
    if used > _MOST_POPULATION:
        return f"population {used}"
    if isinstance(villagers, int):
        if villagers > _MOST_VILLAGERS:
            return f"{villagers} villagers"
        if used > villagers + 1:  # Only the scout comes with them.
            return f"population {used} with {villagers} villagers"
    if readings.get("idle_present") is not True:
        return "the villagers are at work"
    idle = readings.get("idle_count")
    if isinstance(idle, int) and isinstance(villagers, int) and idle < villagers:
        return f"only {idle} of {villagers} villagers are idle"
    return ""


def warm_up() -> None:
    """Load the icons and digit samples beforehand: the first read took 230 ms."""
    rect = get_game_window_rect()
    if rect is None:
        return

    def load() -> None:
        try:
            width, height = rect[2], rect[3]
            hud_scale.bar_visible(np.zeros((height, width, 3), np.uint8), width, height)
            if (calibration := calibration_for(width, height)) is not None:
                calibration.digit_samples(include_slash=False)
                calibration.digit_samples(include_slash=True)
        except Exception as error:
            log.warning("match_start_warm_up_failed", error=repr(error))

    threading.Thread(target=load, name="match-start-warm-up", daemon=True).start()


def _grab_top() -> tuple[NDArray[np.uint8], float]:
    rect = get_game_window_rect()
    if rect is not None:
        width, height = rect[2], rect[3]
        scale = hud_scale.scale_for(width, height)
        box = (0, 0, round(460 * scale), round(70 * scale))
        if (part := capture_parts([box])) is not None:
            return part.pixels(), part.captured_at
    capture = capture_native()
    return capture.pixels(), capture.captured_at


def _grab_full() -> tuple[NDArray[np.uint8], float]:
    capture = capture_native()
    return capture.pixels(), capture.captured_at


async def _top() -> tuple[NDArray[np.uint8], float]:
    return await asyncio.to_thread(_grab_top)


async def _full() -> tuple[NDArray[np.uint8], float]:
    return await asyncio.to_thread(_grab_full)


async def _read(rgb: NDArray[np.uint8]) -> ResourceReadings:
    height, width = rgb.shape[:2]
    # "critical": no age text and no slow fallback.
    readings, _calibration = await read_hud_pixels(rgb, full_size=(width, height), mode="critical")
    return readings


async def _clock(rgb: NDArray[np.uint8]) -> int | None:
    height, width = rgb.shape[:2]
    try:
        async with asyncio.timeout(_CLOCK_SECONDS):
            found = await asyncio.to_thread(game_clock.read, rgb, width, height)
    except Exception as error:  # A missing clock only leaves the town to say.
        log.warning("start_clock_unread", error=repr(error))
        return None
    if found is None:
        return None
    game_clock.note(found)
    return found.seconds


GAME_EYES = Eyes(_top, _full, _read, _clock)


def _bar_shows(top: NDArray[np.uint8]) -> bool:
    height, width = top.shape[:2]
    return hud_scale.bar_visible(top, width, height)


def _looks_like_a_match(readings: ResourceReadings) -> bool:
    """A bar read without its icons having matched: everything on it has to make sense."""
    population = population_of(readings)
    return (
        population is not None
        and 0 < population[0] <= population[1] + 10
        and sum(isinstance(readings.get(kind), int) for kind in ("food", "wood", "gold", "stone"))
        >= 3
    )


async def wait_for_match(
    stopping: Callable[[], bool],
    eyes: Eyes = GAME_EYES,
    *,
    give_up_after: float = _GIVE_UP_SECONDS,
    poll: float = _POLL_SECONDS,
) -> MatchStart | None:
    """Watch until a match is on screen and uncovered; None when stopped or never."""
    began = time.monotonic()
    absent = False  # Whether a picture without the HUD was seen.
    shown_at: float | None = None
    covered_since: float | None = None
    measured_at = read_at = began
    while not stopping():
        top, captured_at = await eyes.top()
        now = time.monotonic()
        visible = await asyncio.to_thread(_bar_shows, top)
        frame: NDArray[np.uint8] | None = None
        if not visible and now - measured_at >= _MEASURE_EVERY:
            measured_at = now
            frame, captured_at = await eyes.full()
            await asyncio.to_thread(hud_scale.learn, frame, frame.shape[1], frame.shape[0])
            visible = await asyncio.to_thread(_bar_shows, frame)
        if (
            not visible
            and now - began >= _READ_WITHOUT_ICONS_AFTER
            and now - read_at >= _READ_WITHOUT_ICONS_EVERY
        ):
            read_at = now
            frame, captured_at = await eyes.full()
            visible = _looks_like_a_match(await eyes.read(frame))
        if not visible:
            absent, shown_at, covered_since = True, None, None
            if now - began >= give_up_after:
                log.error("no_match_appeared", waited=round(now - began))
                return None
            await asyncio.sleep(poll)
            continue
        if frame is None:
            frame, _later = await eyes.full()
        if popup_open(frame):
            covered_since = covered_since or now
            if now - covered_since >= _MENU_SECONDS:
                log.error("match_stays_covered", seconds=_MENU_SECONDS)
                return None
            await asyncio.sleep(0.1)
            continue
        covered_since = None
        shown_at = shown_at if shown_at is not None else captured_at
        readings = await eyes.read(frame)
        witnessed = absent
        clock = None if witnessed else await eyes.clock(frame)
        reason = not_fresh(readings, clock)
        # A clock that is too late settles it; numbers may still be coming.
        settled = clock is not None and clock > _FRESH_CLOCK_SECONDS
        if reason and not settled and time.monotonic() - shown_at < _SETTLE_SECONDS:
            await asyncio.sleep(0.03)
            continue
        log.info(
            "start_signal",
            witnessed=witnessed,
            fresh=not reason,
            reason=reason,
            clock=clock,
            waited=round(time.monotonic() - began, 2),
            readings=dict(readings),
        )
        return MatchStart(shown_at, witnessed, readings, not reason, reason)
    return None


__all__ = ["GAME_EYES", "Eyes", "MatchStart", "not_fresh", "population_of", "wait_for_match", "warm_up"]
