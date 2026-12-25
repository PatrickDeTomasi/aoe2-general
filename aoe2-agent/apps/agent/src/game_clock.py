"""The game's own clock and speed, read off the top of the screen.

The game prints "02:50:04 (Normal - 1.7)" right of the resource bar while its "show
game time" option is on. Building and research times are in game seconds, and at
speed 2.0 two of them pass every real second. Until a speed has been read, times
are left as they are.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import structlog

from .hud_scale import scale_for

if TYPE_CHECKING:
    from numpy.typing import NDArray

log = structlog.stdlib.get_logger()

# The speed the agent's own waits were tuned at.
NORMAL_SPEED = 1.7
_LOOK_SECONDS = 10.0
# The text's place at 1920x1080: left, top, right, bottom.
_AREA = (838, 2, 1250, 30)
_ENLARGE = 2.0
_CLOCK = re.compile(r"(\d{1,2})[:.](\d{2})[:.](\d{2})")
# OCR may lose the dash or the brackets, never the figure: "(Normal - 1.7)".
_SPEED = re.compile(r"([1-9])[.,](\d)(?!\d)")
_FASTEST = 8.0


@dataclass(frozen=True, slots=True)
class GameClock:
    seconds: int  # Game time since the start.
    speed: float | None


_lock = threading.Lock()
_speed: float | None = None
_seconds: int | None = None
_seconds_at = 0.0  # Monotonic time of the last reading.
_looked_at = -1e9


def speed() -> float | None:
    """Game seconds per real second, once read."""
    return _speed


def real_seconds(game_seconds: float) -> float:
    """How long `game_seconds` last on the wall clock."""
    return game_seconds if _speed is None else game_seconds / _speed


def paced(seconds: float) -> float:
    """A wait tuned at normal speed, shortened or lengthened for this game's."""
    return seconds if _speed is None else seconds * NORMAL_SPEED / _speed


def parse(text: str) -> GameClock | None:
    """The clock in OCR's text, or None without one."""
    found = _CLOCK.search(text)
    if found is None:
        return None
    hours, minutes, seconds = (int(part) for part in found.groups())
    if minutes > 59 or seconds > 59:
        return None
    figure = _SPEED.search(text[found.end() :])
    value = None if figure is None else float(f"{figure[1]}.{figure[2]}")
    return GameClock(
        hours * 3600 + minutes * 60 + seconds,
        value if value is not None and value <= _FASTEST else None,
    )


def read(rgb: NDArray[np.uint8], width: int, height: int) -> GameClock | None:
    """The clock in a frame, or in its top band."""
    from .resource_ocr import read_text_lines

    scale = scale_for(width, height)
    x0, y0, x1, y1 = (round(value * scale) for value in _AREA)
    enlarge = max(_ENLARGE / scale, 1.0)
    area = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    if area.size == 0:
        return None
    area = cv2.resize(area, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
    # OCR finds no text that touches the picture's edge.
    area = cv2.copyMakeBorder(area, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(40, 25, 15))
    pieces = sorted(read_text_lines(area), key=lambda piece: piece.box.x0)
    return parse(" ".join(piece.text for piece in pieces))


def look(rgb: NDArray[np.uint8], width: int, height: int) -> None:
    """Read the clock in the background, when the last look was a while ago."""
    global _looked_at
    now = time.monotonic()
    with _lock:
        if now - _looked_at < _LOOK_SECONDS:
            return
        _looked_at = now
    threading.Thread(
        target=_note, args=(rgb, width, height), name="game-clock", daemon=True
    ).start()


def _note(rgb: NDArray[np.uint8], width: int, height: int) -> None:
    try:
        clock = read(rgb, width, height)
    except Exception as error:
        log.warning("game_clock_failed", error=str(error))
        return
    if clock is not None:
        note(clock)


def note(clock: GameClock) -> None:
    """Keep a reading: the speed paces waits, the time says how far the match is."""
    global _speed, _seconds, _seconds_at
    _seconds_at = time.monotonic()
    if clock.speed is not None:
        _speed = clock.speed
    _seconds = clock.seconds
    log.info("game_clock", seconds=clock.seconds, speed=_speed)


def last_seconds() -> int | None:
    """The match's time at the last reading, or None before the first."""
    return _seconds


def seconds_now() -> float | None:
    """The match's time by the last reading and what has passed since; None before one.
    A pause since then is counted too."""
    if _seconds is None:
        return None
    return _seconds + (time.monotonic() - _seconds_at) * (_speed or NORMAL_SPEED)


def forget() -> None:
    """Start over, as for a new game."""
    global _speed, _looked_at, _seconds
    _speed, _looked_at, _seconds = None, -1e9, None


__all__ = ["GameClock", "forget", "last_seconds", "look", "note", "paced", "parse", "read", "real_seconds", "seconds_now", "speed"]
