"""The countdown of a victory: a pennant under the top bar, at the right edge.

Whoever keeps a Wonder (or every relic) standing until its number is 0 wins. The pennant
has its owner's colour, a picture in a black square, and the years left. In one game it
hung there for eight minutes, from 195 years to 0, and the agent never knew. The colour
alone already says who; one reading alone is not believed.

Its measures are the game's own (`widgetui/wonderpanel.json`), at 1920x1080 half of them.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np
from PIL import Image

from . import game_clock, roster
from .hud_scale import scale_for
from .resource_ocr import _classify_bank, _field_components, _normalize_glyph, load_templates

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .game_profile import PlayerColor, Relationship
    from .resource_ocr import TemplateBank

_TEMPLATES = Path(__file__).parent / "resource_ocr_assets" / "templates"
_BANK = _TEMPLATES / "1920x1080_pennant"
# The upper part of the picture for relics, and where it starts in the pennant's picture.
# It scored 0.99 on every frame with it, and the game's pictures of Wonders under 0.
_RELICS, _RELICS_AT = _TEMPLATES / "pennant_relics.png", (61, 3)
_RELICS_LIKENESS = 0.7
# The picture's rows and width; the number's rows, and how far it reaches past the
# picture on both sides; how far left of the edge the pennants of eight players may hang.
_PICTURE_ROWS, _PICTURE_WIDTH = (62, 75), 30
_NUMBER_ROWS, _NUMBER_REACH = (91, 110), 8
_REACH = 440
# The black square's edge, and the strip of the owner's colour beside it.
_EDGE, _STRIP = 3, 3
_BLACK = 45
_WHITE = 140
_LEAST_LIKENESS = 0.6
# The pennants' hues, 0 to 180, and how much colour the gray one lacks.
_HUES: dict[PlayerColor, tuple[int, int]] = {
    "orange": (9, 24), "yellow": (25, 38), "green": (45, 75), "cyan": (80, 98),
    "blue": (100, 130), "purple": (138, 172),
}
_LEAST_SATURATION, _LEAST_VALUE = 90, 90
_GRAYS = (95, 150)
# One year of the countdown at the usual speed: 185 years took 464 s of a game.
YEAR_SECONDS = 2.5
# Years a second reading may be off from what the time between them says.
_SLACK_YEARS = 3.0
# A menu or a flash covers the pennant for a moment. Later, it is gone.
_GONE_SECONDS = 12.0
_TOLD_SECONDS = 300.0


@dataclass(frozen=True, slots=True)
class Pennant:
    """One countdown as one frame shows it. `years` is None where they can't be read."""

    color: PlayerColor
    years: int | None
    relics: bool = False  # All relics are held, instead of a Wonder.


@functools.cache
def _bank() -> TemplateBank:
    return load_templates(_BANK, include_slash=False)


def read(rgb: NDArray[np.uint8]) -> tuple[Pennant, ...]:
    """The pennants on a frame, from the right."""
    height, width = cast("tuple[int, int]", rgb.shape[:2])
    scale = scale_for(width, height)
    top, bottom = (round(row * scale) for row in _PICTURE_ROWS)
    left = max(width - round(_REACH * scale), 0)
    band = rgb[top:bottom, left:]
    size, edge = round(_PICTURE_WIDTH * scale), max(round(_EDGE * scale), 1)
    strip = max(round(_STRIP * scale), 1)
    dark = np.asarray(band.max(axis=(0, 2)) if band.size else [], dtype=np.int16) <= _BLACK
    found: list[Pennant] = []
    x = band.shape[1] - size - strip
    while x >= strip:
        if dark[x + 1 : x + edge].all() and dark[x + size - edge : x + size - 1].all():
            colors = {
                _color(band[:, x - strip : x]),
                _color(band[:, x + size - 1 : x + size - 1 + strip]),
            }
            color = colors.pop()
            if not colors and color is not None:
                found.append(
                    Pennant(
                        color, _years(rgb, left + x, size, scale), _relics(rgb, left + x, scale)
                    )
                )
                x -= size
                continue
        x -= 1
    return tuple(found)


def _color(strip: NDArray[np.uint8]) -> PlayerColor | None:
    """The player colour of a pennant's cloth, or None for anything else."""
    middle = np.median(strip.reshape(-1, 3), axis=0).astype(np.uint8)
    hue, saturation, value = (
        int(v) for v in cv2.cvtColor(middle.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0]
    )
    if saturation < 25 and _GRAYS[0] <= value <= _GRAYS[1]:
        return "gray"
    if saturation < _LEAST_SATURATION or value < _LEAST_VALUE:
        return None
    if hue < 6 or hue > 174:
        return "red"
    return next((color for color, (low, high) in _HUES.items() if low <= hue <= high), None)


@functools.cache
def _relics_picture() -> NDArray[np.uint8]:
    with Image.open(_RELICS) as file:
        return np.asarray(file.convert("L"))


def _relics(rgb: NDArray[np.uint8], x: int, scale: float) -> bool:
    """Whether the picture that starts at column `x` is the one for relics."""
    picture = _relics_picture()
    height, width = (round(side * scale) for side in picture.shape)
    top, left = round(_RELICS_AT[0] * scale), x + round(_RELICS_AT[1] * scale)
    seen = cv2.cvtColor(np.ascontiguousarray(rgb[top : top + height, left : left + width]), cv2.COLOR_RGB2GRAY)
    seen = cv2.resize(seen, picture.shape[::-1], interpolation=cv2.INTER_AREA)
    likeness = cv2.matchTemplate(seen, picture, cv2.TM_CCOEFF_NORMED)
    return float(likeness.max()) >= _RELICS_LIKENESS


def _years(rgb: NDArray[np.uint8], x: int, size: int, scale: float) -> int | None:
    """The white number under the picture that starts at column `x`."""
    top, bottom = (round(row * scale) for row in _NUMBER_ROWS)
    reach = round(_NUMBER_REACH * scale)
    number = rgb[top:bottom, max(x - reach, 0) : x + size + reach]
    white = np.where(number.min(axis=-1) > _WHITE, 255, 0).astype(np.uint8)
    digits = ""
    for glyph in _field_components(white):
        digit, likeness = _classify_bank(_normalize_glyph(glyph), _bank())
        if likeness < _LEAST_LIKENESS:
            return None
        digits += digit
    return int(digits) if 1 <= len(digits) <= 3 else None


@dataclass(frozen=True, slots=True)
class Countdown:
    """A victory that comes when `years` reach 0, unless it is stopped."""

    color: PlayerColor
    years: int
    at: float
    relics: bool = False

    def seconds_left(self, now: float) -> float:
        """The time until then, at this game's speed."""
        return max(game_clock.paced(self.years * YEAR_SECONDS) - (now - self.at), 0.0)

    @property
    def side(self) -> Relationship | None:
        """Whose it is, or None while nobody is known by that colour."""
        who = roster.current()
        return None if who is None else who.relationships().get(self.color)

    @property
    def hostile(self) -> bool:
        """Whether it ends the game against us. A colour not known counts as an enemy's,
        except our own usual one."""
        return self.side == "enemy" or (self.side is None and self.color != roster.OWN)


@dataclass(slots=True)
class WonderWatch:
    """The countdowns two readings agreed on."""

    _once: dict[PlayerColor, Countdown] = field(default_factory=dict)
    _sure: dict[PlayerColor, Countdown] = field(default_factory=dict)
    _ended: set[PlayerColor] = field(default_factory=set)
    # Countdowns that began or ended since the strategist was told.
    news: bool = False

    def note(self, pennants: tuple[Pennant, ...], now: float) -> tuple[Countdown, ...]:
        """Take in one frame's pennants; returns the countdowns that are new."""
        new = []
        for pennant in pennants:
            if pennant.years is None:
                continue
            reading = Countdown(pennant.color, pennant.years, now, pennant.relics)
            before = self._once.get(pennant.color)
            self._once[pennant.color] = reading
            if before is None or not _agrees(before, reading):
                continue
            known = self._sure.get(pennant.color)
            if known is None or now - known.at > _GONE_SECONDS:
                new.append(reading)
            self._sure[pennant.color] = reading
            self._ended.discard(pennant.color)
        ended = {c.color for c in self.over(now)} - self._ended
        self._ended |= ended
        self.news = self.news or bool(new) or bool(ended)
        return tuple(new)

    def standing(self, now: float) -> tuple[Countdown, ...]:
        """The countdowns that still run, the one that ends first in front."""
        running = [c for c in self._sure.values() if now - c.at <= _GONE_SECONDS]
        return tuple(sorted(running, key=lambda countdown: countdown.years))

    def over(self, now: float) -> tuple[Countdown, ...]:
        """The countdowns that ended, for as long as plans may still be about them."""
        return tuple(c for c in self._sure.values() if _GONE_SECONDS < now - c.at <= _TOLD_SECONDS)


def _agrees(before: Countdown, after: Countdown) -> bool:
    """Whether the years went down as the time between two readings says."""
    passed = (after.at - before.at) / game_clock.paced(YEAR_SECONDS)
    return -_SLACK_YEARS <= before.years - after.years - passed <= _SLACK_YEARS


__all__ = ["YEAR_SECONDS", "Countdown", "Pennant", "WonderWatch", "read"]
