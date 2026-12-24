"""Read the game's own warning that an enemy attacks: a line in the list of messages.

"--Warning: You are being attacked by Player 2 Attila the Hun!!!--" stands at the top
left in the enemy's colour, among white lines. Its beginning is always the same, so it is
found by its shape: reading the text took seconds on a busy PC. The line also comes when
the player's own attackers are shot at far away, so by itself it says who fights, not
where (`base_watch`).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np

from . import roster
from .hud_scale import scale_for
from .players import ENEMY_COLORS

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .players import EnemyColor

# Where the messages stand at 1920x1080: left, top, right, bottom.
_MESSAGES = (20, 153, 322, 330)
# The colours the lines have, as hues of 0 to 180. Red text is written as (255, 100, 100).
# Gray has no hue: a gray enemy's warning isn't seen.
_HUES: dict[EnemyColor, int] = {
    "red": 0, "orange": 15, "yellow": 30, "green": 60, "cyan": 88, "purple": 150,
}
_HUE_TOLERANCE = 6
# A letter's pixel: bright, and far from white.
_BRIGHT, _COLOURED = 170, 90
# "--Warning: You are being attacked by", white on black, as 1920x1080 shows it.
_LINE = Path(__file__).parent / "resource_ocr_assets" / "templates" / "attack_warning.png"
# Its letters' pixels at least, before the shape is compared.
_LEAST_PIXELS = 400
_ALIKE = 0.6


def look(rgb: NDArray[np.uint8]) -> EnemyColor | None:
    """The enemy whose attack the messages on this frame warn of, if any does."""
    height, width = cast("tuple[int, int]", rgb.shape[:2])
    scale = scale_for(width, height)
    left, top, right, bottom = (round(value * scale) for value in _MESSAGES)
    messages = np.ascontiguousarray(rgb[top:bottom, left:right])
    # Grass and buildings show through behind the letters: a colour that covers more than
    # the warning's is tried too, but only the warning has its shape.
    fits = {
        color: alike(mask, scale)
        for color, mask in letters_by_color(messages).items()
        if np.count_nonzero(mask) >= _LEAST_PIXELS * scale * scale
    }
    best = max(fits, key=fits.__getitem__, default=None)
    return best if best is not None and fits[best] >= _ALIKE else None


def letters_by_color(messages: NDArray[np.uint8]) -> dict[EnemyColor, NDArray[np.bool_]]:
    """The pixels that may be letters, for each enemy's colour."""
    hue = cv2.cvtColor(messages, cv2.COLOR_RGB2HSV)[..., 0].astype(np.int16)
    most = messages.max(axis=2).astype(np.int16)
    letters = (most >= _BRIGHT) & (most - messages.min(axis=2) >= _COLOURED)
    masks: dict[EnemyColor, NDArray[np.bool_]] = {}
    for color in ENEMY_COLORS:
        if color in _HUES and roster.is_target(color):
            away = np.abs(hue - _HUES[color])
            masks[color] = letters & (np.minimum(away, 180 - away) <= _HUE_TOLERANCE)
    return masks


def alike(mask: NDArray[np.bool_], scale: float) -> float:
    """How well the warning's line fits these letters where it fits best, up to 1."""
    line = _line(scale)
    if line.shape[0] > mask.shape[0] or line.shape[1] > mask.shape[1]:
        return 0.0
    seen = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)
    return float(cv2.matchTemplate(seen, line, cv2.TM_CCOEFF_NORMED).max())


@functools.cache
def _line(scale: float) -> NDArray[np.float32]:
    image = cv2.imread(str(_LINE), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(_LINE)
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Blurred a little, as the letters are: their edges fall between pixels.
    return cv2.GaussianBlur(image.astype(np.float32) / 255, (3, 3), 0)


__all__ = ["look"]
