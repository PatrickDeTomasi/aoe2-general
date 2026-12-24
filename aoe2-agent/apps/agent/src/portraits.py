"""How many units are selected, counted from their pictures in the panel at the bottom."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

# Of a 1080 pixel high frame; the panel grows with the height.
_PITCH = 35 / 1080
_HALF = 13 / 1080
_IN_A_ROW = 16
# A picture was dark over half its area or more, the bare parchment nowhere (24 December).
_DARK = 70
_DARK_SHARE = 0.25


def portraits_shown(frame: np.ndarray, first: tuple[int, int]) -> int:
    """The pictures in the first row of the panel, whose first one is centred on `first`.

    Beyond a full row it says 16. One unit alone has another panel, without this row.
    """
    height = frame.shape[0]
    half, (x, y) = max(int(_HALF * height), 2), first
    for shown in range(_IN_A_ROW):
        middle = int(x + shown * _PITCH * height)
        spot = frame[y - half : y + half, middle - half : middle + half]
        if spot.size == 0 or float((spot.mean(axis=2) < _DARK).mean()) < _DARK_SHARE:
            return shown
    return _IN_A_ROW


def portrait_at(first: tuple[int, int], index: int, height: int) -> tuple[int, int]:
    """The middle of the picture `index` places after the first."""
    return int(first[0] + index * _PITCH * height), first[1]


__all__ = ["portrait_at", "portraits_shown"]
