"""Cows told from boars by their light coat.

The model calls the reddish cows beside the Town Center "boar", which the agent leaves alone:
all villagers stood idle for the first minute and a half of a match (24 December). A boar is
nearly black: at least 89% of the middle of its box is dark, and at most 36% of a cow's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

BOAR_LIKE = frozenset({"boar", "rhinoceros"})
_DARK = 80
_MOST_DARK_OF_A_COW = 0.6


def is_cow(rgb: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """Whether the animal in this box of an RGB picture is too light for a boar."""
    x1, y1, x2, y2 = (round(side) for side in box)
    across, down = (x2 - x1) // 4, (y2 - y1) // 4
    middle = rgb[y1 + down : y2 - down, x1 + across : x2 - across]
    if middle.size == 0:
        return False
    return float((middle.max(axis=2) < _DARK).mean()) < _MOST_DARK_OF_A_COW


__all__ = ["BOAR_LIKE", "is_cow"]
