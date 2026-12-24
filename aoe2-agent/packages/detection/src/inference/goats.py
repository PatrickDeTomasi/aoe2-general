"""Goats told from villagers by where they wear the player's colour.

The model never saw the goats of the desert maps and calls them villagers: four stood beside
the Town Center while five villagers starved (25 December). A goat shows only a thin collar,
high up; a villager's trousers reach below the middle, and a woman's dress is white.
"""

from __future__ import annotations

import numpy as np

_LOWER_FROM = 0.45  # Share of the box's height.
_MOST_BELOW = 0.012
_LEAST_COLLAR, _MOST_COLLAR = 0.002, 0.08
# Women show their blue high up as well, above a grey or white dress; a goat's coat is tan.
_MOST_DRESS = 0.08


def _coloured(rgb: np.ndarray) -> np.ndarray:
    """Pixels of blue, the colour the agent's own player has."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return (b > 70) & (b > r * 1.4) & (b > g * 1.3)


def is_goat(rgb: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """Whether what the model calls a villager here is a goat of the player's."""
    x1, y1, x2, y2 = (max(round(side), 0) for side in box)
    part = rgb[y1:y2, x1:x2]
    if part.shape[0] < 12 or part.shape[1] < 8:
        return False
    coloured = _coloured(part)
    middle = round(part.shape[0] * _LOWER_FROM)
    below, above = float(coloured[middle:].mean()), float(coloured[:middle].mean())
    if below > _MOST_BELOW or not _LEAST_COLLAR <= above <= _MOST_COLLAR:
        return False
    lower = part[part.shape[0] // 2 :].astype(np.int16)
    darkest, brightest = lower.min(axis=2), lower.max(axis=2)
    dress = (darkest > 75) & (brightest - darkest < 0.38 * brightest)
    return float(dress.mean()) <= _MOST_DRESS


__all__ = ["is_goat"]
