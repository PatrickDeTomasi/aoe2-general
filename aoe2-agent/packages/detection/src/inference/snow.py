"""Snowy maps, made readable for a model that was trained on grass and sand.

On snow the model missed the sheep, most villagers and at times the Town Center: five
frames of 2026-12-23 gave 25 entities, and 78 with the picture tinted like grass.
"""

from __future__ import annotations

import numpy as np

# The whole picture is multiplied by this. Tinting only the snow gave no gain (26).
_GRASS = (0.55, 0.55, 0.30)
# Share of the explored ground that must be snow. Snowy frames had 0.74 and more, 138
# frames of other maps 0.06 at most.
_SNOWY = 0.3
# The even grey that fills a picture up to the model's shape. It has the colour of snow: on
# 23 December it was 44 % of a square input, and four matches on grass were tinted.
_FILL = 114 / 255
# Every 12th pixel is enough to judge by.
_STEP = 12


def snow_share(chw: np.ndarray) -> float:
    """How much of the explored picture is snow; `chw` is RGB in 0..1, channels first."""
    small = chw[:, ::_STEP, ::_STEP]
    darkest, brightest = small.min(axis=0), small.max(axis=0)
    filled = (np.abs(darkest - _FILL) < 0.002) & (brightest - darkest < 0.002)
    explored = (brightest > 0.16) & ~filled
    snow = explored & (brightest - darkest < 0.27) & (darkest > 0.29) & (small[2] >= small[0])
    return float(snow.sum() / max(int(explored.sum()), 1))


def is_snowy(chw: np.ndarray) -> bool:
    """Whether the map in the picture is a snowy one."""
    return snow_share(chw) >= _SNOWY


def readable(chw: np.ndarray) -> np.ndarray:
    """The picture as the model should see it: tinted like grass when the map is snowy."""
    if not is_snowy(chw):
        return chw
    return chw * np.asarray(_GRASS, dtype=chw.dtype)[:, None, None]


__all__ = ["is_snowy", "readable", "snow_share"]
