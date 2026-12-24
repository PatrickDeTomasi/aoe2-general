"""Berry bushes told from trees by their red berries.

The model often takes the dark bushes for trees, or is only 10 to 30% sure of them. A lumber
camp was built beside the berries so, 17 villagers carried their wood across the whole base
for a match, and the mill came three minutes late (23 December). In every picture looked at,
a bush shows at least three tiny specks of berry red, also in pictures shrunk to 65%, and a
tree at most two: autumn leaves are
orange, and the red of soldiers and flags comes in larger pieces.
"""

from __future__ import annotations

import cv2
import numpy as np

_LEAST_SPECKS = 3
_LARGEST_SPECK = 16  # Pixels, at 1080 pixels of height.
_RED_HUE, _HUES = 5, 180
_LEAST_SATURATION, _LEAST_VALUE = 115, 50


def has_berries(rgb: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """Whether the box in this RGB picture holds the specks of berries."""
    x1, y1, x2, y2 = (round(side) for side in box)
    part = rgb[y1:y2, x1:x2]
    if part.size == 0:
        return False
    hue, saturation, value = cv2.split(cv2.cvtColor(np.ascontiguousarray(part), cv2.COLOR_RGB2HSV))
    red = (hue <= _RED_HUE) | (hue >= _HUES - _RED_HUE - 1)
    specks = (red & (saturation > _LEAST_SATURATION) & (value > _LEAST_VALUE)).astype(np.uint8)
    count, _labels, stats, _centers = cv2.connectedComponentsWithStats(specks)
    if count - 1 < _LEAST_SPECKS:
        return False
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    return largest <= _LARGEST_SPECK * max((rgb.shape[0] / 1080) ** 2, 1.0)


__all__ = ["has_berries"]
