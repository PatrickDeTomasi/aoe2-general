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


# The fruit trees of the desert maps, called a tree while no villager stands near: 750 food
# beside the Town Center lay untouched (25 December). Their yellow fruit covers 1.7 to 7% of
# the box, and at most 0.3% of any other tree as dark; palms have it too, but are light.
_LEAST_FRUIT, _LEAST_FRUIT_SHARE = 30, 0.01
_LEAST_DARK_LEAVES = 0.1
# They stand on sand: 16 to 61% of the picture around them, and under 8% in a jungle, whose
# palms passed for fruit. The first mill was built at a wood so (25 December).
_LEAST_DESERT = 0.12


def has_fruit(rgb: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """Whether the box in this RGB picture holds dark trees full of yellow fruit."""
    x1, y1, x2, y2 = (max(round(side), 0) for side in box)
    part = rgb[y1:y2, x1:x2]
    if part.size == 0:
        return False
    hue, saturation, value = cv2.split(cv2.cvtColor(np.ascontiguousarray(part), cv2.COLOR_RGB2HSV))
    leaves = (hue >= 25) & (hue <= 60) & (value < 75)
    yellow = ((hue >= 22) & (hue <= 30) & (saturation > 165) & (value > 110)).astype(np.uint8)
    if float(leaves.mean()) < _LEAST_DARK_LEAVES or float(yellow.mean()) < _LEAST_FRUIT_SHARE:
        return False
    side = (y2 - y1) // 4
    around = rgb[max(y1 - side, 0) : y2 + side, max(x1 - side, 0) : x2 + side]
    hue, saturation, value = cv2.split(cv2.cvtColor(np.ascontiguousarray(around), cv2.COLOR_RGB2HSV))
    sand = (hue >= 8) & (hue <= 21) & (value > 70) & (saturation > 80)
    if float(sand.mean()) < _LEAST_DESERT:
        return False
    return cv2.connectedComponents(yellow)[0] - 1 >= _LEAST_FRUIT


# A bush of either kind is at least 15% dark leaves; a wood of palms on the sand, whose
# ground passes for berry red, at most 9%: villagers found "no wood" beside it (25 December).
_LEAST_DARK_BUSH = 0.12


def is_palms(rgb: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """Whether a "berry bush" in this RGB picture is a light wood of palms."""
    x1, y1, x2, y2 = (max(round(side), 0) for side in box)
    part = rgb[y1:y2, x1:x2]
    if part.size == 0:
        return False
    hue, saturation, value = cv2.split(cv2.cvtColor(np.ascontiguousarray(part), cv2.COLOR_RGB2HSV))
    leaves = (hue >= 25) & (hue <= 60) & (value < 75)
    sand = (hue >= 5) & (hue <= 20) & (value > 120) & (saturation > 60)
    return float(leaves.mean()) < _LEAST_DARK_BUSH and float(sand.mean()) >= _LEAST_SAND


_LEAST_SAND = 0.2


__all__ = ["has_berries", "has_fruit", "is_palms"]
