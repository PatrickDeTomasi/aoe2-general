"""Our sheep on snow, found by their colours instead of by the model.

The model, trained on grass, saw at most one of the four sheep that stood beside the Town
Center for the first five minutes of a snowy game (22 December), so nobody ate them. To
the eye they are plain: small white bodies with a dark edge and a collar in our colour.
Sheep that aren't ours have no such collar and can't be ordered anyway.
"""

from __future__ import annotations

import cv2
import numpy as np

# All sizes at 1080 pixels of height.
_DIFFERS = 45  # A pixel of an object differs this much from the ground around it.
_AROUND = 44  # The ground is the median over about this many pixels.
_SHRINK = 4
_WIDTHS, _HEIGHTS = (17, 46), (17, 35)
_MIN_PIXELS = 170
# A villager in white and blue is as light, but stands: 1.4 to 1.7 times as high as wide.
_UPRIGHT = 1.38
_COLLAR = (0.15, 0.40)
_BODY = 0.25
_SNOW_GROUND = 185
# The search takes 0.15 s with a game running. After this many pictures without a sheep
# they are eaten, and only every tenth picture is searched.
_GIVE_UP_AFTER, _THEN_EVERY = 120, 10


class SheepOnSnow:
    """Looks for our sheep in each picture of a snowy map, seldom once they are gone."""

    def __init__(self) -> None:
        self._without = 0

    def look(self, rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
        """The boxes of our sheep, or none when this picture is left out."""
        self._without += 1
        if self._without > _GIVE_UP_AFTER and self._without % _THEN_EVERY:
            return []
        found = sheep_boxes(rgb)
        if found:
            self._without = 0
        return found


def sheep_boxes(rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The boxes of our sheep on the snow of an RGB picture, as left, top, right, bottom."""
    height, width = rgb.shape[:2]
    scale = height / 1080
    small = cv2.resize(
        rgb, (max(width // _SHRINK, 1), max(height // _SHRINK, 1)), interpolation=cv2.INTER_AREA
    )
    ground = cv2.medianBlur(small, max(round(_AROUND * scale / _SHRINK), 1) | 1)
    ground = cv2.resize(ground, (width, height), interpolation=cv2.INTER_LINEAR)
    differs = cv2.absdiff(rgb, ground).max(axis=2) > _DIFFERS
    mask = cv2.morphologyEx(differs.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found = []
    for index in range(1, count):
        x, y, w, h, pixels = (int(v) for v in stats[index])
        if (
            not _WIDTHS[0] * scale <= w <= _WIDTHS[1] * scale
            or not _HEIGHTS[0] * scale <= h <= _HEIGHTS[1] * scale
            or h >= _UPRIGHT * w
            or pixels < _MIN_PIXELS * scale * scale
        ):
            continue
        part = np.s_[y : y + h, x : x + w]
        if ground[part].min(axis=2).mean() >= _SNOW_GROUND and _is_sheep(
            rgb[part], labels[part] == index
        ):
            found.append((x, y, x + w, y + h))
    return found


def _is_sheep(rgb: np.ndarray, shape: np.ndarray) -> bool:
    """Whether the object has a white body and a blue collar."""
    # The white inside of the body is like the ground, so the shape is filled first.
    whole = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    red, green, blue = (rgb[..., i].astype(np.int16) for i in range(3))
    collar = (blue > 90) & (blue - red > 60) & (blue - green > 50)
    body = (np.minimum(np.minimum(red, green), blue) > 150) & (blue - red < 45)
    size = int(whole.sum())
    blue_share, white_share = (int((part & whole).sum()) / size for part in (collar, body))
    return _COLLAR[0] <= blue_share <= _COLLAR[1] and white_share >= _BODY


__all__ = ["SheepOnSnow", "sheep_boxes"]
