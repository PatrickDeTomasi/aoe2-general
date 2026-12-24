"""Berry bushes that the model takes for trees are told by their berries."""

from __future__ import annotations

import numpy as np
import pytest
from detection.inference.berries import has_berries

_BOX = (20.0, 20.0, 120.0, 120.0)
_LEAVES, _BERRY, _AUTUMN = (40, 60, 35), (170, 15, 20), (190, 90, 30)


def _picture(spots, size, color):
    rgb = np.full((1080, 1920, 3), _LEAVES, dtype=np.uint8)
    for i in range(spots):
        y, x = 30 + 12 * (i // 6), 30 + 12 * (i % 6)
        rgb[y : y + size, x : x + size] = color
    return rgb


@pytest.mark.parametrize(
    ("spots", "size", "color", "bush"),
    [
        (12, 2, _BERRY, True),
        (0, 0, _BERRY, False),
        (12, 2, _AUTUMN, False),
        (2, 2, _BERRY, False),
        (8, 7, _BERRY, False),  # Red soldiers in front of a tree.
    ],
)
def test_only_small_red_specks_are_berries(spots, size, color, bush):
    assert has_berries(_picture(spots, size, color), _BOX) is bush


def test_an_empty_box_holds_none():
    assert not has_berries(_picture(12, 2, _BERRY), (5.0, 5.0, 5.0, 5.0))
