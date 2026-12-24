"""Cows that the model takes for boars are told by their light coat."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from detection.inference.cows import is_cow
from PIL import Image

_ANIMALS = sorted((Path(__file__).parent / "fixtures" / "animals").glob("*.png"))


@pytest.mark.parametrize("path", _ANIMALS, ids=lambda p: p.stem)
def test_real_animals(path):
    rgb = np.asarray(Image.open(path).convert("RGB"))
    height, width = rgb.shape[:2]
    assert is_cow(rgb, (0.0, 0.0, float(width), float(height))) is path.stem.startswith("cow")


def test_there_are_pictures_of_both():
    assert {p.stem.split("_")[0] for p in _ANIMALS} == {"boar", "cow"}


def test_an_empty_box_holds_none():
    assert not is_cow(np.zeros((50, 50, 3), dtype=np.uint8), (5.0, 5.0, 5.0, 5.0))
