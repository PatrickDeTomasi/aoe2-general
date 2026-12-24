"""A snowy map is tinted like grass before the detector sees it; others are left alone."""

from pathlib import Path

import numpy as np
from detection.inference.preprocess import letterbox
from detection.inference.snow import readable, snow_share
from PIL import Image

FIXTURES = Path(__file__).parent / "fixtures"


def _picture(path: Path) -> np.ndarray:
    return letterbox(Image.open(path).convert("RGB"), (736, 1280)).chw


def test_a_snowy_start_is_tinted() -> None:
    chw = _picture(FIXTURES / "snow" / "start.jpg")
    assert snow_share(chw) > 0.5
    tinted = readable(chw)
    assert tinted.shape == chw.shape
    assert tinted.dtype == chw.dtype
    assert tinted[2].mean() < 0.4 * chw[2].mean()


def test_grass_is_left_alone() -> None:
    grass = np.zeros((3, 736, 1280), dtype=np.float32)
    grass[0], grass[1], grass[2] = 0.35, 0.45, 0.15
    assert readable(grass) is grass


def test_an_unexplored_map_is_left_alone() -> None:
    dark = np.zeros((3, 736, 1280), dtype=np.float32)
    assert readable(dark) is dark


def test_the_grey_that_fills_a_square_input_is_no_snow() -> None:
    """Four matches on grass were tinted, and 16 archers in the base went unseen."""
    grass = Image.new("RGB", (1920, 1080), (89, 115, 38))
    chw = letterbox(grass, (1280, 1280)).chw
    assert snow_share(chw) == 0.0
    assert readable(chw) is chw
    snowy = letterbox(Image.open(FIXTURES / "snow" / "start.jpg").convert("RGB"), (1280, 1280))
    assert snow_share(snowy.chw) > 0.5
