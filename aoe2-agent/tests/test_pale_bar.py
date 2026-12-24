"""The pale stone bar of Italians and Britons reads as fast and as well as the dark one.

On 2026-12-23 its numbers went to the slow OCR engine: one reading in 3.5 s, all cores busy.
"""

from pathlib import Path

import numpy as np
import pytest
from gameplay_agent import resource_ocr as ocr
from PIL import Image

PICTURE = Path(__file__).parent / "fixtures" / "pale_bar_1080p.png"


def test_every_number_on_a_pale_bar_is_read_without_the_engine(monkeypatch):
    monkeypatch.setattr(ocr, "_read_field_rapidocr", lambda *_a, **_k: pytest.fail("engine used"))
    rgb = np.asarray(Image.open(PICTURE).convert("RGB"))
    calibration = ocr.calibration_for(1920, 1080)
    assert calibration is not None
    read = ocr.read_resource_bar_pixels(ocr.prepare_hud_pixels(rgb, (1920, 1080)), calibration)
    numbers = {k: read.get(k) for k in ("wood", "food", "gold", "stone", "population")}
    assert numbers == {"wood": 209, "food": 138, "gold": 100, "stone": 200, "population": "11/15"}


@pytest.mark.parametrize(("text", "good"), [("11/15", True), ("1115", False), ("11/13", False), ("/15", False)])
def test_a_population_has_a_slash_and_a_cap_in_fives(text, good):
    assert ocr._plausible(text, needs_slash=True) is good


@pytest.mark.parametrize("picture", ["full_town_yellow", "full_town_plain"])
def test_a_full_town_reads_the_same_on_both_halves_of_its_flash(picture):
    """The plain half read "3/35": room for 32 more, so no house came and nothing trained."""
    rgb = Image.open(PICTURE.parent / f"{picture}.png").convert("L")
    calibration = ocr.calibration_for(1920, 1080)
    assert calibration is not None
    templates = calibration.digit_samples(include_slash=True)
    assert ocr._read_field(np.asarray(rgb), templates) == "35/35"


def test_thin_digits_are_not_lost_or_confused():
    """On 23 December "57" food read "7", "81" wood "83" and "5/10" people "0/30"."""
    gray = np.asarray(Image.open(PICTURE.parent / "pale_bar_early.png").convert("L"))
    calibration = ocr.calibration_for(1920, 1080)
    assert calibration is not None
    true = {"wood": "81", "food": "57", "gold": "50", "stone": "200", "population": "13/15"}
    for name, text in true.items():
        templates = calibration.digit_samples(include_slash=name == "population")
        assert ocr._read_field(calibration.fields[name].crop(gray), templates) == text, name
