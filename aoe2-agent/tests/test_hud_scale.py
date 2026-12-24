"""The HUD is found and read on screens of any size."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
from gameplay_agent import hud_scale, resource_ocr
from gameplay_agent.command_grid import shows
from gameplay_agent.hud_layout import hud_layout_for
from gameplay_agent.minimap import read_minimap
from gameplay_agent.resource_ocr import (
    calibration_for,
    prepare_hud_pixels,
    read_resource_bar_pixels,
)
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Iterator

_FRAME = Path(__file__).parent / "fixtures" / "hud_1080" / "imperial.jpg"
_VISION = Path(__file__).parents[1] / "apps/agent/src/vision_fixtures"
# Not the 1031 gold: a "3" that small, resized from a JPEG, can pass for a "1".
_BAR = {"wood": 5424, "food": 6249, "stone": 2294, "population": "120/120"}


@pytest.fixture(autouse=True)
def _no_measurements() -> Iterator[None]:
    hud_scale.forget()
    yield
    hud_scale.forget()


def _screen(width: int, height: int, ui_scale: float = 1.0) -> np.ndarray:
    """A made-up `width` x `height` screen: the real HUD panels, resized, in its corners."""
    real = np.asarray(Image.open(_FRAME).convert("RGB"))
    scale = hud_scale.rule_scale(width, height) * ui_scale
    screen = np.full((height, width, 3), (90, 110, 50), np.uint8)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    sized = cv2.resize(real, None, fx=scale, fy=scale, interpolation=interpolation)
    top, bottom = round(62 * scale), round(200 * scale)
    left, right = round(832 * scale), round(400 * scale)
    screen[:top, :left] = sized[:top, :left]
    screen[-bottom:, :left] = sized[-bottom:, :left]
    screen[-bottom:, -right:] = sized[-bottom:, -right:]
    return screen


_SIZES = [
    (1600, 900),
    (1920, 1080),
    (1920, 1200),
    (2560, 1440),
    (2560, 1600),
    (3440, 1440),
    (3840, 2160),
]


@pytest.mark.parametrize(("width", "height"), _SIZES)
def test_the_resource_bar_reads_on_any_screen(width: int, height: int) -> None:
    frame = _screen(width, height)
    calibration = calibration_for(width, height)
    assert calibration is not None
    readings = read_resource_bar_pixels(
        prepare_hud_pixels(frame, (width, height)), calibration, backend="template"
    )
    assert {name: readings.get(name) for name in _BAR} == _BAR


@pytest.mark.parametrize(("width", "height"), _SIZES)
def test_the_command_grid_and_minimap_are_found_on_any_screen(width: int, height: int) -> None:
    frame = _screen(width, height)
    assert shows(frame, "patrol")
    assert not shows(frame, "cancel")
    largest = {group.color: group for group in reversed(read_minimap(frame))}
    assert largest["blue"].place == pytest.approx((0.33, 0.12), abs=0.03)
    assert largest["red"].place == pytest.approx((0.65, 0.88), abs=0.05)
    assert not hud_layout_for(width, height).on_map(largest["red"].point)


@pytest.mark.parametrize("ui_scale", [0.85, 1.0, 1.25])
@pytest.mark.parametrize(("width", "height"), [(1920, 1080), (2560, 1440), (3440, 1440)])
def test_the_ui_scale_setting_is_measured(width: int, height: int, ui_scale: float) -> None:
    frame = _screen(width, height, ui_scale)
    hud_scale.learn(frame, width, height)
    expected = hud_scale.rule_scale(width, height) * ui_scale
    assert hud_scale.scale_for(width, height) == pytest.approx(expected, rel=0.02)
    assert shows(frame, "patrol")
    calibration = calibration_for(width, height)
    assert calibration is not None
    readings = read_resource_bar_pixels(
        prepare_hud_pixels(frame, (width, height)), calibration, backend="template"
    )
    assert readings["wood"] == _BAR["wood"]


def test_a_real_frame_of_another_size_follows_the_rule() -> None:
    """A real 3024x1672 game: wider than 16:9, so its height sets the HUD's size."""
    frame = np.asarray(Image.open(_VISION / "real_1672_dark_midgame.jpg").convert("RGB"))
    measured = hud_scale.measure(frame, 3024, 1672)
    assert measured == pytest.approx(hud_scale.rule_scale(3024, 1672), rel=0.01)


def test_a_small_screen_has_no_digit_samples_and_is_read_by_ocr() -> None:
    calibration = calibration_for(1280, 720)
    assert calibration is not None
    assert not calibration.template_dir.exists()


def test_a_real_frame_reads_from_another_sizes_calibration(monkeypatch) -> None:
    """The real 3024x1672 bar, read with nothing but what 1920x1080 taught."""
    monkeypatch.setattr(resource_ocr, "_BASE_SIZES", ((1920, 1080),))
    frame = np.asarray(Image.open(_VISION / "real_1672_dark_sep27_hud.png").convert("RGB"))
    calibration = resource_ocr._derived_calibration(3024, 1672, hud_scale.scale_for(3024, 1672))
    readings = read_resource_bar_pixels(
        prepare_hud_pixels(frame, (3024, 1672)), calibration, backend="template"
    )
    # Its wood is left unread there, never read wrong; the OCR engine then reads it.
    assert "wood" not in readings
    expected = {"food": 150, "gold": 100, "stone": 200, "population": "5/10", "villagers": 4}
    assert {name: readings.get(name) for name in expected} == expected


def test_a_screen_without_the_bar_keeps_the_rule() -> None:
    noise = np.random.default_rng(0).integers(0, 255, (1440, 2560, 3), np.uint8)
    hud_scale.learn(noise, 2560, 1440)
    assert hud_scale.scale_for(2560, 1440) == hud_scale.rule_scale(2560, 1440)
