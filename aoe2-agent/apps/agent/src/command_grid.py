"""Which command buttons the grid shows: the evidence an army order needs.

With soldiers selected the grid shows Patrol in its Q cell; while attack-move waits
for its target, only a cancel X, in the B cell; once the selection has an order, a
Stop button in the G cell (army probe, 2026-12-17). Each icon is found by matching it
against a sample cut from a 3024x1898 Mac frame, scaled with the frame like
the rest of the HUD.
"""

from __future__ import annotations

import functools
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

import cv2
import numpy as np
from PIL import Image

from .help_panel import button_point
from .hud_layout import hud_scale

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

CommandIcon = Literal["patrol", "stop", "cancel"]

_ICON_DIR = Path(__file__).parent / "resource_ocr_assets" / "templates" / "command_icons"
# The hotkey of the grid cell each icon shows in.
_CELL_KEY: Mapping[CommandIcon, str] = MappingProxyType({"patrol": "q", "stop": "g", "cancel": "b"})
# How far from the cell's centre the icon is looked for, at the reference height.
_SEARCH_REACH = 40
# Lowest match that counts as the icon. Over 37 probe frames each icon matched at
# 1.00 where it showed and at 0.41 or less where it didn't.
_MATCH_THRESHOLD = 0.8


def icon_point(icon: CommandIcon, frame_width: int, frame_height: int) -> tuple[int, int] | None:
    """The centre of the grid cell `icon` shows in, where a click presses it."""
    return button_point(_CELL_KEY[icon], frame_width, frame_height)


def icon_box(icon: CommandIcon, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    """The part of the frame `shows` looks at."""
    centre = icon_point(icon, frame_width, frame_height)
    if centre is None:
        return (0, 0, frame_width, frame_height)
    reach = round(_SEARCH_REACH * hud_scale(frame_width, frame_height)[0])
    x, y = centre
    return (x - reach, y - reach, x + reach, y + reach)


def shows(frame: NDArray[np.uint8], icon: CommandIcon) -> bool:
    """Whether the command grid in an RGB frame shows `icon` in its cell."""
    height, width = cast("tuple[int, int]", frame.shape[:2])
    centre = icon_point(icon, width, height)
    if centre is None:
        return False
    scale, _down = hud_scale(width, height)
    reach = round(_SEARCH_REACH * scale)
    x, y = centre
    window = np.ascontiguousarray(
        frame[max(y - reach, 0) : min(y + reach, height), max(x - reach, 0) : min(x + reach, width)]
    )
    template = _template(icon, scale)
    window_height, window_width = cast("tuple[int, int]", window.shape[:2])
    template_height, template_width = cast("tuple[int, int]", template.shape[:2])
    if window_height < template_height or window_width < template_width:
        return False
    scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, best_score, _, _ = cv2.minMaxLoc(scores)
    return best_score >= _MATCH_THRESHOLD


@functools.cache
def _template(icon: CommandIcon, scale: float) -> NDArray[np.uint8]:
    """The icon's sample, at this scale of the reference frame."""
    sample = np.asarray(Image.open(_ICON_DIR / f"{icon}.png").convert("RGB"), dtype=np.uint8)
    if scale == 1:
        return sample
    height, width = cast("tuple[int, int]", sample.shape[:2])
    size = (round(width * scale), round(height * scale))
    return np.asarray(cv2.resize(sample, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)
