"""How large the game draws its HUD, on any screen.

The HUD keeps its shape and grows with the screen: it is as large as fits both the
width and the height of a 16:9 picture. That rule holds on every full-screen size
measured (1366x768, 1920x1080, 3024x1672, 3024x1964). The game also has a UI scale
setting, which no rule can know, so the size is measured too: the resource icons in
the top bar are matched at many sizes, and what they say replaces the rule.

Scales here are relative to 1920x1080, where the icon samples were cut.
"""

from __future__ import annotations

import functools
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np
import structlog
from PIL import Image

if TYPE_CHECKING:
    from numpy.typing import NDArray

log = structlog.stdlib.get_logger()

BASE_WIDTH = 1920
BASE_HEIGHT = 1080

_ICON_DIR = Path(__file__).parent / "resource_ocr_assets" / "templates" / "bar_icons"
# Each icon's left edge at 1920x1080, all with their top edge at 8.
_ICON_LEFT = {"food": 108, "gold": 209, "stone": 309}
_BAR_WIDTH, _BAR_HEIGHT = 420, 60
# The sizes tried, as shares of the rule's: the UI scale setting goes both ways.
_SHARES = np.arange(0.5, 1.56, 0.02)
# In frames of other sizes the icons matched at 0.94-0.96; frames without them at 0.69.
_MIN_MATCH = 0.82
# How far an icon may be from where its size says it is, in 1920x1080 pixels.
_MAX_SHIFT = 6
_RETRY_SECONDS = 5.0

_lock = threading.Lock()
_measured: dict[tuple[int, int], float] = {}
_last_try: dict[tuple[int, int], float] = {}


def rule_scale(width: int, height: int) -> float:
    """The HUD's size by the rule, at the default UI scale setting."""
    return min(width / BASE_WIDTH, height / BASE_HEIGHT)


def scale_for(width: int, height: int) -> float:
    """The HUD's size in a `width` by `height` frame: as measured, or by the rule."""
    return _measured.get((width, height)) or rule_scale(width, height)


def measure(rgb: NDArray[np.uint8], width: int, height: int) -> float | None:
    """The HUD's size read off the resource icons, or None if they aren't there.

    `rgb` is the frame or just its top band; `width` and `height` are the frame's.
    """
    rule = rule_scale(width, height)
    best: tuple[float, float] | None = None
    for share in _SHARES:
        found = _match_at(rgb, rule * float(share))
        if found is not None and (best is None or found[0] > best[0]):
            best = found
    return None if best is None else best[1]


def bar_visible(rgb: NDArray[np.uint8], width: int, height: int) -> bool:
    """Whether the resource icons stand where the HUD's size puts them: the cheapest sign
    that a match is on screen (6 ms). `rgb` may be the frame's top band."""
    return _match_at(rgb, scale_for(width, height)) is not None


def learn(rgb: NDArray[np.uint8], width: int, height: int) -> None:
    """Measure this frame size's HUD once; later calls return at once."""
    size = (width, height)
    with _lock:
        if size in _measured or time.monotonic() - _last_try.get(size, -1e9) < _RETRY_SECONDS:
            return
        _last_try[size] = time.monotonic()
    scale, rule = measure(rgb, width, height), rule_scale(width, height)
    if scale is None:
        log.info("hud_scale_not_measured", width=width, height=height, rule=round(rule, 3))
        return
    # Within the measuring error the rule is the better number.
    _measured[size] = rule if abs(scale / rule - 1) < 0.015 else scale
    log.info(
        "hud_scale_measured",
        width=width,
        height=height,
        measured=round(scale, 3),
        rule=round(rule, 3),
        used=round(_measured[size], 3),
    )


def forget() -> None:
    """Drop every measurement."""
    _measured.clear()
    _last_try.clear()


def _match_at(rgb: NDArray[np.uint8], scale: float) -> tuple[float, float] | None:
    """How well the icons match at one size, and the size their spacing gives."""
    bar = np.ascontiguousarray(rgb[: round(_BAR_HEIGHT * scale), : round(_BAR_WIDTH * scale)])
    scores: list[float] = []
    lefts: list[float] = []
    for name, left in _ICON_LEFT.items():
        icon = _icon(name)
        rows, columns = cast("tuple[int, int]", icon.shape[:2])
        size = (max(round(columns * scale), 1), max(round(rows * scale), 1))
        if size[1] > bar.shape[0] or size[0] > bar.shape[1]:
            return None
        sample = cv2.resize(
            icon, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        )
        _, score, _, spot = cv2.minMaxLoc(cv2.matchTemplate(bar, sample, cv2.TM_CCOEFF_NORMED))
        if score < _MIN_MATCH or abs(spot[0] / scale - left) > _MAX_SHIFT:
            return None
        scores.append(float(score))
        lefts.append(float(spot[0]))
    names = list(_ICON_LEFT.values())
    return min(scores), (lefts[-1] - lefts[0]) / (names[-1] - names[0])


@functools.cache
def _icon(name: str) -> NDArray[np.uint8]:
    return np.asarray(Image.open(_ICON_DIR / f"{name}.png").convert("RGB"), dtype=np.uint8)


__all__ = ["bar_visible", "forget", "learn", "measure", "rule_scale", "scale_for"]
