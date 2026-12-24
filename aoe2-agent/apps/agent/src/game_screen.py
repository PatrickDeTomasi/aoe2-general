"""Whether the game is showing a menu or popup over play.

AoE2 dims everything behind its in-game menus. The resource bar and the bottom
panel are fixed HUD artwork, so their brightness doesn't depend on the map: on the
Mac at 3024x1898 they measured 66 and 150-156 across eight scenes, and 13 and 31
with the Main Menu open. Input sent then lands on the menu instead (the screen's
centre is its Load Game button), and Escape doesn't close it.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np

from .hud_layout import REFERENCE_HEIGHT, HudArea, Rect

Frame: TypeAlias = np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]

# In reference-frame pixels, resized to each frame's HUD.
HUD_BAR = HudArea("left", "top", Rect(0, 0, 1288, 80))
PANEL = HudArea("left", "bottom", Rect(430, REFERENCE_HEIGHT - 258, 1400, REFERENCE_HEIGHT))
# Halfway between dimmed and normal, in mean RGB brightness.
HUD_BAR_LIT = 40.0
PANEL_LIT = 90.0


def hud_brightness(rgb: Frame) -> tuple[float, float]:
    """Mean brightness of the resource bar and of the bottom panel."""
    height, width, _ = rgb.shape
    bar, panel = HUD_BAR.on(width, height), PANEL.on(width, height)
    return _brightness(rgb, bar), _brightness(rgb, panel)


def _brightness(rgb: Frame, area: Rect) -> float:
    return float(np.mean(rgb[int(area.y0) : int(area.y1), int(area.x0) : int(area.x1)]))


def popup_open(rgb: Frame) -> bool:
    """True when the game is dimmed behind a menu or popup."""
    bar, panel = hud_brightness(rgb)
    return bar < HUD_BAR_LIT and panel < PANEL_LIT


__all__ = ["hud_brightness", "popup_open"]
