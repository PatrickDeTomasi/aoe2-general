"""Where the game's HUD panels cover the map, so a click there would not reach it."""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import Literal, assert_never

from . import roster
from .hud_scale import BASE_WIDTH, scale_for

# The frame size the panels were measured on: a Mac game at its native resolution.
REFERENCE_WIDTH = 3024
REFERENCE_HEIGHT = 1898

# That frame is a 3024x1964 picture squeezed into 1898 rows, so what was measured on it
# is 3.4% short: its command buttons are 74x71 where the game draws them square.
_SQUEEZE = 1964 / 1898
_SQUEEZED_ASPECT = REFERENCE_WIDTH / REFERENCE_HEIGHT

Horizontal = Literal["left", "right", "full"]
Vertical = Literal["top", "bottom"]


def hud_scale(width: int, height: int) -> tuple[float, float]:
    """The HUD's size in this frame relative to the reference's, across and down."""
    across = scale_for(width, height) * BASE_WIDTH / REFERENCE_WIDTH
    squeezed = abs(width / height - _SQUEEZED_ASPECT) < 0.003
    return across, across if squeezed else across * _SQUEEZE


@dataclass(frozen=True, slots=True)
class Rect:
    """A rectangle in frame pixels, the right and bottom edges excluded."""

    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, point: tuple[float, float]) -> bool:
        x, y = point
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def encloses(self, other: Rect) -> bool:
        return (
            self.x0 <= other.x0
            and other.x1 <= self.x1
            and self.y0 <= other.y0
            and other.y1 <= self.y1
        )

    def intersects(self, other: Rect) -> bool:
        return (
            self.x0 < other.x1 and other.x0 < self.x1 and self.y0 < other.y1 and other.y0 < self.y1
        )


@dataclass(frozen=True, slots=True)
class HudArea:
    """An area measured on a reference frame, and the screen edges it is anchored to.

    The game scales its HUD with the window height and keeps each panel against its
    edges, so an area is scaled by `hud_scale` and placed from the edges it touches.
    """

    horizontal: Horizontal
    vertical: Vertical
    area: Rect  # In reference-frame pixels.

    def on(self, width: int, height: int) -> Rect:
        """This area in a `width` by `height` frame."""
        across, down = hud_scale(width, height)
        match self.horizontal:
            case "full":
                x0, x1 = 0, width
            case "left":
                x0, x1 = round(self.area.x0 * across), round(self.area.x1 * across)
            case "right":
                x0 = width - round((REFERENCE_WIDTH - self.area.x0) * across)
                x1 = width - round((REFERENCE_WIDTH - self.area.x1) * across)
            case _:
                assert_never(self.horizontal)
        match self.vertical:
            case "top":
                y0, y1 = round(self.area.y0 * down), round(self.area.y1 * down)
            case "bottom":
                y0 = height - round((REFERENCE_HEIGHT - self.area.y0) * down)
                y1 = height - round((REFERENCE_HEIGHT - self.area.y1) * down)
            case _:
                assert_never(self.vertical)
        return Rect(x0, y0, x1, y1)


# Measured on 90 frames of game 13 as the pixels that never changed, then widened by
# a few pixels. The top border is only 44 px deep between the resource bar and the
# menu panel: a gold mine just below it was refused 151 times by a flat 160 px margin.
_TOP_BORDER = HudArea("full", "top", Rect(0, 0, REFERENCE_WIDTH, 44))
_FIRST_PORTRAIT = HudArea("left", "bottom", Rect(499, 1673, 505, 1679))
_BOTTOM_BORDER = HudArea("full", "bottom", Rect(0, 1840, REFERENCE_WIDTH, REFERENCE_HEIGHT))
# The screen edges scroll the camera, and detections there are mostly cut off.
_LEFT_EDGE = HudArea("left", "top", Rect(0, 0, 40, REFERENCE_HEIGHT))
_RIGHT_EDGE = HudArea(
    "right", "top", Rect(REFERENCE_WIDTH - 40, 0, REFERENCE_WIDTH, REFERENCE_HEIGHT)
)
_PANELS: tuple[HudArea, ...] = (
    _TOP_BORDER,
    _BOTTOM_BORDER,
    _LEFT_EDGE,
    _RIGHT_EDGE,
    HudArea("left", "top", Rect(0, 0, 1310, 94)),  # Resource bar.
    HudArea("left", "top", Rect(0, 0, 180, 150)),  # Notification buttons.
    HudArea("right", "top", Rect(2440, 0, REFERENCE_WIDTH, 96)),  # Menu buttons.
    HudArea("right", "top", Rect(2970, 0, REFERENCE_WIDTH, 190)),  # Top-right ornament.
    # Command and selection panels.
    HudArea("left", "bottom", Rect(0, 1594, 1440, REFERENCE_HEIGHT)),
    # Minimap.
    HudArea("right", "bottom", Rect(2396, 1608, REFERENCE_WIDTH, REFERENCE_HEIGHT)),
)
# The hint shown while a command waits for its click, such as "Click where you want to
# build the building". No command waits when a villager is sent to gather: a berry patch
# in plain view was refused for lying here (22 December).
_HINT = HudArea("left", "bottom", Rect(1380, 1504, 1960, 1620))
# The scoreboard: its foot, the height of a player's row and its frame. Whether a click
# passes through it is untested.
_SCORES_X, _SCORES_FOOT, _SCORES_ROW, _SCORES_FRAME = 2460, 1608, 38, 30
_MOST_PLAYERS = 8


def _scoreboard(players: int) -> HudArea:
    top = _SCORES_FOOT - _SCORES_FRAME - _SCORES_ROW * players
    return HudArea("right", "bottom", Rect(_SCORES_X, top, REFERENCE_WIDTH, _SCORES_FOOT))


# A spot on the selection panel, where the game draws no placement preview.
_SELECTION_PANEL_SPOT = HudArea("left", "bottom", Rect(756, 1758, 757, 1759))


@dataclass(frozen=True, slots=True)
class HudLayout:
    """The HUD panels of one frame size, and the map they leave uncovered."""

    panels: tuple[Rect, ...]  # Nothing of the map shows under these.
    overlays: tuple[Rect, ...]  # The map shows here, but a click doesn't reach it.
    hint: Rect  # Drawn only while a command waits for its click.
    map_bounds: Rect  # The smallest rectangle holding all the uncovered map.
    selection_panel_point: tuple[int, int]
    first_portrait: tuple[int, int]  # Of several selected units.

    def on_map(self, point: tuple[float, float]) -> bool:
        """Whether a click at `point` reaches the map rather than a panel."""
        return self.map_bounds.contains(point) and not any(
            panel.contains(point) for panel in (*self.panels, *self.overlays)
        )

    def clear_of_panels(self, area: Rect) -> bool:
        """Whether all of `area` is uncovered map, as a building preview needs."""
        return self.map_bounds.encloses(area) and not any(
            panel.intersects(area) for panel in (*self.panels, *self.overlays, self.hint)
        )

    def without_overlays(self) -> HudLayout:
        """Where the map can be seen, though a click may not reach it before the view moves."""
        return replace(self, overlays=())


_covers: tuple[Rect, ...] = ()
_aside = False


def cover(*areas: Rect | None) -> None:
    """Note where other windows, the army window and its map, lie over the game: clicks
    there would not reach it. In frame pixels."""
    global _covers
    _covers = tuple(area for area in areas if area is not None)


def covered() -> bool:
    """Whether another window lies over the game."""
    return bool(_covers)


def ask_aside(wanted: bool) -> None:
    """Ask the army window to leave the game's view for a moment, or let it come back."""
    global _aside
    _aside = wanted


def aside_wanted() -> bool:
    return _aside


def hud_layout_for(width: int, height: int) -> HudLayout:
    """The HUD of a `width` by `height` frame."""
    listed = roster.current()
    # Room for eight players hid the stone of a game with three.
    players = len(listed.players) if listed is not None else 0
    layout = _layout(width, height, scale_for(width, height), players or _MOST_PLAYERS)
    return replace(layout, overlays=(*layout.overlays, *_covers)) if _covers else layout


@functools.cache
def _layout(width: int, height: int, _scale: float, players: int) -> HudLayout:
    """The layout, kept per HUD scale because measuring can change it mid-game."""
    spot = _SELECTION_PANEL_SPOT.on(width, height)
    portrait = _FIRST_PORTRAIT.on(width, height)
    return HudLayout(
        panels=tuple(panel.on(width, height) for panel in _PANELS),
        overlays=(_scoreboard(players).on(width, height),),
        hint=_HINT.on(width, height),
        map_bounds=Rect(
            _LEFT_EDGE.on(width, height).x1,
            _TOP_BORDER.on(width, height).y1,
            _RIGHT_EDGE.on(width, height).x0,
            _BOTTOM_BORDER.on(width, height).y0,
        ),
        selection_panel_point=(int(spot.x0), int(spot.y0)),
        first_portrait=(int(portrait.x0), int(portrait.y0)),
    )
