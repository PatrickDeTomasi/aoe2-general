"""Read the minimap: where each player's colour shows on it.

The minimap is a diamond in the frame's bottom-right corner. The game draws every
unit and building on it as a small square in its player's colour, so a base or an
army shows as a group of squares. Each group found here is a place an attack-move
can be sent to: a click on the minimap while attack-move waits for its target
orders it there without moving the camera (army probe, 2026-12-17).

The geometry and colours were measured on 3024x1898 Mac frames of one game: five
players on Highland, in the Imperial Age. Like the rest of the HUD (`hud_layout`),
the diamond keeps to the right and bottom edges and scales with the frame (`hud_scale`).
Purple, gray and orange were not in that game; their colours are the ones the Windows
game lists (`widgetui/UIColors.json`). Terrain and mines come close to gray and orange,
so those are read only when the score panel lists such a player (`roster`).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

import cv2
import numpy as np

from . import roster
from .hud_layout import Rect, hud_scale
from .players import OWN_COLOR, PlayerGroup

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from .game_profile import PlayerColor

# The diamond's centre as distances from the frame's right and bottom edges, and its
# half width and half height, at the reference height.
_CENTRE_FROM_RIGHT = 300.5
_CENTRE_FROM_BOTTOM = 145.0
_HALF_WIDTH = 273.5
_HALF_HEIGHT = 141.5

# The colour of each player's squares: the own colour and every enemy colour.
_PALETTE: Mapping[PlayerColor, tuple[int, int, int]] = MappingProxyType(
    {
        "blue": (0, 0, 245),
        "red": (232, 51, 35),
        "green": (116, 248, 75),
        "yellow": (253, 253, 84),
        "cyan": (117, 251, 226),
    }
)
# The same colours on Windows. The Mac's captures carry its display's profile, which
# turns pure red (255, 0, 0) into about (234, 51, 35); Windows captures show them pure.
_PURE_PALETTE: Mapping[PlayerColor, tuple[int, int, int]] = MappingProxyType(
    {
        "blue": (0, 0, 255),
        "red": (255, 0, 0),
        "green": (0, 255, 0),
        "yellow": (255, 255, 0),
        "cyan": (0, 255, 240),
        "purple": (255, 0, 255),
        "gray": (67, 67, 67),
        "orange": (255, 130, 1),
    }
)
# Gold mines show as (255, 200, 0) there, the river as (49, 86, 192).
_PURE_TOLERANCE = 45
_OWN_TOLERANCE: Mapping[PlayerColor, int] = MappingProxyType({"gray": 6, "orange": 28})
# How far each channel of a pixel may be from a player's colour. Gold mines show as
# (245, 201, 68), 52 from yellow in green alone; the river as (48, 80, 176), 48 or
# more from blue in every channel.
_CHANNEL_TOLERANCE = 28
# Squares this close belong to one group, at the reference height.
_GROUP_GAP = 12
# A group covers at least this many pixels at the reference height: a lone square
# or two is a scout or a stray sheep, not a place worth an attack.
_MIN_GROUP_AREA = 20


def read_minimap(frame: NDArray[np.uint8]) -> tuple[PlayerGroup, ...]:
    """Every player's groups on an RGB frame's minimap, largest first."""
    height, width = cast("tuple[int, int]", frame.shape[:2])
    diamond = _diamond(width, height)
    left, top, right, bottom = diamond.box
    region = np.ascontiguousarray(frame[top:bottom, left:right])
    groups = [
        group
        for color in (roster.relationships() or _PALETTE)
        for group in _groups(color, _colored(region, color) & diamond.inside, diamond)
    ]
    return tuple(sorted(groups, key=lambda group: group.area, reverse=True))


# The white frame around what the screen shows, at 1920x1080 and the game's normal zoom.
# At another zoom it has another size and is not found: then the view isn't moved.
_VIEW_SIZE = (53, 34)
_VIEW_WHITE = 110
# The share of its sides, where they lie on the minimap, that must be white. Units'
# squares and the marks of an attack cover some of it. Its lines fall between pixels, so
# some show gray: these values find it on 95 of 96 frames of 22 December.
_VIEW_SHARE = 0.8


def view_rect(frame: NDArray[np.uint8]) -> Rect | None:
    """The frame on the minimap around what the screen shows, or None if it isn't found."""
    height, width = cast("tuple[int, int]", frame.shape[:2])
    diamond = _diamond(width, height)
    left, top, right, bottom = diamond.box
    scale = hud_scale(width, height)[0] / hud_scale(1920, 1080)[0]
    across, down = (round(side * scale) for side in _VIEW_SIZE)
    region = frame[top:bottom, left:right]
    inside = cv2.erode(diamond.inside.astype(np.uint8), np.ones((3, 3), np.uint8))
    white = ((region.min(axis=2) >= _VIEW_WHITE) & (inside > 0)).astype(np.float32)
    # The view may reach past the edge of the map, where its frame isn't drawn.
    pad = ((down // 2, down // 2), (across // 2, across // 2))
    sides = np.zeros((down, across), np.float32)
    sides[[0, -1], :] = sides[:, [0, -1]] = 1
    seen = cv2.matchTemplate(np.pad(white, pad), sides, cv2.TM_CCORR)
    possible = cv2.matchTemplate(np.pad(inside.astype(np.float32), pad), sides, cv2.TM_CCORR)
    share = np.where(possible >= sides.sum() / 3, seen / np.maximum(possible, 1), 0)
    y, x = np.unravel_index(int(share.argmax()), share.shape)
    if share[y, x] < _VIEW_SHARE:
        return None
    x0, y0 = left + int(x) - across // 2, top + int(y) - down // 2
    return Rect(x0, y0, x0 + across, y0 + down)


def view_centre_after(
    frame: NDArray[np.uint8], move: tuple[float, float]
) -> tuple[int, int] | None:
    """The minimap point to click so that the view moves by `move` frame pixels.

    None when the view isn't found on the minimap, or would leave the map.
    """
    view = view_rect(frame)
    if view is None:
        return None
    height, width = cast("tuple[int, int]", frame.shape[:2])
    x = (view.x0 + view.x1) / 2 + move[0] * (view.x1 - view.x0) / width
    y = (view.y0 + view.y1) / 2 + move[1] * (view.y1 - view.y0) / height
    diamond = _diamond(width, height)
    left, top, right, bottom = diamond.box
    point = (round(x), round(y))
    if not (left <= point[0] < right and top <= point[1] < bottom):
        return None
    return point if diamond.inside[point[1] - top, point[0] - left] else None


@dataclass(frozen=True, slots=True)
class ResourcePlace:
    """A mine or a piece of forest on the minimap."""

    point: tuple[int, int]  # In frame pixels: a click there centres the view on it.
    place: tuple[float, float]  # On the map, as `PlayerGroup.place`.


# Gold is drawn in this colour until it is mined out, on Windows and in a Mac's captures.
_GOLD = ((255, 201, 0), (245, 201, 68))
# Its edges blend with the ground; a yellow player is 54 away in green.
_GOLD_TOLERANCE = 40
# A mine covers at least this many pixels at 1080p. A villager on it hides some.
_MIN_GOLD_AREA = 8
# Ground under trees, also after they are felled: the view there must show a tree.
_FOREST = (21, 118, 21)
# The denser trees among them, up to half of a forest: "no wood near the base" with four
# forests around it, and nine villagers idle (25 December).
_DENSE_FOREST = (0, 114, 0)
_FOREST_TOLERANCE = 6
# The forest is cut into pieces of this size, at 1080p; this share must be forest.
_FOREST_PIECE = (10, 6)
_FOREST_SHARE = 0.6


def resource_places(
    frame: NDArray[np.uint8], kind: Literal["gold", "wood"]
) -> tuple[ResourcePlace, ...]:
    """Where the minimap of an RGB frame shows `kind`, in no order."""
    height, width = cast("tuple[int, int]", frame.shape[:2])
    diamond = _diamond(width, height)
    left, top, right, bottom = diamond.box
    region = np.ascontiguousarray(frame[top:bottom, left:right])
    scale = hud_scale(width, height)[0] / hud_scale(1920, 1080)[0]
    if kind == "gold":
        mask = _near(region, _GOLD[0], _GOLD_TOLERANCE) | _near(region, _GOLD[1], _GOLD_TOLERANCE)
        spots = _blobs(mask & diamond.inside, _MIN_GOLD_AREA * scale * scale)
    else:
        spots = _pieces(_forest(region) & diamond.inside, scale)
    return tuple(
        ResourcePlace((round(left + x), round(top + y)), diamond.place(left + x, top + y))
        for x, y in spots
    )


# Stone is gray, as a blend of water and sand is too: it is taken only away from water and in
# patches, never a lone pixel. Measured on a desert map of 24 December: (150, 146, 137).
_STONE_AREA = 6
_WATER_AREA = 8  # Less is a blue unit's edge blended with sand.


def terrain(
    frame: NDArray[np.uint8], places: NDArray[np.floating]
) -> dict[str, NDArray[np.bool_]]:
    """What the minimap shows at each of `places` (n by 2, as `PlayerGroup.place`): for
    "explored", "tree", "gold_mine", "stone_mine" and "water", which of them show it.

    Coarse: a pixel is about a tile. Water is what the agent can't build on.
    """
    height, width = cast("tuple[int, int]", frame.shape[:2])
    diamond = _diamond(width, height)
    left, top, right, bottom = diamond.box
    region = np.ascontiguousarray(frame[top:bottom, left:right])
    inside = cv2.erode(diamond.inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    scale = hud_scale(width, height)[0] / hud_scale(1920, 1080)[0]
    red, green, blue = (region[:, :, c].astype(np.int16) for c in range(3))
    water = (
        (blue > 140) & (blue - red > 70) & (red > 25) & (red < 100)
        & (green > 60) & (green < 135)
    )
    gray = (
        (np.abs(red - green) < 22) & (np.abs(green - blue) < 25)
        & (green > 112) & (green < 190) & (blue > 115)
    )
    near_water = cv2.dilate(water.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # Narrower than for a place to click: desert sand, (232, 160, 80), was within 40 of gold.
    gold = (red >= 236) & (green >= 168) & (green <= 232) & (blue <= 62)
    masks = {
        "explored": (red + green + blue) >= 60,
        "tree": _forest(region),
        "gold_mine": gold,
        "stone_mine": _patches(gray & inside & ~near_water, _STONE_AREA * scale * scale),
        "water": _patches(water & inside, _WATER_AREA * scale * scale),
    }
    across = places[:, 0] - places[:, 1]
    down = places[:, 0] + places[:, 1] - 1
    columns = np.rint(diamond.centre[0] + across * diamond.half_size[0]).astype(np.int64) - left
    rows = np.rint(diamond.centre[1] + down * diamond.half_size[1]).astype(np.int64) - top
    on = (rows >= 0) & (rows < region.shape[0]) & (columns >= 0) & (columns < region.shape[1])
    on[on] = inside[rows[on], columns[on]]
    found: dict[str, NDArray[np.bool_]] = {}
    for name, mask in masks.items():
        shown = np.zeros(len(places), bool)
        shown[on] = mask[rows[on], columns[on]]
        found[name] = shown
    return found


def _patches(mask: NDArray[np.bool_], least: float) -> NDArray[np.bool_]:
    """The connected patches of at least `least` pixels."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    large = stats[:, cv2.CC_STAT_AREA] >= least
    large[0] = False  # The background.
    return large[np.asarray(labels)]


# One to four units standing together, in pixels at 1080p.
_DOT_AREA = (4, 40)
# Pixels around the view's frame at 1080p that its lines may hide.
_VIEW_LINE = 3
# How far from the view's middle a sheep is fetched, in map widths: it walks slowly.
_SHEEP_REACH = 0.25


def far_dots(frame: NDArray[np.uint8]) -> tuple[ResourcePlace, ...]:
    """The own units out of view but near it, the nearest first.

    None where the view isn't found on the minimap. The groups of `read_minimap` leave a
    lone unit out.
    """
    view = view_rect(frame)
    if view is None:
        return ()
    height, width = cast("tuple[int, int]", frame.shape[:2])
    diamond = _diamond(width, height)
    left, top, right, bottom = diamond.box
    scale = hud_scale(width, height)[0] / hud_scale(1920, 1080)[0]
    region = np.ascontiguousarray(frame[top:bottom, left:right])
    least, most = (area * scale * scale for area in _DOT_AREA)
    line = _VIEW_LINE * scale
    middle = diamond.place((view.x0 + view.x1) / 2, (view.y0 + view.y1) / 2)
    found: list[tuple[float, ResourcePlace]] = []
    for x, y in _blobs(_colored(region, OWN_COLOR) & diamond.inside, least, most):
        x, y = left + x, top + y
        place = diamond.place(x, y)
        away = float(np.hypot(place[0] - middle[0], place[1] - middle[1]))
        in_view = view.x0 - line <= x <= view.x1 + line and view.y0 - line <= y <= view.y1 + line
        if not in_view and away <= _SHEEP_REACH:
            found.append((away, ResourcePlace((round(x), round(y)), place)))
    return tuple(spot for _, spot in sorted(found, key=lambda pair: pair[0]))


def place_of(frame: NDArray[np.uint8], point: tuple[int, int]) -> tuple[float, float]:
    """Where a minimap point lies on the map, as `PlayerGroup.place`."""
    height, width = cast("tuple[int, int]", frame.shape[:2])
    return _diamond(width, height).place(*point)


# How far from the base the army waits, in map widths: first in front of the buildings,
# then nearer or farther when a forest or water is there.
_ARMY_DISTANCES = (0.12, 0.15, 0.18, 0.21, 0.10)
# Minimap pixels around the place that must be open ground.
_ARMY_ROOM = 5


def army_ground(
    frame: NDArray[np.uint8], home: tuple[float, float], enemy: tuple[float, float]
) -> tuple[int, int] | None:
    """The minimap point of open ground on the way from the base to the enemy, or None.

    Both are places on the map (`PlayerGroup.place`). Beside the Town Center the soldiers
    stood in the way of farms, and an attack reached the villagers before them.
    """
    height, width = cast("tuple[int, int]", frame.shape[:2])
    diamond = _diamond(width, height)
    way = (enemy[0] - home[0], enemy[1] - home[1])
    far = float(np.hypot(*way))
    room = max(round(_ARMY_ROOM * hud_scale(width, height)[0] / hud_scale(1920, 1080)[0]), 2)
    for distance in _ARMY_DISTANCES:
        if distance >= far / 2:
            continue  # Nearer to the enemy than to us.
        share = distance / far
        x, y = diamond.point_at(home[0] + way[0] * share, home[1] + way[1] * share)
        column, row = round(x), round(y)
        around = frame[max(row - room, 0) : row + room + 1, max(column - room, 0) : column + room + 1]
        if around.size and _is_open(np.ascontiguousarray(around)):
            return column, row
    return None


def _is_open(ground: NDArray[np.uint8]) -> bool:
    """Whether soldiers can stand there: explored, no forest, no water, no player."""
    red, green, blue = (ground[:, :, channel].astype(np.int16) for channel in range(3))
    dark = (red + green + blue) < 60
    water = (blue > green) & (blue > 110)
    blocked = dark | water | _forest(ground)
    for color in _PALETTE:
        blocked |= _colored(ground, color)
    return float(blocked.mean()) < 0.1


def _blobs(
    mask: NDArray[np.bool_], least: float, most: float = float("inf")
) -> list[tuple[float, float]]:
    """The middle of each connected patch of `least` to `most` pixels."""
    count, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [
        (float(centres[label][0]), float(centres[label][1]))
        for label in range(1, count)
        if least <= stats[label][cv2.CC_STAT_AREA] <= most
    ]


def _forest(region: NDArray[np.uint8]) -> NDArray[np.bool_]:
    return _near(region, _FOREST, _FOREST_TOLERANCE) | _near(
        region, _DENSE_FOREST, _FOREST_TOLERANCE
    )


def _pieces(mask: NDArray[np.bool_], scale: float) -> list[tuple[float, float]]:
    """The middle of each piece of the minimap that is mostly covered by `mask`."""
    across, down = (max(round(side * scale), 2) for side in _FOREST_PIECE)
    rows, columns = mask.shape[0] // down, mask.shape[1] // across
    blocks = mask[: rows * down, : columns * across].reshape(rows, down, columns, across)
    found = np.argwhere(blocks.mean(axis=(1, 3)) >= _FOREST_SHARE)
    return [((column + 0.5) * across, (row + 0.5) * down) for row, column in found.tolist()]


def _colored(region: NDArray[np.uint8], color: PlayerColor) -> NDArray[np.bool_]:
    """Which pixels show a player's colour, as Windows or as a Mac captures it."""
    pure = _near(region, _PURE_PALETTE[color], _OWN_TOLERANCE.get(color, _PURE_TOLERANCE))
    return pure | _near(region, _PALETTE[color]) if color in _PALETTE else pure


@dataclass(frozen=True, slots=True)
class _Diamond:
    """The minimap on one frame size."""

    box: tuple[int, int, int, int]  # left, top, right, bottom in frame pixels
    inside: NDArray[np.bool_]  # which pixels of the box lie in the diamond
    centre: tuple[float, float]
    half_size: tuple[float, float]  # half width, half height
    group_gap: int
    min_group_area: int

    def place(self, x: float, y: float) -> tuple[float, float]:
        """Where a frame point lies on the map, along its edges from the top corner."""
        across = (x - self.centre[0]) / self.half_size[0]
        down = (y - self.centre[1]) / self.half_size[1]
        return ((1 + across + down) / 2, (1 - across + down) / 2)

    def point_at(self, along: float, beside: float) -> tuple[float, float]:
        """The frame point of a place on the map; the inverse of `place`."""
        return (
            self.centre[0] + (along - beside) * self.half_size[0],
            self.centre[1] + (along + beside - 1) * self.half_size[1],
        )


def _diamond(width: int, height: int) -> _Diamond:
    return _diamond_at(width, height, *hud_scale(width, height))


@functools.cache
def _diamond_at(width: int, height: int, scale: float, down: float) -> _Diamond:
    centre_x = width - _CENTRE_FROM_RIGHT * scale
    centre_y = height - _CENTRE_FROM_BOTTOM * down
    half_width, half_height = _HALF_WIDTH * scale, _HALF_HEIGHT * down
    left, top = max(int(centre_x - half_width), 0), max(int(centre_y - half_height), 0)
    right = min(int(centre_x + half_width) + 1, width)
    bottom = min(int(centre_y + half_height) + 1, height)
    rows = np.arange(top, bottom, dtype=np.float64).reshape(-1, 1)
    columns = np.arange(left, right, dtype=np.float64).reshape(1, -1)
    inside = np.abs(columns - centre_x) / half_width + np.abs(rows - centre_y) / half_height <= 1
    inside.setflags(write=False)
    return _Diamond(
        (left, top, right, bottom),
        inside,
        (centre_x, centre_y),
        (half_width, half_height),
        max(round(_GROUP_GAP * scale), 2),
        max(round(_MIN_GROUP_AREA * scale * scale), 1),
    )


def _near(
    region: NDArray[np.uint8], rgb: tuple[int, int, int], tolerance: int = _CHANNEL_TOLERANCE
) -> NDArray[np.bool_]:
    """Which pixels of an RGB region are within the tolerance of one colour."""
    low = np.array([max(value - tolerance, 0) for value in rgb], dtype=np.uint8)
    high = np.array([min(value + tolerance, 255) for value in rgb], dtype=np.uint8)
    return cv2.inRange(region, low, high).astype(bool)


def _groups(color: PlayerColor, mask: NDArray[np.bool_], diamond: _Diamond) -> list[PlayerGroup]:
    """The groups of one colour's pixels: pixels within the gap of each other join."""
    if not mask.any():
        return []
    gap = diamond.group_gap
    count, labels = cv2.connectedComponents(
        cv2.dilate(mask.astype(np.uint8), np.ones((gap, gap), np.uint8))
    )
    rows, columns = np.nonzero(mask)
    owners = np.asarray(labels, dtype=np.intp)[rows, columns]
    areas = _label_totals(owners, count)
    column_sums = _label_totals(owners, count, columns)
    row_sums = _label_totals(owners, count, rows)
    left, top = diamond.box[:2]
    return [
        _group(
            color,
            left + column_sums[label] / area,
            top + row_sums[label] / area,
            round(area),
            diamond,
        )
        # Label 0, the background, holds none of the mask's pixels: its area is 0.
        for label, area in enumerate(areas)
        if area >= diamond.min_group_area
    ]


def _label_totals(
    owners: NDArray[np.intp], count: int, weights: NDArray[np.intp] | None = None
) -> list[float]:
    """For each label, how many pixels carry it, or the sum of their `weights`."""
    totals = np.bincount(owners, weights=weights, minlength=count)
    return cast("list[float]", totals.tolist())  # numpy's stubs type tolist() as Any


def _group(color: PlayerColor, x: float, y: float, area: int, diamond: _Diamond) -> PlayerGroup:
    """A group centred on the frame point (x, y)."""
    return PlayerGroup(color, (round(x), round(y)), area, diamond.place(x, y))
