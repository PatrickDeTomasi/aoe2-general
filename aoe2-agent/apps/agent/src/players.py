"""The players on the map as the minimap shows them: each one's colour, and the
groups its units and buildings stand in.

`roster` says which colours are teammates and which are enemies. Until it is known,
every colour but the player's own is an enemy. Pure data, so the policy can reason
about players without loading the minimap reader.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, get_args

from . import roster

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .game_profile import PlayerColor

OWN_COLOR: Final[PlayerColor] = "blue"
EnemyColor = Literal["red", "green", "yellow", "cyan", "purple", "gray", "orange"]
ENEMY_COLORS: Final[tuple[EnemyColor, ...]] = get_args(EnemyColor)
# An enemy showing no more than this share of its most counts as beaten.
_BEATEN_SHARE = 0.1
# Map widths from the middle of the own base within which enemies are attacking it.
_AT_BASE = 0.2


@dataclass(frozen=True, slots=True)
class PlayerGroup:
    """Squares of one player's colour that lie together on the minimap."""

    color: PlayerColor
    # The group's centre, in frame pixels: where a minimap click sends units.
    point: tuple[int, int]
    # How many minimap pixels the group covers.
    area: int
    # The centre on the map itself, along its two edges, each 0 to 1: the minimap
    # is the square map turned by 45 degrees.
    place: tuple[float, float]

    @property
    def is_enemy(self) -> bool:
        return roster.is_target(self.color)

    def distance_to(self, other: PlayerGroup) -> float:
        """How far apart two groups are on the map, in map widths."""
        return math.dist(self.place, other.place)


@dataclass(frozen=True, slots=True)
class MinimapReading:
    """Every player's groups on the minimap of one frame, and when it was taken."""

    groups: tuple[PlayerGroup, ...]
    captured_at: float


@dataclass(frozen=True, slots=True)
class EnemySighting:
    """One enemy as the minimap shows it now, against the most of it ever shown."""

    color: EnemyColor
    # Minimap pixels of its colour now, and the most of them one reading showed.
    area: int
    peak_area: int
    # Map widths from the own base to its largest group; None while it shows nothing.
    distance: float | None

    @property
    def share_left(self) -> float:
        """How much of the most it ever showed still shows, from 0 to 1."""
        return min(self.area / self.peak_area, 1.0) if self.peak_area else 0.0


@dataclass(frozen=True, slots=True)
class AttackOrder:
    """The enemy the army was last sent against, when (monotonic seconds), and the
    minimap pixels it covered then."""

    color: EnemyColor
    at: float
    target_area: int

    def seconds_ago(self, now: float) -> int:
        return round(now - self.at)


@dataclass(frozen=True, slots=True)
class Threat:
    """Enemies at the own base: where to send soldiers, and when they were seen."""

    point: tuple[int, int]  # Frame pixels: a place on the minimap, or in the view.
    at: float
    # The input revision of the frame it was seen in, for a point in the view: a
    # later input may have moved the camera. None for a point on the minimap.
    input_revision: int | None = None


def largest_group(groups: tuple[PlayerGroup, ...], color: PlayerColor) -> PlayerGroup | None:
    """The largest group of one player's colour, if it shows."""
    return max((group for group in groups if group.color == color), key=_group_area, default=None)


def own_base(groups: tuple[PlayerGroup, ...]) -> PlayerGroup | None:
    """The largest group of the player's own colour."""
    return largest_group(groups, OWN_COLOR)


def raised_peaks(
    peaks: Mapping[EnemyColor, int], groups: tuple[PlayerGroup, ...]
) -> dict[EnemyColor, int]:
    """`peaks` raised to the minimap pixels each enemy covers in `groups`.

    A reading without the own base is skipped, as `enemy_sightings` skips it.
    """
    if own_base(groups) is None:
        return dict(peaks)
    areas = _enemy_areas(groups)
    return {color: max(peaks.get(color, 0), areas[color]) for color in ENEMY_COLORS}


def enemy_sightings(
    groups: tuple[PlayerGroup, ...], peaks: Mapping[EnemyColor, int]
) -> tuple[EnemySighting, ...]:
    """Each enemy the minimap has shown this game, as `groups` show it now.

    None at all while the own base is missing: such a reading shows nothing
    reliably, and an enemy missing from it is not an enemy destroyed.
    """
    base = own_base(groups)
    if base is None:
        return ()
    areas = _enemy_areas(groups)
    return tuple(
        EnemySighting(color, areas[color], peak, _distance(base, largest_group(groups, color)))
        for color, peak in raised_peaks(peaks, groups).items()
        if peak > 0 and roster.is_target(color)
    )


def best_target(
    enemies: tuple[EnemySighting, ...], last_attack: AttackOrder | None
) -> EnemyColor | None:
    """The enemy to attack: one at a time, the near and small ones first.

    The one last attacked stays the target until little of it is left: an army that
    changes its mind walks between enemies and finishes none.
    """
    alive = [enemy for enemy in enemies if enemy.area > 0]
    if not alive:
        return None
    if last_attack is not None:
        current = sighting_of(last_attack.color, tuple(alive))
        if current is not None and current.share_left > _BEATEN_SHARE:
            return current.color
    largest = max(enemy.area for enemy in alive)
    return min(
        alive,
        key=lambda e: (1.0 if e.distance is None else e.distance) + 0.5 * e.area / largest,
    ).color


def raid(groups: tuple[PlayerGroup, ...], min_area: float) -> PlayerGroup | None:
    """The largest enemy group standing at the own base, if one of `min_area` does.

    In a recorded game no enemy group came nearer than 0.64 map widths without an
    attack (249 frames, 2026-12-22).
    """
    base = own_base(groups)
    if base is None:
        return None
    near = [
        group
        for group in groups
        if group.is_enemy and group.area >= min_area and base.distance_to(group) <= _AT_BASE
    ]
    return max(near, key=_group_area, default=None)


def sighting_of(
    color: EnemyColor | None, enemies: tuple[EnemySighting, ...]
) -> EnemySighting | None:
    """The sighting of one enemy colour, if the minimap has shown it."""
    return next((enemy for enemy in enemies if enemy.color == color), None)


def enemy_named(text: str) -> EnemyColor | None:
    """The enemy a goal target names, by colour ("the aqua player") or by player name.

    A teammate is never one, whatever the text says.
    """
    words = {roster.spelled(word) for word in re.findall(r"[a-z]+", text.lower())}
    named = {color for color in ENEMY_COLORS if color in words} | {roster.color_called(text)}
    return next((c for c in ENEMY_COLORS if c in named and roster.is_target(c)), None)


def _enemy_areas(groups: tuple[PlayerGroup, ...]) -> dict[EnemyColor, int]:
    """The minimap pixels each enemy colour covers, over all its groups."""
    return {
        color: sum(group.area for group in groups if group.color == color) for color in ENEMY_COLORS
    }


def _distance(base: PlayerGroup, group: PlayerGroup | None) -> float | None:
    return None if group is None else base.distance_to(group)


def _group_area(group: PlayerGroup) -> int:
    return group.area
