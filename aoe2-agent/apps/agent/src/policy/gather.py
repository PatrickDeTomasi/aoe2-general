"""Where new units go by themselves: the gather points of the agent's buildings.

A new villager without one stands beside the Town Center until it is found idle, and in
one game 28 of 80 did. With one it walks to work by itself. Soldiers get one place near
the Town Center, so that the army stands together.

Setting one needs the Town Center in view; queueing units afterwards doesn't.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from .allocation import kinds_now, next_kind
from .candidates import ActionCandidate

if TYPE_CHECKING:
    from ..entity_utils import ResourceKind
    from .state import PolicyState

GATHER_POINTS = "set_gather_points"
MILITARY_BUILDINGS = frozenset(
    {"barracks", "archery_range", "stable", "siege_workshop", "castle"}
)
# Villagers a resource must lack before the point moves there, and the least time between
# two moves: with every new villager another resource is the furthest behind.
_LACKING = 3.0
_LEAST_SECONDS = 90.0
# After this long it is set again wherever it is: the tree or mine may be used up.
_RENEW_SECONDS = 240.0
# In the fixed opening villagers come in blocks for one resource, so the point moves with
# the first one of the next block.
_OPENING_LACKING = 0.5
_OPENING_LEAST_SECONDS = 20.0
# After the second try in a row without a target, so long until the next, then twice that:
# food was tried every 20 s for minutes, 2 s each, with no sheep or bush to click.
_MISSED_REST_SECONDS = 90.0
# From this size of the town new villagers for food build farms, until so many stand.
_FARMING_FROM = 15
_FARMS_AHEAD = 8


@dataclass(frozen=True, slots=True)
class GatherPoints:
    """What was set last. `at` is None before the first time."""

    wanted: ResourceKind | None = None
    kind: ResourceKind | None = None  # What was in reach instead, if `wanted` wasn't.
    at: float | None = None
    military_buildings: int = 0  # How many stood when the soldiers' point was set.
    misses: int = 0  # Tries in a row for `wanted` that found no place for somebody.
    at_foot: bool = False  # At the Town Center's foot, for villagers who build a farm.


def military_buildings(state: PolicyState) -> int:
    """How many buildings that train soldiers stand."""
    return sum(
        state.building_counts.get(name, 1) for name in MILITARY_BUILDINGS & state.buildings_seen
    )


def _lacking(kind: ResourceKind, state: PolicyState) -> float:
    """How many villagers `kind` is short of its share."""
    if state.allocation is None:
        return 0.0
    staffed = sum(state.villager_jobs.get(k, 0) for k in kinds_now(state))
    return state.allocation.share(kind) * staffed - state.villager_jobs.get(kind, 0)


def _resting(points: GatherPoints, now: float) -> bool:
    """Whether nothing was found to gather lately, more than once."""
    if points.at is None or points.misses < 2:
        return False
    rest = min(_MISSED_REST_SECONDS * 2.0 ** (points.misses - 2), _RENEW_SECONDS)
    return now - points.at < rest


def _for_farms(wanted: ResourceKind, state: PolicyState) -> bool:
    """Whether new villagers wait at the foot of the Town Center to build a farm each.

    A key selects an idle one. With all at work a click had to hit one that walked: three
    of ten missed in the Dark Age, for ten seconds each, while 150 wood lay idle.
    """
    return wanted == "food" and (
        state.age == "Feudal Age"
        or (
            (state.villagers or 0) >= _FARMING_FROM
            and state.building_counts.get("farm", 0) < _FARMS_AHEAD
            and "mill" in state.buildings_seen
        )
    )


def gather_points_due(state: PolicyState, *, opening: bool = False) -> ActionCandidate | None:
    """The order to set the gather points, when none is set or the place is wrong by now."""
    points = state.gather_points
    if (
        points is None
        or state.allocation is None
        or state.under_attack
        or state.bell_rung
        or GATHER_POINTS in state.suppressed_actions
    ):
        return None
    wanted = next_kind(state.allocation, state.villager_jobs)
    at_foot = opening and _for_farms(wanted, state)
    if points.wanted == wanted and not at_foot and _resting(points, state.captured_at):
        return None
    if points.at is not None and military_buildings(state) <= points.military_buildings:
        age = state.captured_at - points.at
        moves = (
            age >= (_OPENING_LEAST_SECONDS if opening else _LEAST_SECONDS)
            and wanted not in (points.wanted, points.kind)
            and _lacking(wanted, state) >= (_OPENING_LACKING if opening else _LACKING)
        )
        if opening and points.kind != wanted and age >= _OPENING_LEAST_SECONDS:
            # It was out of reach the last time. Sheep are, until one is seen at home.
            moves = wanted != "food" or bool(state.home_food)
        if at_foot or points.at_foot:
            moves = age >= _OPENING_LEAST_SECONDS and (
                at_foot != points.at_foot or wanted != points.wanted
            )
        if not moves and age < _RENEW_SECONDS:
            return None
    return ActionCandidate(
        id=GATHER_POINTS,
        description=f"Send new villagers to {wanted} by themselves, and soldiers to one place.",
        cost=MappingProxyType({}),
        actions=(
            MappingProxyType(
                {
                    "type": GATHER_POINTS, "resource": wanted, "intent": GATHER_POINTS,
                    **({"at_foot": True} if at_foot else {}),
                }
            ),
        ),
    )


__all__ = [
    "GATHER_POINTS",
    "MILITARY_BUILDINGS",
    "GatherPoints",
    "gather_points_due",
    "military_buildings",
]
