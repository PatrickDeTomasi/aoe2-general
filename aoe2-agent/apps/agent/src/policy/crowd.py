"""A crowd of idle villagers goes to work at once, wherever the work is.

When the gold beside the mining camp ran out, 60 villagers stood idle for ten minutes
with 9,000 food banked. No order reached them: the ones that send idle villagers need a
resource on the screen, and came after the defence, the strategist and the farms.
"""

from __future__ import annotations

import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from .allocation import kinds_now
from .candidates import (
    ActionCandidate,
    farms_wanted,
    find_candidate,
    replant_wood,
    starving,
    too_few_farmers,
)
from .catalog import FEUDAL_BUILDINGS

if TYPE_CHECKING:
    from .state import PolicyState

SEND_CROWD = "send_crowd"
CROWD_LEAST = 8
FILL_FARMS = "fill_farms"
BUILD_WALLS = "build_walls"
# The first ring takes the 200 stone of the start. The town must feed five builders less.
_WALLS_FROM = 24
# With 8 farming and 7 cutting wood the ring took four villagers and 179 wood at 14:53, and
# the town stood still until the enemy was an age ahead (25 December).
_FED_BEFORE_WALLS, _CUTTERS_BEFORE_WALLS = 12, 10
WALL_STONE, _WALL_WOOD = 150, 60
_TRAINING_MEANWHILE, _GROWS_UP_TO, _VILLAGER_FOOD = 2, 32, 50
_PATCH_STONE = 0  # Palisades fill the gaps too.
CrowdKind = Literal["gold", "wood"]
# Below this much gold, gold comes first: only it buys the strong units and the ages.
_GOLD_SHORT = 1500
# More wood than this is not worth another woodcutter while anything else is to be had.
_WOOD_ENOUGH = 3000


_WOOD_FOR_FARMS = 400


def crowd_action(kind: CrowdKind) -> str:
    """The name an order is held back under after it failed for `kind`."""
    return f"{SEND_CROWD}_{kind}"


def farms_order(state: PolicyState) -> ActionCandidate | None:
    """The order that puts idle villagers on the farms that stand empty: they cost nothing."""
    if (
        state.empty_farms < 1
        or not state.idle_present
        or state.bell_rung
        or state.bell_wanted
        or FILL_FARMS in state.suppressed_actions
    ):
        return None
    return ActionCandidate(
        id=FILL_FARMS,
        description=f"Send idle villagers to {state.empty_farms} empty farms.",
        cost=MappingProxyType({}),
        actions=(MappingProxyType({"type": FILL_FARMS, "intent": FILL_FARMS}),),
    )


# Twelve of 25 built the ring from 14:00 to 19:00, wood fell to nothing, and three raids met
# three spearmen (match XX, 24 December).
_GUARD_BEFORE_WALLS = 4


def _town_center_would_wait(state: PolicyState) -> bool:
    """Whether villagers are to be ordered first: the ring takes 40 game seconds to draw,
    and the Town Center stood still meanwhile with 460 food in the bank (match NN)."""
    room = (state.population_cap or 0) - (state.population or 0) - state.pending_villagers
    return (
        state.pending_villagers < _TRAINING_MEANWHILE
        and room > 0
        and (state.villagers or 0) < _GROWS_UP_TO
        and state.uncommitted("food") >= 2 * _VILLAGER_FOOD
    )


def farms_deserted(state: PolicyState) -> bool:
    """Whether many farms stand without a farmer: they want people, not more farms."""
    return state.farms_standing - state.villager_jobs.get("food", 0) >= _DESERTED


_DESERTED = 4


def ring_wanted() -> bool:
    """Whether the ring of walls is built at all. AOE2_WALLS=off leaves it out, to compare: it
    took 320 wood and stone and five villagers for six minutes, and stood open when the raid
    came (match fourteen, 24 December)."""
    return os.environ.get("AOE2_WALLS", "on").lower() != "off"


def _way_to_castle_paid(state: PolicyState) -> bool:
    """Whether the Castle Age's two buildings are paid. The ring took 139 wood at 14:20 as the
    berries ran out: no farm followed until 18:52, and the blacksmith waited for four minutes
    more, with 800 food in the bank (25 December)."""
    return len(FEUDAL_BUILDINGS & (state.buildings_seen | state.building_purchases)) >= 2


def walls_order(state: PolicyState) -> ActionCandidate | None:
    """The ring of walls, once the Feudal Age allows stone; later a look for holes in it."""
    first = state.walls_drawn == 0
    if (
        not ring_wanted()
        or state.age in ("", "Dark Age")
        or not state.age_known
        or (state.villagers or 0) < _WALLS_FROM
        or state.bell_rung
        or state.villager_jobs.get("food", _FED_BEFORE_WALLS) < _FED_BEFORE_WALLS
        or state.villager_jobs.get("wood", _CUTTERS_BEFORE_WALLS) < _CUTTERS_BEFORE_WALLS
        or BUILD_WALLS in state.suppressed_actions
        or state.uncommitted("stone") < (WALL_STONE if first else _PATCH_STONE)
        or state.uncommitted("wood") < _WALL_WOOD + replant_wood(state)
        or (first and _town_center_would_wait(state))
        or (first and state.age == "Feudal Age" and not _way_to_castle_paid(state))
        or (first and state.age == "Feudal Age" and (state.military or 0) < _GUARD_BEFORE_WALLS)
        # Twelve built walls while nine fields lay empty and the food ran out (24 December).
        or farms_deserted(state)
    ):
        return None
    return ActionCandidate(
        id=BUILD_WALLS,
        description="Draw the ring of walls around the base.",
        cost=MappingProxyType({}),
        actions=(MappingProxyType({"type": BUILD_WALLS, "intent": BUILD_WALLS}),),
    )


def crowd_order(
    state: PolicyState, candidates: tuple[ActionCandidate, ...]
) -> ActionCandidate | None:
    """One order for all idle villagers, when there are many."""
    if (
        state.idle_present is False
        or (state.idle_count or 0) < CROWD_LEAST
        or state.bell_rung
    ):
        return None
    if (farms_wanted(state) or too_few_farmers(state)) and (farms := find_candidate(candidates, "build_farm")):
        return farms
    # The herd was eaten as the mill at the berries stood, and all nine went to the wood:
    # nobody ate for a game minute, and the Feudal Age came 2.5 minutes late (25 December).
    if (
        state.age == "Dark Age"
        and state.berries_on_map
        and "mill" in state.buildings_seen
        and (berries := find_candidate(candidates, "assign_food"))
    ):
        return berries
    # The way to the lumber camp is known: the minimap showed no forest, and nine stood
    # idle for 40 s (23 December).
    if (
        state.age in ("Dark Age", "Feudal Age")
        and "lumber_camp" in state.buildings_seen
        and (wood := find_candidate(candidates, "assign_wood"))
    ):
        return wood
    for kind in _wanted(state):
        if kind in kinds_now(state) and (order := idle_to(kind, state)):
            return order
    return None


def idle_to(kind: CrowdKind, state: PolicyState) -> ActionCandidate | None:
    """The order that sends all idle villagers to the nearest `kind` on the minimap, unless
    it failed lately."""
    if {SEND_CROWD, crowd_action(kind)} & state.suppressed_actions:
        return None
    return ActionCandidate(
        id=crowd_action(kind),
        description=f"Send all {state.idle_count} idle villagers to {kind}.",
        cost=MappingProxyType({}),
        actions=(
            MappingProxyType(
                {"type": SEND_CROWD, "resource": kind, "intent": crowd_action(kind)}
            ),
        ),
    )


def _wanted(state: PolicyState) -> tuple[CrowdKind, ...]:
    """What the bank lacks, first the most wanted. Any work is better than none."""
    gold_first = state.gold < _GOLD_SHORT or state.wood > _WOOD_ENOUGH
    if starving(state) and state.wood < _WOOD_FOR_FARMS:
        # Eight went to the gold with 109 food in the bank and seven farming: thirteen mined,
        # and for want of wood no farm was laid (25 December).
        gold_first = False
    return ("gold", "wood") if gold_first else ("wood", "gold")


__all__ = [
    "BUILD_WALLS",
    "CROWD_LEAST",
    "FILL_FARMS",
    "SEND_CROWD",
    "CrowdKind",
    "crowd_action",
    "crowd_order",
    "farms_order",
    "idle_to",
]
