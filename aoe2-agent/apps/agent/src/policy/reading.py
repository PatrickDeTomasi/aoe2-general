"""What the agent reads from the game instead of knowing it in advance.

Each civilization's castle trains its own unique unit, at its own price. The
castle's buttons say which unit and what it costs: their help panel names it,
gives its price and what it is strong and weak against. So once a castle stands,
the agent reads the unit there, and the elite upgrade's price once the Imperial
Age shows its button. While soldiers exist, it also reads whether any of them is
idle: an army sent to attack stops where its targets end, and only a look shows
it. The planner doesn't choose these; they run when due.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from .candidates import ActionCandidate
from .catalog import ELITE_UNIQUE_UNIT, UNIQUE_UNIT, age_reached
from .gather import gather_points_due
from .market import trade_due

if TYPE_CHECKING:
    from .state import PolicyState

READ_UNIQUE_UNIT = "read_unique_unit"

READ_UNIQUE_UNIT_CANDIDATE = ActionCandidate(
    id=READ_UNIQUE_UNIT,
    description="Read the castle's unique unit and its price from the game's help panel.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": READ_UNIQUE_UNIT, "intent": READ_UNIQUE_UNIT}),),
)

ALL_BACK_TO_WORK = "all_back_to_work"

ALL_BACK_TO_WORK_CANDIDATE = ActionCandidate(
    id=ALL_BACK_TO_WORK,
    description="Send the villagers the town bell called in back to their work.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": ALL_BACK_TO_WORK, "intent": ALL_BACK_TO_WORK}),),
)

CHECK_BUILDING = "check_building"

CHECK_BUILDING_CANDIDATE = ActionCandidate(
    id=CHECK_BUILDING,
    description="Select a building that should be finished, to see whether it is.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": CHECK_BUILDING, "intent": CHECK_BUILDING}),),
)


def building_check_due(state: PolicyState) -> ActionCandidate | None:
    """A look whether a paid building stands. A barracks among houses was not detected for
    two minutes, and no soldier was trained before the raid (23 December)."""
    if state.overdue_building is None or CHECK_BUILDING in state.suppressed_actions:
        return None
    return CHECK_BUILDING_CANDIDATE


READ_ARMY = "read_army"

READ_ARMY_CANDIDATE = ActionCandidate(
    id=READ_ARMY,
    description="Select the idle soldiers and see whether there are any.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": READ_ARMY, "intent": READ_ARMY}),),
)

# How long a look that found no idle soldier holds. One that found some holds until
# the army is ordered: nothing but the agent orders it.
ARMY_READING_SECONDS = 30.0


def due_reading(state: PolicyState) -> ActionCandidate | None:
    """The reading that runs before the planner is asked, if one is due."""
    if state.bell_done and ALL_BACK_TO_WORK not in state.suppressed_actions:
        return ALL_BACK_TO_WORK_CANDIDATE
    if check := building_check_due(state):
        return check
    if state.under_attack:
        # The defence looks for idle soldiers itself, but against a countdown it doesn't
        # run. Gold for soldiers is needed now most of all.
        if state.enemy_countdown is not None and army_reading_due(state):
            return READ_ARMY_CANDIDATE
        return trade_due(state)
    if unique_unit_reading_due(state):
        return READ_UNIQUE_UNIT_CANDIDATE
    if army_reading_due(state):
        return READ_ARMY_CANDIDATE
    return gather_points_due(state) or trade_due(state)


def army_reading_due(state: PolicyState) -> bool:
    """Whether soldiers exist, an enemy shows to send them to, and nothing known says
    whether any of them is idle.

    Before an enemy shows there is nothing the answer could change: the army is
    offered no attack. The scout every game starts with is no army: looking for idle
    soldiers beside it alone took 14 s of one game's first eight minutes.
    """
    if not state.units_bought and (state.military or 0) <= 1:
        return False
    enemy_shows = any(enemy.area > 0 for enemy in state.enemies)
    if not state.military or not enemy_shows or READ_ARMY in state.suppressed_actions:
        return False
    army = state.army
    if army is None:
        return True
    return not army.idle and state.captured_at - army.at >= ARMY_READING_SECONDS


def unique_unit_reading_due(state: PolicyState) -> bool:
    """Whether a castle stands and its unique unit, or its elite upgrade, is unread."""
    if (
        not UNIQUE_UNIT.requires <= state.buildings_seen
        or READ_UNIQUE_UNIT in state.suppressed_actions
    ):
        return False
    return state.civilization.unique_unit is None or elite_upgrade_unread(state)


def elite_upgrade_unread(state: PolicyState) -> bool:
    """Whether the castle shows the elite upgrade's button and its price is unread.

    The button appears in the upgrade's age and goes once it is bought.
    """
    unit = state.civilization.unique_unit
    return (
        (unit is None or unit.elite_cost is None)
        and state.age_known
        and age_reached(state.age, ELITE_UNIQUE_UNIT.age)
        and ELITE_UNIQUE_UNIT.subject not in state.researched | state.research_purchases
    )


__all__ = [
    "ALL_BACK_TO_WORK",
    "ALL_BACK_TO_WORK_CANDIDATE",
    "ARMY_READING_SECONDS",
    "READ_ARMY",
    "READ_ARMY_CANDIDATE",
    "READ_UNIQUE_UNIT",
    "READ_UNIQUE_UNIT_CANDIDATE",
    "army_reading_due",
    "due_reading",
    "elite_upgrade_unread",
    "unique_unit_reading_due",
]
