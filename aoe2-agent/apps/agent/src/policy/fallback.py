"""Deterministic preferences over the same feasible catalog shown to TypeSafe."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import roster
from ..game_clock import paced
from ..players import ENEMY_COLORS, best_target, enemy_named
from .allocation import Allocation, for_state, next_kind
from .army import unit_goal
from .candidates import farms_wanted, housing_needed
from .catalog import BY_ID, DEFEND_BASE, attack_action
from .upgrades import due_upgrade

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .advice import PolicyGoal
    from .candidates import ActionCandidate
    from .state import PolicyState


_AGE_PATH: dict[str, tuple[str, ...]] = {
    "Dark Age": ("advance_to_feudal", "build_mill", "build_lumber_camp"),
    "Feudal Age": (
        "advance_to_castle",
        "build_blacksmith",
        "build_market",
    ),
    "Castle Age": ("advance_to_imperial", "build_siege_workshop", "build_monastery"),
    "Imperial Age": (),
}
_TRAINING: dict[str, tuple[str, ...]] = {
    "Dark Age": ("train_militia",),
    "Feudal Age": ("train_archer", "train_skirmisher", "train_spearman", "train_scout_cavalry"),
    "Castle Age": ("train_knight", "train_archer", "train_spearman"),
    "Imperial Age": ("train_knight", "train_archer", "train_spearman"),
}
_ORDER_PRIORITY = 9
_VILLAGER_PREFERENCE: dict[str, int] = {"Dark Age": 30, "Feudal Age": 35}
_MILITARY_PATH = (
    "build_barracks",
    "build_archery_range",
    "build_stable",
)


def priority_action(
    candidates: tuple[ActionCandidate, ...], state: PolicyState
) -> ActionCandidate | None:
    """Correct measurable stalls only in the deterministic fallback path."""
    by_id = {candidate.id: candidate for candidate in candidates}
    if (
        state.tc_stalled
        and state.villagers is not None
        and state.pending_villagers == 0
        and (villager := by_id.get("queue_villager"))
    ):
        return villager
    if state.food_stalled:
        for action_id in ("assign_food", "build_farm", "build_mill"):
            if candidate := by_id.get(action_id):
                return candidate
    return None


# Soldiers on order at a time in an attack: more would only hold the money back.
_DEFENDERS_ON_ORDER = 5


# A villager costs 50 food and a spearman 35, who so took every bit of it as it came: fourteen
# of them from 15:40 to 21:45, for a raid of a few horsemen, while the town stood at 28
# villagers (24 December).
_GUARD_AGAINST_FEW, _FOOD_FOR_BOTH, _TOWN_GROWS_TO = 6, 100, 40


def _villager_before_soldier(state: PolicyState) -> bool:
    """Whether a few soldiers stand, and the little food there is belongs to a villager."""
    on_order = state.pending_population - state.pending_villagers
    return (
        state.age == "Feudal Age"
        and state.pending_villagers == 0
        and state.villagers is not None
        and state.villagers < _TOWN_GROWS_TO
        and (state.military or 0) + on_order >= _GUARD_AGAINST_FEW
        and state.uncommitted("food") < _FOOD_FOR_BOTH
        and not {"castle_age"} & set(state.age_up_paid)
        and not state.bell_rung
    )


def soldiers_first(
    candidates: tuple[ActionCandidate, ...], state: PolicyState
) -> ActionCandidate | None:
    """While the base is attacked, soldiers before villagers and new work."""
    if not state.under_attack:
        return None
    if state.pending_population - state.pending_villagers >= _DEFENDERS_ON_ORDER:
        return None
    if _villager_before_soldier(state):
        return None
    by_id = {candidate.id: candidate for candidate in candidates}
    wanted = ("train_unique_unit", *_TRAINING.get(state.age, ()))
    return next((by_id[action] for action in wanted if action in by_id), None)


def stop_countdown(
    candidates: tuple[ActionCandidate, ...], state: PolicyState
) -> ActionCandidate | None:
    """The attack on the enemy who wins by waiting. At zero nothing else counts."""
    countdown = state.enemy_countdown
    if countdown is None:
        return None
    wanted = attack_action(countdown.color) if countdown.color in ENEMY_COLORS else ""
    return next((c for c in candidates if c.id == wanted), None)


# An army this large that stands idle attacks without being told: once 133 soldiers stood
# for minutes because the strategist couldn't be reached. Without scores to compare, a
# larger one. Later ones go in waves, not one by one as they are trained.
_LARGE_ARMY, _HUGE_ARMY = 40, 80
_WAVE_SECONDS = 120.0


def idle_army_attacks(
    by_id: Mapping[str, ActionCandidate], state: PolicyState
) -> ActionCandidate | None:
    """The attack for a large army that has nothing to do and faces no stronger enemy."""
    if state.army is None or not state.army.idle:
        return None
    order = state.last_attack
    if order is not None and state.captured_at - order.at < paced(_WAVE_SECONDS):
        return None
    color = best_target(state.enemies, order)
    who = roster.current()
    enemy = next((p for p in who.players if p.color == color), None) if who else None
    known = who is not None and who.own is not None and enemy is not None
    if known and who.own.score < enemy.score:
        return None
    if (state.military or 0) < (_LARGE_ARMY if known else _HUGE_ARMY) or color is None:
        return None
    return by_id.get(attack_action(color))


def _with_missing_buildings(action_id: str, state: PolicyState) -> tuple[str, ...]:
    """`action_id`, then what must be built before it is possible, nearest first.

    Knights without a stable were skipped for a whole game: the goal stood, and
    nothing in it said to build the stable (or the barracks the stable needs).
    """
    actions = [action_id]
    for action in actions:  # grows while it is read
        spec = BY_ID.get(action)
        for building in sorted(spec.requires - state.buildings_seen) if spec else ():
            if (build := f"build_{building}") not in actions:
                actions.append(build)
    return tuple(actions)


def _goal_actions(goal: PolicyGoal, state: PolicyState) -> tuple[str, ...]:
    """The actions that advance `goal`, most direct first."""
    if goal.metric == "enemy":
        # The enemy named may be beaten, or a teammate: then the best other one.
        colors = (enemy_named(goal.target), best_target(state.enemies, state.last_attack))
        return tuple(attack_action(color) for color in colors if color is not None)
    if goal.metric == "military":
        return (
            *_TRAINING.get(state.age, ()),
            "build_house",
            *_MILITARY_PATH,
        )
    if goal.metric == "unit":
        wanted = unit_goal(goal.target)
        return () if wanted is None else _with_missing_buildings(wanted.train_action, state)
    if goal.metric in ("building", "research"):
        verb = "build" if goal.metric == "building" else "research"
        # The goal tracker measures the target as written, so it names the action as is.
        return _with_missing_buildings(f"{verb}_{goal.target}", state)
    if goal.metric in ("wood_workers", "gold_workers", "stone_workers"):
        kind = goal.metric.removesuffix("_workers")
        return (f"assign_{kind}", f"reassign_to_{kind}")
    return {
        "population": ("build_house", "queue_villager"),
        "villagers": ("queue_villager", "build_house", "assign_food"),
        "food_workers": ("assign_food", "build_farm", "build_mill", "assign_wood"),
        "age": _AGE_PATH.get(state.age, ()),
    }.get(goal.metric, ())


def _overdue_house(
    by_id: dict[str, ActionCandidate], state: PolicyState
) -> ActionCandidate | None:
    """The house, when nothing more can be trained without it."""
    full = state.population + state.pending_population >= state.population_cap
    return by_id.get("build_house") if full and housing_needed(state) else None


def ordered_by_player(
    goals: Sequence[PolicyGoal], candidates: tuple[ActionCandidate, ...], state: PolicyState
) -> ActionCandidate | None:
    """What the player's orders ask for now: they arrive as goals of priority 9 and 10."""
    urgent = [goal for goal in goals if goal.priority >= _ORDER_PRIORITY]
    urgent.sort(key=lambda goal: goal.priority, reverse=True)
    return _for_goals(urgent, {candidate.id: candidate for candidate in candidates}, state)


def _for_goals(
    goals: Sequence[PolicyGoal], by_id: dict[str, ActionCandidate], state: PolicyState
) -> ActionCandidate | None:
    """The first possible action for the first goal that has one."""
    for goal in goals:
        if goal.progress >= 1.0:
            continue
        if goal.metric == "villagers" and state.villagers is None:
            continue
        if goal.metric == "food_workers" and "food" not in state.villager_jobs:
            continue
        for action_id in _goal_actions(goal, state):
            if candidate := by_id.get(action_id):
                return candidate
    return None


def _for_idle(
    by_id: dict[str, ActionCandidate], state: PolicyState, allocation: Allocation | None
) -> ActionCandidate | None:
    """Work for a villager who has none."""
    if not state.idle_present:
        return None
    if "build_farm" in by_id and farms_wanted(state):
        return by_id["build_farm"]
    desired = next_kind(for_state(state, allocation), state.villager_jobs)
    if desired == "food" and "assign_food" not in by_id and "build_farm" in by_id:
        return by_id["build_farm"]
    for resource in (desired, "wood", "food", "gold", "stone"):
        if candidate := by_id.get(f"assign_{resource}"):
            return candidate
    return None


def select_fallback(
    candidates: tuple[ActionCandidate, ...],
    state: PolicyState,
    allocation: Allocation | None,
    goals: tuple[PolicyGoal, ...] = (),
) -> ActionCandidate:
    """Choose one useful action; this function never changes feasibility."""
    by_id = {candidate.id: candidate for candidate in candidates}
    if defence := by_id.get(DEFEND_BASE):
        return defence
    if priority := priority_action(candidates, state):
        return priority
    ranked = sorted(goals, key=lambda item: item.priority, reverse=True)
    # The player's orders arrive as goals of priority 9-10 and go first. Then idle
    # villagers: behind every goal, ten of them stood idle on average for a whole game.
    if house := _overdue_house(by_id, state):
        return house
    if upgrade := due_upgrade(by_id, state):
        return upgrade
    if town_center := by_id.get("build_town_center"):
        return town_center
    urgent = tuple(goal for goal in ranked if goal.priority >= _ORDER_PRIORITY)
    if candidate := _for_goals(urgent, by_id, state):
        return candidate
    if attack := idle_army_attacks(by_id, state):
        return attack
    # The first camp shortens every woodcutter's way, so it goes before more farms, and
    # is tried again before anything else is.
    if "mill" in state.buildings_seen and (camp := by_id.get("build_lumber_camp")):
        return camp
    if "mill" in state.used_up and (mill := by_id.get("build_mill")):
        return mill
    if candidate := _for_idle(by_id, state, allocation):
        return candidate
    if candidate := _for_goals(ranked[len(urgent):], by_id, state):
        return candidate

    if housing_needed(state) and (house := by_id.get("build_house")):
        return house
    for action_id in _AGE_PATH.get(state.age, ()):
        if candidate := by_id.get(action_id):
            return candidate
    target = _VILLAGER_PREFERENCE.get(state.age)
    if (target is None or state.villagers_ordered < target) and (
        villager := by_id.get("queue_villager")
    ):
        return villager
    for action_id in _MILITARY_PATH:
        if candidate := by_id.get(action_id):
            return candidate
    for action_id in _TRAINING.get(state.age, ()):
        if candidate := by_id.get(action_id):
            return candidate
    for action_id in (
        "research_double_bit_axe",
        "research_horse_collar",
        "research_gold_mining",
        "research_loom",
        "research_wheelbarrow",
    ):
        if candidate := by_id.get(action_id):
            return candidate
    return by_id["wait"]


__all__ = ["ordered_by_player", "select_fallback", "soldiers_first", "stop_countdown"]
