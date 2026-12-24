"""Soldiers from every military building in one round, for as much as the bank allows.

After a lost battle one order went out at a time, for one kind of soldier: on 22 December
88 took three minutes, with 4,000 food and 18,000 wood unused beside them.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import TYPE_CHECKING

from .candidates import ActionCandidate
from .catalog import AGE_UPS, BY_ID, POPULATION_LIMIT, UNITS, age_reached

if TYPE_CHECKING:
    from .state import PolicyState

REBUILD_ARMY = "rebuild_army"
# What each building trains: the strong soldier, then the one that costs no gold.
_SOLDIERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("castle", ("unique_unit",)),
    ("stable", ("knight", "scout_cavalry")),
    ("archery_range", ("archer", "skirmisher")),
    # 780 food and 409 gold lay in the bank through a raid: spearmen need wood (23 December).
    ("barracks", ("spearman", "militia")),
)
# Against an enemy's Wonder or monastery: what breaks buildings first, with all the money.
_BREAKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("siege_workshop", ("battering_ram",)),
    ("castle", ("trebuchet", "unique_unit")),
)
_BREAKER_BUILDINGS = frozenset(building for building, _ in _BREAKERS)
# With less time left a new siege workshop comes too late: it takes 40 s to build, a ram
# 36 s, and the way to the enemy a minute or two.
_WORKSHOP_NEEDS_SECONDS = 180.0
# A building trains one at a time, so more in its queue only hold the money.
_QUEUED_PER_BUILDING = 5
_MOST_PER_KIND = 10
# A key takes about 0.17 s, so a round this large takes some 6 s.
_MOST_PER_ROUND = 24
# A smaller round is left to the ordinary training orders.
_LEAST_PER_ROUND = 4
# With fewer soldiers nothing is saved for the next age: a raid would find none.
_ARMY_BEFORE_AGE = 40
# Of the strong soldier fewer aren't worth a visit: then the one without gold.
_LEAST_OF_A_KIND = 3
# Places in the population kept for villagers, up to this many of them.
_VILLAGERS_WANTED = 70
_AGES = ("Castle Age", "Imperial Age")


def rebuild_plan(state: PolicyState) -> tuple[tuple[str, int], ...]:
    """Which soldiers to order now, and how many of each. Never past the population cap."""
    last_stand = state.enemy_countdown is not None
    if not (state.age in _AGES or state.under_attack or last_stand) or not state.age_known:
        return ()
    if not state.population_known:
        return ()
    table = (*_BREAKERS, *_SOLDIERS[1:]) if last_stand else _SOLDIERS
    least = 1 if last_stand else _LEAST_OF_A_KIND
    standing = [(b, units) for b, units in table if b in state.buildings_seen]
    room = min(_room(state), _MOST_PER_ROUND)
    bank = _to_spend(state)
    orders: list[tuple[str, int]] = []
    for left, (building, units) in zip(range(len(standing), 0, -1), standing, strict=True):
        breaker = last_stand and building in _BREAKER_BUILDINGS
        most = min(
            room if breaker else max(math.ceil(room / left), min(room, _LEAST_OF_A_KIND)),
            _MOST_PER_KIND,
            _QUEUED_PER_BUILDING * max(state.building_counts.get(building, 1), 1),
        )
        for unit in units:
            count = min(most, _affordable(unit, bank, 1 if breaker else left, state))
            if count >= least:
                for kind, price in state.civilization.cost_of(UNITS[unit]):
                    bank[kind] -= price * count
                room -= count
                orders.append((unit, count))
                break
    enough = 1 if last_stand else _LEAST_PER_ROUND
    return tuple(orders) if sum(n for _, n in orders) >= enough else ()


def _room(state: PolicyState) -> int:
    """Soldiers that fit under the cap of now, less the places villagers still need."""
    cap = min(state.population_cap, POPULATION_LIMIT)
    room = cap - state.population - state.pending_population
    if state.under_attack or state.enemy_countdown is not None:
        return room
    missing = max(_VILLAGERS_WANTED - (state.villagers or 0), 0)
    beyond = POPULATION_LIMIT - cap  # Later houses make room for villagers as well.
    return room - max(missing - beyond, 0)


def _to_spend(state: PolicyState) -> dict[str, int]:
    """The bank without what the next age costs. With a small army, under attack, or when an
    enemy is about to win, nothing is saved."""
    bank = {kind: state.uncommitted(kind) for kind in ("food", "wood", "gold", "stone")}
    age_up = AGE_UPS.get(state.age)
    in_need = (
        state.under_attack
        or state.enemy_countdown is not None
        or (state.military or 0) < _ARMY_BEFORE_AGE
    )
    if age_up is not None and not in_need and not state.age_up_paid:
        for kind, price in state.civilization.cost_of(BY_ID[age_up.action_id]):
            bank[kind] -= price
    return bank


def _affordable(unit: str, bank: dict[str, int], sharing: int, state: PolicyState) -> int:
    """How many of a unit its building's share of the bank buys, 0 when it can't train."""
    spec = UNITS[unit]
    if (
        spec.id in state.suppressed_actions | state.pending_actions
        or not state.civilization.offers(spec)
        or not age_reached(state.age, spec.age)
        or not spec.requires <= state.buildings_seen
    ):
        return 0
    price = state.civilization.cost_of(spec)  # The unique unit's is known once offered.
    if not price or any(kind not in state.known_resources for kind, _ in price):
        return 0
    return max(min(bank[kind] // sharing // amount for kind, amount in price), 0)


def rebuild_order(state: PolicyState) -> ActionCandidate | None:
    """One round of orders at all military buildings, if it is worth one now."""
    if REBUILD_ARMY in state.suppressed_actions:
        return None
    plan = rebuild_plan(state)
    if not plan:
        return None
    return ActionCandidate(
        id=REBUILD_ARMY,
        description="Order soldiers at every military building.",
        cost=MappingProxyType({}),
        actions=(
            MappingProxyType(
                {
                    "type": REBUILD_ARMY,
                    "units": [unit for unit, _ in plan],
                    "counts": [count for _, count in plan],
                    "intent": REBUILD_ARMY,
                }
            ),
        ),
    )


def against_countdown(
    candidates: tuple[ActionCandidate, ...], state: PolicyState
) -> ActionCandidate | None:
    """What makes an army that can break the building an enemy wins by."""
    if state.enemy_countdown is None:
        return None
    if army := rebuild_order(state):
        return army
    if state.enemy_countdown.seconds_left(state.captured_at) < _WORKSHOP_NEEDS_SECONDS:
        return None
    if "siege_workshop" in state.buildings_seen:
        return None
    return next((c for c in candidates if c.id == "build_siege_workshop"), None)


__all__ = ["REBUILD_ARMY", "against_countdown", "rebuild_order", "rebuild_plan"]
