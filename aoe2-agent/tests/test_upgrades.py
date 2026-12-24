"""Upgrades are bought on time without a goal that asks for them.

In the first two-hour match the agent banked 13,000 food and never went past the first
tier: the later economy upgrades were not in its list, the rest stood last in it.
"""

from __future__ import annotations

from dataclasses import replace

from gameplay_agent.policy.allocation import for_state, next_kind
from gameplay_agent.policy.candidates import feasible_candidates
from gameplay_agent.policy.fallback import select_fallback
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.wonder import Countdown

_ALL = frozenset(
    {"mill", "lumber_camp", "mining_camp", "barracks", "stable", "archery_range", "blacksmith"}
)


def _castle_age(**change: object) -> PolicyState:
    state = PolicyState(
        age="Castle Age", food=900, wood=900, gold=500, population=60, population_cap=80,
        villagers=50, buildings_seen=_ALL,
        villager_jobs={"food": 25, "wood": 15, "gold": 10},
        pending_villagers=1,
    )
    return replace(state, **change)


def _chosen(state: PolicyState) -> str:
    return select_fallback(feasible_candidates(state), state, None).id


def test_economy_upgrades_come_in_order_of_what_they_pay_back() -> None:
    bought: set[str] = set()
    order = []
    for _ in range(7):
        done = frozenset(bought)
        action = _chosen(
            _castle_age(researched=done, research_purchases=done, research_time_elapsed=done)
        )
        order.append(action)
        bought.add(action.removeprefix("research_"))
    assert order[:4] == [
        "research_double_bit_axe", "research_horse_collar", "research_bow_saw",
        "research_wheelbarrow",
    ]
    assert "research_heavy_plow" in order
    assert "research_hand_cart" in order


def test_an_upgrade_waits_for_the_one_before_it() -> None:
    paid = frozenset({"double_bit_axe", "horse_collar"})
    assert _chosen(_castle_age(research_purchases=paid)) != "research_bow_saw"


def test_a_few_gatherers_do_not_pay_back_an_upgrade() -> None:
    state = _castle_age(age="Feudal Age", population=22, villagers=20, villager_jobs={"wood": 3, "food": 4})
    assert not _chosen(state).startswith("research_")


_ECONOMY_DONE = frozenset(
    {"double_bit_axe", "bow_saw", "horse_collar", "heavy_plow", "wheelbarrow", "hand_cart",
     "gold_mining", "gold_shaft_mining"}
)


def test_an_army_gets_its_upgrades_when_money_is_left() -> None:
    state = _castle_age(
        research_purchases=_ECONOMY_DONE, research_time_elapsed=_ECONOMY_DONE,
        population=70,
    )
    assert _chosen(state) == "research_forging"
    assert _chosen(replace(state, food=200)) != "research_forging"
    assert _chosen(replace(state, population=52)) != "research_forging"


def test_nothing_is_researched_while_an_enemy_is_about_to_win() -> None:
    state = _castle_age(countdowns=(Countdown("red", 100, 0.0),))
    assert not _chosen(state).startswith("research_")


def test_army_upgrades_leave_room_for_orders() -> None:
    running = _ECONOMY_DONE | {"fletching", "bloodlines"}
    state = _castle_age(
        research_purchases=running, research_time_elapsed=_ECONOMY_DONE, population=70,
    )
    assert not _chosen(state).startswith("research_")


def test_the_castle_age_brings_more_town_centers() -> None:
    state = _castle_age(
        research_purchases=_ECONOMY_DONE, research_time_elapsed=_ECONOMY_DONE,
        population=52, stone=200, idle_present=True,
        visible_classes=frozenset({"villager"}),
    )
    assert _chosen(state) == "build_town_center"
    assert _chosen(replace(state, building_counts={"town_center": 2})) != "build_town_center"
    assert _chosen(replace(state, under_attack=True)) != "build_town_center"
    assert _chosen(replace(state, age="Feudal Age")) != "build_town_center"


def test_what_piles_up_gets_fewer_villagers() -> None:
    plain = for_state(_castle_age(gold=300), None)
    piled = for_state(_castle_age(gold=300, wood=4900), None)
    assert piled.share("wood") < plain.share("wood") / 3
    assert piled.share("food") > plain.share("food")
    assert next_kind(piled, {"food": 20, "wood": 12, "gold": 15, "stone": 8}) != "wood"
