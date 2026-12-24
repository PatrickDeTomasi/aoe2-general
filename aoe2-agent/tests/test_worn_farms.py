"""Farms that wear out are replanted, and a forest is called a forest."""

from __future__ import annotations

from dataclasses import replace

import pytest
from gameplay_agent.entity_snapshot import EntitySnapshot, forests_named
from gameplay_agent.policy.candidates import feasible_candidates, replant_wood
from gameplay_agent.policy.opening import _feudal_steps

from tests.test_opening import _state

_FARMS = {"age": "Feudal Age", "building_counts": {"farm": 9}, "farms_standing": 9}


@pytest.mark.parametrize(("wood", "possible"), [(90, False), (110, True)])
def test_soldiers_leave_the_wood_of_the_next_worn_farm(wood, possible):
    seen = frozenset({"barracks", "archery_range", "town_center", "mill", "farm"})
    state = _state(**_FARMS, food=400, wood=wood, gold=200, villagers=30, population=34,
                   population_cap=50, buildings_seen=seen)
    assert ("train_skirmisher" in {c.id for c in feasible_candidates(state)}) is possible
    assert replant_wood(replace(state, building_counts={}, farms_standing=0)) == 0


def test_horse_collar_comes_before_the_next_house():
    state = _state(**_FARMS, food=400, wood=200, gold=200, villagers=30)
    steps = _feudal_steps(state, {"research_horse_collar", "build_house"})
    assert steps.index("research_horse_collar") < steps.index("build_house")


def test_a_bush_as_large_as_a_forest_is_one():
    def bush(name, size):
        return EntitySnapshot(name, "berry_bush", (0, 0, size, size / 2), (size / 2, size / 4), 0.8)

    named = forests_named((bush("a", 110), bush("b", 210), bush("c", 317)), 1080)
    assert [e.class_name for e in named] == ["berry_bush", "berry_bush", "tree"]


def test_a_hungry_castle_age_builds_a_market_and_then_buys_food():
    from gameplay_agent.policy.castle import castle_order
    from gameplay_agent.policy.market import trade_wanted

    town = {
        "age": "Castle Age", "food": 45, "wood": 440, "gold": 320, "stone": 100, "villagers": 50,
        "population": 80, "population_cap": 100, "pending_villagers": 2,
        "villager_jobs": {"food": 17, "wood": 14, "gold": 16, "stone": 3},
        "visible_classes": frozenset({"villager", "tree"}),
        "buildings_seen": frozenset({"town_center", "mill", "farm", "barracks", "lumber_camp"}),
    }
    state = _state(**town)
    assert castle_order(state, feasible_candidates(state)).id == "build_market"
    state = _state(**{**town, "buildings_seen": town["buildings_seen"] | {"market"}})
    trade = trade_wanted(state)
    assert trade is not None and (trade.selling, trade.kind) == (False, "food")
    assert castle_order(state, feasible_candidates(state)).id == "build_farm"


_STARVING = {
    "age": "Castle Age", "food": 40, "gold": 500, "stone": 65, "villagers": 37, "population": 49,
    "population_cap": 60, "villager_jobs": {"food": 7, "wood": 11, "gold": 13},
    "building_counts": {"farm": 6, "mill": 1}, "farms_standing": 6,
    "used_up": frozenset({"mill"}), "visible_classes": frozenset({"villager", "tree"}),
    "buildings_seen": frozenset({"barracks", "archery_range", "town_center", "mill", "farm", "market"}),
}


def test_a_mill_for_new_fields_costs_only_its_price():
    """No farm without a second mill, no second mill below 200 wood: seven farmed for 37."""
    possible = {c.id for c in feasible_candidates(_state(**_STARVING, wood=110))}
    assert "build_mill" in possible and "build_farm" not in possible


def test_soldiers_wait_for_the_market_while_the_town_starves():
    state = _state(**{**_STARVING, "food": 120}, wood=400)
    assert "train_spearman" not in {c.id for c in feasible_candidates(state)}
    fed = replace(state, villager_jobs={"food": 20, "wood": 10, "gold": 7})
    assert "train_spearman" in {c.id for c in feasible_candidates(fed)}


def test_a_starving_town_sends_its_idle_to_the_wood():
    from gameplay_agent.policy.crowd import _wanted

    state = _state(**_STARVING, wood=110)
    assert _wanted(state)[0] == "wood"
    assert _wanted(replace(state, food=600))[0] == "gold"


def test_the_fields_of_a_mill_out_of_sight_are_kept(ledger):
    from gameplay_agent import executor as ex

    ledger.mill_offsets = [(-400, 100)]
    home = (850.0, 400.0, 1050.0, 600.0)
    (name, edge, box), = ex._hidden_mills(home, 96.0, [])
    assert (name, edge) == ("mill", 2) and (box[0] + box[2]) / 2 == 550
    assert ex._hidden_mills(home, 96.0, [("mill", 2, box)]) == []
