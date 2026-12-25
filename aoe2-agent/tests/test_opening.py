"""The first ten minutes: the Town Center never stands still.

In the match of 22 December it did for most of them: 9 villagers after five minutes, with
food below 70 at nearly every decision, two villagers on food and three on wood.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.home_food import HomeFood
from gameplay_agent.live_tests import _opening
from gameplay_agent.policy.allocation import for_state, next_kind
from gameplay_agent.policy.candidates import feasible_candidates
from gameplay_agent.policy.gather import GatherPoints
from gameplay_agent.policy.opening import (
    _feudal_steps,
    _lacking,
    first_house,
    opening_allocation,
    opening_errand,
    opening_order,
    opening_runs,
)
from gameplay_agent.policy.state import PolicyState

_START = {"food": 200, "wood": 200, "gold": 100, "stone": 200}


def _state(**change):
    facts = {**_START, "age": "Dark Age", "population": 5, "population_cap": 5, "villagers": 4}
    return PolicyState(**{**facts, **change})


def test_the_first_six_villagers_gather_food():
    jobs = {"food": 0, "wood": 0}
    for villagers in range(1, 7):
        state = _state(villagers=villagers)
        assert next_kind(for_state(state, None), jobs) == "food"
        jobs["food"] += 1
    assert next_kind(for_state(_state(villagers=8), None), jobs) == "wood"


def test_a_villager_is_queued_while_a_house_is_built():
    def queued(**change):
        return "queue_villager" in {c.id for c in feasible_candidates(_state(**change))}

    assert not queued()
    house = frozenset({"house"})
    assert queued(building_purchases=house)
    assert queued(pending_buildings=house)
    assert not queued(building_purchases=house, pending_population=1)  # One is enough.


def test_the_executor_agrees(ledger):
    ex.observe_hud(5, 5, dict(_START), idle_present=False, villagers=4)
    assert ex.villager_queue_rejection() is not None
    ledger.building_purchases["house"] = ex._PurchasedBuilding(1, frozenset(), 5, ex._now())
    assert ex.villager_queue_rejection() is None


@pytest.mark.parametrize("age", ["Dark Age", "Feudal Age"])
def test_the_bell_rings_for_the_dying_in_every_age(ledger, monkeypatch, age):
    ledger.current_age, ledger.age_known = age, True
    monkeypatch.setattr(type(ledger.base_watch), "villagers_dying", lambda *_: True)
    assert ex._bell_wanted(ledger, ex._now())


def test_the_bell_ends_under_attack(ledger):
    ledger.bell_rung_at = ex._now() - 41
    state = ex.ledger_policy_state()
    assert state.bell_done


def test_the_end_of_the_bell_comes_before_every_other_order(monkeypatch):
    from gameplay_agent.loops import act

    state = _state(age="Feudal Age", bell_rung=True, bell_done=True, under_attack=True)
    monkeypatch.setattr(act, "state_for_frame", lambda *_: state)
    chosen, _, reason = act._choose_action(None, None, None, None, None, ())
    assert (chosen.id, reason) == ("all_back_to_work", "bell_over")


_TOWN = {
    "villager_jobs": {"food": 6, "wood": 4}, "idle_present": False, "idle_count": 0,
    "population_cap": 25, "visible_classes": frozenset({"sheep", "tree", "villager"}),
}


def _step(**change):
    state = _state(**{**_TOWN, "population": change.get("villagers", 4) + 1, **change})
    order = opening_order(state, feasible_candidates(state))
    return order.id if order else None


def test_the_game_opens_with_a_villager_a_house_and_sheep():
    start = {
        "villagers": 3, "population": 4, "population_cap": 5, "idle_present": True,
        "idle_count": 3, "villager_jobs": {"food": 0, "wood": 0},
    }
    assert _step(**start) == "queue_villager"
    start["pending_population"] = start["pending_villagers"] = 1
    assert _step(**start) == "build_house"
    house = {"pending_buildings": frozenset({"house"}), "food": 0}
    assert _step(**start, **house) == "assign_food"


def test_wood_and_its_camp_come_after_six_on_food():
    at_seven = {"villagers": 7, "food": 0}
    assert _step(**{**at_seven, "villagers": 9}, wood=100) == "build_lumber_camp"
    assert _step(**at_seven, wood=90, idle_present=True, idle_count=1,
                 villager_jobs={"food": 6, "wood": 0}) == "assign_wood"
    # Neither loom, mill nor farm takes the wood or the Town Center's time.
    assert _step(**at_seven, wood=90) is None


def test_the_mill_waits_for_berries_or_the_time_of_farms():
    camp = {
        "buildings_seen": frozenset({"lumber_camp"}), "food": 0, "wood": 150,
        "researched": frozenset({"loom"}),
    }
    assert _step(villagers=11, **camp) != "build_mill"
    berries = frozenset({"berry_bush", "tree", "villager"})
    assert _step(villagers=11, visible_classes=berries, **camp) == "build_mill"
    assert _step(villagers=14, **camp) == "build_mill"


def test_berries_at_home_put_the_mill_before_the_lumber_camp():
    town = {
        "villagers": 6, "population": 7, "population_cap": 10, "food": 0, "pending_villagers": 1,
        "home_food": frozenset({"berry_bush", "sheep"}), "researched": frozenset({"loom"}),
    }
    assert _step(**town, wood=175) == "build_mill"
    assert _step(**town, wood=60) != "build_house"  # It would put the mill off.
    assert _step(**{**town, "population": 9}, wood=60) == "build_house"  # No room left.
    mill = {"buildings_seen": frozenset({"mill"})}
    assert _step(**town, **mill, wood=110) == "build_lumber_camp"


def test_farms_feed_the_town_once_the_sheep_are_eaten():
    town = {
        "buildings_seen": frozenset({"lumber_camp", "mill"}), "food": 0, "wood": 80,
        "villager_jobs": {"food": 5, "wood": 6}, "researched": frozenset({"loom"}),
    }
    assert _step(villagers=11, **town) != "build_farm"  # There are sheep.
    forest = frozenset({"tree", "villager"})
    assert _step(villagers=11, visible_classes=forest, **town) != "build_farm"  # Not known.
    sheep = frozenset({"sheep"})
    assert _step(villagers=11, visible_classes=forest, home_food=sheep, **town) != "build_farm"
    eaten = {"visible_classes": forest, "home_food": frozenset()}
    assert _step(villagers=11, **eaten, **town) == "build_farm"
    assert _step(villagers=15, **town) == "build_farm"


def test_spare_wood_becomes_farms_before_the_berries_end():
    fed = {
        "villagers": 17, "population_cap": 25, "food": 40, "wood": 250,
        "villager_jobs": {"food": 11, "wood": 6}, "home_food": frozenset({"berry_bush"}),
        "buildings_seen": frozenset({"lumber_camp", "mill"}), "pending_villagers": 1,
        "pending_population": 1, "researched": frozenset({"loom"}),
    }
    assert _step(**fed) == "build_farm"
    assert _step(**{**fed, "wood": 80}) != "build_farm"
    enough = {**fed, "villager_jobs": {"food": 14, "wood": 3}}
    assert _step(**enough, building_counts={"farm": 8}) != "build_farm"
    assert opening_allocation(_state(**fed, building_counts={"farm": 2})).targets["food"] == 11


def test_farms_come_when_the_food_at_home_is_out_of_reach():
    lost = {
        "villagers": 11, "population_cap": 25, "wood": 300, "food": 40,
        "villager_jobs": {"food": 0, "wood": 11}, "home_food": frozenset({"berry_bush"}),
        "buildings_seen": frozenset({"lumber_camp", "mill"}), "pending_villagers": 1,
        "pending_population": 1,
    }
    assert _step(**lost, idle_present=True, idle_count=1) == "build_farm"
    assert _step(**lost) == "build_farm"
    no_mill = {**lost, "buildings_seen": frozenset({"lumber_camp"})}
    assert _step(**no_mill) == "build_mill"
    fed = {**lost, "villager_jobs": {"food": 6, "wood": 5}}
    assert _step(**{**fed, "food": 60}) != "build_farm"
    assert _step(**fed) == "build_farm"  # No villager can be paid, and 300 wood lie there.


def test_loom_never_costs_a_villager():
    camp = {"buildings_seen": frozenset({"lumber_camp", "mill"}), "wood": 0}
    jobs = {"villager_jobs": {"food": 18, "wood": 10}}
    assert _step(villagers=9, food=0, **camp) != "research_loom"
    assert _step(villagers=13, food=60, **camp) == "queue_villager"
    assert _step(villagers=13, food=20, **camp) == "research_loom"
    assert _step(villagers=28, food=300, **camp, **jobs) == "research_loom"


def test_feudal_comes_at_twenty_villagers_or_more():
    town = {
        "buildings_seen": frozenset({"lumber_camp", "mill"}), "food": 510, "wood": 200,
        "gold": 0, "villager_jobs": {"food": 11, "wood": 9},
    }
    assert _step(villagers=20, **town) == "advance_to_feudal"
    assert _step(villagers=15, **town) == "queue_villager"
    # While 500 food are saved the Town Center goes on: it once stood still for 5 minutes.
    assert _step(villagers=22, **{**town, "food": 200, "population_cap": 35}) == "queue_villager"
    assert _step(villagers=22, **{**town, "food": 450, "population_cap": 35}) != "queue_villager"
    assert _step(villagers=25, **{**town, "food": 200, "population_cap": 35}) != "queue_villager"
    paid = {
        **town, "age_up_paid": frozenset({"feudal_age"}), "food": 100, "population_cap": 35,
    }
    assert _step(villagers=22, **paid) == "build_barracks"  # The archery range waits for it.
    assert _step(villagers=22, **paid, pending_buildings=frozenset({"barracks"})) == "build_farm"


def test_the_last_wood_before_the_town_is_full_goes_into_a_house():
    town = {
        "villagers": 17, "population": 18, "population_cap": 20, "food": 30, "gold": 0,
        "villager_jobs": {"food": 2, "wood": 15}, "buildings_seen": frozenset({"lumber_camp", "mill"}),
    }
    assert _step(**town, wood=70) == "build_house"
    coming = frozenset({"build_house"})
    assert _step(**town, wood=70, suppressed_actions=coming) == "build_farm"
    assert _step(**{**town, "population_cap": 30}, wood=70) == "build_farm"
    assert _step(**town, wood=20) != "build_farm"


def test_the_first_villagers_gather_before_more_are_trained():
    start = {"villagers": 3, "population": 4, "population_cap": 5, "food": 100, "home_food": frozenset({"sheep"})}
    assert _step(**start, idle_present=True, idle_count=2, visible_classes=frozenset({"sheep", "town_center"})) == "assign_food"


def test_the_order_ends_with_the_dark_age_or_a_failed_opening():
    assert opening_runs(_state(), 60)
    feudal = _state(age="Feudal Age")
    assert opening_runs(feudal, 20 * 60) and not opening_runs(feudal, 33 * 60)
    paid = _state(age="Feudal Age", age_up_paid=frozenset({"castle_age"}))
    assert opening_runs(paid, 60) and not opening_runs(_state(age="Castle Age"), 60)
    assert opening_runs(_state(under_attack=True), 60)  # Defence comes first by itself.
    assert not opening_runs(_state(), 20 * 60)


@pytest.mark.parametrize("age", ["Dark Age", "Feudal Age"])
def test_everybody_has_a_place(age):
    for town in range(1, 40):
        targets = opening_allocation(_state(villagers=town, age=age)).targets
        assert sum(targets.values()) == town and min(targets.values()) >= 0


def test_food_for_the_feudal_age_and_farms_for_the_castle_age():
    assert opening_allocation(_state(villagers=18)).targets["food"] == 9
    assert opening_allocation(_state(villagers=24)).targets["food"] == 13
    feudal = opening_allocation(_state(villagers=30, age="Feudal Age")).targets
    assert (feudal["food"], feudal["gold"]) == (15, 3)


def test_gold_for_the_castle_age_is_mined_while_feudal_is_researched():
    paid = {"villagers": 22, "age_up_paid": frozenset({"feudal_age"})}
    assert opening_allocation(_state(villagers=22, gold=50)).targets["gold"] == 0
    assert opening_allocation(_state(**paid, gold=50)).targets["gold"] == 3
    assert opening_allocation(_state(**paid, gold=130)).targets["gold"] == 2
    assert opening_allocation(_state(**paid, gold=200)).targets["gold"] == 0
    town = {
        **paid, "gold": 50, "food": 20, "wood": 130, "population_cap": 35,
        "buildings_seen": frozenset({"lumber_camp", "mill"}), "idle_present": True,
        "idle_count": 1, "villager_jobs": {"food": 11, "wood": 10, "gold": 0},
    }
    assert _step(**town) == "send_crowd_gold"  # The minimap shows the mine.
    assert _step(**{**town, "wood": 60}) != "send_crowd_gold"  # No wood for its camp.
    mine = {**town, "visible_classes": frozenset({"gold_mine", "villager"})}
    assert _step(**mine) in {"assign_gold", "build_mining_camp"}
    assert _step(**{**town, "age_up_paid": frozenset()}) != "send_crowd_gold"


def _played(villagers_at_5, villagers_at_10):
    events = [{"event": "game_clock", "seconds": s, "at": float(s)} for s in range(0, 601, 60)]
    counts = ((299, villagers_at_5), (599, villagers_at_10))
    return events + [{"event": "ocr_readings", "villagers": n, "at": t} for t, n in counts]


def test_the_live_check_judges_the_town_s_growth():
    assert _opening(_played(9, 17)) == (False, "9 villagers at minute 5, 17 villagers at minute 10")
    assert _opening(_played(13, 21))[0]
    late = [{"event": "game_clock", "seconds": 900, "at": 1.0}]
    assert _opening(late) is None


_FEUDAL = {
    "age": "Feudal Age", "villagers": 24, "population_cap": 45,
    "buildings_seen": frozenset({"lumber_camp", "mill", "barracks", "farm"}),
    "building_counts": {"farm": 6}, "gold": 60,
    "villager_jobs": {"food": 13, "wood": 8, "gold": 3, "stone": 0},
    "pending_villagers": 1, "pending_population": 1,
    "researched": frozenset({"horse_collar", "double_bit_axe"}),
    "visible_classes": frozenset({"tree", "villager", "town_center"}),
}


def test_the_feudal_age_grows_and_makes_ready_for_the_castle_age():
    two = {"research_purchases": frozenset({"double_bit_axe", "horse_collar"})}
    town = {**_FEUDAL, "population": 28, "building_counts": {"farm": 6, "lumber_camp": 1}}
    assert _step(**{**town, "pending_villagers": 0}, food=60, wood=0) == "queue_villager"
    assert _guard_step(**{**town, "pending_villagers": 2, "researched": frozenset()}, food=150, wood=300) == "research_double_bit_axe"
    assert _guard_step(**town, **two, food=0, wood=400) == "build_archery_range"
    no_barracks = {**town, "buildings_seen": _FEUDAL["buildings_seen"] - {"barracks"}}
    assert _guard_step(**no_barracks, **two, food=0, wood=400) == "build_barracks"
    # Farms leave the wood for the archery range once enough have food, and not before.
    assert _guard_step(**town, **two, food=0, wood=120) != "build_farm"
    few = {**town, "villager_jobs": {"food": 6, "wood": 15, "gold": 3, "stone": 0}}
    assert _guard_step(**few, **two, food=0, wood=120) == "build_farm"
    market = _FEUDAL["buildings_seen"] | {"archery_range"}
    assert _guard_step(**{**town, "buildings_seen": market}, **two, food=0, wood=400) == "build_blacksmith"
    ready = {**town, "gold": 200, "buildings_seen": market | {"blacksmith"}}
    assert _guard_step(**ready, **two, food=800, wood=0) == "advance_to_castle"


def _guard_step(clock=None, **change):
    state = _state(**{**_TOWN, **change})
    order = opening_order(state, feasible_candidates(state), clock)
    return order.id if order else None


def test_four_spearmen_come_first_in_the_feudal_age():
    """Three raids from 14:20 met three spearmen, with 300 food in the bank (24 December)."""
    town = {**_FEUDAL, "food": 200, "wood": 100, "pending_villagers": 2, "pending_population": 2}
    assert _guard_step(**town, population=24) == "train_spearman"
    assert _guard_step(**town, population=24, walls_drawn=1) == "train_spearman"
    assert _guard_step(**town, population=28) != "train_spearman"


def test_gold_in_the_bank_calls_for_the_archery_range_before_farms():
    """360 gold lay unused behind walls when both enemies' archers came (24 December)."""
    town = {
        **_FEUDAL, "villagers": 30, "population": 36, "population_cap": 50, "food": 90, "gold": 270,
        "walls_drawn": 1, "stone": 0, "pending_villagers": 2, "pending_population": 2,
        "villager_jobs": {"food": 8, "wood": 9, "gold": 5, "stone": 0},
    }
    assert _guard_step(**town, wood=120) not in {"build_farm", "build_mining_camp"}
    assert _guard_step(**town, wood=180) == "build_archery_range"
    ranged = {**town, "buildings_seen": town["buildings_seen"] | {"archery_range"}}
    assert _guard_step(**ranged, wood=100) == "train_archer"
    assert _guard_step(**{**ranged, "gold": 200, "food": 200}, wood=100) == "train_skirmisher"


def test_spare_wood_and_gold_make_archers_while_food_is_gathered():
    saving = {
        **_FEUDAL, "villagers": 31, "population": 52, "population_cap": 65, "food": 700,
        "buildings_seen": _FEUDAL["buildings_seen"] | {"archery_range", "blacksmith"},
        "walls_drawn": 3, "stone": 190,
    }
    assert _guard_step(**{**saving, "gold": 400}, wood=610) == "train_archer"
    assert _guard_step(**{**saving, "gold": 210}, wood=610) != "train_archer"  # The age needs it.
    assert _guard_step(**{**saving, "food": 800, "gold": 400}, wood=610) == "advance_to_castle"


def test_spare_wood_buys_a_market_when_food_is_missing_for_the_castle_age():
    saving = {
        **_FEUDAL, "villagers": 31, "population": 52, "population_cap": 65, "food": 430,
        "buildings_seen": _FEUDAL["buildings_seen"] | {"archery_range", "blacksmith"},
        "walls_drawn": 3, "stone": 190, "gold": 330,
    }
    assert _guard_step(**saving, wood=360) == "build_market"
    assert _guard_step(**saving, wood=200) != "build_market"
    assert _guard_step(**{**saving, "food": 700}, wood=360) != "build_market"


def test_a_crowd_without_work_does_not_all_go_to_the_mine():
    from gameplay_agent.policy.opening import _too_many_for_gold

    town = {**_TOWN, **_FEUDAL, "idle_present": True}
    jobs = {"food": 3, "wood": 10, "gold": 1, "stone": 0}
    assert _too_many_for_gold(_state(**{**town, "villager_jobs": jobs, "idle_count": 10}))
    assert not _too_many_for_gold(_state(**{**town, "villager_jobs": jobs, "idle_count": 2}))


def test_the_castle_age_comes_before_soldiers():
    """28 soldiers of the Feudal Age lost to the first raid, and had cost that age."""
    rich = {
        **_FEUDAL, "gold": 100, "food": 700, "wood": 300, "population": 27,
        "buildings_seen": _FEUDAL["buildings_seen"] | {"blacksmith", "market"},
        "pending_villagers": 2, "pending_population": 2,
    }
    assert not (_guard_step(**rich) or "").startswith("train_")
    assert _guard_step(**{**rich, "researched": frozenset()}, clock=20 * 60, stone=225, walls_drawn=1) == "research_double_bit_axe"
    assert _guard_step(**rich, clock=20 * 60, stone=225) != "build_tower"  # The walls take it.
    assert _guard_step(**rich, clock=20 * 60, stone=0) == "build_archery_range"  # The raids are archers.
    assert not (_guard_step(**rich, under_attack=True) or "").startswith("train_")
    grown = {**rich, "villagers": 32, "population": 34, "pending_villagers": 0, "pending_population": 0}
    assert _guard_step(**grown) != "queue_villager"
    assert _guard_step(**{**grown, "gold": 200, "food": 800}) == "advance_to_castle"
    paid = {**rich, "age_up_paid": frozenset({"feudal_age", "castle_age"})}
    no_barracks = {**paid, "buildings_seen": rich["buildings_seen"] - {"barracks"}}
    assert _guard_step(**no_barracks) == "build_barracks"


def test_what_the_castle_age_leaves_over_makes_soldiers():
    waiting = {
        **_FEUDAL, "villagers": 36, "population": 38, "wood": 40, "stone": 0,
        "pending_villagers": 2, "pending_population": 2,
    }
    assert _guard_step(**{**waiting, "food": 995, "gold": 430, "population_cap": 60}) == "train_militia"
    assert _guard_step(**{**waiting, "food": 850, "gold": 430}) != "train_militia"
    assert _guard_step(**{**waiting, "food": 995, "gold": 210}) != "train_militia"


def test_an_age_nearly_paid_comes_before_soldiers_even_late():
    ready = {
        **_FEUDAL, "villagers": 36, "population": 38, "population_cap": 60, "stone": 0,
        "buildings_seen": _FEUDAL["buildings_seen"] | {"blacksmith"},
        "pending_buildings": frozenset({"archery_range"}), "wood": 200, "gold": 220,
        "pending_villagers": 2, "pending_population": 2,
    }
    assert not (_guard_step(**ready, food=700, clock=20 * 60) or "").startswith("train_")
    assert _guard_step(**ready, food=400, clock=20 * 60) == "train_spearman"


def test_spare_food_makes_militia_while_wood_is_short():
    poor = {**_FEUDAL, "clock": 20 * 60, "gold": 60, "wood": 10, "stone": 0, "pending_villagers": 2, "pending_population": 2}
    assert _guard_step(**poor, food=300, population=30) == "train_militia"
    assert _guard_step(**poor, food=200, population=30) != "train_militia"


def test_the_guard_grows_while_the_castle_age_is_researched():
    paid = {
        **_FEUDAL, "population_cap": 60,
        "age_up_paid": frozenset({"feudal_age", "castle_age"}), "food": 300,
        "wood": 300, "pending_villagers": 0, "pending_population": 0,
    }
    assert _guard_step(**paid, stone=0, population=38) == "build_archery_range"
    paid["buildings_seen"] = _FEUDAL["buildings_seen"] | {"archery_range"}
    assert _guard_step(**paid, stone=0, population=38) == "train_skirmisher"


@pytest.mark.parametrize(("gold", "miners"), [(60, 3), (300, 2), (500, 0)])
def test_fewer_mine_the_more_gold_lies_in_the_bank(gold, miners):
    state = _state(**{**_FEUDAL, "villagers": 30, "gold": gold})
    assert opening_allocation(state).targets["gold"] == miners


def test_the_archery_range_comes_before_spearmen():
    """Ten spearmen were shot one by one by 16 archers while 490 gold lay unused."""
    town = {
        **_FEUDAL, "clock": 20 * 60, "gold": 300, "food": 60, "wood": 300, "pending_villagers": 1,
        "pending_population": 1, "population_cap": 60,
    }
    assert _guard_step(**town, stone=0, population=29) == "build_archery_range"  # For the Castle Age.
    ready = {**town, "buildings_seen": town["buildings_seen"] | {"blacksmith", "market"}}
    assert _guard_step(**ready, stone=0, population=29) == "build_archery_range"
    assert _guard_step(**town, stone=0, population=29) == "build_archery_range"
    saving = _guard_step(**{**town, "wood": 120}, stone=0, population=29)
    assert saving not in {"train_spearman", "research_double_bit_axe", "build_farm"}
    ranged = {
        **town, "buildings_seen": _FEUDAL["buildings_seen"] | {"archery_range", "blacksmith"},
        "building_counts": {"archery_range": 2},
    }
    assert _guard_step(**ranged, stone=0, population=29) == "train_skirmisher"
    assert _guard_step(**{**ranged, "wood": 30}, stone=0, population=29) == "train_archer"


def test_farms_come_before_buildings_while_food_is_short():
    jobs = {"food": 7, "wood": 14, "gold": 3, "stone": 0}
    done = frozenset({"double_bit_axe", "horse_collar"})
    town = {**_FEUDAL, "villager_jobs": jobs, "research_purchases": done}
    assert _step(**town, food=0, wood=400) == "build_farm"


def _errand(**change):
    points = GatherPoints("food", "food", 0.0)
    facts = {
        **_TOWN, "villagers": 6, "villager_jobs": {"food": 5, "wood": 0}, "pending_villagers": 1,
        "visible_classes": frozenset({"sheep", "tree", "villager", "town_center"}),
        "gather_points": points, "captured_at": 30.0, **change,
    }
    state = _state(**facts)
    errand = opening_errand(replace(state, allocation=opening_allocation(state)))
    return errand.id if errand else None


def test_the_gather_point_moves_with_the_first_villager_of_the_next_block():
    assert _errand(gather_points=GatherPoints()) == "set_gather_points"
    assert _errand(villagers=7, villager_jobs={"food": 6, "wood": 0}) == "set_gather_points"
    assert _errand(villagers=6) != "set_gather_points"


def test_the_gather_point_is_tried_again_once_food_shows():
    lost = {"gather_points": GatherPoints("food", None, 0.0), "villagers": 5}
    hidden = frozenset({"herd_sheep"})
    assert _errand(**lost, home_food=frozenset(), suppressed_actions=hidden) is None
    assert _errand(**lost, home_food=frozenset({"sheep"})) == "set_gather_points"
    soon = {**lost, "captured_at": 10.0}
    assert _errand(**soon, home_food=frozenset({"sheep"}), suppressed_actions=hidden) is None


def test_the_gather_point_rests_after_two_tries_without_a_target():
    def tried(misses, seconds):
        points = GatherPoints("food", None, 0.0, misses=misses)
        hidden = frozenset({"herd_sheep"})
        return _errand(
            gather_points=points, villagers=5, home_food=frozenset({"sheep"}),
            captured_at=seconds, suppressed_actions=hidden,
        )

    assert tried(1, 30.0) == "set_gather_points"
    assert tried(2, 80.0) is None and tried(2, 95.0) == "set_gather_points"
    assert tried(3, 170.0) is None and tried(3, 185.0) == "set_gather_points"
    assert tried(9, 245.0) == "set_gather_points"
    # Another resource is wanted now: that one wasn't tried.
    town = {"villagers": 7, "villager_jobs": {"food": 6, "wood": 0}}
    assert _errand(**town, gather_points=GatherPoints("food", None, 0.0, misses=5)) == "set_gather_points"


def test_food_at_home_is_a_job_wherever_the_view_is():
    def possible(**change):
        state = _state(idle_present=True, idle_count=1, visible_classes=frozenset({"tree"}), **change)
        return "assign_food" in {c.id for c in feasible_candidates(state)}

    assert possible(home_food=frozenset({"cow"}))
    assert not possible() and not possible(home_food=frozenset())


def test_food_at_home_is_eaten_after_several_empty_looks():
    from gameplay_agent.home_food import HomeFood

    def look(*classes, at=(960, 500)):
        look.n += 1
        things = [{"class": c, "center": at} for c in classes]
        food.look(things, (1920, 1080), look.n, look.n * 5.0)
        return food.kinds

    look.n = 0
    food = HomeFood()
    assert look("tree") is None  # The forest tells nothing about the Town Center.
    assert look("town_center", "sheep") == {"sheep"}
    assert look("tree") == {"sheep"}
    assert look("town_center", at=(1800, 500)) == {"sheep"}  # Half of its food is outside.
    assert look("town_center") == look("town_center") == {"sheep"}
    assert look("town_center") == frozenset()
    assert look("town_center", "berry_bush") == {"berry_bush"}


def test_sheep_are_brought_while_a_villager_is_trained():
    assert _errand() == "herd_sheep"
    assert _errand(pending_villagers=0) is None  # The Town Center comes first.
    assert _errand(suppressed_actions=frozenset({"herd_sheep"})) is None
    assert _errand(age="Feudal Age") != "herd_sheep"


def test_sheep_out_of_view_are_fetched_between_two_villagers():
    near = {"suppressed_actions": frozenset({"herd_sheep"})}
    assert _errand(**near, far_sheep=True) == "fetch_sheep"
    assert _errand(far_sheep=True) == "herd_sheep"  # Those in view first.
    for change in (
        {"under_attack": True}, {"pending_villagers": 0}, {"age": "Feudal Age"},
        {"visible_classes": frozenset({"sheep", "tree"})},
        {"suppressed_actions": frozenset({"herd_sheep", "fetch_sheep"})},
    ):
        assert _errand(**{**near, "far_sheep": True, **change}) != "fetch_sheep"


def test_sheep_that_all_stand_at_home_cost_no_look(monkeypatch, ledger):
    import asyncio

    async def look():
        raise AssertionError("no look is needed")

    monkeypatch.setattr(ex, "_spatial_refresh", look)
    ex.set_detected_entities([
        {"id": n, "class": n, "center": (x, 500), "confidence": 0.9, "bbox": (x - h, 500 - h, x + h, 500 + h)}
        for n, x, h in (("town_center", 960, 150), ("sheep", 1000, 15))
    ])
    assert not asyncio.run(ex._handle_herd_sheep({}, "test")).success


@pytest.mark.parametrize(("panel", "sent"), [("sheep", 1), ("villager", 0), (None, 0)])
def test_far_sheep_go_to_the_foot_of_the_town_center(monkeypatch, ledger, panel, sent):
    import asyncio

    def box(name, cls, x, y, half):
        return {
            "id": name, "class": cls, "center": (x, y), "confidence": 0.9, "camera_revision": 0,
            "bbox": (x - half, y - half, x + half, y + half),
        }

    async def look():
        ledger.selected_unit = panel
        # Reading the panel takes so long that the boxes are too old for a click.
        for entity in ex._detected_entities:
            entity.update(capture_id=1, captured_at=ex.time.monotonic() - 9)
        return True

    async def fresh_view():
        return True

    clicks = []

    async def click(x, y, button):
        clicks.append((x, y, button))

    monkeypatch.setattr(ex, "_mouse_click", click)
    monkeypatch.setattr(ex, "_selection_refresh", look)
    monkeypatch.setattr(ex, "_spatial_refresh", fresh_view)
    monkeypatch.setattr(ex, "PANEL_SETTLE_DELAY", 0.0)
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    ex.set_detected_entities([
        box("tc", "town_center", 960, 500, 150),
        box("near", "sheep", 1000, 660, 15),
        box("far", "sheep", 1500, 500, 15),
    ])
    result = asyncio.run(ex._handle_herd_sheep({}, "test"))
    assert result.success is bool(sent)
    left = [c[:2] for c in clicks if c[2] == "left"]
    orders = [c[:2] for c in clicks if c[2] != "left"]
    assert len(left) == 1 and abs(left[0][0] - 1500) <= 15
    assert len(orders) == sent and all(650 < y < 720 and 810 < x < 960 for x, y in orders)
    assert "herd_sheep" in ex.ledger_policy_state().suppressed_actions


def test_pictures_of_a_group_read_as_a_building_are_a_group(monkeypatch, ledger):
    from tests.test_walls import _panel

    async def pressed(_action):
        ledger.selected_unit = "mill"
        return ex.ActionResult(True, "ok")

    async def capture(_after):
        return _panel(shown[0])

    import asyncio

    monkeypatch.setattr(ex, "execute_action", pressed)
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    ex.set_preview_capture_fn(capture)
    try:
        shown = [3]
        assert asyncio.run(ex._select_all_idle("test")) is None
        shown[0] = 0
        assert asyncio.run(ex._select_all_idle("test")) is not None
    finally:
        ex.set_preview_capture_fn(None)


@pytest.mark.parametrize("read", ["m", "lml", None])
def test_an_unread_group_of_villagers_gets_its_order(monkeypatch, ledger, read):
    async def pressed(_action):
        ledger.selected_unit = read
        return ex.ActionResult(True, "ok")

    monkeypatch.setattr(ex, "execute_action", pressed)
    import asyncio

    assert asyncio.run(ex._select_all_idle("test")) is None
    assert ledger.selected_unit is None and ledger.group_selected
    read = "town_center"
    assert asyncio.run(ex._select_all_idle("test")) is not None


def test_the_player_comes_before_the_opening():
    from types import SimpleNamespace

    from gameplay_agent.loops import act
    from gameplay_agent.policy.advice import PolicyGoal

    state = _state(villagers=4, **{**_TOWN, "population_cap": 5}, buildings_seen=frozenset())
    candidates = feasible_candidates(state)
    goal = PolicyGoal("barracks", "building", "barracks", 10, 0.0)
    request = SimpleNamespace(goals=(goal,))
    plain = act._open_the_game(SimpleNamespace(control=SimpleNamespace(ordered=False)), request, state, candidates)
    ordered = act._open_the_game(SimpleNamespace(control=SimpleNamespace(ordered=True)), request, state, candidates)
    assert plain[2] == "opening" and ordered[2] == "player_order"


def test_the_first_house_comes_before_the_sheep():
    """At 1:20 of a match it was still missing: every villager was at the sheep."""
    start = {"population": 4, "villagers": 3, "idle_present": True, "idle_count": 3}

    def house(**change):
        state = _state(**{**start, "spatial_valid": True, **change})
        return first_house(state, feasible_candidates(state))

    assert house().id == "build_house"
    assert house(idle_count=1) is None
    assert house(population_cap=10) is None
    assert house(pending_buildings=frozenset({"house"})) is None
    assert house(under_attack=True) is None


def test_berries_once_seen_at_home_are_not_forgotten():
    home, size = HomeFood(), (1920, 1080)
    center = {"class": "town_center", "center": (962, 541)}
    home.look([center, {"class": "berry_bush"}], size, 1, 0.0)
    home.look([center, {"class": "sheep"}], size, 2, 1.0)
    assert home.kinds == {"berry_bush", "sheep"}
    for capture in range(3, 7):
        home.look([center], size, capture, capture * 5.0)
    assert home.kinds  # Fifteen seconds without them prove nothing.
    home.look([center], size, 9, 50.0)
    assert home.kinds == frozenset()


def test_the_bushes_are_remembered_from_the_town_center():
    home, size = HomeFood(), (1920, 1080)
    center = {"class": "town_center", "center": (960, 540)}
    home.look([center, {"class": "berry_bush", "bbox": (1000, 40, 1100, 140)}], size, 1, 0.0)
    assert home.bushes == ((40, -500, 140, -400),)
    home.look([center], size, 2, 1.0)
    assert home.bushes


def test_villagers_unread_for_a_moment_are_still_known(ledger, monkeypatch):
    monkeypatch.setattr(ex, "_now", lambda: now[0])
    now = [100.0]
    ledger.villagers, ledger.last_known_villagers, ledger.villagers_read_at = None, 24, 95.0
    assert ex.ledger_policy_state().villagers == 24
    now[0] = 111.0
    assert ex.ledger_policy_state().villagers is None


def test_the_next_lumber_camp_is_saved_for():
    done = frozenset({"double_bit_axe", "horse_collar"})
    jobs = {"food": 10, "wood": 11, "gold": 3, "stone": 0}
    town = {
        **_FEUDAL, "research_purchases": done, "villager_jobs": jobs, "food": 0,
        "used_up": frozenset({"lumber_camp"}), "building_counts": {"farm": 8, "lumber_camp": 1},
    }
    assert _step(**town, wood=100) == "build_lumber_camp"
    assert _step(**town, wood=70) != "build_farm"


def test_a_second_archery_range_follows_the_first_soldiers():
    """One range never stood still and made 26 skirmishers in ten minutes."""
    town = {
        **_FEUDAL, "food": 300, "gold": 60, "stone": 0, "population_cap": 60, "villagers": 34,
        "pending_villagers": 2, "pending_population": 2,
        "buildings_seen": _FEUDAL["buildings_seen"] | {"archery_range", "blacksmith"},
    }
    one = {"building_counts": {"archery_range": 1}, "population": 42}
    assert _guard_step(**{**town, **one}, clock=18 * 60, wood=200) == "build_archery_range"
    assert _guard_step(**{**town, **one}, clock=18 * 60, wood=60) == "train_skirmisher"
    queued = {**town, "pending_population": 5}
    assert _guard_step(**{**queued, **one}, clock=18 * 60, wood=100) != "train_skirmisher"
    two = {**one, "building_counts": {"archery_range": 2}}
    assert _guard_step(**{**town, **two}, clock=18 * 60, wood=200) == "train_skirmisher"


def test_idle_villagers_farm_once_there_are_more_cutters_than_farmers():
    from gameplay_agent.policy.candidates import too_few_farmers

    many = {"food": 7, "wood": 31, "gold": 3}
    assert too_few_farmers(_state(age="Feudal Age", villager_jobs=many))
    assert not too_few_farmers(_state(age="Dark Age", villager_jobs=many))
    assert not too_few_farmers(_state(age="Feudal Age", villager_jobs={"food": 15, "wood": 14}))
    assert not too_few_farmers(_state(age="Feudal Age", villager_jobs={"food": 5, "wood": 9}))


def test_the_next_lumber_camp_comes_before_the_collar_and_the_barracks():
    from gameplay_agent.policy.opening import _WAIT_FOR_CAMP, _feudal_steps

    due = _state(
        age="Feudal Age", villagers=28, population=28, population_cap=40, wood=90, food=300,
        villager_jobs={"food": 10, "wood": 10}, used_up=frozenset({"lumber_camp"}),
        buildings_seen=frozenset({"lumber_camp", "mill"}),
    )
    steps = _feudal_steps(due, frozenset(), late=True)
    assert "build_lumber_camp" in steps and not _WAIT_FOR_CAMP & set(steps)


def test_a_camp_that_is_due_holds_nothing_back_once_its_wood_is_there():
    from gameplay_agent.policy.opening import _feudal_steps

    rich = _state(
        age="Feudal Age", villagers=40, population=40, population_cap=50, wood=500, food=1000,
        gold=300, stone=0, villager_jobs={"food": 16, "wood": 16}, used_up=frozenset({"lumber_camp"}),
        buildings_seen=frozenset({"lumber_camp", "mill"}),
    )
    steps = _feudal_steps(rich, frozenset({"build_lumber_camp"}), late=True)
    assert "build_barracks" in steps
    assert steps.index("build_lumber_camp") < steps.index("build_barracks")


def test_the_second_lumber_camp_comes_once_the_feudal_age_is_paid():
    from gameplay_agent.policy.opening import _steps

    def steps(wood, **change):
        state = _state(
            villagers=25, population=26, population_cap=35, wood=wood, food=100,
            villager_jobs={"food": 8, "wood": 16}, used_up=frozenset({"lumber_camp"}),
            buildings_seen=frozenset({"lumber_camp", "mill"}), **change,
        )
        return _steps(state, frozenset({"build_lumber_camp"}))

    paid = {"age_up_paid": frozenset({"feudal_age"})}
    assert steps(120, **paid)[0] == "build_lumber_camp"
    assert "build_barracks" not in steps(80, **paid)


def test_new_villagers_cut_wood_while_only_wood_holds_the_castle_age():
    from gameplay_agent.policy.opening import opening_allocation

    town = {"age": "Feudal Age", "villagers": 32, "building_counts": {"farm": 9}, "gold": 90}
    saving = opening_allocation(_state(**town, food=550, wood=40)).targets
    hungry = opening_allocation(_state(**town, food=150, wood=40)).targets
    assert saving["food"] == 9 and saving["wood"] == 20
    assert hungry["food"] > saving["food"]


def test_with_food_in_the_bank_wood_goes_to_the_castle_buildings_not_to_farms():
    """Thirteen farms were laid from 497 to 830 food while no barracks stood (match QQ)."""
    from gameplay_agent.policy.opening import _feudal_steps

    def steps(**change):
        town = {
            "age": "Feudal Age", "villagers": 41, "population": 41, "population_cap": 55,
            "wood": 126, "food": 537, "gold": 400, "villager_jobs": {"food": 10, "wood": 21, "gold": 5},
            "stone": 0, "buildings_seen": frozenset({"lumber_camp", "mill"}),
        }
        possible = frozenset({"build_farm", "build_barracks"})
        return _feudal_steps(_state(**{**town, **change}), possible, late=True)

    assert "build_farm" not in steps(wood=322)
    assert "build_barracks" in steps(wood=322)
    assert "build_farm" in steps(wood=322, food=150)


def test_with_much_food_the_market_and_the_blacksmith_come_first():
    """965 food and 260 gold waited for the wood of a barracks and a range (match SS)."""
    from gameplay_agent.policy.opening import _feudal_steps

    def steps(**change):
        town = {
            "age": "Feudal Age", "villagers": 41, "population": 41, "population_cap": 55,
            "wood": 180, "food": 965, "gold": 260, "walls_drawn": 1,
            "villager_jobs": {"food": 10, "wood": 14, "gold": 3},
            "buildings_seen": frozenset({"lumber_camp", "mill"}),
        }
        possible = frozenset({"build_market", "build_barracks", "build_blacksmith"})
        return _feudal_steps(_state(**{**town, **change}), possible, late=True)

    order = steps()
    assert "build_market" in order and "build_blacksmith" in order
    assert "build_barracks" not in order
    assert not any(step.startswith("train_") for step in steps(under_attack=True, food=700))
    order = steps(food=450)
    assert order.index("build_barracks") < order.index("build_archery_range")
    assert "build_market" not in order[: order.index("build_barracks")]


def test_the_price_of_the_castle_age_is_not_sold():
    from gameplay_agent.policy.market import kept_stock

    town = _state(age="Feudal Age", food=940, gold=280, wood=40)
    kept = kept_stock(town)
    assert kept["food"] == 800 and kept["gold"] == 200


def test_after_a_raid_wood_gets_its_share_before_farms_and_gold():
    raided = _state(**{
        **_FEUDAL, "villagers": 18, "wood": 25, "gold": 37, "food": 190,
        "building_counts": {"farm": 12}, "villager_jobs": {"food": 11, "wood": 1, "gold": 6},
    })
    assert opening_allocation(raided).targets["wood"] >= 5
    assert _lacking(raided) == "wood"
    rich = replace(raided, wood=300)
    assert _lacking(rich) != "wood" or opening_allocation(rich).targets["food"] <= 11


def test_the_first_wood_after_the_feudal_age_is_paid_buys_the_barracks():
    town = {
        "villagers": 23, "population": 24, "population_cap": 35, "food": 300, "wood": 112,
        "gold": 100, "age_up_paid": frozenset({"feudal_age"}),
        "buildings_seen": frozenset({"lumber_camp", "mill", "house"}),
        "villager_jobs": {"food": 13, "wood": 10, "gold": 0}, "building_counts": {"farm": 8},
        "visible_classes": frozenset({"gold_mine", "villager", "tree"}),
    }
    assert _step(**town) not in {"build_farm", "build_mining_camp", "reassign_to_gold"}
    assert _step(**{**town, "wood": 180}) == "build_barracks"
    just_paid = {**town, "food": 6, "villager_jobs": {"food": 9, "wood": 13, "gold": 0}}
    assert _step(**just_paid) != "build_farm"


def test_without_the_ring_the_town_grows_on(monkeypatch):
    from gameplay_agent.policy.crowd import walls_order

    state = _state(
        age="Feudal Age", villagers=36, population=45, population_cap=60, food=450, wood=300,
        stone=200, buildings_seen=frozenset({"barracks", "archery_range", "blacksmith"}),
        villager_jobs={"food": 16, "wood": 14, "gold": 3},
    )
    monkeypatch.setenv("AOE2_WALLS", "on")
    assert walls_order(state) is not None
    walled = replace(state, walls_drawn=1)
    assert "queue_villager" not in _feudal_steps(walled, {})
    monkeypatch.setenv("AOE2_WALLS", "off")
    assert walls_order(state) is None
    steps = _feudal_steps(state, {})
    assert steps[:2] == ["advance_to_castle", "queue_villager"]
    assert "queue_villager" not in _feudal_steps(replace(state, villagers=41), {})


def test_miners_nobody_needs_go_where_most_are_missing():
    """940 gold lay there while the archery range waited for wood (24 December)."""
    rich = _state(
        age="Feudal Age", villagers=32, population=43, population_cap=60, food=220, wood=75,
        gold=670, stone=0, walls_drawn=1, buildings_seen=frozenset({"barracks"}),
        villager_jobs={"food": 14, "wood": 6, "gold": 6},
    )
    assert _feudal_steps(rich, {})[1] == "reassign_to_wood"
    no_farm_free = replace(rich, villagers=42, villager_jobs={"food": 10, "wood": 13, "gold": 11})
    assert _feudal_steps(no_farm_free, {"reassign_to_wood"})[1] == "reassign_to_wood"
    few = replace(rich, gold=100, villager_jobs={"food": 14, "wood": 12, "gold": 3})
    assert "reassign_to_wood" not in _feudal_steps(few, {})[:3]


def test_the_town_grows_until_the_castle_age_is_near():
    """32 villagers at 15:50 with 56 food, and still 32 at 25:00 (24 December)."""
    def trains(**change):
        state = _state(**{**dict(
            age="Feudal Age", population=43, population_cap=60, food=60, wood=60, gold=200,
            villagers=33, walls_drawn=1,
            buildings_seen=frozenset({"barracks", "archery_range", "blacksmith"}),
            villager_jobs={"food": 16, "wood": 13, "gold": 3},
        ), **change})
        return "queue_villager" in _feudal_steps(state, {})

    assert trains()
    assert not trains(food=450)
    assert not trains(villagers=42)
    # Food was saved for two minutes before its buildings were even paid (25 December).
    assert trains(food=450, buildings_seen=frozenset({"barracks", "archery_range"}))


def test_a_small_raid_does_not_eat_the_food_for_villagers():
    """Fourteen spearmen in six minutes, and 28 villagers throughout (24 December)."""
    from gameplay_agent.policy.fallback import soldiers_first

    def first(**change):
        state = _state(**{**dict(
            age="Feudal Age", population=35, population_cap=50, food=60, wood=100, villagers=28,
            under_attack=True, buildings_seen=frozenset({"barracks"}),
        ), **change})
        order = soldiers_first(feasible_candidates(state), state)
        return order.id if order else None

    assert first() is None
    assert first(population=31) == "train_spearman"  # Three soldiers are too few.
    assert first(food=200) == "train_spearman"
    assert first(pending_villagers=1, pending_population=1) == "train_spearman"


def test_berries_count_once_the_map_has_them():
    """A tree read as a bush in one look had the mill built at 2:12, far from the berries."""
    from gameplay_agent.policy.opening import _berries
    from gameplay_agent.policy.state import PolicyState

    seen = frozenset({"berry_bush"})
    assert not _berries(PolicyState(visible_classes=seen, home_food=seen, berries_on_map=False))
    assert _berries(PolicyState(berries_on_map=True))
    assert _berries(PolicyState(visible_classes=seen))  # Without a map the look has to do.


def test_no_soldiers_eat_the_age_while_the_stone_for_the_ring_lies_ready(monkeypatch):
    """Militia took 180 gold from 14:30 on, before the ring was even due (25 December)."""
    monkeypatch.setenv("AOE2_WALLS", "on")
    town = _state(
        age="Feudal Age", villagers=27, population=31, population_cap=45, food=300, wood=60,
        gold=90, stone=200, buildings_seen=frozenset({"barracks", "lumber_camp", "mill"}),
        villager_jobs={"food": 12, "wood": 11, "gold": 3},
    )
    assert "train_militia" not in _feudal_steps(town, {}, late=True)
    assert "train_militia" in _feudal_steps(replace(town, under_attack=True), {}, late=True)


def test_the_axe_comes_before_the_buildings_that_wait_for_wood():
    """It waited from 13:00 to 19:58 with 600 food in the bank (25 December)."""
    town = _state(
        age="Feudal Age", villagers=28, population=31, population_cap=45, food=560, wood=60,
        gold=90, stone=200, buildings_seen=frozenset({"barracks", "lumber_camp", "mill"}),
        villager_jobs={"food": 12, "wood": 11, "gold": 3},
    )
    axe = "research_double_bit_axe"
    assert _feudal_steps(town, {axe})[1] == axe
    assert axe not in _feudal_steps(replace(town, villager_jobs={"food": 20, "wood": 4}), {axe})[:2]
