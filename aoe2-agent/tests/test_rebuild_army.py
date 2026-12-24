"""After a lost battle every military building trains again at once.

On 22 December 88 soldiers took three minutes to replace, one kind at a time, with 4,000
food and 18,000 wood banked.
"""

from __future__ import annotations

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.live_tests import _rebuild
from gameplay_agent.policy.catalog import UNITS
from gameplay_agent.policy.rebuild import rebuild_order, rebuild_plan
from gameplay_agent.policy.state import PolicyState

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401
from tests.test_quick_actions import _Town

_ALL = frozenset({"barracks", "archery_range", "stable", "town_center"})


def _state(**change):
    facts = {
        "age": "Imperial Age", "villagers": 70, "population": 100, "population_cap": 200,
        "food": 4000, "wood": 18000, "gold": 60, "buildings_seen": _ALL,
        "building_counts": {"barracks": 2, "archery_range": 2, "stable": 2},
    }
    return PolicyState(**{**facts, **change})


def test_the_barracks_train_militia_while_wood_is_short():
    state = _state(
        age="Castle Age", food=780, wood=17, gold=409, population=35, population_cap=45,
        under_attack=True, buildings_seen=frozenset({"barracks"}), building_counts={"barracks": 1},
    )
    assert dict(rebuild_plan(state)) == {"militia": 5}


def _spent(plan, kind):
    return sum(dict(UNITS[unit].cost).get(kind, 0) * count for unit, count in plan)


def test_every_building_gets_soldiers_that_the_bank_can_pay():
    plan = dict(rebuild_plan(_state()))
    assert set(plan) == {"scout_cavalry", "skirmisher", "spearman"}  # No gold for others.
    assert sum(plan.values()) >= 20
    rich = dict(rebuild_plan(_state(gold=6000)))
    assert {"knight", "archer"} <= set(rich)


@pytest.mark.parametrize("food", [300, 700, 1500, 9000])
@pytest.mark.parametrize("gold", [0, 400, 9000])
def test_the_round_never_costs_more_than_there_is(food, gold):
    state = _state(food=food, gold=gold, wood=900, under_attack=True)
    plan = rebuild_plan(state)
    for kind in ("food", "wood", "gold"):
        assert _spent(plan, kind) <= getattr(state, kind)


@pytest.mark.parametrize(
    ("population", "cap", "pending", "most"),
    [(200, 200, 0, 0), (100, 100, 0, 0), (150, 160, 0, 10), (190, 200, 5, 0), (180, 200, 8, 12)],
)
def test_no_more_than_the_population_limit_of_now(population, cap, pending, most):
    plan = rebuild_plan(
        _state(population=population, population_cap=cap, pending_population=pending)
    )
    assert sum(count for _, count in plan) == most


def test_places_are_kept_for_villagers():
    few = {"villagers": 50, "population": 170}
    assert sum(n for _, n in rebuild_plan(_state(**few))) == 10
    assert sum(n for _, n in rebuild_plan(_state(**few, under_attack=True))) == 24


def test_the_price_of_the_next_age_is_left_alone():
    castle = _state(age="Castle Age", food=1050, wood=300, gold=850, population=115)
    assert rebuild_plan(castle) == ()
    # With 30 soldiers the raids come first.
    assert rebuild_plan(_state(age="Castle Age", food=1200, wood=300, gold=900))
    assert rebuild_plan(_state(age="Castle Age", food=1200, wood=300, gold=900, under_attack=True))


def test_when_no_round_is_due():
    assert rebuild_order(_state())
    assert not rebuild_order(_state(age="Feudal Age"))  # The build order's time.
    assert rebuild_order(_state(age="Feudal Age", under_attack=True))
    assert not rebuild_order(_state(suppressed_actions=frozenset({"rebuild_army"})))
    assert not rebuild_order(_state(buildings_seen=frozenset({"town_center"})))
    assert not rebuild_order(_state(age_known=False))


def test_against_a_countdown_rams_come_first_with_the_whole_bank():
    from gameplay_agent.policy.candidates import feasible_candidates
    from gameplay_agent.policy.rebuild import against_countdown
    from gameplay_agent.wonder import Countdown

    def answer(years=150, **change):
        state = _state(
            countdowns=(Countdown("green", years, 1000.0),), captured_at=1000.0, gold=600, **change
        )
        order = against_countdown(feasible_candidates(state), state)
        return order, dict(rebuild_plan(state))

    order, plan = answer(buildings_seen=_ALL | {"siege_workshop"})
    assert order.id == "rebuild_army" and next(iter(plan)) == "battering_ram"
    assert plan["battering_ram"] >= 5
    _, few = answer(buildings_seen=frozenset({"siege_workshop"}), wood=200, food=0)
    assert few == {"battering_ram": 1}  # Even one is worth it now.
    no_workshop = {"buildings_seen": frozenset({"blacksmith"}), "visible_classes": frozenset({"villager"})}
    order, _ = answer(**no_workshop)
    assert order.id == "build_siege_workshop"
    assert answer(years=20, **no_workshop)[0] is None  # Too late for it.
    assert against_countdown((), _state()) is None


def _order(units, counts):
    return _run(
        ex.execute_action({"type": "rebuild_army", "units": units, "counts": counts})
    )


class _Base(_Town):
    """A town with several barracks and stables; the bank falls with each unit."""

    async def panel(self):
        await super().panel()
        ledger, last = ex.current_ledger(), self.pressed()[-1]
        if last == "ctrl+l":
            ledger.selected_unit = "stable"
        return True


def test_one_round_orders_at_one_building_after_the_other(fake_pyautogui, monkeypatch):  # noqa: F811
    base = _Base(fake_pyautogui, monkeypatch, barracks=3)
    ex.current_ledger().buildings_confirmed.add("stable")
    result = _order(["knight", "spearman"], [7, 9])
    assert result.success, result.detail
    keys = base.pressed()
    assert keys.count("w") == 16  # Both units lie on W, in their own buildings.
    assert keys.index("ctrl+l") < keys.index("ctrl+b")
    noted = [item.unit for item in ex.current_ledger().pending_training]
    assert noted.count("knight") == 7 and noted.count("spearman") == 9
    assert "rebuild_army" in ex.ledger_policy_state().suppressed_actions


def test_a_building_that_is_gone_does_not_stop_the_round(fake_pyautogui, monkeypatch):  # noqa: F811
    base = _Town(fake_pyautogui, monkeypatch, barracks=3)  # No stable shows.
    ex.current_ledger().buildings_confirmed.add("stable")
    assert _order(["knight", "spearman"], [5, 9]).success
    assert {item.unit for item in ex.current_ledger().pending_training} == {"spearman"}
    assert base.pressed().count("w") == 9


def test_the_round_stops_when_the_player_takes_over(fake_pyautogui, monkeypatch):  # noqa: F811
    base = _Base(fake_pyautogui, monkeypatch, barracks=3)
    ex.current_ledger().player_plays = True
    assert not _order(["spearman"], [9]).success
    assert not base.pressed()


def test_the_live_check_sees_whether_the_army_grew():
    rounds = [
        {"event": "army_rebuild", "at": t, "ordered": ["9 spearman"], "population": [100, 200]}
        for t in (0, 100, 200)
    ]
    grown = [{"event": "ocr_readings", "at": t + 60, "population": "115/200"} for t in (0, 100, 200)]
    assert _rebuild([*rounds, *grown])[0]
    same = [{**e, "population": "100/200"} for e in grown]
    assert not _rebuild([*rounds, *same])[0]
