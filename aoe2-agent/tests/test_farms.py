"""Farms that stand empty get the idle villagers, and refused ground asks for a mill."""


from dataclasses import replace

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.farms import FarmWatch, empty_farms, with_known_farms
from gameplay_agent.ground_watch import GroundWatch
from gameplay_agent.policy.crowd import farms_order, walls_order
from gameplay_agent.policy.gather import GatherPoints, gather_points_due
from gameplay_agent.policy.opening import _feudal_steps

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401
from tests.test_idle_crowd import _Match
from tests.test_opening import _state


def _entity(name, cls, x, y, half=(140, 70)):
    return {
        "id": name, "class": cls, "center": (x, y), "confidence": 0.9,
        "bbox": (x - half[0], y - half[1], x + half[0], y + half[1]),
    }


_FARMS = [_entity(f"farm{i}", "farm", 400 + 300 * i, 300) for i in range(3)]
_FARMER = _entity("v", "villager", 400, 300, (12, 20))


def test_a_farm_with_a_farmer_is_not_empty():
    assert [f.id for f in empty_farms([*_FARMS, _FARMER], 1)] == ["farm1", "farm2"]


def test_farms_people_walk_over_are_filled_too():
    crossing = [_entity(f"v{i}", "villager", 400 + 300 * i, 300, (12, 20)) for i in range(3)]
    assert len(empty_farms([*_FARMS, *crossing], 1)) == 2


def test_deserted_farms_come_before_walls_and_new_farms():
    town = _state(
        age="Feudal Age", age_known=True, villagers=25, population=29, population_cap=40,
        stone=200, wood=200, food=60, farms_standing=11, villager_jobs={"food": 12, "wood": 12},
        buildings_seen=frozenset({"archery_range", "blacksmith"}),
    )
    assert walls_order(town) is not None
    assert walls_order(replace(town, villager_jobs={"food": 1, "wood": 11})) is None
    hungry = replace(town, villager_jobs={"food": 1, "wood": 11}, walls_drawn=1)
    assert "build_farm" not in _feudal_steps(hungry, ())


def test_farmers_on_their_way_home_keep_their_farms():
    assert len(empty_farms([*_FARMS, _FARMER], 2)) == 1
    assert empty_farms([*_FARMS, _FARMER], 3) == []
    assert empty_farms(_FARMS, None) == []


def test_only_the_view_of_the_town_center_tells_and_not_for_long():
    watch, size = FarmWatch(), (1920, 1080)
    watch.look(_FARMS, size, 1, 0, 10.0)
    assert watch.known(10.0) == 0
    watch.look([*_FARMS, _entity("tc", "town_center", 960, 540)], size, 2, 0, 10.0)
    assert watch.known(20.0) == 3 == watch.standing and watch.known(100.0) == 0


def test_idle_villagers_go_to_empty_farms():
    assert farms_order(_state(empty_farms=2, idle_present=True, idle_count=1)).id == "fill_farms"
    assert farms_order(_state(empty_farms=0, idle_present=True, idle_count=1)) is None
    assert farms_order(_state(empty_farms=2, idle_present=False, idle_count=0)) is None
    assert farms_order(
        _state(empty_farms=2, idle_present=True, idle_count=9, bell_rung=True)
    ) is None


def test_each_empty_farm_gets_one_villager(fake_pyautogui, monkeypatch):  # noqa: F811
    match = _Match(fake_pyautogui, monkeypatch, [("farm", (500, 300)), ("farm", (900, 300))])
    ex.current_ledger().worker_counts["food"] = 0
    result = _run(ex.execute_action({"type": "fill_farms"}))
    assert result.success, result.detail
    assert match.inputs() == ["h", "shift+.", "rightClick", "click", "rightClick"]
    held = [name for name, args, _ in fake_pyautogui.calls if "ctrl" in args]
    assert held == ["keyDown", "keyUp"]


def test_two_refused_farms_ask_for_a_mill():
    watch = GroundWatch()
    assert not watch.placed("mill", accepted=False)
    assert not watch.placed("mill", accepted=True)
    assert not watch.placed("mill", accepted=False)
    assert watch.placed("mill", accepted=False) and watch.wanted == {"mill"}
    watch.look((), {"mill": 1}, 10.0)
    assert watch.wanted == frozenset()


@pytest.mark.parametrize(("villagers", "foot"), [(10, False), (18, True)])
def test_new_farmers_wait_at_the_foot(villagers, foot):
    state = _state(
        villagers=villagers, gather_points=GatherPoints("wood", "wood", 0.0), captured_at=60.0,
        villager_jobs={"food": 0, "wood": villagers}, buildings_seen=frozenset({"mill"}),
        building_counts={"mill": 1}, home_food=frozenset({"berry_bush"}),
    )
    from dataclasses import replace

    from gameplay_agent.policy.opening import opening_allocation

    state = replace(state, allocation=opening_allocation(state))
    order = gather_points_due(state, opening=True)
    assert order is not None and (order.actions[0].get("at_foot") is True) == foot
    if foot:
        settled = replace(state, gather_points=GatherPoints("food", None, 0.0, at_foot=True))
        assert gather_points_due(settled, opening=True) is None


def test_farms_in_view_keep_their_farmers():
    from gameplay_agent.policy.opening import opening_allocation

    paid = {"villagers": 25, "age_up_paid": frozenset({"feudal_age"})}
    assert opening_allocation(_state(**paid)).targets["food"] == 8
    assert opening_allocation(_state(**paid, farms_standing=12)).targets["food"] == 12


def test_a_hungry_feudal_town_farms_before_it_trains():
    from tests.test_opening import _step

    town = {
        "age": "Feudal Age", "villagers": 36, "food": 40, "wood": 400, "gold": 90,
        "buildings_seen": frozenset({"mill", "lumber_camp", "barracks", "archery_range"}),
        "villager_jobs": {"food": 9, "wood": 23, "gold": 3, "stone": 0}, "population": 44,
        "used_up": frozenset({"lumber_camp"}),
    }
    assert _step(**town) == "build_farm"
    assert _step(**{**town, "food": 400}) != "build_farm"


@pytest.mark.parametrize(("bell", "pressed"), [(None, ["v"]), (1.0, [])])
def test_who_sits_in_the_town_center_without_a_bell_is_sent_out(monkeypatch, bell, pressed):
    import asyncio

    from gameplay_agent import executor

    ledger = executor.ActionLedger()
    ledger.selected_unit, ledger.idle_count, ledger.bell_rung_at = "town_center", 4, bell
    monkeypatch.setattr(executor, "current_ledger", lambda: ledger)
    keys = []

    async def act(action):
        keys.append(action["key"])
        return executor.ActionResult(True, "")

    monkeypatch.setattr(executor, "execute_action", act)
    asyncio.run(executor._let_the_idle_out())
    asyncio.run(executor._let_the_idle_out())  # Not twice in a row.
    assert keys == pressed


def test_the_foot_of_the_town_center_lies_outside_its_box():
    from gameplay_agent.executor import _foot

    assert _foot((780, 380, 1140, 600))[1] > 600


def test_farms_side_by_side_are_known_from_where_they_were_paid():
    """Thirteen looked like two or three, and eight stood empty (24 December)."""
    home = _entity("tc", "town_center", 960, 540, (176, 121))
    merged = _entity("field", "farm", 1240, 300, (228, 135))
    alone = _entity("far", "farm", 400, 900)
    offsets = [(200, -180), (337, -249), (337, -111), (5000, 0)]
    view = with_known_farms([home, merged, alone], offsets, (1920, 1080))
    assert [e["id"] for e in view if e["class"] == "farm"] == [
        "far", "known_farm_0", "known_farm_1", "known_farm_2",
    ]
    assert len(empty_farms(view, 1)) == 3
    assert with_known_farms([merged], offsets, (1920, 1080)) == [merged]
    assert with_known_farms([home, merged], [], (1920, 1080)) == [home, merged]
