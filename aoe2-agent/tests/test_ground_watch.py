"""One more mill when the fields are full, one more lumber camp when the trees are gone."""

from __future__ import annotations

from dataclasses import replace

from gameplay_agent.base_plan import forest_receded
from gameplay_agent.ground_watch import GroundWatch
from gameplay_agent.policy import state as policy_state
from gameplay_agent.policy.candidates import eligible, feasible_candidates
from gameplay_agent.policy.catalog import BY_ID

from tests.test_base_plan import _site

_TREES = frozenset({"tree"})
_FOREST = [((x + 0.5, y + 0.5)) for x in range(-14, -10) for y in range(-2, 3)]
_STATE = policy_state.PolicyState(
    food=200, wood=400, age="Feudal Age", population=30, population_cap=40, villagers=28,
    idle_present=True, idle_count=1,
    buildings_seen=frozenset({"mill", "lumber_camp"}), building_counts={"mill": 1},
    visible_classes=frozenset({"villager", "tree", "town_center"}),
)


def test_a_camp_without_trees_is_seen_and_one_with_trees_is_not():
    camp = [("lumber_camp", 2, (9.0, 0.0))]
    far = [("tree", tile) for tile in _FOREST]
    beside = [("tree", (11.5, 0.5))]
    assert forest_receded(_site(camp, far), 2, 1, _TREES)
    assert not forest_receded(_site(camp, far + beside), 2, 1, _TREES)
    assert not forest_receded(_site(camp, far), 2, 2, _TREES)  # Another is out of view.
    assert not forest_receded(_site(camp, []), 2, 1, _TREES)  # Nowhere to go.


def test_only_looks_that_agree_count_and_a_new_mill_starts_anew():
    watch = GroundWatch()
    for look in range(3):
        assert not watch.wanted
        assert watch.due(look * 10.0)
        watch.look({"mill"}, {"mill": 1}, look * 10.0)
    assert watch.wanted == {"mill"}
    assert not watch.due(21.0)
    watch.look({"mill"}, {"mill": 2}, 30.0)
    assert not watch.wanted
    watch.look(set(), {"mill": 2}, 40.0)
    watch.look({"mill"}, {"mill": 2}, 50.0)
    assert not watch.wanted


def _offered(state):
    ids = {candidate.id for candidate in feasible_candidates(state)}
    return "build_mill" in ids, "build_farm" in ids


def test_a_mill_takes_the_place_of_farms_until_there_is_ground_again():
    assert _offered(_STATE) == (False, True)
    full = replace(_STATE, used_up=frozenset({"mill"}))
    assert _offered(full) == (True, False)
    refused = replace(full, suppressed_actions=frozenset({"build_mill"}))
    assert _offered(refused) == (False, True)  # Far farms are better than none.
    assert _offered(replace(full, building_counts={"mill": 5})) == (False, True)


def test_a_second_camp_is_possible_once_the_forest_receded():
    camp = BY_ID["build_lumber_camp"]
    assert not eligible(camp, _STATE)
    assert eligible(camp, replace(_STATE, used_up=frozenset({"lumber_camp"})))
