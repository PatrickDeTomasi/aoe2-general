"""What the Castle Age wants first: villagers, a Town Center, upgrades and steady soldiers."""

from gameplay_agent.policy.candidates import feasible_candidates
from gameplay_agent.policy.castle import castle_order
from gameplay_agent.policy.state import PolicyState

_BUILDINGS = frozenset({"barracks", "archery_range", "blacksmith", "mill", "lumber_camp", "farm"})


def _step(**change):
    facts = {
        "food": 600, "wood": 600, "gold": 400, "stone": 200, "age": "Castle Age",
        "population": 63, "population_cap": 80, "villagers": 35, "pending_villagers": 2,
        "pending_population": 2, "buildings_seen": _BUILDINGS,
        "visible_classes": frozenset({"town_center", "villager", "tree"}),
        "researched": frozenset({"fletching", "padded_archer_armor"}),
    }
    state = PolicyState(**{**facts, **change})
    order = castle_order(state, feasible_candidates(state))
    return order.id if order else None


def test_the_army_gets_its_upgrades_before_more_soldiers():
    assert _step(building_counts={"town_center": 1}) == "research_elite_skirmisher"


def test_a_villager_is_always_on_order():
    assert _step(pending_villagers=0, pending_population=0) == "queue_villager"


def test_soldiers_come_before_a_town_center_while_few_stand():
    poor = {"gold": 0, "food": 200, "wood": 500}
    assert _step(**poor, population=42) == "train_spearman"
    assert _step(**poor) == "build_town_center"
    assert _step(**{**poor, "stone": 0}) == "train_spearman"


def test_other_ages_are_left_to_the_other_rules():
    assert _step(age="Imperial Age") is None


def test_spearmen_and_skirmishers_take_turns():
    """War elephants tore the Town Center down among skirmishers and archers (24 December)."""
    poor = {"wood": 300, "gold": 0, "stone": 0, "population": 45}
    assert _step(**poor, units_bought={"spearman": 4, "skirmisher": 3}) == "train_skirmisher"
    assert _step(**poor, units_bought={"spearman": 3, "skirmisher": 3}) == "train_spearman"


def test_the_wood_is_saved_for_the_second_town_center():
    """Soldiers and upgrades took it in three matches; 130 stone lay there for nothing."""
    saving = {"wood": 150, "gold": 0, "stone": 130, "food": 400}
    assert _step(**saving) not in ("train_spearman", "train_skirmisher", "build_farm", None)
    assert _step(**saving, building_counts={"town_center": 1}) == "train_spearman"
    assert _step(**saving, under_attack=True) == "train_spearman"
    assert _step(**{**saving, "wood": 400}) == "build_town_center"
