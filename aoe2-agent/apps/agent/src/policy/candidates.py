"""Pure eligibility and executable descriptions for the bounded action catalog."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias, cast

from .. import roster
from ..entity_utils import (
    CLASSES_BY_KIND,
    GATHER_CLASSES_BY_KIND,
    RESOURCE_KINDS,
    ResourceKind,
)
from ..players import ENEMY_COLORS, sighting_of
from .allocation import kinds_now, move_source
from .catalog import (
    AGE_UPS,
    BY_ID,
    ELITE_UNIQUE_UNIT,
    POPULATION_LIMIT,
    RESEARCH,
    SPECS,
    UNIQUE_UNIT,
    ActionSpec,
    age_reached,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..players import EnemyColor, EnemySighting
    from .state import PolicyState

CandidateId: TypeAlias = str
# What only a villager outside can do.
_VILLAGER_WORK = frozenset({"assign", "reassign", "build"})
_VILLAGERS_ENOUGH_TO_DEFEND = 35
# The camp that stands by a resource. Stone has none of its own, and a mill's berries
# are soon gone, so those two must be in view.
_CAMPS: dict[ResourceKind, str] = {"wood": "lumber_camp", "gold": "mining_camp"}
# Free population that calls for a house. A bigger town trains faster, so it fills the
# room left while the house is built: two games were housed 69% and 42% of the time.
_HOUSE_HEADROOM = 2
_HOUSE_HEADROOM_BY_CAP = ((60, 10), (35, 8), (25, 5))
# A second and third of these only when wood is piling up: one of each was the limit,
# so a large bank could not be spent on an army.
SOLDIERS_BEFORE_SECOND_RANGE = 5
_REPEATED_WHEN_RICH = frozenset({"barracks", "archery_range", "stable"})
_RICH_WOOD = 800
# Good players grow with three Town Centers from the Castle Age: one trains a villager
# every 25 s and no more, however large the bank. Only those built are counted.
_TOWN_CENTERS_TO_ADD = 2
# With this many villagers a new Town Center has too few left to train.
_TOWN_CENTERS_PAY_UP_TO = 75
_MOST_OF_EACH = 3
# Mills and camps built one after another as farms and felled trees use up the ground.
_MOST_AT_NEW_GROUND = 5
# This many idle villagers get one order together. One at a time, a villager took about
# 3 s, and 28 of 80 stood idle at minute 70 with 3,100 wood in the bank (22 December).
GROUP_LEAST = 3
# Held back under this name after a group order that changed nothing.
GROUP_ORDERS = "group_orders"
# Farms placed in one go: each takes about half a second to find ground for.
_FARMS_AT_ONCE = 8
# Beyond what the ordered ones owe: so much pays for the next whatever became of them.
_FARMS_OVERLAP_FROM = 120
# Wood that is piling up beside short food is best turned into farms.
_WOOD_TO_SPARE = 400
_CUTTERS_ENOUGH = 12
# Farms replant themselves for wood; without it they lie empty. Enough for three.
RESEED_WOOD = 180
# Farms placed before the first lumber camp; more wait for it.
_FARMS_BEFORE_CAMP = 2
# More villagers only add to a crowd this large that has no work.
_IDLE_CROWD = 12
# Villagers ordered but not yet delivered. With one, the Town Center idled between
# a villager's arrival and the next order: 2-3 s of every 16 s cycle live.
_VILLAGER_QUEUE_DEPTH = 2


def _house_headroom(cap: int) -> int:
    return next((room for least, room in _HOUSE_HEADROOM_BY_CAP if cap >= least), _HOUSE_HEADROOM)


# Population a building adds in the minute a house needs to be ordered and built: one unit
# every 25 s.
_GROWTH_PER_BUILDING = 2.4
_HOUSE_ROOM = 5
_HOUSES_AT_ONCE = 4
# One Town Center fills a house in two minutes: with fewer people the wood is for the mill
# and the camp. Four houses stood for 11 people at 4:19 (25 December).
_SMALL_TOWN = 15
# Wood that more than one house at once must leave for other work.
_WOOD_BESIDE_HOUSES = 100
_TRAINING_BUILDINGS = ("barracks", "archery_range", "stable", "siege_workshop", "castle")


def houses_at_once(state: PolicyState) -> int:
    """How many houses one villager places in a row: enough for a minute of training.

    In the match of 14:32 the town stood at its population cap in a quarter of the
    readings, with over 10,000 wood: each house was one order.
    """
    if state.population < _SMALL_TOWN:
        return 1
    training = town_centers(state) + sum(
        state.building_counts.get(name, 1)
        for name in _TRAINING_BUILDINGS
        if name in state.buildings_seen
    )
    free = state.population_cap - state.population - state.pending_population
    lacking = _house_headroom(state.population_cap) + _GROWTH_PER_BUILDING * training - free
    price = dict(state.civilization.cost_of(BY_ID["build_house"])).get("wood", 0)
    affordable = (state.uncommitted("wood") - _WOOD_BESIDE_HOUSES) // price if price else 1
    most = math.ceil((POPULATION_LIMIT - state.population_cap) / _HOUSE_ROOM)
    return max(min(math.ceil(lacking / _HOUSE_ROOM), affordable, most, _HOUSES_AT_ONCE), 1)


# One villager lays so many farms in a row; the empty ones wait for new villagers.
_FARMS_IN_A_ROW = 3
# Farms the Dark Age ends with: the berries feed the town until then.
_DARK_AGE_FARMS = 8
_WOOD_BESIDE_FARMS = 25


def farms_in_a_row(state: PolicyState) -> int:
    """How many farms one villager places with one order, in the first two ages.

    Each order takes 10 to 12 game seconds. One farm at a time, seven stood at 13:57 with 100
    to 230 wood unspent since 10:54, and nine villagers were idle when the berries ended.
    """
    if state.age not in ("Dark Age", "Feudal Age"):
        return 1
    farms = max(state.building_counts.get("farm", 0), state.farms_standing)
    farms += "farm" in state.pending_buildings
    most = _DARK_AGE_FARMS if state.age == "Dark Age" else (state.villagers or 0) // 2
    price = dict(state.civilization.cost_of(BY_ID["build_farm"])).get("wood", 0)
    affordable = (state.uncommitted("wood") - _WOOD_BESIDE_FARMS) // price if price else 1
    return max(min(affordable, most - farms, _FARMS_IN_A_ROW), 1)


def another_wanted(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether one more of a building that already stands is worth its wood."""
    if spec.subject == "town_center":
        return (
            town_centers(state) <= _TOWN_CENTERS_TO_ADD
            and (state.villagers or 0) < _TOWN_CENTERS_PAY_UP_TO
            and not state.under_attack
        )
    if spec.subject in state.used_up:
        # A second lumber camp waits for no wood beside its price: farms took it all.
        price = dict(state.civilization.cost_of(spec)).get("wood", 0)
        # Nor does a mill: no farm is placed before it stands, and with 34 food in the bank
        # it waited for 200 wood while seven farmed for 37 (25 December).
        beside = 0 if spec.subject in ("lumber_camp", "mill") else _WOOD_BESIDE_HOUSES
        return (
            state.building_counts.get(spec.subject, 1) < _MOST_AT_NEW_GROUND
            and state.uncommitted("wood") >= price + beside
        )
    if spec.subject == "archery_range" and state.age == "Feudal Age":
        return (
            state.building_counts.get("archery_range", 1) < 2
            and (state.military or 0) >= SOLDIERS_BEFORE_SECOND_RANGE
            and state.uncommitted("wood") >= dict(state.civilization.cost_of(spec)).get("wood", 0)
        )
    return spec.subject == state.camp_wanted or (
        spec.subject in _REPEATED_WHEN_RICH
        and state.building_counts.get(spec.subject, 1) < _MOST_OF_EACH
        and state.uncommitted("wood") >= _RICH_WOOD
    )


def town_centers(state: PolicyState) -> int:
    """The first Town Center and those the agent finished since."""
    return 1 + state.building_counts.get("town_center", 0)


def group_ready(state: PolicyState) -> bool:
    """Whether the idle villagers are enough for one order to all of them."""
    return (
        state.idle_present is not False
        and (state.idle_count or 0) >= GROUP_LEAST
        and GROUP_ORDERS not in state.suppressed_actions
    )


def farm_batch(state: PolicyState) -> int:
    """How many farms to place at once: one feeds one villager, and each costs wood."""
    # Farms are proven by the wood they cost, so no other wood may be about to leave. That
    # once held for every order: a house waiting for its proof kept six idle for 20 s.
    if not group_ready(state) or state.reserved_resources.get("wood", 0):
        return 0
    price = dict(state.civilization.cost_of(BY_ID["build_farm"])).get("wood", 0)
    affordable = state.uncommitted("wood") // price if price else _FARMS_AT_ONCE
    return min(state.idle_count or 0, affordable, _FARMS_AT_ONCE)


def farms_wanted(state: PolicyState) -> bool:
    """Whether idle villagers should become farmers before anything else."""
    farmers, everyone = state.villager_jobs.get("food"), state.villagers
    enough = farmers is not None and everyone is not None and farmers * 2 >= everyone
    return (
        farm_batch(state) >= 2
        and not enough
        and state.uncommitted("wood") >= max(_WOOD_TO_SPARE, 2 * state.food)
    )


def too_few_farmers(state: PolicyState) -> bool:
    """Whether the Feudal Age has more cutters than farmers. At 24:00 it were 31 and seven:
    each idle villager went to the wood, and the bank had no food for the next age."""
    farmers, cutters = state.villager_jobs.get("food", 0), state.villager_jobs.get("wood", 0)
    return state.age == "Feudal Age" and cutters >= _CUTTERS_ENOUGH and cutters > farmers


def _under_way(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether the same is already ordered. A paid farm is no reason not to add more."""
    if spec.id == "build_farm" and (
        spec.subject in state.building_purchases or state.uncommitted("wood") >= _FARMS_OVERLAP_FROM
    ):
        # Twenty woodcutters hide the 60 wood a farm costs, so it never looked paid: each
        # farm waited 18 s for the last while 180 to 400 wood lay there (23 December).
        return False
    return spec.id in state.pending_actions or spec.subject in state.pending_buildings


def waiting_for_house(state: PolicyState) -> int:
    """How many villagers may be queued beyond the population limit: one, while a house is
    being built. It starts by itself when the house stands; the Town Center stood still
    for 20 to 30 game seconds at each of the first three houses."""
    return int("house" in state.building_purchases or "house" in state.pending_buildings)


def housing_needed(state: PolicyState) -> bool:
    """A house is due when committed population leaves little room, also after those that
    are being built."""
    cap = max(state.population_cap, state.cap_coming)
    return (
        state.population_known
        and state.population_cap > 0
        and cap < POPULATION_LIMIT
        and cap - state.population - state.pending_population <= _house_headroom(cap)
    )


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    """One eligible action; templates are copied at the validation boundary."""

    id: CandidateId
    description: str
    cost: Mapping[str, int]
    actions: tuple[Mapping[str, object], ...]

    def render(self) -> list[dict[str, object]]:
        return [dict(action) for action in self.actions]


# More leave too little room for an army: 118 of 200 were villagers in a lost game.
_MOST_VILLAGERS = 100


# The scout alone was sent against each raid, again and again (23 December).
_LEAST_DEFENDERS = 3


def eligible(spec: ActionSpec, state: PolicyState) -> bool:
    """Game feasibility only. Goals and preferred timing belong to the selector."""
    if spec.id == "wait":
        return True
    if _under_way(spec, state):
        return False
    # The bell doesn't wait until soldiers may be ordered again: it once lost 9 seconds so.
    ring = spec.kind == "defend" and state.bell_wanted
    if spec.id in state.suppressed_actions and not ring:
        return False
    if state.bell_rung and spec.kind in _VILLAGER_WORK:
        return False
    if not state.civilization.offers(spec):
        return False
    if not state.age_known and (spec.kind == "research" or spec.age != "Dark Age"):
        return False
    if not age_reached(state.age, spec.age):
        return False
    if not spec.requires.issubset(state.buildings_seen):
        return False
    if any(
        kind not in state.known_resources or state.uncommitted(kind) < price
        for kind, price in state.civilization.cost_of(spec)
    ):
        return False

    if spec.kind == "build":
        if not state.spatial_valid:
            return False
        if state.idle_present is not True and "villager" not in state.visible_classes:
            return False
        if (
            spec.unique
            and (spec.subject in state.buildings_seen or spec.subject == "town_center")
            and not another_wanted(spec, state)
        ):
            return False
        if spec.subject == "house" and not housing_needed(state):
            return False
        if spec.subject == "lumber_camp" and "tree" not in state.visible_classes:
            return False
        if (
            spec.subject == "mining_camp"
            and state.camp_wanted != spec.subject  # The minimap shows gold there.
            and not {"gold_mine", "stone_mine"} & state.visible_classes
        ):
            return False
    if spec.kind == "research":
        if (
            spec.subject in state.researched
            or spec.subject in state.pending_research
            or spec.subject in state.research_purchases
        ):
            return False
        if spec.id in _AGE_UP_IDS and not _age_up_ready(spec.id, state):
            return False
        if spec.after and not _line_reached(spec.after, state):
            return False
    if spec.kind == "train" and (
        not state.population_known
        or state.population_cap <= 0
        or state.population + state.pending_population
        >= state.population_cap
        + (waiting_for_house(state) if spec.id == "queue_villager" else 0)
    ):
        return False
    if spec.id == "queue_villager" and (
        state.pending_villagers >= _VILLAGER_QUEUE_DEPTH * town_centers(state)
        or (state.idle_count or 0) >= _IDLE_CROWD
        or (state.villagers or 0) + state.pending_villagers >= _MOST_VILLAGERS
        # Under attack the food and the Town Center's time go into soldiers.
        or (state.under_attack and (state.villagers or 0) >= _VILLAGERS_ENOUGH_TO_DEFEND)
    ):
        return False
    if spec.kind == "assign":
        if not state.spatial_valid or not state.idle_present or state.assignment_pending:
            return False
        if spec.subject not in RESOURCE_KINDS:
            return False
        if spec.subject not in kinds_now(state):
            return False
        kind = cast("ResourceKind", spec.subject)
        # A group is ordered from the camp by the resource, wherever the view is now.
        by_camp = group_ready(state) and _CAMPS.get(kind) in state.buildings_seen
        # Food at the Town Center is shown first, wherever the view is.
        at_home = kind == "food" and bool(state.home_food)
        if not (by_camp or at_home) and not GATHER_CLASSES_BY_KIND[kind] & state.visible_classes:
            return False
    if spec.kind == "reassign" and (
        not state.spatial_valid
        or state.assignment_pending
        or (
            _reassignment_source(cast("ResourceKind", spec.subject), state) is None
            and not _spare_crew(cast("ResourceKind", spec.subject), state)
        )
    ):
        return False
    if spec.kind == "attack" and not _can_attack(spec.subject, state):
        return False
    if spec.kind == "defend":
        # Against a countdown the army stays away: then only the bell is left to do.
        soldiers = (state.military or 0) >= _LEAST_DEFENDERS and state.enemy_countdown is None
        return state.bell_wanted or (state.threat is not None and soldiers)
    return spec.kind != "handoff" or state.own_army_present


def _line_reached(earlier: str, state: PolicyState) -> bool:
    """Whether research `earlier` is done, or the civilization got it free: either
    way the next upgrade of its line takes its slot."""
    return earlier in state.research_time_elapsed or RESEARCH[earlier].id in state.civilization.free


def _can_attack(color: str, state: PolicyState) -> bool:
    """Whether there are soldiers to send, none known to be busy, and an enemy group of
    `color` to send them to."""
    army_busy = state.army is not None and not state.army.idle
    return (
        bool(state.military)
        and not army_busy
        # Live, the army was sent out seven times while the base was destroyed. But at
        # the end of an enemy's countdown the game is lost, base or not.
        and (not state.under_attack or _wins_by_waiting(color, state))
        and color in ENEMY_COLORS
        and roster.is_target(color)
        and state.largest_group(color) is not None
    )


def _wins_by_waiting(color: str, state: PolicyState) -> bool:
    return state.enemy_countdown is not None and state.enemy_countdown.color == color


def _attack_texts(color: EnemyColor, state: PolicyState) -> tuple[str, ...]:
    """Where the enemy is, how much of it is left, and when the army last went there."""
    sighting = sighting_of(color, state.enemies)
    order = state.last_attack
    texts = () if sighting is None else (_sighting_text(sighting),)
    if order is None or order.color != color:
        return texts
    return (
        *texts,
        f"The army was last sent against it {order.seconds_ago(state.captured_at)} s ago, "
        f"when it covered {order.target_area} minimap pixels.",
    )


def _sighting_text(sighting: EnemySighting) -> str:
    """Where an enemy is and how much of it is left, as the minimap shows it."""
    size = (
        f"It covers {sighting.area} minimap pixels, of the {sighting.peak_area} it covered at most."
    )
    if sighting.distance is None:
        return size
    return f"It is {sighting.distance:.2f} map widths from your base. {size}"


# Spare miners that make a group, and the most that go at once.
_CREW_LEAST, _CREW_MOST = 2, 6


def _spare_crew(target: ResourceKind, state: PolicyState) -> int:
    """How many miners nobody needs can go to the wood together, from camp to camp.

    Eight mined where three and then none were wanted: from the Town Center no miner was in
    view, so no move was even offered for five game minutes (25 December).
    """
    if (
        target != "wood"
        or state.allocation is None
        or any(kind not in state.villager_jobs for kind in kinds_now(state))
        or not {"lumber_camp", "mining_camp"} <= state.buildings_seen
    ):
        return 0
    staffed = sum(state.villager_jobs.values())
    spare = int(state.villager_jobs.get("gold", 0) - state.allocation.share("gold") * staffed)
    return min(spare, _CREW_MOST) if spare >= _CREW_LEAST else 0


def _reassignment_source(target: ResourceKind, state: PolicyState) -> ResourceKind | None:
    """The resource a working villager moved to `target` comes from, or None.

    The allocation in force decides whether a move is due (`move_source`). Both ends
    must be in view: a villager by its source's resource to click, and a `target`
    to send it to. Every worker count must be read, or a share could not be judged.
    """
    kinds = kinds_now(state)
    if (
        state.allocation is None
        or target not in kinds
        or any(kind not in state.villager_jobs for kind in kinds)
        or "villager" not in state.visible_classes
        or not GATHER_CLASSES_BY_KIND[target] & state.visible_classes
    ):
        return None
    in_view: list[ResourceKind] = [
        kind for kind in kinds if CLASSES_BY_KIND[kind] & state.visible_classes
    ]
    return move_source(state.allocation, state.villager_jobs, target, in_view)


_AGE_UP_IDS = frozenset(age_up.action_id for age_up in AGE_UPS.values())


def _age_up_ready(action_id: str, state: PolicyState) -> bool:
    """Whether this is the current age's age-up and its buildings stand."""
    age_up = AGE_UPS.get(state.age)
    return (
        age_up is not None
        and age_up.action_id == action_id
        and len(state.buildings_seen & age_up.buildings) >= age_up.buildings_needed
    )


# What feeds and houses the town may use the wood farms need to replant themselves.
_BEFORE_RESEEDING = frozenset({"town_center", "farm", "house", "mill", "lumber_camp", "mining_camp"})


# So many farms wear out one after another, and each needs its 60 wood at that moment.
_FARMS_WEAR_OUT = 6
_ONE_FARM = 60


_MILL_AND_FARM = 160
_LITTLE_FOOD = 200


def starving(state: PolicyState) -> bool:
    """Whether far too few farm and the bank is empty: then wood is for mills and farms."""
    farmers = state.villager_jobs.get("food")
    return (
        state.age != "Dark Age"
        and farmers is not None
        and state.food < _LITTLE_FOOD
        and 3 * farmers < (state.villagers or 0)
    )


def replant_wood(state: PolicyState) -> int:
    """Wood no soldier, wall or new kind of building takes: with 40 to 90 in the bank each
    worn farm stayed bare, and 17 farmers became five from 17:00 to 20:00 (25 December)."""
    farms = max(state.building_counts.get("farm", 0), state.farms_standing)
    if starving(state):
        return _MILL_AND_FARM if "mill" in state.used_up else _ONE_FARM
    return _ONE_FARM if state.age != "Dark Age" and farms >= _FARMS_WEAR_OUT else 0


def _takes_replant_wood(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether soldiers or a building would take the wood of the next worn farm."""
    if state.under_attack or spec.subject in _BEFORE_RESEEDING or spec.kind not in ("build", "train"):
        return False
    if spec.kind == "build" and spec.subject not in state.buildings_seen:
        return False  # The first of its kind opens units or the next age.
    price = dict(state.civilization.cost_of(spec)).get("wood", 0)
    return price > 0 and state.uncommitted("wood") - price < replant_wood(state)


def _takes_reseed_wood(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether a building would use the wood that keeps the standing farms going."""
    if spec.kind != "build" or spec.subject in _BEFORE_RESEEDING:
        return False
    # The first of its kind opens units or the next age, and farms this young stay green:
    # with the reserve a barracks needed 355 wood and came three minutes late.
    if state.age in ("Dark Age", "Feudal Age") and spec.subject not in state.buildings_seen:
        return False
    if state.age == "Feudal Age" and spec.subject == "archery_range":
        return False  # The second one is due before the first raid.
    price = dict(state.civilization.cost_of(spec)).get("wood", 0)
    farms = "farm" in state.buildings_seen
    return farms and price > 0 and state.uncommitted("wood") - price < RESEED_WOOD


_GOLD_TO_TRADE = 300


def _before_the_trade(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether soldiers would keep the market closed: the bank must show the trade alone, and
    with one order after the other open 590 gold lay beside 73 food (25 December)."""
    return (
        spec.kind == "train"
        and spec.id != "queue_villager"
        and starving(state)
        and not state.under_attack
        and "market" in state.buildings_seen
        and "trade_at_market" not in state.suppressed_actions
        and state.gold >= _GOLD_TO_TRADE
    )


def _no_field_left(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether a farm would go far from the Town Center and the mills, while one more mill
    can still make room for eight."""
    return (
        spec.id == "build_farm"
        and "mill" in state.used_up
        and "build_mill" not in state.suppressed_actions
        and state.building_counts.get("mill", 1) < _MOST_AT_NEW_GROUND
    )


def _takes_camp_wood(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether a farm would use the wood of the first lumber camp.

    Farms cost less, so each one took the wood before the camp's price was reached, and
    the woodcutters went on walking to the Town Center.
    """
    camp = BY_ID["build_lumber_camp"]
    if (
        spec.id != "build_farm"
        or camp.subject in state.buildings_seen
        or camp.id in state.suppressed_actions | state.pending_actions
        or state.building_counts.get("farm", 0) < _FARMS_BEFORE_CAMP
        or "tree" not in state.visible_classes
    ):
        return False
    price, farm = (dict(state.civilization.cost_of(s)).get("wood", 0) for s in (camp, spec))
    return state.uncommitted("wood") - farm < price


def feasible_candidates(state: PolicyState) -> tuple[ActionCandidate, ...]:
    return tuple(
        candidate_for(spec, state)
        for spec in SPECS
        if eligible(spec, state)
        and not _takes_reseed_wood(spec, state)
        and not _takes_replant_wood(spec, state)
        and not _takes_camp_wood(spec, state)
        and not _no_field_left(spec, state)
        and not _before_the_trade(spec, state)
    )


def find_candidate(
    candidates: tuple[ActionCandidate, ...], candidate_id: str
) -> ActionCandidate | None:
    return next((candidate for candidate in candidates if candidate.id == candidate_id), None)


def candidate_for(spec: ActionSpec, state: PolicyState) -> ActionCandidate:
    commands: tuple[dict[str, object], ...]
    description = state.civilization.description_of(spec)
    if spec.id == "build_farm" and (count := farm_batch(state)) >= 2:
        commands = ({"type": "build_farms", "count": count, "intent": spec.id},)
    elif spec.kind == "build":
        commands = (
            {
                "type": "build",
                "menu": spec.menu,
                "building_key": spec.key,
                "intent": f"Build {spec.subject.replace('_', ' ')} (TypeSafe)",
            },
        )
    elif spec.kind == "research":
        if spec.id == ELITE_UNIQUE_UNIT.id:
            bought = state.units_bought.get(UNIQUE_UNIT.subject, 0)
            description = f"{description} Unique units bought so far this game: {bought}."
        commands = ({"type": "research", "tech": spec.subject, "intent": spec.id},)
    elif spec.kind == "train" and spec.subject == "villager":
        commands = ({"type": "queue_villager", "intent": spec.id},)
    elif spec.kind == "train":
        bought = state.units_bought.get(spec.subject, 0)
        description = f"{description} Bought so far this game: {bought}."
        commands = ({"type": "train_unit", "unit": spec.subject, "intent": spec.id},)
    elif spec.kind == "assign":
        commands = (
            {
                "type": "assign_idle",
                "resource": spec.subject,
                "group": group_ready(state),
                "intent": spec.id,
            },
        )
    elif spec.kind == "reassign":
        crew = _spare_crew(cast("ResourceKind", spec.subject), state)
        source = "gold" if crew else _reassignment_source(cast("ResourceKind", spec.subject), state)
        if source is None:
            raise ValueError(f"{spec.id} offered with no villager due to move")
        description = f"{description} Now that is {source}."
        commands = (
            {
                "type": "reassign", "source": source, "resource": spec.subject,
                "intent": spec.id, **({"count": crew} if crew else {}),
            },
        )
    elif spec.kind == "attack" and spec.subject in ENEMY_COLORS:
        description = " ".join((description, *_attack_texts(spec.subject, state)))
        commands = ({"type": "attack_army", "color": spec.subject, "intent": spec.id},)
    elif spec.kind == "defend":
        commands = ({"type": "defend_base", "intent": spec.id},)
    else:
        commands = ()
    return ActionCandidate(
        id=spec.id,
        description=description,
        cost=MappingProxyType(dict(state.civilization.cost_of(spec))),
        actions=tuple(MappingProxyType(dict(command)) for command in commands),
    )


def candidate_by_id(candidate_id: str, state: PolicyState) -> ActionCandidate | None:
    spec = BY_ID.get(candidate_id)
    if spec is None or not eligible(spec, state):
        return None
    return candidate_for(spec, state)


__all__ = [
    "SOLDIERS_BEFORE_SECOND_RANGE",
    "ActionCandidate",
    "CandidateId",
    "candidate_by_id",
    "eligible",
    "feasible_candidates",
    "find_candidate",
    "housing_needed",
]
