"""The Dark and Feudal Age by a fixed build order, as good players open a game.

The goals and the model chose freely before: at 2:19 of the first match against two
opponents loom, a mill and a farm were paid for, with sheep still there, while the Town
Center waited for food. The order here is: villagers without a pause, six of them on
sheep, the next four on wood at a camp, then berries or farms, and Feudal at 21. Then
two upgrades, 15 on farms, the two buildings the Castle Age needs, and that age.

Soldiers come once the Castle Age is paid. Eight matches against two Hard opponents had
their first raid between 21:00 and 24:18, never before; 28 soldiers of the Feudal Age lost
to it, and had cost the 900 food and 800 wood of that age and ten farms (23 December).
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..home_food import FREE_FOOD
from .allocation import Allocation
from .candidates import (
    SOLDIERS_BEFORE_SECOND_RANGE,
    ActionCandidate,
    replant_wood,
    too_few_farmers,
)
from .catalog import BY_ID, FEUDAL_BUILDINGS
from .crowd import WALL_STONE, farms_deserted, idle_to, ring_wanted
from .gather import gather_points_due

if TYPE_CHECKING:
    from collections.abc import Collection

    from ..entity_utils import ResourceKind
    from .state import PolicyState

# Villagers are trained up to this many before the Feudal Age. With 22 the Town Center
# stood still from 9:20 until 500 food were saved at 11:40. With 28 the age was paid at
# 14:30 only: 260 to 490 food lay unused from 10:15 on (23 December).
_VILLAGERS = 24
_FEUDAL_FROM = 20
# From this size the last food for the age isn't spent on villagers.
_SAVES_FROM = 22
_FEUDAL_FOOD_NEAR = 300
# The first go to sheep, the next to wood, then berries or farms get as many as pay for
# the age while villagers are still trained; all others chop.
_ON_SHEEP = 6
_THEN_ON_WOOD = 4
_FEEDING_LATER = 3
# With five of them 14 gathered berries and 4 chopped: at 11:38 the berries were gone,
# four farms stood, and 11 had nothing to eat from (23 December).
# With ten or so on wood, which pays for the farms, every further one feeds the town.
_ALL_FEEDING_FROM = 20
_CAMP_FROM = 6
# The scout finds the berries and the forest at 1:40. At 1:20 a camp went to a lone tree,
# and its wood was missing for the mill until 4:00 (23 December).
_CAMP_WITHOUT_MILL_FROM = 9
# Four sheep feed six villagers for three and a half minutes. With the mill ordered at ten
# villagers the berries came two and a half minutes later, and food stood below 60 meanwhile.
_MILL_FROM = 8
_MILL_WITHOUT_BERRIES_FROM = 14
_FARMS_FROM = 14
# What the first Town Center houses, and the most villagers a match starts with.
_FIRST_HOUSING = 5
_FIRST_VILLAGERS = 5
_LOOM_FROM = 12
# Berries and sheep end for all at once: from _FARMS_FROM on, spare wood goes into farms,
# up to so many, while the food gathered free still lasts.
_FARMS_AHEAD = 8
_FARMS_AHEAD_WOOD = 85
# Farms come sooner where wood lies unused while the Town Center waits for food.
_HUNGRY, _WOOD_FOR_THE_HUNGRY = 50, 145
# From this size at least three must be on food, or farms come at once.
_FED_FROM = 8
# So much food lies in the bank only when the Town Center has long been waiting.
_FOOD_TO_SPARE = 650
# A Dark Age this long, on the game clock, has gone wrong: the goals decide again.
_GIVE_UP_SECONDS = 17 * 60
_FEUDAL_GIVES_UP_SECONDS = 32 * 60
# In the Feudal Age: enough on farms for 800 food while villagers are still trained.
_FEUDAL_FARMERS = 12
# A large town trains villagers and from two ranges at once: about four food a second.
# Twelve until then left 330 wood unspent beside 150 food from 15:00 to 20:00 (23 December).
_FARMERS_BY_TOWN = ((42, 24), (36, 20), (32, 18), (28, 15))
_FEUDAL_ON_WOOD = 12
# While the Feudal Age is researched nothing else waits for these: gold for the Castle Age.
# One mines about 45 in the 130 s it takes.
_MINED_MEANWHILE = 45
_MOST_ON_GOLD = 3
# The Castle Age and two archers; and more than the Feudal Age can spend.
_GOLD_ENOUGH, _GOLD_PLENTY = 290, 450
_CAMP_WOOD = 100
_FEUDAL_VILLAGERS = 45
# With so many the food is saved for the Castle Age instead of more villagers.
_CASTLE_SAVES_FROM = 32
# But not before so much is there, up to a larger town: with 56 food at 15:50 training stopped,
# the age was paid at 22:05, and the raid of 26:00 met the same 32 villagers (24 December).
_CASTLE_SAVES_WITH_FOOD, _CASTLE_SAVES_ANYWAY_FROM = 400, 42
# Without a ring of walls the villagers it would take, and what it costs, let the town grow.
_CASTLE_SAVES_FROM_IN_THE_OPEN = 40
_CASTLE_FOOD_NEAR, _CASTLE_GOLD_NEAR = 550, 150
# Soldiers, the scout included, trained while the Castle Age is researched. Without it by
# this time, on the game clock, they come first: the raids start at 21:00.
_GUARD = 34
# Both raids together brought forty archers at 25:00. Saving for the Castle Age until then
# kept the town at 33 villagers and ten soldiers (23 December): soldiers come first now.
_GUARD_BY_SECONDS = 12 * 60
# Militia cost no wood. With so much food in the bank they join the guard: 300 to 450 food
# lay there for four minutes before a raid while every soldier waited for wood.
_FOOD_FOR_MILITIA = 250
_ARROWS_FROM = 8  # So many soldiers before the first upgrade of arrows.
# One barracks trains a spearman in 22 s, a visit takes two: this many on order for each
# building that trains.
_GUARD_ON_ORDER = 4
_FOOD_ENOUGH_FOR_NOW = 400
_FOOD_PLENTY_IN_THE_OPEN = 800
_FOOD_PLENTY, _FARMERS_WHILE_PLENTY = 600, 8
# After so many spearmen the range: a raid of 16 archers shot ten spearmen one by one while
# 490 gold lay unused (23 December), and an archer costs gold and no food.
_SPEARMEN_FIRST = 0
# From this many soldiers on, the blacksmith has its turn too.
_SMITH_FROM = 8
_ON_ORDER_WHILE_SAVING = 2
# A tower takes 125, and the second Town Center of the Castle Age needs 100.
_STONE_FOR_TOWER = 225
_SOLDIERS_BEFORE_CASTLE = 24
_FIRST_GUARD, _FIRST_GUARD_UP_TO = 4, 34
_WOOD_FOR_RANGE_AND_SMITH = 325
_ARMOR_FROM = 12
# While the wood for the barracks is saved, farms wait once so many have food to gather.
_FARMERS_BEFORE_BARRACKS = 8
# With so many the next wood is for the barracks, still in the Dark Age.
_FARMERS_BEFORE_THE_REST = 8
# Food for the second villager on order, beside what a soldier costs.
_FOOD_FOR_TWO = 100
# Between two visits the Town Center stood still a third of the time with 316 food banked.
_FOOD_FOR_THREE = 250


def opening_runs(state: PolicyState, clock: int | None) -> bool:
    """Whether the fixed order decides now. Defence comes before it anyway, and an enemy
    scout at the edge of the town once ended it: a barracks took the wood for farms."""
    return (
        state.age in ("Dark Age", "Feudal Age")
        and state.age_known
        and state.villagers is not None
        and (clock is None or clock < _gives_up_at(state))
    )


def first_house(
    state: PolicyState, candidates: tuple[ActionCandidate, ...]
) -> ActionCandidate | None:
    """The house at the very start, while villagers stand idle: a key selects one of them.

    Sent to the sheep first, none could be told from the others, and the house came at
    1:20 where the Town Center stood still from 0:30 on.
    """
    if (
        state.under_attack
        or (state.population_cap or 0) > _FIRST_HOUSING
        or (state.villagers or 0) > _FIRST_VILLAGERS
        or (state.idle_count or 0) < 2
    ):
        return None
    return next((c for c in candidates if c.id == "build_house"), None)


def _castle_paid(state: PolicyState) -> bool:
    return state.age == "Feudal Age" and (
        "castle_age" in state.age_up_paid or "advance_to_castle" in state.pending_actions
    )


def _gives_up_at(state: PolicyState) -> int:
    return _GIVE_UP_SECONDS if state.age == "Dark Age" else _FEUDAL_GIVES_UP_SECONDS


def opening_allocation(state: PolicyState) -> Allocation:
    """How many villagers each resource gets at this size of the town."""
    town = max(state.villagers or 0, 1)
    # Whoever built a farm stays on it: five were sent from theirs to the wood, and half
    # of twelve farms lay empty (23 December).
    most = next((n for size, n in _FARMERS_BY_TOWN if town >= size), _FEUDAL_FARMERS)
    # Not all are counted: with twelve standing four farmers were sent to the wood.
    farms = min(max(state.building_counts.get("farm", 0), state.farms_standing), most)
    if state.age == "Feudal Age" and _wood_holds_the_age(state):
        most = min(most, max(farms, _FARMERS_BEFORE_THE_REST))
        if state.food >= _FOOD_PLENTY:
            # Twelve farmed on to 850 food while 100 wood came in for a barracks (match SS).
            most = min(most, _FARMERS_WHILE_PLENTY)
    if state.age == "Feudal Age":
        gold = 0 if town < _THEN_ON_WOOD else _miners(state)
        food = min(
            most, max(town - gold - _FEUDAL_ON_WOOD, farms, 0), town - gold - _least_on_wood(state)
        )
        wood = town - gold - food
        return Allocation(targets={"food": food, "wood": wood, "gold": gold, "stone": 0})
    food = min(town, _ON_SHEEP) + min(max(town - _ON_SHEEP - _THEN_ON_WOOD, 0), _FEEDING_LATER)
    if "feudal_age" not in state.age_up_paid:
        food += max(town - _ALL_FEEDING_FROM, 0)
    # A farm built ahead keeps its farmer beside those at the berries.
    food = min(max(food + min(farms, 3), farms), town)
    if "feudal_age" in state.age_up_paid:
        # The buildings of the next two ages take 600 wood: with 14 farming, 890 food lay in
        # the bank and the barracks waited until 17:00 for wood (23 December).
        food = min(food, max(_FARMERS_BEFORE_THE_REST, min(farms, _FEUDAL_FARMERS)))
    gold = min(_early_gold(state), town - food)
    targets: dict[ResourceKind, int] = {
        "food": food, "wood": town - food - gold, "gold": gold, "stone": 0
    }
    return Allocation(targets=targets)


def _least_on_wood(state: PolicyState) -> int:
    """Villagers kept on wood in the Feudal Age while the bank has none. After a raid 11
    farmed, 6 mined and 1 cut wood for three minutes: nothing could be built or replanted
    (24 December)."""
    town = state.villagers or 0
    if town < _THEN_ON_WOOD or state.wood >= _WOOD_FOR_THE_NEXT:
        return 0
    return min(town // 3, _FEUDAL_ON_WOOD)


_WOOD_FOR_THE_NEXT = 100


def _wood_holds_the_age(state: PolicyState) -> bool:
    """Whether the food for the Castle Age is nearly there and the wood for its buildings is
    not: 547 food and 38 wood lay there at 15:30, and the farms went on growing (match PP)."""
    return (
        bool(_castle_buildings(state))
        and state.food >= _FOOD_ENOUGH_FOR_NOW
        and state.food > 2 * state.wood
    )


def _miners(state: PolicyState) -> int:
    """Villagers for gold in the Feudal Age: fewer the more lies in the bank. Eight mined
    750 that nobody could spend, while wood for archers was missing (23 December)."""
    if state.gold >= _GOLD_PLENTY:
        return 0
    if state.gold >= _GOLD_ENOUGH:
        return 2
    return 3  # Six of 27 mined while 7 cut wood for five buildings.


def _early_gold(state: PolicyState) -> int:
    """Villagers for gold in the Dark Age: none before the Feudal Age is paid, then as many
    as bring what the Castle Age still lacks."""
    if "feudal_age" not in state.age_up_paid:
        return 0
    lacking = max(_castle_price(state, "gold") - state.gold, 0)
    return min(math.ceil(lacking / _MINED_MEANWHILE), _MOST_ON_GOLD)


def opening_order(
    state: PolicyState, candidates: tuple[ActionCandidate, ...], clock: int | None = None
) -> ActionCandidate | None:
    """The next step of the build order that is possible now, or None."""
    by_id = {candidate.id: candidate for candidate in candidates}
    if miners := _to_gold(state, by_id):
        return miners
    if state.age == "Dark Age":
        steps = _steps(state, by_id)
    else:
        late = clock is not None and clock >= _GUARD_BY_SECONDS
        steps = _feudal_steps(state, by_id, late=late)
    if _too_many_for_gold(state):
        steps = [step for step in steps if step != "assign_gold"]
    return next((by_id[step] for step in steps if step in by_id), None)


def _too_many_for_gold(state: PolicyState) -> bool:
    """Whether the idle ones, who all go at once, are far more than the mine wants: ten out
    of food became eight miners for three places, and nobody farmed (24 December)."""
    miners = state.villager_jobs.get("gold", 0) + (state.idle_count or 0)
    return miners > opening_allocation(state).targets["gold"] + _MINERS_TOO_MANY


_MINERS_TOO_MANY = 1


def _to_gold(state: PolicyState, possible: Collection[str]) -> ActionCandidate | None:
    """Idle villagers to a mine out of view, where they build their camp first."""
    short = opening_allocation(state).targets["gold"] - state.villager_jobs.get("gold", 0)
    camp_paid = "mining_camp" in state.buildings_seen or state.uncommitted("wood") >= _CAMP_WOOD
    if (
        not state.idle_present
        or not 1 <= (state.idle_count or 0) <= short
        or _lacking(state) != "gold"
        or "assign_gold" in possible
        or not camp_paid
    ):
        return None
    return idle_to("gold", state)


HERD_SHEEP = "herd_sheep"
_HERD = frozenset({"sheep", "goose", "goat", "cow", "buffalo"})
_HERD_SHEEP_CANDIDATE = ActionCandidate(
    id=HERD_SHEEP,
    description="Bring sheep that stand far away to the Town Center.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": HERD_SHEEP, "intent": HERD_SHEEP}),),
)
FETCH_SHEEP = "fetch_sheep"
_FETCH_SHEEP_CANDIDATE = ActionCandidate(
    id=FETCH_SHEEP,
    description="Send the sheep the scout found out of view to the Town Center.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": FETCH_SHEEP, "intent": FETCH_SHEEP}),),
)


def opening_errand(state: PolicyState) -> ActionCandidate | None:
    """What shortens the villagers' ways, while the Town Center has a villager to train:
    its gather point at the next work, and the sheep at its foot."""
    if state.pending_villagers == 0 or state.idle_present or not state.spatial_valid:
        return None
    if points := gather_points_due(state, opening=True):
        return points
    if state.age != "Dark Age" or "town_center" not in state.visible_classes:
        return None
    if HERD_SHEEP not in state.suppressed_actions and _HERD & state.visible_classes:
        return _HERD_SHEEP_CANDIDATE
    fetching = (
        state.far_sheep
        and not state.under_attack
        and not state.bell_rung
        and FETCH_SHEEP not in state.suppressed_actions
    )
    return _FETCH_SHEEP_CANDIDATE if fetching else None


def _steps(state: PolicyState, possible: Collection[str]) -> list[str]:
    """What is wanted now, the most urgent first."""
    town = (state.villagers or 0) + state.pending_villagers
    paid = bool(state.age_up_paid) or "advance_to_feudal" in state.pending_actions
    steps: list[str] = []
    if town >= _FEUDAL_FROM or state.food >= _FOOD_TO_SPARE:
        steps.append("advance_to_feudal")
    if _loom_costs_nothing(state, town, paid=paid):
        steps.append("research_loom")
    # One more villager at 483 food put the age off by another half minute, again and again.
    saving = town >= _SAVES_FROM and state.food >= _FEUDAL_FOOD_NEAR
    growing = town < _VILLAGERS and not paid and not saving
    first = (state.villagers or 0) <= _FIRST_VILLAGERS
    if state.idle_present and first and state.food <= _FOOD_FOR_TWO:
        # The match starts with two villagers training: until the others were sent to the
        # sheep, at 1:05, none brought food for the next.
        steps.append("assign_food")
    # A second one on order, once there is food for it: with one at a time 100 to 190 food
    # lay unused from 7:47 to 9:52 while the Town Center waited for each next order.
    ahead = state.pending_villagers == 1 and state.uncommitted("food") >= _FOOD_FOR_TWO
    if growing and (state.pending_villagers == 0 or ahead):
        steps.append("queue_villager")
    berries_wait = _berries(state) and not _provided("mill", state)
    if not (berries_wait and town >= _CAMP_FROM and _room(state) >= 2):
        steps.append("build_house")
    if berries_wait and town >= _CAMP_FROM:
        steps.append("build_mill")
    elif town >= (_CAMP_FROM if _provided("mill", state) else _CAMP_WITHOUT_MILL_FROM):
        steps.append("build_lumber_camp")
    if _camp_provided(state) and town >= _mill_from(state):
        steps.append("build_mill")
    lacking = _lacking(state)
    farms_due = lacking == "food" and _farms_due(state, possible)
    mining_first = paid and lacking == "gold"
    if _nobody_feeds(state) or (_farms_ahead(state) and not mining_first):
        steps.append("build_farm")
    if "mill" in state.used_up:
        steps.append("build_mill")
    if state.idle_present:
        steps.append(f"assign_{lacking}")
        steps += ["build_farm"] if farms_due else []
        if not (first and state.home_food):  # The next look finds the sheep.
            steps += ["assign_wood", "assign_food"]  # Any work is better than none.
    elif farms_due:
        steps.append("build_farm")
    steps += _moves(state, lacking)
    if paid:
        # Archery range and skirmishers wait for it: with farms and the camp first it was
        # begun at 14:50, and the first skirmisher came at 18:20 (23 December).
        steps += ["build_barracks", "build_mining_camp"]
        # The miners' camp has the first claim on the wood, farms the rest.
        camp = _provided("mining_camp", state) or state.uncommitted("wood") >= 2 * _CAMP_WOOD
        steps += ["build_farm"] if _farms_ahead(state) and camp else []
        fed = state.villager_jobs.get("food", 0) >= _FARMERS_BEFORE_THE_REST
        if camp and (fed or not _farms_ahead(state)):
            steps.append("build_barracks")  # The archery range needs it.
    if growing:
        steps.append("queue_villager")
    enough_farm = paid and state.villager_jobs.get("food", 0) >= _FARMERS_BEFORE_THE_REST
    if enough_farm and _provided("mining_camp", state) and _unpaid("barracks", state):
        # Sixteen farmed at 15:00 with 610 food, and the barracks waited until 15:13.
        steps = [s for s in steps if s != "build_farm"]
    fed = (
        state.food >= _FED_WITHOUT_MORE_FARMS
        or state.villager_jobs.get("food", 0) >= _FARMERS_WITHOUT_MORE_FARMS
    )
    if paid and fed and _unpaid("barracks", state):
        # Horsemen came at 14:20 in two matches. A farm and the miners' camp had taken 160
        # wood at 12:39 and 13:00, with 543 food banked and no soldier (24 December).
        steps = [s for s in steps if s not in _WAIT_FOR_FIRST_SOLDIERS]
    if _camp_due(state):  # Its wood is saved: each farm of 60 took it first.
        steps = [s for s in steps if s != "build_farm"]
        if paid:
            if state.uncommitted("wood") < _CAMP_PRICE:
                steps = [s for s in steps if s != "build_barracks"]
            elif "build_lumber_camp" in possible:
                steps.insert(0, "build_lumber_camp")
    if _house_wood_kept(state):
        steps = [s for s in steps if s not in _TAKES_HOUSE_WOOD]
    return steps


_FED_WITHOUT_MORE_FARMS = 200
_FARMERS_WITHOUT_MORE_FARMS = 8  # The age has just taken all the food.
_WAIT_FOR_FIRST_SOLDIERS = frozenset(
    {"build_farm", "build_mill", "build_mining_camp", "reassign_to_gold", "send_crowd_gold"}
)
_TAKES_HOUSE_WOOD = frozenset({"build_farm", "build_lumber_camp", "build_mill"})
_HOUSE_ROOM, _HOUSE_WOOD, _DEAREST_WOOD = 3, 25, 100


def _house_wood_kept(state: PolicyState) -> bool:
    """Whether the next wood is for a house: a farm took the last 60 at 17 of 20 people,
    and the Town Center stood still for 40 s (23 December)."""
    return (
        state.population_cap is not None
        and _room(state) <= _HOUSE_ROOM
        and "house" not in state.building_purchases | state.pending_buildings
        and "build_house" not in state.suppressed_actions
        and state.uncommitted("wood") < _HOUSE_WOOD + _DEAREST_WOOD
        and (state.villagers or 0) >= _FED_FROM
    )


def _castle_price(state: PolicyState, kind: str) -> int:
    """What the Castle Age costs this civilization: the Italians pay 680 food, not 800."""
    return dict(state.civilization.cost_of(BY_ID["advance_to_castle"])).get(kind, 0)


def _castle_buildings(state: PolicyState) -> list[str]:
    """The orders for what the Castle Age still asks for: an archery range and a blacksmith,
    and the barracks before the range. A market is cheaper, but with one the first raid at
    21:07 found a single spearman and no building for skirmishers (23 December)."""
    paid = state.buildings_seen | state.building_purchases | state.pending_buildings
    lacking = 2 - len(FEUDAL_BUILDINGS & paid)
    order = ("archery_range", "blacksmith", "market")
    if _market_route(state):
        order = ("market", "blacksmith", "archery_range")
    wanted = [
        b for b in order
        if b not in paid and f"build_{b}" not in state.suppressed_actions
    ][: max(lacking, 0)]
    if "archery_range" in wanted and "barracks" not in paid:
        wanted.insert(0, "barracks")
    return [f"build_{building}" for building in wanted]


def _market_route(state: PolicyState) -> bool:
    """Whether market and blacksmith are the short way to the Castle Age: 325 wood, not 500
    with a barracks and a range, and the market turns spare food into wood. In the
    open only with more food still, as soldiers wait for it: 965 food and 260 gold lay there at 21:08 for want of wood (match SS)."""
    least = _FOOD_PLENTY if state.walls_drawn > 0 else _FOOD_PLENTY_IN_THE_OPEN
    return state.food >= least


def _feudal_steps(
    state: PolicyState, possible: Collection[str], *, late: bool = False
) -> list[str]:
    """What the Feudal Age wants now: growth, its two cheap upgrades, two buildings."""
    town = (state.villagers or 0) + state.pending_villagers
    # The Town Center can't train while it researches the Castle Age.
    paid = _castle_paid(state)
    growing = town < _FEUDAL_VILLAGERS and not paid
    on_order = max(state.pending_population - state.pending_villagers, 0)
    guard = (state.military or 0) + on_order
    # Two scouts at 16:20 are an attack too: for them the barracks took the market's wood,
    # and the age waited with 750 food and 217 gold in the bank (23 December).
    # With 1,065 food and 524 gold at 19:30 soldiers took the food 50 s before the archery
    # range stood, and the age was never paid (23 December).
    near = (
        not _castle_buildings(state)
        and state.food >= _CASTLE_FOOD_NEAR
        and state.gold >= _CASTLE_GOLD_NEAR
    )
    # Behind closed walls the age comes first: 20 soldiers never held a raid of 40.
    # None are ordered here even under attack: five militia took 300 food and 70 gold for a
    # few archers at 17:00, and the age came later (match TT).
    # The same while the ring's stone lies ready and only the age's buildings go first: militia
    # took the gold for the age from 14:30 on (25 December).
    ring_next = state.uncommitted("stone") >= WALL_STONE and not state.under_attack
    behind_walls = state.walls_drawn > 0 or not ring_wanted() or ring_next
    saves_from = _CASTLE_SAVES_FROM if ring_wanted() else _CASTLE_SAVES_FROM_IN_THE_OPEN
    armed = paid or (late and not near and not behind_walls)
    near_enough = state.food >= _CASTLE_SAVES_WITH_FOOD or town >= _CASTLE_SAVES_ANYWAY_FROM
    saves = near_enough and state.food < _castle_price(state, "food") + _FOOD_FOR_TWO
    # Its two buildings come first: with neither, 820 food was saved from 18:54 on and the
    # town stood at 36 villagers for two minutes (25 December).
    if not armed and town >= saves_from and saves and not _castle_buildings(state):
        growing = False
    # The first raid beaten, the next one comes with the units of the Castle Age.
    saving = (
        not paid
        and guard >= _SOLDIERS_BEFORE_CASTLE
        and town >= _CASTLE_SAVES_FROM
        and not _castle_buildings(state)
    )
    if saving:
        growing = False
    steps: list[str] = ["advance_to_castle"]
    few = state.pending_villagers == 0 or (
        state.pending_villagers == 1 and state.uncommitted("food") >= _FOOD_FOR_TWO
    ) or (state.pending_villagers == 2 and state.uncommitted("food") >= _FOOD_FOR_THREE)
    if growing and few:
        steps.append("queue_villager")
    steps.append("build_house")
    if too_few_farmers(state) and state.food < _FOOD_ENOUGH_FOR_NOW:
        steps.append("build_farm")
    if not armed:
        steps.append("research_double_bit_axe")
        # Farms first, until enough have food; then the two buildings the age asks for.
        if state.villager_jobs.get("food", 0) < _FARMERS_BEFORE_BARRACKS:
            steps += ["build_farm"] if _lacking(state) == "food" else []
        if town >= _CAMP_FROM:
            steps.append("build_lumber_camp")
        steps += ["build_mill", *_castle_buildings(state)]
        if not _castle_buildings(state):
            steps.append("build_tower")  # From the stone nobody has a use for yet.
        steps += _spare_soldiers(state) if on_order < _GUARD_ON_ORDER else []
    else:
        due = [] if paid else _castle_buildings(state)
        if due and _market_route(state):
            steps += due
        steps.append("build_barracks")
        # 426 wood lay there at 17:00 while the barracks was built, which the range waits for.
        smith = guard >= _SMITH_FROM or state.uncommitted("wood") >= _WOOD_FOR_RANGE_AND_SMITH
        steps += [b for b in due if smith or b == "build_archery_range"]
        steps.append("build_tower")
    ranged = "archery_range" in state.buildings_seen
    most_on_order = _GUARD_ON_ORDER * (2 if ranged else 1)
    more_soldiers = armed and not saving and guard < _GUARD and on_order < most_on_order
    second_due = armed and not paid and _second_range_due(state, guard)
    if second_due:
        steps.append("build_archery_range")
        # What is on order keeps the first range busy until the wood is there.
        more_soldiers = more_soldiers and on_order < _ON_ORDER_WHILE_SAVING
    if more_soldiers:
        if ranged:
            # The raids are mostly archers, and a skirmisher costs no gold for the next age.
            steps += ["train_skirmisher", "train_archer"]
        # Spearmen take a skirmisher's wood and do nothing against archers.
        if not ranged and not (_range_due(state, guard) and _unpaid("archery_range", state)):
            steps.append("train_spearman")
    if armed and _range_due(state, guard):
        steps.append("build_archery_range")  # The second one too, once wood is left over.
    if more_soldiers and state.uncommitted("food") >= _FOOD_FOR_MILITIA:
        steps.append("train_militia")
    steps += ["research_double_bit_axe", "research_horse_collar"]
    if guard >= _ARROWS_FROM:
        steps.append("research_fletching")  # The Town Center's arrows gain by it too.
    if guard >= _ARMOR_FROM and ranged:
        steps.append("research_padded_archer_armor")
    if town >= _CAMP_FROM:
        steps.append("build_lumber_camp")
    lacking = _lacking(state)
    if "mill" in state.used_up:
        steps.append("build_mill")
    if state.idle_present:
        steps += [f"assign_{lacking}"] if lacking != "food" else ["build_farm", "assign_food"]
        steps += ["assign_wood", "assign_food", "assign_gold"]
    elif lacking == "food":
        steps.append("build_farm")
    steps += ["build_mill", "build_mining_camp", "build_blacksmith"]
    steps += ["build_market", *_moves(state, lacking)]
    if growing:
        steps.append("queue_villager")
    if farms_deserted(state):
        steps = [s for s in steps if s != "build_farm"]
    if (
        _unpaid("barracks", state)
        and not _market_route(state)
        and state.villager_jobs.get("food", 0) >= _FARMERS_WITHOUT_MORE_FARMS
    ):
        # With 177 wood at 13:39 a farm came before the first soldiers' house, and the
        # horsemen before both were done (24 December).
        if state.uncommitted("wood") < _BARRACKS_PRICE + _CAMP_PRICE:
            steps = [s for s in steps if s not in _WAIT_FOR_BARRACKS | {"research_horse_collar"}]
        steps.insert(steps.index("build_house") + 1, "build_barracks")
    if (
        guard < _FIRST_GUARD
        and not paid
        and not ranged
        and town < _FIRST_GUARD_UP_TO
        and state.food < _CASTLE_FOOD_NEAR
        and "barracks" in state.buildings_seen
    ):
        # In every plan, and before the ring: the first horsemen come at 14:20.
        steps = [s for s in steps if s != "train_spearman"]
        if on_order < _GUARD_ON_ORDER:
            steps.insert(steps.index("build_house"), "train_spearman")
    range_first = (
        guard >= _FIRST_GUARD
        and not paid
        and not near
        and not _market_route(state)
        and state.gold >= _GOLD_FOR_ARCHERS
        and (
            state.villager_jobs.get("food", 0) >= _FARMERS_BEFORE_RANGE
            or state.gold >= _GOLD_UNSPENT
        )
        and "barracks" in state.buildings_seen
        and _unpaid("archery_range", state)
    )
    if range_first:
        # 220 to 360 gold lay there from 18:00 while farms and a mining camp took the wood,
        # and the raid of 21:30 met nobody who shoots (match ZZ, 24 December).
        if state.uncommitted("wood") < _RANGE_PRICE:
            steps = [s for s in steps if s not in _WAIT_FOR_RANGE]
        steps = [s for s in steps if s != "build_archery_range"]
        steps.insert(steps.index("build_house") + 1, "build_archery_range")
    archers_first = False
    if ranged and not armed and not near and guard < _GUARD_BEHIND_WALLS and on_order < _GUARD_ON_ORDER:
        archers = archers_first = state.uncommitted("gold") >= _castle_price(state, "gold") + _ARCHER_GOLD
        shooters = ["train_archer", "train_skirmisher"] if archers else ["train_skirmisher"]
        steps = [s for s in steps if s not in shooters]
        at = steps.index("build_house") + 1
        steps[at:at] = shooters
    if (
        ranged
        and not armed
        and on_order < _GUARD_ON_ORDER
        and state.uncommitted("wood") >= _WOOD_FOR_SPARE_ARCHERS
        and state.uncommitted("gold") >= _castle_price(state, "gold") + _ARCHER_GOLD
    ):
        # They take nothing the next age asks for: 613 wood and 400 gold lay there at 23:58
        # while the food for it was gathered (24 December).
        steps = ["advance_to_castle", "train_archer", *(s for s in steps if s not in {"advance_to_castle", "train_archer"})]
    if state.uncommitted("stone") < _STONE_FOR_TOWER or not state.walls_drawn:
        steps = [s for s in steps if s != "build_tower"]
    if _camp_due(state):
        # Known at 15:58, built at 20:04: a collar, two houses and the barracks came first,
        # while each cutter brought half of what he could (23 December).
        # With 560 wood banked it must hold nothing back: no barracks stood at 22:50, and the
        # Castle Age waited for it with 1,245 food (match NN).
        if state.uncommitted("wood") < _CAMP_PRICE:
            waiting = _WAIT_FOR_BARRACKS if state.under_attack else _WAIT_FOR_CAMP
            steps = [s for s in steps if s not in waiting]
        elif "build_lumber_camp" in possible:
            steps.insert(steps.index("build_house") + 1, "build_lumber_camp")
    if not armed:
        due = _castle_buildings(state)
        if "build_market" not in due:  # It once took the archery range's place and wood.
            steps = [s for s in steps if s != "build_market"]
        if due:
            steps = [s for s in steps if s != "research_horse_collar"]
        if any(_saves_for(order.removeprefix("build_"), state, possible) for order in due):
            steps = [s for s in steps if s not in _WAIT_FOR_CASTLE_BUILDINGS]
    elif (second_due and state.villager_jobs.get("food", 0) >= _FEUDAL_FARMERS) or _saves_for("barracks", state, possible) or (
        _range_due(state, guard) and _saves_for("archery_range", state, possible)
    ):
        steps = [s for s in steps if s not in _WAIT_FOR_BARRACKS]
    if paid and guard < _GUARD:
        # A market right after the age was paid took the wood of seven skirmishers.
        steps = [s for s in steps if s != "build_market"]
    if _castle_buildings(state) and state.food >= _FOOD_ENOUGH_FOR_NOW:
        # 497 food and 390 gold at 20:57, and no barracks at 22:33 with 830 food: thirteen
        # farms took the wood of the buildings the Castle Age asks for (match QQ).
        both = _camp_due(state) and state.uncommitted("wood") >= _CAMP_PRICE + _BARRACKS_PRICE
        steps = [
            s for s in steps
            if s not in _WAIT_FOR_THE_AGE or (both and s == "build_lumber_camp")
        ]
    if (
        not paid
        and not _castle_buildings(state)
        and _unpaid("market", state)
        and state.uncommitted("wood") >= _WOOD_FOR_THE_MARKET
        and state.food <= _castle_price(state, "food") - _FOOD_WORTH_A_MARKET
    ):
        # 690 wood lay there from 23:00 to 25:00 while 150 food were missing for the age, and
        # the raid of the Castle Age came first (24 December). It turns the one into the other.
        steps.insert(steps.index("advance_to_castle") + 1, "build_market")
    if _gold_lies_idle(state) and _unpaid("market", state):
        # It turns gold into the food that is missing: 1,300 gold lay there at 26:00 while
        # ten farmers saved up for the Castle Age for six minutes (24 December).
        steps = [s for s in steps if s != "build_market"]
        steps.insert(steps.index("advance_to_castle") + 1, "build_market")
        if state.uncommitted("wood") < _MARKET_PRICE:
            steps = [s for s in steps if s not in _WAIT_FOR_MARKET]
    if spare_miners := _spare_miners(state, possible):
        steps = [s for s in steps if s != spare_miners]
        steps.insert(steps.index("advance_to_castle") + 1, spare_miners)
    if replant_wood(state) and "research_horse_collar" in possible:
        # Each farm then feeds nearly half as long again, for the wood of one. It came at
        # 28:00, after every farm had worn out once (25 December).
        steps = [s for s in steps if s != "research_horse_collar"]
        steps.insert(steps.index("build_house"), "research_horse_collar")
    if (
        "research_double_bit_axe" in possible
        and not state.under_attack
        and state.villager_jobs.get("wood", 0) >= _CUTTERS_FOR_THE_AXE
    ):
        # Ten cutters bring its 50 wood back in under two game minutes. The rules that save
        # wood held it back from 13:00 to 19:58, with 470 to 670 food in the bank and every
        # building waiting for wood (25 December).
        steps = [s for s in steps if s != "research_double_bit_axe"]
        steps.insert(steps.index("advance_to_castle") + 1, "research_double_bit_axe")
    if range_first or archers_first:  # Archers eat nothing: the farms wait this once, also with little food.
        return steps
    return [*_against_hunger(state, lacking), *steps]


_CUTTERS_FOR_THE_AXE = 6
# Below this much food the wood in the bank buys nothing but farms.
_HUNGRY_FEUDAL = 120
_HUNGRY_LACKS = 2


def _against_hunger(state: PolicyState, lacking: ResourceKind) -> list[str]:
    """Farms before all else while food holds everything up. They came after soldiers, camps
    and ranges: nine farmed where eighteen were wanted, with 20 to 60 food and 560 wood in
    the bank for three minutes (23 December)."""
    short = opening_allocation(state).targets["food"] - state.villager_jobs.get("food", 0)
    if lacking != "food" or short < _HUNGRY_LACKS or state.uncommitted("food") >= _HUNGRY_FEUDAL:
        return []
    if farms_deserted(state):
        return []
    return [*(["build_mill"] if "mill" in state.used_up else []), "build_farm"]


def _spare_soldiers(state: PolicyState) -> list[str]:
    """Soldiers from what lies in the bank beyond the price of the Castle Age: 200 food and
    230 gold lay there from 18:28 while the barracks stood idle (23 December)."""
    if state.uncommitted("food") < _castle_price(state, "food") + _FOOD_FOR_TWO:
        return []
    spare = ["train_skirmisher"] if not _castle_buildings(state) else []
    if state.uncommitted("gold") >= _castle_price(state, "gold") + _MILITIA_GOLD:
        spare.append("train_militia")
    return spare


def _gold_lies_idle(state: PolicyState) -> bool:
    return state.uncommitted("gold") >= _GOLD_FOR_THE_MARKET


_GOLD_FOR_THE_MARKET, _MARKET_PRICE = 450, 175
_WAIT_FOR_MARKET = frozenset({
    "build_mill", "build_lumber_camp", "build_mining_camp", "build_blacksmith", "build_tower",
    "research_horse_collar", "research_double_bit_axe", "train_skirmisher", "train_spearman",
})
_MILITIA_GOLD = 40
_WAIT_FOR_CASTLE_BUILDINGS = frozenset({"build_farm", "research_horse_collar"})
_WAIT_FOR_BARRACKS = frozenset(
    {"build_farm", "build_mill", "build_blacksmith", "build_market", "research_double_bit_axe"}
)
_WAIT_FOR_THE_AGE = frozenset({
    "build_farm", "build_lumber_camp", "build_mill", "build_mining_camp", "build_tower",
    "research_double_bit_axe", "research_horse_collar",
})
_CAMP_PRICE = 100
_BARRACKS_PRICE = 175
_RANGE_PRICE = 175
_GOLD_FOR_ARCHERS, _ARCHER_GOLD = 120, 45
_FARMERS_BEFORE_RANGE = 6
_GUARD_BEHIND_WALLS = 14
_GOLD_UNSPENT = 250
_WOOD_FOR_THE_MARKET, _FOOD_WORTH_A_MARKET = 350, 150
_WOOD_FOR_SPARE_ARCHERS = 250
_WAIT_FOR_RANGE = _WAIT_FOR_BARRACKS | {
    "build_mining_camp", "build_lumber_camp", "research_horse_collar", "build_tower",
}
_WAIT_FOR_CAMP = _WAIT_FOR_BARRACKS | {
    "build_barracks", "build_archery_range", "research_horse_collar"
}


def _range_due(state: PolicyState, guard: int) -> bool:
    """Whether the archery range is what the guard needs next."""
    return "barracks" in state.buildings_seen and guard >= _SPEARMEN_FIRST


def _second_range_due(state: PolicyState, guard: int) -> bool:
    """Whether a second archery range is worth more than the next skirmishers: a single one
    never stood still and made 26 in ten minutes, too few for two enemies (23 December)."""
    return (
        "archery_range" in state.buildings_seen
        and "archery_range" not in state.building_purchases | state.pending_buildings
        and state.building_counts.get("archery_range", 1) < 2
        and guard >= SOLDIERS_BEFORE_SECOND_RANGE
        and "build_archery_range" not in state.suppressed_actions
    )


def _unpaid(building: str, state: PolicyState) -> bool:
    """Whether the building is still to be paid, and can be built as far as is known."""
    return (
        building not in state.buildings_seen | state.building_purchases | state.pending_buildings
        and f"build_{building}" not in state.suppressed_actions
    )


def _saves_for(building: str, state: PolicyState, possible: Collection[str]) -> bool:
    """Whether the building is still to be paid: cheaper things would take its wood."""
    return (
        _unpaid(building, state)
        and f"build_{building}" not in possible
        and state.villager_jobs.get("food", 0) >= _FARMERS_BEFORE_BARRACKS
    )


def _loom_costs_nothing(state: PolicyState, town: int, *, paid: bool) -> bool:
    """Whether the Town Center would stand still during loom: before the Feudal Age is
    paid, or while the food for a villager is missing. It costs gold only."""
    if paid or town < _LOOM_FROM or state.pending_villagers:
        return False
    return town >= _VILLAGERS or state.uncommitted("food") < 50


def _camp_due(state: PolicyState) -> bool:
    """Whether the cutters walk far, and nothing keeps their next camp from being built."""
    return (
        "lumber_camp" in state.used_up
        and "lumber_camp" not in state.building_purchases | state.pending_buildings
        and "build_lumber_camp" not in state.suppressed_actions
        and state.villager_jobs.get("wood", 0) >= _THEN_ON_WOOD
        and state.villager_jobs.get("food", 0) >= _FED_FROM
    )


def _camp_provided(state: PolicyState) -> bool:
    return _provided("lumber_camp", state)


def _provided(building: str, state: PolicyState) -> bool:
    """Whether the building stands or is paid for, or can't be built just now."""
    return (
        building in state.buildings_seen | state.building_purchases | state.pending_buildings
        or f"build_{building}" in state.suppressed_actions
    )


def _berries(state: PolicyState) -> bool:
    """Whether berries grow by the Town Center. Their mill then comes before the lumber
    camp: with the camp first four sheep were eaten at 3:40, the mill stood at 5:20, and
    the town stayed at 14 for two minutes (23 December)."""
    if state.berries_on_map is not None:
        return state.berries_on_map  # One look takes a tree for a bush now and then.
    return "berry_bush" in state.visible_classes | (state.home_food or frozenset())


def _room(state: PolicyState) -> int:
    return (state.population_cap or 0) - (state.population or 0) - state.pending_population


def _nobody_feeds(state: PolicyState) -> bool:
    """Whether the town has work for all but next to nobody on food. The food remembered
    at home is then out of reach: with berries at the edge of the view 11 villagers
    chopped wood and none ate, and neither berries nor farms came (23 December)."""
    return (state.villagers or 0) >= _FED_FROM and state.villager_jobs.get("food", _ON_SHEEP) < 3


def _farms_ahead(state: PolicyState) -> bool:
    """Whether spare wood should become a farm before the free food ends. On 23 December
    11 villagers finished the berries at once with no farm standing: 280 wood had lain
    idle, 11 villagers stood still and the Feudal Age came two minutes late."""
    hungry = state.food < _HUNGRY and state.uncommitted("wood") >= _WOOD_FOR_THE_HUNGRY
    return (
        ((state.villagers or 0) >= _FARMS_FROM or (hungry and "mill" in state.buildings_seen))
        and state.building_counts.get("farm", 0) < _FARMS_AHEAD
        and state.uncommitted("wood") >= _FARMS_AHEAD_WOOD
        and _camp_provided(state)
    )


def _mill_from(state: PolicyState) -> int:
    """The size of the town that needs the mill: beside berries, or for farms."""
    if _nobody_feeds(state):
        return _FED_FROM
    if _berries(state):
        return _MILL_FROM
    eaten = not _free_food(state) and state.villager_jobs.get("food", 0) < 3
    return _THEN_ON_WOOD * 2 if eaten else _MILL_WITHOUT_BERRIES_FROM


def _lacking(state: PolicyState) -> ResourceKind:
    """Which resource is short of villagers: food before gold, and wood gets the rest."""
    wanted, jobs = opening_allocation(state).targets, state.villager_jobs
    least = _least_on_wood(state) if state.age == "Feudal Age" else 0
    if "wood" in jobs and jobs["wood"] * 2 < least:
        return "wood"
    short = (kind for kind in ("food", "gold") if jobs.get(kind, 0) < wanted[kind])
    return next(short, "wood")


def _moves(state: PolicyState, lacking: ResourceKind) -> list[str]:
    """The order to move a worker, when its resource lacks at least two. For one alone they
    were sent from food to wood and back, 2 to 5 s for each order (23 December)."""
    short = opening_allocation(state).targets[lacking] - state.villager_jobs.get(lacking, 0)
    return [f"reassign_to_{lacking}"] if short >= _LEAST_MOVE else []


_LEAST_MOVE = 2


def _spare_miners(state: PolicyState, possible: Collection[str]) -> str | None:
    """The order that takes a miner nobody needs to where most are missing. Six mined from
    12:00 on, where three were wanted and then none: 940 gold lay there at 20:00, and the
    archery range had waited until 19:24 for its wood (24 December). With no farm free for
    them eleven mined on to 1,400 gold, though wood was short as well."""
    wanted, jobs = opening_allocation(state).targets, state.villager_jobs
    if jobs.get("gold", 0) - wanted["gold"] < _LEAST_MOVE:
        return None
    lacks = {kind: wanted[kind] - jobs.get(kind, 0) for kind in ("wood", "food")}
    short = sorted((k for k in lacks if lacks[k] >= _LEAST_MOVE), key=lambda k: -lacks[k])
    orders = [f"reassign_to_{kind}" for kind in short]
    # As a group they go from camp to camp, to the wood; new farms take their hands there.
    if "reassign_to_wood" in possible:
        orders.append("reassign_to_wood")
    return next((order for order in orders if order in possible), next(iter(orders), None))


def _farms_due(state: PolicyState, possible: Collection[str]) -> bool:
    """Whether farms must feed the town: nothing free is left, or it is large enough."""
    free_food = _free_food(state) or "assign_food" in possible
    return (state.villagers or 0) >= _FARMS_FROM or not free_food


def _free_food(state: PolicyState) -> bool:
    """Whether sheep or berries are left. Only a view of the Town Center proves none."""
    return bool(FREE_FOOD & state.visible_classes) or state.home_food != frozenset()


__all__ = [
    "FETCH_SHEEP",
    "HERD_SHEEP",
    "first_house",
    "opening_allocation",
    "opening_errand",
    "opening_order",
    "opening_runs",
]
