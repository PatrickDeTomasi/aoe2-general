"""An attack on the own base is noticed without the detector, and answered.

On 22 December a base of 123 people was destroyed in two minutes. The detector named three
enemy soldiers in the whole game, so no alarm came, and the army was sent out seven times.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from gameplay_agent import attack_warning, executor, roster
from gameplay_agent.base_watch import BaseWatch, near_base
from gameplay_agent.goals import EMERGENCY_GOAL, GoalManager
from gameplay_agent.live_tests import _warned_early
from gameplay_agent.players import AttackOrder, MinimapReading, PlayerGroup, Threat
from gameplay_agent.policy.candidates import candidate_by_id, eligible, feasible_candidates
from gameplay_agent.policy.catalog import BY_ID, DEFEND_BASE
from gameplay_agent.policy.fallback import soldiers_first
from gameplay_agent.policy.reading import ALL_BACK_TO_WORK_CANDIDATE, due_reading
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.roster import Player, Roster

_FIXTURES = Path(__file__).parent / "fixtures" / "hud_1080"
# Places and sizes as the minimap showed them at 13:20 that day.
_BASE = PlayerGroup("blue", (1782, 1022), 156, (0.78, 0.47))
_RAIDERS = PlayerGroup("green", (1764, 1013), 15, (0.75, 0.55))
_THEIR_BASE = PlayerGroup("green", (1650, 996), 36, (0.42, 0.7))


@pytest.fixture(autouse=True)
def _two_enemies():
    roster.set_current(Roster((
        Player("Me", "blue", 1, 1, "own"), Player("Attila", "red", 1, 1),
        Player("Viracocha", "green", 1, 1),
    )))
    yield
    roster.set_current(None)


def _screen(name: str) -> np.ndarray:
    corner = cv2.imread(str(_FIXTURES / f"{name}.png"))[..., ::-1]
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[: corner.shape[0], : corner.shape[1]] = corner
    return frame


# --- the minimap with every resource reading

_COMING = PlayerGroup("green", (1700, 1005), 40, (0.5, 0.7))


def test_a_troop_on_its_way_is_noted_once():
    watch = BaseWatch()
    assert watch.troop_comes(0.0, (_BASE, _COMING), 24) == _COMING
    assert watch.troop_comes(1.0, (_BASE, _COMING), 24) is None
    assert watch.troop_comes(15.0, (_BASE, _COMING), 24) is None
    assert watch.troop_comes(60.0, (_BASE, _COMING), 24) == _COMING  # Another one.


def test_a_scout_or_a_far_base_is_no_troop():
    watch = BaseWatch()
    scout = PlayerGroup("green", (1700, 1005), 8, (0.7, 0.5))
    far = PlayerGroup("green", (1500, 1005), 90, (0.1, 0.5))
    assert watch.troop_comes(0.0, (_BASE, scout, far), 24) is None
    assert watch.troop_comes(0.0, (_COMING,), 24) is None  # No own base shows.


def test_the_live_check_measures_the_warning_time():
    alarms = [{"event": "alarm_triggered", "at": t} for t in (100.0, 300.0)]
    troops = [{"event": "enemy_troop_near", "at": t} for t in (80.0, 290.0)]
    good, detail = _warned_early([*alarms, *troops])
    assert good and detail.startswith("20, 10 s")
    assert not _warned_early(alarms)[0]


# --- the game's warning


@pytest.mark.parametrize(
    ("picture", "color"),
    [("attack_warning_red", "red"), ("attack_warning_green", "green"), ("messages_no_warning", None)],
)
def test_the_warning_names_the_attacker(picture, color):
    assert attack_warning.look(_screen(picture)) == color


def test_a_teammates_colour_is_no_warning():
    roster.set_current(Roster((
        Player("Me", "blue", 1, 1, "own"), Player("Viracocha", "green", 1, 1, "ally"),
    )))
    assert attack_warning.look(_screen("attack_warning_green")) is None


# --- the signs together


def _watch(villagers: list[int], people: list[int] | None = None) -> BaseWatch:
    """One reading each half second, the last one at time 100."""
    watch = BaseWatch()
    people = people or [v + 30 for v in villagers]
    for n, (v, p) in enumerate(zip(villagers, people, strict=True)):
        watch.note_counts(100 - (len(villagers) - 1 - n) * 0.5, v, p)
    return watch


def test_villagers_dying_one_after_the_other_raise_the_alarm():
    watch = _watch([87, 87, 86, 85, 84, 83, 82])
    assert watch.look(100, (_BASE,), army_sent_at=95)
    assert watch.reason == "4 villagers lost"


@pytest.mark.parametrize(
    "readings",
    [[38, 38, 30, 30, 38], [38, 38, 30, 30, 30], [45, 45, 4, 45, 45], [30, 30, 31, 31, 32], [37, 37, 38, 38, 30, 30], [50, 49, 50, 49]],
)
def test_misread_numbers_raise_none(readings):
    assert not _watch(readings).look(100, (_BASE,), army_sent_at=None)


def test_a_warning_counts_with_an_enemy_near_the_base():
    watch = _watch([50] * 4)
    watch.note_warning(100, "green")
    assert not watch.look(100, (_BASE, _THEIR_BASE), army_sent_at=95)
    assert watch.look(100, (_BASE, _THEIR_BASE, _RAIDERS), army_sent_at=95)


def test_a_misread_villager_count_raises_none():
    """The count once went 102, 52, 0 while nobody died."""
    watch = BaseWatch()
    for at, villagers in enumerate((102, 102, 102, 52, 0, 0)):
        watch.note_counts(float(at), villagers, 153 + at)
    assert not watch.villagers_dying(5.0)


def test_two_dead_are_enough_while_an_enemy_stands_near():
    readings = [25, 25, 24, 23, 23]
    assert not _watch(readings).look(100, (_BASE,), army_sent_at=None)
    watch = _watch(readings)
    assert watch.look(100, (_BASE, _TROOP), army_sent_at=None)
    assert watch.reason == "2 villagers lost"


def test_soldiers_lost_far_away_raise_none():
    fewer = [80, 80, 79, 78, 77, 76]
    watch = _watch([50] * 6, fewer)
    watch.note_warning(100, "green")
    assert not watch.look(100, (_BASE,), army_sent_at=60)
    assert watch.look(100, (_BASE,), army_sent_at=None)


def test_the_alarm_holds_a_little_and_ends():
    watch = _watch([87, 87, 86, 85, 84, 83, 82])
    assert watch.look(100, (_BASE,), None)
    assert watch.active(110)
    assert not watch.look(130, (_BASE,), None)


def test_the_nearest_enemy_is_the_place_to_defend():
    assert near_base((_BASE, _THEIR_BASE, _RAIDERS)) is _RAIDERS
    assert near_base((_BASE, _THEIR_BASE)) is None


def test_the_emergency_goal_asks_for_more_soldiers_than_there_are():
    goals = GoalManager()
    goals.check_alarm([], {}, raid=True, military=36)
    assert next(g for g in goals.active_goals if g.name == EMERGENCY_GOAL).target == 46


# --- the answer


def _town(**changes) -> PolicyState:
    state = PolicyState(
        age="Imperial Age", food=3500, wood=600, gold=300, population=90, population_cap=145,
        villagers=55, idle_present=True, idle_count=4, minimap_groups=(_BASE, _THEIR_BASE),
        buildings_seen=frozenset({"town_center", "barracks", "stable", "lumber_camp"}),
        visible_classes=frozenset({"tree", "villager"}),
    )
    return replace(state, **changes)


def test_under_attack_the_army_stays_and_soldiers_come_before_villagers():
    calm, attacked = _town(), _town(under_attack=True)
    assert candidate_by_id("attack_green", calm) and candidate_by_id("queue_villager", calm)
    assert candidate_by_id("attack_green", attacked) is None
    assert candidate_by_id("queue_villager", attacked) is None
    assert soldiers_first(feasible_candidates(calm), calm) is None
    chosen = soldiers_first(feasible_candidates(attacked), attacked)
    assert chosen is not None and chosen.id.startswith("train_")
    enough = replace(attacked, pending_population=5)
    assert soldiers_first(feasible_candidates(enough), enough) is None


def test_a_small_town_under_attack_still_makes_villagers():
    assert candidate_by_id("queue_villager", _town(under_attack=True, villagers=12))


def test_while_the_bell_rings_no_villager_is_given_work():
    assert candidate_by_id("assign_wood", _town())
    inside = _town(bell_rung=True)
    assert not [c.id for c in feasible_candidates(inside) if c.id.startswith(("assign", "build"))]
    assert due_reading(replace(inside, bell_done=True)) is ALL_BACK_TO_WORK_CANDIDATE


def test_dying_villagers_are_defended_without_soldiers():
    threat = Threat((1782, 1022), time.monotonic())
    alone = _town(villagers=90, threat=threat)
    assert not eligible(BY_ID[DEFEND_BASE], alone)
    assert eligible(BY_ID[DEFEND_BASE], replace(alone, bell_wanted=True))


@pytest.fixture
def ledger():
    ledger = executor.ActionLedger()
    token = executor.bind_ledger(ledger)
    now = time.monotonic()
    ledger.population, ledger.population_known, ledger.villagers = (90, 145), True, 55
    ledger.age_known, ledger.current_age = True, "Imperial Age"
    ledger.buildings_confirmed.add("town_center")
    ledger.threat = Threat((1764, 1013), now)
    yield ledger
    executor.unbind_ledger(token)


def _dying(ledger) -> None:
    for n, villagers in enumerate((60, 60, 59, 58, 57, 56, 55)):
        ledger.base_watch.note_counts(time.monotonic() - 3 + n * 0.5, villagers, villagers + 30)
    ledger.base_watch.look(time.monotonic(), (_BASE,), None)


def _play(monkeypatch, ledger):
    """Record the keys; the Town Center opens on H."""
    keys, points = [], []

    async def execute(action):
        keys.append("+".join((*action.get("modifiers", ()), action["key"])))
        ledger.note_input()
        ledger.selected_unit = "town_center" if action["key"] == "h" else ledger.selected_unit
        ledger.selected_at_revision = ledger.input_revision
        return executor.ActionResult(True, "")

    async def shows(_icon, _capture, _looks=3):
        return True

    async def click(point):
        points.append(point)

    monkeypatch.setattr(executor, "execute_action", execute)
    monkeypatch.setattr(executor, "_grid_shows", shows)
    monkeypatch.setattr(executor, "_click_frame_point", click)
    monkeypatch.setattr(executor, "_preview_capture_fn", object())
    ledger.select_all.moves = 2  # Only the "Go to" keys are used.
    return keys, points


def test_a_raid_that_kills_no_villagers_calls_no_attack_home(monkeypatch, ledger):
    ledger.last_attack = AttackOrder("green", time.monotonic() - 5, 36)
    keys, _points = _play(monkeypatch, ledger)
    asyncio.run(executor._handle_defend_base({}, ""))
    assert keys and "shift+," not in keys


def test_an_army_sent_away_is_called_home_once(monkeypatch, ledger):
    _dying(ledger)
    ledger.current_age = "Dark Age"  # No bell in between.
    ledger.last_attack = AttackOrder("green", time.monotonic() - 5, 36)
    keys, points = _play(monkeypatch, ledger)
    assert asyncio.run(executor._handle_defend_base({}, "")).success
    assert keys == ["shift+,", "r"]
    assert points == [(1764, 1013)]
    keys.clear()
    asyncio.run(executor._handle_defend_base({}, ""))
    assert keys[0] == "ctrl+,"


def test_the_bell_rings_for_dying_villagers_and_is_ended(monkeypatch, ledger):
    keys, _points = _play(monkeypatch, ledger)
    asyncio.run(executor._handle_defend_base({}, ""))
    assert "b" not in keys
    _dying(ledger)
    assert not executor.ledger_policy_state(ledger).bell_wanted  # Behind so many soldiers.
    ledger.villagers = ledger.population[0] - 8
    keys.clear()
    asyncio.run(executor._handle_defend_base({}, ""))
    assert keys[:2] == ["h", "b"]
    state = executor.ledger_policy_state(ledger)
    assert (state.under_attack, state.bell_rung, state.bell_wanted, state.bell_done) == (
        True, True, False, False,
    )
    ledger.bell_rung_at -= 60
    assert not executor.ledger_policy_state(ledger).bell_done  # They still die.
    ledger.base_watch.signed_time -= 13
    assert executor.ledger_policy_state(ledger).bell_done
    keys.clear()
    assert asyncio.run(executor._handle_all_back_to_work({}, "")).success
    assert keys == ["h", "v", "b"]  # The bell off too, or the next ring only does that.
    state = executor.ledger_policy_state(ledger)
    assert (state.bell_rung, state.bell_wanted) == (False, False)  # They work for a while first.


_TROOP = PlayerGroup("red", _BASE.point, 27, _BASE.place)


def _attacked_by(ledger, *groups, at=None):
    """The game warns, and the minimap shows these groups."""
    now = time.monotonic() if at is None else at
    ledger.minimap = MinimapReading((_BASE, *groups), now)
    ledger.base_watch.note_warning(now, "red")
    ledger.base_watch.troop_comes(now, (_BASE, *groups), 24)
    ledger.base_watch.look(now, (_BASE, *groups), None)


def test_a_troop_in_a_base_without_soldiers_rings_the_bell_at_once(ledger):
    ledger.population, ledger.villagers = (36, 45), 35
    _attacked_by(ledger)
    assert not executor.ledger_policy_state(ledger).bell_wanted  # A lone unit shows as none.
    _attacked_by(ledger, _TROOP)
    ledger.defer_action(DEFEND_BASE, 8.0, "soldiers just sent")
    state = executor.ledger_policy_state(ledger)
    assert state.bell_wanted
    assert eligible(BY_ID[DEFEND_BASE], state)  # Not after 8 s.
    ledger.villagers = 30  # Six soldiers at the Town Center: the others work on behind them.
    assert not executor.ledger_policy_state(ledger).bell_wanted


def test_the_bell_rings_in_the_dark_age_only_once_villagers_die(ledger):
    ledger.current_age, ledger.population, ledger.villagers = "Dark Age", (26, 35), 25
    _attacked_by(ledger, _TROOP)
    assert not executor.ledger_policy_state(ledger).bell_wanted
    _dying(ledger)
    assert executor.ledger_policy_state(ledger).bell_wanted


def test_the_bell_rings_behind_walls_that_are_only_drawn(ledger):
    ledger.population, ledger.villagers, ledger.walls_drawn = (30, 45), 27, 1
    _dying(ledger)
    assert executor.ledger_policy_state(ledger).bell_wanted


def test_a_bell_nobody_heard_is_rung_again(ledger):
    """Every second ring switched off a bell that was still on, and 7 villagers died."""
    now = time.monotonic()
    ledger.bell_rung_at, ledger.bell_working = now - 3, 28
    ledger.worker_counts = {"food": 12, "wood": 13, "gold": 3}
    assert not executor._bell_wanted(ledger, now)  # They need a moment.
    ledger.bell_rung_at = now - 6  # Cutters far out are still on their way.
    assert not executor._bell_wanted(ledger, now)
    ledger.bell_rung_at = now - 10
    assert executor._bell_wanted(ledger, now)
    ledger.worker_counts = {"food": 3, "wood": 12, "gold": 3}
    assert not executor._bell_wanted(ledger, now)


def test_the_bell_holds_while_enemies_stand_in_the_base_but_not_for_ever(ledger):
    now = time.monotonic()
    ledger.bell_rung_at = now - 20
    ledger.base_watch.signed_time = now - 30
    ledger.base_watch.seen_in_base = now - 2
    assert not executor._bell_done(ledger, now)
    ledger.bell_rung_at = now - 31
    assert executor._bell_done(ledger, now)  # All idle costs more than some of them.
    ledger.bell_rung_at = now - 30
    ledger.base_watch.seen_in_base = now - 9
    assert executor._bell_done(ledger, now)
    ledger.base_watch.seen_in_base = now
    ledger.base_watch.signed_time = now - 91  # No fight for long: a tower of theirs.
    assert executor._bell_done(ledger, now)


@pytest.mark.parametrize(("villagers", "goes_out"), [(87, False), (55, True)])
def test_few_soldiers_wait_at_the_town_center(monkeypatch, ledger, villagers, goes_out):
    ledger.villagers, ledger.current_age = villagers, "Dark Age"  # No bell in between.
    _attacked_by(ledger, _TROOP)
    points = []

    async def order(point, _capture):
        points.append(point)
        return executor._ArmyOrders(1)

    monkeypatch.setattr(executor, "_order_idle_army", order)
    monkeypatch.setattr(executor, "_preview_capture_fn", object())
    assert asyncio.run(executor._handle_defend_base({}, "")).success
    assert points == [ledger.threat.point if goes_out else _BASE.point]


def test_a_unit_paid_long_ago_holds_no_money_back(ledger):
    """Four orders of 35 to 50 food, already paid, left the bank for one soldier at a time."""
    ledger.resources = {"food": 146, "wood": 116, "gold": 104, "stone": 0}
    ledger.known_resources = frozenset(ledger.resources)
    ledger.hud_revision = ledger.input_revision
    order = executor._note_pending_training("spearman")
    assert ledger.reservations()["food"] == 35
    ledger.pending_training = [
        replace(order, settle_deadline=order.settle_deadline - executor._UNIT_PAID_SECONDS)
    ]
    assert not +ledger.reservations()


def test_the_bell_stays_silent_in_the_dark_age(ledger):
    _dying(ledger)
    ledger.current_age = "Dark Age"
    assert not executor.ledger_policy_state(ledger).bell_wanted
