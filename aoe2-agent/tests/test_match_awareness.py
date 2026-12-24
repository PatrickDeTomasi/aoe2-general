"""Who plays, which enemy to fight, defence, the settings check and the live-test list."""

from __future__ import annotations

import asyncio
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from detection.inference.ownership import Owner, classify_entity
from gameplay_agent import (
    executor,
    game_files,
    live_tests,
    match_setup,
    match_watch,
    roster,
    scoreboard,
    startup_check,
)
from gameplay_agent.control import Control
from gameplay_agent.game_clock import GameClock
from gameplay_agent.goals import EMERGENCY_GOAL, GoalManager
from gameplay_agent.match_watch import MatchWatch
from gameplay_agent.minimap import read_minimap
from gameplay_agent.players import (
    AttackOrder,
    EnemySighting,
    PlayerGroup,
    Threat,
    best_target,
    enemy_named,
    enemy_sightings,
    raid,
)
from gameplay_agent.policy.candidates import eligible, feasible_candidates
from gameplay_agent.policy.catalog import BY_ID, DEFEND_BASE
from gameplay_agent.policy.fallback import _goal_actions, select_fallback
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.roster import Player
from PIL import Image

FRAME = Path(__file__).parent / "fixtures" / "hud_1080" / "imperial.jpg"


@pytest.fixture(autouse=True)
def _no_roster(monkeypatch):
    monkeypatch.delenv("AOE2_ALLIES", raising=False)
    scoreboard.forget()
    yield
    scoreboard.forget()


def _team_game(*, friend_or_foe: bool = False) -> roster.Roster:
    who = roster.assign(
        (
            Player("OurPlayer", "blue", 500, 900),
            Player("Brother", "yellow", 400, 900),
            Player("Mamadou", "red", 700, 1500),
            Player("Saladin", "purple", 800, 1500),
        ),
        "0urPlayer",
    )
    return roster.Roster(who.players, friend_or_foe=friend_or_foe)


def _group(color, place, area=100):
    return PlayerGroup(color, (int(place[0] * 1000), int(place[1] * 1000)), area, place)


# --- who is who


def test_teammates_share_a_team_score():
    who = _team_game()
    assert who.own.name == "OurPlayer"
    assert [p.name for p in who.of("ally")] == ["Brother"]
    assert [p.name for p in who.of("enemy")] == ["Mamadou", "Saladin"]


def test_players_without_a_team_are_enemies_even_with_equal_scores():
    who = roster.assign((Player("A", "blue", 471, 471), Player("B", "red", 471, 471)), "A")
    assert [p.name for p in who.of("enemy")] == ["B"]


def test_named_teammates_count_before_anyone_scores(monkeypatch):
    monkeypatch.setenv("AOE2_ALLIES", "Brother, Someone")
    who = roster.assign((Player("A", "blue", 0, 0), Player("Brother", "red", 0, 0)), "A")
    assert [p.name for p in who.of("ally")] == ["Brother"]


def test_an_ally_once_seen_stays_one():
    before = _team_game()
    players = tuple(Player(p.name, p.color, 10, 10) for p in before.players)
    assert [p.name for p in roster.assign(players, "OurPlayer", before).of("ally")] == ["Brother"]


def test_goal_targets_by_name_and_colour_never_reach_a_teammate():
    roster.set_current(_team_game())
    assert enemy_named("Mamadou") == "red"
    assert enemy_named("the purple player") == "purple"
    assert enemy_named("yellow") is None
    assert enemy_named("Brother") is None


def test_friend_or_foe_colours_mean_sides():
    roster.set_current(_team_game(friend_or_foe=True))
    assert roster.relationships() == {"blue": "own", "yellow": "ally", "red": "enemy"}
    assert enemy_named("Saladin") == "red"


def test_teammates_are_neither_sighted_nor_attackable():
    roster.set_current(_team_game())
    groups = (_group("blue", (0.1, 0.1)), _group("yellow", (0.2, 0.2)), _group("red", (0.9, 0.9)))
    assert [e.color for e in enemy_sightings(groups, {})] == ["red"]
    state = PolicyState(population=50, population_cap=60, villagers=20, minimap_groups=groups)
    assert eligible(BY_ID["attack_red"], state)
    assert not eligible(BY_ID["attack_yellow"], state)


# --- which enemy


def test_the_army_finishes_one_enemy_before_the_next():
    near, far = EnemySighting("red", 100, 100, 0.4), EnemySighting("purple", 100, 100, 0.9)
    assert best_target((far, near), None) == "red"
    assert best_target((far, near), AttackOrder("purple", 0.0, 100)) == "purple"
    beaten = EnemySighting("purple", 5, 100, 0.9)
    assert best_target((beaten, near), AttackOrder("purple", 0.0, 100)) == "red"
    assert best_target((EnemySighting("red", 0, 100, None),), None) is None


def test_a_goal_against_a_teammate_attacks_an_enemy_instead():
    from gameplay_agent.policy.advice import PolicyGoal

    roster.set_current(_team_game())
    groups = (_group("blue", (0.1, 0.1)), _group("yellow", (0.2, 0.2)), _group("red", (0.9, 0.9)))
    goal = PolicyGoal(
        name="attack", metric="enemy", target="yellow", priority=8, progress=0.0
    )
    assert _goal_actions(goal, PolicyState(minimap_groups=groups)) == ("attack_red",)


# --- reading the screen


def test_the_score_panel_and_the_own_civilization_are_read():
    rgb = np.asarray(Image.open(FRAME).convert("RGB"))
    players = scoreboard.read(rgb)
    assert [p.color for p in players] in (["blue", "red"], ["red", "blue"])
    assert roster.assign(players, "OurPlayer").own.color == "blue"
    assert all(p.score > 100 for p in players)


def test_a_screen_without_scores_lists_nobody():
    assert scoreboard.read(np.zeros((1080, 1920, 3), np.uint8)) == ()


def test_the_minimap_reads_only_the_colours_in_the_game():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[990:1000, 1745:1755] = (255, 0, 255)
    frame[960:970, 1745:1755] = (255, 130, 1)
    assert read_minimap(frame) == ()
    roster.set_current(_team_game())
    assert [g.color for g in read_minimap(frame)] == ["purple"]


@pytest.mark.parametrize(("rgb", "owner"), [
    ((230, 10, 10), Owner.ENEMY), ((240, 240, 10), Owner.ALLY), ((20, 20, 230), Owner.OWN),
    ((150, 70, 50), Owner.UNKNOWN),  # a red roof
    ((10, 240, 10), Owner.UNKNOWN),  # nobody plays green
])
def test_unit_colours_mean_the_players_in_the_game(rgb, owner):
    colors = {"blue": Owner.OWN, "yellow": Owner.ALLY, "red": Owner.ENEMY}
    image = np.full((60, 60, 3), 90, np.uint8)
    image[20:26, 20:40] = rgb
    assert classify_entity(image, (20, 20, 40, 50), colors)[0] is owner


# --- defence


def test_enemies_at_the_base_are_a_raid_and_far_ones_are_not():
    base = _group("blue", (0.2, 0.2), 500)
    assert raid((base, _group("red", (0.3, 0.3), 30)), 24) is not None
    assert raid((base, _group("red", (0.7, 0.7), 300)), 24) is None
    assert raid((base, _group("red", (0.3, 0.3), 8)), 24) is None
    roster.set_current(_team_game())
    assert raid((base, _group("yellow", (0.3, 0.3), 300)), 24) is None


def test_the_emergency_goal_trains_soldiers_and_ends_with_the_attack(monkeypatch):
    goals = GoalManager()
    assert goals.check_alarm([], {}, raid=True)
    goal = next(g for g in goals.active_goals if g.name == EMERGENCY_GOAL)
    assert (goal.metric, goal.priority) == ("military", 10)
    assert not goals.check_alarm([], {})
    assert goals.active_goals
    goals._alarm_at -= 60
    goals.check_alarm([], {})
    assert not goals.active_goals


def test_defence_comes_first_and_only_with_soldiers():
    threat = Threat((1700, 900), time.monotonic())
    state = PolicyState(population=30, population_cap=60, villagers=20, threat=threat)
    chosen = select_fallback(feasible_candidates(state), state, None)
    assert chosen.id == DEFEND_BASE
    assert not eligible(BY_ID[DEFEND_BASE], PolicyState(population=20, villagers=20, threat=threat))


def test_a_place_in_the_view_expires_with_the_next_input():
    ledger = executor.ActionLedger()
    now = time.monotonic()
    ledger.threat = Threat((5, 5), now, ledger.input_revision)
    assert executor._current_threat(ledger, now) is not None
    ledger.note_input()
    assert executor._current_threat(ledger, now) is None
    ledger.threat = Threat((5, 5), now)
    assert executor._current_threat(ledger, now) is not None
    assert executor._current_threat(ledger, now + 60) is None


def test_defending_orders_the_idle_army_and_then_pauses(monkeypatch):
    ledger = executor.ActionLedger()
    token = executor.bind_ledger(ledger)
    points = []

    async def order(point, _capture):
        points.append(point)
        return executor._ArmyOrders(1)

    monkeypatch.setattr(executor, "_order_idle_army", order)
    monkeypatch.setattr(executor, "_preview_capture_fn", object())
    ledger.threat = Threat((1700, 900), time.monotonic())
    try:
        assert asyncio.run(executor._handle_defend_base({}, "")).success
        assert points == [(1700, 900)]
        assert DEFEND_BASE in executor.ledger_policy_state(ledger).suppressed_actions
    finally:
        executor.unbind_ledger(token)


# --- match setup


def _run_setup(monkeypatch, *, clock=True, scores=True, own="blue"):
    """A pretend game whose Alt+S and F11 are switches."""
    shown = {"clock": clock, "scores": scores}
    pressed = []

    async def press(key, modifiers, _intent):
        pressed.append("+".join((*modifiers, key)))
        if key == "f11":
            shown["clock"] = not shown["clock"]
        if (key, modifiers) == ("s", ("alt",)):
            shown["scores"] = not shown["scores"]

    async def look():
        return np.zeros((1080, 1920, 3), np.uint8)

    players = (Player("Dad", own, 1, 1), Player("Mamadou", "red", 2, 2))
    monkeypatch.setattr(match_setup.game_clock, "read", lambda *_: GameClock(30, 2.0) if shown["clock"] else None)
    monkeypatch.setattr(match_setup.scoreboard, "read", lambda *_: players if shown["scores"] else ())
    monkeypatch.setattr(match_setup, "read_owner", lambda _: ("Dad", "Franks"))

    async def run():
        return await match_setup.finish(await match_setup.select_town_center(look, press), look, press)

    return asyncio.run(run()), shown, pressed


@pytest.mark.parametrize("on", [True, False])
def test_setup_leaves_the_clock_and_the_scores_on(monkeypatch, on):
    setup, shown, pressed = _run_setup(monkeypatch, clock=on, scores=on)
    assert shown == {"clock": True, "scores": True}
    assert (setup.clock, setup.scores, setup.civilization) == (True, True, "Franks")
    assert ("alt+s" in pressed) is not on
    assert "alt+g" not in pressed
    assert roster.current().own.name == "Dad"


def test_playing_another_colour_turns_friend_or_foe_on(monkeypatch):
    setup, _shown, pressed = _run_setup(monkeypatch, own="green")
    assert "alt+g" in pressed
    assert roster.current().friend_or_foe
    assert any("lobby" in problem for problem in setup.problems)


def test_an_open_menu_is_waited_for_and_then_given_up_on(monkeypatch):
    dimmed = iter([True, True, False])
    monkeypatch.setattr(match_setup, "popup_open", lambda _: next(dimmed, True))

    async def look():
        return np.zeros((1080, 1920, 3), np.uint8)

    assert asyncio.run(match_setup.wait_for_play(look, 30))
    assert not asyncio.run(match_setup.wait_for_play(look, 0))


# --- the settings check


def _deflate(data: bytes) -> bytes:
    packer = zlib.compressobj(wbits=-15)
    return packer.compress(data) + packer.flush()


def test_options_are_read_and_a_wrong_or_new_one_is_reported(tmp_path):
    path = tmp_path / "x.aop"
    path.write_bytes(_deflate(b"SmallTrees:1\0BrandNewSetting:3\0"))
    options = game_files.parse_options(game_files.inflate(path))
    assert options == {"SmallTrees": 1, "BrandNewSetting": 3}
    names = {f.name for f in startup_check.check_settings(options)}
    assert {"SmallTrees", "BrandNewSetting"} <= names


def test_a_moved_hotkey_must_be_fixed():
    right = [
        game_files.Hotkey(text, key, frozenset(held))
        for _what, text, key, held in startup_check.needed_hotkeys()
    ]
    assert startup_check.check_hotkeys(right) == []
    findings = startup_check.check_hotkeys([h for h in right if h.text_id != 19350])
    assert [f.level for f in findings] == ["must"]


def test_every_key_the_agent_presses_is_in_the_check():
    assert [what for what, text, _key, _held in startup_check.needed_hotkeys() if text is None] == []


# --- the live-test list


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.setattr(live_tests, "FOLDER", tmp_path)
    return tmp_path


def _setup_event(**changes):
    return {
        "event": "match_setup", "at": 0.0, "seconds": 6.0, "clock": True, "scores": True,
        "civilization": "Franks", "players": ["own blue A 1", "enemy red B 1"],
        "friend_or_foe": False, **changes,
    }


def test_a_game_passes_fails_or_leaves_a_test_waiting(folder):
    before = len(live_tests.waiting())
    live_tests.update("run1", [_setup_event(clock=False)])
    saved = json.loads((folder / "live-tests.json").read_text())
    assert saved["setup-scores"]["status"] == "passed"
    assert saved["setup-clock"]["status"] == "failed"
    assert "attack" not in saved
    assert len(live_tests.waiting()) < before
    assert "`setup-clock`" in (folder / "live-tests.md").read_text().split("## Waiting")[0]


def test_a_passed_test_that_breaks_later_shows_as_failed(folder):
    live_tests.update("run1", [_setup_event()])
    live_tests.update("run2", [_setup_event(scores=False)])
    assert "setup-scores" in {t.id for t in live_tests.waiting()}


def test_tests_that_need_eyes_are_marked_by_hand(folder):
    live_tests.mark("ally-safe", True, "army stayed away")
    assert "ally-safe" not in {t.id for t in live_tests.waiting()}
    with pytest.raises(ValueError, match="no live test"):
        live_tests.mark("nonsense", True, "")


def test_live_test_ids_are_unique():
    assert len({t.id for t in live_tests.TESTS}) == len(live_tests.TESTS)


# --- pauses, lost players, desyncs


def _clock(number: int) -> np.ndarray:
    """A frame whose clock shows a time of its own."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for bit in range(32):  # 32 marks of 10 pixels, half of them moved from time to time
        x = 850 + (bit % 16) * 4
        y = 5 + (bit // 16) * 12 + (5 if (number + bit) % 2 else 0)
        frame[y : y + 5, x : x + 2] = 255
    return frame


def _play(watch: MatchWatch, start: float, seconds: int, first: int = 0) -> float:
    for n in range(seconds):
        watch.observe(_clock(first + n), start + n * 0.6)
    return start + seconds * 0.6


def _stand_still(watch: MatchWatch, start: float, seconds: float) -> float:
    frame, now = _clock(0), start
    while now < start + seconds:
        watch.observe(frame, now)
        now += 0.25
    return now


def test_a_clock_that_stands_still_holds_input_until_it_runs_again():
    watch = MatchWatch()
    now = _play(watch, 100.0, 11)
    assert not watch.held
    _stand_still(watch, now, 1.5)
    assert not watch.held
    now = _stand_still(watch, now, 6)
    assert watch.held
    watch.observe(_clock(1), now)  # One change may be the pause screen going away.
    assert watch.held
    _play(watch, now + 0.6, 4)
    assert not watch.held


def test_a_menu_over_the_clock_holds_input_and_noise_does_not_release_it():
    watch = MatchWatch()
    now = _play(watch, 100.0, 10)
    rng = np.random.default_rng(1)
    for n in range(20):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[:60, 800:1000] = np.where(rng.random((60, 200, 1)) > 0.3, 255, 0)
        watch.observe(frame, now + n * 0.3)
    assert watch.held


def test_without_a_clock_nothing_is_held():
    watch = MatchWatch()
    for n in range(40):
        watch.observe(np.zeros((1080, 1920, 3), np.uint8), 100.0 + n * 0.3)
    assert not watch.held


def test_recorded_clocks_count_as_ticks():
    watch = MatchWatch()
    rgb = np.asarray(Image.open(FRAME).convert("RGB"))
    watch.observe(rgb, 1.0)
    assert watch._digits is not None  # The real clock's digits are accepted as a clock.


@pytest.mark.parametrize(("text", "reason"), [
    ("Game Paused", "paused"), ("You have 4 pauses left.", "paused"),
    ("Waiting for other players ...", "waiting"),
    ("Another player may have disconnected.", "waiting"),
    ("Game stopped because it was out of sync!", "out_of_sync"),
    ("You were dropped from the game because of a sync error.", "out_of_sync"),
    ("You were dropped from the game.", "dropped"),
    ("You are victorious!", "won"), ("You have been defeated!", "lost"), ("Options", "stopped"),
])
def test_the_game_s_own_words_give_the_reason(text, reason):
    assert match_watch.reason_in(text) == reason


def test_a_pause_does_not_count_as_lost_time():
    ledger = executor.ActionLedger()
    ledger.food_progress_at = 100.0
    ledger.retry_after["build_house"] = 130.0
    ledger.last_attack = AttackOrder("red", 90.0, 5)
    ledger.building_purchases["mill"] = executor._PurchasedBuilding(1, frozenset(), purchased_at=95.0)
    ledger.building_purchases["farm"] = executor._PurchasedBuilding(2, frozenset())
    held = ledger.retry_after
    match_watch.move_times(ledger, 600.0)
    assert ledger.food_progress_at == 700.0
    assert ledger.retry_after == {"build_house": 730.0}
    assert ledger.retry_after is held
    assert ledger.last_attack.at == 690.0
    assert ledger.last_attack.target_area == 5
    assert ledger.building_purchases["mill"].purchased_at == 695.0
    assert ledger.building_purchases["farm"].purchased_at == 0.0


@pytest.mark.parametrize(("reason", "ends", "learns"), [
    ("paused", None, 0), ("out_of_sync", None, 1), ("won", "victory", 0), ("lost", "defeat", 0),
])
def test_what_follows_a_stop(monkeypatch, reason, ends, learns):
    monkeypatch.setattr(match_watch, "_POLL_SECONDS", 0.001)
    monkeypatch.setattr(match_watch, "read_reason", lambda _: reason)
    stopped, learned = [], []

    class Context:
        control = Control()
        watch = MatchWatch(frame=np.zeros((2, 2, 3), np.uint8))
        ledger = executor.ActionLedger()
        stopping = False

        def request_stop(self, why):
            stopped.append(why)
            self.stopping = True

    async def learn():
        learned.append(1)

    async def drive():
        ctx = Context()
        ctx.watch.stopped_since = time.monotonic() - 5
        ctx.ledger.building_purchases["mill"] = executor._PurchasedBuilding(1, frozenset())
        task = asyncio.create_task(match_watch.watch_match(ctx, learn))
        await asyncio.sleep(0.15)
        ctx.watch.stopped_since = None
        await asyncio.sleep(0.05)
        ctx.stopping = True
        await task
        return ctx

    ctx = asyncio.run(drive())
    assert stopped == ([ends] if ends else [])
    assert len(learned) == learns
    assert bool(ctx.ledger.building_purchases) is not bool(learns)


def test_the_real_defeat_screen_is_read() -> None:
    picture = Path(__file__).parent / "fixtures" / "match_end" / "defeated_1080.jpg"
    assert match_watch.read_reason(np.asarray(Image.open(picture).convert("RGB"))) == "lost"


def test_an_army_started_after_the_end_notices_it(monkeypatch: pytest.MonkeyPatch) -> None:
    async def lost(_frame: object) -> str:
        return "lost"

    monkeypatch.setattr(match_watch, "_read_reason", lost)
    stopped: list[str] = []

    class Context:
        watch = MatchWatch(frame=np.zeros((4, 4, 3), np.uint8))
        stopping = False
        ledger = None

        def request_stop(self, reason: str) -> None:
            stopped.append(reason)
            self.stopping = True

    async def learn() -> None: ...

    asyncio.run(asyncio.wait_for(match_watch.watch_match(Context(), learn), 5))
    assert stopped == ["defeat"]


@pytest.mark.parametrize(("seconds", "keys"), [(12, ["q", "q"]), (400, []), (None, [])])
def test_the_first_villagers_are_trained_at_once(monkeypatch, seconds, keys):
    from gameplay_agent import game_clock

    clock = None if seconds is None else game_clock.GameClock(seconds, 2.0)
    monkeypatch.setattr(game_clock, "read", lambda *_: clock)
    pressed = []

    async def press(key, _modifiers, _intent):
        pressed.append(key)

    frame = np.zeros((1080, 1920, 3), np.uint8)
    assert asyncio.run(match_setup.first_villagers(frame, press)) is bool(keys)
    assert pressed == keys
