"""An enemy's victory countdown is read, believed after two readings, and answered."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from gameplay_agent import game_clock, roster, wonder
from gameplay_agent.players import AttackOrder, Threat
from gameplay_agent.policy import fallback, reading
from gameplay_agent.policy.army import ArmyReading
from gameplay_agent.policy.candidates import _can_attack, feasible_candidates
from gameplay_agent.policy.fallback import stop_countdown
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.roster import Player, Roster
from gameplay_agent.strategist_brief import strategist_brief
from gameplay_agent.wonder import Countdown, Pennant, WonderWatch
from PIL import Image

_FRAMES = Path(__file__).parent / "fixtures" / "wonder"


def _frame(name: str) -> np.ndarray:
    """A whole 1080p frame with a saved corner of a real one."""
    frame = np.full((1080, 1920, 3), (90, 110, 60), dtype=np.uint8)
    corner = np.asarray(Image.open(_FRAMES / f"{name}.png").convert("RGB"))
    frame[50 : 50 + corner.shape[0], 1920 - corner.shape[1] :] = corner
    return frame


@pytest.mark.parametrize("years", [195, 181, 136, 93, 70, 47, 25, 10])
def test_the_pennant_gives_the_owner_and_the_years(years: int) -> None:
    assert wonder.read(_frame(f"green_{years}")) == (Pennant("green", years, relics=True),)


def test_a_frame_without_a_pennant_has_none() -> None:
    assert wonder.read(_frame("none")) == ()


def test_two_pennants_side_by_side_are_both_read() -> None:
    frame = _frame("green_136")
    other = _frame("green_47")[50:200, 1822:1868]
    frame[50:200, 1762:1808] = other[..., [1, 0, 2]]  # Green turned red.
    assert wonder.read(frame) == (
        Pennant("green", 136, relics=True), Pennant("red", 47, relics=True),
    )


@pytest.mark.parametrize(
    ("cloth", "color"),
    [
        ((60, 143, 249), "blue"), ((90, 90, 214), "blue"), ((214, 53, 51), "red"),
        ((74, 187, 74), "green"), ((214, 216, 24), "yellow"), ((115, 196, 197), "cyan"),
        ((214, 78, 214), "purple"), ((249, 91, 173), "purple"), ((120, 121, 120), "gray"),
        ((208, 122, 33), "orange"), ((156, 114, 54), "orange"), ((20, 15, 10), None),
    ],
)
def test_every_cloth_of_the_game_has_its_colour(
    cloth: tuple[int, int, int], color: str | None
) -> None:
    """The colours are the median ones of the game's own pennant pictures."""
    assert wonder._color(np.full((10, 3, 3), cloth, dtype=np.uint8)) == color


def _play(color: str = "green", relationship: str = "enemy", score: int = 100) -> None:
    roster.set_current(
        Roster((
            Player("Me", "blue", 100, 100, relationship="own"),
            Player("Other", color, score, score, relationship=relationship),
        ))
    )


@pytest.fixture(autouse=True)
def _players(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(roster, "_current", None)
    _play()


def test_one_reading_is_not_believed_and_a_second_must_agree() -> None:
    watch = WonderWatch()
    assert watch.note((Pennant("green", 195),), 100.0) == ()
    assert watch.note((Pennant("green", 15),), 102.0) == ()  # 180 years in 2 s: misread.
    assert watch.standing(102.0) == ()
    assert watch.note((Pennant("green", 194),), 104.0) == ()
    (new,) = watch.note((Pennant("green", 193),), 106.0)
    assert (new.color, new.years, new.hostile) == ("green", 193, True)
    assert watch.news
    assert watch.note((Pennant("green", 192),), 108.0) == ()  # Told once.
    assert watch.standing(110.0)[0].years == 192


def test_a_countdown_no_longer_shown_is_over() -> None:
    watch = WonderWatch()
    for at in (100.0, 102.0):
        watch.note((Pennant("green", 50),), at)
    assert watch.standing(105.0)
    watch.news = False
    watch.note((), 110.0)
    assert not watch.news
    watch.note((), 116.0)
    assert not watch.standing(116.0)
    assert watch.news  # The strategist planned against it for minutes after it had ended.
    assert "STOPPED" in strategist_brief(_state(countdowns=(), countdowns_over=watch.over(116.0)), ())
    watch.news = False
    watch.note((), 118.0)
    assert not watch.news


def test_the_years_become_seconds_of_this_game(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Countdown("green", 100, 50.0).seconds_left(60.0) == 240.0
    monkeypatch.setattr(game_clock, "_speed", game_clock.NORMAL_SPEED / 2)
    assert Countdown("green", 100, 50.0).seconds_left(60.0) == 490.0


def test_our_own_and_our_allys_countdown_is_no_threat() -> None:
    assert not Countdown("blue", 100, 0.0).hostile
    _play(relationship="ally")
    assert not Countdown("green", 100, 0.0).hostile


def _state(years: int = 150, **change: object) -> PolicyState:
    state = PolicyState(
        age="Imperial Age", population=100, population_cap=200, villagers=60, captured_at=1000.0,
        army=ArmyReading(idle=True, at=1000.0),
        countdowns=(Countdown("green", years, 1000.0),),
    )
    return replace(state, **change)


@pytest.fixture
def _green_in_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PolicyState, "largest_group", lambda _self, color: color == "green" or None)


@pytest.mark.usefixtures("_green_in_reach")
def test_the_army_goes_at_the_enemy_who_wins_by_waiting() -> None:
    state = _state()
    chosen = stop_countdown(feasible_candidates(state), state)
    assert chosen is not None and chosen.id == "attack_green"
    assert stop_countdown(feasible_candidates(state), replace(state, countdowns=())) is None


@pytest.mark.usefixtures("_green_in_reach")
def test_it_goes_and_stays_away_while_the_base_is_attacked() -> None:
    """Live, the defence called it home 3 s after it had left, and every 10 s after."""
    threat = Threat((1780, 1020), 1000.0)
    state = _state(under_attack=True, threat=threat)
    assert _can_attack("green", state)
    assert "defend_base" not in {c.id for c in feasible_candidates(state)}
    at_peace = replace(state, countdowns=())
    assert not _can_attack("green", at_peace)
    assert "defend_base" in {c.id for c in feasible_candidates(at_peace)}


@pytest.mark.usefixtures("_green_in_reach")
def test_idle_soldiers_are_looked_for_again_although_the_base_is_attacked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reading, "army_reading_due", lambda _state: True)
    state = _state(under_attack=True)
    assert reading.due_reading(state).id == "read_army"
    assert reading.due_reading(replace(state, countdowns=())) is None


@pytest.mark.usefixtures("_green_in_reach")
def test_a_large_idle_army_attacks_without_the_strategist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fallback, "best_target", lambda *_args: "green")
    state = _state(countdowns=(), population=105)  # 45 soldiers.

    def sent(state: PolicyState) -> object:
        return fallback.idle_army_attacks({c.id: c for c in feasible_candidates(state)}, state)

    assert sent(state).id == "attack_green"
    assert sent(replace(state, population=90)) is None  # Too few.
    assert sent(replace(state, army=ArmyReading(idle=False, at=1000.0))) is None
    assert sent(replace(state, last_attack=AttackOrder("green", 950.0, 10))) is None  # A wave.
    _play(score=200)
    assert sent(state) is None  # Stronger than we are.


def test_the_strategist_is_told_who_wins_and_when() -> None:
    relics = _state(countdowns=(Countdown("green", 120, 1000.0, relics=True),))
    assert "Destroy the MONASTERIES" in strategist_brief(relics, ())
    brief = strategist_brief(_state(120), ())
    assert "Destroy its WONDER" in brief
    assert "THE GREEN PLAYER WINS THE GAME in about 5.0 minutes" in brief
    _play(relationship="ally")
    assert "OUR SIDE WINS" in strategist_brief(_state(120), ())
