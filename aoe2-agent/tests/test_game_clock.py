"""The game's clock and speed, and the waits that follow them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gameplay_agent import executor, game_clock
from gameplay_agent.policy.catalog import BY_ID
from PIL import Image

_FRAME = Path(__file__).parent / "fixtures" / "hud_1080" / "imperial.png"


@pytest.mark.parametrize(
    ("text", "seconds", "speed"),
    [
        ("02:50:04 (Normal - 1.7) (Easiest)", 10204, 1.7),
        ("00:00:09 (Fast-2.0) (Hard)", 9, 2.0),
        ("00.12.30 Normal 1,7", 750, 1.7),
        ("00:12:30", 750, None),
        ("00:12:30 (Fast - 9.9)", 750, None),
    ],
)
def test_the_clock_text_is_parsed(text: str, seconds: int, speed: float | None) -> None:
    assert game_clock.parse(text) == game_clock.GameClock(seconds, speed)


@pytest.mark.parametrize("text", ["", "Imperial Age", "02:75:04 (Normal - 1.7)"])
def test_other_text_is_no_clock(text: str) -> None:
    assert game_clock.parse(text) is None


def test_the_clock_is_read_from_a_real_frame() -> None:
    frame = np.asarray(Image.open(_FRAME).convert("RGB"))
    assert game_clock.read(frame, 1920, 1080) == game_clock.GameClock(10204, 1.7)


def test_times_stay_as_they_are_until_a_speed_is_read() -> None:
    assert game_clock.real_seconds(50) == 50
    assert game_clock.paced(25) == 25


def test_a_faster_game_shortens_the_waits(monkeypatch) -> None:
    unhurried = executor._construction_seconds("house")
    monkeypatch.setattr(game_clock, "_speed", 2.0)
    assert game_clock.real_seconds(50) == 25
    assert game_clock.paced(25) == pytest.approx(21.25)
    assert unhurried - executor._construction_seconds("house") == BY_ID["build_house"].seconds / 2
