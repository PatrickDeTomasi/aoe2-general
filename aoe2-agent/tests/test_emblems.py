"""Civilizations and ages from the score panel, against the installed game's own pictures."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from gameplay_agent import emblems, roster, scoreboard
from gameplay_agent.policy.civilization import CIVILIZATION_NAMES
from gameplay_agent.roster import Player

PANEL = Path(__file__).parent / "fixtures" / "score_panel" / "two_rows_1080.png"
needs_game = pytest.mark.skipif(emblems.game_folder() is None, reason="the game isn't installed")


def _screen() -> np.ndarray:
    """A 1920x1080 frame with the real panel at its place, cut from a game."""
    screen = np.full((1080, 1920, 3), 60, np.uint8)
    screen[840:900, 1400:1920] = cv2.cvtColor(cv2.imread(str(PANEL)), cv2.COLOR_BGR2RGB)
    return screen


@needs_game
def test_a_real_panel():
    found = [(p.name, p.civilization, p.age) for p in scoreboard.read(_screen(), rows=2)]
    assert found == [
        ("OurPlayer", "Bulgarians", "Imperial Age"), ("Mamadou", "Malians", "Imperial Age"),
    ]


@needs_game
@pytest.mark.parametrize("scale", [1.0, 4 / 3, 2.0])
def test_every_civilization_is_told_apart(scale):
    """Drawn on the panel's texture, off by a pixel and blurred by JPEG."""
    civs, ages = emblems._pictures(round(24 * scale), round(22 * scale))
    assert set(civs) == set(CIVILIZATION_NAMES)
    assert set(ages) == set(emblems.AGES)
    noise = np.random.default_rng(1)
    wrong, unread = [], []
    for i, (name, emblem) in enumerate(civs.items()):
        age = emblems.AGES[i % 4]
        screen = noise.integers(40, 75, (100, 400, 3)).astype(np.uint8)
        for picture, right in ((emblem, 46), (ages[age], 23)):
            size = len(picture)
            x, y = 400 - round(right * scale) - size // 2 + 1, 50 - size // 2 - 1
            alpha = picture[..., 3:] / 255
            spot = screen[y : y + size, x : x + size]
            spot[:] = (picture[..., :3] * alpha + spot * (1 - alpha)).astype(np.uint8)
        _, packed = cv2.imencode(".jpg", screen, [cv2.IMWRITE_JPEG_QUALITY, 85])
        read = emblems.read_row(cv2.imdecode(packed, cv2.IMREAD_COLOR), 50, scale)
        if None in read:
            unread.append(name)
        elif read != (name, age):
            wrong.append((name, age, read))
    assert not wrong
    assert len(unread) <= 2, unread  # The panel is looked at again every 20 s.


@needs_game
def test_map_behind_the_panel_is_nobody():
    noise = np.random.default_rng(2).integers(0, 255, (100, 400, 3)).astype(np.uint8)
    assert emblems.read_row(noise, 50, 1.0) == (None, None)


def test_an_unreadable_look_keeps_what_is_known():
    first = roster.assign(
        (Player("A", "blue", 1, 1), Player("B", "red", 1, 1, civilization="Franks", age="Dark Age")), "A"
    )
    then = roster.assign((Player("A", "blue", 2, 2), Player("B", "red", 2, 2, age="Feudal Age")), "A", first)
    assert (then.players[1].civilization, then.players[1].age) == ("Franks", "Feudal Age")
