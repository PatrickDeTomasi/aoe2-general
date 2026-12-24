"""An age-up's progress bar shows the next age's name; it is not the current age."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent import roster
from gameplay_agent.loops import perceive
from gameplay_agent.memory import AgentMemory
from gameplay_agent.resource_ocr import age_up_in_progress, calibration_for
from gameplay_agent.roster import Player, Roster
from PIL import Image

_BAR_RED = (200, 30, 30)
_WIDE = calibration_for(3024, 1672)
_FRAMES = Path(__file__).parent / "fixtures" / "age"


def _hud(*, bar_from: int | None = None, bar_to: int = 1010) -> np.ndarray:
    rgb = np.full((120, 1500, 3), (40, 30, 20), dtype=np.uint8)  # The dark age field.
    if bar_from is not None:
        rgb[26:61, bar_from:bar_to] = _BAR_RED
    return rgb


def test_a_dark_field_is_not_an_age_up() -> None:
    assert not age_up_in_progress(_hud(), _WIDE)


def test_a_bar_starting_left_of_the_field_is_an_age_up() -> None:
    assert age_up_in_progress(_hud(bar_from=988), _WIDE)


def test_red_inside_the_field_alone_is_not_an_age_up() -> None:
    assert not age_up_in_progress(_hud(bar_from=1100, bar_to=1200), _WIDE)


@pytest.mark.parametrize(
    ("shown", "advancing"),
    [
        ("feudal", False), ("to_castle", True), ("castle", False), ("to_imperial", True),
        ("imperial", False),
    ],
)
def test_the_bar_is_seen_on_a_1080p_screen(shown: str, advancing: bool) -> None:
    """There the text starts far right of the bar: "Castle Age" was read 2 s after the
    purchase, 92 s before the age."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[0:50, 560:840] = np.asarray(Image.open(_FRAMES / f"{shown}_1080p.png"))
    assert age_up_in_progress(frame, calibration_for(1920, 1080)) is advancing


def _panel_shows(monkeypatch: pytest.MonkeyPatch, age: str | None) -> None:
    own = Player("Me", "blue", 5000, 5000, relationship="own", age=age)
    monkeypatch.setattr(roster, "current", lambda: Roster((own,)))


def test_an_unread_age_comes_from_the_score_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    """A match rejoined in the Imperial Age was played as if in the Dark Age."""
    memory = AgentMemory()
    assert not memory.game_state.age_known
    assert "Dark Age" not in memory.get_context_for_llm()
    _panel_shows(monkeypatch, "Imperial Age")
    assert perceive._age_now("", memory) == "Imperial Age"
    _panel_shows(monkeypatch, None)
    assert perceive._age_now("", memory) == ""


def test_an_older_look_at_the_panel_takes_no_age_back(monkeypatch: pytest.MonkeyPatch) -> None:
    memory = AgentMemory()
    memory.update_age("Castle Age")
    _panel_shows(monkeypatch, "Feudal Age")
    assert perceive._age_now("", memory) == ""
    assert perceive._age_now("Castle Age", memory) == "Castle Age"


def test_the_next_ages_name_just_after_its_purchase_is_not_the_age(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = AgentMemory()
    memory.update_age("Feudal Age")
    _panel_shows(monkeypatch, "Feudal Age")
    ex.current_ledger().age_up_pressed_at["castle_age"] = ex._now()
    assert perceive._age_now("Castle Age", memory) == ""
    _panel_shows(monkeypatch, "Castle Age")
    assert perceive._age_now("Castle Age", memory) == "Castle Age"
