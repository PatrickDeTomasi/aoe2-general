"""A crowd of idle villagers opens the next mine or forest, whatever else goes on.

On 22 December the mining camp's gold ran out and 60 villagers stood idle for ten
minutes. The minimap here is from that match: gold lay south of the base.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent import resource_ocr
from gameplay_agent.minimap import read_minimap, resource_places
from gameplay_agent.players import MinimapReading
from gameplay_agent.policy.candidates import feasible_candidates
from gameplay_agent.policy.crowd import crowd_order
from gameplay_agent.policy.state import PolicyState

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401

_CROP = Path(__file__).parent / "fixtures/crowd/minimap_720p_1020_590.png"


def _frame():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[590:, 1020:] = cv2.imread(str(_CROP))[:, :, ::-1]
    return frame


def _state(**change):
    facts = {
        "age": "Castle Age", "idle_present": True, "idle_count": 60, "villagers": 110,
        "food": 9000, "wood": 900, "gold": 21, "population": 190, "population_cap": 200,
    }
    return PolicyState(**{**facts, **change})


def _order(**change):
    state = _state(**change)
    order = crowd_order(state, feasible_candidates(state))
    return order.id if order else None


def test_the_minimap_shows_the_mines():
    points = [place.point for place in resource_places(_frame(), "gold")]
    assert any(abs(x - 1172) <= 3 and abs(y - 703) <= 3 for x, y in points)  # South.
    assert len(points) >= 8


def test_the_crowd_gets_work_under_attack_and_with_nothing_in_view():
    assert _order(under_attack=True, visible_classes=frozenset()) == "send_crowd_gold"
    assert _order(gold=5000) == "send_crowd_wood"
    assert _order(gold=5000, wood=9000) == "send_crowd_gold"
    assert _order(suppressed_actions=frozenset({"send_crowd_gold"})) == "send_crowd_wood"
    assert _order(age="Dark Age") == "send_crowd_wood"


def test_the_first_crowd_goes_to_the_berries_by_the_mill():
    town = {
        "age": "Dark Age", "idle_count": 9, "villagers": 15, "food": 32, "wood": 170,
        "population": 16, "population_cap": 20, "home_food": frozenset({"berry_bush"}),
        "buildings_seen": frozenset({"lumber_camp", "mill"}), "spatial_valid": True,
    }
    assert _order(**town, berries_on_map=True) == "assign_food"
    assert _order(**town, berries_on_map=False) != "assign_food"


def test_no_crowd_no_order():
    assert _order(idle_count=7) is None
    assert _order(idle_present=False) is None
    assert _order(bell_rung=True) is None


@pytest.mark.parametrize(("read", "unit"), [("m", None), ("60", None), ("ram", "ram"), (None, None)])
def test_the_number_of_a_group_is_no_unit(read, unit):
    assert resource_ocr.role_as_class(read) == unit


class _Match:
    """The match of the fixture; `seen` is what recognition finds at the mine."""

    def __init__(self, fake, monkeypatch, seen=()):
        self.fake, self.seen = fake, seen
        for name in ("RESCAN_SETTLE_DELAY", "PANEL_SETTLE_DELAY", "_GROUP_LOOK_GAP"):
            monkeypatch.setattr(ex, name, 0.0)
        monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1280, 720))
        ex.set_rescan_fn(self.look)
        ex.set_selection_refresh_fn(self.settled)
        ex.set_preview_capture_fn(self.capture)
        self.idle = 60
        ledger = ex.current_ledger()
        ex.observe_age("Castle Age")
        ledger.buildings_confirmed |= {"mining_camp", "town_center"}
        ledger.minimap = MinimapReading(read_minimap(_frame()), ex._now())
        self.hud()

    def hud(self):
        ledger = ex.current_ledger()
        bank = {"food": 9000, "wood": 900, "gold": 21, "stone": 0}
        ex.observe_hud(190, 200, bank, idle_present=True, idle_count=self.idle, villagers=110)
        ledger.hud_revision = ledger.input_revision

    async def look(self):
        ledger = ex.current_ledger()
        ex.set_detected_entities([
            {"id": f"e{i}", "class": name, "center": center, "confidence": 0.9,
             "camera_revision": ledger.camera_revision,
             "bbox": (center[0] - 30, center[1] - 20, center[0] + 30, center[1] + 20)}
            for i, (name, center) in enumerate(self.seen)
        ])
        ledger.selected_unit, ledger.selected_at_revision = None, ledger.input_revision
        ledger.spatial_valid = True
        self.hud()
        return True

    async def settled(self):
        self.idle = 4
        self.hud()
        return True

    async def capture(self, _after):
        return _frame()

    def send(self):
        return _run(ex.execute_action({"type": "send_crowd", "resource": "gold"}))

    def inputs(self):
        return [
            "+".join(args) if name in ("press", "hotkey") else name
            for name, args, _ in self.fake.calls
            if name in ("press", "hotkey", "click", "rightClick")
        ]


@pytest.fixture
def no_hover(monkeypatch):
    """Take the best spot without the game's preview, which a still picture lacks."""

    async def best(action, _capture):
        return ex._resolve_coords(action)

    monkeypatch.setattr(ex, "_previewed_placement", best)


@pytest.mark.parametrize("seen", [(("gold_mine", (640, 360)),), ()])
def test_a_camp_rises_at_the_next_mine(fake_pyautogui, monkeypatch, no_hover, seen):  # noqa: F811
    match = _Match(fake_pyautogui, monkeypatch, seen)
    result = match.send()
    assert result.success, result.detail
    # The view on the mine, all idle villagers, the camp, and no menu left open.
    assert match.inputs() == ["click", "shift+.", "q", "e", "click", "h"]
    ledger = ex.current_ledger()
    assert ledger.camp_wanted == ""
    assert [p.building_class for p in ledger.pending_placements] == ["mining_camp"]


def test_a_mine_with_a_camp_is_mined(fake_pyautogui, monkeypatch, no_hover):  # noqa: F811
    seen = (("gold_mine", (640, 360)), ("mining_camp", (700, 420)))
    match = _Match(fake_pyautogui, monkeypatch, seen)
    assert match.send().success
    assert match.inputs() == ["click", "shift+.", "rightClick"]


def test_those_without_room_go_to_the_next_mine(fake_pyautogui, monkeypatch, no_hover):  # noqa: F811
    match = _Match(fake_pyautogui, monkeypatch)
    places = ex._places_in_reach(resource_places(_frame(), "gold"))
    assert match.send().success
    left = ex._places_in_reach(resource_places(_frame(), "gold"))
    assert left == places[1:]


def test_without_gold_near_the_base_the_order_waits(fake_pyautogui, monkeypatch):  # noqa: F811
    match = _Match(fake_pyautogui, monkeypatch)
    monkeypatch.setattr(ex, "resource_places", lambda *_: ())
    assert not match.send().success
    assert match.inputs() == []
    assert "send_crowd_gold" in ex.ledger_policy_state().suppressed_actions


def test_research_is_remembered_over_a_restart():
    from gameplay_agent.resume import orders_to_keep, research_to_keep

    before = {
        "clock_seconds": 1000, "updated": 50.0, "orders": ["defend"],
        "researched": ["loom", "no_such_tech"],
    }
    assert research_to_keep(before, 1030, now=60.0) == ["loom"]
    assert research_to_keep(before, 900, now=60.0) == []  # Restored to an earlier save.
    assert orders_to_keep(before, 900, now=60.0) == ["defend"]
    assert research_to_keep({**before, "stopped": "defeat"}, 1030, now=60.0) == []
    assert research_to_keep(before, 1030, now=9000.0) == []
