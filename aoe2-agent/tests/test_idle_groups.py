"""Many idle villagers get one order: a resource for all of them, or a farm for each.

On 22 December 28 of 80 villagers stood idle at minute 70 beside 3,100 wood: one was
sent at a time, and gold in view under the army window was refused 13 times.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent import hud_layout, resource_ocr, roster
from gameplay_agent.farm_pace import CLICK_GAPS, FarmPace, farms_paid
from gameplay_agent.hud_layout import Rect, hud_layout_for
from gameplay_agent.minimap import view_centre_after, view_rect
from gameplay_agent.policy.candidates import (
    GROUP_ORDERS,
    candidate_by_id,
    farm_batch,
    farms_wanted,
    group_ready,
)
from gameplay_agent.policy.catalog import BY_ID
from gameplay_agent.policy.controller import essential_intentions
from gameplay_agent.policy.fallback import select_fallback
from gameplay_agent.policy.state import PolicyState

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401

_FIXTURES = Path(__file__).parent / "fixtures" / "hud_1080"
_CROWD = PolicyState(
    age="Feudal Age", food=800, wood=3100, gold=100, population=88, population_cap=100,
    villagers=80, idle_present=True, idle_count=28, visible_classes=frozenset({"tree"}),
    buildings_seen=frozenset({"mill", "lumber_camp", "mining_camp"}),
    villager_jobs={"food": 14, "wood": 30, "gold": 6, "stone": 2},
)


# -- What to order ---------------------------------------------------------------


def test_a_rich_bank_of_wood_beside_short_food_becomes_farms():
    assert farms_wanted(_CROWD)
    farm = candidate_by_id("build_farm", _CROWD)
    assert farm.render() == [{"type": "build_farms", "count": 8, "intent": "build_farm"}]
    wood = candidate_by_id("assign_wood", _CROWD)
    assert essential_intentions(_CROWD, (farm, wood), None)[0] == "build_farm"
    wait = candidate_by_id("wait", _CROWD)
    assert select_fallback((farm, wood, wait), _CROWD, None).id == "build_farm"


@pytest.mark.parametrize(
    ("change", "farms"),
    [
        ({"idle_count": 5}, 5),  # One farm feeds one villager.
        ({"wood": 200}, 3),  # Wood on hand limits them.
        ({"idle_count": 2}, 0),  # Too few for a group.
        ({"suppressed_actions": frozenset({GROUP_ORDERS})}, 0),  # The last one did nothing.
        ({"reserved_resources": {"wood": 25}}, 0),  # A house may still be paid.
    ],
)
def test_the_number_of_farms(change, farms):
    assert farm_batch(replace(_CROWD, **change)) == farms


@pytest.mark.parametrize(
    "change", [{"food": 2000}, {"villager_jobs": {"food": 45}}, {"wood": 300}]
)
def test_farms_go_first_only_while_food_is_what_lacks(change):
    assert not farms_wanted(replace(_CROWD, **change))


def test_a_farm_under_construction_does_not_hold_back_the_next_ones():
    building = {
        "pending_buildings": frozenset({"farm"}), "building_purchases": frozenset({"farm"}),
        "pending_actions": frozenset({"build_farm"}),
    }
    assert candidate_by_id("build_farm", replace(_CROWD, **building)) is not None
    alone = replace(_CROWD, idle_count=1, **building)
    assert candidate_by_id("build_farm", alone) is not None


def test_a_group_is_sent_to_the_camp_wherever_the_view_is():
    gold = candidate_by_id("assign_gold", _CROWD)
    assert gold.render()[0]["group"] is True
    assert candidate_by_id("assign_gold", replace(_CROWD, idle_count=1)) is None
    assert candidate_by_id("assign_stone", _CROWD) is None  # No camp of its own, none in view.


def test_villagers_are_queued_until_a_dozen_stand_idle():
    crowd = replace(_CROWD, idle_count=12)
    assert candidate_by_id("queue_villager", crowd) is None
    assert candidate_by_id("queue_villager", replace(crowd, idle_count=11)) is not None


# -- Carrying it out -------------------------------------------------------------


def _box(name, cls, x, y, half=30):
    return {
        "id": name, "class": cls, "center": (x, y),
        "bbox": (x - half, y - half, x + half, y + half), "confidence": 0.9,
    }


class _Game:
    """A game that obeys: idle villagers set off once ordered, and farms cost wood."""

    def __init__(self, fake, monkeypatch, *, obeys=True, view=()):
        self.fake, self.obeys, self.view = fake, obeys, list(view)
        self.idle, self.wood, self.selected = 10, 1200, "villager"
        monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
        monkeypatch.setattr(ex, "_GROUP_LOOK_GAP", 0.0)
        monkeypatch.setattr(ex, "PANEL_SETTLE_DELAY", 0.0)
        monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
        ex.set_rescan_fn(self.look)
        ex.set_selection_refresh_fn(self.look)
        ex.set_preview_capture_fn(self.capture)
        self.read()
        ex.current_ledger().buildings_confirmed |= {"mill", "lumber_camp"}

    def read(self):
        names = self.fake.names()
        ordered = "rightClick" in names or names.count("click") > 0
        farms = names.count("click")
        idle = 1 if ordered and self.obeys else self.idle
        ex.observe_hud(
            60, 100, {"food": 200, "wood": self.wood - (60 * farms if self.obeys else 0),
                      "gold": 0, "stone": 0},
            idle_present=True, idle_count=idle, villagers=50,
        )

    async def look(self):
        self.read()
        revision = ex.current_ledger().camera_revision
        ex.set_detected_entities([{**e, "camera_revision": revision} for e in self.view])
        ex.current_ledger().selected_unit = self.selected
        return True

    async def capture(self, _after):
        return np.full((1080, 1920, 3), 200, np.uint8)  # No pictures of a group.


def _keys(fake):
    return [(name, args) for name, args, _ in fake.calls if name in ("hotkey", "press")]


def test_one_right_click_sends_everyone(fake_pyautogui, monkeypatch):  # noqa: F811
    game = _Game(fake_pyautogui, monkeypatch, view=[_box("oak", "tree", 1100, 500)])
    game.selected = None  # The panel of a group names no unit.
    result = _run(
        ex.execute_action({"type": "assign_idle", "resource": "wood", "group": True})
    )
    assert result.success, result.detail
    assert _keys(fake_pyautogui) == [("hotkey", ("ctrl", "z")), ("hotkey", ("shift", "."))]
    assert fake_pyautogui.names().count("rightClick") == 1
    assert ex.current_ledger().outcomes[-1].status == "confirmed"


def test_a_group_order_that_changes_nothing_gives_way_to_single_ones(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    _Game(fake_pyautogui, monkeypatch, obeys=False, view=[_box("oak", "tree", 1100, 500)])
    result = _run(
        ex.execute_action({"type": "assign_idle", "resource": "wood", "group": True})
    )
    assert not result.success
    assert not group_ready(ex.ledger_policy_state())


def test_one_villager_with_new_work_counts_though_others_fell_idle(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    """"idle 1 -> 4": a shepherd became a forager while three others ran out of sheep."""
    game = _Game(fake_pyautogui, monkeypatch, view=[_box("bush", "berry_bush", 1100, 500)])
    game.idle = 1
    ledger = ex.current_ledger()

    async def look():
        ordered = "rightClick" in fake_pyautogui.names()
        ex.observe_hud(20, 25, {"food": 50, "wood": 50, "gold": 0, "stone": 0},
                       idle_present=True, idle_count=4 if ordered else 1, villagers=14)
        ex.set_detected_entities(
            [{**e, "camera_revision": ledger.camera_revision} for e in game.view]
        )
        ledger.selected_unit, ledger.selected_job = "villager", "food"
        ledger.selected_name = "forager" if ordered else "shepherd"
        return True

    ex.set_rescan_fn(look)
    ex.set_selection_refresh_fn(look)
    ledger.home_food.kinds = frozenset({"berry_bush"})
    _run(look())
    result = _run(ex._send_idle_group("food", "test", least=1))
    assert result.success, result.detail
    assert "group_orders" not in ex.ledger_policy_state().suppressed_actions


def test_the_herd_at_the_town_center_is_found_though_the_detector_misses_it(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    """Three buffalo lay at the Town Center, and four orders in three minutes found no food."""
    width, height = 1920, 1080
    town = _box("home", "town_center", width // 2, height // 2)
    town["bbox"] = [width / 2 - 200, height / 2 - 120, width / 2 + 200, height / 2 + 120]
    _Game(fake_pyautogui, monkeypatch, view=[town])
    herd = ex.current_ledger().home_food
    beast = _box("beast", "buffalo", width // 2 + 40, height // 2 + 90)
    far = _box("far", "sheep", width // 2 + 700, height // 2)
    herd.look([town, far, beast], (width, height), 1, ex._now())
    herd.look([town], (width, height), 2, ex._now())
    result = _run(ex._send_idle_group("food", "test", least=1))
    assert result.success, result.detail
    clicks = [args for name, args, *_ in fake_pyautogui.calls if name == "rightClick"]
    assert len(clicks) == 1
    assert herd.herd_spot(ex._now() + 60) is None  # Eaten by then.


def test_cutters_hidden_by_a_jungle_are_boxed_around_the_camp(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    """Nobody was seen nine times with ten at work, and each farm cost 7 to 14 seconds."""
    game = _Game(fake_pyautogui, monkeypatch, view=[_box("camp", "lumber_camp", 960, 540)])
    drags = []

    async def drag(start, end):
        drags.append((start, end))

    async def trim(most):
        return most

    monkeypatch.setattr(ex, "_drag_mouse", drag)
    monkeypatch.setattr(ex, "_trim_selection", trim)
    ex.current_ledger().worker_counts = {"wood": 10}
    game.wood = 130  # Two farms.
    _run(game.look())
    ex.current_ledger().worker_counts = {"wood": 10}
    assert _run(ex._hands_from_the_wood("test")) == 2
    ((left, top), (right, bottom)), = drags
    assert left < 960 - 150 and right > 960 + 150 and top < 540 - 150 and bottom > 540 + 150


def test_spare_miners_move_to_the_wood_together(fake_pyautogui, monkeypatch):  # noqa: F811
    """None of eight in a crowd at the mine could be clicked."""
    game = _Game(fake_pyautogui, monkeypatch, view=[_box("oak", "tree", 1100, 500)])
    drags = []

    async def drag(start, end):
        drags.append((start, end))

    async def trim(most):
        return most

    monkeypatch.setattr(ex, "_drag_mouse", drag)
    monkeypatch.setattr(ex, "_trim_selection", trim)
    _run(game.look())
    ledger = ex.current_ledger()
    ledger.worker_counts = {"food": 8, "wood": 7, "gold": 8, "stone": 0}
    ledger.buildings_confirmed |= {"lumber_camp", "mining_camp"}
    _run(ex.execute_action({"type": "reassign", "source": "gold", "resource": "wood", "count": 5}))
    assert len(drags) == 1
    clicks = [args for name, args, *_ in fake_pyautogui.calls if name == "rightClick"]
    assert len(clicks) == 1


def test_a_farm_by_two_selected_hands_is_not_refused_at_the_last_click(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    """The panel names nobody for two, no villager was in view, and five farms were refused."""
    game = _Game(fake_pyautogui, monkeypatch, view=[_box("home", "town_center", 960, 540)])
    game.read()
    ledger = ex.current_ledger()
    ledger.idle_count, ledger.idle_present = 0, False
    ledger.selected_unit, ledger.group_selected, ledger.farm_hands = None, False, 0
    refused = ex.build_rejection(ex._FARM_KEY, "test")
    ledger.farm_hands = 2
    assert refused is not None and ex.build_rejection(ex._FARM_KEY, "test") is None


def test_nothing_is_ordered_when_the_town_center_stays_selected(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    game = _Game(fake_pyautogui, monkeypatch, view=[_box("oak", "tree", 1100, 500)])
    game.selected = "town_center"  # Q would queue a villager.
    result = _run(ex.execute_action({"type": "build_farms", "count": 4}))
    assert not result.success
    assert ("press", ("q",)) not in _keys(fake_pyautogui)


def _hovering(accepts):
    async def hover(points, _footprint, _capture):
        good = accepts(points[0])
        return ex._Hover(points[0] if good else None, 1, True, () if good else tuple(points))
    return hover


def test_farms_are_placed_in_one_go_with_shift_held(fake_pyautogui, monkeypatch):  # noqa: F811
    _Game(fake_pyautogui, monkeypatch, view=[_box("tc", "town_center", 960, 500, 180)])
    async def no_look(*_args):
        raise AssertionError("a look between the clicks")

    monkeypatch.setattr(ex, "_hover_candidates", no_look)
    result = _run(ex.execute_action({"type": "build_farms", "count": 4}))
    assert result.success, result.detail
    calls = [(name, args) for name, args, _ in fake_pyautogui.calls]
    held = calls[calls.index(("keyDown", ("shift",))) : calls.index(("keyUp", ("shift",)))]
    spots = [args for name, args in held if name == "click"]
    assert len(spots) == 4 == fake_pyautogui.names().count("click")
    footprint = ex._footprint("farm")
    for n, (x, y) in enumerate(spots):
        assert all(
            abs(x - a) / footprint.half_width + abs(y - b) / footprint.half_height >= 2
            for a, b in spots[:n]
        )
    assert "wood 1200 -> 960" in result.detail
    assert ex.current_ledger().farm_pace.gap == CLICK_GAPS[1]  # All paid: faster next time.


def test_after_lost_farms_each_spot_is_looked_at(fake_pyautogui, monkeypatch):  # noqa: F811
    game = _Game(
        fake_pyautogui, monkeypatch, obeys=False, view=[_box("tc", "town_center", 960, 500, 180)]
    )
    assert not _run(ex.execute_action({"type": "build_farms", "count": 4})).success
    assert ex.current_ledger().farm_pace.look
    game.obeys = True
    ex.current_ledger().spatial_valid = True  # The next frame came.
    fake_pyautogui.calls.clear()
    seen = []
    monkeypatch.setattr(ex, "_hover_candidates", _hovering(lambda p: seen.append(p) is None))
    assert _run(ex.execute_action({"type": "build_farms", "count": 4})).success
    assert len(seen) == 4
    assert not ex.current_ledger().farm_pace.look


def test_no_more_farms_are_clicked_than_the_wood_pays(fake_pyautogui, monkeypatch):  # noqa: F811
    game = _Game(fake_pyautogui, monkeypatch, view=[_box("tc", "town_center", 960, 500, 180)])
    game.wood = 130
    _run(ex.execute_action({"type": "build_farms", "count": 4}))
    assert fake_pyautogui.names().count("click") == 2


def test_the_pace_of_the_farms_goes_back_after_a_loss():
    pace = FarmPace()
    for _ in range(3):
        pace.note(5, 5)
    assert pace.gap == CLICK_GAPS[3]
    pace.note(5, 3)
    pace.note(5, 5)
    assert pace.gap == CLICK_GAPS[2] and not pace.look
    assert farms_paid(1000, 830, 60, 5) == 3  # Some wood came in meanwhile.
    assert farms_paid(None, 830, 60, 5) == 0


def test_shift_is_let_go_when_the_player_takes_over(fake_pyautogui, monkeypatch):  # noqa: F811
    ex.current_ledger().farm_pace.look = True
    _Game(fake_pyautogui, monkeypatch, view=[_box("tc", "town_center", 960, 500, 180)])

    def take_over(_point):
        ex.current_ledger().player_plays = True
        return True

    monkeypatch.setattr(ex, "_hover_candidates", _hovering(take_over))
    result = _run(ex.execute_action({"type": "build_farms", "count": 4}))
    assert not result.success
    assert "click" not in fake_pyautogui.names()
    assert "keyUp" in fake_pyautogui.names()


# -- Resources under a panel or a window -----------------------------------------


@pytest.fixture
def screen():
    """A frame of 22 December with its real minimap."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[890:1080, 1540:1920] = cv2.imread(str(_FIXTURES / "minimap_view.png"))[:, :, ::-1]
    yield frame
    hud_layout.cover(None)
    roster.set_current(None)


def test_the_view_is_found_on_the_minimap(screen):
    assert view_rect(screen) == Rect(1767, 1005, 1820, 1039)
    assert view_rect(np.zeros_like(screen)) is None


def test_the_view_moves_by_what_the_minimap_shows(screen):
    x, y = view_centre_after(screen, (-960, 0))
    assert abs(x - 1767) <= 1 and abs(y - 1022) <= 1  # Half a view to the left.
    assert view_centre_after(screen, (4000, 0)) is None  # Off the map.


def test_gold_under_the_army_window_is_brought_into_reach(
    fake_pyautogui, monkeypatch, screen  # noqa: F811
):
    game = _Game(fake_pyautogui, monkeypatch, view=[_box("mine", "gold_mine", 1780, 370)])
    hud_layout.cover(Rect(1428, 66, 1900, 800))

    async def capture(_after):
        return screen

    async def moved():
        if "click" in fake_pyautogui.names():
            game.view = [_box("mine", "gold_mine", 1000, 520)]
        return await game.look()

    ex.set_preview_capture_fn(capture)
    ex.set_rescan_fn(moved)
    monkeypatch.setattr(ex, "_selection_rejection", lambda _expected: None)
    _run(game.look())
    target = _run(ex._gather_target_in_reach("gold", (960, 540)))
    assert target is not None and target.point == (1000, 520)
    (x, y), = [args for name, args, _ in fake_pyautogui.calls if name == "click"]
    assert 1793 < x < 1830 and 1000 < y < 1030  # On the minimap, to the right.


def test_the_scoreboard_covers_only_the_rows_it_shows():
    stone = (1700, 740)
    assert not hud_layout_for(1920, 1080).on_map(stone)
    three = tuple(roster.Player(f"p{n}", c, 1, 1) for n, c in enumerate(("blue", "red", "green")))
    roster.set_current(roster.Roster(three))
    try:
        assert hud_layout_for(1920, 1080).on_map(stone)
        assert not hud_layout_for(1920, 1080).on_map((1700, 850))
    finally:
        roster.set_current(None)


# -- The counts all this rests on ------------------------------------------------


@pytest.mark.parametrize(
    ("field", "count"),
    [("wood_workers", 27), ("food_workers", 11), ("gold_workers", 4), ("stone_workers", 1),
     ("villagers", 53)],
)
def test_the_small_counts_are_read_at_1080p(field, count):
    """A 4 was never read, so orders to gather could not be confirmed."""
    bar = cv2.imread(str(_FIXTURES / "counts_minute_55.png"))[:, :, ::-1]
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:60, :840] = bar
    c = resource_ocr.calibration_for(1920, 1080)
    assert resource_ocr.read_hud_count(
        frame, c.fields[field], c.count_white_threshold, c.count_template_dir, c.count_scale
    ) == count


def test_the_farm_price_is_wood():
    assert dict(BY_ID["build_farm"].cost)["wood"] == 60


def test_a_farm_that_never_looked_paid_does_not_hold_back_the_next():
    ordered = {
        "pending_buildings": frozenset({"farm"}), "pending_actions": frozenset({"build_farm"}),
        "reserved_resources": {"wood": 60}, "idle_count": 1,
    }
    assert candidate_by_id("build_farm", replace(_CROWD, **ordered, wood=200)) is not None
    assert candidate_by_id("build_farm", replace(_CROWD, **ordered, wood=130)) is None


def test_a_waiting_house_holds_back_no_order_but_farms():
    """A house waiting for its proof kept six villagers idle for 20 s (25 December)."""
    state = replace(_CROWD, reserved_resources={"wood": 25})
    assert group_ready(state) and farm_batch(state) == 0
