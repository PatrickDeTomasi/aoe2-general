"""Purchases without waiting for recognition or moving the view, and where time goes.

On 22 December 470 waits for a fresh view took 413 of 1,155 seconds, and 537 of 937
detections were thrown away because a "Go to" key had moved the view meanwhile.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
from gameplay_agent import action_clock, game_stats, screen, window
from gameplay_agent import executor as ex
from gameplay_agent.capture import Frame
from gameplay_agent.loops.source import panel_boxes
from gameplay_agent.resource_ocr import calibration_for
from gameplay_agent.select_all import SelectAll, view_moved
from gameplay_agent.window import GameGeometry

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401

_RICH = {"food": 5000, "wood": 5000, "gold": 5000, "stone": 0}


def _ground(shift=0):
    """Textured ground, moved sideways by `shift` pixels."""
    rng = np.random.default_rng(3)
    coarse = np.kron(rng.integers(40, 200, (54, 130), np.uint8), np.ones((20, 20), np.uint8))
    return np.repeat(coarse[:, 300 + shift : 2220 + shift, None], 3, axis=2)


class _Town:
    """A game with some barracks: "Select all" shows no name where several stand."""

    def __init__(self, fake, monkeypatch, *, barracks=1, moves=False):
        self.fake, self.barracks, self.moves = fake, barracks, moves
        self.shift = self.looks = 0
        for name in ("RESCAN_SETTLE_DELAY", "PANEL_SETTLE_DELAY", "_PANEL_SECOND_LOOK_SECONDS"):
            monkeypatch.setattr(ex, name, 0.0)
        monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
        ex.set_rescan_fn(self.no_detection)
        ex.set_selection_refresh_fn(self.panel)
        ex.set_preview_capture_fn(self.capture)
        ledger = ex.current_ledger()
        ex.observe_age("Castle Age")
        ledger.buildings_confirmed |= {"barracks", "town_center"}
        ledger.spatial_valid = True
        ex.observe_hud(60, 200, dict(_RICH), idle_present=False, villagers=40)

    def pressed(self):
        return ["+".join(args) for name, args, _ in self.fake.calls if name in ("press", "hotkey")]

    async def no_detection(self):
        raise AssertionError("waited for recognition")

    async def panel(self):
        self.looks += 1
        ledger, last = ex.current_ledger(), self.pressed()[-1]
        if last.startswith("ctrl+shift") and self.moves:
            self.shift += 200
        named = {"ctrl+b": "barracks", "h": "town_center", "ctrl+shift+h": "town_center"}
        ledger.selected_unit = named.get(last)
        if last == "ctrl+shift+b" and self.barracks == 1:
            ledger.selected_unit = "barracks"
        ledger.selected_at_revision = ledger.hud_revision = ledger.input_revision
        return True

    async def capture(self, _after):
        return _ground(self.shift % 600)


def _train():
    return _run(ex.execute_action({"type": "train_unit", "unit": "spearman"}))


def test_units_are_bought_without_moving_the_view(fake_pyautogui, monkeypatch):  # noqa: F811
    town = _Town(fake_pyautogui, monkeypatch)
    camera = ex.current_ledger().camera_revision
    assert _train().success
    assert town.pressed()[0] == "ctrl+shift+b" and set(town.pressed()[1:]) == {"w"}
    assert town.looks == 1  # The panel once; the bank is read by the next frame.
    assert ex.current_ledger().camera_revision == camera
    assert ex.current_ledger().spatial_valid
    assert ex.current_ledger().select_all.proofs == 1


def test_several_buildings_share_one_larger_order(fake_pyautogui, monkeypatch):  # noqa: F811
    town = _Town(fake_pyautogui, monkeypatch, barracks=3)
    assert _train().success
    assert town.pressed()[:3] == ["ctrl+shift+b", "ctrl+b", "ctrl+shift+b"]  # Proves there are more.
    assert town.pressed().count("w") == 10
    ex.observe_hud(60, 200, dict(_RICH), idle_present=False, villagers=40)
    ex.current_ledger().pending_training.clear()
    ex.current_ledger().kept_panel = None  # Something else was selected meanwhile.
    fake_pyautogui.calls.clear()
    assert _train().success
    assert town.pressed()[:2] == ["ctrl+shift+b", "w"]


def test_nothing_is_bought_on_an_unknown_panel(fake_pyautogui, monkeypatch):  # noqa: F811
    town = _Town(fake_pyautogui, monkeypatch, barracks=3)

    async def nothing_named():
        ledger = ex.current_ledger()
        ledger.selected_unit, ledger.selected_at_revision = None, ledger.input_revision
        return True

    ex.set_selection_refresh_fn(nothing_named)
    assert not _train().success
    assert "w" not in town.pressed()


def test_keys_that_move_the_view_are_given_up(fake_pyautogui, monkeypatch):  # noqa: F811
    town = _Town(fake_pyautogui, monkeypatch, moves=True)
    camera = ex.current_ledger().camera_revision
    assert _train().success
    assert ex.current_ledger().camera_revision > camera
    ex.current_ledger().select_all.moves = 2
    ex.observe_hud(60, 200, dict(_RICH), idle_present=False, villagers=40)
    ex.current_ledger().pending_training.clear()
    ex.current_ledger().kept_panel = None  # Something else was selected meanwhile.
    fake_pyautogui.calls.clear()
    assert _train().success
    assert town.pressed()[0] == "ctrl+b"


def test_a_moved_view_is_told_from_a_still_one():
    assert not view_moved(_ground(), _ground())
    assert view_moved(_ground(), _ground(200))
    seen = SelectAll()
    seen.note_view("mill", moved=False, in_view=True)
    assert seen.proofs == 0  # The building stood in the middle already.
    assert not seen.to_compare("mill") and seen.to_compare("market")  # Once per kind.


@pytest.mark.parametrize("key", ["delete", "del", "Delete"])
@pytest.mark.parametrize("modifiers", [[], ["shift"]])
def test_delete_is_never_pressed(fake_pyautogui, key, modifiers):  # noqa: F811
    result = _run(ex._handle_press({"type": "press", "key": key, "modifiers": modifiers}, ""))
    assert not result.success
    assert not {"press", "hotkey"} & set(fake_pyautogui.names())


def test_the_build_menu_keeps_the_view_and_the_bank(fake_pyautogui):  # noqa: F811
    ledger = ex.current_ledger()
    ex.observe_hud(20, 50, dict(_RICH), idle_present=True)
    ledger.hud_revision = ledger.input_revision
    ledger.spatial_valid = True
    camera = ledger.camera_revision
    for step in ex.build_menu_steps("q", "house")[:2]:
        assert _run(ex.execute_action(step)).success
    assert ledger.resources_current() and ledger.camera_revision == camera
    entity = {"id": "a", "class": "house", "captured_at": time.monotonic(), "capture_id": 1,
              "camera_revision": camera}
    ex.set_detected_entities([entity])
    assert ex._view_serves_placement()
    ex.set_detected_entities([{**entity, "captured_at": time.monotonic() - 5}])
    assert not ex._view_serves_placement()


# -- Capturing and finding the window ---------------------------------------------


def test_only_the_bar_and_the_name_are_captured(monkeypatch):
    geometry = GameGeometry(100, 50, 1920, 1080)
    monkeypatch.setattr(screen, "_game_geometry", lambda: geometry)
    monkeypatch.setattr(screen, "game_platform", lambda: "windows")
    grabbed = []

    class Grabber:
        def grab(self, area, _monitor, *, after=None):
            grabbed.append(area.rect)
            return Frame(b"\x09" * (area.width * area.height * 3), area.width, area.height, 7.0)

        def close(self):
            pass

    calibration = calibration_for(1920, 1080)
    boxes = panel_boxes(calibration, 1920)
    base = screen.NativeCapture(b"\x01" * (1920 * 1080 * 3), 1920, 1080, 1.0, geometry.rect)
    with screen.use_grabber(Grabber()):
        frame = screen.capture_parts(boxes, base=base, after=5.0)
    assert len(grabbed) == 2 and sum(w * h for _, _, w, h in grabbed) < 1920 * 1080 / 10
    pixels = frame.pixels()
    for box in calibration.fields.values():
        assert (box.crop(pixels) == 9).all()
    assert pixels[500, 900, 0] == 1 and frame.captured_at == 7.0


def test_the_game_window_is_looked_for_once(monkeypatch):
    found = SimpleNamespace(title=window.AOE2_WINDOW_TITLE)
    asked = []
    monkeypatch.setattr(window, "PYGETWINDOW_AVAILABLE", True)
    monkeypatch.setattr(window, "_found_window", None)
    monkeypatch.setattr(
        window, "gw", SimpleNamespace(getWindowsWithTitle=lambda t: asked.append(t) or [found]),
        raising=False,
    )
    assert window.find_game_window() is window.find_game_window() is found
    assert len(asked) == 1
    found.title = ""  # Closed.
    window.find_game_window()
    assert len(asked) == 2


# -- Where the time goes ------------------------------------------------------------


def test_an_action_s_time_is_split_by_what_it_waited_for():
    async def wait():
        time.sleep(0.06)
        return True

    action_clock.start()
    assert _run(action_clock.timed("panel", wait)())
    spent = action_clock.breakdown()
    # The clock of Windows ticks every 16 ms.
    assert spent["panel"] >= 40 and set(spent) == {"panel", "other"}
    action_clock.start()
    assert "panel" not in action_clock.breakdown()


def test_the_review_shows_what_the_actions_time_went_into():
    def done(action, took, **spent):
        return {"event": "act_execution_outcome", "at": 1.0, "action": action, "success": True,
                "took_ms": took, "spent_ms": spent}

    spent = game_stats.time_spent([
        done("queue_villager", 400, panel=200, other=200), done("queue_villager", 600, panel=600),
        {"event": "act_execution_outcome", "at": 1.0, "action": "old", "success": True},
    ])
    assert spent["queue_villager"] == {"count": 2, "typical": 500, "panel": 400, "other": 100}
    assert spent["all"]["count"] == 2 and "old" not in spent


def test_a_building_go_to_finds_nothing_of_twice_is_gone(ledger):
    ledger.buildings_confirmed.add("castle")
    ledger.selected_unit = None  # Nothing read says nothing.
    for _ in range(3):
        ex._note_not_found("castle")
    ledger.selected_unit = "town_center"
    ex._note_not_found("castle")
    assert "castle" in ledger.buildings_confirmed
    ex._note_not_found("castle")
    assert "castle" not in ledger.buildings_confirmed
