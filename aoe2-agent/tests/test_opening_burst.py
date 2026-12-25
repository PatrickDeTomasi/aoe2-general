"""The opening's blind keys: their order, nobody left standing, and the player first."""

from __future__ import annotations

import asyncio
import math
import threading
import time
from types import SimpleNamespace

import pytest
from gameplay_agent import executor as ex
from gameplay_agent import opening_burst as ob
from gameplay_agent import window_link
from gameplay_agent.entity_snapshot import snapshot_entities
from gameplay_agent.goals import GoalManager
from gameplay_agent.loops.context import LoopContext
from gameplay_agent.loops.snapshot import Perception, SpatialRefresh
from gameplay_agent.loops.source import Sighting
from gameplay_agent.match_start import MatchStart
from gameplay_agent.memory import AgentMemory

from tests.loop_fakes import FakeActuator, FakeSource

_START = {
    "food": 200, "wood": 200, "gold": 100, "stone": 200, "population": "4/5",
    "villagers": 3, "idle_present": True, "idle_count": 3,
}
_VILLAGERS = [(800, 420), (1130, 440), (1000, 700)]
_SHEEP = (880, 640)


def _entity(ident, cls, center, half=(20, 30)):
    x, y = center
    return {
        "id": ident, "class": cls, "center": center, "confidence": 0.9,
        "bbox": (x - half[0], y - half[1], x + half[0], y + half[1]),
    }


def _scene():
    return [
        _entity("tc", "town_center", (960, 500), (110, 100)),
        _entity("sheep_1", "sheep", _SHEEP),
        *[_entity(f"villager_{n}", "villager", at, (15, 25)) for n, at in enumerate(_VILLAGERS)],
    ]


class _Keyboard:
    """Records every input, in order."""

    def __init__(self):
        self.events: list[tuple] = []
        self.shift = False
        self.after = lambda event: None

    def _note(self, *event):
        self.events.append(event)
        self.after(event)

    def press(self, key):
        self._note("press", key)

    def hotkey(self, *keys):
        self._note("press", "+".join(keys))

    def keyDown(self, key):
        self.shift = self.shift or key == "shift"

    def keyUp(self, key):
        self.shift = self.shift and key != "shift"

    def click(self, x, y):
        self._note("shift_click" if self.shift else "click", (x, y))

    def rightClick(self, x, y):
        self._note("shift_order" if self.shift else "order", (x, y))

    def scroll(self, clicks, **_at):
        self._note("scroll", clicks)

    def moveTo(self, *_at):
        pass

    @property
    def keys(self):
        return [event[1] for event in self.events if event[0] == "press"]


class _Look(FakeSource):
    """One detector pass: the town, with the food the keys left."""

    def __init__(self, ledger, food=0, entities=None):
        super().__init__()
        self.ledger = ledger
        self.food = food
        self.entities = _scene() if entities is None else entities

    async def capture_spatial(self, timings, *, selection_only=False, skip_selection=False):
        now = time.monotonic()
        readings = dict(_START, food=self.food)
        frame = Perception(
            width=1920, height=1080, entities=tuple(self.entities), hud_readings=readings,
            input_revision=self.ledger.input_revision,
            camera_revision=self.ledger.camera_revision,
            economic_revision=self.ledger.economic_revision,
            captured_at=now, spatial_captured_at=now, hud_captured_at=now,
            tick=1, capture_id=1, spatial_capture_id=1,
        )
        self.spatial_captures += 1
        return SpatialRefresh(
            now, self.ledger.input_revision, True, hud_readings=readings, sighting=Sighting(frame)
        )


async def _running():
    return "stopped"


async def _bar_after_the_orders():
    """The house paid for, and nobody idle."""
    return dict(_START, food=0, wood=175, idle_present=False, idle_count=0)


@pytest.fixture
def game(monkeypatch, tmp_path):
    keyboard = _Keyboard()
    monkeypatch.setattr(ex, "pyautogui", keyboard)
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "get_input_scale", lambda: 1.0)
    monkeypatch.setattr(ex, "game_platform", lambda: "windows")
    monkeypatch.setattr(ex, "_preview_capture_fn", None)
    monkeypatch.setattr(ob, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ob, "game_in_front", lambda: True)
    monkeypatch.setattr(ob, "ensure_game_focused", lambda: True)
    monkeypatch.setattr(ob, "_why_ignored", _running)
    monkeypatch.setattr(ob, "_read_bar", _bar_after_the_orders)
    monkeypatch.setattr(window_link, "_closed", threading.Event())
    ex.reset_build_gates()
    ledger = ex.ActionLedger()
    token = ex.bind_ledger(ledger)
    state = SimpleNamespace(keyboard=keyboard, ledger=ledger)

    def context(**source):
        return LoopContext(
            memory=AgentMemory(), goal_manager=GoalManager(),
            goal_logger=SimpleNamespace(), source=_Look(ledger, **source),
            actuator=FakeActuator(), ledger=ledger,
        )

    state.context = context
    yield state
    ex.unbind_ledger(token)
    ex._detected_entities = []


def _start(**changed):
    return MatchStart(time.monotonic(), True, dict(_START, **changed), True, "")


def _play(ctx, start=None):
    return asyncio.run(ob.play_opening(ctx, start or _start()))


def test_the_keys_go_out_before_anything_is_looked_at(game):
    ctx = game.context()
    looked = []
    game.keyboard.after = lambda event: looked.append(ctx.source.spatial_captures)
    _play(ctx)
    first = [event for event in game.keyboard.events[:11]]
    assert first == [
        ("press", "h"), ("press", "q"), ("press", "q"), ("press", "q"), ("press", "q"),
        ("press", ","), ("press", "g"), ("press", "ctrl+backspace"), ("scroll", 5),
        ("press", "h"), first[10],
    ]
    assert looked[:10] == [0] * 10 and ctx.source.spatial_captures == 1


def test_nobody_stands_after_the_house(game):
    ctx = game.context()
    result = _play(ctx)
    assert result.house and result.builders == 2 and not result.stopped
    events = game.keyboard.events
    selected = [event[1] for event in events if event[0] in {"click", "shift_click"}]
    # One, the other, and the first one added to it: each a different villager's body.
    builders = {min(_VILLAGERS, key=lambda at: math.dist(at, spot)) for spot in selected[:3]}
    assert len(builders) == 2 and all(math.dist(spot, at) < 20 for spot in selected[:3]
                                      for at in [min(_VILLAGERS, key=lambda v: math.dist(v, spot))])
    # The house, then food queued behind it for both builders.
    queued = events.index(("shift_order", _SHEEP))
    placement = events.index(("press", "q"), events.index(("press", "ctrl+6")))
    assert events[placement + 2][0] == "click" and queued == placement + 3
    # The third villager: selected as idle and sent to the same food.
    assert events[queued + 1 : queued + 3] == [("press", "shift+."), ("order", _SHEEP)]
    # And new villagers follow by themselves.
    assert events[queued + 3 :] == [("press", "h"), ("order", _SHEEP)]
    assert game.ledger.gather_points.kind == "food"
    assert set(game.ledger.builders) == {"6", "5"}
    assert "house" in game.ledger.building_purchases  # Paid, by the bar read after it.
    assert not any(key in {"ctrl+1", "ctrl+2", "1", "2", "shift+tab"} for key in game.keyboard.keys)
    assert ctx.opening.reached >= {"all_starting_villagers_working", "first_house_placed"}


def test_four_villagers_are_on_order(game):
    ctx = game.context()
    _play(ctx)
    assert [order.unit for order in game.ledger.pending_training] in ([], ["villager"] * 4)
    assert ctx.opening.reached >= {"start_signal", "first_key", "villagers_queued", "scout_scouting"}


def test_keys_the_game_missed_are_pressed_again(game):
    result = _play(game.context(food=200))  # Nothing was spent.
    assert game.keyboard.keys[:9].count("q") == 4
    again = game.keyboard.events.index(("press", "h"), 10)
    assert game.keyboard.events[again + 1 : again + 5] == [("press", "q")] * 4
    assert result.house  # The town is looked at anew, and the opening goes on.


def test_a_paused_match_is_waited_for_and_opened_then(game, monkeypatch):
    seen = iter(["paused", "paused", "stopped"])

    async def why():
        return next(seen)

    monkeypatch.setattr(ob, "_why_ignored", why)
    monkeypatch.setattr(ob, "_PAUSE_POLL_SECONDS", 0.0)
    result = _play(game.context(food=200))
    assert game.keyboard.keys.count(",") == 2 and game.keyboard.keys.count("g") == 2
    assert result.house
    assert len(game.ledger.pending_training) <= 4  # Not noted a second time.


def test_the_marker_over_an_idle_villager_is_not_clicked(monkeypatch):
    monkeypatch.setattr(ob, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    body = _entity("body", "villager", (800, 500), (12, 20))
    marker = dict(_entity("marker", "villager", (800, 455), (10, 26)), confidence=0.55)
    points = ob._villagers(snapshot_entities([body, marker]), (960, 600))
    assert len(points) == 1 and points[0][1] > 480


def test_huns_build_no_house(game):
    ctx = game.context()
    result = _play(ctx, _start(population="4/200"))
    assert not result.house
    assert not any(event[0] in {"click", "shift_click"} for event in game.keyboard.events)
    assert ("press", "shift+.") in game.keyboard.events


def test_without_villagers_in_view_all_idle_ones_build_and_then_work(game):
    scene = [e for e in _scene() if e["class"] != "villager"]
    result = _play(game.context(entities=scene))
    assert result.house and result.builders == 0
    events = game.keyboard.events
    assert ("press", "shift+.") in events and ("shift_order", _SHEEP) in events


def test_the_player_taking_over_stops_it(game):
    ctx = game.context()

    def take_over(event):
        if event == ("press", "q"):
            ctx.control.ask("player")

    game.keyboard.after = take_over
    result = _play(ctx)
    assert result.stopped == "player"
    assert game.keyboard.events == [("press", "h"), ("press", "q")]
    assert game.ledger.player_plays and ctx.control.who == "player"
    assert not game.ledger.pending_placements


def test_the_player_s_hand_is_waited_for(game, monkeypatch):
    monkeypatch.setattr(ob, "_TOUCH_WAIT_SECONDS", 0.05)
    ctx = game.context()
    ctx.control.touched_at = time.monotonic() + 100
    assert _play(ctx).stopped == "player_touches"
    assert game.keyboard.events == []


def test_nothing_goes_to_another_window(game, monkeypatch):
    monkeypatch.setattr(ob, "game_in_front", lambda: False)
    monkeypatch.setattr(ob, "ensure_game_focused", lambda: False)
    assert _play(game.context()).stopped == "not_in_front"
    assert game.keyboard.events == []


@pytest.mark.parametrize(
    ("food", "population", "cap", "count"),
    [(200, 4, 5, 4), (0, 7, 10, 0), (350, 4, 5, 6), (200, 4, 200, 4), (150, 5, 5, 3)],
)
def test_as_many_villagers_as_the_food_and_room_pay_for(food, population, cap, count):
    assert ob.villagers_to_queue(food, population, cap) == count
