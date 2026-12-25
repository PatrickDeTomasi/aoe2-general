"""Run: ..\\aoe2-agent\\.venv\\Scripts\\python -m pytest test_army_window.py"""
import queue
import random
import tkinter as tk
from types import SimpleNamespace

from announcer import BANTER_EVERY, LINES, Announcer
import army_window
import map_view
from army_window import Touches, Window
from real_input import _KEYBOARD, _MOUSE, Hands, _MouseData

PLAYING = {"match": "playing", "who_plays": "ai", "hud": {"population": "20/30", "idle_count": 0}, "age": "Feudal Age"}


def score(own, enemy):
    return [{"name": "Dad", "side": "own", "score": own}, {"name": "Alex", "side": "enemy", "score": enemy},
            {"name": "Bro", "side": "ally", "score": 9999}]


class Game:
    def __init__(self, **more):
        self.a = Announcer(pick=random.Random(1), **more)
        self.now, self.last = 0.0, {}

    def look(self, seconds=1.0, **change):
        self.now += seconds
        status = PLAYING | {"updated": self.now} | change
        found = self.a.look(self.last, status, self.now)
        self.last = status
        return [s.kind for s in found], " ".join(s.text for s in found)


def test_an_attack_is_told_at_once_with_the_facts_first():
    g = Game()
    g.look()
    kinds, text = g.look(alarm=True, threats=7)
    assert kinds == ["attack"] and "7 enemy soldiers" in text and "attack" in text.lower()
    assert g.look(alarm=False)[0] == [] and g.look(alarm=True)[0] == []  # flicker
    assert g.look(5)[0] == [] and g.look(11)[0] == ["attack_over"]


def test_match_age_lead_and_controls():
    g = Game()
    g.look(scores=score(900, 1200))
    assert g.look(match="paused")[0] == ["paused"]
    assert g.look()[0] == ["resumed"]
    assert g.look(age="Castle Age")[0] == ["age"]
    assert g.look(age="Castle Age", scores=score(1210, 1200))[0] == []
    assert g.look(age="Castle Age", scores=score(1500, 1200))[0] == ["ahead"]
    kinds, text = g.look(age="Castle Age", scores=score(1500, 1900))
    assert kinds == ["behind"] and "Alex" in text
    assert g.look(age="Castle Age", who_plays="player")[0] == ["you_play"]
    assert g.look(age="Castle Age", who_plays="taking_back")[0] == []
    assert g.look(age="Castle Age")[0] == ["army_plays"]


def test_stops_are_explained_once():
    g = Game()
    g.look()
    kinds, text = g.look(stopped="game_not_found")
    assert kinds == ["stopped"] and "press start" in text
    assert g.look(stopped="game_not_found")[0] == []
    assert Game().look(stopped="window_closed")[0] == []


def test_problems_are_told_only_when_they_last():
    g = Game()
    full = {"population": "30/30", "idle_count": 0}
    assert g.look(hud=full)[0] == [] and g.look(10, hud=full)[0] == []
    assert g.look(20, hud=full)[0] == ["housed"] and g.look(20, hud=full)[0] == []


def test_banter_waits_for_quiet_and_can_be_off():
    g = Game()
    g.look()
    assert g.look(BANTER_EVERY)[0] == ["banter"] and g.look(5)[0] == []
    assert g.look(BANTER_EVERY, who_plays="player")[0] == ["you_play"]
    quiet = Game(banter=False)
    quiet.look()
    assert quiet.look(BANTER_EVERY)[0] == []


def test_every_line_can_be_filled_in():
    for lines in LINES.values():
        for line in lines:
            assert "{" not in line.format(who="x", age="x", n=1, why="x", name="x")


def test_only_the_players_own_hand_counts():
    felt = []
    hands = Hands(lambda: felt.append(1), lambda: None)
    move, click = _MouseData(x=30, y=0), _MouseData(buttons=1)
    hands.event(_MOUSE, False, _MouseData(x=900, y=900), 1)
    hands.event(_MOUSE, False, click, 1)
    hands.event(_KEYBOARD, False, move, 1)
    hands.event(_MOUSE, True, move, 1)
    hands.event(_MOUSE, True, move, 2)  # Two small bumps, a second apart.
    assert not felt
    hands.event(_MOUSE, True, move, 2.1)
    assert len(felt) == 1
    hands.event(_MOUSE, True, click, 3)
    hands.event(_KEYBOARD, True, move, 4)
    assert len(felt) == 3


def test_one_bump_asks_nothing():
    touches = Touches()
    assert not touches.add(0) and not touches.add(1)
    assert touches.add(1.6)
    assert not touches.add(10)


def test_a_score_that_could_not_be_read_is_left_out():
    g = Game()
    g.look(scores=score(1000, 900))
    assert g.look(scores=score(None, 900))[0] == []
    assert g.look(scores=score(1000, None))[0] == []


def test_one_error_never_stops_the_window(tmp_path, monkeypatch):
    monkeypatch.setattr(army_window, "ERRORS", tmp_path / "errors.log")
    monkeypatch.setattr(army_window, "START", tmp_path / "start.now")
    booked, drawn = [], []
    window = SimpleNamespace(todo=queue.Queue(), root=SimpleNamespace(after=lambda ms, step: booked.append(step)),
                             _tick=None, _draw=lambda: drawn.append(1), now={}, last_error="", running=True)
    window._safely = lambda step: Window._safely(window, step)
    window.todo.put(lambda: 1 / 0)
    window.todo.put(lambda: drawn.append("after the error"))
    Window._tick(window)
    assert booked and drawn == ["after the error", 1]
    assert "ZeroDivisionError" in (tmp_path / "errors.log").read_text(encoding="utf-8")


def test_a_window_beside_the_town_center_covers_the_base():
    screen, size = (1920, 1080), (466, 517)
    assert army_window.over_the_base(1066, 110, size, screen)
    assert not army_window.over_the_base(1454, 60, size, screen)
    assert not army_window.over_the_base(-900, 200, size, screen)


def test_a_clock_that_stands_still_is_no_news():
    """At each defeat the window failed on the line for an agent that has stopped."""
    news = Announcer().look({"match": "playing"}, {"match": "stopped"}, 100.0)
    assert not any(said.kind == "stopped" for said in news)


def test_the_window_steps_aside_and_comes_back():
    moves = []
    root = SimpleNamespace(winfo_x=lambda: 1454, winfo_y=lambda: 60, winfo_screenwidth=lambda: 1920,
                           geometry=moves.append, update_idletasks=lambda: None)
    hidden = []
    window = SimpleNamespace(root=root, aside=None, map=SimpleNamespace(hide=hidden.append))
    for wanted in (False, True, True, False, False):
        Window._step_aside(window, wanted)
    assert moves == ["+5760+60", "+1454+60"] and window.aside is None
    assert hidden == [True, False]  # The map goes with it.


def test_the_first_start_after_installing_needs_no_logs_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(army_window, "AGENT", tmp_path / "agent")
    monkeypatch.setattr(army_window, "RUNNING", tmp_path / "running.json")
    monkeypatch.setattr(army_window.subprocess, "Popen", lambda *a, **k: SimpleNamespace(poll=lambda: None))
    army = army_window.Army(practice=False)
    assert army.start() is None
    assert army.log.exists()


MAP = {
    "version": 3, "bounds": [-60, -60, 60, 60], "explored": [[y, -8, 8] for y in range(-8, 9)],
    "water": [[9, 0, 3]], "resources": {"tree": [[-7, -8, -5]], "gold_mine": [[6, 5, 6]]},
    "walls": [[-9, -3, 3]], "ring": [[13, -13, 13]],
    "buildings": [["town_center", 0.0, 0.0, 4, "standing", 0], ["farm", 3.5, 0.5, 3, "placed", 0]],
    "planned": [[1, "house", -5.0, 3.0, 2], [2, "town_center", 24.0, -2.0, 4]],
}


def test_the_map_has_the_ground_the_buildings_and_the_plan_in_order():
    drawn = map_view.shapes(MAP, 400, 300)
    fills = {s.fill for s in drawn if isinstance(s, map_view.Shape)}
    assert {map_view.GROUND, map_view.WALL, map_view.BUILDING_COLORS["town_center"],
            map_view.RESOURCE_COLORS["gold_mine"]} <= fills
    assert [label.text for label in drawn if isinstance(label, map_view.Label)][-2:] == ["1", "2"]
    # The base and all that is planned fit on the canvas.
    points = [s.points for s in drawn if isinstance(s, map_view.Shape) and s.dashed]
    assert all(0 <= x <= 400 and 0 <= y <= 300 for p in points for x, y in zip(p[::2], p[1::2]))


def test_the_map_window_opens_draws_and_closes_without_showing(monkeypatch):
    root = tk.Tk()
    root.withdraw()
    toplevel = tk.Toplevel

    def unseen(master):
        window = toplevel(master)
        window.withdraw()
        return window

    monkeypatch.setattr(map_view.tk, "Toplevel", unseen)
    monkeypatch.setattr(map_view.MapWindow, "_keep_out_of_sight", lambda self: None)
    try:
        view = map_view.MapWindow(root)
        view.show(MAP)  # Closed: only kept.
        view.toggle()
        view.canvas.winfo_width, view.canvas.winfo_height = lambda: 400, lambda: 300
        view.show(None)
        drawn = len(view.canvas.find_all())
        view.show(MAP)  # Nothing changed: not drawn again.
        assert drawn and len(view.canvas.find_all()) == drawn
        assert view.area() is None  # Not on the screen, so it covers nothing.
        view.toggle()
        assert not view.shown
    finally:
        root.destroy()
