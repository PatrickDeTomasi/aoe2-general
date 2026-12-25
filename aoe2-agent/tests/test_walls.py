"""The ring of walls: straight lines the game fits around whatever stands in their way."""

from __future__ import annotations

import pytest
from gameplay_agent import executor as ex
from gameplay_agent import walls
from gameplay_agent.base_plan import Grid
from gameplay_agent.hud_layout import hud_layout_for
from gameplay_agent.policy.crowd import walls_order
from gameplay_agent.policy.state import PolicyState

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401


def test_the_lines_close_the_ring():
    tiles = {t for corner in walls.CORNERS for leg in walls.legs_at(corner) for t in leg.tiles}
    r = walls.RADIUS
    ring = {(x, y) for x in range(-r, r + 1) for y in range(-r, r + 1) if max(abs(x), abs(y)) == r}
    assert tiles == ring


def _view(corner):
    """The Town Center's place on a 1920x1080 screen after the view moved for `corner`."""
    across, down = ex._corner_view(corner)
    return Grid((960 - across * 1920, 540 - down * 1080), 95.7)


@pytest.mark.parametrize("corner", walls.CORNERS)
def test_each_corner_is_drawn_on_open_map(corner):
    grid, layout = _view(corner), hud_layout_for(1920, 1080)
    for leg in walls.legs_at(corner):
        for tile in (leg.start, leg.end):
            assert layout.on_map(grid.point(tile)), (corner, tile, grid.point(tile))


def test_stone_faces_the_enemy_while_it_lasts():
    front, back = walls.legs_at((-1, -1))[0], walls.legs_at((1, 1))[0]
    enemy = (0.0, -1.0)
    assert walls.corners_from(enemy)[0][1] == -1
    assert walls.material(front, enemy, 15, 200, 100) == "stone"
    assert walls.material(front, enemy, 15, 50, 100) == "palisade"
    assert walls.material(back, enemy, 15, 200, 100) == "palisade"
    assert walls.material(back, enemy, 15, 20, 10) is None


def _state(**change):
    facts = {"age": "Feudal Age", "age_known": True, "villagers": 26, "wood": 150, "stone": 200,
             "population": 30, "buildings_seen": frozenset({"archery_range", "blacksmith"})}
    return PolicyState(**{**facts, **change})


def test_the_ring_waits_for_stone_and_the_bell():
    assert walls_order(_state()) is not None
    for change in (
        {"age": "Dark Age"}, {"stone": 100}, {"wood": 30}, {"bell_rung": True},
        {"villagers": 20}, {"population": 28},
        {"villager_jobs": {"food": 8, "wood": 12}}, {"villager_jobs": {"food": 14, "wood": 7}},
        {"buildings_seen": frozenset({"archery_range"})},
    ):
        assert walls_order(_state(**change)) is None, change
    assert walls_order(_state(walls_drawn=1, stone=40)) is not None  # For its gaps.


def test_a_ring_is_drawn_with_shift_after_the_first_line(monkeypatch, fake_pyautogui):  # noqa: F811
    ledger = ex.current_ledger()
    ex.observe_age("Feudal Age")
    ex.observe_hud(26, 35, {"food": 300, "wood": 300, "gold": 0, "stone": 200}, villagers=26)
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))

    class View:
        enemy = (0.0, -1.0)
        blocked = frozenset()

        def __init__(self, corner):
            self.grid = _view(corner)

    async def act(_step):
        return ex.ActionResult(True, "ok")

    async def builders(_count=None):
        return 5

    async def view(corner, _capture):
        return View(corner)

    lines = []

    async def drag(start, end):
        held = [n for n, *_ in fake_pyautogui.calls].count("keyDown") > [
            n for n, *_ in fake_pyautogui.calls
        ].count("keyUp")
        lines.append((start, end, held))

    async def capture(_after):
        return None

    ex.set_preview_capture_fn(capture)
    monkeypatch.setattr(ex, "execute_action", act)
    monkeypatch.setattr(ex, "_site", lambda: View((1, 1)))
    monkeypatch.setattr(ex, "_select_wall_builders", builders)
    monkeypatch.setattr(ex, "_view_of_corner", view)
    monkeypatch.setattr(ex, "_drag_mouse", drag)
    result = _run(ex._handle_build_walls({}, "walls"))
    ex.set_preview_capture_fn(None)
    assert result.success and len(lines) >= 5  # The other lines wait for wood: 100 stone stay.
    assert [held for *_, held in lines] == [False, *[True] * (len(lines) - 1)]
    assert ledger.walls_drawn == 1 and ex.ledger_policy_state().walls_drawn == 1


def test_the_builders_are_boxed_where_they_stand_closest(monkeypatch, fake_pyautogui):  # noqa: F811
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    spots = [(300, 400), (330, 420), (360, 380), (1500, 300)]
    entities = [
        {"id": f"v{i}", "class": "villager", "center": (x, y), "confidence": 0.9,
         "bbox": (x - 12, y - 25, x + 12, y + 25)}
        for i, (x, y) in enumerate(spots)
    ]
    monkeypatch.setattr(ex, "_detected_entities", entities)
    monkeypatch.setattr(ex, "workers_of", lambda _entities, _job: {"v0", "v1", "v2", "v3"})
    monkeypatch.setattr(ex, "_WALL_BUILDERS", 3)
    boxes = []

    async def drag(start, end):
        boxes.append((start, end))

    monkeypatch.setattr(ex, "_drag_mouse", drag)
    assert _run(ex._select_wall_builders()) == 3
    assert boxes == [((270, 345), (390, 455))]
    assert ex._several_selected()


def test_the_box_leaves_a_crowd_without_work_alone(monkeypatch, fake_pyautogui):  # noqa: F811
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    farmers = [(300, 400), (340, 400), (380, 400), (1000, 300), (1060, 300), (1120, 300)]
    crowd = [(320 + 5 * i, 410) for i in range(6)]
    entities = [
        {"id": f"v{i}", "class": "villager", "center": (x, y), "confidence": 0.9,
         "bbox": (x - 12, y - 25, x + 12, y + 25)}
        for i, (x, y) in enumerate([*farmers, *crowd])
    ]
    monkeypatch.setattr(ex, "_detected_entities", entities)
    boxes = []

    async def drag(start, end):
        boxes.append((start, end))

    monkeypatch.setattr(ex, "_drag_mouse", drag)
    assert _run(ex._box_builders(farmers, "food", 4)) == 3
    assert boxes[0][0][0] == 970


def test_the_scoreboard_tells_the_civilization_the_start_missed(monkeypatch):
    from types import SimpleNamespace

    own = SimpleNamespace(civilization="Italians")
    monkeypatch.setattr(ex.roster, "current", lambda: SimpleNamespace(own=own))
    ex.ledger_policy_state()
    assert ex.current_ledger().civilization.name == "Italians"


def test_a_line_is_cut_to_what_can_be_clicked():
    leg = walls.Leg((0, 5), (10, 5), (0, 1))
    assert walls.in_view(leg, lambda _t: True) == leg
    assert walls.in_view(leg, lambda t: t[0] not in (2, 8)) == walls.Leg((3, 5), (7, 5), (0, 1))
    assert walls.in_view(leg, lambda t: t[0] in (4, 5)) is None


def test_the_army_window_is_asked_aside_only_while_drawing(monkeypatch):
    asked = []

    async def ring(_intent):
        asked.append(ex.hud_layout.aside_wanted())
        raise RuntimeError("the game closed")

    monkeypatch.setattr(ex, "_draw_ring", ring)
    with pytest.raises(RuntimeError):
        _run(ex._handle_build_walls({}, "walls"))
    assert asked == [True] and not ex.hud_layout.aside_wanted()


def test_a_corner_that_was_not_seen_is_tried_again_and_missing_ones_come_first(
    monkeypatch, fake_pyautogui  # noqa: F811
):
    """In match LL the bottom corner had no view, stayed open, and the raid came in there."""
    ledger = ex.current_ledger()
    ex.observe_hud(26, 35, {"food": 300, "wood": 600, "gold": 0, "stone": 200}, villagers=26)

    class View:
        enemy = (0.0, -1.0)
        blocked = frozenset()

        def __init__(self, corner):
            self.grid = _view(corner)

    async def act(_step):
        return ex.ActionResult(True, "ok")

    async def builders(_count=None):
        return 5

    asked = []

    async def view(corner, _capture):
        asked.append(corner)
        return None if corner == (-1, 1) else View(corner)

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "execute_action", act)
    monkeypatch.setattr(ex, "_site", lambda: View((1, 1)))
    monkeypatch.setattr(ex, "_select_wall_builders", builders)
    monkeypatch.setattr(ex, "_wall_crew_at_work", lambda: builders())
    monkeypatch.setattr(ex, "_view_of_corner", view)
    monkeypatch.setattr(ex, "_draw_wall", nothing)
    ex.set_preview_capture_fn(nothing)
    _run(ex._draw_ring("walls"))
    assert asked.count((-1, 1)) == 2
    asked.clear()
    _run(ex._draw_ring("walls"))
    ex.set_preview_capture_fn(None)
    assert asked == [(-1, 1), (-1, 1)] and len(ledger.wall_legs) == 6  # Only what is missing.


def test_a_later_round_sends_builders_to_what_was_left_unfinished():
    from gameplay_agent import walls

    leg = walls.legs_at((1, 1))[0]
    spots = walls.spots_on(leg, frozenset())
    assert len(spots) == 3 and set(spots) <= set(leg.tiles)
    trees = frozenset(leg.tiles[:-1])
    assert walls.spots_on(leg, trees) == [leg.tiles[-1]]
    assert walls.spots_on(leg, frozenset(leg.tiles)) == []


def test_the_visit_replaces_what_the_first_order_was_and_queues_the_rest(monkeypatch):
    held, clicks = [False], []

    class Shift:
        def __enter__(self):
            held[0] = True

        def __exit__(self, *_):
            held[0] = False

    async def click(x, y, button):
        clicks.append((x, y, button, held[0]))

    monkeypatch.setattr(ex, "_shift_held", Shift)
    monkeypatch.setattr(ex, "_check_controls", lambda: None)
    monkeypatch.setattr(ex, "_translate", lambda x, y: (x, y))
    monkeypatch.setattr(ex, "_mouse_click", click)
    _run(ex._visit_wall([(1, 1), (2, 2)], first=True))
    _run(ex._visit_wall([(3, 3)], first=False))
    assert clicks == [(1, 1, "right", False), (2, 2, "right", True), (3, 3, "right", True)]


def test_the_box_grows_over_hidden_cutters_but_not_over_farmers(monkeypatch):
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    box = ex.Rect(900, 400, 1000, 500)
    assert ex._widened(box, []) == (720, 220, 1180, 680)
    left, _, right, _ = ex._widened(box, [(1060, 450)])
    assert left == 720 and right <= 1060


def test_villagers_are_ordered_before_the_first_ring():
    town = {"population": 30, "population_cap": 39, "food": 400}
    assert walls_order(_state(**town, pending_villagers=0)) is None
    assert walls_order(_state(**town, pending_villagers=2)) is not None
    assert walls_order(_state(**{**town, "population_cap": 30}, pending_villagers=0)) is not None
    assert walls_order(_state(**town, pending_villagers=0, walls_drawn=1)) is not None


def test_a_gate_goes_into_the_longest_free_stretch():
    leg = walls.Leg((0, 5), (12, 5), (0, 1))
    assert walls.gate_at(leg, frozenset()) == (6, 5)
    assert walls.gate_at(leg, frozenset({(3, 5)})) == (8, 5)
    assert walls.gate_at(leg, frozenset({(4, 5), (8, 5)})) is None


def test_each_palisade_side_gets_one_gate_with_shift_held(monkeypatch, fake_pyautogui):  # noqa: F811
    ledger = ex.current_ledger()
    ex.observe_hud(26, 35, {"food": 300, "wood": 900, "gold": 0, "stone": 0}, villagers=26)

    class View:
        enemy = (0.0, -1.0)
        blocked = frozenset()

        def __init__(self, corner):
            self.grid = _view(corner)

    async def act(_step):
        return ex.ActionResult(True, "ok")

    async def builders(_count=None):
        return 5

    async def view(corner, _capture):
        return View(corner)

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "execute_action", act)
    monkeypatch.setattr(ex, "_site", lambda: View((1, 1)))
    monkeypatch.setattr(ex, "_select_wall_builders", builders)
    monkeypatch.setattr(ex, "_view_of_corner", view)
    monkeypatch.setattr(ex, "_draw_wall", nothing)
    ex.set_preview_capture_fn(nothing)
    _run(ex._draw_ring("walls"))
    ex.set_preview_capture_fn(None)
    names = [n for n, *_ in fake_pyautogui.calls]
    assert len(ledger.gates) == 4 and names.count("click") == 4
    assert names.count("keyDown") == names.count("keyUp") >= 4


def test_farmers_build_the_walls_while_food_is_plentiful(monkeypatch):
    asked = []

    async def box(spots, kind, _count=None):
        asked.append((len(spots), kind))
        return len(spots)

    seen = {"wood": [(1, 1)] * 5, "food": [(2, 2)] * 9}
    monkeypatch.setattr(ex, "_seen_working", lambda kind: seen[kind])
    monkeypatch.setattr(ex, "_box_builders", box)
    for food, wood in ((500, 60), (200, 60), (400, 700)):
        ex.observe_hud(26, 35, {"food": food, "wood": wood, "gold": 0, "stone": 200}, villagers=26)
        _run(ex._select_wall_builders())
    seen["wood"] = []
    _run(ex._select_wall_builders())
    assert asked == [(9, "food"), (5, "wood"), (5, "wood"), (9, "food")]


class _Corner:
    enemy = (0.0, -1.0)

    def __init__(self, corner, blocked):
        self.grid, self.blocked = _view(corner), blocked


def _mending(monkeypatch, blocked):
    """A whole ring whose first line has trees on it; `blocked` is what stands there now."""
    from gameplay_agent import walls

    ledger = ex.current_ledger()
    ex.observe_hud(40, 55, {"food": 500, "wood": 300, "gold": 0, "stone": 0}, villagers=40)
    legs = [leg for corner in walls.CORNERS for leg in walls.legs_at(corner)]
    ledger.wall_legs = {(leg.start, leg.end) for leg in legs}
    ledger.walls_drawn, ledger.walls_finished_round = 2, True
    first = walls.legs_at(walls.CORNERS[0])[0]
    ledger.wall_held = {(first.start, first.end): frozenset(first.tiles[3:7])}
    asked, drawn = [], []

    async def act(_step):
        return ex.ActionResult(True, "ok")

    async def builders(count=None):
        asked.append(count)
        return count

    async def view(corner, _capture):
        return _Corner(corner, blocked(first))

    async def draw(kind, start, end, *, first):
        drawn.append((kind, first))

    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "execute_action", act)
    monkeypatch.setattr(ex, "_site", lambda: _Corner((1, 1), frozenset()))
    monkeypatch.setattr(ex, "_select_wall_builders", builders)
    monkeypatch.setattr(ex, "_view_of_corner", view)
    monkeypatch.setattr(ex, "_draw_wall", draw)
    ex.set_preview_capture_fn(act)
    try:
        ledger.wall_corner_next = 0
        _run(ex._draw_ring("walls"))
        ledger.wall_corner_next = 0
        _run(ex._draw_ring("walls"))
    finally:
        ex.set_preview_capture_fn(None)
    return asked, drawn


def test_a_hole_left_by_felled_trees_is_closed_once_by_three(monkeypatch):
    asked, drawn = _mending(monkeypatch, lambda _leg: frozenset())
    assert asked == [ex._WALL_MENDERS] and drawn == [("palisade", True)]


def test_while_the_trees_stand_nobody_is_called(monkeypatch):
    asked, drawn = _mending(monkeypatch, lambda leg: frozenset(leg.tiles))
    assert asked == [] and drawn == []


def test_after_a_raid_the_whole_ring_is_gone_over_again(monkeypatch):
    ledger = ex.current_ledger()
    monkeypatch.setattr(type(ledger.base_watch), "active", lambda *_: True)
    asked, drawn = _mending(monkeypatch, lambda _leg: frozenset())
    assert asked == [] and drawn == [] and not ledger.walls_finished_round


def test_few_cutters_are_not_all_swept_into_the_crew(monkeypatch, fake_pyautogui):  # noqa: F811
    """The box widened around three cutters took all ten, and wood ran out (24 December)."""
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "_detected_entities", [])
    widths = []

    async def drag(start, end):
        widths.append(end[0] - start[0])

    monkeypatch.setattr(ex, "_drag_mouse", drag)
    cutters = [(900, 400), (930, 420), (960, 400)]
    for on_wood in (10, 14):
        ex.current_ledger().worker_counts = {"wood": on_wood}
        _run(ex._box_builders(cutters, "wood", 6))
    assert widths[0] == 120 < widths[1]


def _panel(selected):
    """A frame with the pictures of `selected` villagers in the panel at the bottom."""
    import numpy as np

    frame = np.full((1080, 1920, 3), 190, dtype=np.uint8)
    for i in range(min(selected, 16)):
        frame[923:951, 304 + 35 * i : 332 + 35 * i] = 30
    return frame


@pytest.mark.parametrize(("boxed", "wanted", "crew"), [(11, 6, 6), (19, 3, 3), (3, 4, 3)])
def test_whoever_is_too_many_leaves_the_crew(monkeypatch, fake_pyautogui, boxed, wanted, crew):  # noqa: F811
    """Trees hid the cutters: all eleven went to the walls as "six builders" (match eleven)."""
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "_detected_entities", [])
    selected, kept = [boxed], []

    async def drag(_start, _end):
        return None

    clicked = []

    async def drop(index):
        # A second click in the same place is a double click: everybody in view.
        selected[0] = 22 if clicked and clicked[-1] == index else selected[0] - 1
        clicked.append(index)

    async def press(_step, _intent):
        kept.append(selected[0])
        return ex.ActionResult(True, "")

    async def capture(_after):
        return _panel(selected[0])

    monkeypatch.setattr(ex, "_drag_mouse", drag)
    monkeypatch.setattr(ex, "_drop_from_group", drop)
    monkeypatch.setattr(ex, "_handle_press", press)
    ex.set_preview_capture_fn(capture)
    try:
        ex.current_ledger().worker_counts = {"wood": boxed}
        assert _run(ex._box_builders([(900, 400), (930, 420)], "wood", wanted)) == crew
    finally:
        ex.set_preview_capture_fn(None)
    assert kept == [crew]


def test_the_wall_crew_grows_with_the_town():
    sizes = []
    for villagers in (None, 24, 30, 60):
        ex.current_ledger().villagers = villagers
        sizes.append(ex._wall_crew())
    assert sizes == [3, 4, 5, 6]


def test_farmers_stay_while_the_food_for_the_castle_age_is_saved(monkeypatch):
    ledger = ex.current_ledger()
    order = []
    for age, food in (("Feudal Age", 600), ("Feudal Age", 850), ("Castle Age", 600)):
        ledger.current_age, ledger.resources = age, {"food": food, "wood": 100}
        order.append(ex._builders_from()[0])
    assert order == ["wood", "food", "food"]


def test_the_crew_of_the_last_ring_draws_the_next(monkeypatch):
    now, alive, pressed = [500.0], [4], []

    async def group():
        pressed.append("group")

    async def trim(most):
        return min(alive[0], most)

    monkeypatch.setattr(ex, "_now", lambda: now[0])
    monkeypatch.setattr(ex, "_select_wall_group", group)
    monkeypatch.setattr(ex, "_trim_selection", trim)
    ex.set_preview_capture_fn(group)
    try:
        assert _run(ex._wall_crew_at_work()) == 0 and not pressed  # No ring yet.
        ex.current_ledger().walls_begun_at = 450.0
        assert _run(ex._wall_crew_at_work()) == 4
        now[0] = 600.0
        assert _run(ex._wall_crew_at_work()) == 0
    finally:
        ex.set_preview_capture_fn(None)
