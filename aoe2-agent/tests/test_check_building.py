"""A paid barracks the detector misses is proved by its panel.

On 23 December one stood behind two houses for two minutes before a new box for it was
seen: no soldier was trained, with 700 food in the bank and the raid on its way.
"""

from __future__ import annotations

import contextlib

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.policy.reading import CHECK_BUILDING, building_check_due, room_first

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401


@pytest.fixture
def paid(ledger, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: now[0])
    ledger.building_purchases["barracks"] = ex._PurchasedBuilding(1, frozenset(), purchased_at=100.0)
    return now


def _look(monkeypatch, answer):
    opened = []

    async def panel(building, key, modifiers, _intent, *, in_place):
        opened.append((building, key, modifiers))
        return answer

    monkeypatch.setattr(ex, "_open_panel", panel)
    assert _run(ex._handle_check_building({}, "test")).success
    return opened


def test_it_is_looked_for_once_it_could_stand(ledger, paid, monkeypatch):
    due = ex._construction_seconds("barracks")
    paid[0] = 100.0 + due * 0.7
    assert building_check_due(ex.ledger_policy_state()) is None
    paid[0] = 101.0 + due * 1.2
    assert building_check_due(ex.ledger_policy_state()).id == CHECK_BUILDING
    assert _look(monkeypatch, None) == [("barracks", "b", ("ctrl",))]
    assert "barracks" in ledger.buildings_confirmed and not ledger.building_purchases


def test_a_panel_left_open_is_no_proof(ledger, paid, monkeypatch):
    """A stray click had selected the foundation, whose key does nothing."""
    paid[0] = 101.0 + ex._construction_seconds("barracks") * 1.2
    ledger.selected_unit, pressed = "barracks", []

    async def press(action):
        pressed.append(action["key"])
        return ex.ActionResult(True, "ok")

    monkeypatch.setattr(ex, "execute_action", press)
    _look(monkeypatch, "nothing selected")
    assert pressed == ["h"] and "barracks" not in ledger.buildings_confirmed


def test_one_never_finished_is_built_anew(ledger, paid, monkeypatch):
    due = ex._construction_seconds("barracks")
    paid[0] = 101.0 + due * 1.2
    _look(monkeypatch, "another panel")
    assert "barracks" in ledger.building_purchases
    assert building_check_due(ex.ledger_policy_state()) is None  # Not again at once.
    paid[0] = 101.0 + due * 6
    _look(monkeypatch, "another panel")
    assert not ledger.building_purchases and "barracks" not in ledger.buildings_confirmed


def test_seeing_a_barracks_is_no_proof_but_a_missing_one_gets_a_crew(ledger, paid, monkeypatch):
    """Foundations passed for a barracks and a market, and nobody finished them (match SS)."""
    paid[0] = 101.0 + ex._construction_seconds("barracks") * 1.2
    ex.record_observed_buildings([("new", "barracks")])
    assert "barracks" not in ledger.buildings_confirmed
    called = []

    async def crew(name):
        called.append(name)
        return 4

    monkeypatch.setattr(ex, "_crew_to_site", crew)
    _look(monkeypatch, "another panel")
    assert called == ["barracks"]


def test_a_mill_out_of_view_is_proved_too(ledger, paid, monkeypatch):
    ledger.building_purchases["mill"] = ledger.building_purchases.pop("barracks")
    paid[0] = 101.0 + ex._construction_seconds("mill") * 1.2
    assert _look(monkeypatch, None) == [("mill", "i", ("ctrl",))]
    assert "mill" in ledger.buildings_confirmed


def test_a_blacksmith_whose_payment_was_never_seen_is_proved_too(ledger, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: now[0])
    ledger.pending_placements = [ex._PendingPlacement("blacksmith", "wood", 150, 200, 1, noted_at=100.0)]
    assert building_check_due(ex.ledger_policy_state()) is None
    now[0] = 101.0 + ex._construction_seconds("blacksmith") * 1.2
    assert _look(monkeypatch, None) == [("blacksmith", "s", ("ctrl",))]
    assert "blacksmith" in ledger.buildings_confirmed and not ledger.pending_placements


@pytest.fixture
def site(ledger, paid, monkeypatch):
    """A paid barracks, and a view that was lost by the look for it."""
    ledger.sites.append(ex._PendingPlacement(
        "barracks", "wood", 175, 190, 1, home_offset=(300, -100), noted_at=100.0
    ))
    home, pressed = [None], []

    async def press(action):
        pressed.append(action["key"])
        home[0] = (900, 500)
        return ex.ActionResult(True, "ok")

    monkeypatch.setattr(ex, "execute_action", press)
    monkeypatch.setattr(ex, "_resolve_target_class", lambda _name: home[0])
    return pressed


def test_the_crew_finds_the_site_after_the_view_was_lost(site, monkeypatch):
    """25 looks sent nobody, and the raid met no soldier (24 December)."""
    sent = []

    async def crew(building, point):
        sent.append((building, point))
        return 4

    monkeypatch.setattr(ex, "_send_crew", crew)
    assert _run(ex._crew_to_site("barracks")) == 4
    assert site == ["h"] and sent == [("barracks", (1200, 400))]


def test_a_kept_builder_goes_when_no_crew_is_seen(ledger, site, monkeypatch):
    ledger.builders = {"6": 500.0, "5": 0.0}
    keys, clicks = [], []

    async def nobody(_building, _point):
        return 0

    async def key(action, _intent):
        keys.append(action["key"])
        return ex.ActionResult(True, "ok")

    async def click(x, y, button):
        clicks.append((x, y, button))

    monkeypatch.setattr(ex, "_send_crew", nobody)
    monkeypatch.setattr(ex, "_handle_press", key)
    monkeypatch.setattr(ex, "_mouse_click", click)
    monkeypatch.setattr(ex, "_check_controls", lambda: None)
    monkeypatch.setattr(ex, "_translate", lambda x, y: (x, y))
    assert _run(ex._crew_to_site("barracks")) == 1
    assert keys == ["5", "h"] and clicks == [(1200, 400, "right")]
    assert _run(ex._crew_to_site("barracks")) == 0  # He is on his way.


def test_the_idle_finish_every_bare_house(ledger, site, monkeypatch):
    """Only the last house got a builder: four bare ones at 70/70, ten idle (25 December)."""
    clicks, shift, trimmed = [], [], []
    ledger.idle_count = 10
    ledger.population = (70, 70)
    monkeypatch.setattr(ex, "_now", lambda: 900.0)
    for offset in ((200, 100), (-300, 50), (100, -200)):
        ledger.sites.append(ex._PendingPlacement(
            "house", "wood", 25, 200, 1, cap_before=70, home_offset=offset, noted_at=100.0
        ))

    async def idle(_view, _intent, *, remembered=False):
        return None

    async def trim(most):
        trimmed.append(most)
        return 10

    async def click(x, y, button):
        clicks.append((x, y, button, bool(shift)))

    async def key(_action, _intent):
        return ex.ActionResult(True, "ok")

    @contextlib.contextmanager
    def held():
        shift.append(1)
        yield
        shift.pop()

    monkeypatch.setattr(ex, "_select_idle_group", idle)
    monkeypatch.setattr(ex, "_trim_selection", trim)
    monkeypatch.setattr(ex, "_mouse_click", click)
    monkeypatch.setattr(ex, "_handle_press", key)
    monkeypatch.setattr(ex, "_shift_held", held)
    monkeypatch.setattr(ex, "_check_controls", lambda: None)
    monkeypatch.setattr(ex, "_translate", lambda x, y: (x, y))
    assert _run(ex._crew_to_site("house")) == 2 and trimmed == [2]
    assert clicks == [
        (1000, 300, "right", False), (1100, 600, "right", True), (600, 550, "right", True)
    ]


def test_the_army_window_makes_room_for_a_site_under_it(site, monkeypatch):
    """17 looks sent nobody to a barracks under the army window (25 December)."""
    asked, sent = [], []
    layout = ex.hud_layout.hud_layout_for(1920, 1080)
    over = ex.hud_layout.Rect(1100, 300, 1400, 500)

    def ask(wanted):
        asked.append(wanted)
        ex.hud_layout.cover(None if wanted else over)

    async def crew(building, point):
        sent.append((building, point))
        return 4

    monkeypatch.setattr(ex, "_layout", lambda: ex.hud_layout.hud_layout_for(1920, 1080))
    monkeypatch.setattr(ex.hud_layout, "ask_aside", ask)
    monkeypatch.setattr(ex, "_send_crew", crew)
    ex.hud_layout.cover(over)
    try:
        assert layout.on_map((1200, 400)) and not ex._layout().on_map((1200, 400))
        assert _run(ex._crew_to_site("barracks")) == 4
    finally:
        ex.hud_layout.cover(None)
    assert sent == [("barracks", (1200, 400))] and asked == [True, False]


def test_a_house_nobody_finishes_gets_a_crew_when_the_town_is_full(ledger, monkeypatch):
    """Two paid houses had lost their builder: 55/55 for minutes with 700 wood (25 December)."""
    now, sent = [100.0], []
    monkeypatch.setattr(ex, "_now", lambda: now[0])
    ledger.sites.append(ex._PendingPlacement(
        "house", "wood", 25, 200, 1, cap_before=55, home_offset=(200, 100), noted_at=100.0
    ))
    ledger.population, ledger.population_known = (54, 55), True

    async def crew(name):
        sent.append(name)
        return 2

    monkeypatch.setattr(ex, "_crew_to_site", crew)
    assert building_check_due(ex.ledger_policy_state()) is None  # It may still be built.
    now[0] = 101.0 + ex._construction_seconds("house") * ex._HOUSE_OVERDUE_FROM
    assert building_check_due(ex.ledger_policy_state()).id == CHECK_BUILDING
    assert _run(ex._handle_check_building({}, "test")).success and sent == ["house"]
    assert building_check_due(ex.ledger_policy_state()) is None  # Somebody is on his way.
    now[0] += 60.0
    ledger.population = (54, 60)
    assert building_check_due(ex.ledger_policy_state()) is None  # It stands.


def test_room_comes_first_in_a_full_town():
    from dataclasses import replace

    from gameplay_agent.policy.candidates import ActionCandidate
    from gameplay_agent.policy.state import PolicyState

    house = ActionCandidate(id="build_house", description="", cost={}, actions=())
    full = PolicyState(population=55, population_cap=55, population_known=True)
    assert room_first(full, (house,)) is house
    assert room_first(replace(full, overdue_building="house"), (house,)).id == CHECK_BUILDING
    assert room_first(replace(full, population=50), (house,)) is None
    assert room_first(full, ()) is None


def test_a_selected_builder_may_place_though_the_remembered_view_shows_nobody(ledger):
    """The town stood at 20/20 for five minutes: each house refused at its last click."""
    ex.observe_hud(
        20, 20, {"food": 500, "wood": 155, "gold": 0, "stone": 0},
        idle_present=False, idle_count=0, villagers=19,
    )
    ex.set_detected_entities([])
    ledger.spatial_valid, ledger.selected_unit = True, None
    assert "no longer eligible" in ex.build_rejection("q")
    ledger.selected_unit = "villager"
    assert ex.build_rejection("q") is None
