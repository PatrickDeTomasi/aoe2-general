"""A paid barracks the detector misses is proved by its panel.

On 23 December one stood behind two houses for two minutes before a new box for it was
seen: no soldier was trained, with 700 food in the bank and the raid on its way.
"""

from __future__ import annotations

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.policy.reading import CHECK_BUILDING, building_check_due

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
