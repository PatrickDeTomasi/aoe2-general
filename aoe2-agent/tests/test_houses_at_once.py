"""Several houses with one villager, when the town grows fast and has the wood.

In the match of 14:32 the town stood at its population cap in 1,253 of 4,756 readings,
with over 10,000 wood banked.
"""

from __future__ import annotations

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.live_tests import _houses
from gameplay_agent.policy.candidates import houses_at_once, housing_needed
from gameplay_agent.policy.state import PolicyState

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401

_ARMY = frozenset({"barracks", "archery_range", "stable"})


def _state(**change):
    facts = {
        "age": "Castle Age", "population": 80, "population_cap": 80, "villagers": 50,
        "wood": 10000, "buildings_seen": _ARMY,
    }
    return PolicyState(**{**facts, **change})


@pytest.mark.parametrize(
    ("change", "houses"),
    [
        ({}, 4),
        ({"wood": 160}, 2),  # Other work keeps its wood.
        ({"wood": 30}, 1),
        ({"population": 185, "population_cap": 190}, 2),  # Never past 200.
        ({"population": 195, "population_cap": 195}, 1),
        # The first houses: one Town Center needs no more, and wood is short.
        ({"population": 4, "population_cap": 5, "wood": 200, "buildings_seen": frozenset()}, 1),
        ({"age": "Dark Age", "population": 11, "population_cap": 15, "wood": 400,
          "buildings_seen": frozenset()}, 1),
    ],
)
def test_as_many_as_a_minute_of_training_needs(change, houses):
    assert houses_at_once(_state(**change)) == houses


def test_no_more_are_ordered_while_a_batch_is_built():
    assert housing_needed(_state())
    assert not housing_needed(_state(cap_coming=100))
    assert housing_needed(_state(population=95, cap_coming=100))


@pytest.fixture
def placing(monkeypatch, fake_pyautogui):  # noqa: F811
    """A house on the cursor; the preview is red left of x=600."""
    ledger = ex.current_ledger()
    ex.observe_age("Castle Age")
    ex.observe_hud(80, 80, {"food": 900, "wood": 5000, "gold": 0, "stone": 0}, villagers=50)
    ledger.buildings_confirmed |= _ARMY

    async def capture(_after):
        raise AssertionError("the hover is faked")

    async def first(step):
        # Shift would put the first house behind the villager's farming, which never ends.
        assert not any(name == "keyDown" for name, *_ in fake_pyautogui.calls)
        if step["type"] == "press":
            return ex.ActionResult(True, "ok")
        ex._note_pending_placement("q", menu="q", point=(900, 500))
        return ex.ActionResult(True, "ok")

    async def hover(spots, _footprint, _capture):
        good = spots[0][0] >= 600
        return ex._Hover(spots[0] if good else None, 1, True, () if good else tuple(spots))

    clicks = []

    async def click(x, y, button):
        held = sum(n == "keyDown" for n, *_ in fake_pyautogui.calls) > sum(
            n == "keyUp" for n, *_ in fake_pyautogui.calls
        )
        clicks.append((x, y, button, held))

    ex.set_preview_capture_fn(capture)
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "execute_action", first)
    monkeypatch.setattr(ex, "_hover_candidates", hover)
    monkeypatch.setattr(ex, "_mouse_click", click)
    monkeypatch.setattr(ex, "_planned_spots", lambda *_: [(905, 505), (300, 500), (1200, 500)])
    monkeypatch.setattr(ex, "_free_ground", lambda *_: [(1200, 700), (900, 800), (1500, 500)])
    yield clicks
    ex.set_preview_capture_fn(None)


_STEP = {"type": "click", "auto_placement": True, "building_key": "q", "menu": "q"}


def test_one_villager_gets_four_houses(placing, fake_pyautogui):  # noqa: F811
    assert _run(ex._place_houses(dict(_STEP), "house")).success
    assert [c[:2] for c in placing] == [(1200, 500), (1200, 700), (900, 800)]
    assert all(held for *_, held in placing)
    assert fake_pyautogui.calls[-1][0] == "keyUp"
    ledger = ex.current_ledger()
    assert [p.building_class for p in ledger.pending_placements] == ["house"]
    assert ex.ledger_policy_state().cap_coming == 100


def test_no_more_are_placed_when_the_first_house_fails(placing, monkeypatch, fake_pyautogui):  # noqa: F811
    async def fails(_step):
        return ex.ActionResult(False, "red")

    monkeypatch.setattr(ex, "execute_action", fails)
    assert not _run(ex._place_houses(dict(_STEP), "house")).success
    assert not placing and not fake_pyautogui.calls
    assert ex.ledger_policy_state().cap_coming == 0


def test_the_live_check_wants_the_cap_to_rise_by_the_batch():
    batch = {"event": "houses_placed", "placed": 3, "cap": 80}
    events = [{**batch, "at": 0.0}, {**batch, "at": 500.0, "cap": 95}]
    read = [{"event": "ocr_readings", "at": 90.0, "population": "80/95"}]
    assert _houses(events[:1]) is None
    assert not _houses([*events, *read])[0]
    assert _houses([*events, *read, {**read[0], "at": 590.0, "population": "95/110"}])[0]


@pytest.mark.parametrize(
    ("change", "farms"),
    [
        ({"wood": 233}, 3),
        ({"wood": 150}, 2),
        ({"wood": 90}, 1),
        ({"wood": 400, "building_counts": {"farm": 7}}, 1),  # Eight are enough for now.
        ({"wood": 400, "age": "Feudal Age", "building_counts": {"farm": 11}}, 2),
        ({"wood": 900, "age": "Castle Age"}, 1),
    ],
)
def test_farms_in_a_row_while_wood_lies_unspent(change, farms):
    """Seven stood at 13:57 with 100 to 230 wood unspent for three minutes (23 December)."""
    from gameplay_agent.policy.candidates import farms_in_a_row

    dark = {"age": "Dark Age", "villagers": 26, "buildings_seen": frozenset({"mill"})}
    assert farms_in_a_row(_state(**{**dark, **change})) == farms


def test_each_farm_of_a_row_is_settled_by_its_own_wood(placing, monkeypatch):
    ex.observe_hud(24, 35, {"food": 300, "wood": 233, "gold": 0, "stone": 0}, villagers=24)
    monkeypatch.setattr(ex, "farms_in_a_row", lambda _state: 3)

    async def first(step):
        if step["type"] != "press":
            ex._note_pending_placement(ex._FARM_KEY, point=(900, 500))
        return ex.ActionResult(True, "ok")

    monkeypatch.setattr(ex, "execute_action", first)
    step = {**_STEP, "building_key": ex._FARM_KEY}
    assert _run(ex._place_farm_row(step, "farm")).success
    waiting = ex.current_ledger().pending_placements
    assert [p.building_class for p in waiting] == ["farm"] * 3
    assert len({(p.amount_before, p.noted_at_snapshot) for p in waiting}) == 1
    assert len(placing) == 2 and all(held for *_, held in placing)
    ledger = ex.current_ledger()
    ex._settle_pending_placements({"wood": 53}, 35, input_revision=ledger.input_revision)
    assert ledger.pending_placements == []
    assert [o.status for o in ledger.outcomes[-3:]] == ["purchased"] * 3
    assert len(ledger.foundations) == 3


def test_a_row_of_farms_outlives_the_settling_of_its_first(placing, monkeypatch):
    """The HUD settled the first farm while the second was placed (25 December)."""
    ex.observe_hud(24, 35, {"food": 300, "wood": 233, "gold": 0, "stone": 0}, villagers=24)
    monkeypatch.setattr(ex, "farms_in_a_row", lambda _state: 2)
    ledger = ex.current_ledger()

    async def first(step):
        if step["type"] != "press":
            ex._note_pending_placement(ex._FARM_KEY, point=(900, 500))
        elif step["key"] == ex._FARM_KEY:
            ledger.pending_placements.clear()
        return ex.ActionResult(True, "ok")

    monkeypatch.setattr(ex, "execute_action", first)
    assert _run(ex._place_farm_row({**_STEP, "building_key": ex._FARM_KEY}, "farm")).success
    assert [p.amount_before for p in ledger.pending_placements] == [173]


def test_the_builder_is_sent_on_to_unfinished_buildings_once(monkeypatch, fake_pyautogui):  # noqa: F811
    """In match QQ three houses and two camps stood as foundations at 35/35 people."""
    ledger = ex.current_ledger()
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(ex, "_resolve_target_class", lambda name: (960, 540))

    def site(building, offset, age):
        return ex._PendingPlacement(
            building, "wood", 25, 100, 1, noted_at=ex._now() - age, home_offset=offset
        )

    ledger.sites = [
        site("house", (-200, 100), 100), site("house", (100, 150), 1),
        site("mining_camp", (3000, 0), 100), site("lumber_camp", (-300, 0), 900),
    ]
    clicked = []

    async def click(x, y, button):
        clicked.append((x, y, button))

    monkeypatch.setattr(ex, "_mouse_click", click)
    _run(ex._back_to_sites())
    assert [c[2] for c in clicked] == ["right", "right"]
    assert clicked[0][:2] == (760, 640)
    # The new one is still being built; the other lies out of view.
    assert [s.building_class for s in ledger.sites] == ["house", "mining_camp"]
    _run(ex._back_to_sites())
    assert len(clicked) == 2


def _crew_setup(monkeypatch, *, food=900, wood=60):
    sent, boxed = [], []
    ex.observe_hud(40, 55, {"food": food, "wood": wood, "gold": 300, "stone": 0}, villagers=40)

    async def box(spots, kind, count=None, *, for_walls=True):
        assert not for_walls  # Group 4 stays the wall crew.
        boxed.append((spots, kind, count))
        return count

    async def click(x, y, button):
        sent.append((x, y, button))

    async def press(*_args, **_kwargs):
        return ex.ActionResult(True, "ok")

    seen = {"food": [(100 * n, 500) for n in range(12)], "wood": [(50, 50)] * 6}
    monkeypatch.setattr(ex, "_seen_working", lambda kind: seen[kind])
    monkeypatch.setattr(ex, "_box_builders", box)
    monkeypatch.setattr(ex, "_mouse_click", click)
    monkeypatch.setattr(ex, "_handle_press", press)
    monkeypatch.setattr(ex, "_check_controls", lambda: None)
    monkeypatch.setattr(ex, "_translate", lambda x, y: (x, y))
    return sent, boxed


def test_a_crew_goes_to_the_market_and_not_twice_in_a_row(monkeypatch):
    """Barracks and market were paid and stayed foundations: one builder each, called away."""
    sent, boxed = _crew_setup(monkeypatch)
    assert _run(ex._send_crew("market", (600, 500))) == ex._CREW
    assert sent == [(600, 500, "right")]
    spots, kind, count = boxed[0]
    assert kind == "food" and count == ex._CREW and (0, 500) not in spots
    assert _run(ex._send_crew("market", (600, 500))) == 0
    assert _run(ex._send_crew("barracks", (300, 500))) == ex._CREW


def test_no_crew_while_the_bell_rings(monkeypatch):
    sent, _ = _crew_setup(monkeypatch)
    ex.current_ledger().bell_rung_at = 1.0
    assert _run(ex._send_crew("market", (600, 500))) == 0
    assert sent == []


def test_a_house_never_built_sends_someone_at_work_for_the_next(clock):  # noqa: F811
    """Both builders were shut in behind the mill, and got five houses (24 December)."""
    ledger = ex.current_ledger()
    ledger.idle_present = True
    ledger.builders = {"6": 0.0, "5": 0.0}
    assert ex._select_villager_step("house")["type"] == "press"
    clock.advance(100.0)
    ledger.building_purchases["house"] = ex._PurchasedBuilding(
        1, frozenset(), purchased_at=ex._now() - 90.0
    )
    ex._expire_unfinished_purchases()
    assert not ledger.builders
    assert ex._select_villager_step("house")["type"] == "click"
    clock.advance(ex._SHUT_IN_SECONDS + 1)
    assert ex._select_villager_step("house")["type"] == "press"
