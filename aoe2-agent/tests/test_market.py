"""The market turns what piles up into what is lacking, down to a price and a reserve."""

from __future__ import annotations

from dataclasses import replace

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.policy import reading
from gameplay_agent.policy.candidates import feasible_candidates
from gameplay_agent.policy.market import (
    LEAST_RECEIVED,
    MOST_TRADES,
    TRADE,
    Trade,
    further_trades,
    trade_due,
    trade_wanted,
)
from gameplay_agent.policy.state import PolicyState

from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401

_TOWN = PolicyState(
    age="Castle Age", food=2500, wood=700, gold=50, stone=300, population=80, population_cap=100,
    villagers=60, buildings_seen=frozenset({"market", "castle"}),
)


def _trade(**change):
    return trade_wanted(replace(_TOWN, **change))


def test_piled_up_food_is_sold_for_the_gold_that_lacks():
    assert _trade() == Trade(selling=True, kind="food", lots=MOST_TRADES, gold=150)


def test_the_next_age_decides_how_much_is_lacking():
    ready = frozenset({"market", "castle", "siege_workshop", "monastery"})
    assert _trade(buildings_seen=ready).gold == 750  # Imperial Age costs 800 gold.
    assert _trade(buildings_seen=ready, food=1100) is None  # And 1,000 food.


@pytest.mark.parametrize(
    "change",
    [
        {"gold": 500},  # Nothing lacks.
        {"food": 700},  # Nothing to spare.
        {"buildings_seen": frozenset({"castle"})},
        {"reserved_resources": {"gold": 75}},  # The bank wouldn't show the trade alone.
        {"known_resources": frozenset({"food"})},
        {"suppressed_actions": frozenset({TRADE})},
    ],
)
def test_no_trade(change):
    assert _trade(**change) is None


def test_a_glut_is_sold_for_much_more_gold_and_under_attack_too():
    trade = _trade(wood=17000, gold=150, under_attack=True)
    assert (trade.kind, trade.lots, trade.gold, trade.least) == ("wood", 24, 1350, 18)
    more, _gold = further_trades(selling=True, first=70, lots=23, gold=1280, least=trade.least)
    assert more == 23
    assert reading.due_reading(replace(_TOWN, under_attack=True)).id == TRADE


def test_gold_buys_the_wood_that_lacks():
    assert _trade(wood=20, gold=1500) == Trade(selling=False, kind="wood", lots=2, gold=1100)


def test_stone_for_a_castle_is_kept_until_one_stands():
    rich = {"food": 300, "stone": 840, "gold": 0}
    assert _trade(**rich).kind == "stone"
    assert _trade(**rich, buildings_seen=frozenset({"market"})) is None


def test_wood_to_replant_the_farms_is_not_sold_or_built_with():
    farms = frozenset({"market", "castle", "farm"})
    assert _trade(food=300, wood=850).kind == "wood"
    assert _trade(food=300, wood=850, buildings_seen=farms) is None
    poor = replace(_TOWN, wood=200, idle_present=True, visible_classes=frozenset({"villager"}))
    assert "build_barracks" in {c.id for c in feasible_candidates(poor)}
    replanting = replace(poor, buildings_seen=farms)
    assert "build_barracks" not in {c.id for c in feasible_candidates(replanting)}


def test_each_sale_pays_less_until_the_need_is_covered():
    # 70, then 67.9, 65.8, 63.7: the third more covers what lacks.
    assert further_trades(selling=True, first=70, lots=9, gold=190) == (3, 197)


def test_selling_stops_at_the_worst_price():
    more, _gold = further_trades(selling=True, first=50, lots=11, gold=5000)
    assert more == 4 and 50 - 2.1 * more >= LEAST_RECEIVED > 50 - 2.1 * (more + 1)


def test_buying_stops_when_the_gold_is_spent():
    assert further_trades(selling=False, first=130, lots=5, gold=300) == (2, 272)
    assert further_trades(selling=False, first=199, lots=5, gold=3000) == (0, 0)


class _Market:
    """A market that follows the rule, or not."""

    def __init__(self, fake, monkeypatch, *, step=2.1, works=True):
        self.fake, self.step, self.works = fake, step, works
        for name in ("PANEL_SETTLE_DELAY", "_PANEL_SECOND_LOOK_SECONDS", "_TRADE_SETTLE_SECONDS"):
            monkeypatch.setattr(ex, name, 0.0)
        ex.set_rescan_fn(self.look)
        ex.set_selection_refresh_fn(self.look)
        self.read()

    def sold(self):
        return [args[0] for name, args, _ in self.fake.calls if name == "press"].count("d")

    def read(self):
        n = self.sold() if self.works else 0
        gold = 50 + sum(70 - self.step * k for k in range(n))
        ex.observe_hud(
            80, 100, {"food": 3000 - 100 * n, "wood": 700, "gold": round(gold), "stone": 300}
        )

    async def look(self):
        self.read()
        ledger = ex.current_ledger()
        ledger.selected_unit, ledger.selected_at_revision = "market", ledger.input_revision
        return True


def _sell(lots=6, gold=250):
    order = {"type": TRADE, "selling": True, "resource": "food", "lots": lots, "gold": gold,
             "least": 40}
    return _run(ex.execute_action(order))


def test_the_first_trade_gives_the_price_and_the_rest_go_at_once(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    market = _Market(fake_pyautogui, monkeypatch)
    result = _sell()
    assert result.success, result.detail
    assert market.sold() == 4  # 70 + 68 + 66 + 64 covers 250.
    assert 0 < ex.current_ledger().retry_after[TRADE] - ex._now() <= 20


def test_a_market_that_pays_otherwise_is_left_alone_for_longer(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    _Market(fake_pyautogui, monkeypatch, step=20)
    _sell()
    assert ex.current_ledger().retry_after[TRADE] - ex._now() > 100


def test_a_trade_that_moves_nothing_is_not_repeated(fake_pyautogui, monkeypatch):  # noqa: F811
    market = _Market(fake_pyautogui, monkeypatch, works=False)
    assert not _sell().success
    assert market.sold() == 1


def test_the_order_says_what_to_trade():
    order = trade_due(_TOWN)
    assert order.id == TRADE and order.render()[0]["resource"] == "food"


def test_idle_wood_is_traded_for_food_before_the_first_raid():
    """800 wood lay there for six minutes beside 100 food (23 December, 17:00 to 23:00)."""
    feudal = {"age": "Feudal Age", "age_known": True, "stone": 200, "buildings_seen": frozenset({"market"})}
    assert _trade(**feudal, food=100, wood=800, gold=40).kind == "wood"
    bought = _trade(**feudal, food=100, wood=300, gold=420)
    assert (bought.selling, bought.kind) == (False, "food")
    assert _trade(**feudal, food=100, wood=300, gold=40) is None


_WAITS = PolicyState(
    age="Feudal Age", food=941, wood=322, gold=190, stone=90, population=37, population_cap=50,
    villagers=32, buildings_seen=frozenset({"market", "blacksmith", "farm"}),
)


@pytest.mark.parametrize(
    ("change", "trade"),
    [
        # Ten gold short for a whole minute, until the raid came (match twelve).
        ({}, Trade(selling=True, kind="wood", lots=1, gold=10)),
        ({"gold": 120}, Trade(selling=True, kind="wood", lots=2, gold=80)),
        ({"wood": 60}, Trade(selling=True, kind="food", lots=1, gold=10)),
        ({"food": 720, "gold": 400}, Trade(selling=False, kind="food", lots=1, gold=200)),
        ({"food": 720}, None),  # Both lack.
        ({"gold": 200}, None),  # The age can be paid.
        ({"buildings_seen": frozenset({"market"})}, None),
        ({"pending_actions": frozenset({"advance_to_castle"})}, None),
    ],
)
def test_the_last_gold_for_the_next_age_comes_from_the_market(change, trade):
    assert trade_wanted(replace(_WAITS, **change)) == trade
