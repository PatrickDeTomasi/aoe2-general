"""Trading at the market: what piles up pays for what blocks the next step.

Earlier games ended with thousands of one resource unspent while an age-up waited for
another. The market trades 100 at a time for gold, and each trade makes the next one of
the same kind worse, so a visit stops at a price, at a reserve and at what is lacking.

What a trade pays is measured, not assumed: the first one of a visit shows it in the
bank, whatever the fee and whoever traded before. Only the step from one trade to the
next is a rule, and the bank is compared with it afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from .candidates import RESEED_WOOD, ActionCandidate
from .castle import HUNGRY
from .catalog import AGE_UPS, BY_ID

if TYPE_CHECKING:
    from .catalog import Resource
    from .state import PolicyState

TRADE = "trade_at_market"
Traded = Literal["food", "wood", "stone"]
LOT = 100
# How much one trade moves the price of the next, before the fee. From memory of the
# game, not found in a source: `market_trade` in the log shows whether it holds.
PRICE_STEP = 3
_FEE = 0.3
# The worst prices accepted, in gold for 100: at the start 70 are paid and 130 asked.
LEAST_RECEIVED = 40
MOST_PAID = 200
MOST_TRADES = 12
# A stock this far over what it keeps is useless as it is: 17,000 wood once lay unused for
# 40 minutes beside 40-250 gold. More of it is sold, for more gold, at worse prices.
_GLUT = 2000
_GLUT_RECEIVED = 18
_GLUT_TRADES = 24
_GLUT_GOLD = 1500
# What a stock should hold for the everyday orders, and what is never sold.
_WANTED: dict[Resource, int] = {"food": 200, "wood": 200, "gold": 200, "stone": 0}
_KEPT: dict[Resource, int] = {"food": 600, "wood": 600, "gold": 400, "stone": 200}
_CASTLE_STONE = 650
# In the Feudal Age everything costs less, and the first raid comes at 21:00: 800 wood lay
# unused for six minutes before it while no food was there for soldiers (23 December).
_KEPT_IN_FEUDAL: dict[Resource, int] = {"food": 300, "wood": 250, "gold": 150, "stone": 200}
# While the Castle Age is short of food, everything else buys it.
_KEPT_WHILE_HUNGRY: dict[Resource, int] = {"food": 600, "wood": 200, "gold": 100, "stone": 200}
_FOOD_AFTER_HUNGER = 400


def _hungry(state: PolicyState) -> bool:
    return state.age == "Castle Age" and state.food < HUNGRY


# Less is not worth the visit.
_LEAST_LACK = 100
_LEAST_SURPLUS = 200


@dataclass(frozen=True, slots=True)
class Trade:
    """One visit: `lots` hundreds of `kind` at most, to gain or spend `gold`."""

    selling: bool
    kind: Traded
    lots: int
    gold: int
    least: int = LEAST_RECEIVED  # The worst price a sale takes.


def wanted_stock(state: PolicyState) -> dict[Resource, int]:
    """What each stock should hold now: the next age's price once its buildings stand."""
    wanted = dict(_WANTED)
    if _hungry(state):
        wanted["food"] = _FOOD_AFTER_HUNGER
        return wanted
    age_up = AGE_UPS.get(state.age)
    if (
        state.age_known
        and age_up is not None
        and len(state.buildings_seen & age_up.buildings) >= age_up.buildings_needed
        and age_up.action_id not in state.pending_actions
    ):
        for kind, price in state.civilization.cost_of(BY_ID[age_up.action_id]):
            wanted[kind] = max(wanted[kind], price)
    return wanted


def kept_stock(state: PolicyState) -> dict[Resource, int]:
    """What each stock keeps when it is sold from, or spent from for gold's trades."""
    if _hungry(state):
        return dict(_KEPT_WHILE_HUNGRY)
    least = _KEPT_IN_FEUDAL if state.age == "Feudal Age" else _KEPT
    kept = {kind: max(least[kind], amount) for kind, amount in wanted_stock(state).items()}
    if state.age == "Feudal Age" and "advance_to_castle" not in state.pending_actions:
        # What the Castle Age costs is not for sale while its buildings are still missing.
        for kind, price in state.civilization.cost_of(BY_ID["advance_to_castle"]):
            kept[kind] = max(kept[kind], price)
    if "castle" not in state.buildings_seen:
        kept["stone"] = max(kept["stone"], _CASTLE_STONE)
    if "farm" in state.buildings_seen:
        kept["wood"] += RESEED_WOOD
    return kept


# What a hundred surely brings, and costs, for the last bit of an age's price.
_SURELY_RECEIVED = 55
_SURELY_ASKED = 160


def _last_of_the_age(state: PolicyState) -> Trade | None:
    """The trade that pays the next age now, when food or gold is all but there.

    With both buildings standing 941 food and 190 gold waited beside 322 wood from 20:20,
    ten gold short, until the raid of 21:20 took the food for soldiers (match twelve).
    """
    age_up = AGE_UPS.get(state.age)
    if (
        not state.age_known
        or age_up is None
        or len(state.buildings_seen & age_up.buildings) < age_up.buildings_needed
        or age_up.action_id in state.pending_actions | state.age_up_paid
    ):
        return None
    price = dict(state.civilization.cost_of(BY_ID[age_up.action_id]))
    food = state.banked("food") - price.get("food", 0)
    gold = state.banked("gold") - price.get("gold", 0)
    if food >= 0 > gold:
        lots = -(gold // _SURELY_RECEIVED)
        spare: dict[Traded, int] = {"wood": state.banked("wood"), "stone": state.banked("stone"), "food": food}
        for kind, amount in spare.items():
            if amount >= lots * LOT:
                return Trade(selling=True, kind=kind, lots=lots, gold=-gold)
    if gold >= 0 > food:
        lots = -(food // LOT)
        if gold >= lots * _SURELY_ASKED:
            return Trade(selling=False, kind="food", lots=lots, gold=gold)
    return None


def trade_wanted(state: PolicyState) -> Trade | None:
    """The trade that helps now, or None."""
    if (
        "market" not in state.buildings_seen
        or any(state.reserved_resources.values())  # The bank must show the trade alone.
        or not {"food", "wood", "gold", "stone"} <= state.known_resources
        or TRADE in state.suppressed_actions
    ):
        return None
    if last := _last_of_the_age(state):
        return last
    wanted, kept = wanted_stock(state), kept_stock(state)
    lacks = {kind: wanted[kind] - state.banked(kind) for kind in wanted}
    over = {kind: state.banked(kind) - kept[kind] for kind in kept}
    traded: tuple[Traded, ...] = ("food", "wood", "stone")
    short = max((kind for kind in ("food", "wood")), key=lambda kind: lacks[kind])
    gold_needed = lacks["gold"]
    if lacks[short] >= _LEAST_LACK:
        lots = min(-(-lacks[short] // LOT), MOST_TRADES)
        if over["gold"] >= _LEAST_SURPLUS:
            return Trade(selling=False, kind=short, lots=lots, gold=over["gold"])
        # Gold for that trade must come from a third stock first.
        gold_needed = max(gold_needed, kept["gold"] + _LEAST_SURPLUS - state.gold)
    richest = max(traded, key=lambda kind: over[kind])
    if over[richest] >= _GLUT and lacks["gold"] > -_WANTED["gold"]:
        gold = _GLUT_GOLD - state.gold
        return Trade(
            selling=True, kind=richest, lots=_GLUT_TRADES, gold=gold, least=_GLUT_RECEIVED
        )
    if gold_needed < _LEAST_LACK:
        return None
    if over[richest] < _LEAST_SURPLUS:
        return None
    lots = min(over[richest] // LOT, MOST_TRADES)
    return Trade(selling=True, kind=richest, lots=lots, gold=gold_needed)


def further_trades(
    *, selling: bool, first: int, lots: int, gold: int, least: int = LEAST_RECEIVED
) -> tuple[int, int]:
    """After a first trade that moved `first` gold: how many more to make of at most
    `lots`, and the gold they should move together.

    Selling ends once `gold` more is covered, buying when `gold` is spent.
    """
    step = round(PRICE_STEP * (1 - _FEE if selling else 1 + _FEE), 2)
    total, made = 0.0, 0
    while made < lots:
        price = first - step * (made + 1) if selling else first + step * (made + 1)
        if selling and (price < least or total >= gold):
            break
        if not selling and (price > MOST_PAID or total + price > gold):
            break
        total += price
        made += 1
    return made, round(total)


def trade_due(state: PolicyState) -> ActionCandidate | None:
    """The visit to the market that is due, if any."""
    trade = trade_wanted(state)
    if trade is None:
        return None
    verb = "Sell" if trade.selling else "Buy"
    return ActionCandidate(
        id=TRADE,
        description=f"{verb} up to {trade.lots * LOT} {trade.kind} at the market.",
        cost=MappingProxyType({}),
        actions=(
            MappingProxyType(
                {
                    "type": TRADE, "selling": trade.selling, "resource": trade.kind,
                    "lots": trade.lots, "gold": trade.gold, "least": trade.least,
                    "intent": TRADE,
                }
            ),
        ),
    )


__all__ = [
    "LEAST_RECEIVED",
    "LOT",
    "MOST_PAID",
    "TRADE",
    "Trade",
    "further_trades",
    "kept_stock",
    "trade_due",
    "trade_wanted",
    "wanted_stock",
]
