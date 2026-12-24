"""Join a match that is already under way: after a crash, a restart or a late start.

Kept from the earlier run are the player's orders and the research it paid for, which
the screen doesn't show. What stands is looked up in the game, as after the player played.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING, Any

import structlog

from . import game_clock
from .orders import STATUS_PATH, submit
from .policy.catalog import RESEARCH
from .take_stock import find_buildings, reset_view

if TYPE_CHECKING:
    from pathlib import Path

    from .loops.context import LoopContext

log = structlog.stdlib.get_logger()

_UNDER_WAY_SECONDS = 120  # on the game clock
_ORDERS_KEEP_SECONDS = 30 * 60
# A restored game goes back to its last save.
_RESTORE_SECONDS = 10 * 60
_FIRST_READING_SECONDS = 20.0
_LONGEST_RESEARCH_SECONDS = 300.0


def last_status(path: Path = STATUS_PATH) -> dict[str, Any]:
    """What the previous run last reported. Read it before this run writes its own."""
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def orders_to_keep(status: dict[str, Any], clock: int, now: float | None = None) -> list[str]:
    """The previous run's standing orders, if it played this same match."""
    same = _same_match(status, clock + _RESTORE_SECONDS, now)
    return [str(o) for o in status.get("orders") or []] if same else []


def research_to_keep(status: dict[str, Any], clock: int, now: float | None = None) -> list[str]:
    """What the previous run paid for in this match. Without it, loom and others were
    pressed again after every restart. A game restored to an earlier save lost some."""
    same = _same_match(status, clock, now)
    return [name for name in status.get("researched") or [] if name in RESEARCH] if same else []


def _same_match(status: dict[str, Any], clock: int, now: float | None) -> bool:
    """Whether the status is lately from a match still going on, not later than `clock`."""
    now = time.time() if now is None else now
    then = status.get("clock_seconds")
    return (
        status.get("stopped") not in ("victory", "defeat")
        and isinstance(then, int | float)
        and now - float(status.get("updated") or 0) <= _ORDERS_KEEP_SECONDS
        and clock >= then
    )


async def join_match(ctx: LoopContext, before: dict[str, Any]) -> None:
    """Take stock when the match is under way. Holds up play meanwhile, a few seconds."""
    clock = game_clock.last_seconds()
    if clock is None or clock < _UNDER_WAY_SECONDS or ctx.control.who != "ai":
        return
    ctx.control.who = "taking_back"
    try:
        # The resource bar gives the age, and with it which buildings can stand.
        until = time.monotonic() + _FIRST_READING_SECONDS
        while ctx.frames.latest() is None and time.monotonic() < until and not ctx.stopping:
            await asyncio.sleep(0.1)
        await reset_view(ctx)
        found = await find_buildings(ctx)
        orders = orders_to_keep(before, clock)
        research = research_to_keep(before, clock)
        if ctx.ledger is not None:
            # Long done, so that the next of each line is offered.
            done = time.monotonic() - _LONGEST_RESEARCH_SECONDS
            ctx.ledger.research_purchases.update(dict.fromkeys(research, done))
            if before.get("bell_rung") and _same_match(before, clock, None):
                ctx.ledger.bell_rung_at = done  # Nobody else would end the shelter.
        for order in orders:
            submit(order)
        ctx.control.news = (
            f"\n## You joined this match {clock // 60} minutes in\n"
            "Buildings, units and research from before are there. Plan from the state as it is now.\n"
        )
        log.info("match_joined", clock=clock, buildings=found, orders=orders, researched=research)
    finally:
        ctx.control.who = "ai"


__all__ = ["join_match", "last_status", "orders_to_keep", "research_to_keep"]
