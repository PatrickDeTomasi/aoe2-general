"""Who has the mouse and keyboard: the agent, or the player who wants to play a while.

The player asks for the controls by voice (`POST /control`). The agent finishes the
action under way, then sends no input at all, but goes on reading the game. Asked to
take over again, it assumes nothing about what the player left behind: it puts the view
back, looks at which buildings stand, drops its old waits and has the plan made anew.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import structlog

from .match_watch import forget_unsettled, move_times

if TYPE_CHECKING:
    from .executor import ActionLedger
    from .loops.context import LoopContext

log = structlog.stdlib.get_logger()

Who = Literal["ai", "handing_over", "player", "taking_back"]
Wanted = Literal["ai", "player"]
# Puts the view back and looks at what stands. Returns why it could not, or None.
Return = Callable[[], Awaitable[str | None]]

_POLL_SECONDS = 0.1
# Hands count as still this long after the last touch, and the agent acts again.
_STILL_SECONDS = 1.5
# The game is brought to the front only once the player let go for this long. He may be
# busy in another window, and the game was pulled over it under his hand (22 December).
_LET_GO_SECONDS = 4.0
# How long the action under way may take to finish before input is cut off anyway.
_FINISH_SECONDS = 5.0


@dataclass(slots=True)
class Control:
    """Written by the HTTP thread (`wanted`) and by `follow_control` (the rest)."""

    who: Who = "ai"
    wanted: Wanted = "ai"
    problem: str | None = None  # why the last take-over did not work
    # For the next plan: what happened while the player played.
    news: str = ""
    # Whether orders the player gave still stand: they go before the fixed opening.
    ordered: bool = False
    # When the player last touched his mouse or keyboard while the agent played.
    touched_at: float = -1e9

    @property
    def ai_plays(self) -> bool:
        return self.who == "ai"

    @property
    def touching(self) -> bool:
        """Whether the player's own hand is on the controls right now: don't fight him."""
        return time.monotonic() - self.touched_at < _STILL_SECONDS

    @property
    def may_take_front(self) -> bool:
        """Whether the agent may pull the game over whatever window is in front."""
        return self.ai_plays and time.monotonic() - self.touched_at >= _LET_GO_SECONDS

    def touch(self) -> None:
        if not self.touching:
            log.info("player_touched")
        self.touched_at = time.monotonic()

    def ask(self, wanted: Wanted) -> None:
        self.problem = None
        self.wanted = wanted

    def settle(self, seconds: float) -> bool:
        """Wait, in the HTTP thread, until the one asked for has the controls."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if self.who == self.wanted:
                return True
            time.sleep(0.05)
        return False


def _facts(ctx: LoopContext) -> str:
    state = ctx.memory.game_state
    villagers = ctx.ledger.last_known_villagers if ctx.ledger is not None else None
    parts = [f"{kind} {amount}" for kind, amount in state.resources.items()]
    parts.append(f"population {state.population}/{state.population_cap}")
    if state.age_known:
        parts.append(state.current_age)
    if villagers is not None:
        parts.append(f"{villagers} villagers")
    return ", ".join(parts)


def _forget_orders(ledger: ActionLedger) -> None:
    """Drop orders still waiting for proof, but not the research paid for: the game goes
    on, unlike after a restore. Once three technologies were bought again after the player
    had played, which paid for the next ones of their lines without knowing it.
    """
    paid = dict(ledger.research_purchases)
    forget_unsettled(ledger)
    ledger.research_purchases.update(paid)
    ledger.kept_panel = None  # The player selects other things.


def start_afresh(ledger: ActionLedger) -> None:
    """Drop waits, blocks and failures that belong to the game before the player played."""
    _forget_orders(ledger)
    for name in (
        "retry_after", "failures_in_a_row", "suppressed_until", "missing_streaks",
        "research_blocked_until", "research_misses", "recent_failures",
    ):
        getattr(ledger, name).clear()
    ledger.failure_streak = 0
    ledger.last_attack = None


async def _hand_over(ctx: LoopContext) -> None:
    """Let the action under way finish, so no building hangs on the player's cursor."""
    finished = True
    try:
        async with asyncio.timeout(_FINISH_SECONDS):
            await ctx.input_lock.acquire()
        ctx.input_lock.release()
    except TimeoutError:
        finished = False
    if ctx.ledger is not None:
        ctx.ledger.player_plays = True
        _forget_orders(ctx.ledger)  # Nobody can tell now whose purchase a change was.
    log.info("player_plays", action_finished=finished)


async def follow_control(ctx: LoopContext, come_back: Return) -> None:
    """Pass the controls to the player and back, as asked."""
    control = ctx.control
    since = paused = 0.0
    before = ""
    while not ctx.stopping:
        await asyncio.sleep(_POLL_SECONDS)
        if control.wanted == control.who:
            continue
        if control.wanted == "player":
            control.who = "handing_over"
            before = _facts(ctx)
            await _hand_over(ctx)
            since, paused = time.monotonic(), ctx.watch.seconds_stopped
            control.who = "player"
            continue
        control.who = "taking_back"
        if ctx.ledger is not None:
            ctx.ledger.player_plays = False
        try:
            problem = await come_back()
        except Exception as error:
            log.warning("take_back_failed", error=repr(error))
            problem = "something went wrong while taking over"
        if problem is not None:
            log.warning("take_back_refused", problem=problem)
            if ctx.ledger is not None:
                ctx.ledger.player_plays = True
            control.problem, control.wanted, control.who = problem, "player", "player"
            continue
        played = time.monotonic() - since
        if ctx.ledger is not None:
            # A pause within that time was already left out.
            move_times(ctx.ledger, max(played - (ctx.watch.seconds_stopped - paused), 0.0))
            start_afresh(ctx.ledger)
        control.news = (
            f"\n## The commander played himself for {round(played)} s and gave the controls back\n"
            f"Before: {before}\nNow: {_facts(ctx)}\n"
            "He may have moved units, built, trained or attacked. Plan from the state as it is "
            "now, keep what he started, and drop goals that no longer fit.\n"
        )
        control.who = "ai"
        log.info("ai_plays_again", player_seconds=round(played, 1))


__all__ = ["Control", "Return", "follow_control", "start_afresh"]
