"""Deliberate work only for a requested handoff and bounded recovery.

An attack is not handed over: the actor defends at once and the economy goes on."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import structlog

from .. import game_clock, roster
from ..orders import OrderInbox, publish_status, start_server
from ..policy.request import state_for_frame
from ..providers.executor_provider import ToolExecutionGate
from ..scoreboard import describe
from ..strategist_brief import strategist_brief
from ..strategist_phase import StrategistView, maybe_launch_strategist
from ..turn_phases import (
    build_llm_context,
    known_buildings_line,
    record_llm_turn,
)
from ..turn_timing import DELIBERATE_LOOP

if TYPE_CHECKING:
    from http.server import ThreadingHTTPServer

    from ..memory import AgentMemory
    from ..providers.base import LLMResult
    from ..providers.executor_provider import ExecutorProvider
    from ..providers.strategist import StrategistProvider
    from .context import LoopContext
    from .snapshot import Perception

log = structlog.stdlib.get_logger()
Trigger = Literal["handoff", "recovery"]
_STOP_POLL = 0.5
_RECOVERY_COOLDOWN = 30.0
_MAX_RECOVERY_CYCLES = 3


@dataclass(slots=True)
class RecoveryBudget:
    """Stop retrying an essential failure when evidence never improves."""

    cycles: int = 0
    last_progress: tuple[float | None, float | None] | None = None

    def observe(self, food_at: float | None, tc_at: float | None) -> None:
        progress = (food_at, tc_at)
        if self.last_progress is not None and progress != self.last_progress:
            self.cycles = 0
        self.last_progress = progress

    def use_cycle(self) -> bool:
        if self.cycles >= _MAX_RECOVERY_CYCLES:
            return False
        self.cycles += 1
        return True


def _strategist_view(
    ctx: LoopContext, frame: Perception, inbox: OrderInbox | None = None
) -> StrategistView:
    recent_failures = tuple(ctx.ledger.recent_failures) if ctx.ledger is not None else ()
    countdown = ctx.ledger is not None and ctx.ledger.wonder_watch.news
    return StrategistView(
        alarm=frame.alarm,
        entity_summary=frame.entity_summary,
        hud_readings=frame.hud_readings,
        known_buildings=known_buildings_line(list(frame.entities)),
        brief=strategist_brief(state_for_frame(ctx, frame), recent_failures),
        orders=(inbox.prompt_section() if inbox is not None else "") + ctx.control.news,
        orders_new=bool(ctx.control.news) or countdown or (inbox is not None and inbox.due()),
    )


_STATUS_PERIOD = 1.0
# After three tries in vain to get the economy going the strategist is left alone so long.
_RECOVERY_REST_SECONDS = 90.0


def _attack_text(ctx: LoopContext) -> str:
    """What shows that the base is attacked, in a few words."""
    return ctx.ledger.base_watch.reason if ctx.ledger is not None else ""


def _countdown(ctx: LoopContext) -> dict[str, object] | None:
    """The victory that comes first unless it is stopped; `enemy` says against us."""
    now = time.monotonic()
    running = ctx.ledger.wonder_watch.standing(now) if ctx.ledger is not None else ()
    first = next((c for c in running if c.hostile), running[0] if running else None)
    if first is None:
        return None
    return {
        "color": first.color, "years": first.years, "enemy": first.hostile,
        "relics": first.relics,
        "seconds": round(first.seconds_left(now)),
    }


def _publish_status(ctx: LoopContext, frame: Perception, inbox: OrderInbox) -> None:
    """What the voice agent reads back to the player: resources, goals, orders."""
    who = roster.current()
    goals = sorted(ctx.goal_manager.active_goals, key=lambda g: g.priority, reverse=True)
    publish_status({
        "hud": dict(frame.hud_readings),
        "age": ctx.memory.game_state.current_age if ctx.memory.game_state.age_known else "",
        "clock_seconds": game_clock.last_seconds(),
        "players": describe(who) if who is not None else [],
        "scores": [
            {"name": p.name, "color": p.color, "score": p.score, "side": p.relationship,
             "civilization": p.civilization, "age": p.age}
            for p in (who.players if who is not None else ())
        ],
        "alarm": bool(frame.alarm),
        # The detector knows few soldiers: an attack other signs show counts as one.
        "threats": max(len(ctx.goal_manager.threats), int(bool(frame.alarm))),
        "attack": _attack_text(ctx) if frame.alarm else "",
        "countdown": _countdown(ctx),
        "match": (ctx.watch.reason or "stopped") if ctx.watch.held else "playing",
        "goals": [
            {"name": g.name, "metric": g.metric, "target": g.target, "priority": g.priority,
             "progress": round(g.progress, 2)}
            for g in goals
        ],
        "completed": [g.name for g in ctx.goal_manager.completed_goals[-5:]],
        "orders": [o.text for o in inbox.standing],
        # For the next run, if this one stops during the match.
        "bell_rung": ctx.ledger is not None and ctx.ledger.bell_rung_at is not None,
        "researched": sorted(ctx.ledger.research_purchases) if ctx.ledger is not None else [],
        "orders_waiting_for_strategist": inbox.pending,
        # When the goals above last took the player's orders into account.
        "orders_planned_at": inbox.planned_at,
        "recent_failures": list(ctx.ledger.recent_failures) if ctx.ledger is not None else [],
        # The planner's map, for the army window to draw.
        "map": ctx.ledger.keeper.compact() if ctx.ledger is not None else None,
    })


async def deliberate_loop(
    ctx: LoopContext,
    strategist: StrategistProvider,
    provider: ExecutorProvider,
    server: ThreadingHTTPServer | None = None,
) -> None:
    """Own the background strategist and any in-flight recovery on shutdown.

    `server` takes over the orders server when it was started before the clocks."""
    seen_version, tick = 0, 0
    strategist_task: asyncio.Task[bool] | None = None
    # Runs beside the loop: awaited in it, a 7-15 s call held up orders and planning.
    work: asyncio.Task[None] | None = None
    last_recovery = 0.0
    recovery_budget = RecoveryBudget()
    inbox = OrderInbox()
    server = server or start_server(control=ctx.control)
    last_status = 0.0
    try:
        while not ctx.stopping:
            try:
                frame = await asyncio.wait_for(
                    ctx.frames.after_version(seen_version), timeout=_STOP_POLL
                )
            except TimeoutError:
                continue
            seen_version = frame.publication_version
            tick += 1
            if ctx.ledger is not None:
                recovery_budget.observe(ctx.ledger.food_progress_at, ctx.ledger.tc_progress_at)
            inbox.poll()
            ctx.control.ordered = bool(inbox.standing or inbox.pending)
            previous_task = strategist_task
            # Nothing is done while the match stands still or the player plays, but an
            # order can be planned.
            if not ctx.hands_off or inbox.due():
                strategist_task = maybe_launch_strategist(
                    strategist,
                    tick,
                    _strategist_view(ctx, frame, inbox),
                    ctx.memory,
                    ctx.goal_manager,
                    ctx.goal_logger,
                    strategist_task,
                )
            if strategist_task is not previous_task and inbox.pending:
                inbox.launched(strategist_task)  # this launch carries the orders
            if strategist_task is not previous_task:
                ctx.control.news = ""  # and what the player did
                if ctx.ledger is not None:
                    ctx.ledger.wonder_watch.news = False
            inbox.settle()
            if time.monotonic() - last_status >= _STATUS_PERIOD:
                last_status = time.monotonic()
                _publish_status(ctx, frame, inbox)
            if work is not None and work.done():
                finished, work = work, None
                finished.result()  # a failure still ends the loop
            if work is not None and not ctx.control.ai_plays:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
                work = None
            busy = frame.hud_only or work is not None or ctx.hands_off
            trigger = None if busy else _trigger(ctx, frame, last_recovery)
            if trigger is not None:
                if trigger == "handoff":
                    ctx.tactical_requested.clear()
                if trigger == "recovery":
                    if not recovery_budget.use_cycle():
                        log.error(
                            "essential_progress_unverified",
                            recovery_cycles=recovery_budget.cycles,
                            recent_failures=ctx.ledger.recent_failures if ctx.ledger else [],
                        )
                        # Once this ended a match with 34 villagers sheltering from a raid.
                        # Now the strategist only rests, and the policy plays on.
                        recovery_budget.cycles = 0
                        last_recovery = time.monotonic() + _RECOVERY_REST_SECONDS
                        continue
                    last_recovery = time.monotonic()
                work = asyncio.create_task(
                    deliberate_once(ctx, provider, frame, tick, trigger),
                    name=f"deliberate_{trigger}_{tick}",
                )
    finally:
        if server is not None:
            server.shutdown()
        running = [task for task in (strategist_task, work) if task is not None]
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)


def _trigger(
    ctx: LoopContext,
    frame: Perception,
    last_recovery: float,
) -> Trigger | None:
    if ctx.tactical_requested.is_set():
        return "handoff"
    if time.monotonic() - last_recovery < _RECOVERY_COOLDOWN:
        return None
    failed = ctx.ledger is not None and ctx.ledger.failure_streak >= 3
    state = frame.world
    stalled = state is not None and (
        (state.tc_stalled and state.pending_villagers == 0)
        or (state.food_stalled and not state.assignment_pending)
    )
    if failed or stalled:
        log.warning(
            "recovery_triggered",
            failed_attempts=ctx.ledger.failure_streak if ctx.ledger else 0,
            tc_stalled=state.tc_stalled if state else False,
            food_stalled=state.food_stalled if state else False,
        )
        return "recovery"
    return None


async def deliberate_once(
    ctx: LoopContext,
    provider: ExecutorProvider,
    frame: Perception,
    tick: int,
    trigger: Trigger,
) -> None:
    """Let the model reason freely; each returned tool validates under input ownership."""
    with ctx.latency.tick(DELIBERATE_LOOP, tick) as timings:
        with timings.phase("context"):
            context = build_llm_context(
                ctx.memory,
                ctx.goal_manager,
                frame.entity_summary,
                list(frame.entities),
                observed_state=frame.world,
            )
            context = f"Trigger: {trigger}. Recent failures: {ctx.ledger.recent_failures if ctx.ledger else []}.\n{context}"
        with timings.phase("executor"):
            gate = ToolExecutionGate(
                input_lock=ctx.input_lock,
                current_revision=lambda: (
                    ctx.ledger.input_revision if ctx.ledger is not None else frame.input_revision
                ),
                source_revision=frame.input_revision,
            )
            if trigger == "recovery":
                response = await provider.act_recovery(
                    context, frame.width, frame.height, gate=gate
                )
            else:
                response = await provider.act(context, frame.width, frame.height, gate=gate)
            actions = record_llm_turn(response, ctx.memory, ctx.goal_manager, tick, ctx.goal_logger)
            await _execute_or_record(response, actions, ctx.memory, tick)
    # Text returned by a model is not screen evidence of victory or defeat.
    # A visual end-game reader must own that transition when qualified.


async def _execute_or_record(
    response: LLMResult,
    actions: list[dict[str, object]],
    memory: AgentMemory,
    tick: int,
) -> None:
    if response.get("actions_already_executed"):
        success = response.get("success_count", len(actions))
        memory.record_action_results(success, len(actions))
        log.info("actions_executed", iteration=tick, total=len(actions), successful=success)
        return
    # The deliberate provider may only act through guarded tools. A plain
    # returned action list is reasoning output, never an alternate input path.
    log.warning("unexecuted_deliberate_actions_rejected", iteration=tick, count=len(actions))


__all__ = ["deliberate_loop", "deliberate_once"]
