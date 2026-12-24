"""The actor: ask once, revalidate against current facts, execute one named action."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING

import structlog

from .. import action_clock, game_clock
from ..config import config
from ..executor import ActionOutcome
from ..models import validate_actions
from ..policy.allocation import focused
from ..policy.candidates import feasible_candidates, find_candidate
from ..policy.castle import castle_order
from ..policy.catalog import DEFEND_BASE
from ..policy.crowd import crowd_order, farms_order, walls_order
from ..policy.fallback import ordered_by_player, select_fallback, soldiers_first, stop_countdown
from ..policy.market import trade_due
from ..policy.opening import first_house, opening_errand, opening_order
from ..policy.reading import (
    ALL_BACK_TO_WORK,
    ALL_BACK_TO_WORK_CANDIDATE,
    building_check_due,
    due_reading,
    room_first,
)
from ..policy.rebuild import against_countdown, rebuild_order
from ..policy.request import opening_decides, policy_request, state_for_frame
from ..policy.strike import strike_due
from ..providers.policy import PolicyAdvisorError
from ..turn_timing import ACT_LOOP
from ..window import game_in_front
from .perceive import save_action_evidence

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..executor import ActionLedger, ActionResult
    from ..policy.advice import PolicyAdvice, PolicyRequest
    from ..policy.candidates import ActionCandidate
    from ..policy.state import PolicyState
    from ..providers.policy import PolicyAdvisor
    from .context import LoopContext
    from .snapshot import Perception

log = structlog.stdlib.get_logger()
_STOP_POLL = 0.5
# Judging takes about 15 ms: this only keeps an idle agent from spinning.
_POLICY_START_INTERVAL = 0.2
_POLICY_PREEMPT_POLL = 0.1


async def act_loop(ctx: LoopContext, advisor: PolicyAdvisor) -> None:
    """Consume the execution frame, not merely the frame that started the ask."""
    consumed_version = 0
    last_started_at = -_POLICY_START_INTERVAL
    tick = 0
    try:
        while not ctx.stopping:
            try:
                frame = await asyncio.wait_for(
                    ctx.frames.after_version(consumed_version), timeout=_STOP_POLL
                )
            except TimeoutError:
                continue
            remaining = last_started_at + _POLICY_START_INTERVAL - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(remaining)
                frame = ctx.frames.latest() or frame
            if ctx.stopping:
                return
            last_started_at = time.monotonic()
            tick += 1
            consumed_version = max(consumed_version, await act_once(ctx, advisor, frame, tick))
    finally:
        await advisor.aclose()


def _hands_off_reason(ctx: LoopContext) -> str | None:
    if ctx.watch.held:
        return "match_stopped"
    if not ctx.control.ai_plays:
        return "player_plays"
    if ctx.control.touching:
        return "player_touches"
    # He let go a moment ago, in another window: acting would pull the game over it.
    waits = not ctx.control.may_take_front and not game_in_front()
    return "player_elsewhere" if waits else None


async def act_once(
    ctx: LoopContext,
    advisor: PolicyAdvisor,
    frame: Perception,
    tick: int,
) -> int:
    """One bounded judgment, with the latest observation checked under input ownership."""
    if ctx.stopping:
        return frame.publication_version
    if ctx.hands_off or ctx.input_lock.locked():
        reason = _hands_off_reason(ctx) or "input_locked"
        log.debug("act_skipped", reason=reason, frame_tick=frame.tick)
        return frame.publication_version

    request = policy_request(ctx, frame)
    started_at = time.monotonic()
    advice: PolicyAdvice | None = None
    failure: str | None = None
    if frame.alarm:
        failure = "alarm"  # Under attack there is no time to ask.
    elif opening_decides(ctx, request.state) or (
        ctx.fixed_opening and first_house(request.state, request.candidates)
    ):
        failure = "opening"  # The order is fixed: nothing to ask.
    elif ctx.controller.overdue(request.state, request.candidates, ctx.goal_manager.allocation):
        failure = "obligation_overdue"
    elif due_reading(request.state) is not None:
        failure = "reading_due"
    elif (
        farms_order(request.state) or crowd_order(request.state, request.candidates)
    ) is not None:
        failure = "idle_crowd"
    with ctx.latency.tick(ACT_LOOP, tick) as timings:
        with timings.phase("policy"):
            if failure is None:
                advice, failure = await _await_advice(ctx, advisor, request, frame)

        if failure == "shutdown":
            latest = ctx.frames.latest() or frame
            _log_outcome(frame, latest, started_at, "superseded", "shutdown")
            return latest.publication_version

        if ctx.input_lock.locked():
            latest = ctx.frames.latest() or frame
            _log_outcome(frame, latest, started_at, "superseded", "input_locked")
            return latest.publication_version

        with timings.phase("execute"):
            async with ctx.input_lock:
                latest = ctx.frames.latest() or frame
                if (reason := _hands_off_reason(ctx)) is not None:
                    _log_outcome(frame, latest, started_at, "superseded", reason)
                    return latest.publication_version
                if (not latest.spatial_valid and not latest.hud_only) or (
                    ctx.ledger is not None and latest.input_revision != ctx.ledger.input_revision
                ):
                    _log_outcome(
                        frame, latest, started_at, "superseded", "observation_crossed_input"
                    )
                    return latest.publication_version

                current_state = state_for_frame(ctx, latest)
                candidates = feasible_candidates(current_state)
                selected, status, reason = _choose_action(
                    ctx, request, advice, failure, latest, candidates
                )
                _log_outcome(
                    frame,
                    latest,
                    started_at,
                    status,
                    reason,
                    action=selected.id,
                    model=advice.model if advice is not None else None,
                    **_advice_details(advice),
                )
                if selected.id == "tactical_handoff":
                    ctx.tactical_requested.set()
                    return latest.publication_version
                commands = selected.render()
                if not commands:
                    return latest.publication_version
                actions = validate_actions(commands)
                if len(actions) != len(commands):
                    log.error("catalog_render_invalid", action=selected.id)
                    if ctx.ledger is not None:
                        ctx.ledger.record_outcome(
                            ActionOutcome(
                                ctx.ledger.new_operation_id(),
                                selected.id,
                                "failed",
                                "invalid catalog render",
                            )
                        )
                        ctx.ledger.hold_after_failure(selected.id)
                        save_action_evidence(ctx, ctx.frames.evidence_screenshot())
                    return latest.publication_version

                log.info(
                    "act_decided",
                    action=selected.id,
                    source_tick=frame.tick,
                    execution_tick=latest.tick,
                    source_input_revision=request.source_input_revision,
                    state_age_ms=round(latest.age_ms),
                    reservations=ctx.ledger.reservations() if ctx.ledger is not None else {},
                )
                operation_before = ctx.ledger.next_operation_id if ctx.ledger is not None else 0
                action_clock.start()
                for side in _side_orders(ctx, current_state, candidates, selected):
                    if not (order := validate_actions(side.render())):
                        continue
                    done = await ctx.actuator.execute(order)
                    log.info(
                        "side_order", action=side.id, before=selected.id,
                        success=all(result.success for result in done),
                        took_ms=action_clock.total_ms(),
                    )
                action_clock.start()
                results = await ctx.actuator.execute(actions)
                took_ms, spent_ms = action_clock.total_ms(), action_clock.breakdown()
                ctx.controller.record_attempt(selected.id)
                ctx.memory.record_action_results(
                    sum(result.success for result in results), len(results)
                )
                succeeded = bool(results) and all(result.success for result in results)
                if ctx.ledger is not None:
                    _settle_attempt(ctx.ledger, selected.id, results, operation_before)
                    save_action_evidence(ctx, ctx.frames.evidence_screenshot())
                log.info(
                    "act_execution_outcome",
                    action=selected.id,
                    source_tick=frame.tick,
                    execution_tick=latest.tick,
                    success=succeeded,
                    outcome_pending=(
                        ctx.ledger is not None and ctx.ledger.has_pending_since(operation_before)
                    ),
                    details=[result.detail for result in results],
                    took_ms=took_ms,
                    spent_ms=spent_ms,
                )
                return latest.publication_version


# What is ordered by keys at its building, without a look at the map.
_BY_KEYS = ("queue_villager", "train_", "research_", "advance_to_", "wait", DEFEND_BASE)
_MOST_SIDE_ORDERS = 2


def _side_orders(
    ctx: LoopContext,
    state: PolicyState,
    candidates: tuple[ActionCandidate, ...],
    selected: ActionCandidate,
) -> tuple[ActionCandidate, ...]:
    """Villagers and soldiers to queue by a few keys before an order that takes seconds.

    One order at a time, the Town Center and the barracks stood still while a farm was
    placed for ten seconds. Only what the build order wants as well, and what the bank pays
    beside the order itself.
    """
    if not ctx.fixed_opening or ctx.ledger is None or selected.id.startswith(_BY_KEYS):
        return ()
    bank = {kind: state.uncommitted(kind) - price for kind, price in selected.cost.items()}
    found: list[ActionCandidate] = []
    for start in ("queue_villager", "train_"):
        possible = tuple(
            c for c in candidates
            if c.id.startswith(start)
            and all(bank.get(k, state.uncommitted(k)) >= price for k, price in c.cost.items())
        )
        if opening_decides(ctx, state):
            order = opening_order(state, possible, game_clock.last_seconds())
        else:
            order = castle_order(state, possible)
        if order is not None and order.id.startswith(start):
            found.append(order)
            for kind, price in order.cost.items():
                bank[kind] = bank.get(kind, state.uncommitted(kind)) - price
    return tuple(found[:_MOST_SIDE_ORDERS])


def _settle_attempt(
    ledger: ActionLedger, action: str, results: Sequence[ActionResult], operation_before: int
) -> None:
    """Hold a failed attempt's action back, recording the failure if its handler didn't."""
    if results and all(result.success for result in results):
        ledger.forget_failures(action)
        return
    if not any(outcome.operation_id >= operation_before for outcome in ledger.outcomes):
        detail = next((result.detail for result in results if not result.success), "no result")
        ledger.record_outcome(ActionOutcome(ledger.new_operation_id(), action, "failed", detail))
    ledger.hold_after_failure(action)


async def _await_advice(
    ctx: LoopContext,
    advisor: PolicyAdvisor,
    request: PolicyRequest,
    source: Perception,
) -> tuple[PolicyAdvice | None, str | None]:
    """Await one model call while observations may make it unsafe or overdue."""
    advice_task = asyncio.create_task(advisor.advise(request))
    stop_task = asyncio.create_task(ctx.stop.wait())
    seen_version = source.publication_version
    deadline = time.monotonic() + config.policy_timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, "provider_timeout"
            frame_task = asyncio.create_task(ctx.frames.after_version(seen_version))
            try:
                done, _ = await asyncio.wait(
                    {advice_task, stop_task, frame_task},
                    timeout=min(remaining, _POLICY_PREEMPT_POLL),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_task in done:
                    return None, "shutdown"
                latest = ctx.frames.latest() or source
                if latest.alarm:
                    return None, "alarm"
                if ctx.ledger is not None and latest.input_revision != ctx.ledger.input_revision:
                    return None, "intervening_execution"
                if latest.input_revision != request.source_input_revision:
                    return None, "intervening_execution"
                state = state_for_frame(ctx, latest)
                candidates = feasible_candidates(state)
                if ctx.controller.overdue(state, candidates, ctx.goal_manager.allocation):
                    return None, "obligation_overdue"
                if advice_task in done:
                    try:
                        return advice_task.result(), None
                    except PolicyAdvisorError as exc:
                        return None, f"provider_error:{type(exc).__name__}"
                    except Exception as exc:
                        log.warning("policy_provider_failed", error=repr(exc))
                        return None, f"provider_error:{type(exc).__name__}"
                if frame_task in done:
                    seen_version = frame_task.result().publication_version
            finally:
                frame_task.cancel()
                await asyncio.gather(frame_task, return_exceptions=True)
    finally:
        advice_task.cancel()
        stop_task.cancel()
        await asyncio.gather(advice_task, stop_task, return_exceptions=True)


@dataclass(frozen=True, slots=True)
class _Judgment:
    """Jev's answer, checked against the latest frame."""

    reason: str
    choice: ActionCandidate | None = None
    confident: bool = False

    @property
    def confident_choice(self) -> ActionCandidate | None:
        return self.choice if self.confident else None


def _choose_action(
    ctx: LoopContext,
    request: PolicyRequest,
    advice: PolicyAdvice | None,
    failure: str | None,
    latest: Perception,
    candidates: tuple[ActionCandidate, ...],
) -> tuple[ActionCandidate, str, str]:
    """The attack on an enemy whose victory counts down runs first; then the defence of
    an attacked base, with its soldiers; then an overdue obligation; then a due reading
    (the castle's unique unit, or whether soldiers are idle); then Jev's confident pick;
    then the fallback list.

    The defence once came first: it called the army home 3 s after it had left to stop
    a countdown, and again every 10 s until the game was lost.

    The obligations are not Jev's to decline. For one game Jev could skip an
    overdue villager, and it did so for 18 s at 74-84 food with 12 villagers,
    against the strategist's own goal to keep the Town Center producing.
    """
    state = state_for_frame(ctx, latest)
    if state.bell_done and ALL_BACK_TO_WORK not in state.suppressed_actions:
        # Before all else: while the attack went on, other orders kept coming first and
        # nobody would have worked again.
        return ALL_BACK_TO_WORK_CANDIDATE, "reading", "bell_over"
    if attack := stop_countdown(candidates, state):
        return attack, "fallback", "enemy_countdown"
    if strike := strike_due(state):
        return strike, "fallback", "enemy_countdown"
    if breakers := against_countdown(candidates, state):
        return breakers, "fallback", "enemy_countdown"
    if defence := find_candidate(candidates, DEFEND_BASE):
        return defence, "fallback", "under_attack"
    if room := room_first(state, candidates):
        return room, "fallback", "town_full"
    # An attack is no reason to stand idle: the last one lasted most of the game.
    if crowd := farms_order(state) or crowd_order(state, candidates):
        return crowd, "fallback", "idle_crowd"
    if state.under_attack and (army := rebuild_order(state)):
        return army, "fallback", "under_attack"
    if soldiers := soldiers_first(candidates, state):
        return soldiers, "fallback", "under_attack"
    if ctx.fixed_opening and (house := first_house(state, candidates)):
        return house, "fallback", "first_house"
    if ctx.fixed_opening and (ring := walls_order(state)):
        return ring, "fallback", "walls"
    if opening_decides(ctx, state):
        return _open_the_game(ctx, request, state, candidates)
    if overdue := ctx.controller.overdue(state, candidates, ctx.goal_manager.allocation):
        return overdue, "fallback", "obligation_overdue"
    if army := rebuild_order(state):
        return army, "fallback", "rebuild_army"
    if reading := due_reading(state):
        return reading, "reading", "reading_due"
    # The player's orders arrive as goals and are served first, by the rules below.
    if ctx.fixed_opening and not ctx.control.ordered and (order := castle_order(state, candidates)):
        return order, "fallback", "castle_order"
    stale = _stale_reason(request, advice, latest, state, ctx.goal_manager.revision)
    usable_advice = advice if failure is None and stale is None else None
    if (
        usable_advice is not None
        and usable_advice.allocation_confidence >= config.policy_min_confidence
    ):
        ctx.goal_manager.set_allocation(focused(state.age, usable_advice.allocation_focus))
    judgment = _judge(advice, failure or stale, candidates)
    if judgment.confident_choice is not None:
        return judgment.confident_choice, "applied", judgment.reason
    fallback = select_fallback(candidates, state, ctx.goal_manager.allocation, request.goals)
    if fallback.id == "wait" and judgment.choice is not None and judgment.choice.id != "wait":
        # The list had nothing to do; Jev's best guess beats doing nothing.
        return judgment.choice, "applied", "fallback_had_nothing"
    return fallback, _fallback_status(failure, advice), judgment.reason


def _open_the_game(
    ctx: LoopContext,
    request: PolicyRequest,
    state: PolicyState,
    candidates: tuple[ActionCandidate, ...],
) -> tuple[ActionCandidate, str, str]:
    """The fixed build order of the first two ages, after the player's orders. When it has to
    save for its next step nothing else is bought, but what is due is read."""
    if ctx.control.ordered and (
        ordered := ordered_by_player(request.goals, candidates, state)
    ):
        return ordered, "fallback", "player_order"
    if check := building_check_due(state):
        return check, "reading", "reading_due"
    if errand := opening_errand(state):
        return errand, "reading", "opening_errand"
    if trade := trade_due(state):
        return trade, "reading", "market"
    if order := opening_order(state, candidates, game_clock.last_seconds()):
        return order, "fallback", "opening"
    if reading := due_reading(state):
        return reading, "reading", "reading_due"
    return next(c for c in candidates if c.id == "wait"), "fallback", "opening_saves"


def _stale_reason(
    request: PolicyRequest,
    advice: PolicyAdvice | None,
    latest: Perception,
    state: PolicyState,
    goal_revision: int,
) -> str | None:
    """Why Jev's answer no longer fits the latest frame, or None if it still does."""
    if advice is None:
        return "no_advice"
    if (
        advice.source_tick != request.source_tick
        or advice.source_captured_at != request.source_captured_at
    ):
        return "source_frame_mismatch"
    if request.source_input_revision != latest.input_revision:
        return "input_revision_changed"
    if request.goal_revision != goal_revision:
        return "goal_revision_changed"
    if request.state.age != state.age:
        return "age_changed"
    return None


def _judge(
    advice: PolicyAdvice | None,
    unusable_reason: str | None,
    candidates: tuple[ActionCandidate, ...],
) -> _Judgment:
    """Jev's pick on the latest frame, and whether it was sure enough to act on."""
    if advice is None or unusable_reason is not None:
        return _Judgment(unusable_reason or "no_advice")
    choice = find_candidate(candidates, advice.action_choice)
    if choice is None:
        return _Judgment("candidate_unavailable")
    if advice.action_confidence < config.policy_min_confidence:
        return _Judgment("low_confidence", choice)
    return _Judgment("eligible_on_latest_frame", choice, confident=True)


def _fallback_status(failure: str | None, advice: PolicyAdvice | None) -> str:
    if failure == "provider_timeout":
        return "timed_out"
    return "fallback" if failure is not None or advice is None else "rejected"


_RANKED_IN_LOG = 3


def _advice_details(advice: PolicyAdvice | None) -> dict[str, object]:
    """Jev's own answer, so a run review can see what it ranked, not just what ran."""
    if advice is None:
        return {}
    ranked = sorted(advice.action_probabilities.items(), key=itemgetter(1), reverse=True)
    return {
        "advised": advice.action_choice,
        "advised_confidence": round(advice.action_confidence, 2),
        "advised_ranking": {action: round(p, 2) for action, p in ranked[:_RANKED_IN_LOG]},
        "allocation_focus": advice.allocation_focus,
    }


def _log_outcome(
    source: Perception,
    execution: Perception,
    started_at: float,
    status: str,
    reason: str,
    **details: object,
) -> None:
    log.info(
        "policy_advice_outcome",
        status=status,
        reason=reason,
        source_tick=source.tick,
        execution_tick=execution.tick,
        revalidated=execution.tick != source.tick,
        state_age_ms=round(execution.age_ms),
        latency_ms=round((time.monotonic() - started_at) * 1000),
        **details,
    )


__all__ = ["act_loop", "act_once"]
