"""Pure construction of frame-local policy requests."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING

from .. import game_clock
from ..entity_snapshot import POLICY_SPATIAL_AGE_SECONDS
from ..entity_utils import extract_attrs
from ..executor import ledger_policy_state, pending_placement_counts
from .advice import PolicyGoal, PolicyRequest
from .allocation import for_state
from .candidates import feasible_candidates
from .opening import opening_allocation, opening_runs
from .state import PolicyState, from_game_state

if TYPE_CHECKING:
    from ..loops.context import LoopContext
    from ..loops.snapshot import Perception


def policy_request(ctx: LoopContext, frame: Perception) -> PolicyRequest:
    """Build the narrow, immutable question for one exact perception frame."""
    state = state_for_frame(ctx, frame)
    goals = tuple(
        PolicyGoal(
            name=goal.name,
            metric=goal.metric,
            target=str(goal.target),
            priority=goal.priority,
            progress=goal.progress,
        )
        for goal in ctx.goal_manager.active_goals
    )
    return build_policy_request(
        source_tick=frame.tick,
        source_captured_at=frame.captured_at,
        state=state,
        goals=goals,
        source_input_revision=frame.input_revision,
        goal_revision=ctx.goal_manager.revision,
        recent_failures=tuple(ctx.ledger.recent_failures) if ctx.ledger is not None else (),
    )


def build_policy_request(
    *,
    source_tick: int,
    source_captured_at: float,
    state: PolicyState,
    goals: tuple[PolicyGoal, ...],
    source_input_revision: int = 0,
    goal_revision: int = 0,
    recent_failures: tuple[str, ...] = (),
) -> PolicyRequest:
    """Build a request from immutable domain values without side effects."""
    return PolicyRequest(
        source_tick=source_tick,
        source_captured_at=source_captured_at,
        state=state,
        candidates=feasible_candidates(state),
        goals=goals,
        source_input_revision=source_input_revision,
        goal_revision=goal_revision,
        recent_failures=recent_failures,
    )


def _as_it_is_now(ctx: LoopContext, world: PolicyState) -> PolicyState:
    """The frame's facts with what the agent has done and read since it was published.

    An action's own refreshes update the ledger, not the frame already published. Going
    by the frame, the agent chose what it had just done or what had just failed again:
    the army was read twice in a row nearly every time, and builds held back for five
    seconds were tried at once and refused.
    """
    ledger = ctx.ledger
    if ledger is None or ledger.resources is None:
        return world
    return replace(
        ledger_policy_state(ledger, captured_at=world.captured_at),
        idle_streak=world.idle_streak,
        own_army_present=world.own_army_present,
    )


def opening_decides(ctx: LoopContext, state: PolicyState) -> bool:
    """Whether the fixed build order chooses the next action."""
    return ctx.fixed_opening and opening_runs(state, game_clock.last_seconds())


def state_for_frame(ctx: LoopContext, frame: Perception) -> PolicyState:
    """Create the actor and advisor's common state from one perception."""
    entities = list(frame.entities)
    visible_classes = frozenset(extract_attrs(entity).class_name for entity in entities)
    spatial_valid = frame.spatial_valid and (
        frame.capture_id < 0
        or (
            frame.spatial_captured_at is not None
            and time.monotonic() - frame.spatial_captured_at <= POLICY_SPATIAL_AGE_SECONDS
        )
    )
    if frame.world is not None:
        world = _as_it_is_now(ctx, frame.world)
        state = replace(world, visible_classes=visible_classes, spatial_valid=spatial_valid)
    else:
        state = replace(
            from_game_state(
                ctx.memory.game_state,
                captured_at=frame.captured_at,
                villager_jobs=ctx.memory.game_state.worker_counts,
                pending_buildings=frozenset(pending_placement_counts()),
                known_resources=ctx.goal_manager.observed_resource_fields,
            ),
            population_known=ctx.goal_manager.observed_population,
            visible_classes=visible_classes,
            spatial_valid=spatial_valid,
        )
    if opening_decides(ctx, state):
        return replace(state, allocation=opening_allocation(state))
    return replace(state, allocation=for_state(state, ctx.goal_manager.allocation))


__all__ = ["build_policy_request", "opening_decides", "policy_request", "state_for_frame"]
