"""What the three clocks share, and only that.

Passed in, not reached for: a loop that reads a module global cannot be tested
without the game. What one loop alone owns stays out.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from ..control import Control
from ..match_watch import MatchWatch
from ..opening_metrics import OpeningMetrics
from ..policy.controller import AgentController
from ..turn_timing import LatencyRecorder
from .snapshot import FramePipe

if TYPE_CHECKING:
    from ..diagnostic_writer import DiagnosticWriter
    from ..executor import ActionLedger
    from ..goal_logger import GoalLogger
    from ..goals import GoalManager
    from ..memory import AgentMemory
    from .source import Actuator, FrameSource

log = structlog.stdlib.get_logger()


@dataclass(frozen=True, slots=True)
class LoopContext:
    """The act, perceive and deliberate loops, and their handoffs."""

    memory: AgentMemory
    goal_manager: GoalManager
    goal_logger: GoalLogger
    source: FrameSource
    actuator: Actuator
    ledger: ActionLedger | None = None
    writer: DiagnosticWriter | None = None
    controller: AgentController = field(default_factory=AgentController)

    # Perceive publishes; act and deliberate read. See `FramePipe`.
    frames: FramePipe = field(default_factory=FramePipe)
    latency: LatencyRecorder = field(default_factory=LatencyRecorder)
    # Held by act around one batch, and by deliberate around the combat tool
    # loop, which presses its own keys. Two loops must never type at once.
    input_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    tactical_requested: asyncio.Event = field(default_factory=asyncio.Event)
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    # Whether the match runs; while it stands still, act and deliberate wait.
    watch: MatchWatch = field(default_factory=MatchWatch)
    # Whether the agent or the player has the mouse and keyboard.
    control: Control = field(default_factory=Control)
    # Whether the Dark Age follows the fixed build order. Scripted scenarios choose.
    fixed_opening: bool = True
    # What the match's first minutes were worth; idle unless it was joined at its start.
    opening: OpeningMetrics = field(default_factory=OpeningMetrics)
    time_budget: float | None = None
    max_iterations: int | None = None

    def request_stop(self, reason: str) -> None:
        """End the game. The first caller names it; a later one would overwrite
        the cause with a consequence of it."""
        if self.stop.is_set():
            log.debug("stop_already_requested", ignored=reason, reason=self.memory.game_end_reason)
            return
        self.memory.game_end_reason = reason
        self.stop.set()
        log.info("stop_requested", reason=reason)

    @property
    def hands_off(self) -> bool:
        """Whether the agent may only look: the match stands still, or the player
        plays or has just touched the mouse."""
        return self.watch.held or not self.control.ai_plays or self.control.touching

    @property
    def stopping(self) -> bool:
        """Whether a loop should finish its tick and leave."""
        return self.stop.is_set()


__all__ = ["LoopContext"]
