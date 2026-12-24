"""The army window (`army-window/`) that starts the agent, and stops it when it closes.

The window holds the agent's standard input open. When it closes, or crashes, the pipe
ends, so the agent can never keep the mouse without a window to stop it.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from typing import BinaryIO

    from .loops.context import LoopContext

log = structlog.stdlib.get_logger()
_closed = threading.Event()


def hold_on(pipe: BinaryIO | None = None) -> None:
    """Note, from a thread, when the window lets go of the pipe."""
    # Read below Python's buffer: its lock, held by this thread, crashes the exit.
    source = (pipe if pipe is not None else sys.stdin).fileno()

    def wait() -> None:
        while os.read(source, 1):
            pass
        _closed.set()

    threading.Thread(target=wait, name="window-link", daemon=True).start()


def stop_if_closed(ctx: LoopContext) -> bool:
    """End the game if the window is gone; whether the game is ending."""
    if _closed.is_set() and not ctx.stopping:
        if ctx.ledger is not None:
            ctx.ledger.player_plays = True  # Cuts the action under way short.
        ctx.request_stop("window_closed")
    return ctx.stopping


async def stop_with_window(ctx: LoopContext) -> None:
    """End the game when the window is gone. Idle without one."""
    while not stop_if_closed(ctx):
        await asyncio.sleep(0.05)


__all__ = ["hold_on", "stop_if_closed", "stop_with_window"]
