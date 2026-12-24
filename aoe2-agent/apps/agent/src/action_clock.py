"""Where the time of one action goes.

A game log showed 2 to 6 s an action and not why. Each wait of the running action is
added up by kind; what is left over is the agent's own work and the input itself.
"""

from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal, ParamSpec, TypeVar

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

# view: a fresh view with detection. panel: the selection and resources read again.
# look: a frame alone, for a placement preview or the command grid. settle: a fixed wait
# for the game to draw. ground: choosing where to build. input: the mouse and keyboard.
Wait = Literal["view", "panel", "look", "settle", "ground", "input"]

_P = ParamSpec("_P")
_T = TypeVar("_T")

# One action runs at a time, so one count is enough.
_spent: Counter[str] = Counter()
_began = 0.0


def start() -> None:
    """Count for a new action."""
    global _began
    _spent.clear()
    _began = time.monotonic()


@contextmanager
def spent(kind: Wait) -> Iterator[None]:
    """Count the time inside this block as `kind`. Blocks don't nest."""
    began = time.monotonic()
    try:
        yield
    finally:
        _spent[kind] += time.monotonic() - began


def timed(kind: Wait, wait: Callable[_P, Awaitable[_T]]) -> Callable[_P, Awaitable[_T]]:
    """`wait`, with its time counted as `kind`."""

    async def counted(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        with spent(kind):
            return await wait(*args, **kwargs)

    return counted


def total_ms() -> int:
    """Milliseconds since the action began."""
    return round((time.monotonic() - _began) * 1000)


def breakdown() -> dict[str, int]:
    """Milliseconds by kind since the action began, with the rest as "other"."""
    found = {kind: round(seconds * 1000) for kind, seconds in _spent.items()}
    found["other"] = max(0, total_ms() - sum(found.values()))
    return found


__all__ = ["Wait", "breakdown", "spent", "start", "timed", "total_ms"]
