"""Whether the match is running: playing, paused, waiting for a player, out of sync, over.

The game's clock tells: while it stands still nothing can be done in the game, whatever
the cause. Its digits sit on fixed artwork, so comparing their pixels is enough; text is
read only once it has stopped, to learn why. While the clock stands still, or something
else covers the game, the agent sends no input.
"""

from __future__ import annotations

import asyncio
import dataclasses
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import structlog

from . import game_clock
from .hud_scale import scale_for

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from numpy.typing import NDArray

    from .executor import ActionLedger
    from .loops.context import LoopContext

log = structlog.stdlib.get_logger()

Reason = Literal["paused", "waiting", "out_of_sync", "dropped", "won", "lost", "stopped"]

# The clock's digits at 1920x1080: left, top, right, bottom.
_DIGITS = (848, 4, 914, 28)
_WHITE = 170
# Pixels that differ between two times, at 1920x1080: at least 24 in recorded frames.
_CHANGED = 8
# The digits' white area varies from 271 to 369 pixels; far outside it is no clock.
_AREA_RANGE = (0.6, 1.6)
# Ticks seen before the clock is relied on: with it switched off, nothing is held back.
_ARMED_TICKS = 3
# Longer than a tick at the slowest speed, in seconds and in looks.
_STOPPED_SECONDS = 2.5
_STOPPED_LOOKS = 3
# Ticks within this long that show the match runs again.
_RESUME_TICKS = 2
_RESUME_WINDOW = 3.0

# What the game writes (its English text file), most telling first.
_TEXTS: tuple[tuple[Reason, re.Pattern[str]], ...] = (
    ("out_of_sync", re.compile(r"out ?of ?sync|desync|sync ?error", re.I)),
    ("dropped", re.compile(r"you ?were ?dropped|disconnecting ?from", re.I)),
    ("won", re.compile(r"you ?are ?victorious", re.I)),
    ("lost", re.compile(r"you ?have ?been ?defeated", re.I)),
    ("waiting", re.compile(r"waiting ?for|may ?have ?disconnected", re.I)),
    ("paused", re.compile(r"game ?paused|pauses? ?left", re.I)),
)
_LOOK_AGAIN_SECONDS = 10.0
_POLL_SECONDS = 0.25
# How long to wait for a stopped match, such as for the host to restore a saved game.
GIVE_UP_SECONDS = 1800.0


def reason_in(text: str) -> Reason:
    return next((reason for reason, pattern in _TEXTS if pattern.search(text)), "stopped")


def read_reason(rgb: NDArray[np.uint8]) -> Reason:
    """Why the match stands still, from the text in the middle of the screen.

    "You have been defeated!" spans three quarters of the width: a narrower strip cut it off.
    """
    from .resource_ocr import read_text_lines

    height, width = rgb.shape[:2]
    middle = np.ascontiguousarray(
        rgb[height // 8 : height * 3 // 4, width // 10 : width * 9 // 10]
    )
    return reason_in(" ".join(piece.text for piece in read_text_lines(middle)))


@dataclass(slots=True)
class MatchWatch:
    """Follows the clock's pixels from frame to frame."""

    stopped_since: float | None = None
    reason: Reason | None = None
    frame: NDArray[np.uint8] | None = None
    # Real time all finished stops of this game took.
    seconds_stopped: float = 0.0
    _digits: NDArray[np.bool_] | None = None
    _area: float = 0.0
    _ticks: int = 0
    _looks: int = 0
    _ticked_at: float = 0.0
    _resuming: list[float] = field(default_factory=list)

    @property
    def never_ran(self) -> bool:
        """Whether the clock has not been seen running yet: switched off, or the match is over."""
        return self._ticks < _ARMED_TICKS

    @property
    def held(self) -> bool:
        """Whether input must wait."""
        return self.stopped_since is not None

    def observe(self, rgb: NDArray[np.uint8], now: float) -> None:
        height, width = rgb.shape[:2]
        scale = scale_for(width, height)
        x0, y0, x1, y1 = (round(value * scale) for value in _DIGITS)
        digits = rgb[y0:y1, x0:x1].min(axis=-1) > _WHITE
        self.frame = rgb
        if self._ticked(digits, scale):
            self._ticks += 1
            self._looks = 0
            self._ticked_at = now
            if self.held:
                self._resuming = [t for t in self._resuming if now - t <= _RESUME_WINDOW] + [now]
                if len(self._resuming) > _RESUME_TICKS:
                    self.stopped_since = None
                    self._resuming = []
            return
        self._looks += 1
        if (
            not self.held
            and self._ticks >= _ARMED_TICKS
            and self._looks >= _STOPPED_LOOKS
            and now - self._ticked_at >= _STOPPED_SECONDS
        ):
            self.stopped_since = self._ticked_at
            self.reason = None

    def _ticked(self, digits: NDArray[np.bool_], scale: float) -> bool:
        """Whether this is a clock, showing another time than before."""
        area = int(np.count_nonzero(digits))
        low, high = (share * (self._area or 320 * scale * scale) for share in _AREA_RANGE)
        if not low <= area <= high:
            return False
        before, self._digits = self._digits, digits
        if before is None or before.shape != digits.shape:
            return False
        if np.count_nonzero(before != digits) < _CHANGED * scale * scale:
            return False
        self._area = area if not self._area else 0.9 * self._area + 0.1 * area
        return True


_TIME_NAMES = re.compile(r"(_at|_until|_deadline|retry_after)$|^at$")


def _later(value: object, seconds: float) -> object:
    """`value` with every instant in it moved on. Zero means "unknown" and stays."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        changes = {
            f.name: _moved(f.name, getattr(value, f.name), seconds)
            for f in dataclasses.fields(value)
            if f.init
        }
        changed = {k: v for k, v in changes.items() if v is not getattr(value, k)}
        return dataclasses.replace(value, **changed) if changed else value
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        named = cast("dict[str, object]", value._asdict())  # pyright: ignore[reportAttributeAccessIssue]
        return type(value)(**{k: _moved(k, v, seconds) for k, v in named.items()})
    if isinstance(value, list):
        return [_later(item, seconds) for item in value]
    if isinstance(value, dict):
        return {key: _later(item, seconds) for key, item in value.items()}
    return value


def _moved(name: str, value: object, seconds: float) -> object:
    if not _TIME_NAMES.search(name) or name == "captured_at":
        return _later(value, seconds) if isinstance(value, list | dict | tuple) or (
            dataclasses.is_dataclass(value)
        ) else value
    if isinstance(value, float):
        return value + seconds if value else value
    if isinstance(value, dict):
        return {k: v + seconds if isinstance(v, float) else v for k, v in value.items()}
    return value


def move_times(ledger: ActionLedger, seconds: float) -> None:
    """Leave a pause out of the ledger's waits and deadlines.

    Otherwise ten minutes' pause reads as ten minutes without progress, and the agent
    gives the game up as stalled.
    """
    for f in dataclasses.fields(ledger):
        value = getattr(ledger, f.name)
        moved = _moved(f.name, value, seconds)
        if moved is value or moved == value:
            continue
        # In place, as the executor's helpers hold on to these.
        if isinstance(value, list):
            value[:] = cast("list[object]", moved)
        elif isinstance(value, dict):
            value.clear()
            value.update(cast("dict[object, object]", moved))
        else:
            setattr(ledger, f.name, moved)


def forget_unsettled(ledger: ActionLedger) -> None:
    """Drop orders still waiting for proof: a restored game may never have seen them."""
    for name in (
        "pending_placements", "pending_research", "pending_training", "queued_training",
        "foundations", "building_purchases", "age_up_paid", "research_purchases",
    ):
        getattr(ledger, name).clear()
    ledger.pending_assignment = None
    ledger.threat = None
    ledger.army = None


async def watch_match(ctx: LoopContext, learn_again: Callable[[], Awaitable[None]]) -> None:
    """Say why the match stopped, and make play go on properly once it runs again."""
    watch = ctx.watch
    since: float | None = None
    read_at = -1e9
    reason: Reason | None = None
    while not ctx.stopping:
        await asyncio.sleep(_POLL_SECONDS)
        now = time.monotonic()
        if watch.held:
            if since is None:
                since, read_at, reason = watch.stopped_since, -1e9, None
                log.warning("match_stopped")
            if now - read_at >= _LOOK_AGAIN_SECONDS and watch.frame is not None:
                read_at = now
                found = await _read_reason(watch.frame)
                # A dialog that was closed doesn't undo what it said.
                if found not in ("stopped", reason) or reason is None:
                    reason = watch.reason = found
                    log.warning("match_stop_reason", reason=reason)
            if reason in ("won", "lost"):
                ctx.request_stop("victory" if reason == "won" else "defeat")
            elif since is not None and now - since > GIVE_UP_SECONDS:
                ctx.request_stop(f"match_{reason or 'stopped'}")
        elif watch.never_ran and watch.frame is not None and now - read_at >= _LOOK_AGAIN_SECONDS:
            # Started after the match had ended, the clock never runs: only the text tells.
            read_at = now
            over = await _read_reason(watch.frame)
            if over in ("won", "lost"):
                log.warning("match_stop_reason", reason=over)
                ctx.request_stop("victory" if over == "won" else "defeat")
        elif since is not None:
            seconds = now - since
            restored = reason in ("out_of_sync", "dropped")
            log.info(
                "match_resumed", reason=reason, seconds=round(seconds, 1), restored=restored
            )
            since = None
            watch.seconds_stopped += seconds
            if ctx.ledger is not None:
                move_times(ctx.ledger, seconds)
                if restored:
                    forget_unsettled(ctx.ledger)
            if restored and ctx.control.ai_plays:  # Else it is learned when taking over.
                game_clock.forget()
                try:
                    await learn_again()
                except Exception as error:
                    log.warning("match_setup_failed", error=repr(error))


async def _read_reason(frame: NDArray[np.uint8]) -> Reason:
    try:
        return await asyncio.to_thread(read_reason, frame)
    except Exception as error:
        log.warning("match_stop_reason_failed", error=str(error))
        return "stopped"
