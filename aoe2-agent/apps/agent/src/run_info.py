"""What played this game, and how hard the computer was working.

`log_run_info` stamps the log once with the version of the agent and its settings, so
a better or worse game can be traced to a change. `watch_load` logs a `computer_load`
event every few seconds: a slow game is either our code or a busy computer.
"""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import structlog

from .config import config
from .game_files import profile_folder, read_options

log = structlog.stdlib.get_logger()

_SOURCE = Path(__file__).resolve().parent
_LOAD_SECONDS = 10.0
_LAG_STEP = 0.25


def code_version(source: Path = _SOURCE) -> str:
    """A short fingerprint of the code and prompts, which changes with any edit.

    Not the git commit: most games are played with changes that aren't committed.
    """
    digest = hashlib.sha256()
    for path in sorted(p for p in source.rglob("*") if p.suffix in (".py", ".md", ".yaml")):
        digest.update(path.relative_to(source).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:8]


def _commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            # Its own stdin: a child that shares the army window's pipe hangs on it.
            cwd=_SOURCE, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def _frame_limit() -> int | None:
    """The game's frame rate limit: a faster picture leaves less for the recognition."""
    try:
        profile = profile_folder()
        return None if profile is None else read_options(profile).get("FrameLimit")
    except Exception:  # A game update can change the file; the log goes on without it.
        return None


def log_run_info() -> None:
    playbook = _SOURCE.parent / "knowledge" / "playbook.md"
    log.info(
        "run_info",
        code=code_version(),
        commit=_commit(),
        playbook=(
            hashlib.sha256(playbook.read_bytes()).hexdigest()[:8] if playbook.exists() else None
        ),
        executor_model=config.model,
        strategist_model=config.strategist_model,
        effort=os.environ.get("AOE2_CLAUDE_EFFORT", "low"),
        cores=os.cpu_count(),
        frame_limit=_frame_limit(),
    )


class _Memory(ctypes.Structure):
    _fields_ = (
        ("length", wintypes.DWORD),
        ("load", wintypes.DWORD),
        *((name, ctypes.c_ulonglong) for name in (
            "total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extra"
        )),
    )


def _computer() -> tuple[float, float, int, int] | None:
    """Idle and total processor seconds over all cores, memory used (%) and free (MB)."""
    if sys.platform != "win32":
        return None
    idle, kernel, user = (wintypes.FILETIME() for _ in range(3))
    memory = _Memory(length=ctypes.sizeof(_Memory))
    kernel32 = ctypes.windll.kernel32
    if not kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        return None

    def seconds(t: wintypes.FILETIME) -> float:
        return ((t.dwHighDateTime << 32) + t.dwLowDateTime) / 1e7

    # Kernel time includes idle time.
    return seconds(idle), seconds(kernel) + seconds(user), memory.load, memory.free >> 20


_ABOVE_NORMAL = 0x8000


def ask_for_priority() -> bool:
    """Put this process one step ahead of the others; whether Windows did.

    Beside the game each look at the screen took 1,050 ms and at times 2,230; with this
    700 and 970 (24 December). Claude, started from here, stays at the normal step.
    """
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    return bool(kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _ABOVE_NORMAL))


async def watch_load(every: float = _LOAD_SECONDS) -> None:
    """Log the load until cancelled.

    `lag_ms` is how late the event loop woke this task at worst: the time in which no
    clock of the agent could act. `agent_cpu` leaves out the Claude process.
    """
    before, own_before, started = _computer(), time.process_time(), time.monotonic()
    while True:
        lag = 0.0
        while time.monotonic() - started < every:
            asked = time.monotonic()
            await asyncio.sleep(_LAG_STEP)
            lag = max(lag, time.monotonic() - asked - _LAG_STEP)
        now, own, ended = _computer(), time.process_time(), time.monotonic()
        load: dict[str, float] = {}
        if before is not None and now is not None and (total := now[1] - before[1]) > 0:
            load = {
                "cpu": round(100 * (1 - (now[0] - before[0]) / total)),
                "memory": now[2],
                "memory_free_mb": now[3],
            }
        log.debug(
            "computer_load",
            lag_ms=round(lag * 1000),
            agent_cpu=round(100 * (own - own_before) / (ended - started) / (os.cpu_count() or 1)),
            **load,
        )
        before, own_before, started = now, own, ended


__all__ = ["ask_for_priority", "code_version", "log_run_info", "watch_load"]
