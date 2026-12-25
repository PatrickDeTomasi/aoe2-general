"""The supervisor: it starts the clocks and labels the end.

The clocks live in `loops/`. This module owns only what a game needs once.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import structlog

if TYPE_CHECKING:
    from collections.abc import Coroutine
    from http.server import ThreadingHTTPServer

    import numpy as np
    from detection.inference.detector import EntityDetector
    from detection.inference.remote_detector import RemoteDetector

    from .game_profile import GameProfile
    from .loops.snapshot import FramePipe
    from .match_setup import Press
    from .overlay import DetectionOverlay
    from .providers.base import ChatWire
    from .providers.executor_provider import ExecutorProvider
    from .providers.policy import PolicyAdvisor

from . import game_clock, match_start, scoreboard
from .action_clock import timed
from .config import config
from .control import follow_control
from .detection_phase import (
    DetectionUnavailableError,
    DetectorFactory,
    init_detector,
)
from .diagnostic_writer import DiagnosticWriter
from .executor import (
    ActionLedger,
    bind_ledger,
    clear_refresh_callbacks,
    set_absolute_zoom,
    set_background_pause_fn,
    set_command_button,
    set_modifier_map,
    set_part_capture_fn,
    set_placement_refresh_fn,
    set_preview_capture_fn,
    set_rescan_fn,
    set_rescan_full_fn,
    set_selection_refresh_fn,
    unbind_ledger,
)
from .goal_logger import GoalLogger
from .goals import GoalManager
from .loops.act import act_loop
from .loops.context import LoopContext
from .loops.deliberate import deliberate_loop
from .loops.perceive import perceive_loop, save_action_evidence
from .loops.source import GameActuator, GameSource, frame_refresh
from .match_setup import finish, first_villagers, select_town_center, wait_for_play
from .match_watch import watch_match
from .memory import AgentMemory
from .models import validate_actions
from .opening_burst import play_opening
from .orders import publish_status, start_server
from .policy.civilization import BASE_GAME, civilization_named
from .providers.strategist import StrategistProvider, get_default_goals
from .resource_ocr import warm_up_ocr
from .resume import join_match, last_status
from .run_info import log_run_info, watch_load
from .screen import capture_part_after, capture_pixels_after
from .take_stock import find_buildings, reset_view
from .turn_phases import get_ground_commands
from .window import ensure_game_focused, game_platform, is_game_running
from .window_link import stop_if_closed, stop_with_window

log = structlog.stdlib.get_logger()

_PERMISSION_FIX = (
    "run the agent from Terminal.app and allow Terminal in System Settings > "
    "Privacy & Security > Screen Recording and Accessibility"
)


def _missing_macos_permissions() -> list[str]:
    from .window_macos import input_allowed, screen_recording_allowed

    checks = (("screen_recording", screen_recording_allowed()), ("accessibility", input_allowed()))
    return [name for name, allowed in checks if not allowed]


def _untypeable_agent_keys() -> list[str]:
    """Send keys through the active Mac layout; the agent keys it can't type.

    Runs on the main thread, before any key press, as macOS requires.
    """
    from .keyboard_macos import use_layout_keys

    layout, missing = use_layout_keys()
    if missing:
        log.error(
            "keyboard_layout_cannot_type",
            layout=layout.name,
            keys=missing,
            fix="add a layout that types these keys without Option, and select it",
        )
    return missing


_POPUP_SAMPLES = 3
_POPUP_SAMPLE_GAP = 0.4


def _popup_open() -> bool:
    """Whether a menu or popup dims the game. Input would land on it instead.

    Only frames captured after this call count, and every one must be dimmed: an
    open menu stays, while the first frame after the game comes forward can be
    left over from before (a run from Terminal refused on one such frame).
    """
    from .game_screen import hud_brightness, popup_open
    from .screen import capture_native

    asked = time.monotonic()
    readings: list[tuple[float, float]] = []
    while len(readings) < _POPUP_SAMPLES:
        pixels = capture_native()
        if pixels.captured_at < asked:
            time.sleep(0.05)
            continue
        rgb = pixels.pixels()
        if not popup_open(rgb):
            return False
        readings.append(hud_brightness(rgb))
        time.sleep(_POPUP_SAMPLE_GAP)
    log.info("game_dimmed", hud_brightness=[(round(a), round(b)) for a, b in readings])
    return True


async def _prepare_macos_game(profile: GameProfile | None) -> str | None:
    """Bring the game forward once, then fix its zoom and modifier keys. Returns why
    the game isn't ready, or None.

    This is the only place the agent pulls the game to the front. After this, input
    stops while another app is in front, so switching away stops the agent.
    """
    if not ensure_game_focused():
        log.error("game_not_in_front", message="the game window couldn't be brought forward")
        return "lost_focus"
    if await asyncio.to_thread(_popup_open):
        log.error("game_menu_open", fix="close the game's menu or popup, then start the agent")
        return "menu_open"
    set_modifier_map(profile.modifier_map.items() if profile is not None else ())
    zoom_steps = profile.zoom_steps if profile is not None else 0
    zoom = await set_absolute_zoom(zoom_steps)
    if not zoom.success:
        log.warning("zoom_not_set", detail=zoom.detail, zoom_steps=zoom_steps)
    return None


@runtime_checkable
class _AsyncClose(Protocol):
    async def aclose(self) -> None: ...


def _warm_up_wire(wire: ChatWire) -> None:
    """Import the wire's 115 deferred modules now. Doing it inside the first
    call once blocked the loop for 2 minutes (run 2026-08-20). Never raises."""
    try:
        started = time.monotonic()
        wire.warm_up()
        log.info("wire_warmed", seconds=round(time.monotonic() - started, 1))
    except Exception as e:
        log.warning("wire_warmup_failed", error=str(e))


def _start_warm_ups(provider: ExecutorProvider) -> list[asyncio.Task[None]]:
    """Pay the slow imports off the loop. The OCR engine alone costs 10-15 s on
    the VM and was the bulk of the post-startup freeze (F-6)."""
    tasks = [asyncio.create_task(asyncio.to_thread(_warm_up_wire, provider.wire))]
    if config.ocr_backend == "rapidocr":
        tasks.append(asyncio.create_task(asyncio.to_thread(warm_up_ocr)))
    return tasks


def _open_overlay() -> DetectionOverlay | None:
    """The debug overlay, or None. It is never worth failing a game for."""
    try:
        # Aliased because the name is already bound under TYPE_CHECKING; the
        # import is deferred because tkinter is absent on some hosts.
        from .overlay import DetectionOverlay as Overlay

        overlay = Overlay()
    except Exception as e:
        log.warning("overlay_init_failed", error=str(e))
        return None
    log.info("overlay_enabled")
    return overlay


def _build_context(
    memory: AgentMemory,
    *,
    use_detection: bool,
    use_overlay: bool,
    time_budget: float | None,
    max_iterations: int | None,
    detector_factory: DetectorFactory | None,
    ledger: ActionLedger,
    profile: GameProfile | None,
    load_detector: bool = True,
) -> LoopContext:
    """Everything the clocks share, wired to the real game."""
    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    screenshots_dir = None
    if config.save_screenshots:
        screenshots_dir = log_dir / "screenshots"
        screenshots_dir.mkdir(exist_ok=True)

    overlay = _open_overlay() if use_overlay else None
    goal_manager = GoalManager()
    goal_manager.set_goals(get_default_goals(turn=0))
    writer = DiagnosticWriter()
    return LoopContext(
        memory=memory,
        goal_manager=goal_manager,
        goal_logger=GoalLogger(log_dir),
        source=GameSource(
            detector=(detector_factory or init_detector)() if use_detection and load_detector else None,
            overlay=overlay,
            screenshots_dir=screenshots_dir,
            ledger=ledger,
            profile=profile,
            writer=writer,
        ),
        actuator=GameActuator(),
        ledger=ledger,
        writer=writer,
        time_budget=time_budget,
        max_iterations=max_iterations,
    )


async def _stop_on_budget(ctx: LoopContext) -> None:
    """End the game when the time budget runs out. Idle without one."""
    if ctx.time_budget is None:
        await ctx.stop.wait()
        return
    remaining = ctx.time_budget - ctx.memory.get_game_duration_seconds()
    try:
        await asyncio.wait_for(ctx.stop.wait(), timeout=max(remaining, 0.0))
    except TimeoutError:
        log.info("time_budget_reached", seconds=ctx.time_budget)
        ctx.request_stop("timeout")


async def _stop_with_window(ctx: LoopContext) -> None:
    await stop_with_window(ctx)
    await ctx.stop.wait()


async def _unless_stopped(ctx: LoopContext, work: Coroutine[object, object, bool]) -> bool:
    """The result of `work`, or False as soon as the game is to end."""
    task, stop = asyncio.create_task(work), asyncio.create_task(ctx.stop.wait())
    try:
        await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
        return not ctx.stopping and task.result()
    finally:
        task.cancel()
        stop.cancel()
        await asyncio.gather(task, stop, return_exceptions=True)


async def _run_clocks(
    ctx: LoopContext,
    strategist: StrategistProvider,
    provider: ExecutorProvider,
    policy_advisor: PolicyAdvisor,
    follow: Coroutine[object, object, None] | None = None,
    server: ThreadingHTTPServer | None = None,
) -> None:
    """Run the clocks until one of them ends the game, then stop the rest."""
    tasks = [
        asyncio.create_task(perceive_loop(ctx), name="perceive"),
        asyncio.create_task(act_loop(ctx, policy_advisor), name="act"),
        asyncio.create_task(
            deliberate_loop(ctx, strategist, provider)
            if server is None
            else deliberate_loop(ctx, strategist, provider, server),
            name="deliberate",
        ),
        asyncio.create_task(_stop_on_budget(ctx), name="budget"),
        asyncio.create_task(_stop_with_window(ctx), name="window"),
    ]
    # Beside the clocks: measuring must never end the game.
    load = asyncio.create_task(watch_load(), name="load")
    if follow is not None:
        tasks.append(asyncio.create_task(follow, name="match"))
    try:
        # FIRST_COMPLETED, not gather: a clock only returns when the game is
        # over, and waiting for the rest would hold shutdown for the length of
        # an in-flight LLM call.
        done, _pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            await task  # re-raise whatever ended it
    finally:
        for task in (*tasks, load):
            task.cancel()
        await asyncio.gather(*tasks, load, return_exceptions=True)
        close = getattr(strategist, "aclose", None)
        if close is not None:
            await close()


async def game_loop(
    provider: ExecutorProvider,
    policy_advisor: PolicyAdvisor,
    max_iterations: int | None = None,
    memory: AgentMemory | None = None,
    use_detection: bool = True,
    time_budget: float | None = None,
    use_overlay: bool = False,
    detector_factory: DetectorFactory | None = None,
) -> AgentMemory:
    """Play one game on the perceive, act-with-policy and deliberate clocks.

    `max_iterations` bounds PERCEIVE FRAMES, about 0.5 s each, where a turn used
    to be 10. Use `time_budget` to bound a real game."""
    if memory is None:
        memory = AgentMemory()
    memory.start_game()
    before = last_status()
    before.pop("map", None)  # The last match's.
    publish_status({**before, "match": "starting", "stopped": None})
    ledger = ActionLedger()
    ledger.keeper.start()  # The match's map and plan are kept beside the game.
    memory.action_ledger = ledger
    ledger_token = bind_ledger(ledger)

    warm_ups = _start_warm_ups(provider)
    ctx: LoopContext | None = None
    clocks_started = False
    window_watch: asyncio.Task[None] | None = None
    # For the opening: the detector loads while the match is waited for, and the orders
    # server listens, so that the player can take over from the first key on.
    loading: asyncio.Task[EntityDetector | RemoteDetector | None] | None = None
    server: ThreadingHTTPServer | None = None
    run_info: asyncio.Task[None] | None = None
    try:
        if game_platform() == "macos" and (missing := _missing_macos_permissions()):
            log.error("macos_permission_missing", missing=missing, fix=_PERMISSION_FIX)
            _request_stop(ctx, memory, "missing_permission")
            return memory
        if game_platform() == "macos" and _untypeable_agent_keys():
            _request_stop(ctx, memory, "keyboard_layout")
            return memory
        from .game_profile import load_profile, platform_problem

        profile = load_profile(config.game_profile_path) if config.game_profile_path else None
        if (problem := platform_problem(profile, game_platform())) is not None:
            log.error("game_profile_unusable", problem=problem)
            _request_stop(ctx, memory, "game_profile")
            return memory
        _use_profile(profile, ledger)
        if use_detection and game_platform() == "windows" and is_game_running():
            loading = asyncio.create_task(asyncio.to_thread(detector_factory or init_detector))
        ctx = _build_context(
            memory,
            use_detection=use_detection,
            use_overlay=use_overlay,
            time_budget=time_budget,
            max_iterations=max_iterations,
            detector_factory=detector_factory,
            ledger=ledger,
            profile=profile,
            load_detector=loading is None,
        )
        control = ctx.control
        ledger.may_take_front = lambda: control.may_take_front
        # From here on, not from the first frame: closed during setup, the window left
        # the agent pressing keys until the clocks started (22 December).
        window_watch = asyncio.create_task(stop_with_window(ctx), name="window-setup")
        memory.latency = ctx.latency
        _connect_executor(ctx.frames)

        memory.memories_loaded = list(provider.loaded_memory_titles)
        log.info(
            "game_loop_start",
            loop_arch="clocks",
            detection=use_detection,
            iteration_budget=max_iterations,
            iteration_counts="frames",
            time_budget=time_budget,
            memories=len(memory.memories_loaded),
        )
        run_info = asyncio.create_task(asyncio.to_thread(log_run_info))
        if loading is None:  # Otherwise it must not hold up the first key.
            await run_info
        if stop_if_closed(ctx):
            return memory
        relative_zoom = True
        if game_platform() == "macos":
            if (not_ready := await _prepare_macos_game(profile)) is not None:
                _request_stop(ctx, memory, not_ready)
                return memory
            relative_zoom = False
        # Without a game to look at, perception reports it and ends the run.
        in_windows_game = (
            game_platform() == "windows" and is_game_running() and ensure_game_focused()
        )
        start = None
        if in_windows_game:
            scoreboard.forget()
            game_clock.forget()
        if in_windows_game and loading is not None:
            server = start_server(control=control)
            match_start.warm_up()
            start = await match_start.wait_for_match(lambda: stop_if_closed(ctx))
            if start is None:
                if not stop_if_closed(ctx):
                    _request_stop(ctx, memory, "no_match")
                return memory
            if start.witnessed:
                memory.game_start_time = datetime.now(UTC)  # The waiting is no game time.
        # A match that has just begun is opened blind; any other is looked at first.
        opened = None
        if start is not None and start.fresh:
            opened = await play_opening(ctx, start, lambda: _take_detector(ctx, loading))
        if loading is not None:
            await _take_detector(ctx, loading)
        first = None
        if opened is not None:
            first = await _look()  # The Town Center is selected: it names who plays.
        elif in_windows_game:
            if not await _unless_stopped(ctx, wait_for_play(_look)):
                if stop_if_closed(ctx):
                    return memory
                log.error(
                    "game_menu_open", fix="close the game's menu or popup, then start the agent"
                )
                _request_stop(ctx, memory, "menu_open")
                return memory
            asked = time.monotonic()
            first = await select_town_center(_look, _presser(ctx))
            begun = not stop_if_closed(ctx) and await first_villagers(first, _presser(ctx))
            log.info(
                "match_setup_held_play", seconds=round(time.monotonic() - asked, 2), begun=begun
            )
        if stop_if_closed(ctx):
            return memory
        if opened is None or not opened.zoomed:
            # Before the first frame on purpose: the scout explores during the
            # slowest perception pass of the game (engine warm-up).
            if in_windows_game:
                # Zooming in is relative, and an earlier run or the player may have zoomed.
                await _presser(ctx)("backspace", ("ctrl",), "Reset the zoom")
            if stop_if_closed(ctx):
                return memory
            await ctx.actuator.execute(
                validate_actions(get_ground_commands(1, relative_zoom=relative_zoom))
            )
        clocks_started = True
        follow = (
            _follow_match(ctx, first, before, keep_civilization=profile is not None)
            if first is not None
            else None
        )
        listening = {} if server is None else {"server": server}
        await _run_clocks(ctx, StrategistProvider(), provider, policy_advisor, follow, **listening)
    except KeyboardInterrupt:
        log.info("game_loop_interrupted")
        _request_stop(ctx, memory, "interrupted")
    except DetectionUnavailableError as exc:
        log.error(
            "detector_unavailable",
            error_type=type(exc).__name__,
            error=repr(exc),
        )
        _request_stop(ctx, memory, "detector_unavailable")
        raise
    except Exception as e:
        log.error("game_loop_error", error_type=type(e).__name__, error=repr(e))
        _request_stop(ctx, memory, "error")
        raise
    finally:
        if window_watch is not None:
            window_watch.cancel()
        if server is not None and not clocks_started:
            server.shutdown()
        for task in (loading, run_info):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        try:
            if not clocks_started:
                await policy_advisor.aclose()
            if ctx is None:
                await _stop_warm_ups(warm_ups)
                log.info("game_metrics_final", **memory.get_metrics_snapshot())
            else:
                await _close_out(ctx, memory, warm_ups)
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()
        finally:
            ledger.keeper.stop()
            clear_refresh_callbacks()
            unbind_ledger(ledger_token)

    return memory


async def _take_detector(
    ctx: LoopContext, loading: asyncio.Task[EntityDetector | RemoteDetector | None] | None
) -> None:
    """Give perception the detector that loaded meanwhile; a failed load raises here."""
    if loading is not None and isinstance(ctx.source, GameSource):
        ctx.source.use_detector(await loading)


async def _close_out(
    ctx: LoopContext,
    memory: AgentMemory,
    warm_ups: list[asyncio.Task[None]],
) -> None:
    """Stop the warm-ups, release the source, and label the end."""
    await _stop_warm_ups(warm_ups)
    if isinstance(ctx.source, _AsyncClose):
        await ctx.source.aclose()
    else:
        ctx.source.close()
    # Exits that bypass both except clauses (CancelledError is a BaseException)
    # reach here unlabelled — run 13 logged an empty game_end_reason on a manual
    # stop (T-543). This is the one choke point.
    if not memory.game_end_reason:
        memory.game_end_reason = "interrupted"
    if ctx.ledger is not None:
        ctx.ledger.finalize_unverified()
        save_action_evidence(ctx, ctx.frames.evidence_screenshot())
    if ctx.writer is not None:
        await ctx.writer.close()
    log.info("game_metrics_final", **memory.get_metrics_snapshot())
    # Keeps the last state, so that a restart can carry the orders over.
    publish_status({**last_status(), "stopped": memory.game_end_reason, "alarm": False})
    ctx.goal_logger.log_game_end(
        memory.turn_count,
        memory.game_end_reason,
        len(ctx.goal_manager.completed_goals),
    )


async def _stop_warm_ups(warm_ups: list[asyncio.Task[None]]) -> None:
    for warm_up in warm_ups:
        warm_up.cancel()
    await asyncio.gather(*warm_ups, return_exceptions=True)


def _connect_executor(frames: FramePipe) -> None:
    """Give the executor perception's refreshes, its capture and its pause.

    Perception owns captures; selection/HUD reads need not wait for YOLO.
    """
    refresh = timed("view", frame_refresh(frames))
    set_rescan_fn(refresh)
    set_rescan_full_fn(refresh)
    set_selection_refresh_fn(timed("panel", frame_refresh(frames, selection_only=True)))
    set_placement_refresh_fn(timed("view", frame_refresh(frames, skip_selection=True)))
    set_preview_capture_fn(timed("look", _capture_after))
    set_part_capture_fn(timed("look", _capture_part_after))
    set_background_pause_fn(frames.background_paused)


async def _capture_part_after(after: float, box: tuple[int, int, int, int]) -> np.ndarray:
    """Like `_capture_after`, with only `box` captured and the rest black."""
    return await asyncio.to_thread(capture_part_after, after, box)


async def _capture_after(after: float) -> np.ndarray:
    """A frame drawn after `after`, captured off the event loop for the placement preview."""
    return await asyncio.to_thread(capture_pixels_after, after)


# Longer than the game takes to draw what a key press changed.
_DRAW_SECONDS = 0.12


async def _look() -> np.ndarray:
    return await _capture_after(time.monotonic() + _DRAW_SECONDS)


# How long the player gets to close a menu he left open when handing back.
_MENU_WAIT_SECONDS = 15.0


def _presser(ctx: LoopContext) -> Press:
    async def press(key: str, modifiers: tuple[str, ...], intent: str) -> object:
        action = {"type": "press", "key": key, "modifiers": list(modifiers), "intent": intent}
        async with ctx.input_lock:  # Play goes on meanwhile.
            if stop_if_closed(ctx):
                return None
            return await ctx.actuator.execute(validate_actions([action]))

    return press


async def _learn_match(ctx: LoopContext, frame: np.ndarray, *, keep_civilization: bool) -> None:
    """Learn who plays and which civilization, with the clock and scores on."""
    setup = await finish(frame, _look, _presser(ctx))
    if setup.civilization is not None and not keep_civilization and ctx.ledger is not None:
        ctx.ledger.civilization = civilization_named(setup.civilization)


async def _follow_match(
    ctx: LoopContext,
    first: np.ndarray,
    before: dict[str, object],
    *,
    keep_civilization: bool,
) -> None:
    """Learn the match, then watch it for pauses, lost players and its end."""

    async def learn_again() -> None:
        frame = await select_town_center(_look, _presser(ctx))
        await _learn_match(ctx, frame, keep_civilization=keep_civilization)

    async def come_back() -> str | None:
        """Take over from the player, whatever he left on the screen."""
        if not await asyncio.to_thread(ensure_game_focused):
            return "the game window could not be brought to the front"
        if not await wait_for_play(_look, _MENU_WAIT_SECONDS):
            return "a menu is open in the game: close it, then ask again"
        if not await reset_view(ctx):
            # Keys typed into an open chat box select nothing either.
            log.warning("town_center_not_selected_after_return")
        frame = await select_town_center(_look, _presser(ctx))
        await asyncio.gather(
            _learn_match(ctx, frame, keep_civilization=keep_civilization), find_buildings(ctx)
        )
        return None

    async def follow() -> None:
        # After joining, which holds the controls for a moment itself.
        await joined.wait()
        await follow_control(ctx, come_back)

    async def learn_and_watch() -> None:
        try:
            await _learn_match(ctx, first, keep_civilization=keep_civilization)
            await join_match(ctx, before)
        except Exception as error:
            log.warning("join_failed", error=repr(error))
        finally:
            joined.set()
        await watch_match(ctx, learn_again)

    joined = asyncio.Event()
    await asyncio.gather(learn_and_watch(), follow())
    await ctx.stop.wait()


def _use_profile(profile: GameProfile | None, ledger: ActionLedger) -> None:
    """Apply the profile's mouse button and civilization, and log what the run uses."""
    command_button = profile.command_button if profile is not None else "right"
    set_command_button(command_button)
    ledger.civilization = (
        civilization_named(profile.civilization) if profile is not None else BASE_GAME
    )
    log.info(
        "game_profile_loaded",
        path=str(config.game_profile_path) if config.game_profile_path else None,
        platform=profile.platform if profile is not None else None,
        civilization=ledger.civilization.name,
        command_button=command_button,
        zoom_steps=profile.zoom_steps if profile is not None else 0,
    )


def _request_stop(ctx: LoopContext | None, memory: AgentMemory, reason: str) -> None:
    if ctx is None:
        memory.game_end_reason = reason
        return
    ctx.request_stop(reason)
