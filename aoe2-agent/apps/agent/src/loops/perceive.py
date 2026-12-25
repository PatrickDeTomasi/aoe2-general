"""The perceive clock: one frame in, one `Perception` out.

The only writer of `memory.game_state` and the build gates, so "how old is this
reading" has one answer. Input-triggered spatial refreshes also read the HUD.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from .. import roster
from ..base_watch import near_base
from ..config import config
from ..entity_snapshot import snapshot_entities
from ..entity_utils import extract_attrs
from ..executor import (
    age_up_too_recent,
    confirmed_buildings,
    get_detected_entities,
    hud_reading_superseded,
    ledger_policy_state,
    minimap_enemies,
    observe_age,
    observe_hud,
    paid_research,
    record_observed_buildings,
    set_detected_entities,
    set_ground_frame,
    soldiers_now,
    units_bought,
    villagers_ordered,
)
from ..goals import THREAT_CLASSES
from ..hud_scale import scale_for
from ..players import PlayerGroup, Threat, own_base, raid
from ..policy.state import from_game_state
from ..screen import save_screenshot
from ..turn_timing import PERCEIVE_LOOP, TickTimings
from ..window import ensure_game_focused, game_in_front, is_game_running

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from detection.inference.ownership import Owner

    from ..entity_snapshot import EntitySnapshot
    from ..goals import GoalManager
    from ..memory import AgentMemory
    from ..resource_ocr import ResourceReadings
    from .context import LoopContext
    from .snapshot import Perception, SpatialRefresh
    from .source import GameSource, RawSpatial, Sighting, StreamCapture

log = structlog.stdlib.get_logger()

# Consecutive focus failures before the run aborts as "lost_focus". Run 1 burned
# 12 of 30 iterations on an unfocusable window with no end-reason label (F-1).
_MAX_FOCUS_FAILURES = 15
_FOCUS_RETRY_DELAY = 1.0
_HAND_POLL_SECONDS = 0.2
_DETECTION_INTERVAL = 0.2
# The bar settles each purchase, and the next action waits for it. A read takes 40 ms.
_HUD_INTERVAL = 0.25
# A background view this recent is not renewed: the pass would only hold up the one the
# next action asks for. In a game 537 of 937 passes were thrown away. The detector shares
# the graphics chip with the game: without a pause between passes each took 1.3 s, not 0.5.
_VIEW_SERVES_SECONDS = 4.0
_DETECT_DRAIN_TIMEOUT = 12.0


async def perceive_loop(ctx: LoopContext) -> None:
    """Gate, perceive, pace — until something ends the game. `max_iterations`
    bounds frames: this is the loop that always runs, so it is what to count."""
    from .source import GameSource

    if isinstance(ctx.source, GameSource):
        await _stream_perceive_loop(ctx, ctx.source)
        return
    tick = 0
    while not ctx.stopping:
        if not await _wait_until_playable(ctx):
            return
        request = ctx.frames.pending_spatial_refresh()
        if request is not None:
            await _refresh_spatial_once(ctx, request)
            continue
        tick += 1
        await perceive_hud_once(ctx, tick)
        if ctx.stopping:
            return
        capture_task = asyncio.create_task(perceive_once(ctx, tick))
        refresh_task = asyncio.create_task(ctx.frames.wait_for_spatial_request())
        stop_task = asyncio.create_task(ctx.stop.wait())
        try:
            done, _pending = await asyncio.wait(
                {capture_task, refresh_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done and capture_task not in done:
                capture_task.cancel()
                await asyncio.gather(capture_task, return_exceptions=True)
                return
            if refresh_task in done and capture_task not in done:
                capture_task.cancel()
                await asyncio.gather(capture_task, return_exceptions=True)
                log.info("background_perception_preempted", frame_tick=tick)
                await _refresh_spatial_once(ctx, refresh_task.result())
                tick -= 1  # A canceled frame was never published.
                continue
            await capture_task
        finally:
            refresh_task.cancel()
            stop_task.cancel()
            await asyncio.gather(refresh_task, stop_task, return_exceptions=True)
        if ctx.max_iterations is not None and tick >= ctx.max_iterations:
            ctx.request_stop("iterations_exhausted")
            return
        if ctx.frames.pending_spatial_refresh() is None:
            await ctx.frames.wait_for_due(config.perceive_interval)


def _view_is_recent(ctx: LoopContext, capture: StreamCapture) -> bool:
    """Whether the last published view is of this camera position and still recent."""
    latest = ctx.frames.latest()
    if latest is None or latest.spatial_captured_at is None or not latest.spatial_valid:
        return False
    if ctx.ledger is not None and latest.camera_revision != ctx.ledger.camera_revision:
        return False
    return capture.pixels.captured_at - latest.spatial_captured_at < _VIEW_SERVES_SECONDS


async def _stream_perceive_loop(ctx: LoopContext, source: GameSource) -> None:
    """Latest-frame lanes: capture never waits for OCR or detector inference."""
    tick = 0
    next_capture = time.monotonic()
    next_detection = next_capture
    next_hud = next_capture
    capture_task: asyncio.Task[StreamCapture] | None = None
    detect_task: asyncio.Task[RawSpatial | None] | None = None
    hud_task: asyncio.Task[Sighting | None] | None = None
    pending_detection: StreamCapture | None = None
    pending_hud: StreamCapture | None = None
    refresh_task: asyncio.Task[asyncio.Future[SpatialRefresh]] | None = None
    stop_task = asyncio.create_task(ctx.stop.wait())
    try:
        if not await _wait_until_playable(ctx):
            return
        while not ctx.stopping:
            now = time.monotonic()
            if capture_task is None and now >= next_capture:
                capture_task = asyncio.create_task(source.capture_stream())
                next_capture = max(
                    next_capture + config.perceive_interval, now + config.perceive_interval
                )
            if refresh_task is None:
                refresh_task = asyncio.create_task(ctx.frames.wait_for_spatial_request())
            active: set[asyncio.Task[object]] = {stop_task, refresh_task}
            for task in (capture_task, detect_task, hud_task):
                if task is not None:
                    active.add(task)
            done, _ = await asyncio.wait(
                active,
                timeout=(
                    None if capture_task is not None else max(0.0, next_capture - time.monotonic())
                ),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done:
                return
            if refresh_task in done:
                request = refresh_task.result()
                refresh_task = None
                await _refresh_spatial_once(ctx, request)
                continue
            if detect_task is not None and detect_task in done:
                raw = detect_task.result()
                detect_task = None
                if raw is not None:
                    sighting = await source.integrate_spatial(raw)
                    if sighting is not None:
                        _publish_spatial(ctx, sighting.frame.tick, sighting)
            if hud_task is not None and hud_task in done:
                sighting = hud_task.result()
                hud_task = None
                if sighting is not None:
                    _publish_hud(ctx, sighting.frame.tick, sighting)
            if capture_task is not None and capture_task in done:
                capture = capture_task.result()
                capture_task = None
                tick += 1
                if not ctx.control.ai_plays and not game_in_front():
                    continue  # The player has another window over the game.
                ctx.watch.observe(capture.pixels.pixels(), capture.pixels.captured_at)
                if ctx.max_iterations is not None and tick >= ctx.max_iterations:
                    ctx.request_stop("iterations_exhausted")
                if capture.pixels.captured_at >= next_detection:
                    pending_detection = capture
                    next_detection = capture.pixels.captured_at + _DETECTION_INTERVAL
                if capture.pixels.captured_at >= next_hud:
                    pending_hud = capture
                    next_hud = capture.pixels.captured_at + _HUD_INTERVAL
            if ctx.frames.background_allowed():
                # Not during an action: it moves the camera, which threw away a third of
                # the passes, and its own refreshes waited for them to finish.
                if (
                    detect_task is None
                    and pending_detection is not None
                    and not ctx.input_lock.locked()
                    and not _view_is_recent(ctx, pending_detection)
                ):
                    detect_task = asyncio.create_task(
                        source.detect_stream(pending_detection, pending_detection.capture_id)
                    )
                    pending_detection = None
                if hud_task is None and pending_hud is not None:
                    hud_task = asyncio.create_task(
                        source.read_stream_hud(pending_hud, pending_hud.capture_id)
                    )
                    pending_hud = None
    finally:
        tasks: list[asyncio.Task[object]] = []
        for task in (capture_task, hud_task, refresh_task, stop_task):
            if task is not None:
                task.cancel()
                tasks.append(task)
        for task in tasks:
            await asyncio.gather(task, return_exceptions=True)
        # Detector work may be running inside a thread. Cancelling its coroutine
        # would release our capacity while that inference kept running unseen.
        if detect_task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(detect_task), timeout=_DETECT_DRAIN_TIMEOUT)
            except TimeoutError:
                log.error("detector_shutdown_drain_timed_out", seconds=_DETECT_DRAIN_TIMEOUT)
                detect_task.cancel()
                await asyncio.gather(detect_task, return_exceptions=True)
            except Exception as exc:
                log.warning("detector_shutdown_failed", error=repr(exc))


# Owners that rule out a building being ours. Buildings are almost never classified
# "own": live, a finished lumber camp read own in 0 of 332 frames, so it was never
# confirmed and its purchase expired.
_FOREIGN_OWNERS = frozenset({"ally", "enemy"})


def _possibly_ours(
    entities: Iterable[object], ownership: Mapping[str, tuple[Owner, float]]
) -> frozenset[tuple[str, str]]:
    """IDs and classes of entities not classified as another player's."""
    found: set[tuple[str, str]] = set()
    for entity in entities:
        attrs = extract_attrs(entity)
        owner = ownership.get(attrs.entity_id)
        if owner is None or owner[0].value not in _FOREIGN_OWNERS:
            found.add((attrs.entity_id, attrs.class_name))
    return frozenset(found)


async def _refresh_spatial_once(ctx: LoopContext, request: asyncio.Future[SpatialRefresh]) -> None:
    """Service an input-triggered capture before starting another full OCR pass."""
    timings = TickTimings()
    try:
        skip_selection = ctx.frames.skip_selection(request)
        if skip_selection:
            refresh = await ctx.source.capture_spatial(timings, skip_selection=True)
        else:
            refresh = await ctx.source.capture_spatial(
                timings, selection_only=ctx.frames.selection_only(request)
            )
        if refresh.spatial_valid and refresh.sighting is not None:
            _publish_spatial(ctx, refresh.sighting.frame.tick, refresh.sighting)
        elif (
            refresh.spatial_valid
            and refresh.entities is not None
            and snapshot_entities(get_detected_entities()) != refresh.entities
        ):
            set_detected_entities(refresh.entities)
            set_ground_frame(refresh.screenshot)
        if refresh.spatial_valid and refresh.hud_readings and refresh.sighting is None:
            sync_world_state(
                ctx.memory,
                ctx.goal_manager,
                refresh.hud_readings,
                captured_at=refresh.captured_at,
                input_revision=refresh.input_revision,
            )
            if ctx.ledger is not None:
                save_action_evidence(ctx, refresh.screenshot)
        if ctx.ledger is not None and not skip_selection:  # It didn't read the selection.
            ctx.ledger.selected_unit = refresh.selected_unit
            ctx.ledger.selected_job = refresh.selected_job
            ctx.ledger.selected_name = refresh.selected_name
            ctx.ledger.selected_at_revision = refresh.input_revision
        ctx.frames.complete_spatial_refresh(request, refresh)
    finally:
        log.info(
            "spatial_refresh_latency",
            total_ms=round(timings.total_ms),
            **{f"{name}_ms": round(value) for name, value in timings.phases.items()},
        )


# Minimap pixels at 1920x1080 an attack covers at least: one unit covers about eight.
_RAID_AREA = 24


def _raiders(frame: Perception) -> PlayerGroup | None:
    """The enemies that stand at the base on this frame's minimap."""
    if frame.minimap is None or not frame.width:
        return None
    return raid(frame.minimap, _RAID_AREA * scale_for(frame.width, frame.height) ** 2)


def _watch_minimap(ctx: LoopContext, frame: Perception) -> None:
    """Look for enemies at the base, and on their way to it, with every resource reading.

    Those come every 0.35 s, a look with the detector every 2 s, and up to 16 s apart
    while the agent is busy.
    """
    ledger = ctx.ledger
    if ledger is None or frame.minimap is None or not frame.width:
        return
    if raiders := _raiders(frame):
        if not ctx.memory.game_state.under_attack:
            log.info("raid_on_minimap", color=raiders.color, area=raiders.area)
        ctx.memory.game_state.under_attack = True
        ledger.threat = Threat(raiders.point, frame.captured_at)
    area = _RAID_AREA * scale_for(frame.width, frame.height) ** 2
    if troop := ledger.base_watch.troop_comes(frame.captured_at, frame.minimap, area):
        log.info("enemy_troop_near", color=troop.color, area=troop.area, point=troop.point)


def _check_alarm(
    ctx: LoopContext, frame: Perception, entities: list[EntitySnapshot], sighting: Sighting
) -> bool:
    """Look for enemies at the base, in the view and on the minimap, and note where."""
    enemies = _raiders(frame)
    if not ctx.control.ai_plays:
        entities = []  # The player may be looking at an enemy's base: only the minimap tells.
    attacked = _base_attacked(ctx, frame)
    alarm = ctx.goal_manager.check_alarm(
        entities,
        sighting.ownership,
        raid=enemies is not None or attacked,
        reason=ctx.ledger.base_watch.reason if attacked and ctx.ledger is not None else "",
        military=soldiers_now(),
    )
    if ctx.ledger is None:
        return alarm
    if enemies is not None:
        ctx.ledger.threat = Threat(enemies.point, frame.captured_at)
    elif seen := ctx.goal_manager.threats:
        points = [a.center for e in entities if (a := extract_attrs(e)).entity_id in seen]
        # The middle one, not the average: that may lie between two groups.
        x, y = sorted(points)[len(points) // 2]
        ctx.ledger.threat = Threat(
            (round(x), round(y)), frame.captured_at, frame.input_revision
        )
    elif attacked:
        _note_attacked_place(ctx, frame)
    return alarm


def _base_attacked(ctx: LoopContext, frame: Perception) -> bool:
    """Whether dying villagers or the game's own warning show an attack on the base."""
    ledger = ctx.ledger
    if ledger is None:
        return False
    sent = ledger.last_attack.at if ledger.last_attack is not None else None
    return ledger.base_watch.look(frame.captured_at, _groups_now(ctx, frame), sent)


def _groups_now(ctx: LoopContext, frame: Perception) -> tuple[PlayerGroup, ...]:
    if frame.minimap is not None:
        return frame.minimap
    reading = ctx.ledger.minimap if ctx.ledger is not None else None
    return () if reading is None else reading.groups


def _note_attacked_place(ctx: LoopContext, frame: Perception) -> None:
    """Send the soldiers to the enemy near the base, or home when none shows."""
    groups = _groups_now(ctx, frame)
    place = near_base(groups) or own_base(groups)
    if ctx.ledger is not None and place is not None:
        ctx.ledger.threat = Threat(place.point, frame.captured_at)


async def perceive_hud_once(ctx: LoopContext, tick: int) -> None:
    """Publish known economy facts without granting any spatial click authority."""
    timings = TickTimings()
    sighting = await ctx.source.capture_hud(tick, timings)
    if sighting is None:
        return
    _publish_hud(ctx, tick, sighting)


def _publish_hud(ctx: LoopContext, tick: int, sighting: Sighting) -> None:
    frame = sighting.frame
    if ctx.ledger is not None and frame.economic_revision != ctx.ledger.economic_revision:
        return
    if ctx.ledger is not None and frame.minimap is not None:
        ctx.ledger.observe_minimap(frame.minimap, frame.captured_at)
    if not frame.hud_readings:
        return
    if not sync_world_state(
        ctx.memory,
        ctx.goal_manager,
        frame.hud_readings,
        captured_at=frame.hud_read_at,
        input_revision=frame.input_revision,
    ):
        return
    _observe_opening(ctx, frame)
    ctx.goal_manager.evaluate_progress(ctx.memory.game_state, tick, frozenset(frame.hud_readings))
    ledger = ctx.ledger
    # Without waiting for the detector, which takes seconds here: villagers are dying.
    if _base_attacked(ctx, frame):
        ctx.memory.game_state.under_attack = True
        _note_attacked_place(ctx, frame)
    _watch_minimap(ctx, frame)
    world = (
        ledger_policy_state(ledger, captured_at=frame.captured_at)
        if ledger is not None
        else from_game_state(
            ctx.memory.game_state,
            captured_at=frame.captured_at,
            known_resources=ctx.goal_manager.observed_resource_fields,
        )
    )
    ctx.frames.put_hud(
        replace(
            frame,
            world=replace(world, captured_at=frame.captured_at, spatial_valid=False),
            alarm=ctx.memory.game_state.under_attack,
        )
    )
    log.info("hud_observation_published", frame_tick=tick, age_ms=round(frame.age_ms))


async def _wait_until_playable(ctx: LoopContext) -> bool:
    """Block until the window is focused. False means the run is over.

    Retries are not billed as frames: an unplayable window is not a turn. While the
    player's hand is on the mouse, or he plays, the game isn't pulled to the front:
    waiting for him is no failure either.
    """
    failures = 0
    while not ctx.stopping:
        if not is_game_running():
            log.error("game_not_found", message="AoE2 window not found")
            ctx.request_stop("game_not_found")
            return False
        if not ctx.control.may_take_front and not game_in_front():
            await asyncio.sleep(_HAND_POLL_SECONDS)
            continue
        if ensure_game_focused():
            return True
        failures += 1
        if failures >= _MAX_FOCUS_FAILURES:
            log.error("focus_lost_giving_up", failures=failures)
            ctx.request_stop("lost_focus")
            return False
        log.warning("could_not_focus_game", failures=failures)
        await asyncio.sleep(_FOCUS_RETRY_DELAY)
    return False


async def perceive_once(ctx: LoopContext, tick: int) -> None:
    """One pass: capture, sync the state it feeds, publish the frame."""
    with ctx.latency.tick(PERCEIVE_LOOP, tick) as timings:
        sighting = await ctx.source.capture(tick, timings)
        _publish_spatial(ctx, tick, sighting)


def _observe_opening(ctx: LoopContext, frame: Perception) -> None:
    """Measure the opening by what the bar says; nothing while the match stands still."""
    if ctx.ledger is not None and not ctx.watch.held:
        ctx.opening.observe(frame.hud_readings, ctx.ledger)


def publish_spatial(ctx: LoopContext, tick: int, sighting: Sighting) -> None:
    """For a look taken before the clocks run (the opening's)."""
    _publish_spatial(ctx, tick, sighting)


def _publish_spatial(ctx: LoopContext, tick: int, sighting: Sighting) -> None:
    frame = sighting.frame
    ledger = ctx.ledger
    if not frame.spatial_valid or (
        ledger is not None and frame.camera_revision != ledger.camera_revision
    ):
        log.info(
            "perception_discarded",
            frame_tick=frame.tick,
            camera_revision=frame.camera_revision,
            current_camera_revision=ledger.camera_revision if ledger is not None else None,
        )
        ctx.frames.request_now()
        return
    latest_hud = ctx.frames.latest()
    newer_hud = bool(frame.hud_readings) and (
        latest_hud is None
        or latest_hud.hud_captured_at is None
        or frame.hud_read_at >= latest_hud.hud_captured_at
    )
    if newer_hud and sync_world_state(
        ctx.memory,
        ctx.goal_manager,
        frame.hud_readings,
        captured_at=frame.hud_read_at,
        input_revision=frame.input_revision,
    ):
        _observe_opening(ctx, frame)
        ctx.goal_manager.evaluate_progress(
            ctx.memory.game_state, tick, frozenset(frame.hud_readings)
        )
    if ledger is not None:
        save_action_evidence(ctx, frame.screenshot)
        ledger.spatial_valid = True
        if frame.minimap is not None:
            ledger.observe_minimap(frame.minimap, frame.captured_at)
    entities = list(frame.entities)
    alarm = _check_alarm(ctx, frame, entities, sighting)
    ctx.memory.game_state.under_attack = alarm
    visible_classes = frozenset(extract_attrs(entity).class_name for entity in entities)
    owned_entities = frozenset(
        (attrs.entity_id, attrs.class_name)
        for entity in entities
        if (attrs := extract_attrs(entity)).entity_id in sighting.ownership
        and sighting.ownership[attrs.entity_id][0].value == "own"
    )
    record_observed_buildings(_possibly_ours(entities, sighting.ownership))
    ctx.memory.game_state.buildings_seen = confirmed_buildings()
    latest = ctx.frames.latest()
    world = (
        ledger_policy_state(
            ledger,
            captured_at=(latest.hud_captured_at or frame.captured_at)
            if latest is not None
            else frame.captured_at,
        )
        if ledger is not None
        else from_game_state(
            ctx.memory.game_state,
            captured_at=frame.captured_at,
            known_resources=ctx.goal_manager.observed_resource_fields,
        )
    )
    world = replace(
        world,
        idle_count=ctx.memory.game_state.idle_count,
        idle_streak=ctx.memory.game_state.idle_streak,
        visible_classes=visible_classes,
        own_army_present=bool(frozenset(cls for _, cls in owned_entities) & THREAT_CLASSES),
        spatial_valid=True,
    )
    ownership = tuple(
        (entity_id, str(owner), confidence)
        for entity_id, (owner, confidence) in sighting.ownership.items()
    )
    set_detected_entities(frame.entities)
    set_ground_frame(frame.screenshot, frozenset(
        entity_id for entity_id, (owner, _) in sighting.ownership.items() if owner.value == "enemy"
    ))
    ctx.frames.put_spatial(replace(frame, alarm=alarm, world=world, ownership=ownership))


def _age_now(bar: str, memory: AgentMemory) -> str:
    """The age from the resource bar, else a later one from our row in the score panel.

    The bar names the next age from the moment its research starts. The panel shows only
    ages that were reached, but is read every 20 s.
    """
    if bar and not age_up_too_recent(bar):
        return bar
    who = roster.current()
    own = who.own if who is not None else None
    return own.age if own is not None and own.age and memory.later_age(own.age) else ""


def sync_world_state(
    memory: AgentMemory,
    goal_manager: GoalManager,
    hud_readings: ResourceReadings,
    *,
    captured_at: float,
    input_revision: int | None = None,
) -> bool:
    """State upkeep from one HUD reading. The perceive loop is its only caller.

    NOT in update_from_observations, which fires more than once per frame: the
    idle streak, buildings-seen and the build gates need one write per reading.
    `captured_at` is when the reading's capture was taken: a reading that jumped
    must hold steady over captures, not over slow OCR, before it is let in.
    False means the reading was older than the one already applied and was dropped.
    """
    if hud_reading_superseded(input_revision):
        log.info("hud_reading_superseded", input_revision=input_revision)
        return False
    memory.resource_filter, held_back = memory.resource_filter.admit(hud_readings, captured_at)
    readings = {name: value for name, value in hud_readings.items() if name not in held_back}
    if held_back:
        log.info(
            "hud_reading_held",
            held={name: hud_readings.get(name) for name in sorted(held_back)},
            kept={name: memory.game_state.resources.get(name) for name in sorted(held_back)},
        )
    age = _age_now(readings.pop("age", ""), memory)
    if age:
        readings["age"] = age
    goal_manager.update_resource_readings(readings, memory)
    game_state = memory.game_state
    game_state.idle_streak = (game_state.idle_streak + 1) if game_state.idle_present else 0
    observe_hud(
        game_state.population,
        game_state.population_cap,
        game_state.resources,
        idle_present=game_state.idle_present,
        idle_count=game_state.idle_count,
        known_resources=goal_manager.observed_resource_fields,
        population_known=goal_manager.observed_population,
        input_revision=input_revision,
        villagers=hud_readings.get("villagers"),
        worker_counts={
            kind: value
            for kind in ("food", "wood", "gold", "stone")
            if isinstance(value := readings.get(f"{kind}_workers"), int)
        },
    )
    observe_age(
        age or None,
        input_revision=input_revision,
    )
    game_state.buildings_seen = confirmed_buildings()
    game_state.research_paid = paid_research()
    game_state.enemies = minimap_enemies()
    game_state.units_bought = units_bought()
    game_state.villagers_ordered = villagers_ordered()
    return True


def save_action_evidence(ctx: LoopContext, screenshot: bytes) -> None:
    """Keep the observation behind a failure/uncertainty with its operation ID."""
    ledger = ctx.ledger
    if not screenshot or ledger is None:
        return
    for outcome in ledger.outcomes:
        if outcome.status not in {"failed", "uncertain"}:
            continue
        if outcome.operation_id in ledger.outcome_screenshots:
            continue
        path = (
            Path(config.log_dir)
            / "action_screenshots"
            / (f"action_{outcome.operation_id}_{outcome.status}.jpg")
        )
        if ctx.writer is not None:
            if not ctx.writer.submit(path, screenshot, operation_evidence=True):
                continue
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_screenshot(screenshot, str(path))
        ledger.outcome_screenshots[outcome.operation_id] = str(path)
        log.info(
            "action_evidence_queued" if ctx.writer is not None else "action_evidence_saved",
            action_id=outcome.operation_id,
            status=outcome.status,
            screenshot=str(path),
        )


__all__ = ["perceive_loop", "perceive_once", "publish_spatial", "save_action_evidence", "sync_world_state"]
