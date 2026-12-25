"""The first seconds of a match: keys pressed without looking, then one look, then every
starting villager told what to do and what to do after that.

Live, the first key came 2.2 s after the agent began, and the three starting villagers
all built the first house and then stood: nobody brought food until 25 s, the Town Center
waited, and villagers crowded on the first sheep could not be clicked for the mill.

The keys need no look: a match that has just begun always has the Town Center, the scout,
200 food and idle villagers. Before every input the player's hand and take-over are
checked, as everywhere else.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import structlog

from .entity_snapshot import snapshot_entities
from .executor import (
    BUILDER_GROUPS,
    opening_builder,
    opening_click,
    opening_cursor_home,
    opening_gather_points,
    opening_place_house,
    opening_press,
    opening_scroll,
    opening_villager_orders,
)
from .hud_layout import HudLayout, hud_layout_for
from .loops.perceive import publish_spatial, sync_world_state
from .match_start import GAME_EYES, population_of
from .match_watch import read_reason
from .policy.catalog import BY_ID
from .targeting import click_point, gather_target
from .turn_phases import INITIAL_ZOOM_CLICKS
from .turn_timing import TickTimings
from .window import ensure_game_focused, game_in_front, get_game_window_rect
from .window_link import stop_if_closed

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from .entity_snapshot import EntitySnapshot
    from .loops.context import LoopContext
    from .loops.source import Sighting
    from .match_start import MatchStart
    from .resource_ocr import ResourceReadings

log = structlog.stdlib.get_logger()

# The game draws what the last key changed, and the zoom, within this.
_VIEW_SETTLE_SECONDS = 0.15
# An order given takes the villager off the idle list at the game's next turn.
_ORDER_SETTLE_SECONDS = 0.25
_PANEL_SECONDS = 0.2
# The player's hand on the mouse is waited for this long; then the opening is left.
_TOUCH_WAIT_SECONDS = 10.0
_VILLAGER_COST = 50
_MOST_QUEUED = 6
_HOUSE_ROOM = 5
_HOUSE_BUILDERS = 2
_MIN_VILLAGER_CONFIDENCE = 0.5
# Animals that are food on the hoof: eaten before the berries, which keep.
_HERD = frozenset({"sheep", "goose", "goat", "cow", "buffalo", "turkey"})
# The "!" the game shows over an idle villager reads as a villager too: a less sure box
# right above a surer one, within these distances at 1920 wide.
_MARKER_BESIDE = 20
_MARKER_ABOVE = 90
_PAUSE_POLL_SECONDS = 0.3
_PAUSE_PATIENCE_SECONDS = 1800.0


@dataclass(slots=True)
class OpeningResult:
    """What the opening got done, for the steps the caller would otherwise do."""

    zoomed: bool = False  # The zoom and the scout were seen to.
    villagers_queued: int = 0
    house: bool = False
    builders: int = 0
    stopped: str = ""  # Why it was cut short.


class _Cut(Exception):
    """The opening may not go on."""


def villagers_to_queue(food: int, population: int, cap: int) -> int:
    """As many as the food pays for, no more than the first house will make room for."""
    count = min(food // _VILLAGER_COST, _MOST_QUEUED)
    if cap > 0:
        count = min(count, cap + _HOUSE_ROOM - population)
    return max(count, 0)


def house_needed(population: int, cap: int, queued: int) -> bool:
    """Whether the queued villagers don't fit, or fill the town: never for the Huns."""
    return cap - population < queued + 1


async def _guard(ctx: LoopContext) -> None:
    """Raise when no input may go to the game: the window closed, the player plays or
    wants to, or another window is in front."""
    if stop_if_closed(ctx):
        raise _Cut("stopping")
    control = ctx.control
    until = time.monotonic() + _TOUCH_WAIT_SECONDS
    while True:
        if control.wanted != "ai" or (ctx.ledger is not None and ctx.ledger.player_plays):
            raise _Cut("player")
        if not control.touching:
            break
        if time.monotonic() >= until:
            raise _Cut("player_touches")
        await asyncio.sleep(0.05)
    if not game_in_front() and not (control.may_take_front and ensure_game_focused()):
        raise _Cut("not_in_front")


async def _press(
    ctx: LoopContext, key: str, modifiers: tuple[str, ...] = (), *, intent: str, **notes: object
) -> None:
    await _guard(ctx)
    if not await opening_press(key, modifiers, intent=intent, **notes):
        raise _Cut("input_refused")


async def _click(
    ctx: LoopContext, point: tuple[int, int], intent: str, *, order: bool = False,
    shift: bool = False,
) -> None:
    await _guard(ctx)
    if not await opening_click(point, intent, order=order, shift=shift):
        raise _Cut("input_refused")


async def _keys(
    ctx: LoopContext, queued: int, result: OpeningResult, *, note: bool = True
) -> None:
    """Villagers, scout and zoom: nothing here depends on where anything stands."""
    await _press(ctx, "h", intent="Select the Town Center")
    ctx.opening.milestone("first_key")
    # Noted before the first press, which makes the resources just read stale.
    if note:
        opening_villager_orders(queued)
    for _ in range(queued):
        await _press(ctx, "q", intent="Train a villager", economic_input=True)
    result.villagers_queued = queued
    if queued:
        ctx.opening.milestone("villagers_queued")
    await _press(ctx, ",", intent="Select the scout")
    # Its command panel has to be there: the key was lost 12 ms after the selection, and the
    # scout stood beside the town for eight minutes, with berries and forest unseen.
    await asyncio.sleep(_PANEL_SECONDS)
    await _press(ctx, "g", intent="Scout by itself")
    ctx.opening.milestone("scout_scouting")
    # Zooming in is relative, and an earlier run or the player may have zoomed.
    await _press(ctx, "backspace", ("ctrl",), intent="Reset the zoom")
    await _guard(ctx)
    if not await opening_scroll(INITIAL_ZOOM_CLICKS, "Zoom in for better object detection"):
        raise _Cut("input_refused")
    result.zoomed = True
    await _press(ctx, "h", intent="Back to the Town Center")


async def _look_once(ctx: LoopContext) -> Sighting | None:
    """One detector pass over the view of the Town Center, published like any other."""
    for _attempt in range(2):
        refresh = await ctx.source.capture_spatial(TickTimings(), skip_selection=True)
        if refresh.spatial_valid and refresh.sighting is not None:
            publish_spatial(ctx, refresh.sighting.frame.tick, refresh.sighting)
            return refresh.sighting
        await asyncio.sleep(0.05)
    return None


def _villagers(
    scene: tuple[EntitySnapshot, ...], near: tuple[float, float]
) -> list[tuple[int, int]]:
    """Where to click each villager in view, the farthest from `near` first: they build,
    and whoever is closest to the food goes to it."""
    layout = _layout()
    rect = get_game_window_rect()
    unit = (rect[2] if rect else 1920) / 1920
    surest_first = sorted(
        (e for e in scene if e.class_name == "villager" and e.confidence >= _MIN_VILLAGER_CONFIDENCE),
        key=lambda entity: entity.confidence,
        reverse=True,
    )
    kept: list[EntitySnapshot] = []
    points: list[tuple[bool, float, tuple[int, int]]] = []
    for entity in surest_first:
        x, y = entity.center
        if any(
            abs(x - other.center[0]) < _MARKER_BESIDE * unit
            and -12 * unit < other.center[1] - y < _MARKER_ABOVE * unit
            for other in kept
        ):
            continue  # The marker over a villager, or one boxed twice.
        kept.append(entity)
        if (found := click_point(entity, scene, layout)) is not None:
            points.append((found.clear, math.dist(found.point, near), found.point))
    return [point for _, _, point in sorted(points, reverse=True)]


def _layout() -> HudLayout:
    rect = get_game_window_rect()
    return hud_layout_for(*((rect[2], rect[3]) if rect else (1920, 1080)))


def _food_target(
    scene: tuple[EntitySnapshot, ...], origin: tuple[float, float]
) -> tuple[str, tuple[int, int]] | None:
    """Where a new villager should work: a sheep, else berries, else wood."""
    layout = _layout()
    herd = [entity for entity in scene if entity.class_name in _HERD]
    for kind, entities, name in (("food", herd, "food"), ("food", scene, "food"), ("wood", scene, "wood")):
        if (target := gather_target(list(entities), kind, origin, layout)) is not None:
            return name, target.point
    return None


def _home(scene: tuple[EntitySnapshot, ...], width: int, height: int) -> tuple[float, float]:
    """The Town Center, which `h` put in the middle of the view."""
    middle = (width / 2, height / 2)
    centres = [entity.center for entity in scene if entity.class_name == "town_center"]
    return min(centres, key=lambda centre: math.dist(centre, middle), default=middle)


async def _build_house(
    ctx: LoopContext, builders: list[tuple[int, int]], food: tuple[int, int] | None,
    result: OpeningResult,
) -> None:
    """A house, ordered with the food queued behind it, so nobody stands when it's done.

    Builders picked one by one are put on a control group each: a later mill or camp
    selects them by key, where a click missed villagers crowded on a sheep.
    """
    # A later house or mill selects these by key.
    groups = BUILDER_GROUPS[: len(builders)]
    if builders:
        # Last first, so that the first is left selected for the other to join.
        for point, group in zip(reversed(builders), reversed(groups), strict=True):
            await _click(ctx, point, "Select a builder")
            await _press(
                ctx, group, ("ctrl",), intent="Keep the builder", own_group=True, opens_menu=True
            )
        for point in builders[1:]:
            await _click(ctx, point, "Add the other builder", shift=True)
    else:
        await _press(ctx, ".", ("shift",), intent="Select all idle villagers", keeps_view=True)
    await _press(ctx, "q", intent="Economic buildings", opens_menu=True)
    await _press(ctx, BY_ID["build_house"].key, intent="House", opens_menu=True)
    await _guard(ctx)
    placed = await opening_place_house("The first house")
    if placed.success:
        result.house = True
        result.builders = len(builders)
        for group in groups:
            opening_builder(group)
    else:
        log.warning("opening_house_not_placed", detail=placed.detail)
    if food is None:
        return
    if not placed.success:
        # A first click without Shift puts away a house still on the cursor.
        await _click(ctx, food, "Put the house away and work", order=True)
    await _click(ctx, food, "Then to the food", order=True, shift=placed.success)


async def _orders(
    ctx: LoopContext, start: MatchStart, sighting: Sighting, result: OpeningResult
) -> None:
    """Every starting villager to work, the Town Center's gather point after them."""
    frame = sighting.frame
    scene = snapshot_entities(list(frame.entities))
    home = _home(scene, frame.width, frame.height)
    found = _food_target(scene, home)
    target = None if found is None else found[1]
    readings = start.readings
    idle = readings.get("idle_count") or readings.get("villagers") or 3
    population, cap = _population(readings)
    if house_needed(population, cap, result.villagers_queued):
        clickable = _villagers(scene, target or (int(home[0]), int(home[1])))
        count = min(_HOUSE_BUILDERS, idle - 1, len(clickable))
        builders = clickable[: max(count, 0)]
        await _build_house(ctx, builders, target, result)
        remaining = idle - len(builders) if builders else 0
    else:
        remaining = idle
    if target is None:
        log.warning("opening_no_food_or_wood_in_view")
        return
    if remaining > 0:
        # The builders just ordered must be off the idle list, or this takes them back.
        await asyncio.sleep(_ORDER_SETTLE_SECONDS)
        await _press(ctx, ".", ("shift",), intent="Select all idle villagers", keeps_view=True)
        await _click(ctx, target, "To the food", order=True)
    ctx.opening.orders_given = True
    await _press(ctx, "h", intent="Select the Town Center")
    await _click(ctx, target, "New villagers to the food", order=True)
    opening_gather_points(found[0])  # pyright: ignore[reportArgumentType]


def _population(readings: ResourceReadings) -> tuple[int, int]:
    return population_of(readings) or (4, 5)


async def _why_ignored() -> str:
    """What the screen says when the game took no key."""
    frame, _taken = await GAME_EYES.full()
    return await asyncio.to_thread(read_reason, frame)


async def _press_what_was_missed(
    ctx: LoopContext, start: MatchStart, sighting: Sighting, queued: int, result: OpeningResult
) -> bool:
    """Press again if no food was spent: the game takes no order while paused, and can
    miss keys as it opens. What it did take has spent the food, so no villager is trained
    twice. Whether keys were sent: the view then has to be looked at again."""
    before = start.readings.get("food")
    after = sighting.frame.hud_readings.get("food")
    if not queued or not isinstance(before, int) or not isinstance(after, int):
        return False
    if after <= before - _VILLAGER_COST:
        return False
    log.warning("opening_keys_lost", food_before=before, food_after=after)
    paused = False
    until = time.monotonic() + _PAUSE_PATIENCE_SECONDS
    while await _why_ignored() == "paused":
        paused = True
        if stop_if_closed(ctx) or ctx.control.wanted != "ai" or time.monotonic() >= until:
            break  # `_guard` says which.
        await asyncio.sleep(_PAUSE_POLL_SECONDS)
    if paused:
        await _keys(ctx, queued, result, note=False)
    else:
        await _press(ctx, "h", intent="Select the Town Center again")
        for _ in range(queued):
            await _press(ctx, "q", intent="Train a villager", economic_input=True)
    await asyncio.sleep(_VIEW_SETTLE_SECONDS)
    return True


async def _read_bar() -> ResourceReadings:
    frame, _taken = await GAME_EYES.full()
    return await GAME_EYES.read(frame)


async def _confirm(ctx: LoopContext) -> None:
    """Read the bar once the orders are taken: it settles the house's payment and shows
    that nobody is idle, without waiting for the clocks to start."""
    assert ctx.ledger is not None
    ctx.opening.note_placements(ctx.ledger)
    await asyncio.sleep(_ORDER_SETTLE_SECONDS)
    revision, taken = ctx.ledger.input_revision, time.monotonic()
    readings = await _read_bar()
    if readings and sync_world_state(
        ctx.memory, ctx.goal_manager, readings, captured_at=taken, input_revision=revision
    ):
        ctx.opening.observe(readings, ctx.ledger)


async def play_opening(
    ctx: LoopContext,
    start: MatchStart,
    detector_ready: Callable[[], Awaitable[None]] | None = None,
) -> OpeningResult:
    """Play the first seconds of the match `start` found; see the module docstring."""
    result = OpeningResult()
    ledger = ctx.ledger
    assert ledger is not None  # The game loop always has one.
    readings: dict[str, object] = dict(start.readings)
    readings.setdefault("age", "Dark Age")
    sync_world_state(
        ctx.memory, ctx.goal_manager, readings,  # pyright: ignore[reportArgumentType]
        captured_at=start.signal_at, input_revision=ledger.input_revision,
    )
    ctx.opening.start(start.signal_at, start.readings.get("villagers"), ledger.input_revision)
    population, cap = _population(start.readings)
    queued = villagers_to_queue(start.readings.get("food") or 0, population, cap)
    try:
        async with ctx.input_lock:
            await _guard(ctx)
            opening_cursor_home()
            await _keys(ctx, queued, result)
            await asyncio.sleep(_VIEW_SETTLE_SECONDS)
            if detector_ready is not None:
                await detector_ready()
            sighting = await _look_once(ctx)
            if sighting is not None and await _press_what_was_missed(
                ctx, start, sighting, queued, result
            ):
                sighting = await _look_once(ctx)
            if sighting is None:
                log.warning("opening_no_look")
            else:
                await _orders(ctx, start, sighting, result)
            opening_cursor_home()
            await _confirm(ctx)
    except (_Cut, PermissionError) as cut:
        result.stopped = str(cut) or "player"
        if result.stopped == "player":
            # As the hand-over does: nothing more is sent, and `come_back` takes over later.
            ledger.player_plays = True
            ctx.control.who = "player"
        log.warning("opening_stopped", reason=result.stopped)
    log.info(
        "opening_played",
        seconds=round(time.monotonic() - start.signal_at, 2),
        villagers_queued=result.villagers_queued,
        house=result.house,
        builders=result.builders,
        stopped=result.stopped,
    )
    return result


__all__ = ["OpeningResult", "house_needed", "play_opening", "villagers_to_queue"]
