"""Action executor module for AoE2 LLM Agent.

Dispatches validated actions to per-type handler functions.
"""

import asyncio
import contextlib
import io
import math
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, NamedTuple, Self, cast

import numpy as np
import pyautogui
import structlog
from PIL import Image
from pydantic import BaseModel

from . import (
    action_clock,
    base_plan,
    build_planner,
    game_clock,
    hud_layout,
    map_keeper,
    roster,
    walls,
    world_map,
)
from .base_watch import BaseWatch
from .camera_motion import MOBILE_CLASSES
from .command_grid import CommandIcon, icon_box, icon_point, shows
from .config import config
from .detector_scale import REFERENCE_TC_WIDTH
from .entity_snapshot import (
    MAX_SPATIAL_AGE_SECONDS,
    STATIC_SPATIAL_AGE_SECONDS,
    Box,
    EntitySnapshot,
    snapshot_entities,
    snapshot_entity,
)
from .entity_utils import (
    CLASSES_BY_KIND,
    RESOURCE_KINDS,
    ResourceKind,
    nearest_center_of_classes,
)
from .far_sheep import FarSheep
from .farm_pace import FarmPace, farms_paid
from .farms import FarmWatch, empty_farms, with_known_farms
from .ground_search import Ground, free_spots, spread
from .ground_watch import GroundWatch
from .help_panel import NO_PANEL, ButtonHelp, Unread, button_point, read_help_panel
from .home_food import HomeFood, less_forest, town_center_in_the_middle
from .home_view import HomeView
from .hud_layout import REFERENCE_WIDTH, HudLayout, Rect, hud_layout_for
from .kept_selection import KeptPanel
from .minimap import (
    ResourcePlace,
    army_ground,
    far_dots,
    place_of,
    resource_places,
    view_centre_after,
)
from .models import Action, validate_action
from .placement_preview import PreviewKind, PreviewRegion, read_preview
from .players import (
    ENEMY_COLORS,
    AttackOrder,
    EnemyColor,
    EnemySighting,
    MinimapReading,
    PlayerGroup,
    Threat,
    enemy_sightings,
    own_base,
    raised_peaks,
    sighting_of,
)
from .policy.allocation import gatherable_kinds
from .policy.army import ArmyReading
from .policy.candidates import (
    GROUP_LEAST,
    GROUP_ORDERS,
    another_wanted,
    eligible,
    farms_in_a_row,
    houses_at_once,
    waiting_for_house,
)
from .policy.catalog import (
    BUILDINGS,
    BY_ID,
    DEFEND_BASE,
    ELITE_UNIQUE_UNIT,
    FEUDAL_BUILDINGS,
    RESEARCH,
    TRAINING_BANK_SHARE,
    TRAINING_BATCH_LIMIT,
    UNIQUE_UNIT,
    UNITS,
    ActionSpec,
    Cost,
    Resource,
    attack_action,
)
from .policy.civilization import (
    BASE_GAME,
    CIVILIZATION_NAMES,
    Civilization,
    UniqueUnit,
    civilization_named,
)
from .policy.crowd import BUILD_WALLS, FILL_FARMS, SEND_CROWD, CrowdKind, crowd_action
from .policy.gather import GATHER_POINTS, GatherPoints, military_buildings
from .policy.market import LOT, TRADE, further_trades
from .policy.opening import FETCH_SHEEP, HERD_SHEEP
from .policy.reading import (
    ALL_BACK_TO_WORK,
    CHECK_BUILDING,
    READ_ARMY,
    READ_UNIQUE_UNIT,
    elite_upgrade_unread,
)
from .policy.rebuild import REBUILD_ARMY
from .policy.state import PolicyState
from .policy.strike import STRIKE
from .portraits import portrait_at, portraits_shown
from .resource_ocr import names_something
from .select_all import SELECT_ALL_MODIFIERS, SelectAll, view_moved
from .spend_evidence import ResourceReading, ResourceTrace
from .targeting import ClickTarget, click_point, gather_target
from .turn_timing import elapsed_ms
from .villager_roles import IDLE, VillagerJob, infer_jobs, workers_of
from .window import (
    Platform,
    ensure_game_focused,
    game_in_front,
    game_platform,
    get_game_window_rect,
    get_input_scale,
    to_input_point,
)
from .wonder import WonderWatch

log = structlog.stdlib.get_logger()


def _now() -> float:
    """Monotonic seconds; one seam, so a test can advance the clock. Build-gate
    deadlines are wall clock because perception has its own cadence (Phase 3)."""
    return time.monotonic()


# Configure pyautogui for better game compatibility
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.01

# Module-level state (updated per-action batch)
_window_offset: tuple[int, int] = (0, 0)
# Frame pixels per input unit: 2 on a Retina Mac, where the mouse moves in points.
_input_scale: float = 1.0
_platform: Platform = "none"
# The catalog's modifiers mapped to the keys the Mac game binds (see GameProfile).
_modifier_map: dict[str, str] = {}
# The mouse button that gives units orders, from the game profile.
_command_button: Literal["left", "right"] = "right"
_detected_entities: list[dict] = []
# The detections from the capture before, to tell a walking villager from a working one.
_earlier_entities: list[dict[str, object]] = []
# The encoded frame those entities came from: placement reads unexplored ground from it.
_ground_frame: bytes = b""
_ground_luma: "tuple[bytes, _Luma] | None" = None  # The frame, decoded for `_explored`.
_rescan_fn: Callable[[], Awaitable[bool]] | None = None
_rescan_full_fn: Callable[[], Awaitable[bool]] | None = None
_selection_refresh_fn: Callable[[], Awaitable[bool]] | None = None
_placement_refresh_fn: Callable[[], Awaitable[bool]] | None = None
# A frame drawn after the given monotonic instant, as RGB pixels.
PreviewCapture = Callable[[float], Awaitable[np.ndarray]]
_preview_capture_fn: PreviewCapture | None = None
# The same with only a box of the frame captured, which is quicker; the rest may be black.
PartCapture = Callable[[float, tuple[int, int, int, int]], Awaitable[np.ndarray]]
_part_capture_fn: PartCapture | None = None
# Holds back background perception while a reading has the screen to itself.
BackgroundPause = Callable[[], AbstractContextManager[None]]
_background_pause_fn: BackgroundPause = contextlib.nullcontext


@dataclass
class ActionResult:
    """Result of executing a single action."""

    success: bool
    detail: str


# ---------------------------------------------------------------------------
# Entity cache management
# ---------------------------------------------------------------------------


def set_rescan_fn(fn: Callable[[], Awaitable[bool]]) -> None:
    """Set the rescan callback for mid-turn screenshot+detection."""
    global _rescan_fn
    _rescan_fn = fn


def set_rescan_full_fn(fn: Callable[[], Awaitable[bool]]) -> None:
    """Set the full detection callback for thorough SAHI scan."""
    global _rescan_full_fn
    _rescan_full_fn = fn


def set_selection_refresh_fn(fn: Callable[[], Awaitable[bool]]) -> None:
    """Set the quick post-input HUD and command-panel refresh callback."""
    global _selection_refresh_fn
    _selection_refresh_fn = fn


def set_placement_refresh_fn(fn: Callable[[], Awaitable[bool]]) -> None:
    """Set the pre-placement refresh: detection and the HUD, without the selection read."""
    global _placement_refresh_fn
    _placement_refresh_fn = fn


def set_preview_capture_fn(fn: PreviewCapture) -> None:
    """Set the capture that reads the game's placement preview after a cursor move."""
    global _preview_capture_fn
    _preview_capture_fn = fn


def set_part_capture_fn(fn: PartCapture) -> None:
    """Set the capture of one box of the frame."""
    global _part_capture_fn
    _part_capture_fn = fn


async def _capture_part(
    capture: PreviewCapture, after: float, box: tuple[int, int, int, int]
) -> np.ndarray:
    """A frame drawn after `after` that needs to be right only inside `box`."""
    if _part_capture_fn is None:
        return await capture(after)
    return await _part_capture_fn(after, box)


def set_background_pause_fn(fn: BackgroundPause) -> None:
    """Set the pause on background perception that the help-panel reading holds."""
    global _background_pause_fn
    _background_pause_fn = fn


def clear_refresh_callbacks() -> None:
    """Release per-game capture callbacks after all loops have stopped."""
    global _rescan_fn, _rescan_full_fn, _selection_refresh_fn, _placement_refresh_fn
    global _preview_capture_fn, _part_capture_fn, _background_pause_fn
    _rescan_fn = None
    _rescan_full_fn = None
    _selection_refresh_fn = None
    _placement_refresh_fn = None
    _preview_capture_fn = None
    _part_capture_fn = None
    _background_pause_fn = contextlib.nullcontext


async def _selection_refresh() -> bool:
    callback = _selection_refresh_fn or _rescan_fn
    return callback is not None and await callback()


async def _spatial_refresh() -> bool:
    """A fresh view with detection, for a click placed from detected positions.

    Without the selected-unit read when that refresh is wired: it adds nothing here
    and, being the slowest read, would age the positions.
    """
    callback = _placement_refresh_fn or _rescan_fn
    return callback is not None and await callback()


def get_rescan_fn() -> Callable[[], Awaitable[bool]] | None:
    """Return the registered fast-rescan callback, or None if unset."""
    return _rescan_fn


def set_detected_entities(entities: Sequence[object]) -> None:
    """Cache detected entities for target_id/target_class resolution.

    Accepts either DetectedEntity instances (with `.to_dict()`) or already-
    serialized dict shapes — normalizes both into the dict cache.
    """
    global _detected_entities, _earlier_entities
    normalized: list[dict] = []
    for e in entities:
        to_dict = getattr(e, "to_dict", None)
        if callable(to_dict):
            converted = to_dict()
            if isinstance(converted, dict):
                normalized.append(converted)
        elif isinstance(e, dict):
            normalized.append(e)
        else:
            log.warning("detected_entity_unrecognized_type", entity_type=type(e).__name__)
    normalized = with_known_farms(normalized, current_ledger().farm_offsets, _window_size())
    normalized = _mines_by_the_map(normalized)
    if _newest_capture(normalized) != _newest_capture(_detected_entities):
        _earlier_entities = _detected_entities
    _detected_entities = normalized
    current_ledger().home_view.look(
        normalized, current_ledger().camera_revision, _window_size(), _now()
    )
    # Every detection frame (turn scans and mid-turn rescans alike) feeds the
    # build-prerequisite evidence — thresholded, so a one-frame phantom can't
    # poison the gates (run 7: a misdetected mill unlocked impossible farms
    # AND blocked the real mill).
    record_building_sightings(str(e.get("class", "")) for e in normalized)
    ledger, size, capture = current_ledger(), _window_size(), _newest_capture(normalized)
    ledger.home_food.look(normalized, size, capture, _now())
    ledger.farm_watch.look(normalized, size, capture, ledger.worker_counts.get("food"), _now())
    _watch_ground()
    log.debug("detected_entities_set", count=len(_detected_entities))


def _mines_by_the_map(entities: list[dict]) -> list[dict]:
    """The entities, with a berry bush that lies on a mine of the match's map named as that.

    Six villagers out of food went to the "berries" at 10:35: it was the gold mine, and with
    ten mining and four on food the Castle Age was late (25 December)."""
    keeper = current_ledger().keeper
    if not keeper.snapshot.anchored or not any(e.get("class") == "berry_bush" for e in entities):
        return entities
    fix = keeper.locate(entities, b"", _window_size())
    if fix is None or not fix.certain:
        return entities
    known, named = keeper.snapshot.resources, []
    for entity in entities:
        box = _box_of(entity) if entity.get("class") == "berry_bush" else None
        cells = world_map.cells_under(fix.grid, box) if box is not None else []
        names = Counter(known.get(cell) for cell in cells)
        mine = max(("gold_mine", "stone_mine"), key=lambda name: names[name])
        if names[mine] > names["berry_bush"] and 2 * names[mine] >= len(cells):
            log.info("berries_are_a_mine", mine=mine, box=[round(v) for v in box or ()])
            # The map goes on counting what the detector saw.
            entity = {**entity, "class": mine, "seen_as": "berry_bush"}
        named.append(entity)
    return named


def _newest_capture(entities: Sequence[Mapping[str, object]]) -> int | None:
    """The latest capture behind a set of detections, so a republished view isn't new."""
    captures = [
        capture
        for entity in entities
        if isinstance(capture := entity.get("capture_id"), int) and capture >= 0
    ]
    return max(captures, default=None)


def set_ground_frame(screenshot: bytes, enemies: frozenset[str] = frozenset()) -> None:
    """The encoded frame the detected entities came from (see `_explored`); both go to the
    match's map, with the IDs of what belongs to an enemy."""
    global _ground_frame
    _ground_frame = screenshot
    if screenshot:
        ledger = current_ledger()
        ledger.keeper.enemy = _enemy_direction()
        ledger.keeper.observe(
            _detected_entities, screenshot, ledger.camera_revision, _layout(), _window_size(),
            enemies,
        )


def get_detected_entities() -> list[dict]:
    """Return the current detected entity list."""
    return _detected_entities


def clear_detected_entities() -> None:
    """Clear the cached detected entities."""
    global _detected_entities, _earlier_entities, _ground_frame
    _detected_entities = []
    _earlier_entities = []
    _ground_frame = b""


# ---------------------------------------------------------------------------
# Build gates: per-game state feeding build_rejection + placement settlement
# ---------------------------------------------------------------------------

# The game's population-cap maximum: houses past it add nothing.
_GAME_POP_CAP_LIMIT = 200
# After this deadline, an inconclusive placement is reported uncertain but
# retains its reservation and duplicate guard until evidence arrives.
_PLACEMENT_SETTLE_SECONDS = 30.0
# A completed house is visible in the population cap even if gathering masked
# its 25-wood purchase in the resource HUD.
_HOUSE_CLASS = "house"
_HOUSE_CAP_STEP = 5  # cap gained per completed house
# Houses need more grace than the wood path: a house takes ~25 s to CONSTRUCT
# before the cap moves, and OCR lag sits on top of that.
_HOUSE_SETTLE_SECONDS = 50.0  # Game seconds: half as many real ones on Fast.
# A placement still undecided this long after its deadline never happened (its
# wood never left): drop it so the building can be tried again. Live, an
# undecided house blocked every later house.
_PLACEMENT_ABANDON_SECONDS = 40.0
# A house is cheap and its absence stops every villager and soldier. Live, a click
# that never became a house held the next one back for over two game minutes at
# 45/45. If the first does turn up late, one house too many costs 25 wood.
_HOUSE_ABANDON_SECONDS = 5.0
# A placement's payment shows within a reading or two. After this many fresh
# readings without it, a wood drop belongs to some later purchase: live, a lumber
# camp's 100 wood "confirmed" a house that had sat unpaid for two minutes.
_PLACEMENT_READINGS = 20
# A paid placement shows its wood leave within 3 s (all 6 paid placements in a Mac
# game: 1.3-2.8 s). One whose wood never fell at all after this long, over several
# readings, was refused by the game. Live, two such placements blocked a house for
# 90 s while the population was capped.
_PLACEMENT_PAYMENT_SECONDS = 6.0
_PLACEMENT_PAYMENT_READINGS = 3
# Ground the game refused, by a red preview or a refused click, kept as offsets
# from the Town Center so the next placement tries other ground. A point this close
# to one is avoided until it is forgotten: trees get cut and buildings finish, and
# a red preview can be a unit the detector missed.
_REFUSED_PLACEMENT_RADIUS = 100  # On a 3024 px wide frame.
# Farms lie a tile apart (82 px there), and a field refused for one tile is good a tile on.
_REFUSED_FARM_RADIUS = 50
# Room for the red spots of four full rounds of hovers (`_PREVIEW_HOVER_LIMIT` each).
_REFUSED_PLACEMENTS_KEPT = 32
# Not measured: about how long a cut tree stand or a passing unit keeps ground red.
_REFUSED_PLACEMENT_SECONDS = 300.0
# A placement noted without the point it was clicked at.
_NO_POINT = (0, 0)
# A paid building not seen complete in this time is dropped from the purchases
# that block a rebuild. A house takes about 25 s with one builder. Live, a paid
# house never got built and held the population at 5/5 for the full 120 s the
# limit used to be, so a stalled house is replaced after 60 s.
_HOUSE_COMPLETION_SECONDS = 60.0
_BUILDING_COMPLETION_SECONDS = 240.0
# A building's foundation is detected as the finished class, so a sighting proves
# completion only once the building could have been built: its construction time
# with one builder (the catalog's `seconds`) after the click, plus the builder's
# walk to the site. In game 14 a mining camp seen 27 s after its click counted as
# built; it takes 35 s, and its builder had been taken for a farm at 10 s.
_BUILDER_WALK_SECONDS = 10.0
# A paid house not seen finished after this many times its building time is given up.
_HOUSE_PATIENCE = 1.5
_SHUT_IN_SECONDS = 60.0
# The HUD names the next age the moment an age-up starts, and the progress bar
# that marks it takes a second or two to show. No age-up finishes this fast: the
# quickest in the game (Malay, to Feudal) takes 78 s.
_MIN_AGE_UP_SECONDS = 60.0
# Distinct detection frames before a building class is REPORTED as sighted
# (context line only — sightings never gate builds: run 9, F-36, a persistent
# phantom mill beat any count threshold and 14 outposts got built through the
# unlocked farm slot).
_SIGHTING_MIN_FRAMES = 3
# Build-menu key → detected building class, used to verify a placement actually
# landed (the class appears in the entity cache after a rescan). One map per
# menu, because the same key means different things: econ `w` is the Mill,
# military `w` is the Archery Range.
#
# Tower, wall and castle are deliberately absent from the V menu. core.md warns
# that a tower is stolen economy, and the outpost slot has cost two runs.
ECON_MENU = "q"
MILITARY_MENU = "w"
ADVANCED_MENU = "v"

_MENU_BUILDINGS: dict[str, dict[str, str]] = {
    menu: {key: spec.subject for (group, key), spec in BUILDINGS.items() if group == menu}
    for menu in (ECON_MENU, MILITARY_MENU, ADVANCED_MENU)
}

_MENU_NAMES: dict[str, str] = {
    ECON_MENU: "Open economic build menu",
    MILITARY_MENU: "Open military build menu",
    ADVANCED_MENU: "Open advanced build menu",
}


def building_class(menu: str, key: str) -> str | None:
    """The class one menu key places, or None if the menu has no such entry."""
    return _MENU_BUILDINGS.get(menu, {}).get(key)


# The Castle Age needs two buildings FROM the Feudal Age standing; houses, mills
# and camps are Dark Age and do not count. Run 2026_08_21_2 built none of these
# and the age-up stayed greyed out for 13 minutes.
FEUDAL_PREREQ_CLASSES: frozenset[str] = FEUDAL_BUILDINGS
CASTLE_PREREQ_COUNT = 2


# ---------------------------------------------------------------------------
# Technologies — the research counterpart of the build menus
# ---------------------------------------------------------------------------

# How long a pending research waits for the HUD to move before it is judged.
_RESEARCH_SETTLE_SECONDS = 30.0
_ASSIGNMENT_SETTLE_SECONDS = 12.0
_ASSIGNMENT_RETRY_DELAY = 20.0
_NO_FOOD_SECONDS = 60.0
_ASSIGNMENT_REFRESH_RETRY_DELAY = 5.0
_BUILD_REFRESH_RETRY_DELAY = 5.0
_FOOD_STALL_SECONDS = 30.0
# A training order still unproven this long after its settle deadline is dropped,
# so it stops blocking the next one. Live, one order the HUD couldn't confirm kept
# the Town Center idle for the last two minutes of a game.
_TRAINING_ABANDON_SECONDS = 15.0
# After this long the bank on the screen has paid for a unit whose key was pressed.
_UNIT_PAID_SECONDS = 5.0
# A research still unjudged this long after its settle deadline (no readings of a
# cost resource) is dropped with its reservation, as an unproven training is.
_RESEARCH_ABANDON_SECONDS = 30.0
# At its deadline a research counts as bought once each cost resource fell, from
# one reading to the next, by this share of its price. In games 13 to 17 a bought
# research fell by 73-100% of its price within 30 s and a refused one by 0-20%.
_DEADLINE_FALL_SHARE = 0.5


@dataclass(frozen=True, slots=True)
class Tech:
    """One researchable item: where to go and which key buys it.

    `research_key` is the panel SLOT under the grid layout, because AoE2:DE
    assigns no default hotkey to an upgrade. A wrong slot is no longer silent —
    the settlement reports it once instead of letting it be retried blind.
    """

    goto_key: str
    research_key: str
    goto_modifiers: tuple[str, ...] = ()
    # Building the goto key selects; empty means the Town Center, which always
    # stands. With none standing the goto selects nothing and the research key
    # hits the previous selection — that lost all 5 gold_mining attempts.
    requires: str = ""


# Every key verified against the game's own hotkey screen, 2026-08-22. The goto
# keys are its Cycle Commands; the research keys its per-building groups.
_TECHS: dict[str, Tech] = {
    name: Tech(
        goto_key=spec.goto_key,
        research_key=spec.key,
        goto_modifiers=spec.goto_modifiers,
        requires=next(iter(spec.requires), ""),
    )
    for name, spec in RESEARCH.items()
}


@dataclass(frozen=True, slots=True)
class _PendingResearch:
    """A research awaiting confirmation from the HUD resource drop."""

    name: str
    tech: Tech
    before: Mapping[str, int]
    # The price the player's civilization pays.
    cost: Cost
    # Monotonic instant after which an undecided reading is judged anyway.
    settle_deadline: float = 0.0
    operation_id: int = 0
    noted_at_snapshot: int = 0
    spend_revision: int = 0


@dataclass(frozen=True, slots=True)
class _PendingTraining:
    unit: str
    cost: Cost
    before: Mapping[str, int]
    settle_deadline: float
    operation_id: int
    noted_at_snapshot: int = 0
    spend_revision: int = 0


@dataclass(frozen=True, slots=True)
class _QueuedTraining:
    unit: str
    operation_id: int


@dataclass(frozen=True, slots=True)
class _PendingAssignment:
    """A villager ordered to gather `resource`: an idle one, or one working `source`."""

    operation_id: int
    resource: ResourceKind
    target_id: str
    idle_count_before: int | None
    workers_before: int | None
    noted_at_snapshot: int
    command_revision: int
    settle_deadline: float
    source: ResourceKind | None = None
    source_workers_before: int | None = None
    villagers_before: int | None = None

    @property
    def action(self) -> str:
        """The catalog action this order carries out."""
        return f"assign_{self.resource}" if self.source is None else f"reassign_to_{self.resource}"


@dataclass(frozen=True, slots=True)
class ActionOutcome:
    operation_id: int
    action: str
    status: Literal["pending", "purchased", "confirmed", "failed", "uncertain", "cancelled"]
    detail: str


# Circuit breaker (T-530): consecutive missing settlements for one building
# class before its builds are suppressed, and how long the suppression lasts.
# Run 9: 32 identical farm attempts each burned resources.
_MISSING_STREAK_LIMIT = 3
_MISSING_SUPPRESS_SECONDS = 50.0
# Villager-order ledger (T-531). Orders lead the HUD population by the TC
# queue depth. Starting villagers are unknown until the villager HUD is read;
# the initial population can include a scout and is not a villager count.
_STARTING_VILLAGERS = 0
_VILLAGER_FOOD_COST = 50
# How `_select_villager_step` picked the villager that builds.
SelectionMode = Literal["click", "idle_press", "unknown"]

# What one HUD snapshot says about a pending placement. "undecided" is not a
# miss: the reading cannot answer yet, so the placement waits for its deadline.
Verdict = Literal["confirmed", "missing", "undecided"]


# A placement whose foundation wasn't visually confirmed, awaiting settlement
# against the HUD spend (2026-07-11 run 2, F-11: YOLO can't see foundations,
# so a fresh rescan reports almost every REAL placement as failed — that false
# negative caused a duplicate mill).
@dataclass(frozen=True, slots=True)
class _PendingPlacement:
    building_class: str
    # The resource the payment is judged on, the building's largest cost.
    resource: Resource
    price: int
    amount_before: int  # `resource` per the HUD snapshot when the placement was made
    noted_at_snapshot: int  # snapshot_count the amount_before reading belongs to
    operation_id: int = 0
    preexisting_entity_ids: frozenset[str] = frozenset()
    spend_revision: int = 0
    cap_before: int = 0  # population cap at the same snapshot — the house signal
    # How the villager was selected and where the click landed, so a missing
    # settlement names its own cause.
    selected_by: SelectionMode = "unknown"
    point: tuple[int, int] = (0, 0)
    # Monotonic instant after which an undecided reading is judged anyway.
    settle_deadline: float = 0.0
    # Fresh readings of `resource` this placement has been judged against so far.
    readings: int = 0
    # Monotonic instant of the placement click, None when unknown.
    noted_at: float | None = None
    # The lowest and highest of those readings since the click, None before the first.
    lowest: int | None = None
    highest: int | None = None
    # The furthest it fell from its highest reading before.
    deepest: int = 0
    # The click's offset from the Town Center, when the Town Center was in view.
    home_offset: tuple[int, int] | None = None
    # The tile it was clicked down on, on the match's map.
    map_tile: base_plan.Tile | None = None
    # What it costs besides `price`, which is only reserved: a Town Center's stone.
    other_costs: Cost = ()

    @property
    def is_house(self) -> bool:
        return self.building_class == _HOUSE_CLASS


@dataclass(frozen=True, slots=True)
class _PurchasedBuilding:
    operation_id: int
    preexisting_entity_ids: frozenset[str]
    cap_before: int = 0
    purchased_at: float = 0.0  # Monotonic; 0 means unknown and never expires.


class RefusedGround(NamedTuple):
    """Ground the game refused a building on, from the Town Center, and when."""

    offset: tuple[int, int]
    at: float


# Sheep are fetched from out of view while there are fewer villagers than this.
_FAR_SHEEP_VILLAGERS = 12
# How long a failed action is held back, doubling with each failure in a row. Not
# measured: the first hold spans a few act turns, and the cap keeps an action whose
# evidence changed from being lost for long.
_FAILURE_BACKOFF_SECONDS = 5.0
_FAILURE_BACKOFF_LIMIT_SECONDS = 60.0
# What the town lives on is tried again soon: one missed click on a villager held farms
# back for a minute with 600 wood in the bank (23 December).
_GROWTH_BACKOFF_LIMIT_SECONDS = 12.0
_GROWTH_ACTIONS = frozenset({"build_farm", "build_house"})
# The detector pass the age limits of clicks were set for, and the most a slower one adds.
_USUAL_DETECTOR_SECONDS = 0.5
_MOST_EXTRA_AGE = 0.6
# A hold the handler set that ends this close to the backoff's counts as the same.
_HOLD_TOLERANCE_SECONDS = 1.0


@dataclass
class ActionLedger:
    """Per-game observations, commitments, and settled action outcomes.

    Confirmed buildings require purchase or visual-placement evidence. Detector
    sightings alone never unlock a prerequisite. Unknown HUD fields remain
    unknown, so a purchase without a known baseline is not attempted.
    """

    population: tuple[int, int] | None = None
    last_known_population: int | None = None
    villagers: int | None = None
    last_known_villagers: int | None = None
    villagers_read_at: float | None = None
    worker_counts: dict[str, int] = field(default_factory=dict)
    resources: dict[str, int] | None = None
    # This iteration's idle-villager reading, and how the last build acted on
    # it — see _select_villager_step, which owns both.
    idle_present: bool | None = None
    idle_count: int | None = None
    # The players' groups on the minimap, from the newest frame that read it.
    minimap: MinimapReading | None = None
    # Whether the last look found idle soldiers; None before the first look.
    army: ArmyReading | None = None
    # The most minimap pixels each enemy colour covered in one reading this game.
    enemy_peaks: dict[EnemyColor, int] = field(default_factory=dict)
    last_attack: AttackOrder | None = None
    # Enemies last seen at the base.
    threat: Threat | None = None
    base_watch: BaseWatch = field(default_factory=BaseWatch)
    wonder_watch: WonderWatch = field(default_factory=WonderWatch)
    select_all: SelectAll = field(default_factory=SelectAll)
    # The building still selected.
    kept_panel: KeptPanel | None = None
    # When each kind of building last showed its panel.
    panel_proven_at: dict[str, float] = field(default_factory=dict)
    home_view: HomeView = field(default_factory=HomeView)
    farm_hands: int = 0  # Villagers on the way to farms with the order of now.
    gather_points: GatherPoints = field(default_factory=GatherPoints)
    # Minimap points of mines and forests just used or found unfit, and until when.
    place_until: dict[tuple[int, int], float] = field(default_factory=dict)
    camp_wanted: str = ""
    # The minimap point of the view that last showed the building an enemy wins by.
    holding_seen: tuple[int, int] | None = None
    farm_pace: FarmPace = field(default_factory=FarmPace)
    # The cap once a batch of houses stands, and until when it is waited for.
    houses_coming: tuple[int, float] = (0, 0.0)
    home_food: HomeFood = field(default_factory=HomeFood)
    farm_watch: FarmWatch = field(default_factory=FarmWatch)
    # The farms paid for, relative to the Town Center.
    farm_offsets: list[tuple[int, int]] = field(default_factory=list)
    # Where the paid mills stand, from the Town Center: their fields are kept free.
    mill_offsets: list[tuple[int, int]] = field(default_factory=list)
    # The match's map and the plan of what to build where (map_keeper.py).
    keeper: map_keeper.MapKeeper = field(default_factory=map_keeper.MapKeeper)
    # The planner's places offered for the building on the cursor: screen point to the
    # building, its tile and where the choice came from.
    map_offers: dict[tuple[int, int], tuple[str, base_plan.Tile, str]] = field(
        default_factory=dict
    )
    # The tiles of the farms of the last batch clicked down without a look.
    clicked_farms: list[base_plan.Tile] = field(default_factory=list)
    walls_drawn: int = 0
    wall_legs: set[tuple[tuple[int, int], tuple[int, int]]] = field(default_factory=set)
    gates: set[tuple[float, float]] = field(default_factory=set)  # Sides that have one.
    # What stood on each line instead of a wall when it was drawn: trees, mines, buildings.
    wall_held: dict[tuple[tuple[int, int], tuple[int, int]], frozenset[tuple[int, int]]] = field(
        default_factory=dict
    )
    walls_begun_at: float | None = None  # When a crew was last sent to missing lines.
    walls_finished_round: bool = False  # Builders went along the whole ring once more.
    wall_corner_next: int = 0
    ground_watch: GroundWatch = field(default_factory=GroundWatch)
    far_sheep: FarSheep = field(default_factory=FarSheep)
    # When the town bell was rung, while the villagers are inside, and when it last ended.
    bell_rung_at: float | None = None
    bell_ended_at: float | None = None
    let_out_at: float | None = None  # When idle ones were last sent out without a bell.
    # How many villagers worked when it was rung: they stop within seconds if it rang.
    bell_working: int = 0
    # When the soldiers sent away were last called home.
    army_recalled_at: float | None = None
    # Control groups that hold soldiers this agent put there, the main army's first.
    army_groups: list[str] = field(default_factory=list)
    # Control groups that hold one villager each who builds, and until when each is busy.
    builders: dict[str, float] = field(default_factory=dict)
    # How often in a row "Go to" showed none of a building.
    not_found: dict[str, int] = field(default_factory=dict)
    pending_assignment: _PendingAssignment | None = None
    food_progress_at: float | None = None
    selected_by: SelectionMode = "unknown"
    selected_unit: str | None = None
    # The resource the selected villager's role names, from the same reading.
    selected_job: ResourceKind | None = None
    selected_name: str | None = None  # As the panel says it: "forager", not "villager".
    selected_at_revision: int = -1
    buildings_confirmed: set[str] = field(default_factory=set)
    building_counts: dict[str, int] = field(default_factory=dict)
    # A wood drop proves placement was purchased, not that construction is
    # complete. These classes still block duplicates until a new matching
    # building entity is observed after the purchase.
    building_purchases: dict[str, _PurchasedBuilding] = field(default_factory=dict)
    crew_sent: dict[str, float] = field(default_factory=dict)
    # Frames each gate-relevant building class has been detected in —
    # informational only (the context line reports classes past
    # _SIGHTING_MIN_FRAMES as unverified sightings).
    building_sightings: dict[str, int] = field(default_factory=dict)
    pending_placements: list[_PendingPlacement] = field(default_factory=list)
    # Paid placements whose buildings can't be finished yet: their builders stay on.
    foundations: list[_PendingPlacement] = field(default_factory=list)
    # Until then no idle villager builds: he may be the one who couldn't reach the last house.
    idle_may_be_shut_in_until: float = 0.0
    # Paid buildings no builder was sent back to yet.
    sites: list[_PendingPlacement] = field(default_factory=list)
    # Ground the game refused a building on, by a refused click or a red preview:
    # offsets from the Town Center and when, newest last.
    refused_ground: list[RefusedGround] = field(default_factory=list)
    # Share of a building's construction time before a sighting of it counts as
    # finished; a scripted world builds at once.
    construction_time_scale: float = 1.0
    min_age_up_seconds: float = _MIN_AGE_UP_SECONDS
    # Circuit breaker (T-530): consecutive missing settlements per class, and
    # the monotonic instant until which a repeatedly-missing class stays blocked.
    missing_streaks: dict[str, int] = field(default_factory=dict)
    suppressed_until: dict[str, float] = field(default_factory=dict)
    # The research counterparts: awaiting settlement, proven paid for, and the
    # instant until which a proven miss stays blocked.
    pending_research: list[_PendingResearch] = field(default_factory=list)
    # A paid age-up is underway, not a completed age. Keep its action ID until
    # the age reading changes, without continuing to reserve already-spent food.
    age_up_paid: dict[str, int] = field(default_factory=dict)
    # When each age-up research was last pressed, to tell its label from its arrival.
    age_up_pressed_at: dict[str, float] = field(default_factory=dict)
    # Non-age technology has no completion telemetry. Payment suppresses a
    # duplicate press, but never fabricates a completed-research observation.
    # Monotonic payment instant by technology.
    research_purchases: dict[str, float] = field(default_factory=dict)
    pending_training: list[_PendingTraining] = field(default_factory=list)
    queued_training: list[_QueuedTraining] = field(default_factory=list)
    researched: set[str] = field(default_factory=set)
    # What the player's civilization lacks or pays differently, from the game profile.
    civilization: Civilization = BASE_GAME
    research_blocked_until: dict[str, float] = field(default_factory=dict)
    research_misses: dict[str, int] = field(default_factory=dict)
    snapshot_count: int = 0
    # Villagers ordered so far — a strategy signal, not the capacity guard.
    villagers_ordered: int = _STARTING_VILLAGERS
    # Soldiers whose purchase settled this game, by unit; losses are not seen.
    units_bought: Counter[str] = field(default_factory=Counter)
    # Validated age from GameState (strategist OCR), synced once per turn —
    # selects the villager order target and the rejection message (T-538).
    current_age: str = "Dark Age"
    age_known: bool = False
    input_revision: int = 0
    camera_revision: int = 0
    camera_command_revision: int = 0
    selection_revision: int = 0
    economic_revision: int = 0
    # The last input that may have spent resources; a HUD read after it is a baseline.
    spending_input_revision: int = 0
    hud_revision: int = -1
    failure_streak: int = 0
    failure_count: int = 0
    recent_failures: list[str] = field(default_factory=list)
    retry_after: dict[str, float] = field(default_factory=dict)
    # Failures in a row of each action since it last succeeded.
    failures_in_a_row: Counter[str] = field(default_factory=Counter)
    outcomes: list[ActionOutcome] = field(default_factory=list)
    next_operation_id: int = 1
    known_resources: frozenset[str] = frozenset()
    population_known: bool = False
    spatial_valid: bool = True
    claimed_spend: dict[tuple[str, int, int], int] = field(default_factory=dict)
    resource_trace: ResourceTrace = field(default_factory=ResourceTrace)
    uncertain_operations: set[int] = field(default_factory=set)
    outcome_screenshots: dict[int, str] = field(default_factory=dict)
    attempted_economic_ids: set[int] = field(default_factory=set)
    confirmed_economic_ids: set[int] = field(default_factory=set)
    food_gathered: int = 0
    tc_progress_at: float | None = None
    # The player has the mouse and keyboard (`control`): no input at all may be sent.
    player_plays: bool = False
    # Whether the game may be pulled over another window now; set from `control`.
    may_take_front: Callable[[], bool] = lambda: True
    # Whether the last selection made was every idle villager.
    group_selected: bool = False
    # How long one detector pass takes on this computer, averaged; None before the first.
    detector_seconds: float | None = None

    def note_detector_time(self, seconds: float) -> None:
        before = self.detector_seconds
        self.detector_seconds = seconds if before is None else 0.8 * before + 0.2 * seconds

    def spatial_age_limits(self) -> tuple[float, float]:
        """How old boxes may be to click a moving thing, and a still one.

        A view is at least one detector pass old when it is published. The fixed limits
        suit a pass of 0.5 s; at 0.84 s most views were too old before a click could
        use them. A slow pass earns a longer limit, up to a point: units walk on.
        """
        if self.detector_seconds is None:
            return MAX_SPATIAL_AGE_SECONDS, STATIC_SPATIAL_AGE_SECONDS
        late = min(max(self.detector_seconds - _USUAL_DETECTOR_SECONDS, 0.0), _MOST_EXTRA_AGE)
        return MAX_SPATIAL_AGE_SECONDS + late, STATIC_SPATIAL_AGE_SECONDS + late

    def new_operation_id(self) -> int:
        operation_id = self.next_operation_id
        self.next_operation_id += 1
        return operation_id

    def has_pending_since(self, first_operation_id: int) -> bool:
        """Whether this action left a new operation awaiting observation."""
        return (
            self.pending_assignment is not None
            and self.pending_assignment.operation_id >= first_operation_id
        ) or any(
            item.operation_id >= first_operation_id
            for items in (self.pending_placements, self.pending_research, self.pending_training)
            for item in items
        )

    def reservations(self) -> Counter[str]:
        """Commitments not yet reconciled against a fresh HUD reading."""
        reserved: Counter[str] = Counter()
        for placement in self.pending_placements:
            reserved[placement.resource] += placement.price
            for resource, amount in placement.other_costs:
                reserved[resource] += amount
        # A unit is paid with the key press. A payment hidden by income or by another one
        # stayed undecided for 45 s, its price counted twice: in an attack 146 food, 116
        # wood and 104 gold paid for one soldier at a time.
        paid_by = _now() + _RESEARCH_SETTLE_SECONDS - _UNIT_PAID_SECONDS
        unpaid = (unit for unit in self.pending_training if unit.settle_deadline > paid_by)
        for purchase in (*self.pending_research, *unpaid):
            for resource, amount in purchase.cost:
                reserved[resource] += amount
        return reserved

    def record_outcome(self, outcome: ActionOutcome) -> None:
        if outcome.status in {"failed", "uncertain", "cancelled"}:
            self.kept_panel = None  # The building may be gone: prove the next panel.
        self.outcomes.append(outcome)
        del self.outcomes[:-20]
        if outcome.status in {"pending", "failed", "uncertain", "cancelled"}:
            self.attempted_economic_ids.add(outcome.operation_id)
        if outcome.status == "confirmed":
            self.confirmed_economic_ids.add(outcome.operation_id)
            self.uncertain_operations.discard(outcome.operation_id)
        elif outcome.status == "uncertain":
            self.uncertain_operations.add(outcome.operation_id)
            self.recent_failures.append(f"{outcome.action}: {outcome.detail}")
            del self.recent_failures[:-5]
        elif outcome.status in {"failed", "cancelled"}:
            self.uncertain_operations.discard(outcome.operation_id)
        if outcome.status == "failed":
            self.record_failure(f"{outcome.action}: {outcome.detail}")
        elif outcome.status in {"purchased", "confirmed"}:
            self.record_success()
        log.info(
            "action_outcome",
            action_id=outcome.operation_id,
            action=outcome.action,
            status=outcome.status,
            detail=outcome.detail,
            reservations=self.reservations(),
        )

    def finalize_unverified(self) -> None:
        """Retain unresolved commitments and mark the recorded score invalid."""
        unresolved: list[tuple[int, str]] = [
            (pending.operation_id, f"build_{pending.building_class}")
            for pending in self.pending_placements
        ]
        unresolved.extend(
            (pending.operation_id, _research_action_id(pending.name))
            for pending in self.pending_research
        )
        unresolved.extend(
            (
                pending.operation_id,
                "queue_villager" if pending.unit == "villager" else f"train_{pending.unit}",
            )
            for pending in self.pending_training
        )
        unresolved.extend(
            (
                queued.operation_id,
                "queue_villager" if queued.unit == "villager" else f"train_{queued.unit}",
            )
            for queued in self.queued_training
        )
        unresolved.extend(
            (purchase.operation_id, f"build_{name}")
            for name, purchase in self.building_purchases.items()
        )
        unresolved.extend(
            (operation_id, _research_action_id(name))
            for name, operation_id in self.age_up_paid.items()
        )
        if self.pending_assignment is not None:
            unresolved.append(
                (self.pending_assignment.operation_id, self.pending_assignment.action)
            )
        for operation_id, action in unresolved:
            if operation_id not in self.uncertain_operations:
                self.record_outcome(
                    ActionOutcome(
                        operation_id,
                        action,
                        "uncertain",
                        "run ended before the intended effect could be verified",
                    )
                )

    def record_failure(self, reason: str) -> None:
        self.failure_streak += 1
        self.failure_count += 1
        self.recent_failures.append(reason)
        del self.recent_failures[:-5]

    def record_success(self) -> None:
        self.failure_streak = 0

    def hold_after_failure(self, action: str) -> None:
        """Hold an action whose attempt failed back for longer each time it fails again.

        One attempt counts once, however many units its order queued. A handler that
        knows when its evidence can change defers the action itself; this keeps a
        longer hold of its own. Without it, an action whose target the executor
        refused was chosen again every few seconds: 208 times in game 13.
        """
        self.failures_in_a_row[action] += 1
        seconds = min(
            _FAILURE_BACKOFF_SECONDS * 2.0 ** (self.failures_in_a_row[action] - 1),
            _GROWTH_BACKOFF_LIMIT_SECONDS
            if action in _GROWTH_ACTIONS
            else _FAILURE_BACKOFF_LIMIT_SECONDS,
        )
        held_for = self.retry_after.get(action, 0.0) - _now()
        if held_for < seconds - _HOLD_TOLERANCE_SECONDS:
            self.defer_action(action, seconds, "failed again")

    def observe_minimap(self, groups: tuple[PlayerGroup, ...], captured_at: float) -> None:
        """Keep the players' groups from the newest minimap reading."""
        if self.minimap is not None and captured_at < self.minimap.captured_at:
            return
        self.minimap = MinimapReading(groups, captured_at)
        self.enemy_peaks = raised_peaks(self.enemy_peaks, groups)

    def wants_far_sheep(self) -> bool:
        """Whether sheep out of view are still worth a trip: early, while each one counts."""
        return (
            self.current_age == "Dark Age"
            and self.villagers is not None
            and self.villagers < _FAR_SHEEP_VILLAGERS
            and not self.far_sheep.over
        )

    def forget_failures(self, action: str) -> None:
        """Start the count of failures in a row again after an attempt that worked."""
        self.failures_in_a_row.pop(action, None)

    def defer_action(self, action: str, seconds: float, reason: str) -> None:
        """Avoid repeating an action before its missing evidence can change."""
        self.retry_after[action] = _now() + seconds
        log.info("action_retry_deferred", action=action, seconds=seconds, reason=reason)

    def note_input(self) -> None:
        """Note an input that may spend resources, such as a hotkey or a click."""
        self.input_revision += 1
        self.spending_input_revision = self.input_revision

    def note_camera_input(self) -> None:
        self.note_input()
        self._advance_camera()

    def note_view_key(self) -> None:
        """Note a key that only selects and moves the camera, so it spends nothing.

        Live, treating `h` as a possible spend refused 31 of 56 villager orders:
        the HUD lagged 1.7 s and no reading after the press came in time.
        """
        self.input_revision += 1
        self._advance_camera()

    def note_menu_key(self) -> None:
        """Note a key that spends nothing and moves no camera: one that opens a villager's
        build menu, picks a building in it, or selects buildings where they stand. The
        resources and the view read before it still hold."""
        self.input_revision += 1

    def _advance_camera(self) -> None:
        self.camera_revision += 1
        self.camera_command_revision += 1

    def resources_current(self) -> bool:
        """Whether the HUD was read after the last input that may have spent resources."""
        return self.hud_revision >= self.spending_input_revision

    def note_selection_input(self) -> None:
        self.note_input()
        self.selection_revision += 1

    def note_economic_input(self) -> None:
        self.note_input()
        self.economic_revision += 1

    def record_interrupted_purchase(
        self,
        operation_id: int,
        action: str,
        before_revision: int,
        detail: str,
        *,
        before_spend_status: Literal["cancelled", "failed"] = "cancelled",
    ) -> None:
        """Release an unspent commitment; retain a possibly spent one."""
        pending = any(
            item.operation_id == operation_id
            for items in (self.pending_placements, self.pending_research, self.pending_training)
            for item in items
        )
        if not pending:
            return  # a concurrent observation already settled it
        if self.input_revision == before_revision:
            self.pending_placements = [
                item for item in self.pending_placements if item.operation_id != operation_id
            ]
            self.pending_research = [
                item for item in self.pending_research if item.operation_id != operation_id
            ]
            self.pending_training = [
                item for item in self.pending_training if item.operation_id != operation_id
            ]
            status: Literal["cancelled", "failed", "uncertain"] = before_spend_status
        else:
            status = "uncertain"
        self.record_outcome(ActionOutcome(operation_id, action, status, detail))


_build_gates = ActionLedger()
_active_ledger: ContextVar[ActionLedger | None] = ContextVar("active_action_ledger", default=None)


def current_ledger() -> ActionLedger:
    """Return the ledger bound to this game and inherited by its async tasks."""
    return _active_ledger.get() or _build_gates


def bind_ledger(ledger: ActionLedger) -> Token[ActionLedger | None]:
    return _active_ledger.set(ledger)


def unbind_ledger(token: Token[ActionLedger | None]) -> None:
    _active_ledger.reset(token)


def _research_time_elapsed(ledger: ActionLedger, now: float) -> frozenset[str]:
    """Paid research whose research time has passed since its payment.

    The next upgrade of a line appears in the panel only once the one before it
    is finished. A building busy with a queue finishes later; a press before the
    slot appears settles as a missing purchase and is retried after suppression.
    """
    return frozenset(
        name
        for name, paid_at in ledger.research_purchases.items()
        if now - paid_at >= game_clock.real_seconds(RESEARCH[name].seconds)
    )


def _learn_civilization(ledger: ActionLedger) -> None:
    """Take the own civilization from the scoreboard when the match's start missed it: the
    Feudal Age waited a minute for 500 food that costs the Italians 425 (23 December)."""
    who = roster.current()
    name = who.own.civilization if who is not None and who.own is not None else None
    if ledger.civilization is BASE_GAME and name in CIVILIZATION_NAMES:
        ledger.civilization = civilization_named(name)
        log.info("civilization_learned", name=name)


def ledger_policy_state(
    ledger: ActionLedger | None = None, *, captured_at: float | None = None
) -> PolicyState:
    """The latest observed facts plus unsettled commitments for input preflight."""
    ledger = ledger or current_ledger()
    _learn_civilization(ledger)
    population, cap = ledger.population or (0, 0)
    now = _now()
    return PolicyState(
        age=ledger.current_age,
        age_known=ledger.age_known,
        food=(ledger.resources or {}).get("food", 0),
        wood=(ledger.resources or {}).get("wood", 0),
        gold=(ledger.resources or {}).get("gold", 0),
        stone=(ledger.resources or {}).get("stone", 0),
        population=population,
        population_cap=cap,
        cap_coming=ledger.houses_coming[0] if now < ledger.houses_coming[1] else 0,
        population_known=ledger.population_known,
        villagers=_villagers_or_last(ledger, now),
        villagers_ordered=ledger.villagers_ordered,
        units_bought=ledger.units_bought,
        villager_jobs=ledger.worker_counts,
        buildings_seen=frozenset(ledger.buildings_confirmed),
        building_counts=dict(ledger.building_counts),
        pending_buildings=frozenset(p.building_class for p in ledger.pending_placements)
        | frozenset(ledger.building_purchases),
        building_purchases=frozenset(ledger.building_purchases),
        pending_research=frozenset(p.name for p in ledger.pending_research)
        | frozenset(ledger.age_up_paid),
        age_up_paid=frozenset(ledger.age_up_paid),
        research_purchases=frozenset(ledger.research_purchases),
        researched=frozenset(ledger.researched),
        research_time_elapsed=_research_time_elapsed(ledger, now),
        civilization=ledger.civilization,
        pending_actions=frozenset(
            [f"build_{p.building_class}" for p in ledger.pending_placements]
            + [f"build_{name}" for name in ledger.building_purchases]
            + [_research_action_id(p.name) for p in ledger.pending_research]
            + [_research_action_id(name) for name in ledger.age_up_paid]
            + [_research_action_id(name) for name in ledger.research_purchases]
            + [
                "queue_villager" if p.unit == "villager" else f"train_{p.unit}"
                for p in ledger.pending_training
            ]
        ),
        suppressed_actions=frozenset(
            [f"build_{name}" for name, until in ledger.suppressed_until.items() if until > now]
            + [
                _research_action_id(name)
                for name, until in ledger.research_blocked_until.items()
                if until > now
            ]
            + [action for action, until in ledger.retry_after.items() if until > now]
        ),
        reserved_resources=ledger.reservations(),
        pending_population=len(ledger.pending_training) + len(ledger.queued_training),
        pending_villagers=sum(p.unit == "villager" for p in ledger.pending_training)
        + sum(p.unit == "villager" for p in ledger.queued_training),
        assignment_pending=ledger.pending_assignment is not None,
        food_stalled=(
            "food" in ledger.known_resources
            and ledger.food_progress_at is not None
            and now - ledger.food_progress_at >= _FOOD_STALL_SECONDS
        ),
        tc_stalled=(
            ledger.villagers is not None
            and ledger.tc_progress_at is not None
            and now - ledger.tc_progress_at >= _FOOD_STALL_SECONDS
        ),
        known_resources=ledger.known_resources,
        idle_present=ledger.idle_present,
        idle_count=ledger.idle_count,
        minimap_groups=ledger.minimap.groups if ledger.minimap is not None else (),
        enemy_peaks=ledger.enemy_peaks,
        last_attack=ledger.last_attack,
        threat=_current_threat(ledger, now),
        gather_points=ledger.gather_points,
        far_sheep=_time_for_far_sheep(ledger, now),
        overdue_building=_overdue_building(ledger, now),
        home_food=ledger.home_food.kinds,
        berries_on_map=_berries_on_map(),
        empty_farms=ledger.farm_watch.known(now),
        walls_drawn=ledger.walls_drawn,
        farms_standing=ledger.farm_watch.standing,
        used_up=ledger.ground_watch.wanted,
        camp_wanted=ledger.camp_wanted,
        countdowns=ledger.wonder_watch.standing(now),
        countdowns_over=ledger.wonder_watch.over(now),
        under_attack=ledger.base_watch.active(now) or _current_threat(ledger, now) is not None,
        bell_wanted=_bell_wanted(ledger, now),
        bell_rung=ledger.bell_rung_at is not None,
        bell_done=_bell_done(ledger, now),
        army=ledger.army,
        visible_classes=frozenset(str(entity.get("class", "")) for entity in _detected_entities),
        spatial_valid=ledger.spatial_valid,
        captured_at=now if captured_at is None else captured_at,
    )


# A villager takes 25 s of the game, 12 at double speed. A trip of 3 s begins only this long
# after the last one came out, so that the Town Center never waits for it.
_TRIP_BEGINS_WITHIN = 8.0


# A building whose panel a key opens, with that key: it proves the building stands.
_GOTO_KEYS: dict[str, tuple[str, tuple[str, ...]]] = {
    next(iter(spec.requires)): (spec.goto_key, spec.goto_modifiers)
    for spec in UNITS.values()
    if spec.goto_key and len(spec.requires) == 1
}
# No farm can be placed before the mill counts as standing: one at the edge of the view was
# paid at 3:44 and seen at 8:09, with 200 wood unused (23 December).
_GOTO_KEYS["mill"] = ("i", ("ctrl",))
# The two the Castle Age asks for. A blacksmith whose price nobody saw leave the bank was
# built twice, and a market was noticed 90 s late, with 1000 food waiting (23 December).
_GOTO_KEYS["blacksmith"] = ("s", ("ctrl",))
_GOTO_KEYS["market"] = ("m", ("ctrl",))
# Looked for this long after it could stand, in shares of its building time; and given up,
# to be built anew, after that long. A crew of five needs under half the time of one.
_OVERDUE_FROM, _OVERDUE_UNTIL = 0.8, 4.0
_CHECK_AGAIN_SECONDS = 9.0
_HOUSE_OVERDUE_FROM = 1.2


# The number of villagers is unreadable for up to 6 s now and then.
_UNREAD_SECONDS = 15.0


def _villagers_or_last(ledger: ActionLedger, now: float) -> int | None:
    """The villagers as read, or for a while as last read. Without them the build order
    handed over, and a barracks and militia took the food and wood for the Feudal Age twice
    in one match (23 December)."""
    if ledger.villagers is not None or ledger.villagers_read_at is None:
        return ledger.villagers
    fresh = now - ledger.villagers_read_at <= _UNREAD_SECONDS
    return ledger.last_known_villagers if fresh else None


def _overdue_building(ledger: ActionLedger, now: float) -> str | None:
    """A building that a key opens and that should stand by now: one paid for, or one placed
    whose payment income has hidden."""
    if ledger.population_known and _unfinished_houses(ledger, now):
        population, cap = ledger.population or (0, 0)
        if cap - population <= _HOUSES_MATTER_FROM:
            return _HOUSE_CLASS
    ordered = [
        *((name, bought.purchased_at) for name, bought in ledger.building_purchases.items()),
        *((p.building_class, p.noted_at) for p in ledger.pending_placements),
    ]
    return next(
        (
            name
            for name, at in ordered
            if name in _GOTO_KEYS
            and name not in ledger.buildings_confirmed
            and at
            and now - at >= _OVERDUE_FROM * _construction_seconds(name)
        ),
        None,
    )


# With so little room left, a house nobody finishes stops the town.
_HOUSES_MATTER_FROM = 4
_CREW_FOR_A_HOUSE = 2


def _unfinished_houses(ledger: ActionLedger, now: float) -> list[_PendingPlacement]:
    """Paid houses that should stand by now, though the population limit has not risen."""
    cap = (ledger.population or (0, 0))[1]
    return [
        site for site in ledger.sites
        if site.is_house
        and site.home_offset is not None
        and site.noted_at is not None
        and 0 < cap <= site.cap_before
        and now - site.noted_at >= _HOUSE_OVERDUE_FROM * _construction_seconds(_HOUSE_CLASS)
    ]


async def _handle_check_building(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Open the panel of a building that should stand: its name there proves it."""
    ledger = current_ledger()
    name = _overdue_building(ledger, _now())
    if name is None:
        return ActionResult(False, "no building is overdue")
    ledger.defer_action(CHECK_BUILDING, _CHECK_AGAIN_SECONDS, "just looked")
    if name == _HOUSE_CLASS:
        # No key opens a house: the population limit tells whether it stands. Two paid ones
        # had lost their builder, and the town stood at 55/55 for minutes (25 December).
        ledger.defer_action(CHECK_BUILDING, _CREW_AGAIN_SECONDS, "a crew is on its way")
        sent = await _crew_to_site(name)
        return ActionResult(sent > 0, f"{sent} sent to finish a house")
    bought = ledger.building_purchases.get(name)
    placed = next((p for p in ledger.pending_placements if p.building_class == name), None)
    since = bought.purchased_at if bought else (placed.noted_at if placed else None)
    key, modifiers = _GOTO_KEYS[name]
    # The key does nothing while only a foundation stands, so a panel left open by a click
    # on that foundation passed for proof: the Castle Age was ordered in vain (23 December).
    if ledger.selected_unit == name:
        await execute_action({"type": "press", "key": "h", "intent": f"Look away ({intent})"})
    # "Select all" takes a foundation too, and its panel says "Market": the Castle Age was
    # ordered in vain at 28:14, and nobody was sent to finish it (match SS).
    missing = await _open_panel(name, key, modifiers, intent, in_place=False)
    waited = _now() - (since or _now())
    log.info("building_checked", building=name, stands=missing is None, waited=round(waited))
    if missing is not None and name in _BUILT_BY_A_CREW:
        await _crew_to_site(name)
    if missing is None:
        record_confirmed_buildings([name])
        if bought is None:
            ledger.pending_placements = [
                p for p in ledger.pending_placements if p.building_class != name
            ]
        return ActionResult(True, f"the {name} stands")
    if bought is not None and waited >= _OVERDUE_UNTIL * _construction_seconds(name):
        del ledger.building_purchases[name]
        detail = "never finished; to be built anew"
        ledger.record_outcome(
            ActionOutcome(bought.operation_id, f"build_{name}", "failed", detail)
        )
    return ActionResult(True, f"no {name} yet")


def _time_for_far_sheep(ledger: ActionLedger, now: float) -> bool:
    """Whether sheep wait out of view and the Town Center can do without orders meanwhile."""
    if not ledger.wants_far_sheep() or not ledger.far_sheep.waiting():
        return False
    ordered = sum(
        p.unit == "villager" for p in (*ledger.pending_training, *ledger.queued_training)
    )
    begun = ledger.tc_progress_at
    return ordered > 1 or (
        ordered == 1 and begun is not None and now - begun <= _TRIP_BEGINS_WITHIN
    )


# The villagers stay in at least this long, and as long as enemies stand in the base. They
# were once sent out after 40 s among twenty knights: 24 villagers, 2 left 45 s later.
_BELL_SECONDS = 10.0
# But no longer than this: 38 idle villagers cost 750 resources in a game minute, what 15
# of them are worth. Enemies stood at the edge of the base for minutes, twice (23 December).
# A minute at a time was worse: 30 villagers sheltered for four game minutes with 17 food in
# the bank, and the second raid met no new soldiers (two matches, 23 December).
_BELL_LONGEST_SECONDS = 30.0
# A ring that still leaves nearly everyone at work after this long only switched off a bell
# that was still on. Every second ring did, and the raid killed them on the farms: 30
# villagers, 23 a minute later (23 December).
# Cutters far out take 6 to 8 s to go in: after 5 s 16 of 17 still counted as at work, and
# the second ring sent them back among 14 archers (match YY). At 9 s it was 60% at most.
_BELL_HEARD_WITHIN = 9.0
# With so many soldiers at the Town Center the villagers work on until some of them die.
_SOLDIERS_TO_WORK_BEHIND = 6
# With _FEW_SOLDIERS or more they work on even then: eight archers had 37 villagers called off
# their work for a minute, 22 of them outside a full Town Center, behind 17 soldiers, while
# 470 food lay unspent (23 December).
_BELL_UNHEARD = 0.85
# How long they then work at least; less when villagers die again.
_BELL_PAUSE_SECONDS = 45.0
_BELL_PAUSE_DYING_SECONDS = 12.0
# So few soldiers don't go to meet a troop in the base: one by one they only die. They
# stand at the Town Center, under its arrows, until there are more. Ten went out to the
# raid that comes at minute 21, twice, and were dead in half a minute (23 December).
_FEW_SOLDIERS = 14
# Fewer than this many still fight beside the Town Center: 25 walked out to both enemies'
# armies at once and were dead in 30 s, and the arrows of 15 villagers inside never helped.
_FEW_TO_GO_OUT = 30


def _bell_wanted(ledger: ActionLedger, now: float) -> bool:
    """Whether villagers are dying whom the Town Center can take in, or are about to: a
    troop attacks the base and there are few soldiers.

    Never for a lone enemy: one spearman once had the bell rung and the whole economy
    stopped. In the Dark Age only once villagers die: horsemen killed eleven of 25 while
    the bell waited for the Feudal Age (24 December).
    """
    if _bell_unheard(ledger, now):
        return True
    dying = ledger.base_watch.villagers_dying(now)
    pause = _BELL_PAUSE_DYING_SECONDS if dying else _BELL_PAUSE_SECONDS
    rested = ledger.bell_ended_at is None or now - ledger.bell_ended_at >= pause
    return (
        ledger.bell_rung_at is None
        and rested
        and ledger.age_known
        and (dying or ledger.current_age != "Dark Age")
        and (
            # Two archers outside the walls once stopped the work of 28 (23 December). But a
            # ring only drawn keeps nobody out: six died before the bell (24 December).
            (dying and (not ledger.walls_drawn or ledger.base_watch.raided(now) or ledger.base_watch.many_dying(now)) and (_few_soldiers(ledger) or not ledger.population_known or ledger.villagers is None))
            or (
                # Behind walls the town works on until somebody is hurt.
                not ledger.walls_drawn
                and ledger.base_watch.raided(now)
                and _few_soldiers(ledger, _SOLDIERS_TO_WORK_BEHIND)
            )
        )
    )


def _bell_unheard(ledger: ActionLedger, now: float) -> bool:
    """Whether the bell was rung and nearly all villagers are still at work."""
    rung, working = ledger.bell_rung_at, ledger.bell_working
    return (
        rung is not None
        and now - rung >= _BELL_HEARD_WITHIN
        and working >= _FEW_SOLDIERS
        and sum(ledger.worker_counts.values()) > working * _BELL_UNHEARD
    )


def _few_soldiers(ledger: ActionLedger, enough: int = _FEW_SOLDIERS) -> bool:
    """Whether the soldiers are known to be too few to meet a troop."""
    if ledger.villagers is None or not ledger.population_known:
        return False
    return ledger.population[0] - ledger.villagers < enough


def _bell_done(ledger: ActionLedger, now: float) -> bool:
    rung = ledger.bell_rung_at
    return (
        rung is not None
        and now - rung >= _BELL_SECONDS
        and (
            not ledger.base_watch.enemies_stand(now)
            or (now - rung >= _BELL_LONGEST_SECONDS and not ledger.base_watch.villagers_dying(now))
        )
    )


# A sighting of enemies at the base older than this may no longer show where they are.
_THREAT_MAX_AGE_SECONDS = 4.0


def _current_threat(ledger: ActionLedger, now: float) -> Threat | None:
    """The enemies at the base, while the place they were seen in still holds."""
    threat = ledger.threat
    if threat is None or now - threat.at > _THREAT_MAX_AGE_SECONDS:
        return None
    moved = threat.input_revision not in (None, ledger.input_revision)
    return None if moved else threat


def observe_hud(
    population: int,
    population_cap: int,
    resources: Mapping[str, int],
    *,
    idle_present: bool | None = None,
    idle_count: int | None = None,
    known_resources: frozenset[str] | None = None,
    population_known: bool = True,
    input_revision: int | None = None,
    villagers: int | None = None,
    worker_counts: Mapping[str, int] | None = None,
) -> None:
    """Feed this turn's HUD reading into the build gates.

    Settle pending operations against the previous HUD baseline before replacing
    that baseline. Unknown fields remain unknown; a small net drop is not proof
    that a purchase failed or succeeded.
    """
    current_ledger().snapshot_count += 1
    fresh_resources = (
        resources
        if known_resources is None
        else {name: value for name, value in resources.items() if name in known_resources}
    )
    ledger = current_ledger()
    ledger.resource_trace = ledger.resource_trace.with_reading(
        ResourceReading(ledger.snapshot_count, _now(), MappingProxyType(dict(fresh_resources)))
    )
    food_now = fresh_resources.get("food")
    food_before = (ledger.resources or {}).get("food")
    if food_now is not None and food_before is None:
        ledger.food_progress_at = _now()
    if villagers is not None and ledger.last_known_villagers is None:
        ledger.tc_progress_at = _now()
    # Both readings are passed in, not read off the gates: settlement runs
    # BEFORE the snapshot is replaced, which is the ordering the deltas need.
    claimed_spend = current_ledger().claimed_spend
    food_claimed_before = sum(
        amount for (kind, _, _), amount in claimed_spend.items() if kind == "food"
    )
    _settle_pending_placements(
        fresh_resources,
        population_cap if population_known else None,
        claimed_spend,
        input_revision=input_revision,
    )
    purchased_house = ledger.building_purchases.get(_HOUSE_CLASS)
    if (
        purchased_house is not None
        and population_known
        and population_cap >= purchased_house.cap_before + _HOUSE_CAP_STEP
    ):
        record_confirmed_buildings([_HOUSE_CLASS])
    _expire_unfinished_purchases()
    _forget_finished_foundations()
    _settle_pending_research(fresh_resources, claimed_spend, input_revision=input_revision)
    _settle_pending_training(
        fresh_resources,
        claimed_spend,
        input_revision=input_revision,
        villagers_now=villagers,
        population_now=population if population_known else None,
    )
    _reconcile_queued_training(population if population_known else None, villagers)
    _settle_pending_assignment(
        idle_present,
        idle_count,
        worker_counts,
        input_revision=input_revision,
        villagers=villagers,
    )
    food_claimed_after = sum(
        amount for (kind, _, _), amount in claimed_spend.items() if kind == "food"
    )
    ambiguous_food = any(
        kind == "food"
        for purchase in (*ledger.pending_training, *ledger.pending_research)
        for kind, _ in purchase.cost
    )
    if food_now is not None and food_before is not None:
        if ambiguous_food:
            # A spend can hide income but never fake it: food that rose was gathered.
            # Live, an unsettled villager order froze this clock until the run stopped.
            if food_now > food_before:
                ledger.food_progress_at = _now()
        else:
            income = food_now - food_before + food_claimed_after - food_claimed_before
            if 0 < income <= 300:
                ledger.food_gathered += income
                ledger.food_progress_at = _now()
    active_snapshots = (
        [p.noted_at_snapshot for p in current_ledger().pending_placements]
        + [p.noted_at_snapshot for p in current_ledger().pending_research]
        + [p.noted_at_snapshot for p in current_ledger().pending_training]
    )
    oldest = min(active_snapshots, default=current_ledger().snapshot_count + 1)
    current_ledger().claimed_spend = {
        key: amount for key, amount in claimed_spend.items() if key[2] >= oldest
    }
    current_ledger().population = (population, population_cap)
    current_ledger().population_known = population_known
    if population_known:
        current_ledger().last_known_population = population
    current_ledger().resources = dict(resources)
    current_ledger().known_resources = (
        frozenset(resources) if known_resources is None else known_resources
    )
    current_ledger().idle_present = idle_present
    current_ledger().idle_count = idle_count
    ledger.base_watch.note_counts(
        _now(), villagers, population if population_known else None
    )
    if villagers is not None:
        if ledger.last_known_villagers is not None and villagers > ledger.last_known_villagers:
            ledger.tc_progress_at = _now()
        ledger.last_known_villagers = villagers
        ledger.villagers_read_at = _now()
    ledger.villagers = villagers
    ledger.worker_counts = dict(worker_counts or {})
    ledger.hud_revision = ledger.input_revision if input_revision is None else input_revision
    if villagers is not None:
        ledger.villagers_ordered = (
            villagers
            + sum(pending.unit == "villager" for pending in ledger.pending_training)
            + sum(queued.unit == "villager" for queued in ledger.queued_training)
        )


def hud_reading_superseded(input_revision: int | None) -> bool:
    """Whether a reading predates the input revision of the HUD baseline already applied.

    OCR can finish a capture taken before an input after the refresh that followed
    the input. Applying it moved the baseline back past a go-to press and refused
    49 training and 2 research orders in one game ("no resource baseline").
    """
    return input_revision is not None and input_revision < current_ledger().hud_revision


def _settle_pending_assignment(
    idle_present: bool | None,
    idle_count: int | None,
    worker_counts: Mapping[str, int] | None = None,
    *,
    input_revision: int | None,
    villagers: int | None = None,
) -> None:
    """Require a matching worker-count increase, and that the villager left its place."""
    ledger = current_ledger()
    pending = ledger.pending_assignment
    if pending is None or ledger.snapshot_count <= pending.noted_at_snapshot:
        return
    observed_revision = ledger.input_revision if input_revision is None else input_revision
    if observed_revision < pending.command_revision:
        return
    counts = worker_counts or {}
    workers_now = counts.get(pending.resource)
    if idle_count is not None and villagers is not None and pending.villagers_before is not None:
        # One born meanwhile stands idle too, in the place of the one that left.
        idle_count -= max(villagers - pending.villagers_before, 0)
    if (
        workers_now is not None
        and pending.workers_before is not None
        and workers_now > pending.workers_before
        and _left_its_place(pending, idle_present, idle_count, counts)
    ):
        ledger.pending_assignment = None
        ledger.record_outcome(
            ActionOutcome(
                pending.operation_id,
                pending.action,
                "confirmed",
                "worker count increased and the villager left its place",
            )
        )
        return
    if _now() < pending.settle_deadline:
        return
    if (
        workers_now is None
        and pending.source is None
        and idle_count is not None
        and pending.idle_count_before is not None
        and idle_count < pending.idle_count_before
    ):
        # Nothing else speaks for it, but an idle villager did get to work.
        ledger.pending_assignment = None
        ledger.record_outcome(
            ActionOutcome(
                pending.operation_id,
                pending.action,
                "confirmed",
                "idle count fell; the worker count is unreadable",
            )
        )
        return
    # An inconclusive assignment must not monopolize the single dispatch slot.
    # Keep its outcome uncertain for scoring, then let it be retried after a cooldown.
    ledger.pending_assignment = None
    ledger.defer_action(pending.action, _ASSIGNMENT_RETRY_DELAY, "assignment not confirmed")
    if pending.operation_id in ledger.uncertain_operations:
        return
    ledger.record_outcome(
        ActionOutcome(
            pending.operation_id,
            pending.action,
            "uncertain",
            f"worker assignment to {pending.target_id} not confirmed",
        )
    )


def _confirm_by_job(pending: _PendingAssignment, job_before: ResourceKind | None) -> None:
    """Confirm a gathering order once the panel names the villager's new job.

    The panel renames a villager as soon as it takes the order ("Lumberjack"), seconds
    before the worker counts move. A villager that had this job already proves nothing.
    """
    ledger = current_ledger()
    if (
        ledger.pending_assignment is not pending
        or job_before == pending.resource
        or ledger.selected_job != pending.resource
        or _selection_rejection("villager") is not None
    ):
        return
    ledger.pending_assignment = None
    ledger.record_outcome(
        ActionOutcome(
            pending.operation_id, pending.action, "confirmed", "the panel names the new job"
        )
    )


def _left_its_place(
    pending: _PendingAssignment,
    idle_present: bool | None,
    idle_count: int | None,
    worker_counts: Mapping[str, int],
) -> bool:
    """Whether the ordered villager is gone from where it was.

    A moved worker leaves its old resource's count. An idle one leaves the idle
    count, or nothing says otherwise when the idle badge is unreadable.
    """
    if pending.source is not None:
        source_now = worker_counts.get(pending.source)
        before = pending.source_workers_before
        return source_now is not None and before is not None and source_now < before
    if idle_present is None and idle_count is None:
        return True
    return idle_present is False or (
        idle_count is not None
        and pending.idle_count_before is not None
        and idle_count < pending.idle_count_before
    )


_AGE_REACHED_BY: dict[str, str] = {
    "feudal_age": "Feudal Age",
    "castle_age": "Castle Age",
    "imperial_age": "Imperial Age",
}


def observe_age(age: str | None, *, input_revision: int | None = None) -> None:
    """Sync the observed age; a completed advancement supersedes HUD settlement.

    A reading without the age keeps the last one: the age is read on one HUD
    pass in five. Clearing it there made the age-up and every research
    ineligible on 86% of frames, and refused the Feudal Age at 554 food.
    """
    ledger = current_ledger()
    if not age or age_up_too_recent(age):
        return
    ledger.age_known = True
    ledger.current_age = age
    completed = [
        pending
        for pending in ledger.pending_research
        if _AGE_REACHED_BY.get(pending.name) == age
        and (input_revision is None or input_revision >= pending.spend_revision)
    ]
    ledger.pending_research = [
        pending for pending in ledger.pending_research if pending not in completed
    ]
    for pending in completed:
        _confirm_age_reached(ledger, pending.operation_id, pending.name)
    for name, target_age in _AGE_REACHED_BY.items():
        operation_id = ledger.age_up_paid.pop(name, None) if target_age == age else None
        if operation_id is not None:
            _confirm_age_reached(ledger, operation_id, name)


def age_up_too_recent(age: str) -> bool:
    """Whether `age` was read too soon after its age-up was pressed to have arrived."""
    ledger, now = current_ledger(), _now()
    return any(
        _AGE_REACHED_BY[name] == age and now - pressed_at < game_clock.paced(ledger.min_age_up_seconds)
        for name, pressed_at in ledger.age_up_pressed_at.items()
    )


def _confirm_age_reached(ledger: ActionLedger, operation_id: int, name: str) -> None:
    ledger.researched.add(name)
    ledger.record_outcome(
        ActionOutcome(
            operation_id, _research_action_id(name), "confirmed", "age advancement observed"
        )
    )


def _note_pending_placement(
    building_key: str,
    *,
    menu: str = ECON_MENU,
    point: tuple[int, int] = _NO_POINT,
    amount_before: int | None = None,
    cap_before: int | None = None,
    noted_at_snapshot: int | None = None,
) -> _PendingPlacement | None:
    """Queue an unconfirmed placement for HUD-delta settlement next snapshot."""
    spec = BUILDINGS.get((menu, building_key))
    if spec is None:
        log.debug("placement_pending_dropped", building_key=building_key, reason="unknown")
        return None
    cls = spec.subject
    # The largest cost shows the payment most clearly. All but the Town Center have one.
    (resource, price), *others = sorted(_cost_of(spec), key=lambda item: -item[1])
    if amount_before is None:
        amount_before = (current_ledger().resources or {}).get(resource)
    if (
        amount_before is None
        or not current_ledger().resources_current()
        or resource not in current_ledger().known_resources
    ):
        # No baseline to settle against: the placement stays unconfirmed for good,
        # despite the caller's "settled next turn" detail. Say so.
        log.debug("placement_pending_dropped", building_key=building_key, reason="no baseline")
        return None
    if cap_before is None:
        _, cap_before = current_ledger().population or (0, 0)
    is_house = cls == _HOUSE_CLASS
    placement = _PendingPlacement(
        building_class=cls,
        price=price,
        amount_before=amount_before,
        resource=resource,
        noted_at_snapshot=(
            current_ledger().snapshot_count if noted_at_snapshot is None else noted_at_snapshot
        ),
        cap_before=cap_before,
        selected_by=current_ledger().selected_by,
        point=point,
        settle_deadline=_now()
        + (
            game_clock.real_seconds(_HOUSE_SETTLE_SECONDS)
            if is_house
            else _PLACEMENT_SETTLE_SECONDS
        ),
        noted_at=_now(),
        home_offset=_home_offset(point),
        map_tile=_note_on_map(cls, point),
        other_costs=tuple(others),
        operation_id=current_ledger().new_operation_id(),
        preexisting_entity_ids=frozenset(
            entity_id
            for entity in _detected_entities
            if entity.get("class") == cls and isinstance(entity_id := entity.get("id"), str)
        ),
        spend_revision=current_ledger().input_revision + 1,
    )
    current_ledger().pending_placements.append(placement)
    current_ledger().record_outcome(
        ActionOutcome(placement.operation_id, f"build_{cls}", "pending", "awaiting HUD settlement")
    )
    return placement


def _settle_pending_placements(
    resources: Mapping[str, int],
    cap_now: int | None,
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
    *,
    input_revision: int | None = None,
) -> None:
    """Settle purchases from full HUD cost or completed-house cap evidence.

    An inconclusive reading stays pending after its deadline and records an
    uncertain outcome. The reservation and duplicate guard remain until
    independent evidence resolves the operation.
    """
    if not current_ledger().pending_placements:
        return
    still_pending: list[_PendingPlacement] = []
    outcomes: list[ActionOutcome] = []
    spent = claimed_spend if claimed_spend is not None else {}
    claimed_cap: dict[int, int] = {}
    for pending in current_ledger().pending_placements:
        if input_revision is not None and input_revision < pending.spend_revision:
            still_pending.append(pending)
            continue
        completed_house = (
            pending.is_house and _house_verdict(pending, cap_now, claimed_cap) == "confirmed"
        )
        # Only the first readings after the click can show its payment; a later
        # drop belongs to a later purchase. Completion evidence still counts.
        amount_now = resources.get(pending.resource)
        judged = amount_now is not None and pending.readings < _PLACEMENT_READINGS
        verdict = (
            "confirmed"
            if completed_house
            else _payment_verdict(pending, amount_now, spent)
            if amount_now is not None and judged
            else "undecided"
        )
        if amount_now is not None and judged:
            pending = _with_reading(pending, amount_now)
        if verdict == "undecided" and _never_paid(pending):
            outcomes.append(_refuse_placement(pending))
            continue
        if verdict == "undecided" and _outbid(pending):
            # The ground was free, so its place stays the planner's for the next try.
            detail = f"no {pending.resource} left for it at the click"
            log.warning(
                "build_placement_outbid", building=pending.building_class,
                before=pending.amount_before, deepest=pending.deepest, price=pending.price,
            )
            if pending.map_tile is not None:
                current_ledger().keeper.unplaced(pending.building_class, pending.map_tile)
            outcomes.append(
                ActionOutcome(pending.operation_id, f"build_{pending.building_class}", "failed", detail)
            )
            continue
        if verdict == "undecided" and _now() >= (
            pending.settle_deadline
            + (_HOUSE_ABANDON_SECONDS if pending.is_house else _PLACEMENT_ABANDON_SECONDS)
        ):
            _note_missing_settlement(pending.building_class)
            if pending.map_tile is not None:
                current_ledger().keeper.refused(pending.building_class, pending.map_tile)
            outcomes.append(
                ActionOutcome(
                    pending.operation_id,
                    f"build_{pending.building_class}",
                    "failed",
                    f"placement never seen: no {pending.resource} spent and no building completed",
                )
            )
            log.warning(
                "build_placement_abandoned",
                building=pending.building_class,
                selected_by=pending.selected_by,
                x=pending.point[0],
                y=pending.point[1],
            )
            continue
        if verdict == "undecided":
            still_pending.append(pending)
            if (
                _now() >= pending.settle_deadline
                and pending.operation_id not in current_ledger().uncertain_operations
            ):
                outcomes.append(
                    ActionOutcome(
                        pending.operation_id,
                        f"build_{pending.building_class}",
                        "uncertain",
                        "purchase not verifiable from HUD or building evidence",
                    )
                )
            continue
        evidence = _settlement_evidence(pending, amount_now, cap_now)
        if pending.map_tile is not None:
            keeper = current_ledger().keeper
            settled = keeper.paid if verdict == "confirmed" else keeper.refused
            settled(pending.building_class, pending.map_tile)
        if verdict == "confirmed":
            if completed_house:
                # Population capacity only rises after a house is complete.
                record_confirmed_buildings([pending.building_class])
            else:
                spec = BY_ID[f"build_{pending.building_class}"]
                current_ledger().foundations.append(pending)
                if pending.building_class != "farm":
                    current_ledger().sites.append(pending)
                    if pending.building_class == "mill" and pending.home_offset is not None:
                        current_ledger().mill_offsets.append(pending.home_offset)
                elif pending.home_offset is not None:
                    current_ledger().farm_offsets.append(pending.home_offset)
                if spec.unique or pending.is_house:
                    # Unique prerequisites stay unavailable until construction
                    # is seen. Repeatable farms only need purchase settlement;
                    # another farm can be started while the first is building.
                    current_ledger().building_purchases[pending.building_class] = (
                        _PurchasedBuilding(
                            pending.operation_id,
                            pending.preexisting_entity_ids,
                            pending.cap_before,
                            _now(),
                        )
                    )
                _clear_missing_streak(pending.building_class)
            log.info("build_purchase_confirmed", **evidence)
            outcomes.append(
                ActionOutcome(
                    pending.operation_id,
                    f"build_{pending.building_class}",
                    "confirmed" if completed_house else "purchased",
                    "house capacity observed" if completed_house else "HUD purchase confirmed",
                )
            )
        else:
            _note_missing_settlement(pending.building_class)
            outcomes.append(
                ActionOutcome(
                    pending.operation_id,
                    f"build_{pending.building_class}",
                    "failed",
                    "HUD purchase missing",
                )
            )
            log.warning(
                "build_purchase_missing",
                **evidence,
                selected_by=pending.selected_by,
                x=pending.point[0],
                y=pending.point[1],
            )
    current_ledger().pending_placements = still_pending
    for outcome in outcomes:
        current_ledger().record_outcome(outcome)


def _forget_finished_foundations() -> None:
    """Drop foundations whose buildings could be finished by now."""
    ledger = current_ledger()
    ledger.foundations = [
        foundation
        for foundation in ledger.foundations
        if not _could_be_built(foundation.building_class, foundation.noted_at)
    ]


def _expire_unfinished_purchases() -> None:
    """Drop paid buildings never seen complete, so they stop blocking a rebuild."""
    ledger = current_ledger()
    for cls, purchased in list(ledger.building_purchases.items()):
        limit = _BUILDING_COMPLETION_SECONDS
        if cls == _HOUSE_CLASS:
            # A house whose builder was called away kept the town at 40/40 for two minutes of
            # the game, with 800 food unused and the raid on its way (23 December).
            limit = min(_HOUSE_COMPLETION_SECONDS, _HOUSE_PATIENCE * _construction_seconds(cls))
        if not purchased.purchased_at or _now() - purchased.purchased_at < limit:
            continue
        del ledger.building_purchases[cls]
        if cls == _HOUSE_CLASS:
            ledger.houses_coming = (0, 0.0)  # The first never stood: nobody builds the rest.
            # Two builders shut in between the mill and the berries got house after house, as
            # kept builders and as the idle ones. The next goes to someone at work.
            ledger.builders.clear()
            ledger.idle_may_be_shut_in_until = _now() + _SHUT_IN_SECONDS
        ledger.record_outcome(
            ActionOutcome(
                purchased.operation_id,
                f"build_{cls}",
                "failed",
                f"completion never observed within {round(limit)} s; purchase dropped",
            )
        )
        log.warning("build_completion_never_observed", building=cls, seconds=round(limit))


def _house_verdict(
    pending: _PendingPlacement, cap_now: int | None, claimed: dict[int, int]
) -> Verdict:
    """Confirmed once the population cap has risen by a whole house.

    Never "missing": an unmoved cap means the house may still be under
    construction. `claimed` stops one +10 jump from confirming three pending
    houses — the cap analogue of `spend_by_baseline` (run 3, F-17).
    """
    if cap_now is None:
        return "undecided"
    already = claimed.get(pending.cap_before, 0)
    if cap_now - pending.cap_before - already < _HOUSE_CAP_STEP:
        return "undecided"
    claimed[pending.cap_before] = already + _HOUSE_CAP_STEP
    return "confirmed"


def _with_reading(pending: _PendingPlacement, amount_now: int) -> _PendingPlacement:
    """The placement after one more reading of its resource it can be judged against."""
    lowest = amount_now if pending.lowest is None else min(pending.lowest, amount_now)
    highest = amount_now if pending.highest is None else max(pending.highest, amount_now)
    return replace(
        pending,
        readings=pending.readings + 1,
        lowest=lowest,
        highest=highest,
        deepest=max(pending.deepest, _peak(pending) - amount_now),
    )


def _peak(pending: _PendingPlacement) -> int:
    """The most of its resource there was from just before the click on."""
    return max(pending.amount_before, pending.highest or 0)


def _outbid(pending: _PendingPlacement) -> bool:
    """Whether something cheaper took the wood in the moment of the click. A farm sown anew
    left 119 for a blacksmith of 150; it counted as on order for 70 s and as the Castle
    Age's building for three game minutes (25 December)."""
    return (
        pending.price >= _PRICE_NO_INCOME_HIDES
        and pending.noted_at is not None
        and _now() - pending.noted_at >= _PLACEMENT_PAYMENT_SECONDS
        and pending.readings >= _PLACEMENT_READINGS
        and pending.deepest < pending.price * _LEAST_OF_THE_PRICE
    )


# Between two readings no town gathers this much, or the rest of the price.
_PRICE_NO_INCOME_HIDES = 100
_LEAST_OF_THE_PRICE = 0.6


def _never_paid(pending: _PendingPlacement) -> bool:
    """Whether a placement's payment has had time to leave, never did, and can't be hidden.

    A partial drop stays undecided. So does a resource that rose by the building's
    cost or more: gathering that fast can hide the whole payment. Live, with 14
    villagers on wood (about 8 wood a second), two 25-wood houses read as
    "never paid" and were recorded as refused; both stood 25 s later.
    """
    if pending.noted_at is None or pending.lowest is None or pending.highest is None:
        return False
    waited = _now() - pending.noted_at >= _PLACEMENT_PAYMENT_SECONDS
    enough_readings = pending.readings >= _PLACEMENT_PAYMENT_READINGS
    never_fell = pending.lowest >= pending.amount_before
    income_could_hide_it = pending.highest - pending.amount_before >= pending.price
    return waited and enough_readings and never_fell and not income_could_hide_it


def _refuse_placement(pending: _PendingPlacement) -> ActionOutcome:
    """Fail a placement the game refused, and steer the next one off its ground."""
    _note_missing_settlement(pending.building_class)
    _remember_refused(pending)
    if pending.map_tile is not None:
        current_ledger().keeper.refused(pending.building_class, pending.map_tile)
    log.warning(
        "build_placement_refused",
        building=pending.building_class,
        resource=pending.resource,
        before=pending.amount_before,
        lowest=pending.lowest,
        readings=pending.readings,
        x=pending.point[0],
        y=pending.point[1],
    )
    return ActionOutcome(
        pending.operation_id,
        f"build_{pending.building_class}",
        "failed",
        f"placement refused: no {pending.resource} left after the click",
    )


def _home_offset(point: tuple[int, int]) -> tuple[int, int] | None:
    """`point` relative to the detected Town Center, or None without one in view."""
    tc = _resolve_target_class("town_center")
    if tc is None or point == _NO_POINT:
        return None
    return (point[0] - tc[0], point[1] - tc[1])


def _remember_refused(pending: _PendingPlacement) -> None:
    if pending.home_offset is not None:
        _remember_refused_offset(pending.home_offset)


def _remember_red_previews(building: str, points: Sequence[tuple[int, int]]) -> None:
    """Remember the spots where the game drew the preview of `building` red."""
    for point in points:
        if (offset := _home_offset(point)) is not None:
            _remember_refused_offset(offset)
        if (tile := _tile_of(building, point)) is not None:
            current_ledger().keeper.refused(building, tile)


def _remember_refused_offset(offset: tuple[int, int]) -> None:
    refused = current_ledger().refused_ground
    refused.append(RefusedGround(offset, _now()))
    del refused[:-_REFUSED_PLACEMENTS_KEPT]


def _near_refused(
    point: tuple[int, int],
    home: tuple[int, int] | None,
    reach: float = _REFUSED_PLACEMENT_RADIUS,
) -> bool:
    """Whether `point` is ground the game refused lately, judged from the Town Center."""
    if home is None:
        return False
    since = _now() - _REFUSED_PLACEMENT_SECONDS
    radius = reach * _window_size()[0] / REFERENCE_WIDTH
    return any(
        math.dist(point, (home[0] + dx, home[1] + dy)) <= radius
        for (dx, dy), at in current_ledger().refused_ground
        if at >= since
    )


def _payment_verdict(
    pending: _PendingPlacement, amount_now: int, spend_by_baseline: dict[tuple[str, int, int], int]
) -> Verdict:
    """Whether the HUD delta of the placement's resource covers its cost.

    An unchanged reading is stale OCR, not a miss.

    A full net cost proves payment, and so does a drop short of it by no more than
    the income since could hide (`spend_evidence`). A smaller drop remains
    undecided. The drop must cover the spend already claimed on the same baseline
    as well, so one drop cannot confirm multiple operations.
    """
    baseline = (pending.resource, pending.amount_before, pending.noted_at_snapshot)
    owed = spend_by_baseline.get(baseline, 0) + pending.price
    # From its peak: 282 before, 312 gathered by then and 157 after was a market paid, and it
    # was taken for unpaid (25 December).
    drop = _peak(pending) - amount_now
    if not _paid(pending.resource, owed, drop, pending.noted_at_snapshot):
        return "undecided"
    spend_by_baseline[baseline] = owed
    return "confirmed"


def _paid(kind: Resource, owed: int, drop: int, since_snapshot: int) -> bool:
    """Whether a `drop` since the reading `since_snapshot` pays what is `owed` on it.

    `owed` is everything bought against that reading, this purchase included, so
    income is allowed for on the whole batch. In game 14 four knights bought on one
    reading took food down 214 of their 240; judged alone, the fourth was 26 short
    against an allowance capped at a quarter of its own 60.
    """
    if drop >= owed:
        return True
    allowance = current_ledger().resource_trace.allowance(kind, owed, since_snapshot, _now())
    if drop + allowance < owed:
        return False
    log.info("purchase_paid_under_income", resource=kind, owed=owed, drop=drop, allowance=allowance)
    return True


def _settlement_evidence(
    pending: _PendingPlacement, amount_now: int | None, cap_now: int | None
) -> dict[str, object]:
    """The numbers the settlement judged on, for either log line."""
    if pending.is_house:
        return {
            "building": pending.building_class,
            "cap_before": pending.cap_before,
            "cap_now": cap_now,
        }
    return {
        "building": pending.building_class,
        "resource": pending.resource,
        "before": pending.amount_before,
        "now": amount_now,
        "price": pending.price,
    }


def _note_pending_research(name: str, tech: Tech) -> _PendingResearch | None:
    """Queue a research for HUD settlement next snapshot."""
    before = current_ledger().resources
    cost = _cost_of(RESEARCH[name])
    if (
        before is None
        or not current_ledger().resources_current()
        or any(kind not in current_ledger().known_resources for kind, _ in cost)
    ):
        log.debug("research_pending_dropped", tech=name)
        return None
    pending = _PendingResearch(
        name=name,
        tech=tech,
        before=MappingProxyType(dict(before)),
        cost=cost,
        settle_deadline=_now() + _RESEARCH_SETTLE_SECONDS,
        operation_id=current_ledger().new_operation_id(),
        noted_at_snapshot=current_ledger().snapshot_count,
        spend_revision=current_ledger().input_revision + 1,
    )
    current_ledger().pending_research.append(pending)
    if name in _AGE_REACHED_BY:
        current_ledger().age_up_pressed_at[name] = _now()
    current_ledger().record_outcome(
        ActionOutcome(
            pending.operation_id,
            _research_action_id(name),
            "pending",
            "awaiting HUD settlement",
        )
    )
    return pending


def _research_retry_seconds(name: str) -> float:
    """How long to leave a technology alone after a press that bought nothing.

    Doubles each time: a technology researched before the agent started never shows
    as bought, and loom was pressed 12 times in one game. An age keeps a short limit,
    because missing it for long costs more than the presses.
    """
    misses = current_ledger().research_misses.get(name, 0) + 1
    current_ledger().research_misses[name] = misses
    limit = 100.0 if name in {"feudal_age", "castle_age", "imperial_age"} else 800.0
    return min(_MISSING_SUPPRESS_SECONDS * 2 ** (misses - 1), limit)


def _settle_pending_research(
    resources: Mapping[str, int],
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
    *,
    input_revision: int | None = None,
) -> None:
    """Confirm or report each pending research against the HUD resource drop.

    This is the feedback a raw `press` never had: a keystroke always "succeeds",
    so a greyed-out button looked identical to a working one. Run 2026_08_21_2
    pressed the age-up key 10 times over 4 minutes on that blind spot.
    """
    if not current_ledger().pending_research:
        return
    still_pending: list[_PendingResearch] = []
    outcomes: list[ActionOutcome] = []
    claimed = claimed_spend if claimed_spend is not None else {}
    for pending in current_ledger().pending_research:
        if input_revision is not None and input_revision < pending.spend_revision:
            still_pending.append(pending)
            continue
        verdict = _research_verdict(pending, resources, claimed)
        if verdict == "undecided" and _now() >= pending.settle_deadline:
            verdict = _deadline_verdict(pending, current_ledger().resource_trace)
        if verdict == "undecided":
            overdue = _now() - pending.settle_deadline
            if overdue >= _RESEARCH_ABANDON_SECONDS:
                log.warning(
                    "research_pending_abandoned",
                    action_id=pending.operation_id,
                    tech=pending.name,
                    overdue_s=round(overdue),
                )
            else:
                still_pending.append(pending)
            if overdue >= 0 and pending.operation_id not in current_ledger().uncertain_operations:
                outcomes.append(
                    ActionOutcome(
                        pending.operation_id,
                        _research_action_id(pending.name),
                        "uncertain",
                        "research purchase not verifiable from HUD",
                    )
                )
            continue
        if verdict == "confirmed":
            age_up = pending.name in {"feudal_age", "castle_age", "imperial_age"}
            if age_up:
                current_ledger().age_up_paid[pending.name] = pending.operation_id
            else:
                current_ledger().research_purchases[pending.name] = _now()
            log.info("research_purchase_confirmed", tech=pending.name, age_up=age_up)
            outcomes.append(
                ActionOutcome(
                    pending.operation_id,
                    _research_action_id(pending.name),
                    "purchased",
                    "HUD purchase confirmed; awaiting observed age"
                    if age_up
                    else "HUD purchase confirmed; completion unobserved",
                )
            )
        else:
            retry_in = _research_retry_seconds(pending.name)
            current_ledger().research_blocked_until[pending.name] = _now() + retry_in
            outcomes.append(
                ActionOutcome(
                    pending.operation_id,
                    _research_action_id(pending.name),
                    "failed",
                    "HUD purchase missing",
                )
            )
            log.warning(
                "research_missing",
                tech=pending.name,
                retry_in_s=round(retry_in),
                **dict(pending.cost),
            )
    current_ledger().pending_research = still_pending
    for outcome in outcomes:
        current_ledger().record_outcome(outcome)


def _note_pending_training(unit: str, press_number: int = 1) -> _PendingTraining | None:
    """Queue one unit for HUD settlement, bought by key press `press_number` of its order."""
    before = current_ledger().resources
    cost = _cost_of(UNITS[unit])
    if (
        before is None
        or not current_ledger().resources_current()
        or any(kind not in current_ledger().known_resources for kind, _ in cost)
    ):
        return None
    pending = _PendingTraining(
        unit=unit,
        cost=cost,
        before=MappingProxyType(dict(before)),
        settle_deadline=_now() + _RESEARCH_SETTLE_SECONDS,
        operation_id=current_ledger().new_operation_id(),
        noted_at_snapshot=current_ledger().snapshot_count,
        spend_revision=current_ledger().input_revision + press_number,
    )
    current_ledger().pending_training.append(pending)
    current_ledger().record_outcome(
        ActionOutcome(pending.operation_id, f"train_{unit}", "pending", "awaiting HUD settlement")
    )
    return pending


def _training_batch(spec: ActionSpec, state: PolicyState, wanted: int | None = None) -> int:
    """How many units one order queues: what a share of the uncommitted bank buys, or
    `wanted`, whose price was already weighed against the rest.

    Game 12 queued one unit per order and trained 41 military units in 89
    minutes, ending with 46,000 food banked.
    """
    share = TRAINING_BANK_SHARE if wanted is None and not state.under_attack else 1.0
    affordable = min(
        int(state.uncommitted(kind) * share) // price
        for kind, price in state.civilization.cost_of(spec)
    )
    room = state.population_cap - state.population - state.pending_population
    # The game shares the units out over the selected buildings.
    limit = TRAINING_BATCH_LIMIT * (2 if current_ledger().select_all.several_now else 1)
    if wanted is not None:
        limit = min(limit, wanted)
    return max(1, min(limit, affordable, room))


def _note_training_orders(unit: str, count: int) -> list[_PendingTraining]:
    """Note `count` units against the one HUD baseline their key presses share.

    All are noted before the first press: a press makes the baseline stale, and
    each is judged only on readings taken after its own press.
    """
    orders = [_note_pending_training(unit, number) for number in range(1, count + 1)]
    return [order for order in orders if order is not None]


def _release_unpressed(orders: Sequence[_PendingTraining]) -> None:
    """Drop units of an interrupted order whose key was never pressed."""
    released = {order.operation_id for order in orders}
    ledger = current_ledger()
    ledger.pending_training = [
        item for item in ledger.pending_training if item.operation_id not in released
    ]
    for order in orders:
        ledger.record_outcome(
            ActionOutcome(
                order.operation_id,
                f"train_{order.unit}",
                "cancelled",
                "order interrupted before this unit's key press",
            )
        )


def _settle_pending_training(
    resources: Mapping[str, int],
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
    *,
    input_revision: int | None = None,
    villagers_now: int | None = None,
    population_now: int | None = None,
) -> None:
    still_pending: list[_PendingTraining] = []
    outcomes: list[ActionOutcome] = []
    claimed = claimed_spend if claimed_spend is not None else {}
    ledger = current_ledger()
    villager_gain = (
        max(villagers_now - ledger.last_known_villagers, 0)
        if villagers_now is not None and ledger.last_known_villagers is not None
        else 0
    )
    population_gain = (
        max(population_now - ledger.last_known_population, 0)
        if population_now is not None and ledger.last_known_population is not None
        else 0
    )
    # As in `_reconcile_queued_training`: with the villager digit unreadable, a
    # population gain is a villager unless military production could explain it.
    if villagers_now is None and not _military_in_production(ledger):
        villager_gain = population_gain
    available_villagers = max(
        villager_gain - sum(queued.unit == "villager" for queued in ledger.queued_training), 0
    )
    available_military = max(
        population_gain
        - villager_gain
        - sum(queued.unit != "villager" for queued in ledger.queued_training),
        0,
    )
    for pending in current_ledger().pending_training:
        if input_revision is not None and input_revision < pending.spend_revision:
            still_pending.append(pending)
            continue
        verdict = _cost_verdict(
            pending.cost, pending.before, resources, pending.noted_at_snapshot, claimed
        )
        delivery_proves_purchase = (pending.unit == "villager" and available_villagers > 0) or (
            pending.unit != "villager" and available_military > 0
        )
        if delivery_proves_purchase:
            if pending.unit == "villager":
                available_villagers -= 1
            else:
                available_military -= 1
            if verdict != "confirmed":
                for kind, price in pending.cost:
                    key = (kind, pending.before[kind], pending.noted_at_snapshot)
                    claimed[key] = claimed.get(key, 0) + price
            verdict = "confirmed"
        if verdict == "undecided":
            overdue = _now() - pending.settle_deadline
            if overdue >= _TRAINING_ABANDON_SECONDS:
                log.warning(
                    "training_pending_abandoned",
                    action_id=pending.operation_id,
                    unit=pending.unit,
                    overdue_s=round(overdue),
                )
            else:
                still_pending.append(pending)
            if (
                _now() >= pending.settle_deadline
                and pending.operation_id not in current_ledger().uncertain_operations
            ):
                outcomes.append(
                    ActionOutcome(
                        pending.operation_id,
                        "queue_villager" if pending.unit == "villager" else f"train_{pending.unit}",
                        "uncertain",
                        "training purchase not verifiable from HUD",
                    )
                )
            continue
        status: Literal["confirmed", "failed"] = "confirmed" if verdict == "confirmed" else "failed"
        if status == "confirmed":
            _note_bought(ledger, pending.unit)
            ledger.queued_training.append(_QueuedTraining(pending.unit, pending.operation_id))
        outcomes.append(
            ActionOutcome(
                pending.operation_id,
                "queue_villager" if pending.unit == "villager" else f"train_{pending.unit}",
                "purchased" if status == "confirmed" else "failed",
                "HUD purchase settled",
            )
        )
    current_ledger().pending_training = still_pending
    for outcome in outcomes:
        current_ledger().record_outcome(outcome)


def _note_bought(ledger: ActionLedger, unit: str) -> None:
    """Count a unit whose purchase settled: villagers on their own, soldiers by unit."""
    if unit == "villager":
        ledger.villagers_ordered += 1
    else:
        ledger.units_bought[unit] += 1


def _military_in_production(ledger: ActionLedger) -> bool:
    """Whether any ordered unit that isn't a villager might still arrive."""
    return any(
        item.unit != "villager" for item in (*ledger.queued_training, *ledger.pending_training)
    )


def _reconcile_queued_training(
    population_now: int | None, villagers_now: int | None = None
) -> None:
    """Attribute villager deliveries to villagers, military to other population."""
    ledger = current_ledger()
    previous = ledger.last_known_population
    prior_villagers = ledger.last_known_villagers
    villager_gain = (
        max(villagers_now - prior_villagers, 0)
        if villagers_now is not None and prior_villagers is not None
        else 0
    )
    population_gain = (
        max(population_now - previous, 0)
        if population_now is not None and previous is not None
        else 0
    )
    military_gain = max(population_gain - villager_gain, 0)
    # The small-HUD villager digit can be unreadable while population remains
    # legible. A population gain then proves delivery of a paid villager if the
    # ledger has no competing military production to which to attribute it.
    if villagers_now is None and not _military_in_production(ledger):
        villager_gain = population_gain
        military_gain = 0
    delivered: list[_QueuedTraining] = []
    remaining: list[_QueuedTraining] = []
    for item in ledger.queued_training:
        if item.unit == "villager" and villager_gain:
            delivered.append(item)
            villager_gain -= 1
        elif item.unit != "villager" and military_gain:
            delivered.append(item)
            military_gain -= 1
        else:
            remaining.append(item)
    ledger.queued_training = remaining
    for item in delivered:
        ledger.record_outcome(
            ActionOutcome(
                item.operation_id,
                "queue_villager" if item.unit == "villager" else f"train_{item.unit}",
                "confirmed",
                (
                    "villager HUD count increased"
                    if villagers_now is not None
                    else "population increased with no competing military commitment"
                )
                if item.unit == "villager"
                else "military population delivered",
            )
        )


def _cost_verdict(
    cost: Cost,
    before: Mapping[str, int],
    resources: Mapping[str, int],
    snapshot_count: int,
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
) -> Verdict:
    shortfalls = []
    claimed = claimed_spend if claimed_spend is not None else {}
    for kind, price in cost:
        now = resources.get(kind)
        was = before.get(kind)
        if now is None or was is None:
            return "undecided"
        owed = claimed.get((kind, was, snapshot_count), 0) + price
        shortfalls.append(not _paid(kind, owed, was - now, snapshot_count))
    if any(shortfalls):
        return "undecided"
    for kind, price in cost:
        baseline = before[kind]
        key = (kind, baseline, snapshot_count)
        claimed[key] = claimed.get(key, 0) + price
    return "confirmed"


def _deadline_verdict(pending: _PendingResearch, trace: ResourceTrace) -> Verdict:
    """A research's verdict once its settle deadline has passed.

    By then a purchase has shown as a fall of about its price, even where income
    hid the net drop. Left undecided, an unbought research kept its reservation
    to the end of game 17 (Paladin: 1,675 food and 750 gold), and a later
    unrelated spend could confirm it minutes after the press (Loom in game 16).
    """
    falls = [
        (trace.largest_fall(kind, pending.noted_at_snapshot), price) for kind, price in pending.cost
    ]
    if any(fall is not None and fall < price * _DEADLINE_FALL_SHARE for fall, price in falls):
        return "missing"
    if any(fall is None for fall, _ in falls):
        return "undecided"
    return "confirmed"


def _research_verdict(
    pending: _PendingResearch,
    resources: Mapping[str, int],
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
) -> Verdict:
    """Confirmed once every cost resource has fallen far enough to have paid.

    ANY unchanged cost reading is stale OCR, not a refusal: a frame where food
    updated but gold did not once reported a paid-for age-up as missing.
    """
    return _cost_verdict(
        pending.cost,
        pending.before,
        resources,
        pending.noted_at_snapshot,
        claimed_spend,
    )


def _cost_of(spec: ActionSpec) -> Cost:
    """What the player's civilization pays for an action."""
    return current_ledger().civilization.cost_of(spec)


def _research_action_id(name: str) -> str:
    return RESEARCH[name].id


def _is_pop_capped() -> bool:
    """Whether the HUD shows no population headroom. False with no reading yet."""
    population_reading = current_ledger().population
    if population_reading is None:
        return False
    population, cap = population_reading
    return cap > 0 and population >= cap


def is_pop_capped() -> bool:
    """Whether the HUD says no villager can be queued. False when unread."""
    return _is_pop_capped()


def _clear_missing_streak(building_class: str) -> None:
    """A real purchase proves the build path works — lift any suppression."""
    current_ledger().missing_streaks.pop(building_class, None)
    current_ledger().suppressed_until.pop(building_class, None)


def _note_missing_settlement(building_class: str) -> None:
    """Count a vanished placement; suppress the class after a streak (T-530).

    Run 9 (F-37): 32 consecutive missing farm settlements were retried blindly
    — each one buying an unintended outpost. A streak means something is
    systematically wrong (phantom prerequisite, blocked ground), so stop
    paying for retries and force a pause the LLM can reason about.

    Never suppresses a house while pop-capped: a house is the ONLY way out, so
    the pause becomes a deadlock. Run 2026_08_21_2 sat at 35/35 for the last 10
    minutes of a 25-minute game with houses suppressed 13 times.
    """
    if building_class == _HOUSE_CLASS and _is_pop_capped():
        return
    streak = current_ledger().missing_streaks.get(building_class, 0) + 1
    current_ledger().missing_streaks[building_class] = streak
    if streak >= _MISSING_STREAK_LIMIT:
        current_ledger().suppressed_until[building_class] = _now() + _MISSING_SUPPRESS_SECONDS
        log.warning(
            "build_suppressed",
            building=building_class,
            missing_streak=streak,
            retry_in_s=round(_MISSING_SUPPRESS_SECONDS),
        )


def record_building_sightings(classes: Iterable[str]) -> None:
    """Count one detection frame's building sightings — informational ONLY.

    Sightings never enter buildings_confirmed: a persistent misdetection beats
    any frame-count threshold (run 9, F-36 — a phantom mill unlocked 14
    outposts). Purchase-grade evidence goes through record_confirmed_buildings.
    """
    for cls in set(classes) & GATE_BUILDING_CLASSES:
        current_ledger().building_sightings[cls] = (
            current_ledger().building_sightings.get(cls, 0) + 1
        )


def record_confirmed_buildings(classes: Iterable[str]) -> None:
    """Remember gate-relevant building classes observed as standing.

    A paid placement alone is not a completed prerequisite. The only other
    completion signal is a house's observed population-cap increase.
    Proof the build path works also lifts any T-530 suppression: run 13
    (F-45) kept a class suppressed after it was verified standing because
    only the wood-delta path cleared the streak."""
    proven = set(classes) & GATE_BUILDING_CLASSES
    current_ledger().buildings_confirmed.update(proven)
    for cls in proven:
        counts = current_ledger().building_counts
        counts[cls] = counts.get(cls, 0) + 1
        purchased = current_ledger().building_purchases.pop(cls, None)
        if purchased is not None:
            current_ledger().record_outcome(
                ActionOutcome(
                    purchased.operation_id,
                    f"build_{cls}",
                    "confirmed",
                    "new building entity observed",
                )
            )
        _clear_missing_streak(cls)


# A house shows by the population cap. Another Town Center shows by the selection of all
# of them: the first is always in view, and gets a new ID whenever the view moves.
_SEEN_OTHERWISE = frozenset({_HOUSE_CLASS, "town_center"})


def asked_by_key(building: str) -> bool:
    """Whether "Go to" proves it, which skips foundations: to the eye they look alike."""
    return building in _GOTO_KEYS and building in _BUILT_BY_A_CREW


def _note_several_town_centers() -> None:
    """More than one Town Center was just selected: the one under construction stands."""
    ledger = current_ledger()
    bought = ledger.building_purchases.get("town_center")
    if bought is not None:
        if _could_be_built("town_center", bought.purchased_at or None):
            record_confirmed_buildings(["town_center"])
            log.info("town_center_added", more=ledger.building_counts["town_center"])
    elif not ledger.building_counts.get("town_center"):
        ledger.building_counts["town_center"] = 1  # From before a restart, or the player's.


def record_observed_buildings(entities: Iterable[tuple[str, str]]) -> None:
    """Promote a paid placement only when a matching building ID is new, and the
    building has had time to be built.

    Ownership classification rarely covers buildings. The caller excludes any
    entity identified as another player's.
    """
    ledger = current_ledger()
    observed = tuple(entities)
    purchased = ledger.building_purchases
    completed = {
        cls
        for entity_id, cls in observed
        if cls not in _SEEN_OTHERWISE
        and not asked_by_key(cls)
        and cls in purchased
        and entity_id not in purchased[cls].preexisting_entity_ids
        and _could_be_built(cls, purchased[cls].purchased_at or None)
    }
    record_confirmed_buildings(completed)
    directly_completed = [
        pending
        for pending in ledger.pending_placements
        if _could_be_built(pending.building_class, pending.noted_at)
        and any(
            cls == pending.building_class
            and cls not in _SEEN_OTHERWISE
            and not asked_by_key(cls)
            and entity_id not in pending.preexisting_entity_ids
            for entity_id, cls in observed
        )
    ]
    if directly_completed:
        ledger.pending_placements = [
            pending for pending in ledger.pending_placements if pending not in directly_completed
        ]
        for pending in directly_completed:
            record_confirmed_buildings([pending.building_class])
            ledger.record_outcome(
                ActionOutcome(
                    pending.operation_id,
                    f"build_{pending.building_class}",
                    "confirmed",
                    "new building entity observed",
                )
            )


def _could_be_built(building: str, started_at: float | None) -> bool:
    """Whether a `building` started at `started_at` could be finished by now.

    An unknown start can't rule completion out.
    """
    if started_at is None:
        return True
    return _now() - started_at >= _construction_seconds(building)


def _construction_seconds(building: str) -> float:
    """How long after its placement click a `building` can stand finished."""
    spec = BY_ID.get(f"build_{building}")
    building = game_clock.real_seconds(0 if spec is None else spec.seconds)
    seconds = building + _BUILDER_WALK_SECONDS
    return seconds * current_ledger().construction_time_scale


def confirmed_buildings() -> frozenset[str]:
    """Building classes the agent provably built this game (purchase-grade
    evidence) — copied into GameState each turn so the reactive tier can gate
    Feudal prep and the age-up press on the two-building requirement."""
    return frozenset(current_ledger().buildings_confirmed)


def soldiers_now() -> int:
    """How many soldiers there are, as far as the counts were read."""
    return ledger_policy_state().military or 0


def minimap_enemies() -> tuple[EnemySighting, ...]:
    """Each enemy the minimap has shown this game, as the newest reading shows it."""
    ledger = current_ledger()
    groups = ledger.minimap.groups if ledger.minimap is not None else ()
    return enemy_sightings(groups, ledger.enemy_peaks)


def paid_research() -> frozenset[str]:
    """Technologies, unit upgrades and age-ups the HUD showed paid for this game."""
    ledger = current_ledger()
    return frozenset(ledger.researched | ledger.research_purchases.keys())


def units_bought() -> dict[str, int]:
    """Soldiers whose purchase settled this game, by unit."""
    return dict(current_ledger().units_bought)


def villagers_ordered() -> int:
    """Observed villagers plus confirmed, undelivered orders."""
    return current_ledger().villagers_ordered


def villager_queue_rejection() -> str | None:
    """Explain the hard population and food gates, never a strategy target."""
    ledger = current_ledger()
    ordered = ledger.villagers_ordered
    population, cap = ledger.population or (0, 0)
    if not ledger.population_known:
        reason = "population capacity has not been observed"
    elif (
        population + len(ledger.pending_training) + len(ledger.queued_training)
        >= cap + waiting_for_house(ledger_policy_state(ledger))
    ):
        reason = f"population capacity reached ({population}/{cap}; {ordered} ordered)"
    elif "food" not in ledger.known_resources:
        reason = "food has not been observed"
    else:
        food = (ledger.resources or {}).get("food")
        if food is not None and food - ledger.reservations().get("food", 0) >= _VILLAGER_FOOD_COST:
            return None
        reason = f"villager costs {_VILLAGER_FOOD_COST} food, you have {food}"
    log.info("villager_queue_rejected", reason=reason, ordered=ordered)
    return reason


def sighted_buildings() -> frozenset[str]:
    """Building classes detection has seen persistently but nothing proved —
    context-line information only, never gate evidence (F-36)."""
    return frozenset(
        cls
        for cls, frames in current_ledger().building_sightings.items()
        if frames >= _SIGHTING_MIN_FRAMES
    )


def blocked_actions() -> list[str]:
    """Refusals the LLM cannot work out for itself: suppressed builds, blocked
    researches, then finished ones, alphabetical within each group.

    Read off the gate state rather than the rejection helpers, which log — a
    context line must stay side-effect free. Affordability is absent on purpose:
    the resources sit two lines above it.
    """
    now = _now()
    blocked = [
        f"{cls} (suppressed {round(until - now)}s)"
        for cls, until in sorted(current_ledger().suppressed_until.items())
        if now < until
    ]
    blocked += [
        f"{name} (retryable in {round(until - now)}s)"
        for name, until in sorted(current_ledger().research_blocked_until.items())
        if now < until
    ]
    blocked += [f"{name} (already researched)" for name in sorted(current_ledger().researched)]
    blocked += [f"{name} (paid, awaiting age observation)" for name in current_ledger().age_up_paid]
    blocked += [
        f"{name} (paid, completion unobserved)" for name in current_ledger().research_purchases
    ]
    blocked += [
        f"{name} (paid, awaiting owned-building observation)"
        for name in current_ledger().building_purchases
    ]
    return blocked


def pending_placement_counts() -> Counter[str]:
    """Building classes awaiting HUD settlement, by count."""
    return Counter(p.building_class for p in current_ledger().pending_placements)


def reset_build_gates() -> None:
    """Fresh build-gate state (new game / tests)."""
    global _build_gates
    _build_gates = ActionLedger()


def build_rejection(building_key: str, intent: str = "", *, menu: str = ECON_MENU) -> str | None:
    """Reason this build cannot work right now (logged), or None when allowed.

    The single log site for `build_rejected` — every caller (single-shot build
    handler, tool-loop build composite) shapes its own failure return but shares
    this check + log, so the event schema can't drift.
    """
    reason = _rejection_reason(building_key, menu)
    if reason is not None:
        log.info("build_rejected", building_key=building_key, reason=reason, intent=intent)
    return reason


def _committed(resource: Resource) -> int:
    """What purchases the HUD has not settled yet still owe of `resource`.

    The reading refreshes once per turn, so without this a second build sees
    money the first already spent — run 2026_08_22_2 had 125 wood and committed
    200. Self-limiting: a pending placement is judged by its settle deadline.
    """
    return current_ledger().reservations().get(resource, 0)


def _cost_shortfall(spec: ActionSpec) -> str | None:
    """Why `spec` can't be paid for from what the HUD shows uncommitted, if it can't."""
    resources = current_ledger().resources
    if resources is None:
        return None
    for resource, cost in _cost_of(spec):
        banked = resources.get(resource)
        committed = _committed(resource)
        if banked is None or banked - committed >= cost:
            continue
        if committed:
            return (
                f"{spec.subject} unavailable: costs {cost} {resource} and only "
                f"{banked - committed} is uncommitted ({banked} on the HUD, "
                f"{committed} owed by purchases not yet settled)"
            )
        return f"{spec.subject} unavailable: costs {cost} {resource}, you have {banked}"
    return None


def _unavailable_reason(spec: ActionSpec) -> str | None:
    """Why the player's civilization can't take an action at all, if it can't."""
    civilization = current_ledger().civilization
    if civilization.offers(spec):
        return None
    if spec.id in civilization.free:
        return f"{spec.subject} is free for the {civilization.name}: it is never bought"
    return f"{spec.subject} is not available to the {civilization.name}"


def _rejection_reason(building_key: str, menu: str) -> str | None:
    """Human-readable reasons for the catalog's hard build restrictions."""
    cls = building_class(menu, building_key)
    if cls is None:
        return f"unknown building binding {menu}+{building_key}"
    if unavailable := _unavailable_reason(BUILDINGS[(menu, building_key)]):
        return unavailable
    retry_at = current_ledger().retry_after.get(f"build_{cls}", 0.0)
    if retry_at > _now():
        return f"{cls} build deferred until a fresh verification can succeed"
    suppressed_until = current_ledger().suppressed_until.get(cls, 0.0)
    if _now() < suppressed_until:
        streak = current_ledger().missing_streaks.get(cls, 0)
        return (
            f"{cls} builds suppressed for "
            f"{round(suppressed_until - _now())} more seconds: "
            f"{streak} placements in a row vanished without their cost being spent: "
            "something is systematically wrong (blocked ground, or the "
            "prerequisite isn't really standing)"
        )
    if cls == _HOUSE_CLASS and any(
        pending.building_class == _HOUSE_CLASS for pending in current_ledger().pending_placements
    ):
        return "house placement already pending HUD settlement — don't double-build"
    if cls in current_ledger().building_purchases:
        return f"{cls} was purchased and is awaiting observed construction completion"
    if cls in _UNIQUE_BUILDING_CLASSES:
        if cls in current_ledger().buildings_confirmed and not another_wanted(
            BUILDINGS[(menu, building_key)], ledger_policy_state()
        ):
            return f"{cls} already built: no more needed now"
        if any(p.building_class == cls for p in current_ledger().pending_placements):
            return f"{cls} placement already pending HUD settlement: don't double-build"
    population_reading = current_ledger().population
    if cls == "house" and population_reading is not None:
        _, cap = population_reading
        if cap >= _GAME_POP_CAP_LIMIT:
            return f"house skipped: population cap {cap} is already the game maximum"
    prereqs = _BUILD_PREREQ_CLASS.get((menu, building_key), frozenset())
    missing = prereqs - current_ledger().buildings_confirmed
    if missing:
        return f"{cls} unavailable: requires completed {', '.join(sorted(missing))}"
    if shortfall := _cost_shortfall(BUILDINGS[(menu, building_key)]):
        return shortfall
    # The planner found the forest on the map, and the game's preview took the place; twice in
    # one match the camp was still given up, as the detector saw no tree (25 December).
    ledger = current_ledger()
    planned = ledger.selected_unit == "villager" and any(
        offer[0] == cls for offer in ledger.map_offers.values()
    )
    if (
        menu == ECON_MENU
        and building_key in _RESOURCE_REQUIRED_KEYS
        and not planned
        and _resource_anchor(building_key) is None
    ):
        classes = ", ".join(sorted(_BUILD_ANCHOR_CLASSES[building_key]))
        return (
            f"{cls} skipped: no {classes} visible to build against — a drop-off camp "
            "away from its resource carries nothing; wait for the view to show one"
        )
    spec, state = BUILDINGS[(menu, building_key)], ledger_policy_state()
    if planned and menu == ECON_MENU and building_key in _RESOURCE_REQUIRED_KEYS:
        beside = _BUILD_ANCHOR_CLASSES[building_key]
        state = replace(state, visible_classes=state.visible_classes | beside)
    several = ledger.farm_hands > 1 and ledger.selected_unit is None  # No name in the panel.
    if ledger.selected_unit == "villager" or ledger.group_selected or several:
        # The builder is selected already. The remembered view of the Town Center shows no
        # villager, as they walk: with nobody idle each house was refused at the last click,
        # and the town stood at 20/20 for five minutes (25 December).
        state = replace(state, visible_classes=state.visible_classes | {"villager"})
    if not eligible(spec, state):
        return f"{cls} no longer eligible against the latest observation and reservations"
    return None


# ---------------------------------------------------------------------------
# Coordinate resolution
# ---------------------------------------------------------------------------


def _resolve_target_id(target_id: str) -> tuple[int, int] | None:
    """Resolve target_id to (x, y) coordinates from cached entities."""
    for entity in _detected_entities:
        if entity.get("id") == target_id:
            center = entity.get("center")
            if center:
                return (int(center[0]), int(center[1]))
    return None


def _resolve_target_class(target_class: str) -> tuple[int, int] | None:
    """Resolve a class target; villager clicks require a credible boxed unit."""
    if target_class == "villager":
        return _verified_villager_center()
    for entity in _detected_entities:
        if entity.get("class") == target_class:
            center = entity.get("center")
            if center:
                return (int(center[0]), int(center[1]))
    return None


_MIN_BUILDER_CONFIDENCE = 0.65


def _fresh_spatial_cache(*, static_target: bool = False) -> bool:
    """Tracked boxes are click evidence only briefly after native capture.

    A click on something that doesn't move may use boxes up to
    STATIC_SPATIAL_AGE_SECONDS old, but only boxes seen at the current camera
    position; anything else keeps MAX_SPATIAL_AGE_SECONDS.
    """
    now = time.monotonic()
    camera = current_ledger().camera_revision
    moving_limit, static_limit = current_ledger().spatial_age_limits()
    for entity in _detected_entities:
        capture_id = entity.get("capture_id")
        if not isinstance(capture_id, int) or capture_id < 0:
            continue  # Scripted scenarios and legacy test values have no capture clock.
        captured_at = entity.get("captured_at")
        if not isinstance(captured_at, (int, float)) or captured_at > now + 0.1:
            return False
        age = now - captured_at
        if age <= moving_limit:
            continue
        if not static_target or age > static_limit:
            return False
        if entity.get("camera_revision", camera) != camera:
            return False
    return True


# Herdable animals stand where they are until someone moves them, so a click may
# use their box as long as a building's. Live, 18 sheep clicks in one game were
# refused at the 1 s limit, though the view had been taken after the villager
# was selected and the sheep hadn't moved.
_STILL_ANIMALS = frozenset({"sheep", "goose", "goat", "cow", "buffalo"})
# As the selection panel names them: three water buffaloes beside the Town Center were
# "no sheep", and stayed where they stood (25 December).
_HERD_IN_PANEL = _STILL_ANIMALS | {"water_buffalo", "turkey", "llama", "pig", "zebu"}
_MOVING_TARGETS = MOBILE_CLASSES - _STILL_ANIMALS


def _static_click(action_dict: Mapping[str, object]) -> bool:
    """A building placement, or a click on a target that stays where it is."""
    if action_dict.get("auto_placement"):
        return True
    target = action_dict.get("expected_class") or action_dict.get("target_class")
    return isinstance(target, str) and bool(target) and target not in _MOVING_TARGETS


def _verified_villager_center() -> tuple[int, int] | None:
    target = _verified_villager_target()
    return None if target is None else target[1]


# A click on a villager lands about 0.8 s after the view it was aimed from. In game
# 12, 21 of the first 31 clicks aimed at a villager hit grass, the villager 60-120 px on.
_VILLAGER_CLICK_DELAY = 0.8


def _still_villagers() -> frozenset[str]:
    """Track IDs whose box would move less than half its width before a click lands.

    The speed comes from the capture before, at the same camera position. A
    villager seen only once is not known to be still.
    """
    earlier = {entity.get("id"): entity for entity in _earlier_entities}
    still: set[str] = set()
    for entity in _detected_entities:
        identifier = entity.get("id")
        before = earlier.get(identifier)
        box = _box_of(entity)
        if not isinstance(identifier, str) or before is None or box is None:
            continue
        speed = _speed_between(before, entity)
        if speed is not None and speed * _VILLAGER_CLICK_DELAY <= (box[2] - box[0]) / 2:
            still.add(identifier)
    return frozenset(still)


def _speed_between(before: Mapping[str, object], after: Mapping[str, object]) -> float | None:
    """Pixels per second between two sightings of one track, if the camera stayed put."""
    start, end = before.get("captured_at"), after.get("captured_at")
    first, second = _box_of(before), _box_of(after)
    if (
        before.get("camera_revision") != after.get("camera_revision")
        or not isinstance(start, (int, float))
        or not isinstance(end, (int, float))
        or end <= start
        or first is None
        or second is None
    ):
        return None
    moved = math.dist(
        ((first[0] + first[2]) / 2, (first[1] + first[3]) / 2),
        ((second[0] + second[2]) / 2, (second[1] + second[3]) / 2),
    )
    return moved / (end - start)


class _VillagerCandidate(NamedTuple):
    """A boxed villager a click can reach."""

    clear: bool  # No other object overlaps its click point.
    still: bool  # It was not walking in the capture before.
    confidence: float
    identifier: str
    center: tuple[int, int]

    def preference(self, *, old_view: bool = False) -> tuple[bool, bool, float]:
        """In an old view one that walked is gone, while a covered one is mostly hit."""
        if old_view:
            return (self.still, self.clear, self.confidence)
        return (self.clear, self.still, self.confidence)


# Older than this, a walking villager has left its place in the view.
_WALKED_ON_SECONDS = 0.5


def _view_age() -> float:
    """Seconds since the picture the entities were found in."""
    taken = [entity.get("captured_at") for entity in _detected_entities]
    times = [moment for moment in taken if isinstance(moment, float)]
    return time.monotonic() - max(times) if times else 0.0


@dataclass(frozen=True, slots=True)
class _VillagerBox:
    """A villager detection of this camera position with every field a click needs."""

    identifier: str
    confidence: float
    center: tuple[int, int]
    bbox: tuple[float, float, float, float]

    @property
    def feet(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2, self.bbox[3])

    @property
    def centred(self) -> bool:
        """Whether its center lies in its box, edges included."""
        x, y = self.center
        x0, y0, x1, y1 = self.bbox
        return x0 <= x <= x1 and y0 <= y <= y1


def _villager_box(entity: Mapping[str, object]) -> _VillagerBox | None:
    """`entity` as a sure villager box of the current camera position, or None."""
    identifier = entity.get("id")
    confidence = entity.get("confidence")
    center = entity.get("center")
    bbox = entity.get("bbox")
    if (
        entity.get("class") != "villager"
        or entity.get("raw_class_name", "villager") != "villager"
        or entity.get("camera_revision", current_ledger().camera_revision)
        != current_ledger().camera_revision
        or not isinstance(identifier, str)
        or not identifier
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or confidence < _MIN_BUILDER_CONFIDENCE
        or not isinstance(center, (tuple, list))
        or len(center) != 2
        or not isinstance(bbox, (tuple, list))
        or len(bbox) != 4
        or not all(isinstance(value, (int, float)) for value in (*center, *bbox))
    ):
        return None
    return _VillagerBox(
        identifier,
        float(confidence),
        (int(center[0]), int(center[1])),
        (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
    )


def _verified_villager_target(
    job: VillagerJob | None = None, *, skip: str | None = None, sure: bool = False
) -> tuple[str, tuple[int, int]] | None:
    """Bind the strongest boxed villager a click can reach, never a class guess.

    With a `job`, only a villager standing by that resource (`villager_roles.workers_of`).
    The one named by `skip` is left out: a click on it has just missed. With `sure`, only
    one that stands still and is not covered will do.

    One with a click point clear of other objects is preferred (`targeting.click_point`):
    live, clicks meant for villagers selected the Town Center, a cow and, 28 times
    in game 13, a spearman. A covered one is still used when it is the only choice,
    and one under a HUD panel never. Among those, one standing still is preferred to
    one walking out from under the click. One standing at the agent's unfinished
    foundation is building it, and is left there.
    """
    if not _fresh_spatial_cache():
        return None
    still = _still_villagers()
    scene = snapshot_entities(_detected_entities)
    layout = _layout()
    builders_ground = _builders_ground()
    workers = None if job is None else workers_of(list(_detected_entities), job)
    at_foundations = 0
    candidates: list[_VillagerCandidate] = []
    for entity, snapshot in zip(_detected_entities, scene, strict=True):
        box = _villager_box(entity)
        if box is None or (workers is not None and box.identifier not in workers):
            continue
        if box.identifier == skip:
            continue
        if any(ground.contains(box.feet) for ground in builders_ground):
            at_foundations += 1
            continue
        if not box.centred:
            continue
        found = click_point(snapshot, scene, layout)
        if found is not None:
            candidates.append(
                _VillagerCandidate(
                    found.clear, box.identifier in still, box.confidence, box.identifier, box.center
                )
            )
    if sure:
        candidates = [candidate for candidate in candidates if candidate.clear and candidate.still]
    if not candidates:
        return None
    age = _view_age()
    old_view = age > _WALKED_ON_SECONDS
    chosen = max(candidates, key=lambda candidate: candidate.preference(old_view=old_view))
    log.info(
        "villager_target_chosen",
        job=job,
        target_id=chosen.identifier,
        clear=chosen.clear,
        still=chosen.still,
        view_age=round(age, 2),
        still_candidates=sum(candidate.still for candidate in candidates),
        candidates=len(candidates),
        at_foundations=at_foundations,
    )
    return chosen.identifier, chosen.center


def _builders_ground() -> list[Rect]:
    """Where builders stand at the agent's unfinished foundations, in this view.

    A foundation's ground and one tile around it. A builder clicked away leaves its
    foundation unbuilt: in game 14 the mining camp's builder was picked for a farm
    10 s after placing it, and research at the camp then failed 17 times. Foundations
    are found from the Town Center, so none are known without it in view.
    """
    home = _resolve_target_class("town_center")
    if home is None:
        return []
    tile = _town_center_width() / _TOWN_CENTER_TILES
    ledger = current_ledger()
    grounds: list[Rect] = []
    for placement in (*ledger.pending_placements, *ledger.foundations):
        offset = placement.home_offset
        if offset is None or _could_be_built(placement.building_class, placement.noted_at):
            continue
        center = (home[0] + offset[0], home[1] + offset[1])
        grounds.append(Rect(*_footprint(placement.building_class).around(tile).box_at(center)))
    return grounds


def _to_int(value: object) -> int:
    """Narrow an action-dict value (typed `object`) to int.

    Action dicts come from LLM output via `dict[str, object]` — the runtime
    values are always int / float / str-of-digits at integer call sites,
    but pyright can't prove that without an explicit narrowing.
    """
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"Expected int-coercible value, got {type(value).__name__}")


def _spatial_rejection(action_dict: Mapping[str, object]) -> str | None:
    """Why the detections can't back this click, or None if they can."""
    if not current_ledger().spatial_valid:
        return "spatial observation invalid after camera movement; refresh required"
    if action_dict.get("ground_in_view") == current_ledger().camera_revision:
        return None  # Bare ground stays where it is as long as the view does.
    if not _fresh_spatial_cache(static_target=_static_click(action_dict)):
        return "spatial observation is too old for a dependent click"
    return None


def _note_farm_ground(name: str, *, accepted: bool) -> None:
    """Farms refused again and again ask for a mill with new ground around it."""
    ledger = current_ledger()
    enough = ledger.building_counts.get("farm", 0) >= _FARMS_AT_FIRST
    if (
        name == "farm"
        and enough
        and ledger.ground_watch.placed("mill", accepted=accepted)
    ):
        log.info("ground_used_up", wanted=sorted(ledger.ground_watch.wanted), refused=True)


async def _previewed_placement(
    action_dict: Mapping[str, object], capture: PreviewCapture
) -> tuple[str, tuple[int, int] | None]:
    """The first candidate spot the game's placement preview accepts.

    Nothing is clicked here: the caller clicks the spot this returns.
    """
    if rejection := _spatial_rejection(action_dict):
        return (rejection, None)
    key = str(action_dict.get("building_key", ""))
    menu = str(action_dict.get("menu") or ECON_MENU)
    name = building_class(menu, key) or key
    with action_clock.spent("ground"):
        candidates = placement_candidates(key, menu=menu)[:_PREVIEW_HOVER_LIMIT]
    if not candidates:
        if _site() is not None:
            _note_farm_ground(name, accepted=False)
        return (f"no visible resource or ground for the {name}", None)
    hover = await _hover_candidates(candidates, _footprint(name), capture)
    _remember_red_previews(name, hover.red)
    if hover.any_drawn:
        _note_farm_ground(name, accepted=hover.accepted is not None)
    if hover.accepted is not None:
        log.info(
            "placement_preview_accepted", building=name, point=hover.accepted, tried=hover.tried
        )
        return ("", hover.accepted)
    if not hover.any_drawn:
        if await _build_keys_again(action_dict, name, menu, key):
            return await _previewed_placement({**action_dict, "builder": None}, capture)
        # Live, three markets were clicked with no market on the cursor and refused.
        log.warning("placement_preview_missing", building=name, tried=hover.tried)
        return (f"no {name} on the cursor: its build key didn't take", None)
    log.warning("placement_preview_refused_all", building=name, tried=hover.tried)
    return (
        f"no valid ground in view for the {name}: the preview was red at {hover.tried} spots",
        None,
    )


async def _build_keys_again(
    action_dict: Mapping[str, object], name: str, menu: str, key: str
) -> bool:
    """Select the builder anew and press the build keys again; whether that was possible.

    The game missed a key twice in a row: the archery range never came to the cursor, and
    400 gold lay unspent through the raid at 21:30 (match ten, 24 December). Selecting him
    closes whatever menu the first key left open.
    """
    builder = action_dict.get("builder")
    if not isinstance(builder, str) or builder not in current_ledger().builders:
        return False
    log.info("build_keys_again", building=name, builder=builder)
    presses: tuple[dict[str, object], ...] = (
        {"key": builder, "own_group": True, "opens_menu": True},
        {"key": menu, "opens_menu": True},
        {"key": key, "opens_menu": True},
    )
    for press in presses:
        if not (await _handle_press(press, f"Build keys again ({name})")).success:
            return False
        await asyncio.sleep(_KEYS_AGAIN_PAUSE)
    return True


# Longer than one picture of the game takes, even at 10 a second.
_KEYS_AGAIN_PAUSE = 0.12
# So many spots without a building on the cursor show that there is none.
_SPOTS_WITHOUT_PREVIEW = 2


@dataclass(frozen=True, slots=True)
class _Hover:
    """What hovering the candidates showed."""

    accepted: tuple[int, int] | None
    tried: int
    any_drawn: bool
    red: tuple[tuple[int, int], ...]


async def _hover_candidates(
    candidates: Sequence[tuple[int, int]], footprint: "_Footprint", capture: PreviewCapture
) -> _Hover:
    """Hover each candidate in turn until the game draws an accepting preview.

    The comparison frame is taken with the cursor over the selection panel, where
    the game draws no preview. A spot counts only where a preview appeared: with
    nothing on the cursor no spot is ever red, so "not red" alone proves nothing.
    """
    size = _window_size()
    without = await _capture_hovering(_layout().selection_panel_point, capture)
    any_drawn = False
    red: list[tuple[int, int]] = []
    for tried, point in enumerate(candidates, start=1):
        region = footprint.preview_region(point, size)
        with_preview = await _capture_hovering(
            point, capture, (region.x0, region.y0, region.x1, region.y1)
        )
        reading = read_preview(without, with_preview, region)
        log.debug(
            "placement_preview_hover",
            point=point,
            accepted=reading.accepted,
            red=round(reading.red, 4),
            changed=round(reading.changed, 3),
        )
        any_drawn = any_drawn or reading.drawn
        if reading.accepted:
            return _Hover(point, tried, any_drawn, tuple(red))
        if reading.drawn:
            red.append(point)
            if footprint.preview is PreviewKind.OUTLINE and len(red) == 1:
                _keep_refusal_picture(without, with_preview, region)
        if not any_drawn and tried >= _SPOTS_WITHOUT_PREVIEW:
            return _Hover(None, tried, any_drawn=False, red=())
    return _Hover(None, len(candidates), any_drawn, tuple(red))


def _keep_refusal_picture(
    without: np.ndarray, with_preview: np.ndarray, region: PreviewRegion
) -> None:
    """Save the view with a refused farm drawn in, to see after a match what was in its way."""
    shown = without.copy()
    shown[region.y0 : region.y1, region.x0 : region.x1] = region.crop(with_preview)
    try:
        _REFUSAL_PICTURES.mkdir(parents=True, exist_ok=True)
        Image.fromarray(shown).save(_REFUSAL_PICTURES / f"{int(time.time()) % 20}.jpg")
    except OSError as error:
        log.warning("refusal_picture_not_saved", error=str(error))


async def _capture_hovering(
    point: tuple[int, int],
    capture: PreviewCapture,
    box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """A frame drawn after the cursor moved to `point` and the game redrew; with `box`,
    only that part of it."""
    _check_controls()
    pyautogui.moveTo(*_translate(*point))
    after = time.monotonic() + _PREVIEW_SETTLE_SECONDS
    return await (capture(after) if box is None else _capture_part(capture, after, box))


def _resolve_coords(action_dict: dict[str, object]) -> tuple[str, tuple[int, int] | None]:
    """Resolve action coordinates from auto_placement, targets, or x/y fields.

    Returns (error_detail, coords). error_detail is non-empty on failure.
    auto_placement resolves NOW — against the entity cache as it is at click
    time, after any camera move earlier in the sequence (run 8, F-33).
    """
    if rejection := _spatial_rejection(action_dict):
        return (rejection, None)
    if action_dict.get("auto_placement"):
        key = str(action_dict.get("building_key", ""))
        menu = str(action_dict.get("menu") or ECON_MENU)
        placement = default_build_placement(key, menu=menu)
        if placement is None:
            # A camp's resource left the frame after the pre-flight gate, or no
            # ground in view fits the building. The trailing `h` press in
            # build_menu_steps still clears the open menu.
            name = building_class(menu, key) or key
            return (f"no visible resource or clear ground for the {name}", None)
        return ("", placement)

    target_id = action_dict.get("target_id")
    if target_id:
        bound_revision = action_dict.get("spatial_revision")
        if bound_revision is not None and bound_revision != current_ledger().input_revision:
            return ("target observation crossed another input", None)
        bound_camera = action_dict.get("target_camera_revision")
        if bound_camera is not None and bound_camera != current_ledger().camera_revision:
            return ("target observation crossed a camera change", None)
        bound_capture = action_dict.get("target_capture_id")
        expected_class = action_dict.get("expected_class")
        expected_coords = action_dict.get("expected_coords")
        for entity in _detected_entities:
            if entity.get("id") != target_id:
                continue
            if bound_capture is not None and entity.get("capture_id") != bound_capture:
                return ("target was replaced by a newer capture; prepare again", None)
            if bound_camera is not None and entity.get("camera_revision") != bound_camera:
                return ("target camera revision no longer matches", None)
            if expected_class is not None and entity.get("class") != expected_class:
                return ("target class changed after selection", None)
            if expected_class is not None and entity.get("raw_class_name") not in (
                None,
                expected_class,
            ):
                return ("target class is supported only by visual history", None)
            if entity.get("bbox") is None:
                return ("target has no fresh detected bounding box", None)
            center = entity.get("center")
            if not isinstance(center, (list, tuple)) or len(center) != 2:
                return ("target no longer has a valid center", None)
            coords = (int(center[0]), int(center[1]))
            if expected_coords is not None:
                if not isinstance(expected_coords, (list, tuple)) or len(expected_coords) != 2:
                    return ("invalid bound target coordinates", None)
                if (int(expected_coords[0]), int(expected_coords[1])) != coords:
                    return ("target moved after binding", None)
            scene = snapshot_entities(_detected_entities)
            found = click_point(snapshot_entity(entity), scene, _layout())
            if found is None:
                return ("the target is under the HUD, not on the map", None)
            return ("", found.point)
        log.warning("target_id_not_found", target_id=target_id)
        return (f"target_id '{target_id}' not found in detected entities", None)

    target_class = action_dict.get("target_class")
    if target_class:
        coords = _resolve_target_class(str(target_class))
        if coords is None:
            log.warning("target_class_not_found", target_class=target_class)
            return (f"target_class '{target_class}' not found in detected entities", None)
        return ("", coords)

    x, y = action_dict.get("x"), action_dict.get("y")
    if x is not None and y is not None:
        ix, iy = _to_int(x), _to_int(y)
        if ix == 0 and iy == 0:
            log.warning("placeholder_coords_rejected")
            return ("(0, 0) placeholder coordinates rejected", None)
        return ("", (ix, iy))

    return ("no coordinates, target_id, or target_class provided", None)


def _selection_rejection(expected: str) -> str | None:
    """A navigation key is not proof that the intended command panel opened."""
    ledger = current_ledger()
    if ledger.selected_unit == expected and ledger.selected_at_revision == ledger.input_revision:
        return None
    return (
        f"{expected} selection unverified "
        f"(observed={ledger.selected_unit!r}, revision={ledger.selected_at_revision}, "
        f"input_revision={ledger.input_revision})"
    )


# A second look at the panel waits this long: the first may have come before the game
# had drawn the new selection.
_PANEL_SECOND_LOOK_SECONDS = 0.2


async def _panel_rejection(expected: str) -> str | None:
    """Why the panel doesn't show `expected`, after a second look when the first didn't.

    With it the first look can come early: the old fixed wait of 0.3 s was paid by
    every purchase, and nearly none needed it.
    """
    rejection = _selection_rejection(expected)
    if rejection is None:
        return None
    await _settle(_PANEL_SECOND_LOOK_SECONDS)
    if not await _selection_refresh():
        return rejection
    rejection = _selection_rejection(expected)
    if rejection is not None and expected == "villager":
        await _let_the_idle_out()
    return rejection


_LET_OUT_SECONDS = 15.0


async def _let_the_idle_out() -> None:
    """Send out who sits in the Town Center without a bell.

    New villagers whose gather point lies on the building stay in it. The key for idle ones
    then selects the Town Center: with 700 wood in the bank no barracks, house or farm was
    built for eight game minutes (match eight, 24 December).
    """
    ledger = current_ledger()
    if (
        ledger.selected_unit != "town_center"
        or not ledger.idle_count
        or ledger.bell_rung_at is not None
        or _now() - (ledger.let_out_at or -_LET_OUT_SECONDS) < _LET_OUT_SECONDS
    ):
        return
    ledger.let_out_at = _now()
    pressed = await execute_action(
        {"type": "press", "key": _BACK_TO_WORK_KEYS[0], "intent": "Send out who sits inside"}
    )
    log.info("idle_let_out", idle=ledger.idle_count, success=pressed.success)


async def _boxed_villager_rejection() -> str | None:
    """`_panel_rejection` after a box around a villager. One that took several has no name
    in the panel: a click on the first portrait there leaves that one selected."""
    rejection = await _panel_rejection("villager")
    if rejection is None or current_ledger().selected_unit is not None or _platform == "macos":
        return rejection
    current_ledger().note_selection_input()
    await _mouse_click(*_translate(*_layout().first_portrait), "left")
    if not await _selection_refresh():
        return rejection
    rejection = await _panel_rejection("villager")
    log.info("one_of_several", selected=rejection is None)
    return rejection


async def _settle(seconds: float) -> None:
    """Wait for the game to draw what an input changed."""
    with action_clock.spent("settle"):
        await asyncio.sleep(seconds)


async def _refresh_after_input(action: str, operation_id: int) -> ActionResult:
    """Capture a post-input HUD reading while the caller still owns input."""
    if await _selection_refresh():
        return ActionResult(True, "post-input HUD captured")
    log.warning("post_input_refresh_failed", action=action, action_id=operation_id)
    return ActionResult(False, "post-input HUD refresh unavailable; operation remains pending")


def can_resolve(action_dict: dict[str, object]) -> bool:
    """Whether a targeted action still resolves against the current entity cache.

    Non-targeted actions (press / scroll / wait / detect) carry no target and
    always pass; targeted ones pass only while their entity is still detected.
    Used by the S6 pipeline to drop committed actions gone stale (RTC).
    """
    if not (action_dict.get("target_id") or action_dict.get("target_class")):
        return True
    error, _coords = _resolve_coords(action_dict)
    return not error


def _translate(x: int, y: int) -> tuple[int, int]:
    """Translate screenshot-relative coords to screen-absolute input units."""
    return to_input_point(x, y, _window_offset[0], _window_offset[1], _input_scale)


# ---------------------------------------------------------------------------
# macOS input
# ---------------------------------------------------------------------------

# The button is held this long, so the game sees a press and a release, not one instant.
MAC_CLICK_HOLD_S = 0.04
# Zoom goes as separate one-step scroll events, so each one counts as one zoom step.
MAC_SCROLL_GAP_S = 0.03
# Enough one-step zoom-outs to reach full zoom-out from any zoom.
MAC_FULL_ZOOM_OUT_STEPS = 30
# The scroll direction that zooms in. Flip it if the probe's zoom ladder runs backwards.
MAC_ZOOM_IN_DIRECTION = 1
PLAYER_PLAYS = "the player has the controls, so no input was sent"
GAME_NOT_IN_FRONT = "the game is not the front window, so no input was sent"
MAC_ZOOM_FIXED = "zoom is fixed on macOS so the detector always sees one scale; scroll is disabled"

_MAC_MODIFIER_NAMES: dict[str, str] = {
    "cmd": "command",
    "control": "ctrl",
    "alt": "option",
    "opt": "option",
}
# macOS shortcuts that quit, hide or leave the game. A chord containing one is refused.
_MAC_BLOCKED_CHORDS: tuple[frozenset[str], ...] = tuple(
    frozenset(chord)
    for chord in (
        {"command", "q"},
        {"command", "w"},
        {"command", "h"},
        {"command", "m"},
        {"command", "tab"},
        {"command", "space"},
        {"command", "option", "escape"},
        {"ctrl", "command", "f"},
        {"ctrl", "command", "q"},
        {"ctrl", "up"},
        {"ctrl", "down"},
        {"ctrl", "left"},
        {"ctrl", "right"},
        {"ctrl", "space"},
    )
)
_MAC_BLOCKED_KEYS: frozenset[str] = frozenset({"f11"})  # Show Desktop.


def set_command_button(button: Literal["left", "right"]) -> None:
    """The button that orders units: right by default, left in the Mac game's default."""
    global _command_button
    _command_button = button


def set_modifier_map(pairs: Iterable[tuple[str, str]]) -> None:
    """Map the catalog's modifiers to the Mac game's, e.g. ("ctrl", "command")."""
    global _modifier_map
    _modifier_map = dict(pairs)


def _mac_chord(modifiers: Sequence[str], key: str) -> tuple[list[str], str | None]:
    """The Mac modifiers for a press, and a refusal if the chord is a system shortcut."""
    names = [_MAC_MODIFIER_NAMES.get(name.lower(), name.lower()) for name in modifiers]
    mapped = [_modifier_map.get(name, name) for name in names]
    chord = frozenset([*mapped, key.lower()])
    if key.lower() in _MAC_BLOCKED_KEYS or any(blocked <= chord for blocked in _MAC_BLOCKED_CHORDS):
        return mapped, f"{'+'.join([*mapped, key])} is a macOS system shortcut, so it was not sent"
    return mapped, None


async def _mouse_click(x: int, y: int, button: Literal["left", "right"]) -> None:
    _check_controls()
    with action_clock.spent("input"):
        await _send_click(x, y, button)


# Half the box drawn around a villager: it holds him after a second's walk, and seldom two.
# Tried in the game: six of six, farmers among them (23 December).
_BOX_HALF = (30, 35)


async def _box_around(x: int, y: int) -> None:
    """Select the unit standing here by a small box. It takes units only, where a click
    beside a farmer who had moved selected his farm (6 of 9 orders, 23 December)."""
    _check_controls()
    wide, high = _BOX_HALF
    with action_clock.spent("input"):
        pyautogui.moveTo(x - wide, y - high)
        pyautogui.mouseDown(button="left")
        try:
            await asyncio.sleep(_BOX_STEP_SECONDS)
            pyautogui.moveTo(x, y)
            await asyncio.sleep(_BOX_STEP_SECONDS)
            pyautogui.moveTo(x + wide, y + high)
            await asyncio.sleep(_BOX_STEP_SECONDS)
        finally:
            pyautogui.mouseUp(button="left")  # Never leave the button held.


_BOX_STEP_SECONDS = 0.03  # The game reads the mouse once a frame.


async def _send_click(x: int, y: int, button: Literal["left", "right"]) -> None:
    if _platform != "macos":
        if button == "left":
            pyautogui.click(x, y)
        else:
            pyautogui.rightClick(x, y)
        return
    pyautogui.mouseDown(x, y, button=button)
    try:
        await asyncio.sleep(MAC_CLICK_HOLD_S)
    finally:
        pyautogui.mouseUp(x, y, button=button)  # Never leave the button held.


def _check_controls() -> None:
    """Stop an action the player's take-over caught halfway; `execute_action` reports it."""
    if current_ledger().player_plays:
        raise PermissionError(PLAYER_PLAYS)


def _refresh_input_geometry() -> tuple[int, int, int, int] | None:
    """Read the window's offset, scale and platform once before an input."""
    global _window_offset, _input_scale, _platform
    rect = get_game_window_rect()
    if rect:
        _window_offset = (rect[0], rect[1])
    _input_scale = get_input_scale()
    _platform = game_platform()
    return rect


def _withheld_input() -> ActionResult | None:
    """No input while the player plays. On macOS, input goes only to the game in front:
    Cmd+Tab away to stop the agent."""
    if current_ledger().player_plays:
        log.info("input_withheld", reason="player_plays")
        return ActionResult(False, PLAYER_PLAYS)
    if _platform == "macos" and not game_in_front():
        log.warning("input_withheld", reason="game_not_in_front")
        return ActionResult(False, GAME_NOT_IN_FRONT)
    return None


async def set_absolute_zoom(zoom_steps: int) -> ActionResult:
    """macOS: zoom all the way out, then `zoom_steps` in, so every game starts at one zoom.

    The detector was trained at one scale. A relative zoom from wherever the last game
    ended would give it a different one.
    """
    rect = _refresh_input_geometry()
    if withheld := _withheld_input():
        return withheld
    if rect is None:
        return ActionResult(False, "game window not found")
    width, height = _size_of(rect)
    pyautogui.moveTo(*_translate(width // 2, height // 2))  # Scroll over the map, not the HUD.
    current_ledger().note_camera_input()
    current_ledger().spatial_valid = False
    for direction, steps in (
        (-MAC_ZOOM_IN_DIRECTION, MAC_FULL_ZOOM_OUT_STEPS),
        (MAC_ZOOM_IN_DIRECTION, zoom_steps),
    ):
        for _ in range(steps):
            if withheld := _withheld_input():
                return withheld
            pyautogui.scroll(direction)
            await asyncio.sleep(MAC_SCROLL_GAP_S)
    log.info("zoom_set", zoom_out_steps=MAC_FULL_ZOOM_OUT_STEPS, zoom_in_steps=zoom_steps)
    return ActionResult(True, "ok")


# ---------------------------------------------------------------------------
# Per-type action handlers
# ---------------------------------------------------------------------------

BUILD_PLACEMENT_KEYWORDS = ("place", "build")
# Hotkeys that select and re-center the camera. Coordinates computed before one
# of these no longer point at the same terrain (run 8, F-33). They spend nothing.
CAMERA_KEYS: frozenset[str] = frozenset({"h", ".", ","})
STALE_COORDS_DETAIL = (
    "raw x/y coordinates go stale once the camera moves (a '.'/'h'/',' press "
    "re-centers the view) — use target_class or target_id instead"
)
# How long the game gets to draw a moved view before it is captured. The capture itself
# is drawn after this wait, and a panel read too early is read again.
RESCAN_SETTLE_DELAY = 0.2
PANEL_SETTLE_DELAY = 0.1
DEFAULT_WAIT_MS = 100

# Ring geometry for picking open build ground around the town centre. The base
# clusters on the TC, so the emptiest ring point is almost always valid ground.
BUILD_RING_RADII: tuple[int, ...] = (280, 400, 520, 640)
# Ring for a drop-off camp, measured from the RESOURCE. It has to land adjacent,
# so these hug far tighter than the TC ring above (a tile is ~130px at the
# deployment capture size).
RESOURCE_RING_RADII: tuple[int, ...] = (150, 210, 270)
BUILD_RING_DIRECTIONS: int = 8
BUILD_CLUTTER_RADIUS: int = 160  # entities within this of a candidate = clutter
# Footprint edges in tiles. A building's ground is scaled from the Town Center's
# detected width (4 tiles), so it follows the zoom. Live, 7 farms were refused in
# two minutes: their centres were clear, but a 3x3 farm overlapped the mill.
_FOOTPRINT_TILES: dict[str, int] = {
    "town_center": 4,
    "house": 2,
    "mill": 2,
    "lumber_camp": 2,
    "mining_camp": 2,
    "farm": 3,
    "barracks": 3,
    "archery_range": 3,
    "stable": 3,
    "blacksmith": 3,
    "monastery": 3,
    "market": 4,
    "university": 4,
    "siege_workshop": 4,
    "castle": 4,
    "tower": 1,
}
_DEFAULT_FOOTPRINT_TILES = 3
# Buildings whose placement preview is only their footprint's outline.
_OUTLINE_PREVIEWS = frozenset({"farm"})
_TOWN_CENTER_TILES = _FOOTPRINT_TILES["town_center"]
_MIN_GROUND_STEP = 24  # Frame pixels between points of the open-ground search.
# A map tile is half as tall as it is wide.
_TILE_ASPECT = 0.5
# Spots hovered before giving up on a placement, and how long after a cursor move
# the preview is read: a hover costs one capture, against 6 s for a refused click.
_PREVIEW_HOVER_LIMIT = 8
_REFUSAL_PICTURES = Path("logs/refused_farms")  # At most twenty.
_PREVIEW_SETTLE_SECONDS = 0.15


@dataclass(frozen=True, slots=True)
class _Footprint:
    """A building's ground around its placement point, in frame pixels."""

    half_width: float
    half_height: float
    preview: PreviewKind = PreviewKind.SPRITE

    def preview_region(self, point: tuple[int, int], size: tuple[int, int]) -> PreviewRegion:
        """Where the game draws this building's preview when the cursor is at `point`."""
        return PreviewRegion.around(point, self.half_width, self.half_height, size, self.preview)

    def box_at(self, point: tuple[float, float]) -> Box:
        """The ground this building covers when placed at `point`."""
        x, y = point
        return (
            x - self.half_width,
            y - self.half_height,
            x + self.half_width,
            y + self.half_height,
        )

    def overlaps(self, point: tuple[int, int], box: Box) -> bool:
        return Rect(*self.box_at(point)).intersects(Rect(*box))

    def around(self, margin: float) -> Self:
        """This ground grown by `margin` pixels to the left and right, and by the
        tile-shaped share of it above and below."""
        return replace(
            self,
            half_width=self.half_width + margin,
            half_height=self.half_height + margin * _TILE_ASPECT,
        )


_BLOCKED_CLUTTER = 10  # A candidate inside an entity's box counts as this much clutter.

# Drop-off camps are worthless away from their resource, so they anchor on it
# instead of the town centre. A key absent here keeps the TC anchor.
_BUILD_ANCHOR_CLASSES: dict[str, frozenset[str]] = {
    "r": CLASSES_BY_KIND["wood"],  # lumber camp → tree
    "e": CLASSES_BY_KIND["gold"] | CLASSES_BY_KIND["stone"],  # mining camp → either mine
    "w": frozenset({"berry_bush"}),  # mill → berries
}
# The mill is the only anchored building that still places without its resource:
# it is also the farm unlock and a Feudal prerequisite, and run 12 (F-41) starved
# because only the LLM ever built one.
_ANCHOR_OPTIONAL_KEYS: frozenset[str] = frozenset({"w"})
# Derived, so a newly anchored building waits for its resource by default.
_RESOURCE_REQUIRED_KEYS: frozenset[str] = frozenset(_BUILD_ANCHOR_CLASSES) - _ANCHOR_OPTIONAL_KEYS

# Building classes that can serve as build-gate evidence (see
# record_confirmed_buildings) — every building the agent itself can place.
# Menu-wide, not econ-only: a barracks that cannot become evidence can never
# count toward the Castle Age's two-building requirement.
GATE_BUILDING_CLASSES: frozenset[str] = frozenset(
    cls for menu in _MENU_BUILDINGS.values() for cls in menu.values()
)

# The econ menu's costs by key — the shape the reactive rules' `cost` blocks and
# their drift test read.
_BUILD_WOOD_COST: dict[str, int] = {
    key: BUILDINGS[(ECON_MENU, key)].price("wood") for key in _MENU_BUILDINGS[ECON_MENU]
}

# Menu entries that only exist once a prerequisite building is COMPLETED.
# CRITICAL (user-observed, runs 6-7): without a mill the econ menu re-flows and
# the `A` slot is the OUTPOST — pressing it doesn't no-op, it BUILDS A TOWER.
# This gate is therefore a safety gate, not just an efficiency gate.
_BUILD_PREREQ_CLASS: dict[tuple[str, str], frozenset[str]] = {
    binding: spec.requires for binding, spec in BUILDINGS.items() if spec.requires
}

# One of each is enough for this bot: a second mill/lumber camp is wasted wood
# (run 3 attempted a duplicate mill; run 6's Feudal plan re-emits the lumber
# camp build every turn and relies on this gate to stop once one stands —
# confirmed OR pending, so the settlement lag can't slip a double through).
_UNIQUE_BUILDING_CLASSES: frozenset[str] = frozenset(
    spec.subject for spec in BUILDINGS.values() if spec.unique
)

# Module-level cumulative retry telemetry (resets per process / per game).
# Surfaced via build_placement_retry log lines so the user can grep
# `total_count`/`total_seconds` to see how much turn budget got eaten by
# failed placements.

# Fallback screen size (retina capture) when the window rect is unavailable.
_DEFAULT_SCREEN: tuple[int, int] = (3024, 1672)
# Any real game window is far larger than this; values below it mean the rect is
# bogus (e.g. the MagicMock pyautogui/pygetwindow shim under headless CI, whose
# int() coerces to 1 rather than raising).
_MIN_WINDOW_DIM: int = 320


def _window_size() -> tuple[int, int]:
    """(width, height) of the game window, or ``_DEFAULT_SCREEN`` when unavailable."""
    return _size_of(get_game_window_rect())


def _size_of(rect: tuple[int, int, int, int] | None) -> tuple[int, int]:
    """(width, height) of a window rect, or ``_DEFAULT_SCREEN`` when unavailable.

    Defensive against ``get_game_window_rect`` returning ``None`` or a malformed
    rect whose dimensions are absent, non-numeric, or implausibly small.
    """
    if rect is not None:
        try:
            width, height = int(rect[2]), int(rect[3])
            if width >= _MIN_WINDOW_DIM and height >= _MIN_WINDOW_DIM:
                return width, height
        except (TypeError, ValueError, IndexError):
            pass
    return _DEFAULT_SCREEN


def _layout() -> HudLayout:
    """The HUD panels of the game window, and the map they leave uncovered."""
    return hud_layout_for(*_window_size())


def _footprint_on_map(point: tuple[int, int], footprint: _Footprint | None) -> bool:
    """Whether a building at `point` would lie on uncovered map, where its preview shows.

    Without a footprint only the point itself is judged.
    """
    layout = _layout()
    if footprint is None:
        return layout.on_map(point)
    return layout.clear_of_panels(Rect(*footprint.box_at(point)))


def _clutter_score(point: tuple[int, int]) -> int:
    """Number of detected entities within BUILD_CLUTTER_RADIUS of `point`.

    Lower = emptier ground = more likely a valid building spot. Counting the
    resource itself is deliberate: on a camp's tight ring it makes the emptiest
    candidate the open ground at the forest's edge.

    Distance is to an entity's box (zero inside it), not its centre: the detector
    draws a forest as one large "tree" box whose centre can be hundreds of pixels
    from its edge, and live a house was placed inside such a forest and refused.
    A point inside a box is blocked ground, so it outweighs any amount of nearby
    clutter (_BLOCKED_CLUTTER).
    """
    px, py = point
    r2 = BUILD_CLUTTER_RADIUS * BUILD_CLUTTER_RADIUS
    score = 0
    for entity in _detected_entities:
        bbox = entity.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x0, y0, x1, y1 = (float(value) for value in bbox)
            dx = max(x0 - px, 0.0, px - x1)
            dy = max(y0 - py, 0.0, py - y1)
        elif (center := entity.get("center")) and isinstance(center, (list, tuple)):
            dx, dy = px - float(center[0]), py - float(center[1])
        else:
            continue
        if dx == 0.0 and dy == 0.0:
            score += _BLOCKED_CLUTTER
        elif dx * dx + dy * dy <= r2:
            score += 1
    return score


_UNEXPLORED_BRIGHTNESS = 70.0  # Mean luma of the ground around a candidate, 0-255.
_GROUND_PATCH = (120, 80)  # Frame pixels measured around a candidate.
_LUMA_SHRINK = 4  # The frame is decoded at a quarter size: a patch mean needs no more.


@dataclass(frozen=True, slots=True)
class _Luma:
    pixels: np.ndarray  # Luma, 0-255, at reduced size.
    width: int
    height: int
    scale: float  # Frame pixels per luma pixel.


def _ground_luma_image() -> _Luma | None:
    """The ground frame's luma at reduced size, decoded once per frame."""
    global _ground_luma
    frame = _ground_frame
    if not frame:
        return None
    if _ground_luma is not None and _ground_luma[0] is frame:
        return _ground_luma[1]
    try:
        with Image.open(io.BytesIO(frame)) as image:
            full_width = image.width
            image.draft("L", (image.width // _LUMA_SHRINK, image.height // _LUMA_SHRINK))
            gray = image.convert("L")
            luma = _Luma(
                np.asarray(gray, dtype=np.float32), gray.width, gray.height, full_width / gray.width
            )
    except (OSError, ValueError) as error:
        log.warning("ground_frame_unreadable", error=str(error))
        return None
    _ground_luma = (frame, luma)
    return luma


def _explored(point: tuple[int, int]) -> bool:
    """Whether the ground around `point` is explored, judged by its brightness.

    Unexplored map is black, and the game refuses a building there; detections
    can't show it, since black ground holds no objects. Live, a mill was placed
    in black ground (patch mean 45) and refused. Measured patch means: unexplored
    21-49, explored but fogged 86-118, in sight 122-141. Without a frame every
    point counts as explored.
    """
    luma = _ground_luma_image()
    if luma is None:
        return True
    half_w, half_h = _GROUND_PATCH[0] / 2 / luma.scale, _GROUND_PATCH[1] / 2 / luma.scale
    x, y = point[0] / luma.scale, point[1] / luma.scale
    x0, x1 = max(0, int(x - half_w)), min(luma.width, int(x + half_w) + 1)
    y0, y1 = max(0, int(y - half_h)), min(luma.height, int(y + half_h) + 1)
    if x0 >= x1 or y0 >= y1:
        return True
    patch: np.ndarray = luma.pixels[y0:y1, x0:x1]
    return float(np.mean(patch)) >= _UNEXPLORED_BRIGHTNESS


def _open_ground_candidates(
    anchor: tuple[int, int],
    radii: tuple[int, ...] = BUILD_RING_RADII,
    footprint: _Footprint | None = None,
) -> list[tuple[int, int]]:
    """Explored ring points around `anchor` in the play area, emptiest-first.

    With a `footprint`, a point whose ground overlaps a building, tree or mine
    ranks below every clear one; units walk out of the way, so they never block.
    Without one, only the point itself is judged.
    """
    ax, ay = anchor
    candidates: list[tuple[int, int]] = []
    for radius in radii:
        for i in range(BUILD_RING_DIRECTIONS):
            angle = 2.0 * math.pi * i / BUILD_RING_DIRECTIONS
            point = (int(ax + radius * math.cos(angle)), int(ay + radius * math.sin(angle)))
            # A footprint reaching under the HUD hides its preview there.
            if _footprint_on_map(point, footprint) and _explored(point):
                candidates.append(point)
    home = _refusal_home()
    candidates.sort(
        key=lambda point: (
            _near_refused(point, home),
            _footprint_blocked(point, footprint),
            _clutter_score(point),
        )
    )
    return candidates


def _footprint(building: str | None) -> _Footprint:
    """`building`'s ground diamond, scaled from the Town Center's width."""
    tiles = _FOOTPRINT_TILES.get(building or "", _DEFAULT_FOOTPRINT_TILES)
    width = _town_center_width() * tiles / _TOWN_CENTER_TILES
    preview = PreviewKind.OUTLINE if building in _OUTLINE_PREVIEWS else PreviewKind.SPRITE
    return _Footprint(width / 2, width / 2 * _TILE_ASPECT, preview)


def _town_center_width() -> float:
    """The detected Town Center's width, or the reference share of the frame."""
    for entity in _detected_entities:
        box = _box_of(entity)
        if entity.get("class") == "town_center" and box is not None:
            return box[2] - box[0]
    width, _height = _window_size()
    return REFERENCE_TC_WIDTH * width


def _footprint_blocked(point: tuple[int, int], footprint: _Footprint | None) -> bool:
    """Whether a footprint centred on `point` overlaps a static object's box."""
    if footprint is None:
        return False
    return any(footprint.overlaps(point, box) for box in _obstacle_boxes())


def _obstacle_boxes() -> list[Box]:
    """The ground static objects in view cover, which a building can't overlap.

    An object seen without a box covers its own footprint around its centre.
    """
    boxes: list[Box] = []
    for entity in _detected_entities:
        cls = entity.get("class")
        if cls in MOBILE_CLASSES or not isinstance(cls, str):
            continue
        box = _box_of(entity)
        center = entity.get("center")
        if box is None and isinstance(center, (list, tuple)) and len(center) == 2:
            box = _footprint(cls).box_at((float(center[0]), float(center[1])))
        if box is not None:
            boxes.append(box)
    return boxes


def _box_of(entity: Mapping[str, object]) -> tuple[float, float, float, float] | None:
    """An entity's (x0, y0, x1, y1) box, or None if it has no usable one."""
    bbox = entity.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if not all(isinstance(value, (int, float)) for value in bbox):
        return None
    x0, y0, x1, y1 = (float(value) for value in bbox)
    return (x0, y0, x1, y1)


def _home_anchor() -> tuple[int, int]:
    """The base's screen point: the detected town centre, else the view centre."""
    tc = _resolve_target_class("town_center")
    if tc is not None:
        return tc
    width, height = _window_size()
    return (width // 2, height // 2)


def _resource_anchor(building_key: str) -> tuple[int, int] | None:
    """Center of the resource a drop-off camp should hug, or None if none is visible.

    Nearest to the town centre rather than to the camera, so a camp lands at the
    home forest instead of whichever tree the view happens to show.
    """
    classes = _BUILD_ANCHOR_CLASSES.get(building_key)
    if classes is None:
        return None
    entities: list[object] = list(_detected_entities)
    center = nearest_center_of_classes(entities, classes, _home_anchor())
    if center is None and current_ledger().camp_wanted == "mining_camp" == building_class(
        ECON_MENU, building_key
    ):
        width, height = _window_size()
        return (width // 2, height // 2)  # The view was centred on the minimap's gold.
    return None if center is None else (int(center[0]), int(center[1]))


def default_build_placement(building_key: str, *, menu: str = ECON_MENU) -> tuple[int, int] | None:
    """Screenshot-relative point to start a placement, since the text-only model
    can't see open ground and the schema carries no coordinates.

    A drop-off camp takes the emptiest point on a tight ring around its resource;
    everything else takes the best clear spot of `placement_candidates`. None means
    the camp's resource is off screen, or no ground in view is clear, and the caller
    should skip the turn.
    """
    if planned := _planned_spots(menu, building_key):
        return planned[0]
    if not _is_camp(menu, building_key) and _map_fix() is not None:
        return None  # The planner has the last word on where buildings go.
    resource = _resource_anchor(building_key) if menu == ECON_MENU else None
    if resource is not None:
        candidates = _open_ground_candidates(resource, RESOURCE_RING_RADII)
        # The fallback puts the camp ON its mine, where nothing can be built —
        # a suspect for run 2026_08_22_1's 12 misses. Logged, not guessed at.
        point = candidates[0] if candidates else resource
        log.debug(
            "anchored_placement",
            building_key=building_key,
            anchor=resource,
            point=point,
            offset=round(math.dist(resource, point)),
            candidates=len(candidates),
        )
        return point
    footprint = _footprint(building_class(menu, building_key))
    home = _refusal_home()
    candidates = placement_candidates(building_key, menu=menu)
    return next((point for point in candidates if _clear_ground(point, footprint, home)), None)


def placement_candidates(building_key: str, *, menu: str = ECON_MENU) -> list[tuple[int, int]]:
    """Spots worth hovering, best first, for the game's preview to judge.

    A drop-off camp hugs its resource. Anything else takes a spread of the free
    ground in view, so each hover tests a different place: the detections miss
    bushes, snow-covered trees and the edges of what they box, so the preview has
    the last word. Without free ground, the ring around the Town Center is tried.
    What the base plan says comes first, and the rest only when the game refuses it.
    """
    name = building_class(menu, building_key)
    planned = _planned_spots(menu, building_key)
    mapped = _map_fix() is not None
    if planned:
        apart = 2 * _footprint(name).half_width * _PLAN_SPREAD
        # With the map nothing else is tried, so more of the planner's places are.
        limit = _PREVIEW_HOVER_LIMIT if mapped else _PLANNED_HOVERS
        planned = spread(planned, spacing=apart, limit=limit)
    if mapped and (planned or not _is_camp(menu, building_key)):
        return planned
    if name == "farm" and (planned or _site() is not None or _preview_capture_fn is not None):
        # Never by guess: up to four a match lay anywhere, as the Town Center wasn't whole
        # in view and there was no plan (23 December). The plan knows every free field near a drop-off. The rest was red 40 times of 40,
        # 2.5 s for eight of them, and a farm out of its reach feeds nobody.
        return planned
    others = _unplanned_candidates(building_key, menu)
    return [*planned, *(point for point in others if point not in planned)]


def _unplanned_candidates(building_key: str, menu: str) -> list[tuple[int, int]]:
    """Spots by what is free in view alone."""
    resource = _resource_anchor(building_key) if menu == ECON_MENU else None
    if resource is not None:
        return _open_ground_candidates(resource, RESOURCE_RING_RADII)
    if menu == ECON_MENU and building_key in _RESOURCE_REQUIRED_KEYS:
        return []
    anchor = _home_anchor()
    footprint = _footprint(building_class(menu, building_key))
    free = _free_ground(anchor, footprint)
    if (site := _site()) and building_class(menu, building_key) != "farm":
        edge = _edge_of(building_class(menu, building_key))
        free.sort(key=lambda point: site.in_farm_zone(site.grid.tile(point), edge))
    if free:
        return spread(free, spacing=2 * footprint.half_width, limit=_PREVIEW_HOVER_LIMIT)
    return _open_ground_candidates(anchor, footprint=footprint)


# Hovers spent on the plan's spots, at least this share of a building apart: the next
# best place mostly lies one tile on, and the same unseen bush would refuse it too.
_PLANNED_HOVERS = 5
# With this many places for farms left, the next mill is due: it takes a while to build.
_FIELDS_LEFT = 1
# And not before this many farms stand: the Town Center alone has room for eight.
_FARMS_AT_FIRST = 5
_PLAN_SPREAD = 0.7
# A whole Town Center's box, height by width: 0.60 to 0.76 on 57 screenshots. One cut by
# the edge of the view, or a foundation, would put every tile in the wrong place.
_TOWN_CENTER_SHAPE = (0.57, 0.8)


def _is_camp(menu: str, building_key: str) -> bool:
    """Whether the building is of no use away from its resource."""
    return menu == ECON_MENU and building_key in _RESOURCE_REQUIRED_KEYS


def _serves(menu: str, building_key: str) -> frozenset[str]:
    """The resources the building has to touch."""
    if menu != ECON_MENU:
        return frozenset()
    if building_class(menu, building_key) == "mill" and "mill" in current_ledger().ground_watch.wanted:
        return frozenset()  # This one is for farms, not for the berries.
    return _BUILD_ANCHOR_CLASSES.get(building_key, frozenset())


def _planned_spots(menu: str, building_key: str) -> list[tuple[int, int]]:
    """Where the planner puts the building, best first, as points of the view there is.

    From the match's map when the view can be laid on it. Before there is a map, from the
    base plan of this one view; empty without either."""
    name = building_class(menu, building_key)
    if name is None:
        return []
    serves = _serves(menu, building_key)
    found = _spots_from_the_map(name, serves)
    if found is not None:
        if (
            not found
            and serves
            and building_key in _ANCHOR_OPTIONAL_KEYS
            and not _place_beyond_view(name, serves)
            and not _young_town()
        ):
            found = _spots_from_the_map(name, frozenset()) or []  # No berries: for farms.
        return found
    return _spots_in_view(name, serves, building_key in _ANCHOR_OPTIONAL_KEYS)


def _spots_in_view(name: str, serves: frozenset[str], optional: bool) -> list[tuple[int, int]]:
    """The base plan of the view there is: for a match whose map is not yet begun."""
    site = _site()
    if site is None or name == "town_center":
        return []
    footprint, home = _footprint(name), _refusal_home()
    reach = _REFUSED_FARM_RADIUS if name == "farm" else _REFUSED_PLACEMENT_RADIUS
    if optional and not serves & {n for n, _ in site.resources}:
        serves = frozenset()
    found = base_plan.spots(
        site, name, _edge_of(name),
        lambda point: _footprint_on_map(point, footprint) and _open_to_try(point, home, reach),
        serves,
    )
    log.info(
        "base_plan", building=name, spots=len(found), best=found[0] if found else None,
        town_center=[round(v) for v in site.grid.middle], tile=round(site.grid.tile_width, 1),
    )
    if name == "farm" and not found:
        _log_no_field(site, footprint, home)
    return found


def _log_no_field(
    site: base_plan.Site, footprint: _Footprint, home: tuple[int, int] | None
) -> None:
    """What stood in the way of every field beside the Town Center."""
    why: Counter[str] = Counter()
    for middle in base_plan.fields(site):
        point = site.grid.point(middle)
        if not site.free(middle, _edge_of("farm")):
            why["taken"] += 1
        elif not _footprint_on_map(point, footprint):
            why["off_view"] += 1
        elif _near_refused(point, home, _REFUSED_FARM_RADIUS):
            why["refused"] += 1
        elif not _explored(point):
            why["unexplored"] += 1
    log.info(
        "no_field_left", why=dict(why), town_center=[round(v) for v in site.grid.middle],
        tile=round(site.grid.tile_width, 1), view_age=round(_view_age(), 1),
        things=[(name, *(round(v) for v in box)) for name, _edge, box in site.buildings]
        + [(name, *(round(v) for v in box)) for name, box in site.resources],
    )


def _watch_ground() -> None:
    """Look whether the fields around the mills are full and the trees at the camps gone."""
    ledger, now = current_ledger(), _now()
    if "mill" not in ledger.buildings_confirmed or not ledger.ground_watch.due(now):
        return
    if (site := _site()) is None:
        return
    footprint, trees = _footprint("farm"), CLASSES_BY_KIND["wood"]
    home = _refusal_home()
    fields = base_plan.fields_left(
        site,
        lambda point: _footprint_on_map(point, footprint)
        and _open_to_try(point, home, _REFUSED_FARM_RADIUS),
    )
    # Boxes seen for a moment and refused spots hid fields that were free: in two matches
    # a second mill was paid in the Dark Age, before the third farm.
    farms = max(ledger.building_counts.get("farm", 0), ledger.farm_watch.standing)
    full = fields <= _FIELDS_LEFT and farms >= _FARMS_AT_FIRST
    used_up = {"mill"} if full else set()
    camps = ledger.building_counts.get("lumber_camp", 0)
    # In the Dark Age farms need the wood more: twice a second camp at 7:20 and 8:50 took it,
    # and the Feudal Age came a minute later than with one (23 December).
    # Once that age is paid the wood is free: 16 cutters at one camp brought half their due.
    farms_first = (
        ledger.current_age == "Dark Age"
        and "feudal_age" not in ledger.age_up_paid
        and farms < _FARMS_BEFORE_NEXT_CAMP
    )
    crowded = ledger.worker_counts.get("wood", 0) > _CUTTERS_PER_CAMP * camps
    if (
        camps
        and not farms_first
        and (crowded or base_plan.forest_receded(site, _edge_of("lumber_camp"), camps, trees))
    ):
        used_up.add("lumber_camp")
    standing = {name: ledger.building_counts.get(name, 0) for name in ("mill", "lumber_camp")}
    if ledger.ground_watch.look(used_up, standing, now):
        log.info(
            "ground_used_up", wanted=sorted(ledger.ground_watch.wanted), fields=fields,
            mills=len(site.mills), camps=camps,
        )


def _edge_of(building: str | None) -> int:
    return _FOOTPRINT_TILES.get(building or "", _DEFAULT_FOOTPRINT_TILES)


# ---------------------------------------------------------------------------
# The match's map: buildings are placed from it and noted on it
# ---------------------------------------------------------------------------


def _map_fix() -> world_map.Fix | None:
    """Where the view there is lies on the match's map; None without a map or a clue."""
    keeper = current_ledger().keeper
    if not keeper.snapshot.anchored:
        return None
    size = _window_size()
    # The buildings in view mostly tell; the picture is decoded only when they don't.
    fix = keeper.locate(_detected_entities, b"", size)
    return fix if fix is not None else keeper.locate(_detected_entities, _ground_frame, size)


def _view_on_map(grid: base_plan.Grid) -> base_plan.Site:
    """What the view shows, in the map's tiles."""
    width, height = _window_size()
    buildings: list[tuple[str, int, Box]] = []
    resources: list[tuple[str, Box]] = []
    villagers: list[base_plan.Tile] = []
    for entity in _detected_entities:
        name, box = entity.get("class"), _box_of(entity)
        if not isinstance(name, str) or box is None:
            continue
        if name == "villager":
            if 0.03 * width < box[0] < 0.97 * width and 0.05 * height < box[1]:
                villagers.append(grid.tile(((box[0] + box[2]) / 2, box[3])))
        elif name in MOBILE_CLASSES:
            continue
        elif name in _FOOTPRINT_TILES:
            buildings.append((name, _edge_of(name), box))
        else:
            resources.append((name, box))
    return base_plan.Site(grid, buildings, resources, villagers=villagers)


# Tiles of trees beside a lumber camp that are worth it; the detector finds one in three.
_LEAST_FOREST = 6


def _choice(
    name: str,
    grid: base_plan.Grid,
    serves: frozenset[str],
    also: Callable[[base_plan.Tile], bool] | None,
) -> build_planner.Choice:
    """The planner's places for `name`, on the map: decided beforehand, or now."""
    keeper = current_ledger().keeper
    snapshot = keeper.snapshot
    width, height = _window_size()
    middle = grid.tile((width / 2, height / 2))
    towns = [b.tile for b in snapshot.buildings if b.name == "town_center" and not b.enemy]
    view = _view_on_map(grid)

    def chosen(fits: Callable[[base_plan.Tile], bool] | None) -> build_planner.Choice:
        return build_planner.choose(
            snapshot, keeper.plan, name,
            around=min(towns, key=lambda tile: math.dist(tile, middle), default=(0.0, 0.0)),
            view=middle, standing=view.placed, cells=view.resource_tiles, serves=serves,
            also=fits, enemy=_enemy_direction(), villagers=view.villagers,
        )

    if name != "lumber_camp":
        return chosen(also)

    def at_forest(tile: base_plan.Tile) -> bool:
        return build_planner.trees_near(snapshot, tile, view.resource_tiles) >= _LEAST_FOREST

    choice = chosen(lambda tile: at_forest(tile) and (also is None or also(tile)))
    # The forest lies out of this view, or the scout has yet to find it: a camp at the one
    # tree beside the Town Center was of no use a minute later (25 December).
    if choice.tiles or _young_town() or (also is not None and chosen(at_forest).tiles):
        return choice
    return chosen(also)


# With fewer people a mill is for the berries, wherever they are.
_MILL_FOR_FARMS_FROM = 15


def _young_town() -> bool:
    """Whether it is too early for a mill without berries: at 2:12 one read by mistake had
    it built across the town from the real ones (25 December)."""
    ledger = current_ledger()
    people = (ledger.population or (0, 0))[0]
    return ledger.current_age == "Dark Age" and 0 < people < _MILL_FOR_FARMS_FROM


def _berries_on_map() -> bool | None:
    """Whether the match's map has berries; None without a map."""
    snapshot = current_ledger().keeper.snapshot
    if not snapshot.anchored:
        return None
    return "berry_bush" in {*snapshot.resources.values(), *snapshot.far.values()}


def _place_beyond_view(name: str, serves: frozenset[str]) -> bool:
    """Whether the map has a place at the resource that this view doesn't show: the view
    then goes there. The first mill went up for farms, across the town from the berries."""
    fix = _map_fix()
    return fix is not None and bool(_choice(name, fix.grid, serves, None).tiles)


def _spots_from_the_map(name: str, serves: frozenset[str]) -> list[tuple[int, int]] | None:
    """The planner's places for `name` that the view shows, best first; None when the view
    can't be laid on a map."""
    fix = _map_fix()
    if fix is None:
        return None
    started = time.perf_counter()
    grid, footprint, home = fix.grid, _footprint(name), _refusal_home()
    reach = _REFUSED_FARM_RADIUS if name == "farm" else _REFUSED_PLACEMENT_RADIUS

    def clickable(tile: base_plan.Tile) -> bool:
        point = grid.point(tile)
        return _footprint_on_map(point, footprint) and _open_to_try(point, home, reach)

    chosen = _choice(name, grid, serves, clickable)
    points = [grid.point(tile) for tile in chosen.tiles]
    ledger = current_ledger()
    ledger.map_offers = {
        point: offer for point, offer in ledger.map_offers.items() if offer[0] != name
    } | {point: (name, tile, chosen.source) for point, tile in zip(points, chosen.tiles, strict=True)}
    log.info(
        "map_plan", building=name, spots=len(points), source=chosen.source, located=fix.how,
        best=list(chosen.tiles[0]) if chosen.tiles else None,
        ms=round((time.perf_counter() - started) * 1000, 1),
    )
    return points


def _tile_of(building: str, point: tuple[int, int]) -> base_plan.Tile | None:
    """The map's tile a building clicked at `point` stands on, when that can be told."""
    offer = current_ledger().map_offers.get(point)
    if offer is not None and offer[0] == building:
        return offer[1]
    if point == _NO_POINT or (fix := _map_fix()) is None:
        return None
    half = world_map.FOOTPRINT_TILES.get(building, _DEFAULT_FOOTPRINT_TILES) / 2
    x, y = fix.grid.tile(point)
    return round(x - half) + half, round(y - half) + half


def _note_on_map(building: str, point: tuple[int, int]) -> base_plan.Tile | None:
    """Put a building just clicked down on the map, and say whether the planner chose it."""
    if point == _NO_POINT:
        return None
    ledger = current_ledger()
    offer = ledger.map_offers.get(point)
    tile = _tile_of(building, point)
    if offer is not None and offer[0] == building:
        log.info("planned_placement", building=building, tile=list(offer[1]), source=offer[2])
    else:
        reason = (
            "not from the planner" if tile is not None
            else "view not on the map" if ledger.keeper.snapshot.anchored
            else "no map yet"
        )
        log.info(
            "unplanned_placement", building=building, point=list(point),
            tile=None if tile is None else list(tile), reason=reason,
        )
    if tile is not None:
        ledger.keeper.placed(building, tile)
    return tile


async def _bring_planned_spot(menu: str, building_key: str) -> None:
    """Move the view to the planner's place when the view shows none: the next Town
    Center's lies far off."""
    name, capture = building_class(menu, building_key), _preview_capture_fn
    if name is None or capture is None or (fix := _map_fix()) is None:
        return
    # A Town Center goes where the plan has it, not where this view happens to have room.
    if name != "town_center" and _planned_spots(menu, building_key):
        return
    serves = _serves(menu, building_key)
    tiles = _choice(name, fix.grid, serves, None).tiles
    if not tiles and serves and building_key in _ANCHOR_OPTIONAL_KEYS and not _young_town():
        tiles = _choice(name, fix.grid, frozenset(), None).tiles  # No berries: for farms.
    if not tiles:
        return
    target = fix.grid.point(tiles[0])
    if _footprint_on_map(target, _footprint(name)):
        return
    log.info("view_to_planned_spot", building=name, tile=list(tiles[0]), point=list(target))
    if await _bring_to_centre(target, capture):
        await _spatial_refresh()


def _site() -> base_plan.Site | None:
    """The ground around the Town Center in view, or None when it isn't whole there."""
    width, height = _window_size()
    lowest, highest = _TOWN_CENTER_SHAPE
    whole = [
        box
        for entity in _detected_entities
        if entity.get("class") == "town_center"
        and (box := _box_of(entity)) is not None
        and lowest <= (box[3] - box[1]) / max(box[2] - box[0], 1) <= highest
    ]
    if not whole:
        return None
    home = min(
        whole,
        key=lambda box: math.dist(
            ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), (width / 2, height / 2)
        ),
    )
    grid = base_plan.grid_of(home)
    buildings: list[tuple[str, int, Box]] = []
    resources: list[tuple[str, Box]] = []
    for entity in _detected_entities:
        name, box = entity.get("class"), _box_of(entity)
        if not isinstance(name, str) or box is None or box == home or name in MOBILE_CLASSES:
            continue
        if name in _FOOTPRINT_TILES:
            buildings.append((name, _edge_of(name), box))
        else:
            resources.append((name, box))
    buildings += _hidden_mills(home, grid.tile_width, buildings)
    known, trees = current_ledger().home_food, CLASSES_BY_KIND["wood"]
    remembered: list[tuple[str, Box]] = []
    if not any(name == "berry_bush" for name, _box in resources):
        # The detector misses them now and then; a mill went up four tiles away so.
        remembered += [("berry_bush", box) for box in known.bushes]
    if less_forest([box for name, box in resources if name in trees], known.trees):
        remembered += [("tree", box) for box in known.trees]
    x, y = (home[0] + home[2]) / 2, (home[1] + home[3]) / 2
    resources += [
        (name, (x + x0, y + y0, x + x1, y + y1)) for name, (x0, y0, x1, y1) in remembered
    ]
    villagers = [
        grid.tile((box[0] / 2 + box[2] / 2, box[3]))
        for entity in _detected_entities
        if entity.get("class") == "villager"
        and (box := _box_of(entity)) is not None
        # A camp may stand just outside the view.
        and 0.03 * width < box[0] < 0.97 * width
        and 0.05 * height < box[1]
    ]
    return base_plan.Site(
        grid, buildings, resources, _enemy_direction(), villagers=villagers
    )


def _hidden_mills(
    home: Box, tile: float, buildings: Sequence[tuple[str, int, Box]]
) -> list[tuple[str, int, Box]]:
    """The mills that stand but aren't seen. Behind a market one was not, its fields were built
    over, and six farms fed 37 villagers at 25:00 (25 December)."""
    seen = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for name, _edge, b in buildings if name == "mill"]
    x, y = (home[0] + home[2]) / 2, (home[1] + home[3]) / 2
    edge = _edge_of("mill")
    half = edge * tile / 2
    return [
        ("mill", edge, (x + dx - half, y + dy - half / 2, x + dx + half, y + dy + half / 2))
        for dx, dy in current_ledger().mill_offsets
        if all(math.dist((x + dx, y + dy), spot) > 1.5 * tile for spot in seen)
    ]


def _enemy_direction() -> tuple[float, float] | None:
    """Where the nearest enemy lies from the base, along the map's edges; the middle of
    the map while none shows."""
    ledger = current_ledger()
    groups = ledger.minimap.groups if ledger.minimap is not None else ()
    home = own_base(groups)
    if home is None:
        return None
    enemies = [group.place for group in groups if group.is_enemy]
    x, y = min(enemies, key=lambda place: math.dist(place, home.place), default=(0.5, 0.5))
    return x - home.place[0], y - home.place[1]


def _free_ground(anchor: tuple[int, int], footprint: _Footprint) -> list[tuple[int, int]]:
    """Explored ground anywhere in view where the footprint misses every static object.

    Ground the game refused lately is left out. Best first: see `free_spots`.
    """
    ground = Ground(
        footprint.half_width,
        footprint.half_height,
        _layout().map_bounds,
        step=max(int(footprint.half_height), _MIN_GROUND_STEP),
    )
    home = _refusal_home()

    def allowed(point: tuple[int, int]) -> bool:
        return _footprint_on_map(point, footprint) and _open_to_try(point, home)

    return free_spots(ground, _obstacle_boxes(), allowed, anchor)


def _clear_ground(
    point: tuple[int, int], footprint: _Footprint, home: tuple[int, int] | None
) -> bool:
    """Ground open to try whose footprint misses every detected object."""
    return not _footprint_blocked(point, footprint) and _open_to_try(point, home)


def _open_to_try(
    point: tuple[int, int],
    home: tuple[int, int] | None,
    reach: float = _REFUSED_PLACEMENT_RADIUS,
) -> bool:
    """Explored ground the game hasn't refused lately."""
    return not _near_refused(point, home, reach) and _explored(point)


def _refusal_home() -> tuple[int, int] | None:
    """The Town Center refused ground is recorded against, if any was refused."""
    return _resolve_target_class("town_center") if current_ledger().refused_ground else None


def build_menu_steps(
    building_key: str,
    intent: str,
    *,
    menu: str = ECON_MENU,
    menu_intent: str = "",
) -> list[dict[str, object]]:
    """Menu → building → place → select-TC sequence, for an ALREADY-selected villager.

    The tail every build shares: open a build menu, pick the building, click the
    placement (with `building_key` and `menu` attached so `_handle_click` verifies
    the structure landed), then select the TC so no menu is left open to re-map
    later keystrokes. The placement is resolved AT CLICK TIME (`auto_placement`)
    so a camera move earlier in the sequence can't strand it on stale coordinates
    (run 8, F-33: the mill rose wherever the idle villager stood). `build_steps`
    prepends the villager select.
    """
    return [
        {
            "type": "press",
            "key": menu,
            "opens_menu": True,
            "intent": menu_intent or _MENU_NAMES[menu],
        },
        {
            "type": "press",
            "key": building_key,
            "opens_menu": True,
            "intent": f"Select building ({intent})",
        },
        {
            "type": "click",
            "auto_placement": True,
            # Both, so _handle_click can verify the placement landed.
            "building_key": building_key,
            "menu": menu,
            "intent": f"Place building ({intent})",
        },
        # Always leave the UI in a clean state: a menu left open re-maps later
        # keystrokes (runs 6-7 built phantom outposts through leaked menus).
        # Selecting the TC clears menu/ghost by switching selection; `escape`
        # here OPENED the game menu whenever nothing was left to cancel and
        # paused the game (run 8, F-32).
        {"type": "press", "key": "h", "intent": f"Select TC to clear build UI ({intent})"},
    ]


def research_steps(name: str, intent: str) -> list[dict[str, object]]:
    """Go to the building that researches `name`, then press its panel key.

    Two steps, one place — shared by the single-shot handler and the tool-loop
    composite, exactly as `build_steps` is.
    """
    tech = _TECHS[name]
    return [
        {
            "type": "press",
            "key": tech.goto_key,
            "modifiers": list(tech.goto_modifiers),
            "rescan": True,
            "selection_only": True,
            "intent": f"Go to the {name} building ({intent})",
        },
        {"type": "press", "key": tech.research_key, "intent": f"Research {name} ({intent})"},
    ]


def research_rejection(name: str) -> str | None:
    """Reason this research cannot work now (logged), or None when allowed.

    The counterpart of `build_rejection`: the reason reaches the LLM as the
    action's failure detail, so a technology that has already been paid for — or
    one the HUD proved did not take — is not retried blind.
    """
    reason = _research_rejection_reason(name)
    if reason is not None:
        log.info("research_rejected", tech=name, reason=reason)
    return reason


def _research_rejection_reason(name: str) -> str | None:
    """The gates, in order: unknown name, not available to the civilization,
    already paid for, blocked after a proven miss, already awaiting settlement,
    its building not standing, then affordability."""
    tech = _TECHS.get(name)
    if tech is None:
        return f"unknown technology {name!r}; known: {', '.join(sorted(_TECHS))}"
    if unavailable := _unavailable_reason(RESEARCH[name]):
        return unavailable
    if name in current_ledger().researched:
        return f"{name} is already researched — the HUD showed it paid for"
    if name in current_ledger().research_purchases:
        return f"{name} was paid for; completion is not directly observed"
    if name in current_ledger().age_up_paid:
        return f"{name} was paid for and is awaiting the observed age change"
    blocked_until = current_ledger().research_blocked_until.get(name, 0.0)
    if _now() < blocked_until:
        return (
            f"{name} did not take last time: the cost never left the HUD, so the "
            f"button was greyed out. Satisfy its requirement — retryable in "
            f"{round(blocked_until - _now())} seconds"
        )
    if any(p.name == name for p in current_ledger().pending_research):
        return f"{name} is already awaiting HUD settlement — don't re-press it"
    if tech.requires and tech.requires not in current_ledger().buildings_confirmed:
        return (
            f"{name} is researched at a {tech.requires} and none is confirmed "
            f"standing — build a {tech.requires} first"
        )
    resources = current_ledger().resources
    if resources is None:
        return f"{name} unavailable: no authoritative resource reading yet"
    if shortfall := _cost_shortfall(RESEARCH[name]):
        return shortfall
    if not eligible(RESEARCH[name], ledger_policy_state()):
        return f"{name} no longer eligible against the latest observation and reservations"
    return None


def _select_villager_step(intent: str) -> dict[str, object]:
    """Select the villager that will build, and record how (`selected_by`).

    "." is preferred: it takes an IDLE villager and re-centers the camera, so
    the placement resolves after the jump (F-33). But "." is a no-op when
    nothing is idle, and every build ends by pressing "h" — the Town Center then
    stays selected and the next "q" queues a villager instead of opening the
    menu. Run 2026_08_21_1 lost 19 of 25 placements that way.
    """
    ledger = current_ledger()
    # None = no reading yet.
    by_click = ledger.idle_present is False or _now() < ledger.idle_may_be_shut_in_until
    ledger.selected_by = "click" if by_click else "idle_press"
    if by_click:
        return {
            "type": "click",
            "target_class": "villager",
            "intent": f"Select villager ({intent})",
        }
    return {
        "type": "press",
        "key": ".",
        "rescan": True,
        "intent": f"Select idle villager ({intent})",
    }


def build_steps(
    building_key: str, intent: str, *, menu: str = ECON_MENU
) -> list[dict[str, object]]:
    """Press/click sequence for a build: select a villager → open the economic
    build menu → pick the building → place it.

    Shared by the single-shot build handler (`_handle_build`), the tool-loop
    build composite (`executor_provider.ExecutorProvider._execute_build`), and the housed
    fallback, so the steps live in exactly one place.
    """
    selection = _select_villager_step(intent)
    refresh: list[dict[str, object]] = (
        [{"type": "detect", "intent": f"Refresh builder targets ({intent})"}]
        if selection["type"] == "click"
        else []
    )
    return [*refresh, selection, *build_menu_steps(building_key, intent, menu=menu)]


async def _handle_click(action_dict: dict[str, object], intent: str) -> ActionResult:
    if action_dict.get("auto_placement") and _preview_capture_fn is not None:
        fail_detail, coords = await _previewed_placement(action_dict, _preview_capture_fn)
    else:
        fail_detail, coords = _resolve_coords(action_dict)
    if coords is None:
        log.warning("click_no_coords", action=action_dict)
        return ActionResult(False, fail_detail)

    x, y = coords
    screen_x, screen_y = _translate(x, y)
    building_key = action_dict.get("building_key")
    menu = str(action_dict.get("menu") or ECON_MENU)
    if isinstance(building_key, str) and (
        rejection := build_rejection(building_key, intent, menu=menu)
    ):
        return ActionResult(False, rejection)
    pending = (
        _note_pending_placement(building_key, menu=menu, point=(x, y))
        if isinstance(building_key, str)
        else None
    )
    if isinstance(building_key, str) and pending is None:
        return ActionResult(False, "fresh HUD resource baseline unavailable before placement")
    before_revision = current_ledger().input_revision
    try:
        if pending is not None:
            current_ledger().note_economic_input()
        else:
            current_ledger().note_selection_input()
        if action_dict.get("box") is True and _platform != "macos":
            await _box_around(screen_x, screen_y)
        else:
            await _mouse_click(screen_x, screen_y, "left")
        log.info(
            "click",
            box=action_dict.get("box") is True,
            x=x,
            y=y,
            screen_x=screen_x,
            screen_y=screen_y,
            target_id=action_dict.get("target_id", ""),
            intent=intent,
        )
        if pending is not None:
            return _finish_build_placement()
    except asyncio.CancelledError:
        if pending is not None:
            current_ledger().record_interrupted_purchase(
                pending.operation_id,
                f"build_{pending.building_class}",
                before_revision,
                "cancelled during placement",
            )
        raise
    except Exception as exc:
        if pending is not None:
            current_ledger().record_interrupted_purchase(
                pending.operation_id, f"build_{pending.building_class}", before_revision, repr(exc)
            )
        raise
    return ActionResult(True, "ok")


def _finish_build_placement() -> ActionResult:
    """Release input after one click; settlement reads later observations."""
    return ActionResult(True, "placement input issued; awaiting evidence")


async def _handle_right_click(action_dict: dict[str, object], intent: str) -> ActionResult:
    fail_detail, coords = _resolve_coords(action_dict)
    if coords is None:
        log.warning("right_click_no_coords", action=action_dict)
        return ActionResult(False, fail_detail)

    x, y = coords
    if not _layout().on_map((x, y)):
        log.warning("right_click_off_map", x=x, y=y, intent=intent)
        return ActionResult(False, f"({x}, {y}) is in the HUD margin, not on the map")

    screen_x, screen_y = _translate(x, y)
    current_ledger().note_input()
    await _mouse_click(screen_x, screen_y, _command_button)  # The order, on either button.
    log.info(
        "right_click",
        x=x,
        y=y,
        screen_x=screen_x,
        screen_y=screen_y,
        target_id=action_dict.get("target_id", ""),
        intent=intent,
    )
    return ActionResult(True, "ok")


# Delete kills the selected units, and Shift+Delete all of them. Every key goes through
# `_handle_press`, so refusing them there makes them impossible to send.
_FORBIDDEN_KEYS = frozenset({"delete", "del", "decimal"})


async def _handle_press(action_dict: dict[str, object], intent: str) -> ActionResult:
    key = str(action_dict["key"])
    raw_modifiers = action_dict.get("modifiers", [])
    modifiers: list[str] = list(raw_modifiers) if isinstance(raw_modifiers, list) else []
    if key.lower() in _FORBIDDEN_KEYS:
        log.error("forbidden_key_refused", key=key, modifiers=modifiers, intent=intent)
        return ActionResult(False, f"{key} is never pressed: it deletes what is selected")
    if modifiers and key.isdigit() and not (
        action_dict.get("own_group") is True and key in {*ARMY_GROUPS, *BUILDER_GROUPS, _WALL_GROUP, _HANDS_GROUP}
    ):
        # Ctrl writes a control group and Shift adds to one. The player's armies are on 1
        # and 2, and only `_add_to_army_group` knows what it may write to the others.
        log.error("control_group_refused", key=key, modifiers=modifiers, intent=intent)
        return ActionResult(False, "that control group is not the agent's to write")
    if _platform == "macos":
        modifiers, refusal = _mac_chord(modifiers, key)
        if refusal is not None:
            log.warning("system_chord_refused", key=key, modifiers=modifiers, intent=intent)
            return ActionResult(False, refusal)
        from . import keyboard_macos

        keyboard_macos.release_stuck_modifiers()  # A held flag would change the key sent.
    if key.lower() in CAMERA_KEYS and not modifiers:
        current_ledger().note_view_key()
        current_ledger().spatial_valid = False
        if key.lower() == "h" and not _several_town_centers():
            current_ledger().home_view.camera = current_ledger().camera_revision
    elif action_dict.get("keeps_view") is True:
        current_ledger().note_menu_key()
    elif key.lower() in CAMERA_KEYS or action_dict.get("rescan"):
        current_ledger().note_camera_input()
        current_ledger().spatial_valid = False
    elif action_dict.get("economic_input") is True:
        current_ledger().note_economic_input()
    elif action_dict.get("opens_menu") is True:
        current_ledger().note_menu_key()
    else:
        current_ledger().note_input()
    with action_clock.spent("input"):
        if modifiers:
            pyautogui.hotkey(*modifiers, key)
        else:
            pyautogui.press(key)
    if modifiers:
        log.info("press", key=key, modifiers=modifiers, intent=intent)
    else:
        log.info("press", key=key, intent=intent)

    # Rescan: take fresh screenshot + detection after camera-moving keys
    if action_dict.get("rescan"):
        selection_only = action_dict.get("selection_only") is True
        callback = (_selection_refresh_fn or _rescan_fn) if selection_only else _rescan_fn
        if callback is None:
            return ActionResult(False, "fresh perception is unavailable after camera movement")
        await _settle(PANEL_SETTLE_DELAY if selection_only else RESCAN_SETTLE_DELAY)
        if await callback() is False:
            return ActionResult(False, "camera moved but fresh perception did not arrive")
        if not selection_only:
            current_ledger().spatial_valid = True
        log.info("rescan_after_press", key=key, selection_only=selection_only)

    return ActionResult(True, "ok")


async def _handle_drag(action_dict: dict[str, object], intent: str) -> ActionResult:
    sx = _to_int(action_dict["start_x"])
    sy = _to_int(action_dict["start_y"])
    ex = _to_int(action_dict["end_x"])
    ey = _to_int(action_dict["end_y"])
    screen_sx, screen_sy = _translate(sx, sy)
    screen_ex, screen_ey = _translate(ex, ey)
    current_ledger().note_camera_input()
    current_ledger().spatial_valid = False
    pyautogui.moveTo(screen_sx, screen_sy)
    pyautogui.drag(screen_ex - screen_sx, screen_ey - screen_sy, duration=0.2)
    log.info("drag", start_x=sx, start_y=sy, end_x=ex, end_y=ey, intent=intent)
    return ActionResult(True, "ok")


async def _handle_scroll(action_dict: dict[str, object], intent: str) -> ActionResult:
    clicks = _to_int(action_dict["clicks"])
    if _platform == "macos":
        log.warning("scroll_refused", clicks=clicks, intent=intent)
        return ActionResult(False, MAC_ZOOM_FIXED)
    x, y = action_dict.get("x"), action_dict.get("y")
    current_ledger().note_camera_input()
    current_ledger().spatial_valid = False
    if x is not None and y is not None:
        screen_x, screen_y = _translate(_to_int(x), _to_int(y))
        pyautogui.scroll(clicks, x=screen_x, y=screen_y)
    else:
        pyautogui.scroll(clicks)
    log.info("scroll", clicks=clicks, intent=intent)
    return ActionResult(True, "ok")


async def _handle_detect(_action_dict: dict[str, object], intent: str) -> ActionResult:
    if _rescan_full_fn:
        if await _rescan_full_fn() is False:
            return ActionResult(False, "fresh detection did not arrive")
        log.info("full_detection", intent=intent)
        return ActionResult(True, "ok")
    log.warning("full_detection_unavailable")
    return ActionResult(False, "full detection not available")


async def _handle_wait(action_dict: dict[str, object], intent: str) -> ActionResult:
    ms = _to_int(action_dict.get("ms", DEFAULT_WAIT_MS))
    await asyncio.sleep(ms / 1000)
    log.info("wait", ms=ms, intent=intent)
    return ActionResult(True, "ok")


# How far from the middle of the view the Town Center may stand, as a share of the view,
# when a place around it is chosen. Farther off, half of the places lie outside the view:
# at (1351, 543) none was left, five times, with 600 wood in the bank (23 December).
_HOME_OFF_CENTRE = 0.12


async def _centre_home() -> None:
    """Bring the Town Center to the middle of the view; the selected builder stays so."""
    width, height = _window_size()
    home = next((e for e in snapshot_entities(_detected_entities) if e.class_name == "town_center"), None)
    if home is None or _preview_capture_fn is None:
        return
    x, y = home.center
    if (
        abs(x / width - 0.5) > _HOME_OFF_CENTRE or abs(y / height - 0.5) > 2 * _HOME_OFF_CENTRE
    ) and not await _bring_to_centre((int(x), int(y)), _preview_capture_fn):
        log.info("home_not_centred", x=int(x), y=int(y))


def _several_town_centers() -> bool:
    ledger = current_ledger()
    return (
        ledger.building_counts.get("town_center", 1) > 1
        or ledger.select_all.stands_several("town_center", _now())
    )


def _recall_home() -> bool:
    """Take the remembered view of the Town Center for the one of now, if the camera is
    there and nothing else moved it."""
    global _detected_entities
    ledger = current_ledger()
    recalled = ledger.home_view.recalled(ledger.camera_revision, _now())
    if not recalled:
        return False
    home = next(e for e in recalled if e.get("class") == "town_center")
    x, y = home["center"]
    tile = (home["bbox"][2] - home["bbox"][0]) / _TOWN_CENTER_TILES
    ordered = [
        p for p in (*ledger.pending_placements, *ledger.foundations, *ledger.sites)
        if p.home_offset is not None
    ]
    # What was ordered since the look stands there too.
    for number, placement in enumerate(p for p in ordered if p.building_class != "farm"):
        dx, dy = placement.home_offset
        half = _edge_of(placement.building_class) * tile / 2
        recalled.append({
            **home, "id": f"ordered_{number}", "class": placement.building_class,
            "raw_class_name": placement.building_class, "center": (x + dx, y + dy),
            "bbox": [x + dx - half, y + dy - half / 2, x + dx + half, y + dy + half / 2],
        })
    farms = [p.home_offset for p in ordered if p.building_class == "farm"]
    recalled = [e for e in recalled if not str(e.get("id", "")).startswith("known_farm_")]
    _detected_entities = with_known_farms(
        recalled, list(dict.fromkeys([*ledger.farm_offsets, *farms])), _window_size()
    )
    ledger.spatial_valid = True
    return True


def _add_known_home() -> bool:
    """Put the Town Center where the "Go to" key shows it, when units in front of it hid it
    from the detector: eight of nineteen orders for walls failed for that."""
    ledger = current_ledger()
    recalled = ledger.home_view.recalled(ledger.camera_revision, _now())
    home = next((e for e in recalled if e.get("class") == "town_center"), None)
    if home is None:
        return False
    _detected_entities[:] = [
        *(e for e in _detected_entities if e.get("class") != "town_center"), home
    ]
    return True


async def _show_home(intent: str, *, remembered: bool) -> bool:
    """The view of the Town Center: the `remembered` one if that will do, else a look."""
    ledger = current_ledger()
    if remembered and _platform != "macos" and not _several_town_centers() and ledger.home_view.serves(_now()):
        shown = await _handle_press(
            {"key": "h", "selection_only": True}, f"Show the TC ({intent})"
        )
        if shown.success and _recall_home():
            return True
    shown = await execute_action(
        {"type": "press", "key": "h", "rescan": True, "intent": f"Show the TC ({intent})"}
    )
    return shown.success


# Placed around the Town Center by the plan, by one villager.
_QUICK_BUILDINGS = frozenset({"house", "farm", "tower"})


async def _hands_at_home(building: str, intent: str) -> tuple[bool, str | None]:
    """Select who builds, in the remembered view of the Town Center: whether somebody is
    selected there, and the control group if it is a builder's.

    No look with the detector is needed but one at the lumber camp for new farmers.
    """
    ledger = current_ledger()
    ledger.farm_hands = 0
    if (
        building not in _QUICK_BUILDINGS
        or _platform == "macos"
        or _preview_capture_fn is None
        or _several_town_centers()
        or not ledger.home_view.serves(_now())
        or ledger.bell_rung_at is not None
    ):
        return False, None
    group: str | None = None
    if building != "farm" and (group := _free_builder()):
        keys: dict[str, object] = {"key": group}
    elif ledger.idle_count and _now() >= ledger.idle_may_be_shut_in_until:
        keys = {"key": ".", "modifiers": ["shift"]}
        ledger.farm_hands = ledger.idle_count
    elif building == "farm" and (hands := await _hands_from_the_wood(intent)):
        keys = {"key": _HANDS_GROUP, "own_group": True}
        ledger.farm_hands = hands
    else:
        return False, None
    shown = await _handle_press({"key": "h"}, f"Show the TC ({intent})")
    if not shown.success:
        return False, None
    await _settle(config.action_delay)
    selected = await _handle_press(
        {**keys, "keeps_view": True, "rescan": True, "selection_only": True},
        f"Select who builds ({intent})",
    )
    if not selected.success or not _somebody_selected():
        await _settle(_PANEL_SECOND_LOOK_SECONDS)
        if not await _selection_refresh() or not _somebody_selected():
            log.info("no_hands_at_home", building=building, group=group, shown=ledger.selected_unit)
            if group is not None:
                ledger.builders.pop(group, None)
            ledger.farm_hands = 0
            return False, None
    if not _recall_home():
        return False, None
    if building != "farm" and group is None and ledger.farm_hands == 1:
        group = await _keep_as_builder(intent)
    log.info("hands_at_home", building=building, group=group, hands=ledger.farm_hands)
    return True, group


def _somebody_selected() -> bool:
    """Whether the panel shows a villager, or several units, which have no name there."""
    ledger = current_ledger()
    if ledger.selected_at_revision != ledger.input_revision:
        return False
    if not names_something(ledger.selected_unit):
        ledger.selected_unit = None
    alone = ledger.farm_hands <= 1
    return ledger.selected_unit == "villager" or (ledger.selected_unit is None and not alone)


async def _hands_from_the_wood(intent: str) -> int:
    """Box a few woodcutters at their camp for farms and put them on a group; how many."""
    ledger, camp = current_ledger(), _camp_view("wood")
    price = _cost_of(BUILDINGS[(ECON_MENU, _FARM_KEY)])[0][1]
    affordable = _to_int((ledger.resources or {}).get("wood", 0)) // price
    wanted = min(affordable, _MOST_HANDS, ledger.worker_counts.get("wood", 0) // 3)
    if camp is None or wanted < 1:
        return 0
    shown = await _handle_press(
        {"key": camp.goto_key, "modifiers": list(camp.goto_modifiers), "rescan": True},
        f"Show the lumber camp ({intent})",
    )
    if not shown.success:
        return 0
    spots = _seen_working("wood")
    # A jungle hides its cutters: with ten at work none was seen nine times, and the search
    # for one took 7 to 14 s a farm (25 December). They are boxed around the camp unseen.
    blind = not spots
    if blind:
        width, height = _window_size()
        spots = [(width / 2, height / 2)]
        log.info("no_hands_seen", wanted=wanted)
    hands = min(
        await _box_builders(spots, "wood", wanted, for_walls=False, widen=blind), wanted
    )
    if hands < 1:
        return 0
    kept = await _handle_press(
        {"key": _HANDS_GROUP, "modifiers": ["ctrl"], "own_group": True, "opens_menu": True},
        f"Keep the new farmers ({intent})",
    )
    ledger.group_selected = False
    return hands if kept.success else 0


async def _handle_build(
    action_dict: dict[str, object], intent: str, *, accepted: bool = False
) -> ActionResult:
    """Issue a guarded placement near the Town Center (coordinate-free).

    A click only starts settlement; the ledger must observe the purchase and
    completion before claiming that a building exists.
    """
    key = action_dict.get("building_key")
    if not isinstance(key, str) or not key:
        return ActionResult(False, "build: missing building_key")
    menu = str(action_dict.get("menu") or ECON_MENU)
    building_name = building_class(menu, key)
    action_id = f"build_{building_name}" if building_name is not None else ""
    # Tried again with another builder it isn't judged anew: the look at the panel had
    # emptied the list of villagers, and that refused four blacksmiths (23 December).
    rejection = None if accepted else build_rejection(key, intent, menu=menu)
    if rejection is not None:
        return ActionResult(False, rejection)
    ready, builder = (
        await _hands_at_home(building_name or "", intent) if not accepted else (False, None)
    )
    if not ready and building_name == "farm" and _site() is None and _preview_capture_fn is not None:
        await execute_action(
            {"type": "press", "key": "h", "rescan": True, "intent": f"Show the TC ({intent})"}
        )
        log.info("showed_home_for_the_farm", found=_site() is not None)
    steps = build_steps(key, intent, menu=menu)
    selection_index = 1 if steps[0]["type"] == "detect" else 0
    if ready:
        steps, selection_index = build_menu_steps(key, intent, menu=menu), -1
        if not _is_camp(menu, key):
            await _bring_planned_spot(menu, key)
    elif selection_index and building_name != "farm" and (builder := _free_builder()):
        select: dict[str, object] = {
            "type": "press", "key": builder, "rescan": True, "selection_only": True,
            "opens_menu": True, "intent": f"Select builder {builder} ({intent})",
        }
        steps, selection_index = [select, *build_menu_steps(key, intent, menu=menu)], 0
    elif selection_index and (click := _builder_in_view(building_name or "", intent)):
        steps, selection_index = [click, *build_menu_steps(key, intent, menu=menu)], 0
    for index, step in enumerate(steps):
        if step.get("auto_placement") is True:
            step = {**step, "builder": builder}
        if building_name in (_HOUSE_CLASS, "farm") and step.get("auto_placement") is True:
            result = await (_place_houses if building_name == _HOUSE_CLASS else _place_farm_row)(
                step, intent
            )
        else:
            result = await execute_action(step)
        if not result.success:
            if index <= selection_index and action_id:
                current_ledger().defer_action(
                    action_id, _BUILD_REFRESH_RETRY_DELAY, "villager refresh failed"
                )
            elif index > selection_index:
                await _abandon_open_build(steps, action_id, "placement step failed")
            return ActionResult(
                False, f"build failed at: {step.get('intent', '')}: {result.detail}"
            )
        if index == 0 and selection_index == 1:
            target = _builder_target()
            if target is None:
                if action_id:
                    current_ledger().defer_action(
                        action_id, _BUILD_REFRESH_RETRY_DELAY, "no verified builder target"
                    )
                return ActionResult(False, "no villager with verified bounds in refreshed view")
            steps[selection_index] = _villager_click(target, intent)
        if index == selection_index:
            if step.get("type") == "click" and not await _selection_refresh():
                if action_id:
                    current_ledger().defer_action(
                        action_id, _BUILD_REFRESH_RETRY_DELAY, "villager selection refresh failed"
                    )
                return ActionResult(False, "villager selection refresh unavailable")
            boxed = step.get("box") is True
            rejection = await (
                _boxed_villager_rejection() if boxed else _panel_rejection("villager")
            )
            if rejection and builder is not None:
                # He died, or the group was never written: anyone else will do.
                log.info("builder_lost", group=builder, reason=rejection)
                del current_ledger().builders[builder]
                return await _handle_build(action_dict, intent, accepted=True)
            if rejection and step.get("type") == "click":
                rejection = await _select_another_villager(str(step.get("target_id")), intent)
            if rejection:
                if action_id:
                    current_ledger().defer_action(
                        action_id, _BUILD_REFRESH_RETRY_DELAY, "villager selection unverified"
                    )
                return ActionResult(False, rejection)
            if builder is None and building_name != "farm":
                builder = await _keep_as_builder(intent)
            if menu == ECON_MENU and key not in _RESOURCE_REQUIRED_KEYS:
                await _centre_home()
            if not _is_camp(menu, key):
                await _bring_planned_spot(menu, key)
        # The placement is resolved from detected positions at click time. The menu keys
        # move nothing, so the view the builder was selected in serves while it is recent;
        # a detection took 1.4 s, and the game's preview judges each spot anyway.
        viewed_now = index == selection_index + 2 and not _view_serves_placement()
        if viewed_now and not await _spatial_refresh():
            await _abandon_open_build(steps, action_id, "pre-placement refresh failed")
            return ActionResult(False, "pre-placement refresh unavailable")
        if (
            index == selection_index + 2
            and not viewed_now
            and not (menu == ECON_MENU and key in _BUILD_ANCHOR_CLASSES)
            and _site() is None
            and await _spatial_refresh()
        ):
            # One view without a whole Town Center has no plan: a market tried eight chance
            # spots, all red, and the Castle Age waited two minutes for it (23 December).
            log.info("looked_again_for_the_plan", found=_site() is not None)
    if builder is not None:
        until = _now() + _construction_seconds(building_name or "")
        if building_name == _HOUSE_CLASS:
            until = max(until, current_ledger().houses_coming[1])
        current_ledger().builders[builder] = until
    placed = current_ledger().pending_placements
    if building_name in _BUILT_BY_A_CREW and placed and placed[-1].building_class == building_name:
        # The key that closed the build menu went back to the Town Center. The crew was sent to
        # where the barracks had been in the view before, and nobody built it (25 December).
        if placed[-1].home_offset is None:
            # A Town Center far off: the point clicked is no longer in view.
            if building_name != "town_center" or placed[-1].map_tile is None:
                await _send_crew(building_name, placed[-1].point)
        else:
            await _crew_to_site(building_name)
    return ActionResult(True, f"placement input issued ({intent}); awaiting evidence")


# What the next age or the army waits for. One builder was called away or shot: a barracks
# paid at 23:10 and a market paid at 26:15 were bare foundations at 27:44, with 1,244 food
# and 480 gold for the Castle Age in the bank (match SS).
_BUILT_BY_A_CREW = frozenset({
    "barracks", "archery_range", "stable", "blacksmith", "market", "monastery",
    "siege_workshop", "university", "castle", "town_center",
})
_CREW = 4
_CREW_AGAIN_SECONDS = 15.0


async def _send_crew(building: str, point: tuple[int, int]) -> int:
    """Send workers who stand together to the foundation at `point`; how many were seen."""
    ledger = current_ledger()
    if _platform == "macos" or ledger.bell_rung_at is not None:
        return 0
    if _now() - ledger.crew_sent.get(building, -_CREW_AGAIN_SECONDS) < _CREW_AGAIN_SECONDS:
        return 0
    for kind in _builders_from():
        spots = _seen_working(kind)
        if len(spots) < _LEAST_WALL_BUILDERS:
            continue
        near = sorted(spots, key=lambda spot: math.dist(spot, point))[: 2 * _CREW]
        wanted = _CREW_FOR_A_HOUSE if building == _HOUSE_CLASS else _CREW
        crew = await _box_builders(near, kind, wanted, for_walls=False)
        await _order_to_site(building, point)
        ledger.crew_sent[building] = _now()
        log.info("crew_sent", building=building, crew=crew, kind=kind, point=point)
        await _handle_press({"key": "h", "opens_menu": True}, "Select TC after the crew")
        return crew
    return 0


async def _crew_to_site(building: str) -> int:
    """Send a crew to the last paid site of `building`, or a kept builder when no workers are
    seen together; how many went.

    The look whether it stands ends the view the Town Center was seen in. No crew was sent
    then: a barracks paid at 14:18 stood unbuilt through 25 looks, and at 21:00 a raid met no
    soldier beside 1,089 wood (24 December).
    """
    ledger = current_ledger()
    site = next(
        (s for s in reversed([*ledger.sites, *ledger.pending_placements])
         if s.building_class == building and s.home_offset is not None),
        None,
    )
    if site is None or site.home_offset is None or ledger.bell_rung_at is not None:
        log.info("no_crew_to_site", building=building, site=site is not None)
        return 0
    if _now() - ledger.crew_sent.get(building, -_CREW_AGAIN_SECONDS) < _CREW_AGAIN_SECONDS:
        return 0
    await _show_home(f"finish the {building}", remembered=True)
    home = _resolve_target_class("town_center")
    if home is None:
        log.info("no_crew_to_site", building=building, site=True, home=False)
        return 0
    point = (home[0] + site.home_offset[0], home[1] + site.home_offset[1])
    # 17 looks in a row sent nobody: the site lay under the army window (25 December).
    under_window = not _layout().on_map(point) and hud_layout.covered()
    try:
        if under_window:
            await _window_aside()
        if not _layout().on_map(point):
            log.info("no_crew_to_site", building=building, site=True, home=True, point=point)
            return 0
        return (
            await _send_idle(building, point)
            or await _send_crew(building, point)
            or await _send_builder(building, point)
        )
    finally:
        if under_window:
            hud_layout.ask_aside(False)


async def _order_to_site(building: str, point: tuple[int, int]) -> None:
    """Order the selected to the foundation at `point`, and then to every other bare house.

    Only the last house was ever finished: four foundations stood around a town at 70/70
    with ten idle villagers (25 December).
    """
    ledger, home = current_ledger(), _resolve_target_class("town_center")
    _check_controls()
    await _mouse_click(*_translate(*point), "right")
    if home is None:
        return
    for site in _unfinished_houses(ledger, _now()):
        if site.home_offset is None:
            continue
        other = (home[0] + site.home_offset[0], home[1] + site.home_offset[1])
        if (building == _HOUSE_CLASS and other == point) or not _layout().on_map(other):
            continue
        with _shift_held():
            _check_controls()
            await _mouse_click(*_translate(*other), "right")


async def _send_idle(building: str, point: tuple[int, int]) -> int:
    """Send the idle villagers, whose work nobody misses; how many went."""
    ledger = current_ledger()
    idle = ledger.idle_count or 0
    if not idle or _platform == "macos":
        return 0
    if failure := await _select_idle_group(None, f"finish the {building}", remembered=True):
        log.info("no_idle_to_site", building=building, reason=failure)
        return 0
    wanted = _CREW_FOR_A_HOUSE if building == _HOUSE_CLASS else _CREW
    if idle > wanted:
        await _trim_selection(wanted)
    await _order_to_site(building, point)
    ledger.crew_sent[building] = _now()
    log.info("idle_sent", building=building, idle=idle, point=point)
    await _handle_press({"key": "h", "opens_menu": True}, "Select TC after the idle")
    return min(idle, wanted)


async def _send_builder(building: str, point: tuple[int, int]) -> int:
    """Send the kept builder who is free the soonest to the foundation at `point`."""
    ledger = current_ledger()
    if not ledger.builders or _platform == "macos":
        return 0
    key = min(ledger.builders, key=lambda group: ledger.builders[group])
    selected = await _handle_press(
        {"key": key, "selection_only": True, "opens_menu": True}, f"Select builder {key} for the {building}"
    )
    if not selected.success:
        return 0
    await _order_to_site(building, point)
    ledger.crew_sent[building] = _now()
    ledger.builders[key] = _now() + _construction_seconds(building)
    log.info("builder_sent", building=building, builder=key, point=point)
    await _handle_press({"key": "h", "opens_menu": True}, "Select TC after the builder")
    return 1


def _builder_target(
    *, skip: str | None = None, sure: bool = False
) -> tuple[str, tuple[int, int]] | None:
    """The villager to build: a woodcutter, or one by nothing known, before a farmer.

    A farmer called away leaves his farm empty, and a click on one who had walked on
    selected the farm: 6 of 9 farm orders failed so in one stretch (23 December).
    """
    for job in ("wood", IDLE, None):
        if target := _verified_villager_target(job, skip=skip, sure=sure):
            return target
    return None


def _free_builder() -> str | None:
    """The control group of a builder who has finished his last building."""
    now = _now()
    return next((key for key, until in current_ledger().builders.items() if now >= until), None)


async def _keep_as_builder(intent: str) -> str | None:
    """Put the selected villager on a control group; its key, or None if that failed.

    With both groups taken he replaces the one done soonest: an idle villager selected by
    key can be that very builder. He got four houses to build, and 23 s later "free builder
    6" was sent to a lumber camp: five foundations stood there, and the town stayed at
    40/40 from 19:20 to 24:30 (23 December).
    """
    if _platform == "macos":
        return None
    ledger = current_ledger()
    free = next((group for group in BUILDER_GROUPS if group not in ledger.builders), None)
    key = free or min(BUILDER_GROUPS, key=lambda group: ledger.builders[group])
    kept = await _handle_press(
        {"key": key, "modifiers": ["ctrl"], "own_group": True, "opens_menu": True},
        f"Keep this villager as builder {key} ({intent})",
    )
    if not kept.success:
        return None
    ledger.builders[key] = 0.0
    return key


# Game seconds a batch of houses gets before more are ordered: the way there, then each.
_HOUSE_WAY_SECONDS = 25.0
_SITE_KEPT_SECONDS = 240.0
_HOUSE_BUILD_SECONDS = 27.0


async def _place_houses(step: dict[str, object], intent: str) -> ActionResult:
    """Place the house on the cursor, and more beside it while the town needs several.

    With Shift held the house stays on the cursor, and the villager builds one after the
    other. The first is ordered without it: Shift puts an order behind what the villager
    does already, and a farmer or a woodcutter is never done. In two matches 13 houses
    stood as foundations while the town was at its limit (23 December).
    """
    ledger = current_ledger()
    wanted = houses_at_once(ledger_policy_state())
    cap = (ledger.population or (0, 0))[1]
    first, placed, _paid = await _place_in_a_row(step, intent, _HOUSE_CLASS, wanted)
    if len(placed) and wanted > 1:
        seconds = _HOUSE_WAY_SECONDS + _HOUSE_BUILD_SECONDS * len(placed)
        ledger.houses_coming = (
            cap + _HOUSE_CAP_STEP * len(placed), _now() + game_clock.real_seconds(seconds)
        )
        log.info("houses_placed", wanted=wanted, placed=len(placed), cap=cap)
    if first.success:
        await _back_to_sites()
    return first


async def _back_to_sites() -> None:
    """Send the builder on to the buildings that should stand by now, one after the other.

    Builders were called to the walls or shot, and three houses and two camps stood as
    foundations while the town was at 35/35 (match QQ). On a finished one the order does
    nothing. Each site is visited once.
    """
    ledger, home = current_ledger(), _resolve_target_class("town_center")
    if home is None or _platform == "macos":
        return
    visited, unfinished = [], _unfinished_houses(ledger, _now())
    for site in ledger.sites:
        if site.home_offset is None or not _could_be_built(site.building_class, site.noted_at):
            continue
        point = (home[0] + site.home_offset[0], home[1] + site.home_offset[1])
        if not _layout().on_map(point):
            continue
        with _shift_held():
            _check_controls()
            await _mouse_click(*_translate(*point), "right")
        visited.append(site)
    ledger.sites = [
        site for site in ledger.sites
        # One still unproven is kept: a crew may have to finish it.
        if (site not in visited or site in unfinished or (asked_by_key(site.building_class) and site.building_class in ledger.building_purchases))
        and _now() - (site.noted_at or 0) < _SITE_KEPT_SECONDS
    ]
    if visited:
        log.info("back_to_sites", buildings=[site.building_class for site in visited])


async def _place_farm_row(step: dict[str, object], intent: str) -> ActionResult:
    """Place the farm on the cursor, and more while wood for them lies unspent.

    The villager stays on the last one; the others wait for new villagers.
    """
    ledger = current_ledger()
    wanted = max(farms_in_a_row(ledger_policy_state()), min(ledger.farm_hands, _MOST_HANDS))
    price = _cost_of(BUILDINGS[(ECON_MENU, _FARM_KEY)])[0][1]
    wanted = max(min(wanted, _to_int((ledger.resources or {}).get("wood", 0)) // price), 1)
    first, placed, paid_first = await _place_in_a_row(step, intent, "farm", wanted)
    if paid_first is not None and len(placed) > 1:
        # The bank from before the first click pays for all of them. The first may be
        # settled by now: then its wood is gone from that bank.
        waiting = any(p.operation_id == paid_first.operation_id for p in ledger.pending_placements)
        if not waiting:
            paid_first = replace(paid_first, amount_before=paid_first.amount_before - price)
        for spot in placed[1:]:
            another = replace(
                paid_first, operation_id=ledger.new_operation_id(), point=spot,
                home_offset=_home_offset(spot), spend_revision=ledger.input_revision,
                map_tile=_tile_of("farm", spot),
            )
            ledger.pending_placements.append(another)
            ledger.record_outcome(
                ActionOutcome(another.operation_id, "build_farm", "pending", "awaiting HUD settlement")
            )
        log.info("farms_in_a_row", wanted=wanted, placed=len(placed))
    return first


async def _place_in_a_row(
    step: dict[str, object], intent: str, building: str, wanted: int
) -> tuple[ActionResult, list[tuple[int, int]], _PendingPlacement | None]:
    """The first building's result, where up to `wanted` were clicked down, and the first's
    placement as it was noted."""
    ledger, capture = current_ledger(), _preview_capture_fn
    if wanted == 1 or capture is None or _platform == "macos":
        return await execute_action(step), [], None
    key, footprint = str(step["building_key"]), _footprint(building)
    first = await execute_action(step)
    if not first.success or not ledger.pending_placements:
        return first, [], None
    noted = ledger.pending_placements[-1]
    placed = [noted.point]
    for press in build_menu_steps(key, intent)[:2]:
        if not (await execute_action(press)).success:
            return first, placed, noted
    with _background_pause_fn(), _shift_held():
        spots = _planned_spots(ECON_MENU, key)
        if _map_fix() is None:
            spots = [*spots, *_free_ground(placed[0], footprint)]
        tries = 0
        for spot in spots:
            if len(placed) == wanted or tries == wanted + _FARM_MISSES:
                break
            if not _apart(spot, placed, footprint):
                continue
            tries += 1
            hover = await _hover_candidates([spot], footprint, capture)
            if hover.accepted is None:
                _remember_red_previews(building, hover.red)
                if not hover.any_drawn:
                    break
                continue
            # Of houses only the first is settled by its wood: `houses_coming` has the others.
            _check_controls()
            ledger.note_economic_input()
            await _mouse_click(*_translate(*spot), "left")
            _note_on_map(building, spot)
            placed.append(spot)
    return first, placed, noted


def _apart(
    point: tuple[int, int], others: Iterable[tuple[int, int]], footprint: _Footprint
) -> bool:
    """Whether buildings of this size at `point` and at each of `others` don't overlap.
    Two equal diamonds touch where these shares add up to 2."""
    x, y = point
    return all(
        abs(x - a) / footprint.half_width + abs(y - b) / footprint.half_height >= 2.1
        for a, b in others
    )


def _builder_in_view(building: str, intent: str) -> dict[str, object] | None:
    """The click on a villager that stands still in the view there is, or None.

    A new detection for it took 1.4 s, and is needed only when every villager walks or is
    covered. The game's control groups would be quicker still, but the player may have put
    an army on one, and nothing shows for certain which are free.
    """
    if not _view_serves_placement():
        return None
    target = _builder_target(sure=True)
    log.info("builder_in_view", found=target is not None, building=building)
    return None if target is None else _villager_click(target, intent)


def _view_serves_placement() -> bool:
    """Whether the last view is recent, of this camera position, and has its resources."""
    ledger = current_ledger()
    return (
        ledger.spatial_valid
        and ledger.resources_current()
        and any(isinstance(entity.get("captured_at"), float) for entity in _detected_entities)
        and _fresh_spatial_cache(static_target=True)
    )


def _villager_click(target: tuple[str, tuple[int, int]], intent: str) -> dict[str, object]:
    """The click that selects `target`, bound to the view it was seen in."""
    target_id, center = target
    return {
        "type": "click",
        "target_id": target_id,
        "expected_class": "villager",
        "box": True,
        "expected_coords": center,
        "spatial_revision": current_ledger().input_revision,
        "target_camera_revision": current_ledger().camera_revision,
        "target_capture_id": next(
            (
                entry.get("capture_id")
                for entry in _detected_entities
                if entry.get("id") == target_id
            ),
            None,
        ),
        "intent": f"Select villager ({intent})",
    }


_MORE_VILLAGER_CLICKS = 2


async def _select_another_villager(missed: str, intent: str) -> str | None:
    """Try again after a click that selected no villager; why not, or None.

    The one clicked had usually walked on. Another try takes about 2 s, where giving
    up held the building back for 5 to 20 s.
    """
    rejection: str | None = None
    for _ in range(_MORE_VILLAGER_CLICKS):
        if not await _spatial_refresh():
            return "no fresh view after the click missed the villager"
        target = _builder_target(skip=missed)
        if target is None:
            return "the click missed the villager, and no other is in view"
        clicked = await execute_action({**_villager_click(target, intent), "box": False})
        if not clicked.success:
            return clicked.detail
        if not await _selection_refresh():
            return "selection unread after another click"
        if (rejection := await _panel_rejection("villager")) is None:
            return None
        missed = target[0]
    return rejection


async def _abandon_open_build(
    steps: Sequence[dict[str, object]], action_id: str, reason: str
) -> None:
    """Close the build menu a failed placement left open, and wait before retrying.

    The sequence's last step selects the Town Center, which drops the menu and
    the building held on the cursor. Without it the next click on the map would
    place that building wherever it landed.
    """
    await execute_action(dict(steps[-1]))
    if action_id:
        current_ledger().defer_action(action_id, _BUILD_REFRESH_RETRY_DELAY, reason)


async def _handle_research(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Research a technology, then leave it pending HUD settlement.

    Reports success optimistically for the same reason a placement does: the
    press has landed and only the next HUD reading can say whether it paid. A
    refusal the gates already know about comes back as a failure detail, so the
    LLM plans around it instead of re-pressing (run 2026_08_21_2, 10 blind
    age-up presses).
    """
    name = action_dict.get("tech")
    if not isinstance(name, str) or not name:
        return ActionResult(False, "research: missing tech")
    rejection = research_rejection(name)
    if rejection is not None:
        return ActionResult(False, rejection)
    tech = _TECHS[name]
    if failure := await _show_panel(
        tech.requires or "town_center", tech.goto_key, tech.goto_modifiers, f"research {name}"
    ):
        return ActionResult(False, f"research failed: {failure}")
    if rejection := research_rejection(name):
        return ActionResult(False, rejection)
    pending = _note_pending_research(name, _TECHS[name])
    if pending is None:
        return ActionResult(False, "research unavailable: no resource baseline")
    before_revision = current_ledger().input_revision
    kept = _panel_before_purchase()
    try:
        result = await execute_action(
            {**research_steps(name, intent)[-1], "economic_input": True}
        )
    except asyncio.CancelledError:
        current_ledger().record_interrupted_purchase(
            pending.operation_id,
            _research_action_id(name),
            before_revision,
            "cancelled during research input",
        )
        raise
    if not result.success:
        current_ledger().record_interrupted_purchase(
            pending.operation_id,
            _research_action_id(name),
            before_revision,
            result.detail,
            before_spend_status="failed",
        )
        return ActionResult(False, result.detail)
    _keep_panel(kept)
    return ActionResult(
        True,
        f"{name} pressed; the HUD spend settles it next turn — do not re-press it",
    )


async def _handle_queue_villager(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Queue a villager at the TC, or two from a full bank, through the order ledger (T-531).

    Every queue path funnels here so food, housing, and prior unobserved
    production commitments cannot be bypassed by raw h+q presses.
    """
    rejection = villager_queue_rejection()
    if rejection is not None:
        return ActionResult(False, rejection)
    if not eligible(UNITS["villager"], ledger_policy_state()):
        return ActionResult(False, "villager no longer eligible against observed state")
    if failure := await _show_panel("town_center", "h", (), intent):
        return ActionResult(False, f"queue_villager selection failed: {failure}")
    if rejection := villager_queue_rejection():
        return ActionResult(False, rejection)
    spec, state = UNITS["villager"], ledger_policy_state()
    if not eligible(spec, state):
        return ActionResult(False, "villager no longer eligible after selecting Town Center")
    orders = _note_training_orders("villager", _villager_batch(spec, state))
    if not orders:
        return ActionResult(False, "villager unavailable: no resource baseline")
    results = await _press_unit_keys(spec, orders, intent)
    pressed = sum(result.success for result in results)
    if not pressed:
        return results[-1]
    log.info(
        "villager_order_pending",
        action_id=orders[0].operation_id,
        villagers=pressed,
        intent=intent,
    )
    return ActionResult(True, f"villager queue pending HUD settlement ({orders[0].operation_id})")


# A bank that would pay for this many villagers at once queues two in one visit.
_VILLAGERS_IN_BANK = 4


def _villager_batch(spec: ActionSpec, state: PolicyState) -> int:
    """Two villagers from a full bank, so that the Town Center needs half the visits, and
    four where several Town Centers share them.
    Early on the food for a second is better spent on what the first makes possible."""
    if (affordable := _training_batch(spec, state)) < _VILLAGERS_IN_BANK:
        return min(affordable, 2) if current_ledger().select_all.several_now else 1
    return 4 if current_ledger().select_all.several_now else 2


async def _handle_train_unit(action_dict: dict[str, object], intent: str) -> ActionResult:
    unit = action_dict.get("unit")
    if not isinstance(unit, str) or unit not in UNITS:
        return ActionResult(False, "unknown unit")
    return await _train(unit, intent)


# A round of soldiers for every building keeps them busy about this long.
_REBUILD_PAUSE_SECONDS = 12.0


async def _handle_rebuild_army(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Order soldiers at all military buildings, one kind of building after the other."""
    ledger = current_ledger()
    ledger.defer_action(REBUILD_ARMY, _REBUILD_PAUSE_SECONDS, "just ordered")
    units = cast("list[str]", action_dict["units"])
    counts = cast("list[int]", action_dict["counts"])
    before = ledger.population
    done: list[str] = []
    missed: list[str] = []
    for unit, count in zip(units, counts, strict=True):
        if ledger.player_plays:
            break
        result = await _train(unit, intent, wanted=count) if unit in UNITS else None
        (done if result is not None and result.success else missed).append(f"{count} {unit}")
    log.info("army_rebuild", ordered=done, missed=missed, population=before)
    return ActionResult(bool(done), f"ordered {', '.join(done) or 'nothing'}")


async def _train(unit: str, intent: str, *, wanted: int | None = None) -> ActionResult:
    """Queue a batch of `unit`, or `wanted` of them as far as bank and houses allow."""
    spec = UNITS[unit]
    if unavailable := _unavailable_reason(spec):
        return ActionResult(False, unavailable)
    if unit == "villager" or not eligible(spec, ledger_policy_state()):
        return ActionResult(False, f"train_{unit} not eligible against observed state")
    if rejection := await _select_building(spec, f"Select production building for {unit}"):
        return ActionResult(False, rejection)
    state = ledger_policy_state()
    if not eligible(spec, state):
        return ActionResult(False, f"train_{unit} no longer eligible after navigation")
    orders = _note_training_orders(unit, _training_batch(spec, state, wanted))
    if not orders:
        return ActionResult(False, "unit unavailable: no resource baseline")
    results = await _press_unit_keys(spec, orders, intent)
    pressed = sum(result.success for result in results)
    if not pressed:
        return results[-1]
    log.info("training_order_pressed", unit=unit, units=pressed, asked=len(orders))
    return ActionResult(True, f"{spec.id} pressed {pressed} times; awaiting HUD settlement")


async def _press_unit_keys(
    spec: ActionSpec, orders: Sequence[_PendingTraining], intent: str
) -> list[ActionResult]:
    """Press the unit key once per noted unit, stopping at the first press that fails.

    The units after a failed or cancelled press are released unpaid.
    """
    results: list[ActionResult] = []
    for index, pending in enumerate(orders):
        try:
            result = await _press_unit_key(spec, pending, intent)
        except asyncio.CancelledError:
            _release_unpressed(orders[index + 1 :])
            raise
        results.append(result)
        if not result.success:
            _release_unpressed(orders[index + 1 :])
            break
    return results


async def _press_unit_key(spec: ActionSpec, pending: _PendingTraining, intent: str) -> ActionResult:
    """Press the unit key for one noted unit; a press that failed releases it."""
    before_revision = current_ledger().input_revision
    kept = _panel_before_purchase()
    try:
        result = await execute_action(
            {
                "type": "press",
                "key": spec.key,
                "economic_input": True,
                "intent": f"Train {spec.subject} ({intent})",
            }
        )
    except asyncio.CancelledError:
        current_ledger().record_interrupted_purchase(
            pending.operation_id, spec.id, before_revision, "cancelled during training input"
        )
        raise
    if not result.success:
        current_ledger().record_interrupted_purchase(
            pending.operation_id,
            spec.id,
            before_revision,
            result.detail,
            before_spend_status="failed",
        )
    else:
        _keep_panel(kept)
    return result


# The castle's buttons for its unique unit and for the unit's elite upgrade.
# Looks at a button's help panel before giving up. The game drew it within 0.1 s.
_HELP_PANEL_LOOKS = 2
# A reading that failed waits this long: the castle may still have been going up.
_READING_RETRY_SECONDS = 60.0


async def _handle_read_unique_unit(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Select the castle and read its unique unit, and the elite upgrade's price once
    its button shows, from the game's help panel. Nothing is clicked.

    Background perception waits while the panels are read: beside it, two panels
    took 22 s in game 14.
    """
    capture = _preview_capture_fn
    if capture is None:
        return ActionResult(False, "no frame capture to read the help panel from")
    if selection_error := await _select_building(
        UNIQUE_UNIT, "Select the castle to read its unique unit", in_place=False
    ):
        return _reading_failed(selection_error)
    with _background_pause_fn():
        return await _read_castle_panels(capture)


async def _read_castle_panels(capture: PreviewCapture) -> ActionResult:
    """Read the unique unit's panel unless it is known, then the elite upgrade's.

    In its age the castle shows the elite upgrade's button until it is bought, so
    a castle that answers on the unit's button but shows no panel on the upgrade's
    has it already: game 16's save did, and the reading failed 29 times.
    """
    unit = current_ledger().civilization.unique_unit
    if unit is None:
        unit = await _read_unique_unit(capture)
        if isinstance(unit, Unread):
            return _reading_failed(f"the unique unit's panel: {unit.reason}")
        _remember_unique_unit(unit)
    if not elite_upgrade_unread(ledger_policy_state()):
        return ActionResult(True, f"read the {unit.name}")
    elite = await _read_button(ELITE_UNIQUE_UNIT.key, capture)
    if elite == NO_PANEL and await _unit_button_answers(capture):
        _record_elite_upgrade_bought()
        return ActionResult(True, f"read the {unit.name}; its elite upgrade is already bought")
    if isinstance(elite, Unread):
        return _reading_failed(f"the elite upgrade's panel: {elite.reason}")
    _remember_unique_unit(replace(unit, elite_cost=elite.cost))
    return ActionResult(True, f"read the {unit.name} and its elite upgrade")


async def _unit_button_answers(capture: PreviewCapture) -> bool:
    """Whether the castle's unique-unit button shows its help panel now.

    Without it, a missing elite-upgrade panel proves nothing: the castle may not be
    selected, or still going up.
    """
    return isinstance(await _read_button(UNIQUE_UNIT.key, capture), ButtonHelp)


def _record_elite_upgrade_bought() -> None:
    """Count the elite upgrade as researched, so it is neither read nor offered again."""
    current_ledger().researched.add(ELITE_UNIQUE_UNIT.subject)
    log.info("elite_upgrade_not_offered", upgrade=ELITE_UNIQUE_UNIT.subject)


async def _select_building(
    spec: ActionSpec, intent: str, *, in_place: bool = True
) -> str | None:
    """Show the command panel of the building `spec` is bought at, with its "go to"
    key; why it isn't shown, if it isn't."""
    building = next(iter(spec.requires), "")
    return await _show_panel(
        building, spec.goto_key, spec.goto_modifiers, intent, in_place=in_place
    )


def _panel_before_purchase() -> KeptPanel | None:
    """The proven panel, if nothing was pressed since; to be kept after the purchase."""
    ledger = current_ledger()
    kept = ledger.kept_panel
    return kept if kept is not None and kept.revision == ledger.input_revision else None


def _keep_panel(kept: KeptPanel | None) -> None:
    """Buying leaves the building selected, unlike every other input."""
    ledger = current_ledger()
    if kept is not None:
        ledger.kept_panel = replace(kept, revision=ledger.input_revision)


def _still_selected(building: str) -> bool:
    """Whether `building` is selected from the order before, so no key is needed.

    In doubt it is not: after any other input, once the panel shows something else, and
    when the bank is unread since the last purchase, which selecting reads as well.
    """
    ledger = current_ledger()
    kept = ledger.kept_panel
    if (
        kept is None
        or not kept.holds(building, ledger.input_revision, _now())
        or not ledger.resources_current()
    ):
        return False
    read_since = ledger.selected_at_revision == ledger.input_revision
    if read_since and not kept.several and ledger.selected_unit != building:
        return False
    # One was shown while several stand: select them all again.
    if not kept.several and ledger.select_all.stands_several(building, _now()):
        return False
    ledger.select_all.several_now = kept.several
    log.info("selection_kept", building=building, several=kept.several)
    return True


async def _show_panel(
    building: str,
    goto_key: str,
    goto_modifiers: tuple[str, ...],
    intent: str,
    *,
    in_place: bool = True,
) -> str | None:
    """Have `building` selected and proven; why not, or None. Nothing is pressed when it
    is still selected from the order before."""
    ledger = current_ledger()
    if in_place and building and _still_selected(building):
        return None
    ledger.kept_panel = None
    if in_place and await _select_known(building, goto_key, intent):
        return None
    failure = await _open_panel(building, goto_key, goto_modifiers, intent, in_place=in_place)
    if failure is None and building == "town_center" and ledger.select_all.several_now:
        _note_several_town_centers()
    if failure is None and building:
        ledger.panel_proven_at[building] = _now()
        ledger.kept_panel = KeptPanel(
            building, ledger.input_revision, _now(), ledger.select_all.several_now
        )
    return failure


# A building that showed its panel so lately is selected by its key without a look.
_PANEL_TRUSTED_SECONDS = 45.0


async def _select_known(building: str, goto_key: str, intent: str) -> bool:
    """Select a building proven a moment ago by its "Select all" key alone.

    A villager needs two keys and no look, yet each order read the panel for 0.4 s. Under
    attack the building may be gone, and then Q would go to whatever was selected.
    """
    ledger = current_ledger()
    if (
        not building
        or not _select_all_usable()
        or ledger.select_all.to_compare(building)
        or not ledger.resources_current()
        or ledger.base_watch.active(_now())
        or _now() - ledger.panel_proven_at.get(building, float("-inf")) > _PANEL_TRUSTED_SECONDS
    ):
        return False
    pressed = await _handle_press(
        {"key": goto_key, "modifiers": list(SELECT_ALL_MODIFIERS), "keeps_view": True},
        f"Select every {building} ({intent})",
    )
    if not pressed.success:
        return False
    several = ledger.select_all.stands_several(building, _now())
    ledger.select_all.several_now = several
    ledger.kept_panel = KeptPanel(
        building, ledger.input_revision, ledger.panel_proven_at[building], several
    )
    await _settle(config.action_delay)
    return True


async def _open_panel(
    building: str,
    goto_key: str,
    goto_modifiers: tuple[str, ...],
    intent: str,
    *,
    in_place: bool,
) -> str | None:
    """Select `building` and prove it by the panel's name; why not, or None.

    Without moving the view where the game's "Select all" key allows it, else with the
    "Go to" key. Nothing is pressed on an unproven panel: Q opens a villager's build menu
    and sends soldiers on patrol.
    """
    ledger = current_ledger()
    ledger.select_all.several_now = False
    in_place = in_place and bool(building) and _select_all_usable()
    if in_place and await _select_all(building, goto_key, intent):
        if _selection_rejection(building) is None:
            return None
        if ledger.select_all.stands_several(building, _now()):
            ledger.select_all.several_now = True
            return None
        if await _panel_rejection(building) is None:  # Read before it was drawn.
            return None
    selected = await execute_action(
        {
            "type": "press",
            "key": goto_key,
            "modifiers": list(goto_modifiers),
            "rescan": True,
            "selection_only": True,
            "intent": f"Go to the {building or 'building'} ({intent})",
        }
    )
    if not selected.success:
        return selected.detail
    if not building:
        return None
    if rejection := await _panel_rejection(building):
        _note_not_found(building)
        return rejection
    ledger.not_found.pop(building, None)
    # The name was hidden a moment ago and "Go to" showed it: are there several?
    if in_place and await _select_all(building, goto_key, intent):
        if _selection_rejection(building) is not None:
            ledger.select_all.several_at[building] = _now()
            ledger.select_all.several_now = True
        log.info("several_buildings", building=building, several=ledger.select_all.several_now)
    return None


# "Go to" leaves the selection as it was where no such building stands.
_GONE_AFTER_MISSES = 2


def _note_not_found(building: str) -> None:
    """Forget a building that "Go to" found nothing of twice in a row: it was destroyed.

    Without a castle, its unit was asked for again and again. A panel without a readable
    name says nothing: the mill's once wasn't read for a whole game.
    """
    ledger = current_ledger()
    if ledger.selected_unit is None:
        return
    ledger.not_found[building] = ledger.not_found.get(building, 0) + 1
    if ledger.not_found[building] < _GONE_AFTER_MISSES or building == "town_center":
        return
    ledger.not_found.pop(building)
    ledger.buildings_confirmed.discard(building)
    ledger.building_sightings.pop(building, None)
    ledger.building_counts.pop(building, None)
    ledger.keeper.gone(building)
    log.warning("building_gone", building=building)


def _select_all_usable() -> bool:
    """Whether the "Select all" keys may be pressed: not where they moved the view."""
    return (
        _preview_capture_fn is not None
        and _platform != "macos"
        and current_ledger().select_all.usable
    )


async def _select_all(building: str, key: str, intent: str) -> bool:
    """Press the "Select all" key of `building` and read the panel; whether it was read."""
    ledger = current_ledger()
    capture = _preview_capture_fn
    if capture is None:
        return False
    before = await capture(time.monotonic()) if ledger.select_all.to_compare(building) else None
    selected = await execute_action(
        {
            "type": "press",
            "key": key,
            "modifiers": list(SELECT_ALL_MODIFIERS),
            "rescan": True,
            "selection_only": True,
            "keeps_view": True,
            "intent": f"Select every {building} ({intent})",
        }
    )
    if before is not None:
        await _compare_views(building, before, capture)
    return selected.success


async def _compare_views(building: str, before: np.ndarray, capture: PreviewCapture) -> None:
    """See whether a "Select all" key moved the view, and if so drop what was seen in it."""
    ledger = current_ledger()
    after = await capture(time.monotonic())
    moved = await asyncio.to_thread(view_moved, before, after)
    in_view = any(entity.get("class") == building for entity in _detected_entities)
    ledger.select_all.note_view(building, moved=moved, in_view=in_view)
    log.info("select_all_checked", building=building, moved=moved, in_view=in_view)
    if moved:
        ledger.note_view_key()
        ledger.spatial_valid = False
        # The panel was read before this was known, and is still the one on screen.
        ledger.selected_at_revision = ledger.input_revision


async def _read_unique_unit(capture: PreviewCapture) -> UniqueUnit | Unread:
    """The unique unit as its button's help panel describes it."""
    panel = await _read_button(UNIQUE_UNIT.key, capture)
    if isinstance(panel, Unread):
        return panel
    return UniqueUnit(panel.name, panel.description, panel.cost)


def _remember_unique_unit(unit: UniqueUnit) -> None:
    """Keep what the castle's panels said for the rest of the game."""
    ledger = current_ledger()
    ledger.civilization = ledger.civilization.with_unique_unit(unit)
    log.info(
        "unique_unit_read",
        name=unit.name,
        cost=unit.cost,
        elite_cost=unit.elite_cost,
        text=unit.description,
    )


async def _read_button(key: str, capture: PreviewCapture) -> ButtonHelp | Unread:
    """Rest the cursor on the command button with this hotkey and read its help panel."""
    point = button_point(key, *_window_size())
    if point is None:
        return Unread(f"no command button has the key {key!r}")
    reading: ButtonHelp | Unread = Unread("not looked at")
    for look in range(1, _HELP_PANEL_LOOKS + 1):
        capture_started = time.monotonic()
        frame = await _capture_hovering(point, capture)
        capture_ms = round(elapsed_ms(capture_started))
        read_started = time.monotonic()
        reading = _panel_of(key, await asyncio.to_thread(read_help_panel, frame))
        log.info(
            "help_panel_look",
            key=key,
            look=look,
            capture_ms=capture_ms,
            read_ms=round(elapsed_ms(read_started)),
            read=reading.name if isinstance(reading, ButtonHelp) else reading.reason,
        )
        if isinstance(reading, ButtonHelp):
            break
    return reading


def _panel_of(key: str, reading: ButtonHelp | Unread) -> ButtonHelp | Unread:
    """The reading, if the panel is that of the button with this key: each names its key."""
    if isinstance(reading, ButtonHelp) and reading.hotkey != key:
        return Unread(f"the panel is the {reading.hotkey!r} button's, not {key!r}")
    return reading


def _reading_failed(reason: str) -> ActionResult:
    current_ledger().defer_action(READ_UNIQUE_UNIT, _READING_RETRY_SECONDS, reason)
    return ActionResult(False, f"unique unit not read: {reason}")


async def _handle_assign_idle(action_dict: dict[str, object], intent: str) -> ActionResult:
    resource = action_dict.get("resource")
    if resource not in RESOURCE_KINDS:
        return ActionResult(False, "unknown gathering resource")
    if not eligible(BY_ID[f"assign_{resource}"], ledger_policy_state()):
        return ActionResult(False, "idle assignment no longer eligible against observed state")
    if action_dict.get("group") is True:
        return await _send_idle_group(cast("ResourceKind", resource), intent)
    if resource == "food" and current_ledger().home_food.kinds:
        # The view goes to an idle villager with ".", and three of four orders found no
        # food there. All idle ones are ordered from the Town Center instead.
        return await _send_idle_group("food", intent, least=1)
    result = await execute_action(
        {"type": "press", "key": ".", "rescan": True, "intent": "Select idle villager"}
    )
    if not result.success:
        current_ledger().defer_action(
            f"assign_{resource}", _ASSIGNMENT_REFRESH_RETRY_DELAY, "no idle villager selected"
        )
        return ActionResult(False, result.detail)
    if selection_error := await _panel_rejection("villager"):
        return ActionResult(False, selection_error)
    width, height = _window_size()
    kind = cast("ResourceKind", resource)
    target = await _gather_target_in_reach(kind, (width / 2, height / 2))
    if target is None:
        current_ledger().defer_action(
            f"assign_{kind}", _ASSIGNMENT_RETRY_DELAY, f"no {kind} target in view"
        )
        log.warning(
            "assignment_target_unavailable",
            resource=kind,
            visible_classes=sorted({str(entity.get("class", "")) for entity in _detected_entities}),
            retry_seconds=_ASSIGNMENT_RETRY_DELAY,
        )
        return ActionResult(False, f"no {kind} target with verified bounds in refreshed view")
    return await _order_to_gather(target, kind, None, intent)


async def _handle_reassign(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Move one villager working `source` to the nearest `resource` target in view.

    The camera stays put and the worker is clicked where it stands, unlike an idle
    assignment, whose "." key moves the camera to its villager. The selection panel
    names the worker's job ("lumberjack"); a villager of any other job, or a
    selection that is no villager at all, gets no order.
    """
    source, resource = action_dict.get("source"), action_dict.get("resource")
    if source not in RESOURCE_KINDS or resource not in RESOURCE_KINDS or source == resource:
        return ActionResult(False, "unknown resources to move a villager between")
    origin, kind = cast("ResourceKind", source), cast("ResourceKind", resource)
    ledger = current_ledger()
    if ledger.pending_assignment is not None:
        return ActionResult(False, "the last gathering order is not settled yet")
    if ledger.worker_counts.get(origin, 0) < 1:
        return ActionResult(False, f"no {origin} worker to move against observed state")
    count = action_dict.get("count")
    if isinstance(count, int) and _camp_view(origin) and _camp_view(kind):
        return await _move_crew(origin, kind, min(count, ledger.worker_counts[origin]), intent)
    if not await _spatial_refresh():
        return ActionResult(False, "no fresh view to find a worker in")
    width, height = _window_size()
    middle = (width / 2, height / 2)
    seen = gather_target(_detected_entities, kind, middle, _layout().without_overlays())
    if seen is None and not _map_points(kind):
        # Seen before the worker is taken from its work, not after.
        _rest_reassigning(kind, "nothing to gather in view")
        return ActionResult(False, f"no {kind} target with verified bounds in view")
    found = await _select_worker(origin, intent)
    if isinstance(found, str):
        _rest_reassigning(kind, "no worker selected")
        return ActionResult(False, found)
    worker_center, back = found
    if back is not None:
        if not await _show_on_minimap(back):
            return ActionResult(False, f"no view of the {kind} after selecting the worker")
        worker_center = (width // 2, height // 2)
    target = await _gather_target_in_reach(kind, worker_center)
    if target is None:
        return ActionResult(False, f"no {kind} target with verified bounds in view")
    return await _order_to_gather(target, kind, origin, intent)


async def _move_crew(
    origin: ResourceKind, kind: ResourceKind, count: int, intent: str
) -> ActionResult:
    """Box `count` workers at the camp of `origin` and send them to work at that of `kind`.

    One by one each move took 2 to 5 s, and none of eight miners in a crowd could be clicked.
    """
    ledger = current_ledger()

    async def show(view: ActionSpec) -> bool:
        shown = await _handle_press(
            {"key": view.goto_key, "modifiers": list(view.goto_modifiers), "rescan": True},
            f"Show the {next(iter(view.requires))} ({intent})",
        )
        return shown.success

    def failed(reason: str) -> ActionResult:
        ledger.group_selected = False
        _rest_reassigning(kind, reason)
        return ActionResult(False, reason)

    left, reached = _camp_view(origin), _camp_view(kind)
    if left is None or reached is None or not await show(left):
        return failed(f"no view of the {origin} camp")
    width, height = _window_size()
    spots = _seen_working(origin)
    boxed = await _box_builders(
        spots or [(width / 2, height / 2)], origin, count, for_walls=False, widen=not spots
    )
    if boxed < 1 and spots:  # They had walked on, or somebody else was taken for them.
        boxed = await _box_builders(
            [(width / 2, height / 2)], origin, count, for_walls=False, widen=True
        )
    if boxed < 1:
        return failed(f"no {origin} worker in the box at the camp")
    await _handle_press(
        {"key": _HANDS_GROUP, "modifiers": ["ctrl"], "own_group": True, "opens_menu": True},
        f"Keep the movers ({intent})",
    )
    if not await show(reached):
        return failed(f"no view of the {kind} camp")
    target = await _gather_target_in_reach(kind, (width / 2, height / 2))
    if target is None:
        return failed(f"no {kind} in reach at its camp")
    await _handle_press(
        {"key": _HANDS_GROUP, "own_group": True, "opens_menu": True, "keeps_view": True},
        f"Select the movers ({intent})",
    )
    ledger.selected_unit, ledger.group_selected = None, True
    log.info("crew_moved", source=origin, resource=kind, wanted=count, boxed=boxed)
    result = await _order_to_gather(target, kind, origin, intent)
    ledger.group_selected = False
    return result


async def _select_worker(
    origin: ResourceKind, intent: str
) -> tuple[tuple[int, int], tuple[int, int] | None] | str:
    """Select one worker of `origin`: where it stands, and the minimap point to go back to
    if the view was moved for it. Else why there is none.

    First one that stands by the resource, then one by nothing known: five woodcutters
    stood at felled trees, which the detector doesn't name, and none was found. The panel
    names each one's work before it gets an order. After a miss another one is tried.
    """
    ledger = current_ledger()
    failure, missed, wrong_job = "", None, False
    back: tuple[int, int] | None = None
    for turn in range(_WORKERS_TO_TRY):
        if turn and not await _spatial_refresh():
            break
        worker = _verified_villager_target(job=origin, skip=missed)
        if worker is None and back is None:
            worker = _verified_villager_target(job=IDLE, skip=missed)
        last = worker is None or turn == _WORKERS_TO_TRY - 1
        if (worker is None and turn == 0) or (last and wrong_job and back is None):
            # Taken for a miner, a cutter by the Town Center was clicked again and again,
            # and eight stayed on 700 unspent gold (24 December).
            worker, back = await _worker_at_the_camp(origin)
        if worker is None:
            failure = failure or f"no {origin} worker a click can reach in view"
            break
        missed, center = worker
        selected = await execute_action(
            {
                "type": "click",
                "target_id": missed,
                "expected_class": "villager",
                "box": turn == 0,  # Two in one box have no panel of a villager.
                "spatial_revision": ledger.input_revision,
                "target_camera_revision": ledger.camera_revision,
                "intent": f"Select a {origin} worker ({intent})",
            }
        )
        if not selected.success:
            failure = selected.detail
        elif not await _selection_refresh():
            failure = "selection unread after clicking the worker"
        elif rejection := await _boxed_villager_rejection():
            failure = rejection
        elif ledger.selected_job != origin:
            failure = f"selected villager works {ledger.selected_job}, not {origin}"
            wrong_job = True
        else:
            return center, back
        log.info("worker_missed", kind=origin, turn=turn + 1, reason=failure)
    if back is not None:
        await _show_on_minimap(back)
    return failure or "no fresh view to find a worker in"


def _rest_reassigning(kind: ResourceKind, reason: str) -> None:
    """Leave a move of workers alone, twice as long after each failure in a row."""
    ledger, action = current_ledger(), f"reassign_to_{kind}"
    seconds = _REASSIGN_RETRY_SECONDS * 2.0 ** ledger.failures_in_a_row[action]
    ledger.defer_action(action, min(seconds, _REASSIGN_LONGEST_REST), reason)


# How long a move of workers rests after none of them could be found, and at most.
_REASSIGN_RETRY_SECONDS = 20.0
_REASSIGN_LONGEST_REST = 160.0
# Villagers to click for one move: a click misses one that walks. The last is looked for at
# the mine or forest itself when those in view did other work.
_WORKERS_TO_TRY = 3
# Forests or mines to look for the workers at, the nearest first.
_CAMPS_TO_LOOK_AT = 2


async def _worker_at_the_camp(
    origin: ResourceKind,
) -> tuple[tuple[str, tuple[int, int]] | None, tuple[int, int] | None]:
    """A worker of `origin` at the forest or mine near the base, and the minimap point
    of the view left for it, where the new work is.

    The woodcutters are seldom in the view of the Town Center: 33 of 43 moves in all
    games failed for that.
    """
    ledger, capture = current_ledger(), _preview_capture_fn
    if origin not in ("wood", "gold") or capture is None:
        return None, None
    frame = await capture(time.monotonic())
    back = view_centre_after(frame, (0, 0))
    places = _places_in_reach(await asyncio.to_thread(resource_places, frame, origin))
    if back is None or not places:
        return None, None
    apart = _SAME_PLACE * _window_size()[1] / 1080
    second = next((p for p in places if math.dist(p, places[0]) >= apart), None)
    for place in [places[0], second][:_CAMPS_TO_LOOK_AT]:
        if place is None or not await _show_on_minimap(place):
            continue
        if worker := _verified_villager_target(job=origin):
            log.info("worker_found_at_camp", kind=origin, minimap=place)
            ledger.far_sheep.note_place(place_of(frame, place))
            return worker, back
    await _show_on_minimap(back)
    return None, None


async def _gather_target_in_reach(
    kind: ResourceKind, origin: tuple[float, float]
) -> ClickTarget | None:
    """The nearest `kind` a click reaches, after moving the view when what is in view
    lies under the scores or another window.

    Gold in plain sight beside the Town Center lay under the army window: 13 orders in
    one game were refused for it, and four villagers mined where fourteen were wanted.
    """
    layout = _layout()
    if target := gather_target(_detected_entities, kind, origin, layout):
        return target
    hidden = gather_target(_detected_entities, kind, origin, layout.without_overlays())
    if hidden is None:
        return await _target_from_map(kind, origin)
    if _preview_capture_fn is None:
        return None
    width, height = _window_size()
    if not await _bring_to_centre(hidden.point, _preview_capture_fn):
        return None
    return gather_target(_detected_entities, kind, (width / 2, height / 2), _layout())


# Which resource the map stands in for the detector with, and what has to stand by it.
_KNOWN_ON_MAP: Mapping[str, tuple[str, frozenset[str]]] = MappingProxyType(
    {
        "food": ("berry_bush", frozenset({"mill"})),
        "wood": ("tree", frozenset({"lumber_camp"})),
        "gold": ("gold_mine", frozenset({"mining_camp"})),
        "stone": ("stone_mine", frozenset({"mining_camp"})),
    }
)
_SERVED_WITHIN = 6.0  # Tiles from the camp.


def _map_points(kind: ResourceKind) -> list[tuple[int, int]]:
    """Where the resource by a camp of ours lies, as points of this view, in it or not."""
    keeper = current_ledger().keeper
    if (fix := _map_fix()) is None:
        return []
    resource, camps = _KNOWN_ON_MAP[kind]
    stand = [b.tile for b in keeper.snapshot.buildings if b.name in camps and not b.enemy]
    middles = (
        (cell[0] + 0.5, cell[1] + 0.5)
        for cell, name in keeper.snapshot.resources.items() if name == resource
    )
    return [
        fix.grid.point(tile) for tile in middles
        if any(math.dist(tile, camp) <= _SERVED_WITHIN for camp in stand)
    ]


def _show_map_targets(kind: ResourceKind) -> None:
    """Put what the map knows of a resource into this view, where the detector missed it."""
    global _detected_entities
    fix = _map_fix()
    like = next((e for e in _detected_entities if e.get("class") == "town_center"), None) or next(
        iter(_detected_entities), None
    )
    if fix is None or like is None:
        return
    resource, half = _KNOWN_ON_MAP[kind][0], fix.grid.tile_width / 4
    _detected_entities = [
        *_detected_entities,
        *(
            {
                **like, "id": f"map_{resource}_{x}_{y}", "class": resource,
                "raw_class_name": resource, "class_agreement": None, "center": (x, y),
                "confidence": 0.9, "bbox": [x - half, y - half, x + half, y + half],
            }
            for x, y in _map_points(kind) if _layout().on_map((x, y))
        ),
    ]


async def _target_from_map(
    kind: ResourceKind, origin: tuple[float, float]
) -> ClickTarget | None:
    """The nearest of what the match's map has by our camps, with the view moved there if it
    lies outside. Seven villagers stood idle a step from the mill at the berries, which lay
    under the game's hint text (25 December)."""
    points = _map_points(kind)
    if not points:
        return None
    point = min(points, key=lambda spot: math.dist(spot, origin))
    if not _layout().on_map(point):
        if _preview_capture_fn is None or not await _bring_to_centre(point, _preview_capture_fn):
            return None
        width, height = _window_size()
        origin = (width / 2, height / 2)
        if target := gather_target(_detected_entities, kind, origin, _layout()):
            return target
    _show_map_targets(kind)
    target = gather_target(_detected_entities, kind, origin, _layout())
    log.info("target_from_map", kind=kind, known=len(points), found=target is not None)
    return target


async def _bring_to_centre(point: tuple[int, int], capture: PreviewCapture) -> bool:
    """Move the view towards `point` with a click on the minimap; the selection stays.

    Near the edge of the map the view can't centre on it, so then only part of the way.
    """
    width, height = _window_size()
    frame = await capture(time.monotonic())
    for share in (1.0, 0.7, 0.4):
        move = ((point[0] - width / 2) * share, (point[1] - height / 2) * share)
        spot = view_centre_after(frame, move)
        if spot is not None and _layout().on_map(
            (point[0] - move[0], point[1] - move[1])
        ):
            break
    else:
        log.warning("view_not_moved", point=point)
        return False
    log.info("view_moved", point=point, minimap=spot, share=share)
    # A click that missed the minimap would have changed the selection.
    return await _show_on_minimap(spot) and (
        _selection_rejection("villager") is None or _several_selected()
    )


async def _show_on_minimap(spot: tuple[int, int]) -> bool:
    """Centre the view on a minimap point and look there; what is selected stays so."""
    ledger = current_ledger()
    ledger.note_view_key()  # Like a camera key: it spends nothing.
    ledger.spatial_valid = False
    await _mouse_click(*_translate(*spot), "left")
    await _settle(RESCAN_SETTLE_DELAY)
    if _rescan_fn is None or not await _rescan_fn():
        return False
    ledger.spatial_valid = True
    return True


def _gather_click(target: ClickTarget, intent: str) -> dict[str, object]:
    """The right-click on `target`, bound to the view it was chosen in."""
    ledger = current_ledger()
    return {
        "type": "right_click",
        "target_id": target.entity_id,
        "expected_class": target.class_name,
        "expected_coords": (int(target.center[0]), int(target.center[1])),
        "spatial_revision": ledger.input_revision,
        "target_camera_revision": ledger.camera_revision,
        "target_capture_id": next(
            (
                entry.get("capture_id")
                for entry in _detected_entities
                if entry.get("id") == target.entity_id
            ),
            None,
        ),
        "intent": intent,
    }


# How long a group order is left alone after one that changed nothing: villagers are
# then sent one at a time, as before.
_GROUP_RETRY_SECONDS = 60.0
# Looks at the idle count after a group order: villagers set off within a second.
_GROUP_LOOKS = 4
_GROUP_LOOK_GAP = 0.4
# Whose "go to" key shows the camp by a resource, with the resource around it.
_CAMP_VIEWS: Mapping[str, ActionSpec] = MappingProxyType(
    {
        "wood": RESEARCH["double_bit_axe"],
        "gold": RESEARCH["gold_mining"],
        "stone": RESEARCH["gold_mining"],
        "farm": RESEARCH["horse_collar"],
    }
)
# Red spots in a row after which the farms placed so far have to do.
_FARM_MISSES = 5
_FARM_KEY = BY_ID["build_farm"].key


def _several_selected() -> bool:
    """Whether the selection is a group of idle villagers: its panel names no unit."""
    ledger = current_ledger()
    return ledger.group_selected and ledger.selected_unit is None


async def _select_idle_group(
    view: ActionSpec | None, intent: str, *, remembered: bool = False
) -> str | None:
    """Show the camp `view` belongs to, or the Town Center, and select every idle
    villager; why that failed, or None.

    The game selects the idle villagers of the whole map without moving the view. The
    detections are read after both keys, so they hold even if it did. With `remembered` the
    last view of the Town Center will do.
    """
    ledger = current_ledger()
    ledger.group_selected = False
    show = await execute_action(
        {
            "type": "press",
            "key": "h" if view is None else view.goto_key,
            "modifiers": [] if view is None else list(view.goto_modifiers),
            "intent": f"Show the {'town center' if view is None else next(iter(view.requires))}",
        }
    )
    if not show.success:
        return show.detail
    if (
        remembered and view is None and _platform != "macos" and not _several_town_centers()
        and ledger.home_view.serves(_now())
    ):
        await _handle_press(
            {
                "key": ".", "modifiers": ["shift"], "keeps_view": True, "rescan": True,
                "selection_only": True,
            },
            f"Select all idle villagers ({intent})",
        )
        ledger.farm_hands = ledger.idle_count or 0
        if _somebody_selected() and _recall_home():
            ledger.group_selected = True
            return None
    return await _select_all_idle(intent)


async def _group_in_panel() -> bool:
    """Whether the panel shows the pictures of a group, where one unit's name would stand."""
    if _preview_capture_fn is None:
        return False
    frame = await _preview_capture_fn(time.monotonic())
    return portraits_shown(frame, _layout().first_portrait) >= 2


async def _select_all_idle(intent: str) -> str | None:
    """Select every idle villager and read the view; why that failed, or None."""
    ledger = current_ledger()
    selected = await execute_action(
        {
            "type": "press",
            "key": ".",
            "modifiers": ["shift"],
            "rescan": True,
            "intent": f"Select all idle villagers ({intent})",
        }
    )
    if not selected.success:
        return selected.detail
    if not names_something(ledger.selected_unit):
        # The pictures of a group where one unit's name stands were read as "m" and "lml".
        ledger.selected_unit = None
    if ledger.selected_unit not in (None, "villager") and await _group_in_panel():
        # Three pictures were read as "mill", and three stood idle for the first 27 s of the
        # match (25 December).
        ledger.selected_unit = None
    if ledger.selected_unit not in (None, "villager"):
        return f"no idle villagers selected (observed={ledger.selected_unit!r})"
    ledger.group_selected = True
    return None


_CAMP_BY_KIND: Mapping[str, ActionSpec] = MappingProxyType(
    {"gold": BY_ID["build_mining_camp"], "wood": BY_ID["build_lumber_camp"]}
)


async def _idle_fell(
    before: int, wanted: int, *, new_job: tuple[ResourceKind, str | None] | None = None
) -> bool:
    """Whether at least half of `wanted` villagers stopped being idle after an order.

    With `new_job`, the resource and the panel's name before the order, a single villager
    whose name changed to that work is proof too. Others may fall idle in the same moment:
    a shepherd became a forager, three more ran out of sheep, and "idle 1 -> 4" held back
    all group orders for a minute.
    """
    for look in range(_GROUP_LOOKS):
        if look:
            await asyncio.sleep(_GROUP_LOOK_GAP)
        if not await _selection_refresh():
            continue
        now = current_ledger().idle_count
        if current_ledger().idle_present is False or (
            now is not None and before - now >= max(wanted // 2, 1)
        ):
            return True
        if new_job is not None and _took_up(*new_job):
            return True
    return False


def _took_up(kind: ResourceKind, name_before: str | None) -> bool:
    """Whether the one selected villager has a new name, that of work on `kind`."""
    ledger = current_ledger()
    return (
        name_before is not None
        and ledger.selected_job == kind
        and ledger.selected_name not in (None, name_before)
    )


def _camp_view(name: str) -> ActionSpec | None:
    """The view of the camp for `name`, if that camp stands."""
    spec = _CAMP_VIEWS.get(name)
    standing = spec is not None and spec.requires <= current_ledger().buildings_confirmed
    return spec if standing else None


def _herd_point() -> tuple[int, int] | None:
    """Where the herd lay at the Town Center in view a moment ago, though none is seen."""
    ledger, width_height = current_ledger(), _window_size()
    spot = ledger.home_food.herd_spot(_now())
    if spot is None or not town_center_in_the_middle(_detected_entities, width_height):
        return None
    middle = (width_height[0] / 2, width_height[1] / 2)
    homes = [e["center"] for e in _detected_entities if e.get("class") == "town_center"]
    x, y = min(homes, key=lambda center: math.dist(center, middle))
    point = (round(x + spot[0]), round(y + spot[1]))
    return point if _layout().on_map(point) else None


async def _send_idle_group(
    kind: ResourceKind, intent: str, *, least: int = GROUP_LEAST
) -> ActionResult:
    """Send every idle villager to one resource with a single right-click."""
    ledger = current_ledger()
    before = ledger.idle_count
    if before is None and least == 1 and ledger.idle_present:
        before = 1  # The count wasn't read, only that somebody is idle.
    if before is None or before < least:
        return ActionResult(False, "too few idle villagers for a group order")
    action = f"assign_{kind}"
    width, height = _window_size()
    camp = _camp_view(kind)
    target: ClickTarget | None = None
    # By the camp first: the way back with a load is short there, and what it was
    # built for lies in the middle of the view.
    views = [camp, None] if camp is not None else [None]
    if kind == "food" and ledger.home_food.kinds:
        # Two villagers hid the sheep for one look, and three others went to the wood.
        views.append(_camp_view("farm") if "berry_bush" in ledger.home_food.kinds else None)
    for view in views:
        if failure := await _select_idle_group(view, intent):
            ledger.defer_action(GROUP_ORDERS, _GROUP_RETRY_SECONDS, failure)
            return ActionResult(False, failure)
        target = await _gather_target_in_reach(kind, (width / 2, height / 2))
        if target is not None:
            break
    if target is None and kind == "food" and (herd := _herd_point()) is not None:
        log.info("food_from_memory", x=herd[0], y=herd[1])
        ledger.home_food.herd = ()  # Once: it may be eaten by now.
        operation = ledger.new_operation_id()
        if await opening_click(herd, f"Send {before} villagers to the herd ({intent})", order=True):
            moved = await _idle_fell(before, before)
            detail = f"idle {before} -> {ledger.idle_count}"
            if moved:
                return _settle_group(operation, action, moved, detail)
            # The herd is eaten. That says nothing against the next group order, which goes
            # to the berries: they were held back for a minute with seven idle (25 December).
            ledger.group_selected = False
            ledger.record_outcome(ActionOutcome(operation, action, "failed", detail))
            return ActionResult(False, detail)
    if target is None:
        # Food doesn't grow back: 12 of 17 such orders in one match found none again.
        gone = kind == "food" and ledger.current_age != "Dark Age"
        pause = _NO_FOOD_SECONDS if gone else _ASSIGNMENT_RETRY_DELAY
        ledger.defer_action(action, pause, f"no {kind} target in view")
        return ActionResult(False, f"no {kind} in reach at the camp or the town center")
    operation, name_before = ledger.new_operation_id(), ledger.selected_name
    result = await _handle_right_click(
        _gather_click(target, f"Send {before} villagers to {kind} ({intent})"), intent
    )
    if not result.success:
        return result
    moved = await _idle_fell(before, before, new_job=(kind, name_before) if before == 1 else None)
    log.info(
        "group_order", action=action, idle_before=before, idle_after=ledger.idle_count,
        target_class=target.class_name, x=target.point[0], y=target.point[1], success=moved,
    )
    return _settle_group(operation, action, moved, f"idle {before} -> {ledger.idle_count}")


# How long a mine or forest is left out: after an order, so that those it has no room for
# go to the next one, and after one where nothing could be done.
_PLACE_USED_SECONDS = 150.0
_PLACE_UNFIT_SECONDS = 600.0
# The furthest a new camp goes from the base, as a share of the map's edge.
_PLACE_REACH = 0.45
# Minimap points this near, at 1080p, are one place: the middle of a mine moves as it is
# mined out.
_SAME_PLACE = 9
# A camp this near the resource, as a share of the frame's height, serves it.
_CAMP_NEAR = 0.3
# Places tried in one order. Each takes two views.
_PLACES_PER_ORDER = 2


# Between dropping a villager from the group and the next order: a click with Ctrl let go
# at once dropped nobody.
_DROP_SECONDS = 0.05
_FILL_RETRY_SECONDS = 15.0


_FARMS_BEFORE_NEXT_CAMP = 8
# 31 cutters at two camps brought 0.15 wood a second each, nine 0.31 (23 December).
_CUTTERS_PER_CAMP = 12
# Villagers who build the ring: a tile of stone takes one of them about ten game seconds.
_WALL_BUILDERS = 6  # Eight and more left too few cutters to pay for soldiers (24 December).
_LEAST_WALL_BUILDERS = 2
_FOOD_FOR_FARMERS_TO_BUILD = 300
_WIDEN_BY, _WIDEN_STEPS = 180, 6
# Until the lines are drawn again for the gaps, and after a failure, in seconds.
_WALLS_AGAIN_SECONDS = 90.0
_WALLS_PATCH_SECONDS = 60.0
# One corner a time is looked at for holes. A look takes 2 to 3 s, and no villager.
_WALL_LOOK_SECONDS = 25.0
_WALL_MENDERS = 3
# After so many rounds the ring counts as whole: a line at the map's edge is never seen.
_MOST_RINGS = 5
# The army window asks for news twice a second.
_ASIDE_LOOKS, _ASIDE_LOOK_SECONDS = 15, 0.1
_WALLS_RETRY_SECONDS = 20.0
_STONE_FOR_TOWN_CENTER = 100
_WALL_KEYS: Mapping[walls.Material, str] = MappingProxyType({"stone": "d", "palisade": "s"})
_GATE_KEY, _GATE_NUDGE = "x", 5
_DRAG_STEP_SECONDS = 0.05  # Three frames at 60 a second. It was 0.12: 0.7 s for each line.
# How far the view leaves the Town Center for a corner, as shares of its size: sideways, up
# and down. The panels at the bottom leave less room below the Town Center.
# All of it must stay in view: two of four corners were left out for a Town Center cut off.
_CORNER_VIEW = (0.29, 0.17, 0.25)
_SIDE_VIEW_DOWN = 0.04
# Holds the builders while the Town Center is selected to find the view again.
_WALL_GROUP = "4"
# Holds those who go from the wood to new farms while the view returns to the Town Center.
_HANDS_GROUP = "3"
_MOST_HANDS = 4


async def _window_aside() -> None:
    """Have the army window leave the game's view. Who calls this lets it come back."""
    hud_layout.ask_aside(True)
    for _ in range(_ASIDE_LOOKS):
        if not hud_layout.covered():
            break
        await asyncio.sleep(_ASIDE_LOOK_SECONDS)


async def _handle_build_walls(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Draw the ring of walls, with the army window out of the way."""
    try:
        await _window_aside()
        return await _draw_ring(intent)
    finally:
        hud_layout.ask_aside(False)


async def _draw_ring(intent: str) -> ActionResult:
    """Draw the ring of walls, corner by corner, with one group of woodcutters."""
    ledger, capture = current_ledger(), _preview_capture_fn
    ledger.defer_action(BUILD_WALLS, _WALLS_RETRY_SECONDS, "just tried")
    if capture is None or _platform == "macos":
        return ActionResult(False, "no walls without a capture and held keys")
    shown = await execute_action(
        {"type": "press", "key": "h", "rescan": True, "intent": f"Show the TC ({intent})"}
    )
    site = _site() if shown.success else None
    if site is None and shown.success and _add_known_home():
        site = _site()
    if site is None:
        return ActionResult(False, "the Town Center isn't in view")
    missing = {
        corner
        for corner in walls.CORNERS
        if any((leg.start, leg.end) not in ledger.wall_legs for leg in walls.legs_at(corner))
    }
    if ledger.walls_drawn >= _MOST_RINGS:
        missing = set()
    if not missing and ledger.base_watch.active(_now()):
        # What the raid tears down is drawn again once it is over.
        ledger.walls_finished_round = False
        return ActionResult(True, "no mending under attack")
    if not missing and ledger.walls_finished_round:
        return await _mend_ring(intent, capture)
    builders = await _wall_crew_at_work()
    if builders < _LEAST_WALL_BUILDERS:
        builders = await _select_wall_builders(_wall_crew() if missing else _WALL_MENDERS)
    if builders < _LEAST_WALL_BUILDERS:
        return ActionResult(False, f"only {builders} builders for the walls")
    if missing:
        ledger.walls_begun_at = _now()
    enemy, drawn, visited = site.enemy, 0, 0
    bank = ledger.resources or {}
    stone, wood = _to_int(bank.get("stone", 0)), _to_int(bank.get("wood", 0))
    operation, begun = ledger.new_operation_id(), stone + wood
    if not ledger.building_counts.get("town_center"):
        # The second Town Center asks for 100: with 20 left after the ring none was built in
        # eleven minutes of the Castle Age (25 December). Palisades close the rest.
        stone = max(stone - _STONE_FOR_TOWN_CENTER, 0)
    log.info("walls_begun", builders=builders, enemy=enemy, stone=stone, wood=wood)
    # A line drawn twice lay a tile beside the first and doubled the wall (match OO). All
    # are drawn again only when none is missing, for the gaps that felled trees leave.
    for corner in [c for c in walls.corners_from(enemy) if c in missing or not missing]:
        view = await _view_of_corner(corner, capture)
        if view is None:  # A second try starts from the Town Center again.
            view = await _view_of_corner(corner, capture)
        if view is None:
            log.info("wall_corner_unseen", corner=corner)
            continue
        for whole in walls.legs_at(corner):
            if missing and (whole.start, whole.end) in ledger.wall_legs:
                continue
            leg = walls.in_view(whole, lambda t, v=view: _layout().on_map(v.grid.point(t)))
            if leg is None:
                log.info("wall_leg_unseen", corner=corner, start=whole.start, end=whole.end)
                continue
            free = leg.free(view.blocked)
            _note_held(whole, leg, view.blocked)
            kind = walls.material(leg, enemy, free, stone, wood)
            points = [view.grid.point(tile) for tile in (leg.start, leg.end)]
            log.info(
                "wall_leg", corner=corner, material=kind, free=free, points=points,
                cut=len(whole.tiles) - len(leg.tiles),
            )
            if not missing:
                # The game skips tiles that have a foundation, so nobody was sent to those
                # left unfinished: the left side was still flags at 29:16 (match QQ).
                spots = [view.grid.point(tile) for tile in walls.spots_on(leg, view.blocked)]
                await _visit_wall(spots, first=drawn + visited == 0)
                visited += len(spots)
            if kind is None:
                continue
            await _draw_wall(kind, points[0], points[1], first=drawn + visited == 0)
            ledger.wall_legs.add((whole.start, whole.end))
            ledger.keeper.walled(tile for tile in leg.tiles if tile not in view.blocked)
            drawn += 1
            if kind == "stone":
                stone -= free * walls.STONE_PRICE
            else:
                wood -= free * walls.PALISADE_PRICE
                gate = walls.gate_at(leg, view.blocked)
                if gate and leg.outward not in ledger.gates and wood >= walls.GATE_PRICE:
                    await _place_gate(view.grid.point(gate))
                    ledger.gates.add(leg.outward)
                    wood -= walls.GATE_PRICE
    ledger.group_selected = False
    await execute_action(
        {"type": "press", "key": "h", "rescan": True, "intent": f"Back to the TC ({intent})"}
    )
    bank = ledger.resources or {}
    spent = begun - _to_int(bank.get("stone", 0)) - _to_int(bank.get("wood", 0))
    if drawn or visited:
        ledger.walls_drawn += 1
        ledger.walls_finished_round = not missing
        whole_ring = len(ledger.wall_legs) >= 2 * len(walls.CORNERS)
        pause = _WALLS_PATCH_SECONDS if whole_ring else _WALLS_AGAIN_SECONDS
        ledger.defer_action(BUILD_WALLS, pause, "the ring was just drawn")
    log.info(
        "walls_drawn", lines=drawn, visited=visited, spent=spent, ring=ledger.walls_drawn
    )
    ledger.record_outcome(
        ActionOutcome(
            operation, BUILD_WALLS, "confirmed" if drawn or visited else "failed", f"{drawn} lines, {spent} spent"
        )
    )
    return ActionResult(drawn + visited > 0, f"{drawn} lines of wall, {spent} stone and wood spent")


def _note_held(whole: walls.Leg, seen: walls.Leg, blocked: frozenset[tuple[int, int]]) -> None:
    """Remember what closes the ring on this line besides walls."""
    held = frozenset(tile for tile in seen.tiles if tile in blocked)
    current_ledger().wall_held[(whole.start, whole.end)] = held


async def _mend_ring(intent: str, capture: PreviewCapture) -> ActionResult:
    """Look at one corner of the ring, and close it where felled trees, an empty mine or a
    burnt house left a hole. Villagers are called only once there is one."""
    ledger = current_ledger()
    ledger.defer_action(BUILD_WALLS, _WALL_LOOK_SECONDS, "just looked for holes")
    corner = walls.CORNERS[ledger.wall_corner_next % len(walls.CORNERS)]
    ledger.wall_corner_next += 1
    view = await _view_of_corner(corner, capture)
    holes = [] if view is None else _holes_at(corner, view)
    log.info("wall_looked_at", corner=corner, seen=view is not None, holes=[len(h) for _, h in holes])
    back: dict[str, object] = {"type": "press", "key": "h", "rescan": True, "intent": f"Back to the TC ({intent})"}
    await execute_action(back)
    if not holes:
        return ActionResult(True, "no hole in the ring")
    builders = await _select_wall_builders(_WALL_MENDERS)
    if builders < _LEAST_WALL_BUILDERS:
        return ActionResult(False, f"only {builders} builders for the walls")
    view = await _view_of_corner(corner, capture)
    closed = 0
    for whole, tiles in [] if view is None else _holes_at(corner, view):
        start, end = (view.grid.point(tile) for tile in (tiles[0], tiles[-1]))
        await _draw_wall("palisade", start, end, first=closed == 0)
        # Seen as a hole until something is noted to stand there: now a wall does.
        key = (whole.start, whole.end)
        ledger.wall_held[key] = ledger.wall_held[key] - set(tiles)
        closed += len(tiles)
    ledger.group_selected = False
    await execute_action(back)
    log.info("wall_mended", corner=corner, tiles=closed, builders=builders)
    return ActionResult(closed > 0, f"{closed} tiles of the ring closed")


def _holes_at(
    corner: base_plan.Tile, view: base_plan.Site
) -> list[tuple[walls.Leg, list[tuple[int, int]]]]:
    """The lines at `corner` with the tiles that stand open now."""
    found = []
    for whole in walls.legs_at(corner):
        leg = walls.in_view(whole, lambda t: _layout().on_map(view.grid.point(t)))
        held = current_ledger().wall_held.get((whole.start, whole.end), frozenset())
        if leg is not None and (tiles := walls.opened(leg, held, view.blocked)):
            found.append((whole, tiles))
    return found


# Real seconds, four game minutes, in which the crew of the last ring still builds, or
# stands beside it.
_CREW_AT_WALLS_SECONDS = 120.0


async def _wall_crew_at_work() -> int:
    """Select those who built the last ring; how many live. Three rings in seven game minutes
    called three crews, and by 20:00 fifteen of 32 gathered nothing (match twelve)."""
    ledger = current_ledger()
    if (
        ledger.walls_begun_at is None
        or _now() - ledger.walls_begun_at > _CREW_AT_WALLS_SECONDS
        or _preview_capture_fn is None
    ):
        return 0
    await _select_wall_group()
    crew = await _trim_selection(_WALL_BUILDERS)
    log.info("wall_crew_again", builders=crew)
    return crew or 0


def _wall_crew() -> int:
    """One in six builds the ring: the town has to pay for soldiers meanwhile."""
    everyone = current_ledger().villagers or 0
    return min(max(everyone // 6, _WALL_MENDERS), _WALL_BUILDERS)


async def _select_wall_builders(count: int | None = None) -> int:
    """Draw a box around the workers who stand closest together; how many were seen.

    Farmers while food is plentiful: the ring kept eight of ten cutters for four minutes,
    some 500 wood, and with 850 food in the bank no barracks was paid (match SS)."""
    for kind in _builders_from():
        spots = _seen_working(kind)
        if len(spots) >= _LEAST_WALL_BUILDERS:
            return await _box_builders(spots, kind, count)
    return 0


_CASTLE_FOOD = 800


def _builders_from() -> tuple[VillagerJob, ...]:
    """Whose work can wait: that of the farmers while more food than wood is in the bank."""
    ledger = current_ledger()
    bank = ledger.resources or {}
    food, wood = _to_int(bank.get("food", 0)), _to_int(bank.get("wood", 0))
    # Ten farmers were four by 19:00, and the food for the age came two minutes later (match
    # twelve): while it is still being saved, the fields keep their people.
    saving = ledger.current_age == "Feudal Age" and food < _CASTLE_FOOD
    if food >= _FOOD_FOR_FARMERS_TO_BUILD and food > wood and not saving:
        return "food", "wood"
    return "wood", "food"


def _seen_working(kind: VillagerJob) -> list[tuple[float, float]]:
    workers, layout = workers_of(list(_detected_entities), kind), _layout()
    return [
        entity.center
        for entity in snapshot_entities(_detected_entities)
        if entity.id in workers and layout.on_map(entity.center)
    ]


_CREW_SPREAD = 450  # Pixels from the first to the farthest: a wider box takes in half the town.


def _crew_box(spots: Sequence[tuple[float, float]]) -> Rect:
    half_x, half_y = _BOX_HALF
    return Rect(
        min(x for x, _ in spots) - half_x, min(y for _, y in spots) - half_y,
        max(x for x, _ in spots) + half_x, max(y for _, y in spots) + half_y,
    )


async def _box_builders(
    spots: list[tuple[float, float]],
    kind: VillagerJob,
    count: int | None = None,
    *,
    for_walls: bool = True,
    widen: bool = False,
) -> int:
    count = count or _WALL_BUILDERS
    people = [e.center for e in snapshot_entities(_detected_entities) if e.class_name == "villager"]

    def surplus(near: list[tuple[float, float]]) -> int:
        # A box takes everybody in it: twelve instead of eight, as a crowd without work
        # stood among the farmers (24 December).
        return max(sum(map(_crew_box(near).contains, people)) - count, 0)

    def spread(near: list[tuple[float, float]]) -> float:
        return max(math.dist(near[0], s) for s in near)

    nearest = [sorted(spots, key=lambda s: math.dist(s, one)) for one in spots]
    group = min(
        (near[:size] for near in nearest for size in {min(count, len(near)), min(_WALL_MENDERS, len(near))}),
        key=lambda near: (surplus(near), spread(near) > _CREW_SPREAD, -len(near), spread(near)),
    )
    around = _crew_box(group)
    left, top, right, bottom = around.x0, around.y0, around.x1, around.y1
    cutters = current_ledger().worker_counts.get("wood")
    counted = _preview_capture_fn is not None  # Then who is too many leaves again.
    if (widen or (len(group) < count and kind == "wood")) and (
        counted or cutters is None or cutters >= 2 * count
    ):
        # With fewer cutters the wider box took all ten, and wood ran out (match YY).
        # On the open fields it took eighteen for eight, and nobody farmed for a game
        # minute (match TT). Trees hide cutters from the detector but not from a box: of 15 three were seen,
        # and three can't close a ring in time (23 December).
        busy = {
            who for who, job in infer_jobs(list(_detected_entities)).items()
            if job not in (kind, IDLE)
        }
        others = [e.center for e in snapshot_entities(_detected_entities) if e.id in busy]
        left, top, right, bottom = _widened(Rect(left, top, right, bottom), others)
    ledger = current_ledger()
    ledger.note_selection_input()
    await _drag_mouse((int(left), int(top)), (int(right), int(bottom)))
    crew = await _trim_selection(count)
    if for_walls and crew != 0:
        await _handle_press(
            {"key": _WALL_GROUP, "modifiers": ["ctrl"], "own_group": True, "opens_menu": True},
            "Keep the builders of the walls",
        )
    ledger.selected_unit, ledger.group_selected = None, True
    log.info("builders_boxed", seen=len(group), selected=crew, wanted=count, job=kind)
    return len(group) if crew is None else min(crew, count)


_SELECTION_DRAWN_SECONDS = 0.12
_TRIM_ROUNDS = 4


async def _trim_selection(most: int) -> int | None:
    """Take units out of the selection until `most` are left; how many there were, if known.

    Trees hide cutters from the detector but not from a box. All eleven went to the walls as
    "six builders" and later thirteen as "three", and no wood came in for five game minutes
    (match eleven, 24 December). The panel shows a picture of each one selected.
    """
    if _preview_capture_fn is None:
        return None
    dropped = 0
    # The row of pictures ends at sixteen: with more, the count goes on once some have left.
    for _ in range(_TRIM_ROUNDS):
        frame = await _preview_capture_fn(time.monotonic() + _SELECTION_DRAWN_SECONDS)
        there = portraits_shown(frame, _layout().first_portrait)
        if there <= most:
            break
        # From the last picture to the left. Two quick clicks on the first one were a double
        # click, which selects everybody in view: of ten boxed for three wall builders 22
        # were on the panel afterwards, farmers and all (25 December).
        for index in range(there - 1, most - 1, -1):
            _check_controls()
            await _drop_from_group(index)
        dropped += there - most
    else:
        frame = await _preview_capture_fn(time.monotonic() + _SELECTION_DRAWN_SECONDS)
        if (left := portraits_shown(frame, _layout().first_portrait)) > 2 * most:
            log.warning("group_too_large", left=left, wanted=most)
            return 0  # An order to them would empty the fields.
        return left + dropped
    return there + dropped


def _widened(box: Rect, others: Sequence[tuple[float, float]]) -> tuple[float, float, float, float]:
    """`box` grown on each side while it stays on the map and takes in none of `others`."""
    sides, layout = [box.x0, box.y0, box.x1, box.y1], _layout()
    step = _WIDEN_BY / _WIDEN_STEPS
    for _ in range(_WIDEN_STEPS):
        for side, sign in enumerate((-1, -1, 1, 1)):
            grown = list(sides)
            grown[side] += sign * step
            area = Rect(*grown)
            corners = [(x, y) for x in (area.x0, area.x1) for y in (area.y0, area.y1)]
            if all(map(layout.on_map, corners)) and not any(map(area.contains, others)):
                sides = grown
    return sides[0], sides[1], sides[2], sides[3]


async def _select_wall_group() -> None:
    await _handle_press(
        {"key": _WALL_GROUP, "own_group": True, "opens_menu": True}, "Select the wall builders"
    )
    ledger = current_ledger()
    ledger.selected_unit, ledger.group_selected = None, True


async def _view_of_corner(corner: base_plan.Tile, capture: PreviewCapture) -> base_plan.Site | None:
    """Move the view so that `corner` of the ring and the Town Center are both in it."""
    site = _site()
    if site is None:
        # The last corner's view had it at the edge, half under a panel.
        await execute_action(
            {"type": "press", "key": "h", "rescan": True, "intent": "Back to the TC for the walls"}
        )
        site = _site()
        await _select_wall_group()
        if site is None:
            return None
    width, height = _window_size()
    across, down = _corner_view(corner)
    middle = site.grid.middle
    target = (int(middle[0] + across * width), int(middle[1] + down * height))
    await _bring_to_centre(target, capture)
    return _site()


def _corner_view(corner: base_plan.Tile) -> tuple[float, float]:
    """How far the view's middle is from the Town Center for a corner, as shares of the view."""
    a, b = corner
    across, down = (a - b) / 2, (a + b) / 2  # Where the corner lies on the screen: -1, 0 or 1.
    sideways, up, below = _CORNER_VIEW
    return across * sideways, down * (up if down < 0 else below) + abs(across) * _SIDE_VIEW_DOWN


async def _draw_wall(
    kind: walls.Material, start: tuple[int, int], end: tuple[int, int], *, first: bool
) -> None:
    """One line of wall. All but the first are held back with Shift until the last is built."""
    ledger = current_ledger()
    for key in (MILITARY_MENU, _WALL_KEYS[kind]):
        await _handle_press({"key": key, "opens_menu": True}, f"Wall of {kind}")
    ledger.note_economic_input()
    with contextlib.nullcontext() if first else _shift_held():
        await _drag_mouse(start, end)


async def _visit_wall(spots: list[tuple[int, int]], *, first: bool) -> None:
    """Send the builders along a line: who finishes a piece goes on to those beside it."""
    for number, spot in enumerate(spots):
        with contextlib.nullcontext() if first and number == 0 else _shift_held():
            _check_controls()
            await _mouse_click(*_translate(*spot), "right")


async def _place_gate(point: tuple[int, int]) -> None:
    """A gate in the line just drawn: the game turns it along the wall and takes its pieces
    away. Held back with Shift like the lines."""
    log.info("wall_gate", point=point)
    for key in (MILITARY_MENU, _GATE_KEY):
        await _handle_press({"key": key, "opens_menu": True}, "Gate in the palisade")
    current_ledger().note_economic_input()
    with _shift_held(), action_clock.spent("input"):
        _check_controls()
        # It turns only once the mouse has moved over the wall.
        pyautogui.moveTo(*_translate(point[0] - _GATE_NUDGE, point[1]))
        await asyncio.sleep(_DRAG_STEP_SECONDS)
        pyautogui.moveTo(*_translate(*point))
        await asyncio.sleep(2 * _DRAG_STEP_SECONDS)
        pyautogui.click()
        await asyncio.sleep(_DRAG_STEP_SECONDS)


async def _drag_mouse(start: tuple[int, int], end: tuple[int, int]) -> None:
    """Drag with the left button from one frame point to another."""
    _check_controls()
    with action_clock.spent("input"):
        pyautogui.moveTo(*_translate(*start))
        await asyncio.sleep(_DRAG_STEP_SECONDS)
        pyautogui.mouseDown(button="left")
        try:
            await asyncio.sleep(_DRAG_STEP_SECONDS)
            pyautogui.moveTo(*_translate((start[0] + end[0]) // 2, (start[1] + end[1]) // 2))
            await asyncio.sleep(_DRAG_STEP_SECONDS)
            pyautogui.moveTo(*_translate(*end))
            await asyncio.sleep(2 * _DRAG_STEP_SECONDS)
        finally:
            pyautogui.mouseUp(button="left")
    await asyncio.sleep(_DRAG_STEP_SECONDS)


async def _handle_fill_farms(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Send one idle villager to each empty farm, without a look in between.

    All idle ones are ordered to a farm, then one leaves the group and keeps that order,
    and the others go to the next farm. The game spreads a group only by luck: of three
    ordered to one farm two stood idle on it.
    """
    ledger = current_ledger()
    ledger.defer_action(FILL_FARMS, _FILL_RETRY_SECONDS, "just tried")
    if _platform == "macos":
        return ActionResult(False, "no held keys on macOS")
    before = ledger.idle_count or 1
    if failure := await _select_idle_group(None, intent):
        return ActionResult(False, failure)
    layout = _layout()
    scene = snapshot_entities(_detected_entities)
    spots = [
        found.point
        for farm in empty_farms(_detected_entities, ledger.worker_counts.get("food"))
        if (found := click_point(farm, scene, layout)) is not None and found.clear
    ]
    before = ledger.idle_count or before
    spots = spots[:before]
    if not spots:
        ledger.group_selected = False
        ledger.farm_watch.empty = 0
        return ActionResult(False, "no farm stands empty in this view")
    operation = ledger.new_operation_id()
    with _background_pause_fn():
        for turn, spot in enumerate(spots):
            _check_controls()
            if turn:
                await _drop_from_group(0)
            ledger.note_economic_input()
            await _mouse_click(*_translate(*spot), "right")
    moved = await _idle_fell(before, len(spots))
    ledger.farm_watch.empty = 0  # Until the next view of the Town Center.
    log.info(
        "farms_filled", farms=len(spots), idle_before=before, idle_after=ledger.idle_count,
        success=moved,
    )
    ledger.group_selected = False
    detail = f"{len(spots)} farms, idle {before} -> {ledger.idle_count}"
    ledger.record_outcome(
        ActionOutcome(operation, FILL_FARMS, "confirmed" if moved else "failed", detail)
    )
    return ActionResult(moved, detail)


async def _drop_from_group(index: int) -> None:
    """Take a villager out of the selected group: Ctrl and a click on the picture."""
    spot = portrait_at(_layout().first_portrait, index, _window_size()[1])
    pyautogui.keyDown("ctrl")
    try:
        await asyncio.sleep(_DROP_SECONDS)
        await _mouse_click(*_translate(*spot), "left")
        await asyncio.sleep(_DROP_SECONDS)
    finally:
        pyautogui.keyUp("ctrl")
    await asyncio.sleep(_DROP_SECONDS)


async def _handle_send_crowd(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Send every idle villager to the nearest mine or forest in one go.

    The minimap shows where, so nothing needs to be on the screen before.
    """
    kind = cast("CrowdKind", action_dict["resource"])
    ledger = current_ledger()
    before = ledger.idle_count or 0
    capture = _preview_capture_fn
    if capture is None:
        ledger.defer_action(SEND_CROWD, _GROUP_RETRY_SECONDS, "no frame capture")
        return ActionResult(False, "no frame capture to find the resource with")
    # Held back until it worked, so that a failure never blocks everything else.
    ledger.defer_action(crowd_action(kind), _ASSIGNMENT_RETRY_DELAY, "until this order worked")
    frame = await capture(time.monotonic())
    found = await asyncio.to_thread(resource_places, frame, kind)
    places = _places_in_reach(found)
    log.info("crowd_places", kind=kind, idle=before, shown=len(found), in_reach=len(places))
    if not places and kind == "wood" and _camp_view(kind) is not None:
        # The minimap showed no forest though one stood by the camp (25 December).
        return await _send_idle_group(kind, intent, least=1)
    if not places:
        ledger.defer_action(crowd_action(kind), _GROUP_RETRY_SECONDS, f"no {kind} in reach")
        return ActionResult(False, f"the minimap shows no {kind} near the base")
    point, failure = places[0], ""
    for point in places[:_PLACES_PER_ORDER]:
        failure = await _send_crowd_to(kind, point, intent) or ""
        ledger.place_until[point] = _now() + (
            _PLACE_UNFIT_SECONDS if failure else _PLACE_USED_SECONDS
        )
        if not failure:
            break
        log.warning("crowd_place_failed", kind=kind, point=point, reason=failure)
    ledger.group_selected = False
    if failure:
        return ActionResult(False, failure)
    moved = await _idle_fell(before, before)
    log.info(
        "crowd_sent", kind=kind, point=point, idle_before=before,
        idle_after=ledger.idle_count, success=moved,
    )
    if moved:
        ledger.retry_after.pop(crowd_action(kind), None)
    detail = f"idle {before} -> {ledger.idle_count}"
    status = "confirmed" if moved else "failed"
    ledger.record_outcome(
        ActionOutcome(ledger.new_operation_id(), crowd_action(kind), status, detail)
    )
    return ActionResult(moved, detail)


def _places_in_reach(found: Sequence[ResourcePlace]) -> list[tuple[int, int]]:
    """The places near the base and not tried lately, the nearest first.

    One nearer to an enemy than to the base is left out.
    """
    ledger = current_ledger()
    groups = ledger.minimap.groups if ledger.minimap is not None else ()
    home = own_base(groups)
    if home is None:
        return []
    now, same = _now(), _SAME_PLACE * _window_size()[1] / 1080
    tried = [point for point, until in ledger.place_until.items() if until > now]
    enemies = [group for group in groups if group.is_enemy]
    near: list[tuple[float, tuple[int, int]]] = []
    for place in found:
        away = math.dist(place.place, home.place)
        if (
            away > _PLACE_REACH
            or any(math.dist(place.place, enemy.place) < away for enemy in enemies)
            or any(math.dist(place.point, point) < same for point in tried)
        ):
            continue
        near.append((away, place.point))
    return [point for _, point in sorted(near)]


async def _send_crowd_to(kind: CrowdKind, point: tuple[int, int], intent: str) -> str | None:
    """Order the idle villagers to the resource at a minimap point; why not, or None."""
    ledger = current_ledger()
    ledger.group_selected = False
    ledger.note_view_key()  # Like a camera key: it spends nothing.
    ledger.spatial_valid = False
    await _mouse_click(*_translate(*point), "left")
    if failure := await _select_all_idle(intent):
        return failure
    camp = _CAMP_BY_KIND[kind]
    width, height = _window_size()
    middle = (width / 2, height / 2)
    target = gather_target(_detected_entities, kind, middle, _layout())
    if target is None and kind == "wood":
        return "no tree stands there any more"
    if target is not None and _camp_near(camp.subject, target.point):
        sent = await _handle_right_click(
            _gather_click(target, f"Send the idle villagers to {kind} ({intent})"), intent
        )
        return None if sent.success else sent.detail
    return await _build_camp_with_group(camp, intent)


def _camp_near(name: str, point: tuple[int, int]) -> bool:
    """Whether a camp of this kind stands in view beside `point`."""
    reach = _CAMP_NEAR * _window_size()[1]
    return any(
        entity.class_name == name and math.dist(entity.center, point) < reach
        for entity in snapshot_entities(_detected_entities)
    )


async def _build_camp_with_group(camp: ActionSpec, intent: str) -> str | None:
    """Have the selected villagers build a camp in this view; they gather there by
    themselves afterwards. Why not, or None."""
    ledger = current_ledger()
    ledger.camp_wanted = camp.subject
    try:
        if rejection := build_rejection(camp.key, intent):
            return rejection
        steps = build_menu_steps(camp.key, intent)
        failure = None
        for step in steps[:-1]:
            result = await execute_action(step)
            if not result.success:
                failure = result.detail
                break
        await execute_action(steps[-1])  # Whatever happened, no menu stays open.
        return failure
    finally:
        ledger.camp_wanted = ""


def _settle_group(operation: int, action: str, worked: bool, detail: str) -> ActionResult:
    """Record what a group order did; one that did nothing gives way to single orders."""
    ledger = current_ledger()
    ledger.group_selected = False
    ledger.record_outcome(
        ActionOutcome(operation, action, "confirmed" if worked else "failed", detail)
    )
    if not worked:
        ledger.defer_action(GROUP_ORDERS, _GROUP_RETRY_SECONDS, "a group order changed nothing")
    return ActionResult(worked, detail)


async def _handle_build_farms(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Select every idle villager and place a farm for each, holding Shift.

    With Shift held the farm stays on the cursor after a click, and the villagers take
    the farms one after another. A farm at a time needed about 5 s for each villager.
    """
    ledger = current_ledger()
    capture = _preview_capture_fn
    before = ledger.idle_count
    if capture is None:
        return ActionResult(False, "no frame capture to check the farms' ground with")
    if _platform == "macos":  # Clicks there carry no held key.
        ledger.defer_action(GROUP_ORDERS, _GROUP_RETRY_SECONDS, "no held keys on macOS")
        return ActionResult(False, "farms are placed one at a time on macOS")
    if before is None or before < GROUP_LEAST:
        return ActionResult(False, "too few idle villagers for a group order")
    farm = BUILDINGS[(ECON_MENU, _FARM_KEY)]
    if not eligible(farm, ledger_policy_state()):
        return ActionResult(False, "farms no longer eligible against observed state")
    wanted = max(min(_to_int(action_dict["count"]), before), 1)
    mill = _camp_view("farm")
    # Around the Town Center first, which also takes food in; then around the mill.
    for view in (None, mill) if mill is not None else (None,):
        if failure := await _select_idle_group(view, intent, remembered=True):
            ledger.defer_action(GROUP_ORDERS, _GROUP_RETRY_SECONDS, failure)
            return ActionResult(False, failure)
        operation = ledger.new_operation_id()
        wood = (ledger.resources or {}).get("wood")
        price = _cost_of(farm)[0][1]
        affordable = wanted if wood is None else min(wanted, wood // price)
        look = ledger.farm_pace.look
        place = _place_farms(affordable, capture, intent) if look else _click_farms(
            affordable, intent
        )
        if clicks := await place:
            return await _settle_farms(operation, clicks, before, wood, quick=not look)
    ledger.defer_action(farm.id, _ASSIGNMENT_RETRY_DELAY, "no ground for farms in view")
    return ActionResult(False, "no valid ground for farms at the town center or the mill")


async def _farm_on_cursor(intent: str) -> bool:
    """Open the build menu and pick the farm. The selection was checked before."""
    for key in (ECON_MENU, _FARM_KEY):
        opened = await execute_action(
            {"type": "press", "key": key, "opens_menu": True, "intent": f"Farms ({intent})"}
        )
        if not opened.success:
            return False
    return True


async def _click_farms(wanted: int, intent: str) -> int:
    """Click `wanted` farms down one after another without looking; how many clicks.

    A click on refused ground costs nothing and leaves the farm on the cursor, and with
    no farm there it only selects. The wood tells afterwards how many were placed.
    """
    spots = _farm_spots(_footprint("farm"), wanted)
    if not spots or not await _farm_on_cursor(intent):
        return 0
    gap = current_ledger().farm_pace.gap
    clicked = 0
    current_ledger().clicked_farms = []
    with _background_pause_fn(), _shift_held():
        for spot in spots:
            _check_controls()
            current_ledger().note_economic_input()
            await _mouse_click(*_translate(*spot), "left")
            if (tile := _note_on_map("farm", spot)) is not None:
                current_ledger().clicked_farms.append(tile)
            clicked += 1
            await _settle(gap)
    log.info("farms_clicked", placed=clicked, wanted=wanted, gap_ms=round(gap * 1000))
    # Drops the farm still on the cursor, as after a single building.
    await execute_action({"type": "press", "key": "h", "intent": "Clear the build cursor"})
    return clicked


async def _place_farms(wanted: int, capture: PreviewCapture, intent: str) -> int:
    """Place up to `wanted` farms where the game's preview accepts them; how many.

    The careful way, after a quick batch lost most of its farms: it learns which ground
    the game refuses, which one reading of the wood can't tell.
    """
    if not await _farm_on_cursor(intent):
        return 0
    footprint = _footprint("farm")
    placed = missed = 0
    with _background_pause_fn(), _shift_held():
        for spot in _farm_spots(footprint, 2 * wanted + _FARM_MISSES):
            hover = await _hover_candidates([spot], footprint, capture)
            if hover.accepted is None:
                _remember_red_previews("farm", hover.red)
                missed += 1
                if missed >= _FARM_MISSES or not hover.any_drawn:
                    break
                continue
            _check_controls()
            current_ledger().note_economic_input()
            await _mouse_click(*_translate(*spot), "left")
            _note_on_map("farm", spot)
            placed += 1
            missed = 0
            if placed == wanted:
                break
    log.info("farms_clicked", placed=placed, wanted=wanted)
    # Drops whatever is left on the cursor, as after a single building.
    await execute_action({"type": "press", "key": "h", "intent": "Clear the build cursor"})
    return placed


@contextlib.contextmanager
def _shift_held() -> Iterator[None]:
    """Hold Shift, and let go whatever happens: held on, it would change every key."""
    pyautogui.keyDown("shift")
    try:
        yield
    finally:
        pyautogui.keyUp("shift")


def _farm_spots(footprint: _Footprint, limit: int) -> list[tuple[int, int]]:
    """Ground for up to `limit` farms that don't overlap: the planner's around the Town
    Center and the mills. Only before there is a map, then what is free nearest the base."""
    taken = _planned_spots(ECON_MENU, _FARM_KEY)[:limit]
    if _map_fix() is not None:
        return taken
    for x, y in _free_ground(_home_anchor(), footprint):
        if len(taken) == limit:
            break
        if _apart((x, y), taken, footprint):
            taken.append((x, y))
    return taken


async def _settle_farms(
    operation: int, clicks: int, idle_before: int, wood_before: int | None, *, quick: bool
) -> ActionResult:
    """Judge the farms by the villagers that set off and the wood that was paid."""
    ledger = current_ledger()
    price = _cost_of(BUILDINGS[(ECON_MENU, _FARM_KEY)])[0][1]
    await _settle(_GROUP_LOOK_GAP)  # The last farm is paid a moment after its click.
    moved = await _idle_fell(idle_before, min(clicks, idle_before))
    wood = (ledger.resources or {}).get("wood")
    farms = farms_paid(wood_before, wood, price, clicks)
    paid = farms > 0
    if not paid:  # None of them stands: their places are free again.
        for tile in ledger.clicked_farms:
            ledger.keeper.unplaced("farm", tile)
    ledger.clicked_farms = []
    pace = ledger.farm_pace
    log.info(
        "farm_batch", quick=quick, gap_ms=round(pace.gap * 1000), clicked=clicks, paid=farms,
        game_speed=game_clock.speed(),
    )
    if quick:
        pace.note(clicks, farms)
    else:
        pace.look = False
    log.info(
        "group_order", action="build_farm", idle_before=idle_before,
        idle_after=ledger.idle_count, farms=clicks, wood_before=wood_before, wood_after=wood,
        success=moved or paid,
    )
    result = _settle_group(
        operation, "build_farm", moved or paid,
        f"{clicks} farms, idle {idle_before} -> {ledger.idle_count}, wood {wood_before} -> {wood}",
    )
    if quick and not result.success:
        ledger.retry_after.pop(GROUP_ORDERS, None)  # The next batch looks at each spot.
    return result


async def _order_to_gather(
    target: ClickTarget, kind: ResourceKind, source: ResourceKind | None, intent: str
) -> ActionResult:
    """Right-click `target` of `kind` for the selected villager, idle or working `source`.

    The order stays pending until the HUD worker counts show it took.
    """
    ledger = current_ledger()
    job_before = ledger.selected_job
    pending = _PendingAssignment(
        operation_id=ledger.new_operation_id(),
        resource=kind,
        target_id=target.entity_id,
        idle_count_before=ledger.idle_count,
        workers_before=ledger.worker_counts.get(kind),
        noted_at_snapshot=ledger.snapshot_count,
        command_revision=ledger.input_revision + 1,
        settle_deadline=_now() + _ASSIGNMENT_SETTLE_SECONDS,
        source=source,
        source_workers_before=None if source is None else ledger.worker_counts.get(source),
        villagers_before=ledger.villagers,
    )
    action = pending.action
    ledger.pending_assignment = pending
    ledger.record_outcome(
        ActionOutcome(pending.operation_id, action, "pending", "awaiting worker count")
    )
    log.info(
        "gather_order_target",
        action_id=pending.operation_id,
        action=action,
        target_id=target.entity_id,
        target_class=target.class_name,
        x=target.point[0],
        y=target.point[1],
    )
    try:
        result = await _handle_right_click(
            _gather_click(target, f"Send the villager to {kind} ({intent})"), intent
        )
    except asyncio.CancelledError:
        if ledger.input_revision < pending.command_revision:
            ledger.pending_assignment = None
            ledger.record_outcome(
                ActionOutcome(pending.operation_id, action, "cancelled", "before click")
            )
        else:
            ledger.record_outcome(
                ActionOutcome(pending.operation_id, action, "uncertain", "click interrupted")
            )
        raise
    if not result.success:
        ledger.pending_assignment = None
        ledger.record_outcome(ActionOutcome(pending.operation_id, action, "failed", result.detail))
        return result
    refresh = await _refresh_after_input(action, pending.operation_id)
    if not refresh.success:
        return refresh
    _confirm_by_job(pending, job_before)
    return ActionResult(True, "assignment pending workforce confirmation")


# Keys of the default hotkeys: ctrl with this selects up to 60 idle soldiers without
# moving the camera, and this one makes the selection wait for an attack-move target.
_IDLE_ARMY_KEY = ","
_ATTACK_MOVE_KEY = "r"
# The soldiers' control groups, the main army's first. The player uses 1 and 2; the agent
# takes the others from 0 downwards and never goes below 3.
ARMY_GROUPS = ("0", "9", "8", "7")
# One villager on each: a key selects a builder, where a click on one that walks missed.
BUILDER_GROUPS = ("6", "5")
# The game selects at most 60 units at once; four selections hold the population limit.
_ARMY_SELECTION_LIMIT = 4
# How often, and how long after an input, the command grid is looked at for its answer.
_GRID_LOOKS = 3
_GRID_SETTLE_SECONDS = 0.25
# A minimap reading older than this may no longer show where a player is.
_MINIMAP_MAX_AGE_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class _IdleSelection:
    """Whether selecting the idle soldiers selected any, or why it couldn't be told."""

    soldiers: bool
    failure: str | None = None


@dataclass(frozen=True, slots=True)
class _ArmyOrders:
    """How many selections of soldiers were ordered, and why ordering stopped early."""

    selections: int
    failure: str | None = None


async def _handle_read_army(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """See whether any soldier is idle: select the idle ones and look at the grid.

    The selection moves no camera and is left as it is: the next action selects
    what it needs, as after an attack order.
    """
    capture = _preview_capture_fn
    if capture is None:
        return _army_reading_failed("no frame capture to check the command grid with")
    selection = await _select_idle_soldiers(capture)
    if selection.failure is not None:
        return _army_reading_failed(selection.failure)
    if selection.soldiers:
        await _add_to_army_group(ARMY_GROUPS[0])
    current_ledger().army = ArmyReading(selection.soldiers, _now())
    log.info("army_read", idle=selection.soldiers)
    return ActionResult(True, "soldiers are idle" if selection.soldiers else "no soldier is idle")


def _army_reading_failed(reason: str) -> ActionResult:
    current_ledger().defer_action(READ_ARMY, _READING_RETRY_SECONDS, reason)
    return ActionResult(False, f"army not read: {reason}")


async def _handle_attack_army(action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Attack-move every idle soldier to a player's largest group on the minimap.

    Ctrl+comma selects up to 60 idle soldiers without moving the camera, and an
    empty grid after it means none is left. R waits for a target, shown by the
    grid's cancel X; a click on the minimap then gives the order without moving the
    camera, shown by the Stop button (army probe, 2026-12-17).
    """
    color = action_dict.get("color")
    if color not in ENEMY_COLORS:
        return ActionResult(False, f"no attack on {color!r}")
    capture = _preview_capture_fn
    if capture is None:
        return ActionResult(False, "no frame capture to check the command grid with")
    target = _attack_target(color)
    if isinstance(target, ActionResult):
        return target
    orders = await _order_idle_army(target.point, capture)
    return _settle_attack(color, target, orders)


# How long soldiers sent to defend are left to it before the next look for idle ones.
_DEFEND_PAUSE_SECONDS = 8.0
# The same when no soldier was idle, or the few there are were called to the Town Center.
# Nine looks in a row found nobody, 1.2 s each, while the bank could have paid for more.
_NOBODY_PAUSE_SECONDS = 20.0


async def _handle_defend_base(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Take dying villagers in, then attack-move soldiers to the enemies at the base.

    Only idle soldiers are sent, so that those fighting aren't disturbed: small raids
    called one attack after another home. An army sent away comes back once villagers die.
    """
    ledger = current_ledger()
    capture = _preview_capture_fn
    if capture is None:
        return ActionResult(False, "no frame capture to check the command grid with")
    if _bell_wanted(ledger, _now()):
        await _ring_town_bell()
        if DEFEND_BASE in ledger_policy_state().suppressed_actions:
            return ActionResult(ledger.bell_rung_at is not None, "bell rung; soldiers just sent")
    threat = _current_threat(ledger, _now())
    if threat is None:
        return ActionResult(ledger.bell_rung_at is not None, "no enemy seen at the base just now")
    # Whatever comes of it: soldiers already fighting are not idle.
    ledger.defer_action(DEFEND_BASE, _DEFEND_PAUSE_SECONDS, "soldiers just sent")
    if ledger_policy_state().enemy_countdown is not None:
        return ActionResult(ledger.bell_rung_at is not None, "the army has a countdown to stop")
    if ledger_policy_state().military == 0:  # None is unread, and no reason to stay away.
        return ActionResult(ledger.bell_rung_at is not None, "no soldiers to defend with")
    recalled = _army_is_away(ledger) and ledger.base_watch.villagers_dying(_now())
    home = None if recalled else _hold_at_home(ledger)
    point = threat.point if home is None else home
    orders = await (_recall_army if recalled else _order_idle_army)(point, capture)
    if home is not None or not (orders.selections or orders.failure):
        ledger.defer_action(DEFEND_BASE, _NOBODY_PAUSE_SECONDS, "few soldiers or none")
    log.info(
        "defence_ordered",
        recalled=recalled,
        selections=orders.selections,
        point=point,
        held_at_home=home is not None,
        on_minimap=threat.input_revision is None,
        failure=orders.failure,
    )
    if orders.selections or orders.failure is None:
        ledger.army = ArmyReading(idle=False, at=_now())
    if orders.failure is not None:
        return ActionResult(False, orders.failure)
    detail = f"{orders.selections} selection(s) of soldiers sent to defend at {point}"
    ledger.record_outcome(ActionOutcome(ledger.new_operation_id(), DEFEND_BASE, "confirmed", detail))
    return ActionResult(True, detail)


def _hold_at_home(ledger: ActionLedger) -> tuple[int, int] | None:
    """The minimap point of the base's middle while the soldiers are too few to meet a
    troop, or None when they may go. Not only once it stands in the base: sixteen went
    out a moment before that, and twelve were dead in 20 s (23 December)."""
    if not _few_soldiers(ledger, _FEW_TO_GO_OUT):
        return None
    home = own_base(ledger.minimap.groups) if ledger.minimap is not None else None
    return None if home is None else home.point


def _army_is_away(ledger: ActionLedger) -> bool:
    """Whether soldiers were sent out and not called home since."""
    sent, recalled = ledger.last_attack, ledger.army_recalled_at
    return sent is not None and (recalled is None or recalled < sent.at)


async def _recall_army(point: tuple[int, int], capture: PreviewCapture) -> _ArmyOrders:
    """Attack-move the army sent out to `point`, or all soldiers when no group has it.

    The groups bring back more than the 60 one selection holds, and leave those alone
    who already fight at home.
    """
    brought = 0
    for group in tuple(current_ledger().army_groups):
        selection = await _select_soldiers(capture, None, f"Select army group {group}", key=group)
        if selection.failure is not None:
            return _ArmyOrders(brought, selection.failure)
        if not selection.soldiers:
            current_ledger().army_groups.remove(group)  # All dead: it is made anew.
            log.info("army_group_empty", group=group)
            continue
        if failure := await _attack_move(point, capture):
            return _ArmyOrders(brought, failure)
        brought += 1
    log.info("army_recalled", groups=brought)
    if brought:
        current_ledger().army_recalled_at = _now()
        return _ArmyOrders(brought)
    selection = await _select_soldiers(capture, "shift", "Select all soldiers")
    if selection.failure is not None or not selection.soldiers:
        return _ArmyOrders(0, selection.failure)
    if failure := await _attack_move(point, capture):
        return _ArmyOrders(0, failure)
    current_ledger().army_recalled_at = _now()
    return _ArmyOrders(1)


_BELL_KEY = "b"
# "All Back to Work", then the bell once more, which switches it off. "Go Back to Work" (F)
# sent only the 15 inside to work and 23 beside them stood idle; after either key alone the
# bell was still on, and the next ring only switched it off (two matches, 23 December).
_BACK_TO_WORK_KEYS = ("v", _BELL_KEY)


async def _ring_town_bell() -> None:
    """Have the villagers take shelter in the Town Center."""
    ledger = current_ledger()
    if rejection := await _press_at_town_center((_BELL_KEY,), "Ring the town bell"):
        log.info("bell_not_rung", reason=rejection)
        ledger.bell_ended_at = _now()  # Not again at once: the soldiers come first.
        return
    again = ledger.bell_rung_at is not None
    ledger.bell_rung_at, ledger.bell_working = _now(), sum(ledger.worker_counts.values())
    log.info("bell_rung", villagers=ledger.villagers, working=ledger.bell_working, again=again)


async def _handle_all_back_to_work(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """End the town bell's shelter."""
    ledger = current_ledger()
    if rejection := await _press_at_town_center(_BACK_TO_WORK_KEYS, "All back to work"):
        ledger.defer_action(ALL_BACK_TO_WORK, 2.0, rejection)
        return ActionResult(False, rejection)
    ledger.bell_rung_at, ledger.bell_ended_at = None, _now()
    log.info("bell_ended", villagers=ledger.villagers, working=sum(ledger.worker_counts.values()))
    return ActionResult(True, "villagers sent back to work")


# How long to leave the gather points alone after a try that failed. In the first two ages
# each villager counts, so sooner there.
_GATHER_POINT_RETRY_SECONDS = 45.0
_OPENING_GATHER_RETRY_SECONDS = 20.0
_OPENING_AGES = frozenset({"Dark Age", "Feudal Age"})


async def _handle_set_gather_points(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Right-click a resource for the Town Centers, and open ground for the soldiers.

    A right-click with a building selected sets its gather point. The Town Center's name
    in the panel proves the first one; for the second, that the name went away.
    """
    ledger = current_ledger()
    wanted = cast("ResourceKind", action_dict["resource"])
    opening = ledger.current_age in _OPENING_AGES
    pause = _OPENING_GATHER_RETRY_SECONDS if opening else _GATHER_POINT_RETRY_SECONDS
    ledger.defer_action(GATHER_POINTS, pause, "just tried")
    # Only sheep walk, and only the ground at its foot is asked for then.
    if not await _show_home(intent, remembered=action_dict.get("at_foot") is True):
        return ActionResult(False, "the Town Center could not be shown")
    if rejection := await _panel_rejection("town_center"):
        return ActionResult(False, rejection)
    home_view = ledger.camera_revision
    at_foot = action_dict.get("at_foot") is True
    if at_foot:
        await _gather_at_the_foot(intent)
        kind = None
    else:
        kind = await _send_new_villagers(wanted, intent, opening=opening)
    state = ledger_policy_state(ledger)
    buildings = military_buildings(state)
    if buildings and ledger.camera_revision != home_view:
        # The soldiers' place is looked for around the Town Center.
        await execute_action(
            {"type": "press", "key": "h", "rescan": True, "intent": f"Back to the TC ({intent})"}
        )
    place = await _gather_soldiers(intent) if buildings else None
    before = ledger.gather_points
    missed = (kind is None and not at_foot) or bool(buildings and place is None)
    misses = 1 + (before.misses if before.wanted == wanted else 0) if missed else 0
    ledger.gather_points = GatherPoints(
        wanted, kind, _now(), buildings if place is not None else 0, misses, at_foot=at_foot
    )
    log.info(
        "gather_points_set", wanted=wanted, kind=kind, soldiers=place,
        military_buildings=buildings, misses=misses, at_foot=at_foot,
    )
    if buildings and place is None:
        return ActionResult(False, f"villagers to {kind}; no gather point for the soldiers")
    return ActionResult(
        at_foot or kind is not None or place is not None,
        "villagers to the foot of the town center" if at_foot else f"villagers to {kind}",
    )


# Sheep to bring in one go: each takes two clicks and a look, about a second.
_SHEEP_AT_ONCE = 3
# How long to leave the sheep alone: they walk slowly, and some aren't ours.
_HERD_RETRY_SECONDS = 45.0
# Pixels a sheep may have walked until the next look. Two that stand closer than this
# count as one until the next time.
_SAME_SHEEP = 40


async def _handle_herd_sheep(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Send sheep that stand away from the Town Center to its foot.

    Villagers carry the food back to the Town Center, so a far sheep costs their time. A
    click on a sheep selects it whoever it belongs to; only ours obeys.
    """
    ledger = current_ledger()
    ledger.defer_action(HERD_SHEEP, _HERD_RETRY_SECONDS, "just tried")
    seen = snapshot_entities(_detected_entities)
    home = next((e for e in seen if e.class_name == "town_center"), None)
    if home is not None and home.bbox is not None and not _far_sheep(home):
        return ActionResult(False, "every sheep in view is at the Town Center")
    if not await _spatial_refresh():
        return ActionResult(False, "no fresh view to find sheep in")
    town_center = next(
        (e for e in snapshot_entities(_detected_entities) if e.class_name == "town_center"), None
    )
    if town_center is None or town_center.bbox is None:
        return ActionResult(False, "the Town Center is not in view")
    sent = 0
    foot = _foot_click(town_center.bbox)
    tried: list[tuple[int, int]] = []
    for turn in range(_SHEEP_AT_ONCE):
        if turn and not await _spatial_refresh():
            break  # Reading the panel took longer than a sheep's box may be used.
        sheep = next((s for s in _far_sheep(town_center) if not _tried(s, tried)), None)
        if sheep is None:
            break
        tried.append(sheep.point)
        clicked = await _handle_click({**_gather_click(sheep, intent), "type": "click"}, intent)
        if not clicked.success:
            continue
        if not await _animal_selected():
            continue  # A villager or the ground was hit: the order would be wrong.
        sent += (await _handle_right_click(foot, intent)).success
    log.info("sheep_herded", sent=sent)
    return ActionResult(sent > 0, f"{sent} sheep sent to the Town Center")


async def _animal_selected() -> bool:
    """Whether the click selected a herd animal, after a second look when the first shows
    nothing: it came before the game had drawn the panel, and the same click that sent a
    sheep in one game sent none in the next."""
    ledger = current_ledger()
    await _settle(PANEL_SETTLE_DELAY)
    for look in range(2):
        if look:
            await _settle(_PANEL_SECOND_LOOK_SECONDS)
        if await _selection_refresh() and ledger.selected_unit is not None:
            break
    return ledger.selected_unit in _HERD_IN_PANEL


# How long to leave the far sheep alone after a trip.
_FETCH_RETRY_SECONDS = 12.0
# A look that came back later than this leaves no time for the clicks.
_TRIP_LOOK_SECONDS = 2.0
# Minimap pixels at 1080p from the Town Center's middle to its foot.
_FOOT_ON_MINIMAP = 4


async def _handle_fetch_sheep(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Look at a dot of ours that stands still out of view, and send the sheep there home.

    One short trip: the view goes there and comes back, whatever was found.
    """
    ledger, capture = current_ledger(), _preview_capture_fn
    ledger.defer_action(FETCH_SHEEP, _FETCH_RETRY_SECONDS, "just tried")
    town_center = _resolve_target_class("town_center")
    if capture is None or town_center is None or not _fresh_spatial_cache():
        return ActionResult(False, "the Town Center is not in view")
    began = time.monotonic()
    frame = await capture(began)
    width, height = _window_size()
    home = view_centre_after(frame, (town_center[0] - width / 2, town_center[1] - height / 2))
    dot = ledger.far_sheep.choose(await asyncio.to_thread(far_dots, frame))
    if home is None or dot is None:
        return ActionResult(False, "no dot out of view that stands still")
    ledger.far_sheep.trips += 1
    ledger.far_sheep.note_place(dot.place)
    foot = (home[0], home[1] + round(_FOOT_ON_MINIMAP * height / 1080))
    if not await _show_on_minimap(dot.point):
        failure = "no view of the dot"
    elif time.monotonic() - began > _TRIP_LOOK_SECONDS:
        failure = "the look took too long"
    else:
        failure = await _send_the_flock(foot, intent)
    ledger.note_view_key()
    ledger.spatial_valid = False  # The next frame shows the Town Center: no look of its own.
    await _mouse_click(*_translate(*home), "left")
    log.info(
        "far_sheep_trip", minimap=dot.point, sent=not failure, reason=failure,
        trips=ledger.far_sheep.trips, seconds=round(time.monotonic() - began, 2),
    )
    return ActionResult(not failure, failure or "far sheep sent to the Town Center")


async def _send_the_flock(foot: tuple[int, int], intent: str) -> str:
    """Select every sheep in view and order them to a minimap point; why not, or "".

    A double-click selects all of a kind in view. One click before it proves the kind: on
    a villager it would call every villager there from its work.
    """
    width, height = _window_size()
    animals = [e for e in snapshot_entities(_detected_entities) if e.class_name in _STILL_ANIMALS]
    if not animals:
        return "no sheep there"
    nearest = min(animals, key=lambda e: math.dist(e.center, (width / 2, height / 2)))
    point = (int(nearest.center[0]), int(nearest.center[1]))
    sheep = ClickTarget(nearest.id, nearest.class_name, nearest.center, point)
    clicked = await _handle_click({**_gather_click(sheep, intent), "type": "click"}, intent)
    if not clicked.success:
        return clicked.detail
    if not await _animal_selected():
        return f"the click selected {current_ledger().selected_unit}, no sheep"
    current_ledger().note_selection_input()
    for _ in range(2):
        await _mouse_click(*_translate(*point), "left")
    await _settle(PANEL_SETTLE_DELAY)
    current_ledger().note_input()
    await _mouse_click(*_translate(*foot), _command_button)
    return ""


def _tried(sheep: ClickTarget, before: Sequence[tuple[int, int]]) -> bool:
    """Whether this sheep had its click: one that was sent off has only begun to walk."""
    return any(math.dist(sheep.point, point) < _SAME_SHEEP for point in before)


def _far_sheep(town_center: EntitySnapshot) -> list[ClickTarget]:
    """Herd animals in view that aren't at the Town Center, the nearest first."""
    left, _top, right, _bottom = town_center.bbox or (0, 0, 0, 0)
    far = [
        ClickTarget(e.id, e.class_name, e.center, (int(e.center[0]), int(e.center[1])))
        for e in snapshot_entities(_detected_entities)
        if e.class_name in _STILL_ANIMALS
        and math.dist(e.center, town_center.center) > 0.9 * (right - left)
    ]
    return sorted(far, key=lambda sheep: math.dist(sheep.center, town_center.center))


async def _send_new_villagers(
    wanted: ResourceKind, intent: str, *, opening: bool = False
) -> ResourceKind | None:
    """Set the Town Centers' gather point to `wanted`, or to what else is in view there.

    Not to anything else in the opening: sheep stood out of view at second 20 of a game,
    the villagers went to wood, and food stayed below 60 for minutes.
    """
    width, height = _window_size()
    others = [] if opening else [
        k for k in ("wood", "food", "gold") if k in gatherable_kinds(current_ledger().current_age)
    ]
    for kind in dict.fromkeys((wanted, *others)):
        target = gather_target(_detected_entities, kind, (width / 2, height / 2), _layout())
        if target is None:
            continue
        several = current_ledger().select_all.stands_several("town_center", _now())
        if several and _select_all_usable() and not await _select_all("town_center", "h", intent):
            return None
        set_there = await _handle_right_click(
            _gather_click(target, f"New villagers to {kind} ({intent})"), intent
        )
        if set_there.success:
            return kind
    if await _send_new_villagers_far(wanted, intent):
        return wanted
    if opening and current_ledger().gather_points.kind is not None:
        await _gather_at_the_foot(intent)
    return None


async def _send_new_villagers_far(wanted: ResourceKind, intent: str) -> bool:
    """Set the gather point at the forest or mine nearest the base, which the minimap
    shows. The Town Center stays selected while the view goes there."""
    capture = _preview_capture_fn
    if wanted not in ("wood", "gold") or capture is None:
        return False
    if _selection_rejection("town_center"):
        return False  # Several are selected, or none: not to be told apart afterwards.
    frame = await capture(time.monotonic())
    places = _places_in_reach(await asyncio.to_thread(resource_places, frame, wanted))
    if not places or not await _show_on_minimap(places[0]):
        return False
    if _selection_rejection("town_center"):
        return False
    width, height = _window_size()
    camp = _resolve_target_class("lumber_camp" if wanted == "wood" else "mining_camp")
    target = gather_target(
        _detected_entities, wanted, camp or (width / 2, height / 2), _layout()
    )
    if target is None:
        return False
    sent = await _handle_right_click(
        _gather_click(target, f"New villagers to {wanted} ({intent})"), intent
    )
    log.info("gather_point_far", kind=wanted, minimap=places[0], success=sent.success)
    if sent.success:  # Villagers will stand there: no sheep to fetch.
        current_ledger().far_sheep.note_place(place_of(frame, places[0]))
    return sent.success


async def _gather_at_the_foot(intent: str) -> None:
    """Take the gather point back from a resource that is no longer wanted: the villagers
    then stand idle at the Town Center and get their order there."""
    town_center = next(
        (e for e in snapshot_entities(_detected_entities) if e.class_name == "town_center"), None
    )
    if town_center is None or town_center.bbox is None or _selection_rejection("town_center"):
        return
    sent = await _handle_right_click(_foot_click(town_center.bbox), intent)
    log.info("gather_point_at_home", success=sent.success)


def _foot_click(box: Box) -> dict[str, object]:
    """The right-click on the ground at the Town Center's foot, in the view of now.

    Bound to the view, not to the age of the detections: the panel read before it took
    1.6 s with the game running, and the order was refused each time.
    """
    x, y = _foot(box)
    return {"x": x, "y": y, "ground_in_view": current_ledger().camera_revision}


def _foot(box: Box) -> tuple[int, int]:
    """Bare ground beyond the lower left edge of a Town Center's box. On the edge itself
    the click could take the building, and the new villagers stayed inside."""
    left, top, right, bottom = box
    return int(left + 0.12 * (right - left)), int(bottom + 0.12 * (bottom - top))


async def _gather_soldiers(intent: str) -> tuple[int, int] | None:
    """Set one gather point for every military building, towards the enemy; where."""
    if _platform == "macos":
        return None
    ground = await _army_ground()
    if ground is None:
        beside = _free_ground(_home_anchor(), _footprint("barracks"))
        if not beside:
            return None
        ground = beside[0]
    selected = await execute_action(
        {
            "type": "press",
            "key": "space",
            "modifiers": list(SELECT_ALL_MODIFIERS),
            "rescan": True,
            "selection_only": True,
            "keeps_view": True,
            "intent": f"Select all military buildings ({intent})",
        }
    )
    ledger = current_ledger()
    if not selected.success or ledger.selected_unit in ("town_center", "villager"):
        return None
    ledger.note_input()
    await _mouse_click(*_translate(*ground), _command_button)
    return ground


async def _army_ground() -> tuple[int, int] | None:
    """Open ground on the minimap between the base and the nearest enemy, if one shows."""
    ledger, capture = current_ledger(), _preview_capture_fn
    groups = ledger.minimap.groups if ledger.minimap is not None else ()
    home = own_base(groups)
    enemies = [group for group in groups if group.is_enemy]
    if home is None or capture is None or not enemies:
        return None
    nearest = min(enemies, key=lambda group: math.dist(group.place, home.place))
    frame = await capture(time.monotonic())
    return await asyncio.to_thread(army_ground, frame, home.place, nearest.place)


_TRADE_KEYS: Mapping[tuple[bool, str], str] = MappingProxyType(
    {
        (True, "food"): "d", (True, "wood"): "s", (True, "stone"): "f",
        (False, "food"): "c", (False, "wood"): "x", (False, "stone"): "v",
    }
)
# Between two visits to the market, and after one that didn't do what was computed.
_TRADE_PAUSE_SECONDS = 20.0
_TRADE_FAILED_SECONDS = 120.0
_TRADE_OPEN_SECONDS = 2.0
# The bank shows a trade a moment after its key.
_TRADE_SETTLE_SECONDS = 0.3
# Gold that workers may bring in, or a misjudged step cost, between two looks.
_TRADE_TOLERANCE = 0.2


async def _handle_trade(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Trade once to learn the price, compute the rest, and press it in one go.

    Nothing else spends meanwhile, so the bank before and after is the trade.
    """
    ledger = current_ledger()
    selling = action_dict["selling"] is True
    kind, lots, gold = str(action_dict["resource"]), _to_int(action_dict["lots"]), _to_int(
        action_dict["gold"]
    )
    key = _TRADE_KEYS[(selling, kind)]
    ledger.defer_action(TRADE, _TRADE_FAILED_SECONDS, "until this visit worked")
    if failure := await _show_panel("market", "m", ("ctrl",), intent):
        return ActionResult(False, failure)
    if ledger.reservations():
        # Nothing went wrong with the trade: two minutes without one starved the town.
        ledger.defer_action(TRADE, _TRADE_OPEN_SECONDS, "a purchase is still open")
        return ActionResult(False, "a purchase is still open, so the bank would not tell the price")
    before = dict(ledger.resources or {})
    first = await _press_trades(key, 1, before, kind, intent)
    # How much of the resource went says little: 58 villagers bring more in meanwhile.
    if first is None or first[0] <= 0:
        return ActionResult(False, f"no price seen: one trade of {kind} moved {first}")
    paid = first[0]
    more, expected = further_trades(
        selling=selling, first=paid, lots=lots - 1, gold=max(gold - paid, 0),
        least=_to_int(action_dict["least"]),
    )
    moved: tuple[int, int] | None = (0, 0)
    if more:
        moved = await _press_trades(key, more, dict(ledger.resources or {}), kind, intent)
    actual = None if moved is None else moved[0]
    as_computed = actual is not None and abs(actual - expected) <= max(_TRADE_TOLERANCE * expected, 15)
    log.info(
        "market_trade", selling=selling, resource=kind, first=paid, more=more,
        expected=expected, actual=actual, lots_seen=None if moved is None else 1 + moved[1],
        as_computed=as_computed,
    )
    detail = f"{'sold' if selling else 'bought'} {(1 + more) * LOT} {kind}, gold {paid}+{actual}"
    if as_computed:
        ledger.defer_action(TRADE, _TRADE_PAUSE_SECONDS, "just traded")
    ledger.record_outcome(ActionOutcome(ledger.new_operation_id(), TRADE, "confirmed", detail))
    return ActionResult(True, detail)


async def _press_trades(
    key: str, times: int, before: Mapping[str, int], kind: str, intent: str
) -> tuple[int, int] | None:
    """Press a trade key, then read the bank once: the gold and the hundreds that moved,
    or None when a press or the reading failed."""
    for _ in range(times):
        pressed = await execute_action(
            {"type": "press", "key": key, "economic_input": True, "intent": f"Trade ({intent})"}
        )
        if not pressed.success:
            return None
    await _settle(_TRADE_SETTLE_SECONDS)
    after = current_ledger().resources if await _selection_refresh() else None
    if after is None or any(name not in bank for name in ("gold", kind) for bank in (before, after)):
        return None
    return (
        abs(after["gold"] - before["gold"]),
        round(abs(after[kind] - before[kind]) / LOT),
    )


async def _press_at_town_center(keys: tuple[str, ...], intent: str) -> str | None:
    """Select the Town Center and press its buttons' keys; why not, or None."""
    if failure := await _show_panel("town_center", "h", (), intent):
        return failure
    for key in keys:
        pressed = await execute_action({"type": "press", "key": key, "intent": intent})
        if not pressed.success:
            return pressed.detail
    return None


# How long a strike is left to do its work, and how long one that found nothing rests: the
# army uncovers more of the enemy's base meanwhile.
_STRIKE_PAUSE_SECONDS = 25.0
_STRIKE_RETRY_SECONDS = 12.0
# Places of the enemy looked at in one go, about a second each.
_STRIKE_VIEWS = 3
_LEAST_HOLDING_CONFIDENCE = 0.5


async def _handle_strike_holding(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Look for the building an enemy wins by in his base, and order the army at it.

    Unlike an attack-move, a right-click on a building makes soldiers break that one.
    """
    ledger, capture = current_ledger(), _preview_capture_fn
    ledger.defer_action(STRIKE, _STRIKE_RETRY_SECONDS, "just looked")
    color, building = str(action_dict.get("color")), str(action_dict.get("building"))
    if capture is None or ledger.minimap is None:
        return ActionResult(False, "no minimap to look for the building with")
    theirs = [group.point for group in ledger.minimap.groups if group.color == color]
    if ledger.holding_seen is not None:
        theirs.insert(0, ledger.holding_seen)
    spot, view = None, None
    for view in list(dict.fromkeys(theirs))[:_STRIKE_VIEWS]:
        if await _show_on_minimap(view) and (spot := _building_in_view(building)) is not None:
            break
    ordered = 0
    if spot is not None:
        ledger.holding_seen = view
        ordered = await _order_army_at(spot, capture, intent)
    log.info("holding_struck", color=color, building=building, point=spot, groups=ordered)
    if not ordered:
        ledger.holding_seen = None if spot is None else ledger.holding_seen
        return ActionResult(False, f"no {building} of {color} in view" if spot is None else "no army")
    ledger.defer_action(STRIKE, _STRIKE_PAUSE_SECONDS, "the army is at it")
    ledger.army = ArmyReading(idle=False, at=_now())
    detail = f"{ordered} selection(s) of soldiers ordered at the {building} of {color}"
    ledger.record_outcome(ActionOutcome(ledger.new_operation_id(), STRIKE, "confirmed", detail))
    return ActionResult(True, detail)


def _building_in_view(name: str) -> tuple[int, int] | None:
    """Where to click the building of this kind nearest to the middle of the view."""
    width, height = _window_size()
    scene, layout = snapshot_entities(_detected_entities), _layout()
    found = [
        (math.dist(entity.center, (width / 2, height / 2)), point.point)
        for entity in scene
        if entity.class_name == name
        and entity.confidence >= _LEAST_HOLDING_CONFIDENCE
        and (point := click_point(entity, scene, layout)) is not None
    ]
    return min(found)[1] if found else None


async def _order_army_at(spot: tuple[int, int], capture: PreviewCapture, intent: str) -> int:
    """Right-click a building for the army that was sent out, or for all soldiers when no
    group has it; how many selections went."""
    ledger = current_ledger()
    order = {"x": spot[0], "y": spot[1], "ground_in_view": ledger.camera_revision}
    sent = 0
    for group in tuple(ledger.army_groups):
        chosen = await _select_soldiers(capture, None, f"Select army group {group}", key=group)
        if chosen.failure is None and chosen.soldiers:
            sent += (await _handle_right_click(order, intent)).success
    if not sent:
        chosen = await _select_soldiers(capture, "shift", "Select all soldiers")
        if chosen.failure is None and chosen.soldiers:
            sent += (await _handle_right_click(order, intent)).success
    return sent


def _attack_target(color: EnemyColor) -> PlayerGroup | ActionResult:
    """The largest group of `color` on a fresh minimap reading, or the refusal."""
    ledger = current_ledger()
    reading = ledger.minimap
    if reading is None or _now() - reading.captured_at > _MINIMAP_MAX_AGE_SECONDS:
        return ActionResult(False, "the minimap was not read recently")
    state = ledger_policy_state(ledger)
    target = state.largest_group(color)
    if target is None or not eligible(BY_ID[attack_action(color)], state):
        return ActionResult(False, f"no army, or no {color} group on the minimap")
    return target


def _settle_attack(color: EnemyColor, target: PlayerGroup, orders: _ArmyOrders) -> ActionResult:
    """Confirm an attack that ordered soldiers, and note that no soldier is idle.

    Ordering stops once none is, so every attack waits for an army reading that
    finds some again: with no idle soldier which enemy was picked makes no
    difference (game 16 tried the next colour 32 times).
    """
    ledger = current_ledger()
    action = attack_action(color)
    if orders.selections > 0 or orders.failure is None:
        ledger.army = ArmyReading(idle=False, at=_now())
    if orders.selections == 0:
        return ActionResult(False, orders.failure or "no idle soldier to send")
    detail = (
        f"{orders.selections} selection(s) of soldiers sent to {target.color} at {target.point}"
    )
    if orders.failure is not None:
        detail = f"{detail}; then {orders.failure}"
    ledger.record_outcome(ActionOutcome(ledger.new_operation_id(), action, "confirmed", detail))
    sighting = sighting_of(color, minimap_enemies())
    target_area = target.area if sighting is None else sighting.area
    ledger.last_attack = AttackOrder(color, _now(), target_area)
    log.info("army_attack_ordered", action=action, selections=orders.selections, point=target.point)
    return ActionResult(True, detail)


async def _add_to_army_group(group: str) -> None:
    """Put the selected soldiers in one of the agent's control groups.

    Ctrl makes the group, which also clears what an earlier game or run left there; Shift
    adds to it. Neither changes the selection.
    """
    ledger = current_ledger()
    new = group not in ledger.army_groups
    kept = await execute_action(
        {
            "type": "press",
            "key": group,
            "modifiers": ["ctrl" if new else "shift"],
            "own_group": True,
            "keeps_view": True,
            "intent": f"Soldiers to army group {group}",
        }
    )
    if kept.success and new:
        ledger.army_groups.append(group)
    log.info("army_group", group=group, new=new, success=kept.success)


async def _order_idle_army(point: tuple[int, int], capture: PreviewCapture) -> _ArmyOrders:
    """Order idle soldiers to `point` a selection at a time, until none is idle."""
    for selections in range(_ARMY_SELECTION_LIMIT):
        # After one selection was sent, usually nobody is left: one look tells.
        looks = _GRID_LOOKS if selections == 0 else 1
        selection = await _select_idle_soldiers(capture, looks)
        if selection.failure is not None:
            return _ArmyOrders(selections, selection.failure)
        if not selection.soldiers:
            return _ArmyOrders(selections)
        await _add_to_army_group(ARMY_GROUPS[selections])
        if failure := await _attack_move(point, capture):
            return _ArmyOrders(selections, failure)
    return _ArmyOrders(_ARMY_SELECTION_LIMIT)


async def _select_idle_soldiers(
    capture: PreviewCapture, looks: int = _GRID_LOOKS
) -> _IdleSelection:
    """Select up to 60 idle soldiers."""
    return await _select_soldiers(capture, "ctrl", "Select idle soldiers", looks)


async def _select_soldiers(
    capture: PreviewCapture,
    modifier: str | None,
    intent: str,
    looks: int = _GRID_LOOKS,
    *,
    key: str = _IDLE_ARMY_KEY,
) -> _IdleSelection:
    """Select soldiers by hotkey: the command grid shows Patrol when any are."""
    current_ledger().note_selection_input()
    selected = await execute_action(
        {
            "type": "press",
            "key": key,
            "modifiers": [modifier] if modifier else [],
            "intent": intent,
        }
    )
    if not selected.success:
        return _IdleSelection(soldiers=False, failure=selected.detail)
    return _IdleSelection(soldiers=await _grid_shows("patrol", capture, looks))


async def _attack_move(point: tuple[int, int], capture: PreviewCapture) -> str | None:
    """Order the selected soldiers to attack-move to a minimap point; why not, or None."""
    armed = await execute_action(
        {"type": "press", "key": _ATTACK_MOVE_KEY, "intent": "Wait for an attack-move target"}
    )
    if not armed.success:
        return armed.detail
    if not await _grid_shows("cancel", capture):
        return "attack-move did not wait for a target"
    await _click_frame_point(point)
    log.info("attack_move_click", x=point[0], y=point[1])
    if await _grid_shows("stop", capture):
        return None
    # Soldiers who already stand at the place have nothing to stop. While the game still
    # waits for a target it shows no Patrol button either.
    if await _grid_shows("patrol", capture, 1):
        return None
    await _cancel_attack_move(capture)
    return "no Stop button after the minimap click"


async def _grid_shows(
    icon: CommandIcon, capture: PreviewCapture, looks: int = _GRID_LOOKS
) -> bool:
    """Whether the command grid comes to show `icon` within a few looks."""
    for _ in range(looks):
        after = time.monotonic() + _GRID_SETTLE_SECONDS
        if shows(await _capture_part(capture, after, icon_box(icon, *_window_size())), icon):
            return True
    return False


async def _cancel_attack_move(capture: PreviewCapture) -> None:
    """Click the cancel X if attack-move still waits for a target. Never Escape."""
    frame = await capture(time.monotonic())
    height, width = cast("tuple[int, int]", frame.shape[:2])
    point = icon_point("cancel", width, height)
    if point is None or not shows(frame, "cancel"):
        return
    await _click_frame_point(point)
    log.info("attack_move_cancelled")


async def _click_frame_point(point: tuple[int, int]) -> None:
    """Left-click a frame point that moves no camera, such as the minimap or a button."""
    current_ledger().note_input()
    await _mouse_click(*_translate(*point), "left")


# Dispatch table: action type -> handler
_ACTION_HANDLERS: dict[
    str,
    Callable[[dict[str, object], str], Awaitable[ActionResult]],
] = {
    "click": _handle_click,
    "right_click": _handle_right_click,
    "press": _handle_press,
    "build": _handle_build,
    "research": _handle_research,
    "queue_villager": _handle_queue_villager,
    "train_unit": _handle_train_unit,
    "assign_idle": _handle_assign_idle,
    "build_farms": _handle_build_farms,
    "reassign": _handle_reassign,
    "attack_army": _handle_attack_army,
    "defend_base": _handle_defend_base,
    "read_unique_unit": _handle_read_unique_unit,
    "read_army": _handle_read_army,
    "all_back_to_work": _handle_all_back_to_work,
    "herd_sheep": _handle_herd_sheep,
    "fetch_sheep": _handle_fetch_sheep,
    "check_building": _handle_check_building,
    "rebuild_army": _handle_rebuild_army,
    "strike_holding": _handle_strike_holding,
    "set_gather_points": _handle_set_gather_points,
    "send_crowd": _handle_send_crowd,
    "fill_farms": _handle_fill_farms,
    "build_walls": _handle_build_walls,
    "trade_at_market": _handle_trade,
    "drag": _handle_drag,
    "scroll": _handle_scroll,
    "detect": _handle_detect,
    "wait": _handle_wait,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


# The opening's blind inputs (opening_burst.py). The same refusals as any action, but no
# pause and no cursor move after each: at the start of a match keys go out in a row.


async def opening_press(
    key: str, modifiers: Sequence[str] = (), *, intent: str, **notes: object
) -> bool:
    """One key press of the opening; False when it was not sent."""
    _refresh_input_geometry()
    if _withheld_input():
        return False
    action = {"key": key, "modifiers": list(modifiers), **notes}
    return (await _handle_press(action, intent)).success


async def opening_scroll(clicks: int, intent: str) -> bool:
    """Zoom with the wheel, the cursor at the middle of the game."""
    _refresh_input_geometry()
    if _withheld_input():
        return False
    return (await _handle_scroll({"clicks": clicks}, intent)).success


def opening_cursor_home() -> None:
    """Put the cursor at the middle of the game: left at an edge it scrolls the view."""
    rect = _refresh_input_geometry()
    if rect and not current_ledger().player_plays:
        width, height = _size_of(rect)
        pyautogui.moveTo(*_translate(width // 2, height // 2))


async def opening_click(
    point: tuple[int, int], intent: str, *, order: bool = False, shift: bool = False
) -> bool:
    """Select what is at `point`, or with `order` send the selection there; `shift` adds
    to the selection, or queues the order behind the one under way.

    Selecting spends nothing and moves no camera, so the resources just read still hold.
    """
    _refresh_input_geometry()
    if _withheld_input() or not _layout().on_map(point):
        return False
    x, y = _translate(*point)
    if order:
        current_ledger().note_input()
    else:
        current_ledger().note_menu_key()
    button = _command_button if order else "left"
    if shift:
        with _shift_held():
            await _mouse_click(x, y, button)
    else:
        await _mouse_click(x, y, button)
    log.info("opening_click", x=point[0], y=point[1], order=order, shift=shift, intent=intent)
    return True


async def opening_place_house(intent: str) -> ActionResult:
    """Put a house where the preview is green, the build menu being open. The ground in
    view is as it was looked at: only the camera can change that, and it has not moved."""
    _refresh_input_geometry()
    if withheld := _withheld_input():
        return withheld
    return await _handle_click(
        {
            "type": "click",
            "auto_placement": True,
            "building_key": BY_ID["build_house"].key,
            "ground_in_view": current_ledger().camera_revision,
        },
        intent,
    )


def opening_villager_orders(count: int) -> int:
    """Note `count` villagers against the resources just read, before their keys."""
    return len(_note_training_orders("villager", count))


def opening_builder(group: str) -> None:
    """Keep the control group just written as a builder who is busy with a house."""
    current_ledger().builders[group] = _now() + _construction_seconds(_HOUSE_CLASS)


def opening_gather_points(kind: ResourceKind) -> None:
    """The Town Center's gather point was just set on `kind`: don't set it again at once."""
    ledger = current_ledger()
    ledger.gather_points = GatherPoints(kind, kind, _now(), 0, 0)
    ledger.defer_action(GATHER_POINTS, _OPENING_GATHER_RETRY_SECONDS, "just set")


async def execute_action(action: dict[str, object] | Action) -> ActionResult:
    """Execute a single action from LLM output."""
    # Normalize to dict — isinstance(BaseModel) narrows the type for pyright,
    # which `hasattr` does not.
    if isinstance(action, BaseModel):
        # pyright 1.1.409 fails to narrow `dict[str, object] | Action` to the
        # BaseModel branch here when Action is an Annotated discriminated union.
        action_dict = cast(
            "dict[str, object]",
            action.model_dump(),  # pyright: ignore[reportAttributeAccessIssue]
        )
    else:
        validated = validate_action(action)
        if not validated:
            log.warning("invalid_action", action=action)
            return ActionResult(False, "invalid action format")
        action_dict = cast("dict[str, object]", validated.model_dump())
        for note in ("opens_menu", "keeps_view", "own_group"):  # The executor's own, not in the model.
            if action.get(note) is True:
                action_dict[note] = True
        if isinstance(action.get("builder"), str):  # Who holds the building; the executor's too.
            action_dict["builder"] = action["builder"]

    action_type_raw = action_dict.get("type", "")
    intent_raw = action_dict.get("intent", "")
    action_type = action_type_raw if isinstance(action_type_raw, str) else ""
    intent = intent_raw if isinstance(intent_raw, str) else ""

    handler = _ACTION_HANDLERS.get(action_type)
    if not handler:
        log.warning("unknown_action", action_type=action_type, action=action_dict)
        return ActionResult(False, f"unknown action type '{action_type}'")

    try:
        # Refresh window offset, input scale and platform before each action
        rect = _refresh_input_geometry()
        if withheld := _withheld_input():
            return withheld

        result = await handler(action_dict, intent)

        # Move cursor to window center to prevent AoE2 edge-scrolling.
        # Leaving the cursor near screen edges causes camera drift during delays.
        if rect and not current_ledger().player_plays:
            width, height = _size_of(rect)
            pyautogui.moveTo(*_translate(width // 2, height // 2))

        # Small delay between actions for stability
        await _settle(config.action_delay)
        return result

    except KeyError as e:
        log.error("missing_action_param", action=action_dict, missing=str(e))
        return ActionResult(False, f"missing parameter: {e}")
    except Exception as e:
        log.error("action_failed", action=action_dict, error=str(e))
        return ActionResult(False, f"execution error: {e}")


def as_dict(action: dict[str, object] | Action) -> dict[str, object]:
    """Plain-dict view of an action for inspection (models are dumped)."""
    if isinstance(action, BaseModel):
        return cast("dict[str, object]", action.model_dump())
    return action


def _moves_camera(action_dict: dict[str, object]) -> bool:
    return action_dict.get("type") == "press" and (
        bool(action_dict.get("rescan")) or str(action_dict.get("key", "")).lower() in CAMERA_KEYS
    )


def _uses_raw_coords_only(action_dict: dict[str, object]) -> bool:
    """A click resolved purely from literal x/y — the form camera moves break."""
    return (
        action_dict.get("type") in ("click", "right_click")
        and action_dict.get("x") is not None
        and not action_dict.get("target_id")
        and not action_dict.get("target_class")
        and not action_dict.get("auto_placement")
    )


async def execute_actions(actions: Sequence[dict[str, object] | Action]) -> list[ActionResult]:
    """Execute a list of actions sequentially.

    A raw-coordinate click after a camera-moving press in the same batch is
    refused instead of executed: its x/y were computed from the pre-move frame
    and land on arbitrary terrain (run 8, F-33 — villagers walked to nothing).
    The failure detail teaches the LLM to name targets instead.

    On macOS the game is never pulled back to the front here: switching away is how
    a person stops the agent, so the batch is refused instead.
    """
    if current_ledger().player_plays:  # Nor is the game pulled to the front.
        log.info("input_withheld", reason="player_plays", actions=len(actions))
        return [ActionResult(False, PLAYER_PLAYS)]
    if game_platform() == "macos":
        if not game_in_front():
            log.warning("input_withheld", reason="game_not_in_front", actions=len(actions))
            return [ActionResult(False, GAME_NOT_IN_FRONT)]
    elif not current_ledger().may_take_front() and not game_in_front():
        log.info("input_withheld", reason="player_elsewhere", actions=len(actions))
        return [ActionResult(False, GAME_NOT_IN_FRONT)]
    elif not ensure_game_focused():
        log.warning("could_not_focus_before_actions")
        await asyncio.sleep(0.5)
        ensure_game_focused()

    results: list[ActionResult] = []
    camera_moved = False
    for action in actions:
        preview = as_dict(action)
        if camera_moved and _uses_raw_coords_only(preview):
            log.warning("stale_coords_rejected", intent=preview.get("intent", ""))
            results.append(ActionResult(False, STALE_COORDS_DETAIL))
            continue
        result = await execute_action(action)
        results.append(result)
        if not result.success:
            break
        camera_moved = camera_moved or _moves_camera(preview)
    return results
