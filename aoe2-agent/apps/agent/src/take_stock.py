"""Look at the game afresh after the player played it himself: the view, then the buildings.

The game's "go to building" keys select a building only if one stands, and the panel
names it. That finds what the player built wherever it is, without searching the map.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from .executor import GATE_BUILDING_CLASSES, current_ledger, record_confirmed_buildings
from .models import validate_actions
from .policy.catalog import AGE_ORDER, BUILDINGS, SPECS, age_reached
from .turn_phases import INITIAL_ZOOM_CLICKS

if TYPE_CHECKING:
    from .loops.context import LoopContext

log = structlog.stdlib.get_logger()

# Building -> its "go to" key, all with ctrl. The catalog has those the agent works at.
GOTO_KEYS: dict[str, str] = {
    building: spec.goto_key
    for spec in SPECS
    if spec.goto_modifiers == ("ctrl",) and len(spec.requires) == 1
    for building in spec.requires
} | {"market": "m", "monastery": "y"}


async def _act(ctx: LoopContext, *actions: dict[str, object]) -> bool:
    async with ctx.input_lock:
        results = await ctx.actuator.execute(validate_actions(list(actions)))
    return bool(results) and all(result.success for result in results)


async def reset_view(ctx: LoopContext) -> bool:
    """The Town Center selected and in the middle, at the zoom every game starts with.

    Selecting it also drops a building the player still had on the cursor.
    """
    await _act(
        ctx,
        {"type": "press", "key": "h", "intent": "Back to the Town Center"},
        {"type": "press", "key": "backspace", "modifiers": ["ctrl"], "intent": "Reset the zoom"},
        {"type": "scroll", "clicks": INITIAL_ZOOM_CLICKS, "intent": "Zoom as at the start"},
        {"type": "press", "key": "h", "rescan": True, "selection_only": True,
         "intent": "Select the Town Center"},
    )
    return current_ledger().selected_unit == "town_center"


async def find_buildings(ctx: LoopContext) -> list[str]:
    """Note the buildings that stand and were not known. Leaves the Town Center selected."""
    ledger = current_ledger()
    state = ctx.memory.game_state
    age = state.current_age if state.age_known else AGE_ORDER[-1]  # Unread, all may stand.
    can_stand = {
        spec.subject for spec in BUILDINGS.values() if age_reached(age, spec.age)
    } & GATE_BUILDING_CLASSES
    found = []
    for building, key in GOTO_KEYS.items():
        if building not in can_stand or building in ledger.buildings_confirmed:
            continue
        looked = await _act(
            ctx,
            {"type": "press", "key": key, "modifiers": ["ctrl"], "rescan": True,
             "selection_only": True, "intent": f"See whether a {building} stands"},
        )
        if looked and ledger.selected_unit == building:
            found.append(building)
    if found:
        record_confirmed_buildings(found)
    await _act(ctx, {"type": "press", "key": "h", "rescan": True, "intent": "Back to the base"})
    log.info("buildings_found", found=found, known=sorted(ledger.buildings_confirmed))
    return found


__all__ = ["GOTO_KEYS", "find_buildings", "reset_view"]
