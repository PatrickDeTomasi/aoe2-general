"""The first seconds of a match: turn on what the agent reads, and learn who plays.

Each thing is looked at before its key is pressed, since the keys are switches: Alt+S
with the scores already showing would hide them. A step that fails is logged and the
game goes on without it.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
import structlog

from . import game_clock, roster, scoreboard
from .game_files import player_name, same_name
from .game_screen import hud_brightness, popup_open
from .hud_scale import scale_for
from .policy.civilization import CIVILIZATION_NAMES

if TYPE_CHECKING:
    from numpy.typing import NDArray

log = structlog.stdlib.get_logger()

Press = Callable[[str, tuple[str, ...], str], Awaitable[object]]
Look = Callable[[], Awaitable["NDArray[np.uint8]"]]
# How long a menu may stay open at the start before the agent gives up.
_MENU_WAIT_SECONDS = 60.0
# The owner's line in the selection panel at 1920x1080: "Player (Bulgarians)".
# Left and right from the left edge, top and bottom from the bottom edge.
_OWNER = (480, 175, 872, 140)
_OWNER_TEXT = re.compile(r"(.+?)\s*\(\s*([A-Za-z]+)\s*\)")


@dataclass(slots=True)
class MatchSetup:
    clock: bool = False
    scores: bool = False
    civilization: str | None = None
    problems: list[str] = field(default_factory=list)


def read_owner(rgb: NDArray[np.uint8]) -> tuple[str, str] | None:
    """The selected object's owner and civilization, from the selection panel."""
    from .resource_ocr import read_text_lines

    height, width = rgb.shape[:2]
    scale = scale_for(width, height)
    left, top, right, bottom = (round(v * scale) for v in _OWNER)
    area = np.ascontiguousarray(rgb[height - top : height - bottom, left:right])
    if area.size == 0:
        return None
    enlarge = max(2.0 / scale, 1.0)
    area = cv2.resize(area, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
    area = cv2.copyMakeBorder(area, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(40, 25, 15))
    text = " ".join(p.text for p in sorted(read_text_lines(area), key=lambda p: p.box.x0))
    if (found := _OWNER_TEXT.search(text)) is None:
        return None
    civilization = next((c for c in sorted(CIVILIZATION_NAMES) if same_name(found[2], c)), None)
    return None if civilization is None else (found[1], civilization)


async def _switched_on(
    see: Callable[[NDArray[np.uint8]], object], frame: NDArray[np.uint8], look: Look, press: Press,
    key: str, modifiers: tuple[str, ...], what: str,
) -> object:
    """What `see` finds, pressing the switch if it finds nothing, and back if that didn't help."""
    if seen := await asyncio.to_thread(see, frame):
        return seen
    await press(key, modifiers, f"Show {what}")
    if seen := await asyncio.to_thread(see, await look()):
        return seen
    await press(key, modifiers, f"Put {what} back as it was")
    return None


async def _learn_players(
    frame: NDArray[np.uint8], look: Look, press: Press, own_name: str | None, setup: MatchSetup
) -> None:
    players = await _switched_on(scoreboard.read, frame, look, press, "s", ("alt",), "the scores")
    if not players:
        setup.problems.append("no scores on screen: everyone but blue is treated as an enemy")
        return
    setup.scores = True
    who = roster.assign(players, own_name)  # pyright: ignore[reportArgumentType]
    own = who.own
    if own is None or own.color == roster.OWN:
        roster.set_current(who)
    else:
        # The agent knows its own units by blue. Friend-or-foe colours make them blue.
        await press("g", ("alt",), "Show friend or foe colours")
        roster.set_current(roster.Roster(who.players, friend_or_foe=True))
        setup.problems.append(
            f"playing {own.color}: friend-or-foe colours turned on, so enemies can't be told "
            "apart. Pick blue in the lobby"
        )
    if own is None:
        setup.problems.append("own name not found in the scores: set AOE2_PLAYER_NAME")


async def wait_for_play(look: Look, seconds: float = _MENU_WAIT_SECONDS) -> bool:
    """Wait until no menu covers the game, where keys and clicks would land on it."""
    until = time.monotonic() + seconds
    told = False
    while popup_open(frame := await look()):
        if time.monotonic() >= until:
            return False
        if not told:
            told = True
            brightness = [round(value) for value in hud_brightness(frame)]
            log.warning("waiting_for_menu_to_close", brightness=brightness, seconds=seconds)
        await asyncio.sleep(0.5)
    return True


async def select_town_center(look: Look, press: Press) -> NDArray[np.uint8]:
    """Select the Town Center, whose panel names the player and civilization, and take
    the one picture `finish` reads. Only this holds up play."""
    await press("h", (), "Select the Town Center to read who we are")
    return await look()


# The Town Center can only have trained nobody yet. Food pays for four, but the third
# and fourth can wait until the agent has read the numbers.
_JUST_BEGUN_SECONDS = 60
_FIRST_VILLAGERS = 2


async def first_villagers(frame: NDArray[np.uint8], press: Press) -> bool:
    """Train the first villagers of a match that has just begun, the Town Center being
    selected. The first came 8 s after the agent did, 16 s of the game."""
    clock = await asyncio.to_thread(game_clock.read, frame, frame.shape[1], frame.shape[0])
    if clock is None or clock.seconds >= _JUST_BEGUN_SECONDS:
        return False
    for _ in range(_FIRST_VILLAGERS):
        await press("q", (), "Train the first villagers")
    return True


async def finish(frame: NDArray[np.uint8], look: Look, press: Press) -> MatchSetup:
    """Read the clock, the players and the civilization while the game is played, and
    switch on what is missing. `look` returns a frame drawn after the last key."""
    started = time.monotonic()
    setup = MatchSetup()

    def clock(rgb: NDArray[np.uint8]) -> object:
        found = game_clock.read(rgb, rgb.shape[1], rgb.shape[0])
        if found is not None:
            game_clock.note(found)
        return found

    own_name = player_name()

    async def learn_own() -> None:
        nonlocal own_name
        if owner := await asyncio.to_thread(read_owner, frame):
            own_name, setup.civilization = owner
        else:
            setup.problems.append("own civilization not read")

    async def learn_players() -> None:
        await _learn_players(frame, look, press, own_name, setup)

    async def show_clock() -> None:
        setup.clock = bool(await _switched_on(clock, frame, look, press, "f11", (), "the clock"))
        if not setup.clock:
            setup.problems.append("no game clock: waits are timed for normal speed, and a pause goes unseen")

    async def show_minimap() -> None:
        # It must show every unit and building; this key sets the mode outright.
        await press("n", ("alt",), "Normal minimap")

    for step in (learn_own, learn_players, show_clock, show_minimap):
        try:
            await step()
        except Exception as error:
            setup.problems.append(f"{step.__name__}: {error!r}")
    who = roster.current()
    log.info(
        "match_setup",
        seconds=round(time.monotonic() - started, 1),
        clock=setup.clock,
        scores=setup.scores,
        civilization=setup.civilization,
        players=scoreboard.describe(who) if who else [],
        friend_or_foe=who.friend_or_foe if who else False,
        problems=setup.problems,
    )
    return setup
