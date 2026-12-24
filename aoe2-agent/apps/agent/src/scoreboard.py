"""Read the score panel above the minimap: each player's colour, name and score.

    1 Player: 5972/5972
    2 Mamadou: 4050/4050

The panel grows upward from a fixed line, one row a player. A row is printed in the
player's colour; the colours are the game's own (`widgetui/UIColors.json`).
"""

from __future__ import annotations

import re
import threading
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np
import structlog

from . import emblems, roster
from .hud_scale import scale_for
from .roster import Player

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .game_profile import PlayerColor

log = structlog.stdlib.get_logger()

# At 1920x1080: how far the panel reaches from the right edge, how far its last row
# ends above the bottom edge, and the height of a row.
_WIDTH, _BOTTOM, _ROW = 520, 184, 24
_MOST_PLAYERS = 8
_ENLARGE = 2.0
_EDGE = 20
_LINE = re.compile(r"(.*\S)\s*[:;]\s*([\d.,]+)\s*/\s*([\d.,]+)")
_TEXT_COLORS: dict[PlayerColor, tuple[int, int, int]] = {
    "blue": (110, 166, 235), "red": (255, 100, 100), "green": (0, 255, 0),
    "yellow": (255, 255, 0), "cyan": (0, 255, 225), "purple": (241, 108, 232),
    "gray": (172, 172, 172), "orange": (255, 180, 21),
}
_TOLERANCE = 40
_LOOK_SECONDS = 20.0


def _number(text: str) -> int:
    return int(re.sub(r"\D", "", text) or 0)


def _color(row: NDArray[np.uint8]) -> PlayerColor | None:
    """The player colour most of a row's text is printed in."""
    counts = {
        color: int(np.count_nonzero(
            np.all(np.abs(row.astype(np.int16) - np.array(rgb)) <= _TOLERANCE, axis=-1)
        ))
        for color, rgb in _TEXT_COLORS.items()
    }
    # The edges of any text blend through gray.
    color = max(counts, key=lambda c: counts[c] * (0.5 if c == "gray" else 1.0))
    return color if counts[color] >= row.shape[0] else None


def read(rgb: NDArray[np.uint8], rows: int = _MOST_PLAYERS) -> tuple[Player, ...]:
    """The players listed, top row first; none when the panel isn't shown."""
    from .resource_ocr import read_text_lines

    height, width = rgb.shape[:2]
    scale = scale_for(width, height)
    bottom = height - round(_BOTTOM * scale)
    top = bottom - round(_ROW * (rows + 0.5) * scale)
    area = np.ascontiguousarray(rgb[max(top, 0):bottom, max(width - round(_WIDTH * scale), 0):])
    if area.size == 0:
        return ()
    enlarge = max(_ENLARGE / scale, 1.0)
    big = cv2.resize(area, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
    # OCR finds no text that touches the picture's edge.
    big = cv2.copyMakeBorder(big, *(_EDGE,) * 4, cv2.BORDER_CONSTANT, value=(40, 25, 15))
    players = []
    for piece in sorted(read_text_lines(big), key=lambda p: p.box.y0):
        if (found := _LINE.search(piece.text)) is None:
            continue
        x0, y0, x1, y1 = (max(round((v - _EDGE) / enlarge), 0) for v in piece.box)
        if (color := _color(area[y0:y1, x0:x1])) is None:
            continue
        # The number in the coloured square is read with the name.
        name = re.sub(r"^\s*[1-8I|]\s*(?=\S{2})", "", found[1]).strip()
        middle = max(top, 0) + (y0 + y1) // 2
        civilization, age = emblems.read_row(rgb, middle, scale)
        players.append(
            Player(
                name, color, _number(found[2]), _number(found[3]),
                civilization=civilization, age=age,
            )
        )
    return tuple(players)


_lock = threading.Lock()
_looked_at = -1e9


def look(rgb: NDArray[np.uint8]) -> None:
    """Refresh the roster in the background, when the last look was a while ago."""
    global _looked_at
    if roster.current() is None:
        return  # `match_setup` hasn't found the panel.
    now = time.monotonic()
    with _lock:
        if now - _looked_at < _LOOK_SECONDS:
            return
        _looked_at = now
    threading.Thread(target=_refresh, args=(rgb,), name="scoreboard", daemon=True).start()


def _refresh(rgb: NDArray[np.uint8]) -> None:
    before = roster.current()
    if before is None:
        return
    try:
        players = read(rgb, rows=len(before.players))
    except Exception as error:
        log.warning("scoreboard_failed", error=str(error))
        return
    if len(players) < len(before.players):
        return  # Partly covered or misread: keep what is known.
    known = before.own
    now = roster.assign(players, known.name if known else None, before)
    if roster.current() is before:
        roster.set_current(now)
    log.info(
        "scoreboard",
        players=describe(now),
        civilizations={p.name: p.civilization for p in now.players},
        ages={p.name: p.age for p in now.players},
    )


def describe(who: roster.Roster) -> list[str]:
    return [f"{p.relationship} {p.color} {p.name} {p.score}" for p in who.players]


def forget() -> None:
    """Start over, as for a new game."""
    global _looked_at
    _looked_at = -1e9
    roster.set_current(None)
