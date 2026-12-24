"""The game's own icons, read from where it is installed; plain symbols without them."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path

from gameplay_agent.emblems import game_folder
from PIL import Image, ImageTk

_ICONS = "widgetui/textures/ingame/icons/"
_FILES = {
    "food": _ICONS + "resource_food.png", "wood": _ICONS + "resource_wood.png",
    "gold": _ICONS + "resource_gold.png", "stone": _ICONS + "resource_stone.png",
    "idle": _ICONS + "idle-villager_normal.png",
    "people": "resources/_common/wpfg/resources/Icons/population.png",
}
_SYMBOLS = {
    "food": "\U0001F356", "wood": "\U0001FAB5", "gold": "\U0001FA99", "stone": "\U0001FAA8",
    "people": "\U0001F465", "idle": "\U0001F4A4", "age": "\U0001F3F0", "time": "\u231B",
}


class Pictures:
    def __init__(self, root: tk.Misc) -> None:
        self._root, self._made = root, {}
        self._game = game_folder()

    def _path(self, name: str) -> Path | None:
        if self._game is None:
            return None
        if name.startswith("civ:"):
            civ = name[4:].lower()
            return self._game / "widgetui/textures/menu/civs" / f"{'indians' if civ == 'hindustanis' else civ}.png"
        return self._game / _FILES[name] if name in _FILES else None

    def _get(self, name: str, size: int) -> ImageTk.PhotoImage | None:
        key = (name, size)
        if key not in self._made:
            made = None
            try:
                if (path := self._path(name)) is not None:
                    image = Image.open(path).convert("RGBA")
                    image = image.crop(image.getchannel("A").getbbox())
                    image.thumbnail((size, size), Image.Resampling.LANCZOS)
                    made = ImageTk.PhotoImage(image, master=self._root)
            except (OSError, ValueError, TypeError):
                made = None  # A symbol does as well.
            self._made[key] = made
        return self._made[key]

    def put(self, label: tk.Label, name: str, size: int) -> None:
        picture = self._get(name, size) if name else None
        if picture is not None:
            label.configure(image=picture, text="")
        else:
            label.configure(image="", text=_SYMBOLS.get(name, ""))
