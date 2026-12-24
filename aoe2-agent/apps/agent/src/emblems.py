"""Read the two pictures at the end of a row in the score panel: civilization and age.

They are compared with the game's own files, read from where the game is installed, so
a new civilization needs no work here. Without those files nothing is recognised.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from .policy.civilization import CIVILIZATION_NAMES

if TYPE_CHECKING:
    from numpy.typing import NDArray

_STEAM_APP = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Steam App 813780"
_USUAL = Path(r"C:\Program Files (x86)\Steam\steamapps\common\AoE2DE")
_TEXTURES = Path("widgetui") / "textures"
_FILES = {"Hindustanis": "indians"}  # Named otherwise than the civilization.

AGES = ("Dark Age", "Feudal Age", "Castle Age", "Imperial Age")
# At 1920x1080: the centres, from the right edge of the screen, and the size.
_EMBLEM, _AGE, _SIZE = 46, 23, 22
# The emblem's file is drawn whole, with its clear border, at this size. Cut to the emblem
# and squeezed into a square, narrow shields fitted too badly: Incas 0.68, Teutons 0.70.
_EMBLEM_SIZE = 24
_SLACK = 3
_ALIKE, _AHEAD = 0.75, 0.08  # how well the best must fit, and how much better than the next
_OPAQUE = 200


@functools.cache
def game_folder() -> Path | None:
    """Where the game is installed."""
    found = _USUAL
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _STEAM_APP) as key:
                found = Path(str(winreg.QueryValueEx(key, "InstallLocation")[0]))
        except OSError:
            pass
    return found if (found / _TEXTURES).is_dir() else None


def _picture(path: Path, size: int, *, whole: bool) -> NDArray[np.uint8] | None:
    """The file as RGBA, `size` pixels square: whole, or only its opaque part."""
    try:
        with Image.open(path) as file:
            image = np.asarray(file.convert("RGBA"))
    except (OSError, ValueError):
        return None
    ys, xs = np.nonzero(image[..., 3] > _OPAQUE // 2)
    if not len(ys):
        return None
    if not whole:
        image = image[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.uint8)


@functools.lru_cache(maxsize=4)
def _pictures(
    emblem_size: int, age_size: int
) -> tuple[dict[str, NDArray[np.uint8]], dict[str, NDArray[np.uint8]]]:
    """The emblems by civilization, and the age numerals by age."""
    folder = game_folder()
    if folder is None:
        return {}, {}
    textures = folder / _TEXTURES
    civs = {
        name: textures / "menu" / "civs" / f"{_FILES.get(name, name.lower())}.png"
        for name in sorted(CIVILIZATION_NAMES)
    }
    ages = {age: textures / "ingame" / "icons" / f"age-{i}.png" for i, age in enumerate(AGES, 1)}
    return tuple(  # pyright: ignore[reportReturnType]  # Two groups in, two out.
        {
            name: image
            for name, path in group.items()
            if (image := _picture(path, size, whole=whole)) is not None
        }
        for group, size, whole in ((civs, emblem_size, True), (ages, age_size, False))
    )


def _likeness(spots: NDArray[np.float32], picture: NDArray[np.uint8]) -> float:
    """The best correlation of the picture's opaque part with any of the spots."""
    opaque = picture[..., 3] > _OPAQUE
    seen = spots[:, opaque].reshape(len(spots), -1)
    wanted = picture[..., :3][opaque].reshape(-1).astype(np.float32)
    seen = seen - seen.mean(axis=1, keepdims=True)
    wanted = wanted - wanted.mean()
    size = np.sqrt((seen**2).sum(axis=1) * (wanted**2).sum())
    return float((seen @ wanted / np.maximum(size, 1e-6)).max())


def _named(
    rgb: NDArray[np.uint8], middle: int, from_right: int, size: int, slack: int,
    pictures: dict[str, NDArray[np.uint8]],
) -> str | None:
    height, width = rgb.shape[:2]
    left, top = width - from_right - size // 2, middle - size // 2
    spots = [
        rgb[y : y + size, x : x + size]
        for y in range(max(top - slack, 0), min(top + slack, height - size) + 1)
        for x in range(max(left - slack, 0), min(left + slack, width - size) + 1)
    ]
    if not spots or len(pictures) < 2:
        return None
    stack = np.stack(spots).astype(np.float32)
    ranked = sorted(((_likeness(stack, p), name) for name, p in pictures.items()), reverse=True)
    (best, name), (second, _) = ranked[:2]
    return name if best >= _ALIKE and best - second >= _AHEAD else None


def read_row(rgb: NDArray[np.uint8], middle: int, scale: float) -> tuple[str | None, str | None]:
    """Civilization and age in the score row whose middle is `middle` pixels from the top."""
    size, slack = round(_SIZE * scale), max(round(_SLACK * scale), 1)
    emblem = round(_EMBLEM_SIZE * scale)
    civs, ages = _pictures(emblem, size)
    return (
        _named(rgb, middle, round(_EMBLEM * scale), emblem, slack, civs),
        _named(rgb, middle, round(_AGE * scale), size, slack, ages),
    )


__all__ = ["AGES", "game_folder", "read_row"]
