"""Read the game's own settings, hotkeys and mods from this PC. Nothing is written.

The game keeps its options in two places: the player's profile folder
(`AdditionalOptions.aop`, raw deflate over "Name:value" text) and the registry, which
alone holds the display options. Where both have a name, the profile is the one the
game wrote last. Hotkeys are raw deflate over 12-byte records: key, text ID, modifiers.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

GAMES = Path.home() / "Games" / "Age of Empires 2 DE"
_REGISTRY = r"Software\Microsoft\Microsoft Games\Age of Empires II DE"
_OPTION = re.compile(rb"([ -~]+?):(-?\d+)\0")
_GROUP = re.compile(rb"GroupHeaderGuard(.*?)HandlerBaseGroupEnd", re.DOTALL)
_RECORD = struct.Struct("<IIBBBB")
_KEY_NAMES = {
    0x08: "backspace", 0x20: "space", 0xBC: ",", 0xBE: ".", 0x1B: "escape", 0x2E: "delete",
    **{0x70 + n: f"f{n + 1}" for n in range(12)},
    **{code: chr(code).lower() for code in (*range(0x30, 0x3A), *range(0x41, 0x5B))},
}


@dataclass(frozen=True, slots=True)
class Hotkey:
    text_id: int  # Names the command in the game's text files, whatever the language.
    key: str
    modifiers: frozenset[str]


def inflate(path: Path) -> bytes:
    return zlib.decompress(path.read_bytes(), -zlib.MAX_WBITS)


def profile_folder(games: Path = GAMES) -> Path | None:
    """The profile of the player who used the game last; "0" is the game's default."""
    found = [
        path for path in games.glob("*/profile")
        if path.parent.name.isdigit() and path.parent.name != "0"
        and (path / "AdditionalOptions.aop").exists()
    ]
    return max(
        found, key=lambda path: (path / "AdditionalOptions.aop").stat().st_mtime, default=None
    )


def parse_options(data: bytes) -> dict[str, int]:
    return {name.decode(): int(value) for name, value in _OPTION.findall(data)}


def _registry_options() -> dict[str, int]:
    if sys.platform != "win32":
        return {}
    import winreg

    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, _REGISTRY)
    except OSError:
        return {}
    with key:
        values = [winreg.EnumValue(key, n) for n in range(winreg.QueryInfoKey(key)[1])]
    return {name: value for name, value, _kind in values if isinstance(value, int)}


def read_options(profile: Path) -> dict[str, int]:
    options = parse_options(inflate(profile / "AdditionalOptions.aop"))
    return {**_registry_options(), **options}


def parse_hotkeys(data: bytes) -> list[Hotkey]:
    found = []
    for group in _GROUP.finditer(data):
        body = group[1]
        for start in range(0, len(body) - _RECORD.size + 1, _RECORD.size):
            code, text_id, ctrl, alt, shift, _ = _RECORD.unpack_from(body, start)
            if name := _KEY_NAMES.get(code):
                held = zip(("ctrl", "alt", "shift"), (ctrl, alt, shift), strict=True)
                found.append(Hotkey(text_id, name, frozenset(m for m, on in held if on)))
    return found


def read_hotkeys(profile: Path) -> list[Hotkey]:
    """The hotkeys in use: `<name>.hkp` and `<name>/Base.hkp`, named by the profile."""
    named = re.search(rb"([ -~]+)\.hkp", inflate(profile / "Player.nfp"))
    name = named[1].decode() if named else "Hotkeys"
    files = (profile / f"{name}.hkp", profile / name / "Base.hkp")
    return [hotkey for path in files for hotkey in parse_hotkeys(inflate(path))]


def enabled_mods(profile: Path) -> list[str]:
    path = profile.parent / "mods" / "mod-status.json"
    if not path.exists():
        return []
    mods = json.loads(path.read_text(encoding="utf-8")).get("Mods", [])
    return [str(mod["Title"]) for mod in mods if mod.get("Enabled")]


def player_name() -> str | None:
    """The player's name in the game: AOE2_PLAYER_NAME, else the Steam name."""
    if name := os.environ.get("AOE2_PLAYER_NAME", "").strip():
        return name
    steam = Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
    try:
        text = (steam / "Steam" / "config" / "loginusers.vdf").read_text(encoding="utf-8")
    except OSError:
        return None
    for user in re.findall(r"\{([^{}]*)\}", text):
        name = re.search(r'"PersonaName"\s+"([^"]*)"', user)
        if name and re.search(r'"MostRecent"\s+"1"', user):
            return name[1]
    return None


def same_name(read: str, known: str) -> bool:
    """Whether OCR's name is `known`: it swaps letters such as 0 and O."""
    def plain(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower().replace("0", "o"))

    a, b = plain(read), plain(known)
    return bool(a and b) and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8
