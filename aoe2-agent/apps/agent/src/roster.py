"""Who is in the game: own colour, teammates and enemies, as the score panel lists them.

One roster per game, set by `match_setup` and refreshed by `scoreboard`. While there
is none, every colour but blue counts as an enemy, as before.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from .game_files import same_name

if TYPE_CHECKING:
    from .game_profile import PlayerColor, Relationship

OWN: Final[PlayerColor] = "blue"
# The game's "friend or foe" colours: the player blue, allies yellow, enemies red.
_FRIEND, _FOE = "yellow", "red"
_SPELLINGS = {"grey": "gray", "aqua": "cyan", "teal": "cyan", "pink": "purple"}


@dataclass(frozen=True, slots=True)
class Player:
    name: str
    color: PlayerColor
    score: int
    team_score: int
    relationship: Relationship = "enemy"
    civilization: str | None = None
    age: str | None = None


@dataclass(frozen=True, slots=True)
class Roster:
    players: tuple[Player, ...]
    # Whether the map shows friend-or-foe colours instead of each player's own.
    friend_or_foe: bool = False

    @property
    def own(self) -> Player | None:
        return next((p for p in self.players if p.relationship == "own"), None)

    def of(self, relationship: Relationship) -> tuple[Player, ...]:
        return tuple(p for p in self.players if p.relationship == relationship)

    def relationships(self) -> dict[PlayerColor, Relationship]:
        """What each colour on the map means."""
        if self.friend_or_foe:
            allies: dict[PlayerColor, Relationship] = {_FRIEND: "ally"} if self.of("ally") else {}
            return {OWN: "own", **allies, _FOE: "enemy"}
        return {p.color: p.relationship for p in self.players}


_current: Roster | None = None


def current() -> Roster | None:
    return _current


def set_current(roster: Roster | None) -> None:
    global _current
    _current = roster


def relationships() -> dict[PlayerColor, Relationship] | None:
    return None if _current is None else _current.relationships()


def is_target(color: PlayerColor) -> bool:
    """Whether `color` may be attacked: an enemy, or anyone not blue without a roster."""
    known = relationships()
    return color != OWN if known is None else known.get(color) == "enemy"


def color_called(text: str) -> PlayerColor | None:
    """The map colour of the player `text` names, by name ("attack Mamadou")."""
    if _current is None:
        return None
    words = re.findall(r"\w+", text)
    for player in _current.players:
        parts = player.name.split()
        spans = (" ".join(words[n : n + len(parts)]) for n in range(len(words)))
        if any(same_name(span, player.name) for span in spans):
            if not _current.friend_or_foe:
                return player.color
            return {"own": OWN, "ally": _FRIEND, "enemy": _FOE}[player.relationship]
    return None


def spelled(word: str) -> str:
    return _SPELLINGS.get(word, word)


def _named_allies() -> list[str]:
    return [n.strip() for n in os.environ.get("AOE2_ALLIES", "").split(",") if n.strip()]


def assign(players: tuple[Player, ...], own_name: str | None, before: Roster | None = None) -> Roster:
    """Work out who is who.

    The player is found by name, else by the colour blue. The panel prints "score/team
    score": teammates share a team score that differs from the player's own score.
    Before anyone has points that shows nothing, so AOE2_ALLIES can name teammates,
    and someone once seen as an ally stays one.
    """
    own = next((p for p in players if own_name and same_name(p.name, own_name)), None)
    own = own or next((p for p in players if p.color == OWN), None)
    allies = [*_named_allies(), *([p.name for p in before.of("ally")] if before else [])]

    def relation(player: Player) -> Relationship:
        if player is own:
            return "own"
        teamed = (
            own is not None
            and own.team_score != own.score
            and player.team_score == own.team_score
        )
        return "ally" if teamed or any(same_name(player.name, a) for a in allies) else "enemy"

    known = {p.color: p for p in before.players} if before else {}

    def kept(player: Player) -> Player:
        """With what an earlier look read, where this one could not."""
        old = known.get(player.color)
        return replace(
            player,
            relationship=relation(player),
            civilization=player.civilization or (old.civilization if old else None),
            age=player.age or (old.age if old else None),
        )

    return Roster(
        tuple(kept(p) for p in players),
        friend_or_foe=before.friend_or_foe if before else False,
    )
