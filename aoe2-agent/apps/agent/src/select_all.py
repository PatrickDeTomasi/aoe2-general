"""Selecting a building without moving the view.

The game's "Go to" keys centre the view on the building, which made every detection
useless: 537 of 937 passes in one game were thrown away. Its "Select all" keys, the same
letters with Ctrl and Shift, only select. That they leave the view alone is their name's
promise, not yet seen in a game, so the first presses are compared before and after.

Several buildings show no name in the panel, only pictures. What proves them is the step
before: "Go to" shows the name of one, and when "Select all" then takes the name away,
more than one is selected. That holds for a while, so later visits need one key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .camera_motion import MotionLimits, analysis_pixels, estimate_motion

if TYPE_CHECKING:
    import numpy as np

SELECT_ALL_MODIFIERS = ("ctrl", "shift")
# Presses compared before the keys are trusted. Only one with the building out of view
# counts: with it in view, a key that centres it might hardly move anything.
_PROOFS = 3
# Moved views after which "Go to" is used for the rest of the match.
_MISSES = 2
# How long a building counts as standing more than once. If all were lost meanwhile the
# key selects nothing, and the next one goes to whatever was selected.
_SEVERAL_SECONDS = 120.0


@dataclass
class SelectAll:
    """What this match showed about the "Select all" keys."""

    proofs: int = 0
    moves: int = 0
    several_at: dict[str, float] = field(default_factory=dict)
    # Kinds whose key was compared once. Two captures each time cost more than the look.
    compared: set[str] = field(default_factory=set)
    # Whether the selection made last was more than one building.
    several_now: bool = False

    @property
    def usable(self) -> bool:
        return self.moves < _MISSES

    def stands_several(self, building: str, now: float) -> bool:
        """Whether more than one of `building` was proven to stand lately."""
        return now - self.several_at.get(building, float("-inf")) < _SEVERAL_SECONDS

    @property
    def proven(self) -> bool:
        return self.proofs >= _PROOFS

    def to_compare(self, building: str) -> bool:
        return not self.proven and building not in self.compared

    def note_view(self, building: str, *, moved: bool, in_view: bool) -> None:
        if moved:
            self.moves += 1
        elif not in_view:
            self.proofs += 1
        if not moved:  # One that moved is looked at again, to tell chance from rule.
            self.compared.add(building)


def view_moved(before: np.ndarray, after: np.ndarray) -> bool:
    """Whether two frames show different places."""
    limits = MotionLimits()
    height, width = before.shape[:2]
    old, new = (analysis_pixels(frame.tobytes(), width, height, limits) for frame in (before, after))
    motion = estimate_motion(old, new, full_size=(width, height), limits=limits)
    # Ground without texture, such as the unexplored, can't tell.
    return motion.kind != "stable" and motion.reason != "insufficient_texture"


__all__ = ["SELECT_ALL_MODIFIERS", "SelectAll", "view_moved"]
