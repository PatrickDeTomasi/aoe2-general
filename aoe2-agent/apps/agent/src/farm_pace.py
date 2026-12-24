"""How fast farms can be clicked down, found out by doing it.

Nothing says how long the game needs between two placements. The first batch waits long;
each batch that was fully paid lets the next one go a step faster, and one that lost
farms goes a step back and stays there. Every batch is logged with its gap.
"""

from __future__ import annotations

from dataclasses import dataclass

# Seconds between two clicks, slowest first. Not measured yet: the games will tell.
CLICK_GAPS = (0.2, 0.12, 0.08, 0.05)
# A smaller batch says little about the pace.
_TELLING_BATCH = 3


@dataclass
class FarmPace:
    """The pace of this match's farm batches."""

    step: int = 0
    settled: bool = False
    # The last quick batch lost most of its farms, so the next one looks at each spot.
    look: bool = False

    @property
    def gap(self) -> float:
        return CLICK_GAPS[self.step]

    def note(self, clicked: int, paid: int) -> None:
        """Judge a quick batch by the farms that were paid for."""
        self.look = 2 * paid < clicked
        if clicked < _TELLING_BATCH or self.settled:
            return
        if paid < clicked:
            # At the slowest pace the ground was at fault, not the pace.
            self.settled = self.step > 0
            self.step = max(self.step - 1, 0)
        else:
            self.step = min(self.step + 1, len(CLICK_GAPS) - 1)


def farms_paid(wood_before: int | None, wood_after: int | None, price: int, clicked: int) -> int:
    """How many of the clicked farms the wood says were paid. Wood gathered in between
    hides a little, so it is rounded."""
    if wood_before is None or wood_after is None or price <= 0:
        return 0
    return min(max(round((wood_before - wood_after) / price), 0), clicked)


__all__ = ["CLICK_GAPS", "FarmPace", "farms_paid"]
