"""What need not be selected again: the building shown last.

Selecting costs a key and a look at the panel, about half a second.
"""

from __future__ import annotations

from dataclasses import dataclass

# How long a proven selection is trusted. A building lost meanwhile leaves nothing
# selected, so its unit's key does nothing and the missing purchase ends the trust.
_TRUST_SECONDS = 30.0


@dataclass(frozen=True)
class KeptPanel:
    """A building whose panel was proven, and the input it was proven after."""

    building: str
    revision: int
    proven_at: float
    several: bool = False

    def holds(self, building: str, revision: int, now: float) -> bool:
        """Whether `building` is still selected: every other input raises the revision."""
        return (
            self.building == building
            and self.revision == revision
            and now - self.proven_at < _TRUST_SECONDS
        )


__all__ = ["KeptPanel"]
