"""The order to the army to break the building an enemy wins by.

An attack goes to where most of his colour stands on the minimap, and the army fights
whatever it meets there. On 22 December it was sent so four times while red's relics
counted down, and nothing says that it ever reached the monastery that held them.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from ..game_clock import paced
from .candidates import ActionCandidate

if TYPE_CHECKING:
    from ..wonder import Countdown
    from .state import PolicyState

STRIKE = "strike_holding"
# The army is given this long, at the usual speed, to arrive and to uncover the ground.
_ON_THE_WAY_SECONDS = 60.0


def holding(countdown: Countdown) -> str:
    """The kind of building that must fall to stop this countdown."""
    return "monastery" if countdown.relics else "wonder"


def strike_due(state: PolicyState) -> ActionCandidate | None:
    """The strike, once the army was sent to the enemy who counts down and had time to
    get there."""
    countdown, sent = state.enemy_countdown, state.last_attack
    if (
        countdown is None
        or sent is None
        or sent.color != countdown.color
        or not state.military
        or STRIKE in state.suppressed_actions
        or state.captured_at - sent.at < paced(_ON_THE_WAY_SECONDS)
    ):
        return None
    return ActionCandidate(
        id=STRIKE,
        description="Break the building by which an enemy is about to win.",
        cost=MappingProxyType({}),
        actions=(
            MappingProxyType(
                {
                    "type": STRIKE, "color": countdown.color,
                    "building": holding(countdown), "intent": STRIKE,
                }
            ),
        ),
    )


__all__ = ["STRIKE", "holding", "strike_due"]
