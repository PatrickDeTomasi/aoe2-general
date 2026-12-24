"""What the Castle Age wants first, before the general rules.

Those buy every economy upgrade and train soldiers last of all, unless a goal of the
strategist asks for them. In the match of 23 December the age came with thirty soldiers
standing, and the next wave ten minutes later met the same thirty without one upgrade.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .candidates import ActionCandidate
    from .state import PolicyState

_VILLAGERS = 60
_ARMY = 60
_ON_ORDER = 10
# The first wave of upgrades pays off with this many soldiers, all archers or skirmishers.
_UPGRADES_FROM = 12
_UPGRADES = (
    "research_elite_skirmisher",
    "research_bodkin_arrow",
    "research_crossbowman",
    "research_leather_archer_armor",
    "research_fletching",
    "research_padded_archer_armor",
)
# So many soldiers stand before a Town Center and the economy take the wood.
_GUARD = 20
# Below this much food everything that eats waits. From 28:00 to 42:00 there were 50 to 200,
# beside 450 wood and 350 gold nobody could spend: no market stood to trade them, and every
# order for a farm failed for want of ground (25 December).
HUNGRY = 200
# So many spearmen for each skirmisher: they stop horsemen and elephants, and cost no gold.
_SPEARMEN_SHARE = 1.0


def castle_order(
    state: PolicyState, candidates: tuple[ActionCandidate, ...]
) -> ActionCandidate | None:
    """The next thing of the Castle Age that is possible now, or None: then the general
    rules decide."""
    if state.age != "Castle Age" or state.villagers is None or state.military is None:
        return None
    by_id = {candidate.id: candidate for candidate in candidates}
    on_order = max(state.pending_population - state.pending_villagers, 0)
    guard = state.military + on_order
    steps: list[str] = []
    if state.villagers + state.pending_villagers < _VILLAGERS and state.pending_villagers < 2:
        steps.append("queue_villager")
    steps.append("build_house")
    if state.food < HUNGRY:
        steps += ["build_market", *(["build_mill"] if "mill" in state.used_up else [])]
        if 2 * state.villager_jobs.get("food", 0) < state.villagers:
            steps.append("build_farm")
    if guard >= _UPGRADES_FROM:
        steps += _UPGRADES
    soldiers = ["train_skirmisher", "train_archer"] if guard < _ARMY and on_order < _ON_ORDER else []
    bought = state.units_bought
    if soldiers and bought.get("spearman", 0) <= _SPEARMEN_SHARE * bought.get("skirmisher", 0):
        # War elephants walked through skirmishers and archers to the Town Center, and tore it
        # down at 31:00 (24 December).
        soldiers.insert(0, "train_spearman")
    if guard < _GUARD:
        steps += [*soldiers, "build_town_center"]
    else:
        steps += ["build_town_center", *soldiers]
    return next((by_id[step] for step in steps if step in by_id), None)


__all__ = ["HUNGRY", "castle_order"]
