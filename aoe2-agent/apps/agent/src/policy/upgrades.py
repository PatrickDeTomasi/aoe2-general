"""When an upgrade is bought without anybody asking for it.

For two hours the agent bought first-tier upgrades only, with 13,000 food banked: the
upgrades stood last in the fallback list, behind training that never ends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .catalog import BY_ID

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .candidates import ActionCandidate
    from .state import PolicyState

# Economy upgrades in the order they pay off, each with the villagers that must gather
# (on that resource, or in all for "villagers") before it pays back its price.
_ECONOMY: tuple[tuple[str, str, int], ...] = (
    ("research_double_bit_axe", "wood", 5),
    ("research_horse_collar", "food", 5),
    ("research_bow_saw", "wood", 8),
    ("research_wheelbarrow", "villagers", 28),
    ("research_heavy_plow", "food", 10),
    ("research_gold_mining", "gold", 5),
    ("research_hand_cart", "villagers", 45),
    ("research_gold_shaft_mining", "gold", 10),
    ("research_two_man_saw", "wood", 15),
    ("research_crop_rotation", "food", 20),
)

# Upgrades that help most of an army, cheapest gain first.
_ARMY: tuple[str, ...] = (
    "research_forging",
    "research_fletching",
    "research_scale_barding_armor",
    "research_scale_mail_armor",
    "research_iron_casting",
    "research_bodkin_arrow",
    "research_chain_barding_armor",
    "research_chain_mail_armor",
    "research_bloodlines",
    "research_blast_furnace",
    "research_bracer",
    "research_plate_barding_armor",
    "research_plate_mail_armor",
    "research_husbandry",
    "research_padded_archer_armor",
    "research_leather_archer_armor",
    "research_ring_archer_armor",
    "research_conscription",
    "research_chemistry",
    "research_ballistics",
)
# Upgrades of one unit, worth their price once this many were bought.
_LINES: tuple[tuple[str, str], ...] = (
    ("research_cavalier", "knight"),
    ("research_paladin", "knight"),
    ("research_pikeman", "spearman"),
    ("research_halberdier", "spearman"),
    ("research_crossbowman", "archer"),
    ("research_arbalester", "archer"),
    ("research_elite_skirmisher", "skirmisher"),
    ("research_light_cavalry", "scout_cavalry"),
    ("research_hussar", "scout_cavalry"),
    ("research_man_at_arms", "militia"),
    ("research_long_swordsman", "militia"),
    ("research_capped_ram", "battering_ram"),
    ("research_siege_ram", "battering_ram"),
)
_UNITS_WORTH_IT = 10
_ARMY_WORTH_IT = 12
# An army upgrade must leave this many times its price: soldiers come first when poor.
_SPARE = 2
# Army upgrades in progress at once. They go before orders and training, which never end,
# so a few at a time: each takes the mouse for 1-4 s.
_ARMY_AT_ONCE = 2


def due_upgrade(
    by_id: Mapping[str, ActionCandidate], state: PolicyState
) -> ActionCandidate | None:
    """The upgrade to buy now, or None. Never while an enemy is about to win, and under
    attack only the army's."""
    if state.enemy_countdown is not None:
        return None
    if not state.under_attack:
        for action, gatherers, enough in _ECONOMY:
            if action in by_id and _gatherers(gatherers, state) >= enough:
                return by_id[action]
    running = state.research_purchases - state.research_time_elapsed
    if len(running | state.pending_research) >= _ARMY_AT_ONCE:
        return None
    wanted = list(_ARMY) if (state.military or 0) >= _ARMY_WORTH_IT else []
    wanted += [
        action for action, unit in _LINES if state.units_bought.get(unit, 0) >= _UNITS_WORTH_IT
    ]
    return next((by_id[a] for a in wanted if a in by_id and _spare(a, state)), None)


def _gatherers(kind: str, state: PolicyState) -> int:
    if kind == "villagers":
        return state.villagers or 0
    return state.villager_jobs.get(kind, 0)


def _spare(action: str, state: PolicyState) -> bool:
    price = state.civilization.cost_of(BY_ID[action])
    return all(state.uncommitted(kind) >= _SPARE * amount for kind, amount in price)


__all__ = ["due_upgrade"]
