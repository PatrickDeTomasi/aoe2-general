"""What the first ten minutes of a match were worth, so that two games can be compared.

`opening_milestone` says when each step of the opening was reached, in real seconds since
the match appeared on screen and in game time. `opening_summary`, at 5:00 and 10:00 game
time, says how long the Town Center and the villagers stood idle and how many inputs the
agent sent a minute. Only a match that was joined at its start is measured.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from . import game_clock

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .executor import ActionLedger

log = structlog.stdlib.get_logger()

SUMMARY_AT = (300, 600)  # Game seconds.
_POPULATION_MARKS = (10, 15, 20)
# A villager's time in the Town Center, and what else is researched there, in game seconds.
_VILLAGER_SECONDS = 25
_TOWN_CENTER_RESEARCH: Mapping[str, int] = {
    "loom": 25, "feudal_age": 130, "castle_age": 160, "wheelbarrow": 75, "town_watch": 25,
}
# Two readings further apart than this, in real seconds, are a pause or the player's turn.
_GAP_SECONDS = 5.0
_BUILT = {"house": "first_house_placed", "lumber_camp": "lumber_camp_placed", "mill": "mill_placed"}


@dataclass(slots=True)
class OpeningMetrics:
    """Idle until `start`: nothing is measured in a match that was already running."""

    started_at: float | None = None  # Monotonic time of the start signal.
    reached: set[str] = field(default_factory=set)
    summed: set[int] = field(default_factory=set)
    first_villagers: int | None = None
    most_villagers: int = 0
    villager_idle: float = 0.0  # Game seconds, summed over the idle ones.
    inputs_at_start: int = 0
    orders_given: bool = False  # The opening has told every starting villager what to do.
    placed_at: dict[str, float] = field(default_factory=dict)  # Building class: its click.
    _observed_at: float | None = None

    def start(self, signal_at: float, villagers: int | None, inputs: int) -> None:
        self.started_at = signal_at
        self.first_villagers = villagers
        self.most_villagers = villagers or 0
        self.inputs_at_start = inputs
        self.milestone("start_signal", signal_at)

    def game_time(self, now: float) -> float:
        """By the game's clock once read; before that, by the usual speed."""
        if (read := game_clock.seconds_now()) is not None:
            return read
        speed = game_clock.speed() or game_clock.NORMAL_SPEED
        return 0.0 if self.started_at is None else (now - self.started_at) * speed

    def milestone(self, name: str, now: float | None = None) -> None:
        """Log `name` the first time it is reached."""
        if self.started_at is None or name in self.reached:
            return
        self.reached.add(name)
        now = time.monotonic() if now is None else now
        log.info(
            "opening_milestone",
            name=name,
            seconds=round(max(now - self.started_at, 0.0), 2),
            game_time=round(self.game_time(now)),
        )

    def note_placements(self, ledger: ActionLedger) -> None:
        """Keep when each building still unpaid was clicked: its milestone is timed so."""
        for placement in ledger.pending_placements:
            self.placed_at[placement.building_class] = placement.noted_at

    def observe(
        self, readings: Mapping[str, object], ledger: ActionLedger, now: float | None = None
    ) -> None:
        """One reading of the resource bar, with what the ledger knows by then."""
        if self.started_at is None or len(self.summed) == len(SUMMARY_AT):
            return
        now = time.monotonic() if now is None else now
        villagers = readings.get("villagers")
        if isinstance(villagers, int):
            if self.first_villagers is None:
                self.first_villagers = villagers
            self.most_villagers = max(self.most_villagers, villagers)
        since = None if self._observed_at is None else now - self._observed_at
        self._observed_at = now
        idle = readings.get("idle_count")
        counted = since is not None and since <= _GAP_SECONDS and isinstance(idle, int)
        if counted and readings.get("idle_present") is not False:
            self.villager_idle += idle * since * (game_clock.speed() or game_clock.NORMAL_SPEED)
        if self.orders_given and readings.get("idle_present") is False:
            self.milestone("all_starting_villagers_working", now)
        population = readings.get("population")
        if isinstance(population, str) and (used := population.partition("/")[0]).isdigit():
            for mark in _POPULATION_MARKS:
                if int(used) >= mark:
                    self.milestone(f"population_{mark}", now)
        self.note_placements(ledger)
        for building, name in _BUILT.items():
            if building in ledger.building_purchases or building in ledger.buildings_confirmed:
                # Timed by the click, once the resources have shown it was paid.
                self.milestone(name, self.placed_at.get(building, now))
        if "feudal_age" in ledger.age_up_paid:
            self.milestone("feudal_clicked", now)
        self._summarise(ledger, now)

    def _summarise(self, ledger: ActionLedger, now: float) -> None:
        elapsed = self.game_time(now)
        for mark in SUMMARY_AT:
            if elapsed < mark or mark in self.summed:
                continue
            self.summed.add(mark)
            produced = max(self.most_villagers - (self.first_villagers or self.most_villagers), 0)
            research = sum(
                _TOWN_CENTER_RESEARCH.get(name, 0) for name in ledger.research_purchases
            )
            training = any(
                order.unit == "villager"
                for order in (*ledger.pending_training, *ledger.queued_training)
            )
            busy = produced * _VILLAGER_SECONDS + research + (_VILLAGER_SECONDS / 2 if training else 0)
            minutes = max(now - (self.started_at or now), 1.0) / 60
            log.info(
                "opening_summary",
                at_mark=mark,
                game_time=round(elapsed),
                tc_idle_seconds=round(max(elapsed - busy, 0.0)),
                villager_idle_seconds=round(self.villager_idle),
                orders_per_minute=round((ledger.input_revision - self.inputs_at_start) / minutes, 1),
                villagers=self.most_villagers,
                milestones=sorted(self.reached),
            )


__all__ = ["SUMMARY_AT", "OpeningMetrics"]
