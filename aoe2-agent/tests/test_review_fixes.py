"""Fixes from the 2026-12-22 code and gameplay review."""

from __future__ import annotations

import asyncio
import io
import json
import time
from types import SimpleNamespace

import pytest
import structlog
from gameplay_agent import capture, executor
from gameplay_agent.logging_setup import TeeRenderer
from gameplay_agent.orders import OrderInbox, submit
from gameplay_agent.policy.advice import PolicyGoal
from gameplay_agent.policy.candidates import feasible_candidates, housing_needed
from gameplay_agent.policy.fallback import select_fallback
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.providers.wire_claude_cli import _Session


def test_a_windows_grab_waits_for_the_instant_it_was_asked_for(monkeypatch) -> None:
    taken: list[float] = []

    def grab(_area: object) -> SimpleNamespace:
        taken.append(time.monotonic())
        return SimpleNamespace(size=(1, 1), bgra=bytes(4))

    grabber = capture.MssGrabber()
    monkeypatch.setattr(grabber, "_sct", lambda: SimpleNamespace(grab=grab, monitors=[{}, {}]))
    after = time.monotonic() + 0.05
    frame = grabber.grab(None, 1, after=after)
    assert taken[0] >= after
    assert frame.captured_at >= after


def test_debug_events_reach_the_file_but_not_the_console() -> None:
    file = io.StringIO()
    render = TeeRenderer(file)
    with pytest.raises(structlog.DropEvent):
        render(None, "debug", {"event": "quiet"})
    assert "loud" in render(None, "info", {"event": "loud"})
    assert [json.loads(line)["event"] for line in file.getvalue().splitlines()] == ["quiet", "loud"]


@pytest.mark.parametrize(
    ("population", "cap", "needed"),
    [(5, 10, False), (8, 10, True), (24, 30, False), (25, 30, True), (65, 75, True), (64, 75, False)],
)
def test_bigger_towns_build_houses_earlier(population: int, cap: int, needed: bool) -> None:
    assert housing_needed(PolicyState(population=population, population_cap=cap)) is needed


def _castle(**facts: object) -> PolicyState:
    base: dict[str, object] = {
        "age": "Castle Age",
        "population": 40,
        "population_cap": 75,
        "wood": 900,
        "idle_present": True,
        "buildings_seen": frozenset({"barracks", "stable"}),
        "building_counts": {"barracks": 1, "stable": 1},
        "visible_classes": frozenset({"tree"}),
    }
    return PolicyState(**{**base, **facts})  # pyright: ignore[reportArgumentType]


def _ids(state: PolicyState) -> set[str]:
    return {candidate.id for candidate in feasible_candidates(state)}


def test_another_stable_only_when_wood_piles_up_and_never_a_fourth() -> None:
    assert "build_stable" in _ids(_castle())
    assert "build_stable" not in _ids(_castle(wood=400))
    assert "build_stable" not in _ids(_castle(building_counts={"stable": 3}))


def _goal(metric: str, target: str, priority: int) -> PolicyGoal:
    return PolicyGoal(name=target, metric=metric, target=target, priority=priority, progress=0.0)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(("priority", "chosen"), [(7, "assign_wood"), (10, "build_stable")])
def test_idle_villagers_come_before_goals_but_after_orders(priority: int, chosen: str) -> None:
    state = _castle()
    goals = (_goal("building", "stable", priority),)
    assert select_fallback(tuple(feasible_candidates(state)), state, None, goals).id == chosen


def test_repeated_research_misses_wait_longer() -> None:
    token = executor.bind_ledger(executor.ActionLedger())
    try:
        assert [executor._research_retry_seconds("loom") for _ in range(6)] == [
            50, 100, 200, 400, 800, 800,
        ]
        assert [executor._research_retry_seconds("castle_age") for _ in range(3)] == [50, 100, 100]
    finally:
        executor.unbind_ledger(token)


def test_a_section_that_ends_is_taken_back_once() -> None:
    session = _Session(())
    session._changed_sections("## Orders\nattack red\n## Bank\nfood 1\n")
    ended = session._changed_sections("## Bank\nfood 2\n")
    assert "## Orders\n(no longer applies" in ended
    assert "## Orders" not in session._changed_sections("## Bank\nfood 3\n")


@pytest.mark.parametrize("worked", [True, False])
def test_an_order_counts_as_planned_only_when_planning_worked(tmp_path, worked: bool) -> None:
    async def play() -> None:
        inbox = OrderInbox(tmp_path / "orders.jsonl")
        submit("attack red", inbox.path)
        inbox.poll()
        assert inbox.due()
        task = asyncio.create_task(asyncio.sleep(0, worked))
        inbox.launched(task)
        await task
        inbox.settle(now=100.0)
        assert (inbox.planned_at == 100.0) is worked
        assert inbox.pending is not worked
        assert not inbox.due(now=101.0)
        assert inbox.due(now=106.0) is not worked

    asyncio.run(play())
