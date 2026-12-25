"""The opening's measures, and the checks a real game is judged by."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from gameplay_agent import game_clock, live_tests
from gameplay_agent import opening_metrics as om


@pytest.fixture
def logged(monkeypatch):
    events: list[dict] = []
    monkeypatch.setattr(om, "log", SimpleNamespace(info=lambda event, **f: events.append({"event": event, **f})))
    game_clock.forget()
    return events


def _ledger(**changed):
    empty = {
        "building_purchases": {}, "buildings_confirmed": set(), "pending_placements": [],
        "age_up_paid": {}, "research_purchases": {}, "pending_training": [],
        "queued_training": [], "input_revision": 100,
    }
    return SimpleNamespace(**{**empty, **changed})


def test_each_milestone_is_logged_once_and_summaries_at_five_and_ten_minutes(logged):
    metrics = om.OpeningMetrics()
    metrics.start(1000.0, 3, 0)
    metrics.orders_given = True
    ledger = _ledger(pending_placements=[SimpleNamespace(building_class="house", noted_at=1002.0)])
    town = {"villagers": 3, "idle_present": False, "idle_count": 0, "population": "8/10"}
    metrics.observe(town, ledger, now=1003.0)
    ledger.buildings_confirmed.add("house")
    metrics.observe(dict(town, population="10/15"), ledger, now=1020.0)
    speed = game_clock.NORMAL_SPEED
    metrics.observe(dict(town, villagers=10), ledger, now=1000.0 + 301 / speed)
    metrics.observe(dict(town, villagers=10), ledger, now=1000.0 + 302 / speed)
    metrics.observe(dict(town, villagers=15), ledger, now=1000.0 + 601 / speed)
    names = [e["name"] for e in logged if e["event"] == "opening_milestone"]
    assert len(names) == len(set(names))
    assert {"start_signal", "all_starting_villagers_working", "population_10"} <= set(names)
    assert next(e for e in logged if e.get("name") == "first_house_placed")["seconds"] == 2.0
    first, second = [e for e in logged if e["event"] == "opening_summary"]
    assert (first["at_mark"], second["at_mark"]) == (300, 600)
    assert first["tc_idle_seconds"] == 301 - 7 * 25
    assert first["orders_per_minute"] > 0 and first["villager_idle_seconds"] == 0


def test_idle_villagers_are_summed_and_a_pause_is_not(logged):
    metrics = om.OpeningMetrics()
    metrics.start(0.0, 3, 0)
    town = {"idle_present": True, "idle_count": 2}
    for now in (1.0, 2.0, 100.0):
        metrics.observe(town, _ledger(), now=now)
    assert metrics.villager_idle == pytest.approx(2 * game_clock.NORMAL_SPEED)


def test_nothing_is_measured_in_a_match_already_running(logged):
    om.OpeningMetrics().observe({"population": "30/35"}, _ledger())
    assert logged == []


def _events(**extra):
    base = [
        {"event": "start_signal", "fresh": True, "witnessed": True, "at": 0.0},
        {"event": "opening_played", "at": 2.0, "villagers_queued": 4, "builders": 2,
         "house": True, "stopped": ""},
        *[{"event": "opening_milestone", "name": n, "seconds": s, "at": s} for n, s in {
            "first_key": 0.05, "villagers_queued": 0.1,
            "all_starting_villagers_working": 2.0, "first_house_placed": 1.8,
        }.items()],
        {"event": "opening_summary", "at_mark": 300, "game_time": 301, "tc_idle_seconds": 20,
         "villager_idle_seconds": 30, "orders_per_minute": 80.0, "at": 150.0},
    ]
    return base + list(extra.get("more", []))


def test_the_live_checks_judge_a_blind_opening():
    checks = {t.id: t.check for t in live_tests.TESTS if t.id.startswith("opening-")}
    events = _events(more=[{"event": "ocr_readings", "idle_count": 0, "at": 5.0 + i} for i in range(30)])
    for name in ("opening-first-key", "opening-working", "opening-house", "opening-whole",
                 "opening-queued", "opening-tc-idle"):
        assert checks[name](events)[0], name
    failed = [{"event": "act_execution_outcome", "action": "build_mill", "success": False, "at": 40.0}]
    assert checks["opening-builds"](_events(more=failed)) == (False, "1 of 1 failed: build_mill")
    assert all(check([]) is None for check in checks.values() if check is not None)
