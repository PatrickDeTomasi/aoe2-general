"""A detector pass of 0.84 s, as on the player's PC: what was refused or decided for its
sake on 22 December, and shouldn't be."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.loops import source as source_module
from gameplay_agent.loops.snapshot import FramePipe, Perception, SpatialRefresh
from gameplay_agent.loops.source import GameSource, frame_refresh
from gameplay_agent.players import PlayerGroup
from gameplay_agent.policy.reading import army_reading_due
from gameplay_agent.policy.request import state_for_frame
from gameplay_agent.policy.state import PolicyState

from tests.test_control import ctx  # noqa: F401  # The same loop context.
from tests.test_executor import _run, clock, fake_pyautogui  # noqa: F401


def _refreshed(monkeypatch, seconds_after):
    """Whether a view captured so long after it was asked for is accepted."""
    now = 500.0
    monkeypatch.setattr(source_module, "time", SimpleNamespace(monotonic=lambda: now))
    frames = FramePipe()

    async def run():
        waiting = asyncio.create_task(frame_refresh(frames)())
        while (request := frames.pending_spatial_refresh()) is None:
            await asyncio.sleep(0)
        frames.complete_spatial_refresh(request, SpatialRefresh(now + seconds_after, 0, True))
        return await waiting

    return asyncio.run(run())


def test_a_view_from_the_same_tick_of_the_clock_is_new(monkeypatch):
    """Windows' clock stands still for 15.6 ms: equal times are no old capture."""
    assert _refreshed(monkeypatch, 0.0)
    assert not _refreshed(monkeypatch, -0.016)


def test_a_capture_counts_as_before_an_input_sent_while_it_was_taken(monkeypatch):
    ledger = ex.ActionLedger()
    source = GameSource(ledger=ledger)

    def capture(**_kwargs):
        ledger.note_economic_input()
        return SimpleNamespace(captured_at=time.monotonic())

    monkeypatch.setattr(source_module, "capture_native", capture)
    taken = asyncio.run(source.capture_stream())
    assert taken.input_revision == 0 and taken.economic_revision == 0


def test_the_view_is_captured_after_the_pass_it_waits_for(monkeypatch):
    source = GameSource(ledger=ex.ActionLedger())
    order = []

    class Taken(Exception):
        pass

    async def capture(**_kwargs):
        order.append("captured")
        raise Taken

    monkeypatch.setattr(source, "capture_stream", capture)

    async def run():
        await source._inference_lock.acquire()
        asking = asyncio.create_task(source.capture_spatial(source_module.TickTimings()))
        await asyncio.sleep(0.02)
        order.append("pass done")
        source._inference_lock.release()
        with pytest.raises(Taken):
            await asking

    asyncio.run(run())
    assert order == ["pass done", "captured"]


def test_the_age_limits_allow_for_a_slow_detector():
    ledger = ex.ActionLedger()
    moving, still = ledger.spatial_age_limits()
    ledger.note_detector_time(0.4)
    assert ledger.spatial_age_limits() == (moving, still)
    ledger.detector_seconds = 0.84
    assert ledger.spatial_age_limits() == pytest.approx((moving + 0.34, still + 0.34))
    ledger.detector_seconds = 9.0  # Units walk on, however slow the detector.
    assert ledger.spatial_age_limits() == pytest.approx((moving + 0.6, still + 0.6))


def test_a_decision_sees_what_the_last_action_changed(ctx):  # noqa: F811
    ex.observe_hud(20, 30, {"food": 300, "wood": 200, "gold": 0, "stone": 0}, villagers=20)
    before = replace(ex.ledger_policy_state(), idle_streak=3, captured_at=time.monotonic())
    frame = Perception(world=before)
    ctx.ledger.defer_action("build_house", 5.0, "failed")
    ex.observe_hud(20, 30, {"food": 10, "wood": 200, "gold": 0, "stone": 0}, villagers=20)
    state = state_for_frame(ctx, frame)
    assert "build_house" in state.suppressed_actions
    assert state.food == 10
    assert (state.idle_streak, state.captured_at) == (3, before.captured_at)


@pytest.mark.parametrize(
    ("villagers", "bought", "due"), [(29, {}, False), (29, {"archer": 1}, True), (25, {}, True)]
)
def test_the_scout_alone_is_no_army_to_look_for(villagers, bought, due):
    state = PolicyState(
        population=30, population_cap=40, villagers=villagers, units_bought=bought,
        minimap_groups=(
            PlayerGroup("blue", (0, 0), 900, (0.2, 0.2)), PlayerGroup("red", (0, 0), 48, (0.6, 0.2))
        ),
        enemy_peaks={"red": 48},
    )
    assert army_reading_due(state) is due


# -- Did the villager go to work? ------------------------------------------------


def _ordered(monkeypatch, *, job_before, job_after, **before):
    """Send an idle villager to a tree; the panel then names `job_after`."""
    tree = {
        "id": "oak", "class": "tree", "center": (1500, 800),
        "bbox": (1480, 780, 1520, 820), "confidence": 0.9,
    }
    hud = {"idle_present": True, "idle_count": 2, "villagers": 20, **before}
    ex.observe_hud(20, 30, {"food": 200, "wood": 200}, **hud)
    ex.set_detected_entities([tree])
    ledger = ex.current_ledger()

    async def look():
        ledger.selected_unit, ledger.selected_at_revision = "villager", ledger.input_revision
        ledger.selected_job = job_after if ledger.pending_assignment else job_before
        ex.set_detected_entities([{**tree, "camera_revision": ledger.camera_revision}])
        return True

    ex.set_rescan_fn(look)
    ex.set_selection_refresh_fn(look)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    assert _run(ex.execute_action({"type": "assign_idle", "resource": "wood"})).success
    return ledger


def test_the_new_job_in_the_panel_confirms_at_once(fake_pyautogui, monkeypatch):  # noqa: F811
    ledger = _ordered(monkeypatch, job_before=None, job_after="wood")
    assert ledger.pending_assignment is None
    assert ledger.outcomes[-1].status == "confirmed"


def test_a_job_it_already_had_proves_nothing(fake_pyautogui, monkeypatch):  # noqa: F811
    assert _ordered(monkeypatch, job_before="wood", job_after="wood").pending_assignment


def test_one_born_meanwhile_does_not_hide_the_one_that_left(
    fake_pyautogui, monkeypatch  # noqa: F811
):
    ledger = _ordered(
        monkeypatch, job_before="wood", job_after="wood", worker_counts={"wood": 4}
    )
    ex.observe_hud(
        21, 30, {"food": 200, "wood": 200}, idle_present=True, idle_count=2, villagers=21,
        worker_counts={"wood": 5},
    )
    assert ledger.outcomes[-1].status == "confirmed"


def test_the_idle_count_speaks_when_the_worker_count_is_unreadable(
    fake_pyautogui, monkeypatch, clock  # noqa: F811
):
    ledger = _ordered(monkeypatch, job_before="wood", job_after="wood")
    clock.advance(15)
    ex.observe_hud(
        20, 30, {"food": 200, "wood": 200}, idle_present=True, idle_count=1, villagers=20,
        worker_counts={"food": 9},
    )
    assert ledger.outcomes[-1].status == "confirmed"


# -- A builder that walked out from under the click ------------------------------


def _villager(name, x):
    return {
        "id": name, "class": "villager", "center": (x, 700),
        "bbox": (x - 15, 670, x + 15, 730), "confidence": 0.9,
    }


@pytest.mark.parametrize(("others", "found"), [(1, True), (0, False)])
def test_a_missed_builder_is_replaced_by_another(
    fake_pyautogui, monkeypatch, others, found  # noqa: F811
):
    ledger = ex.current_ledger()
    villagers = [_villager("walker", 600), _villager("farmer", 1200)][: 1 + others]

    async def look():
        ledger.selected_at_revision = ledger.input_revision
        ledger.selected_unit = "villager" if "click" in fake_pyautogui.names() else None
        ex.set_detected_entities(
            [{**v, "camera_revision": ledger.camera_revision} for v in villagers]
        )
        return True

    ex.set_rescan_fn(look)
    ex.set_selection_refresh_fn(look)
    failure = _run(ex._select_another_villager("walker", "Build house"))
    assert (failure is None) is found
    clicked = [args[0] for name, args, _ in fake_pyautogui.calls if name == "click"]
    assert clicked == ([1200] if found else [])
