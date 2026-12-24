"""Numbers over time from a game's log, and what the log records for them."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest
from gameplay_agent import game_stats, run_info
from structlog.testing import capture_logs

if TYPE_CHECKING:
    from pathlib import Path


def _e(at: float, event: str, **fields: object) -> dict[str, Any]:
    return {"at": at, "event": event, **fields}


def test_time_the_agent_may_not_play_is_merged() -> None:
    events = [
        _e(0, "run_log_file"),
        _e(10, "player_plays"),
        _e(20, "match_stopped"),
        _e(30, "ai_plays_again"),
        _e(40, "match_resumed"),
        _e(90, "player_plays"),
        _e(100, "ocr_readings"),
    ]
    assert game_stats.held_spans(events) == [(10, 40), (90, 100)]


def test_a_pause_is_no_gap_between_actions() -> None:
    events = [_e(t, "act_execution_outcome") for t in (0, 5, 100)]
    assert game_stats.longest_gap(events, "act_execution_outcome", [(10, 90)]) == 15


def test_income_ignores_spending_misreads_and_sales() -> None:
    wood = [100, 110, 910, 120, 20, 30, 1030, 1040]
    readings = [_e(t, "ocr_readings", wood=w) for t, w in enumerate(wood)]
    assert game_stats.gathered(readings)["wood"] == 30


def test_the_game_clock_runs_between_and_after_readings() -> None:
    clock = game_stats.game_clock([
        _e(0, "game_clock", seconds=0, speed=2.0), _e(60, "game_clock", seconds=120, speed=2.0),
    ])
    assert clock(30) == pytest.approx(1)
    assert clock(90) == pytest.approx(3)
    assert clock(1000) is None
    assert game_stats.game_clock([])(5) is None


def test_checkpoints_use_the_game_clock() -> None:
    board = ["own blue Me 500", "enemy red Him 700", "enemy green Her 400", "ally yellow Bro 900"]
    found = game_stats.checkpoints([
        _e(0, "game_clock", seconds=0, speed=2.0),
        _e(150, "game_clock", seconds=300, speed=2.0),
        _e(151, "ocr_readings", population="21/25", food_workers=9, wood_workers=6,
           gold_workers=0, stone_workers=0, idle_count=2),
        _e(152, "scoreboard", players=board),
    ])
    assert found["population_at_5"] == 21
    assert found["villagers_at_5"] == 17
    assert found["score_at_5"] == 500
    assert found["score_lead_at_5"] == -200
    assert found["population_at_10"] is None


def test_timeline_has_a_row_for_every_minute() -> None:
    rows = game_stats.timeline(
        [
            _e(0, "ocr_readings", food=100, population="5/5"),
            _e(30, "act_execution_outcome", action="build_house", success=True),
            _e(60, "match_stopped"),
            _e(120, "match_resumed"),
            _e(170, "computer_load", lag_ms=40, cpu=55),
        ],
        [{"ts": 10, "latency_s": 2.0}],
    )
    assert [r["minute"] for r in rows] == [1, 2, 3]
    assert [r["held_seconds"] for r in rows] == [0, 60, 0]
    assert (rows[0]["population"], rows[0]["actions_worked"], rows[0]["claude_calls"]) == (5, 1, 1)
    assert (rows[2]["cpu_percent"], rows[2]["food"]) == (55, None)
    assert len({tuple(r) for r in rows}) == 1


def test_failed_actions_cost_time() -> None:
    spent = game_stats.action_seconds([
        _e(0, "act_decided", action="build_house"),
        _e(4, "act_execution_outcome", action="build_house", success=False),
        _e(5, "act_decided", action="build_house"),
        _e(7, "act_execution_outcome", action="build_house", success=True),
    ])
    assert spent["build_house"] == {"tried": 2, "worked": 1, "seconds": 6, "seconds_in_vain": 4}


def test_compare_knows_which_way_is_better() -> None:
    # Earlier rows come from the CSV: text, with empty cells.
    earlier = [{"housed": "0.5", "action_success": "0.5", "lag_ms": ""}]
    lines = game_stats.compare({"housed": 0.2, "action_success": 0.51, "lag_ms": 9}, earlier)
    assert {r["what"]: r["verdict"] for r in lines} == {"housed": "better", "action_success": "same"}
    assert "| housed | 0.2 | 0.5 | 0.5 | better |" in game_stats.comparison_table(lines)


def test_the_code_version_follows_edits_not_line_ends(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    first = run_info.code_version(tmp_path)
    (tmp_path / "a.py").write_bytes(b"x = 1\r\n")
    assert run_info.code_version(tmp_path) == first
    (tmp_path / "a.py").write_bytes(b"x = 2\n")
    assert run_info.code_version(tmp_path) != first


def test_load_is_logged_until_cancelled() -> None:
    async def watch() -> None:
        await asyncio.wait_for(run_info.watch_load(every=0.3), timeout=1.5)

    with capture_logs() as logs, pytest.raises(TimeoutError):
        asyncio.run(watch())
    loads = [e for e in logs if e["event"] == "computer_load"]
    assert loads
    assert all(e["lag_ms"] >= 0 and 0 <= e.get("cpu", 0) <= 100 for e in loads)


def test_the_agent_goes_one_step_ahead_of_other_programs():
    """In a process of its own, so that the tests keep their priority."""
    import subprocess
    import sys

    code = (
        "import ctypes; from gameplay_agent.run_info import ask_for_priority as ask; asked = ask();"
        "k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p;"
        "k.GetPriorityClass.argtypes = (ctypes.c_void_p,);"
        "print(asked, k.GetPriorityClass(k.GetCurrentProcess()) == 0x8000)"
        if sys.platform == "win32"
        else "from gameplay_agent.run_info import ask_for_priority as ask; print(ask())"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split() == (["True", "True"] if sys.platform == "win32" else ["False"])
