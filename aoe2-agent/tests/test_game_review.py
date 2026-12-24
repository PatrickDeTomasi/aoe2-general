"""The after-game review: what it measures, and what it writes."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import game_review
from gameplay_agent.providers import strategist

if TYPE_CHECKING:
    from pathlib import Path


def _run(path: Path, minutes: int) -> Path:
    def line(minute: int, event: str, **fields: object) -> str:
        stamp = f"2026-12-22T00:{minute:02d}:00.000000Z"
        return json.dumps({"event": event, "timestamp": stamp, **fields})

    outcome = "act_execution_outcome"
    rows = [
        line(0, "run_log_file"),
        line(1, "ocr_readings", food=100, wood=100, gold=0, population="5/5", idle_count=2),
        line(1, outcome, action="build_house", success=False, details=["red at 8 spots"]),
        line(2, outcome, action="build_house", success=False, details=["red at 5 spots"]),
        line(2, outcome, action="queue_villager", success=True, details=["ok"]),
        line(3, "ocr_readings", food=900, wood=900, gold=0, population="6/10", idle_count=0),
        line(minutes, "game_metrics_final", game_end_reason="timeout"),
        '{"event": "cut of',
    ]
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


@pytest.fixture
def out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(game_review, "OUT", tmp_path / "out")
    monkeypatch.setattr(strategist, "PLAYBOOK_PATH", tmp_path / "playbook.md")
    return tmp_path


def test_measure_counts_one_cause_once(tmp_path: Path) -> None:
    numbers = game_review.measure(_run(tmp_path / "r.jsonl", 10), tmp_path / "none")
    assert numbers["action_success"] == 0.33
    assert numbers["housed"] == 0.5
    assert numbers["bank_over_limit"] == 0.5
    assert numbers["top_failures"] == {"build_house: red at N spots": 2}
    assert numbers["end_reason"] == "timeout"


def test_review_writes_report_backlog_history_and_playbook(
    out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fix = game_review.Fix(problem="Placement", evidence="2 of 2", suggestion="pan", priority=5)
    lessons = game_review.Lessons(
        summary="s", went_well=[], went_wrong=[], playbook=["Build houses early"], fixes=[fix]
    )
    monkeypatch.setattr(game_review, "_ask", lambda *_args: lessons)
    run = _run(out / "r.jsonl", 10)
    game_review.review(run, out / "none")
    game_review.review(run, out / "none")
    assert "P5 Placement" in (out / "out" / "backlog.md").read_text(encoding="utf-8")
    assert len((out / "out" / "history.csv").read_text(encoding="utf-8").splitlines()) == 2
    assert (out / "out" / "timelines" / "r.csv").exists()
    assert "Build houses early" in strategist.playbook_section()


def test_a_short_run_teaches_nothing(out: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(game_review, "_ask", lambda *_args: pytest.fail("asked the model"))
    report = game_review.review(_run(out / "r.jsonl", 4), out / "none")
    assert "Too short" in report.read_text(encoding="utf-8")
    assert strategist.playbook_section() == ""


def test_numbers_are_kept_when_the_model_fails_and_unreviewed_games_are_added(
    out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object) -> None:
        raise RuntimeError("no answer")

    monkeypatch.setattr(game_review, "_ask", fail)
    _run(out / "a.jsonl", 10)
    with pytest.raises(RuntimeError):
        game_review.review(_run(out / "b.jsonl", 10), out / "none")
    rows = (out / "out" / "history.csv").read_text(encoding="utf-8").splitlines()
    assert [row.split(",")[0] for row in rows] == ["run", "a", "b"]
