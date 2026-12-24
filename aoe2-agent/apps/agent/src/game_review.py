"""Review a finished game: measure it, then turn the numbers into lessons and fixes.

`measure` reads the run's JSON log and needs no model. `review` then asks a Claude
model, once, to explain the numbers, and writes:

  improvements/reviews/<run>.md   the report for this game
  improvements/history.csv        one row of numbers per game, to see whether it improves
  improvements/timelines/<run>.csv  the game minute by minute
  improvements/backlog.md         fixes that need code, for a developer session to pick up
  apps/agent/knowledge/playbook.md  short lessons the strategist reads in its next game

The model never edits code or prompts: the playbook is the only thing the agent
changes about itself, and the previous version is kept beside the review.
"""

from __future__ import annotations

import csv
import itertools
import json
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from . import game_stats
from .config import config
from .live_tests import update as update_live_tests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "improvements"
# Below this a run is a smoke test: reported, but no lessons are drawn from it.
MIN_MINUTES = 5.0
_MAX_LESSONS = 12
_RESOURCES = ("food", "wood", "gold", "stone")
_BANK_LIMIT = 1000  # food + wood + gold above this is money nobody is spending
# Failure texts differ only in these, so they are blanked to count one cause once.
_VARIABLE = re.compile(r"\d+(\.\d+)?")


class Fix(BaseModel):
    problem: str
    evidence: str = Field(description="the numbers that show it")
    suggestion: str
    priority: int = Field(ge=1, le=5, description="5 = costs the most games")


class Lessons(BaseModel):
    summary: str
    went_well: list[str]
    went_wrong: list[str]
    playbook: list[str]
    fixes: list[Fix]


def _events(path: Path) -> list[dict]:
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
            event["at"] = datetime.fromisoformat(event["timestamp"]).timestamp()
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue  # a run killed mid-write leaves half a line
        events.append(event)
    return events


def _calls_between(start: float, end: float, log: Path) -> list[dict]:
    if not log.exists():
        return []
    calls = []
    with log.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            try:
                call = json.loads(line)
            except json.JSONDecodeError:
                continue
            if start <= call.get("ts", 0) <= end and call.get("role") != "test":
                calls.append(call)
    return calls


def measure(run_file: Path, calls_log: Path | None = None) -> dict:
    """The game in numbers. Raises ValueError for a log without events."""
    events = _events(run_file)
    if not events:
        raise ValueError(f"no events in {run_file}")
    start, end = events[0]["at"], events[-1]["at"]
    minutes = max((end - start) / 60, 0.01)
    # Paused, or the player at the controls: not the agent's play.
    held = game_stats.held_spans(events)
    held_minutes = sum(b - a for a, b in held) / 60
    played = max(minutes - held_minutes, 0.01)

    def of(name: str) -> list[dict]:
        return [e for e in events if e["event"] == name]

    outcomes = of("act_execution_outcome")
    tried, worked = Counter(), Counter()
    failures: Counter[str] = Counter()
    for outcome in outcomes:
        tried[outcome["action"]] += 1
        if outcome["success"]:
            worked[outcome["action"]] += 1
        else:
            text = "; ".join(map(str, outcome.get("details") or ["no detail"]))
            failures[f"{outcome['action']}: {_VARIABLE.sub('N', text)[:160]}"] += 1

    readings = [r for r in of("ocr_readings") if not game_stats.in_spans(r["at"], held)]
    banks = [
        sum(r[k] for k in ("food", "wood", "gold"))
        for r in readings
        if all(isinstance(r.get(k), int) for k in ("food", "wood", "gold"))
    ]
    populations = [p for r in readings if (p := game_stats.population(r))]
    idle = [r["idle_count"] for r in readings if isinstance(r.get("idle_count"), int)]
    last = readings[-1] if readings else {}

    calls = _calls_between(start, end, calls_log or ROOT / "logs" / "claude_calls.jsonl")
    ages: dict[str, float] = {}
    for call in calls:
        if found := re.search(r"- Age: (\w+ Age)", str(call.get("prompt", ""))):
            ages.setdefault(found[1], round((call["ts"] - start) / 60, 1))

    clocks = of("game_clock")
    info = next(iter(of("run_info")), {})
    speeds = game_stats.speed(events, calls)
    spent = game_stats.action_seconds(events)
    acting = sum(row["seconds"] for row in spent.values())
    in_vain = sum(row["seconds_in_vain"] for row in spent.values())
    advice = of("policy_advice_outcome")
    gathered = game_stats.gathered(readings)

    def share(flags: list[bool]) -> float | None:
        return round(sum(flags) / len(flags), 2) if flags else None

    return {
        "run": run_file.stem,
        "code": info.get("code"),
        "strategist_model": info.get("strategist_model"),
        "minutes": round(minutes, 1),
        "held_minutes": round(held_minutes, 1),
        "game_speed": next((c["speed"] for c in reversed(clocks) if c.get("speed")), None),
        # The game's own clock, which runs faster than the wall clock.
        "game_clock_minutes": (
            [round(c["seconds"] / 60, 1) for c in (clocks[0], clocks[-1])] if clocks else None
        ),
        "actions": len(outcomes),
        "actions_per_minute": round(len(outcomes) / played, 1),
        "action_success": share([bool(o["success"]) for o in outcomes]),
        "acting_share": round(acting / 60 / played, 2),
        "seconds_in_vain_share": round(in_vain / acting, 2) if acting else None,
        "nothing_to_do_share": share([a.get("action") == "wait" for a in advice]),
        "longest_gap_between_actions_s": game_stats.longest_gap(
            events, "act_execution_outcome", held
        ),
        "gathered_per_minute": round(sum(gathered.values()) / played) if readings else None,
        "gathered": gathered,
        "bank_average": round(statistics.fmean(banks)) if banks else None,
        "bank_over_limit": share([b > _BANK_LIMIT for b in banks]),
        "housed": share([n >= cap for n, cap in populations]),
        "idle_villagers_average": round(statistics.fmean(idle), 1) if idle else None,
        "population_start": "/".join(map(str, populations[0])) if populations else None,
        "population_end": "/".join(map(str, populations[-1])) if populations else None,
        "bank_end": {k: last.get(k) for k in _RESOURCES},
        "ages_first_seen_minute": ages,
        "checkpoints_game_minutes": {
            k: v for k, v in game_stats.checkpoints(events).items() if v is not None
        },
        "speed": speeds,
        "warnings": game_stats.warnings(events),
        "by_action": {
            a: f"{worked[a]}/{n} worked, {spent[a]['seconds'] / n:.1f} s each"
            for a, n in tried.most_common()
        },
        "action_time_ms": dict(itertools.islice(game_stats.time_spent(events).items(), 12)),
        "top_failures": dict(failures.most_common(8)),
        "units_trained": dict(
            sum((Counter({e["unit"]: e.get("units") or 0}) for e in of("training_order_pressed")),
                Counter())
        ),
        "voice_orders": [
            {"minute": round((e["at"] - start) / 60, 1), "order": e.get("text")}
            for e in of("order_received")
        ],
        "plans": [
            {"minute": round((e["at"] - start) / 60, 1), "goals": e.get("goals")}
            for e in of("strategist_response")
        ][:: max(1, len(of("strategist_response")) // 8)],
        "ai_calls": len(calls),
        "ai_failures": len(of("strategist_failed")),
        "ai_seconds_median": (
            round(statistics.median(c["latency_s"] for c in calls), 1) if calls else None
        ),
        "recoveries": len(of("recovery_triggered")),
        "end_reason": next((e.get("game_end_reason") for e in of("game_metrics_final")), None),
    }


_SYSTEM = f"""You review games of Age of Empires II: Definitive Edition played by a program.
A strategist model sets goals. Fixed code picks and carries out one action at a time
from those goals, by reading the screen and using the mouse and keyboard.

You get the measured numbers of one game, the numbers of earlier games and the current
playbook. Judge only from them, and say when the evidence is thin.

What strong play looks like: the Town Center never stops training villagers until about
100, the population is never capped by houses, and food + wood + gold stays below
{_BANK_LIMIT} because it is spent as it comes in, on production buildings, army and
upgrades. The army attacks instead of standing idle.

- `playbook`: the full replacement playbook, at most {_MAX_LESSONS} short instructions the
  STRATEGIST can follow through its goals and villager allocation. Keep lessons that still
  hold, drop ones the numbers contradict, and never include one that needs a code change.
- `fixes`: problems in the CODE (failed clicks, repeated actions, slow pace, unread
  numbers), for a developer. Most costly first, at most 6.
- Failed actions are usually a code problem, not a strategy problem.
- `speed`: typical, slow (1 in 20) and worst times of the agent's parts. `lag_ms` is time in
  which nothing could act. `checkpoints_game_minutes` are the fair way to compare games.
- `action_time_ms`: what each action's time goes into. `view` waits for recognition, `panel`
  for a reading of the resources and the selection, `look` for a picture, `settle` is a fixed
  wait, `ground` the search for building ground, `other` the rest.
- `Compared with earlier games` marks changes above 5%. One game is weak evidence, and a
  change of map, enemy or speed also moves these numbers.
- `held_minutes` were paused or played by the human, and are left out.
- `game_speed` is game seconds per real second. Minutes are real ones, except on the
  game clock: judge build timings by the game clock.
- Earlier runs may continue the same match, so a run can start in a late age."""


def _history(limit: int = 6) -> list[dict]:
    path = OUT / "history.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))[-limit:]


_HISTORY_FIELDS = (
    "run", "code", "strategist_model", "minutes", "held_minutes", "game_speed",
    "actions_per_minute", "action_success", "acting_share", "seconds_in_vain_share",
    "nothing_to_do_share", "longest_gap_between_actions_s", "gathered_per_minute",
    "bank_average", "bank_over_limit", "housed", "idle_villagers_average",
    "population_start", "population_end", "ai_calls", "ai_failures", "ai_seconds_median",
    "recoveries", "end_reason",
)
_SPEED_FIELDS = (*game_stats.SPEEDS, "action_ms")
_CHECKPOINT_FIELDS = tuple(game_stats.checkpoints([]))


def _row(numbers: dict) -> dict:
    """The numbers of a game that are kept in the history: one flat row."""
    return {
        **{k: numbers.get(k) for k in _HISTORY_FIELDS},
        **{k: numbers["speed"].get(k, {}).get("typical") for k in _SPEED_FIELDS},
        **{k: numbers["checkpoints_game_minutes"].get(k) for k in _CHECKPOINT_FIELDS},
    }


def _record(*games: dict) -> None:
    """One row per run, oldest first; measuring a run again replaces its row."""
    rows = {r["run"]: r for r in _history(10**9)} | {n["run"]: _row(n) for n in games}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, (*_HISTORY_FIELDS, *_SPEED_FIELDS, *_CHECKPOINT_FIELDS), extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows[run] for run in sorted(rows))


def _write_timeline(run_file: Path, calls_log: Path | None) -> None:
    events = _events(run_file)
    calls = _calls_between(
        events[0]["at"], events[-1]["at"], calls_log or ROOT / "logs" / "claude_calls.jsonl"
    )
    rows = game_stats.timeline(events, calls)
    folder = OUT / "timelines"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{run_file.stem}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def _long_enough(numbers: dict) -> bool:
    return numbers["minutes"] >= MIN_MINUTES and bool(numbers["actions"])


def rebuild(runs: list[Path], calls_log: Path | None = None) -> int:
    """Measure logs again without a model, so every game is judged by today's rules.

    Also picks up games whose agent was closed before it could review them.
    """
    games = []
    for run in runs:
        try:
            numbers = measure(run, calls_log)
        except ValueError:
            continue  # nothing was logged
        if _long_enough(numbers):
            games.append(numbers)
            _write_timeline(run, calls_log)
    _record(*games)
    return len(games)


def _compared(run: str) -> str:
    rows = _history(10**9)
    this = next(r for r in rows if r["run"] == run)
    earlier = [r for r in rows if r["run"] < run]
    return game_stats.comparison_table(game_stats.compare(this, earlier))


def _ask(numbers: dict, playbook: str, compared: str) -> Lessons:
    from .providers.wire_claude_cli import ClaudeCliTextCompleter

    history = [
        {k: v for k, v in r.items() if v} for r in _history() if r["run"] != numbers["run"]
    ]
    prompt = (
        f"## This game\n{json.dumps(numbers, indent=1)}\n\n"
        f"## Compared with earlier games\n{compared}\n"
        f"## Earlier games\n{json.dumps(history)}\n\n"
        f"## Current playbook\n{playbook or '(empty)'}\n"
    )
    schema = json.dumps(Lessons.model_json_schema(), separators=(",", ":"))
    system = f"{_SYSTEM}\n\nReply with only a JSON object that fits this schema:\n{schema}"
    reply = ClaudeCliTextCompleter(config.strategist_model).complete(system, prompt, 4096)
    return Lessons.model_validate_json(reply[reply.find("{") : reply.rfind("}") + 1])


def _bullets(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines) or "- (none)"


def review(run_file: Path, calls_log: Path | None = None) -> Path:
    """Measure and explain one run; returns the report's path."""
    from .providers.strategist import PLAYBOOK_PATH

    numbers = measure(run_file, calls_log)
    update_live_tests(numbers["run"], _events(run_file), OUT)
    (OUT / "reviews").mkdir(parents=True, exist_ok=True)
    report = OUT / "reviews" / f"{numbers['run']}.md"
    table = f"```json\n{json.dumps(numbers, indent=1)}\n```\n"
    if not _long_enough(numbers):
        report.write_text(
            f"# {numbers['run']}\n\nToo short to learn from.\n\n{table}", encoding="utf-8"
        )
        return report

    # Saved first, so the numbers survive a failed model call.
    report.write_text(f"# {numbers['run']}\n\n{table}", encoding="utf-8")
    # Games whose agent was closed before it could review them are measured now.
    known = {r["run"] for r in _history(10**9)} | {run_file.stem}
    rebuild([p for p in run_file.parent.glob("*.jsonl") if p.stem not in known], calls_log)
    _write_timeline(run_file, calls_log)
    _record(numbers)
    compared = _compared(numbers["run"])
    playbook = PLAYBOOK_PATH.read_text(encoding="utf-8").strip() if PLAYBOOK_PATH.exists() else ""
    lessons = _ask(numbers, playbook, compared)
    fixes = sorted(lessons.fixes, key=lambda fix: -fix.priority)
    fix_text = "\n".join(
        f"- [ ] **P{f.priority} {f.problem}** Evidence: {f.evidence} Suggestion: {f.suggestion}"
        for f in fixes
    )
    report.write_text(
        f"# {numbers['run']}\n\n{lessons.summary}\n\n## Went well\n{_bullets(lessons.went_well)}\n\n"
        f"## Went wrong\n{_bullets(lessons.went_wrong)}\n\n## Fixes for the code\n{fix_text}\n\n"
        f"## Compared with earlier games\n{compared}\n"
        f"Minute by minute: [timeline](../timelines/{numbers['run']}.csv)\n\n"
        f"## Playbook before this game\n{playbook or '(empty)'}\n\n## Numbers\n{table}",
        encoding="utf-8",
    )
    with (OUT / "backlog.md").open("a", encoding="utf-8") as f:
        f.write(f"\n## From {numbers['run']}\n\n{fix_text}\n")
    if lessons.playbook:
        PLAYBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
        PLAYBOOK_PATH.write_text(_bullets(lessons.playbook[:_MAX_LESSONS]) + "\n", encoding="utf-8")
    return report


__all__ = ["Lessons", "measure", "rebuild", "review"]
