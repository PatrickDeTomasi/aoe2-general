"""A game's log turned into numbers over time, and games compared with each other.

`timeline` gives one row per real minute, `speed` how fast each part of the agent was,
`checkpoints` where the game stood at fixed times on the game's own clock (the only fair
way to compare games at different speeds), `compare` this game against earlier ones.

Time in which the agent could not play (paused, or the player at the controls) is left
out of everything that judges its play.
"""

from __future__ import annotations

import bisect
import itertools
import re
import statistics
from collections import Counter
from typing import TYPE_CHECKING, Any

from .turn_timing import P95, percentile

if TYPE_CHECKING:
    from collections.abc import Callable

Events = list[dict[str, Any]]
Row = dict[str, Any]

RESOURCES = ("food", "wood", "gold", "stone")
_WORKERS = ("food_workers", "wood_workers", "gold_workers", "stone_workers", "idle_count")
CHECKPOINTS = (5, 10, 15, 20, 30, 45, 60)  # minutes on the game clock
_CLOCK_REACH = 90.0  # real seconds a clock reading may be stretched to
_JUMP = (20, 60)  # a gain above 20 + 60 per second is a sale or a misread, not gathering
_STOPS = {
    "match_stopped": "match", "match_resumed": "match",
    "player_plays": "player", "ai_plays_again": "player",
}
_STARTS = {"match_stopped", "player_plays"}

# name: (event, field). Everything in milliseconds except where the name says so.
SPEEDS = {
    "screenshot_ms": ("native_capture_completed", "capture_ms"),
    "recognition_ms": ("spatial_worker_latency", "detector_ms"),
    "numbers_age_ms": ("hud_observation_published", "age_ms"),
    "decision_age_ms": ("act_decided", "state_age_ms"),
    "rescan_ms": ("spatial_refresh_latency", "total_ms"),
    "lag_ms": ("computer_load", "lag_ms"),
    "cpu_percent": ("computer_load", "cpu"),
    "agent_cpu_percent": ("computer_load", "agent_cpu"),
    "memory_percent": ("computer_load", "memory"),
}


def of(events: Events, name: str) -> Events:
    return [e for e in events if e.get("event") == name]


def held_spans(events: Events) -> list[tuple[float, float]]:
    """When the agent was not allowed to play: overlapping stops are merged."""
    spans: list[tuple[float, float]] = []
    active: set[str] = set()
    since = 0.0
    for e in events:
        if (kind := _STOPS.get(e.get("event", ""))) is None:
            continue
        was = bool(active)
        if e["event"] in _STARTS:
            active.add(kind)
            if not was:
                since = e["at"]
        else:
            active.discard(kind)
            if was and not active:
                spans.append((since, e["at"]))
    if active:
        spans.append((since, events[-1]["at"]))
    return spans


def in_spans(at: float, spans: list[tuple[float, float]]) -> bool:
    return any(a <= at <= b for a, b in spans)


def _overlap(start: float, end: float, spans: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in spans)


def game_clock(events: Events) -> Callable[[float], float | None]:
    """Real time to minutes on the game's clock, or None where it isn't known."""
    found = [(e["at"], e["seconds"]) for e in of(events, "game_clock") if e.get("seconds") is not None]
    speeds = [e["speed"] for e in of(events, "game_clock") if e.get("speed")]
    speed = statistics.median(speeds) if speeds else 1.0
    times = [t for t, _ in found]

    def minute(at: float) -> float | None:
        i = bisect.bisect_right(times, at)
        if 0 < i < len(found):
            (t0, s0), (t1, s1) = found[i - 1], found[i]
            return (s0 + (s1 - s0) * (at - t0) / max(t1 - t0, 1e-6)) / 60
        near = found[-1] if i and found else found[0] if found else None
        if near is None or abs(at - near[0]) > _CLOCK_REACH:
            return None
        return max(0.0, near[1] + (at - near[0]) * speed) / 60

    return minute


def population(reading: Row) -> tuple[int, int] | None:
    match = re.fullmatch(r"(\d+)/(\d+)", str(reading.get("population", "")))
    return (int(match[1]), int(match[2])) if match else None


def villagers(reading: Row) -> int | None:
    """Everyone the resource bar counts: at work on a resource, or idle. Builders are missing."""
    counts = [reading.get(name) for name in _WORKERS]
    if not all(isinstance(c, int) for c in counts[:4]):
        return None
    return sum(c for c in counts if isinstance(c, int))


def gathered(readings: Events) -> dict[str, int]:
    """Estimated income per resource: the gains between readings.

    Spending in the same moment hides a little income, so it is slightly low.
    """
    totals = dict.fromkeys(RESOURCES, 0)
    for name in RESOURCES:
        seen = [(e["at"], e[name]) for e in readings if isinstance(e.get(name), int)]
        # The middle of three readings, so that one misread digit isn't income.
        smooth = seen[:1] + [
            (now[0], sorted((before[1], now[1], after[1]))[1])
            for before, now, after in zip(seen, seen[1:], seen[2:], strict=False)
        ] + seen[1:][-1:]
        for (t0, a), (t1, b) in itertools.pairwise(smooth):
            if 0 < b - a <= _JUMP[0] + _JUMP[1] * min(t1 - t0, 10):
                totals[name] += b - a
    return totals


def scores(event: Row) -> tuple[int | None, int | None]:
    """Own score and the best enemy's, from lines like 'enemy red Name 1234'."""
    own, enemies = None, []
    for line in event.get("players") or []:
        words = str(line).split()
        if len(words) < 2 or not words[-1].isdigit():
            continue
        if words[0] == "own":
            own = int(words[-1])
        elif words[0] == "enemy":
            enemies.append(int(words[-1]))
    return own, max(enemies, default=None)


def _numbers(events: Events, event: str, field: str) -> list[float]:
    return sorted(e[field] for e in of(events, event) if isinstance(e.get(field), int | float))


def _middle(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def speed(events: Events, calls: list[Row]) -> dict[str, dict[str, float]]:
    """Typical, slow (1 in 20) and worst time of each part. Only parts that were measured."""
    measured = {name: _numbers(events, *where) for name, where in SPEEDS.items()}
    measured["action_ms"] = sorted(
        e["execute_ms"] for e in of(events, "loop_latency")
        if e.get("loop") == "act" and e.get("execute_ms", 0) >= 50  # less is a wait, not an action
    )
    for role in sorted({c.get("role") or "claude" for c in calls}):
        measured[f"{role}_s"] = sorted(c["latency_s"] for c in calls if (c.get("role") or "claude") == role)
    return {
        name: {
            "typical": round(statistics.median(v), 1), "slow": round(percentile(v, P95), 1),
            "worst": round(v[-1], 1), "count": len(v),
        }
        for name, v in measured.items() if v
    }


def longest_gap(events: Events, name: str, spans: list[tuple[float, float]]) -> float | None:
    """The most seconds of play between two events of a kind."""
    times = [e["at"] for e in of(events, name)]
    gaps = [b - a - _overlap(a, b, spans) for a, b in itertools.pairwise(times)]
    return round(max(gaps), 1) if gaps else None


def action_seconds(events: Events) -> dict[str, dict[str, float]]:
    """Per action: how often, how many worked, and the seconds spent, in vain included."""
    found: dict[str, dict[str, float]] = {}
    decided: Row | None = None
    for e in events:
        if e.get("event") == "act_decided":
            decided = e
        elif e.get("event") == "act_execution_outcome":
            row = found.setdefault(e["action"], {"tried": 0, "worked": 0, "seconds": 0.0, "seconds_in_vain": 0.0})
            row["tried"] += 1
            row["worked"] += bool(e["success"])
            if decided is not None and decided.get("action") == e["action"]:
                took = e["at"] - decided["at"]
                row["seconds"] += took
                row["seconds_in_vain"] += 0 if e["success"] else took
            decided = None
    for row in found.values():
        row["seconds"] = round(row["seconds"], 1)
        row["seconds_in_vain"] = round(row["seconds_in_vain"], 1)
    return dict(sorted(found.items(), key=lambda item: -item[1]["seconds"]))


def time_spent(events: Events) -> dict[str, dict[str, float]]:
    """What the actions' time went into, per action and in "all": typical milliseconds of
    the whole, and the average of each kind of wait (`action_clock`)."""
    rows: dict[str, list[Row]] = {}
    for e in of(events, "act_execution_outcome"):
        if isinstance(e.get("spent_ms"), dict):
            rows.setdefault(e["action"], []).append(e)
            rows.setdefault("all", []).append(e)
    found = {}
    for action, those in sorted(rows.items(), key=lambda item: -len(item[1])):
        kinds = sorted({kind for e in those for kind in e["spent_ms"]})
        found[action] = {
            "count": len(those),
            "typical": round(statistics.median(e["took_ms"] for e in those)),
            **{k: round(statistics.fmean(e["spent_ms"].get(k, 0) for e in those)) for k in kinds},
        }
    return found


def timeline(events: Events, calls: list[Row]) -> list[Row]:
    """One row per real minute. Empty cells were not measured."""
    start, end = events[0]["at"], events[-1]["at"]
    spans, clock = held_spans(events), game_clock(events)
    buckets: list[Events] = [[] for _ in range(int((end - start) // 60) + 1)]
    for e in events:
        buckets[min(max(int((e["at"] - start) // 60), 0), len(buckets) - 1)].append(e)
    rows = []
    for i, bucket in enumerate(buckets):
        since, until = start + 60 * i, min(start + 60 * (i + 1), end)
        readings = of(bucket, "ocr_readings")
        last = readings[-1] if readings else {}
        people = next((p for r in reversed(readings) if (p := population(r))), None)
        outcomes = of(bucket, "act_execution_outcome")
        board = of(bucket, "scoreboard")
        own, enemy = scores(board[-1]) if board else (None, None)
        minute = clock(until)
        income = gathered(readings)
        rows.append({
            "minute": i + 1,
            "game_minute": round(minute, 1) if minute is not None else None,
            "held_seconds": round(_overlap(since, until, spans)),
            **{name: last.get(name) for name in RESOURCES},
            **{f"{name}_gathered": income[name] if readings else None for name in RESOURCES},
            "population": people[0] if people else None,
            "population_cap": people[1] if people else None,
            "villagers": villagers(last),
            "idle_villagers": last.get("idle_count"),
            "own_score": own,
            "best_enemy_score": enemy,
            "actions": len(outcomes),
            "actions_worked": sum(bool(o["success"]) for o in outcomes),
            "units_ordered": sum(e.get("units") or 0 for e in of(bucket, "training_order_pressed")),
            "buildings_bought": len(of(bucket, "build_purchase_confirmed")),
            "research_bought": len(of(bucket, "research_purchase_confirmed")),
            "attacks_ordered": len(of(bucket, "army_attack_ordered")),
            "alarms": len(of(bucket, "alarm_triggered")),
            "orders": len(of(bucket, "order_received")),
            "plans": len(of(bucket, "strategist_response")),
            "claude_calls": sum(since <= c["ts"] < since + 60 for c in calls),
            "warnings": sum(e.get("level") in ("warning", "error") for e in bucket),
            "readings": len(readings),
            **{name: _middle(_numbers(bucket, *where)) for name, where in SPEEDS.items()},
        })
    return rows


def checkpoints(events: Events) -> dict[str, int | None]:
    """Where the game stood at fixed minutes of the game clock; None when not seen."""
    clock = game_clock(events)
    readings = [(clock(e["at"]), e) for e in of(events, "ocr_readings")]
    boards = [(clock(e["at"]), e) for e in of(events, "scoreboard")]

    def nearest(looks: list[tuple[float | None, Row]], minute: float, value: Callable[[Row], int | None]) -> int | None:
        near = [
            (abs(at - minute), i) for i, (at, e) in enumerate(looks)
            if at is not None and abs(at - minute) <= 1 and value(e) is not None
        ]
        return value(looks[min(near)[1]][1]) if near else None

    found: dict[str, int | None] = {}
    for minute in CHECKPOINTS:
        found[f"population_at_{minute}"] = nearest(
            readings, minute, lambda e: p[0] if (p := population(e)) else None
        )
        found[f"villagers_at_{minute}"] = nearest(readings, minute, villagers)
        found[f"score_at_{minute}"] = nearest(boards, minute, lambda e: scores(e)[0])
        found[f"score_lead_at_{minute}"] = nearest(
            boards, minute, lambda e: s[0] - s[1] if None not in (s := scores(e)) else None
        )
    return found


def warnings(events: Events, limit: int = 12) -> dict[str, int]:
    return dict(
        Counter(e["event"] for e in events if e.get("level") in ("warning", "error")).most_common(limit)
    )


# What to compare between games, and whether more is better.
_BETTER_HIGH = {
    "actions_per_minute": True, "action_success": True, "seconds_in_vain_share": False,
    "bank_average": False, "housed": False, "idle_villagers_average": False,
    "gathered_per_minute": True, "longest_gap_between_actions_s": False,
    "recognition_ms": False, "numbers_age_ms": False, "decision_age_ms": False,
    "action_ms": False, "rescan_ms": False, "lag_ms": False, "cpu_percent": False,
    "ai_seconds_median": False, "ai_failures": False,
    **{f"{what}_at_{m}": True for m in CHECKPOINTS for what in ("population", "villagers", "score", "score_lead")},
}
_NOTICE = 0.05  # a smaller change than this is noise


def _number(value: object) -> float | None:
    try:
        return float(value)  # pyright: ignore[reportArgumentType]
    except (TypeError, ValueError):
        return None


def compare(row: Row, earlier: list[Row], last: int = 5) -> list[Row]:
    """Each number of this game beside the previous game and the middle of the last few."""
    lines = []
    for name, more_is_better in _BETTER_HIGH.items():
        now = _number(row.get(name))
        before = [v for r in earlier[-last:] if (v := _number(r.get(name))) is not None]
        if now is None or not before:
            continue
        usual = statistics.median(before)
        change = now - usual
        same = abs(change) <= _NOTICE * max(abs(usual), 1e-9)
        lines.append({
            "what": name, "now": now, "previous": _number(earlier[-1].get(name)),
            "usual": round(usual, 2),
            "verdict": "same" if same else "better" if (change > 0) == more_is_better else "worse",
        })
    return lines


def comparison_table(lines: list[Row]) -> str:
    if not lines:
        return "No earlier game has the same numbers yet.\n"
    order = {"worse": 0, "better": 1, "same": 2}
    rows = [
        f"| {r['what']} | {r['now']:g} | {'' if r['previous'] is None else format(r['previous'], 'g')} "
        f"| {r['usual']:g} | {r['verdict']} |"
        for r in sorted(lines, key=lambda r: order[r["verdict"]])
    ]
    return "\n".join(["| | this game | previous | usual (last 5) | |", "|---|---|---|---|---|", *rows]) + "\n"


__all__ = [
    "CHECKPOINTS", "action_seconds", "checkpoints", "compare", "comparison_table", "gathered",
    "held_spans", "in_spans", "longest_gap", "population", "scores", "speed", "time_spent", "timeline",
    "villagers", "warnings",
]
