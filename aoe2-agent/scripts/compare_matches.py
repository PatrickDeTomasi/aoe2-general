"""Compare matches by the numbers that decide them: python scripts/compare_matches.py LOG [LOG ...]

Each argument is one match; the logs of a match that was resumed are joined with '+'.
Times are game minutes unless a row says "real s". With --until 10 only the first ten game
minutes count: for matches of different lengths.
"""

from __future__ import annotations

import json
import sys
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

_MARKS = (5, 10, 15, 20, 25, 30, 35, 40)
_FIRSTS = ("house", "lumber_camp", "mill", "farm", "barracks", "market", "town_center")


def _events(path: Path) -> list[dict]:
    found = []
    with path.open(encoding="utf8") as lines:
        for line in lines:
            try:
                event = json.loads(line)
                event["at"] = datetime.fromisoformat(event["timestamp"]).timestamp()
            except (ValueError, KeyError):
                continue
            found.append(event)
    return found


def measure(paths: list[Path], until: float = float("inf")) -> dict[str, object]:
    row: dict[str, object] = {}
    hud: list[tuple[float, dict]] = []
    placed = refused = unplanned = orders = failed = 0
    real = idle = full = hungry = watched = 0.0
    clock, last_real, first_key = 0.0, None, None
    for number, path in enumerate(paths):
        events = _events(path)
        if not events:
            continue
        start = events[0]["at"]
        ended = start
        last_real = None
        for event in events:
            name, ended = event.get("event"), event["at"]
            if name == "game_clock":
                clock = float(event.get("seconds") or clock)
                if clock > (until + 0.5) * 60:  # The summary of a minute comes a little after it.
                    break
            elif name == "press" and first_key is None and number == 0:
                first_key = event["at"] - start
            elif name == "ocr_readings" and "/" in str(event.get("population", "")):
                if last_real is not None and (step := event["at"] - last_real) < 20:
                    watched += step
                    have, cap = (int(n) for n in event["population"].split("/"))
                    idle += step * (event.get("idle_count") or 0)
                    full += step * (have >= cap > 0)
                    hungry += step * ((event.get("food") or 0) < 50)
                last_real = event["at"]
                hud.append((clock / 60, event))
            elif name == "act_execution_outcome":
                orders += 1
                failed += not event.get("success")
            elif name == "side_order":
                orders += 1
            elif name == "build_purchase_confirmed":
                building = str(event.get("building"))
                if building in _FIRSTS:
                    row.setdefault(f"first {building}", round(clock / 60, 1))
            elif name == "planned_placement":
                placed += 1
            elif name == "placement_refused":
                refused += 1
            elif name == "unplanned_placement":
                unplanned += 1
            elif name == "opening_milestone":
                seconds = event.get("real_seconds", event.get("seconds"))
                row.setdefault(f"{event.get('name')} (real s)", seconds)
            elif name == "opening_summary":
                minute = round((event.get("at_mark") or 0) / 60)
                row[f"Town Center idle s at {minute}"] = event.get("tc_idle_seconds")
                row[f"villager idle s at {minute}"] = event.get("villager_idle_seconds")
        real += ended - start
    for age in ("Feudal Age", "Castle Age", "Imperial Age"):
        reached = [at for at, e in hud if e.get("age") == age]
        # One misread age is no age: it has to be read three times.
        row[f"{age} reached"] = round(reached[2], 1) if len(reached) > 2 else None
    times = [at for at, _ in hud]
    for mark in _MARKS:
        index = bisect_right(times, mark) - 1
        if times and times[-1] >= mark and index >= 0:
            e = hud[index][1]
            row[f"people/farming at {mark}"] = f"{e.get('villagers')}/{e.get('food_workers')}"
            row[f"population at {mark}"] = e["population"]
    row["first key (real s)"] = round(first_key, 1) if first_key is not None else None
    row["orders a real minute"] = round(orders / (real / 60), 1) if real else None
    row["failed orders %"] = round(100 * failed / orders) if orders else None
    row["idle villagers, average"] = round(idle / watched, 1) if watched else None
    row["time with a full town %"] = round(100 * full / watched) if watched else None
    row["time below 50 food %"] = round(100 * hungry / watched) if watched else None
    row["planned / refused / unplanned"] = f"{placed}/{refused}/{unplanned}"
    row["length"] = round(clock / 60, 1)
    return row


def main() -> None:
    names, until = sys.argv[1:], float("inf")
    if names[:1] == ["--until"] and len(names) > 1:
        until, names = float(names[1]), names[2:]
    if not names:
        sys.exit(__doc__)
    rows = [measure([Path(part) for part in name.split("+")], until) for name in names]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    print(f"{'':32}" + "".join(f"{f'match {n}':>12}" for n in range(1, len(rows) + 1)))
    for key in sorted(keys, key=lambda k: (k.split(" at ")[0], int(k.split(" at ")[1]) if " at " in k else 0)):
        print(f"{key:32}" + "".join(f"{row.get(key) if row.get(key) is not None else '-'!s:>12}" for row in rows))


if __name__ == "__main__":
    main()
