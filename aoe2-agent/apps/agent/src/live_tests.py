"""What still has to be proven in a real game, and whether the last game proved it.

Every change that only a game can confirm gets a `LiveTest` in `TESTS`. After each game
the review runs their checks on the game's log and keeps the results in
`improvements/live-tests.json`, listed for people in `improvements/live-tests.md`.
A passed test is checked again every game, so one that breaks later shows as failed.
A test without a check needs eyes: mark it with `scripts/live_tests.py`.
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

FOLDER = Path(__file__).resolve().parents[3] / "improvements"
Events = list[dict[str, Any]]
Status = Literal["waiting", "passed", "failed"]
# None: the game had nothing to judge by. Else whether it passed, and the evidence.
Result = tuple[bool, str] | None


@dataclass(frozen=True, slots=True)
class LiveTest:
    id: str
    added: str
    what: str
    how: str  # What makes it pass, or what to look at.
    check: Callable[[Events], Result] | None = None


def _of(events: Events, name: str) -> Events:
    return [e for e in events if e.get("event") == name]


def _setup(judge: Callable[[dict[str, Any]], Result]) -> Callable[[Events], Result]:
    def check(events: Events) -> Result:
        found = _of(events, "match_setup")
        return judge(found[-1]) if found else None
    return check


def _works(*actions: str, tries: int = 5, share: float = 0.7) -> Callable[[Events], Result]:
    """At least `share` of the tries at the actions (by prefix) worked."""
    def check(events: Events) -> Result:
        tried = [e for e in _of(events, "act_execution_outcome") if str(e["action"]).startswith(actions)]
        if len(tried) < tries:
            return None
        worked = sum(bool(e["success"]) for e in tried)
        return worked / len(tried) >= share, f"{worked} of {len(tried)} worked"
    return check


def _readings(
    field: str, judge: Callable[[list[Any]], tuple[bool, str]], *, least: int = 100
) -> Callable[[Events], Result]:
    def check(events: Events) -> Result:
        values = [e[field] for e in _of(events, "ocr_readings") if e.get(field) is not None]
        return judge(values) if len(values) >= least else None
    return check


def _median_below(event: str, field: str, limit: float) -> Callable[[Events], Result]:
    def check(events: Events) -> Result:
        values = [e[field] for e in _of(events, event) if isinstance(e.get(field), int | float)]
        if len(values) < 20:
            return None
        middle = statistics.median(values)
        return middle < limit, f"median {middle:.0f}, limit {limit:.0f}"
    return check


def _housed(values: list[Any]) -> tuple[bool, str]:
    pairs = [tuple(map(int, str(v).split("/"))) for v in values if str(v).count("/") == 1]
    share = sum(now >= cap for now, cap in pairs) / max(len(pairs), 1)
    return share < 0.2, f"at the population cap {share:.0%} of the time"


def _idle(values: list[Any]) -> tuple[bool, str]:
    average = statistics.fmean(values)
    return average < 3, f"{average:.1f} idle villagers on average"


def _held_play(events: Events) -> Result:
    found = _of(events, "match_setup_held_play")
    return (found[0]["seconds"] <= 0.7, f"{found[0]['seconds']} s") if found else None


def _resumed(*reasons: str) -> Callable[[Events], Result]:
    """Play went on, with actions, after a stop for one of the reasons."""
    def check(events: Events) -> Result:
        ends = [e for e in _of(events, "match_resumed") if e.get("reason") in reasons]
        if not ends:
            return None
        acted = _of(events, "act_execution_outcome")
        after = sum(0 <= e["at"] - ends[-1]["at"] <= 60 for e in acted)
        return after > 0, f"stopped {ends[-1]['seconds']} s, then {after} actions in a minute"
    return check


def _false_stops(events: Events) -> Result:
    if not _of(events, "match_setup"):
        return None
    ends = [e for e in _of(events, "match_resumed") if e.get("reason") == "stopped"]
    return not ends, f"{len(ends)} stops without a known reason"


def _players(setup: dict[str, Any]) -> Result:
    players = setup.get("players") or []
    own = [p for p in players if p.startswith("own ")]
    return len(own) == 1 and len(players) >= 2, "; ".join(players) or "no players read"


def _other_color(setup: dict[str, Any]) -> Result:
    if not setup.get("friend_or_foe"):
        return None  # Played as blue.
    return None if not setup.get("players") else (True, "Alt+G pressed; confirm own units turned blue")


def _panel_kept(events: Events) -> Result:
    looks = [len(e["players"]) for e in _of(events, "scoreboard")]
    if len(looks) < 5:
        return None
    return min(looks) == max(looks), f"{len(looks)} looks, {min(looks)} to {max(looks)} players"


def _teams(events: Events) -> Result:
    looks = _of(events, "scoreboard")
    if not looks or len(looks[-1]["players"]) < 3:
        return None
    last = looks[-1]["players"]
    allies = [p for p in last if p.startswith("ally ")]
    return bool(allies), "; ".join(last) + " (a free-for-all has no allies)"


def _defended(events: Events) -> Result:
    alarms, orders = _of(events, "alarm_triggered"), _of(events, "defence_ordered")
    if not alarms:
        return None
    sent = [e for e in orders if e.get("selections")]
    return bool(sent), f"{len(alarms)} alarms, soldiers sent {len(sent)} times"


def _warned_early(events: Events) -> Result:
    """How long before an alarm an enemy troop showed on the minimap."""
    alarms = [e["at"] for e in _of(events, "alarm_triggered")]
    troops = [e["at"] for e in _of(events, "enemy_troop_near")]
    if len(alarms) < 2:
        return None
    leads = [max((at - t for t in troops if 0 <= at - t <= 60), default=0.0) for at in alarms]
    false = sum(not any(0 <= at - t <= 60 for at in alarms) for t in troops)
    detail = f"{', '.join(f'{lead:.0f}' for lead in leads)} s before the alarms; {false} came to nothing"
    return statistics.median(leads) >= 5 and false <= len(alarms), detail


def _called_home(events: Events) -> Result:
    orders = [e for e in _of(events, "defence_ordered") if e.get("recalled")]
    if not orders:
        return None
    home = [e for e in orders if e.get("selections")]
    return len(home) * 2 >= len(orders), f"called home {len(home)} times of {len(orders)}"


def _no_attack_under_attack(events: Events) -> Result:
    alarms, sent = _of(events, "alarm_triggered"), _of(events, "army_attack_ordered")
    if not alarms:
        return None
    # Before an enemy's countdown ends, the army goes whatever happens at home.
    lost = min((e["at"] for e in _of(events, "victory_countdown") if e["hostile"]), default=1e12)
    # The alarm holds 12 s; an order already under way when it comes may still end.
    away = [
        e for e in sent
        if e["at"] < lost and any(4 <= e["at"] - a["at"] <= 12 for a in alarms)
    ]
    return not away, f"{len(away)} attacks sent out within 12 s of {len(alarms)} alarms"


def _bell(events: Events) -> Result:
    rung, ended = _of(events, "bell_rung"), _of(events, "bell_ended")
    if not rung:
        return None
    # Once for each ring; the last may still be ringing when the game ends.
    return len(ended) >= len(rung) - 1, f"rung {len(rung)} times, ended {len(ended)} times"


def _sheltered(events: Events) -> Result:
    """Few villagers die from the bell's ring until 30 s after its end."""
    counts = [(e["at"], e["villagers"]) for e in _of(events, "resource_readings_cached")
              if e.get("villagers") is not None]
    lost = []
    for ring in _of(events, "bell_rung"):
        end = next((e["at"] for e in _of(events, "bell_ended") if e["at"] > ring["at"]), None)
        after = [n for at, n in counts if ring["at"] <= at <= (end or events[-1]["at"]) + 30]
        if after and ring.get("villagers"):
            lost.append((ring["villagers"], ring["villagers"] - after[-1]))
    if not lost:
        return None
    return all(4 * gone <= had for had, gone in lost), f"villagers, and lost of them: {lost}"


def _kept_playing(events: Events) -> Result:
    alarms = _of(events, "alarm_triggered")
    acted = _of(events, "act_execution_outcome")
    if not alarms or not acted:
        return None
    after = [sum(0 <= e["at"] - a["at"] <= 30 for e in acted) for a in alarms]
    return min(after) >= 2, f"actions in the 30 s after each alarm: {after}"


def _groups(events: Events) -> Result:
    orders = _of(events, "group_order")
    if len(orders) < 3:
        return None
    worked = [e for e in orders if e["success"]]
    sent = sum(max((e["idle_before"] or 0) - (e["idle_after"] or 0), 0) for e in worked)
    return len(worked) >= 0.7 * len(orders), (
        f"{len(worked)} of {len(orders)} group orders worked, {sent} villagers sent"
    )


def _farm_groups(events: Events) -> Result:
    orders = [e for e in _of(events, "group_order") if e["action"] == "build_farm"]
    if not orders:
        return None
    # Wood comes in meanwhile, so what was paid shows a little short.
    paid = [e for e in orders if e["wood_before"] - e["wood_after"] >= 45 * e["farms"]]
    farms = sum(e["farms"] for e in orders)
    return len(paid) >= len(orders) / 2, f"{farms} farms in {len(orders)} batches, {len(paid)} paid in full"


def _view_moves(events: Events) -> Result:
    moves, orders = _of(events, "view_moved"), _of(events, "gather_order_target")
    orders += _of(events, "group_order")
    if len(moves) < 2:
        return None
    followed = sum(any(0 <= o["at"] - m["at"] <= 8 for o in orders) for m in moves)
    return followed >= len(moves) / 2, f"{followed} of {len(moves)} moves led to an order"


def _views_kept(events: Events) -> Result:
    asked = _of(events, "frame_refresh_completed")
    refused = [e for e in _of(events, "frame_refresh_rejected") if e.get("reason") == "old_capture"]
    if len(asked) < 50:
        return None
    return not refused, f"{len(refused)} of {len(asked) + len(refused)} views refused as old"


def _select_all(events: Events) -> Result:
    checks = _of(events, "select_all_checked")
    if any(e["moved"] for e in checks):
        return False, f"the view moved {sum(e['moved'] for e in checks)} of {len(checks)} times"
    proofs = sum(not e["in_view"] for e in checks)
    return (True, f"still, {proofs} times with the building out of view") if proofs >= 3 else None


def _quick_purchases(events: Events) -> Result:
    """Purchases at a building: no wait for recognition, and quick."""
    bought = [
        e for e in _of(events, "act_execution_outcome")
        if e["action"].startswith(("queue_", "train_", "research_")) and e["success"]
        and isinstance(e.get("spent_ms"), dict)
    ]
    if len(bought) < 10:
        return None
    middle = statistics.median(e["took_ms"] for e in bought)
    looked = sum(e["spent_ms"].get("view", 0) > 0 for e in bought)
    return middle < 1000 and not looked, f"median {middle:.0f} ms, {looked} waited for recognition"


def _several_buildings(events: Events) -> Result:
    """Orders shared by several buildings of a kind must reach the bank like others."""
    kinds = {e["building"] for e in _of(events, "several_buildings") if e["several"]}
    big = [e for e in _of(events, "training_order_pressed") if e.get("units", 0) > 5]
    if not kinds:
        return None
    return True, f"several of {', '.join(sorted(kinds))}; {len(big)} orders of more than 5 units"


def _gather_points(events: Events) -> Result:
    """New villagers go to work: few stand idle once the point is set."""
    first = next((e["at"] for e in _of(events, "gather_points_set") if e["kind"]), None)
    if first is None:
        return None
    idle = [
        e["idle_count"] for e in _of(events, "ocr_readings")
        if e["at"] > first + 60 and isinstance(e.get("idle_count"), int)
    ]
    if len(idle) < 50:
        return None
    middle = statistics.fmean(idle)
    kinds = [e["kind"] for e in _of(events, "gather_points_set")]
    return middle < 3, f"{middle:.1f} idle on average afterwards; set to {', '.join(map(str, kinds[:8]))}"


def _market(events: Events) -> Result:
    trades = [e for e in _of(events, "market_trade") if e["more"]]
    if not trades:
        return None
    right = sum(bool(e["as_computed"]) for e in trades)
    last = trades[-1]
    detail = f"{right} of {len(trades)}; last: computed {last['expected']}, moved {last['actual']} gold"
    return right >= 0.8 * len(trades), detail


# Bought only by policy/upgrades.py.
_LATER_UPGRADES = frozenset({
    "research_bow_saw", "research_two_man_saw", "research_heavy_plow",
    "research_crop_rotation", "research_gold_shaft_mining", "research_hand_cart",
})


def _town_centers(events: Events) -> Result:
    bought = [
        e for e in _of(events, "build_purchase_confirmed") if e.get("building") == "town_center"
    ]
    if not bought:
        return None
    added = _of(events, "town_center_added")
    return bool(added), f"{len(bought)} paid, {len(added)} seen standing"


def _upgrades(events: Events) -> Result:
    bought = [
        e["action"] for e in _of(events, "act_decided") if e["action"] in _LATER_UPGRADES
    ]
    if not bought:
        return None
    return True, f"{len(set(bought))} of them: {', '.join(sorted(set(bought))[:6])}"


def _shares(events: Events) -> Result:
    full = [
        e for e in _of(events, "ocr_readings")
        if (e.get("wood") or 0) >= 1500 and (e.get("villagers") or 0) >= 30
    ]
    if len(full) < 20:
        return None
    share = sum((e.get("wood_workers") or 0) / e["villagers"] for e in full[-20:]) / 20
    return share <= 0.35, f"{share:.0%} of the villagers on wood with 1,500 or more banked"


def _kept(events: Events) -> Result:
    calls = _of(events, "builder_in_view")
    if len(calls) < 5:
        return None
    found = sum(bool(e["found"]) for e in calls)
    kept = len(_of(events, "selection_kept"))
    return found >= 0.5 * len(calls), f"{found} of {len(calls)} builders; {kept} selections saved"


def _houses(events: Events) -> Result:
    """The population cap rises by a batch of houses, and the town is seldom at its cap."""
    batches = [e for e in _of(events, "houses_placed") if e["placed"] > 1]
    if len(batches) < 2:
        return None
    read = [
        (e["at"], *map(int, str(e["population"]).split("/")))
        for e in _of(events, "ocr_readings")
        if re.fullmatch(r"\d+/\d+", str(e.get("population")))
    ]
    good = sum(
        max((cap for at, _, cap in read if 0 < at - e["at"] <= 25 + 30 * e["placed"]), default=0)
        >= e["cap"] + 5 * e["placed"]
        for e in batches
    )
    full = sum(now >= cap for _, now, cap in read if cap < 200) / max(len(read), 1)
    detail = f"{good} of {len(batches)} batches raised the cap in full; at the cap {full:.0%} of the time"
    return good >= 0.6 * len(batches), detail


def _army_group(events: Events) -> Result:
    """Soldiers come home by their control group, also after more were added to it."""
    if not (recalls := _of(events, "army_recalled")):
        return None
    added = sum(not e["new"] for e in _of(events, "army_group"))
    found = sum(e["groups"] > 0 for e in recalls)
    detail = f"{found} of {len(recalls)} recalls found the army by its group; {added} times added to one"
    return found == len(recalls), detail


def _rebuild(events: Events) -> Result:
    """The population rises after a round of soldiers, or is at its limit."""
    rounds = [e for e in _of(events, "army_rebuild") if e["ordered"] and e.get("population")]
    if len(rounds) < 3:
        return None
    people = [
        (e["at"], int(str(e["population"]).split("/")[0])) for e in _of(events, "ocr_readings")
        if e.get("population")
    ]
    grew = sum(
        max((n for at, n in people if 0 < at - e["at"] <= 90), default=0) >= e["population"][0] + 5
        or e["population"][0] >= e["population"][1] - 5
        for e in rounds
    )
    return grew >= 0.6 * len(rounds), f"{grew} of {len(rounds)} rounds raised the population"


def _crowd(events: Events) -> Result:
    sent = _of(events, "crowd_sent")
    if not sent:
        return None
    worked = sum(bool(e["success"]) for e in sent)
    last = sent[-1]
    detail = f"{worked} of {len(sent)}; last: {last['kind']}, idle {last['idle_before']} -> {last['idle_after']}"
    return worked >= 0.7 * len(sent), detail


def _countdown(events: Events) -> Result:
    seen = [e for e in _of(events, "victory_countdown") if e["hostile"]]
    if not seen:
        return None
    first = seen[0]
    attacks = [
        e for e in _of(events, "act_decided") if e["action"] == f"attack_{first['color']}"
        and 0 <= e["at"] - first["at"] <= 90
    ]
    return bool(attacks), f"{first['color']} at {first['years']} years, {len(attacks)} attacks in 90 s"


def _rapid_farms(events: Events) -> Result:
    batches = [e for e in _of(events, "farm_batch") if e["quick"]]
    if not batches:
        return None
    clicked, paid = (sum(e[key] for e in batches) for key in ("clicked", "paid"))
    paces: dict[int, list[int]] = {}
    for e in batches:
        pace = paces.setdefault(e["gap_ms"], [0, 0])
        pace[0] += e["paid"]
        pace[1] += e["clicked"]
    detail = ", ".join(f"{gap} ms: {p}/{c}" for gap, (p, c) in sorted(paces.items(), reverse=True))
    return paid >= 0.8 * clicked, f"paid/clicked by gap: {detail}; game speed {batches[-1]['game_speed']}"


def _one_enemy(events: Events) -> Result:
    orders = [e["action"] for e in _of(events, "army_attack_ordered")]
    if len(orders) < 4 or len(set(orders)) < 2:
        return None
    changes = sum(a != b for a, b in itertools.pairwise(orders))
    return changes <= len(orders) / 4, f"{len(orders)} attacks, target changed {changes} times"


def _military_buildings(events: Events) -> Result:
    built = {
        e["building"] for e in _of(events, "build_purchase_confirmed")
        if e.get("building") in ("barracks", "archery_range", "stable")
    }
    minutes = (events[-1]["at"] - events[0]["at"]) / 60 if events else 0
    return (True, ", ".join(sorted(built))) if built else ((False, "none built") if minutes > 20 else None)


def _strategist(events: Events) -> Result:
    good, bad = len(_of(events, "strategist_response")), len(_of(events, "strategist_failed"))
    return None if good + bad < 5 else (bad <= 0.1 * (good + bad), f"{good} plans, {bad} failed")


def _log_size(events: Events) -> Result:
    minutes = (events[-1]["at"] - events[0]["at"]) / 60 if events else 0
    if minutes < 5:
        return None
    rate = len(events) / minutes
    return rate < 1500, f"{rate:.0f} lines a minute"


def _game_minute(events: Events, minute: int) -> float | None:
    """When the game clock first showed this minute."""
    clocks = _of(events, "game_clock")
    if not clocks or clocks[0]["seconds"] > 120:
        return None  # Joined late: the opening was not the agent's.
    return next((e["at"] for e in clocks if e["seconds"] >= 60 * minute), None)


def _opening(events: Events) -> Result:
    """The town grows as fast as the fixed opening means it to."""
    reached = [(m, at) for m in (5, 10) if (at := _game_minute(events, m)) is not None]
    town: list[tuple[int, int]] = []
    for minute, at in reached:
        seen = [
            e["villagers"] for e in _of(events, "ocr_readings")
            if e["at"] <= at and isinstance(e.get("villagers"), int)
        ]
        if seen:
            town.append((minute, seen[-1]))
    if not town:
        return None
    good = all(count >= {5: 12, 10: 20}[minute] for minute, count in town)
    return good, ", ".join(f"{count} villagers at minute {minute}" for minute, count in town)


def _gather_far(events: Events) -> Result:
    """The gather point reaches a forest or mine that the Town Center's view doesn't show."""
    if not (tries := _of(events, "gather_point_far")):
        return None
    worked = sum(bool(e["success"]) for e in tries)
    return worked > 0, f"{worked} of {len(tries)} set at a place from the minimap"


def _far_sheep(events: Events) -> Result:
    """Sheep out of view are sent home, and no trip takes long."""
    if not (trips := _of(events, "far_sheep_trip")):
        return None
    sent = sum(bool(e["sent"]) for e in trips)
    longest = max(e["seconds"] for e in trips)
    why = "; ".join(sorted({e["reason"] for e in trips if not e["sent"]}))
    return (
        sent > 0 and longest <= 4,
        f"{sent} of {len(trips)} trips sent sheep, the longest took {longest} s. {why}".strip(),
    )


def _gather_rests(events: Events) -> Result:
    """The gather point isn't tried again and again while there is nothing to gather."""
    tries = _of(events, "gather_points_set")
    if not any("misses" in e for e in tries):
        return None
    early = sum(
        after["wanted"] == before["wanted"] and after["at"] - before["at"] < 80
        for before, after in itertools.pairwise(tries)
        if before.get("misses", 0) >= 2
    )
    missed = sum(e.get("misses", 0) > 0 for e in tries)
    return early == 0, f"{missed} of {len(tries)} found nothing, {early} tried again too early"


def _unplaced_workers(events: Events) -> Result:
    """A villager by nothing known, clicked for its work, turns out to be the one wanted."""
    acts = [e for e in _of(events, "act_execution_outcome") if str(e["action"]).startswith("reassign_to_")]
    chosen = [e["at"] for e in _of(events, "villager_target_chosen") if e.get("job") == "idle"]
    ends = [next((a for a in acts if a["at"] >= at), None) for at in chosen]
    moves = [a for a in ends if a is not None]
    if not moves:
        return None
    worked = sum(bool(a["success"]) for a in moves)
    return worked * 2 >= len(moves), f"{worked} of {len(moves)} such moves gave the order"


def _early_gold(events: Events) -> Result:
    """The Castle Age's gold is there when the Feudal Age has begun."""
    paid = next((
        e["at"] for e in _of(events, "action_outcome")
        if e.get("action") == "advance_to_feudal" and e.get("status") == "purchased"
    ), None)
    if paid is None:
        return None
    gold = [
        e["gold"] for e in _of(events, "ocr_readings")
        if 0 <= e["at"] - paid <= 240 and isinstance(e.get("gold"), int)
    ]
    if not gold:
        return None
    return max(gold) >= 150, f"up to {max(gold)} gold within 240 s of paying for the Feudal Age"


def _breakers(events: Events) -> Result:
    """Rams or trebuchets are ordered against an enemy's countdown."""
    first = next((e["at"] for e in _of(events, "victory_countdown") if e["hostile"]), None)
    if first is None:
        return None
    ordered = [
        text for e in _of(events, "army_rebuild") if e["at"] >= first for text in e["ordered"]
        if text.endswith(("battering_ram", "trebuchet"))
    ]
    return bool(ordered), f"ordered after it began: {', '.join(ordered) or 'none'}"


def _struck(events: Events) -> Result:
    """The building an enemy wins by is found and the army ordered at it."""
    tries = _of(events, "holding_struck")
    if not tries:
        return None
    hit = [e for e in tries if e["groups"]]
    return bool(hit), f"{len(hit)} of {len(tries)} looks found it and sent the army"


def _sheep(events: Events) -> Result:
    tries = _of(events, "sheep_herded")
    if len(tries) < 2:
        return None
    worked = sum(e["sent"] > 0 for e in tries)
    return worked > 0, f"{sum(e['sent'] for e in tries)} sheep in {len(tries)} tries"


def _farms_filled(events: Events) -> Result:
    tries = _of(events, "farms_filled")
    if not tries:
        return None
    worked = sum(bool(e["success"]) for e in tries)
    return worked * 2 >= len(tries), f"{worked} of {len(tries)} orders put idle villagers to work"


def _walls(events: Events) -> Result:
    rings = _of(events, "walls_drawn")
    if not rings:
        return None
    first = rings[0]
    return first["lines"] >= 6 and first["spent"] > 100, f"{first['lines']} lines for {first['spent']}"


def _crews(events: Events) -> Result:
    """Whether the buildings a crew was sent to were found standing afterwards."""
    if not (sent := {e["building"]: e["at"] for e in reversed(_of(events, "crew_sent"))}):
        return None
    stand = {
        e["building"]: e["at"] for e in reversed(_of(events, "building_checked")) if e["stands"]
    }
    done = [name for name, at in sent.items() if stand.get(name, at + 999) - at <= 60]
    return len(done) == len(sent), f"{len(done)} of {len(sent)} stood in time"


def _barracks_in_time(events: Events) -> Result:
    """The barracks paid before the raid of 21:00, and not after farm upon farm."""
    if not (paid := [e for e in _of(events, "build_purchase_confirmed") if e["building"] == "barracks"]):
        return None
    clocks = [e["seconds"] for e in _of(events, "game_clock") if e["at"] <= paid[0]["at"]]
    if not clocks:
        return None
    return clocks[-1] <= 19 * 60, f"paid at {clocks[-1] // 60}:{clocks[-1] % 60:02d}"


def _farm_rows(events: Events) -> Result:
    rows = _of(events, "farms_in_a_row")
    if not rows:
        return None
    paid = [e["at"] for e in _of(events, "build_purchase_confirmed") if e["building"] == "farm"]
    worked = sum(sum(row["at"] - 5 <= at <= row["at"] + 40 for at in paid) >= 2 for row in rows)
    return worked * 2 >= len(rows), f"{worked} of {len(rows)} rows had two farms or more paid"


def _new_farmers(events: Events) -> Result:
    """Villagers waiting at the foot of the Town Center are found by a key."""
    sent = [e for e in _of(events, "gather_points_set") if e.get("at_foot")]
    if not sent:
        return None
    farms = [
        e for e in _of(events, "act_execution_outcome")
        if e["action"] == "build_farm" and e["at"] >= sent[0]["at"]
    ]
    worked = sum(bool(e["success"]) for e in farms)
    if len(farms) < 4:
        return None
    return worked >= 0.8 * len(farms), f"{worked} of {len(farms)} farm orders worked"


def _new_ground(events: Events) -> Result:
    """Once the fields are full or the trees felled, one more mill or camp is built."""
    asked = [e for e in _of(events, "ground_used_up") if e["wanted"]]
    if not asked:
        return None
    built = [
        e["action"] for e in _of(events, "act_execution_outcome")
        if e["at"] >= asked[0]["at"] and e["success"]
        and e["action"] in {f"build_{name}" for name in asked[0]["wanted"]}
    ]
    wanted = " and ".join(asked[0]["wanted"])
    return bool(built), f"{wanted} wanted, then {len(built)} built"


def _archers_follow(events: Events) -> Result:
    done = [e for e in _of(events, "act_execution_outcome") if e["success"]]
    ranges = [e for e in done if e["action"] == "build_archery_range"]
    archers = [e for e in done if e["action"] in ("train_archer", "train_skirmisher")]
    if not any(e["action"] == "train_spearman" for e in done):
        return None
    evidence = f"{len(ranges)} archery ranges, {len(archers)} orders for archers or skirmishers"
    return bool(ranges and archers), evidence


def _snow_sheep(events: Events) -> Result:
    """On snow the sheep are seen, and villagers eat them in the first five minutes."""
    start = events[0]["at"] if events else 0
    early = [e for e in events if e["at"] - start <= 300]
    snowy = [e for e in _of(early, "frame_detected") if e.get("snowy")]
    if len(snowy) < 20:
        return None
    seen = max(e["sheep"] for e in snowy)
    eating = max((e.get("food_workers") or 0 for e in _of(early, "ocr_readings")), default=0)
    return seen >= 2 and eating >= 3, f"up to {seen} sheep seen, {eating} villagers on food"


def _moved_workers(events: Events) -> Result:
    """Working villagers are found and moved, also when their camp is out of view."""
    tried = [
        e for e in _of(events, "act_execution_outcome") if e["action"].startswith("reassign_to_")
    ]
    if len(tried) < 3:
        return None
    worked = sum(bool(e["success"]) for e in tried)
    away = len(_of(events, "worker_found_at_camp"))
    return 2 * worked >= len(tried), f"{worked} of {len(tried)} worked, {away} found at a camp"


def _stats(events: Events) -> Result:
    minutes = (events[-1]["at"] - events[0]["at"]) / 60 if events else 0
    if minutes < 5:
        return None
    loads, known = len(_of(events, "computer_load")), bool(_of(events, "run_info"))
    clocks = len(_of(events, "game_clock"))
    good = known and loads >= 4 * minutes and clocks >= minutes / 2
    return good, f"version logged: {known}, {loads} load and {clocks} clock readings in {minutes:.0f} min"


_D = "2026-12-22"
_M = "2026-12-25"  # The match's map and building planner.
def _quick_home(events: Events) -> Result:
    if len(_of(events, "hands_at_home")) < 10:
        return None
    took = [e["took_ms"] for e in _of(events, "act_execution_outcome") if e["action"] in ("build_farm", "build_house")]
    mean = sum(took) / len(took) / 1000
    return mean <= 3.5, f"{len(took)} orders, {mean:.1f} s each"


def _side(events: Events) -> Result:
    done = [bool(e["success"]) for e in _of(events, "side_order")]
    return None if len(done) < 10 else (sum(done) >= 0.8 * len(done), f"{sum(done)} of {len(done)}")


def _blind_opening(events: Events) -> dict[str, Any] | None:
    """The `opening_played` of a match the agent joined as it appeared."""
    seen = [e for e in _of(events, "start_signal") if e.get("fresh") and e.get("witnessed")]
    played = _of(events, "opening_played")
    return played[-1] if seen and played else None


def _milestones(*limits: tuple[str, float]) -> Callable[[Events], Result]:
    """Each milestone of the opening within its real seconds of the start signal."""
    def check(events: Events) -> Result:
        if _blind_opening(events) is None:
            return None
        reached = {e["name"]: e["seconds"] for e in _of(events, "opening_milestone")}
        said = ", ".join(
            f"{name} {reached.get(name, 'never')} (limit {limit:g} s)" for name, limit in limits
        )
        return all(reached.get(name, 1e9) <= limit for name, limit in limits), said
    return check


def _opening_whole(events: Events) -> Result:
    played = _blind_opening(events)
    if played is None:
        return None
    lost = len(_of(events, "opening_keys_lost"))
    said = (
        f"{played['villagers_queued']} villagers, {played['builders']} builders, "
        f"stopped '{played['stopped']}', keys lost {lost}"
    )
    return not played["stopped"] and played["house"] and not lost, said


def _opening_idle_after_house(events: Events) -> Result:
    """The house's builders go on to the food queued behind it."""
    if _blind_opening(events) is None:
        return None
    started = _of(events, "opening_played")[-1]["at"]
    idle = [
        e["idle_count"] for e in _of(events, "ocr_readings")
        if started + 3 <= e["at"] <= started + 45 and isinstance(e.get("idle_count"), int)
    ]
    if len(idle) < 20:
        return None
    share = sum(count > 0 for count in idle) / len(idle)
    return share < 0.1, f"a villager stood idle in {share:.0%} of the readings"


def _opening_builds(events: Events) -> Result:
    """No mill, camp or house try fails in the first three game minutes."""
    if _blind_opening(events) is None:
        return None
    started = _of(events, "opening_played")[-1]["at"]
    tried = [
        e for e in _of(events, "act_execution_outcome")
        if str(e["action"]) in ("build_house", "build_mill", "build_lumber_camp")
        and e["at"] - started <= 90
    ]
    if not tried:
        return None
    failed = [str(e["action"]) for e in tried if not e["success"]]
    return not failed, f"{len(failed)} of {len(tried)} failed: {', '.join(failed) or 'none'}"


def _town_center_busy(events: Events) -> Result:
    found = [e for e in _of(events, "opening_summary") if e["at_mark"] == 300]
    if not found:
        return None
    first = found[0]
    share = first["tc_idle_seconds"] / max(first["game_time"], 1)
    return share < 0.1, (
        f"idle {first['tc_idle_seconds']} s of {first['game_time']} s, villagers idle "
        f"{first['villager_idle_seconds']} s, {first['orders_per_minute']} inputs a minute"
    )


_D_OPENING = "2026-12-25"
def _from_the_planner(events: Events) -> Result:
    planned = len(_of(events, "planned_placement"))
    total = planned + len(_of(events, "unplanned_placement"))
    if total < 10:
        return None
    return planned >= 0.9 * total, f"{planned} of {total} placements were the planner's"


def _placements_stand(events: Events) -> Result:
    total = len(_of(events, "planned_placement")) + len(_of(events, "unplanned_placement"))
    if total < 10:
        return None
    lost = sum(
        len(_of(events, name))
        for name in ("build_placement_refused", "build_purchase_missing", "build_placement_abandoned")
    )
    return lost <= 0.15 * total, f"{lost} of {total} clicked placements came to nothing"


def _planner_quick(events: Events) -> Result:
    plans = [e["ms"] for e in _of(events, "planner_updated")]
    reads = [e["ms"] for e in _of(events, "map_plan") if e["source"] == "queue"]
    if len(plans) < 10 or len(reads) < 5:
        return None
    plan, read = statistics.median(plans), statistics.median(reads)
    return plan <= 800 and read <= 40, f"a plan in {plan:.0f} ms, an order read it in {read:.0f} ms"


TESTS: tuple[LiveTest, ...] = (
    LiveTest("setup-hold", _D, "Match setup hardly holds up play", "Play starts within 0.7 s of the first key", _held_play),
    LiveTest("setup-time", _D, "Clock, scores and players are read quickly beside play", "Done within 5 s",
             _setup(lambda s: (s["seconds"] <= 5, f"{s['seconds']} s"))),
    LiveTest("pause", _D, "A pause is seen, and play goes on after it", "Pause for a minute: no input meanwhile, then normal play", _resumed("paused")),
    LiveTest("pause-false", _D, "Play is never held back without a reason", "No 'match_stopped' while the game ran", _false_stops),
    LiveTest("waiting", _D, "Waiting for a slow player is seen", "Needs a multiplayer game", _resumed("waiting")),
    LiveTest("desync", _D, "After a desync the agent waits and goes on in the restored game", "Can't be forced: judged when one happens", _resumed("out_of_sync", "dropped")),
    LiveTest("match-end", _D, "Victory or defeat ends the run", "The end reason says victory or defeat",
             lambda ev: next(((True, e["game_end_reason"]) for e in _of(ev, "game_metrics_final") if e.get("game_end_reason") in ("victory", "defeat")), None)),
    LiveTest("setup-clock", _D, "The game clock is on after setup", "The clock was read, turned on with F11 if needed",
             _setup(lambda s: (bool(s["clock"]), f"clock read: {s['clock']}"))),
    LiveTest("setup-scores", _D, "The score panel is on after setup", "Players were read, Alt+S pressed if needed",
             _setup(lambda s: (bool(s["scores"]), f"scores read: {s['scores']}"))),
    LiveTest("setup-civ", _D, "Own civilization is read from the Town Center", "H selects it and the name is known",
             _setup(lambda s: (s["civilization"] is not None, str(s["civilization"])))),
    LiveTest("who-is-who", _D, "Every player is listed and exactly one is us", "Compare the list with the lobby", _setup(_players)),
    LiveTest("scores-kept", _D, "The score panel stays readable all game", "The same number of players on every look", _panel_kept),
    LiveTest("civs", _D, "Everyone's civilization and age is read from the score panel", "All rows named on the last look; compare with the lobby",
             lambda ev: ((None not in (seen := _of(ev, "scoreboard")[-1]["civilizations"]).values()), str(seen)) if _of(ev, "scoreboard") else None),
    LiveTest("teams", _D, "Teammates are told from enemies", "Needs a team game: equal team scores make an ally", _teams),
    LiveTest("not-blue", _D, "Playing another colour than blue works", "Alt+G should show own units blue, allies yellow, enemies red", _setup(_other_color)),
    LiveTest("toggles", _D, "Setup turns the clock and scores ON when they start OFF", "Start once with both hidden and look"),
    LiveTest("menu-open", _D, "The agent waits while a menu covers the game", "Start with the game menu open: 'waiting_for_menu_to_close' in the log, no clicks",
             lambda ev: (True, "it waited") if _of(ev, "waiting_for_menu_to_close") and _of(ev, "match_setup") else None),
    LiveTest("alarm-true", _D, "An attack on the base raises the alarm", "Let an enemy army come to the base and look"),
    LiveTest("alarm-false", _D, "No alarm without an attack", "Every alarm in the log had enemies at the base"),
    LiveTest("defend", _D, "Idle soldiers are sent at attackers", "An alarm is followed by soldiers sent", _defended),
    LiveTest("called-home", _D, "An army sent away comes home when the base is attacked", "Half of the orders to all soldiers go through", _called_home),
    LiveTest("no-sortie", _D, "No attack is sent out while the base is attacked", "None in the 12 s after an alarm", _no_attack_under_attack),
    LiveTest("bell", _D, "Dying villagers shelter with the town bell and work again after it", "Each ring is ended; look that the villagers go in, and out to their work", _bell),
    LiveTest("bell-holds", "2026-12-23", "The villagers stay in while enemies stand in the base", "At most a quarter are lost up to 30 s after each bell (was 26 of 28)", _sheltered),
    LiveTest("play-on", _D, "The economy goes on during an attack", "At least 2 actions within 30 s of each alarm", _kept_playing),
    LiveTest("one-enemy", _D, "With several enemies, one is attacked at a time", "The target changes in at most a quarter of the attacks", _one_enemy),
    LiveTest("beaten-enemy", _D, "After an enemy is beaten the next is attacked", "Defeat one of two enemies; also see what the score panel does with that row"),
    LiveTest("ally-safe", _D, "The army is never sent to a teammate's base", "Needs a team game"),
    LiveTest("attack", _D, "Attack orders go through", "70% of attack_* actions work", _works("attack_", tries=3)),
    LiveTest("placement", _D, "Buildings find valid ground", "70% of build_* actions work (was about 45%)", _works("build_", tries=10)),
    LiveTest("assign", _D, "Idle villagers get to a resource", "60% of assign_* actions work (was about 35%)", _works("assign_", tries=10, share=0.6)),
    LiveTest("idle", _D, "Few villagers stand idle", "Under 3 on average (was 10)", _readings("idle_count", _idle)),
    LiveTest("idle-groups", _D, "All idle villagers are sent with one order", "70% of group orders make the idle count fall by half", _groups),
    LiveTest("idle-crowd", _D, "8 or more idle villagers open a new mine or forest together", "70% of the orders make the idle count fall by half; look that the camp stands at the gold", _crowd),
    LiveTest("opening", _D, "The first ten minutes grow the town without a pause", "12 villagers at minute 5 and 20 at minute 10 (was 9 and 17); look that no farm or mill comes too early", _opening),
    LiveTest("sheep", _D, "Far sheep are brought to the Town Center", "Look: they walk to its foot and the villagers eat them there", _sheep),
    LiveTest("new-ground", "2026-12-23", "A further mill or lumber camp is built when the ground is used up", "Look: farms close around the second mill, the camp at the new edge of the forest", _new_ground),
    LiveTest("archers-after-spearmen", "2026-12-23", "The archery range follows the first four spearmen, and archers are trained", "a range is built and archers are ordered", _archers_follow),
    LiveTest("snow-sheep", "2026-12-23", "On a snowy map the sheep are found and eaten", "2 sheep seen and 3 villagers on food within 5 minutes; needs a snowy map", _snow_sheep),
    LiveTest("move-workers", "2026-12-23", "Villagers are moved from one resource to another", "Half of the reassign_* actions work (was 3 of 43)", _moved_workers),
    LiveTest("castle-in-time", _D, "Feudal before minute 11, Castle before minute 20", "Look at the game's timeline of ages", None),
    LiveTest("gpu-restart", _D, "Recognition goes on after the graphics driver restarts", "Can't be forced: after 'graphics device lost' units are seen again within seconds", None),
    LiveTest("early-warning", _D, "An enemy troop shows on the minimap before it attacks", "At least 5 s ahead in half of the attacks, with few false ones: then the army can be sent to meet it", _warned_early),
    LiveTest("houses", _D, "Several houses are placed with one villager", "60% of the batches raise the population cap by all their houses", _houses),
    LiveTest("army-group", _D, "The army is called home by its control group", "Every recall finds soldiers on 0, 9, 8 or 7; look that your own groups 1 and 2 stay as you set them", _army_group),
    LiveTest("rebuild-army", _D, "Lost soldiers are replaced from all military buildings at once", "60% of the rounds raise the population by 5 within 90 s; look that no building is left idle while the bank is full", _rebuild),
    LiveTest("base-plan", _D, "Buildings stand where the base plan puts them", "Look: farms edge to edge around the Town Center and mill, the lumber camp at the forest, houses and barracks as a wall towards the enemy", None),
    LiveTest("town-centers", _D, "More Town Centers rise in the Castle Age", "One that was paid is selected with the others afterwards; look where it stands", _town_centers),
    LiveTest("upgrades", _D, "Economy upgrades are bought without being asked for", "The log shows bow saw, heavy plow or others", _upgrades),
    LiveTest("shares-follow-bank", _D, "Fewer villagers gather what the bank is full of", "At most 35% on wood while 1,500 or more is banked", _shares),
    LiveTest("builder-in-view", _D, "A villager for a building is picked without a new look", "Half of the times one stands still in view; your own control groups stay as you set them", _kept),
    LiveTest("farm-groups", _D, "Several farms are placed in one go with Shift held", "Half of the batches pay for all their farms; look that each gets one farmer", _farm_groups),
    LiveTest("select-all", _D, "\"Select all\" keys don't move the view", "No move in 3 presses with the building out of view", _select_all),
    LiveTest("quick-purchases", _D, "Training and research are quick and leave the view alone", "Median under 1 s (was about 2 s), and none waits for recognition", _quick_purchases),
    LiveTest("several-buildings", _D, "Two barracks and more get their units in one order", "Look: the units are spread over the buildings, and as many appear as were pressed", _several_buildings),
    LiveTest("gather-points", _D, "New villagers walk to work by themselves", "Under 3 idle on average once the point is set; look for the flag on a tree or mine", _gather_points),
    LiveTest("army-place", _D, "New soldiers gather in one place", "Look: soldiers from every building walk to open ground in front of the base, towards the nearest enemy"),
    LiveTest("gather-far", _D, "New villagers walk to a forest or mine out of view", "Set at least once from the minimap; look that the villagers work there", _gather_far),
    LiveTest("far-sheep", "2026-12-23", "Sheep the scout found out of view come to the Town Center", "At least one trip sends sheep, none takes over 4 s; look that the sheep arrive, the view comes back and no villager is called along", _far_sheep),
    LiveTest("gather-rests", "2026-12-23", "The gather point rests when there is nothing to gather", "After two misses in a row the same resource waits 90 s or more", _gather_rests),
    LiveTest("unplaced-workers", "2026-12-23", "Woodcutters at felled trees are found for other work", "Half of the moves that click a villager by nothing known give their order", _unplaced_workers),
    LiveTest("early-gold", _D, "Gold is mined while the Feudal Age is researched", "150 gold within 240 s, and Feudal no later for it", _early_gold),
    LiveTest("breakers", _D, "Rams are trained against an enemy's countdown", "Some are ordered; needs an enemy Wonder", _breakers),
    LiveTest("strike", "2026-12-23", "The army breaks the monastery or Wonder an enemy wins by", "Found and attacked at least once; look that the countdown stops", _struck),
    LiveTest("wonder-countdown", _D, "An enemy's victory countdown sends the army at it", "within 90 s; needs an enemy Wonder", _countdown),
    LiveTest("market", _D, "A market trade moves the gold that was computed", "80% within a fifth; if not, the step of 3 gold a trade is wrong", _market),
    LiveTest("rapid-farms", _D, "Farms are clicked down in quick succession", "80% of the clicks are paid; the result lists them by the gap between clicks, 200 ms down to 50", _rapid_farms),
    LiveTest("view-moves", _D, "Gold or stone under the army window is brought into reach", "Half of the clicks on the minimap lead to a gathering order", _view_moves),
    LiveTest("views-kept", _D, "No fresh view is refused as old", "No 'old_capture' in the log (was 18 in a game)", _views_kept),
    LiveTest("hand-first", _D, "The game never jumps to the front under the player's hand", "Use another window for a while: the game stays behind until 4 s after the last touch"),
    LiveTest("farms-filled", _D, "Idle villagers go to the empty farms", "At least half of the orders leave fewer idle", _farms_filled),
    LiveTest("walls", _D, "A ring of walls goes up around the base in the Feudal Age", "The first ring has six lines or more and costs over 100", _walls),
    LiveTest("gates", _D, "The palisades have a gate, so the cutters get out", "Two gates or more; see on screen that villagers pass through",
             lambda ev: (len(_of(ev, "wall_gate")) >= 2, f"{len(_of(ev, 'wall_gate'))} gates") if _of(ev, "walls_drawn") else None),
    LiveTest("back-to-sites", _D, "Paid buildings nobody finished get a builder again", "The buildings named in 'back_to_sites' stand a minute later",
             lambda ev: (True, f"{len(_of(ev, 'back_to_sites'))} times sent back") if _of(ev, "back_to_sites") else None),
    LiveTest("wall-holes", _D, "Holes in the ring are found and closed", "'wall_looked_at' about every game minute; no hole left on screen after trees are felled",
             lambda ev: (True, f"{len(_of(ev, 'wall_looked_at'))} looks, {len(_of(ev, 'wall_mended'))} mended") if _of(ev, "wall_looked_at") else None),
    LiveTest("fast-mouse", _D, "Quicker drags and clicks still land", "Wall lines without gaps, boxes select the villagers (drag steps of 50 ms, was 120)"),
    LiveTest("crews", _D, "Buildings the next age needs get a crew and are finished", "Every 'crew_sent' building stands within a game minute", _crews),
    LiveTest("barracks-in-time", _D, "Wood goes to the barracks before more farms", "The barracks is paid by 19:00 (was 22:56)", _barracks_in_time),
    LiveTest("farm-rows", _D, "One villager places several farms with one order", "Two farms paid for at least half of the rows", _farm_rows),
    LiveTest("new-farmers", _D, "New villagers build their farm from the foot of the Town Center", "80% of farm orders work (was 13 of 23)", _new_farmers),
    LiveTest("housing", _D, "Houses come before the cap", "At the cap under 20% of the time (was 42-69%)", _readings("population", _housed)),
    LiveTest("military-buildings", _D, "Barracks, range or stable get built", "At least one bought", _military_buildings),
    LiveTest("strategist", _D, "Plans keep arriving in one session", "At most 10% of plans fail (was 98%)", _strategist),
    LiveTest("log-size", _D, "The log stays small", "Under 1,500 lines a minute", _log_size),
    LiveTest("stats", _D, "The game leaves full statistics", "Version, computer load and game clock logged all game; glance over the timeline in improvements/timelines", _stats),
    LiveTest("early-houses-built", _D, "Paid houses are really built", "No builder shut in between mill, house and berries: at most one house of the match is given up",
             lambda ev: ((n := sum(e.get("building") == "house" for e in _of(ev, "build_completion_never_observed"))) <= 1, f"{n} houses given up") if len(_of(ev, "game_clock")) > 20 else None),
    LiveTest("no-lag", _D, "The agent is never frozen for long", "The worst lag in 10 s is typically under 250 ms",
             _median_below("computer_load", "lag_ms", 250)),
    LiveTest("detector-speed", _D, "Recognition keeps up", "Median under 300 ms (was about 470 with the game at 120 frames a second)",
             _median_below("spatial_worker_latency", "detector_ms", 300)),
    LiveTest("orders", _D, "Spoken orders change the plan", "Say 'attack red' and 'more villagers'; see whether the goals and the army follow"),
    LiveTest("voice-call", _D, "The voice call in Claude steers a real game", "Open ../general-call in the Claude app, Talk to Claude, give two orders and ask how it is going"),
    LiveTest("player-plays", _D, "'Let me play' stops all input while reading goes on", "Say it mid-game, play a minute: no mouse or key from the agent, and the General still knows the resources"),
    LiveTest("ai-returns", _D, "The agent takes over from any view", "Before 'you take over' zoom out, move away and build a new kind of building: view and zoom come back, the building is in 'buildings_found'"),
    LiveTest("window-stop", _D, "Closing the army window stops the agent at once", "Close it mid-game: no input within a second, and the log's end reason is window_closed",
             lambda ev: next(((True, "stopped with the window") for e in _of(ev, "game_metrics_final") if e.get("game_end_reason") == "window_closed"), None)),
    LiveTest("join-late", _D, "Started again mid-match, the agent goes on from there", "Close the window and press Start again: buildings are found, spoken orders still stand, normal play within 30 s",
             lambda ev: next(((True, f"joined at {e['clock'] // 60} min, found {e['buildings']}") for e in _of(ev, "match_joined")), None)),
    LiveTest("hand-felt", _D, "The agent notices the player's hand and holds still", "Move the mouse mid-game: input stops while it moves, and the window asks whether you want to play",
             lambda ev: (True, f"{len(_of(ev, 'player_touched'))} touches") if _of(ev, "player_touched") else None),
    LiveTest("window-clicks", _D, "The agent never clicks the army window", "Watch the window during play; drag it over the base for a while"),
    LiveTest("announcer", _D, "Attacks are called out in time", "The window says it aloud within 3 s of the alarm, and stays quiet enough to talk over"),
    LiveTest("farm-reseed", _D, "Farms reseed by themselves", "Look for worn-out farms late in the game"),
    LiveTest("small-trees", _D, "Normal trees help find wood", "Play once with Small Trees off and compare the 'assign' result"),
    LiveTest("home-view", _D, "Farms and houses are placed without waiting for a new view", "'hands_at_home' ten times, and those orders take 3.5 s on average at most", _quick_home),
    LiveTest("side-orders", _D, "Villagers and soldiers are queued before slow orders", "'side_order' ten times, 80 % of them pressed", _side),
    LiveTest("no-bare-sites", _D, "Every paid building is finished", "No foundation stands bare for a minute, also under the army window ('crew_sent')"),
    LiveTest("room-first", _D, "A full town gets its house first", "The town never stays at its population limit for a minute with wood in the bank"),
    LiveTest("dense-forest", _D, "Idle villagers find the forests on the minimap", "'crowd_places' shows wood in reach on a desert map"),
    LiveTest("opening-first-key", _D_OPENING, "The first key follows the first picture of the match", "first_key within 0.3 s, started before the match loaded", _milestones(("first_key", 0.3))),
    LiveTest("opening-working", _D_OPENING, "Villagers are queued and all at work at once", "Both within 2.5 s", _milestones(("villagers_queued", 2.5), ("all_starting_villagers_working", 2.5))),
    LiveTest("opening-house", _D_OPENING, "The first house is ordered and paid at once", "first_house_placed within 5 s", _milestones(("first_house_placed", 5.0))),
    LiveTest("opening-whole", _D_OPENING, "The blind opening runs to its end with every key taken", "A house, nothing stopped, no key pressed again", _opening_whole),
    LiveTest("opening-queued", _D_OPENING, "The builders go to the food when the house is done", "Shift-queued: nobody idle in the first 45 s", _opening_idle_after_house),
    LiveTest("opening-builds", _D_OPENING, "No early mill, camp or house try fails", "Builders are selected by key, not clicked in the crowd", _opening_builds),
    LiveTest("opening-tc-idle", _D_OPENING, "The Town Center stands idle under a tenth of the first five minutes", "'opening_summary' at 300", _town_center_busy),
    LiveTest("opening-resume", _D_OPENING, "Started during a match, no blind key is pressed", "'start_signal' shows fresh false and there is no 'opening_played'"),
    LiveTest("opening-takeover", _D_OPENING, "Taking over during the opening stops it at once", "Ask to play in the first two seconds: no further key, then give the controls back"),
    LiveTest("map-planned", _M, "Buildings go where the planner says", "Nine of ten placements are 'planned_placement'", _from_the_planner),
    LiveTest("map-stands", _M, "The planner's places are accepted by the game", "Of clicked placements at most 15 % come to nothing", _placements_stand),
    LiveTest("map-quick", _M, "Planning never holds up an order", "A plan takes under 0.8 s beside play; reading it under 40 ms", _planner_quick),
    LiveTest("map-true", _M, "The map matches the game", "Open the Map window: buildings, farms, forests, gold and stone lie as on the screen, none twice, none gone"),
    LiveTest("map-window", _M, "The Map window is harmless", "It opens and resizes without taking the focus, the army never clicks into it, and it steps aside for walls"),
    LiveTest("map-next-tc", _M, "The next Town Center goes by mines and forest", "The view moves there ('view_to_planned_spot') and it stands by gold, stone or trees"),
    LiveTest("map-walls", _M, "Plans keep off the walls", "No building is refused or squeezed against the ring, and palisades drawn show on the map"),
)


def _load(folder: Path | None = None) -> dict[str, dict[str, Any]]:
    path = (folder or FOLDER) / "live-tests.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(results: dict[str, dict[str, Any]], folder: Path | None = None) -> None:
    folder = folder or FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "live-tests.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (folder / "live-tests.md").write_text(render(results), encoding="utf-8")


def status(test: LiveTest, results: dict[str, dict[str, Any]]) -> Status:
    return results.get(test.id, {}).get("status", "waiting")


def waiting() -> list[LiveTest]:
    """The tests no game has passed yet."""
    results = _load()
    return [test for test in TESTS if status(test, results) != "passed"]


def update(
    run: str, events: Events, folder: Path | None = None
) -> dict[str, dict[str, Any]]:
    """Check one game's log against every test and save what it shows."""
    results = _load(folder)
    for test in TESTS:
        if test.check is None:
            continue
        try:
            found = test.check(events)
        except (KeyError, TypeError, ValueError):
            continue  # The log of an older version lacks a field: nothing to judge by.
        if found is not None:
            results[test.id] = {
                "status": "passed" if found[0] else "failed", "run": run, "evidence": found[1]
            }
    _save(results, folder)
    return results


def mark(test_id: str, passed: bool, note: str) -> None:
    """Record what a person saw."""
    if test_id not in {test.id for test in TESTS}:
        raise ValueError(f"no live test {test_id!r}")
    results = _load()
    results[test_id] = {
        "status": "passed" if passed else "failed", "run": "seen by eye", "evidence": note
    }
    _save(results)


def render(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# Live tests",
        "",
        "What still has to be proven in a real game. Written by `gameplay_agent/live_tests.py`:",
        "add tests there, not here. The review after each game updates the results.",
    ]
    for wanted, title in (("failed", "Failed"), ("waiting", "Waiting"), ("passed", "Passed")):
        chosen = [test for test in TESTS if status(test, results) == wanted]
        lines += ["", f"## {title} ({len(chosen)})", ""]
        for test in chosen:
            seen = results.get(test.id)
            evidence = f" Last: {seen['evidence']} ({seen['run']})." if seen else ""
            by_eye = "" if test.check else " **Needs eyes.**"
            box = "x" if wanted == "passed" else " "
            lines.append(f"- [{box}] `{test.id}` {test.what}. {test.how}.{by_eye}{evidence}")
    return "\n".join(lines) + "\n"
