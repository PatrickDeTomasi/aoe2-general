"""Pick the cheapest Claude model that plans as well as the best one.

Replays real requests the agent logged (logs/claude_calls.jsonl, written by the
claude_cli wire) through `claude -p` on each candidate model, on the Claude
subscription (API-key env vars are stripped, exactly as the wire does). For every
model it reports the server-side latency, the wall time, the tokens, the
API-equivalent cost the CLI reports (a proxy for how much subscription quota a call
uses), whether the reply fits the schema, and how closely its decisions match the
reference model's on the same request. It then recommends a model per role.

    uv run --no-sync --package gameplay-agent python scripts/bench_models.py
    ... --models claude-haiku-5-5,claude-sonnet-5-5 --kind structured --n 6
    ... --kind tool_turn --n 4 --ref claude-opus-5-5 --effort medium

`structured` requests are the strategist (goals + allocation); `tool_turn`
requests are the executor. Each request costs one call per model, so keep --n small.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRIP = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
         "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX")


def claude_exe() -> str:
    # The same CLI the agent uses: the newest on the machine (old CLIs map aliases to
    # retired models and reject current IDs).
    from gameplay_agent.providers.wire_claude_cli import _claude

    return _claude()


EFFORT = ""


def run_call(model: str, rec: dict, timeout: float) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in STRIP}
    args = [claude_exe(), "-p", "--model", model, "--tools", "", "--no-session-persistence",
            "--strict-mcp-config", "--setting-sources", "", "--output-format", "json",
            *(["--effort", EFFORT] if EFFORT else []), "--system-prompt", rec["system"]]
    if rec.get("schema"):
        args += ["--json-schema", json.dumps(rec["schema"], separators=(",", ":"))]
    cwd = ROOT / "logs" / "claude-cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        proc = subprocess.run(args, input=rec["prompt"].encode("utf-8"), capture_output=True,
                              timeout=timeout, cwd=cwd, env=env)
    except subprocess.TimeoutExpired:
        return {"model": model, "id": rec["id"], "error": "timeout", "wall_s": timeout}
    wall = time.time() - t0
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"model": model, "id": rec["id"], "wall_s": wall,
                "error": (proc.stderr or proc.stdout).decode(errors="replace")[:300]}
    reply = out.get("structured_output")
    if reply is None:
        try:
            reply = json.loads(str(out.get("result", "")).strip().strip("`").removeprefix("json"))
        except json.JSONDecodeError:
            reply = None
    usage = out.get("usage") or {}
    return {
        "model": model, "id": rec["id"], "kind": rec["kind"], "wall_s": round(wall, 2),
        "api_s": round((out.get("duration_api_ms") or 0) / 1000, 2),
        "cost_usd": out.get("total_cost_usd"),
        "in_tok": (usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                   + usage.get("cache_read_input_tokens", 0)),
        "out_tok": usage.get("output_tokens", 0),
        "error": str(out.get("result"))[:300] if out.get("is_error") else None,
        "reply": reply,
    }


# -- decision comparison -----------------------------------------------------

# Goals on these metrics name a thing ("farm", "Castle Age", "knight", "red"), so the
# target is the decision. On the others the target is a number, and "villagers 15"
# vs "villagers 16" is the same decision: compare the metric alone.
_NAMED = {"building", "research", "age", "unit", "enemy"}


def _goals(reply: object) -> list[tuple[str, str, int]]:
    if not isinstance(reply, dict):
        return []
    out = []
    for g in reply.get("goals") or []:
        if not isinstance(g, dict):
            continue
        metric = str(g.get("metric", "")).lower()
        target = str(g.get("target", "")).lower().strip().replace(" age", "").replace(" ", "_")
        out.append((metric, target if metric in _NAMED else "", int(g.get("priority", 0) or 0)))
    return out


def _calls(reply: object) -> list[str]:
    if not isinstance(reply, dict):
        return []
    return [str(c.get("name")) for c in reply.get("tool_calls") or [] if isinstance(c, dict)]


def valid(rec: dict, reply: object) -> bool:
    if not isinstance(reply, dict):
        return False
    required = (rec.get("schema") or {}).get("required") or []
    return all(k in reply for k in required)


def agreement(kind: str, a: object, b: object) -> tuple[float, float]:
    """(set overlap 0-1, top decision matches 0/1) between two replies."""
    if kind == "tool_turn":
        sa, sb = _calls(a), _calls(b)
        top = float(bool(sa) and bool(sb) and sa[0] == sb[0]) if (sa or sb) else 1.0
    else:
        ga, gb = _goals(a), _goals(b)
        sa = [(m, t) for m, t, _ in ga]
        sb = [(m, t) for m, t, _ in gb]
        top_a = max(ga, key=lambda g: g[2])[:2] if ga else None
        top_b = max(gb, key=lambda g: g[2])[:2] if gb else None
        top = float(top_a is not None and top_a == top_b)
    union = set(sa) | set(sb)
    return (len(set(sa) & set(sb)) / len(union) if union else 1.0), top


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=str(ROOT / "logs" / "claude_calls.jsonl"))
    ap.add_argument("--models", default="claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5",
                    help="cheapest first; full IDs (an old CLI maps aliases to old models)")
    ap.add_argument("--effort", default="low", help="--effort for every call ('' = CLI default)")
    ap.add_argument("--ref", default="", help="reference model (default: the last of --models)")
    ap.add_argument("--kind", choices=["structured", "tool_turn"], default="structured")
    ap.add_argument("--n", type=int, default=6, help="requests to replay (the most recent)")
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--min-top", type=float, default=0.6, help="top-decision agreement needed")
    ap.add_argument("--min-overlap", type=float, default=0.35, help="goal/tool overlap needed")
    args = ap.parse_args()
    global EFFORT
    EFFORT = args.effort

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    ref = args.ref or models[-1]
    if ref not in models:
        models.append(ref)
    recs = [json.loads(line) for line in Path(args.log).read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = [r for r in recs if r.get("kind") == args.kind and r.get("role") != "test" and r.get("prompt")]
    # Keep distinct situations: the same prompt replayed twice teaches nothing.
    seen, pick = set(), []
    for r in reversed(recs):
        key = r["prompt"][:400]
        if key not in seen:
            seen.add(key)
            pick.append(r)
        if len(pick) >= args.n:
            break
    if not pick:
        print(f"no logged {args.kind} requests in {args.log}; play a game with AOE2_LLM_WIRE=claude_cli first")
        return 1
    print(f"replaying {len(pick)} {args.kind} requests on {models} (reference {ref}) ...", flush=True)

    jobs = [(m, r) for r in pick for m in models]
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        results = list(pool.map(lambda job: run_call(job[0], job[1], args.timeout), jobs))

    out_dir = ROOT / "logs" / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.kind}.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for res in results:
            fh.write(json.dumps(res) + "\n")

    by_id = {(res["model"], res["id"]): res for res in results}
    rows = []
    for m in models:
        mine = [by_id[(m, r["id"])] for r in pick]
        ok = [x for x in mine if not x.get("error")]
        overl, tops = [], []
        for r in pick:
            a, b = by_id[(m, r["id"])], by_id[(ref, r["id"])]
            if a.get("error") or b.get("error"):
                continue
            o, t = agreement(args.kind, a["reply"], b["reply"])
            overl.append(o)
            tops.append(t)
        med = lambda xs: round(statistics.median(xs), 2) if xs else float("nan")  # noqa: E731
        mean = lambda xs: round(statistics.fmean(xs), 4) if xs else float("nan")  # noqa: E731
        rows.append({
            "model": m,
            "valid": sum(valid(r, by_id[(m, r["id"])].get("reply")) for r in pick) / len(pick),
            "errors": len(mine) - len(ok),
            "api_s": med([x["api_s"] for x in ok]),
            "wall_s": med([x["wall_s"] for x in ok]),
            "out_tok": med([x["out_tok"] for x in ok]),
            "cost": mean([x["cost_usd"] or 0 for x in ok]),
            "overlap": mean(overl) if m != ref else 1.0,
            "top": mean(tops) if m != ref else 1.0,
        })

    print(f"\n{'model':<18} {'valid':>6} {'err':>4} {'api_s':>6} {'wall_s':>7} {'out_tok':>8} "
          f"{'$/call':>8} {'overlap':>8} {'top':>5}")
    for row in rows:
        print(f"{row['model']:<18} {row['valid']:>6.0%} {row['errors']:>4} {row['api_s']:>6} "
              f"{row['wall_s']:>7} {row['out_tok']:>8} {row['cost']:>8} {row['overlap']:>8} {row['top']:>5}")

    good = [row for row in rows if row["valid"] == 1.0 and row["errors"] == 0
            and row["top"] >= args.min_top and row["overlap"] >= args.min_overlap]
    pickrow = min(good, key=lambda row: (row["cost"], row["api_s"])) if good else None
    env = "AOE2_STRATEGIST_MODEL" if args.kind == "structured" else "AOE2_MODEL"
    print(f"\nraw results: {out_path}")
    if pickrow:
        print(f"recommend: {env}={pickrow['model']}  (cheapest model agreeing with {ref}: "
              f"top {pickrow['top']:.0%}, overlap {pickrow['overlap']:.0%}, api {pickrow['api_s']}s)")
    else:
        print(f"recommend: {env}={ref}  (no cheaper model met the agreement bar)")
    print("note: $/call is the API-equivalent price the CLI reports; on the subscription it is a"
          " proxy for quota used, nothing is billed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
