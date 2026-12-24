"""Review a finished run (the agent does this itself when it stops normally).

    uv run --no-sync --package gameplay-agent python scripts/review_game.py [run.jsonl]
    ... --numbers     only print the measurements, no model call
    ... --rebuild     measure every log again: history.csv and all timelines, no model call

Without a file it takes the newest run in logs/runs.
"""

import argparse
import json
from pathlib import Path

from gameplay_agent.game_review import ROOT, measure, rebuild, review

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", nargs="?", type=Path)
parser.add_argument("--numbers", action="store_true")
parser.add_argument("--rebuild", action="store_true")
args = parser.parse_args()
runs = sorted((ROOT / "logs" / "runs").glob("*.jsonl"))
if args.rebuild:
    print(f"{rebuild(runs)} games in history.csv")
else:
    run = args.run or runs[-1]
    print(json.dumps(measure(run), indent=1) if args.numbers else review(run))
