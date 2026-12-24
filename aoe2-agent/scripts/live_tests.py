"""The list of things to prove in a real game.

    uv run --no-sync --package gameplay-agent python scripts/live_tests.py
    ... --check run.jsonl            check a finished game's log (the review does this itself)
    ... --pass ID "what you saw"     mark a test by eye
    ... --fail ID "what you saw"
"""

import argparse
from pathlib import Path

from gameplay_agent import live_tests
from gameplay_agent.game_review import _events

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--check", type=Path)
parser.add_argument("--pass", dest="passed", nargs=2, metavar=("ID", "NOTE"))
parser.add_argument("--fail", dest="failed", nargs=2, metavar=("ID", "NOTE"))
args = parser.parse_args()
if args.check:
    live_tests.update(args.check.stem, _events(args.check))
for given, good in ((args.passed, True), (args.failed, False)):
    if given:
        live_tests.mark(given[0], good, given[1])
results = live_tests._load()
live_tests._save(results)
print(live_tests.render(results))
