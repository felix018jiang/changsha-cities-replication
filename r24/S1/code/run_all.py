"""Run from an extracted copy. Replaces only derived CSVs in that copy.
Default sequential run, or run the independent job groups separately.
"""

import argparse
from pathlib import Path
import subprocess
import sys
import time

GROUPS = {
    "primary": [
        "simulation 720",
        "equity 720",
        "reopen 720",
        "independent",
        "geography 720",
        "leaveout 720",
    ],
    "pooled": [
        "simulation pooled",
        "equity pooled",
        "reopen pooled",
        "geography pooled",
        "leaveout pooled",
    ],
    "alternatives": [
        "describe",
        "simulation stations",
        "geography stations",
        "equity stations",
        "reopen stations",
        "simulation objectives",
        "simulation budgets",
        "simulation 630",
        "simulation 540",
        "sitting",
    ],
    "sensitivity": ["standards", "sensitivity", "equal_cap"],
    "grid": ["grids"],
    "reserve": ["first_places", "sequential", "commissioning", "revisions", "repair"],
    "joint": [
        "joint",
        "check_joint",
        "stress",
        "matched",
        "extensions",
        "continuity",
        "transitions",
        "refusals",
    ],
}


def run(group):
    folder = Path(__file__).resolve().parent
    for task in GROUPS[group]:
        script, *options = task.split()
        start = time.monotonic()
        print("Starting", task, flush=True)
        subprocess.run([sys.executable, "-u", str(folder / (script + ".py")), *options], check=True)
        print("Completed", task, "in", round(time.monotonic() - start, 2), "seconds", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=list(GROUPS))
    args = p.parse_args()
    for group in [args.group] if args.group else GROUPS:
        run(group)
