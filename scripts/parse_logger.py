#!/usr/bin/env python3
"""Quick parser for LibSignal per-episode BRF logger files.
Extract summary metrics for each finished episode and optional test steps.

Usage:
  python scripts/parse_logger.py path/to/BRF.log --out metrics.csv

Output CSV columns:
 episode,travel_time,reward,queue,delay,throughput

It scans lines starting with one of:
  step: (ignored unless end-of-episode context needed)
  episode:X/total, real avg travel time:V
  Test step:K/.., travel time :V, rewards:R, queue:Q, delay:D, throughput:T

Episode reward/queue etc are taken from the immediately preceding 'step:3600/3600,...' line for that episode.
"""
from __future__ import annotations
import re
import csv
import argparse
from pathlib import Path

EPISODE_LINE = re.compile(r"^episode:(?P<idx>\d+)/(?:\d+), real avg travel time:(?P<travel>[0-9.]+)")
# Accept any terminal step line where current step equals total step
STEP_SUM_LINE = re.compile(r"^step:(?P<cur>\d+?)/(?P<tot>\d+), q_loss:[^,]*, rewards:(?P<reward>-?[0-9.]+), queue:(?P<queue>[0-9.]+), delay:(?P<delay>[0-9.]+), throughput:(?P<throughput>[0-9.]+)")
TEST_LINE = re.compile(r"^Test step:(?P<testidx>\d+)/\d+, travel time :(?P<travel>[0-9.]+), rewards:(?P<reward>-?[0-9.]+), queue:(?P<queue>[0-9.]+), delay:(?P<delay>[0-9.]+), throughput:(?P<throughput>[0-9.]+)")


def parse_log(path: Path):
    episodes = []  # list of dict
    pending_sum = None
    tests = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m_step = STEP_SUM_LINE.match(line)
            if m_step:
                gd = m_step.groupdict()
                if gd['cur'] == gd['tot']:
                    pending_sum = {k: float(v) for k, v in gd.items() if k not in ('cur','tot')}
                continue
            m_ep = EPISODE_LINE.match(line)
            if m_ep and pending_sum is not None:
                d = pending_sum.copy()
                d["episode"] = int(m_ep.group("idx"))
                d["travel_time"] = float(m_ep.group("travel"))
                episodes.append(d)
                pending_sum = None
                continue
            m_test = TEST_LINE.match(line)
            if m_test:
                tests.append({k: float(v) if k!="testidx" else int(v) for k,v in m_test.groupdict().items()})
    return episodes, tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path, help="BRF log file path")
    ap.add_argument("--out", type=Path, default=None, help="Output CSV for episodes")
    ap.add_argument("--out-tests", type=Path, default=None, help="Optional CSV for test steps")
    args = ap.parse_args()

    episodes, tests = parse_log(args.log)
    if not episodes:
        print("No episodes parsed", flush=True)
    else:
        print(f"Parsed {len(episodes)} episodes")
    fieldnames = ["episode", "travel_time", "reward", "queue", "delay", "throughput"]
    if args.out:
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in episodes:
                w.writerow({k: r.get(k, "") for k in fieldnames})
        print(f"Episode metrics written: {args.out}")
    if args.out_tests and tests:
        test_fields = ["testidx", "travel", "reward", "queue", "delay", "throughput"]
        with args.out_tests.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=test_fields)
            w.writeheader()
            for r in tests:
                w.writerow({k: r.get(k, "") for k in test_fields})
        print(f"Test step metrics written: {args.out_tests}")

if __name__ == "__main__":
    main()
