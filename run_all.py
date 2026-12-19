"""Run the whole pipeline in order:   python run_all.py   [--from STEP]

ingest -> preprocess -> aggregate -> time_stats -> ml_surges -> ml_anomaly -> ml_explain -> ml_forecast
Each step is a separate `python -m src.<step>` process (same as running them by hand); the run stops at the first
failure. --from skips the earlier steps, e.g. `python run_all.py --from ml_surges` when the Parquet tables exist.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time

STEPS = ["ingest", "preprocess", "aggregate", "time_stats", "ml_surges", "ml_anomaly", "ml_explain", "ml_forecast"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STEPS, default=STEPS[0])
    a = ap.parse_args()
    t0, times = time.time(), {}
    for step in STEPS[STEPS.index(a.start):]:
        if importlib.util.find_spec(f"src.{step}") is None:
            print(f"== {step}: not written yet, skipped", flush=True)
            continue
        print(f"== {step}", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, "-m", f"src.{step}"])
        times[step] = time.time() - t
        if r.returncode:
            sys.exit(f"step {step} failed (exit {r.returncode})")
    print("\n" + "\n".join(f"{k:12s} {v:7.0f} s" for k, v in times.items()) + f"\n{'total':12s} {time.time() - t0:7.0f} s")


if __name__ == "__main__":
    main()
