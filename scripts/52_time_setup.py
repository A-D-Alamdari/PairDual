#!/usr/bin/env python3
"""Time the setup that Algorithm 1 line 1 performs but the timed runner
(`45_run_pairdual_anytime.py`) leaves off its clock.

`load_instance` builds the distance tables and one shortest path per agent
before the runner starts `t0`, and serves the tables from a disk cache.  This
script recomputes both without the cache, one instance at a time, on the 215
instances of `results/pairdual_anytime_e2_v2.csv`, so the text can state how
much time the reported L(b) leaves out.  Run it alone: a concurrent campaign
distorts the timings.
"""
from __future__ import annotations

import csv
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from _harness import get_grid  # noqa: E402
from pairdual.bench import load_scen, make_instance  # noqa: E402
from pairdual.sic import compute_distances, shortest_paths  # noqa: E402

SOURCE = os.path.join(ROOT, "results", "pairdual_anytime_e2_v2.csv")
OUT = os.path.join(ROOT, "results", "pairdual_setup_seconds.csv")


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else OUT
    with open(SOURCE, newline="") as fh:
        jobs = sorted({(r["map"], int(r["k"]), int(r["scenario"]))
                       for r in csv.DictReader(fh)})
    times = []
    with open(out_path, "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["map", "k", "scenario", "setup_seconds"])
        for m, k, s in jobs:
            grid = get_grid(m)
            starts, goals = make_instance(grid, load_scen(m, s), k)
            t = time.perf_counter()
            dist = compute_distances(grid, starts, goals)
            shortest_paths(grid, dist)
            dt = time.perf_counter() - t
            times.append(dt)
            out.writerow([m, k, s, f"{dt:.6f}"])
    print(len(times), "median", round(statistics.median(times), 3),
          "max", round(max(times), 3))


if __name__ == "__main__":
    main()
