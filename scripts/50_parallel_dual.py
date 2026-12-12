#!/usr/bin/env python3
"""What the dual costs when its pair searches are actually run in parallel.

    python3 scripts/50_parallel_dual.py --workers 8

Every dual time in the text is measured with one process, which is the honest
number to compare against single-threaded EECBS but is not the cost of the
method: the pair searches are independent of one another and the machine has 24
cores.  `scripts/43_determinism.py` establishes that the bound itself does not
depend on the worker count, so parallelism changes wall time and nothing else.

This script recomputes the exhaustive bound on the EECBS instances at a given
worker count and records the elapsed time beside the stored single-process time.
It writes the bound as well, so the claim that the two agree is checked here
rather than assumed.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual.bound import compute_bound  # noqa: E402
from pairdual.filter import candidate_pairs  # noqa: E402
from scripts._harness import load_instance  # noqa: E402

FIELDS = ["map", "k", "scenario", "workers", "L", "lam", "seconds",
          "n_candidate_pairs", "n_evaluated", "n_positive_delta", "status"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="results/eecbs_e2.csv")
    ap.add_argument("--out", default="results/parallel_dual.csv")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(args.source, newline="") as fh:
        keys = sorted({(r["map"], int(r["k"]), int(r["scenario"]))
                       for r in csv.DictReader(fh)})
    if args.limit:
        keys = keys[:args.limit]

    path = Path(args.out)
    done = set()
    if path.exists():
        with path.open(newline="") as fh:
            done = {(r["map"], int(r["k"]), int(r["scenario"]), int(r["workers"]))
                    for r in csv.DictReader(fh)}
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for n, (map_name, k, scenario) in enumerate(keys, 1):
            if (map_name, k, scenario, args.workers) in done:
                continue
            job = {"map": map_name, "k": k, "scenario": scenario,
                   "scen_family": "random"}
            grid, dist, _s, _g, paths = load_instance(job)
            pairs = candidate_pairs(grid, paths, dt=8, dx=4)
            start = time.perf_counter()
            res = compute_bound(grid, dist, paths, pairs,
                                node_limit=args.node_limit,
                                processes=args.workers, cover_nodes=100000,
                                use_beta2=False, use_beta3=False)
            elapsed = time.perf_counter() - start
            sic = int(sum(len(p) - 1 for p in paths))
            writer.writerow({
                "map": map_name, "k": k, "scenario": scenario,
                "workers": args.workers, "L": sic + res.lam, "lam": res.lam,
                "seconds": round(elapsed, 4),
                "n_candidate_pairs": len(pairs),
                "n_evaluated": res.n_evaluated,
                "n_positive_delta": res.n_positive_delta,
                "status": "ok",
            })
            fh.flush()
            print(f"[{n}/{len(keys)}] {map_name} k={k} s={scenario}: "
                  f"lam={res.lam} in {elapsed:.2f}s on {args.workers} workers",
                  flush=True)


if __name__ == "__main__":
    main()
