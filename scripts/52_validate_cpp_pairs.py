#!/usr/bin/env python3
"""Check the C++ two-agent search against the Python one, pair by pair.

    python3 scripts/52_validate_cpp_pairs.py --instances 8

The C++ build exists to separate the cost of the bound from the cost of the
language it was written in.  That separation is only worth reporting if the two
implementations agree, and agreeing on the optimum is not enough: when a pair
hits the node limit the reported value is the minimum over the OPEN list, which
depends on the order nodes were expanded in.  So all three outputs are compared
-- bound, status and expansion count -- and one disagreement fails the run.

The timing is measured on the same pairs in the same process, Python first, so
neither implementation gets a warm cache the other did not.

SERIAL: this measures wall time and must have the machine to itself.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import load_instance, primal_lock  # noqa: E402

from pairdual import twoagent, twoagent_cpp  # noqa: E402
from pairdual.filter import candidate_pairs  # noqa: E402

FIELDS = ["map", "k", "scenario", "n_pairs", "n_agree", "n_disagree",
          "python_seconds", "cpp_seconds", "speedup",
          "n_optimal", "n_limit", "expansions"]


def one(job, node_limit, max_pairs):
    grid, dist, starts, goals, paths = load_instance(job)
    pairs = candidate_pairs(grid, paths, dt=8, dx=4)
    # Pairs whose fixed paths do not collide are settled at zero without any
    # search (bound.py), so they exercise neither implementation.
    pairs = [(i, j) for i, j in pairs
             if twoagent._conflicts(paths[i], paths[j])[0] is not None]
    if max_pairs and len(pairs) > max_pairs:
        step = len(pairs) / max_pairs
        pairs = [pairs[int(x * step)] for x in range(max_pairs)]
    d = dist.d
    hcache: dict[int, list] = {}

    def h(i):
        got = hcache.get(i)
        if got is None:
            got = dist.h(i).tolist()
            hcache[i] = got
        return got

    args = [(grid.nbr_list, grid.n, starts[i], goals[i], h(i),
             starts[j], goals[j], h(j), node_limit, paths[i], paths[j])
            for i, j in pairs]

    t0 = time.perf_counter()
    py = [twoagent.solve_pair(*a) for a in args]
    py_secs = time.perf_counter() - t0

    t0 = time.perf_counter()
    cc = [twoagent_cpp.solve_pair(*a) for a in args]
    cpp_secs = time.perf_counter() - t0

    bad = [(pairs[n], p, c) for n, (p, c) in enumerate(zip(py, cc)) if p != c]
    return {
        "map": job["map"], "k": job["k"], "scenario": job["scenario"],
        "n_pairs": len(pairs), "n_agree": len(pairs) - len(bad),
        "n_disagree": len(bad),
        "python_seconds": round(py_secs, 4), "cpp_seconds": round(cpp_secs, 4),
        "speedup": round(py_secs / cpp_secs, 2) if cpp_secs > 0 else "",
        "n_optimal": sum(1 for b, s, _e in py if s == twoagent.OPTIMAL),
        "n_limit": sum(1 for b, s, _e in py if s == twoagent.LIMIT),
        "expansions": sum(e for _b, _s, e in py),
    }, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/cpp_pair_validation.csv")
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--max-pairs", type=int, default=400)
    ap.add_argument("--configs", nargs="*", default=[
        "den312d:86", "den312d:342", "empty-32-32:154", "maze-32-32-2:67",
        "random-32-32-20:180", "room-32-32-4:102",
        "warehouse-10-20-10-2-1:285", "warehouse-10-20-10-2-1:570"])
    ap.add_argument("--scenarios", type=int, default=1)
    args = ap.parse_args()

    if not twoagent_cpp.available():
        raise SystemExit(
            "the C++ two-agent library is not built:\n"
            "  g++ -O3 -DNDEBUG -march=native -shared -fPIC "
            "src_cpp/twoagent.cpp -o build/libtwoagent.so")

    primal_lock()
    rows, failures = [], []
    for spec in args.configs:
        m, k = spec.rsplit(":", 1)
        for scen in range(1, args.scenarios + 1):
            job = {"map": m, "k": int(k), "scenario": scen,
                   "scen_family": "random"}
            row, bad = one(job, args.node_limit, args.max_pairs)
            rows.append(row)
            failures.extend((job, b) for b in bad)
            print(f"  {m:22s} k={k:>5} s={scen}  pairs={row['n_pairs']:>4} "
                  f"agree={row['n_agree']:>4} differ={row['n_disagree']:>3}  "
                  f"python {row['python_seconds']:>8.2f}s  "
                  f"cpp {row['cpp_seconds']:>7.2f}s  "
                  f"speedup {row['speedup']}x", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    pairs = sum(r["n_pairs"] for r in rows)
    differ = sum(r["n_disagree"] for r in rows)
    py = sum(r["python_seconds"] for r in rows)
    cpp = sum(r["cpp_seconds"] for r in rows)
    per = [r["python_seconds"] / r["cpp_seconds"] for r in rows
           if r["cpp_seconds"] > 0]
    print(f"\n{pairs} pairs over {len(rows)} instances; {differ} disagreements")
    print(f"python {py:.1f}s   cpp {cpp:.1f}s   "
          f"pooled speedup {py / cpp:.1f}x   "
          f"per-instance median {np.median(per):.1f}x "
          f"(min {min(per):.1f}x, max {max(per):.1f}x)")
    if failures:
        for job, (pair, p, c) in failures[:10]:
            print(f"  MISMATCH {job['map']} k={job['k']} pair {pair}: "
                  f"python {p} != cpp {c}")
        raise SystemExit(f"{differ} pair(s) disagree; the port is not faithful")
    print("every pair agrees on bound, status and expansion count.")


if __name__ == "__main__":
    main()
