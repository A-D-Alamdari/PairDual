#!/usr/bin/env python3
"""Degree-preserving null test for overlap in the positive pair graph.

The experiment retains the edge count, degree sequence, and complete multiset
of certified weights, but randomizes which endpoints are joined using valid
double-edge swaps.  Comparing exact EWMVC retention before and after rewiring
tests whether the observed placement of overlapping constraints matters beyond
the amount of pair evidence alone.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual.bound import compute_bound  # noqa: E402
from pairdual.cover import ewmvc_bound  # noqa: E402
from pairdual.filter import candidate_pairs  # noqa: E402
from scripts._harness import load_instance  # noqa: E402


CONFIGS = [
    ("den312d", 244),
    ("empty-32-32", 225),
    ("maze-32-32-2", 67),
    ("random-32-32-20", 180),
    ("room-32-32-4", 102),
    ("warehouse-10-20-10-2-1", 285),
]
FIELDS = [
    "map", "k", "scenario", "replicate", "n_edges", "sum_weight",
    "observed_cover", "observed_eta", "null_cover", "null_eta",
    "eta_difference", "successful_swaps", "null_method",
]


def seed_for(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def rewire(edges: list[tuple[int, int, int]], rng: random.Random,
           target_factor: int = 10) -> tuple[list[tuple[int, int, int]], int]:
    """Apply simple-graph double-edge swaps while weights follow their edges."""
    out = [(int(w), min(int(u), int(v)), max(int(u), int(v))) for w, u, v in edges]
    occupied = {(u, v) for _w, u, v in out}
    if len(out) < 2:
        return out, 0
    target = target_factor * len(out)
    successes = 0
    for _ in range(max(100, 30 * target)):
        if successes >= target:
            break
        i, j = rng.sample(range(len(out)), 2)
        w1, a, b = out[i]
        w2, c, d = out[j]
        if rng.random() < .5:
            a, b = b, a
        if rng.random() < .5:
            c, d = d, c
        p = tuple(sorted((a, d)))
        q = tuple(sorted((c, b)))
        old_p = tuple(sorted((a, b)))
        old_q = tuple(sorted((c, d)))
        if p[0] == p[1] or q[0] == q[1] or p == q:
            continue
        remaining = occupied - {old_p, old_q}
        if p in remaining or q in remaining:
            continue
        occupied.discard(old_p)
        occupied.discard(old_q)
        occupied.add(p)
        occupied.add(q)
        out[i] = (w1, p[0], p[1])
        out[j] = (w2, q[0], q[1])
        successes += 1
    return out, successes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/overlap_null.csv")
    ap.add_argument("--scenarios", type=int, default=3)
    ap.add_argument("--replicates", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    jobs = [(m, k, s) for m, k in CONFIGS for s in range(1, args.scenarios + 1)]
    if args.limit is not None:
        jobs = jobs[:args.limit]
    done = set()
    path = Path(args.out)
    if path.exists():
        with path.open(newline="") as fh:
            done = {(r["map"], int(r["k"]), int(r["scenario"]), int(r["replicate"]))
                    for r in csv.DictReader(fh)}
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for number, (map_name, k, scenario) in enumerate(jobs, 1):
            missing = [rep for rep in range(args.replicates)
                       if (map_name, k, scenario, rep) not in done]
            if not missing:
                continue
            job = {"map": map_name, "k": k, "scenario": scenario,
                   "scen_family": "random"}
            grid, dist, _starts, _goals, paths = load_instance(job)
            pairs = candidate_pairs(grid, paths, dt=8, dx=4)
            result = compute_bound(grid, dist, paths, pairs, node_limit=2000,
                                   processes=1, cover_nodes=100000,
                                   use_beta2=False, use_beta3=False)
            total = sum(w for w, _u, _v in result.edges)
            if total <= 0:
                continue
            observed_cover, observed_method = ewmvc_bound(result.edges,
                                                          node_limit=100000)
            if observed_method != "bnb_exhausted":
                raise RuntimeError(f"observed cover not exact: {observed_method}")
            for rep in missing:
                null_edges, swaps = rewire(
                    result.edges, random.Random(seed_for(map_name, k, scenario, rep)))
                null_cover, method = ewmvc_bound(null_edges, node_limit=100000)
                if method != "bnb_exhausted":
                    raise RuntimeError(f"null cover not exact: {method}")
                writer.writerow({
                    "map": map_name, "k": k, "scenario": scenario,
                    "replicate": rep, "n_edges": len(result.edges),
                    "sum_weight": total, "observed_cover": observed_cover,
                    "observed_eta": observed_cover / total,
                    "null_cover": null_cover, "null_eta": null_cover / total,
                    "eta_difference": observed_cover / total - null_cover / total,
                    "successful_swaps": swaps, "null_method": method,
                })
                done.add((map_name, k, scenario, rep))
            fh.flush()
            print(f"[{number}/{len(jobs)}] {map_name} k={k} s={scenario}: "
                  f"eta={observed_cover/total:.3f}, edges={len(result.edges)}",
                  flush=True)


if __name__ == "__main__":
    main()
