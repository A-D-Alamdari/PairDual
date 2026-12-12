#!/usr/bin/env python3
"""Time-matched PairDual snapshots on the EECBS comparison instances.

The stored main campaign contains only the exhausted value.  Filtering those
rows by ``seconds_dual <= 60`` selects easy instances and is not a fair
comparison with EECBS at 60 seconds.  This runner evaluates the same candidate
order serially and records the largest admissible value that was *complete* at
each requested wall-clock checkpoint.

The snapshot is always admissible.  Before all candidates finish it is the
retained greedy-matching bound on completed positive pair certificates.  Once
all candidates and deferred retries finish, a completed cover lower bound may
raise it.  Work that straddles a checkpoint is credited only after it returns.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual import bound  # noqa: E402
from pairdual.cover import bnb_bound, greedy_matching_bound  # noqa: E402
from pairdual.filter import candidate_pairs  # noqa: E402
from pairdual.twoagent import LIMIT, UNSOLVABLE, pair_unsolvable  # noqa: E402
from scripts._harness import load_instance  # noqa: E402


FIELDS = [
    "map", "k", "scenario", "checkpoint", "SIC", "L", "lam",
    "n_candidate_pairs", "n_evaluated", "n_positive_delta",
    "n_hit_node_limit", "n_deferred", "n_deferred_raised",
    "filter_seconds", "setup_seconds", "pair_search_seconds",
    "matching_seconds", "cover_seconds", "elapsed", "stage", "status",
]


def _jobs(source: str, scenarios: int | None) -> list[dict]:
    with open(source, newline="") as fh:
        rows = list(csv.DictReader(fh))
    seen = set()
    jobs = []
    for row in rows:
        key = (row["map"], int(row["k"]), int(row["scenario"]))
        if scenarios is not None and key[2] > scenarios:
            continue
        if key in seen:
            continue
        seen.add(key)
        jobs.append({"map": key[0], "k": key[1], "scenario": key[2],
                     "node_limit": 2000, "scen_family": "random"})
    return sorted(jobs, key=lambda j: (j["map"], j["k"], j["scenario"]))


def _record_crossed(
    snapshots: list[dict], checkpoints: list[float], next_idx: int,
    elapsed: float, base: dict, lam: int, stage: str,
) -> int:
    while next_idx < len(checkpoints) and checkpoints[next_idx] <= elapsed:
        snapshots.append({**base, "checkpoint": checkpoints[next_idx],
                          "L": base["SIC"] + lam, "lam": lam,
                          "elapsed": elapsed, "stage": stage, "status": "ok"})
        next_idx += 1
    return next_idx


def one(job: dict, checkpoints: list[float]) -> list[dict]:
    grid, dist, starts, goals, paths = load_instance(job)
    sic = int(dist.sic())
    t0 = time.perf_counter()
    pairs = candidate_pairs(grid, paths, dt=8, dx=4)
    filter_seconds = time.perf_counter() - t0
    t_setup = time.perf_counter()
    bound._install(grid, dist, paths, 2000, 2000)
    setup_seconds = time.perf_counter() - t_setup

    edges: list[tuple[int, int, int]] = []
    edge_index: dict[tuple[int, int], int] = {}
    retained = 0
    n_eval = n_pos = n_limit = n_deferred = n_raised = 0
    pair_search_seconds = matching_seconds = cover_seconds = 0.0
    snapshots: list[dict] = []
    next_idx = 0

    def base() -> dict:
        return {
            "map": job["map"], "k": job["k"], "scenario": job["scenario"],
            "SIC": sic, "n_candidate_pairs": len(pairs),
            "n_evaluated": n_eval, "n_positive_delta": n_pos,
            "n_hit_node_limit": n_limit, "n_deferred": n_deferred,
            "n_deferred_raised": n_raised,
            "filter_seconds": round(filter_seconds, 6),
            "setup_seconds": round(setup_seconds, 6),
            "pair_search_seconds": round(pair_search_seconds, 6),
            "matching_seconds": round(matching_seconds, 6),
            "cover_seconds": round(cover_seconds, 6),
        }

    # Checkpoints crossed by filtering receive SIC; no pair had completed yet.
    next_idx = _record_crossed(snapshots, checkpoints, next_idx,
                               time.perf_counter() - t0, base(), retained,
                               "filter")

    first_pass = []
    for i, j in pairs:
        if next_idx == len(checkpoints):
            break
        before = retained
        t_pair = time.perf_counter()
        result = bound._batch([(i, j)])[0]
        pair_search_seconds += time.perf_counter() - t_pair
        elapsed = time.perf_counter() - t0
        # The result was unavailable at any checkpoint crossed while it ran.
        next_idx = _record_crossed(snapshots, checkpoints, next_idx, elapsed,
                                   base(), before, "pairs")
        i, j, delta, status, _expanded, _conflicted = result
        n_eval += 1
        first_pass.append(result)
        if status == UNSOLVABLE:
            raise bound.Unsolvable(f"two-agent instance ({i},{j}) unsolvable")
        if status == LIMIT:
            if pair_unsolvable(bound._structure(grid), starts[i], goals[i],
                               starts[j], goals[j]):
                raise bound.Unsolvable(f"two-agent instance ({i},{j}) unsolvable")
            n_limit += 1
        if delta > 0:
            edge_index[(i, j)] = len(edges)
            edges.append((int(delta), i, j))
            n_pos += 1
            t_match = time.perf_counter()
            retained = max(retained, greedy_matching_bound(edges))
            matching_seconds += time.perf_counter() - t_match

    all_first_done = n_eval == len(pairs)
    if all_first_done and next_idx < len(checkpoints):
        deferred = [(i, j) for i, j, _d, st, _e, _c in first_pass
                    if st == LIMIT]
        n_deferred = len(deferred)
        bound._W["node_limit"] = 4000
        n_deferred_completed = 0
        try:
            for i, j in deferred:
                if next_idx == len(checkpoints):
                    break
                before = retained
                t_pair = time.perf_counter()
                result = bound._batch([(i, j)])[0]
                pair_search_seconds += time.perf_counter() - t_pair
                elapsed = time.perf_counter() - t0
                next_idx = _record_crossed(
                    snapshots, checkpoints, next_idx, elapsed, base(), before,
                    "deferred")
                _i, _j, delta, status, _expanded, _conflicted = result
                n_deferred_completed += 1
                if status == UNSOLVABLE:
                    raise bound.Unsolvable(
                        f"two-agent instance ({i},{j}) unsolvable on retry")
                if delta <= 0:
                    continue
                idx = edge_index.get((i, j))
                if idx is None:
                    edge_index[(i, j)] = len(edges)
                    edges.append((int(delta), i, j))
                    n_pos += 1
                    n_raised += 1
                elif delta > edges[idx][0]:
                    edges[idx] = (int(delta), i, j)
                    n_raised += 1
                t_match = time.perf_counter()
                retained = max(retained, greedy_matching_bound(edges))
                matching_seconds += time.perf_counter() - t_match
        finally:
            bound._W["node_limit"] = 2000

        all_deferred_done = n_deferred_completed == n_deferred
        if all_deferred_done and next_idx < len(checkpoints):
            before = retained
            remaining = checkpoints[-1] - (time.perf_counter() - t0)
            if remaining > 0:
                t_cover = time.perf_counter()
                cover, _method = bnb_bound(edges, node_limit=100000,
                                           time_limit=remaining)
                cover_seconds += time.perf_counter() - t_cover
                elapsed = time.perf_counter() - t0
                next_idx = _record_crossed(
                    snapshots, checkpoints, next_idx, elapsed, base(), before,
                    "cover")
                if cover is not None and elapsed <= checkpoints[-1]:
                    retained = max(retained, int(cover))

    elapsed = time.perf_counter() - t0
    while next_idx < len(checkpoints):
        snapshots.append({**base(), "checkpoint": checkpoints[next_idx],
                          "L": sic + retained, "lam": retained,
                          "elapsed": elapsed,
                          "stage": "complete" if all_first_done else "pairs",
                          "status": "ok"})
        next_idx += 1
    return snapshots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="results/eecbs_e2.csv")
    ap.add_argument("--out", default="results/pairdual_anytime_e2.csv")
    ap.add_argument("--checkpoints", nargs="+", type=float,
                    default=[1, 5, 10, 30, 60, 150])
    ap.add_argument("--scenarios", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    checkpoints = sorted(set(args.checkpoints))
    jobs = _jobs(args.source, args.scenarios)
    if args.limit is not None:
        jobs = jobs[:args.limit]

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as fh:
            for row in csv.DictReader(fh):
                done.add((row["map"], int(row["k"]), int(row["scenario"]),
                          float(row["checkpoint"])))
    write_header = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
    with open(args.out, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for n, job in enumerate(jobs, 1):
            missing = [c for c in checkpoints
                       if (job["map"], job["k"], job["scenario"], c) not in done]
            if not missing:
                continue
            # Rerun the whole trace if any checkpoint is missing; then append
            # only absent rows so a partially written instance is recoverable.
            rows = one(job, checkpoints)
            for row in rows:
                key = (row["map"], int(row["k"]), int(row["scenario"]),
                       float(row["checkpoint"]))
                if key not in done:
                    writer.writerow(row)
                    done.add(key)
            fh.flush()
            last = rows[-1]
            print(f"[{n}/{len(jobs)}] {job['map']} k={job['k']} "
                  f"s={job['scenario']} L({checkpoints[-1]:g})={last['L']} "
                  f"stage={last['stage']} elapsed={last['elapsed']:.2f}s",
                  flush=True)


if __name__ == "__main__":
    main()
