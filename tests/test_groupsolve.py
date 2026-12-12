"""V1g: the |C|-agent CBS must be exactly optimal for |C| = 3 and 4.

Ground truth is the joint-state-space search in pairdual.validate, which shares
no code with the solver under test.  The joint space is |V|^|C|, so the grids
are kept to 6x6.
"""
from __future__ import annotations

import os
import random
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual.bench import grid_from_ascii
from pairdual.groupsolve import solve_group
from pairdual.sic import compute_distances
from pairdual.twoagent import LIMIT, OPTIMAL, solve_pair
from pairdual.validate import optimal_group, optimal_two_agent

STRUCTURED = [
    # corridor with one alcove: swaps are possible but expensive
    ["@@@@@@", "@....@", "@@.@@@", "@@@@@@", "@@@@@@", "@@@@@@"],
    # ring
    ["@@@@@@", "@....@", "@.@@.@", "@.@@.@", "@....@", "@@@@@@"],
    # two rooms joined by a doorway
    ["@@@@@@", "@.@..@", "@.@..@", "@....@", "@.@..@", "@@@@@@"],
    # plus-shaped junction with dead ends
    ["@@@@@@", "@@..@@", "@@..@@", "@....@", "@@..@@", "@@@@@@"],
]


def random_grid(rng, name):
    side = rng.choice([5, 6])
    density = rng.choice([0.0, 0.08, 0.16, 0.24])
    rows = ["".join("@" if rng.random() < density else "." for _ in range(side))
            for _ in range(side)]
    return grid_from_ascii(name, rows)


def sample(rng, grid, k):
    if grid.n < k + 2:
        return None
    for _ in range(30):
        starts = rng.sample(range(grid.n), k)
        goals = rng.sample(range(grid.n), k)
        if any(s == g for s, g in zip(starts, goals)):
            continue
        try:
            return compute_distances(
                grid, np.array(starts, np.int32), np.array(goals, np.int32)
            )
        except ValueError:
            continue
    return None


def cross_check_pairs(rng, n_cases=25):
    """optimal_group must agree with the already-validated optimal_two_agent."""
    done = bad = 0
    while done < n_cases:
        grid = random_grid(rng, "x")
        dist = sample(rng, grid, 2)
        if dist is None:
            continue
        hs = [dist.h(0).tolist(), dist.h(1).tolist()]
        s = [int(v) for v in dist.starts]
        g = [int(v) for v in dist.goals]
        ref, ok1 = optimal_two_agent(grid.nbr_list, s[0], g[0], hs[0], s[1], g[1], hs[1], slack=6)
        got, ok2 = optimal_group(grid.nbr_list, s, g, hs, slack=6)
        if not ok1 and not ok2:
            continue
        done += 1
        if ok1 != ok2 or (ok1 and ref != got):
            bad += 1
            print(f"   GROUND-TRUTH MISMATCH pair={ref}({ok1}) group={got}({ok2})")
    return done, bad


def run_size(rng, k, target, slack, node_limit=20000):
    tested = mismatches = skipped = positive = truncated = 0
    times = []
    while tested < target:
        if rng.random() < 0.35:
            rows = STRUCTURED[rng.randrange(len(STRUCTURED))]
            grid = grid_from_ascii("struct", rows)
        else:
            grid = random_grid(rng, "rand")
        dist = sample(rng, grid, k)
        if dist is None:
            skipped += 1
            continue
        hs = [dist.h(a).tolist() for a in range(k)]
        s = [int(v) for v in dist.starts]
        g = [int(v) for v in dist.goals]
        truth, ok = optimal_group(grid.nbr_list, s, g, hs, slack=slack)
        base = sum(int(v) for v in dist.d)
        if not ok:
            # No ground truth within `slack` (usually an unsolvable group); the
            # solver must at least not claim an optimum inside that window.
            skipped += 1
            cost, status, _e = solve_group(
                grid.nbr_list, grid.n, s, g, hs, node_limit=2000
            )
            if status == OPTIMAL and cost <= base + slack:
                mismatches += 1
                print(f"   MISMATCH k={k} claimed optimal {cost} where the joint-space "
                      f"search found nothing <= {base + slack}; starts={s} goals={g}")
            continue

        t0 = time.perf_counter()
        cost, status, _exp = solve_group(
            grid.nbr_list, grid.n, s, g, hs, node_limit=node_limit
        )
        times.append(time.perf_counter() - t0)
        tested += 1

        if cost > truth or (status == OPTIMAL and cost != truth):
            mismatches += 1
            print(f"   MISMATCH k={k} truth={truth} got={cost} status={status} "
                  f"starts={s} goals={g} map={grid.name}")
        if status == LIMIT:
            truncated += 1
        elif cost > base:
            positive += 1
        # a truncated search must never overshoot the optimum either
        for lim in (1, 3, 8):
            lb, _st, _e = solve_group(grid.nbr_list, grid.n, s, g, hs, node_limit=lim)
            if lb > truth:
                mismatches += 1
                print(f"   MISMATCH truncated k={k} limit={lim} lb={lb} > {truth}")
        if tested % 50 == 0:
            print(f"   ... |C|={k} {tested}/{target}", flush=True)
    return tested, mismatches, skipped, positive, truncated, times


def main():
    rng = random.Random(31337)
    done, bad = cross_check_pairs(rng)
    if bad:
        raise SystemExit(1)

    out = []
    for k, slack in ((3, 8), (4, 6)):
        tested, mism, skipped, positive, truncated, times = run_size(rng, k, 150, slack)
        out.append((k, tested, mism, skipped, positive, truncated, times))
        if mism:
            raise SystemExit(1)

    parts = []
    for k, tested, mism, skipped, positive, truncated, times in out:
        parts.append(
            f"|C|={k}: {tested} instances, {mism} mismatches, {positive} with delta>0, "
            f"{truncated} truncated, {skipped} without ground truth, "
            f"median {statistics.median(times)*1000:.2f} ms, worst {max(times)*1000:.0f} ms"
        )
    print(
        "[1] V1g group-CBS optimality vs joint-space search -- "
        + "; ".join(parts)
        + f"; ground truth cross-checked against optimal_two_agent on {done} pairs, {bad} mismatches"
    )


def test_v1g():
    main()


if __name__ == "__main__":
    main()
