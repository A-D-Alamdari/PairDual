"""V1: the two-agent CBS must be exactly optimal.

Ground truth is a joint-state-space search (pairdual.validate.optimal_two_agent)
that shares no code with the solver under test.
"""
from __future__ import annotations

import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual.bench import grid_from_ascii
from pairdual.sic import compute_distances
from pairdual.twoagent import LIMIT, OPTIMAL, UNSOLVABLE, solve_pair

import numpy as np

STRUCTURED = {
    # a one-wide corridor: a swap is impossible, so some pairs are unsolvable
    "corridor": [
        "@@@@@@@@",
        "@......@",
        "@@@@@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
    ],
    # corridor with a single alcove: a swap is possible but expensive
    "alcove": [
        "@@@@@@@@",
        "@......@",
        "@@@.@@@@",
        "@@@.@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
    ],
    # two dead ends hanging off a corridor
    "deadends": [
        "@@@@@@@@",
        "@......@",
        "@@.@@.@@",
        "@@.@@.@@",
        "@@@@@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
        "@@@@@@@@",
    ],
    # ring: swaps are possible by going the long way round
    "ring": [
        "@@@@@@@@",
        "@......@",
        "@.@@@@.@",
        "@.@@@@.@",
        "@.@@@@.@",
        "@......@",
        "@@@@@@@@",
        "@@@@@@@@",
    ],
    # narrow doorway between two rooms
    "doorway": [
        "@@@@@@@@",
        "@..@..@@",
        "@..@..@@",
        "@.....@@",
        "@..@..@@",
        "@..@..@@",
        "@@@@@@@@",
        "@@@@@@@@",
    ],
}


def random_grid(rng, name):
    density = rng.choice([0.10, 0.20, 0.30, 0.35])
    rows = []
    for _ in range(8):
        rows.append("".join("@" if rng.random() < density else "." for _ in range(8)))
    return grid_from_ascii(name, rows)


def sample_instance(rng, grid, want_interaction):
    """Pick two agents; optionally insist their shortest paths intersect."""
    free = list(range(grid.n))
    if len(free) < 4:
        return None
    for _ in range(60):
        s1, s2 = rng.sample(free, 2)
        g1, g2 = rng.sample(free, 2)
        if g1 == g2 or s1 == g1 or s2 == g2:
            continue
        try:
            dist = compute_distances(
                grid, np.array([s1, s2], np.int32), np.array([g1, g2], np.int32)
            )
        except ValueError:
            continue
        if want_interaction:
            h1, h2 = dist.h(0), dist.h(1)
            d1, d2 = int(dist.d[0]), int(dist.d[1])
            band = [v for v in free if h1[v] + (h1[s1] - h1[v]) <= d1]
            shared = any(
                h1[v] <= d1 and h2[v] <= d2 for v in free
            )  # cheap proxy: cells relevant to both
            if not shared:
                continue
        return dist
    return None


def main():
    rng = random.Random(20240612)
    n_random, n_struct = 160, 160
    cases = []
    for i in range(n_random):
        g = random_grid(rng, f"rand{i}")
        cases.append((g, i % 2 == 0))
    keys = list(STRUCTURED)
    for i in range(n_struct):
        g = grid_from_ascii(keys[i % len(keys)], STRUCTURED[keys[i % len(keys)]])
        cases.append((g, True))

    tested = mismatches = skipped = n_positive = n_unsolvable = 0
    times = []
    bad = []
    for grid, want in cases:
        dist = sample_instance(rng, grid, want)
        if dist is None:
            skipped += 1
            continue
        s1, s2 = int(dist.starts[0]), int(dist.starts[1])
        g1, g2 = int(dist.goals[0]), int(dist.goals[1])
        h1, h2 = dist.h(0), dist.h(1)
        truth, ok = optimal_truth(grid, s1, g1, h1, s2, g2, h2)

        t0 = time.perf_counter()
        cost, status, exp = solve_pair(
            grid.nbr_list, grid.n, s1, g1, h1, s2, g2, h2, node_limit=200000
        )
        times.append(time.perf_counter() - t0)
        tested += 1

        if ok:
            if status != OPTIMAL or cost != truth:
                mismatches += 1
                bad.append((grid.name, s1, g1, s2, g2, truth, cost, status))
            elif cost > int(dist.d[0]) + int(dist.d[1]):
                n_positive += 1
        else:
            n_unsolvable += 1
            if status == OPTIMAL:
                mismatches += 1
                bad.append((grid.name, s1, g1, s2, g2, "unsolvable", cost, status))

        # the node-limited bound must never exceed the optimum
        for lim in (1, 2, 5):
            lb, st, _ = solve_pair(
                grid.nbr_list, grid.n, s1, g1, h1, s2, g2, h2, node_limit=lim
            )
            ref = truth if ok else None
            if ref is not None and lb > ref:
                mismatches += 1
                bad.append((grid.name, "limit", lim, lb, ref))

    print(
        f"[2] V1 two-agent optimality: {tested} instances tested "
        f"({n_positive} with delta>0, {n_unsolvable} unsolvable, {skipped} unsampled), "
        f"mismatches={mismatches}, "
        f"median {statistics.median(times)*1000:.2f} ms/pair, "
        f"worst {max(times)*1000:.1f} ms/pair"
    )
    for b in bad[:10]:
        print("   MISMATCH", b)
    if mismatches:
        raise SystemExit(1)


def optimal_truth(grid, s1, g1, h1, s2, g2, h2):
    from pairdual.validate import optimal_two_agent

    return optimal_two_agent(grid.nbr_list, s1, g1, h1, s2, g2, h2, slack=20)


def test_v1():
    main()


if __name__ == "__main__":
    main()
