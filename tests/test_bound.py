"""V2/V2g: SIC(I) <= L(I) <= C*(I) on tiny instances whose optimum is computable.

C* comes from the time-expanded ILP in pairdual.validate, which is first
cross-checked against the two-agent joint-space search from V1.  L is assembled
with the group component enabled (sigma = 4), so this covers both the pairwise
cover and the disjoint-group family.  Also asserts that at sigma = 2 the group
family reproduces the greedy matching bound exactly.
"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual.bench import grid_from_ascii
from pairdual.bound import Unsolvable, compute_bound, evaluate_groups
from pairdual.cover import greedy_matching_bound
from pairdual.filter import all_pairs
from pairdual.groups import select_groups_matching
from pairdual.sic import compute_distances, shortest_paths
from pairdual.validate import optimal_soc_ilp, optimal_two_agent

SIGMA = 4


def random_grid(rng, name, density):
    rows = ["".join("@" if rng.random() < density else "." for _ in range(8)) for _ in range(8)]
    return grid_from_ascii(name, rows)


def sample(rng, grid, k):
    if grid.n < k + 4:
        return None
    for _ in range(40):
        starts = rng.sample(range(grid.n), k)
        goals = rng.sample(range(grid.n), k)
        if any(s == g for s, g in zip(starts, goals)):
            continue
        try:
            dist = compute_distances(
                grid, np.array(starts, np.int32), np.array(goals, np.int32)
            )
        except ValueError:
            continue
        return dist
    return None


def cross_check_ilp(rng, n_cases=20):
    """The ILP must agree with the two-agent joint-space search."""
    bad = 0
    done = 0
    while done < n_cases:
        grid = random_grid(rng, "x", rng.choice([0.1, 0.2]))
        dist = sample(rng, grid, 2)
        if dist is None:
            continue
        # A small slack keeps the joint-space search off pathological unsolvable
        # samples, which cost minutes; those are just not used for cross-checking.
        truth, ok = optimal_two_agent(
            grid.nbr_list,
            int(dist.starts[0]), int(dist.goals[0]), dist.h(0),
            int(dist.starts[1]), int(dist.goals[1]), dist.h(1),
            slack=6,
        )
        if not ok:
            continue
        ilp, ok2 = optimal_soc_ilp(grid, dist.starts, dist.goals)
        done += 1
        print(f"   ilp cross-check {done}/{n_cases}: bfs={truth} ilp={ilp}", flush=True)
        if not ok2 or ilp != truth:
            bad += 1
            print(f"   ILP/BFS MISMATCH: bfs={truth} ilp={ilp} ok={ok2}")
    return done, bad


def main():
    rng = random.Random(770123)
    done, bad = cross_check_ilp(rng)
    if bad:
        print(f"   ILP cross-check failed on {bad}/{done}")
        raise SystemExit(1)

    target = 100
    tested = violations = n_lambda_pos = n_group_wins = 0
    n_consistency = n_consistency_bad = 0
    ratios = []
    unsolved = 0
    t0 = time.perf_counter()
    while tested < target:
        k = rng.choice([4, 5, 6, 7])
        grid = random_grid(rng, "v2", rng.choice([0.10, 0.15, 0.20, 0.25]))
        dist = sample(rng, grid, k)
        if dist is None:
            continue
        paths = shortest_paths(grid, dist)
        try:
            res = compute_bound(
                grid, dist, paths, all_pairs(k), node_limit=20000, processes=1,
                sigma=SIGMA,
                # beta_3 is not part of the text and the cluster phase does not
                # run unless a caller names it.  This test exists
                # to cover the disjoint-group family, so it names it -- without
                # this the docstring's claim would quietly stop being true.
                use_beta3=True,
            )
            # consistency: at sigma = 2 the disjoint family is a matching
            if res.edges:
                ev = evaluate_groups(
                    grid, dist, paths, select_groups_matching(res.edges, 2),
                    node_limit=20000, processes=1,
                )
                n_consistency += 1
                if sum(d for _C, d, _s, _e in ev) != greedy_matching_bound(res.edges):
                    n_consistency_bad += 1
                    print("   CONSISTENCY VIOLATION at sigma=2", res.edges)
                    raise SystemExit(1)
        except Unsolvable:
            continue
        cstar, ok = optimal_soc_ilp(grid, dist.starts, dist.goals, time_limit=120.0)
        if not ok:
            unsolved += 1
            if unsolved > 200:
                print("   too many ILP failures")
                raise SystemExit(1)
            continue
        tested += 1
        if res.lam > 0:
            n_lambda_pos += 1
        if res.group_bound > res.lam:
            n_group_wins += 1
        if not (res.sic <= res.L <= cstar):
            violations += 1
            print(
                f"   VIOLATION SIC={res.sic} L={res.L} C*={cstar} k={k} "
                f"starts={list(dist.starts)} goals={list(dist.goals)}"
            )
            print("   map:", grid.name, ["".join("." if grid.node_id[r, c] >= 0 else "@"
                  for c in range(grid.width)) for r in range(grid.height)])
            raise SystemExit(1)
        ratios.append(res.L / cstar)
        if tested % 10 == 0:
            print(
                f"   ... {tested}/{target} lambda>0 in {n_lambda_pos}, "
                f"{time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    print(
        f"[V2/V2g] L <= C*: {tested} tiny instances (k=4..7 on 8x8, sigma={SIGMA}), "
        f"violations={violations}, L/C* in [{min(ratios):.3f}, {max(ratios):.3f}] "
        f"(median {sorted(ratios)[len(ratios)//2]:.3f}); "
        f"{n_lambda_pos}/{tested} had lambda>0, {n_group_wins}/{tested} had the group "
        f"family beat lambda; sigma=2 consistency vs greedy matching on "
        f"{n_consistency} instances, {n_consistency_bad} mismatches; "
        f"ILP cross-checked against the joint-space search on {done} two-agent "
        f"cases, {bad} mismatches; {time.perf_counter()-t0:.0f}s"
    )


def test_v2():
    main()


if __name__ == "__main__":
    main()
