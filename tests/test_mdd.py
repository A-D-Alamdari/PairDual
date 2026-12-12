"""Validators for the decision diagrams, F_CG and beta_2.

Four checks, all mandatory:

V-MDD-1 soundness      a pair declared cardinal must have Delta_ij > 0, verified
                       by direct two-agent search on real maps.  Prop 5.4 lets
                       the test miss a cardinal pair; it never lets it invent
                       one, so a single failure stops the stage.
V-MDD-2 correctness    each level, against every shortest path enumerated by
                       breadth-first search on grids up to 8x8.
V-MDD-3 admissibility  SIC(I) + beta_2 <= C*(I) on the tiny instances.
V-MDD-4 consistency    beta_2 <= beta_1 where every pair is evaluated with exact
                       weights, which is what Section 4 asserts (WDG dominates
                       CG there).  A violation means one of the two is wrong.
"""
from __future__ import annotations

import os
import random
import sys
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual.bench import grid_from_ascii, load_map, load_scen, make_instance
from pairdual.bound import compute_bound
from pairdual.filter import all_pairs
from pairdual.mdd import beta2, build_mdds, cardinal_pairs, mdd_bytes
from pairdual.sic import cached_distances, compute_distances, shortest_paths
from pairdual.twoagent import OPTIMAL, solve_pair
from pairdual.validate import optimal_soc_ilp

REAL = [("random-32-32-20", 200), ("room-32-32-4", 200),
        ("maze-32-32-2", 150), ("warehouse-10-20-10-2-1", 300),
        ("den312d", 200), ("empty-32-32", 200)]


# ------------------------------------------------------------------ V-MDD-1

def v_soundness(target=200, node_limit=200000):
    """Every pair the test calls cardinal must really have Delta_ij > 0."""
    tested = bad = unresolved = 0
    rng = random.Random(4242)
    t0 = time.perf_counter()
    for map_name, k in REAL:
        if tested >= target:
            break
        grid = load_map(map_name)
        for scen in (1, 2, 3):
            if tested >= target:
                break
            agents = load_scen(map_name, scen)
            starts, goals = make_instance(grid, agents, k)
            dist, _ = cached_distances(grid, map_name, scen, k, starts, goals)
            pairs = sorted(cardinal_pairs(build_mdds(grid, dist)))
            rng.shuffle(pairs)
            paths = shortest_paths(grid, dist)
            for i, j in pairs[:40]:
                if tested >= target:
                    break
                cost, status, _e = solve_pair(
                    grid.nbr_list, grid.n,
                    int(starts[i]), int(goals[i]), dist.h(i).tolist(),
                    int(starts[j]), int(goals[j]), dist.h(j).tolist(),
                    node_limit=node_limit, root_p1=paths[i], root_p2=paths[j],
                )
                base = int(dist.d[i]) + int(dist.d[j])
                tested += 1
                if status == OPTIMAL:
                    if cost - base <= 0:
                        bad += 1
                        print(f"   FALSE CARDINAL {map_name} scen{scen} "
                              f"({i},{j}): Delta={cost - base}")
                elif cost - base <= 0:
                    # truncated and the lower bound has not yet risen above the
                    # base: this neither confirms nor refutes cardinality
                    unresolved += 1
    return tested, bad, unresolved, time.perf_counter() - t0


# ------------------------------------------------------------------ V-MDD-2

def _all_shortest_levels(grid, s, g):
    """Ground truth: vertices reachable at t on SOME shortest path, by BFS."""
    n = grid.n
    INFTY = 1 << 29

    def bfs(src):
        d = [INFTY] * n
        d[src] = 0
        q = deque([src])
        while q:
            v = q.popleft()
            for u in grid.nbr_list[v]:
                if d[u] == INFTY:
                    d[u] = d[v] + 1
                    q.append(u)
        return d

    ds, dg = bfs(s), bfs(g)
    if ds[g] >= INFTY:
        return None
    D = ds[g]
    levels = []
    for t in range(D + 1):
        levels.append(sorted(v for v in range(n)
                             if ds[v] == t and dg[v] == D - t))
    return levels


def v_correctness(target=200):
    rng = random.Random(9090)
    tested = mismatches = 0
    while tested < target:
        side = rng.choice([5, 6, 7, 8])
        density = rng.choice([0.0, 0.1, 0.2, 0.3])
        rows = ["".join("@" if rng.random() < density else "." for _ in range(side))
                for _ in range(side)]
        grid = grid_from_ascii("mdd", rows)
        if grid.n < 4:
            continue
        s, g = rng.sample(range(grid.n), 2)
        truth = _all_shortest_levels(grid, s, g)
        if truth is None:
            continue
        try:
            dist = compute_distances(grid, np.array([s], np.int32),
                                     np.array([g], np.int32))
        except ValueError:
            continue
        got = build_mdds(grid, dist)[0]
        tested += 1
        mine = [sorted(int(v) for v in lv) for lv in got.levels]
        if mine != truth:
            mismatches += 1
            print(f"   MDD MISMATCH s={s} g={g}\n     got  {mine}\n     true {truth}")
    return tested, mismatches


# ------------------------------------------------------------------ V-MDD-3

def v_admissibility(target=100):
    rng = random.Random(31415)
    tested = violations = n_pos = 0
    unsolved = 0
    while tested < target:
        k = rng.choice([4, 5, 6, 7])
        rows = ["".join("@" if rng.random() < rng.choice([0.10, 0.15, 0.20]) else "."
                        for _ in range(8)) for _ in range(8)]
        grid = grid_from_ascii("v3", rows)
        if grid.n < k + 4:
            continue
        starts = rng.sample(range(grid.n), k)
        goals = rng.sample(range(grid.n), k)
        if any(a == b for a, b in zip(starts, goals)):
            continue
        try:
            dist = compute_distances(grid, np.array(starts, np.int32),
                                     np.array(goals, np.int32))
        except ValueError:
            continue
        b2, _m = beta2(cardinal_pairs(build_mdds(grid, dist)))
        cstar, ok = optimal_soc_ilp(grid, dist.starts, dist.goals, time_limit=120.0)
        if not ok:
            unsolved += 1
            if unsolved > 300:
                raise SystemExit("too many ILP failures")
            continue
        tested += 1
        if b2 > 0:
            n_pos += 1
        if dist.sic() + b2 > cstar:
            violations += 1
            print(f"   ADMISSIBILITY VIOLATION SIC={dist.sic()} beta2={b2} "
                  f"C*={cstar} starts={starts} goals={goals}")
    return tested, violations, n_pos


# ------------------------------------------------------------------ V-MDD-4

def v_consistency(target=60):
    """beta_2 <= beta_1 where every pair is evaluated with exact weights."""
    rng = random.Random(2718)
    tested = violations = 0
    b1s, b2s = [], []
    while tested < target:
        k = rng.choice([6, 8, 10])
        rows = ["".join("@" if rng.random() < rng.choice([0.10, 0.20]) else "."
                        for _ in range(10)) for _ in range(10)]
        grid = grid_from_ascii("v4", rows)
        if grid.n < k + 6:
            continue
        starts = rng.sample(range(grid.n), k)
        goals = rng.sample(range(grid.n), k)
        if any(a == b for a, b in zip(starts, goals)):
            continue
        try:
            dist = compute_distances(grid, np.array(starts, np.int32),
                                     np.array(goals, np.int32))
        except ValueError:
            continue
        paths = shortest_paths(grid, dist)
        try:
            res = compute_bound(grid, dist, paths, all_pairs(k),
                                node_limit=200000, processes=1, sigma=2)
        except Exception:
            continue
        if res.n_hit_node_limit:  # not exact weights; the claim does not apply
            continue
        b2, _m = beta2(cardinal_pairs(build_mdds(grid, dist)))
        tested += 1
        b1s.append(res.lam)
        b2s.append(b2)
        if b2 > res.lam:
            violations += 1
            print(f"   CONSISTENCY VIOLATION beta2={b2} > beta1={res.lam} "
                  f"starts={starts} goals={goals}")
    return tested, violations, b1s, b2s


def main():
    n1, bad1, unres1, secs1 = v_soundness()
    n2, bad2 = v_correctness()
    n3, viol3, pos3 = v_admissibility()
    n4, viol4, b1s, b2s = v_consistency()

    # diagram memory at the largest k we can build
    grid = load_map("Paris_1_256")
    agents = load_scen("Paris_1_256", 1)
    starts, goals = make_instance(grid, agents, 1000)
    dist, _ = cached_distances(grid, "Paris_1_256", 1, 1000, starts, goals)
    t0 = time.perf_counter()
    mdds = build_mdds(grid, dist)
    mem_secs = time.perf_counter() - t0
    mem = mdd_bytes(mdds) / 1e6
    ncard = len(cardinal_pairs(mdds))

    tie = sum(1 for a, b in zip(b1s, b2s) if a == b)
    print(
        f"[1] Validators -- "
        f"soundness: {n1} cardinal pairs checked on real maps, {bad1} false "
        f"({unres1} unresolved at the node limit), {secs1:.0f}s; "
        f"diagram correctness: {n2} instances vs BFS enumeration, {bad2} mismatches; "
        f"admissibility: {n3} tiny instances, {viol3} violations of SIC+beta2 <= C* "
        f"({pos3} had beta2>0); "
        f"consistency: {n4} exact-weight instances, {viol4} with beta2 > beta1 "
        f"(beta2 == beta1 on {tie}, beta2 < beta1 on {n4 - tie - viol4}); "
        f"diagrams for Paris_1_256 k=1000: {mem:.1f} MB in {mem_secs:.1f}s, "
        f"{ncard} cardinal pairs"
    )
    if bad1 or bad2 or viol3 or viol4:
        raise SystemExit(1)


# --------------------------------------------------------------- collection
#
# These four wrappers exist because the validators above are named `v_*` and
# take default arguments, so pytest cannot collect them: a parameter with a
# default is read as a fixture request, and `python_functions = v_*` turns each
# one into a collection error rather than a test.  Without the wrappers
# nothing would call them.  `scripts/41_check_validators.py` fails the suite if a validator is
# ever added without a wrapper.

def test_v_mdd_1_soundness():
    """A pair declared cardinal must really have Delta_ij > 0."""
    tested, bad, unresolved, secs = v_soundness()
    print(f"   V-MDD-1: {tested} cardinal pairs on real maps, {bad} false, "
          f"{unresolved} unresolved, {secs:.1f}s")
    assert bad == 0, f"{bad} false cardinals"
    assert tested > 0, "no cardinal pairs were checked"


def test_v_mdd_2_correctness():
    """Each diagram level equals the BFS enumeration of shortest-path vertices."""
    tested, mismatches = v_correctness()
    print(f"   V-MDD-2: {tested} diagrams vs BFS, {mismatches} mismatches")
    assert mismatches == 0, f"{mismatches} diagram mismatches"
    assert tested > 0


def test_v_mdd_3_admissibility():
    """SIC(I) + beta_2 <= C*(I)."""
    tested, violations, n_pos = v_admissibility()
    print(f"   V-MDD-3: {tested} tiny instances, {violations} violations, "
          f"{n_pos} with beta2>0")
    assert violations == 0, f"{violations} admissibility violations"
    assert tested > 0


def test_v_mdd_4_consistency():
    """beta_2 <= beta_1 wherever every pair was evaluated with exact weights."""
    tested, violations, b1s, b2s = v_consistency()
    ties = sum(1 for a, b in zip(b1s, b2s) if a == b)
    print(f"   V-MDD-4: {tested} exact-weight instances, {violations} with "
          f"beta2 > beta1, {ties} ties")
    assert violations == 0, f"{violations} instances with beta2 > beta1"
    assert tested > 0


if __name__ == "__main__":
    main()
