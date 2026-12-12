#!/usr/bin/env python3
"""G2: the group machinery at sigma = 2 must reproduce the pairwise matching.

At sigma = 2 the run takes the short-circuit in
compute_bound and never touches groupsolve.py.  The group-bound experiment runs at sigma in {3, 4},
where groupsolve.py alone produces Delta_C.  G1 (tests/test_groupsolve.py)
checks that solver against a joint-space search on 6x6 grids; this checks the
*wiring* on a real instance, where the grids are 32x32 and the paths are long.

At sigma = 2 a disjoint family of pairs IS a greedy maximum-weight matching:
select_groups uses the same ordering and the same acceptance rule as
cover.greedy_matching_bound, and Delta_C of a two-agent group is the edge weight
Delta_ij that the pairwise phase already computed.  So

    sum_C Delta_C   (groupsolve.py, re-solving each matched pair)
  = greedy matching  (cover.py, reading the weights off H)

exactly.  An inequality means one of the two is wrong, and a wrong Delta_C would
invalidate that experiment exactly as a wrong Delta_ij would have invalidated everything
before it.  tests/test_bound.py asserts this identity on 8x8 grids; the point
here is to assert it where the campaign actually runs.

Nothing is written to results/: this is a gate, not a measurement.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual.bench import load_scen, make_instance  # noqa: E402
from pairdual.bound import compute_bound, evaluate_groups  # noqa: E402
from pairdual.cover import greedy_matching_bound  # noqa: E402
from pairdual.filter import candidate_pairs  # noqa: E402
from pairdual.groups import select_groups_matching  # noqa: E402
from pairdual.sic import cached_distances, shortest_paths  # noqa: E402
from scripts._harness import get_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map", default="random-32-32-20")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--scenario", type=int, default=1)
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--dual-workers", "--processes", type=int, dest="processes",
                    default=1,
                    help="processes for the dual phase; 1 keeps the gate cheap. "
                         "--processes is an alias.")
    args = ap.parse_args()

    grid = get_grid(args.map)
    agents = load_scen(args.map, args.scenario)
    starts, goals = make_instance(grid, agents, args.k)
    dist, _ = cached_distances(grid, args.map, args.scenario, args.k, starts, goals)
    paths = shortest_paths(grid, dist)
    pairs = candidate_pairs(grid, paths)

    t0 = time.perf_counter()
    res = compute_bound(
        grid, dist, paths, pairs,
        node_limit=args.node_limit, processes=args.processes, sigma=2,
    )
    t_pair = time.perf_counter() - t0

    matching = greedy_matching_bound(res.edges)
    groups = select_groups_matching(res.edges, 2)
    t1 = time.perf_counter()
    ev = evaluate_groups(
        grid, dist, paths, groups,
        node_limit=args.node_limit, processes=args.processes,
    )
    t_group = time.perf_counter() - t1
    group_bound = sum(d for _C, d, _s, _e in ev)

    # The matched pairs must also be exactly the groups, or the two sums could
    # agree by accident on different families.
    matched = set()
    used = set()
    for w, i, j in sorted(res.edges, key=lambda e: -e[0]):
        if i in used or j in used:
            continue
        used.update((i, j))
        matched.add(tuple(sorted((i, j))))
    same_family = matched == {tuple(sorted(C)) for C in groups}

    print(f"G2  {args.map} k={args.k} scen={args.scenario} node_limit={args.node_limit}")
    print(f"    SIC                             {res.sic}")
    print(f"    candidate pairs / positive      {res.n_candidate_pairs} / {res.n_positive_delta}")
    print(f"    pairs hitting the node limit    {res.n_hit_node_limit}")
    print(f"    lambda (EWMVC, {res.cover_method:11s})  {res.lam}")
    print()
    print(f"    matching bound   (cover.py)      {matching}")
    print(f"    sum_C Delta_C    (groupsolve.py) {group_bound}   over {len(groups)} groups of size 2")
    print(f"    identical family of pairs        {same_family}")
    print(f"    seconds: pairwise {t_pair:.1f}s, group re-solve {t_group:.1f}s")

    ok = (group_bound == matching) and same_family
    print(f"\n    G2 {'PASS' if ok else 'FAIL'}: "
          f"{group_bound} {'==' if group_bound == matching else '!='} {matching}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
