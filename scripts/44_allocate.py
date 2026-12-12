#!/usr/bin/env python3
"""Equation (11): the two-stage allocation, as a SELECTABLE MODE.

    python3 scripts/44_allocate.py --map room-32-32-4 --k 200 --scenario 1 \
            --policy eq11 --total-seconds 60

**Never a default.** Section 6 runs the dual side unbudgeted and the primal side
under its own wall-clock budget, in two separate phases; every stored row is
produced that way. Nothing here is reachable from `10/20/21/24/26/27/28/29`,
`gate.py` or `_harness.instance_dual`, so no campaign number can move because
this exists. It is a mode you ask for by name.

`--policy` selects the rule:

  eq11        Equation (11): give the slice to the dual side when
              r_L * (U/L) >= r_U, to the primal otherwise, with a floor of phi
              processor-seconds per window on each side
  equal       an equal split of processor time
  dual-first  the dual side until all four kinds of work are exhausted, then
              the primal side

The output is an anytime trace: (seconds, L, U, gamma, which side ran).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pairdual import allocate                                     # noqa: E402
from pairdual.bench import load_map, load_scen, make_instance      # noqa: E402
from pairdual.sic import cached_distances, shortest_paths          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="room-32-32-4")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--scenario", type=int, default=1)
    ap.add_argument("--policy", choices=("eq11", "equal", "dual-first"),
                    default="eq11")
    ap.add_argument("--total-seconds", type=float, default=60.0)
    ap.add_argument("--slice-seconds", type=float, default=2.0)
    ap.add_argument("--w", type=int, default=10, help="Section 4's w")
    ap.add_argument("--phi", type=float, default=2.0, help="Section 4's phi")
    ap.add_argument("--node-limit", type=int, default=2000, help="N_max")
    ap.add_argument("--sigma", type=int, default=3)
    ap.add_argument("--theta", type=int, default=3)
    ap.add_argument("--n-clusters", type=int, default=200, help="n_C")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    grid = load_map(args.map)
    starts, goals = make_instance(grid, load_scen(args.map, args.scenario), args.k)
    dist, _ = cached_distances(grid, args.map, args.scenario, args.k, starts, goals)
    paths = shortest_paths(grid, dist)

    t0 = time.time()
    res = allocate.run(
        grid, dist, args.map, args.scenario, args.k, starts, goals,
        total_seconds=args.total_seconds, policy=args.policy,
        w=args.w, phi=args.phi, slice_seconds=args.slice_seconds,
        node_limit=args.node_limit, sigma=args.sigma, theta=args.theta,
        n_clusters=args.n_clusters, seed=args.seed,
    )
    wall = time.time() - t0

    out = {
        "map": args.map, "k": args.k, "scenario": args.scenario,
        "policy": args.policy, "total_seconds": args.total_seconds,
        "wall": round(wall, 2),
        "args": vars(args),
        "trace": [vars(s) if hasattr(s, "__dict__") else s._asdict()
                  for s in res.trace] if getattr(res, "trace", None) else [],
        "result": {k: v for k, v in vars(res).items() if k != "trace"},
    }
    path = args.out or os.path.join(
        ROOT, "results", "allocate",
        f"a6-{args.policy}-{args.map}-k{args.k}-s{args.scenario}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"  policy={args.policy} {args.map} k={args.k} s{args.scenario}: "
          f"{len(out['trace'])} samples in {wall:.1f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
