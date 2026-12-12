"""Run the gate matrix and print the decision."""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time

from pairdual.bench import ROOT, load_map, load_scen, make_instance
from pairdual.bound import Unsolvable, compute_bound
from pairdual.filter import candidate_pairs
from pairdual.primal import solve as primal_solve
from pairdual.sic import cached_distances, shortest_paths

MATRIX = [
    ("random-32-32-20", 200),
    ("random-32-32-20", 400),
    ("den520d", 400),
    ("warehouse-10-20-10-2-1", 400),
    ("room-32-32-4", 200),
]

FIELDS = [
    "map", "k", "scenario", "SIC", "L", "U", "gamma", "rho_hat",
    "n_candidate_pairs", "n_evaluated", "n_positive_delta", "n_hit_node_limit",
    "sum_delta", "max_delta", "cover_method", "seconds_dual", "seconds_primal",
]


def run_instance(map_name, k, scen_id, node_limit, dt, dx, primal_time, processes):
    grid = load_map(map_name)
    agents = load_scen(map_name, scen_id)
    starts, goals = make_instance(grid, agents, k)
    dist, _cache = cached_distances(grid, map_name, scen_id, k, starts, goals)
    paths = shortest_paths(grid, dist)
    pairs = candidate_pairs(grid, paths, dt=dt, dx=dx)
    res = compute_bound(
        grid, dist, paths, pairs, node_limit=node_limit, processes=processes
    )
    U, secs_primal, _rep = primal_solve(
        grid, map_name, scen_id, k, starts, goals, time_limit=primal_time
    )
    # `assert` disappears under python -O; the shared check does not, and it
    # also covers L <= C* wherever C* is known.  gate.py asserted L <= U, which
    # does NOT imply L <= C* because U >= C*.
    from scripts._harness import assert_admissible
    assert_admissible({"SIC": res.sic, "L": res.L, "U": U},
                      where=f"{map_name}/{k}/{scen_id}")
    rho = (res.L - res.sic) / (U - res.sic) if U > res.sic else 0.0
    gamma = round((U - res.L) / res.L, 6) if res.L > 0 else ""
    return {
        "map": map_name, "k": k, "scenario": scen_id,
        "SIC": res.sic, "L": res.L, "U": U, "gamma": gamma,
        "rho_hat": round(rho, 6),
        "n_candidate_pairs": res.n_candidate_pairs,
        "n_evaluated": res.n_evaluated,
        "n_positive_delta": res.n_positive_delta,
        "n_hit_node_limit": res.n_hit_node_limit,
        "sum_delta": res.sum_delta,
        "max_delta": res.max_delta,
        "cover_method": res.cover_method,
        "seconds_dual": round(res.seconds_dual, 2),
        "seconds_primal": round(secs_primal, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=10)
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--dt", type=int, default=8)
    ap.add_argument("--dx", type=int, default=4)
    ap.add_argument("--primal-time", type=float, default=60.0,
                    help="wall-clock budget for LaCAM3, in seconds")
    ap.add_argument("--dual-workers", "--processes", type=int, dest="processes",
                    default=os.cpu_count(),
                    help="processes for the dual phase (default: the "
                         "machine's core count). --processes is an alias.")
    ap.add_argument("--only", default=None, help="substring filter on the map name")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "gate.csv"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for map_name, k in MATRIX:
            if args.only and args.only not in map_name:
                continue
            for scen_id in range(1, args.scenarios + 1):
                t0 = time.time()
                try:
                    row = run_instance(
                        map_name, k, scen_id, args.node_limit, args.dt, args.dx,
                        args.primal_time, args.processes,
                    )
                except Unsolvable as exc:
                    print(f"SKIP {map_name} k={k} scen={scen_id}: {exc}", file=sys.stderr)
                    continue
                rows.append(row)
                w.writerow(row)
                fh.flush()
                print(
                    f"  {map_name:24s} k={k} scen={scen_id:2d} "
                    f"SIC={row['SIC']:6d} L={row['L']:6d} U={row['U']:6d} "
                    f"rho={row['rho_hat']:.4f} pairs={row['n_candidate_pairs']:6d} "
                    f"pos={row['n_positive_delta']:5d} lim={row['n_hit_node_limit']:4d} "
                    f"dual={row['seconds_dual']:.0f}s tot={time.time()-t0:.0f}s",
                    file=sys.stderr,
                )

    report(rows)


def report(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["map"], r["k"]), []).append(r)
    print()
    print(f"{'map':26s} {'k':>4s} {'n':>3s} {'med rho_hat':>12s} {'min':>7s} {'max':>7s} "
          f"{'med SIC':>8s} {'med L-SIC':>10s} {'med U-SIC':>10s} {'med pairs':>10s} "
          f"{'med pos':>8s} {'ceiling':>8s} {'med lim':>8s} {'dual s':>8s}")
    med_by_group = {}
    for key in sorted(groups):
        g = groups[key]
        rho = sorted(r["rho_hat"] for r in g)
        med = statistics.median(rho)
        med_by_group[key] = med
        print(
            f"{key[0]:26s} {key[1]:4d} {len(g):3d} {med:12.4f} {rho[0]:7.4f} {rho[-1]:7.4f} "
            f"{statistics.median(r['SIC'] for r in g):8.0f} "
            f"{statistics.median(r['L'] - r['SIC'] for r in g):10.0f} "
            f"{statistics.median(r['U'] - r['SIC'] for r in g):10.0f} "
            f"{statistics.median(r['n_candidate_pairs'] for r in g):10.0f} "
            f"{statistics.median(r['n_positive_delta'] for r in g):8.0f} "
            # sum of all Delta_ij over (U - SIC): the most any cover of H could give
            f"{statistics.median(r['sum_delta'] / (r['U'] - r['SIC']) for r in g):8.3f} "
            f"{statistics.median(r['n_hit_node_limit'] for r in g):8.0f} "
            f"{statistics.median(r['seconds_dual'] for r in g):8.1f}"
        )
    if not med_by_group:
        print("no instances completed")
        return
    best_key = max(med_by_group, key=med_by_group.get)
    best = med_by_group[best_key]
    verdict = "PASS" if best >= 0.25 else ("MARGINAL" if best >= 0.10 else "FAIL")
    print()
    print(f"best median rho_hat = {best:.4f} on {best_key[0]} k={best_key[1]}  ->  {verdict}")


if __name__ == "__main__":
    main()
