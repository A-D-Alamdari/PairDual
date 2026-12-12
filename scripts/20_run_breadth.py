#!/usr/bin/env python3
"""Breadth experiment: the full map x agent-count matrix for the characterization.

Same two-phase structure as 10_run_groups.py (parallel dual, serial primal).
The ladders come from pairdual.matrix and are sized per map so that each one
spans low to high congestion; congestion `(U - SIC) / SIC` is recorded per
instance, because that -- not the agent count -- is the axis the claim is about.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, Sink, add_common_args, config_hash, derive, estimate_dual_seconds,
    fmt_hms, history, instance_dual, instance_primal, load_done, load_rows,
    measure_dual_rate, run_phase, write_manifest,
    resume_done,
    set_run_context,
)

from pairdual.matrix import MAPS, ladder  # noqa: E402

DUAL_FIELDS = [
    KEY, "map", "k", "scenario", "sigma", "node_limit", "group_node_limit",
    "dual_processes", "n_free", "SIC", "L", "lam", "beta2", "beta2_method", "n_cardinal_pairs", "binding", "mdd_bytes", "seconds_mdd", "group_bound", "n_groups",
    "n_candidate_pairs", "n_evaluated", "n_positive_delta", "n_hit_node_limit",
    "n_group_hit_node_limit", "sum_delta_pairs", "sum_delta_groups", "max_delta",
    "cover_method", "seconds_dual", "seconds_groups", "seconds_total",
    "status", "error",
]
PRIMAL_FIELDS = [
    KEY, "map", "k", "scenario", "lacam_time", "lns_time", "seed",
    "U", "U_lacam", "U_lns", "primal_source", "primal_note",
    "seconds_primal", "seconds_total",
    "status", "error",
]
FIELDS = [
    KEY, "map", "k", "scenario", "sigma", "n_free", "SIC", "L", "U", "gamma", "rho_hat",
    "congestion", "lam", "beta2", "beta2_method", "n_cardinal_pairs", "binding", "mdd_bytes", "seconds_mdd", "group_bound", "ceiling_pairs", "ceiling_groups",
    "sum_delta_pairs", "sum_delta_groups", "max_delta", "n_candidate_pairs",
    "n_evaluated", "n_positive_delta", "n_hit_node_limit", "cover_method",
    "U_lacam", "U_lns", "primal_source", "primal_note", "node_limit", "lacam_time", "lns_time",
    "seconds_dual", "seconds_groups", "seconds_primal", "status", "error",
]


def build_jobs(args):
    maps = args.maps or MAPS
    dual, primal = [], {}
    for m in maps:
        ks = [k for k in (args.agents or ladder(m)) if _in_density_band(m, k, args)]
        for k in ks:
            for scen in range(1, args.scenarios + 1):
                pj = {"map": m, "k": k, "scenario": scen,
                      "lacam_time": args.lacam_time, "lns_time": args.lns_time,
                      "seed": args.seed}
                pj[KEY] = config_hash(pj)
                primal[pj[KEY]] = pj
                dj = {"map": m, "k": k, "scenario": scen, "sigma": args.sigma,
                      "node_limit": args.node_limit,
                      "group_node_limit": args.group_node_limit or args.node_limit,
                      "dual_processes": 1}
                dj[KEY] = config_hash(dj)
                dj["_primal"] = pj[KEY]
                dual.append(dj)
    return dual, list(primal.values())


def dry_run(args, dual_jobs, primal_jobs):
    hist = history()
    maps = args.maps or MAPS
    print(f"20_run_breadth: {len(dual_jobs)} instances "
          f"({len(maps)} maps, {len({(j['map'], j['k']) for j in dual_jobs})} "
          f"(map, k) cells, {args.scenarios} scenarios, sigma={args.sigma})")
    total_dual = 0.0
    unmeasured = 0
    for m in maps:
        ks = [k for k in (args.agents or ladder(m)) if _in_density_band(m, k, args)]
        if not ks:
            continue
        probe = None
        line = []
        for k in ks:
            est, how = estimate_dual_seconds(m, k, args.sigma, hist)
            if est is None:
                if probe is None:
                    probe = measure_dual_rate(m, 1, min(ks), args.node_limit, sample=200)
                # the rate is sampled on the smallest k of this map; the pair
                # count it multiplies is the exact one for this k
                rate = probe[0]
                est, how = estimate_dual_seconds(
                    m, k, args.sigma, hist,
                    measure=(rate, _pairs_for(m, k, args.node_limit), probe[2], probe[3]),
                )
                unmeasured += 1
            line.append(f"k={k}:{est:.0f}s")
            total_dual += est * args.scenarios
        print(f"  {m:24s} {' '.join(line)}")
    primal_each = args.lacam_time + args.lns_time
    total_primal = len(primal_jobs) * primal_each
    wall = total_dual / max(1, args.workers) + total_primal
    print(f"\n  dual   {fmt_hms(total_dual)} cpu / {args.workers} workers "
          f"-> {fmt_hms(total_dual / max(1, args.workers))} wall")
    print(f"  primal {len(primal_jobs)} x {primal_each:.0f}s serial "
          f"-> {fmt_hms(total_primal)} wall")
    print(f"  TOTAL  ~{fmt_hms(wall)}"
          + (f"   ({unmeasured} cells estimated from a sampled rate)" if unmeasured else ""))
    print("  the primal budget dominates; --lacam-time/--lns-time scale it linearly")
    if unmeasured:
        print("  sampled-rate cells carry roughly a factor-of-two uncertainty on the "
              "large game maps (brc202d k=100 estimated 593 s, measured 1051 s); "
              "re-run --dry-run once real rows exist and it becomes exact")


def _in_density_band(map_name, k, args):
    """Agent density k / free cells, used to split the primal budget.

    22_run_primal_budget measured (U - SIC) / SIC at the top of every ladder;
    density orders those gaps almost perfectly, and 0.05 separates the cells
    where U is near-converged at 120 s (Paris, Berlin, den520d, brc202d: gap
    <= 0.02) from the ones where it is not (ost003d upwards: gap >= 0.12).
    """
    from scripts._harness import get_grid

    lo = getattr(args, "min_density", None)
    hi = getattr(args, "max_density", None)
    if lo is None and hi is None:
        return True
    d = k / get_grid(map_name).n
    if lo is not None and d < lo:
        return False
    if hi is not None and d >= hi:
        return False
    return True


_PAIR_CACHE = {}


def _pairs_for(map_name, k, node_limit):
    """Exact candidate-pair count for one scenario, used by the estimate."""
    key = (map_name, k)
    if key not in _PAIR_CACHE:
        from pairdual.bench import load_scen, make_instance
        from pairdual.filter import candidate_pairs
        from pairdual.sic import cached_distances, shortest_paths
        from scripts._harness import get_grid

        grid = get_grid(map_name)
        agents = load_scen(map_name, 1)
        starts, goals = make_instance(grid, agents, k)
        dist, _ = cached_distances(grid, map_name, 1, k, starts, goals)
        _PAIR_CACHE[key] = len(candidate_pairs(grid, shortest_paths(grid, dist)))
    return _PAIR_CACHE[key]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "breadth.csv")
    ap.add_argument("--scenarios", type=int, default=10)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--agents", type=int, nargs="*", default=None,
                    help="override the per-map ladder")
    ap.add_argument("--sigma", type=int, default=2)
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--group-node-limit", type=int, default=None)
    ap.add_argument("--lacam-time", type=float, default=120.0)
    ap.add_argument("--lns-time", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-density", type=float, default=None,
                    help="only cells with k / free-cells >= this")
    ap.add_argument("--max-density", type=float, default=None,
                    help="only cells with k / free-cells < this")
    args = ap.parse_args()
    set_run_context(args)

    dual_jobs, primal_jobs = build_jobs(args)
    if args.limit:
        dual_jobs = dual_jobs[: args.limit]
        keep = {j["_primal"] for j in dual_jobs}
        primal_jobs = [p for p in primal_jobs if p[KEY] in keep]
    if args.dry_run:
        dry_run(args, dual_jobs, primal_jobs)
        return

    dual_path = os.path.splitext(args.out)[0] + ".dual.csv"
    primal_path = os.path.splitext(args.out)[0] + ".primal.csv"
    counts = {"dual_done": 0, "dual_error": 0, "dual_timeout": 0,
              "primal_done": 0, "primal_error": 0, "primal_timeout": 0,
              "rows": 0, "skipped": 0}
    t0 = time.time()

    have = resume_done(args, dual_path)
    todo = [j for j in dual_jobs if j[KEY] not in have]
    counts["skipped"] += len(dual_jobs) - len(todo)
    dual_sink = Sink(dual_path, DUAL_FIELDS)

    def on_dual(job, res):
        counts["dual_" + {"ok": "done"}.get(res["status"], res["status"])] += 1
        dual_sink.write({**job, **res})
        print(f"  dual  {job['map']:22s} k={job['k']:4d} s={job['scenario']:2d} "
              f"{res['status']} L-SIC={(int(res['L']) - int(res['SIC'])) if res.get('L') else '-'} "
              f"{res.get('seconds_total')}s", flush=True)

    run_phase(todo, instance_dual, args.workers, args.timeout, True, on_dual)
    dual_sink.close()

    have_p = resume_done(args, primal_path)
    todo_p = [j for j in primal_jobs if j[KEY] not in have_p]
    primal_sink = Sink(primal_path, PRIMAL_FIELDS)

    def on_primal(job, res):
        counts["primal_" + {"ok": "done"}.get(res["status"], res["status"])] += 1
        primal_sink.write({**job, **res})
        print(f"  primal {job['map']:22s} k={job['k']:4d} s={job['scenario']:2d} "
              f"{res['status']} U={res.get('U')} {res.get('seconds_total')}s", flush=True)

    run_phase(todo_p, instance_primal, 1, args.timeout, False, on_primal)
    primal_sink.close()

    primal_by_key = {r[KEY]: r for r in load_rows(primal_path)}
    dual_by_key = {r[KEY]: r for r in load_rows(dual_path)}
    sink = Sink(args.out, FIELDS)
    for job in dual_jobs:
        d = dual_by_key.get(job[KEY])
        if d is None:
            continue
        p = primal_by_key.get(job["_primal"])
        row = {**{k: v for k, v in job.items() if not k.startswith("_")}, **d}
        if p is not None and p.get("status") == "ok":
            row.update({c: p.get(c) for c in
                        ("U", "U_lacam", "U_lns", "primal_source", "primal_note", "seconds_primal")})
            row["lacam_time"], row["lns_time"] = args.lacam_time, args.lns_time
        elif d.get("status") == "ok":
            row["status"] = "primal_missing"
        sink.write(derive(row))
        counts["rows"] += 1
    sink.close()
    print(f"20_run_breadth: {counts} in {fmt_hms(time.time() - t0)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
