#!/usr/bin/env python3
"""Group-bound experiment: does the disjoint-group bound beat the pairwise cover?

sigma in {2, 3, 4} on the congested configurations from the feasibility gate.
sigma = 2 is the pairwise bound itself, so the three runs form one curve.

Two phases, on purpose: the dual is deterministic and runs with instance-level
parallelism; the primal solvers take a wall-clock budget and run one at a time,
because sharing the machine would quietly make their plans worse.  U does not
depend on sigma, so it is computed once per (map, k, scenario) and reused.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, ROOT, Sink, add_common_args, config_hash, derive, estimate_dual_seconds,
    fmt_hms, history, instance_dual, instance_primal, load_done, load_rows,
    measure_dual_rate, run_phase, write_manifest,
    resume_done,
    set_run_context,
)

from pairdual.matrix import GATE_CONFIGS  # noqa: E402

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
    KEY, "map", "k", "scenario", "sigma", "SIC", "L", "U", "gamma", "rho_hat", "congestion",
    "lam", "beta2", "beta2_method", "n_cardinal_pairs", "binding", "mdd_bytes", "seconds_mdd", "group_bound", "n_groups", "ceiling_pairs", "ceiling_groups",
    "sum_delta_pairs", "sum_delta_groups", "max_delta", "n_candidate_pairs",
    "n_evaluated", "n_positive_delta", "n_hit_node_limit", "n_group_hit_node_limit",
    "cover_method", "U_lacam", "U_lns", "primal_source", "primal_note", "node_limit",
    "group_node_limit", "lacam_time", "lns_time", "seconds_dual", "seconds_groups",
    "seconds_primal", "status", "error",
]


def build_jobs(args):
    dual, primal = [], {}
    for map_name, k in GATE_CONFIGS:
        for scen in range(1, args.scenarios + 1):
            pj = {"map": map_name, "k": k, "scenario": scen,
                  "lacam_time": args.lacam_time, "lns_time": args.lns_time,
                  "seed": args.seed}
            pj[KEY] = config_hash(pj)
            primal[pj[KEY]] = pj
            for sigma in args.sigma:
                dj = {"map": map_name, "k": k, "scenario": scen, "sigma": sigma,
                      "node_limit": args.node_limit,
                      "group_node_limit": args.group_node_limit or args.node_limit,
                      "dual_processes": 1}
                dj[KEY] = config_hash(dj)
                dj["_primal"] = pj[KEY]
                dual.append(dj)
    return dual, list(primal.values())


def dry_run(args, dual_jobs, primal_jobs):
    hist = history()
    print(f"10_run_groups: {len(dual_jobs)} dual jobs "
          f"({len(GATE_CONFIGS)} configs x {args.scenarios} scenarios x "
          f"sigma {args.sigma}), {len(primal_jobs)} primal jobs")
    total_dual = 0.0
    seen = {}
    for map_name, k in GATE_CONFIGS:
        for sigma in args.sigma:
            est, how = estimate_dual_seconds(map_name, k, sigma, hist)
            if est is None:
                probe = seen.get((map_name, k))
                if probe is None:
                    probe = seen[(map_name, k)] = measure_dual_rate(
                        map_name, 1, k, args.node_limit, sample=250
                    )
                est, how = estimate_dual_seconds(map_name, k, sigma, hist, measure=probe)
            print(f"  {map_name:24s} k={k:4d} sigma={sigma}  "
                  f"{args.scenarios} instances x {est:8.1f} s ({how})")
            total_dual += est * args.scenarios
    primal_each = args.lacam_time + args.lns_time
    total_primal = len(primal_jobs) * primal_each
    print(f"\n  dual   {fmt_hms(total_dual)} of cpu time / {args.workers} workers "
          f"-> {fmt_hms(total_dual / max(1, args.workers))} wall")
    print(f"  primal {len(primal_jobs)} x {primal_each:.0f} s, run serially "
          f"-> {fmt_hms(total_primal)} wall")
    print(f"  TOTAL  ~{fmt_hms(total_dual / max(1, args.workers) + total_primal)}")
    print("\n  note: the group phase is the uncertain part. Where it is shown as "
          "an upper bound, the greedy typically forms two to three times fewer "
          "groups than the bound allows, so the real cost is lower.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "groups.csv")
    ap.add_argument("--scenarios", type=int, default=10)
    ap.add_argument("--sigma", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--group-node-limit", type=int, default=None)
    ap.add_argument("--lacam-time", type=float, default=120.0)
    ap.add_argument("--lns-time", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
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

    have_dual = resume_done(args, dual_path)
    todo_dual = [j for j in dual_jobs if j[KEY] not in have_dual]
    counts["skipped"] += len(dual_jobs) - len(todo_dual)
    dual_sink = Sink(dual_path, DUAL_FIELDS)
    t0 = time.time()

    def on_dual(job, res):
        counts["dual_" + {"ok": "done"}.get(res["status"], res["status"])] += 1
        dual_sink.write({**job, **res})
        print(f"  dual  {job['map']:22s} k={job['k']:4d} s={job['scenario']:2d} "
              f"sigma={job['sigma']} {res['status']} lam={res.get('lam')} "
              f"grp={res.get('group_bound')} {res.get('seconds_total')}s", flush=True)

    run_phase(todo_dual, instance_dual, args.workers, args.timeout, True, on_dual)
    dual_sink.close()

    have_primal = resume_done(args, primal_path)
    todo_primal = [j for j in primal_jobs if j[KEY] not in have_primal]
    primal_sink = Sink(primal_path, PRIMAL_FIELDS)

    def on_primal(job, res):
        counts["primal_" + {"ok": "done"}.get(res["status"], res["status"])] += 1
        primal_sink.write({**job, **res})
        print(f"  primal {job['map']:22s} k={job['k']:4d} s={job['scenario']:2d} "
              f"{res['status']} U={res.get('U')} {res.get('seconds_total')}s", flush=True)

    run_phase(todo_primal, instance_primal, 1, args.timeout, False, on_primal)
    primal_sink.close()

    # join
    primal_by_key = {r[KEY]: r for r in load_rows(primal_path)}
    dual_by_key = {r[KEY]: r for r in load_rows(dual_path)}
    sink = Sink(args.out, FIELDS)
    for job in dual_jobs:
        d = dual_by_key.get(job[KEY])
        p = primal_by_key.get(job["_primal"])
        if d is None:
            continue
        row = {**{k: v for k, v in job.items() if not k.startswith("_")}, **d}
        if p is not None and p.get("status") == "ok":
            row.update({c: p.get(c) for c in
                        ("U", "U_lacam", "U_lns", "primal_source", "primal_note", "seconds_primal")})
            row["lacam_time"], row["lns_time"] = args.lacam_time, args.lns_time
        if d.get("status") == "ok" and (p is None or p.get("status") != "ok"):
            row["status"] = "primal_missing"
        sink.write(derive(row))
        counts["rows"] += 1
    sink.close()
    print(f"10_run_groups: {counts} in {fmt_hms(time.time() - t0)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
