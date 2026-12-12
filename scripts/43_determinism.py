#!/usr/bin/env python3
"""Prove the dual phase does not depend on how many processes computed it.

    python3 scripts/43_determinism.py --workers 1 4 16 32 --runs 3 --instances 20

Every reproducibility claim in the project rests on the dual being
deterministic, and that guarantee has to be designed in:

  * bound._pool_map collects pair results in a canonical order, so `edges` does
    not depend on the worker count (an unordered collection would);
  * cover.greedy_matching_bound sorts with a total order, so equal-weight edges
    are not broken by arrival order;
  * therefore the matching -- and any lambda taken from it -- is the same for
    every --dual-workers.

Compares every field instance_dual returns except the two wall-clock ones.  A
single differing value is a failure: exit 1, and the failing (instance, field,
worker count) is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts._harness import (  # noqa: E402
    git_commit, load_rows, provenance,
)

TIMING = ("seconds_dual", "seconds_groups", "seconds_total", "seconds_mdd")


def pick_instances(n, max_seconds, source_files):
    """The n cheapest distinct (map, k, scenario, sigma, node_limit) dual rows.

    Cheapest by the stored single-process `seconds_dual`, spread over as many
    maps as possible: the point is coverage of the code paths, and an instance
    that takes ten minutes on one worker costs ten minutes twelve times over.
    """
    seen = {}
    for path in source_files:
        for r in load_rows(os.path.join(ROOT, path)):
            if (r.get("status") or "ok") != "ok" or not r.get("map"):
                continue
            if not r.get("seconds_dual") or not r.get("L"):
                continue
            try:
                secs = float(r["seconds_dual"])
                key = (r["map"], int(r["k"]), int(r["scenario"]),
                       int(r.get("sigma") or 2), int(r.get("node_limit") or 10000))
            except (ValueError, KeyError):
                continue
            if secs > max_seconds:
                continue
            if key not in seen or secs < seen[key]:
                seen[key] = secs

    # Spread over (map, sigma), not just map: sigma > 2 is the only setting that
    # reaches select_groups and the second _pool_map, and every cheap row is a
    # sigma = 2 row, so keying on the map alone would test one code path.
    by_bucket = {}
    for key, secs in sorted(seen.items(), key=lambda kv: kv[1]):
        by_bucket.setdefault((key[0], key[3]), []).append((key, secs))

    picked, rr = [], True
    while rr and len(picked) < n:
        rr = False
        for b in sorted(by_bucket):
            if by_bucket[b] and len(picked) < n:
                picked.append(by_bucket[b].pop(0))
                rr = True
    return picked


def run_one(key, workers):
    from scripts._harness import instance_dual
    map_name, k, scen, sigma, node_limit = key
    job = {"map": map_name, "k": k, "scenario": scen, "sigma": sigma,
           "node_limit": node_limit, "dt": 8, "dx": 4, "theta": 3}
    job["_workers"] = workers
    return instance_dual_with_workers(job, workers)


def instance_dual_with_workers(job, workers):
    """instance_dual, but with the dual phase given `workers` processes.

    _harness.instance_dual hardcodes processes=1 because it is itself run inside
    an instance-level pool.  Here the parallelism under test is the one *inside*
    compute_bound, so it is called directly.
    """
    from pairdual.bound import compute_bound
    from pairdual.filter import candidate_pairs
    from scripts._harness import load_instance

    grid, dist, _s, _g, paths = load_instance(job)
    pairs = candidate_pairs(grid, paths, dt=job.get("dt", 8), dx=job.get("dx", 4))
    res = compute_bound(
        grid, dist, paths, pairs,
        node_limit=job["node_limit"],
        processes=workers,
        sigma=job.get("sigma", 2),
        group_node_limit=job.get("group_node_limit"),
        theta=job.get("theta", 3),
    )
    return {
        "SIC": res.sic, "L": res.L, "lam": res.lam, "beta2": res.beta2,
        "group_bound": res.group_bound, "binding": res.binding,
        "n_groups": res.n_groups, "n_candidate_pairs": res.n_candidate_pairs,
        "n_evaluated": res.n_evaluated, "n_positive_delta": res.n_positive_delta,
        "n_hit_node_limit": res.n_hit_node_limit,
        "n_group_hit_node_limit": res.n_group_hit_node_limit,
        "n_cardinal_pairs": res.n_cardinal_pairs,
        "sum_delta_pairs": res.sum_delta, "sum_delta_groups": res.sum_delta_groups,
        "max_delta": res.max_delta, "cover_method": res.cover_method,
        "beta2_method": res.beta2_method,
        "edges_digest": _digest(sorted(res.edges)),
        "groups_digest": _digest(sorted((tuple(C), d) for C, d in res.groups)),
        "seconds_dual": round(res.seconds_dual, 2),
    }


def _digest(obj):
    import hashlib
    return hashlib.sha1(
        json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 4, 16, 32])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--instances", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=40.0,
                    help="skip stored instances slower than this on one process")
    ap.add_argument("--sources", nargs="+",
                    default=["results/groups.dual.csv", "results/breadth.dual.csv",
                             "results/gate.csv"])
    ap.add_argument("--out", default=os.path.join(ROOT, "verify", "logs", "07",
                                                  "determinism.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    picked = pick_instances(args.instances, args.max_seconds, args.sources)
    if len(picked) < args.instances:
        print(f"  NOTE: only {len(picked)} stored instances are under "
              f"{args.max_seconds}s on one process; using those.")

    total_cpu = sum(s for _k, s in picked) * args.runs * len(args.workers)
    print(f"  {len(picked)} instances x {len(args.workers)} worker counts "
          f"x {args.runs} runs = {len(picked)*len(args.workers)*args.runs} "
          f"dual computations")
    for (m, k, sc, sg, nl), secs in picked:
        print(f"    {m:24s} k={k:<5d} scen={sc} sigma={sg} N_max={nl} "
              f"({secs:.1f}s stored)")
    print(f"  ~{total_cpu/60:.0f} CPU-minutes; wall clock lower, the big worker "
          f"counts run faster")
    if args.dry_run:
        return 0

    results = {}
    failures = []
    t0 = time.time()
    for idx, (key, _secs) in enumerate(picked, 1):
        label = "|".join(str(x) for x in key)
        base = None
        for w in args.workers:
            for run in range(args.runs):
                got = instance_dual_with_workers(
                    {"map": key[0], "k": key[1], "scenario": key[2],
                     "sigma": key[3], "node_limit": key[4],
                     "dt": 8, "dx": 4, "theta": 3}, w)
                comparable = {kk: vv for kk, vv in got.items() if kk not in TIMING}
                if base is None:
                    base = comparable
                    ref = (w, run)
                else:
                    for field, v in comparable.items():
                        if base[field] != v:
                            failures.append({
                                "instance": label, "field": field,
                                "reference": {"workers": ref[0], "run": ref[1],
                                              "value": base[field]},
                                "differing": {"workers": w, "run": run, "value": v},
                            })
                results.setdefault(label, []).append(
                    {"workers": w, "run": run, "seconds_dual": got["seconds_dual"]})
        status = "identical" if not any(f["instance"] == label for f in failures) \
            else "DIFFERS"
        print(f"  [{idx}/{len(picked)}] {label:52s} {status} "
              f"({time.time()-t0:.0f}s elapsed)")

    out = {
        "provenance": provenance(),
        "commit": git_commit(),
        "worker_counts": args.workers,
        "runs_per_count": args.runs,
        "instances": [{"key": list(k), "stored_seconds": s} for k, s in picked],
        "timings": results,
        "failures": failures,
        "n_computations": len(picked) * len(args.workers) * args.runs,
        "wall_seconds": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)

    print()
    if failures:
        print(f"  DETERMINISM FAILURE: {len(failures)} differing values")
        for f in failures[:20]:
            print(f"    {f['instance']} {f['field']}: "
                  f"{f['reference']['value']} at {f['reference']['workers']}w "
                  f"vs {f['differing']['value']} at {f['differing']['workers']}w")
        return 1
    print(f"  {out['n_computations']} dual computations over "
          f"{len(picked)} instances, worker counts {args.workers}, "
          f"{args.runs} runs each: every compared field identical.")
    print(f"  written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
