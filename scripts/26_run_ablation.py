#!/usr/bin/env python3
"""E6: the ablations, on the congested configurations.

DUAL-ONLY, AND THAT IS WHY IT IS CHEAP.  Every setting varied here
-- filter widths, node limit, cover variant -- is a parameter of
the dual side.  U is a property of the instance and the primal budget, neither
of which changes, so U is READ FROM E2 rather than recomputed.  Recomputing it
would cost three primal runs per instance per setting and could only introduce
a difference that has nothing to do with the ablation.

The cover variants cost no run at all.  A cover is a pure function of the
weighted edge set, so one dual pass yields the matching alone, the branch and
bound alone, and their maximum, from the same edges.

Groups produced here:
  filter        (dt, dx) in {(4,2), (8,4), (16,8)}      default (8,4)
  node_limit    N_max in {500, 2000, 8000}              default 2000
  cover         matching | bnb | max                    default max

There is no sigma group: beta_3 is not part of the method, so with no cluster
phase sigma changes nothing the dual computes.  `sigma` stays in FIELDS and in
DEFAULTS so that every row states which value it ran at, and DEFAULTS records 2
because 2 is exactly "no cluster phase".

The components group of the method's table 5 is assembled by the table writer
from these rows: beta_1 is `lam` and beta_2 is `beta2`.  Both are recorded --
FIELDS below carries `beta2`, `beta2_method`, `n_cardinal_pairs` and `binding`,
so the group has two components to compare and their maximum.
"""
from __future__ import annotations

import argparse
import collections
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, ROOT, Sink, add_common_args, config_hash, estimate_dual_seconds,
    fmt_hms, history, load_done, load_instance, load_rows, run_phase,
    write_manifest,
    resume_done,
    set_run_context,
)

# section 6 fixes these; the ablation varies one at a time against them
DEFAULTS = dict(dt=8, dx=4, node_limit=2000, sigma=2)
# E6's own sweep: one narrower than Section 4's (8,4), one wider.  The
# optional filter-width study asks for the LOSS CURVE at narrower widths, which
# needs more points than an ablation does, so it is passed in with --filters
# rather than changed here: E6 must stay reproducible at its own defaults.
FILTERS = [(4, 2), (8, 4), (16, 8)]
NODE_LIMITS = [500, 2000, 8000]

FIELDS = [
    KEY, "group", "setting", "map", "k", "scenario",
    "dt", "dx", "node_limit", "sigma", "n_free",
    "SIC", "L", "lam", "beta2", "beta2_method", "n_cardinal_pairs", "binding", "mdd_bytes", "seconds_mdd", "group_bound", "beta1", "beta3",
    "cover_matching", "cover_bnb", "cover_max", "cover_method",
    "sum_delta_pairs", "sum_delta_groups", "n_groups",
    "n_candidate_pairs", "n_evaluated", "n_positive_delta", "n_hit_node_limit",
    "seconds_dual", "seconds_groups", "seconds_total", "status", "error",
]


def instance_dual_ablation(job):
    """One dual run at one setting, plus the cover variants from its edges."""
    from pairdual.bound import compute_bound
    from pairdual.cover import bnb_bound, greedy_matching_bound
    from pairdual.filter import candidate_pairs

    grid, dist, _s, _g, paths = load_instance(job)
    pairs = candidate_pairs(grid, paths, dt=job["dt"], dx=job["dx"])
    res = compute_bound(
        grid, dist, paths, pairs,
        node_limit=job["node_limit"], processes=1, sigma=job["sigma"],
        group_node_limit=job["node_limit"],
    )
    out = {
        "n_free": grid.n,
        "SIC": res.sic,
        "L": res.L,
        "lam": res.lam,
        "beta2": res.beta2,
        "beta2_method": res.beta2_method,
        "n_cardinal_pairs": res.n_cardinal_pairs,
        "binding": res.binding,
        "mdd_bytes": res.mdd_bytes,
        "seconds_mdd": res.seconds_mdd,
        "beta2_component": res.beta2,
        "group_bound": res.group_bound,
        "beta1": res.lam,
        "beta3": res.group_bound,
        "n_groups": res.n_groups,
        "sum_delta_pairs": res.sum_delta,
        "sum_delta_groups": res.sum_delta_groups,
        "n_candidate_pairs": res.n_candidate_pairs,
        "n_evaluated": res.n_evaluated,
        "n_positive_delta": res.n_positive_delta,
        "n_hit_node_limit": res.n_hit_node_limit,
        "cover_method": res.cover_method,
        "seconds_dual": round(res.seconds_dual, 2),
        "seconds_groups": round(res.seconds_groups, 2),
    }
    if job.get("cover_variants"):
        match = greedy_matching_bound(res.edges)
        bnb, _how = bnb_bound(res.edges)
        out["cover_matching"] = match
        out["cover_bnb"] = "" if bnb is None else bnb
        out["cover_max"] = match if bnb is None else max(match, bnb)
    return out


def congested_configs(main_csv, n=3, override=None):
    """The n most congested configurations of E2, by median c."""
    if override:
        out = []
        for spec in override:
            m, k = spec.rsplit(":", 1)
            out.append((m, int(k)))
        return out
    rows = [r for r in load_rows(main_csv)
            if r.get("status_dual") == "ok" and r.get("c") not in (None, "")]
    if not rows:
        raise SystemExit(
            f"{main_csv} has no usable rows. E2 must run first -- the "
            f"ablations are defined on 'the three most congested "
            f"configurations from E2', which is a measurement, not a guess.\n"
            f"Pass --configs map:k map:k map:k to override.")
    per = collections.defaultdict(list)
    for r in rows:
        per[(r["map"], int(r["k"]))].append(float(r["c"]))
    ranked = sorted(per.items(), key=lambda kv: -statistics.median(kv[1]))
    return [key for key, _ in ranked[:n]]


def build_jobs(args, configs):
    jobs = []
    seen = set()

    def add(group, setting, m, k, scen, **over):
        p = dict(DEFAULTS)
        p.update(over)
        j = {"map": m, "k": k, "scenario": scen, "dual_processes": 1, **p}
        j[KEY] = config_hash(j)
        # the default setting is shared by every group; run it once and let the
        # table writer reference it from each
        if j[KEY] in seen:
            return
        seen.add(j[KEY])
        j["group"], j["setting"] = group, setting
        j["cover_variants"] = (p["dt"], p["dx"], p["node_limit"], p["sigma"]) == (
            DEFAULTS["dt"], DEFAULTS["dx"], DEFAULTS["node_limit"], DEFAULTS["sigma"])
        jobs.append(j)

    for m, k in configs:
        for scen in range(1, args.scenarios + 1):
            for dt, dx in FILTERS:
                add("filter", f"dt={dt},dx={dx}", m, k, scen, dt=dt, dx=dx)
            for n in NODE_LIMITS:
                add("node_limit", f"N={n}", m, k, scen, node_limit=n)
    return jobs


def dry_run(args, jobs, configs):
    hist = history()
    print(f"26_run_ablation: {len(jobs)} dual runs over {len(configs)} "
          f"configurations x {args.scenarios} scenarios")
    print(f"  configurations: "
          + ", ".join(f"{m} k={k}" for m, k in configs))
    print("  U is read from E2, not recomputed: no primal run in this experiment")
    total = 0.0
    unmeasured = 0
    by_setting = collections.Counter((j["group"], j["setting"]) for j in jobs)
    for (group, setting), n in sorted(by_setting.items()):
        est_each = []
        for m, k in configs:
            est, _how = estimate_dual_seconds(m, k, DEFAULTS["sigma"], hist)
            if est is None:
                unmeasured += 1
                continue
            # a smaller node limit is cheaper; the measured sigma = 2 time is
            # the only anchor available and every job runs at sigma = 2
            est_each.append(est)
        if est_each:
            total += statistics.mean(est_each) * n
    print(f"\n  dual {fmt_hms(total)} cpu / {args.workers} workers "
          f"-> {fmt_hms(total / max(1, args.workers))} wall")
    print(f"  TOTAL ~{fmt_hms(total / max(1, args.workers))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "ablation.csv")
    ap.add_argument("--scenarios", type=int, default=10)
    ap.add_argument("--configs", nargs="*", default=None,
                    help="override the E2 selection, as map:k")
    ap.add_argument("--n-configs", type=int, default=3)
    ap.add_argument("--main", default=os.path.join(ROOT, "results", "main.csv"))
    ap.add_argument("--filters", nargs="*", default=None,
                    help="override the filter-width sweep, as dt,dx pairs: "
                         "--filters 1,1 2,1 4,2 8,4 . Used by the optional "
                         "loss-curve study; E6 itself uses FILTERS above.")
    args = ap.parse_args()
    if args.filters:
        global FILTERS
        FILTERS = [tuple(int(x) for x in f.split(",")) for f in args.filters]
        print(f"26_run_ablation: filter sweep overridden to {FILTERS}")
    set_run_context(args)

    configs = congested_configs(args.main, args.n_configs, args.configs)
    jobs = build_jobs(args, configs)
    if args.limit:
        jobs = jobs[: args.limit]
    if args.dry_run:
        dry_run(args, jobs, configs)
        return

    have = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in have]
    counts = {"done": 0, "error": 0, "timeout": 0,
              "skipped": len(jobs) - len(todo)}
    sink = Sink(args.out, FIELDS)
    t0 = time.time()

    def on_result(job, res):
        counts[{"ok": "done"}.get(res["status"], res["status"])] += 1
        sink.write({**job, **res})
        print(f"  {job['group']:10s} {job['setting']:14s} {job['map']:20s} "
              f"k={job['k']:5d} s={job['scenario']:2d} {res['status']:8s} "
              f"L-SIC={(int(res['L']) - int(res['SIC'])) if res.get('L') else '-'} "
              f"{res.get('seconds_total')}s", flush=True)

    run_phase(todo, instance_dual_ablation, args.workers, args.timeout, True, on_result)
    sink.close()
    print(f"26_run_ablation: {counts} in {fmt_hms(time.time() - t0)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
