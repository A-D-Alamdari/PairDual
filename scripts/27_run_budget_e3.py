#!/usr/bin/env python3
"""E3: how much of rho_hat is a statement about the primal budget.

rho_hat = (L - SIC) / (U - SIC), and U sits in the denominator, so a weaker
plan inflates U - SIC and understates the result.  The breadth run showed U
still falling at 300 s, which means every headline number in the text depends
on a budget that has not converged.  E3 measures that dependence directly.

WHAT VARIES AND WHAT DOES NOT.  Only the primal budget varies.  L is produced
by the deterministic dual side and does not depend on the primal at all, so it
is READ FROM E2 and held fixed while U moves.  Nothing else in the expression
changes, which is what makes this an isolation rather than a comparison of two
runs.  22_run_primal_budget did the same sweep on one seed without L; this adds
the seeds and the join.

BUDGETS ARE SIDE BUDGETS.  Section 6 gives the primal side 300 s, meaning
LaCAM3 and MAPF-LNS2 together.  So a budget of b here gives each solver b/2,
and the four settings are 60, 120, 300 and 600 s of primal side.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, ROOT, Sink, add_common_args, assert_admissible, config_hash,
    fmt_hms, load_done, primal_lock,
    load_instance, load_rows, run_phase, write_manifest,
    resume_done,
    set_run_context,
)

BUDGETS = (60.0, 120.0, 300.0, 600.0)

FIELDS = [
    KEY, "map", "k", "scenario", "seed", "primal_budget", "lacam_time",
    "lns_time", "SIC", "U", "U_lacam", "U_lns", "primal_source", "primal_note",
    "seconds_primal", "seconds_total", "status", "error",
]
OUT_FIELDS = [
    "map", "k", "scenario", "primal_budget", "seeds", "U_by_seed",
    "SIC", "L", "U", "gamma", "c", "rho_hat", "n_seeds_ok",
]


def work(job):
    """One primal run at one budget.  Takes the machine-wide primal lock, for
    the reason `_harness.primal_lock` gives: two wall-clock-budgeted solvers on
    one machine both return a worse U.  E3 varies the budget, so it is the one
    experiment where a stolen fraction of the machine is indistinguishable from
    the effect being measured."""
    from pairdual import primal

    primal_lock()
    grid, dist, starts, goals, _paths = load_instance(job)
    U, secs, detail = primal.best(
        grid, job["map"], job["scenario"], job["k"], starts, goals,
        lacam_time=job["lacam_time"], lns_time=job["lns_time"], seed=job["seed"],
    )
    return {
        "SIC": dist.sic(),
        "U": U,
        "U_lacam": detail.get("lacam3"),
        "U_lns": detail.get("mapf-lns2"),
        "primal_source": "mapf-lns2" if detail.get("mapf-lns2") == U else "lacam3",
        "primal_note": "; ".join(
            f"{k}: {v}" for k, v in detail.items() if k.endswith("_error"))[:300],
        "seconds_primal": round(secs, 2),
    }


def top_config_per_map(main_csv, override=None):
    """The most congested configuration of each map in E2."""
    if override:
        return [(s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1])) for s in override]
    rows = [r for r in load_rows(main_csv)
            if r.get("status_dual") == "ok" and r.get("c") not in (None, "")]
    if not rows:
        raise SystemExit(
            f"{main_csv} has no usable rows. E3 is defined on 'one "
            f"configuration per map, chosen at that map's highest congestion "
            f"in E2', so E2 must run first. Pass --configs map:k to override.")
    per = collections.defaultdict(list)
    for r in rows:
        per[(r["map"], int(float(r["k"])))].append(float(r["c"]))
    best = {}
    for (m, k), cs in per.items():
        c = statistics.median(cs)
        if m not in best or c > best[m][1]:
            best[m] = ((m, k), c)
    return [v[0] for v in best.values()]


def build_jobs(args, configs):
    jobs = []
    for m, k in configs:
        for scen in range(1, args.scenarios + 1):
            for b in args.budgets:
                for seed in range(args.seeds):
                    j = {"map": m, "k": k, "scenario": scen, "seed": seed,
                         "primal_budget": b,
                         "lacam_time": b / 2.0, "lns_time": b / 2.0}
                    j[KEY] = config_hash(j)
                    jobs.append(j)
    return jobs


def assemble(args, configs):
    """Join E2's L to each budget's U; L is fixed, only U moves."""
    lut = {}
    for r in load_rows(args.main):
        if r.get("status_dual") == "ok" and r.get("L") not in (None, ""):
            lut[(r["map"], int(float(r["k"])), int(float(r["scenario"])))] = (
                float(r["L"]), float(r["SIC"]))
    per = collections.defaultdict(list)
    for r in load_rows(args.out):
        if r.get("status") == "ok":
            per[(r["map"], int(float(r["k"])), int(float(r["scenario"])),
                 float(r["primal_budget"]))].append(r)

    rows = []
    for (m, k, scen, b), g in sorted(per.items()):
        us = [float(x["U"]) for x in g if x.get("U")]
        if not us:
            continue
        U = statistics.median(us)
        got = lut.get((m, k, scen))
        L, sic = got if got else (None, float(g[0]["SIC"]))
        gap = U - sic
        rows.append({
            "map": m, "k": k, "scenario": scen, "primal_budget": b,
            "seeds": ",".join(x["seed"] for x in sorted(g, key=lambda y: int(y["seed"]))),
            "U_by_seed": ",".join(x["U"] for x in sorted(g, key=lambda y: int(y["seed"]))),
            "SIC": int(sic), "L": "" if L is None else int(L),
            "U": int(U) if float(U).is_integer() else U,
            "c": round(gap / sic, 6) if sic else "",
            "rho_hat": round((L - sic) / gap, 6) if (L is not None and gap > 0) else "",
            "n_seeds_ok": len(us),
        })
    path = os.path.splitext(args.out)[0] + ".joined.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            # Written with a raw DictWriter rather than through a Sink.  The
            # per-seed rows this runner writes during the run carry no L -- E3
            # measures the primal budget -- but THIS join brings E2's L back
            # together with its own U, so it is the one place in E3 where the
            # guarantee is checkable.
            assert_admissible(r, where=f"27_run_budget_e3 join "
                                       f"{r.get('map')} k={r.get('k')} "
                                       f"scen={r.get('scenario')} "
                                       f"budget={r.get('primal_budget')}")
            w.writerow(r)
    missing = sum(1 for r in rows if r["L"] == "")
    if missing:
        print(f"  NOTE: {missing} rows have no L from E2, so no rho_hat; "
              f"U and c are still reported for them")
    return path, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "budget_e3.csv")
    ap.add_argument("--scenarios", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budgets", type=float, nargs="+", default=list(BUDGETS))
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--main", default=os.path.join(ROOT, "results", "main.csv"))
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()
    set_run_context(args)

    configs = top_config_per_map(args.main, args.configs)
    jobs = build_jobs(args, configs)
    if args.limit:
        jobs = jobs[: args.limit]

    if args.dry_run:
        # ELAPSED, NOT THE SUM.  `primal_budget` is the two solvers'
        # limits added together and they run concurrently, so a job occupies
        # the machine for half of it, so the projection is the elapsed time and
        # not the sum.
        total = sum(j["primal_budget"] for j in jobs) / 2.0
        print(f"27_run_budget_e3: {len(jobs)} primal runs over "
              f"{len(configs)} configurations x {args.scenarios} scenarios "
              f"x {len(args.budgets)} budgets x {args.seeds} seeds")
        print("  " + ", ".join(f"{m} k={k}" for m, k in configs))
        print(f"  budgets: "
              + ", ".join(f"{b / 2:.0f}s elapsed (stored {b:.0f}s)"
                          for b in args.budgets))
        print(f"\n  primal {fmt_hms(total)} serial   (all of it; the dual is "
              f"not re-run, L comes from E2)")
        print(f"  TOTAL  ~{fmt_hms(total)}")
        return

    if args.assemble_only:
        path, rows = assemble(args, configs)
        print(f"27_run_budget_e3: assembled {len(rows)} rows -> {path}")
        return

    have = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in have]
    counts = {"done": 0, "error": 0, "timeout": 0, "skipped": len(jobs) - len(todo)}
    sink = Sink(args.out, FIELDS)
    t0 = time.time()

    def on_result(job, res):
        counts[{"ok": "done"}.get(res["status"], res["status"])] += 1
        sink.write({**job, **res})
        print(f"  {job['map']:22s} k={job['k']:5d} s={job['scenario']:2d} "
              f"b={job['primal_budget']:5.0f}s seed={job['seed']} "
              f"{res['status']:8s} U={res.get('U')} "
              f"{res.get('seconds_total')}s", flush=True)

    run_phase(todo, work, 1, args.timeout, False, on_result)
    sink.close()
    path, rows = assemble(args, configs)
    counts["rows"] = len(rows)
    print(f"27_run_budget_e3: {counts} in {fmt_hms(time.time() - t0)}")
    print(f"  joined table -> {path}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
