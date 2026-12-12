#!/usr/bin/env python3
"""How much does U still fall as the primal budget grows?

A weaker U inflates (U - SIC) and so understates rho_hat everywhere.  This
sweeps the budget on one configuration per map and records U for each solver
separately, so the analysis can say what budget the headline numbers need.

Serial by construction: these are wall-clock budgets.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (
    primal_lock,  # noqa: E402
    KEY, Sink, add_common_args, config_hash, fmt_hms, load_done, load_instance,
    run_phase, write_manifest,
    resume_done,
    set_run_context,
)

from pairdual.matrix import MAPS, ladder  # noqa: E402

FIELDS = [
    KEY, "map", "k", "scenario", "budget", "seed", "SIC", "U", "U_lacam",
    "U_lns", "primal_source", "primal_note", "gap_over_sic", "seconds_primal",
    "seconds_total",
    "status", "error",
]
BUDGETS = (10, 30, 60, 120, 300)


def work(job):
    from pairdual import primal

    grid, dist, starts, goals, _paths = load_instance(job)
    # Both solvers take a wall-clock budget, so two on one machine
    # each get a fraction of the cores they were budgeted and both
    # return a worse U -- a wrong number, not a slower one.
    primal_lock()
    U, secs, detail = primal.best(
        grid, job["map"], job["scenario"], job["k"], starts, goals,
        lacam_time=job["budget"], lns_time=job["budget"], seed=job.get("seed", 0),
    )
    sic = dist.sic()
    return {
        "SIC": sic,
        "U": U,
        "U_lacam": detail.get("lacam3"),
        "U_lns": detail.get("mapf-lns2"),
        "primal_source": "mapf-lns2" if detail.get("mapf-lns2") == U else "lacam3",
        "primal_note": "; ".join(
            f"{k}: {v}" for k, v in detail.items() if k.endswith("_error"))[:300],
        "gap_over_sic": round((U - sic) / sic, 6) if sic else "",
        "seconds_primal": round(secs, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "primal_budget.csv")
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--budgets", type=float, nargs="+", default=list(BUDGETS))
    ap.add_argument("--scenarios", type=int, default=1)
    ap.add_argument("--agents", type=int, default=None,
                    help="agent count; default is the top of each map's ladder")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_run_context(args)

    jobs = []
    for m in args.maps or MAPS:
        k = args.agents or max(ladder(m))
        for scen in range(1, args.scenarios + 1):
            for b in args.budgets:
                job = {"map": m, "k": k, "scenario": scen, "budget": b,
                       "seed": args.seed}
                job[KEY] = config_hash(job)
                jobs.append(job)
    if args.limit:
        jobs = jobs[: args.limit]
    done = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in done]

    if args.dry_run:
        print(f"22_run_primal_budget: {len(jobs)} runs "
              f"({len(args.maps or MAPS)} maps x {args.scenarios} scenarios x "
              f"{len(args.budgets)} budgets), {len(todo)} not yet done")
        for m in args.maps or MAPS:
            print(f"  {m:24s} k={args.agents or max(ladder(m)):5d} "
                  f"budgets={[int(b) for b in args.budgets]}")
        # both solvers run to their cutoff, so the budget IS the measured time
        total = sum(2 * j["budget"] for j in todo)
        print(f"\n  each run costs 2 x budget (LaCAM3 then MAPF-LNS2, both "
              f"anytime and both run to the cutoff)")
        print(f"  all serial -> {fmt_hms(total)}")
        return

    sink = Sink(args.out, FIELDS)
    counts = {"done": 0, "error": 0, "timeout": 0, "skipped": len(jobs) - len(todo)}
    t0 = time.time()

    def on_result(job, res):
        key = {"ok": "done"}.get(res["status"], res["status"])
        counts[key] = counts.get(key, 0) + 1
        sink.write({**job, **res})
        print(f"  {job['map']:22s} k={job['k']:4d} budget={job['budget']:5.0f}s "
              f"{res['status']} U={res.get('U')} lacam={res.get('U_lacam')} "
              f"lns={res.get('U_lns')}", flush=True)

    run_phase(todo, work, 1, args.timeout, False, on_result)
    sink.close()
    print(f"22_run_primal_budget: {counts} in {fmt_hms(time.time() - t0)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
