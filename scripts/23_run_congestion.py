#!/usr/bin/env python3
"""E1: measure congestion before choosing anything.

Congestion is c = (U - SIC) / SIC, and it is what section 6 organizes every
result along.  The same agent count gives wildly different congestion on
different maps -- in the breadth run den520d at 400 agents sat at c = 0.003
while random-32-32-20 at 400 sat at c = 1.09 -- so a ladder in agent count
samples congestion unevenly, and a density filter can remove a whole regime
without anyone noticing.  E1 measures c on a wide ladder first, and E2's agent
counts are then chosen from the measurement.

PRIMAL ONLY.  SIC costs a shortest-path computation that is already cached; U
needs the solvers.  The dual side is not run here, because nothing in the
selection depends on it and it is the expensive half.

SERIAL, like every other primal phase in this project: LaCAM3 and MAPF-LNS2
take wall-clock budgets, so running several at once silently produces worse
plans.  --workers is accepted and ignored, and says so.

Two modes:
  (default)  run the ladder and write the per-instance CSV
  --select   read that CSV and write tables/instances.csv, the method's Table 1
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (
    primal_lock,  # noqa: E402
    KEY, ROOT, Sink, add_common_args, config_hash, fmt_hms, get_grid, load_done,
    load_instance, load_rows, run_phase, write_manifest,
    resume_done,
    set_run_context,
)

from pairdual.matrix import MAPS, wide_ladder  # noqa: E402

FIELDS = [
    KEY, "map", "k", "scenario", "n_free", "density", "SIC", "U",
    "U_lacam", "U_lns", "primal_source", "primal_note", "congestion",
    "lacam_time", "lns_time", "seed", "seconds_primal", "seconds_total",
    "status", "error",
]


def instance_congestion(job):
    """SIC and U for one instance; c follows from them."""
    from pairdual import primal

    grid, dist, starts, goals, _paths = load_instance(job)
    sic = dist.sic()
    # Both solvers take a wall-clock budget, so two on one machine
    # each get a fraction of the cores they were budgeted and both
    # return a worse U -- a wrong number, not a slower one.
    primal_lock()
    U, secs, detail = primal.best(
        grid, job["map"], job["scenario"], job["k"], starts, goals,
        lacam_time=job["lacam_time"], lns_time=job["lns_time"],
        seed=job.get("seed", 0),
    )
    return {
        "n_free": grid.n,
        "density": round(job["k"] / grid.n, 5),
        "SIC": sic,
        "U": U,
        "U_lacam": detail.get("lacam3"),
        "U_lns": detail.get("mapf-lns2"),
        "primal_source": "mapf-lns2" if detail.get("mapf-lns2") == U else "lacam3",
        "primal_note": "; ".join(
            f"{k}: {v}" for k, v in detail.items() if k.endswith("_error")
        )[:300],
        "congestion": round((U - sic) / sic, 6) if sic else "",
        "seconds_primal": round(secs, 2),
    }


def build_jobs(args):
    jobs = []
    for m in args.maps or MAPS:
        ks = args.agents or wide_ladder(m)
        for k in ks:
            for scen in range(1, args.scenarios + 1):
                j = {"map": m, "k": k, "scenario": scen,
                     "lacam_time": args.lacam_time, "lns_time": args.lns_time,
                     "seed": args.seed}
                j[KEY] = config_hash(j)
                jobs.append(j)
    return jobs


def dry_run(args, jobs):
    per_map = collections.OrderedDict()
    for j in jobs:
        per_map.setdefault(j["map"], set()).add(j["k"])
    print(f"23_run_congestion: {len(jobs)} instances "
          f"({len(per_map)} maps, {args.scenarios} scenarios), primal only")
    for m, ks in per_map.items():
        g = get_grid(m)
        print(f"  {m:24s} n_free={g.n:6d}  k = "
              + ", ".join(str(k) for k in sorted(ks)))
    each = args.lacam_time + args.lns_time
    total = len(jobs) * each
    print(f"\n  primal {len(jobs)} x {each:.0f}s serial -> {fmt_hms(total)}")
    print(f"  TOTAL  ~{fmt_hms(total)}")
    print("  both solvers run to their cutoff on a congested instance, so this "
          "is close to exact rather than an upper bound; sparse instances "
          "finish early and come in under it")


# ------------------------------------------------------------------ selection

def spread_pick(points, n_points, floor=0.01):
    """Choose n_points agent counts whose congestion spreads as widely as the
    map allows.

    `points` is [(k, c), ...] with c > 0.  The two extremes are always taken --
    they set the range the text reports -- and the rest are chosen by
    farthest-point sampling in log c, which is the axis the figures use.  A
    point below `floor` is taken if one exists, because section 6 asks for a
    low-congestion contrast; if none exists that is a property of the map and
    the caller reports it.
    """
    pts = sorted(points, key=lambda t: t[1])
    if len(pts) <= n_points:
        return [k for k, _c in pts]
    chosen = [pts[0], pts[-1]]
    low = [p for p in pts if p[1] < floor]
    if low and low[0] not in chosen:
        chosen.append(low[0])
    while len(chosen) < n_points:
        rest = [p for p in pts if p not in chosen]
        if not rest:
            break
        # the candidate whose log c is farthest from everything already chosen
        best = max(rest, key=lambda p: min(abs(math.log10(p[1]) - math.log10(q[1]))
                                           for q in chosen))
        chosen.append(best)
    return [k for k, _c in sorted(chosen, key=lambda t: t[0])]


def select(args):
    rows = load_rows(args.out)
    if not rows:
        raise SystemExit(f"{args.out} is empty; run E1 first")
    ok = [r for r in rows if r.get("status") == "ok"]
    bad = collections.Counter(r.get("status") for r in rows if r.get("status") != "ok")

    per = {}
    for r in ok:
        try:
            c = float(r["congestion"])
        except (KeyError, TypeError, ValueError):
            continue
        per.setdefault(r["map"], {}).setdefault(int(r["k"]), []).append(c)

    out_rows, report, unreachable = [], [], []
    for m in args.maps or MAPS:
        got = per.get(m)
        if not got:
            report.append((m, [], None, None, "no successful instance"))
            unreachable.append(m)
            continue
        med = {k: statistics.median(v) for k, v in got.items()}
        # a congestion of exactly zero cannot sit on a log axis and carries no
        # information for selection; it is kept in the CSV, not in the choice
        usable = [(k, c) for k, c in sorted(med.items()) if c > 0]
        if not usable:
            report.append((m, [], None, None, "every measured congestion is zero"))
            unreachable.append(m)
            continue
        picked = spread_pick(usable, args.points, floor=args.floor)
        cs = [med[k] for k in picked]
        note = ""
        if max(c for _k, c in usable) < 0.1:
            note = f"cannot reach c >= 0.1 (highest measured {max(c for _k, c in usable):.4f})"
            unreachable.append(m)
        if min(cs) >= args.floor:
            note = (note + "; " if note else "") + \
                f"no point below c = {args.floor} (lowest {min(cs):.4f})"
        report.append((m, picked, min(cs), max(cs), note))
        n_free = int(next(r["n_free"] for r in ok if r["map"] == m))
        for k in picked:
            out_rows.append({
                "map": m,
                "k": k,
                "n_free": n_free,
                "density": round(k / n_free, 5),
                "congestion_median": round(med[k], 6),
                "congestion_min": round(min(got[k]), 6),
                "congestion_max": round(max(got[k]), 6),
                "e1_instances": len(got[k]),
                "primal_budget": (float(ok[0].get("lacam_time") or 0)
                                  + float(ok[0].get("lns_time") or 0)),
            })

    os.makedirs(os.path.dirname(args.table), exist_ok=True)
    # the budget is a column because E1 measures congestion under a cheaper
    # primal than E2 does, so c here and c in table 2 are not the same
    # measurement and a reader must not silently compare them
    cols = ["map", "k", "n_free", "density", "congestion_median",
            "congestion_min", "congestion_max", "e1_instances", "primal_budget"]
    with open(args.table, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    print(f"E1 selection from {len(ok)} usable of {len(rows)} instances"
          + (f", excluded {dict(bad)}" if bad else ""))
    print(f"primal budget: {ok[0].get('lacam_time')}s LaCAM3 + "
          f"{ok[0].get('lns_time')}s MAPF-LNS2 per instance")
    head = f"{'map':24s} {'agent counts chosen':44s} {'c range':>21s}  note"
    print(head)
    print("-" * (len(head) + 30))
    for m, picked, lo, hi, note in report:
        ks = ", ".join(str(k) for k in picked) or "--"
        rng = f"{lo:.4f} .. {hi:.4f}" if lo is not None else "--"
        print(f"{m:24s} {ks:44s} {rng:>21s}  {note}")
    if unreachable:
        print(f"\nmaps that cannot reach c >= 0.1 at any agent count the primal "
              f"can plan for: {', '.join(sorted(set(unreachable)))}")
    print(f"\nwritten to {args.table}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "congestion.csv")
    ap.add_argument("--scenarios", type=int, default=3)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--agents", type=int, nargs="*", default=None)
    ap.add_argument("--lacam-time", type=float, default=30.0)
    ap.add_argument("--lns-time", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", action="store_true",
                    help="write tables/instances.csv from an existing run")
    ap.add_argument("--points", type=int, default=5,
                    help="agent counts to select per map (at least five)")
    ap.add_argument("--floor", type=float, default=0.01,
                    help="a selected point below this gives the low-c contrast")
    ap.add_argument("--table", default=os.path.join(ROOT, "tables", "instances.csv"))
    args = ap.parse_args()
    set_run_context(args)

    if args.select:
        select(args)
        return

    jobs = build_jobs(args)
    if args.limit:
        jobs = jobs[: args.limit]
    if args.dry_run:
        dry_run(args, jobs)
        return

    if args.workers and args.workers > 1:
        print(f"  NOTE: --workers {args.workers} ignored. The primal solvers take "
              f"wall-clock budgets; running several at once makes their plans "
              f"worse. This phase is serial.")
    have = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in have]
    counts = {"done": 0, "error": 0, "timeout": 0, "skipped": len(jobs) - len(todo)}
    sink = Sink(args.out, FIELDS)
    t0 = time.time()

    def on_result(job, res):
        counts[{"ok": "done"}.get(res["status"], res["status"])] += 1
        sink.write({**job, **res})
        print(f"  {job['map']:22s} k={job['k']:5d} s={job['scenario']:2d} "
              f"{res['status']:8s} U={res.get('U')} c={res.get('congestion')} "
              f"{res.get('seconds_total')}s", flush=True)

    run_phase(todo, instance_congestion, 1, args.timeout, False, on_result)
    sink.close()
    print(f"23_run_congestion: {counts} in {fmt_hms(time.time() - t0)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
