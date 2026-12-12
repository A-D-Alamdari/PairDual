#!/usr/bin/env python3
"""E8: the dual bound BCP2-MAPF maintains, beside SIC, EECBS and this method's L.

It runs BCP2-MAPF, a branch-and-cut-and-price solver, over a named set of
instances and records the dual bound, the primal cost, the status and the time.

BCP is internal to a solver, as the text says.  What it offers here is a strong
relaxation bound to place beside a cheap external one, so the comparison is
between what each costs and what each proves, not a claim that one replaces the
other.

SERIAL: BCP2 takes a wall-clock cutoff, so whether it closes an instance within
that cutoff must not depend on how loaded the machine is.  The primal lock is
taken for the same reason it is taken in 29_run_eecbs.py.
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, Sink, add_common_args, config_hash, fmt_hms, load_rows,
    load_instance, primal_lock, resume_done, run_phase, set_run_context,
    write_manifest,
)

from pairdual.bcp2 import BIN as BCP2_BIN  # noqa: E402

FIELDS = [
    KEY, "map", "k", "scenario", "time_limit",
    "SIC", "bcp2_dual", "bcp2_primal", "bcp2_status", "bcp2_note",
    "seconds_bcp2", "seconds_total", "status", "error",
]


def work(job):
    """One BCP2 run.  Takes the machine-wide wall-clock-budgeted-solver lock."""
    from pairdual import bcp2

    primal_lock()
    _grid, dist, _s, _g, _p = load_instance(job)
    dual, primal, secs, st, note = bcp2.lower_bound(
        job["map"], job["scenario"], job["k"], time_limit=job["time_limit"],
    )
    sic = dist.sic()
    if dual < sic - 1e-6:
        # SIC lower-bounds C* by construction, so a smaller dual means the
        # number being read is not the dual.  Loud, not silent -- the same
        # guard 29_run_eecbs.py applies to the EECBS column.
        raise RuntimeError(
            f"BCP2 dual {dual} is below SIC {sic} on {job['map']} "
            f"k={job['k']} scen={job['scenario']}; the value being parsed is "
            f"probably not the dual bound ({note})")
    return {
        "SIC": sic,
        "bcp2_dual": int(round(dual)),
        "bcp2_primal": "" if primal is None else int(round(primal)),
        "bcp2_status": st,
        "bcp2_note": note,
        "seconds_bcp2": round(secs, 2),
    }


def build_jobs(args):
    cells = [(s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1]))
             for s in (args.configs or [])]
    jobs = []
    for m, k in cells:
        for scen in range(1, args.scenarios + 1):
            j = {"map": m, "k": k, "scenario": scen,
                 "time_limit": args.time_limit}
            j[KEY] = config_hash(j)
            jobs.append(j)
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "bcp2.csv")
    ap.add_argument("--scenarios", type=int, default=5)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    set_run_context(args)

    jobs = build_jobs(args)
    if args.limit:
        jobs = jobs[: args.limit]
    done = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in done]

    if args.dry_run:
        cells = sorted({(j["map"], j["k"]) for j in jobs})
        print(f"51_run_bcp2: {len(jobs)} instances over {len(cells)} cells, "
              f"{len(todo)} not yet done, cutoff {args.time_limit:.0f}s")
        for m in sorted({c[0] for c in cells}):
            print(f"  {m:24s} k={[c[1] for c in cells if c[0] == m]}")
        print(f"\n  serial, worst case -> upper bound "
              f"{fmt_hms(len(todo) * args.time_limit)}")
        print("  BCP2 returns early on instances it closes, so the real cost "
              "is lower; the bound above is every instance timing out")
        if not os.path.exists(BCP2_BIN):
            print(f"  WARNING: {BCP2_BIN} is missing -- run "
                  f"scripts/02_build_external.sh first")
        return

    if not os.path.exists(BCP2_BIN):
        raise SystemExit(
            f"BCP2-MAPF binary missing: {BCP2_BIN}\n"
            f"  bash scripts/02_build_external.sh")

    counts = {"done": 0, "error": 0, "timeout": 0,
              "skipped": len(jobs) - len(todo)}
    sink = Sink(args.out, FIELDS)
    t0 = time.time()

    def on_result(job, res):
        counts[{"ok": "done"}.get(res["status"], res["status"])] += 1
        sink.write({**job, **res})
        print(f"  {job['map']:22s} k={job['k']:5d} s={job['scenario']:2d} "
              f"{res['status']:8s} dual={res.get('bcp2_dual')} "
              f"SIC={res.get('SIC')} {res.get('seconds_bcp2')}s "
              f"{str(res.get('bcp2_status'))[:34]}", flush=True)

    run_phase(todo, work, 1, args.timeout, False, on_result)
    sink.close()
    rows = [r for r in load_rows(args.out) if r.get("status") == "ok"]
    st = collections.Counter(r.get("bcp2_status") for r in rows)
    print(f"51_run_bcp2: {counts} in {fmt_hms(time.time() - t0)}")
    print(f"  BCP2 outcome: {dict(st)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
