#!/usr/bin/env python3
"""E7: the lower bound EECBS maintains, beside SIC and this method's L.

No claim of tightness is made in either direction.  EECBS is a bounded-
suboptimal search and the bound it carries is of search origin; L here is of
relaxation origin.  The comparison shows what each gives where both exist,
which is only on small instances -- EECBS terminates far below the agent counts
at which this method makes its claim, and that limit is part of the result.

Branch-and-cut-and-price is NOT part of this stage.  `tables/baselines.csv`
carries its column marked "not evaluated" so the text can say so plainly
rather than leaving a reader to wonder where it went.

SERIAL: EECBS takes a wall-clock cutoff, so whether it terminates within that
cutoff must not depend on how loaded the machine is.
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, ROOT, Sink, add_common_args, config_hash, fmt_hms, load_done,
    load_instance, load_rows, primal_lock, run_phase, write_manifest,
    resume_done,
    set_run_context,
)

from pairdual.eecbs import BIN as EECBS_BIN  # noqa: E402
from pairdual.matrix import CALIBRATION_KS, CALIBRATION_MAPS  # noqa: E402

FIELDS = [
    KEY, "map", "k", "scenario", "eecbs_time", "suboptimality",
    "SIC", "eecbs_lb", "eecbs_cost", "eecbs_status", "eecbs_note",
    "seconds_eecbs", "seconds_total", "status", "error",
]


def work(job):
    """One EECBS run.  Takes the machine-wide primal lock.

    EECBS is not a primal solver, but the lock is really "one wall-clock
    budgeted solver at a time on this machine", and EECBS is budgeted by
    `eecbs_time`.  Sharing the machine with E2's primal phase would degrade the
    lower bound this reports into Table 4 for a reason that has nothing to do
    with EECBS.
    """
    from pairdual import eecbs

    primal_lock()
    _grid, dist, _s, _g, _p = load_instance(job)
    lb, cost, secs, st, note = eecbs.lower_bound(
        job["map"], job["scenario"], job["k"],
        time_limit=job["eecbs_time"], suboptimality=job["suboptimality"],
    )
    sic = dist.sic()
    if lb < sic:
        # SIC is a lower bound on C* by construction, so a smaller value from
        # EECBS means one of the two is being read wrongly.  Loud, not silent.
        raise RuntimeError(
            f"EECBS lower bound {lb} is below SIC {sic} on {job['map']} "
            f"k={job['k']} scen={job['scenario']}; the column being read is "
            f"probably not the lower bound ({note})")
    return {
        "SIC": sic,
        "eecbs_lb": lb,
        "eecbs_cost": "" if cost is None else cost,
        "eecbs_status": st,
        "eecbs_note": note,
        "seconds_eecbs": round(secs, 2),
    }


def build_jobs(args):
    if args.configs:
        cells = [(s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1]))
                 for s in args.configs]
    else:
        cells = [(m, k) for m in (args.maps or CALIBRATION_MAPS)
                 for k in (args.agents or CALIBRATION_KS)]
    jobs = []
    for m, k in cells:
        for scen in range(1, args.scenarios + 1):
            j = {"map": m, "k": k, "scenario": scen,
                 "eecbs_time": args.eecbs_time,
                 "suboptimality": args.suboptimality}
            j[KEY] = config_hash(j)
            jobs.append(j)
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "eecbs.csv")
    ap.add_argument("--scenarios", type=int, default=5)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--agents", type=int, nargs="*", default=None)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--eecbs-time", type=float, default=60.0)
    ap.add_argument("--suboptimality", type=float, default=1.2)
    args = ap.parse_args()
    set_run_context(args)

    jobs = build_jobs(args)
    if args.limit:
        jobs = jobs[: args.limit]
    done = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in done]

    if args.dry_run:
        cells = sorted({(j["map"], j["k"]) for j in jobs})
        print(f"29_run_eecbs: {len(jobs)} instances over {len(cells)} cells, "
              f"{len(todo)} not yet done, suboptimality {args.suboptimality}")
        for m in sorted({c[0] for c in cells}):
            print(f"  {m:24s} k={[c[1] for c in cells if c[0] == m]}")
        print(f"\n  serial, worst case {args.eecbs_time:.0f}s each "
              f"-> upper bound {fmt_hms(len(todo) * args.eecbs_time)}")
        print("  EECBS returns early on instances it solves, so the real cost "
              "is lower; the bound above is every instance timing out")
        if not os.path.exists(EECBS_BIN):
            print(f"  WARNING: {EECBS_BIN} is missing -- run "
                  f"scripts/02_build_external.sh first")
        return

    if not os.path.exists(EECBS_BIN):
        raise SystemExit(
            f"EECBS binary missing: {EECBS_BIN}\n"
            f"  bash scripts/02_build_external.sh")

    counts = {"done": 0, "error": 0, "timeout": 0, "skipped": len(jobs) - len(todo)}
    sink = Sink(args.out, FIELDS)
    t0 = time.time()

    def on_result(job, res):
        counts[{"ok": "done"}.get(res["status"], res["status"])] += 1
        sink.write({**job, **res})
        print(f"  {job['map']:22s} k={job['k']:5d} s={job['scenario']:2d} "
              f"{res['status']:8s} lb={res.get('eecbs_lb')} "
              f"cost={res.get('eecbs_cost')} {res.get('seconds_total')}s",
              flush=True)

    run_phase(todo, work, 1, args.timeout, False, on_result)
    sink.close()
    rows = [r for r in load_rows(args.out) if r.get("status") == "ok"]
    st = collections.Counter(r.get("eecbs_status") for r in rows)
    print(f"29_run_eecbs: {counts} in {fmt_hms(time.time() - t0)}")
    print(f"  EECBS outcome: {dict(st)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
