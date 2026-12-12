#!/usr/bin/env python3
"""rho vs rho_hat on instances an optimal solver can close.

Everything here is serial: both the optimal solver and the primal solvers take
wall-clock cutoffs, and whether CBSH2-RTC closes within its cutoff must not
depend on how loaded the machine is.  --workers is accepted and ignored, and
says so.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, Sink, add_common_args, config_hash, fmt_hms, load_done, load_rows,
    run_phase, write_manifest,
    resume_done,
    set_run_context,
)

from pairdual.calibration import calibrate  # noqa: E402
from pairdual.matrix import CALIBRATION_KS, CALIBRATION_MAPS, calibration_matrix  # noqa: E402
from pairdual.optimal import BIN as CBS_BIN  # noqa: E402

FIELDS = [
    KEY, "map", "k", "scenario", "sigma", "node_limit", "opt_time",
    "lacam_time", "lns_time", "n_free", "SIC", "L", "U", "gamma", "C_star", "C_lb",
    "opt_solved", "rho", "rho_hat", "rho_upper", "understatement",
    "U_over_Cstar", "congestion", "lam", "beta2", "beta2_method", "n_cardinal_pairs", "binding", "mdd_bytes", "seconds_mdd", "group_bound", "U_lacam", "U_lns",
    "n_candidate_pairs", "n_positive_delta", "sum_delta_pairs",
    "seconds_dual", "seconds_primal", "seconds_opt", "seconds_total",
    "status", "error",
]


def unclosed_in(path):
    """(map, k, scenario) the optimal solver did NOT close in a prior run.

    C* is exact, so an instance the solver already closed cannot change at a
    longer cutoff: recomputing it would be a re-run of a settled result and
    would spend the whole budget confirming what is already known.  Only the
    unclosed instances can turn into new rho values, and they are exactly the
    congested end that the 60 s calibration could not reach.
    """
    rows = load_rows(path)
    if not rows:
        raise SystemExit(f"{path} is absent or empty; nothing to select from")
    seen, closed = set(), set()
    for r in rows:
        try:
            key = (r["map"], int(float(r["k"])), int(float(r["scenario"])))
        except (KeyError, TypeError, ValueError):
            continue
        seen.add(key)
        if str(r.get("opt_solved")) == "1":
            closed.add(key)
    return seen - closed, len(closed), len(seen)


def work(job):
    return calibrate(
        job["map"], job["scenario"], job["k"],
        node_limit=job["node_limit"], sigma=job["sigma"],
        opt_time=job["opt_time"], lacam_time=job["lacam_time"],
        lns_time=job["lns_time"], seed=job.get("seed", 0),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "calibration.csv")
    ap.add_argument("--scenarios", type=int, default=5)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--agents", type=int, nargs="*", default=None)
    ap.add_argument("--sigma", type=int, default=2)
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--opt-time", type=float, default=60.0)
    ap.add_argument("--lacam-time", type=float, default=10.0)
    ap.add_argument("--lns-time", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-unclosed", default=None, metavar="CSV",
                    help="run only the instances a prior calibration did not "
                         "close; C* is exact, so the closed ones cannot change")
    args = ap.parse_args()
    set_run_context(args)

    jobs = []
    for m, k, s in calibration_matrix(
        args.maps or CALIBRATION_MAPS, args.agents or CALIBRATION_KS, args.scenarios
    ):
        job = {"map": m, "k": k, "scenario": s, "sigma": args.sigma,
               "node_limit": args.node_limit, "opt_time": args.opt_time,
               "lacam_time": args.lacam_time, "lns_time": args.lns_time,
               "seed": args.seed}
        job[KEY] = config_hash(job)
        jobs.append(job)
    skipped_closed = 0
    if args.only_unclosed:
        unclosed, n_closed, n_seen = unclosed_in(args.only_unclosed)
        before = len(jobs)
        jobs = [j for j in jobs
                if (j["map"], j["k"], j["scenario"]) in unclosed]
        skipped_closed = before - len(jobs)
        print(f"--only-unclosed {os.path.basename(args.only_unclosed)}: "
              f"{n_seen} instances there, {n_closed} already closed, "
              f"{len(unclosed)} not; running {len(jobs)} of {before}.")
    if args.limit:
        jobs = jobs[: args.limit]
    done = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in done]

    if args.dry_run:
        cells = sorted({(j["map"], j["k"]) for j in jobs})
        print(f"21_run_calibration: {len(jobs)} instances over {len(cells)} "
              f"(map, k) cells, {len(todo)} not yet done")
        for m in sorted({c[0] for c in cells}):
            ks = [c[1] for c in cells if c[0] == m]
            print(f"  {m:24s} k={ks}")
        per = args.opt_time + args.lacam_time + args.lns_time
        print(f"\n  worst case per instance: {per:.0f}s "
              f"(optimal cutoff {args.opt_time:.0f}s + primal {args.lacam_time + args.lns_time:.0f}s)"
              f" + a few seconds of dual")
        print(f"  all serial (wall-clock cutoffs) -> upper bound {fmt_hms(len(todo) * per)}")
        if args.only_unclosed:
            print("  NOTE: this selection is BY CONSTRUCTION the instances the "
                  "solver did not close at the first cutoff, so the usual "
                  "'most close in under a second' does not apply here. Expect "
                  "the bound above to be close to the real cost.")
            fits = int(3600 * 12 / per) if per else 0
            print(f"  about {fits} of these {len(jobs)} fit a twelve-hour gate.")
        else:
            print("  in practice CBSH2-RTC closes small instances in well under "
                  "a second, so the real time is far lower; the bound above is "
                  "what you get if every instance times out")
        if not os.path.exists(CBS_BIN):
            print(f"  WARNING: {CBS_BIN} is missing -- run 02_build_external.sh first")
        return

    if not os.path.exists(CBS_BIN):
        raise SystemExit(f"optimal solver missing: {CBS_BIN}; run 02_build_external.sh")

    sink = Sink(args.out, FIELDS)
    counts = {"done": 0, "error": 0, "timeout": 0, "solved": 0,
              "violations": 0, "skipped": len(jobs) - len(todo)}
    t0 = time.time()

    def on_result(job, res):
        counts[{"ok": "done"}.get(res["status"], res["status"])] = counts.get(
            {"ok": "done"}.get(res["status"], res["status"]), 0) + 1
        if res.get("opt_solved"):
            counts["solved"] += 1
        if res.get("status") == "BOUND_VIOLATION":
            counts["violations"] += 1
            print(f"  *** BOUND VIOLATION {job['map']} k={job['k']} s={job['scenario']}: "
                  f"L={res.get('L')} U={res.get('U')} C*={res.get('C_star')}", flush=True)
        sink.write({**job, **res})
        print(f"  {job['map']:22s} k={job['k']:4d} s={job['scenario']:2d} "
              f"{res['status']} C*={res.get('C_star')} rho={res.get('rho')} "
              f"rho_hat={res.get('rho_hat')} {res.get('seconds_total')}s", flush=True)

    if args.workers and args.workers > 1:
        print(f"  NOTE: --dual-workers {args.workers} ignored. Every instance "
              f"here runs a primal solver and CBSH2-RTC, all of them wall-clock "
              f"budgeted; running several at once makes their answers worse, "
              f"not the run faster. This phase is serial.")
    run_phase(todo, work, 1, args.timeout, False, on_result)
    sink.close()
    print(f"21_run_calibration: {counts} in {fmt_hms(time.time() - t0)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
