#!/usr/bin/env python3
"""E2: the main campaign, on agent counts chosen by E1 from measured congestion.

THREE PHASES, AND THE ASYMMETRY BETWEEN THEM IS THE POINT.

  dual    once per instance, parallel across instances, no budget of its own,
          a two-hour cap.  It is deterministic: its value is fixed by the
          instance and the parameters, so repeating it across seeds would
          triple the expensive half for no information.

  primal  three seeds per instance, SERIAL, a 300 s wall-clock budget for the
          side (LaCAM3 then MAPF-LNS2, splitting it).  It is stochastic, so it
          is repeated and the median U is reported.

  assemble  one row per instance, U = median over the seeds that produced a
          plan.  The per-seed values are kept in main.primal.csv and listed in
          the row, so nothing is thrown away by taking the median.

WHY THE OUTPUT IS ONE ROW PER INSTANCE AND NOT ONE PER SEED.  A row per seed
would repeat the single dual measurement three times, and any aggregate over
the dual-only quantities -- L - SIC, the pair counts -- would then weight each
instance three times over.  The seeds are preserved in `U_by_seed` and in
main.primal.csv instead.

The two populations of section 6 are both recoverable from this file:
`status_dual` and `status_primal` are separate columns, so a dual-only
aggregate takes every row with status_dual = ok, and a both-sides aggregate
takes the rows where both are ok.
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
    estimate_dual_seconds,
    fmt_hms, history, instance_dual, load_done, load_instance, load_rows,
    primal_lock,
    run_phase, write_manifest,
    resume_done,
    set_run_context,
)

from pairdual.matrix import MAPS  # noqa: E402

DUAL_FIELDS = [
    KEY, "map", "k", "scenario", "sigma", "node_limit", "dt", "dx",
    "dual_processes", "n_free", "SIC", "L", "lam", "beta2", "beta2_method", "n_cardinal_pairs", "binding", "mdd_bytes", "seconds_mdd", "group_bound",
    "n_candidate_pairs", "n_evaluated", "n_positive_delta", "n_hit_node_limit",
    # What the deferred-pair rule did.  `n_hit_node_limit` counts the FIRST
    # pass, before deferral; these three columns record the second pass.  A
    # schema change makes `Sink` refuse to append to an existing
    # `results/main.dual.csv`; a new campaign needs a new --out.
    "n_deferred", "n_deferred_raised", "sum_deferred_gain",
    "sum_delta_pairs", "max_delta", "cover_method", "seconds_dual",
    "seconds_total", "status", "error",
]
PRIMAL_FIELDS = [
    KEY, "map", "k", "scenario", "seed", "lacam_time", "lns_time",
    "U", "U_lacam", "U_lns", "primal_source", "primal_note",
    "load1_before", "load1_after",
    "seconds_primal", "seconds_total", "status", "error",
]
FIELDS = [
    "map", "k", "scenario", "n_free", "seeds", "U_by_seed",
    "SIC", "L", "U", "gamma", "gap_over_L", "c", "rho_hat",
    # marks a row where U == SIC, so rho_hat is 0/0 and Section 3 leaves
    # it undefined.  The column exists so the exclusion is visible in the
    # artifact rather than inferred from an empty cell.
    "rho_hat_undefined",
    "sum_delta_pairs", "ceiling_pairs", "n_candidate_pairs", "n_evaluated",
    "n_positive_delta", "n_hit_node_limit", "cover_method",
    "U_rule", "U_spread",
    "seconds_dual", "seconds_primal", "status_dual", "status_primal",
    "sigma", "node_limit", "dt", "dx", "primal_budget", "scenario_family",
]


def instance_primal_seeded(job):
    """One seed of the primal side.  LaCAM3 then MAPF-LNS2, sharing the budget.

    Takes the machine-wide primal lock.  `_harness.instance_primal` takes it too, and its
    docstring says the rule is "enforced, not merely documented"; E2 runs
    through THIS function, so it must take it as well.  Both solvers take a wall-clock budget, so a second
    primal phase on this machine gives each less machine than it was budgeted
    and both return a worse U: a wrong number, not a slower one.
    """
    from pairdual import primal

    primal_lock()
    grid, _dist, starts, goals, _paths = load_instance(job)
    load_before = os.getloadavg()[0]
    U, secs, detail = primal.best(
        grid, job["map"], job["scenario"], job["k"], starts, goals,
        lacam_time=job["lacam_time"], lns_time=job["lns_time"],
        seed=job["seed"], family=job.get("scen_family"),
    )
    return {
        "U": U,
        # The machine is shared with another project, and LaCAM3 is a PARALLEL
        # solver -- measured at 885% CPU on this machine.  Its budget is wall
        # clock, so cores taken by anything else come straight out of the plan
        # it returns.  `primal_lock` cannot see another project's processes, so
        # the load is recorded instead: without it a poor U from a busy machine
        # is indistinguishable from a poor U from a hard instance.
        "load1_before": round(load_before, 2),
        "load1_after": round(os.getloadavg()[0], 2),
        "U_lacam": detail.get("lacam3"),
        "U_lns": detail.get("mapf-lns2"),
        "primal_source": "mapf-lns2" if detail.get("mapf-lns2") == U else "lacam3",
        "primal_note": "; ".join(
            f"{k}: {v}" for k, v in detail.items() if k.endswith("_error")
        )[:300],
        "seconds_primal": round(secs, 2),
    }


def load_selection(path):
    """(map, k) pairs chosen by E1."""
    rows = load_rows(path)
    if not rows:
        raise SystemExit(
            f"{path} is absent or empty. E1 must run first:\n"
            f"  python3 scripts/23_run_congestion.py\n"
            f"  python3 scripts/23_run_congestion.py --select\n"
            f"Choosing agent counts before measuring congestion is the mistake "
            f"this ordering exists to prevent.")
    return [(r["map"], int(r["k"])) for r in rows]


def build_jobs(args):
    if getattr(args, "configs", None):
        # per-map agent counts, which the maps x agents cross product cannot
        # express; E8 needs this because each map's scen-even ceiling differs
        cells = [(s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1]))
                 for s in args.configs]
    elif args.maps and args.agents:
        cells = [(m, k) for m in args.maps for k in args.agents]
    else:
        cells = load_selection(args.selection)
        if args.maps:
            cells = [(m, k) for m, k in cells if m in args.maps]
    dual, primal = [], []
    for m, k in cells:
        for scen in range(1, args.scenarios + 1):
            fam = ({} if args.scenario_family == "scen-random"
                   else {"scen_family": args.scenario_family.replace("scen-", "")})
            dj = {"map": m, "k": k, "scenario": scen, "sigma": args.sigma,
                  "node_limit": args.node_limit, "dt": args.dt, "dx": args.dx,
                  "group_node_limit": args.group_node_limit,
                  "n_groups": args.n_groups, "theta": args.theta,
                  "dual_processes": 1, **fam}
            # Added ONLY when asked for, so the config_hash of a default run
            # does not depend on this flag.
            if getattr(args, "beta2", False):
                dj["use_beta2"] = True
            dj[KEY] = config_hash(dj)
            dual.append(dj)
            for seed in range(args.seeds):
                pj = {"map": m, "k": k, "scenario": scen, "seed": seed,
                      "lacam_time": args.lacam_time, "lns_time": args.lns_time,
                      **fam}
                pj[KEY] = config_hash(pj)
                primal.append(pj)
    return dual, primal


def dry_run(args, dual_jobs, primal_jobs):
    hist = history()
    cells = sorted({(j["map"], j["k"]) for j in dual_jobs})
    print(f"24_run_main: {len(dual_jobs)} instances over {len(cells)} "
          f"configurations, {args.scenarios} scenarios, sigma={args.sigma}; "
          f"{len(primal_jobs)} primal runs ({args.seeds} seeds each)")
    total_dual = 0.0
    unmeasured = 0
    per_map = collections.OrderedDict()
    for m, k in cells:
        per_map.setdefault(m, []).append(k)
    for m, ks in per_map.items():
        line = []
        for k in ks:
            est, how = estimate_dual_seconds(m, k, args.sigma, hist)
            if est is None:
                unmeasured += 1
                line.append(f"k={k}:?")
                continue
            capped = min(est, args.timeout)
            total_dual += capped * args.scenarios
            line.append(f"k={k}:{capped:.0f}s" + ("(cap)" if est > args.timeout else ""))
        print(f"  {m:24s} {' '.join(line)}")
    each = args.lacam_time + args.lns_time
    total_primal = len(primal_jobs) * each
    print(f"\n  dual   {fmt_hms(total_dual)} cpu / {args.workers} workers "
          f"-> {fmt_hms(total_dual / max(1, args.workers))} wall"
          + (f"   ({unmeasured} cells unmeasured, excluded from the total)"
             if unmeasured else ""))
    print(f"  primal {len(primal_jobs)} x {each:.0f}s serial "
          f"-> {fmt_hms(total_primal)} wall")
    print(f"  TOTAL  ~{fmt_hms(total_dual / max(1, args.workers) + total_primal)}")
    print("  the primal dominates; it is serial because the solvers take "
          "wall-clock budgets, and --seeds scales it linearly")


def _upper_median(values):
    """The reported U, and why it is not `statistics.median`.

    Section 6 defines U(b) as the cost of a PLAN.  At an even number of seeds
    `statistics.median` returns the mean of the two middle values, which no plan
    achieved -- at ten seeds a U of 1934.5 would be reported for an instance on
    which every plan cost an integer.  The upper median is the smaller-indexed
    of the two middle values counting from the top: sort ascending and take
    element ceil(n/2) in 1-based terms, i.e. the sixth of ten.

    It is realized, and it is conservative on both reported quantities, since
    it is the larger of the two candidates: a larger U gives a SMALLER
    rho_hat = (L - SIC) / (U - SIC) and a LARGER gamma = (U - L) / L.  Neither
    quantity is flattered by the tie rule.

    At an odd count this is exactly the median.
    """
    v = sorted(values)
    return v[len(v) // 2]


def assemble(args, dual_path, primal_path):
    dual = {r[KEY]: r for r in load_rows(dual_path)}
    per_instance = collections.defaultdict(list)
    for r in load_rows(primal_path):
        per_instance[(r["map"], int(r["k"]), int(r["scenario"]))].append(r)

    rows = []
    for d in dual.values():
        key = (d["map"], int(d["k"]), int(d["scenario"]))
        seeds = sorted(per_instance.get(key, []), key=lambda r: int(r["seed"]))
        ok = [r for r in seeds if r.get("status") == "ok" and r.get("U")]
        us = [float(r["U"]) for r in ok]
        row = {
            "map": d["map"], "k": int(d["k"]), "scenario": int(d["scenario"]),
            "n_free": d.get("n_free"),
            "seeds": ",".join(r["seed"] for r in seeds),
            "U_by_seed": ",".join(r.get("U") or "" for r in seeds),
            "SIC": d.get("SIC"), "L": d.get("L"),
            "sum_delta_pairs": d.get("sum_delta_pairs"),
            "n_candidate_pairs": d.get("n_candidate_pairs"),
            "n_evaluated": d.get("n_evaluated"),
            "n_positive_delta": d.get("n_positive_delta"),
            "n_hit_node_limit": d.get("n_hit_node_limit"),
            "cover_method": d.get("cover_method"),
            "seconds_dual": d.get("seconds_dual"),
            "seconds_primal": (round(statistics.median(
                [float(r["seconds_primal"]) for r in ok if r.get("seconds_primal")]), 2)
                if ok else ""),
            "status_dual": d.get("status") or "ok",
            "status_primal": ("ok" if ok else
                              (seeds[0].get("status") if seeds else "missing")),
            "sigma": d.get("sigma"), "node_limit": d.get("node_limit"),
            "dt": d.get("dt"), "dx": d.get("dx"),
            "primal_budget": args.lacam_time + args.lns_time,
            "scenario_family": args.scenario_family,
            # section 3, eq:gap: gamma(b) = (U(b) - L(b)) / L(b), denominator L
            # rather than U so it reads as a guarantee -- the plan costs at most
            # a factor 1 + gamma times an optimal plan.  Filled below with U.
            "gamma": "", "rho_hat_undefined": "",
        }
        if us:
            U = _upper_median(us)
            row["U"] = int(U) if float(U).is_integer() else U
            row["U_rule"] = ("upper median of %d" % len(us)) if len(us) % 2 == 0 \
                else ("median of %d" % len(us))
            row["U_spread"] = (f"{min(us):g}-{max(us):g}"
                               if len(us) > 1 else f"{us[0]:g}")
            sic, L = row.get("SIC"), row.get("L")
            if sic not in (None, "") and L not in (None, ""):
                sic, L = float(sic), float(L)
                gap = U - sic
                row["c"] = round(gap / sic, 6) if sic else ""
                # EMPTY, not 0.0, when U == SIC.  Section 3: rho_hat is
                # "defined whenever U(b) > SIC(I)".  Where the plan already
                # costs exactly SIC there is nothing to recover and the ratio
                # is 0/0 -- reporting it as zero says the bound recovered none
                # of a distance that does not exist, and drags every aggregate
                # down with a value that is not a measurement.  Table 3 already
                # excludes the analogous rho rows and counts them in `excl.`;
                # rho_hat has no such exclusion.
                row["rho_hat"] = round((L - sic) / gap, 6) if gap > 0 else ""
                row["rho_hat_undefined"] = "1" if gap <= 0 else ""
                # gamma is defined only for L > 0, which excludes instances in
                # which every agent starts on its goal
                row["gamma"] = round((U - L) / L, 6) if L > 0 else ""
                row["gap_over_L"] = row["gamma"]
                sd = row.get("sum_delta_pairs")
                if gap > 0 and sd not in (None, ""):
                    row["ceiling_pairs"] = round(float(sd) / gap, 6)
        rows.append(row)

    rows.sort(key=lambda r: (r["map"], r["k"], r["scenario"]))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            # This assembled file is written with a raw DictWriter, not through
            # a Sink, so Section 5's guarantee has to be asserted here too --
            # the rows carry SIC, L and U.
            if (r.get("status") or "ok") == "ok":
                assert_admissible(r, where=f"24_run_main assemble "
                                           f"{r.get('map')} k={r.get('k')} "
                                           f"scen={r.get('scenario')}")
            w.writerow({c: r.get(c, "") for c in FIELDS})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "main.csv")
    ap.add_argument("--scenarios", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--agents", type=int, nargs="*", default=None)
    ap.add_argument("--configs", nargs="*", default=None,
                    help="explicit configurations as map:k, one per map")
    # Section 6 fixes six parameters and no others: delta_t = 8, delta_x = 4,
    # N_max = 2000, N_cover = 10^5, w = 10 and phi = 2.  sigma, theta, n_C and
    # N^C_max belong to beta_3, which is not part of the method, so the
    # campaign records no value for them: the three below default to None,
    # which reaches `compute_bound` as "not specified" and is never read while
    # `use_beta3` is False.  sigma defaults to 2 rather than None because it is
    # an int in every schema and 2 is exactly "no cluster phase".  The flags
    # stay so that a caller can still ask for a cluster run by name.
    ap.add_argument("--sigma", type=int, default=2)
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--group-node-limit", type=int, default=None)
    ap.add_argument("--n-groups", type=int, default=None)
    ap.add_argument("--theta", type=int, default=None)
    ap.add_argument("--dt", type=int, default=8)
    ap.add_argument("--dx", type=int, default=4)
    # beta_2 defaults to False (pairdual/bound.py): it never binds and costs a
    # large share of the dual time.  The rows of results/main.csv were produced
    # with it ON, so a run that must be COMPARED with them can ask for it.  Asking for
    # it puts `use_beta2` in the job dict and therefore in `config_hash`, which
    # is what stops a resume from mixing beta_2-on and beta_2-off rows in one
    # file.
    ap.add_argument("--beta2", action="store_true",
                    help="compute the conflict-graph component beta_2, as the "
                         "campaign behind results/main.csv did")
    # section 6: "The primal side runs under a wall-clock budget of 300
    # seconds" -- the SIDE, so the two solvers split it rather than each
    # taking 300 s.
    ap.add_argument("--lacam-time", type=float, default=150.0)
    ap.add_argument("--lns-time", type=float, default=150.0)
    ap.add_argument("--scenario-family", default="scen-random")
    ap.add_argument("--selection",
                    default=os.path.join(ROOT, "tables", "instances.csv"))
    ap.add_argument("--assemble-only", action="store_true",
                    help="rebuild main.csv from the phase files, running nothing")
    args = ap.parse_args()
    set_run_context(args)
    # --timeout defaults to 7200 in add_common_args, which IS the two-hour cap
    # section 6 specifies for the dual side; it is a cap, not a budget, so the
    # dual runs to exhaustion below it and a row that reaches it is a timeout.

    dual_jobs, primal_jobs = build_jobs(args)
    if args.limit:
        dual_jobs = dual_jobs[: args.limit]
        keep = {(j["map"], j["k"], j["scenario"]) for j in dual_jobs}
        primal_jobs = [p for p in primal_jobs
                       if (p["map"], p["k"], p["scenario"]) in keep]
    if args.dry_run:
        dry_run(args, dual_jobs, primal_jobs)
        return

    dual_path = os.path.splitext(args.out)[0] + ".dual.csv"
    primal_path = os.path.splitext(args.out)[0] + ".primal.csv"
    if args.assemble_only:
        rows = assemble(args, dual_path, primal_path)
        print(f"24_run_main: assembled {len(rows)} rows -> {args.out}")
        return

    counts = {"dual_done": 0, "dual_error": 0, "dual_timeout": 0,
              "primal_done": 0, "primal_error": 0, "primal_timeout": 0,
              "skipped": 0}
    t0 = time.time()

    have = resume_done(args, dual_path)
    todo = [j for j in dual_jobs if j[KEY] not in have]
    counts["skipped"] += len(dual_jobs) - len(todo)
    dual_sink = Sink(dual_path, DUAL_FIELDS)

    def on_dual(job, res):
        counts["dual_" + {"ok": "done"}.get(res["status"], res["status"])] += 1
        dual_sink.write({**job, **res})
        print(f"  dual   {job['map']:22s} k={job['k']:5d} s={job['scenario']:2d} "
              f"{res['status']:8s} L-SIC="
              f"{(int(res['L']) - int(res['SIC'])) if res.get('L') else '-'} "
              f"{res.get('seconds_total')}s", flush=True)

    run_phase(todo, instance_dual, args.workers, args.timeout, True, on_dual)
    dual_sink.close()

    have_p = resume_done(args, primal_path)
    todo_p = [j for j in primal_jobs if j[KEY] not in have_p]
    counts["skipped"] += len(primal_jobs) - len(todo_p)
    primal_sink = Sink(primal_path, PRIMAL_FIELDS)

    def on_primal(job, res):
        counts["primal_" + {"ok": "done"}.get(res["status"], res["status"])] += 1
        primal_sink.write({**job, **res})
        print(f"  primal {job['map']:22s} k={job['k']:5d} s={job['scenario']:2d} "
              f"seed={job['seed']} {res['status']:8s} U={res.get('U')} "
              f"{res.get('seconds_total')}s", flush=True)

    run_phase(todo_p, instance_primal_seeded, 1, args.timeout, False, on_primal)
    primal_sink.close()

    rows = assemble(args, dual_path, primal_path)
    counts["rows"] = len(rows)
    print(f"24_run_main: {counts} in {fmt_hms(time.time() - t0)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
