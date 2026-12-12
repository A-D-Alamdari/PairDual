#!/usr/bin/env python3
"""Does the overlapping-hypergraph master rise above the pair cover?

    H(C) = min sum_i x_i  s.t.  sum_{i in S} x_i >= Delta-hat_S for S in C,
                                x in Z_{>=0}^k

is admissible for ANY family C of agent subsets, overlapping or not
At |S| = 2
it is Eq. (9) itself, so H(pairs) is beta_1's own quantity computed a second
way; the measurement this script exists for is the difference

    rise = H(pairs and triples) - H(pairs) ,

how much a family of THREE-agent subsets adds on top of everything pairwise
reasoning already found.

AND A SECOND MEASUREMENT ON THE SAME TRIPLES, which unlike `rise` does not
depend on whether a selector found good ones, because it is about how the
certificates are COMBINED and not about which were found.  The closest prior
work combines cluster certificates by a SUM, which is admissible only over a
pairwise-disjoint family, so it must discard every cluster overlapping another;
the covering program needs no such rule.  On one identical family,

    h_all         = H(pairs and triples)                     overlap allowed
    disjoint_all  = disjoint_family_bound(pairs and triples)  disjointness required

are both admissible lower bounds on D(I) and differ in exactly one thing.

    READ THE DIFFERENCE AS A MAGNITUDE AND NEVER AS A DIRECTION:
    `h_all >= disjoint_all` HOLDS BY CONSTRUCTION, because `hyper_bound` returns
    `max(disjoint_family_bound, branch-and-bound)` over the same rows.  The
    comparison cannot come out against the covering program, so it can say how
    much dropping disjointness is worth and can never say that it is worth
    nothing more than the sum.

Two selectors propose the triples, and they disagree on purpose:

  hotspot   congestion measured in a STORED plan -- where delayed agents pile
            up on one vertex inside one window of tau steps.
  triangle  the control: triples all three of whose pairs are already in F,
            heaviest first.  It places groups where pairwise reasoning found
            the MOST, which is the exact opposite of the beta_3 seed rule,
            whose "seed must have no incident edge in F" condition is why
            that component is identically zero.

WHAT THIS SCRIPT DOES NOT DO.  It does not run a primal solver, it does not
touch a stored row, and it does not change L: `BoundResult.L` is
`SIC + max(beta_1, beta_2)` on this path exactly as on every other, and the
hypergraph value is reported beside it.  U is READ from `results/main.csv`;
where that file has no matching row, or an empty U, the output row carries an
empty U and empty ceilings and says so in `note`.

THE PLAN THE HOTSPOT SELECTOR READS is a stored one, from `data/plans/`.  No
solver is invoked to produce it.  See `_load_plan` for the (deterministic)
choice rule.  A plan is needed because the selector measures the delay agents actually took, which the fixed shortest
paths -- where every delay is zero by construction -- cannot show.

COST.  The `triangle` selector needs F before it can name a triple, and F is
what the pair phase produces, so a triangle job runs the pair phase TWICE: once
to obtain F, once as the measured call that carries the triples.  Both passes
are at one process and deterministic, so the second pass's F is the first
pass's F.  The `hotspot` selector reads only the plan and the distances and
runs the pair phase once.  `--dry-run` accounts for both.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, ROOT, Sink, add_common_args, config_hash, estimate_dual_seconds,
    fmt_hms, history, load_instance, load_rows, resume_done, run_phase,
    set_run_context, write_manifest,
)

# The cap has ONE definition, in the module that applies it; the flag below only
# chooses a value for it.
from pairdual.hotspot import TRIANGLE_EDGE_CAP  # noqa: E402

# Section 4's two agent counts for this probe, the largest instance of each of
# the two maps the campaign ran them at.
INSTANCES = [("warehouse-10-20-10-2-1", 1000), ("den312d", 636)]

# The six maps of Section 6 at the five agent counts Table 1 reports for each,
# which is the unit that table's rows are and the set whose agent counts were
# chosen (by scripts/23_run_congestion.py --select) to span each map's own
# congestion range.  Ordered by the median congestion of results/main.csv, low
# to high, so that a job list built from it runs along the axis every result in
# this file is read against and a `--limit` cut is a prefix of that axis rather
# than of an alphabet.
#
# IT IS NOT THE DEFAULT.  `--instance-set phase0` stays the default so that
# every invocation recorded for hyper_probe*.csv builds
# exactly the job list it built when it was run; `--instance-set table1` is the
# opt-in that widens the probe from two configurations to thirty.  Nothing here
# enters `config_hash`: the hash is taken over the job dict, whose keys are
# unchanged, so a row measured under either set and a row measured under the
# other are the same row when they name the same instance and parameters.
TABLE1_INSTANCES = [
    ("warehouse-10-20-10-2-1", 57), ("empty-32-32", 61), ("den312d", 24),
    ("random-32-32-20", 16), ("warehouse-10-20-10-2-1", 114),
    ("room-32-32-4", 14), ("empty-32-32", 154), ("den312d", 86),
    ("maze-32-32-2", 13), ("empty-32-32", 225),
    ("warehouse-10-20-10-2-1", 285), ("random-32-32-20", 82),
    ("maze-32-32-2", 40), ("den312d", 244), ("room-32-32-4", 41),
    ("warehouse-10-20-10-2-1", 570), ("random-32-32-20", 180),
    ("empty-32-32", 379), ("maze-32-32-2", 67), ("den312d", 342),
    ("room-32-32-4", 102), ("warehouse-10-20-10-2-1", 1000),
    ("random-32-32-20", 303), ("empty-32-32", 512), ("maze-32-32-2", 147),
    ("room-32-32-4", 252), ("random-32-32-20", 409), ("den312d", 636),
    # last, and its congestion is not a number: the primal side returned no
    # plan on any scenario of maze-32-32-2 k=333, so `c(b)` is undefined there
    # (Section 6 states the exception).  Nothing measured in this file needs U,
    # so the row is a measurement like any other and only its congestion cell
    # is empty.
    ("room-32-32-4", 341), ("maze-32-32-2", 333),
]
INSTANCE_SETS = {"phase0": INSTANCES, "table1": TABLE1_INSTANCES}
SELECTORS = ("hotspot", "triangle")
# "no cut" as a value of `n_triples`, so a selector can be asked for its whole
# deterministic sequence and the cut taken by the caller.  A number rather than
# a sentinel, because the selectors take a count and their contract -- which the
# Code Tester tests -- must not grow a special case for this script's benefit.
UNBOUNDED = 1 << 62
MAIN_CSV = os.path.join(ROOT, "results", "main.csv")
PLAN_DIR = os.path.join(ROOT, "data", "plans")

FIELDS = [
    KEY, "map", "k", "scenario", "selector",
    "SIC", "U", "beta1", "beta1_method",
    "h_pairs", "h_pairs_method", "h_all", "h_all_method",
    # Beside `h_all` because it is the other half of one comparison: the same
    # family, combined by a sum over a pairwise-disjoint subfamily instead of by
    # a cover.  `h_all >= disjoint_all` by construction -- see the module
    # docstring -- so their difference is a magnitude and never a direction.
    "disjoint_all",
    # `rise` compares the two covering values; `rise_over_beta1` compares the
    # bigger family against the bound PairDual ACTUALLY REPORTS.  They differ,
    # and the difference is not cosmetic: beta_1 takes
    # the running maximum of the greedy matching over PREFIXES of F, while
    # `h_pairs` takes the greedy disjoint family on the FINAL F, and Section 4
    # specifies the running maximum precisely because the greedy value can fall
    # when a pair arrives.  So `h_pairs <= beta1` always, strictly whenever the
    # branch and bound fails to close AND the running maximum beat the final
    # matching.  `rise_over_beta1` can therefore be negative, and that is a real
    # statement about the row rather than an error.  Both are kept.
    #
    # `like_for_like` says whether `rise` is a comparison at all: `h_pairs` and
    # `h_all` go through the same solver at the same limits but are
    # different-sized programs, and either can truncate while the other closes.
    # The node counts are not monotone in family size -- 625 nodes for
    # pairs+92 triples against 351 for pairs+1200 -- so no rule recovers it and
    # the flag has to be recorded.
    "rise", "rise_frac", "rise_over_beta1", "like_for_like",
    # The triple family described ON ITS OWN, which `disjoint_all` cannot show
    # because it mixes the two sizes: `h_triples_only` is what the covering
    # program extracts from the triples alone, `disjoint_triples` the sum over
    # their greedy disjoint subfamily, and `n_triples_disjoint` how many of them
    # survived the disjointness rule -- the count of certificates the prior
    # work's combination rule would have had to discard is
    # `n_triples_positive - n_triples_disjoint`.
    #
    # NOT COMPARABLE WITH `beta1`, AND NEVER TO BE SUMMED WITH IT.  Both are
    # lower bounds on the same D(I), but neither program's optimum dominates the
    # other -- Prop. 5.1 orders H only by inclusion of the family, and the pairs
    # are not a subfamily of the triples nor conversely -- and a pair {i,j} and
    # a triple {i,j,m} both charge the same x*_i, so their sum can exceed D(I).
    # No column here sums them; `max` of any two of them is admissible and is
    # left to the analysis, which has both numbers.
    "h_triples_only", "disjoint_triples", "n_triples_disjoint",
    "n_candidate_pairs", "n_evaluated", "n_positive_delta", "n_hit_node_limit",
    # `n_triples_requested` is what was asked for, `n_triples_available` what the
    # selector actually had to choose from BEFORE the `n_triples` cut, and
    # `n_triples` what was evaluated.  The three together say which constraint
    # bound: `n_triples == n_triples_requested` means the request bound;
    # `n_triples == n_triples_available < n_triples_requested` means the selector
    # ran out, and for `triangle` that is the edge cap in `triangle_edge_cap`,
    # since the count is taken over the capped subgraph.  Without this column a
    # short family and a small instance look the same in the file.
    "n_triples_requested", "n_triples_available", "n_triples",
    "n_triples_positive", "n_triple_hit_node_limit",
    "sum_delta_pairs", "sum_delta_triples", "max_delta_triple",
    "ceiling_pairs", "ceiling_all",
    "seconds_pairs", "seconds_triples", "seconds_hyper",
    "node_limit", "group_node_limit", "cover_nodes", "dt", "dx",
    # the parameter of `hotspot.triangle_triples`; `n/a` on a hotspot row,
    # which has no such parameter
    "triangle_edge_cap",
    # beyond the required schema, and each for a reason:
    #   identity_ok  the cross-check of section 4, recorded rather than merely
    #                permitted
    #   plan_source  which stored plan the hotspot selector read; the row is not
    #                reproducible without it
    #   plan_soc     sum_i T_i of that plan, so a plan from the wrong instance
    #                would show up as a cost far from U
    #   dual_processes  `_harness.history` reads only rows measured at one
    #                process, and these are
    "identity_ok", "plan_source", "plan_soc", "dual_processes",
    "seconds_total", "status", "note", "error",
]


# The per-triple sidecar, written beside the results file and joined to it on
# `config_hash`.  ONE LINE PER EVALUATED TRIPLE, INCLUDING THE ZERO-WEIGHT ONES:
# how often a selector proposes a subset that carries nothing is itself a
# measurement, and `n_triples_positive` records the count while losing which
# ones they were.  The triple phase is the expensive half of a row -- 200
# three-agent CBS solves -- and nothing stored today lets it be re-analyzed
# without paying for it again; with this, any later question about the triple
# family is a file read.
#
# It is a sidecar rather than extra columns for the reason `_harness` gives for
# the provenance one: `Sink` refuses to append to a file whose header differs
# from what the run writes, and one line per row cannot hold one line per
# triple in any case.  The name follows the repository convention
# (`<stem>.provenance.csv`, `<stem>.dual.csv`), so `--out .../hyper_probe.csv`
# gives `.../hyper_probe.triples.csv`.
TRIPLE_FIELDS = [KEY, "map", "k", "scenario", "selector", "a1", "a2", "a3",
                 "delta"]


def triples_path(out_path):
    return os.path.splitext(out_path)[0] + ".triples.csv"


def stored_U(rows_by_key, map_name, k, scenario):
    """(U, why) from the stored row of results/main.csv.

    No primal solver is run and no stored row is edited.  A missing row, an
    empty U, or a row whose primal side did not finish all give U = None, and
    the caller writes an empty U and empty ceilings and says so in `note`.
    """
    r = rows_by_key.get((map_name, int(k), int(scenario)))
    if not r:
        return None, "no stored row in results/main.csv for this instance"
    u = r.get("U")
    if u in (None, ""):
        return None, ("stored row present but its U is empty "
                      f"(status_primal={r.get('status_primal')})")
    return int(float(u)), ""


def _plan_candidates(job):
    """Stored plan files for this instance, in the order they are tried.

    Deterministic and stated rather than discovered: seed 0 first and MAPF-LNS2
    before LaCAM3 at each seed, because LNS2 is the refinement pass and is the
    solver that attained U on most stored rows.  The first file that exists and
    parses into k agents wins; the name of the file that won is written into the
    row.
    """
    base = f"{job['map']}__scen{job['scenario']}__k{job['k']}"
    for seed in range(10):
        yield os.path.join(PLAN_DIR, f"{base}__s{seed}__lns.txt"), "lns"
        yield os.path.join(PLAN_DIR, f"{base}__s{seed}.txt"), "lacam"


def _load_plan(job, grid, k):
    """(paths, basename) for a stored plan of this instance, padded.

    PADDED TO A COMMON HORIZON, which is the precondition `hotspot.plan_arrivals`
    states.  MAPF-LNS2 writes each agent's own path and stops at its arrival, so
    the horizon has to be restored here; padding repeats the goal vertex, which
    is what the terminal semantics of Section 3 say the agent does.  Neither
    `plan_arrivals` nor `hotspot_triples` can see the difference -- every step
    the padding adds is a step at the goal, and those are exactly the steps the
    arrival time ignores -- but the contract is met rather than relied upon.
    """
    from pairdual.optimal import parse_agent_paths

    errs = []
    for path, kind in _plan_candidates(job):
        if not os.path.exists(path):
            continue
        try:
            if kind == "lns":
                paths = parse_agent_paths(path, grid)
            else:
                from pairdual import primal
                paths, _reported = primal._parse(path, grid)
        except Exception as exc:                     # a bad file is skipped
            errs.append(f"{os.path.basename(path)}: {str(exc)[:80]}")
            continue
        if len(paths) != k:
            errs.append(f"{os.path.basename(path)}: {len(paths)} agents, want {k}")
            continue
        horizon = max(len(p) for p in paths)
        padded = [list(p) + [p[-1]] * (horizon - len(p)) for p in paths]
        return padded, os.path.basename(path)
    raise RuntimeError(
        f"no stored plan for {job['map']} k={job['k']} scen={job['scenario']} "
        f"in {PLAN_DIR}" + (f"; tried: {'; '.join(errs[:4])}" if errs else ""))


def instance_hyper(job):
    """One (instance, selector) measurement.  Deterministic; one process.

    `processes=1` for the dual work, so `seconds_pairs` is directly comparable
    with the `seconds_dual` of the stored rows, which were measured at one
    process.  Instance-level parallelism comes from `--dual-workers` and
    `run_phase`, exactly as in every other runner.
    """
    from pairdual.bound import compute_bound
    from pairdual.filter import candidate_pairs
    from pairdual.hotspot import hotspot_triples, triangle_triples
    from pairdual.hyper import (disjoint_family, disjoint_family_bound,
                                hyper_bound)

    grid, dist, _starts, goals, paths = load_instance(job)
    pairs = candidate_pairs(grid, paths, dt=job["dt"], dx=job["dx"])
    kw = dict(node_limit=job["node_limit"], processes=1,
              cover_nodes=job["cover_nodes"],
              group_node_limit=job["group_node_limit"],
              use_beta2=job["use_beta2"], use_beta3=job["use_beta3"])

    note = []
    plan_source, plan_soc = "", ""
    # Both selectors are asked for EVERYTHING they can propose and the
    # `n_triples` cut is taken here, so that `n_triples_available` is the exact
    # count the selector had to choose from.  This changes no measurement: both
    # emit a deterministic sequence and truncate it with a prefix slice, so
    # `selector(..., n_triples=n)` and `selector(..., n_triples=UNBOUNDED)[:n]`
    # are the same list.  Asking the selector to count and then to select would
    # run the enumeration twice for the same answer.
    if job["selector"] == "hotspot":
        from pairdual.hotspot import plan_arrivals
        plan, plan_source = _load_plan(job, grid, len(paths))
        arrivals = plan_arrivals(plan, goals)
        plan_soc = sum(arrivals)
        offered = hotspot_triples(
            plan, goals, dist.d, n_triples=UNBOUNDED, tau=job["tau"],
            min_delay=job["min_delay"], per_bucket=job["per_bucket"])
    else:
        # F is what the pair phase produces, so the control selector needs a
        # pass over the pairs before it can name a triple.  The measured call
        # below repeats that pass; both are at one process and deterministic, so
        # the F the selector saw is the F the measured call rebuilds.
        pre = compute_bound(grid, dist, paths, pairs, **kw)
        offered = triangle_triples(pre.edges, n_triples=UNBOUNDED,
                                   edge_cap=job.get("triangle_edge_cap",
                                                    TRIANGLE_EDGE_CAP))
        note.append(f"pre-pass for F: {len(pre.edges)} weighted pairs, "
                    f"{round(pre.seconds_dual, 1)}s")
    n_available = len(offered)
    triples = offered[: job["n_triples"]]
    if not triples:
        note.append("selector returned no triples: the hypergraph block of "
                    "compute_bound does not run and no H value is reported")

    res = compute_bound(grid, dist, paths, pairs, triples=triples, **kw)

    evaluated = bool(triples)
    U = job.get("_U")
    if job.get("_U_note"):
        note.append(job["_U_note"])
    gap = None if U is None else U - res.sic

    def frac(num, den):
        return round(num / den, 6) if den else ""

    # The triple family on its own, in the form `hyper.normalize_rows` takes.
    # `res.triple_rows` is exactly the triple part of the `rows_all` that
    # `compute_bound` solved, so `h_triples_only` is the same program restricted
    # to the same rows -- and the same solver under the same limits, since the
    # runner never passes `cover_time` and `compute_bound` therefore used
    # `node_limit=cover_nodes, time_limit=None` for `h_pairs` and `h_all` too.
    #
    # Computed HERE rather than in `compute_bound`, so that the contract of that function is untouched and the
    # `triples=None` gate keeps its return value.  The rows are already in hand; nothing is re-evaluated.
    rows_triples = [(d, S) for S, d in res.triple_rows]
    h_only, disj_only, n_disj, disj_all = "", "", "", ""
    if evaluated:
        h_only, _h_only_method = hyper_bound(
            rows_triples, node_limit=job["cover_nodes"], time_limit=None)
        fam = disjoint_family(rows_triples)
        disj_only = sum(w for w, _S in fam)
        n_disj = len(fam)
        # The prior work's rule applied faithfully: ONE greedy disjoint family
        # drawn from the pairs and the triples TOGETHER.  Disjointness within
        # each size class would not make the sum valid -- a pair overlapping a
        # triple is exactly the case that rule discards -- so the family has to
        # be disjoint as a whole.  These are the same rows `compute_bound` built
        # `rows_all` from, so `disjoint_all` and `h_all` are two combinations of
        # one identical family and differ only in whether overlap is allowed.
        rows_all = [(w, (i, j)) for w, i, j in res.edges] + rows_triples
        disj_all = disjoint_family_bound(rows_all)

    # EVERY evaluated triple, zero-weight ones included.  `res.triple_rows` holds
    # the positive ones only -- by definition -- and `delta_group` returns `max(0, ...)`, so a
    # triple absent from it had delta exactly 0.  The full table is therefore
    # recoverable from what `compute_bound` already returns, with no second
    # evaluation of the expensive half of the row and no further change to
    # `pairdual/bound.py`.
    by_triple = {tuple(S): d for S, d in res.triple_rows}
    triple_table = [(tuple(S), by_triple.get(tuple(S), 0)) for S in triples]

    row = {
        "SIC": res.sic,
        "U": "" if U is None else U,
        "beta1": res.lam,
        "beta1_method": res.cover_method,
        "h_pairs": res.h_pairs if evaluated else "",
        "h_pairs_method": res.h_pairs_method,
        "h_all": res.h_all if evaluated else "",
        "h_all_method": res.h_all_method,
        "disjoint_all": disj_all,
        "rise": (res.h_all - res.h_pairs) if evaluated else "",
        "rise_frac": (frac(res.h_all - res.h_pairs, res.h_pairs)
                      if evaluated and res.h_pairs > 0 else ""),
        "rise_over_beta1": (res.h_all - res.lam) if evaluated else "",
        "like_for_like": (("yes" if res.h_pairs_method == res.h_all_method
                           else "no") if evaluated else ""),
        "h_triples_only": h_only,
        "disjoint_triples": disj_only,
        "n_triples_disjoint": n_disj,
        "n_candidate_pairs": res.n_candidate_pairs,
        "n_evaluated": res.n_evaluated,
        "n_positive_delta": res.n_positive_delta,
        "n_hit_node_limit": res.n_hit_node_limit,
        "n_triples_requested": job["n_triples"],
        "n_triples_available": n_available,
        "n_triples": res.n_triples,
        # `n/a`, not blank: a hotspot row has no edge cap, which is a different
        # statement from a value that was not recorded.
        "triangle_edge_cap": (job.get("triangle_edge_cap", TRIANGLE_EDGE_CAP)
                              if job["selector"] == "triangle" else "n/a"),
        "n_triples_positive": res.n_triples_positive,
        "n_triple_hit_node_limit": res.n_triple_hit_node_limit,
        "sum_delta_pairs": res.sum_delta,
        "sum_delta_triples": res.sum_delta_triples,
        "max_delta_triple": res.max_delta_triple,
        "ceiling_pairs": (frac(res.sum_delta, gap)
                          if gap is not None and gap > 0 else ""),
        "ceiling_all": (frac(res.sum_delta + res.sum_delta_triples, gap)
                        if gap is not None and gap > 0 else ""),
        "seconds_pairs": round(res.seconds_dual, 2),
        "seconds_triples": res.seconds_triples,
        "seconds_hyper": res.seconds_hyper,
        "plan_source": plan_source,
        "plan_soc": plan_soc,
        "note": "; ".join(note),
        # Not a column -- `Sink` writes with `extrasaction="ignore"` -- but the
        # payload for the per-triple sidecar, which the PARENT writes: the
        # workers are forked by `run_phase` and only `on_result` runs in a
        # process that owns the file.
        "_triples": triple_table,
    }

    # THE CROSS-CHECK OF THE SPECIFICATION, SECTION 4, performed rather than
    # permitted.  When beta_1's branch and bound closed AND the hypergraph's
    # branch and bound closed, both numbers are the proved optimum of the SAME
    # integer program -- H over the family of two-element rows is Eq. (9) --
    # so they must agree.  A disagreement means one of the two solvers is
    # wrong, and there is no reading under which the row is still a
    # measurement, so it is recorded as `no` and shouted about.  It is not
    # silenced and it is not turned into an error status: the row stays, so the
    # disagreement is in the artifact and not only in a terminal that scrolled.
    if evaluated and res.cover_method == "bnb_exhausted" \
            and res.h_pairs_method == "bnb_exhausted":
        row["identity_ok"] = "yes" if res.h_pairs == res.lam else "no"
        if row["identity_ok"] == "no":
            msg = (f"IDENTITY VIOLATION: h_pairs={res.h_pairs} != "
                   f"beta1={res.lam} although both closed (bnb_exhausted). "
                   f"H over two-element rows IS Eq. (9); two proved optima of "
                   f"one program cannot differ.")
            print("\n" + "!" * 78 + f"\n{msg}\n" + "!" * 78, flush=True)
            row["note"] = "; ".join(note + [msg])
    else:
        row["identity_ok"] = "n/a"
    return row


def cells_of(args):
    """The (map, k) cells this invocation measures.

    `--instance-set` chooses the list and `--maps`/`--ks` restrict it.  Both
    restrictions are filters over a fixed list and neither invents a cell, so
    an argument that names nothing in the list is an empty run rather than a
    silent measurement of something else -- which `main` reports rather than
    letting `run_phase` finish in no time and look successful.
    """
    cells = [(m, k) for m, k in INSTANCE_SETS[args.instance_set]
             if (not args.maps or m in args.maps)
             and (not args.ks or k in args.ks)]
    return cells


def build_jobs(args, u_rows):
    cells = cells_of(args)
    jobs = []
    for m, k in cells:
        for scen in range(1, args.scenarios + 1):
            for sel in args.selectors:
                j = {
                    "map": m, "k": k, "scenario": scen, "selector": sel,
                    "dt": args.dt, "dx": args.dx,
                    "node_limit": args.node_limit,
                    "cover_nodes": args.cover_nodes,
                    "group_node_limit": args.group_node_limit,
                    "n_triples": args.n_triples,
                    "tau": args.tau, "min_delay": args.min_delay,
                    "per_bucket": args.per_bucket,
                    "use_beta2": args.use_beta2, "use_beta3": False,
                    "dual_processes": 1,
                }
                # THE EDGE CAP ENTERS THE JOB -- AND SO THE RESUME KEY -- ONLY
                # WHERE IT CAN CHANGE THE ANSWER.  Two constraints have to hold
                # at once and a single unconditional key breaks one of them:
                #
                #   * a run that does not pass --triangle-edge-cap must produce
                #     the SAME config_hash as a run without the flag, or resume
                #     would re-run every row already measured; and
                #   * a run that does pass a different cap must be a DIFFERENT
                #     job, or resume would skip it as already done and the
                #     higher-cap measurement would silently never happen.
                #
                # So the key appears only when the cap is not the module
                # default, and only on `triangle` rows: `hotspot` never reads
                # the cap, so raising it must not invalidate hotspot rows that
                # are already in the file.
                if sel == "triangle" and args.triangle_edge_cap != TRIANGLE_EDGE_CAP:
                    j["triangle_edge_cap"] = args.triangle_edge_cap
                j[KEY] = config_hash(j)
                # Read back by `instance_hyper` through `job.get(...)`, which
                # falls back to the module default on the rows where the key is
                # deliberately absent.
                j.setdefault("triangle_edge_cap", args.triangle_edge_cap)
                # Underscored keys are excluded from the config hash, so the
                # stored U -- an input to two derived columns and not a
                # parameter of the computation -- does not change the resume
                # key, and re-running after the primal side gains a row would
                # otherwise silently produce a second hash for the same
                # measurement.
                j["_U"], j["_U_note"] = stored_U(u_rows, m, k, scen)
                jobs.append(j)
    return jobs


def dry_run(args, jobs):
    hist = history()
    cells = cells_of(args)
    print(f"25_run_hyper: {len(jobs)} rows = {len(cells)} configurations x "
          f"{args.scenarios} scenarios x {len(args.selectors)} selectors "
          f"({', '.join(args.selectors)})  [--instance-set {args.instance_set}]")
    print(f"  parameters: dt={args.dt} dx={args.dx} "
          f"node_limit={args.node_limit} cover_nodes={args.cover_nodes} "
          f"group_node_limit={args.group_node_limit} "
          f"n_triples={args.n_triples} tau={args.tau} "
          f"triangle_edge_cap={args.triangle_edge_cap}"
          + ("" if args.triangle_edge_cap == TRIANGLE_EDGE_CAP
             else f" (NON-DEFAULT: the {len([j for j in jobs if j['selector'] == 'triangle'])} "
                  f"triangle jobs are new config hashes; hotspot jobs are not)")
          + f" use_beta2={args.use_beta2} use_beta3=False processes=1")
    print(f"  U is READ from {os.path.relpath(MAIN_CSV, ROOT)}; "
          f"no primal solver runs and no stored row is edited")
    print(f"  writes {os.path.relpath(args.out, ROOT)} and, one line per "
          f"evaluated triple, {os.path.relpath(triples_path(args.out), ROOT)}")
    total = 0.0
    unmeasured = 0
    for m, k in cells:
        est, how = estimate_dual_seconds(m, k, 2, hist)
        # PER CELL, not per map.  The two lists differ in that `table1` names a
        # map five times, so counting a map's jobs against one agent count's
        # rate would multiply that map's estimate by five and attribute it to
        # the wrong k.
        n_hot = sum(1 for j in jobs if j["map"] == m and j["k"] == k
                    and j["selector"] == "hotspot")
        n_tri = sum(1 for j in jobs if j["map"] == m and j["k"] == k
                    and j["selector"] == "triangle")
        if est is None:
            unmeasured += 1
            print(f"  {m:24s} k={k:5d}  pair phase: unmeasured")
            continue
        # a triangle job runs the pair phase twice; the triple phase and the two
        # hypergraph solves are small beside it and are not estimated separately
        secs = est * (n_hot + 2 * n_tri)
        total += secs
        print(f"  {m:24s} k={k:5d}  pair phase {est:.0f}s each ({how}); "
              f"{n_hot} hotspot + {n_tri} triangle x2 passes -> "
              f"{fmt_hms(secs)} cpu")
    print(f"\n  TOTAL ~{fmt_hms(total)} cpu / {args.workers} workers -> "
          f"~{fmt_hms(total / max(1, args.workers))} wall"
          + (f"   ({unmeasured} cells unmeasured, excluded)" if unmeasured else ""))
    print("  the estimate covers the pair phases only; the triple phase is "
          f"{args.n_triples} three-agent CBS solves at "
          f"N={args.group_node_limit} and the two hypergraph solves are one "
          "branch and bound each")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "hyper_probe.csv")
    ap.add_argument("--scenarios", type=int, default=3)
    # DEFAULTS TO THE TWO-CELL PAIR, so every recorded invocation
    # builds the job list it built when it ran.  `table1` is the opt-in that
    # widens the probe to the thirty configurations Table 1 reports; it changes
    # no config_hash, because the hash is taken over the job dict and this flag
    # never enters it.
    ap.add_argument("--instance-set", choices=sorted(INSTANCE_SETS),
                    default="phase0",
                    help="which fixed configuration list to draw from: "
                         "phase0 = the two cells this probe was written for; "
                         "table1 = the six maps of Section 6 at the five agent "
                         "counts Table 1 reports for each, ordered by median "
                         "congestion (default %(default)s)")
    ap.add_argument("--maps", nargs="*", default=None,
                    help="restrict to these maps of the fixed instance list")
    ap.add_argument("--ks", nargs="*", type=int, default=None,
                    help="restrict to these agent counts of the fixed instance "
                         "list. Combined with --maps it names cells: "
                         "--maps den312d warehouse-10-20-10-2-1 --ks 636 1000 "
                         "is the two default cells and nothing else.")
    ap.add_argument("--selectors", nargs="*", default=list(SELECTORS),
                    choices=list(SELECTORS))
    # Section 6's fixed parameters, and the probe's own.  beta_2 is OFF: it is
    # not a term in anything measured here, and leaving it on would spend the
    # whole decision-diagram pass on a value no column reads.
    ap.add_argument("--dt", type=int, default=8)
    ap.add_argument("--dx", type=int, default=4)
    ap.add_argument("--node-limit", type=int, default=2000)
    ap.add_argument("--cover-nodes", type=int, default=100000)
    ap.add_argument("--group-node-limit", type=int, default=2000)
    ap.add_argument("--n-triples", type=int, default=200)
    ap.add_argument("--tau", type=int, default=8,
                    help="hotspot: width of the time window of a bucket")
    ap.add_argument("--min-delay", type=int, default=1,
                    help="hotspot: least plan delay for an agent to be busy")
    ap.add_argument("--per-bucket", type=int, default=1,
                    help="hotspot: triples emitted per congested bucket")
    # DEFAULTS TO THE MODULE CONSTANT, and the default path adds no key to the job dict: at this value no `triangle_edge_cap` key
    # enters the job dict, so every config_hash already in the output file still
    # matches.  Raising it makes each `triangle` job a new job, which is what
    # lets a higher-cap run be scheduled beside the rows already measured.
    ap.add_argument("--triangle-edge-cap", type=int, default=TRIANGLE_EDGE_CAP,
                    help="triangle: form triangles from this many heaviest "
                         "edges of F (default %(default)s). It is the binding "
                         "constraint on a dense F -- on den312d k=636, F holds "
                         "~3234 pairs and the default returns 92 triples "
                         "however large --n-triples is -- so raise this, not "
                         "--n-triples, to offer the selector more.")
    ap.add_argument("--use-beta2", action="store_true", default=False)
    args = ap.parse_args()
    set_run_context(args)

    u_rows = {}
    for r in load_rows(MAIN_CSV):
        try:
            u_rows[(r["map"], int(r["k"]), int(r["scenario"]))] = r
        except (KeyError, ValueError):
            continue
    if not u_rows:
        print(f"  NOTE: {MAIN_CSV} is absent or empty; every row will carry an "
              f"empty U and empty ceilings.")

    jobs = build_jobs(args, u_rows)
    if not jobs:
        raise SystemExit(
            f"--instance-set {args.instance_set} with --maps {args.maps} and "
            f"--ks {args.ks} names no configuration of that list. Nothing "
            f"would be measured and the run would report success; refusing.")
    if args.limit:
        jobs = jobs[: args.limit]
    if args.dry_run:
        dry_run(args, jobs)
        return

    have = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in have]
    counts = {"done": 0, "error": 0, "timeout": 0,
              "skipped": len(jobs) - len(todo), "identity_no": 0,
              "triples_written": 0}
    sink = Sink(args.out, FIELDS)
    # `provenance=False`: the main file's sidecar already records the commit,
    # the fingerprint and the parameters once per config_hash, and this file
    # joins to it on that key.  A second provenance sidecar for a sidecar would
    # be a third copy of the same rows.
    tsink = Sink(triples_path(args.out), TRIPLE_FIELDS, provenance=False)
    t0 = time.time()

    def on_result(job, res):
        counts[{"ok": "done"}.get(res["status"], res["status"])] += 1
        if res.get("identity_ok") == "no":
            counts["identity_no"] += 1
        # The triples go down FIRST.  A kill between the two writes then leaves
        # triples whose config_hash has no row -- visible, joinable, discardable
        # -- rather than a row that claims 200 triples none of which are on
        # disk, which reads as data loss and is not detectable from the file.
        for S, delta in res.pop("_triples", ()):
            tsink.write({KEY: job[KEY], "map": job["map"], "k": job["k"],
                         "scenario": job["scenario"], "selector": job["selector"],
                         "a1": S[0], "a2": S[1], "a3": S[2], "delta": delta})
            counts["triples_written"] += 1
        sink.write({**job, **res})
        print(f"  {job['map']:24s} k={job['k']:5d} s={job['scenario']} "
              f"{job['selector']:9s} {res['status']:8s} "
              f"h_pairs={res.get('h_pairs')} h_all={res.get('h_all')} "
              f"rise={res.get('rise')} n_triples+={res.get('n_triples_positive')} "
              f"identity={res.get('identity_ok')} "
              f"{res.get('seconds_total')}s", flush=True)

    run_phase(todo, instance_hyper, args.workers, args.timeout, True, on_result)
    sink.close()
    tsink.close()
    print(f"25_run_hyper: {counts} in {fmt_hms(time.time() - t0)}")
    print(f"  per-triple sidecar: {triples_path(args.out)}")
    if counts["identity_no"]:
        print(f"  {counts['identity_no']} row(s) recorded identity_ok=no: "
              f"h_pairs and beta_1 are two proved optima of one integer "
              f"program and disagreed. Do not use this file until that is "
              f"resolved.")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
