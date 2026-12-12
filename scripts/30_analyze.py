#!/usr/bin/env python3
"""Results CSVs -> tables: medians, bootstrap CIs, and the sigma comparison.

Reads any of the run outputs (10_run_groups, 20_run_breadth, 21_run_calibration,
22_run_primal_budget) and prints the tables the text needs.  Rows whose status
is not `ok` are counted and excluded, never silently dropped.

--merge additionally folds every run into one long table with provenance, and
prints the five tables and the correlations that the characterization needs.

WHY PROVENANCE IS NOT DECORATION.  The runs are not interchangeable.  The gate
used a 120 s primal budget and LaCAM3 alone; breadth's low-density arm used
120 s + 120 s of LaCAM3 and MAPF-LNS2; its congested arm used 300 s + 300 s;
calibration used 10 s + 10 s on instances small enough for that to be converged.
A smaller budget gives a worse U, which inflates U - SIC and depresses rho_hat,
so a median taken across budgets is not a measurement of anything.  Every table
below therefore keys a configuration on (map, k, primal budget), and the budget
column is never dropped.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import ROOT, load_rows  # noqa: E402

BOOT_SEED = 20260812


def num(row, col):
    v = row.get(col)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def boot_ci(values, stat=np.median, n=10000, alpha=0.05):
    """Percentile bootstrap CI; deterministic given BOOT_SEED."""
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if len(a) < 2:
        return (float(a[0]), float(a[0])) if len(a) == 1 else (float("nan"),) * 2
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    reps = stat(a[idx], axis=1)
    return float(np.quantile(reps, alpha / 2)), float(np.quantile(reps, 1 - alpha / 2))


def med(rows, col):
    vals = [num(r, col) for r in rows]
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else float("nan")


def split_status(rows):
    ok = [r for r in rows if r.get("status") in (None, "", "ok")]
    bad = {}
    for r in rows:
        s = r.get("status")
        if s not in (None, "", "ok"):
            bad[s] = bad.get(s, 0) + 1
    return ok, bad


def table_by(rows, keys, cols, out):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)

    def sort_key(t):
        return tuple(float(x) if str(x).lstrip("-").replace(".", "").isdigit() else str(x)
                     for x in t)

    head = " ".join(f"{k:>10s}" for k in keys) + f" {'n':>4s}"
    head += "".join(f" {c:>16s}" for c in cols)
    out.append(head)
    out.append("-" * len(head))
    for key in sorted(groups, key=sort_key):
        g = groups[key]
        line = " ".join(f"{str(k):>10s}" for k in key) + f" {len(g):>4d}"
        for c in cols:
            if c == "rho_hat":
                m = med(g, c)
                lo, hi = boot_ci([num(r, c) for r in g])
                line += f" {m:7.4f}[{lo:.3f},{hi:.3f}]"
            else:
                line += f" {med(g, c):16.4f}"
        out.append(line)
    return out


def sigma_table(rows, out):
    """Group-bound experiment: the pairwise cover against the disjoint-group family."""
    groups = {}
    for r in rows:
        groups.setdefault((r.get("map"), r.get("k"), r.get("sigma")), []).append(r)
    out.append("")
    out.append("sigma comparison (lambda = pairwise cover, group = sum_C Delta_C)")
    head = (f"{'map':24s} {'k':>5s} {'sigma':>5s} {'n':>4s} {'med lam':>9s} "
            f"{'med group':>10s} {'group>lam':>10s} {'med L-SIC':>10s} "
            f"{'med rho_hat':>20s} {'med s_groups':>12s}")
    out.append(head)
    out.append("-" * len(head))
    for key in sorted(groups, key=lambda t: (str(t[0]), int(t[1] or 0), int(t[2] or 0))):
        g = groups[key]
        wins = sum(1 for r in g if (num(r, "group_bound") or 0) > (num(r, "lam") or 0))
        lo, hi = boot_ci([num(r, "rho_hat") for r in g])
        lsic = [(num(r, "L") or 0) - (num(r, "SIC") or 0) for r in g]
        out.append(
            f"{str(key[0]):24s} {str(key[1]):>5s} {str(key[2]):>5s} {len(g):>4d} "
            f"{med(g,'lam'):9.1f} {med(g,'group_bound'):10.1f} {wins:>7d}/{len(g):<3d} "
            f"{statistics.median(lsic):10.1f} "
            f"{med(g,'rho_hat'):9.4f}[{lo:.3f},{hi:.3f}] {med(g,'seconds_groups'):12.1f}"
        )
    return out


def calibration_table(rows, out):
    solved = [r for r in rows if str(r.get("opt_solved")) == "1"]
    out.append("")
    out.append(f"calibration: {len(solved)}/{len(rows)} instances closed by the optimal solver")
    head = (f"{'map':24s} {'k':>5s} {'n':>4s} {'med rho_hat':>12s} {'med rho':>10s} "
            f"{'rho/rho_hat':>12s} {'med U/C*':>10s} {'med congestion':>14s}")
    out.append(head)
    out.append("-" * len(head))
    groups = {}
    for r in solved:
        groups.setdefault((r.get("map"), r.get("k")), []).append(r)
    for key in sorted(groups, key=lambda t: (str(t[0]), int(t[1] or 0))):
        g = groups[key]
        out.append(
            f"{str(key[0]):24s} {str(key[1]):>5s} {len(g):>4d} {med(g,'rho_hat'):12.4f} "
            f"{med(g,'rho'):10.4f} {med(g,'understatement'):12.3f} "
            f"{med(g,'U_over_Cstar'):10.4f} {med(g,'congestion'):14.4f}"
        )
    if solved:
        lo, hi = boot_ci([num(r, "understatement") for r in solved])
        out.append(f"\noverall rho / rho_hat: median "
                   f"{med(solved,'understatement'):.3f} 95% CI [{lo:.3f}, {hi:.3f}]")
    unsolved = [r for r in rows if str(r.get("opt_solved")) != "1" and num(r, "rho_upper")]
    if unsolved:
        out.append(f"unclosed instances bracket rho in [rho_hat, rho_upper]: "
                   f"median rho_hat {med(unsolved,'rho_hat'):.4f}, "
                   f"median rho_upper {med(unsolved,'rho_upper'):.4f} ({len(unsolved)} rows)")
    return out


def budget_table(rows, out):
    out.append("")
    out.append("primal budget sweep: U - SIC as a fraction of SIC")
    groups = {}
    for r in rows:
        groups.setdefault(r.get("map"), {}).setdefault(r.get("budget"), []).append(r)
    budgets = sorted({r.get("budget") for r in rows}, key=lambda b: float(b or 0))
    head = f"{'map':24s} {'k':>5s}" + "".join(f" {'b=' + str(int(float(b))):>10s}" for b in budgets)
    out.append(head)
    out.append("-" * len(head))
    for m in sorted(groups):
        ks = {r.get("k") for b in groups[m].values() for r in b}
        line = f"{m:24s} {str(sorted(ks)[0]):>5s}"
        for b in budgets:
            g = groups[m].get(b)
            line += f" {med(g, 'gap_over_sic'):10.4f}" if g else f" {'-':>10s}"
        out.append(line)
    return out


# ============================================================ the merged table

MERGED_FIELDS = [
    # provenance first, because it is what makes the rest comparable
    "source", "run", "primal_budget", "primal_solvers", "primal_source",
    "n_seeds", "seeds", "sigma", "node_limit", "dt", "dx", "scenario_family",
    "dual_processes", "status", "status_dual", "status_primal",
    # identity
    "map", "k", "scenario", "n_free",
    # the measurement
    "SIC", "L", "U", "gamma", "congestion", "rho_hat", "ceiling_pairs",
    "lam", "beta2", "beta2_method", "n_cardinal_pairs", "binding", "mdd_bytes", "seconds_mdd", "group_bound", "sum_delta_pairs", "max_delta",
    "n_candidate_pairs", "n_positive_delta", "n_hit_node_limit",
    "seconds_dual", "seconds_groups", "seconds_primal",
    # calibration only
    "C_star", "opt_solved", "rho", "rho_upper", "understatement", "U_over_Cstar",
]

# What each source file is, where the run scripts do not record it per row.
#
# gate.csv has no manifest and stores neither the budget nor
# the solver.  Its per-instance total is 121-123 s against a dual of 0-7 s
# (results/gate.log), which is the 120 s LaCAM3 budget used for that run; --processes defaults to 30, so its seconds_dual is wall
# clock over 30 internal workers and is NOT comparable with any other run's.
SOURCE_META = {
    "gate.csv": dict(run="gate", primal_budget=120.0, primal_solvers="lacam3",
                     sigma=2, node_limit=10000, dual_processes=30, n_seeds=1),
    "breadth.csv": dict(run="breadth", primal_solvers="lacam3+mapf-lns2",
                        dual_processes=1, n_seeds=1),
    "groups.csv": dict(run="jobA", primal_solvers="lacam3+mapf-lns2",
                       dual_processes=1, n_seeds=1),
    "calibration.csv": dict(run="calibration", primal_solvers="lacam3+mapf-lns2",
                            dual_processes=1, n_seeds=1),
    "congestion.csv": dict(run="E1", primal_solvers="lacam3+mapf-lns2",
                           dual_processes=1, n_seeds=1, sigma=2),
    "main.csv": dict(run="E2", primal_solvers="lacam3+mapf-lns2",
                     dual_processes=1),
    "ablation.csv": dict(run="E5/E6", primal_solvers="from E2",
                         dual_processes=1),
    "budget_e3.joined.csv": dict(run="E3", primal_solvers="lacam3+mapf-lns2",
                                 dual_processes=1, sigma=2),
    "scen_even.csv": dict(run="E8", primal_solvers="lacam3+mapf-lns2",
                          dual_processes=1),
    "eecbs.csv": dict(run="E7", primal_solvers="n/a", dual_processes=1),
}

# A run that records ONE status per row is recording both sides at once.  These
# are the readings, stated rather than guessed: a dual timeout leaves the primal
# unattempted, and `primal_missing` is by definition a finished dual.
COMBINED_STATUS = {
    "ok": ("ok", "ok"),
    "timeout": ("timeout", "not attempted"),
    "error": ("error", "not attempted"),
    "primal_missing": ("ok", "missing"),
}


def _f(row, col):
    return num(row, col)


def merge_rows(paths):
    """One long table with provenance; nothing is dropped, nothing is invented."""
    out = []
    n_free_by_map = {}
    for path in paths:
        base = os.path.basename(path)
        meta = SOURCE_META.get(base, dict(run=os.path.splitext(base)[0],
                                          primal_solvers="lacam3+mapf-lns2",
                                          dual_processes=1))
        for r in load_rows(path):
            if not r.get("map"):
                continue
            m = {c: r.get(c, "") for c in MERGED_FIELDS if c in r}
            m["source"] = base
            m["run"] = meta["run"]
            m["primal_solvers"] = meta["primal_solvers"]
            m["dual_processes"] = meta["dual_processes"]
            for c in ("sigma", "node_limit"):
                if not m.get(c):
                    m[c] = meta.get(c, "")
            # primal budget: per row where the run recorded it, else documented
            lt, nt = _f(r, "lacam_time"), _f(r, "lns_time")
            if lt is not None and nt is not None:
                m["primal_budget"] = lt + nt
            elif r.get("budget"):
                m["primal_budget"] = _f(r, "budget")
            else:
                m["primal_budget"] = meta.get("primal_budget", "")

            # E2 and E8 record the two sides separately; the other runs
            # record one status for the pair.  Both forms end up as all three
            # columns so an aggregate can pick its population without knowing
            # which run a row came from.
            sd, sp = r.get("status_dual"), r.get("status_primal")
            if sd or sp:
                m["status_dual"], m["status_primal"] = sd or "", sp or ""
                m["status"] = "ok" if (sd == "ok" and sp == "ok") else (
                    sd if sd != "ok" else sp)
            else:
                st = r.get("status") or "ok"
                m["status"] = st
                m["status_dual"], m["status_primal"] = COMBINED_STATUS.get(
                    st, (st, st))
            m["scenario_family"] = r.get("scenario_family") or "scen-random"
            if r.get("seeds"):
                m["seeds"] = r["seeds"]
                m["n_seeds"] = len([s for s in str(r["seeds"]).split(",") if s != ""])
            else:
                m["n_seeds"] = meta.get("n_seeds", 1)
                m["seeds"] = r.get("seed", "")
            for c, d in (("dt", 8), ("dx", 4)):
                if not m.get(c):
                    m[c] = r.get(c) or d
            # E2 names congestion `c`; the other runs name it `congestion`
            if not m.get("congestion") and r.get("c") not in (None, ""):
                m["congestion"] = r["c"]
            if r.get("n_free"):
                n_free_by_map[r["map"]] = r["n_free"]
            # derived quantities the older files do not store, computed from
            # SIC / L / U in the same row -- never carried over from elsewhere
            sic, L, U = _f(r, "SIC"), _f(r, "L"), _f(r, "U")
            if None not in (sic, U) and sic:
                gap = U - sic
                if not m.get("congestion"):
                    m["congestion"] = round(gap / sic, 6)
                if gap > 0:
                    if not m.get("rho_hat") and L is not None:
                        m["rho_hat"] = round((L - sic) / gap, 6)
                    sd = _f(r, "sum_delta_pairs")
                    if sd is None:
                        sd = _f(r, "sum_delta")  # gate.csv spells it this way
                    if not m.get("ceiling_pairs") and sd is not None:
                        m["ceiling_pairs"] = round(sd / gap, 6)
                    if not m.get("sum_delta_pairs") and sd is not None:
                        m["sum_delta_pairs"] = sd
            # gate.csv stores no lambda.  At sigma = 2 compute_bound sets
            # group_bound = 0 and L = SIC + max(lambda, 0), so lambda = L - SIC
            # identically -- a definition, not an estimate.
            if not m.get("lam") and L is not None and sic is not None \
                    and str(m.get("sigma")) in ("2", "2.0"):
                m["lam"] = int(L - sic)
            out.append(m)
    for m in out:  # map size, from any run that recorded it for that map
        if not m.get("n_free"):
            m["n_free"] = n_free_by_map.get(m["map"], "")
    return out


def instance_key(r):
    """One measured instance: the same thing measured twice is not two draws.

    The scenario family is part of the identity: scen-even scenario 1 and
    scen-random scenario 1 are different instances that happen to share a
    number, and merging them would be the same mistake the distance cache was
    guarded against.
    """
    try:
        return (r["map"], int(float(r["k"])), str(r.get("scenario")),
                str(r.get("scenario_family") or "scen-random"),
                int(float(r.get("sigma") or 2)),
                budget_of(r),
                str(r.get("node_limit") or ""))
    except (TypeError, ValueError):
        return None


def dedupe(rows):
    """Drop repeats of the same instance, keeping the first source given.

    Two runs can cover the same (map, k, scenario) at the same budget --
    breadth.csv and groups.csv both hold den520d k=400.  The dual phase is
    deterministic, so SIC, L and lambda agree exactly.  The primal is an
    anytime search on a wall-clock budget, so U does NOT agree: the seed fixes
    MAPF-LNS2's random choices but not how far it gets in 120 s on a machine
    under a different load.  Pooling both would double-weight the configuration
    and quietly average two draws of a stochastic quantity, so one is kept and
    the disagreement is reported rather than hidden.
    """
    seen = {}
    kept, report = [], []
    n_dup = n_diff = 0
    worst = (0.0, None)
    for r in rows:
        key = instance_key(r)
        if key is None:
            kept.append(r)
            continue
        prev = seen.get(key)
        if prev is None:
            seen[key] = r
            kept.append(r)
            continue
        n_dup += 1
        diffs = [c for c in ("SIC", "L", "U", "lam", "rho_hat")
                 if str(prev.get(c)) != str(r.get(c))]
        if diffs:
            n_diff += 1
            a, b = _f(prev, "rho_hat"), _f(r, "rho_hat")
            if a is not None and b is not None and abs(a - b) > worst[0]:
                worst = (abs(a - b), (key[0], key[1], key[2], prev["source"],
                                      a, r["source"], b))
    if n_dup:
        report.append(f"deduplicated {n_dup} repeated instances "
                      f"(same map, k, scenario, sigma, budget, node limit); "
                      f"{n_diff} of them disagreed")
        if worst[1]:
            m, k, s, s1, a, s2, b = worst[1]
            report.append(f"  largest disagreement: {m} k={k} scen={s}  "
                          f"rho_hat {a:.4f} ({s1}) vs {b:.4f} ({s2}); the dual "
                          f"half is identical, so this is the primal alone")
    return kept, report


def write_merged(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MERGED_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in MERGED_FIELDS})
    return path


def config_key(r):
    """A configuration is (map, k, primal budget, scenario family).

    Never map and k alone: a smaller primal budget gives a worse U, which
    depresses rho_hat, and a different scenario family is a different set of
    start and goal pairs.
    """
    return (r["map"], int(float(r["k"])), budget_of(r),
            str(r.get("scenario_family") or "scen-random"))


def by_config(rows):
    g = {}
    for r in rows:
        g.setdefault(config_key(r), []).append(r)
    return g


def completion(rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    return len(ok), len(rows), (len(ok) / len(rows) if rows else float("nan"))


# An ABSENT primal budget is not a budget of zero.  The 16 `primal_missing`
# rows in breadth.csv -- the maze instances where LaCAM3 segfaulted and
# MAPF-LNS2 could not finish -- carry a blank `lacam_time`/`lns_time`, so
# `primal_budget` is "".  Substituting 0 would put them in the same
# configuration as a genuine zero-second run, and there is no such run to
# collide with today only because nobody has done one.  BUDGET_ABSENT is
# outside the range of any real budget, so it sorts and groups on its own and
# prints as what it is.
BUDGET_ABSENT = -1.0


def budget_of(row):
    """The primal budget of a row, or BUDGET_ABSENT when it has none."""
    v = row.get("primal_budget")
    if v in (None, ""):
        return BUDGET_ABSENT
    try:
        return float(v)
    except (TypeError, ValueError):
        return BUDGET_ABSENT


def _fmt_budget(b):
    """Format a budget for a table.  Tolerates '' and None."""
    if b in (None, "") or (isinstance(b, float) and b == BUDGET_ABSENT):
        return "none"
    b = float(b)
    return f"{int(b)}s" if b and b.is_integer() else f"{b}s"


def q(v, width, places=1):
    """A quantity that does not exist prints as '-', never as 'nan'."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return f"{'-':>{width}s}"
    return f"{v:{width}.{places}f}"


# ------------------------------------------------------------------ 1. decay

def decay_table(rows, out):
    """Per configuration, sorted by congestion: the spine of the text.

    Every column here is about the BOUND, so a row that carries no `L` has no
    place in it.  `results/congestion.csv` is a primal-only run -- it measures
    the congestion axis (U - SIC)/SIC and computes no bound at all, so all 288
    of its usable rows reach the merge with an empty `L`.  Taking the
    median over `(_f(r,"L") or 0) - (_f(r,"SIC") or 0)` would turn "absent"
    into zero and print L - SIC as -450, -8386, -17546 for those
    configurations, with rho_hat as nan, although 0 rows have an `L` that is
    present and below its `SIC`.

    What is dropped is the SOURCE, not the row.  A run that computes `L` and
    failed on an instance -- breadth's 39 dual timeouts -- attempted the bound
    and belongs in the completion denominator; the medians already exclude it
    through `status == "ok"`.  A run that computes no bound at all never
    attempted it, and counting its instances as incomplete would understate
    every completion rate in the table.  So a source is excluded exactly when
    it produced no `L` on any row.
    """
    sig2 = [r for r in rows if str(r.get("sigma")) in ("2", "2.0")]
    has_L = set()
    for r in rows:
        if _f(r, "L") is not None:
            has_L.add(r.get("source"))
    dropped_by_source = {}
    keep = []
    for r in sig2:
        s = r.get("source")
        if s in has_L:
            keep.append(r)
        else:
            dropped_by_source[s] = dropped_by_source.get(s, 0) + 1
    n_dropped = len(sig2) - len(keep)
    sig2 = keep
    groups = by_config(sig2)
    entries = []
    for key, g in groups.items():
        ok = [r for r in g if r.get("status") == "ok"]
        n_ok, n_all, rate = completion(g)
        if not ok:
            entries.append((float("inf"), key, g, ok, n_ok, n_all, rate))
            continue
        entries.append((med(ok, "congestion"), key, g, ok, n_ok, n_all, rate))
    entries.sort(key=lambda t: (math.isinf(t[0]), t[0]))

    out.append("")
    out.append("TABLE 1 -- DECAY.  Median per configuration, sorted by congestion.")
    out.append("A configuration is (map, k, primal budget); budgets are never pooled.")
    if n_dropped:
        by = ", ".join(f"{k} {v}" for k, v in sorted(dropped_by_source.items()))
        out.append(f"{n_dropped} rows come from a source that computes no bound "
                   f"and are excluded (every column here is about L): {by}. "
                   f"Rows from a source that does compute L are kept in the "
                   f"completion denominator even when the instance failed.")
    head = (f"{'map':24s} {'k':>5s} {'budget':>7s} {'n':>4s} {'compl':>6s} "
            f"{'congestion':>11s} {'L-SIC':>8s} {'U-SIC':>9s} "
            f"{'rho_hat':>22s} {'ceiling':>8s} {'dual s':>9s}")
    out.append(head)
    out.append("-" * len(head))
    for cong, key, g, ok, n_ok, n_all, rate in entries:
        m, k, b, fam = key
        if not ok:
            out.append(f"{m:24s} {k:>5d} {_fmt_budget(b):>7s} {n_all:>4d} "
                       f"{rate:>6.0%} {'--- no instance completed ---':>60s}")
            continue
        # `ok` has already been filtered to rows carrying an L, so these
        # subtractions are between two measured quantities.  A missing SIC or U
        # would still be a defect and there is none: `_f` returning None here
        # would raise rather than print a negative median.
        lsic = statistics.median([_f(r, "L") - _f(r, "SIC") for r in ok])
        usic = statistics.median([_f(r, "U") - _f(r, "SIC") for r in ok
                                  if _f(r, "U") is not None] or [float("nan")])
        lo, hi = boot_ci([_f(r, "rho_hat") for r in ok])
        ds = med(ok, "seconds_dual")
        star = "*" if int(float(ok[0].get("dual_processes") or 1)) != 1 else " "
        out.append(
            f"{m:24s} {k:>5d} {_fmt_budget(b):>7s} {n_ok:>4d} {rate:>6.0%} "
            f"{cong:11.4f} {lsic:8.1f} {usic:9.1f} "
            f"{med(ok,'rho_hat'):9.4f}[{lo:.3f},{hi:.3f}] "
            f"{q(med(ok,'ceiling_pairs'),8,3)} {q(ds,8)}{star}"
        )
    out.append("* seconds_dual is wall clock over 30 internal workers, not "
               "single-process; not comparable with the other rows.")
    return out


# ---------------------------------------------------------- 2. certification

def certification_table(rows, out):
    """The gap a document reports today against the gap this bound certifies."""
    sig2 = [r for r in rows if str(r.get("sigma")) in ("2", "2.0")]
    groups = by_config(sig2)
    entries = []
    for key, g in groups.items():
        ok = [r for r in g if r.get("status") == "ok"
              and None not in (_f(r, "L"), _f(r, "U"), _f(r, "SIC"))]
        if not ok:
            continue
        today = statistics.median([(_f(r, "U") - _f(r, "SIC")) / _f(r, "SIC") for r in ok])
        withb = statistics.median([(_f(r, "U") - _f(r, "L")) / _f(r, "L") for r in ok])
        abs_today = statistics.median([_f(r, "U") - _f(r, "SIC") for r in ok])
        abs_withb = statistics.median([_f(r, "U") - _f(r, "L") for r in ok])
        red = (today - withb) / today if today > 0 else None
        entries.append((today, key, len(ok), today, withb, red, abs_today, abs_withb))
    entries.sort(key=lambda t: t[0])

    out.append("")
    out.append("TABLE 2 -- CERTIFICATION.  What a reader is told the plan might be losing.")
    out.append("Percentage and absolute units both, because a 60% reduction of a 0.05% gap")
    out.append("and a 17% reduction of a 1.4% gap are not the same claim.")
    head = (f"{'map':24s} {'k':>5s} {'budget':>7s} {'n':>4s} "
            f"{'(U-SIC)/SIC':>12s} {'(U-L)/L':>10s} {'reduction':>10s} "
            f"{'U-SIC':>9s} {'U-L':>9s} {'units closed':>13s}")
    out.append(head)
    out.append("-" * len(head))
    for _s, key, n, today, withb, red, abs_today, abs_withb in entries:
        m, k, b, fam = key
        rs = f"{red:9.1%}" if red is not None else f"{'-':>9s}"
        out.append(
            f"{m:24s} {k:>5d} {_fmt_budget(b):>7s} {n:>4d} "
            f"{today:12.5f} {withb:10.5f} {rs} "
            f"{abs_today:9.1f} {abs_withb:9.1f} {abs_today - abs_withb:13.1f}"
        )
    return out


# --------------------------------------------------------------- 3. groups

def groups_table(rows, out):
    """sigma 2 against 3 against 4: bound, ratio to sigma=2, wall clock."""
    have = sorted({str(r.get("sigma")) for r in rows if r.get("sigma")})
    if len(have) < 2:
        out.append("")
        out.append("TABLE 3 -- GROUPS.  Not produced: no sigma > 2 rows in the merged set.")
        return out
    per = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        s = int(float(r.get("sigma") or 2))
        per.setdefault((r["map"], int(float(r["k"])), budget_of(r)),
                       {}).setdefault(s, []).append(r)

    # only configurations that actually have a sigma > 2 measurement: this is a
    # comparison, and a row with nothing to compare against is not one
    per = {k: v for k, v in per.items() if any(s > 2 for s in v)}
    if not per:
        out.append("")
        out.append("TABLE 3 -- GROUPS.  Not produced: no configuration has both "
                   "sigma = 2 and sigma > 2.")
        return out

    out.append("")
    out.append("TABLE 3 -- GROUPS.  The disjoint family against the pairwise cover,")
    out.append("on the configurations where sigma > 2 was actually run.")
    out.append("bound = max(lambda, sum_C Delta_C); the two are alternatives, never addends.")
    head = (f"{'map':24s} {'k':>5s} {'budget':>7s} {'sigma':>5s} {'n':>4s} "
            f"{'med lam':>9s} {'med group':>10s} {'med bound':>10s} "
            f"{'vs sigma=2':>11s} {'group>lam':>10s} {'dual s':>9s} {'group s':>9s}")
    out.append(head)
    out.append("-" * len(head))
    for key in sorted(per, key=lambda t: (t[0], t[1], t[2])):
        m, k, b = key
        base = None
        for s in sorted(per[key]):
            g = per[key][s]
            bound = statistics.median(
                [max(_f(r, "lam") or 0, _f(r, "group_bound") or 0) for r in g])
            if s == 2:
                base = bound
            ratio = (bound / base) if base else None
            wins = sum(1 for r in g
                       if (_f(r, "group_bound") or 0) > (_f(r, "lam") or 0))
            out.append(
                f"{m:24s} {k:>5d} {_fmt_budget(b):>7s} {s:>5d} {len(g):>4d} "
                f"{q(med(g,'lam'),9)} {q(med(g,'group_bound'),10)} {q(bound,10)} "
                f"{q(ratio,11,3)} {wins:>7d}/{len(g):<3d} "
                f"{q(med(g,'seconds_dual'),9)} {q(med(g,'seconds_groups'),9)}"
            )
    return out


# ----------------------------------------------------------------- 5. cost

def cost_table(rows, out):
    """Dual seconds and completion against k and map size, failures included."""
    sig2 = [r for r in rows if str(r.get("sigma")) in ("2", "2.0")
            and int(float(r.get("dual_processes") or 1)) == 1]
    groups = by_config(sig2)
    entries = []
    for key, g in groups.items():
        n_ok, n_all, rate = completion(g)
        ok = [r for r in g if r.get("status") == "ok"]
        nf = _f(g[0], "n_free")
        entries.append((nf or 0, key[1], key, g, ok, n_ok, n_all, rate))
    entries.sort(key=lambda t: (t[0], t[1]))

    out.append("")
    out.append("TABLE 5 -- COST.  Single-process dual seconds and completion rate.")
    out.append("Timeouts are rows here, not omissions.")
    head = (f"{'map':24s} {'free':>7s} {'k':>5s} {'budget':>7s} {'n':>4s} "
            f"{'compl':>6s} {'med dual s':>11s} {'max dual s':>11s} "
            f"{'cand pairs':>11s} {'status counts':>28s}")
    out.append(head)
    out.append("-" * len(head))
    for nf, _k, key, g, ok, n_ok, n_all, rate in entries:
        m, k, b, fam = key
        counts = {}
        for r in g:
            counts[r.get("status")] = counts.get(r.get("status"), 0) + 1
        cstr = " ".join(f"{s}={c}" for s, c in sorted(counts.items()))
        if ok:
            dvals = [_f(r, "seconds_dual") for r in ok if _f(r, "seconds_dual") is not None]
            dm = statistics.median(dvals) if dvals else float("nan")
            dx = max(dvals) if dvals else float("nan")
            cp = med(ok, "n_candidate_pairs")
            out.append(f"{m:24s} {nf:>7.0f} {k:>5d} {_fmt_budget(b):>7s} {n_all:>4d} "
                       f"{rate:>6.0%} {dm:11.1f} {dx:11.1f} {cp:11.0f} {cstr:>28s}")
        else:
            out.append(f"{m:24s} {nf:>7.0f} {k:>5d} {_fmt_budget(b):>7s} {n_all:>4d} "
                       f"{rate:>6.0%} {'-':>11s} {'-':>11s} {'-':>11s} {cstr:>28s}")
    return out


# ------------------------------------------------------- budget, side by side

def budget_difference(rows, out):
    """The same configuration at two budgets: what the budget alone moves."""
    sig2 = [r for r in rows if str(r.get("sigma")) in ("2", "2.0")
            and r.get("status") == "ok"]
    per = {}
    for r in sig2:
        per.setdefault((r["map"], int(float(r["k"]))), {}).setdefault(
            budget_of(r), []).append(r)
    shared = {k: v for k, v in per.items() if len(v) > 1}

    out.append("")
    out.append("BUDGET A.  The same configuration in two different runs.")
    if not shared:
        out.append("  none: no (map, k) appears at two budgets in this merge.")
        return out
    out.append("  READ THIS WITH CARE.  The two rows differ in the primal budget AND")
    out.append("  in the solver set: the gate runs LaCAM3 alone for 120 s, the other")
    out.append("  runs use LaCAM3 and MAPF-LNS2 for 120 s each.  The difference below")
    out.append("  is the two changes together.  For the budget on its own, with the")
    out.append("  solver set held fixed, see BUDGET B.")
    head = (f"{'map':24s} {'k':>5s} {'budget':>8s} {'solvers':>18s} {'n':>4s} "
            f"{'med U':>10s} {'med U-SIC':>10s} {'med rho_hat':>12s} {'d rho_hat':>10s}")
    out.append(head)
    out.append("-" * len(head))
    for key in sorted(shared):
        m, k = key
        base = None
        for b in sorted(shared[key]):
            g = shared[key][b]
            rh = med(g, "rho_hat")
            if base is None:
                base = rh
            usic = statistics.median([(_f(r, "U") or 0) - (_f(r, "SIC") or 0) for r in g])
            out.append(f"{m:24s} {k:>5d} {_fmt_budget(b):>8s} "
                       f"{str(g[0].get('primal_solvers')):>18s} {len(g):>4d} "
                       f"{med(g,'U'):10.1f} {usic:10.1f} {rh:12.4f} "
                       f"{rh - base:+10.4f}")
    return out


def budget_sweep(rows, sweep_path, out):
    """rho_hat against the primal budget, with the solver set held fixed.

    22_run_primal_budget sets lacam_time = lns_time = budget, so its `budget`
    column b is a total primal budget of 2b: b = 120 is exactly the 240 s of
    breadth's low-density arm and b = 300 is exactly the 600 s of its congested
    arm, with LaCAM3 and MAPF-LNS2 in both.  It records U only.

    L is a property of the dual phase alone and does not depend on the primal
    at all, so the L already measured for the same (map, k, scenario) pairs
    with each U to give rho_hat at every budget.  That isolates the budget:
    nothing else in the expression changes.
    """
    sweep = load_rows(sweep_path) if os.path.exists(sweep_path) else []
    out.append("")
    out.append("BUDGET B.  rho_hat against the primal budget, solver set held fixed.")
    if not sweep:
        out.append(f"  not produced: {sweep_path} absent.")
        return out
    out.append("  L is measured by the deterministic dual phase and does not depend on")
    out.append("  the primal, so it is held constant while U varies with the budget.")
    out.append("  A budget column of b means b seconds of LaCAM3 AND b of MAPF-LNS2.")

    # L, SIC for each (map, k, scenario) from the merged set
    lut = {}
    for r in rows:
        if r.get("status") != "ok" or str(r.get("sigma")) not in ("2", "2.0"):
            continue
        L, sic = _f(r, "L"), _f(r, "SIC")
        if L is None or sic is None:
            continue
        lut.setdefault((r["map"], int(float(r["k"])), str(r.get("scenario"))),
                       (L, sic, r["source"]))

    budgets = sorted({_f(r, "budget") for r in sweep if _f(r, "budget")})
    head = (f"{'map':24s} {'k':>5s} {'L-SIC':>7s}"
            + "".join(f" {'b=' + str(int(b)):>13s}" for b in budgets)
            + f"  {'L from':>16s}")
    out.append(head)
    out.append("-" * len(head))
    per = {}
    for r in sweep:
        per.setdefault((r["map"], int(float(r["k"])), str(r.get("scenario"))),
                       {})[_f(r, "budget")] = r
    missing = []
    for key in sorted(per, key=lambda t: (t[0], t[1])):
        m, k, scen = key
        got = lut.get(key)
        if got is None:
            missing.append(f"{m} k={k} scen={scen}")
            continue
        L, sic, src = got
        line = f"{m:24s} {k:>5d} {L - sic:7.0f}"
        for b in budgets:
            r = per[key].get(b)
            U = _f(r, "U") if r is not None else None
            if U is None or U <= sic:
                line += f" {'-':>13s}"
                continue
            line += f" {(L - sic) / (U - sic):13.4f}"
        out.append(line + f"  {src:>16s}")
    if missing:
        out.append(f"  no L yet for: {', '.join(missing)} -- these are congested")
        out.append("  cells whose bound has not been measured at this scenario.")
    bad = [r for r in sweep if r.get("status") != "ok"]
    if bad:
        cells = sorted({f"{r['map']} k={r['k']}" for r in bad})
        out.append(f"  {len(bad)} sweep rows are not ok ({', '.join(cells)}): "
                   f"no feasible plan was found at any budget.")
    return out


# ------------------------------------------------------------- correlations

def correlations(rows, out):
    """log10(congestion) against rho_hat and against the ceiling."""
    try:
        from scipy import stats
    except ImportError:
        out.append("\nCORRELATIONS: scipy unavailable")
        return out
    sig2 = [r for r in rows if str(r.get("sigma")) in ("2", "2.0")
            and r.get("status") == "ok"]
    groups = by_config(sig2)

    out.append("")
    out.append("CORRELATIONS.  log10(congestion) against the two decay quantities.")
    out.append("Reported per configuration (the median of its instances), because")
    out.append("instances of one configuration are not independent draws.")
    head = f"{'level':>14s} {'y':>15s} {'n':>5s} {'Pearson r':>22s} {'Spearman rho':>22s}"
    out.append(head)
    out.append("-" * len(head))

    for level, items in (("configuration",
                          [(med(g, "congestion"), med(g, "rho_hat"),
                            med(g, "ceiling_pairs")) for g in groups.values()]),
                         ("instance",
                          [(_f(r, "congestion"), _f(r, "rho_hat"),
                            _f(r, "ceiling_pairs")) for r in sig2])):
        usable_ = [(c, rh, ce) for c, rh, ce in items
                   if c is not None and c > 0 and not math.isnan(c)]
        dropped = len(items) - len(usable_)
        x = np.log10(np.array([c for c, _, _ in usable_], dtype=float))
        for name, idx in (("rho_hat", 1), ("ceiling_pairs", 2)):
            y = np.array([t[idx] if t[idx] is not None else np.nan
                          for t in usable_], dtype=float)
            keep = ~np.isnan(y)
            xs, ys = x[keep], y[keep]
            if len(xs) < 3:
                out.append(f"{level:>14s} {name:>15s} {len(xs):>5d} "
                           f"{'too few points':>22s}")
                continue
            pr = stats.pearsonr(xs, ys)
            sr = stats.spearmanr(xs, ys)
            out.append(
                f"{level:>14s} {name:>15s} {len(xs):>5d} "
                f"{pr.statistic:8.4f} (p={pr.pvalue:.2g}) "
                f"{sr.statistic:8.4f} (p={sr.pvalue:.2g})"
            )
        if dropped:
            out.append(f"{'':>14s} {dropped} of {len(items)} dropped: "
                       f"congestion = 0, where log10 is undefined "
                       f"(U == SIC, so there is nothing to recover)")
    return out


def run_merge(args):
    paths = [p for p in args.merge if os.path.exists(p)]
    missing = [p for p in args.merge if not os.path.exists(p)]
    rows = merge_rows(paths)
    raw_n = len(rows)
    rows, dup_report = dedupe(rows)
    out = []
    out.append("=" * 78)
    out.append(f"MERGED: {len(rows)} rows from {len(paths)} sources"
               + (f" ({raw_n} before deduplication)" if raw_n != len(rows) else ""))
    for p in paths:
        n = sum(1 for r in rows if r["source"] == os.path.basename(p))
        budgets = sorted({budget_of(r) for r in rows
                          if r["source"] == os.path.basename(p)})
        sigmas = sorted({str(r["sigma"]) for r in rows
                         if r["source"] == os.path.basename(p)})
        out.append(f"  {os.path.basename(p):20s} {n:>5d} rows  "
                   f"budget={'/'.join(_fmt_budget(b) for b in budgets)}  "
                   f"sigma={'/'.join(sigmas)}")
    for p in missing:
        out.append(f"  {os.path.basename(p):20s}    --  NOT PRESENT, not merged")
    stat = {}
    for r in rows:
        stat[r["status"]] = stat.get(r["status"], 0) + 1
    out.append(f"  status: {stat}")
    for line in dup_report:
        out.append("  " + line)

    decay_table(rows, out)
    certification_table(rows, out)
    groups_table(rows, out)
    calib = [r for r in rows if r.get("C_star") not in (None, "")]
    if calib:
        out.append("")
        out.append("TABLE 4 -- CALIBRATION.  rho against rho_hat where C* is computable.")
        out.append("rho_hat understates rho by construction, since U >= C* makes the")
        out.append("denominator U - SIC too large; this is the size of that understatement.")
        calibration_table(calib, out)
    else:
        out.append("\nTABLE 4 -- CALIBRATION.  Not produced: no rows with C*.")
    cost_table(rows, out)
    budget_difference(rows, out)
    budget_sweep(rows, args.budget_sweep, out)
    correlations(rows, out)

    path = write_merged(rows, args.merged_out)
    out.append(f"\nmerged long table written to {path}")
    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(text + "\n")
    print(f"tables written to {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inputs", nargs="*", default=None,
                    help="one or more results CSVs")
    ap.add_argument("--merge", nargs="*", default=None,
                    help="merge these CSVs into one long table with provenance")
    ap.add_argument("--merged-out",
                    default=os.path.join(ROOT, "results", "merged.csv"))
    ap.add_argument("--budget-sweep",
                    default=os.path.join(ROOT, "results", "primal_budget.csv"),
                    help="22_run_primal_budget output, for the budget isolation")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables.txt"))
    ap.add_argument("--by", nargs="+", default=["map", "k"])
    args = ap.parse_args()

    if args.merge is not None:
        run_merge(args)
        return
    if not args.inputs:
        ap.error("one of --in or --merge is required")

    out = []
    for path in args.inputs:
        rows = load_rows(path)
        if not rows:
            out.append(f"{path}: empty")
            continue
        ok, bad = split_status(rows)
        out.append("=" * 78)
        out.append(f"{os.path.basename(path)}: {len(rows)} rows, {len(ok)} usable"
                   + (f", excluded {bad}" if bad else ""))
        cols = [c for c in ("rho_hat", "congestion", "ceiling_pairs", "ceiling_groups",
                            "lam", "group_bound", "n_positive_delta")
                if any(c in r for r in ok[:1])]
        if cols and all(k in ok[0] for k in args.by):
            table_by(ok, args.by, cols, out)
        if "sigma" in ok[0] and len({r.get("sigma") for r in ok}) > 1:
            sigma_table(ok, out)
        if "C_star" in ok[0]:
            calibration_table(ok, out)
        if "budget" in ok[0]:
            budget_table(ok, out)
        viol = [r for r in rows if r.get("status") == "BOUND_VIOLATION"]
        if viol:
            out.append(f"\n*** {len(viol)} BOUND VIOLATIONS -- the mechanism is wrong, "
                       f"not weak; investigate before using any number here")
    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(text + "\n")
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
