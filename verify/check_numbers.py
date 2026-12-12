"""Recompute the numbers the text states, and fail if any has drifted.

Typical errors in this class are a median attributed to the wrong population, a
median quoted over instances some of which lack the quantity, and a paragraph
that mixes a median of ratios with a ratio of medians.  Prose review does not
catch them reliably, so every figure is checked here instead.

Each entry names the section, the sentence the number appears in, the value the
text prints, and a function that recomputes it from the frozen result files.
A mismatch beyond the stated tolerance fails the run.

    python3 verify/check_numbers.py
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def read(name):
    with open(os.path.join(RESULTS, name), newline="") as fh:
        return list(csv.DictReader(fh))


def key(r):
    return (r["map"], r["k"], r["scenario"])


MAIN = {key(r): r for r in read("main.csv")}
DUAL = {key(r): r for r in read("main.dual.csv")}
# The text reports EECBS at the best of three suboptimality weights per
# instance.  Checking against the 1.2-only file would verify numbers the
# text does not print.
EECBS = {key(r): r for r in read("eecbs_best.csv")}
TRACE = {(key(r), float(r["checkpoint"])): r
         for r in read("pairdual_anytime_e2_v2.csv")}

PRIMARY_MAPS = ("den312d", "empty-32-32", "maze-32-32-2", "random-32-32-20",
                "room-32-32-4", "warehouse-10-20-10-2-1")
TRACKER = [r for r in read("tracker.csv") if r["status"] == "ok"]
TRACKER_SIX = [r for r in TRACKER if r["map"] in PRIMARY_MAPS]

# the four populations Section 6.1 names
D = set(DUAL)
E = {k for k, r in DUAL.items() if float(r["n_positive_delta"]) > 0}
P = {k for k, r in MAIN.items() if r["status_primal"] == "ok"}
R = {k for k in P if MAIN[k]["rho_hat_undefined"] != "1"}


LARGE = read("cp1_large.dual.csv")
_T300 = {key(r): r for r in read("bcp2_t300_final.csv")
         if r["status"] == "ok"} if os.path.exists(
             os.path.join(RESULTS, "bcp2_t300_final.csv")) else {}


def _budget_median(combined):
    """Median recovery at a combined planner budget, over the three long runs."""
    rows = read("budget_e3.joined.csv") + read("budget_long.joined.csv")
    long_configs = {(r["map"], r["k"]) for r in read("budget_long.joined.csv")}
    vals = [float(r["rho_hat"]) for r in rows
            if float(r["primal_budget"]) == combined
            and (r["map"], r["k"]) in long_configs and r["rho_hat"]]
    return float(np.median(vals))


def _num(r, c):
    """A numeric field of a probe row, or 0.0 when the run did not record it."""
    try:
        return float(r[c])
    except (ValueError, KeyError, TypeError):
        return 0.0


def _eecbs_fingerprint():
    """Each eecbs_e2 row paired with the fingerprint of the code that ran it."""
    prov = {r["config_hash"]: r
            for r in read("eecbs_e2.provenance.csv")}
    out = []
    for r in read("eecbs_e2.csv"):
        fp = (prov.get(r["config_hash"], {}).get("code_fingerprint") or "")[:12]
        out.append((r, fp))
    return out


def _half_split(rows_with_fp, early):
    """Per configuration, median relative increment of the later half minus the
    earlier half, over the configurations that hold both."""
    by = {}
    for r, fp in rows_with_fp:
        k = key(r)
        if k not in MAIN:
            continue
        sic = float(MAIN[k]["SIC"])
        inc = (_num(r, "eecbs_lb") - sic) / sic
        cfg = (r["map"], int(float(r["k"])))
        by.setdefault(cfg, {"old": [], "new": []})
        by[cfg]["old" if fp == early else "new"].append(inc)
    return [float(np.median(v["new"])) - float(np.median(v["old"]))
            for v in by.values() if v["old"] and v["new"]]


def _eecbs_sum():
    """Per instance, the time all three EECBS weights took together.

    The baseline is reported at whichever weight proved the larger bound, so
    the stored row carries that run's time alone; this is what obtaining the
    choice cost, over the 150 instances where all three weights were run.
    """
    files = ("eecbs_w102.csv", "eecbs_w110.csv", "eecbs_e2.csv")
    total, seen = {}, {}
    for name in files:
        for r in read(name):
            k = key(r)
            total[k] = total.get(k, 0.0) + _num(r, "seconds_eecbs")
            seen[k] = seen.get(k, 0) + 1
    return {k: v for k, v in total.items() if seen[k] == len(files)}


def _triple_pair():
    """(instances both triple rules ran, their paired rise differences)."""
    rows = [r for r in read("hyper_probe60.csv")
            if r["status"] == "ok" and (r.get("rise_frac") or "").strip()]
    def by(sel):
        return {(r["map"], r["k"], r["scenario"]): float(r["rise_frac"])
                for r in rows if r["selector"] == sel}
    tri, hot = by("triangle"), by("hotspot")
    common = sorted(set(tri) & set(hot))
    return common, [tri[k] - hot[k] for k in common]


def _seed_values(r):
    """The per-seed plan costs a main.csv row records, empties dropped."""
    return [float(x) for x in (r.get("U_by_seed") or "").split(",") if x.strip()]


def _rho_with(r, U):
    sic = float(r["SIC"])
    return (float(r["L"]) - sic) / (U - sic) if U and U > sic else None


def _best_seed_pair(keys):
    """(frozen rho-hat, best-seed rho-hat) over the rows named by `keys`."""
    cur, best = [], []
    for k in keys:
        r = MAIN[k]
        vals = _seed_values(r)
        a = _rho_with(r, float(r["U"]))
        b = _rho_with(r, min(vals)) if vals else None
        if a is not None and b is not None:
            cur.append(a)
            best.append(b)
    return cur, best


def _crash(r):
    """Both places a primal row can record how a planner ended.

    A run that still produced a plan keeps the message in primal_note; a run
    that produced none keeps it in error.  The crash has to be counted over
    both, because the point is that it also happens where a plan survives.
    """
    return (r.get("error") or "") + " " + (r.get("primal_note") or "")


def _sign_test(successes, trials):
    """Two-sided exact binomial test at p=1/2, ties excluded."""
    from scipy import stats
    return float(stats.binomtest(successes, trials, 0.5).pvalue)


def med(xs):
    return float(np.median(list(xs)))


def inc_dual(k):
    return float(DUAL[k]["L"]) - float(DUAL[k]["SIC"])


def excess(k):
    return float(MAIN[k]["c"])


def sic_guarantee(k):
    return (float(MAIN[k]["U"]) - float(MAIN[k]["SIC"])) / float(MAIN[k]["SIC"])


def anytime_keys():
    """The matched-comparison population: traced, EECBS-scored, and with a plan."""
    return sorted({k for (k, _t) in TRACE} & set(EECBS)
                  & {k for k, v in MAIN.items() if v["status_primal"] == "ok"})


def _config_majority():
    """(configurations PairDual wins the majority of, configurations it loses)."""
    import collections
    per = collections.defaultdict(list)
    for k in anytime_keys():
        per[(k[0], k[1])].append(
            float(TRACE[(k, 60.0)]["L"]) - float(EECBS[k]["eecbs_lb"]))
    win = sum(1 for v in per.values()
              if sum(1 for d in v if d > 0) > sum(1 for d in v if d < 0))
    loss = sum(1 for v in per.values()
               if sum(1 for d in v if d > 0) < sum(1 for d in v if d < 0))
    return win, loss


def _config_p():
    win, loss = _config_majority()
    return _sign_test(win, win + loss)


def _pooled_p():
    """Two-sided sign test on the whole matched comparison, ties excluded."""
    keys = anytime_keys()
    wins = sum(1 for k in keys
               if float(TRACE[(k, 60.0)]["L"]) > float(EECBS[k]["eecbs_lb"]))
    decided = sum(1 for k in keys
                  if float(TRACE[(k, 60.0)]["L"]) != float(EECBS[k]["eecbs_lb"]))
    return _sign_test(wins, decided)


def unfinished():
    return [k for k in anytime_keys() if TRACE[(k, 60.0)]["stage"] != "complete"]



def _traced():
    """Instance keys carrying a 150-second checkpoint in the anytime trace."""
    return [k for (k, t) in TRACE if t == 150.0]


CHECKS = [
    ("6.1", "|D| = 300", 300, lambda: len(D)),
    ("6.1", "|E| = 290", 290, lambda: len(E)),
    ("6.1", "|P| = 290", 290, lambda: len(P)),
    ("6.1", "|R| = 284", 284, lambda: len(R)),
    ("6.1", "E and P share 280", 280, lambda: len(E & P)),
    ("6.2", "median increment over E is 93", 93.0,
     lambda: med(inc_dual(k) for k in E)),
    ("6.2", "median increment over D is 85", 85.0,
     lambda: med(inc_dual(k) for k in D)),
    ("6.2", "SIC-only guarantee over R is 9.65 pc", 9.65,
     lambda: 100 * med(sic_guarantee(k) for k in R)),
    ("6.2", "PairDual guarantee over R is 6.79 pc", 6.79,
     lambda: 100 * med(float(MAIN[k]["gap_over_L"]) for k in R)),
    ("6.2", "e<0.01 guarantee 0.40 -> 0.09 pc", 0.09,
     lambda: 100 * med(float(MAIN[k]["gap_over_L"])
                       for k in R if excess(k) < 0.01)),
    ("6.2", "e>=0.01 guarantee 14.15 -> 11.62 pc", 11.62,
     lambda: 100 * med(float(MAIN[k]["gap_over_L"])
                       for k in R if excess(k) >= 0.01)),
    ("6.3", "the pairwise bound leads on 44 of 145", 44,
     lambda: sum(1 for k in anytime_keys()
                 if float(TRACE[(k, 60.0)]["L"]) > float(EECBS[k]["eecbs_lb"]))),
    ("6.3", "19 instances unfinished at 60 s", 19, lambda: len(unfinished())),
    ("6.3", "the search bound leads on 18 of those 19", 18,
     lambda: sum(1 for k in unfinished()
                 if float(TRACE[(k, 60.0)]["L"]) < float(EECBS[k]["eecbs_lb"]))),
    ("6.3", "certified gap at 60 s, PairDual", 0.0600,
     lambda: med((float(MAIN[k]["U"]) - float(TRACE[(k, 60.0)]["L"]))
                 / float(TRACE[(k, 60.0)]["L"])
                 for k in anytime_keys() if k in P)),
    ("6.3", "certified gap at 60 s, search bound", 0.0514,
     lambda: med((float(MAIN[k]["U"]) - float(EECBS[k]["eecbs_lb"]))
                 / float(EECBS[k]["eecbs_lb"])
                 for k in anytime_keys() if k in P)),
    ("6.3", "instances with a plan is 145", 145,
     lambda: sum(1 for k in anytime_keys() if k in P)),
    ("6.4", "5,707 of 4,968,482 pair computations hit the limit", 0.115,
     lambda: 100 * sum(float(DUAL[k]["n_hit_node_limit"]) for k in D)
     / sum(float(DUAL[k]["n_evaluated"]) for k in D)),
    ("6.5", "beta_2 positive on 264 of 300", 264,
     lambda: sum(1 for k in D if float(DUAL[k]["beta2"]) > 0)),
    ("6.5", "MDD consumes 11,949 dual seconds", 11949.0,
     lambda: sum(float(DUAL[k]["seconds_mdd"]) for k in D)),
    ("6.5", "total recorded dual seconds 32,759", 32759.0,
     lambda: sum(float(DUAL[k]["seconds_dual"]) for k in D)),
    # The public-record audit.  The pull covers seven maps; the introduction
    # quotes only the percentage over the six the campaign uses, and the
    # supplement reports the counts, so both are checked against the same file.
    ("S2", "3,595 records on the six primary maps", 3595,
     lambda: len(TRACKER_SIX)),
    ("S2", "3,156 of them have a bound equal to SIC", 3156,
     lambda: sum(1 for r in TRACKER_SIX if r["lb_equals_sic"] == "1")),
    ("1", "which is 87.8 percent", 87.8,
     lambda: round(100 * sum(1 for r in TRACKER_SIX
                             if r["lb_equals_sic"] == "1")
                   / len(TRACKER_SIX), 1)),
    ("S2", "the whole pull is 4,595 records", 4595, lambda: len(TRACKER)),
    ("S2", "4,006 of the whole pull equal SIC", 4006,
     lambda: sum(1 for r in TRACKER if r["lb_equals_sic"] == "1")),
    ("S2", "737 of them are optimal costs", 737,
     lambda: sum(1 for r in TRACKER if r["closed"] == "1")),
    ("S2", "12 are bounds from unfinished exact runs", 12,
     lambda: sum(1 for r in TRACKER
                 if r["closed"] != "1" and r["lb_equals_sic"] != "1")),
    # The budget files record the COMBINED limit given to the two concurrent
    # planners; the text quotes the per-planner limit, which is half of it.
    # The main campaign is 300 combined and is described as 150 per planner.
    ("S6", "primal budget sweep covers 18 instances", 18,
     lambda: len({(r["map"], r["k"], r["scenario"])
                  for r in read("budget_e3.joined.csv")})),
    ("S6", "median recovery at 150 s per planner", 0.039,
     lambda: _budget_median(300.0)),
    ("S6", "at 300 s per planner", 0.044, lambda: _budget_median(600.0)),
    ("S6", "at 600 s per planner", 0.046, lambda: _budget_median(1200.0)),
    ("S6", "at 1200 s per planner", 0.050, lambda: _budget_median(2400.0)),
    ("S4", "large-map truncation is 0.376 percent", 0.376,
     lambda: round(100 * sum(float(r["n_hit_node_limit"]) for r in LARGE
                             if r["n_hit_node_limit"])
                   / sum(float(r["n_evaluated"]) for r in LARGE
                         if r["n_evaluated"]), 3)),
    ("S4", "15 of 125 large dual runs reach the cap", 15,
     lambda: sum(1 for r in LARGE if r["status"] != "ok")),
    ("S4", "beta_2 ties the cover on 14", 14,
     lambda: sum(1 for k in D if float(DUAL[k]["beta2"]) == float(DUAL[k]["lam"]))),
    ("S3", "the corridor shares are 1.000, 0.240, 0.108", 0.108,
     lambda: round(float([r for r in read("corridor_verify.csv")
                          if r["n"] == "3"][0]["recovered_share"]), 3)),
    ("S2", "3,846 contain only SIC", 3846,
     lambda: sum(1 for r in TRACKER
                 if r["closed"] != "1" and r["lb_equals_sic"] == "1")),
    # The denominators of Section 6.3.  These denominators depend on the size of the
    # campaign, so they are recomputed here from the stored rows.
    ("6.3", "the EECBS campaign is 215 instances", 215, lambda: len(EECBS)),
    ("6.3", "the baseline returns a plan on 121", 121,
     lambda: sum(1 for r in EECBS.values()
                 if r["eecbs_cost"] not in ("", "nan")
                 and float(r["eecbs_cost"]) > 0)),
    ("6.3", "the stage table covers 215 traced instances", 215,
     lambda: len({k for (k, _t) in TRACE})),
    ("6.3", "the bound ladder uses 150 instances", 150,
     lambda: len({k for (k, _t) in TRACE} & set(EECBS) & set(MAIN))),
    ("6.3", "the selection rule refits on 144 and holds out one", 144,
     lambda: len(anytime_keys()) - 1),
    ("6.3", "126 instances finished by 60 s", 126,
     lambda: len(anytime_keys()) - len(unfinished())),
    ("6.3", "the pairwise bound leads on 43 of 126", 43,
     lambda: sum(1 for k in anytime_keys() if k not in set(unfinished())
                 and float(TRACE[(k, 60.0)]["L"]) > float(EECBS[k]["eecbs_lb"]))),
    ("6.3", "the pairwise bound trails on 81 of 145", 81,
     lambda: sum(1 for k in anytime_keys()
                 if float(TRACE[(k, 60.0)]["L"]) < float(EECBS[k]["eecbs_lb"]))),
    # The text reports the sign test over CONFIGURATIONS, not instances:
    # the 145 come from 29 blocks of 5 scenarios, and Section 6.1 resamples
    # blocks everywhere else; an instance-level test would overstate the
    # exponent.
    ("6.3", "the pairwise bound holds the majority in 10", 10,
     lambda: _config_majority()[0]),
    ("6.3", "of 26 decided configurations", 26,
     lambda: _config_majority()[0] + _config_majority()[1]),
    ("6.3", "configuration sign test gives p = 0.33", 0.33,
     lambda: round(_config_p(), 2)),
    
    ("6.3", "20 of 145 are ties", 20,
     lambda: sum(1 for k in anytime_keys()
                 if float(TRACE[(k, 60.0)]["L"]) == float(EECBS[k]["eecbs_lb"]))),
    # The stage timings are over the traced set, which is NOT the primary
    # campaign: it adds 65 small configurations the primary design does not
    # use, which is why its medians sit far below the 11.14 s of the 300.
    # Section 6.3 names both populations, so both are checked here.
    ("6.3", "the stage trace covers 215 instances", 215,
     lambda: len(_traced())),
    ("6.3", "65 traced instances are outside the primary campaign", 65,
     lambda: sum(1 for k in _traced() if k not in MAIN)),
    ("6.3", "median filter over the 215 traced is 0.029 s", 0.029,
     lambda: med(float(TRACE[(k, 150.0)]["filter_seconds"])
                 for k in _traced())),
    ("6.3", "median pair search over the 215 traced is 1.731 s", 1.731,
     lambda: med(float(TRACE[(k, 150.0)]["pair_search_seconds"])
                 for k in _traced())),
    ("6.3", "median pair search over the 150 primary traced is 5.630 s", 5.630,
     lambda: med(float(TRACE[(k, 150.0)]["pair_search_seconds"])
                 for k in _traced() if k in MAIN)),
    # scripts/52_time_setup.py: the distance tables and shortest paths that
    # the timed runner computes before its clock starts.
    ("6.3", "setup outside the clock: median 0.007 s over the 215 traced",
     0.007, lambda: med(float(r["setup_seconds"])
                        for r in read("pairdual_setup_seconds.csv"))),
    ("6.3", "setup outside the clock: at most 0.482 s over the 215 traced",
     0.482, lambda: max(float(r["setup_seconds"])
                        for r in read("pairdual_setup_seconds.csv"))),
    ("6.3", "the setup timing covers the same 215 instances", 215,
     lambda: len({key(r) for r in read("pairdual_setup_seconds.csv")}
                 & set(_traced()))),
]


def optional_checks():
    """Checks whose input files may not have been regenerated yet."""
    out = []
    path = os.path.join(RESULTS, "corridor_pendant_scan.csv")
    if os.path.exists(path):
        scan = read("corridor_pendant_scan.csv")
        solved = [r for r in scan if r["status"] == "optimal"]
        scan2 = [r for r in solved if int(r["n"]) == 2]
        scan1 = [r for r in solved if int(r["n"]) == 1]
        out += [
            ("S2", "three pendant positions solve $I_2$", 3, lambda: len(scan2)),
            ("S2", "the first of them is $v_3$", 3,
             lambda: min(int(r["pendant"]) for r in scan2)),
            ("S2", "the last of them is $v_5$", 5,
             lambda: max(int(r["pendant"]) for r in scan2)),
            ("S2", "each gives delay 25", 25,
             lambda: max(float(r["delay"]) for r in scan2)),
            ("S2", "and delay 25 at the other end too", 25,
             lambda: min(float(r["delay"]) for r in scan2)),
            ("S2", "each gives cover 6", 6,
             lambda: max(float(r["cover"]) for r in scan2)),
            ("S2", "and cover 6 at the other end too", 6,
             lambda: min(float(r["cover"]) for r in scan2)),
            ("S2", "three pendant positions solve $I_1$", 3, lambda: len(scan1)),
        ]
    path = os.path.join(RESULTS, "graph_predictors_v2.csv")
    if os.path.exists(path):
        rows = read("graph_predictors_v2.csv")
        ratio = np.array([float(r["matching_over_total"]) for r in rows]) / \
            np.array([float(r["eta"]) for r in rows])
        out.append(("6.4", "matching attains 0.968 of the cover on G", 0.968,
                    lambda: float(np.median(ratio))))
        out.append(("6.4", "and never less than 0.856", 0.856,
                    lambda: float(np.min(ratio))))
        dg = np.array([float(r["unit_cover"]) for r in rows])
        wdg = np.array([float(r["cover"]) for r in rows])
        out.append(("6.5", "DG/WDG at high excess is 0.365", 0.365,
                    lambda: float(np.median(dg / wdg))))
    ab = os.path.join(RESULTS, "ablation.csv")
    if os.path.exists(ab):
        rows = [r for r in read("ablation.csv")
                if r["node_limit"] == "2000" and (r["dt"], r["dx"]) == ("8", "4")]
        lam = np.array([float(r["lam"]) for r in rows])
        mt = np.array([float(r["cover_matching"]) for r in rows])
        out.append(("6.4", "matching median ratio on the ablation set is 0.937",
                    0.937, lambda: float(np.median(mt / lam))))
        out.append(("6.5", "matching is 33.5 below the cover at the median",
                    33.5, lambda: float(np.median(lam - mt))))

    # --- Section 1, the public-record audit -------------------------------
    tracker = [r for r in read("tracker.csv") if r["status"] == "ok"]
    primary = ["den312d", "empty-32-32", "maze-32-32-2", "random-32-32-20",
               "room-32-32-4", "warehouse-10-20-10-2-1"]
    eq = sum(int(r["lb_equals_sic"]) for r in tracker)
    largest, closed = {}, {}
    for r in tracker:
        m, kk = r["map"], int(r["k"])
        largest[m] = max(largest.get(m, 0), kk)
        if int(r["closed"]):
            closed[m] = max(closed.get(m, 0), kk)
    exc = [100 * max(float(r["gap_over_sic"]) for r in tracker
                     if r["map"] == m and int(r["k"]) == largest[m])
           for m in primary]
    out += [
        ("1", "4,595 records inspected", 4595, lambda: len(tracker)),
        ("S2", "4,006 report a lower bound equal to SIC", 4006, lambda: eq),
        ("S2", "87.2 percent of records", 87.2,
         lambda: round(100 * eq / len(tracker), 1)),
        ("S2", "optimal frontier spans 32 to 171", 171,
         lambda: max(closed[m] for m in primary)),
        ("S2", "plan excess reaches 462.5 percent", 462.5,
         lambda: round(max(exc), 1)),
    ]

    # --- Section 5, the corridor family -----------------------------------
    if os.path.exists(os.path.join(RESULTS, "corridor_verify.csv")):
        cor = {int(r["n"]): r for r in read("corridor_verify.csv")}
        out += [
            ("5", "C*(I_3) = 143", 143, lambda: float(cor[3]["c_star"])),
            ("5", "recovered share at n=3 is 0.108", 0.108,
             lambda: round(float(cor[3]["recovered_share"]), 3)),
            ("5", "recovered share at n=2 is 0.240", 0.240,
             lambda: round(float(cor[2]["recovered_share"]), 3)),
        ]
    if os.path.exists(os.path.join(RESULTS, "corridor_bounds.csv")):
        cb = {int(r["n"]): r for r in read("corridor_bounds.csv")}
        out += [
            ("5", "cover at n=4 is 14", 14.0, lambda: float(cb[4]["cover"])),
            ("5", "cover at n=12 is 86", 86.0, lambda: float(cb[12]["cover"])),
            ("5", "n=4,5,6 confirm the delay bound", 3,
             lambda: sum(1 for n in (4, 5, 6)
                         if float(cb[n]["cover"]) >=
                         float(cb[n]["delay_lower_bound"]))),
            ("5", "the cover never exceeds n(4n+4)", 0,
             lambda: sum(1 for r in cb.values()
                         if float(r["cover"]) > float(r["cover_upper_bound"]))),
            ("5", "all n^2 cross pairs positive at n=12", 144,
             lambda: int(cb[12]["n_positive_pairs"])),
        ]

    # --- numbers stated in the prose of Section 6 ------------------------
    # Each of these is printed in the prose and recomputed here: comparisons
    # described with the wrong budget, counts and medians taken over different
    # populations, and medians attributed to the wrong population are the
    # errors this guards against.
    _net = lambda k: float(DUAL[k]["seconds_dual"]) - float(DUAL[k]["seconds_mdd"])
    _times = sorted(_net(k) for k in D)
    _lo = [k for k in R if excess(k) < 0.01]
    _hi = [k for k in R if excess(k) >= 0.01]
    _W = lambda k: float(DUAL[k]["sum_delta_pairs"])
    _eta = lambda k: (float(DUAL[k]["L"]) - float(DUAL[k]["SIC"])) / _W(k)
    _q = lambda k: _W(k) / (float(MAIN[k]["U"]) - float(MAIN[k]["SIC"]))
    out += [
        ("6.3", "runtime median is 11.14 s", 11.14,
         lambda: round(float(np.median(_times)), 2)),
        ("6.3", "runtime P90 is 193.33 s", 193.33,
         lambda: round(float(np.percentile(_times, 90)), 2)),
        ("6.3", "runtime maximum is 857.38 s", 857.38,
         lambda: round(max(_times), 2)),
        ("6.2", "SIC-only guarantee below one percent is 0.40", 0.40,
         lambda: round(100 * med(sic_guarantee(k) for k in _lo), 2)),
        ("6.2", "SIC-only guarantee at or above one percent is 14.15", 14.15,
         lambda: round(100 * med(sic_guarantee(k) for k in _hi), 2)),
        ("6.2", "recovery below one percent is 0.667 over 56", 0.667,
         lambda: round(med(float(MAIN[k]["rho_hat"]) for k in _lo), 3)),
        ("6.2", "recovery at or above one percent is 0.121 over 228", 0.121,
         lambda: round(med(float(MAIN[k]["rho_hat"]) for k in _hi), 3)),
        ("6.4", "cover retention over E has median 0.448", 0.448,
         lambda: round(med(_eta(k) for k in E), 3)),
        ("6.4", "q_pair at or above one percent is 0.444", 0.444,
         lambda: round(med(_q(k) for k in _hi), 3)),
        ("6.4", "q_pair below one percent is 0.869 over all 56", 0.869,
         lambda: round(med(_q(k) for k in _lo), 3)),
        ("6.4", "eta below one percent is 0.829 over the 52 positive", 0.829,
         lambda: round(med(_eta(k) for k in _lo if _W(k) > 0), 3)),
        ("6.4", "52 of the 56 below one percent have a positive graph", 52,
         lambda: sum(1 for k in _lo if _W(k) > 0)),
    ]
    _cal = read("calibration_Nmax2000.csv")
    _sol = [r for r in _cal if r["opt_solved"] == "1"]
    _def = [r for r in _sol if float(r["C_star"]) > float(r["SIC"])]
    out += [
        ("6.2", "the calibration attempts 210 instances", 210, lambda: len(_cal)),
        ("6.2", "99 of the solved have a defined true recovery", 99,
         lambda: len(_def)),
        ("6.2", "rho over rho-hat has maximum 1.328", 1.328,
         lambda: round(max(float(r["rho"]) / float(r["rho_hat"])
                           for r in _def if float(r["rho_hat"]) > 0), 3)),
    ]
    if os.path.exists(os.path.join(RESULTS, "eecbs_w102_t10.csv")):
        _t10 = {key(r): r for r in read("eecbs_w102_t10.csv")}
        _mk = [k for k in anytime_keys() if k in _t10]
        out += [
            ("6.3", "at a matched ten seconds the split is 41 to 85", 41,
             lambda: sum(1 for k in _mk if float(TRACE[(k, 10.0)]["L"])
                         > float(_t10[k]["eecbs_lb"]))),
            ("6.3", "and the search bound leads on 85", 85,
             lambda: sum(1 for k in _mk if float(TRACE[(k, 10.0)]["L"])
                         < float(_t10[k]["eecbs_lb"]))),
            ("6.3", "exhausted, it leads the ten-second search on 78", 78,
             lambda: sum(1 for k in _mk if float(MAIN[k]["L"])
                         > float(_t10[k]["eecbs_lb"]))),
            ("6.3", "and trails it on 48", 48,
             lambda: sum(1 for k in _mk if float(MAIN[k]["L"])
                         < float(_t10[k]["eecbs_lb"]))),
        ]
    if os.path.exists(os.path.join(RESULTS, "eecbs_w102.csv")):
        _lad = sorted({key(r) for r in read("eecbs_w102.csv")})
        _e12 = {key(r): r for r in read("eecbs_e2.csv")}
        _gap = [float(EECBS[k]["eecbs_lb"]) - float(_e12[k]["eecbs_lb"])
                for k in _lad]
        out += [
            ("6.3", "weight 1.20 alone understates on 139 of 150", 139,
             lambda: sum(1 for g in _gap if g > 0)),
            ("6.3", "by a median 36 over those 139", 36.0,
             lambda: med(g for g in _gap if g > 0)),
            ("6.3", "EECBS at 1.20 stops after a median 2.98 s", 2.98,
             lambda: round(med(float(_e12[k]["seconds_eecbs"]) for k in _lad), 2)),
            ("6.3", "108 of the 145 finish within 60 s of dual time", 108,
             lambda: sum(1 for k in anytime_keys() if _net(k) <= 60)),
        ]
    if os.path.exists(os.path.join(RESULTS, "hyper_probe60.csv")):
        _hp = [r for r in read("hyper_probe60.csv")
               if r["status"] == "ok" and _num(r, "n_triples") > 0
               and _num(r, "sum_delta_pairs") > 0 and _num(r, "h_pairs") > 0]
        _wf = [(_num(r, "sum_delta_pairs") + _num(r, "sum_delta_triples"))
               / _num(r, "sum_delta_pairs") for r in _hp]
        _sp = [_num(r, "h_pairs") / _num(r, "sum_delta_pairs") for r in _hp]
        _sa = [_num(r, "h_all") / (_num(r, "sum_delta_pairs")
                                   + _num(r, "sum_delta_triples")) for r in _hp]
        _dw = [_num(r, "sum_delta_triples") for r in _hp]
        _do = [_num(r, "h_all") - _num(r, "h_pairs") for r in _hp]
        out += [
            ("6.5", "certified weight grows by a median factor 1.218", 1.218,
             lambda: round(med(_wf), 3)),
            ("6.5", "retained weight falls from 0.354", 0.354,
             lambda: round(med(_sp), 3)),
            ("6.5", "to 0.274", 0.274, lambda: round(med(_sa), 3)),
            ("6.5", "the median row adds 78.5 in certified weight", 78.5,
             lambda: med(_dw)),
            ("6.5", "and gains 1 in the cover objective", 1.0, lambda: med(_do)),
            ("6.5", "38 of the 86 gain nothing", 38,
             lambda: sum(1 for v in _do if v == 0)),
        ]

    # --- Section 6.4 and 6.5, the mechanism experiments -------------------
    if os.path.exists(os.path.join(RESULTS, "overlap_null.csv")):
        nul = read("overlap_null.csv")
        grouped = {}
        for r in nul:
            grouped.setdefault((r["map"], r["k"], r["scenario"]), []).append(r)
        obs = med(float(v[0]["observed_eta"]) for v in grouped.values())
        nll = med(med(float(x["null_eta"]) for x in v)
                  for v in grouped.values())
        out += [
            ("6.4", "null test uses 30 graphs and 600 rewires", 600,
             lambda: len(nul)),
            ("6.4", "observed retention 0.373", 0.373, lambda: obs),
            ("6.4", "null retention 0.468", 0.468, lambda: nll),
        ]
    if os.path.exists(os.path.join(RESULTS, "graph_predictors_low.csv")):
        low = read("graph_predictors_low.csv")
        dgl = np.array([float(r["unit_cover"]) for r in low])
        wl = np.array([float(r["cover"]) for r in low])
        out += [
            ("6.5", "DG/WDG at low excess is 0.550", 0.550,
             lambda: float(np.median(dgl / wl))),
            ("6.5", "WDG strictly larger on 19 of 28 at low excess", 19,
             lambda: int(np.sum(wl > dgl))),
        ]

    # --- Section 6.3, the selection rule ----------------------------------
    if os.path.exists(os.path.join(RESULTS, "cp1_large.csv")):
        lg = read("cp1_large.csv")
        out += [
            ("6.6", "large-map extension has 125 rows", 125, lambda: len(lg)),
            ("6.6", "15 of them reach the two-hour cap", 15,
             lambda: sum(1 for r in lg if r["status_dual"] == "timeout")),
        ]
    # --- Section 6.5, certificates over three agents -----------------------
    if os.path.exists(os.path.join(RESULTS, "hyper_probe60.csv")):
        hy = [r for r in read("hyper_probe60.csv") if r["status"] == "ok"]

        def num(r, c):
            try:
                return float(r[c])
            except (ValueError, KeyError):
                return None

        rise = [(r, num(r, "rise_frac")) for r in hy]
        rise = [(r, v) for r, v in rise if v is not None]
        pair = [(num(r, "h_all"), num(r, "disjoint_all")) for r, _v in rise]
        pair = [(a, b) for a, b in pair if a is not None and b and b > 0]
        tri = [v for r, v in rise if r["selector"] == "triangle"]
        out += [
            ("6.5", "three-agent rows measured is 86", 86, lambda: len(rise)),
            ("6.5", "instances behind them is 48", 48,
             lambda: len({(r["map"], r["k"], r["scenario"]) for r, _v in rise})),
            ("6.5", "the cover rises on 48 rows", 48,
             lambda: sum(1 for _r, v in rise if v > 0)),
            ("6.5", "covering exceeds disjoint summing on 69", 69,
             lambda: sum(1 for a, b in pair if a > b)),
            ("6.5", "by a median factor of 1.055", 1.055,
             lambda: float(np.median([a / b for a, b in pair]))),
                        ("6.5", "triangle selector median rise 0.0606", 0.0606,
             lambda: float(np.median(tri))),
                        ("6.5", "the triangle family contributes 43 rows", 43,
             lambda: len(tri)),
            # the two-hour cap is a guard, and the text says it never binds on
            # the primary campaign; that is a claim about the longest run
            ("6.1", "the longest primary dual run takes 859 s", 859.0,
             lambda: max(_num(r, "seconds_dual") for r in read("main.dual.csv"))),
                        ("S3", "the longest completed large-map run takes 6,787 s", 6787.0,
             lambda: max(_num(r, "seconds_dual")
                         for r in read("cp1_large.csv")
                         if r["status_dual"] == "ok")),
            # where each remaining limit binds, and by how much
            ("S3", "truncation touches 156 of the 300 instances", 156,
             lambda: sum(1 for r in read("main.dual.csv")
                         if _num(r, "n_hit_node_limit") > 0)),
            ("S3", "at most 0.99 percent of one instance's pairs", 0.99,
             lambda: round(100 * max(_num(r, "n_hit_node_limit")
                                     / _num(r, "n_evaluated")
                                     for r in read("main.dual.csv")), 2)),
            ("S3", "the second pass raises 80 deferred weights", 80,
             lambda: sum(_num(r, "n_deferred_raised")
                         for r in read("pairdual_anytime_e2_v2.csv")
                         if _num(r, "checkpoint") == 150.0
                         and r["stage"] == "complete")),
            ("S3", "of 1,363 deferred", 1363,
             lambda: sum(_num(r, "n_deferred")
                         for r in read("pairdual_anytime_e2_v2.csv")
                         if _num(r, "checkpoint") == 150.0
                         and r["stage"] == "complete")),
                        ("S3", "EECBS is quoted at its cutoff on 94 instances", 94,
             lambda: sum(1 for r in read("eecbs_best.csv")
                         if r["eecbs_status"] != "ok")),
            # why the failed primal runs failed: a crash and a budget, together
            ("S3", "118 of 3,000 seed runs produce no plan", 118,
             lambda: sum(1 for r in read("main.primal.csv")
                         if r["status"] != "ok")),
            ("S3", "every one of them has LaCAM3 on signal 11", 118,
             lambda: sum(1 for r in read("main.primal.csv")
                         if "lacam3 exited -11" in (r.get("error") or ""))),
            ("S3", "every one of them has LNS2 out of budget", 118,
             lambda: sum(1 for r in read("main.primal.csv")
                         if "MAPF-LNS2 wrote no plan" in (r.get("error") or ""))),
            ("S3", "100 of them are maze-32-32-2 at k=333", 100,
             lambda: sum(1 for r in read("main.primal.csv")
                         if r["status"] != "ok" and r["map"] == "maze-32-32-2"
                         and int(float(r["k"])) == 333)),
            ("S3", "18 of them are room-32-32-4 at k=341", 18,
             lambda: sum(1 for r in read("main.primal.csv")
                         if r["status"] != "ok" and r["map"] == "room-32-32-4"
                         and int(float(r["k"])) == 341)),
            # the crash is a property of the solver, not of the excluded cells
            ("S3", "LaCAM3 ends on signal 11 on 261 seed runs", 261,
             lambda: sum(1 for r in read("main.primal.csv")
                         if "exited -11" in _crash(r))),
            ("S3", "spread over seven of the thirty configurations", 7,
             lambda: len({(r["map"], int(float(r["k"])))
                          for r in read("main.primal.csv")
                          if "exited -11" in _crash(r)})),
            ("S3", "the campaign has thirty configurations", 30,
             lambda: len({(r["map"], int(float(r["k"])))
                          for r in read("main.primal.csv")})),
            ("S3", "143 of the crashed runs still carry a plan", 143,
             lambda: sum(1 for r in read("main.primal.csv")
                         if "exited -11" in _crash(r) and r["status"] == "ok")),
            ("S3", "den312d k=636 crashes on all 100 seed runs", 100,
             lambda: sum(1 for r in read("main.primal.csv")
                         if "exited -11" in _crash(r) and r["map"] == "den312d"
                         and int(float(r["k"])) == 636)),
            ("S3", "and keeps a plan on all 100 of them", 100,
             lambda: sum(1 for r in read("main.primal.csv")
                         if r["map"] == "den312d" and int(float(r["k"])) == 636
                         and r["status"] == "ok")),
            # the seed-combination rule: what it is, and how far it moves
            ("S3", "all ten seeds return a plan on 282 instances", 282,
             lambda: sum(1 for r in read("main.csv")
                         if len(_seed_values(r)) == 10)),
            ("S3", "and no seed does on 10", 10,
             lambda: sum(1 for r in read("main.csv")
                         if not _seed_values(r))),
            ("S3", "8 instances take the median over fewer seeds", 8,
             lambda: sum(1 for r in read("main.csv")
                         if 0 < len(_seed_values(r)) < 10)),
            ("S3", "5 of those are inside the 150", 5,
             lambda: sum(1 for k in anytime_keys()
                         if k in MAIN and 0 < len(_seed_values(MAIN[k])) < 10)),
            ("S3", "best-seed recovery over R is 0.1914", 0.1914,
             lambda: round(med(_best_seed_pair(
                 [k for k, r in MAIN.items()
                  if r.get("U") and float(r["U"]) > float(r["SIC"])])[1]), 4)),
            ("S3", "the paired move is 0.0069", 0.0069,
             lambda: round(med(b - a for a, b in zip(*_best_seed_pair(
                 [k for k, r in MAIN.items()
                  if r.get("U") and float(r["U"]) > float(r["SIC"])]))), 4)),
            ("S3", "and the largest single move is 0.0899", 0.0899,
             lambda: round(max(b - a for a, b in zip(*_best_seed_pair(
                 [k for k, r in MAIN.items()
                  if r.get("U") and float(r["U"]) > float(r["SIC"])]))), 4)),
            # the third-order rules, compared on the instances both ran
            ("S3", "both triple rules ran on 38 instances", 38,
             lambda: len(_triple_pair()[0])),
            ("S3", "the triangle rule is ahead on 33", 33,
             lambda: sum(1 for d in _triple_pair()[1] if d > 0)),
            ("S3", "behind on none", 0,
             lambda: sum(1 for d in _triple_pair()[1] if d < 0)),
            ("S3", "level on 5", 5,
             lambda: sum(1 for d in _triple_pair()[1] if d == 0)),
            ("S3", "paired median difference 0.058", 0.058,
             lambda: round(med(_triple_pair()[1]), 3)),
            # provenance: the search baseline was run in two batches (scenarios
            # 1-3, then 4-5); the split is the scenario extension
            ("S3", "90 of the 215 EECBS rows come from the first batch", 90,
             lambda: sum(1 for _r, fp in _eecbs_fingerprint()
                         if fp == "f7fde2fb4faf")),
            ("S3", "and 125 from the second batch", 125,
             lambda: sum(1 for _r, fp in _eecbs_fingerprint()
                         if fp and fp != "f7fde2fb4faf")),
            ("S3", "the primary dual campaign is one state", 300,
             lambda: sum(1 for r in read("main.dual.provenance.csv")
                         if (r.get("code_fingerprint") or "")[:12]
                         == "f7fde2fb4faf")),
            ("S3", "the later half is larger on 21 configurations", 21,
             lambda: sum(1 for d in _half_split(_eecbs_fingerprint(),
                                                "f7fde2fb4faf") if d > 0)),
            ("S3", "of the 29 that separate them", 29,
             lambda: sum(1 for d in _half_split(_eecbs_fingerprint(),
                                                "f7fde2fb4faf") if d != 0)),
            ("S3", "by a median of 0.00053", 0.00053,
             lambda: round(med(_half_split(_eecbs_fingerprint(),
                                           "f7fde2fb4faf")), 5)),
            ("S3", "the C++ cross-check covers 2,822 pairs", 2822,
             lambda: sum(int(float(r["n_pairs"]))
                         for r in read("cpp_pair_validation.csv"))),
            ("S3", "on eight instances", 8,
             lambda: len(read("cpp_pair_validation.csv"))),
            ("S3", "with no disagreement", 0,
             lambda: sum(int(float(r["n_disagree"]))
                         for r in read("cpp_pair_validation.csv"))),
            ("S3", "the three EECBS weights cost a median 125.81 s", 125.81,
             lambda: round(med(_eecbs_sum().values()), 2)),
            ("S3", "and at most 201.63 s", 201.63,
             lambda: round(max(_eecbs_sum().values()), 2)),
            ("S3", "four triple runs did not finish", 4,
             lambda: sum(1 for r in read("hyper_probe60.csv")
                         if r["status"] != "ok")),
            ("6.5", "the congestion family contributes 43 rows", 43,
             lambda: sum(1 for r, _v in rise if r["selector"] == "hotspot")),
            ("6.5", "overall median rise is 1.5 percent", 0.015,
             lambda: float(np.median([v for _r, v in rise]))),
            ("6.5", "the congestion selector raises nothing", 0.0,
             lambda: float(np.median([v for r, v in rise
                                      if r["selector"] == "hotspot"]))),
            ("S5", "24 configurations behind the 86 rows", 24,
             lambda: len({(r["map"], r["k"]) for r, _v in rise})),
            ("S5", "all six primary maps are represented", 6,
             lambda: len({r["map"] for r, _v in rise})),
            ("S5", "certified weight grows by a factor 1.218", 1.218,
             lambda: float(np.median(
                 [(_num(r, "sum_delta_pairs") + _num(r, "sum_delta_triples"))
                  / _num(r, "sum_delta_pairs") for r, _v in rise
                  if _num(r, "sum_delta_pairs")]))),
            ("S5", "the objective grows by a factor 1.015", 1.015,
             lambda: float(np.median(
                 [_num(r, "h_all") / _num(r, "h_pairs") for r, _v in rise
                  if _num(r, "h_pairs")]))),
            ("S5", "retained weight falls from 0.354", 0.354,
             lambda: float(np.median(
                 [_num(r, "h_pairs") / _num(r, "sum_delta_pairs")
                  for r, _v in rise if _num(r, "sum_delta_pairs")]))),
            ("S5", "to 0.274 once triples are added", 0.274,
             lambda: float(np.median(
                 [_num(r, "h_all")
                  / (_num(r, "sum_delta_pairs") + _num(r, "sum_delta_triples"))
                  for r, _v in rise
                  if _num(r, "sum_delta_pairs") + _num(r, "sum_delta_triples")]))),
            ("S5", "the median run evaluates 75 triples", 75,
             lambda: float(np.median([_num(r, "n_triples") for r, _v in rise
                                      if r["selector"] == "triangle"]))),
            ("S5", "and finds all 75 positive", 75,
             lambda: float(np.median([_num(r, "n_triples_positive")
                                      for r, _v in rise
                                      if r["selector"] == "triangle"]))),
            ("S5", "triples cost a median 17.8 seconds", 17.8,
             lambda: round(float(np.median([_num(r, "seconds_triples")
                                            for r, _v in rise
                                            if r["selector"] == "triangle"])), 1)),
            ("S5", "beside 19.6 for the pairs", 19.6,
             lambda: round(float(np.median([_num(r, "seconds_pairs")
                                            for r, _v in rise
                                            if r["selector"] == "triangle"])), 1)),
        ]

    # --- Section 6.3, the same bound at eight workers ---------------------
    if os.path.exists(os.path.join(RESULTS, "parallel_dual.csv")):
        par = {key(r): r for r in read("parallel_dual.csv")}
        both = [k for k in par if k in DUAL]
        one = np.array([max(0.0, float(DUAL[k]["seconds_dual"])
                            - float(DUAL[k]["seconds_mdd"])) for k in both])
        many = np.array([float(par[k]["seconds"]) for k in both])
        out += [
            ("6.3", "parallel dual covers 150 instances", 150, lambda: len(both)),
            ("6.3", "the bound is identical on every one", len(both),
             lambda: sum(1 for k in both
                         if int(float(par[k]["lam"])) == int(float(DUAL[k]["lam"])))),
            ("6.3", "median falls from 11.28 s", 11.28, lambda: med(one)),
            ("6.3", "to 2.94 s at eight workers", 2.94, lambda: med(many)),
            ("6.3", "instances over 60 s falls from 42", 42,
             lambda: int(np.sum(one > 60))),
            ("6.3", "to 12", 12, lambda: int(np.sum(many > 60))),
        ]

    # --- Section 6.3, BCP2 on the matched set: the method's yardstick --------
    if os.path.exists(os.path.join(RESULTS, "bcp2_e2.csv")):
        bm = {key(r): r for r in read("bcp2_e2.csv") if r["status"] == "ok"}
        # NOT named `both`: the parallel-dual block below binds that name in the
        # same scope, and these lambdas are called after it has rebound it.
        b2keys = [k for k in anytime_keys() if k in bm]

        def _b2(k):
            return float(bm[k]["bcp2_dual"]) - float(MAIN[k]["SIC"])

        def _pd60(k):
            return float(TRACE[(k, 60.0)]["L"]) - float(MAIN[k]["SIC"])

        def _pdex(k):
            return float(DUAL[k]["L"]) - float(MAIN[k]["SIC"])

        out += [
            ("6.3", "the matched BCP2 campaign is 150 instances", 150,
             lambda: len(bm)),
            ("6.3", "BCP2 gives the larger bound on 135 of 145", 135,
             lambda: sum(1 for k in b2keys if _b2(k) > _pd60(k))),
            ("6.3", "and loses on none of them", 0,
             lambda: sum(1 for k in b2keys if _b2(k) < _pd60(k))),
            ("6.3", "with ten ties", 10,
             lambda: sum(1 for k in b2keys if _b2(k) == _pd60(k))),
            ("6.3", "paired against exhausted PairDual, a factor 2.22", 2.22,
             lambda: round(med(_b2(k) / _pdex(k)
                               for k in b2keys if _pdex(k) > 0), 2)),
            ("6.3", "the BCP2 dual never exceeds a validated plan", 0,
             lambda: sum(1 for k in b2keys
                         if float(bm[k]["bcp2_dual"]) > float(MAIN[k]["U"]) + 1e-6)),
            ("1", "BCP2 proves a median 188 over the 145", 188.0,
             lambda: med(float(bm[k]["bcp2_dual"]) - float(MAIN[k]["SIC"])
                         for k in b2keys)),
            ("6.3", "the search bound proves a median 100 over the 145", 100.0,
             lambda: med(float(EECBS[k]["eecbs_lb"]) - float(MAIN[k]["SIC"])
                         for k in b2keys)),
            ("6.3", "the pairwise bound proves a median 67 over the 145", 67.0,
             lambda: med(float(DUAL[k]["L"]) - float(MAIN[k]["SIC"])
                         for k in b2keys)),
            ("6.3", "the ladder's BCP2 row is 226.5 over 150", 226.5,
             lambda: med(float(bm[k]["bcp2_dual"]) - float(MAIN[k]["SIC"])
                         for k in bm if k in MAIN)),
            # the ladder FIGURE: the ordering of the medians is not the
            # ordering of the instances, and the caption says so per instance
            ("6.3", "the relaxation is larger on 134 of the 150", 134,
             lambda: sum(1 for k in bm if k in MAIN and _b2(k) > _pdex(k))),
            ("6.3", "and smaller on 6", 6,
             lambda: sum(1 for k in bm if k in MAIN and _b2(k) < _pdex(k))),
            ("6.3", "the search bound is larger on 66", 66,
             lambda: sum(1 for k in bm if k in MAIN
                         and float(EECBS[k]["eecbs_lb"]) - float(MAIN[k]["SIC"])
                         > _pdex(k))),
            ("6.3", "and smaller on 64", 64,
             lambda: sum(1 for k in bm if k in MAIN
                         and float(EECBS[k]["eecbs_lb"]) - float(MAIN[k]["SIC"])
                         < _pdex(k))),
            ("6.2", "BCP2 proves the optimum on 52", 52,
             lambda: sum(1 for k in bm
                         if bm[k]["bcp2_status"] == "Optimal" and k in MAIN)),
            ("6.2", "recovery is defined on 51 of them", 51,
             lambda: sum(1 for k in bm
                         if bm[k]["bcp2_status"] == "Optimal" and k in MAIN
                         and float(bm[k]["bcp2_dual"]) > float(MAIN[k]["SIC"]))),
            ("6.2", "true recovery on those 52 has median 0.600", 0.600,
             lambda: round(med(
                 (float(MAIN[k]["L"]) - float(MAIN[k]["SIC"]))
                 / (float(bm[k]["bcp2_dual"]) - float(MAIN[k]["SIC"]))
                 for k in bm
                 if bm[k]["bcp2_status"] == "Optimal" and k in MAIN
                 and MAIN[k]["status_primal"] == "ok"
                 and float(bm[k]["bcp2_dual"]) > float(MAIN[k]["SIC"])), 3)),
            ("6.2", "against an estimate of 0.580", 0.580,
             lambda: round(med(
                 float(MAIN[k]["rho_hat"]) for k in bm
                 if bm[k]["bcp2_status"] == "Optimal" and k in MAIN
                 and MAIN[k]["status_primal"] == "ok"
                 and MAIN[k]["rho_hat_undefined"] != "1"), 3)),
            # Not just "Unknown": the five "Feasible" runs also burned the
            # full budget (median 60.04 s), so they reached the limit too.
            ("7", "BCP2 reached its time limit on 98 of 150", 98,
             lambda: sum(1 for r in bm.values()
                         if r["bcp2_status"] != "Optimal")),
            # the 300-second campaign, reported in the supplement
            ("S", "300 s raises the dual on 88 of the 98", 88,
             lambda: sum(1 for k in bm
                         if bm[k]["bcp2_status"] != "Optimal"
                         and k in _T300
                         and float(_T300[k]["bcp2_dual"]) > float(bm[k]["bcp2_dual"]))),
            ("S", "and lowers it on none", 0,
             lambda: sum(1 for k in bm
                         if bm[k]["bcp2_status"] != "Optimal"
                         and k in _T300
                         and float(_T300[k]["bcp2_dual"]) < float(bm[k]["bcp2_dual"]))),
            ("S", "median increment at 300 s is 288.0", 288.0,
             lambda: med(float(_T300[k]["bcp2_dual"]) - float(MAIN[k]["SIC"])
                         for k in _T300 if k in MAIN)),
            ("S", "93 of those proved no optimal bound", 93,
             lambda: sum(1 for r in bm.values()
                         if r["bcp2_status"] == "Unknown")),
            ("6.2", "BCP2 proves the optimum on 52 primary instances", 52,
             lambda: sum(1 for r in bm.values()
                         if r["bcp2_status"] == "Optimal")),
        ]

    # --- Section 6.3, the BCP2 validation ----------------------------------
    if os.path.exists(os.path.join(RESULTS, "bcp2_validate.csv")):
        b2 = [r for r in read("bcp2_validate.csv") if r["status"] == "ok"]
        cal = {key(r): r for r in read("calibration_Nmax2000.csv")
               if r["opt_solved"] in ("1", "True", "true")
               and r["C_star"] not in ("", "nan")}
        b2_closed = [r for r in b2 if r["bcp2_status"] == "Optimal"]
        overlap = [r for r in b2_closed if key(r) in cal]
        out += [
            ("6.3", "BCP2 closes all 130 instances attempted", 130,
             lambda: len(b2_closed)),
            ("6.3", "none of the 130 fail to close", 130, lambda: len(b2)),
            ("6.3", "129 of them have an independently known optimum", 129,
             lambda: len(overlap)),
            ("6.3", "the BCP2 dual equals that optimum on all 129", 129,
             lambda: sum(1 for r in overlap
                         if int(float(r["bcp2_dual"]))
                         == int(float(cal[key(r)]["C_star"])))),
            ("6.3", "BCP2 median time is 0.02 s", 0.02,
             lambda: round(med(float(r["seconds_bcp2"]) for r in b2_closed), 2)),
        ]

    # --- Section 6.3, what the language costs -------------------------------
    if os.path.exists(os.path.join(RESULTS, "cpp_pair_validation.csv")):
        val = read("cpp_pair_validation.csv")

        def replay(factor):
            """The matched comparison if the pair search ran `factor` faster.

            Conservative: an instance that would still not finish is credited
            only with the largest recorded snapshot at or below the scaled
            budget, never with anything it was not observed to have reached.
            """
            checkpoints = [1.0, 5.0, 10.0, 30.0, 60.0, 150.0]
            budget = 60.0 * factor
            wins = losses = ties = finished = 0
            for k in anytime_keys():
                spent = max(0.0, float(DUAL[k]["seconds_dual"])
                            - float(DUAL[k]["seconds_mdd"]))
                if spent <= budget:
                    value = float(DUAL[k]["L"])
                    finished += 1
                else:
                    usable = [c for c in checkpoints if c <= budget]
                    value = (float(TRACE[(k, max(usable))]["L"]) if usable
                             else float(DUAL[k]["SIC"]))
                other = float(EECBS[k]["eecbs_lb"])
                wins += value > other
                losses += value < other
                ties += value == other
            return finished, wins, losses, ties

        out += [
            ("6.3", "the C++ port was checked on 2,822 pairs", 2822,
             lambda: sum(int(r["n_pairs"]) for r in val)),
            ("6.3", "with no disagreement on any of them", 0,
             lambda: sum(int(r["n_disagree"]) for r in val)),
            ("6.3", "the C++ pair search is 7.1 times faster", 7.1,
             lambda: round(sum(float(r["python_seconds"]) for r in val)
                           / sum(float(r["cpp_seconds"]) for r in val), 1)),
            ("6.3", "at that rate 140 of 145 finish by 60 s", 140,
             lambda: replay(7.1)[0]),
            ("6.3", "at 7.1x the comparison reads 54", 54,
             lambda: replay(7.1)[1]),
            ("6.3", "71 losses", 71, lambda: replay(7.1)[2]),
            ("6.3", "20 ties", 20, lambda: replay(7.1)[3]),
            ("6.3", "10 of 300 runs would still exceed 60 s", 10,
             lambda: int(np.sum(np.array(
                 [max(0.0, float(DUAL[k]["seconds_dual"])
                      - float(DUAL[k]["seconds_mdd"])) for k in D]) / 7.1 > 60))),
        ]

    return out



def main() -> None:
    failures = []
    for section, sentence, printed, compute in CHECKS + optional_checks():
        got = compute()
        tol = 0.005 if isinstance(printed, float) and printed < 100 else 0.51
        if abs(got - printed) > tol:
            failures.append((section, sentence, printed, got))
    width = max(len(s) for _sec, s, _p, _c in CHECKS)
    print(f"checked {len(CHECKS) + len(optional_checks())} numbers "
          f"against the frozen results")
    for section, sentence, printed, got in failures:
        print(f"  MISMATCH  Section {section}: {sentence:<{width}} "
              f"text {printed}  recomputed {got}")
    if failures:
        print(f"\n{len(failures)} number(s) in the text do not match the data.")
        raise SystemExit(1)
    print("every checked number matches.")


if __name__ == "__main__":
    main()
