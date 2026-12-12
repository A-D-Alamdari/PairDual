#!/usr/bin/env python3
"""Write tables/stats.csv: an interval for every median the text reports, and
a paired comparison wherever two methods are measured on the same instances.

PURPOSE.  Section 6 reports medians with interquartile ranges and
says "No statistical test is reported: the main results are measurements rather
than comparisons between methods."  Two of them are comparisons between methods
measured on the same instances -- EECBS's lower bound against the bound of
Section 4, and the `scen-random` family against `scen-even` on the six repeated
configurations -- and the headline of the second is that a configuration's
median recovery moves by 18.8 per cent when the family changes.  An
interquartile range says how spread the instances are; it does not say how far
the median itself could have fallen had ten other scenarios been drawn.  For a
number taken over six configurations that difference is the whole question.

THE THREE RULES, AND THEY ARE THE WHOLE FILE.

1. RESAMPLE THE UNIT THE MEDIAN IS TAKEN OVER.  An interval on a median over
   instances resamples instances; an interval on a median of configuration
   medians resamples configurations.  Resampling the 220 instances behind 22
   configuration medians would produce an interval roughly sqrt(10) times too
   narrow and would look much better than the measurement supports.  Every row
   below carries the unit it resampled in its own column, so the choice is
   checkable rather than implied.

2. NEVER POOL POPULATIONS FROM DIFFERENT PARAMETERS.  Every population here is
   drawn from one file at one parameter setting, `assert_one` refuses to
   aggregate a set of rows holding two values of a parameter the aggregate is
   read at, and every row names its population and its source file.

3. A DIFFERENCE OF MEDIANS IS NOT A MEDIAN OF DIFFERENCES.  Where two methods
   meet on the same instances the paired statistic is the median of the
   PER-INSTANCE difference, and it is reported under a name that cannot be read
   as the other.  The two disagree materially here: on the 90 instances where
   EECBS and this method's bound are both available the difference of the two
   medians is 23.5 and the median of the per-instance differences is 14.0.
   Both are in the file, under different `statistic` values.

REPRODUCIBILITY.  Percentile bootstrap, 10,000 resamples.  The generator is
`random.Random(f"{SEED}:{stat_id}")` -- Python's Mersenne Twister, whose stream
is fixed across versions and platforms, seeded from a string through SHA-512,
so no row's interval depends on which other rows were computed or on the order
they were computed in.  Adding a statistic therefore never moves an existing
one.  Both the master seed and the exact seed string are columns of the output.
The percentile interval is the order statistics of the sorted bootstrap
distribution at indices floor(0.025 B) and ceil(0.975 B) - 1, which for
B = 10,000 are the 251st and the 9750th; no interpolation is used, so an
interval endpoint is always a median some resample actually took.

WHAT IS CHECKED BEFORE THE FILE IS WRITTEN, each aborting rather than warning:
  * every interval contains its own point estimate, before and after rounding;
  * every per-configuration point estimate equals the cell `tables/main.csv` or
    `tables/factorization.csv` already prints, so this file is demonstrably
    describing the method's own numbers and not a second computation of them;
  * the two sides of each paired comparison agree about SIC on every instance
    they are joined on, which is the check that the join is on the instance.
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import ROOT, load_rows  # noqa: E402
from scripts._wall import primal_wall  # noqa: E402


def _load_tables_module():
    """`num`, `med`, `r` and `write` from 33_make_tables.py, not copies of them.

    `r()` rounds half up: Python's round is half to even and a median over ten
    instances lands on a midpoint whenever the two middle values differ by an
    odd amount.  A second copy of
    that rounding here would be a second thing to keep in step with the first, and the
    whole point of this file is that its cells agree with that one's.  The
    module name begins with a digit so it cannot be imported by name.
    """
    path = os.path.join(ROOT, "scripts", "33_make_tables.py")
    spec = importlib.util.spec_from_file_location("_make_tables_33", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_T = _load_tables_module()
num, med, r, write = _T.num, _T.med, _T.r, _T.write

TABLES = os.path.join(ROOT, "tables")
PRIMAL_CSV = os.path.join(ROOT, "results", "main.primal.csv")

# ---------------------------------------------------------------- bootstrap

SEED = 20260829
RESAMPLES = 10000
ALPHA = 0.05
LO_IDX = int(math.floor(ALPHA / 2 * RESAMPLES))              # 250
HI_IDX = int(math.ceil((1 - ALPHA / 2) * RESAMPLES)) - 1     # 9749
METHOD = "percentile bootstrap, 10000 resamples, 95%"

# Section 6's two fixed lines.  They are parameters of the criterion, not of a
# measurement, and they are set here rather than inferred from the data.
C_LINE = 0.01     # congestion at or above which a configuration is congested
RHO_LINE = 0.25   # recovery at or above which the bound is called informative

# How many decimals each quantity is printed at.  These MATCH the producers the
# cells are checked against -- tables/main.csv and tables/factorization.csv --
# so that a point estimate here is byte-identical to the cell the text prints.
PREC = {
    "c": 6, "gap_over_L": 6, "frac_node_limit": 6,
    "SIC": 1, "L_minus_SIC": 1, "U_minus_SIC": 1, "sum_delta_pairs": 1,
    "n_candidate_pairs": 0, "n_evaluated": 0,
    "seconds_dual": 1, "seconds_primal": 1, "seconds_primal_sum": 1,
    "seconds_ratio": 3,
    "rho_hat": 4, "q_pair": 4, "eta_cover": 4, "F_per_k": 4,
    "L_minus_eecbs_lb": 1, "eecbs_lb_minus_SIC": 1,
    "rho_hat_rel_diff_pct": 4, "rho_hat_diff": 4,
    "L_minus_SIC_rel_diff_pct": 4, "eta_cover_rel_diff_pct": 4,
}


def prec(q):
    return PREC.get(q, 4)


def boot(values, stat_id):
    """(point, lo, hi) for the median of `values`, resampling `values` itself.

    WHATEVER IS PASSED IN IS THE UNIT.  Pass instances for a median over
    instances; pass configuration medians for a median of configuration
    medians.  There is deliberately no argument that changes this, because the
    only way to get the unit wrong is to pass the wrong list.
    """
    vals = [v for v in values if v is not None]
    n = len(vals)
    if n == 0:
        return None, None, None
    point = statistics.median(vals)
    if n == 1:
        # One observation carries no information about its own spread.  The
        # honest interval is the point, and `n` says why.
        return point, point, point
    rng = random.Random(f"{SEED}:{stat_id}")
    pick = rng.choices
    dist = sorted(statistics.median(pick(vals, k=n)) for _ in range(RESAMPLES))
    return point, dist[LO_IDX], dist[HI_IDX]


def boot_two_sample(a, b, stat_id):
    """(point, lo, hi) for median(a) - median(b) where a and b are UNPAIRED.

    Each group is resampled to its own size, independently, because the two
    hold different instances -- `scen-random` scenario 1 and `scen-even`
    scenario 1 are different instances of the same configuration, so no
    per-instance difference exists between the families and a paired interval
    would be a fiction.  The pairing that does exist between the families is at
    the CONFIGURATION level and is reported separately.
    """
    a = [v for v in a if v is not None]
    b = [v for v in b if v is not None]
    if not a or not b:
        return None, None, None
    point = statistics.median(a) - statistics.median(b)
    rng = random.Random(f"{SEED}:{stat_id}")
    pick = rng.choices
    dist = sorted(statistics.median(pick(a, k=len(a)))
                  - statistics.median(pick(b, k=len(b)))
                  for _ in range(RESAMPLES))
    return point, dist[LO_IDX], dist[HI_IDX]


def boot_cluster(clusters, stat_id):
    """(point, lo, hi) for a median over instances that arrive in CLUMPS.

    The instance-level medians of Section 6 are taken over 228, 56 or 290
    instances, but those are not 228 independent draws: they are ten scenarios
    of each of 26 configurations, and two instances of one configuration are
    far more alike than two instances of different ones.  Resampling instances
    one at a time -- which is what the rows above do, because that is the unit
    the median is taken over -- treats them as exchangeable and so reports an
    interval that is too narrow by however much they are clumped.

    This resamples the CONFIGURATIONS with replacement and pools whatever
    instances the drawn configurations carry, which is the standard approach.  It
    is reported BESIDE the instance-level interval and never instead of it,
    because the two answer different questions -- "how much does this depend on
    which scenarios were drawn" against "how much does it depend on which
    configurations were run" -- and Section 6's sentences are read as both.
    """
    pooled = [v for c in clusters for v in c]
    if not pooled:
        return None, None, None
    point = statistics.median(pooled)
    if len(clusters) < 2:
        return point, point, point
    rng = random.Random(f"{SEED}:{stat_id}")
    pick = rng.choices
    dist = []
    for _ in range(RESAMPLES):
        vals = [v for c in pick(clusters, k=len(clusters)) for v in c]
        dist.append(statistics.median(vals))
    dist.sort()
    return point, dist[LO_IDX], dist[HI_IDX]


def counts(diffs):
    """(greater, less, tie) over the per-unit differences.  Ties are reported.

    A comparison that reports only "A beat B on 79" and leaves the reader to
    subtract has hidden whether the remainder were losses or ties, and those
    are different findings.
    """
    return (sum(1 for d in diffs if d > 0),
            sum(1 for d in diffs if d < 0),
            sum(1 for d in diffs if d == 0))


def assert_one(rows_, cols, where):
    """Refuse to aggregate rows holding two values of a parameter."""
    for c in cols:
        vals = sorted({str(x.get(c, "")) for x in rows_} - {""})
        if len(vals) > 1:
            raise SystemExit(
                f"POOLED POPULATION: {where} holds {c} in {vals}. An aggregate "
                f"over it would be an aggregate across two parameter settings. "
                f"Refusing to write a table on it.")


# ------------------------------------------------------------------ the file

COLS = [
    "stat_id", "kind", "quantity", "map", "k", "population", "unit", "n",
    "statistic", "point", "ci_lo", "ci_hi", "ci_width", "ci_rel_width",
    "n_greater", "n_less", "n_tie", "resamples", "seed", "seed_stream",
    "method", "source", "note",
]

OUT = []          # every emitted row, in construction order
CONTAIN = []      # (stat_id, point, lo, hi) checked before the file is written


def emit(stat_id, kind, quantity, population, unit, n, values=None,
         statistic="median", source="", note="", map_=None, k=None,
         precomputed=None, diffs=None, plain=None, plain_method="",
         stream=None):
    """One row.  `values` are the UNITS resampled; `precomputed` is (p, lo, hi).

    `diffs` supplies the counts each way for a paired row; it is the same list
    as `values` there, and is a separate argument so that a one-sample row can
    never acquire counts that would read as a comparison.

    `plain` is a value with NO interval -- a count, not an estimate.  It is a
    separate argument rather than a zero-width interval because a zero-width
    interval reads as a measurement of infinite precision, which a count of
    configurations is not.

    `stream` names the generator that actually produced the interval, for the
    rows that restate an interval computed under another row's stat_id -- the
    figure lines restate the aggregate medians and must be the SAME number, so
    they reuse that row's stream rather than drawing a second one.  Recording
    the stat_id there instead would put a stream in the file that reproduces
    nothing.
    """
    p = prec(quantity)
    if plain is not None:
        point = lo = hi = None
        cell = {"point": plain, "ci_lo": "", "ci_hi": "", "ci_width": "",
                "ci_rel_width": ""}
        method = plain_method or "a count, not an estimate; no interval"
        nres = 0
    else:
        if precomputed is not None:
            point, lo, hi = precomputed
        else:
            point, lo, hi = boot(values, stat_id)
        if point is not None:
            CONTAIN.append((stat_id, point, lo, hi))
            rel = ((hi - lo) / abs(point)) if point else ""
        else:
            rel = ""
        cell = {"point": r(point, p), "ci_lo": r(lo, p), "ci_hi": r(hi, p),
                "ci_width": r(hi - lo, p) if point is not None else "",
                "ci_rel_width": r(rel, 4) if rel != "" else ""}
        nres = RESAMPLES if (point is not None and n > 1) else 0
        method = (METHOD if (point is not None and n > 1) else
                  ("single observation; the interval is the point" if n == 1
                   else "not defined on this population"))
    g = l = t = ""
    if diffs is not None:
        g, l, t = counts([d for d in diffs if d is not None])
    row = {
        "stat_id": stat_id, "kind": kind, "quantity": quantity,
        "map": map_ or "", "k": k if k is not None else "",
        "population": population, "unit": unit, "n": n, "statistic": statistic,
        **cell,
        "n_greater": g, "n_less": l, "n_tie": t,
        "resamples": nres, "seed": SEED,
        "seed_stream": ("" if plain is not None
                        else f"{SEED}:{stream or stat_id}"),
        "method": method, "source": source, "note": note,
    }
    OUT.append(row)
    return point, lo, hi


# ------------------------------------------------------------ the populations

def instance_values(rows_, quantity):
    """The per-instance value of `quantity`, computed from one row each.

    PER INSTANCE FIRST, AGGREGATE AFTERWARDS.  Every quantity here is a ratio
    or a difference of two columns of the same row, so it is defined on the
    instance and the aggregate is a median of those.  Forming it from two
    aggregates instead -- med(L) - med(SIC), med(seconds_dual)/med(wall) --
    describes no instance in the population, and this project has already
    found three producers that did it.
    """
    out = []
    for x in rows_:
        sic, L, U = num(x, "SIC"), num(x, "L"), num(x, "U")
        sdp = num(x, "sum_delta_pairs")
        gap = None if (U is None or sic is None) else U - sic
        if quantity == "L_minus_SIC":
            v = None if (L is None or sic is None) else L - sic
        elif quantity == "U_minus_SIC":
            v = gap
        elif quantity == "SIC":
            v = sic
        elif quantity == "rho_hat":
            v = num(x, "rho_hat")
        elif quantity == "c":
            v = num(x, "c")
        elif quantity == "gap_over_L":
            v = num(x, "gap_over_L")
        elif quantity == "q_pair":
            # recomputed, not read from `ceiling_pairs`: the stored column is
            # rounded to six decimals at write time and the factorization table
            # this row is checked against recomputes it too.
            v = (sdp / gap) if (gap and gap > 0 and sdp is not None) else None
        elif quantity == "eta_cover":
            v = ((L - sic) / sdp) if (sdp and sdp > 0 and L is not None
                                      and sic is not None) else None
        elif quantity == "F_per_k":
            npd, k = num(x, "n_positive_delta"), float(int(float(x["k"])))
            v = (npd / k) if (npd is not None and k > 0) else None
        elif quantity == "sum_delta_pairs":
            v = sdp
        elif quantity == "frac_node_limit":
            v = (num(x, "n_hit_node_limit") or 0) / (num(x, "n_evaluated") or 1)
        elif quantity == "seconds_primal":
            v = primal_wall(x, PRIMAL_CSV)          # WALL, what Section 6 names
        elif quantity == "seconds_primal_sum":
            v = num(x, "seconds_primal")            # the two solvers added up
        elif quantity == "seconds_ratio":
            w = primal_wall(x, PRIMAL_CSV)
            sd = num(x, "seconds_dual")
            v = (sd / w) if (sd is not None and w) else None
        else:
            v = num(x, quantity)
        out.append(v)
    return out


def defined(rows_, quantity):
    """(rows, values) restricted to the instances the quantity is defined on.

    The median is taken over these and nothing else, so these are the unit the
    interval must resample and the count the row must report.  A row that named
    its population as "the ten instances" while its median was over seven of
    them would be an interval on a population that was never measured.
    """
    vals = instance_values(rows_, quantity)
    keep = [(x, v) for x, v in zip(rows_, vals) if v is not None]
    return [x for x, _ in keep], [v for _, v in keep]


# ------------------------------------------------------------------- E2 rows

MAIN_SRC = "results/main.csv"
# every quantity the aggregate and per-configuration sections report, with the
# population it is defined over: `dual` = the dual side finished, `both` = both
# sides finished.  Section 6 fixes this split and it is not re-decided here.
DUAL_ONLY = ("L_minus_SIC", "SIC", "n_candidate_pairs", "n_evaluated",
             "frac_node_limit", "seconds_dual", "eta_cover", "F_per_k",
             "sum_delta_pairs")
BOTH_SIDES = ("c", "rho_hat", "q_pair", "gap_over_L", "U_minus_SIC",
              "seconds_primal", "seconds_primal_sum", "seconds_ratio")


def section_aggregates(main_rows):
    """The medians Section 6 quotes over a whole population of instances."""
    dual_ok = [x for x in main_rows if x.get("status_dual") == "ok"]
    both = [x for x in dual_ok if x.get("status_primal") == "ok"]
    assert_one(dual_ok, ("node_limit", "dt", "dx", "sigma", "primal_budget"),
               "results/main.csv")

    # the congestion line splits INSTANCES by their own congestion, not by
    # their configuration's -- Section 6 says so explicitly, and the two give
    # different counts (228/56 by instance against 220/70 by configuration).
    above = [x for x in both if (num(x, "c") or -1) >= C_LINE]
    below = [x for x in both if num(x, "c") is not None and num(x, "c") < C_LINE]
    pops = [("above_line", above,
             f"main.csv instances, both sides ok, own congestion c >= {C_LINE}"),
            ("below_line", below,
             f"main.csv instances, both sides ok, own congestion c < {C_LINE}")]
    for tag, pop, name in pops:
        for q in ("rho_hat", "q_pair"):
            rs, vs = defined(pop, q)
            emit(f"{q}.instances.{tag}", "median", q,
                 f"{name}; {q} defined", "instance", len(vs), vs,
                 source=MAIN_SRC,
                 note=("Section 6 quotes this one; the split is by the "
                       "instance's own congestion"))

    for q, pop, name in (
            ("rho_hat", both, "main.csv instances, both sides ok"),
            ("c", both, "main.csv instances, both sides ok"),
            ("gap_over_L", both, "main.csv instances, both sides ok"),
            ("U_minus_SIC", both, "main.csv instances, both sides ok"),
            ("seconds_primal", both, "main.csv instances, both sides ok"),
            ("eta_cover", dual_ok, "main.csv instances, dual side ok"),
            ("q_pair", both, "main.csv instances, both sides ok"),
            ("L_minus_SIC", dual_ok, "main.csv instances, dual side ok"),
            ("seconds_dual", dual_ok, "main.csv instances, dual side ok"),
            ("n_candidate_pairs", dual_ok, "main.csv instances, dual side ok"),
            ("n_evaluated", dual_ok, "main.csv instances, dual side ok")):
        rs, vs = defined(pop, q)
        note = ""
        if q == "eta_cover":
            note = ("the pairs carry positive weight on these; on the other 10 "
                    "no evaluated pair does and the cover is zero")
        if q in ("rho_hat", "q_pair") and len(vs) != len(pop):
            note = (f"{len(pop) - len(vs)} of {len(pop)} instances have U = SIC, "
                    f"where the quantity is 0/0 and undefined")
        emit(f"{q}.instances.all", "median", q, f"{name}; {q} defined",
             "instance", len(vs), vs, source=MAIN_SRC, note=note)

    # THE SAME MEDIANS, WITH THE CLUMPING ADMITTED.  Every instance-level
    # interval above is an interval on the median Section 6 quotes, resampling
    # the unit that median is taken over, which is what it must do.  It is also
    # optimistic, because those instances are ten scenarios of each of a couple
    # of dozen configurations rather than that many independent draws.  Both
    # are reported, and the gap between them is itself a reading of how much
    # the campaign's configurations decide the number.
    for q, pop, name in (
            ("rho_hat", above, f"instances, both sides ok, c >= {C_LINE}"),
            ("q_pair", above, f"instances, both sides ok, c >= {C_LINE}"),
            ("rho_hat", below, f"instances, both sides ok, c < {C_LINE}"),
            ("q_pair", below, f"instances, both sides ok, c < {C_LINE}"),
            ("eta_cover", dual_ok, "instances, dual side ok")):
        tag = ("above_line" if pop is above
               else "below_line" if pop is below else "all")
        clus = collections.defaultdict(list)
        for x, v in zip(pop, instance_values(pop, q)):
            if v is not None:
                clus[(x["map"], int(float(x["k"])))].append(v)
        groups = [clus[key] for key in sorted(clus)]
        stat_id = f"{q}.cluster.{tag}"
        emit(stat_id, "cluster", q,
             f"{name}; {q} defined; clumped in {len(groups)} configurations",
             "configuration (a clump of instances)",
             sum(len(g) for g in groups),
             precomputed=boot_cluster(groups, stat_id),
             statistic="median over INSTANCES, resampling the configurations "
                       "the instances clump into",
             source=MAIN_SRC,
             note=f"same point estimate as {q}.instances.{tag}; the interval "
                  f"admits that the instances are ten scenarios of each of "
                  f"{len(groups)} configurations and not "
                  f"{sum(len(g) for g in groups)} independent draws")


def config_medians(main_rows):
    """{(map, k): {quantity: (values, population rows)}} -- per instance first.

    Returned so that the configuration-level aggregates below resample
    CONFIGURATION MEDIANS and not the instances underneath them.
    """
    per = collections.defaultdict(list)
    for x in main_rows:
        if x.get("status_dual") == "ok":
            per[(x["map"], int(float(x["k"])))].append(x)
    out = {}
    for key in sorted(per):
        g = per[key]
        both = [x for x in g if x.get("status_primal") == "ok"]
        d = {}
        for q in DUAL_ONLY:
            d[q] = defined(g, q)[1]
        for q in BOTH_SIDES:
            d[q] = defined(both, q)[1]
        out[key] = (d, len(g), len(both))
    return out


def per_configuration(cfg, checks):
    """One row per configuration per quantity, the cells of Table 2 and Table 6.

    The unit is the INSTANCE: each of these is a median over the ten instances
    of one configuration, so the interval resamples those ten.  Ten is few, and
    the intervals say so; that is the measurement and not a defect of it.
    """
    for (m, k), (d, n_dual, n_both) in cfg.items():
        for q in DUAL_ONLY + BOTH_SIDES:
            vs = d[q]
            pop = ("the configuration's instances, dual side ok"
                   if q in DUAL_ONLY
                   else "the configuration's instances, both sides ok")
            note = ""
            if not vs:
                note = ("undefined on this configuration: the primal side "
                        "returned no plan" if q in BOTH_SIDES else
                        "undefined on this configuration")
            elif q in DUAL_ONLY and len(vs) != n_dual:
                note = f"defined on {len(vs)} of the {n_dual} dual-ok instances"
            elif q in BOTH_SIDES and len(vs) != n_both:
                note = f"defined on {len(vs)} of the {n_both} both-ok instances"
            p, lo, hi = emit(f"cfg.{m}.k{k}.{q}", "config", q,
                             f"{pop}; {q} defined", "instance", len(vs), vs,
                             source=MAIN_SRC, map_=m, k=k, note=note)
            if q in ("rho_hat", "c") and p is not None:
                checks[q].append(((m, k), p, lo, hi))


def config_aggregates(cfg):
    """Medians of configuration medians.  THE UNIT IS THE CONFIGURATION.

    Section 6 quotes one of these -- "taken over the 22 configurations whose
    median congestion reaches the line, the median of the configuration medians
    is 0.127" -- and it is a different statistic from the median over instances
    reported beside it, over a different unit, with a different interval.

    The interval holds each configuration's own median fixed and resamples
    which configurations are in the set.  It therefore answers "how much does
    this depend on which configurations were chosen" and NOT "how much does it
    depend on which scenarios were drawn inside them"; the second is what the
    per-configuration rows above measure.  Compounding the two would need a
    two-stage bootstrap and is not what Section 6's sentence is about.
    """
    med_c = {key: (med(d["c"]) if d["c"] else None) for key, (d, _, _) in cfg.items()}
    for tag, pred, name in (
            ("above_line", lambda v: v is not None and v >= C_LINE,
             f"configurations whose MEDIAN congestion is >= {C_LINE}"),
            ("below_line", lambda v: v is not None and v < C_LINE,
             f"configurations whose MEDIAN congestion is < {C_LINE}")):
        keys = [key for key in cfg if pred(med_c[key])]
        vals = [med(cfg[key][0]["rho_hat"]) for key in keys
                if cfg[key][0]["rho_hat"]]
        emit(f"rho_hat.configs.{tag}", "median", "rho_hat",
             f"{name}; rho_hat defined on the configuration", "configuration",
             len(vals), vals, statistic="median of configuration medians",
             source=MAIN_SRC,
             note=("Section 6 quotes this one" if tag == "above_line" else ""))

    for q in ("L_minus_SIC", "seconds_dual", "eta_cover", "q_pair", "c",
              "rho_hat", "F_per_k"):
        vals = [med(cfg[key][0][q]) for key in cfg if cfg[key][0][q]]
        emit(f"{q}.configs.all", "median", q,
             f"the campaign's configurations on which {q} is defined",
             "configuration", len(vals), vals,
             statistic="median of configuration medians", source=MAIN_SRC)


# ---------------------------------------------------------------- comparisons

def _key(x):
    return (x["map"], int(float(x["k"])), int(float(x["scenario"])))


def eecbs_pairs(eecbs_csv, ours_csv, ours_L="L", ours_ok=None):
    """[(key, SIC, eecbs_lb, L)] over the instances BOTH files measured.

    Joined on (map, k, scenario), which is the instance; the two files' SIC
    must agree there, and a disagreement means the join is not on the instance
    and aborts.  The paired difference is only defined on this intersection and
    the counts below are counts over it.
    """
    ours = {}
    for x in load_rows(ours_csv):
        if ours_ok and not ours_ok(x):
            continue
        if num(x, ours_L) is not None and num(x, "SIC") is not None:
            ours[_key(x)] = x
    out = []
    for x in load_rows(eecbs_csv):
        if x.get("status") != "ok":
            continue
        lb, sic = num(x, "eecbs_lb"), num(x, "SIC")
        y = ours.get(_key(x))
        if y is None or lb is None or sic is None:
            continue
        osic, L = num(y, "SIC"), num(y, ours_L)
        if abs(osic - sic) > 1e-6:
            raise SystemExit(
                f"JOIN NOT ON THE INSTANCE: {_key(x)} has SIC {sic:g} in "
                f"{os.path.basename(eecbs_csv)} and {osic:g} in "
                f"{os.path.basename(ours_csv)}. The two files are not "
                f"describing the same instance. Refusing to pair them.")
        out.append((_key(x), sic, lb, L))
    return sorted(out)


def comparison_eecbs(tag, eecbs_csv, ours_csv, src, ours_ok, note_pop,
                     n_eecbs_rows):
    """The paired comparison, and the two one-sample medians beside it."""
    pairs = eecbs_pairs(eecbs_csv, ours_csv, ours_ok=ours_ok)
    diffs = [L - lb for _, _, lb, L in pairs]
    ours = [L - sic for _, sic, _, L in pairs]
    theirs = [lb - sic for _, sic, lb, _ in pairs]
    pop = f"instances where BOTH bounds are available ({note_pop})"
    p_ours, _, _ = emit(f"{tag}.this_paper", "paired", "L_minus_SIC", pop,
                        "instance", len(ours), ours, source=src,
                        note="the same instances the paired row below is over")
    p_theirs, _, _ = emit(f"{tag}.eecbs", "paired", "eecbs_lb_minus_SIC", pop,
                          "instance", len(theirs), theirs, source=src,
                          note="the same instances the paired row below is over")
    emit(f"{tag}.paired", "paired", "L_minus_eecbs_lb", pop, "instance",
         len(diffs), diffs, statistic="median of the PER-INSTANCE difference",
         source=src, diffs=diffs,
         note=(f"difference of the two medians above is "
               f"{r(p_ours - p_theirs, 1)}, which is NOT this number; "
               f"n_greater = instances where this method's bound is the larger; "
               f"{n_eecbs_rows} EECBS rows before the join"))
    return pairs


def comparison_eecbs_configs(tag, pairs, eecbs_csv, src):
    """The same comparison with the CONFIGURATION as the unit.

    Section 6 quotes the configuration-level form for the small instances --
    "over the 40 where it terminates, the median of the per-configuration
    medians is 2 above SIC for EECBS against 7.5 for the bound of Section 4" --
    so the interval on it must resample configurations, and the paired form of
    it is the median over configurations of each configuration's own median
    per-instance difference.
    """
    terminated = set()
    for x in load_rows(eecbs_csv):
        if x.get("eecbs_status") == "ok":
            terminated.add((x["map"], int(float(x["k"]))))
    per = collections.defaultdict(list)
    for (m, k, _s), sic, lb, L in pairs:
        per[(m, k)].append((sic, lb, L))
    keys = sorted(key for key in per if key in terminated)
    ours = [med([L - sic for sic, _lb, L in per[key]]) for key in keys]
    theirs = [med([lb - sic for sic, lb, _L in per[key]]) for key in keys]
    dif = [med([L - lb for _sic, lb, L in per[key]]) for key in keys]
    pop = ("configurations on which EECBS closed at least one scenario, over "
           "the instances both bounds are available on")
    p_o, _, _ = emit(f"{tag}.cfg.this_paper", "paired", "L_minus_SIC", pop,
                     "configuration", len(ours), ours,
                     statistic="median of configuration medians", source=src)
    p_t, _, _ = emit(f"{tag}.cfg.eecbs", "paired", "eecbs_lb_minus_SIC", pop,
                     "configuration", len(theirs), theirs,
                     statistic="median of configuration medians", source=src)
    emit(f"{tag}.cfg.paired", "paired", "L_minus_eecbs_lb", pop,
         "configuration", len(dif), dif,
         statistic="median over configurations of the configuration's median "
                   "per-instance difference",
         source=src, diffs=dif,
         note=(f"difference of the two medians above is {r(p_o - p_t, 1)}, "
               f"which is NOT this number"))


# ------------------------------------------------------- the scenario family

SIX = [("den312d", 244), ("empty-32-32", 512), ("maze-32-32-2", 147),
       ("random-32-32-20", 82), ("room-32-32-4", 102),
       ("warehouse-10-20-10-2-1", 285)]
FAM_SRC = "results/main.csv + results/scen_even.csv"


def _upper_median(vs):
    """The reported U: 24_run_main.py's rule, sorted ascending, element n//2."""
    v = sorted(vs)
    return v[len(v) // 2]


def scen_family(main_rows, even_rows):
    """The 18.8 per cent, its interval, and what the comparison is confounded by.

    THE PAIRING IS AT THE CONFIGURATION AND NOT AT THE INSTANCE.  `scen-random`
    scenario 1 and `scen-even` scenario 1 of one map are different instances --
    different start and goal sets from different files -- so no per-instance
    difference between the families exists.  What is repeated is the
    CONFIGURATION, six of them, and the unit of the paired statistic is
    therefore the configuration and its n is 6.

    ONE CONFOUND, MEASURED RATHER THAN ASSUMED.  The two families were not run
    under the same primal protocol: `main.csv` carries ten seeds per instance
    and takes U as the upper median of ten, `scen_even.csv` carries three and
    takes the median of three (`U_rule` says so on every row of both).  U is in
    the denominator of rho_hat, so a difference in that rule moves the number
    the comparison is about.  The harmonized row below recomputes the
    `scen-random` side from its first three seeds under the same rule, so a
    reader can see how much of the 18.8 per cent is the family and how much is
    the protocol.  The two seed-independent rows -- L - SIC and eta_cover
    contain no U at all -- are the family comparison free of the confound.
    """
    def cfg_rows(rs, m, k, both=True):
        out = [x for x in rs if x["map"] == m and int(float(x["k"])) == k
               and x.get("status_dual") == "ok"]
        return [x for x in out if x.get("status_primal") == "ok"] if both else out

    assert_one(even_rows, ("node_limit", "dt", "dx", "sigma", "primal_budget"),
               "results/scen_even.csv")

    rel_abs, rel_signed, diff, rel_h = [], [], [], []
    for m, k in SIX:
        gr, ge = cfg_rows(main_rows, m, k), cfg_rows(even_rows, m, k)
        a = med(defined(gr, "rho_hat")[1])
        b = med(defined(ge, "rho_hat")[1])
        # the same configuration under both families, one interval each, so a
        # reader can see whether the two overlap before reading a difference
        for tag, g, fam in (("scen_random", gr, "scen-random, 10 primal seeds"),
                            ("scen_even", ge, "scen-even, 3 primal seeds")):
            _rs, vs = defined(g, "rho_hat")
            emit(f"family.{m}.k{k}.rho_hat.{tag}", "family", "rho_hat",
                 f"the configuration's instances under {fam}", "instance",
                 len(vs), vs, source=FAM_SRC, map_=m, k=k)
        _rs, va = defined(gr, "rho_hat")
        _rs, vb = defined(ge, "rho_hat")
        emit(f"family.{m}.k{k}.rho_hat.difference", "family", "rho_hat",
             "the configuration's instances under the two families",
             "instance", len(vb) + len(va),
             statistic="UNPAIRED difference of medians (even - random)",
             precomputed=boot_two_sample(vb, va,
                                         f"family.{m}.k{k}.rho_hat.difference"),
             source=FAM_SRC, map_=m, k=k,
             note=(f"{len(vb)} scen-even instances against {len(va)} "
                   f"scen-random, resampled independently: the families hold "
                   f"different instances, so this is a two-sample difference "
                   f"and not a paired one"))
        rel_abs.append(abs(b - a) / a * 100)
        rel_signed.append((b - a) / a * 100)
        diff.append(b - a)
        # harmonized: the scen-random side recomputed from its first three
        # seeds under scen-even's own U rule
        r3 = []
        for x in gr:
            sic, L = num(x, "SIC"), num(x, "L")
            us = [float(v) for v in x["U_by_seed"].split(",") if v]
            if len(us) < 3:
                continue
            u = _upper_median(us[:3])
            if u > sic:
                r3.append((L - sic) / (u - sic))
        a3 = med(r3)
        rel_h.append(abs(b - a3) / a3 * 100)

    pop = "the six configurations repeated on both scenario families"
    up, down, same = counts(rel_signed)
    emit("family.rho_hat.rel_abs", "paired", "rho_hat_rel_diff_pct", pop,
         "configuration", len(rel_abs), rel_abs,
         statistic="median over configurations of |even - random| / random x 100",
         source=FAM_SRC,
         note=f"THE 18.8 PER CENT. Six configurations is the whole population; "
              f"the interval is what six can say. No counts each way are given "
              f"on an absolute difference: every term is positive by "
              f"construction. Direction, from the signed row below: scen-even "
              f"is the larger on {up} of the six, the smaller on {down}, equal "
              f"on {same}")
    emit("family.rho_hat.rel_signed", "paired", "rho_hat_rel_diff_pct", pop,
         "configuration", len(rel_signed), rel_signed,
         statistic="median over configurations of (even - random) / random x 100",
         source=FAM_SRC, diffs=rel_signed,
         note=f"signed; the absolute form above cannot say which family is "
              f"lower, and {max(up, down)} of the six move the same way. This "
              f"interval straddles zero, so the DIRECTION of the family effect "
              f"is not established by six configurations")
    emit("family.rho_hat.diff", "paired", "rho_hat_diff", pop, "configuration",
         len(diff), diff,
         statistic="median over configurations of (even - random)",
         source=FAM_SRC, diffs=diff,
         note="in rho_hat's own units rather than as a percentage of a "
              "denominator that is itself a median")
    emit("family.rho_hat.rel_abs.harmonised", "paired",
         "rho_hat_rel_diff_pct", pop, "configuration", len(rel_h), rel_h,
         statistic="median over configurations of |even - random| / random x 100, "
                   "both families at 3 seeds",
         source=FAM_SRC,
         note="scen-random recomputed from its first three seeds under "
              "scen-even's U rule, so the two sides share the primal protocol")

    # the two quantities that contain no U and so cannot move with the seed rule
    for q, qn in (("L_minus_SIC", "L_minus_SIC_rel_diff_pct"),
                  ("eta_cover", "eta_cover_rel_diff_pct")):
        rel, signed = [], []
        for m, k in SIX:
            a = med(defined(cfg_rows(main_rows, m, k, both=False), q)[1])
            b = med(defined(cfg_rows(even_rows, m, k, both=False), q)[1])
            rel.append(abs(b - a) / a * 100)
            signed.append((b - a) / a * 100)
        up_, down_, same_ = counts(signed)
        emit(f"family.{q}.rel_abs", "paired", qn, pop, "configuration",
             len(rel), rel,
             statistic="median over configurations of |even - random| / random x 100",
             source=FAM_SRC,
             note=f"contains no U and no seed, so this is the family effect "
                  f"with the primal protocol removed; scen-even is the larger "
                  f"on {up_} of the six, the smaller on {down_}, equal on "
                  f"{same_}")


# ---------------------------------------------------------------- the figures

def figures(main_rows):
    """One quotable line per figure panel, so no number is recomputed by hand.

    A grep for \\includegraphics over latex/src finds exactly
    two figures -- figures/recovery, which has two panels, and
    figures/facets-recovery, which is panel (a) one map at a time -- so those
    are the panels covered here.  figures/certification is drawn but no .tex
    inputs it.
    """
    both = [x for x in main_rows if x.get("status_dual") == "ok"
            and x.get("status_primal") == "ok"]
    above = [x for x in both if (num(x, "c") or -1) >= C_LINE]
    below = [x for x in both if num(x, "c") is not None and num(x, "c") < C_LINE]

    def line(q, pop, tag):
        _rs, vs = defined(pop, q)
        p, lo, hi = boot(vs, f"{q}.instances.{tag}")
        return p, lo, hi, len(vs)

    ra, ral, rah, ran = line("rho_hat", above, "above_line")
    rb, rbl, rbh, rbn = line("rho_hat", below, "below_line")
    qa, qal, qah, qan = line("q_pair", above, "above_line")
    qb, qbl, qbh, qbn = line("q_pair", below, "below_line")
    P = prec("rho_hat")
    emit("figure.recovery.a", "figure", "rho_hat",
         f"the instances panel (a) plots, at or above c = {C_LINE}; the note "
         f"carries both halves", "instance", ran,
         precomputed=(ra, ral, rah), stream="rho_hat.instances.above_line",
         source=MAIN_SRC,
         note=(f"Fig. recovery (a), rho_hat against congestion, one point per "
               f"instance: median rho_hat {r(ra, P)} (95% CI {r(ral, P)} to "
               f"{r(rah, P)}) over the {ran} instances at or above the "
               f"congestion line c = {C_LINE}, and {r(rb, P)} ({r(rbl, P)} to "
               f"{r(rbh, P)}) over the {rbn} below it"))
    emit("figure.recovery.b", "figure", "q_pair",
         f"the instances panel (b) plots, at or above c = {C_LINE}; the note "
         f"carries both halves", "instance", qan,
         precomputed=(qa, qal, qah), stream="q_pair.instances.above_line",
         source=MAIN_SRC,
         note=(f"Fig. recovery (b), the ceiling q_pair against congestion: "
               f"median q_pair {r(qa, P)} (95% CI {r(qal, P)} to {r(qah, P)}) "
               f"over the {qan} instances at or above the congestion line and "
               f"{r(qb, P)} ({r(qbl, P)} to {r(qbh, P)}) over the {qbn} below "
               f"it, against a median rho_hat of {r(ra, P)} and {r(rb, P)} on "
               f"the same two sets"))

    for m in sorted({x["map"] for x in both}):
        sub_a = [x for x in above if x["map"] == m]
        sub_b = [x for x in below if x["map"] == m]
        _rs, va = defined(sub_a, "rho_hat")
        _rs, vb = defined(sub_b, "rho_hat")
        pa, la, ha = boot(va, f"figure.facets.{m}.above_line")
        pb, lb, hb = boot(vb, f"figure.facets.{m}.below_line")
        note = (f"Fig. facets, panel {m}: median rho_hat "
                + (f"{r(pa, P)} (95% CI {r(la, P)} to {r(ha, P)}) over the "
                   f"{len(va)} instances at or above the congestion line"
                   if va else "not measured at or above the congestion line")
                + "; "
                + (f"{r(pb, P)} ({r(lb, P)} to {r(hb, P)}) over the {len(vb)} "
                   f"below it" if vb else
                   "no instance of this map lies below the congestion line"))
        emit(f"figure.facets.{m}.above_line", "figure", "rho_hat",
             f"{m} instances, both sides ok, c >= {C_LINE}", "instance",
             len(va), precomputed=(pa, la, ha), source=MAIN_SRC, map_=m,
             note=note)
        if vb:
            emit(f"figure.facets.{m}.below_line", "figure", "rho_hat",
                 f"{m} instances, both sides ok, c < {C_LINE}", "instance",
                 len(vb), precomputed=(pb, lb, hb), source=MAIN_SRC, map_=m,
                 note="the same panel, below the congestion line")


# ----------------------------------------------------------------- the checks

def verdict_rows(checks):
    """Does an interval decide the informativeness verdict, or straddle its line?

    Section 6 counts configurations against two fixed lines -- rho_hat >= 1/4
    and c >= 0.01 -- and reports the counts as findings.  A configuration whose
    interval straddles its line is one the data does not place on either side,
    and how many of those there are is the honest reading of a count of eight.
    """
    for q, line in (("rho_hat", RHO_LINE), ("c", C_LINE)):
        over, under, strad = [], [], []
        for key, p, lo, hi in checks[q]:
            (over if lo >= line else under if hi < line else strad).append(key)
        emit(f"check.{q}.line_{line:g}", "check", q,
             f"configurations on which {q} is defined", "configuration",
             len(checks[q]), plain=len(over),
             statistic=f"configurations whose 95% CI lies wholly at or above "
                       f"{line:g}",
             source=MAIN_SRC,
             note=(f"{len(over)} of {len(checks[q])} configurations have a "
                   f"95% CI wholly at or above {line:g}, {len(under)} wholly "
                   f"below, and {len(strad)} straddle it: "
                   + ("; ".join(f"{m} k={k}" for m, k in strad) or "none")
                   + f". Derived from this file's own cfg.*.{q} intervals; "
                     f"the count of configurations whose POINT estimate "
                     f"reaches {line:g}, which is what Section 6 reports, is "
                   + str(sum(1 for _key, p, _lo, _hi in checks[q]
                             if p >= line))))

    # Section 6's criterion is BOTH conditions at once, so the count it reports
    # is a count over the pair and not over either one.  It is applied here
    # mechanically to the point estimates -- which reproduces that count -- and
    # then again to the intervals, so a reader can see how many of the
    # configurations it names are placed on the informative side by the
    # measurement rather than by a point estimate that could fall either way.
    rho = {key: (p, lo, hi) for key, p, lo, hi in checks["rho_hat"]}
    con = {key: (p, lo, hi) for key, p, lo, hi in checks["c"]}
    both_keys = sorted(set(rho) & set(con))
    named = [key for key in both_keys
             if rho[key][0] >= RHO_LINE and con[key][0] >= C_LINE]
    firm = [key for key in named
            if rho[key][1] >= RHO_LINE and con[key][1] >= C_LINE]
    soft = [key for key in named if key not in firm]
    emit("check.informative_configurations", "check", "rho_hat",
         "configurations on which both rho_hat and c are defined",
         "configuration", len(both_keys), plain=len(named),
         statistic=f"configurations meeting Section 6's criterion "
                   f"(rho_hat >= {RHO_LINE:g} AND c >= {C_LINE:g}) on the "
                   f"point estimates",
         source=MAIN_SRC,
         note=(f"{len(named)} configurations meet the criterion on their point "
               f"estimates, which is the count Section 6 reports. Of those, "
               f"{len(firm)} meet it with BOTH 95% CIs wholly on the "
               f"informative side and {len(soft)} rest on a condition whose "
               f"interval straddles its line: "
               + ("; ".join(
                   f"{m} k={k} ("
                   + ", ".join(
                       ([f"rho_hat {rho[(m, k)][1]:.4f}-{rho[(m, k)][2]:.4f} "
                         f"straddles {RHO_LINE:g}"]
                        if rho[(m, k)][1] < RHO_LINE else [])
                       + ([f"c {con[(m, k)][1]:.4f}-{con[(m, k)][2]:.4f} "
                           f"straddles {C_LINE:g}"]
                          if con[(m, k)][1] < C_LINE else []))
                   + ")" for m, k in soft) or "none")))


def check_contains():
    """Every interval contains its own point estimate, before and after rounding."""
    bad = []
    for stat_id, point, lo, hi in CONTAIN:
        if not (lo <= point <= hi):
            bad.append((stat_id, point, lo, hi, "raw"))
    for row in OUT:
        p, lo, hi = row["point"], row["ci_lo"], row["ci_hi"]
        if "" in (p, lo, hi):
            continue
        if not (float(lo) <= float(p) <= float(hi)):
            bad.append((row["stat_id"], p, lo, hi, "rounded"))
    if bad:
        raise SystemExit(
            "INTERVAL DOES NOT CONTAIN ITS POINT ESTIMATE on "
            f"{len(bad)} row(s): "
            + "; ".join(f"{s} point {p} not in [{lo}, {hi}] ({w})"
                        for s, p, lo, hi, w in bad[:5]))
    print(f"  every interval contains its point estimate: "
          f"{len(CONTAIN)} checked, raw and rounded")


def check_against_tables():
    """Every per-configuration point equals the cell the text already prints.

    Table 2 and Table 6 are built by 33_make_tables.py from the same rows.  If
    a point estimate here differs from the cell there, one of the two is
    describing a different population and the interval is an interval on a
    number the text does not report.  `ceiling` in tables/main.csv is
    `q_pair` under another name and is printed to three decimals rather than
    four, so it is compared at its own precision.
    """
    want = {}
    for x in load_rows(os.path.join(TABLES, "main.csv")):
        if not x.get("map"):
            continue
        key = (x["map"], int(float(x["k"])))
        for c in ("c", "SIC", "L_minus_SIC", "U_minus_SIC", "rho_hat",
                  "gap_over_L", "n_candidate_pairs", "n_evaluated",
                  "frac_node_limit", "seconds_dual", "seconds_primal",
                  "seconds_primal_sum", "seconds_ratio"):
            want[(key, c)] = (x.get(c, ""), "tables/main.csv", prec(c))
        want[(key, "q_pair")] = (x.get("ceiling", ""), "tables/main.csv", 3)
    for x in load_rows(os.path.join(TABLES, "factorization.csv")):
        if not x.get("map"):
            continue
        key = (x["map"], int(float(x["k"])))
        for c in ("q_pair", "eta_cover", "F_per_k", "sum_delta_pairs"):
            want[(key, c)] = (x.get(c, ""), "tables/factorization.csv", prec(c))
    bad, n = [], 0
    for row in OUT:
        if row["kind"] != "config":
            continue
        key = ((row["map"], int(row["k"])), row["quantity"])
        if key not in want:
            continue
        stored, src, p = want[key]
        mine = row["point"]
        if p != prec(row["quantity"]):
            mine = r(None if mine == "" else float(mine), p)
        n += 1
        if str(mine) != str(stored):
            bad.append((row["stat_id"], mine, stored, src))
    if bad:
        raise SystemExit(
            f"POINT ESTIMATE DISAGREES WITH THE TABLE THE LATEX PRINTS on "
            f"{len(bad)} cell(s): "
            + "; ".join(f"{s}: {mine} here, {st} in {src}"
                        for s, mine, st, src in bad[:5]))
    print(f"  {n} per-configuration point estimates agree cell for cell with "
          f"tables/main.csv and tables/factorization.csv")


# ------------------------------------------------------------------- assembly

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", default=os.path.join(ROOT, "results", "main.csv"))
    ap.add_argument("--scen-even",
                    default=os.path.join(ROOT, "results", "scen_even.csv"))
    ap.add_argument("--eecbs", default=os.path.join(ROOT, "results", "eecbs.csv"))
    ap.add_argument("--eecbs-e2",
                    default=os.path.join(ROOT, "results", "eecbs_e2.csv"))
    ap.add_argument("--calibration",
                    default=os.path.join(ROOT, "results",
                                         "calibration_Nmax2000.csv"))
    ap.add_argument("--out", default=os.path.join(TABLES, "stats.csv"))
    args = ap.parse_args()

    print("37_make_stats:")
    main_rows = load_rows(args.main)
    if not main_rows:
        return write(args.out, COLS, [], "E2 has not run")

    checks = {"rho_hat": [], "c": []}
    section_aggregates(main_rows)
    cfg = config_medians(main_rows)
    per_configuration(cfg, checks)
    config_aggregates(cfg)

    # ---- EECBS, on the E2 configurations
    comparison_eecbs(
        "eecbs_e2", args.eecbs_e2, args.main,
        "results/eecbs_e2.csv + results/main.csv",
        lambda x: x.get("status_dual") == "ok",
        "3 scenarios of each of the 30 configurations of Table 2, "
        "EECBS at a 60 s cutoff",
        sum(1 for x in load_rows(args.eecbs_e2) if x.get("status") == "ok"))

    # ---- EECBS, on the small instances Table 4 reports
    #
    # The L source is the calibration population and NOT main.csv: E7 runs on
    # the agent counts where an optimal solver terminates, which are not E2's,
    # so joining these cells to main.csv would leave almost
    # every row empty.  Both files hold N_max = 2000, which is the
    # parameter this bound is reported at.
    pairs = comparison_eecbs(
        "eecbs_small", args.eecbs, args.calibration,
        "results/eecbs.csv + results/calibration_Nmax2000.csv",
        lambda x: x.get("status") in (None, "", "ok"),
        "5 scenarios of each of the 42 small configurations of Table 4, "
        "EECBS at a 60 s cutoff",
        sum(1 for x in load_rows(args.eecbs) if x.get("status") == "ok"))
    comparison_eecbs_configs("eecbs_small", pairs, args.eecbs,
                             "results/eecbs.csv + "
                             "results/calibration_Nmax2000.csv")

    # ---- the two scenario families
    even_rows = load_rows(args.scen_even)
    if even_rows:
        scen_family(main_rows, even_rows)

    figures(main_rows)
    verdict_rows(checks)

    check_contains()
    check_against_tables()
    return write(args.out, COLS, OUT)


if __name__ == "__main__":
    main()
