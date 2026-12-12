#!/usr/bin/env python3
"""Write tables/*.csv: one file per float in section 6, columns it needs only.

Each writer takes whatever inputs exist and produces its file regardless.  An
experiment that has not run yields a file with its header and a single row
saying so, rather than no file: a missing table is invisible in a build, and a
table that says "not run" is not.

TWO POPULATIONS, NAMED EVERYWHERE.  Section 6 requires that quantities needing
only the dual side (L - SIC, the pair counts) be reported over the FULL
instance set, an incomplete instance contributing the value reached at the cap,
which stays valid; and that quantities needing both sides (rho_hat, c) be
reported over the subset where BOTH finished.  Every aggregate below therefore
carries the count it was taken over, and the two counts are separate columns.

Aggregates are medians with interquartile ranges, because the distributions are
skewed.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import ROOT, load_rows  # noqa: E402
from scripts._wall import primal_wall  # noqa: E402

PRIMAL_CSV = os.path.join(ROOT, "results", "main.primal.csv")

TABLES = os.path.join(ROOT, "tables")


def num(row, col):
    v = row.get(col)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def iqr(vals):
    """(q1, q3); with fewer than four points the range is the honest answer."""
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return (None, None)
    if len(vals) < 4:
        return (vals[0], vals[-1])
    q = statistics.quantiles(vals, n=4, method="inclusive")
    return (q[0], q[2])


def r(v, p=4):
    """Round for a table cell, without letting parity choose the direction.

    Python's `round` is HALF TO EVEN, so `round(10388.5)` is 10388 while
    `round(10389.5)` is 10390: which way a midpoint goes depends on the parity
    of the integer part.  A median over an even number of instances lands on a
    midpoint whenever the two middle values differ by an odd amount, which for
    a population of ten or thirty is the ordinary case rather than a rare one.
    Examples are the candidate-set medians 9213.5 and 57523.5 and a long-budget
    cell of 10388.5; rounding them to integers would misstate the median.

    AT p = 0 THE HALF IS KEPT, because the quantity is integer-valued and the
    half is a real feature of the median.  Neither neighbor is the value.

    AT p > 0 NOTHING CHANGES, and the limit is deliberate.  A "midpoint" at
    the fourth or sixth decimal is almost always an artifact of binary floating
    point rather than a property of the data -- 0.0016165 is held as
    0.00161649999999999996 -- so a test for one fires on representation noise.
    Rounding those from the shortest repr instead would move 47 further cells,
    22 of them in a column the text never prints past three decimals, so the
    rule is confined to the cells where a midpoint occurs.
    """
    if v is None:
        return ""
    v = float(v)
    if p == 0:
        scaled = abs(v)
        if abs(scaled - int(scaled) - 0.5) < 1e-9:
            return round(v, 1)
    return round(v, p)


def write(path, cols, rows, note=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        if not rows and note:
            w.writerow({cols[0]: note})
        for row in rows:
            w.writerow({c: row.get(c, "") for c in cols})
    print(f"  {os.path.relpath(path, ROOT):32s} {len(rows):4d} rows"
          + ("" if rows else f"  [{note}]"))
    return path


# ---------------------------------------------------------------- table 2

MAIN_COLS = [
    "map", "k", "c", "c_q1", "c_q3", "SIC", "L_minus_SIC", "U_minus_SIC",
    "rho_hat", "rho_hat_q1", "rho_hat_q3", "ceiling", "gap_over_L",
    "n_candidate_pairs", "n_evaluated", "frac_node_limit",
    "seconds_dual", "seconds_primal", "seconds_primal_sum", "seconds_ratio",
    "n_instances", "n_dual_ok", "n_both_ok", "n_defined", "compl_dual",
    "compl_primal", "node_limit", "dt", "dx", "sigma", "note",
]



def table_main(main_csv, path):
    rows = load_rows(main_csv)
    if not rows:
        return write(path, MAIN_COLS, [], "E2 has not run")
    per = collections.defaultdict(list)
    for x in rows:
        per[(x["map"], int(float(x["k"])))].append(x)

    out = []
    for (m, k), g in per.items():
        dual_ok = [x for x in g if x.get("status_dual") == "ok"]
        both = [x for x in dual_ok if x.get("status_primal") == "ok"]
        # dual-only quantities: the FULL set, capped instances included
        # `or 0` is NOT used: it turns a missing L into a silent 0 - SIC and
        # makes the count below say a value was there when it was not.  The
        # count below proves that no dual_ok row lacks either column.
        lsic = [num(x, "L") - num(x, "SIC") for x in dual_ok
                if num(x, "L") is not None and num(x, "SIC") is not None]
        cand = [num(x, "n_candidate_pairs") for x in dual_ok]
        ev = [num(x, "n_evaluated") for x in dual_ok]
        hit = [(num(x, "n_hit_node_limit") or 0) / (num(x, "n_evaluated") or 1)
               for x in dual_ok]
        sd = [num(x, "seconds_dual") for x in dual_ok]
        # both-sides quantities: only where both finished
        cs = [num(x, "c") for x in both]
        rh = [num(x, "rho_hat") for x in both]
        ce = [num(x, "ceiling_pairs") for x in both]
        gl = [num(x, "gap_over_L") for x in both]
        usic = [num(x, "U") - num(x, "SIC") for x in both
                if num(x, "U") is not None and num(x, "SIC") is not None]
        # `seconds_primal` on the assembled row is the SUM of the two solvers'
        # elapsed times (primal.py keeps it that way).  The
        # two solvers run CONCURRENTLY, so the sum is 300 s while the side's
        # elapsed time is 150 s.  Section 6 calls this column "the elapsed time
        # consumed by each side", so it must be the WALL clock, which lives on
        # the per-seed rows as `seconds_total` and is joined here.
        sp = [num(x, "seconds_primal") for x in both]
        wall = [w for x in both
                for w in [primal_wall(x, PRIMAL_CSV)] if w is not None]
        # `seconds_ratio` PER INSTANCE.  A ratio of med(seconds_dual over dual_ok)
        # to med(wall over both) would divide two medians taken over DIFFERENT
        # populations, which the header of this file says must never be mixed in
        # one number.  A per-instance ratio is defined exactly where both sides
        # finished, which is `both`.
        ratios = [sd / w for x in both
                  for sd in [num(x, "seconds_dual")]
                  for w in [primal_wall(x, PRIMAL_CSV)]
                  if sd is not None and w]
        c_lo, c_hi = iqr(cs)
        r_lo, r_hi = iqr(rh)
        msd, msp, mw = med(sd), med(sp), med(wall)
        # WHAT EACH COLUMN'S MEDIAN WAS ACTUALLY TAKEN OVER.  `n_dual_ok` and
        # `n_both_ok` name the two populations, but a column can be undefined
        # on an instance INSIDE its population and `med` drops it silently.
        # Measured: `rho_hat` and `ceiling` are undefined where U = SIC (no
        # delay to recover; `rho_hat_undefined` is 1 on those rows), which
        # happens on 6 instances across three configurations -- empty-32-32
        # k=61 (8 of 10), random-32-32-20 k=16 (7 of 10), room-32-32-4 k=14
        # (9 of 10).  This table reported n_both_ok = 10 on all three while
        # its rho_hat cell is a median over fewer instances than the
        # configuration holds, and `tables/factorization.csv` must report the
        # same counts as this table.  `n_defined`
        # is rho_hat's own count, and `note` names every other column whose
        # count differs from its population, the construction
        # `table_factorization` already uses.
        pop = [("L_minus_SIC", lsic, dual_ok), ("n_candidate_pairs", cand, dual_ok),
               ("n_evaluated", ev, dual_ok), ("frac_node_limit", hit, dual_ok),
               ("seconds_dual", sd, dual_ok), ("c", cs, both),
               ("rho_hat", rh, both), ("ceiling", ce, both),
               ("gap_over_L", gl, both), ("U_minus_SIC", usic, both),
               ("seconds_primal", wall, both), ("seconds_primal_sum", sp, both),
               ("seconds_ratio", ratios, both)]
        short = "; ".join(
            f"{nm} n={sum(1 for v in vs if v is not None)}"
            for nm, vs, pp in pop
            if sum(1 for v in vs if v is not None) != len(pp))
        out.append({
            "map": m, "k": k,
            # The parameters this row was produced under.  config_hash covers
            # the whole job, so a resume at a different --node-limit does not
            # replace a row, it ADDS one: assemble keys on the hash, both
            # survive, and this median would then be taken across two node
            # limits without saying so.  MIXED: makes it visible and
            # assert_single_population in 35_make_latex refuses to emit.
            **{c: (lambda vs: vs[0] if len(vs) == 1 else "MIXED:" + "/".join(vs))(
                sorted({str(x.get(c, "")) for x in g if x.get(c) not in (None, "")}))
               for c in ("node_limit", "dt", "dx", "sigma")},
            "c": r(med(cs), 6), "c_q1": r(c_lo, 6), "c_q3": r(c_hi, 6),
            "SIC": r(med([num(x, "SIC") for x in dual_ok]), 1),
            "L_minus_SIC": r(med(lsic), 1),
            "U_minus_SIC": r(med(usic), 1),
            "rho_hat": r(med(rh)), "rho_hat_q1": r(r_lo), "rho_hat_q3": r(r_hi),
            "ceiling": r(med(ce), 3), "gap_over_L": r(med(gl), 6),
            "n_candidate_pairs": r(med(cand), 0),
            "n_evaluated": r(med(ev), 0),
            "frac_node_limit": r(med(hit), 6),
            "seconds_dual": r(msd, 1),
            "seconds_primal": r(mw, 1),          # WALL, what Section 6 names
            "seconds_primal_sum": r(msp, 1),     # the two solvers added up
            "seconds_ratio": r(med(ratios), 3),
            "n_instances": len(g), "n_dual_ok": len(dual_ok),
            "n_both_ok": len(both),
            "n_defined": sum(1 for v in rh if v is not None),
            "compl_dual": r(len(dual_ok) / len(g), 3),
            "compl_primal": r(len(both) / len(g), 3),
            "note": short,
        })
    out.sort(key=lambda x: (float(x["c"]) if x["c"] != "" else float("inf")))
    return write(path, MAIN_COLS, out)


# ---------------------------------------------------------------- table 3

CALIB_COLS = ["map", "k", "node_limit", "n_closed", "n_attempted",
              "n_with_delay", "rho_hat", "rho", "understatement",
              "n_excluded_D0", "opt_time", "primal_budget", "note"]


def table_calibration(calib_csv, path):
    rows = load_rows(calib_csv)
    if not rows:
        return write(path, CALIB_COLS, [], "E4 has not run")
    per = collections.defaultdict(list)
    for x in rows:
        per[(x["map"], int(float(x["k"])))].append(x)
    out = []
    for (m, k), g in per.items():
        closed = [x for x in g if str(x.get("opt_solved")) == "1"]
        # D(I) = C* - SIC.  An instance with no delay has nothing to recover,
        # so rho is undefined there; those are counted, not averaged.
        with_delay, no_delay = [], 0
        for x in closed:
            cs, sic = num(x, "C_star"), num(x, "SIC")
            if cs is None or sic is None:
                continue
            (with_delay.append(x) if cs - sic > 0 else None)
            if cs - sic <= 0:
                no_delay += 1
        lt, nt = num(g[0], "lacam_time"), num(g[0], "lns_time")
        # N_max is the parameter that separates this population from the
        # superseded one; two node limits in one cell would be a pooled cell,
        # which is the error this column exists to make visible.
        nls = sorted({str(x.get("node_limit", "")) for x in g})
        # THE THREE COLUMNS ARE NOT ALWAYS OVER THE SAME INSTANCES.  All three
        # are medianed over `with_delay`, but `understatement` is rho/rho_hat
        # and `pairdual/calibration.py` leaves it blank where rho_hat is 0, so
        # its median can be over fewer instances than the two it is the ratio
        # of.  Measured on 5 of the 42 configurations -- empty-32-32 k=20
        # (1 of 1 -> 0), maze-32-32-2 k=10 and warehouse k=30 (3 -> 2),
        # warehouse k=40 and k=60 (5 -> 4).  `n_with_delay` is the population
        # and `note` names any column taken over less than it.
        vals = {c: [num(x, c) for x in with_delay]
                for c in ("rho_hat", "rho", "understatement")}
        short = "; ".join(f"{c} n={sum(1 for v in vs if v is not None)}"
                          for c, vs in vals.items()
                          if sum(1 for v in vs if v is not None) != len(with_delay))
        out.append({
            "map": m, "k": k,
            "node_limit": nls[0] if len(nls) == 1 else "MIXED:" + "/".join(nls),
            "n_closed": len(closed), "n_attempted": len(g),
            "n_with_delay": len(with_delay),
            "rho_hat": r(med(vals["rho_hat"])),
            "rho": r(med(vals["rho"])),
            "understatement": r(med(vals["understatement"]), 3),
            "n_excluded_D0": no_delay,
            "note": short,
            "opt_time": r(num(g[0], "opt_time"), 0),
            "primal_budget": r((lt or 0) + (nt or 0), 0),
        })
    out.sort(key=lambda x: (x["map"], x["k"]))
    return write(path, CALIB_COLS, out)


# ---------------------------------------------------------------- table 4

BASE_COLS = ["map", "k", "n_instances", "n_eecbs_ok", "n_L_instances",
             "n_shared", "SIC", "eecbs_lb", "bcp_root",
             "bcp_status", "this_paper_L", "L_source", "SIC_agreement",
             "eecbs_status"]


def table_baselines(eecbs_csv, main_csv, path, calib_csv=None):
    rows = load_rows(eecbs_csv)
    if not rows:
        return write(path, BASE_COLS, [], "E7 has not run. BCP's root bound "
                                         "IS measured -- see results/"
                                         "bcp_probe.csv -- but is "
                                         "reported per instance in "
                                         "Section 6, not pooled here")
    # WHERE `this_paper_L` COMES FROM.  Joining it to
    # `main.csv` on (map, k) alone would be wrong.  E7 runs on the SMALL instances where EECBS
    # terminates -- k in {10,20,30,40,60,80,120} on six maps, the same 42 cells
    # as the calibration population -- and E2 runs on agent counts chosen from
    # congestion, which are different numbers.  Of E7's 42 cells, all 42 are in
    # calibration_Nmax2000.csv and 1 is in main.csv, so such a join would leave
    # the "this paper" column empty on 41 of 42 rows.  A baselines table with
    # the method's own bound missing is the one row a reader checks first.
    #
    # The L source is therefore the calibration population, which holds those
    # cells at Section 4's N_max, with main.csv as a fallback for any cell the
    # calibration file lacks.  Every row records WHICH source it used, so the
    # two populations are never silently mixed, and a cell with no L anywhere
    # says so instead of coming out blank.
    if calib_csv is None:
        calib_csv = os.path.join(ROOT, "results", "calibration_Nmax2000.csv")
    probe = collections.defaultdict(list)
    for x in load_rows(os.path.join(ROOT, "results", "bcp_probe.csv")):
        try:
            probe[(x["map"], int(float(x["k"])))].append(x)
        except (KeyError, ValueError):
            pass
    calib = collections.defaultdict(list)
    for x in load_rows(calib_csv):
        if x.get("status") in (None, "", "ok") and x.get("L") not in (None, ""):
            calib[(x["map"], int(float(x["k"])))].append(x)
    main = collections.defaultdict(list)
    for x in load_rows(main_csv):
        if x.get("status_dual") == "ok":
            main[(x["map"], int(float(x["k"])))].append(x)
    per = collections.defaultdict(list)
    for x in rows:
        per[(x["map"], int(float(x["k"])))].append(x)
    out = []
    for (m, k), g in sorted(per.items()):
        ok = [x for x in g if x.get("status") == "ok"]
        cg, mg = calib.get((m, k), []), main.get((m, k), [])
        bg = probe.get((m, k), [])
        src = ("calibration" if cg else ("main (E2)" if mg else "NONE"))
        lg = cg or mg
        # THE COMPARISON POPULATION IS THE INTERSECTION.  This table exists to
        # put EECBS's bound beside this method's, and a comparison is only a
        # measurement if both sides were measured under the same conditions.
        # A median of `eecbs_lb` over every scenario EECBS closed, against a
        # median of `this_paper_L` over every scenario the L source holds,
        # would compare different scenarios.  Measured: on `den312d`
        # k=120 EECBS closed scenarios 1-5 while `calibration_Nmax2000.csv`
        # carries no usable L for scenario 2, so the row compared a median
        # over five instances (6316) against a median over four (6336).  Over
        # the four both measured, EECBS reads 6302.  The 20-unit gap a reader
        # would take off that row is 34 units, and the difference is the
        # population, not the bounds.
        #
        # Both bound columns and the SIC they are read against are therefore
        # medians over the scenarios on which BOTH sides have a usable value.
        # `n_shared` IS that population; `n_eecbs_ok` and `n_L_instances` say
        # what each side had before the intersection, so a restriction is
        # never silent.  One configuration of 42 is affected today.
        #
        # the same (map, k) in two files is only the same instance if SIC
        # agrees; if it does not, the two are different populations under one
        # key and their L must not be reported against this SIC.
        #
        # PER INSTANCE, NOT PER MEDIAN.  This compared med(SIC over the EECBS
        # rows) against med(SIC over the L rows) -- two medians over two
        # populations that need not hold the same scenarios, so the answer
        # described no instance in either direction.  Measured on `den312d`
        # k=120: the EECBS file holds scenarios 1-5 and the calibration file
        # holds 1,3,4,5, and on all FOUR scenarios both files carry the same
        # SIC to the unit.  The medians are 6310 and 6295 because they are
        # taken over different sets, so the column read `NO (6295 vs 6310)`
        # and a review carried that as a
        # measured disagreement between the two files.  There is none.  A
        # median can also hide a real disagreement the other way, by
        # coinciding over sets that differ instance by instance.
        #
        # The join is on the scenario, and the counts of both populations and
        # of their intersection are columns, so the row says what its two
        # bound columns are medians over.
        def _by_scen(rs, need):
            """{scenario: row} over the rows carrying a usable `need` and SIC."""
            d = {}
            for y in rs:
                try:
                    s = str(int(float(y["scenario"])))
                except (KeyError, TypeError, ValueError):
                    continue
                if num(y, need) is not None and num(y, "SIC") is not None:
                    d[s] = y
            return d

        e_by, l_by = _by_scen(ok, "eecbs_lb"), _by_scen(lg, "L")
        shared = sorted(set(e_by) & set(l_by))
        e_sic = {s: num(y, "SIC") for s, y in e_by.items()}
        l_sic = {s: num(y, "SIC") for s, y in l_by.items()}
        # THE COMPARISON COLUMNS, AND NOTHING ELSE, OVER THE INTERSECTION
        cmp_e = [e_by[s] for s in shared]
        cmp_l = [l_by[s] for s in shared]
        sic_med = med([num(y, "SIC") for y in cmp_e])
        mism = [s for s in shared if abs(e_sic[s] - l_sic[s]) > 1e-6]
        if not shared:
            agree = ("no scenario carries both bounds; no comparison "
                     f"(EECBS {len(e_by)}, {src} {len(l_by)})")
        elif mism:
            s0 = mism[0]
            agree = (f"NO on {len(mism)}/{len(shared)} scenarios "
                     f"(scen {s0}: {l_sic[s0]:g} vs {e_sic[s0]:g})")
        else:
            agree = f"yes on {len(shared)}/{len(shared)} scenarios"
        if lg and set(e_sic) != set(l_sic):
            agree += (f"; both columns restricted to the {len(shared)} shared "
                      f"(EECBS had {len(e_sic)}, {src} {len(l_sic)})")
        out.append({
            "map": m, "k": k, "n_instances": len(g),
            # the two sides' USABLE counts -- scenarios carrying the value the
            # column needs -- before the intersection; `eecbs_status` carries
            # the raw status tally separately
            "n_eecbs_ok": len(e_by), "n_L_instances": len(l_by),
            # `n_shared` IS the population `SIC`, `eecbs_lb` and
            # `this_paper_L` are medians over.  It is not a diagnostic.
            "n_shared": len(shared),
            "SIC": r(sic_med, 1),
            "eecbs_lb": r(med([num(y, "eecbs_lb") for y in cmp_e]), 1),
            # BCP needs a Gurobi license and is probed on a few instances only
            # (results/bcp_probe.csv).  A cell it was run on
            # carries its dual bound; a cell it was not run on says so, which
            # is not the same thing as "not evaluated" and must not read as it.
            # BCP is NOT aggregated into this cell.  A cell here averages over
            # the scenarios of one (map, k); the probe
            # ran one or two scenarios per cell, and
            # scenarios of the same cell have different SIC -- room-32-32-4 at
            # k=30 has SIC 659 on scenario 3 and 928 on scenario 4.  A median
            # BCP dual across them is a median over different instances and
            # means nothing.  The probe is reported per instance in Section 6
            # and in results/bcp_probe.csv.
            "bcp_root": ("measured per instance, see results/bcp_probe.csv"
                         if bg else "not run on this cell"),
            "bcp_status": (f"{len(bg)} instance(s) probed" if bg else ""),
            "this_paper_L": (r(med([num(y, "L") for y in cmp_l]), 1) if shared
                             else "no L on any scenario EECBS closed"),
            "L_source": src,
            "SIC_agreement": agree,
            "eecbs_status": ";".join(
                f"{s}={n}" for s, n in sorted(collections.Counter(
                    x.get("status") for x in g).items())),
        })
    return write(path, BASE_COLS, out)


# ---------------------------------------------------------------- table 5

# TWO DELTA COLUMNS, BECAUSE THEY ARE TWO STATISTICS.  `delta_vs_default` is
# the difference of the two MEDIANS this table prints -- this row's
# `L_minus_SIC` minus the default row's -- so a reader can reconcile it against
# the two cells above it.  `delta_paired` is the MEDIAN OF THE PER-INSTANCE
# DIFFERENCES, which is what "did this setting change the bound" asks, and it
# is well defined because every setting is measured on the SAME thirty
# instances as the default.  A difference of medians is not a median of
# differences and they disagree here on three rows of twelve: N_max=500 reads
# -1.0 against a paired 0.0 (fourteen instances fall, sixteen do not move, none
# rise), N_max=8000 reads +2.0 against a paired +1.0, and beta_2 alone reads
# -244.5 against a paired -277.5.  Both are reported, under separate names.
ABL_COLS = ["group", "setting", "is_default", "n_instances",
            "L_minus_SIC", "L_minus_SIC_q1", "L_minus_SIC_q3",
            "rho_hat", "rho_hat_q1", "rho_hat_q3", "delta_vs_default",
            "delta_paired", "n_paired", "note"]
# these must track 26_run_ablation.py's DEFAULTS: `sel(**DEF)` below
# selects the default rows by equality, so a mismatch empties the table.
# sigma = 2 is "no cluster phase" (beta_3 is not part of the method).
DEF = dict(dt=8, dx=4, node_limit=2000, sigma=2)


def _u_lookup(main_csv):
    """U per (map, k, scenario) from E2; the ablations vary only the dual."""
    lut = {}
    for x in load_rows(main_csv):
        if x.get("status_primal") == "ok" and num(x, "U") is not None:
            lut[(x["map"], int(float(x["k"])), int(float(x["scenario"])))] = (
                num(x, "U"), num(x, "SIC"))
    return lut


def _inst(x):
    """The instance a row describes; the key a paired difference joins on."""
    return (x["map"], int(float(x["k"])), int(float(x["scenario"])))


def _paired(vals, base_map):
    """Median of the PER-INSTANCE differences against the default's values.

    `vals` and `base_map` are {instance: L - SIC}.  Returns (median, n) over
    the instances both hold; a difference is only defined where the same
    instance was measured under both settings.
    """
    if not base_map:
        return None, 0
    d = [vals[q] - base_map[q] for q in vals if q in base_map]
    return (med(d), len(d))


def _agg(rows, lut, col="L", component=False):
    """(L - SIC values, rho_hat values, {instance: L - SIC}).

    `component` says the column already IS an L - SIC quantity: beta_1 is lam
    and beta_2 is beta2, and L = SIC + max(beta_1, beta_2), so a component's
    contribution to L - SIC is the component itself.  Subtracting SIC from it
    as though it were L would be nonsense.
    """
    lsic, rh, keyed = [], [], {}
    for x in rows:
        v, sic = num(x, col), num(x, "SIC")
        if v is None or sic is None:
            continue
        val = v if component else v - sic
        lsic.append(val)
        keyed[_inst(x)] = val
        got = lut.get((x["map"], int(float(x["k"])), int(float(x["scenario"]))))
        if got:
            U, usic = got
            gap = U - (usic if usic is not None else sic)
            if gap > 0:
                rh.append(val / gap)
    return lsic, rh, keyed


def _row(group, setting, rows, lut, is_default=False, note="", lam_col="L",
         base=None, component=False, base_map=None):
    lsic, rh, keyed = _agg(rows, lut, lam_col, component)
    lo, hi = iqr(lsic)
    rlo, rhi = iqr(rh)
    m = med(lsic)
    pd, npd = _paired(keyed, base_map)
    return {
        "group": group, "setting": setting,
        "is_default": "yes" if is_default else "",
        "n_instances": len(rows),
        "L_minus_SIC": r(m, 1), "L_minus_SIC_q1": r(lo, 1), "L_minus_SIC_q3": r(hi, 1),
        "rho_hat": r(med(rh)), "rho_hat_q1": r(rlo), "rho_hat_q3": r(rhi),
        "delta_vs_default": r(m - base, 1) if (m is not None and base is not None) else "",
        "delta_paired": r(pd, 1), "n_paired": npd or "",
        "note": note,
    }


def table_ablation(abl_csv, main_csv, budget_csv, path):
    rows = [x for x in load_rows(abl_csv) if x.get("status") == "ok"]
    lut = _u_lookup(main_csv)
    out = []
    if not rows:
        out.append({"group": "filter", "setting": "", "note": "E6 has not run"})
        out.append({"group": "node_limit", "setting": "", "note": "E6 has not run"})
        out.append({"group": "cover", "setting": "", "note": "E6 has not run"})
        out.append({"group": "components", "setting": "beta_1 (pairwise cover)",
                    "note": "E6 has not run"})
        out.append({"group": "components", "setting": "beta_2 (cardinal cover)",
                    "note": "E6 has not run"})
    else:
        def sel(**kw):
            return [x for x in rows
                    if all(int(float(x[c])) == v for c, v in kw.items())]

        default = sel(**DEF)
        _dl, _dr, base_map = _agg(default, lut)
        base_lsic = med(_dl)

        for dt, dx in ((4, 2), (8, 4), (16, 8)):
            g = sel(dt=dt, dx=dx, node_limit=DEF["node_limit"], sigma=DEF["sigma"])
            if g:
                out.append(_row("filter", f"dt={dt}, dx={dx}", g, lut,
                                is_default=(dt, dx) == (DEF["dt"], DEF["dx"]),
                                note="no change is the expected result and is "
                                     "the evidence the pair set is complete",
                                base=base_lsic, base_map=base_map))
        for n in (500, 2000, 8000, 10000):
            g = sel(dt=DEF["dt"], dx=DEF["dx"], node_limit=n, sigma=DEF["sigma"])
            if g:
                out.append(_row("node_limit", f"N_max={n}", g, lut,
                                is_default=n == DEF["node_limit"],
                                base=base_lsic, base_map=base_map))
        # the cover variants come from the default rows: a cover is a function
        # of the edge set, so all three are read off one dual pass
        for col, label in (("cover_matching", "matching alone"),
                           ("cover_bnb", "branch and bound alone"),
                           ("cover_max", "maximum of the two")):
            g = [x for x in default if x.get(col) not in (None, "")]
            if not g:
                continue
            lsic = [num(x, col) for x in g]
            keyed = {_inst(x): num(x, col) for x in g
                     if num(x, col) is not None}
            rh = []
            for x in g:
                got = lut.get((x["map"], int(float(x["k"])),
                               int(float(x["scenario"]))))
                v = num(x, col)
                if got and v is not None:
                    U, sic = got
                    if U - sic > 0:
                        rh.append(v / (U - sic))
            lo, hi = iqr(lsic)
            rlo, rhi = iqr(rh)
            cpd, cnp = _paired(keyed, base_map)
            out.append({
                "group": "cover", "setting": label,
                "is_default": "yes" if col == "cover_max" else "",
                "n_instances": len(g),
                "L_minus_SIC": r(med(lsic), 1),
                "L_minus_SIC_q1": r(lo, 1), "L_minus_SIC_q3": r(hi, 1),
                "rho_hat": r(med(rh)), "rho_hat_q1": r(rlo), "rho_hat_q3": r(rhi),
                "delta_vs_default": r(med(lsic) - base_lsic, 1)
                if (med(lsic) is not None and base_lsic is not None) else "",
                "delta_paired": r(cpd, 1), "n_paired": cnp or "",
                "note": "lambda_match and lambda_bnb are beta_1's two parts",
            })
        # components: beta_1 is lam and beta_2 is beta2, and the bound uses
        # their maximum.  beta_3 is not part of the method's bound,
        # so the group compares two components and their maximum.  Both are
        # recorded: 26_run_ablation.py's FIELDS carries `beta2`, `beta2_method`,
        # `n_cardinal_pairs` and `binding`.
        # A component is measured at the DEFAULT filter and node limit.  Pooling
        # it across the filter and node-limit variants would average settings
        # the ablation exists to separate.
        for col, label in (("lam", "beta_1 alone (pairwise cover)"),
                           ("beta2", "beta_2 alone (cardinal cover)")):
            g = [x for x in default if x.get(col) not in (None, "")]
            if not g:
                out.append({"group": "components", "setting": label,
                            "note": f"no row carries a `{col}` value"})
                continue
            out.append(_row("components", label, g, lut, base=base_lsic,
                            lam_col=col, component=True, base_map=base_map))
        if default:
            out.append(_row("components", "beta_1 and beta_2 jointly", default,
                            lut, base=base_lsic, is_default=True,
                            base_map=base_map,
                            note="L = SIC + max(beta_1, beta_2), never their sum"))

    brows = load_rows(budget_csv)
    if not brows:
        out.append({"group": "primal_budget", "setting": "",
                    "note": "E3 has not run"})
    else:
        per = collections.defaultdict(list)
        for x in brows:
            # the joined file has no `status` column -- it is one assembled row
            # per (map, k, scenario, budget) and only successful runs reach it
            if (x.get("status") or "ok") == "ok":
                per[num(x, "primal_budget") or num(x, "budget")].append(x)
        for b in sorted(per):
            g = per[b]
            rh = [num(x, "rho_hat") for x in g]
            # not `or 0`: a missing L would become a silent 0 - SIC and be
            # counted as a measurement.  Both columns are full on all 18 rows
            # of every budget; the counts below say so instead of assuming
            # it, and `note` names either column if it ever falls short.
            lsic = [num(x, "L") - num(x, "SIC") for x in g
                    if num(x, "L") is not None and num(x, "SIC") is not None]
            lo, hi = iqr(lsic)
            rlo, rhi = iqr(rh)
            bshort = "; ".join(
                f"{nm} n={c}" for nm, c in
                (("L_minus_SIC", len(lsic)),
                 ("rho_hat", sum(1 for v in rh if v is not None)))
                if c != len(g))
            out.append({
                # ELAPSED, not the stored sum.  `primal_budget` adds the two
                # concurrent solvers' limits, and every budget the text quotes
                # is an elapsed time, so the protocol's default is 150 s
                # and appears in the file as 300.
                "group": "primal_budget", "setting": f"{b / 2:.0f}s",
                "is_default": "yes" if b == 300 else "",
                "n_instances": len(g),
                "L_minus_SIC": r(med(lsic), 1),
                "L_minus_SIC_q1": r(lo, 1), "L_minus_SIC_q3": r(hi, 1),
                "rho_hat": r(med(rh)), "rho_hat_q1": r(rlo), "rho_hat_q3": r(rhi),
                "note": ("L is unchanged by the primal budget; only U moves"
                         + ("; " + bshort if bshort else "")),
            })
    return write(path, ABL_COLS, out)


# ---------------------------------------------------------- appendix tables
# Supplementary tables.  Each writes its header and a single
# "did not run" row when its source is absent, exactly as the main tables do.

FILTERCURVE_COLS = ["setting", "is_default", "n_candidate_pairs",
                    "n_positive_delta", "L_minus_SIC", "L_minus_SIC_q1",
                    "L_minus_SIC_q3", "note"]


def table_filtercurve(abl_csv, path):
    rs = [r for r in load_rows(abl_csv) if r.get("group") == "filter"]
    if not rs:
        return write(path, FILTERCURVE_COLS, [],
                     "the filter-width loss curve did not run")
    per = collections.defaultdict(list)
    # `x`, NOT `r`: `r` is this module's rounding helper, and a `for r in ...`
    # at function scope rebinds it for the rest of the call.  The comprehension
    # above is safe -- Python 3 gives comprehensions their own scope -- but this
    # loop is not, and `r(...)` below raised "'dict' object is not callable"
    # the first time the filter curve had rows to build from.
    for x in rs:
        per[x["setting"]].append(x)
    out = []
    for setting, g in sorted(per.items(),
                             key=lambda kv: num(kv[1][0], "dt") or 0):
        lsic = [(num(x, "L") or 0) - (num(x, "SIC") or 0) for x in g
                if x.get("L") and x.get("SIC")]
        lo, hi = iqr(lsic)
        out.append({
            "setting": setting,
            "is_default": "yes" if (num(g[0], "dt") == 8
                                    and num(g[0], "dx") == 4) else "",
            "n_candidate_pairs": r(med([num(x, "n_candidate_pairs") for x in g]), 0),
            "n_positive_delta": r(med([num(x, "n_positive_delta") for x in g]), 0),
            "L_minus_SIC": r(med(lsic), 1),
            "L_minus_SIC_q1": r(lo, 1), "L_minus_SIC_q3": r(hi, 1),
            "note": "",
        })
    return write(path, FILTERCURVE_COLS, out)


LONGBUDGET_COLS = ["map", "k", "setting", "n_instances", "U_minus_SIC",
                   "rho_hat", "gamma", "note"]


def table_longbudget(budget_csv, path):
    # Uses the joined file: `budget_long.csv` is primal-only (U, no L, no
    # `status`), so `rho_hat` and `gamma` can only be computed from the join.
    rs = [x for x in load_rows(budget_csv) if (x.get("status") or "ok") == "ok"]
    if not rs:
        return write(path, LONGBUDGET_COLS, [],
                     "the long-budget study did not run")
    per = collections.defaultdict(list)
    for x in rs:
        b = (num(x, "primal_budget")
             or (num(x, "lacam_time") or 0) + (num(x, "lns_time") or 0))
        # keyed on k as well as the map.  The trio is one configuration per
        # map today, so grouping on the map alone happens to be safe -- but it
        # is safe by coincidence, and if two configurations of one map ever
        # entered this study the rows would be pooled across agent counts
        # without saying so.
        per[(x["map"], int(float(x["k"])), int(b))].append(x)
    out = []
    for (m, k, b), g in sorted(per.items()):
        # PER INSTANCE FIRST, MEDIAN AFTERWARDS.  Every column here is a
        # FUNCTION OF SEVERAL COLUMNS OF ONE ROW, and taking the
        # median of each of the three inputs SEPARATELY and applying the
        # function to the three medians is wrong.  A median of a difference is not a difference of
        # medians and a median of a ratio is not a ratio of medians: with an
        # odd count the three medians can come off three DIFFERENT instances,
        # so the cell describes none of them.  Measured on `den312d` k=636 at
        # 600 s: median U = 57032 is scenario 1's and median SIC = 33947 is
        # scenario 3's, so the cell would read 23085 -- a number no instance has.
        # The three per-instance values are 23493, 25386 and 20321 and their
        # median is 23493.
        #
        # Separate medians also silently take each column over a DIFFERENT
        # subset when one of them is missing, because `med` drops None per
        # column.  Building the triples first makes the population one
        # population and `n_instances` reports its size.
        usic, rho, gam = [], [], []
        for x in g:
            sic, L, U = num(x, "SIC"), num(x, "L"), num(x, "U")
            if None in (sic, L, U):
                continue
            usic.append(U - sic)
            if U > sic:
                rho.append((L - sic) / (U - sic))
            if L:
                gam.append((U - L) / L)
        n = len(usic)
        short = "; ".join(f"{lab} n={len(v)}" for lab, v in
                          (("rho_hat", rho), ("gamma", gam)) if len(v) != n)
        out.append({
            "map": m, "k": k, "setting": f"{b / 2:.0f}s",   # elapsed
            "n_instances": n,
            "U_minus_SIC": r(med(usic), 0),
            "rho_hat": r(med(rho)),
            "gamma": r(med(gam), 4),
            "note": short,
        })
    return write(path, LONGBUDGET_COLS, out)


BINDING_COLS = ["band", "n", "cover", "beta2", "tied", "note"]


def table_binding(dual_csv, main_csv, path):
    rs = [r for r in load_rows(dual_csv) if r.get("status") == "ok"]
    if not rs:
        return write(path, BINDING_COLS, [], "E2 has not run")
    cong = {}
    for x in load_rows(main_csv):
        c = num(x, "c")
        if c is not None:
            cong[(x["map"], x["k"], x["scenario"])] = c
    # THE SAME BANDS THE PROSE USES: `fill_values`' O1 producer bands this
    # quantity at one percent, ten percent and one hundred per cent, and the
    # one percent is Section 6's informativeness line.  The band labels use
    # $e$, the observed relative excess named in Section 3.
    bands = [(0, .01, "$e < 0.01$"), (.01, .1, "$0.01 \\le e < 0.1$"),
             (.1, 1.0, "$0.1 \\le e < 1$"), (1.0, 1e9, "$e \\ge 1$")]
    out = []
    for lo, hi, lab in bands:
        g = [x for x in rs
             if lo <= cong.get((x["map"], x["k"], x["scenario"]), -1) < hi]
        if not g:
            continue
        cov = b2 = tie = 0
        for x in g:
            lam, be = num(x, "lam"), num(x, "beta2")
            if None in (lam, be):
                continue
            if be > lam:
                b2 += 1
            elif lam > be:
                cov += 1
            else:
                tie += 1
        out.append({"band": lab, "n": len(g), "cover": cov, "beta2": b2,
                    "tied": tie, "note": ""})
    if not out:
        return write(path, BINDING_COLS, [],
                     "no dual row could be joined to a congestion value")
    return write(path, BINDING_COLS, out)


DUALCOST_COLS = ["map", "n_free", "k", "seconds_dual", "seconds_mdd",
                 "mdd_bytes", "note"]


def table_dualcost(dual_csv, path):
    rs = [r for r in load_rows(dual_csv) if r.get("status") == "ok"]
    if not rs:
        return write(path, DUALCOST_COLS, [], "E2 has not run")
    per = collections.defaultdict(list)
    for x in rs:
        per[(x["map"], int(float(x["k"])))].append(x)
    out = []
    for (m, k), g in sorted(per.items()):
        out.append({
            "map": m, "n_free": r(med([num(x, "n_free") for x in g]), 0),
            "k": k,
            "seconds_dual": r(med([num(x, "seconds_dual") for x in g]), 1),
            "seconds_mdd": r(med([num(x, "seconds_mdd") for x in g]), 2),
            "mdd_bytes": r(med([num(x, "mdd_bytes") for x in g]), 0),
            "note": "",
        })
    return write(path, DUALCOST_COLS, out)


# ------------------------------------------------- table: the factorization
#
# rho_hat splits into two factors that answer different questions, and the
# whole point of reporting them side by side is that THEY ARE NOT
# INTERCHANGEABLE:
#
#   q_pair    = sum_delta_pairs / (U - SIC)     how much of the delay a PLAN
#                                               reveals is present in the
#                                               weighted pair set at all
#   eta_cover = (L - SIC) / sum_delta_pairs     how much of that weight the
#                                               COVER converts into bound
#
# q_pair contains U -- a plan cost, from a stochastic anytime solver under a
# wall-clock budget -- and eta_cover does not: it is a function of the instance
# and the dual parameters alone.  A row where q_pair is small and one where
# eta_cover is small are different diagnoses with different remedies, and a
# single "efficiency" number combining them would say neither.  There is
# deliberately no such column here, and none is to be added.
#
# The identity rho_hat = q_pair * eta_cover is exact by cancellation, which
# makes it the one check that catches a wrong join: sum_delta_pairs cancels, and
# it cancels only if the two files were joined on the same instance.
#
# IT HOLDS PER INSTANCE AND NOT ON THIS TABLE'S ROWS.  Every cell here is a
# MEDIAN, and a median of products is not a product of medians: on `den312d`
# k=636, median(q_pair) x median(eta_cover) = 0.0130 against
# median(rho_hat) = 0.0135.  Neither number is wrong.  A reader who multiplies
# two cells of one row and finds they miss the third has found that fact about
# medians and not an error in the table, which is why the assertion below is
# made instance by instance, before any aggregation, and never on the output.

FACT_COLS = ["map", "k", "n_instances", "n_defined", "c", "rho_hat", "q_pair",
             "eta_cover", "F_per_k", "sum_delta_pairs", "L_minus_SIC", "note"]


class FactorizationJoinError(SystemExit):
    """The two result files disagree about an instance.  Aborts the build."""


def table_factorization(main_csv, dual_csv, path):
    """tables/factorization.csv: the two factors of rho_hat, per configuration.

    THE IDENTITY IS PER INSTANCE AND NOT ACROSS A ROW.  `rho_hat` equals
    `q_pair * eta_cover` on every instance -- it is asserted below to 1e-9 --
    and each of the three is then medianed SEPARATELY over the configuration,
    so multiplying the two cells of a row does NOT give its `rho_hat` cell: a
    median of products is not a product of medians.  On `den312d` at k=636 the
    row reads rho_hat 0.0135 against q_pair * eta_cover = 0.1909 * 0.068 =
    0.0130, 3.9 percent apart.  Section 6 and the caption of
    Table~\\ref{tab:factorization} both say so; this docstring said "rho_hat =
    q_pair * eta_cover, per configuration", which is the claim the table does
    not support.

    Joins `results/main.csv` to `results/main.dual.csv` on (map, k, scenario).
    Every reported value is the MEDIAN over the instances of that configuration
    on which the quantity is defined -- each computed PER INSTANCE first, from
    the columns of one row -- and `n_defined` says how many that was; where a
    single column's count differs from it, `note` names the column and its own
    count rather than letting one number stand for five.

    Two assertions, both of which abort rather than warn.  `(L - SIC)` must
    equal the dual file's `lam` on every joined row -- it does not have to, a
    priori, since one is arithmetic on `main.csv` and the other is a column of a
    different file, and if they ever disagree the join or the composition has
    moved.  And `rho_hat` must equal `q_pair * eta_cover` to 1e-9.
    """
    mrows = [x for x in load_rows(main_csv) if x.get("status_dual") == "ok"]
    drows = [x for x in load_rows(dual_csv) if x.get("status") == "ok"]
    if not mrows or not drows:
        return write(path, FACT_COLS, [], "E2 has not run")
    dual = {(x["map"], str(int(float(x["k"]))), str(int(float(x["scenario"])))): x
            for x in drows}

    # RHO_HAT IS RECOMPUTED HERE AND NOT READ FROM THE COLUMN.  `24_run_main`
    # writes it as round(..., 6), so the stored value can sit up to 5e-7 from
    # the exact ratio -- five hundred times the 1e-9 the identity is asserted
    # at.  Comparing the product against the rounded column would fail on
    # rounding and say nothing about the join.  The stored column is checked
    # separately, at the tolerance its own rounding allows.
    per = collections.defaultdict(list)
    n_joined = n_ident = 0
    max_disc = 0.0
    max_stored_disc = 0.0
    for x in mrows:
        key = (x["map"], str(int(float(x["k"]))), str(int(float(x["scenario"]))))
        d = dual.get(key)
        if d is None:
            continue
        n_joined += 1
        sic, L = num(x, "SIC"), num(x, "L")
        U = num(x, "U")
        sdp = num(x, "sum_delta_pairs")
        npd = num(x, "n_positive_delta")
        k = float(int(float(x["k"])))
        lam = num(d, "lam")
        if None in (sic, L, lam):
            continue
        if abs((L - sic) - lam) > 1e-9:
            raise FactorizationJoinError(
                f"FACTORIZATION JOIN ERROR: {key} has L - SIC = {L - sic} but "
                f"the dual file's lam = {lam}. One of the two files is not "
                f"describing this instance, or the composition of L has "
                f"changed. Aborting before a table is built on it.")
        # the same cross-check on a second column, for the same reason
        dnpd = num(d, "n_positive_delta")
        if npd is not None and dnpd is not None and npd != dnpd:
            raise FactorizationJoinError(
                f"FACTORIZATION JOIN ERROR: {key} has n_positive_delta {npd} "
                f"in {os.path.basename(main_csv)} and {dnpd} in "
                f"{os.path.basename(dual_csv)}. Aborting.")

        gap = None if U is None else U - sic
        q = (sdp / gap) if (gap is not None and gap > 0 and sdp is not None) else None
        eta = ((L - sic) / sdp) if (sdp is not None and sdp > 0) else None
        rho = ((L - sic) / gap) if (gap is not None and gap > 0) else None
        fpk = (npd / k) if (npd is not None and k > 0) else None
        if None not in (q, eta, rho):
            n_ident += 1
            max_disc = max(max_disc, abs(rho - q * eta))
            stored = num(x, "rho_hat")
            if stored is not None:
                max_stored_disc = max(max_stored_disc, abs(rho - stored))
        per[(x["map"], int(float(x["k"])))].append(
            {"c": num(x, "c"), "rho_hat": rho, "q_pair": q, "eta_cover": eta,
             "F_per_k": fpk, "sum_delta_pairs": sdp, "L_minus_SIC": L - sic})

    if max_disc > 1e-9:
        raise FactorizationJoinError(
            f"FACTORIZATION IDENTITY VIOLATED: max |rho_hat - q_pair*eta_cover| "
            f"= {max_disc:.3e} over {n_ident} instances, above the 1e-9 the "
            f"cancellation guarantees. The join is wrong. Aborting.")
    print(f"  factorization: joined {n_joined} instances; identity "
          f"rho_hat == q_pair * eta_cover holds on {n_ident} of them, "
          f"max |discrepancy| {max_disc:.3e} (tolerance 1e-9); "
          f"recomputed vs stored rho_hat column max {max_stored_disc:.3e} "
          f"(the column is rounded to 6 dp)")

    out = []
    for (m, k), g in per.items():
        cols = ("c", "rho_hat", "q_pair", "eta_cover", "F_per_k",
                "sum_delta_pairs", "L_minus_SIC")
        cnt = {c: sum(1 for x in g if x[c] is not None) for c in cols}
        # `n_defined` is the count for the three both-sides quantities, which
        # need a plan; the note carries any column that differs from it, so one
        # number never stands for five.
        nd = cnt["q_pair"]
        diff = "; ".join(f"{c} n={cnt[c]}" for c in cols if cnt[c] != nd)
        out.append({
            "map": m, "k": k, "n_instances": len(g), "n_defined": nd,
            "c": r(med([x["c"] for x in g]), 6),
            "rho_hat": r(med([x["rho_hat"] for x in g])),
            "q_pair": r(med([x["q_pair"] for x in g])),
            "eta_cover": r(med([x["eta_cover"] for x in g])),
            "F_per_k": r(med([x["F_per_k"] for x in g])),
            "sum_delta_pairs": r(med([x["sum_delta_pairs"] for x in g]), 1),
            "L_minus_SIC": r(med([x["L_minus_SIC"] for x in g]), 1),
            "note": diff,
        })
    out.sort(key=lambda x: (float(x["c"]) if x["c"] != "" else float("inf")))
    return write(path, FACT_COLS, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", default=os.path.join(ROOT, "results", "main.csv"))
    # E4's population is calibration_Nmax2000.csv: Section 4 fixes N_max=2000
    # and `results/calibration.csv` holds the N_max = 10000 runs.  The default points
    # at the N_max = 2000 file so that Table 3 comes from the right population.
    ap.add_argument("--calibration",
                    default=os.path.join(ROOT, "results",
                                         "calibration_Nmax2000.csv"))
    ap.add_argument("--ablation",
                    default=os.path.join(ROOT, "results", "ablation.csv"))
    ap.add_argument("--budget",
                    default=os.path.join(ROOT, "results", "budget_e3.joined.csv"))
    ap.add_argument("--eecbs", default=os.path.join(ROOT, "results", "eecbs.csv"))
    ap.add_argument("--outdir", default=TABLES)
    args = ap.parse_args()

    print("33_make_tables:")
    table_main(args.main, os.path.join(args.outdir, "main.csv"))
    table_calibration(args.calibration, os.path.join(args.outdir, "calibration.csv"))
    table_baselines(args.eecbs, args.main,
                    os.path.join(args.outdir, "baselines.csv"), args.calibration)
    table_ablation(args.ablation, args.main, args.budget,
                   os.path.join(args.outdir, "ablation.csv"))
    dual = args.main.replace("main.csv", "main.dual.csv")
    table_filtercurve(os.path.join(ROOT, "results", "ablation_filtercurve.csv"),
                      os.path.join(args.outdir, "filtercurve.csv"))
    table_longbudget(os.path.join(ROOT, "results", "budget_long.joined.csv"),
                     os.path.join(args.outdir, "longbudget.csv"))
    table_binding(dual, args.main, os.path.join(args.outdir, "binding.csv"))
    table_dualcost(dual, os.path.join(args.outdir, "dualcost.csv"))
    table_factorization(args.main, dual,
                        os.path.join(args.outdir, "factorization.csv"))
    inst = os.path.join(args.outdir, "instances.csv")
    print(f"  {os.path.relpath(inst, ROOT):32s} "
          + ("written by 23_run_congestion.py --select"
             if os.path.exists(inst) else "[E1 has not run]"))


if __name__ == "__main__":
    main()
