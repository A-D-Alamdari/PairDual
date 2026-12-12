"""V-B2: beta_2 is not part of the reported bound.

Seven checks.  Which are strong and which are wiring is stated here
and the two are told apart.

  V-B2-1 invariance  STRONG, and free.  Over all 300 stored rows: beta_2 never
                     exceeds lambda, so `max(beta_1, beta_2) == beta_1` and
                     `L == SIC + lam` on every one.  This is the fact that makes
                     the removal safe, asserted rather than assumed.
  V-B2-2 replay      STRONG.  Re-run a sample at `use_beta2=True` and reproduce
                     16 columns of `results/main.dual.csv` exactly.  The stored
                     rows come from a separate run, so this is a real test: the
                     flagged path must still compute what the stored rows hold.
  V-B2-3 default    MIXED.  That the default gives `beta2 == 0` is WIRING.  That
                     it leaves `L`, `lam`, `n_positive_delta`, `sum_delta_pairs`
                     and `cover_method` identical to the stored row is not.
  V-B2-4 the guard   STRONG.  The diagrams must not be BUILT when they are not
                     used.  A zeroed field does not prove that, so the work
                     itself is made impossible: `build_mdds` is replaced by a
                     function that raises, and the default path must still
                     complete while `use_beta2=True` must still raise.
  V-B2-5 ambiguity   STRONG.  "Evaluated and found zero" and "not evaluated"
                     must be distinguishable from a stored row alone.  Checked on
                     an instance whose stored `beta2` is genuinely 0, where the
                     two cases agree in `beta2` and must differ in
                     `beta2_method`.
  V-B2-6 deferral    STRONG.  `n_deferred`, `n_deferred_raised` and
                     `sum_deferred_gain` must reach the CSV schema AND carry what
                     `BoundResult` computed, on instances where deferral actually
                     fires.  Presence alone would be wiring.
  V-B2-7 factorization  STRONG, and free.  Section 6.1's identities over the
                     stored artifact: `(L - SIC) == lam`, and
                     `rho_hat == q_pair * eta_cover` to 1e-9.  Section 6.1 calls
                     the second "the one check that catches a wrong join".

The sample is chosen in `_pick`, and the reasoning for it is there.  Nothing here depends on timing except `seconds_mdd == 0.0`, which is
an exact zero rather than a threshold.
"""
from __future__ import annotations

import contextlib
import csv
import inspect
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from pairdual import bound as bound_mod                        # noqa: E402
from pairdual.bound import compute_bound                        # noqa: E402
from tests import _realdata as rd                              # noqa: E402

STORED = dict(node_limit=2000, processes=1, sigma=2, use_beta3=False)

# The three columns whose value is fixed by the instance and the parameters and
# which the removal must not touch.  Timings are excluded.
REPLAY_COLUMNS = [
    ("SIC", "sic"), ("L", "L"), ("lam", "lam"), ("beta2", "beta2"),
    ("beta2_method", "beta2_method"), ("n_cardinal_pairs", "n_cardinal_pairs"),
    ("binding", "binding"), ("mdd_bytes", "mdd_bytes"),
    ("group_bound", "group_bound"), ("n_candidate_pairs", "n_candidate_pairs"),
    ("n_evaluated", "n_evaluated"), ("n_positive_delta", "n_positive_delta"),
    ("n_hit_node_limit", "n_hit_node_limit"), ("sum_delta_pairs", "sum_delta"),
    ("max_delta", "max_delta"), ("cover_method", "cover_method"),
]

# What G1 says must survive the removal, and what V-B2-3 checks at the default.
SURVIVES = [("L", "L"), ("lam", "lam"), ("n_positive_delta", "n_positive_delta"),
            ("sum_delta_pairs", "sum_delta"), ("cover_method", "cover_method")]


def _text(v):
    return v if isinstance(v, str) else str(v)


def _run(map_name, scen, k, **kw):
    grid, dist, _s, _g, paths = rd.instance(map_name, scen, k)
    pairs = rd.candidates(grid, paths)
    opts = dict(STORED)
    opts.update(kw)
    return compute_bound(grid, dist, paths, pairs, **opts), grid


def _stored():
    return {(r["map"], int(r["k"]), int(r["scenario"])): r
            for r in rd.main_dual_rows()}


def _pick():
    """The sample, and why it is not drawn from where the property is easiest.

    Three groups, all with a stored row:

      cheap      the four cheapest configurations in the campaign.  They cost
                 almost nothing and they are the LEAST interesting: beta_2 is
                 tiny there and so is everything else.
      diagrams   `warehouse-10-20-10-2-1` at k = 57.  Stored `mdd_bytes` is
                 130 000 to 200 000 -- the largest anywhere that still runs in
                 seconds -- so the guard of 1.3 has something real to skip and
                 `mdd_bytes == 0` is not provable on an instance that never
                 built a diagram.
      congested  `random-32-32-20` k = 409 and `maze-32-32-2` k = 147, roughly
                 800 and 900 positive pairs with node-limit truncation.  These
                 are where the pair phase does real work and where a change to the default path
                 that perturbed it would show.
    """
    cheap = [("maze-32-32-2", 1, 13), ("room-32-32-4", 4, 14),
             ("random-32-32-20", 2, 16), ("den312d", 1, 24)]
    diagrams = [("warehouse-10-20-10-2-1", 4, 57), ("warehouse-10-20-10-2-1", 7, 57),
                ("warehouse-10-20-10-2-1", 8, 57)]
    congested = [("random-32-32-20", 8, 409), ("maze-32-32-2", 6, 147)]
    return {"cheap": cheap, "diagrams": diagrams, "congested": congested}


def _all_picks():
    got = _pick()
    return got["cheap"] + got["diagrams"] + got["congested"]


# Instances where the deferred-pair rule fires: `n_hit_node_limit > 0` on the
# stored row, and cheap.  156 of the 300 stored rows qualify; these are among
# the cheapest that do.
DEFERRAL = [("empty-32-32", 2, 61), ("den312d", 1, 24), ("random-32-32-20", 4, 82),
            ("random-32-32-20", 7, 82), ("random-32-32-20", 1, 82)]

# An instance whose stored beta_2 is genuinely zero *when evaluated*, which is
# what makes the "evaluated and found zero" case constructible at all.
ZERO_BETA2 = ("warehouse-10-20-10-2-1", 4, 57)


# --------------------------------------------------------------------------
# V-B2-1

def v_stored_invariance():
    """beta_2 never binds, so removing it cannot move L on any stored row."""
    rows = rd.main_dual_rows()
    if not rows:
        return {"skipped": "results/main.dual.csv is absent"}
    exceeds, l_wrong, binding_wrong = [], [], []
    ties = 0
    positive = 0
    mdd_s = dual_s = 0.0
    for r in rows:
        beta2, lam = int(r["beta2"]), int(r["lam"])
        if beta2 > lam:
            exceeds.append(r)
        if beta2 == lam:
            ties += 1
        if beta2 > 0:
            positive += 1
        if int(r["L"]) != int(r["SIC"]) + lam:
            l_wrong.append(r)
        if r["binding"] != "beta1":
            binding_wrong.append(r)
        mdd_s += float(r["seconds_mdd"])
        dual_s += float(r["seconds_dual"])
    return {"n": len(rows), "exceeds": exceeds, "l_wrong": l_wrong,
            "binding_wrong": binding_wrong, "ties": ties, "positive": positive,
            "seconds_mdd": mdd_s, "seconds_dual": dual_s,
            "share": 100.0 * mdd_s / dual_s if dual_s else 0.0}


# --------------------------------------------------------------------------
# V-B2-2

def v_replay_beta2_true(jobs=None):
    """`use_beta2=True` must reproduce the stored rows column for column."""
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    stored = _stored()
    if not stored:
        return {"skipped": "results/main.dual.csv is absent"}
    jobs = jobs if jobs is not None else _all_picks()
    rows, diffs, missing = [], [], []
    for map_name, scen, k in jobs:
        row = stored.get((map_name, k, scen))
        if row is None:
            missing.append((map_name, scen, k))
            continue
        res, grid = _run(map_name, scen, k, use_beta2=True)
        for col, attr in REPLAY_COLUMNS:
            have = getattr(res, attr)
            if _text(have) != _text(row[col]).strip():
                diffs.append({"map": map_name, "scen": scen, "k": k,
                              "field": col, "stored": row[col], "recomputed": have})
        if int(row["n_free"]) != grid.n:
            diffs.append({"map": map_name, "scen": scen, "k": k, "field": "n_free",
                          "stored": row["n_free"], "recomputed": grid.n})
        rows.append({"map": map_name, "scen": scen, "k": k, "L": res.L,
                     "lam": res.lam, "beta2": res.beta2,
                     "mdd_bytes": res.mdd_bytes,
                     "stored_mdd_bytes": int(row["mdd_bytes"]),
                     "n_positive_delta": res.n_positive_delta})
    return {"rows": rows, "diffs": diffs, "missing": missing,
            "n_columns": len(REPLAY_COLUMNS)}


# --------------------------------------------------------------------------
# V-B2-3

def v_new_default(jobs=None):
    """The default is off; the parts of the row that must survive, survive."""
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    stored = _stored()
    jobs = jobs if jobs is not None else _all_picks()
    rows, wiring, substantive = [], [], []
    default_is_false = (
        inspect.signature(compute_bound).parameters["use_beta2"].default)
    for map_name, scen, k in jobs:
        row = stored.get((map_name, k, scen))
        if row is None:
            continue
        res, _grid = _run(map_name, scen, k)          # no use_beta2 argument
        for field, want in (("beta2", 0), ("beta2_method", "not evaluated"),
                            ("n_cardinal_pairs", 0), ("mdd_bytes", 0),
                            ("seconds_mdd", 0.0), ("binding", "beta1")):
            have = getattr(res, field)
            if have != want:
                wiring.append({"map": map_name, "scen": scen, "k": k,
                               "field": field, "want": want, "have": have})
        for col, attr in SURVIVES:
            have = getattr(res, attr)
            if _text(have) != _text(row[col]).strip():
                substantive.append({"map": map_name, "scen": scen, "k": k,
                                    "field": col, "stored": row[col],
                                    "recomputed": have})
        rows.append({"map": map_name, "scen": scen, "k": k, "L": res.L,
                     "stored_L": int(row["L"]), "lam": res.lam,
                     "stored_mdd_bytes": int(row["mdd_bytes"]),
                     "mdd_bytes": res.mdd_bytes, "seconds_mdd": res.seconds_mdd})
    return {"rows": rows, "wiring": wiring, "substantive": substantive,
            "default": default_is_false}


# --------------------------------------------------------------------------
# V-B2-4

@contextlib.contextmanager
def _forbid_diagrams():
    """Make building a diagram impossible, and restore it whatever happens.

    A zeroed `mdd_bytes` does not prove the diagrams were not built -- the field
    could be cleared while the work still happened, which is exactly the defect
    1.3 describes.  Removing the ability to build one does prove it.
    """
    real = bound_mod.build_mdds
    calls = {"n": 0}

    def refuse(*a, **kw):
        calls["n"] += 1
        raise AssertionError("build_mdds was called")

    bound_mod.build_mdds = refuse
    try:
        yield calls
    finally:
        bound_mod.build_mdds = real


def v_guard(job=None):
    """The method definition, both halves, and by construction rather than by observation."""
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    stored = _stored()
    job = job or _pick()["diagrams"][0]
    map_name, scen, k = job
    row = stored.get((map_name, k, scen))
    out = {"map": map_name, "scen": scen, "k": k,
           "stored_mdd_bytes": int(row["mdd_bytes"]) if row else None}
    problems = []

    # (a) the default must not build a diagram -- proved by forbidding it
    with _forbid_diagrams() as calls:
        try:
            res_def, _g = _run(map_name, scen, k)
            out["default_built"] = calls["n"] > 0
        except AssertionError as exc:
            out["default_built"] = True
            res_def = None
            problems.append(f"the default path built a diagram: {exc}")
    if res_def is not None:
        out["default_mdd_bytes"] = res_def.mdd_bytes
        out["default_seconds_mdd"] = res_def.seconds_mdd
        out["default_L"] = res_def.L
        if res_def.mdd_bytes != 0 or res_def.seconds_mdd != 0.0:
            problems.append(
                f"the default reports mdd_bytes={res_def.mdd_bytes} "
                f"seconds_mdd={res_def.seconds_mdd}; 1.4 requires 0 and 0.0")

    # (b) ANTI-VACUITY: use_beta2=True on the SAME instance must build one, or
    # (a) is provable on an instance that never had a diagram to skip.
    with _forbid_diagrams():
        try:
            _run(map_name, scen, k, use_beta2=True)
            out["beta2_true_built"] = False
            problems.append(
                "use_beta2=True did NOT build a diagram on this instance, so the "
                "default's failure to build one proves nothing")
        except AssertionError:
            out["beta2_true_built"] = True

    res_on, _g = _run(map_name, scen, k, use_beta2=True)
    out["beta2_true_mdd_bytes"] = res_on.mdd_bytes
    if res_on.mdd_bytes <= 0:
        problems.append("use_beta2=True reports mdd_bytes=0; nothing to skip")

    # (c) the beta_3 half: cardinal seeding still needs the diagrams
    with _forbid_diagrams():
        try:
            _run(map_name, scen, k, use_beta2=False, use_beta3=True, sigma=3,
                 seed_ordering="cardinal")
            out["beta3_cardinal_built"] = False
            problems.append(
                "use_beta3=True with seed_ordering='cardinal' did not build the "
                "diagrams; card_adj is read on that path and the guard has "
                "broken cardinal seeding")
        except AssertionError:
            out["beta3_cardinal_built"] = True

    if out["stored_mdd_bytes"] is not None and out["stored_mdd_bytes"] < 50_000:
        problems.append(
            f"the stored mdd_bytes is only {out['stored_mdd_bytes']}; the "
            f"the check needs an instance where it is large")
    return {"out": out, "problems": problems}


# --------------------------------------------------------------------------
# V-B2-5

def v_zero_is_not_ambiguous(job=ZERO_BETA2):
    """A 0 in `beta2` must not mean two different things ."""
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    map_name, scen, k = job
    stored = _stored().get((map_name, k, scen))
    on, _g = _run(map_name, scen, k, use_beta2=True)
    off, _g2 = _run(map_name, scen, k)
    out = {"map": map_name, "scen": scen, "k": k,
           "stored_beta2": int(stored["beta2"]) if stored else None,
           "evaluated": (on.beta2, on.beta2_method),
           "not_evaluated": (off.beta2, off.beta2_method)}
    problems = []
    if on.beta2 != 0:
        problems.append(
            f"this instance's beta_2 evaluates to {on.beta2}, not 0, so the two "
            f"cases do not share a value and the check is not the one asked for")
    if off.beta2 != 0 or off.beta2_method != "not evaluated":
        problems.append(f"beta_2 off gave {(off.beta2, off.beta2_method)}; "
                        f"1.4 requires (0, 'not evaluated')")
    if on.beta2_method == off.beta2_method:
        problems.append(
            f"both cases report beta2_method={on.beta2_method!r} while both "
            f"report beta2=0, so a stored row cannot tell 'evaluated and found "
            f"zero' from 'not evaluated' -- which is exactly what 1.4 forbids")
    if on.beta2_method == "not evaluated":
        problems.append("an EVALUATED beta_2 reports 'not evaluated'")
    return {"out": out, "problems": problems}


# --------------------------------------------------------------------------
# V-B2-6

DEFERRAL_FIELDS = ("n_deferred", "n_deferred_raised", "sum_deferred_gain")


def v_deferral_fields(jobs=DEFERRAL):
    """The three fields must reach the schema AND carry the computed value."""
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    from scripts import _harness

    # `scripts/24_run_main.py` does not have an importable module name, so its
    # DUAL_FIELDS is read from the source.  That list is what the CSV header is
    # built from, so it is the right thing to check.
    src = open(os.path.join(ROOT, "scripts", "24_run_main.py")).read()
    block = src.split("DUAL_FIELDS", 1)[1].split("]", 1)[0] if "DUAL_FIELDS" in src else ""
    schema_missing = [f for f in DEFERRAL_FIELDS if f'"{f}"' not in block]

    rows, mismatched, problems = [], [], []
    fired = raised = 0
    for map_name, scen, k in jobs:
        job = {"map": map_name, "scenario": scen, "k": k, "node_limit": 2000,
               "sigma": 2, "dt": 8, "dx": 4}
        got = _harness.instance_dual(job)
        res, _g = _run(map_name, scen, k)
        absent = [f for f in DEFERRAL_FIELDS if f not in got]
        if absent:
            problems.append(f"{map_name} k={k}: instance_dual omits {absent}")
            continue
        for f in DEFERRAL_FIELDS:
            if got[f] != getattr(res, f):
                mismatched.append({"map": map_name, "scen": scen, "k": k,
                                   "field": f, "harness": got[f],
                                   "BoundResult": getattr(res, f)})
        if res.n_deferred != res.n_hit_node_limit:
            problems.append(
                f"{map_name} k={k}: n_deferred={res.n_deferred} but "
                f"n_hit_node_limit={res.n_hit_node_limit}; every truncated pair "
                f"is deferred, so the two count the same pairs")
        if res.n_deferred > 0:
            fired += 1
        if res.n_deferred_raised > 0:
            raised += 1
        rows.append({"map": map_name, "scen": scen, "k": k,
                     "n_deferred": res.n_deferred,
                     "n_deferred_raised": res.n_deferred_raised,
                     "sum_deferred_gain": res.sum_deferred_gain,
                     "n_hit_node_limit": res.n_hit_node_limit})
    return {"rows": rows, "schema_missing": schema_missing,
            "mismatched": mismatched, "problems": problems, "fired": fired,
            "raised": raised}


# --------------------------------------------------------------------------
# V-B2-7

def v_factorization(tol=1e-9):
    """Section 6.1's identities over the stored artifact.

    `rho_hat = q_pair * eta_cover` is exact by cancellation:

        q_pair * eta_cover = [sum_delta / (U - SIC)] * [(L - SIC) / sum_delta]
                           = (L - SIC) / (U - SIC) = rho_hat

    so a discrepancy is a wrong join or a wrong column, not a rounding artifact.
    """
    main = rd.main_rows()
    dual = rd.main_dual_rows()
    if not main or not dual:
        return {"skipped": "results/main.csv or main.dual.csv is absent"}
    by = {(r["map"], int(r["k"]), int(r["scenario"])): r for r in dual}

    lam_wrong, unjoined, bad = [], [], []
    n_defined = 0
    worst = 0.0
    for m in main:
        key = (m["map"], int(m["k"]), int(m["scenario"]))
        d = by.get(key)
        if d is None:
            unjoined.append(key)
            continue
        if d.get("status") != "ok":
            continue
        L, SIC, lam = int(d["L"]), int(d["SIC"]), int(d["lam"])
        if L - SIC != lam:
            lam_wrong.append({"key": key, "L-SIC": L - SIC, "lam": lam})
        try:
            U = float(m["U"]) if m["U"] else None
        except ValueError:
            U = None
        sdp = int(d["sum_delta_pairs"])
        if U is None or U <= SIC or sdp <= 0:
            continue
        q_pair = sdp / (U - SIC)
        eta_cover = (L - SIC) / sdp
        rho_hat = (L - SIC) / (U - SIC)
        n_defined += 1
        gap = abs(rho_hat - q_pair * eta_cover)
        worst = max(worst, gap)
        if gap > tol:
            bad.append({"key": key, "rho_hat": rho_hat,
                        "q_pair*eta_cover": q_pair * eta_cover, "gap": gap})
    return {"n_main": len(main), "n_defined": n_defined, "lam_wrong": lam_wrong,
            "unjoined": unjoined, "bad": bad, "worst": worst}


# --------------------------------------------------------------------------
# V-B2-8 -- the factorization table of section 6.2, against an independent
# recomputation.  The oracle below is written from the FORMULAS IN SECTION 6.1,
# not from `scripts/33_make_tables.py`, which this validator does not read.

FACT_COLUMNS = ["map", "k", "n_instances", "n_defined", "c", "rho_hat",
                "q_pair", "eta_cover", "F_per_k", "sum_delta_pairs",
                "L_minus_SIC"]


def _decimals(text):
    return len(text.split(".", 1)[1]) if "." in text else 0


def o_factorization():
    """{(map, k): {column: median}} recomputed from the stored rows.

        q_pair    = sum_delta_pairs / (U - SIC)     when U > SIC
        eta_cover = (L - SIC) / sum_delta_pairs     when sum_delta_pairs > 0
        F_per_k   = n_positive_delta / k
        c         = (U - SIC) / SIC                 (Eq. 2's congestion)

    Each is a median over the instances of that configuration on which it is
    DEFINED, which is why the counts are carried separately.
    """
    dual = {(r["map"], int(r["k"]), int(r["scenario"])): r
            for r in rd.main_dual_rows()}
    per = {}
    for m in rd.main_rows():
        key = (m["map"], int(m["k"]), int(m["scenario"]))
        d = dual.get(key)
        if d is None or d.get("status") != "ok":
            continue
        cfg = (m["map"], int(m["k"]))
        acc = per.setdefault(cfg, {c: [] for c in
                                   ("c", "rho_hat", "q_pair", "eta_cover",
                                    "F_per_k", "sum_delta_pairs",
                                    "L_minus_SIC")})
        acc.setdefault("_n", []).append(key)
        L, SIC, sdp = int(d["L"]), int(d["SIC"]), int(d["sum_delta_pairs"])
        try:
            U = float(m["U"]) if m["U"] else None
        except ValueError:
            U = None
        acc["F_per_k"].append(int(d["n_positive_delta"]) / int(m["k"]))
        acc["sum_delta_pairs"].append(float(sdp))
        acc["L_minus_SIC"].append(float(L - SIC))
        if U is not None and SIC > 0:
            acc["c"].append((U - SIC) / SIC)
        if U is not None and U > SIC:
            acc["rho_hat"].append((L - SIC) / (U - SIC))
            acc["q_pair"].append(sdp / (U - SIC))
        if sdp > 0:
            acc["eta_cover"].append((L - SIC) / sdp)
    return {cfg: {col: (statistics.median(v) if v else None)
                  for col, v in acc.items() if not col.startswith("_")}
            | {"n_instances": len(acc["_n"])}
            for cfg, acc in per.items()}


# `c` and `rho_hat` are the two quantities `results/main.csv` ALREADY carries, in
# rounded form.  Taking the median of that rounded column and recomputing it from
# `U` and `SIC` are both faithful readings of section 6.2's "from
# results/main.csv joined to results/main.dual.csv", and they can differ by one
# unit in the last decimal place.  Both are accepted, and which one the table
# used is reported rather than assumed.  Every other column is compared against
# one computation only.
PRE_ROUNDED = {"c": "c", "rho_hat": "rho_hat"}


def o_factorization_from_stored():
    """The same medians, taken over the rounded columns `main.csv` already has."""
    dual = {(r["map"], int(r["k"]), int(r["scenario"])): r
            for r in rd.main_dual_rows()}
    per = {}
    for m in rd.main_rows():
        key = (m["map"], int(m["k"]), int(m["scenario"]))
        d = dual.get(key)
        if d is None or d.get("status") != "ok":
            continue
        acc = per.setdefault((m["map"], int(m["k"])), {c: [] for c in PRE_ROUNDED})
        for col, src in PRE_ROUNDED.items():
            text = (m.get(src) or "").strip()
            if text:
                try:
                    acc[col].append(float(text))
                except ValueError:
                    pass
    return {cfg: {col: (statistics.median(v) if v else None)
                  for col, v in acc.items()}
            for cfg, acc in per.items()}


def v_factorization_table():
    path = os.path.join(ROOT, "tables", "factorization.csv")
    if not os.path.exists(path):
        return {"absent": path}
    with open(path, newline="") as fh:
        got = list(csv.DictReader(fh))
    mine = o_factorization()
    stored_reading = o_factorization_from_stored()
    problems, compared = [], 0
    reading = {"recomputed": 0, "stored_column": 0}
    header = list(got[0]) if got else []
    for col in FACT_COLUMNS:
        if col not in header:
            problems.append(f"column {col} is missing from the table")
    # Section 6.4: q_pair contains U and eta_cover does not; nothing may fuse them
    for col in header:
        low = col.lower()
        if low not in [c.lower() for c in FACT_COLUMNS] + ["note"]:
            problems.append(
                f"unexpected column {col!r}; section 6.4 forbids aggregating "
                f"q_pair and eta_cover into a single number")
    cs = []
    for row in got:
        cfg = (row["map"], int(row["k"]))
        want = mine.get(cfg)
        if want is None:
            problems.append(f"table has {cfg}, the stored rows do not")
            continue
        if int(row["n_instances"]) != want["n_instances"]:
            problems.append(f"{cfg}: n_instances {row['n_instances']} vs "
                            f"{want['n_instances']} stored rows")
        if row.get("c"):
            cs.append(float(row["c"]))
        for col in ("c", "rho_hat", "q_pair", "eta_cover", "F_per_k",
                    "sum_delta_pairs", "L_minus_SIC"):
            text = (row.get(col) or "").strip()
            if not text:
                continue
            if want[col] is None:
                problems.append(f"{cfg}: table gives {col}={text}, "
                                f"nothing is defined here")
                continue
            tol = 0.5 * 10 ** (-_decimals(text)) + 1e-12
            got_val = float(text)
            ok = abs(got_val - want[col]) <= tol
            alt = stored_reading.get(cfg, {}).get(col) if col in PRE_ROUNDED else None
            ok_alt = alt is not None and abs(got_val - alt) <= tol
            if ok:
                reading["recomputed"] += 1
            elif ok_alt:
                reading["stored_column"] += 1
            if not (ok or ok_alt):
                extra = (f", median of the stored rounded column {alt:.6f}"
                         if alt is not None else "")
                problems.append(f"{cfg}: {col} = {text}, recomputed "
                                f"{want[col]:.6f}{extra} (tolerance {tol:g})")
            compared += 1
    if cs != sorted(cs):
        problems.append("rows are not ordered by median congestion c")
    return {"rows": len(got), "compared": compared, "problems": problems,
            "header": header, "reading": reading}


# --------------------------------------------------------------------------
# pytest wrappers

def test_v_b2_1_stored_invariance():
    r = v_stored_invariance()
    if "skipped" in r:
        print(f"   V-B2-1 skipped: {r['skipped']}")
        return
    print(f"   V-B2-1: {r['n']} stored rows; beta_2 positive on {r['positive']}, "
          f"equal to lambda on {r['ties']}, ABOVE lambda on {len(r['exceeds'])}; "
          f"L == SIC + lam fails on {len(r['l_wrong'])}; "
          f"binding != beta1 on {len(r['binding_wrong'])}")
    print(f"   V-B2-1 cost re-derived: seconds_mdd {r['seconds_mdd']:.0f}s of "
          f"seconds_dual {r['seconds_dual']:.0f}s = {r['share']:.1f}% of the "
          f"dual campaign")
    assert r["n"] >= 300, r["n"]
    assert not r["exceeds"], (
        "beta_2 exceeds beta_1 on a stored row, so removing it WOULD lower L "
        "there and the removal is not the no-op this phase assumes: "
        f"{r['exceeds'][:2]}")
    assert not r["l_wrong"], r["l_wrong"][:3]
    assert not r["binding_wrong"], r["binding_wrong"][:3]
    assert r["positive"] > 0, (
        "beta_2 is zero on every stored row; the invariance is vacuous")


def test_v_b2_2_replay_beta2_true():
    r = v_replay_beta2_true()
    if "skipped" in r:
        print(f"   V-B2-2 skipped: {r['skipped']}")
        return
    for o in r["rows"]:
        print(f"   V-B2-2 {o['map']} scen={o['scen']} k={o['k']}: L={o['L']} "
              f"lam={o['lam']} beta2={o['beta2']} mdd_bytes={o['mdd_bytes']} "
              f"(stored {o['stored_mdd_bytes']}) npos={o['n_positive_delta']}")
    print(f"   V-B2-2: {len(r['rows'])} stored rows replayed at use_beta2=True, "
          f"{r['n_columns']} columns each; {len(r['diffs'])} disagreements; "
          f"{len(r['missing'])} picks had no stored row")
    assert not r["missing"], r["missing"]
    assert len(r["rows"]) >= 8, r["rows"]
    assert max(o["k"] for o in r["rows"]) >= 400, \
        "no congested instance was replayed; the default path was tested only where it is easy"
    assert any(o["stored_mdd_bytes"] > 100_000 for o in r["rows"]), \
        "no instance with a large diagram was replayed"
    assert not r["diffs"], r["diffs"][:5]


def test_v_b2_3_new_default():
    r = v_new_default()
    if "skipped" in r:
        print(f"   V-B2-3 skipped: {r['skipped']}")
        return
    print(f"   V-B2-3 compute_bound's use_beta2 default is {r['default']!r} "
          f"(the method definition requires False)")
    for o in r["rows"]:
        print(f"   V-B2-3 {o['map']} scen={o['scen']} k={o['k']}: L={o['L']} "
              f"(stored {o['stored_L']}) lam={o['lam']} mdd_bytes={o['mdd_bytes']} "
              f"(stored {o['stored_mdd_bytes']}) seconds_mdd={o['seconds_mdd']}")
    print(f"   V-B2-3 wiring failures {len(r['wiring'])}; "
          f"SUBSTANTIVE failures (L/lam/npos/sum/cover_method vs the stored row) "
          f"{len(r['substantive'])}")
    assert r["default"] is False, (
        f"the method definition: compute_bound's use_beta2 must default to False, got "
        f"{r['default']!r}")
    assert len(r["rows"]) >= 8, r["rows"]
    assert not r["wiring"], r["wiring"][:5]
    assert not r["substantive"], r["substantive"][:5]


def test_v_b2_4_guard():
    r = v_guard()
    if "skipped" in r:
        print(f"   V-B2-4 skipped: {r['skipped']}")
        return
    o = r["out"]
    print(f"   V-B2-4 {o['map']} scen={o['scen']} k={o['k']} "
          f"(stored mdd_bytes {o['stored_mdd_bytes']}): "
          f"default built a diagram = {o.get('default_built')}, "
          f"use_beta2=True built one = {o.get('beta2_true_built')}, "
          f"use_beta3+cardinal built one = {o.get('beta3_cardinal_built')}")
    print(f"   V-B2-4 default mdd_bytes={o.get('default_mdd_bytes')} "
          f"seconds_mdd={o.get('default_seconds_mdd')}; "
          f"use_beta2=True mdd_bytes={o.get('beta2_true_mdd_bytes')}")
    assert not r["problems"], r["problems"]


def test_v_b2_5_zero_is_not_ambiguous():
    r = v_zero_is_not_ambiguous()
    if "skipped" in r:
        print(f"   V-B2-5 skipped: {r['skipped']}")
        return
    o = r["out"]
    print(f"   V-B2-5 {o['map']} scen={o['scen']} k={o['k']} (stored beta2="
          f"{o['stored_beta2']}): evaluated -> {o['evaluated']}, "
          f"not evaluated -> {o['not_evaluated']}")
    assert not r["problems"], r["problems"]


def test_v_b2_6_deferral_fields():
    r = v_deferral_fields()
    if "skipped" in r:
        print(f"   V-B2-6 skipped: {r['skipped']}")
        return
    for o in r["rows"]:
        print(f"   V-B2-6 {o['map']} scen={o['scen']} k={o['k']}: "
              f"n_deferred={o['n_deferred']} (n_hit_node_limit="
              f"{o['n_hit_node_limit']}) raised={o['n_deferred_raised']} "
              f"gain={o['sum_deferred_gain']}")
    print(f"   V-B2-6: DUAL_FIELDS missing {r['schema_missing']}; "
          f"{len(r['mismatched'])} fields disagree with BoundResult; "
          f"deferral fired on {r['fired']}/{len(r['rows'])} instances, and "
          f"RAISED a weight on {r['raised']} of them")
    assert not r["schema_missing"], (
        f"the method definition: {r['schema_missing']} are not in 24_run_main.DUAL_FIELDS, so "
        f"they never reach the CSV")
    assert not r["problems"], r["problems"]
    assert not r["mismatched"], r["mismatched"][:5]
    assert r["fired"] > 0, (
        "deferral did not fire on any sampled instance, so the fields carry "
        "zeros and the check is wiring rather than a measurement")
    assert r["raised"] > 0, (
        "no sampled instance RAISED a deferred weight, so n_deferred_raised and "
        "sum_deferred_gain are zero everywhere and a plumbing that hard-coded "
        "them to zero would pass this check")


def test_v_b2_7_factorization():
    r = v_factorization()
    if "skipped" in r:
        print(f"   V-B2-7 skipped: {r['skipped']}")
        return
    print(f"   V-B2-7: {r['n_main']} rows in main.csv, {len(r['unjoined'])} with "
          f"no dual row; (L - SIC) != lam on {len(r['lam_wrong'])}; "
          f"rho_hat == q_pair * eta_cover checked on {r['n_defined']} instances, "
          f"{len(r['bad'])} above 1e-9, max discrepancy {r['worst']:.3e}")
    assert not r["unjoined"], r["unjoined"][:5]
    assert not r["lam_wrong"], r["lam_wrong"][:5]
    assert r["n_defined"] >= 100, (
        f"the identity was checkable on only {r['n_defined']} instances")
    assert not r["bad"], r["bad"][:3]


def test_v_b2_8_factorization_table():
    r = v_factorization_table()
    if "absent" in r:
        print(f"   V-B2-8: {r['absent']} does not exist; section 6.2's table has "
              f"not been produced, so nothing was cross-checked")
        assert False, (
            "tables/factorization.csv is absent; section 6.2 requires it and "
            "this validator cannot verify a table that was never written")
    print(f"   V-B2-8: {r['rows']} configuration rows, {r['compared']} median "
          f"values recomputed independently from section 6.1's formulas; "
          f"{len(r['problems'])} disagreements")
    print(f"   V-B2-8 columns: {r['header']}")
    print(f"   V-B2-8 of the two faithful readings of section 6.2, "
          f"{r['reading']['recomputed']} values match a recomputation from U and "
          f"SIC and {r['reading']['stored_column']} match the median of the "
          f"rounded column main.csv already stores (they differ by at most one "
          f"unit in the last decimal place)")
    assert r["rows"] >= 20, r["rows"]
    assert r["compared"] >= 100, r["compared"]
    assert not r["problems"], r["problems"][:5]


if __name__ == "__main__":
    for fn in (test_v_b2_1_stored_invariance, test_v_b2_7_factorization,
               test_v_b2_5_zero_is_not_ambiguous, test_v_b2_4_guard,
               test_v_b2_6_deferral_fields, test_v_b2_3_new_default,
               test_v_b2_2_replay_beta2_true, test_v_b2_8_factorization_table):
        fn()
    print("[V-B2] beta_2 removal: all checks pass")
