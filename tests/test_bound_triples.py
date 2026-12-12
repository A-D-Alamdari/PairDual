"""V-BT: `pairdual.bound` -- the no-change gate, the guard, and the triples path.

  V-BT-1 gate        the method definition: `compute_bound` with no `triples` argument must
                     return what the stored rows hold: the reference is
                     `results/main.dual.csv` (300 rows), not the current code.  Eleven columns are
                     compared exactly on each re-run row.
  V-BT-2 none-is-none `triples=None` and the argument omitted must agree field
                     for field, and so must `triples=[]`.
  V-BT-3 guard       the method definition: with `use_beta2=False` and `use_beta3=False` the
                     decision diagrams must not be built, AND with
                     `use_beta3=True, seed_ordering="cardinal"` they must still
                     be, because `card_adj` is read there.  Both halves, or the
                     guard is wrong.
  V-BT-4 triples     the method definition: `L` is unchanged by the probe; `h_pairs` and
                     `h_all` are what `hyper_bound` returns on the rows the spec
                     names; the counters agree with `triple_rows`.
  V-BT-5 identity    the method definition's cross-check, performed here rather than only in
                     the runner: where `cover_method` and `h_pairs_method` are
                     both `bnb_exhausted`, `h_pairs` and `lam` are the proved
                     optima of the same program and must be equal.

**The sample.**  V-BT-1 re-runs the cheapest stored rows -- which are also the
sparsest -- and then two of the most expensive ones this side of the k = 1000
warehouse: `random-32-32-20` scenario 8 at k = 409 and `maze-32-32-2` scenario 6
at k = 147, about 15 and 18 seconds of dual work each in the stored campaign,
with roughly 800 and 900 positive pairs and, on the first, pairs truncated at
the node limit.  Comparing only the cheap rows would test the gate exactly where
nothing happens.

Nothing here writes to `results/` or `tables/`.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from pairdual.bound import compute_bound                      # noqa: E402
from tests import _realdata as rd                             # noqa: E402

try:
    from pairdual import hyper
    _HYPER_ERROR = None
except Exception as exc:                                      # pragma: no cover
    hyper = None
    _HYPER_ERROR = f"{type(exc).__name__}: {exc}"

try:
    from pairdual import hotspot
    _HOTSPOT_ERROR = None
except Exception as exc:                                      # pragma: no cover
    hotspot = None
    _HOTSPOT_ERROR = f"{type(exc).__name__}: {exc}"

# What `scripts/_harness.instance_dual` passes, and what every stored row of
# results/main.dual.csv was produced with: sigma 2, node_limit 2000, dt 8, dx 4,
# one process, use_beta3 False.
#
# `use_beta2=True` is PINNED here rather than inherited: the stored campaign
# ran with it on, while `compute_bound`'s own default is False.  A comparison
# against the stored rows has to reproduce the configuration that produced
# them; otherwise `beta2`, `beta2_method`, `n_cardinal_pairs` and `mdd_bytes`
# differ, which says nothing about the triples gate this file tests.  Pinning
# the flag also keeps a change of default from moving this comparison.
STORED = dict(node_limit=2000, processes=1, sigma=2, use_beta3=False,
              use_beta2=True)

CHEAP_SECONDS = 0.06
CONGESTED = [("random-32-32-20", 8, 409), ("maze-32-32-2", 6, 147)]

# The stored columns whose value is fixed by the instance and the parameters.
# Timings are excluded; everything else the schema records is compared.
COMPARE = [("SIC", "sic"), ("L", "L"), ("lam", "lam"), ("beta2", "beta2"),
           ("beta2_method", "beta2_method"), ("n_cardinal_pairs", "n_cardinal_pairs"),
           ("binding", "binding"), ("mdd_bytes", "mdd_bytes"),
           ("group_bound", "group_bound"),
           ("n_candidate_pairs", "n_candidate_pairs"), ("n_evaluated", "n_evaluated"),
           ("n_positive_delta", "n_positive_delta"),
           ("n_hit_node_limit", "n_hit_node_limit"),
           ("sum_delta_pairs", "sum_delta"), ("max_delta", "max_delta"),
           ("cover_method", "cover_method")]


def _run(map_name, scen, k, **kw):
    grid, dist, _s, _g, paths = rd.instance(map_name, scen, k)
    pairs = rd.candidates(grid, paths)
    opts = dict(STORED)
    opts.update(kw)
    t0 = time.perf_counter()
    res = compute_bound(grid, dist, paths, pairs, **opts)
    return res, grid, round(time.perf_counter() - t0, 2)


def _as_text(value):
    return value if isinstance(value, str) else str(value)


# --------------------------------------------------------------------------
# V-BT-1

def v_stored_rows(cheap_seconds=CHEAP_SECONDS, congested=CONGESTED):
    """Re-run stored configurations and demand the recorded numbers back."""
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    stored = rd.main_dual_rows()
    if not stored:
        return {"skipped": "results/main.dual.csv is absent"}
    by_key = {(r["map"], int(r["k"]), int(r["scenario"])): r for r in stored}

    picks = sorted(
        [k for k, r in by_key.items() if float(r["seconds_dual"]) <= cheap_seconds])
    for map_name, scen, k in congested:
        if (map_name, k, scen) in by_key and (map_name, k, scen) not in picks:
            picks.append((map_name, k, scen))

    rows, diffs = [], []
    for map_name, k, scen in picks:
        stored_row = by_key[(map_name, k, scen)]
        # Parameters are compared, not assumed: a stored row produced under
        # different settings would make the comparison meaningless.
        for col, want in (("sigma", 2), ("node_limit", 2000), ("dt", 8), ("dx", 4),
                          ("dual_processes", 1)):
            if int(stored_row[col]) != want:
                diffs.append({"map": map_name, "k": k, "scenario": scen,
                              "field": col, "stored": stored_row[col],
                              "expected_config": want,
                              "why": "the stored row used other parameters"})
        res, grid, secs = _run(map_name, scen, k)
        if int(stored_row["n_free"]) != grid.n:
            diffs.append({"map": map_name, "k": k, "scenario": scen,
                          "field": "n_free", "stored": stored_row["n_free"],
                          "recomputed": grid.n})
        for col, attr in COMPARE:
            have = getattr(res, attr)
            if _as_text(have) != _as_text(stored_row[col]).strip():
                diffs.append({"map": map_name, "k": k, "scenario": scen,
                              "field": col, "stored": stored_row[col],
                              "recomputed": have})
        rows.append({"map": map_name, "scenario": scen, "k": k, "seconds": secs,
                     "L": res.L, "lam": res.lam,
                     "n_positive_delta": res.n_positive_delta,
                     "stored_seconds": float(stored_row["seconds_dual"])})
    return {"rows": rows, "diffs": diffs, "n_stored": len(stored)}


# --------------------------------------------------------------------------
# V-BT-2

FIELDS_TO_MATCH = [a for _c, a in COMPARE] + [
    "lam_match_final", "lam_match_running", "lam_match_fell", "n_deferred",
    "n_deferred_raised", "sum_deferred_gain", "seed_ordering", "sigma",
    "n_groups", "sum_delta_groups", "n_group_hit_node_limit", "edges", "groups"]


def v_none_is_none(jobs=(("room-32-32-4", 4, 14), ("den312d", 1, 24),
                         ("random-32-32-20", 8, 409))):
    """Omitting `triples`, passing None, and passing [] must all agree."""
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    rows, diffs = [], []
    for map_name, scen, k in jobs:
        base, _g, _s = _run(map_name, scen, k)
        for label, kw in (("triples=None", {"triples": None}),
                          ("triples=[]", {"triples": []})):
            try:
                other, _g2, _s2 = _run(map_name, scen, k, **kw)
            except TypeError as exc:
                diffs.append({"map": map_name, "k": k, "variant": label,
                              "error": f"compute_bound rejected the argument: {exc}"})
                continue
            for attr in FIELDS_TO_MATCH:
                if getattr(base, attr) != getattr(other, attr):
                    diffs.append({"map": map_name, "k": k, "variant": label,
                                  "field": attr, "omitted": getattr(base, attr),
                                  "explicit": getattr(other, attr)})
        rows.append({"map": map_name, "scen": scen, "k": k, "L": base.L})
    return {"rows": rows, "diffs": diffs}


# --------------------------------------------------------------------------
# V-BT-3

def v_guard(map_name="den312d", scen=1, k=24):
    """The method definition, both halves.

    The diagrams cost real memory and real time, so `mdd_bytes` on the same
    instance with `use_beta2=True` is measured first: without it, asserting
    `mdd_bytes == 0` under the new guard would pass on an instance that never
    built a diagram in the first place and would prove nothing.
    """
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    cases = {}
    for label, kw in (
        ("beta2=True (every stored row)", dict(use_beta2=True, use_beta3=False,
                                               seed_ordering="cardinal")),
        ("beta2=False beta3=False cardinal", dict(use_beta2=False, use_beta3=False,
                                                  seed_ordering="cardinal")),
        ("beta2=False beta3=True cardinal", dict(use_beta2=False, use_beta3=True,
                                                 sigma=3, seed_ordering="cardinal")),
        ("beta2=False beta3=True conflict", dict(use_beta2=False, use_beta3=True,
                                                 sigma=3, seed_ordering="conflict")),
    ):
        res, _g, secs = _run(map_name, scen, k, **kw)
        cases[label] = {"mdd_bytes": res.mdd_bytes,
                        "n_cardinal_pairs": res.n_cardinal_pairs,
                        "seconds_mdd": res.seconds_mdd, "L": res.L,
                        "beta2": res.beta2, "lam": res.lam, "seconds": secs}
    problems = []
    built = cases["beta2=True (every stored row)"]
    if built["mdd_bytes"] <= 0:
        problems.append(f"{map_name} k={k} builds no diagram even with use_beta2=True; "
                        f"the guard cannot be tested on it")
    dead = cases["beta2=False beta3=False cardinal"]
    if dead["mdd_bytes"] != 0 or dead["n_cardinal_pairs"] != 0:
        problems.append(
            f"with use_beta2=False and use_beta3=False the diagrams are still built "
            f"(mdd_bytes={dead['mdd_bytes']}, n_cardinal_pairs="
            f"{dead['n_cardinal_pairs']}); the method definition removes exactly this dead work")
    live = cases["beta2=False beta3=True cardinal"]
    if live["mdd_bytes"] <= 0:
        problems.append(
            f"with use_beta3=True and seed_ordering='cardinal' the diagrams are NOT "
            f"built (mdd_bytes={live['mdd_bytes']}); `card_adj` is read on that path, "
            f"so the guard has broken cardinal seeding")
    if built["lam"] != dead["lam"]:
        problems.append(f"lambda moved when beta_2 was switched off: "
                        f"{built['lam']} vs {dead['lam']}; the guard must not touch "
                        f"the pair phase")
    return {"cases": cases, "problems": problems}


# --------------------------------------------------------------------------
# V-BT-4 and V-BT-5

def v_triples_path(jobs=(("den312d", 1, 24), ("maze-32-32-2", 1, 147),
                         ("random-32-32-20", 8, 409)),
                   n_triples=60, group_node_limit=2000):
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    assert hyper is not None, f"pairdual/hyper.py must import; got {_HYPER_ERROR}"
    assert hotspot is not None, f"pairdual/hotspot.py must import; got {_HOTSPOT_ERROR}"
    rows, problems = [], []
    for map_name, scen, k in jobs:
        base, _g, _s = _run(map_name, scen, k)
        edges = [(int(w), int(i), int(j)) for w, i, j in base.edges]
        got = rd.padded_plan(map_name, scen, k)
        selectors = {}
        if got is not None:
            paths, goals, _soc, dist = got
            selectors["hotspot"] = list(hotspot.hotspot_triples(
                paths, goals, [int(v) for v in dist.d], n_triples=n_triples))
        selectors["triangle"] = list(hotspot.triangle_triples(
            edges, n_triples=n_triples))
        for name, triples in sorted(selectors.items()):
            triples = [tuple(t) for t in triples]
            if not triples:
                rows.append({"map": map_name, "k": k, "selector": name,
                             "n_requested": 0, "note": "selector proposed nothing"})
                continue
            res, _gg, secs = _run(map_name, scen, k, triples=triples,
                                  group_node_limit=group_node_limit)

            # the method definition: L does not change.
            if res.L != base.L or res.lam != base.lam or res.beta2 != base.beta2:
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": "L, lambda or beta_2 moved on the triples "
                                        "path", "base": (base.L, base.lam, base.beta2),
                                 "with_triples": (res.L, res.lam, res.beta2)})
            if list(res.edges) != list(base.edges):
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": "the pair set changed when triples were added"})

            # the method definition: the two hypergraph calls, recomputed here.
            rows_pairs = [(w, (i, j)) for w, i, j in edges]
            triple_rows = [(tuple(S), int(dlt)) for S, dlt in res.triple_rows]
            rows_all = rows_pairs + [(w, S) for S, w in triple_rows if w > 0]
            want_p, want_pm = hyper.hyper_bound(rows_pairs, node_limit=None,
                                                time_limit=None)
            want_a, want_am = hyper.hyper_bound(rows_all, node_limit=None,
                                                time_limit=None)
            if (res.h_pairs, res.h_pairs_method) != (want_p, want_pm):
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": "h_pairs is not hyper_bound(rows_pairs)",
                                 "recorded": (res.h_pairs, res.h_pairs_method),
                                 "recomputed": (want_p, want_pm)})
            if (res.h_all, res.h_all_method) != (want_a, want_am):
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": "h_all is not hyper_bound(rows_all)",
                                 "recorded": (res.h_all, res.h_all_method),
                                 "recomputed": (want_a, want_am)})

            # counters against triple_rows
            pos = [d for _S, d in triple_rows if d > 0]
            if res.n_triples_positive != len(pos):
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": "n_triples_positive disagrees with triple_rows",
                                 "recorded": res.n_triples_positive, "counted": len(pos)})
            if res.sum_delta_triples != sum(d for _S, d in triple_rows if d > 0):
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": "sum_delta_triples disagrees with triple_rows",
                                 "recorded": res.sum_delta_triples,
                                 "counted": sum(d for _S, d in triple_rows if d > 0)})
            if res.max_delta_triple != max([d for _S, d in triple_rows] + [0]):
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": "max_delta_triple disagrees with triple_rows"})
            if res.n_triples > len(triples):
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": f"n_triples={res.n_triples} exceeds the "
                                        f"{len(triples)} triples supplied"})
            for S, _d in triple_rows:
                if len(S) != 3 or len(set(S)) != 3 or list(S) != sorted(S):
                    problems.append({"map": map_name, "k": k, "selector": name,
                                     "why": f"triple_rows holds a malformed set: {S}"})
                    break

            # the method definition's cross-check, and the rise the probe exists to measure.
            identity_ok = "n/a"
            if base.cover_method == "bnb_exhausted" and \
                    res.h_pairs_method == "bnb_exhausted":
                identity_ok = "yes" if res.h_pairs == base.lam else "no"
                if identity_ok == "no":
                    problems.append({
                        "map": map_name, "k": k, "selector": name,
                        "why": "both searches closed on the same program yet "
                               "h_pairs != beta_1",
                        "h_pairs": res.h_pairs, "beta1": base.lam})
            if res.h_all_method == res.h_pairs_method == "bnb_exhausted" and \
                    res.h_all < res.h_pairs:
                problems.append({"map": map_name, "k": k, "selector": name,
                                 "why": "h_all < h_pairs although both closed; "
                                        "adding rows cannot lower H",
                                 "h_pairs": res.h_pairs, "h_all": res.h_all})
            rows.append({"map": map_name, "scen": scen, "k": k, "selector": name,
                         "n_requested": len(triples), "n_triples": res.n_triples,
                         "n_positive": res.n_triples_positive,
                         "sum_delta_triples": res.sum_delta_triples,
                         "h_pairs": res.h_pairs, "h_pairs_method": res.h_pairs_method,
                         "h_all": res.h_all, "h_all_method": res.h_all_method,
                         "rise": res.h_all - res.h_pairs, "beta1": base.lam,
                         "identity_ok": identity_ok, "L": res.L, "L_base": base.L,
                         "seconds": secs})
    return {"rows": rows, "problems": problems}


# --------------------------------------------------------------------------

def test_v_bt_1_stored_rows():
    r = v_stored_rows()
    if "skipped" in r:
        print(f"   V-BT-1 skipped: {r['skipped']}")
        return
    for o in r["rows"]:
        print(f"   V-BT-1 {o['map']} scen={o['scenario']} k={o['k']}: L={o['L']} "
              f"lam={o['lam']} npos={o['n_positive_delta']} "
              f"({o['seconds']}s now, {o['stored_seconds']}s stored)")
    print(f"   V-BT-1: {len(r['rows'])} of {r['n_stored']} stored rows re-run, "
          f"{len(COMPARE)} columns each; {len(r['diffs'])} disagreements")
    assert len(r["rows"]) >= 10, r["rows"]
    assert max(o["k"] for o in r["rows"]) >= 140, \
        "only small instances were re-run; the gate was tested where nothing happens"
    assert any(o["n_positive_delta"] > 100 for o in r["rows"]), \
        "no re-run row had a substantial pair set"
    assert not r["diffs"], r["diffs"][:5]


def test_v_bt_2_none_is_none():
    r = v_none_is_none()
    if "skipped" in r:
        print(f"   V-BT-2 skipped: {r['skipped']}")
        return
    print(f"   V-BT-2: {len(r['rows'])} instances x 2 variants over "
          f"{len(FIELDS_TO_MATCH)} fields; {len(r['diffs'])} disagreements")
    assert r["rows"]
    assert not r["diffs"], r["diffs"][:5]


def test_v_bt_3_guard():
    r = v_guard()
    if "skipped" in r:
        print(f"   V-BT-3 skipped: {r['skipped']}")
        return
    for label, c in r["cases"].items():
        print(f"   V-BT-3 {label}: mdd_bytes={c['mdd_bytes']} "
              f"n_cardinal_pairs={c['n_cardinal_pairs']} "
              f"seconds_mdd={c['seconds_mdd']} L={c['L']} lam={c['lam']}")
    assert not r["problems"], r["problems"]


def test_v_bt_4_5_triples():
    r = v_triples_path()
    if "skipped" in r:
        print(f"   V-BT-4/5 skipped: {r['skipped']}")
        return
    for o in r["rows"]:
        if o.get("note"):
            print(f"   V-BT-4 {o['map']} k={o['k']} [{o['selector']}]: {o['note']}")
            continue
        print(f"   V-BT-4 {o['map']} scen={o['scen']} k={o['k']} [{o['selector']}]: "
              f"{o['n_triples']} triples ({o['n_positive']} positive, "
              f"sum={o['sum_delta_triples']}), h_pairs={o['h_pairs']} "
              f"({o['h_pairs_method']}) h_all={o['h_all']} ({o['h_all_method']}) "
              f"rise={o['rise']} beta1={o['beta1']} identity_ok={o['identity_ok']} "
              f"L={o['L']} (base {o['L_base']}) in {o['seconds']}s")
    real = [o for o in r["rows"] if not o.get("note")]
    assert real, "no selector produced a triple on any instance"
    assert any(o["identity_ok"] == "yes" for o in real), \
        "the h_pairs == beta_1 identity was never in a position to be checked"
    assert any(o["n_positive"] > 0 for o in real), \
        "no triple carried a positive weight; h_all == h_pairs everywhere and the " \
        "probe measured nothing"
    assert not r["problems"], r["problems"][:5]


if __name__ == "__main__":
    for fn in (test_v_bt_3_guard, test_v_bt_2_none_is_none,
               test_v_bt_4_5_triples, test_v_bt_1_stored_rows):
        fn()
    print("[V-BT] bound: gate, guard and triples path all pass")
