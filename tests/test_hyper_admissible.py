"""V-HA: the claim of Section 0 of the method definition, measured against real optima.

    Claim.  SIC(I) + H(C) <= C*(I), for any family C of agent subsets weighted
    by w_S = Delta-hat_S, overlapping or not.

**The derivation, re-done here so that the falsifying measurement can be
derived from it rather than from the Developer's version.**  Let Pi* be an
optimal solution of I, T*_i the arrival times of Section 3, and
delta*_i = T*_i - d_i.  Section 3 gives T*_i >= d_i, so delta* is a
non-negative integer vector.  Take any S in C.  Restricting Pi* to S "removes
conditions but violates none" (Section 3), so it is a valid solution of I[S],
and its cost is sum_{i in S} T*_i because an arrival time depends only on that
agent's own path.  Hence

    sum_{i in S} T*_i  >=  c*_S                    (optimality of c*_S on I[S])
    sum_{i in S} delta*_i  >=  c*_S - sum_{i in S} d_i  =  Delta_S  >=  Delta-hat_S

the last step because `groupsolve.solve_group` under a node limit returns the
least cost among unexpanded high-level nodes, which never exceeds c*_S.  So
delta* is FEASIBLE for the program defining H(C) -- and nothing in that argument
mentions the sets being disjoint, because delta* is one vector satisfying every
constraint at once.  Therefore sum_i delta*_i >= H(C), and

    C*(I) = SIC(I) + sum_i delta*_i >= SIC(I) + H(C).

**What would falsify it, in increasing sharpness.**

  V-HA-1  a row (w, S) with sum_{i in S} delta*_i < w.  This is the feasibility
          step, and it localizes a failure to one group.  It is the sharpest
          measurement available, and it is the one that would fire first if
          `delta_group` ever returned more than the true Delta_S.
  V-HA-2  an instance with SIC + H(C) > C*.  The claim itself, in aggregate.
          Tested against the EXACT H, not only against the code's lower bound:
          if the exact value passed but the claim were false, the code would be
          accidentally safe rather than correct.
  V-HA-3  `hyper_bound` returning more than H(C).  The code claims to be a lower
          bound on the program; if it is not, admissibility does not follow from
          the claim even when the claim holds.

**Ground truth.**  `data/opt/<tag>.csv` is CBSH2-RTC's own output: `solution
cost` is C*(I) and `root g value` is SIC(I).  `data/opt/<tag>_paths.txt` is the
optimal plan itself, from which delta* is read directly.  Both are produced by a
solver that shares no code with this repository, and `tests/_realdata.py`
re-derives sum_i T*_i from the plan and refuses it unless it reproduces
CBSH2-RTC's `solution cost` exactly.

**The sample.**  `optimal_rows()` is sorted by decreasing D(I) = C* - SIC, so
the instances taken first are the MOST congested ones for which an optimum is
known -- maze-32-32-2 scen 3 at k=30 with D = 86, warehouse at k=120 with
D = 61, and so on.  That is deliberate: admissibility is trivially true where
there is no delay to charge for, and a sample drawn from the uncongested end
would prove nothing.
"""
from __future__ import annotations

import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from tests import _realdata as rd                             # noqa: E402
from verify.oracles import hyper_h as HO                      # noqa: E402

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

N_INSTANCES = 10
N_TRIPLES = 40
GROUP_NODE_LIMIT = 2000


def _require():
    assert hyper is not None, (
        f"pairdual/hyper.py must exist and import cleanly; got {_HYPER_ERROR}")


def _triple_families(map_name, scen, k, n_triples=N_TRIPLES):
    """Three families of triples, so the claim is tested on more than one rule.

    `hotspot` and `triangle` are the selectors of the method definition and 2.3, used here as
    a source of realistic groups rather than as the thing under test.  `nested`
    is built here on purpose: every triple shares two agents with the one before
    it, so the family overlaps itself as heavily as a family can.  The claim is
    stated for overlapping families, and a sample of disjoint ones would leave
    the only interesting half of it untested.
    """
    grid, dist, _s, goals, paths = rd.instance(map_name, scen, k)
    edges, _res = rd.pair_edges(map_name, scen, k)
    fams = {}

    if hotspot is not None:
        got = rd.padded_plan(map_name, scen, k)
        if got is not None:
            plan_paths, plan_goals, _soc, _d = got
            fams["hotspot"] = list(hotspot.hotspot_triples(
                plan_paths, plan_goals, [int(v) for v in dist.d],
                n_triples=n_triples))
        fams["triangle"] = list(hotspot.triangle_triples(
            [(int(w), int(i), int(j)) for w, i, j in edges], n_triples=n_triples))

    load = {}
    for w, i, j in edges:
        load[i] = load.get(i, 0) + w
        load[j] = load.get(j, 0) + w
    hot = sorted(load, key=lambda a: (-load[a], a))[:8]
    nested = []
    for a in range(len(hot) - 2):
        nested.append(tuple(sorted(hot[a:a + 3])))
    fams["nested"] = nested[:n_triples]
    return {name: [t for t in trips if len(set(t)) == 3][:n_triples]
            for name, trips in fams.items() if trips}


def _weigh(map_name, scen, k, triples, node_limit=GROUP_NODE_LIMIT):
    from pairdual.bound import evaluate_groups

    if not triples:
        return []
    grid, dist, _s, _g, paths = rd.instance(map_name, scen, k)
    res = evaluate_groups(grid, dist, paths, [list(t) for t in triples],
                          node_limit=node_limit, processes=1)
    return [(tuple(sorted(C)), int(d)) for C, d, _st, _e in res]


def _sample(n=N_INSTANCES):
    """The n most congested instances with both an optimal cost and a plan."""
    rows = [r for r in rd.optimal_rows() if r[5]]
    return rows[:n]


def v_admissible(n=N_INSTANCES, n_triples=N_TRIPLES):
    """V-HA-1, 2 and 3 in one pass over the sample: each is expensive to set up."""
    _require()
    if not (rd.have_data() and rd.have_opt()):
        return {"skipped": "data/maps_raw or data/opt is absent"}

    infeasible_rows, above_cstar, above_exact = [], [], []
    out, overlap_seen = [], 0
    for map_name, scen, k, sic_csv, cstar, _hp in _sample(n):
        got = rd.optimal_plan(map_name, scen, k)
        if got is None:
            continue
        T, cstar2, sic2 = got
        _g, dist, _s, _gg, _p = rd.instance(map_name, scen, k)
        d = [int(v) for v in dist.d]
        sic = int(dist.sic())
        # Three independent computations of SIC must agree before anything else
        # is believed: this module's Dijkstra, CBSH2-RTC's root g value, and the
        # value the bound code reports.
        assert sic == sic2 == sic_csv, (map_name, scen, k, sic, sic2, sic_csv)
        assert cstar == cstar2
        delta_star = [T[i] - d[i] for i in range(k)]
        assert min(delta_star) >= 0, (map_name, scen, k, min(delta_star))
        assert sum(delta_star) == cstar - sic

        edges, res = rd.pair_edges(map_name, scen, k)
        rows_pairs = [(int(w), (int(i), int(j))) for w, i, j in edges]
        fams = _triple_families(map_name, scen, k, n_triples)

        for fam_name, triples in sorted(fams.items()):
            weighted = _weigh(map_name, scen, k, triples)
            rows_all = rows_pairs + [(w, S) for S, w in weighted if w > 0]
            if not rows_all:
                continue
            canon = HO.normalize(rows_all)
            seen = {}
            overlaps = 0
            for _w, S in canon:
                for a in S:
                    seen[a] = seen.get(a, 0) + 1
            overlaps = sum(1 for a, c in seen.items() if c > 1)
            if overlaps:
                overlap_seen += 1

            # V-HA-1: the feasibility step, row by row.
            for w, S in canon:
                if sum(delta_star[i] for i in S) < w:
                    infeasible_rows.append({
                        "map": map_name, "scen": scen, "k": k, "family": fam_name,
                        "S": S, "w": w,
                        "delta_star_on_S": [delta_star[i] for i in S],
                        "sum": sum(delta_star[i] for i in S)})

            # V-HA-2 and V-HA-3.  The box cap is raised well above the oracle's
            # default: measured on these instances, the connected components of
            # a real pair set have boxes of 10^5 to 10^7, and the depth-first
            # construction settles them in under a second each, which turns
            # "H_exact = None" into a real exact value on most of the sample.
            # A component above the cap still contributes its disjoint bound and
            # marks the instance inexact, so the value is never overstated.
            h_exact, is_exact = HO.h_exact_split(rows_all, box_cap=20_000_000)
            value, method = hyper.hyper_bound(rows_all, node_limit=100000)
            if sic + value > cstar:
                above_cstar.append({"map": map_name, "scen": scen, "k": k,
                                    "family": fam_name, "SIC": sic, "H_code": value,
                                    "C*": cstar, "method": method})
            if is_exact and sic + h_exact > cstar:
                above_cstar.append({"map": map_name, "scen": scen, "k": k,
                                    "family": fam_name, "SIC": sic,
                                    "H_exact": h_exact, "C*": cstar,
                                    "why": "the CLAIM fails, not merely the code"})
            if is_exact and value > h_exact:
                above_exact.append({"map": map_name, "scen": scen, "k": k,
                                    "family": fam_name, "value": value,
                                    "H_exact": h_exact, "method": method})
            out.append({
                "map": map_name, "scen": scen, "k": k, "family": fam_name,
                "SIC": sic, "C*": cstar, "D": cstar - sic,
                "n_pairs": len(rows_pairs), "n_triples": len(rows_all) - len(rows_pairs),
                "H_code": value, "method": method,
                "H_exact": h_exact if is_exact else None,
                "overlapping_agents": overlaps,
                "slack": cstar - (sic + value),
            })
    return {"rows": out, "infeasible_rows": infeasible_rows,
            "above_cstar": above_cstar, "above_exact": above_exact,
            "overlap_seen": overlap_seen}


def v_overlap_is_not_forbidden():
    """A family whose sets overlap must not be rejected, silently or otherwise.

    the method definition: "Do not impose disjointness anywhere."  A `hyper_bound` that quietly
    dropped overlapping rows -- which is what beta_3 (not part of the method) does by summing
    a disjoint family -- would still be admissible, and so would pass V-HA-1,
    V-HA-2 and V-HA-3 while being wrong.  This separates the two: on these
    families the disjoint sum is strictly below H, so a value equal to the
    disjoint sum is a detected failure.
    """
    _require()
    # Every family here has been checked to have `disjoint_greedy < H`, which is
    # what makes it discriminating; the assertions below re-check that at run
    # time, so a family that stopped separating would fail rather than pass
    # quietly.  Families in which H equals the disjoint sum are excluded -- for
    # example three pairwise-overlapping triples on four agents, or a pair nested
    # in a triple with a second pair -- because one agent lies in every row and
    # can carry the whole cover alone.
    cases = [
        # all four triples on 4 agents: no two are disjoint, and the sum of the
        # four constraints forces 3*sum(x) >= 12, which x = (1,1,1,1) attains
        [(3, (0, 1, 2)), (3, (0, 1, 3)), (3, (0, 2, 3)), (3, (1, 2, 3))],
        # a triangle of pairs: the classic case where a matching is not a cover
        [(4, (0, 1)), (4, (1, 2)), (4, (0, 2))],
        # two disjoint pairs under one triple that overlaps both
        [(4, (0, 1)), (4, (2, 3)), (6, (0, 2, 4))],
        # a star: one agent in every pair, plus a triple over the leaves
        [(2, (0, 1)), (2, (0, 2)), (2, (0, 3)), (3, (1, 2, 3))],
        # a singleton overlapping every triple
        [(2, (0,)), (3, (0, 1, 2)), (3, (0, 1, 3)), (3, (0, 2, 3)), (3, (1, 2, 3))],
        # a pair triangle with a triple nested inside it
        [(5, (0, 1)), (5, (1, 2)), (5, (0, 2)), (4, (0, 1, 2))],
        # two rows of size four that overlap in two agents each
        [(5, (0, 1, 2, 3)), (5, (2, 3, 4, 5)), (5, (0, 1, 4, 5))],
    ]
    out, problems = [], []
    for rows in cases:
        exact = HO.h_exact(rows)
        disjoint = HO.disjoint_greedy(rows)
        value, method = hyper.hyper_bound(rows, node_limit=100000)
        out.append({"rows": rows, "H": exact, "disjoint": disjoint,
                    "value": value, "method": method})
        if disjoint >= exact:
            problems.append(f"case {rows} does not separate overlap from disjointness "
                            f"(disjoint={disjoint}, H={exact}); it proves nothing")
        if value > exact:
            problems.append(f"hyper_bound({rows}) = {value} exceeds H = {exact}")
        if method == "bnb_exhausted" and value != exact:
            problems.append(f"hyper_bound({rows}) closed at {value}, H = {exact}: "
                            f"overlapping rows are being dropped or double counted")
        if value <= disjoint and method == "bnb_exhausted":
            problems.append(f"hyper_bound({rows}) = {value} is no better than the "
                            f"disjoint sum {disjoint} although the search closed")
    return {"cases": out, "problems": problems}


# --------------------------------------------------------------------------

def test_v_ha_1_2_3_admissible():
    r = v_admissible()
    if "skipped" in r:
        print(f"   V-HA skipped: {r['skipped']}")
        return
    for o in r["rows"]:
        print(f"   V-HA {o['map']} scen={o['scen']} k={o['k']} [{o['family']}]: "
              f"D={o['D']} pairs={o['n_pairs']} triples={o['n_triples']} "
              f"H_code={o['H_code']} ({o['method']}) H_exact={o['H_exact']} "
              f"overlapping_agents={o['overlapping_agents']} "
              f"slack=C*-(SIC+H)={o['slack']}")
    print(f"   V-HA-1: {len(r['infeasible_rows'])} rows on which the optimal "
          f"plan's own delta* violates the row's weight")
    print(f"   V-HA-2: {len(r['above_cstar'])} instances with SIC + H > C*")
    print(f"   V-HA-3: {len(r['above_exact'])} instances where hyper_bound "
          f"exceeded the exact H")
    assert r["rows"], "no instance was measured"
    assert len({(o["map"], o["scen"], o["k"]) for o in r["rows"]}) >= 5, \
        "fewer than five distinct instances; the sample is too thin"
    assert max(o["D"] for o in r["rows"]) >= 40, \
        "no genuinely congested instance in the sample"
    assert r["overlap_seen"] > 0, \
        "no family overlapped; the only interesting half of the claim is untested"
    assert any(o["H_exact"] is not None for o in r["rows"]), \
        "the exact H was never computed; only the code's lower bound was tested"
    assert any(o["n_triples"] > 0 for o in r["rows"]), \
        "no triple carried a weight; the family was pairs only"
    assert not r["infeasible_rows"], r["infeasible_rows"][:3]
    assert not r["above_cstar"], r["above_cstar"][:3]
    assert not r["above_exact"], r["above_exact"][:3]


def test_v_ha_4_overlap():
    r = v_overlap_is_not_forbidden()
    for c in r["cases"]:
        print(f"   V-HA-4 {c['rows']}: H={c['H']} disjoint={c['disjoint']} "
              f"value={c['value']} ({c['method']})")
    assert not r["problems"], r["problems"]


if __name__ == "__main__":
    test_v_ha_4_overlap()
    test_v_ha_1_2_3_admissible()
    print("[V-HA] admissibility of SIC + H(C): all checks pass")
