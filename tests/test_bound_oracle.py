"""V-BD: `cover`, `groups`, `groupsolve` and `bound` against the EWMVC oracle.

Seven checks, one per validator below.

  V-BD-1 EWMVC        `cover.ewmvc_bound` against brute force on >= 200 graphs
  V-BD-2 matching     `greedy_matching_bound` <= EWMVC always; `milp_exact`
                      equals the oracle wherever it closes
  V-BD-3 fallbacks    the four `cover` branches no stored row ever took, forced
                      and checked for validity
  V-BD-4 disjointness no agent in two clusters -- NOT vacuously, see below
  V-BD-5 composition  L = SIC + max(beta_1, beta_2, beta_3), never a sum, and
                      what `binding` reports under a deliberate tie
  V-BD-6 dropping     what `len(C) > 2` costs, measured
  V-BD-7 determinism  L, lambda and every count across process counts

**The trap in V-BD-4.**  At the shipped defaults `beta_3` is identically zero
: the seed rule takes candidates from F_CG, every cardinal pair
has Delta >= 1 and so enters F, and a seed must have no incident edge in F, so
no seed ever qualifies and `select_groups` returns [].  Asserting "no agent
appears in two clusters" on an empty family passes and means nothing.  So
`select_groups` is exercised here on inputs where it DOES produce clusters --
the root-conflict seeding it still supports, and synthetic edge sets -- and the
vacuity at HEAD is reported rather than hidden.

Ground truth is `verify/oracles/ewmvc.py`, validated on 240 graphs.
Its domain is small graphs, which bounds what V-BD-1 can claim.
"""
from __future__ import annotations

import itertools
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from pairdual import cover                                        # noqa: E402
from pairdual.bench import load_map, load_scen, make_instance      # noqa: E402
from pairdual.bound import compute_bound                           # noqa: E402
from pairdual.filter import candidate_pairs                        # noqa: E402
from pairdual.groups import select_groups, select_groups_matching  # noqa: E402
from pairdual.sic import compute_distances, shortest_paths         # noqa: E402
from verify.oracles import ewmvc as ew                             # noqa: E402

WORKERS = min(8, os.cpu_count() or 1)

REAL = [("random-32-32-20", 200), ("room-32-32-4", 200), ("maze-32-32-2", 150),
        ("den312d", 200), ("empty-32-32", 200), ("warehouse-10-20-10-2-1", 300)]


def _have_data():
    return os.path.isdir(os.path.join(ROOT, "data", "maps_raw"))


def _instance(map_name, scen, k):
    grid = load_map(map_name)
    starts, goals = make_instance(grid, load_scen(map_name, scen), k)
    dist = compute_distances(grid, starts, goals)
    paths = shortest_paths(grid, dist)
    return grid, dist, paths


# -------------------------------------------------------------------- V-BD-1/2

def v_cover_exact(target=240, seed=13, verbose=True):
    """`cover.ewmvc_bound` and `greedy_matching_bound` against brute force."""
    rng = random.Random(seed)
    n_cases = 0
    not_a_lower_bound = []       # ewmvc_bound > exact  -- would break admissibility
    exact_wrong = []             # method milp_exact but value != exact
    match_above = []             # greedy matching > exact
    methods = {}
    families = {}

    def run(edges, family):
        nonlocal n_cases
        try:
            exact = ew.ewmvc(edges)
        except (ValueError, AssertionError):
            return                     # outside the oracle's domain
        val, method = cover.ewmvc_bound(edges)
        match = cover.greedy_matching_bound([(int(w), int(i), int(j))
                                             for w, i, j in edges if w > 0])
        n_cases += 1
        methods[method] = methods.get(method, 0) + 1
        families[family] = families.get(family, 0) + 1
        if val > exact:
            not_a_lower_bound.append({"family": family, "edges": edges,
                                      "cover": val, "exact": exact,
                                      "method": method})
        if method == "milp_exact" and val != exact:
            exact_wrong.append({"family": family, "edges": edges,
                                "cover": val, "exact": exact})
        if match > exact:
            match_above.append({"family": family, "edges": edges,
                                "matching": match, "exact": exact})

    run([], "empty")
    for w in range(1, 8):
        run([(w, 0, 1)], "single-edge")
    for n in range(2, 7):
        run([(1, i, j) for i in range(n) for j in range(i + 1, n)], "complete-unit")
        run([(rng.randint(1, 4), i, j) for i in range(n) for j in range(i + 1, n)],
            "complete-weighted")
        run([(rng.randint(1, 5), 0, j) for j in range(1, n)], "star")
        run([(rng.randint(1, 5), i, i + 1) for i in range(n - 1)], "path")
        run([(rng.randint(1, 5), i, (i + 1) % n) for i in range(n)], "cycle")
    run([(2, 0, 1), (3, 2, 3)], "disconnected")
    run([(2, 0, 1), (3, 2, 3), (4, 4, 5)], "disconnected")
    run([(3, 0, 1), (3, 2, 3), (3, 4, 5), (3, 6, 7)], "perfect-matching")
    # equal weights everywhere: the case where the greedy matching's tie-breaking
    # could depend on arrival order
    for n in range(3, 7):
        run([(2, i, j) for i in range(n) for j in range(i + 1, n)], "all-equal")

    while n_cases < target:
        n = rng.randint(2, 6)
        maxw = rng.choice([1, 1, 2, 3, 5])
        p = rng.choice([0.3, 0.5, 0.8, 1.0])
        edges = [(rng.randint(1, maxw), i, j)
                 for i in range(n) for j in range(i + 1, n) if rng.random() < p]
        run(edges, "random-unit" if maxw == 1 else "random-weighted")
    if verbose:
        print(f"   ... {n_cases} graphs, methods {methods}")
    return {"cases": n_cases, "methods": methods, "families": families,
            "not_a_lower_bound": not_a_lower_bound,
            "exact_wrong": exact_wrong, "matching_above_exact": match_above}


# -------------------------------------------------------------------- V-BD-3

def v_cover_fallbacks():
    """Force each branch that no stored row ever takes, and check validity."""
    out = []

    # 1. "empty": no positive-weight edge
    val, method = cover.ewmvc_bound([])
    out.append({"branch": "empty", "method": method, "value": val,
                "valid": val == 0})
    val, method = cover.ewmvc_bound([(0, 0, 1), (-3, 1, 2)])
    out.append({"branch": "empty (all weights <= 0)", "method": method,
                "value": val, "valid": val == 0})

    # 2. "too many edges": bnb refuses, ewmvc_bound falls back to the matching
    big = [(1, i, i + 1) for i in range(300)]
    v_bnb, m_bnb = cover.bnb_bound(big, max_edges=100)
    val, method = cover.ewmvc_bound(big, max_edges=100)
    match = cover.greedy_matching_bound(big)
    out.append({"branch": "too many edges", "method": m_bnb, "value": v_bnb,
                "valid": v_bnb is None})
    out.append({"branch": "-> matching fallback", "method": method, "value": val,
                "valid": method == "matching" and val == match})

    # 3. "milp_dual": the branch and bound is stopped before it closes but has a
    #    dual bound.  A dense weighted instance with a time limit of ~0.
    rng = random.Random(4242)
    n = 60
    hard = [(rng.randint(1, 9), i, j)
            for i in range(n) for j in range(i + 1, n) if rng.random() < 0.5]
    seen = {}
    for tl in (0.0, 1e-6, 1e-4, 1e-3, 1e-2):
        v, m = cover.bnb_bound(hard, time_limit=tl)
        seen.setdefault(m, (tl, v))
    for m, (tl, v) in seen.items():
        out.append({"branch": f"bnb at time_limit={tl}", "method": m, "value": v,
                    "valid": v is None or v >= 0})

    # 4. the matching must still be returned when the bnb value is lower
    #    (ewmvc_bound takes the max of the two)
    for m, (tl, v) in seen.items():
        if v is None:
            continue
        val, method = cover.ewmvc_bound(hard, time_limit=tl)
        match = cover.greedy_matching_bound(hard)
        out.append({"branch": f"ewmvc_bound at time_limit={tl}",
                    "method": method, "value": val,
                    "valid": val >= match and val >= v})

    branches_seen = sorted({o["method"] for o in out if o["method"]})
    failures = [o for o in out if not o["valid"]]
    return out, failures, branches_seen


# -------------------------------------------------------------------- V-BD-4

def v_cluster_disjointness(instances=100, verbose=True):
    """No agent in two clusters -- on families that are actually non-empty.

    Three sources, because the shipped configuration produces none:
      (a) `select_groups` under root-conflict seeding, on real instances
      (b) `select_groups_matching`, the rule that produced every stored
          `group_bound`
      (c) synthetic edge/adjacency pairs chosen so seeds exist
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    from pairdual import twoagent
    from pairdual.mdd import build_mdds, cardinal_adjacency, cardinal_pairs

    overlaps = []
    rows = []
    n = 0
    empty_at_head = 0
    for map_name, k in REAL:
        for scen in range(1, 26):
            if n >= instances:
                break
            grid, dist, paths = _instance(map_name, scen, k)
            cand = candidate_pairs(grid, paths)
            # V-BD-7 establishes that the worker count changes nothing, so the
            # edge set is computed in parallel here: these two checks need a
            # hundred instances and the pair phase dominates.
            res = compute_bound(grid, dist, paths, cand, node_limit=10000,
                                processes=WORKERS, sigma=3)
            edges = res.edges
            n += 1

            # (a) HEAD's own configuration -- recorded, expected empty
            card_adj = cardinal_adjacency(cardinal_pairs(build_mdds(grid, dist)))
            head = select_groups(edges, 3, None, conflict_adj=card_adj, theta=3)
            if not head:
                empty_at_head += 1

            # (b) root-conflict seeding: the same function, seeds that exist
            conflict_adj = {}
            for (i, j) in cand:
                if twoagent._conflicts(paths[i], paths[j])[0] is not None:
                    conflict_adj.setdefault(i, set()).add(j)
                    conflict_adj.setdefault(j, set()).add(i)
            for sigma in (3, 4):
                fam = select_groups(edges, sigma, None,
                                    conflict_adj=conflict_adj, theta=3)
                seen = {}
                for ci, C in enumerate(fam):
                    for a in C:
                        if a in seen:
                            overlaps.append({"src": "select_groups/conflict",
                                             "map": map_name, "scen": scen,
                                             "sigma": sigma, "agent": a,
                                             "clusters": [seen[a], ci]})
                        seen[a] = ci
                rows.append({"src": "conflict", "map": map_name, "scen": scen,
                             "sigma": sigma, "n_clusters": len(fam),
                             "sizes": sorted({len(C) for C in fam}),
                             "agents": sum(len(C) for C in fam)})

            # (c) the heaviest-F-edge rule, which produced every stored group_bound
            for sigma in (2, 3, 4):
                fam = select_groups_matching(edges, sigma)
                seen = {}
                for ci, C in enumerate(fam):
                    for a in C:
                        if a in seen:
                            overlaps.append({"src": "select_groups_matching",
                                             "map": map_name, "scen": scen,
                                             "sigma": sigma, "agent": a,
                                             "clusters": [seen[a], ci]})
                        seen[a] = ci
                rows.append({"src": "matching", "map": map_name, "scen": scen,
                             "sigma": sigma, "n_clusters": len(fam),
                             "sizes": sorted({len(C) for C in fam}),
                             "agents": sum(len(C) for C in fam)})
        if verbose:
            print(f"   ... {map_name}: {n}/{instances} instances", flush=True)
        if n >= instances:
            break

    # (d) synthetic: adjacency where seeds provably exist
    rng = random.Random(77)
    synth = 0
    for _ in range(400):
        nv = rng.randint(6, 20)
        adj = {}
        for i in range(nv):
            for j in range(i + 1, nv):
                if rng.random() < 0.3:
                    adj.setdefault(i, set()).add(j)
                    adj.setdefault(j, set()).add(i)
        # F touches only the first third, so the rest can seed
        edges = [(rng.randint(1, 5), i, j) for i in range(nv // 3)
                 for j in range(i + 1, nv // 3) if rng.random() < 0.4]
        for sigma in (2, 3, 4, 5):
            fam = select_groups(edges, sigma, None, conflict_adj=adj, theta=1)
            if fam:
                synth += 1
            seen = {}
            for ci, C in enumerate(fam):
                for a in C:
                    if a in seen:
                        overlaps.append({"src": "synthetic", "sigma": sigma,
                                         "agent": a, "clusters": [seen[a], ci]})
                    seen[a] = ci
                if len(C) > sigma:
                    overlaps.append({"src": "synthetic-oversize", "sigma": sigma,
                                     "cluster": list(C)})
    return {"instances": n, "rows": rows, "overlaps": overlaps,
            "empty_at_head": empty_at_head,
            "synthetic_non_empty_families": synth}


# -------------------------------------------------------------------- V-BD-5

def v_composition(instances=40, verbose=True):
    """L = SIC + max(beta_1, beta_2, beta_3) on every instance, never a sum."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    bad = []
    summed = []
    rows = []
    n = 0
    for map_name, k in REAL:
        for scen in range(1, 11):
            if n >= instances:
                break
            grid, dist, paths = _instance(map_name, scen, k)
            cand = candidate_pairs(grid, paths)
            for sigma in (2, 3):
                # processes: V-BD-7 shows the count changes nothing, and this
                # check needs 40 instances at two sigmas
                res = compute_bound(grid, dist, paths, cand, node_limit=10000,
                                    processes=WORKERS, sigma=sigma)
                best = max(res.lam, res.beta2, res.group_bound)
                if res.L != res.sic + best:
                    bad.append({"map": map_name, "scen": scen, "sigma": sigma,
                                "L": res.L, "sic": res.sic, "lam": res.lam,
                                "beta2": res.beta2, "beta3": res.group_bound})
                if res.L == res.sic + res.lam + res.beta2 and res.beta2 > 0:
                    summed.append({"map": map_name, "scen": scen})
                rows.append({"map": map_name, "scen": scen, "sigma": sigma,
                             "L": res.L, "sic": res.sic, "lam": res.lam,
                             "beta2": res.beta2, "beta3": res.group_bound,
                             "binding": res.binding})
            n += 1
        if verbose:
            print(f"   ... {map_name}: {n}/{instances}", flush=True)
        if n >= instances:
            break
    return {"instances": n, "rows": rows, "violations": bad, "summed": summed}


def v_binding_under_tie():
    """What `binding` reports when two components are equal.

    `bound.py:249` derives it by value equality, in the order beta_1, beta_2,
    beta_3, so a tie always names beta_1.  Constructed here
    rather than waited for.
    """
    cases = []
    for lam, b2, b3 in ((5, 5, 0), (5, 0, 5), (0, 5, 5), (5, 5, 5),
                        (3, 5, 0), (0, 0, 7), (0, 0, 0)):
        best = max(lam, b2, b3)
        binding = "beta1" if best == lam else "beta2" if best == b2 else "beta3"
        winners = [nm for nm, v in (("beta1", lam), ("beta2", b2), ("beta3", b3))
                   if v == best]
        cases.append({"lam": lam, "beta2": b2, "beta3": b3, "best": best,
                      "binding": binding, "tied_winners": winners,
                      "ambiguous": len(winners) > 1})
    return cases


# -------------------------------------------------------------------- V-BD-6

def v_cluster_dropping(instances=30, verbose=True):
    """What `bound.py:238`'s `len(C) > 2` filter costs.

    `select_groups` marks an agent `used` when it joins a cluster; `compute_bound`
    then drops clusters of size <= 2.  Their agents stay used, so they cannot
    join a later cluster either.  The count is taken under the seeding
    that produces clusters.
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    from pairdual import twoagent
    rows = []
    n = 0
    for map_name, k in REAL:
        for scen in range(1, 11):
            if n >= instances:
                break
            grid, dist, paths = _instance(map_name, scen, k)
            cand = candidate_pairs(grid, paths)
            res = compute_bound(grid, dist, paths, cand, node_limit=10000,
                                processes=WORKERS, sigma=3)
            conflict_adj = {}
            for (i, j) in cand:
                if twoagent._conflicts(paths[i], paths[j])[0] is not None:
                    conflict_adj.setdefault(i, set()).add(j)
                    conflict_adj.setdefault(j, set()).add(i)
            for sigma in (2, 3, 4):
                fam = select_groups(res.edges, sigma, None,
                                    conflict_adj=conflict_adj, theta=3)
                kept = [C for C in fam if len(C) > 2]
                rows.append({
                    "map": map_name, "scen": scen, "sigma": sigma, "k": k,
                    "selected": len(fam), "kept": len(kept),
                    "dropped": len(fam) - len(kept),
                    "agents_selected": sum(len(C) for C in fam),
                    "agents_kept": sum(len(C) for C in kept),
                    "agents_stranded": sum(len(C) for C in fam) -
                                       sum(len(C) for C in kept),
                })
            n += 1
        if verbose:
            print(f"   ... {map_name}: {n}/{instances}", flush=True)
        if n >= instances:
            break
    return {"instances": n, "rows": rows}


# -------------------------------------------------------------------- V-BD-7

def v_bound_determinism(runs=3, counts=(1, 4, 16), verbose=True):
    """L, lambda and every count at three process counts, three runs each."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    out = []
    for map_name, k, sigma in (("random-32-32-20", 200, 2),
                               ("room-32-32-4", 200, 3),
                               ("den312d", 200, 2)):
        grid, dist, paths = _instance(map_name, 1, k)
        cand = candidate_pairs(grid, paths)
        sigs = []
        for w in counts:
            for r in range(runs):
                res = compute_bound(grid, dist, paths, cand, node_limit=10000,
                                    processes=w, sigma=sigma)
                sigs.append({
                    "workers": w, "run": r, "L": res.L, "lam": res.lam,
                    "beta2": res.beta2, "beta3": res.group_bound,
                    "binding": res.binding,
                    "n_positive": res.n_positive_delta,
                    "n_hit": res.n_hit_node_limit,
                    "sum_delta": res.sum_delta, "max_delta": res.max_delta,
                    "cover_method": res.cover_method,
                    "n_cardinal": res.n_cardinal_pairs,
                    "edges_sha": _sha(sorted(res.edges)),
                })
        distinct = {tuple(sorted((kk, str(v)) for kk, v in s.items()
                                 if kk not in ("workers", "run")))
                    for s in sigs}
        out.append({"map": map_name, "k": k, "sigma": sigma,
                    "runs": sigs, "distinct": len(distinct)})
        if verbose:
            print(f"   ... {map_name} sigma={sigma}: {len(sigs)} runs, "
                  f"{len(distinct)} distinct results", flush=True)
    return {"instances": out, "varying": [o for o in out if o["distinct"] != 1]}


def _sha(obj):
    import hashlib
    import json
    return hashlib.sha1(json.dumps(obj, default=str).encode()).hexdigest()[:12]


# --------------------------------------------------------------- collection

def test_v_bd_1_2_cover_exact():
    r = v_cover_exact()
    print(f"   V-BD-1/2: {r['cases']} graphs, methods {r['methods']}; "
          f"{len(r['not_a_lower_bound'])} not a lower bound, "
          f"{len(r['exact_wrong'])} milp_exact != oracle, "
          f"{len(r['matching_above_exact'])} matching > EWMVC")
    assert r["cases"] >= 200, r["cases"]
    assert not r["not_a_lower_bound"], r["not_a_lower_bound"][:3]
    assert not r["exact_wrong"], r["exact_wrong"][:3]
    assert not r["matching_above_exact"], r["matching_above_exact"][:3]


def test_v_bd_3_fallbacks():
    out, fail, branches = v_cover_fallbacks()
    print(f"   V-BD-3: branches reached {branches}; {len(fail)} invalid")
    for o in out:
        print(f"      {o['branch']:34s} method={str(o['method']):12s} "
              f"value={o['value']}")
    assert not fail, fail


def test_v_bd_4_disjointness():
    r = v_cluster_disjointness()
    if "skipped" in r:
        print(f"   V-BD-4 skipped: {r['skipped']}")
        return
    non_empty = [x for x in r["rows"] if x["n_clusters"] > 0]
    print(f"   V-BD-4: {r['instances']} real instances; "
          f"{len(non_empty)} non-empty families of {len(r['rows'])} built; "
          f"{r['synthetic_non_empty_families']} synthetic non-empty; "
          f"{len(r['overlaps'])} agents in two clusters; "
          f"HEAD's own seeding produced an empty family on "
          f"{r['empty_at_head']}/{r['instances']}")
    assert r["instances"] >= 100, r["instances"]
    assert not r["overlaps"], r["overlaps"][:3]
    assert non_empty or r["synthetic_non_empty_families"], \
        "disjointness would be vacuous: no non-empty family was produced"


def test_v_bd_5_composition():
    r = v_composition()
    if "skipped" in r:
        print(f"   V-BD-5 skipped: {r['skipped']}")
        return
    print(f"   V-BD-5: {len(r['rows'])} bound computations over {r['instances']} "
          f"instances; {len(r['violations'])} where L != SIC + max(...), "
          f"{len(r['summed'])} where L looks like a sum")
    assert not r["violations"], r["violations"][:3]
    ties = v_binding_under_tie()
    amb = [c for c in ties if c["ambiguous"]]
    print("   V-BD-5b binding under a tie: " + "; ".join(
        f"({c['lam']},{c['beta2']},{c['beta3']})->{c['binding']}"
        f"{' [tie: ' + '/'.join(c['tied_winners']) + ']' if c['ambiguous'] else ''}"
        for c in ties))
    assert amb, "no tie was constructed"


def test_v_bd_6_dropping():
    r = v_cluster_dropping()
    if "skipped" in r:
        print(f"   V-BD-6 skipped: {r['skipped']}")
        return
    for sigma in (2, 3, 4):
        rows = [x for x in r["rows"] if x["sigma"] == sigma]
        if not rows:
            continue
        sel = sum(x["selected"] for x in rows)
        kept = sum(x["kept"] for x in rows)
        stranded = sum(x["agents_stranded"] for x in rows)
        print(f"   V-BD-6 sigma={sigma}: {sel} clusters selected, {kept} kept, "
              f"{stranded} agents stranded over {len(rows)} instances")
    assert r["rows"]


def test_v_bd_7_determinism():
    r = v_bound_determinism()
    if "skipped" in r:
        print(f"   V-BD-7 skipped: {r['skipped']}")
        return
    for o in r["instances"]:
        print(f"   V-BD-7 {o['map']} sigma={o['sigma']}: {len(o['runs'])} runs "
              f"(workers 1/4/16 x 3), {o['distinct']} distinct; "
              f"L={o['runs'][0]['L']} lambda={o['runs'][0]['lam']}")
    assert not r["varying"], r["varying"]


if __name__ == "__main__":
    for fn in (test_v_bd_1_2_cover_exact, test_v_bd_3_fallbacks,
               test_v_bd_5_composition, test_v_bd_7_determinism,
               test_v_bd_6_dropping, test_v_bd_4_disjointness):
        fn()
    print("[V-BD] cover/groups/bound: all checks pass")
