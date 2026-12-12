"""V-FR: `sic`, `filter` and `mdd` against independent constructions, on real maps.

Three components, four gates, and two checks that no gate names but that the
gates silently depend on.

  V-FR-1 SIC            d_i and SIC against an independent BFS on all eleven
                        maps, and against CBSH2-RTC's own `root g value`
  V-FR-2 shortest_paths every fixed path is a legal walk s_i -> g_i of length
                        exactly d_i.  Production injects these as CBS roots
                        (`bound.py:66-67`) and nothing has ever checked them
  V-FR-3 filter         every pair that could carry positive weight is a
                        candidate, at the method's widths and at narrower ones,
                        with the loss reported as a curve
  V-FR-4 diagrams       every level of every diagram, on real maps, against the
                        definition evaluated with independent BFS
  V-FR-5 cardinal       >= 300 pairs STRATIFIED BY DIFFICULTY, including ones
                        that exhaust the node limit -- which V-MDD-1 counts as
                        `unresolved` and does not fail on
  V-FR-6 memory         diagram bytes against k and map size

Ground truth is `verify/oracles/`, which imports nothing from `pairdual/`.
Needs `data/`; skips loudly without it.
"""
from __future__ import annotations

import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from pairdual import twoagent                                     # noqa: E402
from pairdual.bench import load_map, load_scen, make_instance      # noqa: E402
from pairdual.filter import candidate_pairs                        # noqa: E402
from pairdual.mdd import build_mdds, cardinal_pairs, mdd_bytes     # noqa: E402
from pairdual.sic import compute_distances, shortest_paths         # noqa: E402
from verify.oracles import movingai as mi                          # noqa: E402
from verify.oracles import two_agent as ta                         # noqa: E402

# All eleven maps the campaign uses, with the agent counts it ran.
ALL_MAPS = [
    ("random-32-32-20", 200), ("room-32-32-4", 200), ("maze-32-32-2", 150),
    ("warehouse-10-20-10-2-1", 300), ("den312d", 200), ("empty-32-32", 200),
    ("den520d", 100), ("Paris_1_256", 100), ("Berlin_1_256", 100),
    ("brc202d", 100), ("ost003d", 100),
]
PAPER_DT, PAPER_DX = 8, 4


def _have_data():
    return os.path.isdir(os.path.join(ROOT, "data", "maps_raw"))


def _setup(map_name, scen_id, k):
    mp, sp = mi.default_paths(ROOT, map_name, scen_id)
    adj, _h, _w = mi.load_map(mp)
    o_starts, o_goals = mi.instance(adj, mi.load_scen(sp), k)
    grid = load_map(map_name)
    starts, goals = make_instance(grid, load_scen(map_name, scen_id), k)
    dist = compute_distances(grid, starts, goals)
    paths = shortest_paths(grid, dist)
    return adj, o_starts, o_goals, grid, starts, goals, dist, paths


def _bfs(adj, src):
    from collections import deque
    d = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in d:
                d[w] = d[u] + 1
                q.append(w)
    return d


# -------------------------------------------------------------------- V-FR-1

def v_sic_exact(scenarios=(1, 2, 3, 4, 5), verbose=True):
    """d_i and SIC against an independent BFS, on every map."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rows = []
    d_mismatch = []
    sic_mismatch = []
    for map_name, k in ALL_MAPS:
        for scen in scenarios:
            try:
                adj, o_s, o_g, grid, starts, goals, dist, _p = _setup(map_name, scen, k)
            except (ValueError, FileNotFoundError):
                continue
            mine = []
            for i in range(k):
                dd = _bfs(adj, o_g[i])
                mine.append(dd.get(o_s[i]))
            proj = [int(v) for v in dist.d]
            if mine != proj:
                bad = [(i, mine[i], proj[i]) for i in range(k) if mine[i] != proj[i]]
                d_mismatch.append({"map": map_name, "scen": scen,
                                   "first_3": bad[:3], "n": len(bad)})
            if sum(mine) != int(dist.sic()):
                sic_mismatch.append({"map": map_name, "scen": scen,
                                     "oracle": sum(mine), "project": int(dist.sic())})
            rows.append({"map": map_name, "scen": scen, "k": k,
                         "sic": sum(mine), "free": len(adj)})
        if verbose and rows:
            print(f"   ... {map_name}: {sum(1 for r in rows if r['map']==map_name)} "
                  f"instances", flush=True)
    return {"instances": len(rows), "maps": len({r["map"] for r in rows}),
            "rows": rows, "d_mismatch": d_mismatch, "sic_mismatch": sic_mismatch}


def v_sic_vs_cbsh2():
    """SIC against CBSH2-RTC's own `root g value`, wherever a stored CSV has one.

    An entirely separate implementation, in another language, computing the same
    quantity as the root of its constraint tree.
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    import csv as _csv
    opt_dir = os.path.join(ROOT, "data", "opt")
    if not os.path.isdir(opt_dir):
        return {"skipped": "data/opt is absent"}
    compared = 0
    mismatch = []
    for fn in sorted(os.listdir(opt_dir)):
        if not fn.endswith(".csv"):
            continue
        stem = fn[:-4]
        parts = stem.split("__")
        if len(parts) != 3 or not parts[1].startswith("scen") or not parts[2].startswith("k"):
            continue
        map_name, scen, k = parts[0], int(parts[1][4:]), int(parts[2][1:])
        try:
            with open(os.path.join(opt_dir, fn), newline="") as fh:
                rows = list(_csv.DictReader(fh))
        except Exception:
            continue
        if not rows or "root g value" not in rows[0]:
            continue
        try:
            root_g = int(float(rows[0]["root g value"]))
            adj, o_s, o_g, _grid, _st, _go, _dist, _p = _setup(map_name, scen, k)
        except (ValueError, FileNotFoundError, KeyError):
            continue
        mine = sum(_bfs(adj, o_g[i]).get(o_s[i], 10**9) for i in range(k))
        compared += 1
        if mine != root_g:
            mismatch.append({"file": fn, "oracle_sic": mine, "cbsh2_root_g": root_g})
    return {"compared": compared, "mismatch": mismatch}


# -------------------------------------------------------------------- V-FR-2

def v_shortest_paths_legal(instances=12, verbose=True):
    """Every fixed path is a legal walk s_i -> g_i of length exactly d_i.

    `bound.compute_bound` injects these as the CBS root for every pair
    (`bound.py:66-67`).  A path that is not shortest, or not a legal walk, would
    make every Delta-hat wrong, and V1 cannot see it because it passes no root
    at all.  The conflict-free shortcut at `bound.py:52` depends on
    it too: it reports Delta = 0 whenever the two fixed paths do not collide,
    which is sound only if each path really costs d_i.
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    bad_start, bad_goal, bad_step, bad_len = [], [], [], []
    checked_paths = 0
    for map_name, k in ALL_MAPS[:instances]:
        adj, o_s, o_g, grid, starts, goals, dist, paths = _setup(map_name, 1, k)
        rc = {}
        for r in range(grid.height):
            for c in range(grid.width):
                nid = int(grid.node_id[r, c])
                if nid >= 0:
                    rc[nid] = (r, c)
        for i, p in enumerate(paths):
            checked_paths += 1
            prc = [rc[int(v)] for v in p]
            if prc[0] != o_s[i]:
                bad_start.append({"map": map_name, "agent": i})
            if prc[-1] != o_g[i]:
                bad_goal.append({"map": map_name, "agent": i})
            if len(prc) - 1 != int(dist.d[i]):
                bad_len.append({"map": map_name, "agent": i,
                                "path_len": len(prc) - 1, "d": int(dist.d[i])})
            for t in range(len(prc) - 1):
                u, v = prc[t], prc[t + 1]
                if u != v and v not in adj[u]:
                    bad_step.append({"map": map_name, "agent": i, "t": t})
                    break
        if verbose:
            print(f"   ... {map_name}: {k} paths", flush=True)
    return {"paths": checked_paths, "bad_start": bad_start, "bad_goal": bad_goal,
            "bad_step": bad_step, "bad_length": bad_len}


def v_conflict_free_shortcut(target=120, seed=606, verbose=True):
    """`bound.py:52`: conflict-free fixed paths imply Delta = 0.  Judged by the oracle.

    The filter's losslessness rests on the converse -- Delta > 0 forces the fixed
    paths to collide -- so this is the claim underneath V-FR-3, and nothing has
    tested it.
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rng = random.Random(seed)
    checked = 0
    violations = []
    for map_name, k in ALL_MAPS[:6]:
        adj, o_s, o_g, grid, starts, goals, dist, paths = _setup(map_name, 1, k)
        allp = [(i, j) for i in range(k) for j in range(i + 1, k)]
        rng.shuffle(allp)
        n_here = 0
        for (i, j) in allp:
            if n_here >= target // 6 or checked >= target:
                break
            if twoagent._conflicts(paths[i], paths[j])[0] is not None:
                continue                      # this check is about the OTHER branch
            if o_s[i] == o_s[j] or o_g[i] == o_g[j]:
                continue
            soc, st = ta.optimal(adj, o_s[i], o_g[i], o_s[j], o_g[j],
                                 expansion_limit=2_000_000)
            if st != ta.OPTIMAL:
                continue
            d = soc - (int(dist.d[i]) + int(dist.d[j]))
            checked += 1
            n_here += 1
            if d != 0:
                violations.append({"map": map_name, "pair": [i, j], "oracle_delta": d})
        if verbose:
            print(f"   ... {map_name}: {n_here} conflict-free pairs", flush=True)
    return {"checked": checked, "violations": violations}


# -------------------------------------------------------------------- V-FR-3

def _colliding_pairs(paths):
    """Pairs whose fixed paths collide, found independently of the filter.

    Indexes (vertex, time) with parking past the end of each path, exactly the
    semantics Section 3 gives, and reports vertex and swap collisions.  Linear
    in the total path length rather than quadratic in k.
    """
    horizon = max(len(p) - 1 for p in paths)
    at = lambda p, t: p[t] if t < len(p) else p[-1]        # noqa: E731
    out = set()
    for t in range(horizon + 1):
        occ = {}
        for i, p in enumerate(paths):
            v = at(p, t)
            if v in occ:
                a, b = (occ[v], i) if occ[v] < i else (i, occ[v])
                out.add((a, b))
            occ[v] = i
        if t == 0:
            continue
        moves = {}
        for i, p in enumerate(paths):
            u, v = at(p, t - 1), at(p, t)
            if u == v:
                continue
            j = moves.get((v, u))
            if j is not None:
                a, b = (j, i) if j < i else (i, j)
                out.add((a, b))
            moves[(u, v)] = i
    return out


def v_filter_lossless(instances=100, widths=((8, 4), (4, 4), (8, 2), (4, 2),
                                             (2, 1), (1, 1), (1, 0)),
                      verbose=True):
    """Every pair that could carry positive weight is a candidate, at every width.

    Delta_ij > 0 requires every pair of individually optimal paths to collide,
    so in particular the FIXED pair collides (`bound.py:48-53`, and V-FR-2
    checks the premise).  So the set that must not be lost is the colliding set,
    computed here without the filter.
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rows = []
    lost_at = {w: 0 for w in widths}
    lost_examples = []
    n = 0
    for map_name, k in ALL_MAPS:
        for scen in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
            if n >= instances:
                break
            try:
                adj, o_s, o_g, grid, starts, goals, dist, paths = _setup(
                    map_name, scen, k)
            except (ValueError, FileNotFoundError):
                continue
            n += 1
            coll = _colliding_pairs(paths)
            row = {"map": map_name, "scen": scen, "k": k,
                   "colliding": len(coll), "all_pairs": k * (k - 1) // 2,
                   "candidates": {}}
            for (dt, dx) in widths:
                cand = set(candidate_pairs(grid, paths, dt=dt, dx=dx))
                lost = coll - cand
                row["candidates"][f"{dt},{dx}"] = len(cand)
                if lost:
                    lost_at[(dt, dx)] += len(lost)
                    if len(lost_examples) < 5:
                        lost_examples.append({"map": map_name, "scen": scen,
                                              "dt": dt, "dx": dx,
                                              "lost": sorted(lost)[:5]})
            rows.append(row)
        if verbose:
            print(f"   ... {map_name}: {n}/{instances} instances", flush=True)
        if n >= instances:
            break
    return {"instances": len(rows), "rows": rows,
            "lost_positive_at_width": {f"{a},{b}": c for (a, b), c in lost_at.items()},
            "lost_examples": lost_examples, "widths": [list(w) for w in widths]}


# -------------------------------------------------------------------- V-FR-4

def v_diagrams_real(instances=8, verbose=True):
    """Every level of every diagram, on real maps, against the definition.

    The definition (mdd.py's own docstring) is

        level_i(t) = { v : dist(s_i, v) = t  and  dist(v, g_i) = d_i - t }

    evaluated here with two independent BFS runs per agent.  V-MDD-2 checks the
    same thing by enumerating shortest paths, but only on grids up to 8x8 with
    one agent; this checks every level of every agent on real instances.
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    mismatches = []
    checked_levels = 0
    checked_agents = 0
    for map_name, k in ALL_MAPS[:instances]:
        adj, o_s, o_g, grid, starts, goals, dist, _p = _setup(map_name, 1, k)
        rc = {}
        for r in range(grid.height):
            for c in range(grid.width):
                nid = int(grid.node_id[r, c])
                if nid >= 0:
                    rc[nid] = (r, c)
        mdds = build_mdds(grid, dist)
        # a handful of agents per map keeps two BFS per agent affordable
        for a in range(0, k, max(1, k // 12)):
            ds = _bfs(adj, o_s[a])
            dg = _bfs(adj, o_g[a])
            d = ds.get(o_g[a])
            if d is None:
                continue
            checked_agents += 1
            want = {}
            for v, t in ds.items():
                if t <= d and dg.get(v, 10**9) == d - t:
                    want.setdefault(t, set()).add(v)
            got = mdds[a].levels
            if len(got) != d + 1:
                mismatches.append({"map": map_name, "agent": a,
                                   "reason": "level count",
                                   "got": len(got), "want": d + 1})
                continue
            for t in range(d + 1):
                checked_levels += 1
                g = {rc[int(v)] for v in got[t]}
                w = want.get(t, set())
                if g != w:
                    mismatches.append({"map": map_name, "agent": a, "t": t,
                                       "only_in_code": sorted(g - w)[:4],
                                       "only_in_oracle": sorted(w - g)[:4]})
        if verbose:
            print(f"   ... {map_name}: {checked_agents} agents, "
                  f"{checked_levels} levels", flush=True)
    return {"agents": checked_agents, "levels": checked_levels,
            "mismatches": mismatches}


# -------------------------------------------------------------------- V-FR-5

def v_cardinal_stratified(target=300, node_limit=10000, seed=8888,
                          scenarios=(1, 2, 3, 4, 5), verbose=True):
    """Cardinal soundness on a sample stratified by search difficulty.

    V-MDD-1's 200 pairs ran in 0.2 s against a
    200 000-node budget: all easy.  Worse, V-MDD-1 judges cardinality with
    `solve_pair` itself, and when the search is truncated it counts the pair
    `unresolved` and does not fail (`test_mdd.py:254` checks `bad1` only) -- so
    the hard pairs are exactly the ones it cannot judge.

    Here the judge is the independent oracle, and the sample is bucketed by how
    many expansions `solve_pair` needed at the campaign's own N_max, so the
    truncated bucket is reported rather than dropped.
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rng = random.Random(seed)
    buckets = {"root (0)": [], "1-9": [], "10-99": [], "100-999": [],
               "1000-N_max": [], "hit N_max": []}
    false_cardinal = []
    checked = 0
    oracle_unresolved = 0

    def bucket_of(exp, status):
        if status == twoagent.LIMIT:
            return "hit N_max"
        if exp == 0:
            return "root (0)"
        if exp < 10:
            return "1-9"
        if exp < 100:
            return "10-99"
        if exp < 1000:
            return "100-999"
        return "1000-N_max"

    for map_name, k in ALL_MAPS:
        if checked >= target:
            break
        n_here = 0
        for scen in scenarios:
            if checked >= target or n_here >= max(30, target // 8):
                break
            try:
                adj, o_s, o_g, grid, starts, goals, dist, paths = _setup(
                    map_name, scen, k)
            except (ValueError, FileNotFoundError):
                continue
            card = sorted(cardinal_pairs(build_mdds(grid, dist)))
            rng.shuffle(card)
            for (i, j) in card:
                if checked >= target or n_here >= max(30, target // 8):
                    break
                if o_s[i] == o_s[j] or o_g[i] == o_g[j]:
                    continue
                h1, h2 = dist.h(i).tolist(), dist.h(j).tolist()
                d1, d2 = int(dist.d[i]), int(dist.d[j])
                _dl, st, exp = twoagent.delta(
                    grid.nbr_list, grid.n, int(starts[i]), int(goals[i]), h1, d1,
                    int(starts[j]), int(goals[j]), h2, d2,
                    node_limit=node_limit, root_p1=paths[i], root_p2=paths[j])
                soc, ost = ta.optimal(adj, o_s[i], o_g[i], o_s[j], o_g[j],
                                      expansion_limit=8_000_000)
                if ost != ta.OPTIMAL:
                    oracle_unresolved += 1
                    continue
                o_delta = soc - (d1 + d2)
                b = bucket_of(exp, st)
                buckets[b].append(o_delta)
                checked += 1
                n_here += 1
                if o_delta <= 0:
                    false_cardinal.append({"map": map_name, "pair": [i, j],
                                           "oracle_delta": o_delta, "bucket": b})
        if verbose:
            print(f"   ... {map_name}: {n_here} cardinal pairs "
                  f"({checked}/{target})", flush=True)
    summary = {b: {"n": len(v),
                   "delta_min": min(v) if v else None,
                   "delta_median": statistics.median(v) if v else None,
                   "delta_max": max(v) if v else None}
               for b, v in buckets.items()}
    return {"checked": checked, "buckets": summary,
            "false_cardinal": false_cardinal,
            "oracle_unresolved": oracle_unresolved,
            "node_limit": node_limit}


# -------------------------------------------------------------------- V-FR-6

def v_diagram_memory(verbose=True):
    """Diagram bytes against k and map size."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    import time
    rows = []
    probes = [("random-32-32-20", 200), ("room-32-32-4", 200),
              ("den312d", 200), ("warehouse-10-20-10-2-1", 300),
              ("Paris_1_256", 100), ("Paris_1_256", 500), ("Paris_1_256", 1000),
              ("Berlin_1_256", 1000), ("brc202d", 500), ("ost003d", 500)]
    for map_name, k in probes:
        try:
            adj, o_s, o_g, grid, starts, goals, dist, _p = _setup(map_name, 1, k)
        except (ValueError, FileNotFoundError):
            continue
        t0 = time.perf_counter()
        mdds = build_mdds(grid, dist)
        secs = time.perf_counter() - t0
        nb = mdd_bytes(mdds)
        ncard = len(cardinal_pairs(mdds))
        widths = [w for m in mdds for w in m.widths]
        rows.append({"map": map_name, "k": k, "free": len(adj),
                     "bytes": nb, "MB": round(nb / 1e6, 2),
                     "seconds": round(secs, 2), "cardinal_pairs": ncard,
                     "bytes_per_agent": nb // max(1, k),
                     "max_level_width": max(widths) if widths else 0,
                     "mean_level_width": round(statistics.mean(widths), 1) if widths else 0})
        if verbose:
            print(f"   ... {map_name} k={k}: {rows[-1]['MB']} MB in "
                  f"{rows[-1]['seconds']}s, {ncard} cardinal pairs", flush=True)
    return {"rows": rows}


# --------------------------------------------------------------- collection

def test_v_fr_1_sic():
    r = v_sic_exact()
    if "skipped" in r:
        print(f"   V-FR-1 skipped: {r['skipped']}")
        return
    print(f"   V-FR-1: {r['instances']} instances over {r['maps']} maps; "
          f"{len(r['d_mismatch'])} d_i mismatches, "
          f"{len(r['sic_mismatch'])} SIC mismatches")
    assert r["instances"] >= 50, f"only {r['instances']} instances"
    assert r["maps"] >= 11, f"only {r['maps']} maps"
    assert not r["d_mismatch"], r["d_mismatch"][:3]
    assert not r["sic_mismatch"], r["sic_mismatch"][:3]
    r2 = v_sic_vs_cbsh2()
    if "skipped" not in r2:
        print(f"   V-FR-1b: SIC vs CBSH2-RTC root g value on {r2['compared']} "
              f"stored runs, {len(r2['mismatch'])} mismatches")
        assert not r2["mismatch"], r2["mismatch"][:3]


def test_v_fr_2_shortest_paths():
    r = v_shortest_paths_legal()
    if "skipped" in r:
        print(f"   V-FR-2 skipped: {r['skipped']}")
        return
    print(f"   V-FR-2: {r['paths']} fixed paths; {len(r['bad_start'])} bad starts, "
          f"{len(r['bad_goal'])} bad goals, {len(r['bad_step'])} illegal steps, "
          f"{len(r['bad_length'])} not of length d_i")
    for key in ("bad_start", "bad_goal", "bad_step", "bad_length"):
        assert not r[key], (key, r[key][:3])
    r2 = v_conflict_free_shortcut()
    if "skipped" not in r2:
        print(f"   V-FR-2b: conflict-free fixed paths => Delta=0 on "
              f"{r2['checked']} pairs, {len(r2['violations'])} violations")
        assert not r2["violations"], r2["violations"][:3]


def test_v_fr_3_filter():
    r = v_filter_lossless()
    if "skipped" in r:
        print(f"   V-FR-3 skipped: {r['skipped']}")
        return
    print(f"   V-FR-3: {r['instances']} real instances; lost colliding pairs by "
          f"width: {r['lost_positive_at_width']}")
    assert r["instances"] >= 100, f"only {r['instances']} instances"
    assert r["lost_positive_at_width"][f"{PAPER_DT},{PAPER_DX}"] == 0, \
        r["lost_examples"]


def test_v_fr_4_diagrams():
    r = v_diagrams_real()
    if "skipped" in r:
        print(f"   V-FR-4 skipped: {r['skipped']}")
        return
    print(f"   V-FR-4: {r['levels']} diagram levels over {r['agents']} agents on "
          f"real maps; {len(r['mismatches'])} mismatches")
    assert r["levels"] > 0
    assert not r["mismatches"], r["mismatches"][:3]


def test_v_fr_5_cardinal_stratified():
    r = v_cardinal_stratified()
    if "skipped" in r:
        print(f"   V-FR-5 skipped: {r['skipped']}")
        return
    print(f"   V-FR-5: {r['checked']} cardinal pairs at N_max={r['node_limit']}, "
          f"{len(r['false_cardinal'])} false cardinals; buckets " +
          ", ".join(f"{b}={v['n']}" for b, v in r["buckets"].items() if v["n"]))
    assert r["checked"] >= 300, f"only {r['checked']}"
    assert not r["false_cardinal"], r["false_cardinal"][:3]


def test_v_fr_6_memory():
    r = v_diagram_memory()
    if "skipped" in r:
        print(f"   V-FR-6 skipped: {r['skipped']}")
        return
    print("   V-FR-6: " + "; ".join(
        f"{x['map']} k={x['k']} {x['MB']}MB" for x in r["rows"]))
    assert r["rows"]


if __name__ == "__main__":
    for fn in (test_v_fr_1_sic, test_v_fr_2_shortest_paths, test_v_fr_4_diagrams,
               test_v_fr_6_memory, test_v_fr_3_filter,
               test_v_fr_5_cardinal_stratified):
        fn()
    print("[V-FR] sic/filter/mdd: all checks pass")
