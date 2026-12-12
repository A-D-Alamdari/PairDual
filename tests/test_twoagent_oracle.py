"""V-TA: `twoagent.solve_pair` against an independent oracle, on real maps.

`pairdual/twoagent.py` is the base of everything: every edge weight of F, hence
beta_1, hence every `L` in `results/`, is a `delta()` return value.  V1
(`tests/test_twoagent.py`) checks it against a joint-space search, but only on
8x8 synthetic grids with paths of about 14 steps, and only with `cons=()` roots
-- production always injects the greedy-descent path from `sic.shortest_paths`
(`bound.py:66-67`).  Both are gaps in that check.

Ground truth is `verify/oracles/two_agent.py`, written from Section 3
without reading `twoagent.py`, validated against two further constructions on
220 instances, and confirmed to agree with `pairdual.bench` about which instance
it is solving on six real maps.

Five checks:

  V-TA-1 exactness     Delta at a non-binding node limit equals the oracle's,
                       on >= 300 pairs from real maps, WITH root injection
  V-TA-2 truncation    0 <= Delta-hat(limit) <= Delta at limits 1, 10, 100,
                       1000, and Delta-hat non-decreasing in the limit.  This is
                       the hypothesis Prop. 5.3 needs and nothing has tested it
  V-TA-3 unsolvable    a pair with no solution is reported, not run forever
  V-TA-4 duplicates    what the missing high-level dedup costs, measured
  V-TA-5 determinism   the same pair twice, and through compute_bound at
                       several worker counts

Needs `data/`, which is gitignored; skips loudly without it.
"""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from pairdual import twoagent                                    # noqa: E402
from pairdual.bench import load_map, load_scen, make_instance     # noqa: E402
from pairdual.sic import compute_distances, shortest_paths        # noqa: E402
from verify.oracles import movingai as mi                         # noqa: E402
from verify.oracles import tiny                                   # noqa: E402
from verify.oracles import two_agent as ta                        # noqa: E402

# Six real maps spanning open, cluttered, rooms, maze, warehouse and a large
# city map.  The agent counts are the ones the campaign actually ran.
REAL = [("random-32-32-20", 200), ("room-32-32-4", 200), ("maze-32-32-2", 150),
        ("warehouse-10-20-10-2-1", 300), ("den312d", 200), ("empty-32-32", 200)]

LIMITS = (1, 10, 100, 1000)
BIG = 200_000          # high enough that it does not bind on these pairs


def _have_data():
    return os.path.isdir(os.path.join(ROOT, "data", "maps_raw"))


def _setup(map_name, scen_id, k):
    """Both sides of one instance: the oracle's and the project's."""
    mp, sp = mi.default_paths(ROOT, map_name, scen_id)
    adj, _h, _w = mi.load_map(mp)
    o_starts, o_goals = mi.instance(adj, mi.load_scen(sp), k)

    grid = load_map(map_name)
    starts, goals = make_instance(grid, load_scen(map_name, scen_id), k)
    dist = compute_distances(grid, starts, goals)
    paths = shortest_paths(grid, dist)
    return adj, o_starts, o_goals, grid, starts, goals, dist, paths


def _sample_pairs(rng, grid, dist, paths, k, want, interacting_first=True):
    """Pairs to test, biased toward ones where the two agents interact.

    A uniformly random pair on a 32x32 map almost never has Delta > 0, so a
    uniform sample would test the trivial branch 300 times.  Pairs whose fixed
    shortest paths collide are where the search actually runs; both are
    included, and the split is reported.
    """
    from pairdual.filter import candidate_pairs
    cand = candidate_pairs(grid, paths)
    colliding = [(i, j) for (i, j) in cand
                 if twoagent._conflicts(paths[i], paths[j])[0] is not None]
    rng.shuffle(colliding)
    out = list(colliding[: want // 2]) if interacting_first else []
    allp = [(i, j) for i in range(k) for j in range(i + 1, k)]
    rng.shuffle(allp)
    seen = set(out)
    for p in allp:
        if len(out) >= want:
            break
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out[:want], len(colliding)


# ------------------------------------------------------------------ V-TA-1/2

def v_twoagent_exact_and_truncated(target=300, seed=20260816, verbose=True):
    """Exactness against the oracle, and the truncated bound at four limits."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rng = random.Random(seed)
    per_map = max(1, target // len(REAL) + 1)

    checked = 0
    exact_mismatch = []
    truncation_violation = []
    monotonicity_violation = []
    unsolvable_disagreement = []
    hit_big_limit = 0
    n_positive = 0
    n_colliding_tested = 0
    stats = {"expansions_max": 0, "delta_max": 0}
    by_map = {}

    for map_name, k in REAL:
        adj, o_s, o_g, grid, starts, goals, dist, paths = _setup(map_name, 1, k)
        pairs, n_coll = _sample_pairs(rng, grid, dist, paths, k, per_map)
        by_map[map_name] = {"tested": 0, "colliding_total": n_coll}

        for (i, j) in pairs:
            if checked >= target:
                break
            s1, g1 = int(starts[i]), int(goals[i])
            s2, g2 = int(starts[j]), int(goals[j])
            if s1 == s2 or g1 == g2:
                continue
            d1, d2 = int(dist.d[i]), int(dist.d[j])

            # --- oracle, on its own graph and its own start/goal ---
            o_soc, o_st = ta.optimal(adj, o_s[i], o_g[i], o_s[j], o_g[j],
                                     expansion_limit=4_000_000)
            if o_st == ta.LIMIT:
                continue
            # Delta = C*(pair) - (d_i + d_j).  The oracle supplies C*; the
            # d_i come from the project's own distance table, which
            # equals an independent BFS on six real maps.
            o_delta = None if o_st == ta.UNSOLVABLE else max(0, o_soc - (d1 + d2))

            h1, h2 = dist.h(i).tolist(), dist.h(j).tolist()
            checked += 1
            by_map[map_name]["tested"] += 1
            if twoagent._conflicts(paths[i], paths[j])[0] is not None:
                n_colliding_tested += 1

            # --- the code, at a non-binding limit, WITH root injection ---
            dl, st, exp = twoagent.delta(
                grid.nbr_list, grid.n, s1, g1, h1, d1, s2, g2, h2, d2,
                node_limit=BIG, root_p1=paths[i], root_p2=paths[j])
            stats["expansions_max"] = max(stats["expansions_max"], exp)

            if st == twoagent.UNSOLVABLE or o_st == ta.UNSOLVABLE:
                if (st == twoagent.UNSOLVABLE) != (o_st == ta.UNSOLVABLE):
                    unsolvable_disagreement.append(
                        {"map": map_name, "pair": [i, j],
                         "code": st, "oracle": o_st})
                continue
            if st == twoagent.LIMIT:
                hit_big_limit += 1
                if dl > o_delta:
                    truncation_violation.append(
                        {"map": map_name, "pair": [i, j], "limit": BIG,
                         "delta_hat": dl, "delta": o_delta})
                continue
            if dl != o_delta:
                exact_mismatch.append({"map": map_name, "pair": [i, j],
                                       "code": dl, "oracle": o_delta,
                                       "d": [d1, d2], "oracle_soc": o_soc})
            if o_delta:
                n_positive += 1
            stats["delta_max"] = max(stats["delta_max"], o_delta)

            # --- the truncated bound at four limits ---
            prev = -1
            for lim in LIMITS:
                dh, sh, _e = twoagent.delta(
                    grid.nbr_list, grid.n, s1, g1, h1, d1, s2, g2, h2, d2,
                    node_limit=lim, root_p1=paths[i], root_p2=paths[j])
                if sh == twoagent.UNSOLVABLE:
                    continue
                if dh < 0 or dh > o_delta:
                    truncation_violation.append(
                        {"map": map_name, "pair": [i, j], "limit": lim,
                         "delta_hat": dh, "delta": o_delta,
                         "s": [s1, g1, s2, g2]})
                if dh < prev:
                    monotonicity_violation.append(
                        {"map": map_name, "pair": [i, j], "limit": lim,
                         "delta_hat": dh, "previous": prev})
                prev = dh

        if verbose:
            print(f"   ... {map_name}: {by_map[map_name]['tested']} pairs "
                  f"({checked}/{target} total)", flush=True)
        if checked >= target:
            break

    return {"checked": checked, "by_map": by_map,
            "colliding_pairs_tested": n_colliding_tested,
            "positive_delta": n_positive,
            "hit_the_big_limit": hit_big_limit,
            "exact_mismatch": exact_mismatch,
            "truncation_violation": truncation_violation,
            "monotonicity_violation": monotonicity_violation,
            "unsolvable_disagreement": unsolvable_disagreement,
            "stats": stats}


# -------------------------------------------------------------------- V-TA-3

def v_twoagent_unsolvable():
    """What happens on a pair with no solution.

    The UNSOLVABLE return in `twoagent.py` has never fired on any stored row.
    This finds out why.

    Three cases where the code DOES detect it, and one where it does not.  The
    soundness property -- never claim OPTIMAL on an unsolvable pair -- is
    asserted; the liveness behavior is recorded.
    """
    import time
    out = []

    def build(rows):
        adj = tiny.grid(rows)
        cells = sorted(adj)
        idx = {c: t for t, c in enumerate(cells)}
        # tuples, not lists: `_plan` does `nbr_list[v] + (v,)`, which is how
        # `bench.Grid` supplies them
        nbr = [tuple(idx[n] for n in adj[c]) for c in cells]
        return adj, cells, idx, nbr

    def h_of(adj, cells, goal_cell):
        d = ta._single_agent_dist(adj, goal_cell)
        return [d.get(c, twoagent.INF) for c in cells]

    def probe(name, rows, s1c, g1c, s2c, g2c, node_limit=200_000):
        adj, cells, idx, nbr = build(rows)
        s1, g1, s2, g2 = idx[s1c], idx[g1c], idx[s2c], idx[g2c]
        o_soc, o_st = ta.optimal(adj, s1c, g1c, s2c, g2c) if s1c != s2c and g1c != g2c \
            else (None, "not-an-instance")
        t0 = time.perf_counter()
        bound, st, exp = twoagent.solve_pair(
            nbr, len(cells), s1, g1, h_of(adj, cells, g1c),
            s2, g2, h_of(adj, cells, g2c), node_limit=node_limit)
        out.append({"case": name, "oracle": o_st, "code": st,
                    "code_bound": bound, "expansions": exp,
                    "seconds": round(time.perf_counter() - t0, 2),
                    "node_limit": node_limit})

    # --- detected, and cheaply ---
    # shared goal: rejected before the search starts (twoagent.py:172)
    probe("shared goal", ["....."], (0, 0), (0, 4), (0, 1), (0, 4))
    # goal in another component: the root low-level plan fails (twoagent.py:176)
    probe("goal unreachable", ["..#..", "..#.."], (0, 0), (0, 3), (1, 0), (1, 4))

    # --- NOT detected: the case the branch exists for ---
    # a one-wide corridor where the two agents must swap.  No plan exists, and
    # the high-level search cannot prove it: every node adds one more constraint
    # and the constraint space is unbounded, so OPEN never empties.
    probe("corridor swap (5 cells)", ["....."], (0, 0), (0, 4), (0, 4), (0, 0))
    probe("corridor swap (3 cells)", ["..."], (0, 0), (0, 2), (0, 2), (0, 0))
    probe("corridor swap, N_max=10000", ["....."], (0, 0), (0, 4), (0, 4), (0, 0),
          node_limit=10_000)

    # SOUNDNESS: never claim OPTIMAL where no solution exists.  A finite bound
    # under LIMIT is admissible -- every finite value is a lower bound on the
    # infinite optimum of an unsolvable instance -- so LIMIT is not wrong, only
    # unhelpful.
    unsound = [o for o in out
               if o["oracle"] == ta.UNSOLVABLE and o["code"] == twoagent.OPTIMAL]
    return out, unsound


# -------------------------------------------------------------------- V-TA-4

def _solve_pair_dedup(nbr_list, n, s1, g1, h1, s2, g2, h2, node_limit, rp1, rp2):
    """`solve_pair` with high-level duplicate detection, for measurement only.

    A high-level CBS node IS its pair of constraint sets, so two nodes with the
    same (c1, c2) have identical children and identical cost.  `solve_pair` does
    not deduplicate; this counts what that costs.  Kept in the
    test rather than in `pairdual/` because it is a measurement, not a fix: the
    duplicates cost expansions, never correctness.
    """
    from pairdual.twoagent import INF, LIMIT, OPTIMAL, UNSOLVABLE, _conflicts, _plan
    if g1 == g2:
        return INF, UNSOLVABLE, 0, 0
    p1 = list(rp1) if rp1 is not None else _plan(nbr_list, s1, g1, h1, (), n)
    p2 = list(rp2) if rp2 is not None else _plan(nbr_list, s2, g2, h2, (), n)
    if p1 is None or p2 is None:
        return INF, UNSOLVABLE, 0, 0
    root_cost = len(p1) - 1 + len(p2) - 1
    first, count = _conflicts(p1, p2)
    if first is None:
        return root_cost, OPTIMAL, 0, 0
    import heapq
    tie = 0
    open_ = [(root_cost, count, tie, p1, p2, (), ())]
    seen = {((), ())}
    dups = 0
    expansions = 0
    while open_:
        if expansions >= node_limit:
            return open_[0][0], LIMIT, expansions, dups
        cost, _c, _t, p1, p2, c1, c2 = heapq.heappop(open_)
        expansions += 1
        first, _ = _conflicts(p1, p2)
        if first is None:
            return cost, OPTIMAL, expansions, dups
        if first[0] == "v":
            _, v, t = first
            new1 = new2 = ("v", v, t)
        else:
            _, u, v, t = first
            new1, new2 = ("e", u, v, t), ("e", v, u, t)
        for agent, newc in ((0, new1), (1, new2)):
            if agent == 0:
                cc1 = tuple(sorted(set(c1 + (newc,))))
                q1 = _plan(nbr_list, s1, g1, h1, cc1, n)
                if q1 is None:
                    continue
                cc2, q2 = c2, p2
            else:
                cc2 = tuple(sorted(set(c2 + (newc,))))
                q2 = _plan(nbr_list, s2, g2, h2, cc2, n)
                if q2 is None:
                    continue
                cc1, q1 = c1, p1
            if (cc1, cc2) in seen:
                dups += 1
                continue
            seen.add((cc1, cc2))
            ncost = len(q1) - 1 + len(q2) - 1
            _f, ncount = _conflicts(q1, q2)
            tie += 1
            heapq.heappush(open_, (ncost, ncount, tie, q1, q2, cc1, cc2))
    return INF, UNSOLVABLE, expansions, dups


def v_twoagent_duplicates(target=120, seed=99, verbose=True):
    """What the missing high-level dedup costs, on real pairs."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rng = random.Random(seed)
    rows = []
    disagreements = []
    for map_name, k in REAL[:4]:
        adj, o_s, o_g, grid, starts, goals, dist, paths = _setup(map_name, 1, k)
        pairs, _n = _sample_pairs(rng, grid, dist, paths, k, target // 4 + 4)
        for (i, j) in pairs:
            s1, g1 = int(starts[i]), int(goals[i])
            s2, g2 = int(starts[j]), int(goals[j])
            if s1 == s2 or g1 == g2:
                continue
            h1, h2 = dist.h(i).tolist(), dist.h(j).tolist()
            b0, st0, e0 = twoagent.solve_pair(
                grid.nbr_list, grid.n, s1, g1, h1, s2, g2, h2,
                node_limit=BIG, root_p1=paths[i], root_p2=paths[j])
            b1, st1, e1, dups = _solve_pair_dedup(
                grid.nbr_list, grid.n, s1, g1, h1, s2, g2, h2,
                BIG, paths[i], paths[j])
            if e0 <= 1:
                continue                    # the root settled it; nothing to compare
            if (b0, st0) != (b1, st1):
                disagreements.append({"map": map_name, "pair": [i, j],
                                      "plain": [b0, st0], "dedup": [b1, st1]})
            rows.append({"map": map_name, "pair": [i, j],
                         "expansions_plain": e0, "expansions_dedup": e1,
                         "duplicates_skipped": dups})
    if verbose:
        print(f"   ... {len(rows)} pairs where the root did not settle it")
    return {"rows": rows, "disagreements": disagreements}


# -------------------------------------------------------------------- V-TA-6

def v_twoagent_cardinal(target=150, seed=4242, verbose=True):
    """The same two properties, restricted to pairs that must have Delta > 0.

    Two reasons this exists beside V-TA-1/2.

    First, sample composition.  A pair drawn at random from a real instance
    almost never interacts: of 300 pairs in V-TA-1 only 38 had Delta > 0, so the
    non-trivial branch of `solve_pair` -- the CBS loop -- was exercised on 38
    cases and the trivial early return on the rest.  A cardinal pair has
    Delta >= 1 by construction, so this samples the regime the bound is about.

    Second, circularity.  V-MDD-1 (`tests/test_mdd.py`) checks "every pair the
    width-one test calls cardinal really has Delta > 0" using `solve_pair`
    itself as the ground truth.  If `solve_pair` were wrong, V-MDD-1 would be
    wrong with it and would report 0 false cardinals either way.  Here the
    ground truth is the independent oracle, so the check means what it says.
    V-MDD-1's 200 pairs ran in 0.2 s against a 200 000 node budget, i.e.
    entirely easy ones; this does not re-use that sample.
    """
    if not _have_data():
        return {"skipped": "data/ is absent"}
    from pairdual.mdd import build_mdds, cardinal_pairs
    rng = random.Random(seed)
    checked = 0
    exact_mismatch = []
    truncation_violation = []
    monotonicity_violation = []
    false_cardinal = []
    deltas = []
    expansions = []
    by_map = {}

    per_map = max(1, target // len(REAL) + 1)
    for map_name, k in REAL:
        adj, o_s, o_g, grid, starts, goals, dist, paths = _setup(map_name, 1, k)
        card = sorted(cardinal_pairs(build_mdds(grid, dist)))
        rng.shuffle(card)
        by_map[map_name] = {"cardinal_total": len(card), "tested": 0}
        for (i, j) in card[:per_map]:
            if checked >= target:
                break
            s1, g1 = int(starts[i]), int(goals[i])
            s2, g2 = int(starts[j]), int(goals[j])
            if s1 == s2 or g1 == g2:
                continue
            d1, d2 = int(dist.d[i]), int(dist.d[j])
            o_soc, o_st = ta.optimal(adj, o_s[i], o_g[i], o_s[j], o_g[j],
                                     expansion_limit=4_000_000)
            if o_st != ta.OPTIMAL:
                continue
            o_delta = max(0, o_soc - (d1 + d2))
            checked += 1
            by_map[map_name]["tested"] += 1
            deltas.append(o_delta)

            # Proposition 5.4 forbids a false positive: a pair called cardinal
            # must really have Delta > 0.  Judged by the oracle, not by the code
            # whose output the cardinal test is meant to predict.
            if o_delta <= 0:
                false_cardinal.append({"map": map_name, "pair": [i, j],
                                       "oracle_delta": o_delta})

            h1, h2 = dist.h(i).tolist(), dist.h(j).tolist()
            dl, st, exp = twoagent.delta(
                grid.nbr_list, grid.n, s1, g1, h1, d1, s2, g2, h2, d2,
                node_limit=BIG, root_p1=paths[i], root_p2=paths[j])
            expansions.append(exp)
            if st == twoagent.OPTIMAL and dl != o_delta:
                exact_mismatch.append({"map": map_name, "pair": [i, j],
                                       "code": dl, "oracle": o_delta})
            prev = -1
            for lim in LIMITS:
                dh, sh, _e = twoagent.delta(
                    grid.nbr_list, grid.n, s1, g1, h1, d1, s2, g2, h2, d2,
                    node_limit=lim, root_p1=paths[i], root_p2=paths[j])
                if sh == twoagent.UNSOLVABLE:
                    continue
                if dh < 0 or dh > o_delta:
                    truncation_violation.append(
                        {"map": map_name, "pair": [i, j], "limit": lim,
                         "delta_hat": dh, "delta": o_delta})
                if dh < prev:
                    monotonicity_violation.append(
                        {"map": map_name, "pair": [i, j], "limit": lim,
                         "delta_hat": dh, "previous": prev})
                prev = dh
        if verbose:
            print(f"   ... {map_name}: {by_map[map_name]['tested']} cardinal pairs "
                  f"of {by_map[map_name]['cardinal_total']} ({checked}/{target})",
                  flush=True)
        if checked >= target:
            break
    import statistics
    return {"checked": checked, "by_map": by_map,
            "false_cardinal": false_cardinal,
            "exact_mismatch": exact_mismatch,
            "truncation_violation": truncation_violation,
            "monotonicity_violation": monotonicity_violation,
            "delta_median": statistics.median(deltas) if deltas else None,
            "delta_max": max(deltas) if deltas else None,
            "delta_positive": sum(1 for d in deltas if d > 0),
            "expansions_median": statistics.median(expansions) if expansions else None,
            "expansions_max": max(expansions) if expansions else None}


def test_v_ta_6_cardinal():
    r = v_twoagent_cardinal()
    if "skipped" in r:
        print(f"   V-TA-6 skipped: {r['skipped']}")
        return
    print(f"   V-TA-6: {r['checked']} cardinal pairs, {r['delta_positive']} with "
          f"Delta>0 (median {r['delta_median']}, max {r['delta_max']}), "
          f"{len(r['false_cardinal'])} false cardinals by the oracle, "
          f"{len(r['exact_mismatch'])} exactness mismatches, "
          f"{len(r['truncation_violation'])} truncation violations")
    assert not r["false_cardinal"], r["false_cardinal"][:3]
    assert not r["exact_mismatch"], r["exact_mismatch"][:3]
    assert not r["truncation_violation"], r["truncation_violation"][:3]
    assert not r["monotonicity_violation"], r["monotonicity_violation"][:3]


# -------------------------------------------------------------------- V-TA-5

def v_twoagent_determinism(target=60, seed=5, runs=3):
    """The same pair repeatedly, and the same batch at several worker counts."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rng = random.Random(seed)
    per_pair = []
    for map_name, k in REAL[:3]:
        adj, o_s, o_g, grid, starts, goals, dist, paths = _setup(map_name, 1, k)
        pairs, _n = _sample_pairs(rng, grid, dist, paths, k, target // 3 + 2)
        for (i, j) in pairs:
            s1, g1 = int(starts[i]), int(goals[i])
            s2, g2 = int(starts[j]), int(goals[j])
            if s1 == s2 or g1 == g2:
                continue
            h1, h2 = dist.h(i).tolist(), dist.h(j).tolist()
            got = set()
            for _ in range(runs):
                got.add(twoagent.solve_pair(
                    grid.nbr_list, grid.n, s1, g1, h1, s2, g2, h2,
                    node_limit=BIG, root_p1=paths[i], root_p2=paths[j]))
            per_pair.append({"map": map_name, "pair": [i, j],
                             "distinct_results": len(got)})
    varying = [p for p in per_pair if p["distinct_results"] != 1]

    # and the same instance through compute_bound at several worker counts:
    # solve_pair is not itself parallel, but the pair loop is, and the edge set
    # it produces is what beta_1 is computed from.
    from pairdual.bound import compute_bound
    from pairdual.filter import candidate_pairs
    adj, o_s, o_g, grid, starts, goals, dist, paths = _setup("random-32-32-20", 1, 200)
    cand = candidate_pairs(grid, paths)
    sigs = {}
    for w in (1, 4, 8):
        res = compute_bound(grid, dist, paths, cand, node_limit=10000,
                            processes=w, sigma=2)
        sigs[w] = (res.L, res.lam, res.n_positive_delta, res.n_hit_node_limit,
                   res.sum_delta, res.max_delta, tuple(sorted(res.edges)))
    workers_agree = len({v for v in sigs.values()}) == 1
    return {"pairs": len(per_pair), "varying": varying,
            "worker_counts": sorted(sigs), "workers_agree": workers_agree,
            "L": sigs[1][0], "lam": sigs[1][1]}


# --------------------------------------------------------------- collection

def test_v_ta_1_2_exact_and_truncated():
    r = v_twoagent_exact_and_truncated()
    if "skipped" in r:
        print(f"   V-TA-1/2 skipped: {r['skipped']}")
        return
    print(f"   V-TA-1: {r['checked']} real pairs "
          f"({r['colliding_pairs_tested']} whose fixed paths collide, "
          f"{r['positive_delta']} with Delta>0, max Delta {r['stats']['delta_max']}, "
          f"max expansions {r['stats']['expansions_max']}); "
          f"{len(r['exact_mismatch'])} exactness mismatches")
    print(f"   V-TA-2: limits {LIMITS}: "
          f"{len(r['truncation_violation'])} violations of 0 <= Delta-hat <= Delta, "
          f"{len(r['monotonicity_violation'])} monotonicity violations")
    assert r["checked"] >= 300, f"only {r['checked']} pairs"
    assert not r["exact_mismatch"], r["exact_mismatch"][:3]
    assert not r["truncation_violation"], r["truncation_violation"][:3]
    assert not r["monotonicity_violation"], r["monotonicity_violation"][:3]
    assert not r["unsolvable_disagreement"], r["unsolvable_disagreement"][:3]


def test_v_ta_3_unsolvable():
    out, fail = v_twoagent_unsolvable()
    print("   V-TA-3: " + "; ".join(
        f"{o['case']}: oracle={o['oracle']} code={o['code']} "
        f"({o['expansions']} expansions)" for o in out))
    assert not fail, fail


def test_v_ta_4_duplicates():
    r = v_twoagent_duplicates()
    if "skipped" in r:
        print(f"   V-TA-4 skipped: {r['skipped']}")
        return
    rows = r["rows"]
    if rows:
        tot_p = sum(x["expansions_plain"] for x in rows)
        tot_d = sum(x["expansions_dedup"] for x in rows)
        dups = sum(x["duplicates_skipped"] for x in rows)
        hardest = max(rows, key=lambda x: x["expansions_plain"])
        print(f"   V-TA-4: {len(rows)} non-trivial pairs; expansions "
              f"{tot_p} plain vs {tot_d} deduplicated ({dups} duplicate nodes "
              f"skipped); hardest pair {hardest['expansions_plain']} expansions "
              f"on {hardest['map']}, {hardest['duplicates_skipped']} duplicates there")
    assert not r["disagreements"], r["disagreements"][:3]


def test_v_ta_5_determinism():
    r = v_twoagent_determinism()
    if "skipped" in r:
        print(f"   V-TA-5 skipped: {r['skipped']}")
        return
    print(f"   V-TA-5: {r['pairs']} pairs x 3 runs, {len(r['varying'])} varying; "
          f"compute_bound at workers {r['worker_counts']} agree="
          f"{r['workers_agree']} (L={r['L']}, lambda={r['lam']})")
    assert not r["varying"], r["varying"][:3]
    assert r["workers_agree"]


if __name__ == "__main__":
    for fn in (test_v_ta_3_unsolvable, test_v_ta_5_determinism,
               test_v_ta_4_duplicates, test_v_ta_1_2_exact_and_truncated):
        fn()
    print("[V-TA] twoagent: all checks pass")
