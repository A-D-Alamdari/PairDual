#!/usr/bin/env python3
"""Check the oracles' input path, and measure oracle 2 on real maps.

Three questions, none of which the tiny-grid cross-check can answer:

1.  Does the independent MovingAI reader agree with `pairdual.bench`?  If it
    does not, every later comparison is confounded: a disagreement about `L`
    would be indistinguishable from a disagreement about which instance was
    being solved.  This is the one place the oracles are deliberately compared
    against the project, and it is about the INPUT, not the answer.

2.  Is the scenario file's `optimal_length` usable as a check on d_i?  No -- the
    map header says `type octile` and that column is the 8-connected distance
    with diagonal sqrt(2), while Section 3's edge relation here is 4-connected.
    The usable statement is the inequality d_4 >= octile, and it is checked.

3.  How fast is the A* two-agent oracle on a real map?  The checks need 300 real
    pairs; if the oracle cost seconds each that would dominate the run.

Run: python3 verify/oracles/realmap_check.py
"""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from verify.oracles import movingai as mi          # noqa: E402
from verify.oracles import two_agent as ta         # noqa: E402

MAPS = [("random-32-32-20", 200), ("room-32-32-4", 200), ("den312d", 200),
        ("warehouse-10-20-10-2-1", 300), ("empty-32-32", 200),
        ("maze-32-32-2", 150)]


def reader_agreement():
    import numpy as np                                    # noqa: F401
    from pairdual.bench import load_map, load_scen, make_instance
    from pairdual.sic import compute_distances
    rows = []
    for m, k in MAPS:
        mp, sp = mi.default_paths(ROOT, m, 1)
        adj, _h, _w = mi.load_map(mp)
        o_s, o_g = mi.instance(adj, mi.load_scen(sp), k)

        grid = load_map(m)
        starts, goals = make_instance(grid, load_scen(m, 1), k)
        dist = compute_distances(grid, starts, goals)
        rc = {}
        for r in range(grid.height):
            for c in range(grid.width):
                nid = int(grid.node_id[r, c])
                if nid >= 0:
                    rc[nid] = (r, c)
        mine = [ta._single_agent_dist(adj, o_g[i]).get(o_s[i]) for i in range(k)]
        proj = [int(v) for v in dist.d]
        rows.append({
            "map": m, "k": k,
            "free_oracle": len(adj), "free_project": int(grid.n),
            "free_same": len(adj) == grid.n,
            "startgoal_same": ([rc[int(v)] for v in starts] == o_s and
                               [rc[int(v)] for v in goals] == o_g),
            "d_same": mine == proj,
            "sic_oracle": sum(mine), "sic_project": sum(proj),
        })
    return rows


def octile_relation(map_name="random-32-32-20", n=200):
    mp, sp = mi.default_paths(ROOT, map_name, 1)
    adj, _h, _w = mi.load_map(mp)
    below = equal = above = unreachable = 0
    for (s, g, opt) in mi.load_scen(sp)[:n]:
        d = ta._single_agent_dist(adj, g)
        if s not in d:
            unreachable += 1
            continue
        if d[s] < opt - 1e-9:
            below += 1
        elif abs(d[s] - opt) < 1e-9:
            equal += 1
        else:
            above += 1
    return {"map": map_name, "n": n, "below_octile": below,
            "equal": equal, "above": above, "unreachable": unreachable}


def astar_cost(pairs_per_map=25, seed=7, limit=2_000_000):
    rng = random.Random(seed)
    rows = []
    for m, k in MAPS:
        mp, sp = mi.default_paths(ROOT, m, 1)
        adj, _h, _w = mi.load_map(mp)
        starts, goals = mi.instance(adj, mi.load_scen(sp), k)
        times, exps, statuses = [], [], {}
        for _ in range(pairs_per_map):
            i, j = rng.sample(range(k), 2)
            if starts[i] == starts[j] or goals[i] == goals[j]:
                continue
            t0 = time.perf_counter()
            _soc, st, e = ta.optimal_astar(adj, starts[i], goals[i],
                                           starts[j], goals[j],
                                           expansion_limit=limit)
            times.append(time.perf_counter() - t0)
            exps.append(e)
            statuses[st] = statuses.get(st, 0) + 1
        rows.append({
            "map": m, "k": k, "free": len(adj), "pairs": len(times),
            "median_ms": round(statistics.median(times) * 1000, 2),
            "worst_ms": round(max(times) * 1000, 1),
            "median_expansions": int(statistics.median(exps)),
            "worst_expansions": max(exps),
            "statuses": statuses,
        })
    return rows


def main():
    out = {}
    print("1. independent reader vs pairdual.bench")
    out["reader"] = reader_agreement()
    for r in out["reader"]:
        print(f"   {r['map']:26s} free {r['free_oracle']:5d}/{r['free_project']:5d} "
              f"{'ok' if r['free_same'] else 'DIFFER'}  start/goal "
              f"{'ok' if r['startgoal_same'] else 'DIFFER'}  d_i "
              f"{'ok' if r['d_same'] else 'DIFFER'}  SIC "
              f"{r['sic_oracle']}/{r['sic_project']}")

    print("2. scen optimal_length is octile; the usable relation is d_4 >= octile")
    out["octile"] = octile_relation()
    o = out["octile"]
    print(f"   {o['n']} agents: {o['below_octile']} below (violations), "
          f"{o['equal']} equal, {o['above']} above")

    print("3. A* two-agent oracle on real pairs")
    out["astar"] = astar_cost()
    for r in out["astar"]:
        print(f"   {r['map']:26s} free {r['free']:5d}  median {r['median_ms']:7.2f} ms  "
              f"worst {r['worst_ms']:8.1f} ms  expansions "
              f"{r['median_expansions']:6d}/{r['worst_expansions']:8d}  {r['statuses']}")

    bad = [r for r in out["reader"]
           if not (r["free_same"] and r["startgoal_same"] and r["d_same"])]
    bad += [] if out["octile"]["below_octile"] == 0 else ["octile"]
    path = os.path.join(ROOT, "verify", "logs", "01", "realmap.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"\nwritten to {path}")
    print("INPUT PATH: oracle and project agree" if not bad
          else "INPUT PATH: DISAGREEMENT ABOVE")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
