#!/usr/bin/env python3
"""Robustness probe: is the corridor ceiling an artifact of the family's shape?

NOT part of the method's pipeline and not read by any table.  Section 5 proves
its result for one family: a corridor v_0..v_{4n} with a single pendant at
v_{2n} and two blocks of n agents that must exchange ends.  Several structural
choices there are free, and one may ask whether the O(1/n) share is a
property of pairwise evidence or of that particular drawing.

This script rebuilds the family with one choice changed at a time and computes
every quantity exactly, from verify/oracles, which imports nothing from
pairdual/.  Exactness costs size: C* comes from a joint-state search, so only
n <= 3 (six agents) is reachable, the same ceiling the method's own verification
has.  Read the rows as a direction, not as a proof.

    python3 scripts/53_corridor_variants.py

Baseline rows must reproduce results/corridor_verify.csv: shares 1.000, 0.240
and 0.108 at n = 1, 2, 3.  A variant that keeps the share near one identifies a
structural feature the ceiling depends on.
"""
import os
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from verify.oracles.two_agent import optimal_dijkstra
from verify.oracles.multi_agent import optimal as k_optimal
from verify.oracles.ewmvc import ewmvc

def path_graph(M, pendants):
    """v_0..v_M plus one pendant hung on each vertex in `pendants`."""
    nbr = {x: set() for x in range(M + 1)}
    for x in range(M):
        nbr[x].add(x + 1); nbr[x + 1].add(x)
    nxt = M + 1
    for v in pendants:
        nbr[nxt] = {v}; nbr[v].add(nxt); nxt += 1
    return {v: tuple(sorted(s)) for v, s in nbr.items()}

def dist_map(adj, src):
    d = {src: 0}; q = deque([src])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in d:
                d[w] = d[u] + 1; q.append(w)
    return d

def instance(n, c=4, pendant_at=None, right=None):
    """L_1..L_n travel right, R_1..R_right travel left, over a corridor of cn."""
    M = c * n
    right = n if right is None else right
    pend = [M // 2] if pendant_at is None else pendant_at
    adj = path_graph(M, pend)
    starts, goals = [], []
    for i in range(1, n + 1):
        starts.append(i - 1); goals.append(M - n + i)
    for j in range(1, right + 1):
        starts.append(M + 1 - j); goals.append(n - j)
    return adj, starts, goals

def measure(name, n, adj, starts, goals, limit=1_500_000):
    k = len(starts)
    d = [dist_map(adj, g)[s] for s, g in zip(starts, goals)]
    sic = sum(d)
    edges = []
    for a in range(k):
        for b in range(a + 1, k):
            soc, st = optimal_dijkstra(adj, starts[a], goals[a], starts[b], goals[b])
            if st != "optimal":
                return None
            w = soc - (d[a] + d[b])
            if w > 0: edges.append((w, a, b))
    cover = ewmvc(edges) if edges else 0
    t0 = time.time()
    soc, st = k_optimal(adj, starts, goals, state_limit=limit)
    if st != "optimal":
        return dict(name=name, n=n, k=k, sic=sic, cover=cover, npos=len(edges),
                    weight=sum(w for w, _a, _b in edges), delay=None, share=None,
                    secs=time.time() - t0, status=st)
    delay = soc - sic
    return dict(name=name, n=n, k=k, sic=sic, cover=cover, npos=len(edges),
                weight=sum(w for w, _a, _b in edges), delay=delay,
                share=(cover / delay if delay else None),
                secs=time.time() - t0, status="optimal")

def pendant_scan(max_n=2, out="results/corridor_pendant_scan.csv"):
    """Where may the passing place sit, and does its position change anything?

    Section 5 hangs the pendant on v_{2n} and says nothing about that choice.
    This rebuilds I_n with the pendant on every corridor vertex in turn and
    records, for each, whether the instance has a solution at all and what the
    delay, the complete cover and the share are when it does.
    """
    import csv as _csv
    rows = []
    for n in range(1, max_n + 1):
        for x in range(0, 4 * n + 1):
            adj, s, g = instance(n, pendant_at=[x])
            r = measure(f"p@v{x}", n, adj, s, g, limit=2_000_000)
            if r is None:
                rows.append(dict(n=n, pendant=x, status="pair unsolvable",
                                 sic="", delay="", cover="", share=""))
                continue
            rows.append(dict(n=n, pendant=x, status=r["status"], sic=r["sic"],
                             delay=r["delay"] if r["delay"] is not None else "",
                             cover=r["cover"],
                             share=("%.4f" % r["share"]) if r["share"] is not None else ""))
            print(f"n={n} p@v{x}: {rows[-1]['status']} delay={rows[-1]['delay']} "
                  f"cover={rows[-1]['cover']} share={rows[-1]['share']}", flush=True)
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), out)
    with open(path, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=["n", "pendant", "status", "sic",
                                            "delay", "cover", "share"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)
    return rows


VARIANTS = {
  "baseline (paper)":        lambda n: instance(n),
  "pendant off-center":      lambda n: instance(n, pendant_at=[n]),
  "two passing places":      lambda n: instance(n, pendant_at=[n, 3 * n]),
  "a passing place everywhere": lambda n: instance(n, pendant_at=list(range(4 * n + 1))),
  "corridor 6n":             lambda n: instance(n, c=6),
  "one agent travels left":  lambda n: instance(n, right=1),
}
if "--scan" in sys.argv:
    pendant_scan()
    sys.exit(0)

print(f"{'variant':30s} {'n':>2} {'k':>3} {'pairs':>6} {'weight':>7} "
      f"{'cover':>6} {'D':>6} {'cover/D':>8}  {'s':>6}")
for name, build in VARIANTS.items():
    for n in (1, 2, 3):
        adj, s, g = build(n)
        r = measure(name, n, adj, s, g)
        if r is None: print(f"{name:30s} {n:2d}  pair search not optimal", flush=True); continue
        sh = f"{r['share']:.3f}" if r["share"] is not None else r["status"]
        D = r["delay"] if r["delay"] is not None else "--"
        print(f"{name:30s} {n:2d} {r['k']:3d} {r['npos']:6d} {r['weight']:7d} "
              f"{r['cover']:6d} {str(D):>6} {sh:>8}  {r['secs']:6.1f}", flush=True)
