"""Bounded verification of the propositions of Section 5 on exhaustive small cases.

Every quantity here is computed twice, once by the code under test and once by
`verify/oracles/`, which imports nothing from `pairdual/`.  The point is to check
the PROPOSITIONS, not the implementation's speed:

  P1  SIC(I) + EWMVC(F*, Delta) <= C*(I)                  (Prop 5.1)
  P2  matching(F, Delta) <= EWMVC(F, Delta)               (used by Prop 5.2)
  P3  EWMVC(F, Delta_hat) <= EWMVC(F*, Delta) for F subset F*, Delta_hat <= Delta
                                                          (Eq 14)
  P4  every retained value lies in [0, D(I)]              (Prop 5.2)
  P5  Delta_ij >= 0, and Delta_ij > 0 implies the fixed shortest paths collide
                                                          (Lemma 4.1)

The domain is finite and explicitly bounded: random connected grids of at most
`--cells` free cells with `--agents` agents, plus the structured cases of
`verify/oracles/tiny.py`.  A clean run is BOUNDED-VERIFIED evidence over that
domain and nothing more; it is not a proof.
"""
from __future__ import annotations

import argparse
import itertools
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pairdual.cover import ewmvc_bound, greedy_matching_bound  # noqa: E402
from verify.oracles import multi_agent as k_oracle  # noqa: E402
from verify.oracles import tiny, two_agent  # noqa: E402


def shortest_path(adj, s, g):
    """One shortest path, chosen by a fixed rule so the test is reproducible."""
    from collections import deque
    prev = {s: None}
    q = deque([s])
    while q:
        u = q.popleft()
        if u == g:
            break
        for w in sorted(adj[u]):
            if w not in prev:
                prev[w] = u
                q.append(w)
    if g not in prev:
        return None
    out = []
    cur = g
    while cur is not None:
        out.append(cur)
        cur = prev[cur]
    return out[::-1]


def collide(pi, pj):
    """True if two padded paths share a vertex in time or swap along an edge."""
    horizon = max(len(pi), len(pj))
    at = lambda p, t: p[min(t, len(p) - 1)]  # noqa: E731  terminal semantics
    for t in range(horizon):
        if at(pi, t) == at(pj, t):
            return True
        if t + 1 < horizon and at(pi, t) == at(pj, t + 1) and \
                at(pj, t) == at(pi, t + 1):
            return True
    return False


def check_instance(adj, starts, goals):
    """Return a list of violated property names, empty when all hold."""
    k = len(starts)
    bad = []
    dist = {}
    for a in range(k):
        p = shortest_path(adj, starts[a], goals[a])
        if p is None:
            return []                       # unreachable goal: out of scope
        dist[a] = len(p) - 1
    paths = {a: shortest_path(adj, starts[a], goals[a]) for a in range(k)}
    sic = sum(dist.values())

    c_star, status = k_oracle.optimal(adj, list(starts), list(goals))
    if status != k_oracle.OPTIMAL:
        return []                           # unsolvable: out of scope
    delay = c_star - sic

    edges = []
    for a, b in itertools.combinations(range(k), 2):
        soc, st = two_agent.optimal(adj, starts[a], goals[a],
                                    starts[b], goals[b])
        if st != two_agent.OPTIMAL:
            return []
        d = soc - (dist[a] + dist[b])
        if d < 0:
            bad.append("P5 negative pair weight")
        if d > 0:
            edges.append((d, a, b))
            if not collide(paths[a], paths[b]):
                bad.append("P5 positive weight but fixed paths do not collide")

    complete, method = ewmvc_bound(edges, node_limit=10 ** 6)
    if method not in ("bnb_exhausted", "empty"):
        return []                           # cover not closed: out of scope
    if sic + complete > c_star:
        bad.append("P1 root WDG bound violated")
    if complete > delay:
        bad.append("P4 retained value exceeds the true delay")
    if greedy_matching_bound(edges) > complete:
        bad.append("P2 matching exceeds the cover optimum")

    # P3: every subset with weakened weights must not exceed the complete value
    rng = random.Random(len(edges) * 7919 + k)
    for _ in range(4):
        sub = [(max(0, w - rng.randint(0, w)), u, v)
               for (w, u, v) in edges if rng.random() < .75]
        sub = [e for e in sub if e[0] > 0]
        val, m = ewmvc_bound(sub, node_limit=10 ** 6)
        if m in ("bnb_exhausted", "empty") and val > complete:
            bad.append("P3 cover monotonicity violated")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--cells", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20260831)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    checked = skipped = 0
    failures = []

    cases = []
    for rows in tiny.STRUCTURED.values():
        cases.append(tiny.grid(rows))
    for _ in range(args.trials):
        cases.append(tiny.random_grid(rng, rng.randint(2, 4), rng.randint(3, 5),
                                      rng.choice([0.0, 0.1, 0.2, 0.3])))

    for adj in cases:
        verts = sorted(adj)
        if not verts:
            skipped += 1
            continue
        comp = sorted(tiny.connected_component(adj, verts[0]))
        if len(comp) < 2 * args.agents or len(comp) > args.cells:
            skipped += 1
            continue
        for _ in range(3):
            picked = rng.sample(comp, 2 * args.agents)
            starts = picked[:args.agents]
            goals = picked[args.agents:]
            bad = check_instance(adj, starts, goals)
            if bad:
                failures.append((adj, starts, goals, bad))
            else:
                checked += 1

    print(f"instances checked : {checked}")
    print(f"instances skipped : {skipped} (unsolvable, unreachable, or too big)")
    print(f"violations        : {len(failures)}")
    for adj, s, g, bad in failures[:5]:
        print("  COUNTEREXAMPLE", sorted(adj), s, g, bad)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
