"""Multi-valued decision diagrams, the cardinal-conflict graph, and beta_2.

The diagram of agent a_i at its individual optimal cost d_i holds, for each
t in {0..d_i}, the vertices the agent can occupy at t on some individually
optimal path:

    level_i(t) = { v : dist(s_i, v) = t  and  dist(v, g_i) = d_i - t }

Both distance tables already exist (sic.py caches dist-to-goal; dist-from-start
is one more Dijkstra per distinct start), so a diagram costs one pass and no
search.

CARDINALITY.  A conflict is cardinal when resolving it raises the cost of both
agents.  The test used here is the standard sufficient one: if at some t both
diagrams have exactly one vertex at level t and it is the same vertex, then
neither agent can avoid that vertex at that time without leaving its optimal
cost, so the pair is cardinal.  Proposition 5.4 permits the test to MISS a
cardinal pair -- that only lowers beta_2 -- but never to declare a non-cardinal
pair cardinal, so the test is one-directional by construction: it fires only on
width-one levels, where the agent has no alternative at all.

Finding the pairs does not loop over pairs.  Every width-one level contributes
one key (v, t); two agents share a key exactly when the test fires for them, so
bucketing the keys is linear in the total diagram width against k(k-1)/2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .cover import ewmvc_bound
from .sic import INF


@dataclass
class MDD:
    """Levels of one agent's diagram; level t is a sorted int32 array."""

    agent: int
    d: int
    levels: list

    @property
    def widths(self):
        return [len(lv) for lv in self.levels]

    def singletons(self):
        """(t, v) for every level of width one -- what the cardinal test uses."""
        return [(t, int(lv[0])) for t, lv in enumerate(self.levels) if len(lv) == 1]

    def nbytes(self):
        return sum(lv.nbytes for lv in self.levels)


def build_mdds(grid, dist, agents=None):
    """One diagram per agent.  `dist` is the Distances object from sic.py.

    dist-to-goal comes from the cached table; dist-from-start needs its own
    Dijkstra, computed once per distinct start vertex.
    """
    k = dist.k
    agents = range(k) if agents is None else list(agents)
    starts = [int(dist.starts[a]) for a in agents]
    uniq_starts, inv = np.unique(np.array(starts, dtype=np.int64), return_inverse=True)
    dfs = dijkstra(grid.csr, directed=False, unweighted=True, indices=uniq_starts)
    dfs = np.where(np.isfinite(dfs), dfs, float(INF)).astype(np.int32)

    out = []
    for pos, a in enumerate(agents):
        d = int(dist.d[a])
        from_s = dfs[inv[pos]]
        to_g = dist.h(a)
        # v is on some individually optimal path iff from_s[v] + to_g[v] == d;
        # its time on that path is then exactly from_s[v]
        on = np.nonzero((from_s.astype(np.int64) + to_g.astype(np.int64)) == d)[0]
        levels = [None] * (d + 1)
        ts = from_s[on]
        order = np.argsort(ts, kind="stable")
        on, ts = on[order], ts[order]
        bounds = np.searchsorted(ts, np.arange(d + 2))
        for t in range(d + 1):
            levels[t] = np.sort(on[bounds[t] : bounds[t + 1]]).astype(np.int32)
        out.append(MDD(a, d, levels))
    return out


def cardinal_pairs(mdds):
    """{(i, j) : i < j} whose conflict is cardinal by the width-one test.

    Linear in the number of width-one levels: bucket by the key (v, t) and emit
    every pair sharing a bucket.
    """
    buckets = {}
    for m in mdds:
        for t, v in m.singletons():
            buckets.setdefault((v, t), []).append(m.agent)
    pairs = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        members.sort()
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pairs.add((members[x], members[y]))
    return pairs


def cardinal_adjacency(pairs):
    adj = {}
    for i, j in pairs:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)
    return adj


def beta2(pairs, node_limit=None, time_limit=None):
    """Lower bound on EWMVC(F_CG, 1), i.e. a lower bound on the CG bound.

    Unit weights make Equation (9) the plain minimum vertex cover, and cover.py
    already supplies two admissible lower bounds on that.
    """
    edges = [(1, i, j) for i, j in pairs]
    if not edges:
        return 0, "empty"
    return ewmvc_bound(edges, node_limit=node_limit, time_limit=time_limit)


def mdd_bytes(mdds):
    return sum(m.nbytes() for m in mdds)
