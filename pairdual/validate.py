"""Independent ground truth used by V1/V2, plus per-instance sanity checks.

Nothing here shares code with twoagent.py / bound.py: the point is to catch a
bug in those by disagreeing with them.
"""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .sic import INF

# ---------------------------------------------------------------- two agents


def _feasible_pair(nbr_list, s1, g1, h1, c1, s2, g2, h2, c2):
    """Is there a conflict-free pair of paths with final arrival times c1, c2?"""
    if h1[s1] > c1 or h2[s2] > c2:
        return False
    if (c1 == 0 and s1 != g1) or (c2 == 0 and s2 != g2):
        return False
    layer = {(s1, s2)}
    T = max(c1, c2)
    for t in range(T):
        nt = t + 1
        nxt = set()
        for v1, v2 in layer:
            for u1 in nbr_list[v1] + (v1,):
                if nt >= c1:
                    if u1 != g1:
                        continue
                elif h1[u1] > c1 - nt:
                    continue
                for u2 in nbr_list[v2] + (v2,):
                    if u1 == u2:
                        continue
                    if nt >= c2:
                        if u2 != g2:
                            continue
                    elif h2[u2] > c2 - nt:
                        continue
                    if u1 == v2 and u2 == v1:
                        continue
                    nxt.add((u1, u2))
        if not nxt:
            return False
        layer = nxt
    return True


def optimal_two_agent(nbr_list, s1, g1, h1, s2, g2, h2, slack=40):
    """Exact optimal sum of costs for a two-agent instance by joint-space search.

    Enumerates cost vectors in increasing order of their sum and tests each for
    feasibility over the joint state space; the first feasible sum is optimal.
    Returns (cost, True) or (None, False) if no solution exists within
    d1 + d2 + slack.
    """
    d1, d2 = int(h1[s1]), int(h2[s2])
    if d1 >= INF or d2 >= INF or g1 == g2:
        return None, False
    base = d1 + d2
    for total in range(base, base + slack + 1):
        for c1 in range(d1, total - d2 + 1):
            c2 = total - c1
            if _feasible_pair(nbr_list, s1, g1, h1, c1, s2, g2, h2, c2):
                return total, True
    return None, False


# ------------------------------------------------- groups, joint-space search


class _TooBig(Exception):
    pass


def _compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def _feasible_group(nbr_list, starts, goals, hs, cs, cap):
    """Are there conflict-free paths with final arrival times exactly cs?"""
    k = len(starts)
    for a in range(k):
        if hs[a][starts[a]] > cs[a]:
            return False
        if cs[a] == 0 and starts[a] != goals[a]:
            return False
    layer = {tuple(starts)}
    for t in range(max(cs)):
        nt = t + 1
        nxt = set()
        for cfg in layer:
            opts = []
            for a in range(k):
                ca, ga, ha = cs[a], goals[a], hs[a]
                o = []
                for u in nbr_list[cfg[a]] + (cfg[a],):
                    if nt >= ca:
                        if u != ga:
                            continue
                    elif ha[u] > ca - nt:
                        continue
                    o.append(u)
                if not o:
                    break
                opts.append(o)
            if len(opts) != k:
                continue
            for combo in product(*opts):
                if len(set(combo)) != k:  # vertex conflict
                    continue
                bad = False
                for a in range(k):
                    for b in range(a + 1, k):
                        if (
                            combo[a] == cfg[b]
                            and combo[b] == cfg[a]
                            and combo[a] != cfg[a]
                        ):
                            bad = True
                            break
                    if bad:
                        break
                if not bad:
                    nxt.add(combo)
        if not nxt:
            return False
        if len(nxt) > cap:
            raise _TooBig()
        layer = nxt
    return True


def optimal_group(nbr_list, starts, goals, hs, slack=8, cap=300000):
    """Exact optimal sum of costs of a |C|-agent instance by joint-space search.

    Same device as optimal_two_agent: cost vectors are enumerated in increasing
    order of their sum and each is tested for feasibility over the joint state
    space, so the first feasible sum is the optimum.  Returns (cost, True), or
    (None, False) when no solution is found within `slack` of the trivial bound
    or the joint layers exceed `cap` states.
    """
    k = len(starts)
    d = [int(hs[a][starts[a]]) for a in range(k)]
    if any(x >= INF for x in d) or len(set(goals)) != k or len(set(starts)) != k:
        return None, False
    base = sum(d)
    for s in range(slack + 1):
        for extra in _compositions(s, k):
            cs = [d[a] + extra[a] for a in range(k)]
            try:
                if _feasible_group(nbr_list, starts, goals, hs, cs, cap):
                    return base + s, True
            except _TooBig:
                return None, False
    return None, False


# ------------------------------------------------------------- k agents, ILP


def optimal_soc_ilp(grid, starts, goals, time_limit=120.0, t0=None, max_T=200):
    """Exact optimal sum of costs for a small instance, via a time-expanded ILP.

    Agents may leave and re-enter their goal; the cost of an agent is its final
    arrival time, modeled with monotone indicators y[a,t] ("settled by t").
    Because any solution's makespan is at most its sum of costs, a horizon T
    with optimum C_T <= T certifies C_T = C*.

    Returns (C*, True) or (None, False) if the instance could not be solved.
    """
    k = len(starts)
    n = grid.n
    dg = dijkstra(grid.csr, directed=False, unweighted=True, indices=goals)
    ds = dijkstra(grid.csr, directed=False, unweighted=True, indices=starts)
    dg = np.where(np.isfinite(dg), dg, INF).astype(np.int64)
    ds = np.where(np.isfinite(ds), ds, INF).astype(np.int64)
    d = dg[np.arange(k), starts]
    if (d >= INF).any():
        return None, False

    T = int(t0 if t0 is not None else max(int(d.max()) + 2 * k, int(d.sum())))
    max_T = min(max_T, 4 * T)  # an unsolvable instance must not cost forever
    while T <= max_T:
        res = _solve_horizon(grid, starts, goals, ds, dg, T, time_limit)
        if res is None:
            T *= 2
            continue
        if res <= T:
            return int(res), True
        T = int(res)  # C_T > T: retry at T = C_T, which then certifies itself
    return None, False


def _solve_horizon(grid, starts, goals, ds, dg, T, time_limit):
    k = len(starts)
    n = grid.n
    # live[(a,v,t)] -> column index; an agent can only occupy v at t if it can
    # get there and still reach its goal by T.
    col = {}
    for a in range(k):
        for t in range(T + 1):
            reach = (ds[a] <= t) & (dg[a] <= T - t)
            for v in np.nonzero(reach)[0]:
                col[(a, int(v), t)] = len(col)
    nx = len(col)
    ycol = {}
    for a in range(k):
        for t in range(T + 1):
            ycol[(a, t)] = nx + len(ycol)
    nv = nx + len(ycol)

    rows, cols, vals, lb, ub = [], [], [], [], []

    def add_row(entries, lo, hi):
        r = len(lb)
        for c, v in entries:
            rows.append(r)
            cols.append(c)
            vals.append(v)
        lb.append(lo)
        ub.append(hi)

    for a in range(k):
        for t in range(T + 1):
            ent = [(col[(a, v, t)], 1.0) for v in range(n) if (a, v, t) in col]
            if not ent:
                return None
            add_row(ent, 1.0, 1.0)  # exactly one vertex per agent per timestep
    for a in range(k):
        if (a, int(starts[a]), 0) not in col or (a, int(goals[a]), T) not in col:
            return None
        add_row([(col[(a, int(starts[a]), 0)], 1.0)], 1.0, 1.0)
        add_row([(col[(a, int(goals[a]), T)], 1.0)], 1.0, 1.0)
    for a in range(k):  # valid walk
        for t in range(T):
            for v in range(n):
                c = col.get((a, v, t + 1))
                if c is None:
                    continue
                ent = [(c, 1.0)]
                for u in grid.nbr_list[v] + (v,):
                    cu = col.get((a, u, t))
                    if cu is not None:
                        ent.append((cu, -1.0))
                add_row(ent, -np.inf, 0.0)
    for t in range(T + 1):  # vertex capacity
        for v in range(n):
            ent = [(col[(a, v, t)], 1.0) for a in range(k) if (a, v, t) in col]
            if len(ent) > 1:
                add_row(ent, -np.inf, 1.0)
    for a in range(k):  # settled indicators
        g = int(goals[a])
        for t in range(T + 1):
            ent = [(ycol[(a, t)], 1.0)]
            c = col.get((a, g, t))
            if c is None:
                add_row(ent, -np.inf, 0.0)
                continue
            ent.append((c, -1.0))
            add_row(ent, -np.inf, 0.0)
            if t < T:
                add_row([(ycol[(a, t)], 1.0), (ycol[(a, t + 1)], -1.0)], -np.inf, 0.0)

    obj = np.zeros(nv)
    for key in ycol:
        obj[ycol[key]] = -1.0
    integrality = np.zeros(nv)
    integrality[:nx] = 1
    bounds = Bounds(np.zeros(nv), np.ones(nv))

    swap_rows = []
    for _ in range(30):
        A = coo_matrix(
            (vals + [v for _, _, v in swap_rows], (rows + [r for r, _, _ in swap_rows],
             cols + [c for _, c, _ in swap_rows])),
            shape=(len(lb), nv),
        )
        res = milp(
            c=obj,
            constraints=LinearConstraint(A.tocsr(), np.array(lb), np.array(ub)),
            integrality=integrality,
            bounds=bounds,
            options={"time_limit": time_limit, "presolve": True},
        )
        if not res.success:
            return None
        x = res.x
        paths = []
        for a in range(k):
            p = []
            for t in range(T + 1):
                loc = [v for v in range(n) if (a, v, t) in col and x[col[(a, v, t)]] > 0.5]
                if len(loc) != 1:
                    return None
                p.append(loc[0])
            paths.append(p)
        bad = []
        for t in range(T):
            for a in range(k):
                for b in range(a + 1, k):
                    if paths[a][t] == paths[b][t + 1] and paths[b][t] == paths[a][t + 1]:
                        if paths[a][t] != paths[a][t + 1]:
                            bad.append((a, b, paths[a][t], paths[a][t + 1], t))
        if not bad:
            cost = 0
            for a in range(k):
                last = 0
                for t in range(T + 1):
                    if paths[a][t] != goals[a]:
                        last = t + 1
                cost += last
            return cost
        for a, b, u, v, t in bad:
            r = len(lb)
            for c, coef in (
                (col[(a, u, t)], 1.0),
                (col[(a, v, t + 1)], 1.0),
                (col[(b, v, t)], 1.0),
                (col[(b, u, t + 1)], 1.0),
            ):
                swap_rows.append((r, c, coef))
            lb.append(-np.inf)
            ub.append(3.0)
    return None


# ------------------------------------------------------------- plan checking


def plan_cost(grid, starts, goals, paths):
    """Validate a plan and return its sum of costs (raises on any violation)."""
    k = len(starts)
    if len(paths) != k:
        raise ValueError("plan has the wrong number of agents")
    horizon = max(len(p) for p in paths) - 1
    for a in range(k):
        if paths[a][0] != starts[a]:
            raise ValueError(f"agent {a} does not start at s_a")
        if paths[a][-1] != goals[a]:
            raise ValueError(f"agent {a} does not end at g_a")
        for t in range(len(paths[a]) - 1):
            u, v = paths[a][t], paths[a][t + 1]
            if u != v and v not in grid.nbr_list[u]:
                raise ValueError(f"agent {a} teleports at t={t}")
    at = lambda a, t: paths[a][t] if t < len(paths[a]) else paths[a][-1]
    for t in range(horizon + 1):
        seen = {}
        for a in range(k):
            v = at(a, t)
            if v in seen:
                raise ValueError(f"vertex conflict {seen[v]}/{a} at t={t}, v={v}")
            seen[v] = a
        if t == 0:
            continue
        moves = {}
        for a in range(k):
            u, v = at(a, t - 1), at(a, t)
            if u != v:
                if moves.get((v, u)) is not None:
                    raise ValueError(f"swap conflict {moves[(v, u)]}/{a} at t={t}")
                moves[(u, v)] = a
    cost = 0
    for a in range(k):
        last = 0
        for t in range(horizon + 1):
            if at(a, t) != goals[a]:
                last = t + 1
        cost += last
    return cost
