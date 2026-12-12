"""Node-limited optimal |C|-agent CBS.

A direct generalization of twoagent.py: same low level (`twoagent._plan`), same
branching, same truncation rule, same UNSOLVABLE rule.  twoagent.py is left
alone and still used for pairs; this module reuses its pieces rather than
replacing them.
"""
from __future__ import annotations

import heapq

from .twoagent import INF, LIMIT, OPTIMAL, UNSOLVABLE, _conflicts, _plan


def _first_conflict(paths):
    """Earliest conflict over all agent pairs, and the total conflict count.

    Returns ((t, a, b, conflict), count) or (None, 0).  Any conflict may be
    branched on without losing optimality; the earliest is the usual choice.
    """
    best = None
    total = 0
    k = len(paths)
    for a in range(k):
        pa = paths[a]
        for b in range(a + 1, k):
            c, n = _conflicts(pa, paths[b])
            total += n
            if c is not None:
                t = c[2] if c[0] == "v" else c[3]
                if best is None or t < best[0]:
                    best = (t, a, b, c)
    return best, total


def solve_group(nbr_list, n, starts, goals, hs, node_limit=10000, root_paths=None):
    """Optimal sum of costs of the |C|-agent instance, or a lower bound on it.

    Returns (bound, status, expansions).  With status LIMIT the bound is the
    minimum cost over the unexpanded high-level nodes, which is valid because
    high-level costs never decrease along a branch and every solution descends
    from some open node.
    """
    k = len(starts)
    if len(set(goals)) != k:
        return INF, UNSOLVABLE, 0
    paths = []
    for a in range(k):
        p = (
            list(root_paths[a])
            if root_paths is not None
            else _plan(nbr_list, starts[a], goals[a], hs[a], (), n)
        )
        if p is None:
            return INF, UNSOLVABLE, 0
        paths.append(p)

    cost = sum(len(p) - 1 for p in paths)
    first, count = _first_conflict(paths)
    if first is None:
        return cost, OPTIMAL, 0

    tie = 0
    open_ = [(cost, count, tie, paths, tuple(() for _ in range(k)))]
    expansions = 0
    while open_:
        if expansions >= node_limit:
            return open_[0][0], LIMIT, expansions
        cost, _cnt, _tie, paths, cons = heapq.heappop(open_)
        expansions += 1
        first, _ = _first_conflict(paths)
        if first is None:
            return cost, OPTIMAL, expansions
        _t, a, b, c = first
        if c[0] == "v":
            _, v, t = c
            newc = {a: ("v", v, t), b: ("v", v, t)}
        else:
            _, u, v, t = c
            newc = {a: ("e", u, v, t), b: ("e", v, u, t)}
        for ag in (a, b):
            cc = list(cons)
            cc[ag] = cc[ag] + (newc[ag],)
            q = _plan(nbr_list, starts[ag], goals[ag], hs[ag], cc[ag], n)
            if q is None:
                continue
            np_ = list(paths)
            np_[ag] = q
            ncost = sum(len(p) - 1 for p in np_)
            _f, ncount = _first_conflict(np_)
            tie += 1
            heapq.heappush(open_, (ncost, ncount, tie, np_, tuple(cc)))
    return INF, UNSOLVABLE, expansions


def delta_group(nbr_list, n, starts, goals, hs, ds, node_limit=10000, root_paths=None):
    """Delta-hat for one group: max(0, bound - sum_i d_i), plus solver status."""
    bound, status, exp = solve_group(
        nbr_list, n, starts, goals, hs, node_limit, root_paths
    )
    if status == UNSOLVABLE:
        return INF, status, exp
    return max(0, bound - sum(ds)), status, exp
