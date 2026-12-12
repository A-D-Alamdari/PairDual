"""Node-limited optimal two-agent CBS.

The whole project rests on this file: it must return either the true optimal
sum of costs of the two-agent instance, or a valid lower bound on it.
"""
from __future__ import annotations

import heapq

INF = 1 << 29
_TSHIFT = 1 << 20  # (vertex, time) -> vertex * _TSHIFT + time

OPTIMAL = "optimal"
LIMIT = "limit"
UNSOLVABLE = "unsolvable"


def _plan(nbr_list, start, goal, h, cons, n):
    """Space-time A* for one agent under `cons`.

    Returns the minimum-cost path (list of vertices, index = timestep) such that
    the agent sits on `goal` from the final timestep onwards, or None if no such
    path exists.  Cost of a path is len(path) - 1.
    """
    vcon = set()
    econ = set()
    t_goal_min = 0
    t_max_con = 0
    for c in cons:
        if c[0] == "v":
            _, v, t = c
            vcon.add(v * _TSHIFT + t)
            if v == goal and t >= t_goal_min:
                t_goal_min = t + 1
            if t > t_max_con:
                t_max_con = t
        else:
            _, u, v, t = c
            econ.add((u, v, t))
            if t > t_max_con:
                t_max_con = t
    # No constraint applies beyond t_max_con, so an optimal path never needs
    # more than t_max_con steps of dodging plus a free walk to the goal.
    t_cap = t_max_con + n + 2

    if h[start] >= INF:
        return None
    if start * _TSHIFT + 0 in vcon:
        return None

    open_ = [(h[start], 0, start)]  # (f, -t, v) with f = t + h[v]
    parent = {}
    closed = set()
    goal_state = None
    while open_:
        f, negt, v = heapq.heappop(open_)
        t = -negt
        key = v * _TSHIFT + t
        if key in closed:
            continue
        closed.add(key)
        if v == goal and t >= t_goal_min:
            goal_state = key
            break
        if t >= t_max_con:
            # No constraint applies at any time > t_max_con, so the cheapest
            # completion from here is any free shortest path, costing h[v].
            # States pop in f order, so this f is optimal.  Arrival is then
            # t + h[v] >= t_max_con + 1 >= t_goal_min (the goal test above has
            # already fired for h[v] == 0), so the agent may sit on the goal.
            tail = []
            u = v
            hu = h[v]
            while hu:
                for w in nbr_list[u]:
                    if h[w] == hu - 1:
                        u = w
                        break
                else:
                    raise RuntimeError("no descent step: inconsistent heuristic")
                hu -= 1
                tail.append(u)
            head = []
            kk = key
            while True:
                head.append(kk // _TSHIFT)
                if kk % _TSHIFT == 0:
                    break
                kk = parent[kk]
            head.reverse()
            return head + tail
        if t >= t_cap:
            continue
        nt = t + 1
        for u in nbr_list[v] + (v,):
            nkey = u * _TSHIFT + nt
            if nkey in closed or nkey in vcon:
                continue
            hu = h[u]
            if hu >= INF:
                continue
            if u != v and (v, u, nt) in econ:
                continue
            if nkey not in parent:
                parent[nkey] = key
                heapq.heappush(open_, (nt + hu, -nt, u))
    if goal_state is None:
        return None

    path = []
    key = goal_state
    while True:
        path.append(key // _TSHIFT)
        if key % _TSHIFT == 0:
            break
        key = parent[key]
    path.reverse()
    return path


def _conflicts(p1, p2):
    """First conflict between two paths plus the total conflict count.

    Agents occupy their goal for every timestep past the end of their path.
    """
    e1 = len(p1) - 1
    e2 = len(p2) - 1
    horizon = max(e1, e2)
    prev1 = p1[0]
    prev2 = p2[0]
    first = None
    count = 0
    if prev1 == prev2:
        first = ("v", prev1, 0)
        count = 1
    for t in range(1, horizon + 1):
        a = p1[t] if t <= e1 else p1[e1]
        b = p2[t] if t <= e2 else p2[e2]
        if a == b:
            count += 1
            if first is None:
                first = ("v", a, t)
        elif a == prev2 and b == prev1:
            count += 1
            if first is None:
                first = ("e", prev1, a, t)
        prev1 = a
        prev2 = b
    return first, count


def prove_pair_unsolvable(nbr_list, n, s1, g1, s2, g2, max_states=2_000_000):
    """Decide whether the two-agent pair has ANY valid plan.

    Returns True (proved unsolvable), False (a plan exists), or None (the state
    budget was exhausted -- nothing is claimed).

    Why this is needed.  Section 4 says the search "may end with no
    solution and no node left to expand, which proves the pair unsolvable", and
    Algorithm 1 line 11 reports it and stops.  The high-level search cannot
    reach that state on a pair that is unsolvable because the agents block each
    other: every expansion adds one constraint, the low-level planner answers by
    waiting later, and OPEN grows without bound.  Example: on a five-cell
    corridor requiring a swap, at 200 000 expansions OPEN held 179 970 nodes and
    its minimum cost was still rising.

    What decides it instead is finiteness of the JOINT configuration space.  Two
    agents occupy an ordered pair of distinct vertices, so there are at most
    n(n-1) configurations; the goals are distinct, so once (g1, g2) is reached
    both agents park there forever and the plan is valid.  A pair is therefore
    solvable exactly when (g1, g2) is reachable from (s1, s2) under the two
    conditions of Section 3.  Reachability over a finite graph terminates.

    This is a decision procedure, not a heuristic cutoff: it returns True only
    after exhausting the reachable set, and None rather than a guess when the
    budget stops it.
    """
    if g1 == g2 or s1 == s2:
        return True                       # Section 3 forbids the instance
    from collections import deque
    start = (s1, s2)
    goal = (g1, g2)
    if start == goal:
        return False
    seen = {start}
    q = deque([start])
    while q:
        if len(seen) > max_states:
            return None                   # budget exhausted; nothing claimed
        v1, v2 = q.popleft()
        for n1 in (v1, *nbr_list[v1]):
            for n2 in (v2, *nbr_list[v2]):
                if n1 == n2:
                    continue              # vertex conflict
                if v1 == n2 and n1 == v2:
                    continue              # swap conflict
                nxt = (n1, n2)
                if nxt in seen:
                    continue
                if nxt == goal:
                    return False
                seen.add(nxt)
                q.append(nxt)
    return True                           # reachable set exhausted without the goal


# --------------------------------------------------------------------------
# The same decision, in O(1) per pair after an O(|V| + |E|) precomputation.
#
# `prove_pair_unsolvable` above searches the JOINT configuration space, which is
# quadratic in |V|.  Measured on this repository's own maps at a 200 000-state
# cap: 0.255 s on room-32-32-4, 0.270 s on random-32-32-20, 0.325 s on den312d,
# and in every case it returns None -- the budget is exhausted long before the
# goal is generated.  At ~9 000 candidate pairs per instance it would cost forty
# minutes and decide nothing, so it cannot be the production path.  It stays, as
# the oracle the fast test below is validated against.
#
# For TWO agents the question is decidable from the shape of the connected
# component alone.  A connected graph with maximum degree <= 2 is a path or a
# cycle, so a component is exactly one of three kinds:
#
#   branching  some vertex has degree >= 3.  Every configuration of two
#              distinct vertices is reachable.  Let v have neighbors a, b, c.
#              Park agent 1 at a; walk agent 2 to v, then to b; walk agent 1
#              a -> v -> c; walk agent 2 b -> v -> a.  Agent 1 has passed agent
#              2.  Every move is a single agent stepping onto a free vertex, so
#              neither Section 3 condition is ever violated.
#   cycle      all degrees 2.  With two agents on >= 3 vertices there is always
#              a free vertex, so the pair rotates; any configuration is
#              reachable.
#   path       agents cannot pass, so their order along the path is invariant.
#              Solvable exactly when the order at the goals matches the order at
#              the starts.  |C| = 1 and |C| = 2 fall out of this rule correctly:
#              on two vertices no move is possible and the rule demands the
#              goals equal the starts.
#
# This is a complete decision procedure, not a heuristic, and
# the test suite checks it against the joint BFS exhaustively on random small
# graphs.
# --------------------------------------------------------------------------

BRANCHING, CYCLE, PATH = "branching", "cycle", "path"


def component_structure(nbr_list, n):
    """(comp, kind, pos) for a graph, computed once and reused for every pair.

    comp[v]  component id, or -1 for an isolated vertex with no incident edge
    kind[c]  BRANCHING, CYCLE or PATH
    pos[v]   position along the path, for vertices in a PATH component; else -1
    """
    comp = [-1] * n
    pos = [-1] * n
    kind = []
    for src in range(n):
        if comp[src] >= 0:
            continue
        cid = len(kind)
        members = [src]
        comp[src] = cid
        head = 0
        branching = False
        while head < len(members):
            v = members[head]
            head += 1
            nbrs = nbr_list[v]
            if len(nbrs) >= 3:
                branching = True
            for u in nbrs:
                if comp[u] < 0:
                    comp[u] = cid
                    members.append(u)
        if branching:
            kind.append(BRANCHING)
            continue
        # max degree <= 2: a path has two endpoints of degree <= 1, a cycle none
        ends = [v for v in members if len(nbr_list[v]) <= 1]
        if not ends:
            kind.append(CYCLE)
            continue
        kind.append(PATH)
        prev, cur, idx = -1, ends[0], 0
        while cur >= 0:
            pos[cur] = idx
            idx += 1
            nxt = -1
            for u in nbr_list[cur]:
                if u != prev:
                    nxt = u
                    break
            prev, cur = cur, nxt
    return comp, kind, pos


def pair_unsolvable(struct, s1, g1, s2, g2):
    """True iff the two-agent pair has no valid plan.  O(1) given `struct`.

    A decision, never a guess -- unlike `prove_pair_unsolvable`, which returns
    None when its state budget runs out.
    """
    comp, kind, pos = struct
    if s1 == s2 or g1 == g2:
        return True                       # Section 3 forbids the instance
    # Each agent must be able to reach its OWN goal.  The two need not share a
    # component: agents in different components occupy disjoint vertex sets, so
    # neither Section 3 condition can ever bind between them and the pair is
    # solvable exactly when both single-agent problems are.  Requiring one common
    # component would be wrong for two agents in separate components; the
    # joint BFS check covers that case.
    if comp[s1] != comp[g1] or comp[s2] != comp[g2]:
        return True
    c = comp[s1]
    if comp[s2] != c:
        return False                      # disjoint components, both reachable
    if kind[c] != PATH:
        return False                      # branching or cycle: always solvable
    return (pos[s1] < pos[s2]) != (pos[g1] < pos[g2])


def solve_pair(
    nbr_list,
    n,
    s1,
    g1,
    h1,
    s2,
    g2,
    h2,
    node_limit=10000,
    root_p1=None,
    root_p2=None,
    prove_unsolvable=False,
    unsolvable_states=2_000_000,
):
    """Optimal sum of costs of the two-agent instance, or a lower bound on it.

    Returns (bound, status, expansions).  `bound` is the optimum when status is
    OPTIMAL, and the minimum cost over the unexpanded high-level nodes when
    status is LIMIT (a valid lower bound, since high-level costs never decrease
    along a branch and every solution descends from an open node).
    """
    if g1 == g2:
        return INF, UNSOLVABLE, 0
    p1 = list(root_p1) if root_p1 is not None else _plan(nbr_list, s1, g1, h1, (), n)
    p2 = list(root_p2) if root_p2 is not None else _plan(nbr_list, s2, g2, h2, (), n)
    if p1 is None or p2 is None:
        return INF, UNSOLVABLE, 0

    root_cost = len(p1) - 1 + len(p2) - 1
    first, count = _conflicts(p1, p2)
    if first is None:
        return root_cost, OPTIMAL, 0

    tie = 0
    open_ = [(root_cost, count, tie, p1, p2, (), ())]
    expansions = 0
    while open_:
        if expansions >= node_limit:
            # Section 4's line 11 wants unsolvability reported.  The high-level
            # search cannot establish it (see prove_pair_unsolvable), so when
            # asked, decide it in the finite joint space instead.  Off by
            # default: it costs O(n^2) states and the answer is UNSOLVABLE only
            # when proved.
            if prove_unsolvable:
                verdict = prove_pair_unsolvable(
                    nbr_list, n, s1, g1, s2, g2, max_states=unsolvable_states)
                if verdict is True:
                    return INF, UNSOLVABLE, expansions
            return open_[0][0], LIMIT, expansions
        cost, _cnt, _tie, p1, p2, c1, c2 = heapq.heappop(open_)
        expansions += 1
        first, _ = _conflicts(p1, p2)
        if first is None:
            return cost, OPTIMAL, expansions
        if first[0] == "v":
            _, v, t = first
            new1 = ("v", v, t)
            new2 = ("v", v, t)
        else:
            _, u, v, t = first
            new1 = ("e", u, v, t)
            new2 = ("e", v, u, t)
        for agent, newc in ((0, new1), (1, new2)):
            if agent == 0:
                cc1 = c1 + (newc,)
                q1 = _plan(nbr_list, s1, g1, h1, cc1, n)
                if q1 is None:
                    continue
                cc2, q2 = c2, p2
            else:
                cc2 = c2 + (newc,)
                q2 = _plan(nbr_list, s2, g2, h2, cc2, n)
                if q2 is None:
                    continue
                cc1, q1 = c1, p1
            ncost = len(q1) - 1 + len(q2) - 1
            _f, ncount = _conflicts(q1, q2)
            tie += 1
            heapq.heappush(open_, (ncost, ncount, tie, q1, q2, cc1, cc2))
    return INF, UNSOLVABLE, expansions


def delta(
    nbr_list, n, s1, g1, h1, d1, s2, g2, h2, d2, node_limit=10000, root_p1=None, root_p2=None
):
    """Delta-hat for one pair: max(0, bound - (d1 + d2)), plus solver status."""
    bound, status, exp = solve_pair(
        nbr_list, n, s1, g1, h1, s2, g2, h2, node_limit, root_p1, root_p2
    )
    if status == UNSOLVABLE:
        return INF, status, exp
    return max(0, bound - (d1 + d2)), status, exp
