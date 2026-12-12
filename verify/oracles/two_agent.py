"""Oracle 2: the exact optimal sum of costs for a two-agent MAPF instance.

Written from Section 3 (see `cost_validity.py` for the transcription).  Nothing
here imports from `pairdual/`; it is independent of `pairdual/twoagent.py` and
`pairdual/validate.py`.

Two constructions.

`optimal_dijkstra` is the oracle proper.  Its state is

    (v1, v2, f1, f2)     f_i = 1 once agent i has COMMITTED to its goal

where committing is a zero-cost action available whenever the agent stands on
g_i, and a committed agent may never move again.  Every time step charges one
unit per UNCOMMITTED agent.  If agent i commits at time c_i then it is at g_i
from c_i onwards, so T_i <= c_i by Equation (7), and it was charged for exactly
the c_i transitions before committing.  Conversely any valid plan yields a run
of this machine with c_i = T_i, by committing at the arrival time.  Hence

    min over runs of (c_1 + c_2)  =  min over valid plans of (T_1 + T_2)  =  C*.

**Why it terminates, and why no horizon is needed.**  The state space is finite
-- at most |V|^2 * 4 states -- and every edge cost is 0, 1 or 2, so Dijkstra
visits each state once and halts.  There is no makespan parameter to get wrong
and no `slack` to tune: unreachability of the goal state is a proof that the
instance is unsolvable, not a failure to search far enough.  This matters
because the quantity being certified downstream is a LOWER bound; an oracle
that silently gave up early would report an optimum that is too large and would
make an inadmissible bound look admissible.

Zero-cost edges exist (a commit, and any step once both agents have committed),
but they cannot form a negative or infinite cycle: a commit strictly increases
f_1 + f_2, which never decreases, and once both have committed the only legal
successor is the state itself.

`optimal_enumerate` is the cross-check: a forward exhaustive dynamic program
over (v1, v2, l1, l2) where l_i is the running arrival time, expanded layer by
layer up to a horizon.  It enumerates every joint plan of makespan <= horizon
and is therefore obviously correct within that domain, and obviously useless
outside it -- which is precisely the split the Dijkstra construction avoids.
"""
from __future__ import annotations

import heapq

OPTIMAL = "optimal"
UNSOLVABLE = "unsolvable"
HORIZON = "not found within horizon"


def _successors(adj, v, pinned):
    if pinned is not None:
        return (pinned,)
    return (v, *adj.get(v, ()))


def optimal_dijkstra(adj, s1, g1, s2, g2):
    """(soc, status).  Exact C* for the two-agent instance, or unsolvable.

    `adj` maps a vertex to an iterable of neighbors.  Vertices may be any
    hashable ids.
    """
    if s1 == s2:
        raise ValueError("Section 3 requires distinct start locations")
    if g1 == g2:
        raise ValueError("Section 3 requires distinct goal locations")

    # Nothing is committed at time 0; committing is an explicit action, so an
    # agent that starts on its goal still has to take it -- at zero cost, giving
    # T_i = 0, which is what Equation (7) says.
    start = (s1, s2, 0, 0)
    dist = {start: 0}
    pq = [(0, start)]
    while pq:
        d, state = heapq.heappop(pq)
        if d > dist.get(state, float("inf")):
            continue
        v1, v2, f1, f2 = state
        if f1 and f2:
            return d, OPTIMAL

        # zero-cost commits, taken one agent at a time
        for nxt in _commits(state, g1, g2):
            if d < dist.get(nxt, float("inf")):
                dist[nxt] = d
                heapq.heappush(pq, (d, nxt))

        step = (1 - f1) + (1 - f2)
        for n1 in _successors(adj, v1, g1 if f1 else None):
            for n2 in _successors(adj, v2, g2 if f2 else None):
                if n1 == n2:
                    continue                       # vertex conflict
                if v1 == n2 and n1 == v2:
                    continue                       # swap conflict
                nxt = (n1, n2, f1, f2)
                nd = d + step
                if nd < dist.get(nxt, float("inf")):
                    dist[nxt] = nd
                    heapq.heappush(pq, (nd, nxt))
    return None, UNSOLVABLE


def _commits(state, g1, g2):
    v1, v2, f1, f2 = state
    if not f1 and v1 == g1:
        yield (v1, v2, 1, f2)
    if not f2 and v2 == g2:
        yield (v1, v2, f1, 1)


def optimal_enumerate(adj, s1, g1, s2, g2, max_soc, max_states=400_000):
    """(soc, status).  Iterative deepening on the SOC, enumerating joint plans.

    State (v1, v2, l1, l2), where l_i is the running arrival time read straight
    off Equation (7): after time index t, l_i = t + 1 if the agent is off its
    goal at t, and unchanged otherwise.  When the plan stops, l_i = T_i.
    Whenever both agents stand on their goals the plan may stop there -- the
    goals are distinct, so parking is conflict-free forever after -- and
    l_1 + l_2 is a realized SOC.

    Deepening on the budget rather than on a makespan keeps the enumeration
    finite without a horizon guess: while neither agent has arrived both l_i
    equal t+1, so l_1 + l_2 <= budget already forces t <= budget.  The first
    budget at which a both-at-goal state is reachable is C*.

    The cost here comes from applying Equation (7) to the path actually walked.
    `optimal_dijkstra` instead charges one unit per time step per uncommitted
    agent.  Those are different readings of the same definition, which is what
    makes this a cross-check rather than a second copy.
    """
    if s1 == s2 or g1 == g2:
        raise ValueError("Section 3 requires distinct starts and distinct goals")

    l1 = 0 if s1 == g1 else 1
    l2 = 0 if s2 == g2 else 1
    if s1 == g1 and s2 == g2:
        return 0, OPTIMAL

    for budget in range(l1 + l2, max_soc + 1):
        layer = {(s1, s2, l1, l2)}
        for t in range(budget + 1):
            if not layer:
                break
            nxt = set()
            for v1, v2, a1, a2 in layer:
                for n1 in (v1, *adj.get(v1, ())):
                    for n2 in (v2, *adj.get(v2, ())):
                        if n1 == n2 or (v1 == n2 and n1 == v2):
                            continue
                        b1 = a1 if n1 == g1 else t + 2
                        b2 = a2 if n2 == g2 else t + 2
                        if b1 + b2 > budget:
                            continue
                        if n1 == g1 and n2 == g2:
                            return b1 + b2, OPTIMAL
                        nxt.add((n1, n2, b1, b2))
            layer = nxt
            if len(layer) > max_states:
                # The enumeration is the cross-check, not the oracle: when it
                # cannot afford the instance it says so, and the caller drops
                # the case rather than treating silence as agreement.
                return None, HORIZON
    return None, HORIZON


def optimal_with_plan(adj, s1, g1, s2, g2):
    """(soc, status, [pi_1, pi_2]).  As `optimal_dijkstra`, plus a witness.

    The witness is what lets oracle 1 and oracle 2 check each other: oracle 2
    says what the optimum is, and oracle 1 is asked whether the plan achieving
    it is valid and costs that.  A shared misreading of Section 3 -- the one
    failure a single oracle cannot detect -- shows up here as a disagreement
    between the two.  Reconstructing the plan is linear; searching for one would
    be exponential.
    """
    if s1 == s2:
        raise ValueError("Section 3 requires distinct start locations")
    if g1 == g2:
        raise ValueError("Section 3 requires distinct goal locations")

    start = (s1, s2, 0, 0)
    dist = {start: 0}
    parent = {start: None}
    pq = [(0, start)]
    while pq:
        d, state = heapq.heappop(pq)
        if d > dist.get(state, float("inf")):
            continue
        v1, v2, f1, f2 = state
        if f1 and f2:
            return d, OPTIMAL, _rebuild(parent, state, s1, s2)

        for nxt in _commits(state, g1, g2):
            if d < dist.get(nxt, float("inf")):
                dist[nxt] = d
                parent[nxt] = (state, "commit")
                heapq.heappush(pq, (d, nxt))

        step = (1 - f1) + (1 - f2)
        for n1 in _successors(adj, v1, g1 if f1 else None):
            for n2 in _successors(adj, v2, g2 if f2 else None):
                if n1 == n2 or (v1 == n2 and n1 == v2):
                    continue
                nxt = (n1, n2, f1, f2)
                nd = d + step
                if nd < dist.get(nxt, float("inf")):
                    dist[nxt] = nd
                    parent[nxt] = (state, "move")
                    heapq.heappush(pq, (nd, nxt))
    return None, UNSOLVABLE, None


def _rebuild(parent, state, s1, s2):
    """Walk the predecessor chain, keeping only the transitions that were moves.

    A commit changes a flag and nothing else, so it is not a time step; a move
    always is, including the one where both agents wait.  Reading the recorded
    edge kind rather than comparing positions is what makes the both-wait case
    come out right.
    """
    chain = []
    while state is not None:
        edge = parent.get(state)
        chain.append((state, edge[1] if edge else None))
        state = edge[0] if edge else None
    chain.reverse()
    p1, p2 = [s1], [s2]
    for st, kind in chain[1:]:
        if kind == "move":
            p1.append(st[0])
            p2.append(st[1])
    return [p1, p2]


def _single_agent_dist(adj, goal):
    """Shortest distance from every vertex to `goal`, ignoring the other agent."""
    from collections import deque
    d = {goal: 0}
    q = deque([goal])
    while q:
        u = q.popleft()
        for w in adj.get(u, ()):
            if w not in d:
                d[w] = d[u] + 1
                q.append(w)
    return d


def optimal_astar(adj, s1, g1, s2, g2, expansion_limit=None):
    """(soc, status, expansions).  Same value as `optimal_dijkstra`, reachable on real maps.

    Identical state space and cost model; the only change is the ordering
    heuristic

        h(v1, v2, f1, f2) = [f1 = 0] * dist(v1, g1) + [f2 = 0] * dist(v2, g2)

    where dist is the single-agent shortest distance ignoring the other agent.

    **Admissible and consistent.**  An uncommitted agent is charged one unit per
    time step until it commits, and it cannot commit before standing on its
    goal, so its remaining charge is at least dist(v_i, g_i).  Summing over the
    uncommitted agents gives a lower bound on the remaining cost, so h is
    admissible.  A move step costs (1-f1) + (1-f2) and lowers each uncommitted
    agent's dist by at most one, so h drops by at most the step cost; a commit
    costs 0 and is only legal at v_i = g_i where dist is already 0, so h is
    unchanged.  Hence h is consistent and A* with it returns the same optimum as
    Dijkstra -- which `crosscheck.py` also verifies empirically rather than
    taking on the strength of this paragraph.

    Why it matters: plain Dijkstra explores a ball whose radius is about half
    the optimal cost, which on a MovingAI map with d_i ~ 30 is most of the free
    space, giving |V|^2 states.  A* collapses that to the corridor between the
    two agents' shortest paths.  Checking 300 real pairs needs it; that is the
    difference between minutes and days.

    `expansion_limit` bounds the work and returns LIMIT rather than a wrong
    answer.  An oracle must never guess.
    """
    if s1 == s2:
        raise ValueError("Section 3 requires distinct start locations")
    if g1 == g2:
        raise ValueError("Section 3 requires distinct goal locations")

    d1 = _single_agent_dist(adj, g1)
    d2 = _single_agent_dist(adj, g2)
    if s1 not in d1 or s2 not in d2:
        return None, UNSOLVABLE, 0

    def h(state):
        v1, v2, f1, f2 = state
        return (0 if f1 else d1[v1]) + (0 if f2 else d2[v2])

    start = (s1, s2, 0, 0)
    g = {start: 0}
    pq = [(h(start), 0, start)]
    expansions = 0
    while pq:
        _f, d, state = heapq.heappop(pq)
        if d > g.get(state, float("inf")):
            continue
        expansions += 1
        if expansion_limit is not None and expansions > expansion_limit:
            return None, LIMIT, expansions
        v1, v2, f1, f2 = state
        if f1 and f2:
            return d, OPTIMAL, expansions

        for nxt in _commits(state, g1, g2):
            if d < g.get(nxt, float("inf")):
                g[nxt] = d
                heapq.heappush(pq, (d + h(nxt), d, nxt))

        step = (1 - f1) + (1 - f2)
        for n1 in _successors(adj, v1, g1 if f1 else None):
            if n1 not in d1:
                continue                       # cannot reach g1 from there
            for n2 in _successors(adj, v2, g2 if f2 else None):
                if n2 not in d2 or n1 == n2 or (v1 == n2 and n1 == v2):
                    continue
                nxt = (n1, n2, f1, f2)
                nd = d + step
                if nd < g.get(nxt, float("inf")):
                    g[nxt] = nd
                    heapq.heappush(pq, (nd + h(nxt), nd, nxt))
    return None, UNSOLVABLE, expansions


LIMIT = "expansion limit reached"


def optimal(adj, s1, g1, s2, g2, expansion_limit=None):
    """The oracle proper: (soc, status).  A* ordering, same answer as Dijkstra."""
    soc, st, _exp = optimal_astar(adj, s1, g1, s2, g2, expansion_limit)
    return soc, st
