"""Oracle 6: the exact optimal sum of costs for a k-agent MAPF instance.

The k-agent generalization of `two_agent.py`, written the same way and for the
same reason: nothing here imports from `pairdual/`, so a defect in the code
under test cannot hide behind an oracle that shares it.

State and cost are exactly the two-agent construction with the pair replaced by
a tuple:

    (v_1, ..., v_k, flags)      bit a of `flags` is 1 once agent a has
                                COMMITTED to its goal

Committing is a zero-cost action available whenever an agent stands on its
goal, and a committed agent may never move again.  A time step charges one unit
per UNCOMMITTED agent and moves every uncommitted agent to a neighbor or holds
it in place, subject to the two MAPF collision rules.  If agent a commits at
time c_a then it is at g_a from c_a onwards, so T_a <= c_a, and it was charged
for exactly the c_a transitions before committing; conversely any valid plan
yields a run with c_a = T_a.  Hence the cheapest run is sum_a T_a = C*.

**Why it terminates, and why no horizon is needed.**  The state space is finite
-- at most |V|^k * 2^k -- and does not grow with time, because cost accrues per
step rather than being indexed by it.  Every edge cost is a non-negative
integer, so the search settles each state once and halts.  Unreachability of the
all-committed state is a proof that the instance is unsolvable, not a failure to
search far enough.  That distinction is the whole point: the quantity certified
downstream is a LOWER bound, and an oracle that quietly gave up early would
report an optimum that is too large and make an inadmissible bound look sound.

**Ordering.**  States are expanded in order of f = g + h, where h sums, over the
UNCOMMITTED agents only, each agent's single-agent distance from its current
vertex to its goal.  An uncommitted agent cannot commit before reaching its
goal, and it is charged one unit per step until it does, so it must still incur
at least that distance: h is admissible, and it is consistent because one step
charges exactly the number of uncommitted agents while decreasing each of their
distances by at most one.  With h identically zero this is plain Dijkstra and
the answer is the same; the heuristic only changes how much of the space is
touched, which is what makes the six-agent corridor reachable at all.

`state_limit` bounds the work and returns LIMIT rather than a wrong answer.
The corridor family this was written for is CBS's worst case -- a
one-dimensional swap with a single passing place -- so the high-level tree
explodes on instances whose joint state space is small.  Here the graph is the
budget, not the conflict tree.
"""
from __future__ import annotations

import heapq

OPTIMAL = "optimal"
UNSOLVABLE = "unsolvable"
LIMIT = "state limit"


def _joint_moves(adj, positions, free_agents, blocked):
    """Every collision-free simultaneous move of `free_agents`.

    `blocked` holds vertices occupied by committed agents, which never move.
    Yields tuples of new positions parallel to `free_agents`.  Vertex conflicts
    are rejected as the assignment is built; the edge (swap) rule is checked
    against the pre-move positions of the agents already placed.
    """
    choices = [[positions[a]] + [v for v in adj[positions[a]] if v not in blocked]
               for a in free_agents]
    k = len(free_agents)
    out = []

    def extend(idx, taken, chosen):
        if idx == k:
            out.append(tuple(chosen))
            return
        for v in choices[idx]:
            if v in taken:
                continue
            a = free_agents[idx]
            swap = False
            for prev in range(idx):
                b = free_agents[prev]
                if v == positions[b] and chosen[prev] == positions[a]:
                    swap = True
                    break
            if swap:
                continue
            taken.add(v)
            chosen.append(v)
            extend(idx + 1, taken, chosen)
            chosen.pop()
            taken.discard(v)

    extend(0, set(blocked), [])
    return out


def _distances(adj, goal):
    """Single-agent distance from every vertex to `goal`."""
    from collections import deque
    dist = {goal: 0}
    q = deque([goal])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in dist:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist


def optimal(adj, starts, goals, state_limit=None):
    """(soc, status).  `soc` is sum_a T_a at the optimum when status is OPTIMAL."""
    k = len(starts)
    if len(set(goals)) != k or len(set(starts)) != k:
        return None, UNSOLVABLE
    to_goal = [_distances(adj, g) for g in goals]
    if any(starts[a] not in to_goal[a] for a in range(k)):
        return None, UNSOLVABLE

    def h(positions, flags):
        return sum(to_goal[a][positions[a]]
                   for a in range(k) if not (flags >> a) & 1)

    full = (1 << k) - 1
    start = (tuple(starts), 0)
    dist = {start: 0}
    heap = [(h(start[0], 0), 0, start)]
    settled = set()
    while heap:
        _f, d, state = heapq.heappop(heap)
        if state in settled:
            continue
        settled.add(state)
        positions, flags = state
        if flags == full:
            return d, OPTIMAL
        if state_limit is not None and len(settled) > state_limit:
            return None, LIMIT

        # Zero-cost commits.  Taking them one at a time is enough: a state with
        # two committable agents reaches the both-committed state through either
        # single commit, at the same cost.
        for a in range(k):
            if not (flags >> a) & 1 and positions[a] == goals[a]:
                nxt = (positions, flags | (1 << a))
                if d < dist.get(nxt, 1 << 60):
                    dist[nxt] = d
                    heapq.heappush(heap, (d + h(nxt[0], nxt[1]), d, nxt))

        free_agents = [a for a in range(k) if not (flags >> a) & 1]
        step = len(free_agents)
        blocked = {positions[a] for a in range(k) if (flags >> a) & 1}
        for moved in _joint_moves(adj, positions, free_agents, blocked):
            new_pos = list(positions)
            for idx, a in enumerate(free_agents):
                new_pos[a] = moved[idx]
            nxt = (tuple(new_pos), flags)
            nd = d + step
            if nd < dist.get(nxt, 1 << 60):
                dist[nxt] = nd
                heapq.heappush(heap, (nd + h(nxt[0], flags), nd, nxt))
    return None, UNSOLVABLE
