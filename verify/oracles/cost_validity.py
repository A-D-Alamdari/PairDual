"""Oracle 1: is a plan valid, and what does it cost?

Written from Section 3 of the text, transcribed here so the reader can check
the transcription rather than trust it.  Nothing here imports from
`pairdual/`.

    "The path of an agent a_i is denoted pi_i and is defined at every time
    step, where pi_i^t in V is the location of a_i at time step t.  It
    satisfies pi_i^0 = s_i; for every t >= 0 either pi_i^{t+1} = pi_i^t (i.e.
    wait) or (pi_i^t, pi_i^{t+1}) in E (i.e. move); and there is a time step
    from which a_i reaches g_i and stays there."

    "T_i = min{ t >= 0 : pi_i^{t'} = g_i for all t' >= t }"          -- Eq. (7)

    "At a given time step, agents cannot be located in the same vertex,
    pi_i^t != pi_j^t for all i != j, and cannot traverse the same edge in
    opposite directions, (pi_i^t = pi_j^{t+1}) implies (pi_i^{t+1} != pi_j^t)
    for all i != j.  A plan that satisfies both conditions is a valid solution,
    and its cost is the sum of costs, SOC(Pi) = sum_i T_i."

    "The locations S = {s_1..s_k} are distinct, and so are G = {g_1..g_k}."

Four things follow that the code below depends on, and each is a decision a
reimplementation could get wrong in a way no test would notice:

1.  A path given as a finite list is a *prefix*.  Section 3 defines pi_i at
    every time step and requires the agent to stay at its goal once there, so
    the only consistent extension of a finite prefix is to repeat its last
    vertex forever.  A prefix whose last vertex is not g_i is therefore not a
    valid plan, not a plan that has yet to finish.

2.  Cost is the ARRIVAL TIME, not the number of non-wait actions and not the
    path length.  An agent that reaches g_i at t=3, is pushed off at t=4 and
    returns at t=7 has T_i = 7, not 3 and not 4.  This is the case a
    step-counting implementation gets wrong, and it is exactly the case the
    bound machinery creates.

3.  Only two conflict types exist.  There is no "following" conflict: agent j
    may move into the vertex agent i is leaving in the same time step.  A
    checker that forbids it would reject valid plans and, used as ground truth,
    would make a correct solver look broken.

4.  Beyond the horizon every agent is parked at its own goal and the goals are
    distinct, so no conflict can arise there and checking a finite horizon is
    sufficient.  This is why (4) needs the distinct-goals hypothesis, and the
    code asserts it rather than assuming it.

Two independent constructions are provided.  `evaluate_stepwise` walks the plan
one time step at a time; `evaluate_tabular` builds occupancy and transition
tables and reasons about them with set operations.  They share no control flow.
`crosscheck.py` runs both over every plan of a small enumerable family.
"""
from __future__ import annotations

# Reason codes.  A checker that says only "invalid" cannot be used to prove that
# a specific fault class is caught, which is what the validators need.
OK = "ok"
WRONG_COUNT = "wrong number of paths"
EMPTY_PATH = "empty path"
BAD_START = "does not start at s_i"
BAD_GOAL = "does not end parked at g_i"
ILLEGAL_STEP = "step is neither a wait nor a move along an edge"
VERTEX_CONFLICT = "two agents on one vertex"
SWAP_CONFLICT = "two agents traverse one edge in opposite directions"
DUP_START = "start locations are not distinct"
DUP_GOAL = "goal locations are not distinct"


def _pad(paths):
    """Extend every prefix to a common horizon by repeating its last vertex.

    See note (1) in the module docstring: a finite list is a prefix of a path
    defined at every time step, and the terminal semantics fix the extension.
    """
    horizon = max(len(p) for p in paths) - 1
    return [list(p) + [p[-1]] * (horizon + 1 - len(p)) for p in paths], horizon


def _check_instance(starts, goals):
    if len(set(starts)) != len(starts):
        return DUP_START
    if len(set(goals)) != len(goals):
        return DUP_GOAL
    return None


# --------------------------------------------------------------- construction A

def evaluate_stepwise(adj, starts, goals, paths):
    """(soc, ok, reason).  Simulate the plan one time step at a time.

    `adj` maps a vertex to an iterable of its neighbors; it is only read, never
    required to be symmetric, though Section 3's graph is undirected.
    """
    k = len(starts)
    bad = _check_instance(starts, goals)
    if bad:
        return None, False, bad
    if len(paths) != k or len(goals) != k:
        return None, False, WRONG_COUNT
    for p in paths:
        if not p:
            return None, False, EMPTY_PATH

    pi, horizon = _pad(paths)

    for i in range(k):
        if pi[i][0] != starts[i]:
            return None, False, f"{BAD_START} (agent {i})"

    for i in range(k):
        for t in range(horizon):
            u, v = pi[i][t], pi[i][t + 1]
            if u == v:
                continue                       # wait
            if v not in adj.get(u, ()):        # move along an edge
                return None, False, f"{ILLEGAL_STEP} (agent {i}, t={t})"

    # Terminal semantics: parked at the goal at the horizon.  Because _pad
    # repeats the last vertex, "at g_i at the horizon" is the same statement as
    # "at g_i from some time on".
    for i in range(k):
        if pi[i][horizon] != goals[i]:
            return None, False, f"{BAD_GOAL} (agent {i})"

    for t in range(horizon + 1):
        occupied = {}
        for i in range(k):
            v = pi[i][t]
            if v in occupied:
                return None, False, f"{VERTEX_CONFLICT} (t={t}, agents {occupied[v]},{i})"
            occupied[v] = i

    # (pi_i^t = pi_j^{t+1}) => (pi_i^{t+1} != pi_j^t).  The condition is
    # symmetric in i and j, so unordered pairs suffice.
    for t in range(horizon):
        for i in range(k):
            for j in range(i + 1, k):
                if pi[i][t] == pi[j][t + 1] and pi[i][t + 1] == pi[j][t]:
                    return None, False, f"{SWAP_CONFLICT} (t={t}, agents {i},{j})"

    # Equation (7), read directly: the least t after which the agent is never
    # off its goal is one past the last time it was off its goal.
    soc = 0
    for i in range(k):
        arrival = 0
        for t in range(horizon + 1):
            if pi[i][t] != goals[i]:
                arrival = t + 1
        soc += arrival
    return soc, True, OK


# --------------------------------------------------------------- construction B

def evaluate_tabular(adj, starts, goals, paths):
    """(soc, ok, reason).  Same definition, via occupancy and transition tables.

    Deliberately structured differently from `evaluate_stepwise`: conflicts are
    found by looking for collisions in dictionaries rather than by comparing
    agents pairwise, and the arrival time is computed by scanning backwards from
    the horizon instead of forwards from zero.
    """
    k = len(starts)
    bad = _check_instance(starts, goals)
    if bad:
        return None, False, bad
    if len(paths) != k or len(goals) != k:
        return None, False, WRONG_COUNT
    if any(len(p) == 0 for p in paths):
        return None, False, EMPTY_PATH

    pi, horizon = _pad(paths)

    # Legal transitions as an explicit relation, including the self-loops that
    # represent waiting.  Membership then replaces the wait/move case split.
    legal = {(u, u) for u in adj}
    for u, vs in adj.items():
        for v in vs:
            legal.add((u, v))

    starts_seen = [p[0] for p in pi]
    if starts_seen != list(starts):
        i = next(a for a in range(k) if starts_seen[a] != starts[a])
        return None, False, f"{BAD_START} (agent {i})"

    ends = [p[horizon] for p in pi]
    if ends != list(goals):
        i = next(a for a in range(k) if ends[a] != goals[a])
        return None, False, f"{BAD_GOAL} (agent {i})"

    steps = {}          # (t, u, v) -> agent, for every transition actually taken
    for i in range(k):
        for t in range(horizon):
            u, v = pi[i][t], pi[i][t + 1]
            if (u, v) not in legal:
                return None, False, f"{ILLEGAL_STEP} (agent {i}, t={t})"
            steps[(t, u, v)] = i

    for t in range(horizon + 1):
        column = [pi[i][t] for i in range(k)]
        if len(set(column)) != k:
            dup = next(v for v in column if column.count(v) > 1)
            who = [i for i in range(k) if pi[i][t] == dup]
            return None, False, f"{VERTEX_CONFLICT} (t={t}, agents {who[0]},{who[1]})"

    for (t, u, v), i in steps.items():
        j = steps.get((t, v, u))
        if j is not None and j != i:
            return None, False, f"{SWAP_CONFLICT} (t={t}, agents {min(i,j)},{max(i,j)})"

    soc = 0
    for i in range(k):
        t = horizon
        while t >= 0 and pi[i][t] == goals[i]:
            t -= 1
        soc += t + 1        # t is the last off-goal index, or -1 if never off
    return soc, True, OK


def evaluate(adj, starts, goals, paths):
    """The oracle proper: both constructions, and they must agree.

    Downstream phases call this.  If the two constructions ever disagree the
    oracle raises rather than picking one, because at that point it is not an
    oracle.
    """
    a = evaluate_stepwise(adj, starts, goals, paths)
    b = evaluate_tabular(adj, starts, goals, paths)
    if a[0] != b[0] or a[1] != b[1]:
        raise AssertionError(
            f"cost/validity oracle disagrees with itself: stepwise={a} tabular={b} "
            f"starts={starts} goals={goals} paths={paths}"
        )
    return a
