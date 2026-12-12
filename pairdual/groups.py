"""Selection of pairwise-disjoint agent clusters, for the beta_3 component.

For pairwise-disjoint sets C the values simply add:
`sum_C Delta_C <= C* - SIC`, by the same restriction argument used for pairs,
with disjointness ruling out double counting.  So there is no cover step here
-- the selection itself is the whole aggregation.

WHERE A CLUSTER GOES IS THE WHOLE POINT.  Section 4 places clusters where
pairwise reasoning has found NOTHING:

    "the seed is the first agent on that list that still has no incident edge
     in F, so that clusters are placed where pairwise reasoning has so far
     found nothing"

because that is the only regime in which beta_3 can contribute something
beta_1 cannot: there every Delta_ij is zero, F is empty, and beta_1 gives
nothing however long it runs.  A cluster seeded ON a heavy edge of F instead
re-counts a delay the matching already charges for, and consumes sigma agents
the matching could have spent on sigma/2 pairs, so it is structurally almost
bound to lose to it.  `select_groups` implements the first rule.
`select_groups_matching` keeps the second, because at sigma = 2 it reproduces
the greedy maximum-weight matching of cover.py exactly and that identity is
what the wiring tests assert.

SEEDING.  Section 4 orders candidate seeds by their number of incident CARDINAL
conflicts, taken from F_CG.  That is what happens: `pairdual/mdd.py` builds the
multi-valued decision diagrams and `bound.compute_bound` passes
`cardinal_adjacency` in as `conflict_adj` under the default
`seed_ordering="cardinal"`.  The root-conflict graph -- pairs whose fixed
shortest paths collide -- remains selectable as `seed_ordering="conflict"`; it
is a superset of F_CG, so the ordering it gives is coarser but never wrong about
which agents are involved.
The clause that decides WHERE a cluster is placed -- "the first agent on that
list that still has no incident edge in F" -- is implemented exactly.  A
cardinal conflict forces Delta_ij >= 1, so F_CG is a subset of F once the pair
queue has drained and the condition is satisfiable only when pair truncation
(a cardinal pair that hits N_max enters F with Delta-hat = 0) leaves an agent
without incident edges; the group bound then equals the cover bound.
"""
from __future__ import annotations


def _agents_in_F(edges):
    out = set()
    for w, i, j in edges:
        if w > 0:
            out.add(i)
            out.add(j)
    return out


def select_groups(edges, sigma, n_groups=None, conflict_adj=None, theta=1,
                  require_seed_outside_F=True):
    """Disjoint clusters of size <= sigma, placed where F is empty.

    `edges`        (weight, i, j) with weight > 0: the set F.
    `conflict_adj` {agent: set of agents it conflicts with at the root}, the
                   stand-in for F_CG described above.
    `theta`        an agent needs at least this many incident conflicts to be a
                   candidate seed.

    `require_seed_outside_F` is section 4's clause "the first agent on that list
    that still has no incident edge in F".  It is True because that is what the
    the method says.  Setting it False is alternative (b):
    it keeps F_CG for seeding and extension and drops the placement condition,
    which is the one clause that cannot be satisfied once the pair queue has
    drained.  Nothing in the shipped configuration passes False -- the
    measurement harness does, and says so.

    Returns [] when `conflict_adj` is absent or empty: with no conflict graph
    there is no seed list, and inventing one from F would put the clusters back
    exactly where section 4 says they must not go.
    """
    if sigma < 2:
        raise ValueError("sigma must be at least 2")
    if not conflict_adj:
        return []
    in_F = _agents_in_F(edges)

    # section 4: agents with at least theta incident conflicts, in decreasing
    # order of that count; ties by smallest agent id, so the rule is
    # deterministic
    order = sorted(
        (a for a, nb in conflict_adj.items() if len(nb) >= theta),
        key=lambda a: (-len(conflict_adj[a]), a),
    )

    used = set()
    groups = []
    for seed in order:
        # "the first agent on that list that still has no incident edge in F"
        if seed in used:
            continue
        if require_seed_outside_F and seed in in_F:
            continue
        members = [seed]
        used.add(seed)
        while len(members) < sigma:
            # "the sigma-1 agents with which it shares the most cardinal
            # conflicts, skipping any agent already placed"
            scores = {}
            for u in members:
                for v in conflict_adj.get(u, ()):
                    if v in used:
                        continue
                    scores[v] = scores.get(v, 0) + 1
            if not scores:
                break
            best = min(scores, key=lambda v: (-scores[v], v))
            members.append(best)
            used.add(best)
        if len(members) < 2:
            used.discard(seed)  # a single agent is not a cluster
            continue
        groups.append(tuple(sorted(members)))
        if n_groups is not None and len(groups) >= n_groups:
            break
    return groups


def select_groups_matching(edges, sigma, n_groups=None):
    """Heaviest unused edge of F seeds a cluster.

    Kept because at sigma = 2 it reproduces cover.greedy_matching_bound exactly
    -- same ordering, same acceptance rule -- and that identity is what
    tests/test_bound.py and scripts/00_gate_sigma.py assert about the wiring
    between groupsolve.py and the pairwise phase.  It is NOT the placement rule
    section 4 specifies and is not what compute_bound uses for beta_3.
    """
    if sigma < 2:
        raise ValueError("sigma must be at least 2")
    adj = {}
    for w, i, j in edges:
        if w <= 0:
            continue
        adj.setdefault(i, {})[j] = w
        adj.setdefault(j, {})[i] = w

    used = set()
    groups = []
    for w, i, j in sorted(edges, key=lambda e: (-e[0], e[1], e[2])):
        if w <= 0 or i in used or j in used:
            continue
        members = [i, j]
        used.add(i)
        used.add(j)
        while len(members) < sigma:
            scores = {}
            for u in members:
                for v, wv in adj.get(u, {}).items():
                    if v in used:
                        continue
                    scores[v] = scores.get(v, 0) + wv
            if not scores:
                break
            best = min(scores, key=lambda v: (-scores[v], v))
            members.append(best)
            used.add(best)
        groups.append(tuple(sorted(members)))
        if n_groups is not None and len(groups) >= n_groups:
            break
    return groups
