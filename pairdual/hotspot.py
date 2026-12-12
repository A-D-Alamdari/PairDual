"""Two selectors that propose triples of agents to evaluate as groups.

The hypergraph master of `hyper.py` takes any family of subsets; this module
decides which subsets to spend `groupsolve.delta_group` on.  Both selectors take
only a plan, the shortest-path distances, and -- for the second -- the weighted
pair set F.  Neither builds or reads a multi-valued decision diagram.

NEITHER USES THE SEED-OUTSIDE-F CONDITION.  The cluster rule of beta_3
(not part of the method), `groups.select_groups` with `require_seed_outside_F`,
demands that a seed have NO incident edge in F, which is why that component fired only where
pairwise reasoning had already found nothing -- on this repository's stored
rows, essentially nowhere, and beta_3 is identically zero.  That condition does
not appear here in any form.  `triangle_triples` is deliberately its opposite:
it places groups exactly where pairwise reasoning found the MOST.

Both selectors are deterministic.  Their results are a function of their
arguments alone: every bucket, every ordering and every tie is broken by an
explicit total order on integers, and nothing is read out of a set or a dict in
iteration order.
"""
from __future__ import annotations

import itertools

__all__ = ["plan_arrivals", "hotspot_triples", "triangle_triples"]


def plan_arrivals(paths, goals):
    """`T_i` for each agent: the arrival time of Section 3, read off a plan.

    Section 3 (3-Section.tex): "Its arrival time T_i is the first step from
    which it never leaves g_i."  Concretely

        T_i = 1 + max{ t : paths[i][t] != goals[i] } ,

    and T_i = 0 when the agent is at its goal at every step.  `paths[i]` is
    agent i's vertex sequence over steps 0, 1, 2, ... as a stored plan gives it,
    padded to a common horizon.

    The value does not depend on the padding: padding appends goal vertices,
    which are exactly the steps the maximum ignores.  A caller that pads and a
    caller that does not get the same T_i, and index T_i is inside the unpadded
    path either way, because the last step is the goal and so the last non-goal
    step is at most len - 2.

    Raises ValueError when `paths[i]` does not end at `goals[i]`: under the
    terminal semantics of Section 3 a path that does not finish at its goal is
    not a path of a plan, and computing an arrival time for it would report a
    number for something that has not arrived.
    """
    out = []
    for i, p in enumerate(paths):
        if len(p) == 0:
            raise ValueError(f"agent {i}: empty path")
        g = int(goals[i])
        if int(p[-1]) != g:
            raise ValueError(
                f"agent {i}: path ends at {int(p[-1])}, not at its goal {g}")
        t = len(p) - 1
        while t >= 0 and int(p[t]) == g:
            t -= 1
        out.append(t + 1)          # t is the last non-goal step, or -1
    return out


def hotspot_triples(paths, goals, d, n_triples=200, tau=8, min_delay=1,
                    per_bucket=1):
    """Triples of agents that share a congested (vertex, time-window) in a plan.

    Congestion measured in the plan rather than inferred from the diagrams: the
    delay each agent actually took, `w_i = T_i - d_i`, and the places where
    delayed agents pile up.  `d` is the shortest-path distance vector of
    `sic.Distances.d`.

    The rule, in the order the method states it:

      1. `w_i = T_i - d_i`, from `plan_arrivals`.  A negative w_i means the plan
         beats the single-agent shortest path, which is impossible, so it is an
         error in the inputs rather than a datum -- most likely a plan and a
         distance vector from two different instances.
      2. Only agents with `w_i >= min_delay` are considered.  Fewer than three
         of them and there is no triple to form.
      3. Each such agent is placed in the bucket `(paths[i][t], t // tau)` for
         every `t` in `0 .. T_i` inclusive: the vertex it occupies and which
         window of `tau` steps it occupied it in.  An agent that waits at a
         vertex meets the same bucket several times and is held once -- a bucket
         holds AGENTS, so "fewer than 3 agents" counts agents and a triple never
         repeats one.
      4. Buckets with fewer than three agents are discarded.
      5. Buckets are ordered by `(-len(agents), -sum(w_i), key)`: the most
         crowded first, then the most delayed, then the key itself, which is a
         pair of ints and so breaks every remaining tie.
      6. Inside a bucket the agents are ordered by `(-w_i, i)` and the first
         `per_bucket` triples of `itertools.combinations` over that order are
         emitted, each as a sorted tuple.
      7. Duplicates across buckets keep their first emission; the first
         `n_triples` are returned.

    Nothing here reads F, and nothing here requires an agent to be ABSENT from
    F.  The seed-outside-F condition is not present.
    """
    T = plan_arrivals(paths, goals)
    k = len(paths)
    w = []
    for i in range(k):
        wi = T[i] - int(d[i])
        if wi < 0:
            raise ValueError(
                f"agent {i}: plan arrival {T[i]} is below its shortest-path "
                f"distance {int(d[i])}; the plan and the distances disagree")
        w.append(wi)

    busy = [i for i in range(k) if w[i] >= min_delay]
    if len(busy) < 3:
        return []

    # key -> agents, insertion-ordered and unique.  A dict of dicts rather than
    # a dict of sets: `dict` preserves insertion order, so even the intermediate
    # state is a function of the loop and not of a hash.  The orderings below
    # make the result independent of it regardless.
    buckets = {}
    for i in busy:
        p = paths[i]
        for t in range(T[i] + 1):
            buckets.setdefault((int(p[t]), t // tau), {})[i] = None

    ranked = []
    for key, members in buckets.items():
        if len(members) < 3:
            continue
        agents = list(members)
        ranked.append((-len(agents), -sum(w[i] for i in agents), key, agents))
    ranked.sort(key=lambda r: (r[0], r[1], r[2]))

    # A request for no triples returns none.  The emission loop below appends
    # BEFORE it tests `len(out) >= n_triples`, so at `n_triples = 0` it returned
    # one triple -- "the first 0" of a sequence, with one element in it.  The
    # guard is placed after steps 1 and 2 so that the ValueError of step 1 and
    # the `len(busy) < 3` rule still fire on their own inputs, and it cannot
    # affect any `n_triples >= 1`, which is every call this repository makes.
    if n_triples <= 0:
        return []

    out = []
    seen = set()
    for _n, _sw, _key, agents in ranked:
        order = sorted(agents, key=lambda i: (-w[i], i))
        for c, trip in enumerate(itertools.combinations(order, 3)):
            if c >= per_bucket:
                break
            st = tuple(sorted(trip))
            if st in seen:
                continue
            seen.add(st)
            out.append(st)
            if len(out) >= n_triples:
                return out
    return out


# The cap on the triangle enumeration.  Triangles are cubic in the worst case,
# and F on `warehouse-10-20-10-2-1` at k = 1000 carries a few thousand edges, so
# an uncapped enumeration is not bounded by anything the caller can see.  Only
# the heaviest edges can carry a heavy triangle -- the score is the sum of the
# three weights -- so restricting to the heaviest 600 keeps the top of the
# ranking intact for every triple all of whose edges are among them, at
# O(600 x max-degree) work.  It is stated rather than silent.
TRIANGLE_EDGE_CAP = 600


def triangle_triples(edges, n_triples=200, edge_cap=TRIANGLE_EDGE_CAP):
    """Triples all three of whose pairs are in F, heaviest first.

    The CONTROL selector, and deliberately the opposite of the beta_3 seed rule: it
    places groups where pairwise reasoning found the most, not where it found
    nothing.  If a triple's three pairs each carry a positive Delta-hat, the
    three-agent instance is the one most likely to carry more than the pairs can
    express -- and if it does not, that is the measurement the probe is for.

    `edges` is the weighted pair set F as `bound.compute_bound` builds it: a
    list of `(w, i, j)` with `w > 0`.  A pair repeated with two weights keeps the
    larger, and `(w, j, i)` is read as the pair `{i, j}`; neither occurs in what
    `bound.py` produces, and both are resolved rather than trusted.

    Ordering is by `(-score, triple)` with `score` the sum of the three weights,
    which is a total order because the triple itself breaks every tie.  Only the
    `edge_cap` heaviest edges, by `(-w, i, j)`, are considered.

    `edge_cap` DEFAULTS TO THE MODULE CONSTANT, so every call written before this
    parameter existed -- and every number already measured with one -- is
    unchanged.  It is a parameter because the cap is the binding constraint on
    real instances and not a formality: on `den312d` at k = 636, F holds 3234
    weighted pairs, so 600 keeps under a fifth of them and the selector returned
    92 triples against 200 requested.  Raising `n_triples` cannot get past that,
    and a branch decision that reads "the objective does not rise materially"
    must not rest on a family the cap, rather than the instance, made small.
    `scripts/25_run_hyper.py` exposes it as `--triangle-edge-cap` and records the
    value used.

    Cost is O(kept edges x max degree) for the enumeration plus the sort, so
    raising the cap raises the work superlinearly in the worst case; that is what
    the cap is for, and why the default does not move.
    """
    weight = {}
    for w, i, j in edges:
        w, i, j = int(w), int(i), int(j)
        if w <= 0 or i == j:
            continue
        key = (i, j) if i < j else (j, i)
        if w > weight.get(key, 0):
            weight[key] = w
    kept = sorted(weight.items(), key=lambda e: (-e[1], e[0]))[:edge_cap]
    weight = dict(kept)

    adj = {}
    for (i, j), _w in kept:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)

    # Each triangle is enumerated exactly once: the edge is taken with i < j and
    # the third vertex is required to be above both.
    scored = []
    for (i, j), wij in kept:
        for m in sorted(adj[i] & adj[j]):
            if m <= j:
                continue
            scored.append((-(wij + weight[(i, m)] + weight[(j, m)]), (i, j, m)))
    scored.sort()
    return [t for _s, t in scored[:n_triples]]
