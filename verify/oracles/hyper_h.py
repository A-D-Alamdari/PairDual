"""Oracle 4: the exact value of the overlapping-hypergraph program H(C).

Oracles 1 to 3 are `cost_validity.py`, `two_agent.py` and `ewmvc.py`, numbered
in that order.  This is the fourth.

    H(C) = min sum_{i} x_i   s.t.  sum_{i in S} x_i >= w_S  for every S in C,
                                   x in Z_{>=0}^k

This is the quantity `pairdual/hyper.py` produces *lower bounds* on, and the
quantity the hypergraph specification defines.  With
every |S| = 2 it degenerates to EWMVC, which `verify/oracles/ewmvc.py` already
solves; that overlap is deliberate and is used below as a third opinion.

Nothing here imports from `pairdual/`.  The row encoding `(w, S)` is taken
from the method definition, not from any implementation of it.

**The search box, and why enumerating it is exhaustive.**  In any optimal x,

    x_i <= M_i := max{ w_S : S in C, i in S }        (M_i = 0 if i is in no row)

Suppose x_i > M_i.  Lower x_i to M_i.  Take any row S containing i.  Then
sum_{j in S} x_j >= x_i = M_i >= w_S, because every x_j >= 0, so the constraint
still holds -- whatever the size of S, and in particular for |S| = 1, where the
constraint is x_i >= w_S on its own.  Rows not containing i are untouched.  The
objective strictly decreased, contradicting optimality.  An agent in no row
takes x_i = 0.  So the finite box prod_i [0, M_i] contains an optimum, and both
constructions below search inside it.

Note what the argument does NOT use: nothing about the rows being disjoint, and
nothing about their sizes.  Overlap is free here exactly as the method definition
says it is free in the claim.

`h_product` enumerates the box directly.  `h_dfs` assigns agents in a fixed
order, propagates the residual each partial assignment leaves on every row, and
cuts on the incumbent using a disjoint-residual lower bound.  `h_exact` runs
both whenever the box is small enough for the first and raises if they disagree.
"""
from __future__ import annotations

from itertools import product


def normalize(rows):
    """[(w, S)] canonical: w > 0 int, S a sorted tuple of distinct ints.

    Duplicate sets are resolved by taking the largest weight -- sum_{i in S} x_i
    >= w for several w is the same constraint as for their maximum.  Rows with
    w <= 0 impose nothing and are dropped.  Sorted by (-w, S), which is a total
    order on canonical rows and therefore independent of arrival order.

    This deliberately re-derives `hyper.normalize_rows` from the method definition
    rather than calling it: it is the thing being checked, so the oracle cannot
    borrow it.
    """
    best = {}
    for w, S in rows:
        w = int(w)
        key = tuple(sorted({int(a) for a in S}))
        if not key:
            raise ValueError("a row must name at least one agent")
        if w <= 0:
            continue
        best[key] = max(best.get(key, 0), w)
    return sorted(((w, S) for S, w in best.items()), key=lambda r: (-r[0], r[1]))


def agents_of(rows):
    return sorted({a for _w, S in rows for a in S})


def box(rows):
    """{agent: M_i}, the per-agent ceiling justified in the module docstring."""
    hi = {a: 0 for a in agents_of(rows)}
    for w, S in rows:
        for a in S:
            if w > hi[a]:
                hi[a] = w
    return hi


def box_size(rows):
    n = 1
    for m in box(normalize(rows)).values():
        n *= m + 1
        if n > 10 ** 12:
            return n
    return n


def h_product(rows, cap=4_000_000):
    """Exhaustive enumeration of prod_i [0, M_i].  None when the box is too big."""
    rows = normalize(rows)
    if not rows:
        return 0
    hi = box(rows)
    verts = sorted(hi)
    pos = {v: t for t, v in enumerate(verts)}
    size = 1
    for v in verts:
        size *= hi[v] + 1
        if size > cap:
            return None
    packed = [(w, [pos[a] for a in S]) for w, S in rows]
    best = None
    for x in product(*[range(hi[v] + 1) for v in verts]):
        tot = sum(x)
        if best is not None and tot >= best:
            continue
        if all(sum(x[t] for t in idx) >= w for w, idx in packed):
            best = tot
    return best


def h_dfs(rows):
    """Depth-first assignment with residual propagation and incumbent pruning."""
    rows = normalize(rows)
    if not rows:
        return 0
    hi = box(rows)
    # Assign the agents that appear in the most rows first: it settles the most
    # constraints earliest and so prunes hardest.  Ties broken by index, so the
    # order is a function of the row set alone.
    deg = {a: 0 for a in hi}
    for _w, S in rows:
        for a in S:
            deg[a] += 1
    order = sorted(hi, key=lambda a: (-deg[a], a))
    rank = {a: t for t, a in enumerate(order)}
    # Each row as (w, [ranks], last rank it mentions).
    packed = [(w, sorted(rank[a] for a in S)) for w, S in rows]
    packed = [(w, idx, idx[-1]) for w, idx in packed]

    # A feasible starting incumbent: x_a = M_a satisfies every row, since a row S
    # has sum_{a in S} M_a >= M_min >= w_S for any of its members.
    best = [sum(hi.values())]
    x = [0] * len(order)

    def lower_bound(p):
        """A valid lower bound on sum over the agents ranked >= p.

        Rows whose UNASSIGNED members are pairwise disjoint each force their own
        residual onto disjoint variables, so those residuals add.
        """
        res = []
        for w, idx, _last in packed:
            need = w - sum(x[t] for t in idx if t < p)
            if need <= 0:
                continue
            free = [t for t in idx if t >= p]
            if not free:
                return None                      # violated and unfixable
            res.append((need, free))
        res.sort(key=lambda r: -r[0])
        used = set()
        tot = 0
        for need, free in res:
            if any(t in used for t in free):
                continue
            used.update(free)
            tot += need
        return tot

    def rec(p, partial):
        if partial >= best[0]:
            return
        # `lower_bound` doubles as the feasibility test: a row whose residual is
        # still positive with no unassigned member left is violated for good.
        # Checking it BEFORE the leaf case is what makes a complete assignment
        # feasible before it is accepted as an incumbent.
        lb = lower_bound(p)
        if lb is None:
            return
        if partial + lb >= best[0]:
            return
        if p == len(order):
            best[0] = partial
            return
        for v in range(hi[order[p]] + 1):
            x[p] = v
            rec(p + 1, partial + v)
        x[p] = 0

    rec(0, 0)
    return best[0]


def h_exact(rows, cap=4_000_000):
    """H(C), with the two constructions cross-checked wherever both can run."""
    a = h_product(rows, cap=cap)
    b = h_dfs(rows)
    if a is not None and a != b:
        raise AssertionError(
            f"hyper_h oracle disagrees with itself: product={a} dfs={b} "
            f"on {normalize(rows)}"
        )
    return b


def components(rows):
    """Partition the canonical rows into connected components over agents.

    Two rows are joined when they share an agent.  No constraint links two
    components and the objective is a plain sum over agents, so the program
    separates: a vector is feasible exactly when its restriction to each
    component is, and the minima add.  This is what makes H exactly computable
    on a real instance, where the whole family is far too wide to enumerate but
    each connected piece is small.
    """
    rows = normalize(rows)
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for _w, S in rows:
        for a in S[1:]:
            union(S[0], a)
    groups = {}
    for w, S in rows:
        groups.setdefault(find(S[0]), []).append((w, S))
    return [groups[key] for key in sorted(groups)]


def h_exact_split(rows, cap=4_000_000, box_cap=400_000):
    """(H, exact) for a family of any width, by summing over its components.

    `exact` is False -- and the value is then only a lower bound, the sum over
    the components that could be enumerated -- when some component's box exceeds
    `box_cap`.  The caller is expected to report which it got rather than to
    assume.
    """
    total = 0
    exact = True
    for comp in components(rows):
        if box_size(comp) > box_cap:
            exact = False
            total += disjoint_greedy(comp)
            continue
        total += h_exact(comp, cap=cap)
    return total, exact


def feasible(rows, x):
    """Is the vector `x` (a dict agent -> value) feasible for H(C)?"""
    for w, S in normalize(rows):
        if sum(int(x.get(a, 0)) for a in S) < w:
            return False
    return all(int(v) >= 0 for v in x.values())


def disjoint_greedy(rows):
    """Total weight of a greedy disjoint subfamily, in canonical (-w, S) order.

    A valid lower bound on H(C): for feasible x, sum_i x_i >= sum over the
    chosen rows of sum_{i in S} x_i >= sum of their weights, because the chosen
    sets share no agent and no x_i is negative.  Re-derived here rather than
    imported, for the same reason as `normalize`.
    """
    used = set()
    tot = 0
    for w, S in normalize(rows):
        if used.isdisjoint(S):
            used.update(S)
            tot += w
    return tot
