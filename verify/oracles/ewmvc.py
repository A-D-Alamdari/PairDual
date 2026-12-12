"""Oracle 3: the exact edge-weighted minimum vertex cover.

    EWMVC(H) = min sum_i x_i   s.t.  x_i + x_j >= w_ij on every edge {i,j},
                                     x_i in Z_{>=0}

This is the quantity `pairdual/cover.py` produces *lower bounds* on, and the
quantity Equation (9) of Section 4 asks for.  With unit weights it degenerates
to the ordinary minimum vertex cover, which is what beta_2 uses, so the same
oracle covers both.

Nothing here imports from `pairdual/`, and the only thing shared with `cover.py` is the
edge encoding `(w, i, j)`; the algorithms (HiGHS and a greedy matching) share
nothing with either construction below.

**The search bound, and why it is exact.**  In any optimal solution
x_i <= max{ w_ij : j adjacent to i }.  Suppose x_i exceeded that maximum; lower
it to it.  Every constraint on an edge {i,j} still holds, because the new x_i is
itself already >= w_ij, so x_i + x_j >= w_ij regardless of x_j.  No other
constraint mentions x_i.  The objective strictly decreased, contradicting
optimality.  Isolated vertices take x_i = 0.  So enumerating the finite box
prod_i [0, maxw_i] is exhaustive, and both constructions search inside it.

`ewmvc_product` enumerates the box directly.  `ewmvc_dfs` assigns vertices in a
fixed order, propagating the lower bound each partial assignment forces on the
vertices still free, and cutting on the incumbent.  They agree or the oracle
raises.
"""
from __future__ import annotations

from itertools import product


def _normalise(edges):
    """(vertices, [(w, i, j)]) with w > 0, i < j, one entry per pair.

    Duplicate pairs are resolved by taking the largest weight: x_i + x_j >= w
    for several w is the same as for their maximum.  Non-positive weights impose
    nothing and are dropped.
    """
    best = {}
    for w, i, j in edges:
        w = int(w)
        if w <= 0:
            continue
        a, b = (i, j) if i <= j else (j, i)
        if a == b:
            raise ValueError(f"self-loop on vertex {a}: 2*x_a >= w is a different constraint")
        best[(a, b)] = max(best.get((a, b), 0), w)
    verts = sorted({v for pair in best for v in pair})
    return verts, [(w, a, b) for (a, b), w in sorted(best.items())]


def _bounds(verts, es):
    hi = {v: 0 for v in verts}
    for w, a, b in es:
        hi[a] = max(hi[a], w)
        hi[b] = max(hi[b], w)
    return hi


# --------------------------------------------------------------- construction A

def ewmvc_product(edges, max_states=4_000_000):
    """Exhaustive enumeration of the box prod_i [0, maxw_i].

    Returns the exact optimum, or raises if the box is larger than
    `max_states` -- an oracle that silently switched to an approximation would
    be worse than no oracle.
    """
    verts, es = _normalise(edges)
    if not es:
        return 0
    hi = _bounds(verts, es)
    size = 1
    for v in verts:
        size *= hi[v] + 1
        if size > max_states:
            raise ValueError(
                f"box has more than {max_states} points ({len(verts)} vertices); "
                f"outside this oracle's domain"
            )
    idx = {v: t for t, v in enumerate(verts)}
    cons = [(w, idx[a], idx[b]) for w, a, b in es]
    best = None
    for x in product(*[range(hi[v] + 1) for v in verts]):
        s = sum(x)
        if best is not None and s >= best:
            continue
        if all(x[a] + x[b] >= w for w, a, b in cons):
            best = s
    return best


# --------------------------------------------------------------- construction B

def ewmvc_dfs(edges):
    """Assign vertices in order, propagating the forced remainder, cut on the incumbent.

    At each node the value already fixed on assigned vertices forces, for every
    still-free vertex, a floor equal to the largest unmet demand on its edges to
    assigned vertices.  Summing those floors is an admissible completion bound,
    so the cut is exact rather than heuristic.
    """
    verts, es = _normalise(edges)
    if not es:
        return 0
    hi = _bounds(verts, es)
    # Most-constrained first: it shrinks the tree and changes the traversal
    # order relative to construction A, which is the point of a cross-check.
    deg = {v: 0 for v in verts}
    for _w, a, b in es:
        deg[a] += 1
        deg[b] += 1
    order = sorted(verts, key=lambda v: (-deg[v], -hi[v], v))
    inc_edges = {v: [] for v in verts}
    for w, a, b in es:
        inc_edges[a].append((b, w))
        inc_edges[b].append((a, w))

    best = [sum(hi[v] for v in verts)]      # feasible: x_i = maxw_i satisfies all
    x = {}

    def floor_for(v):
        """Largest demand on v that its already-assigned neighbors cannot meet."""
        f = 0
        for u, w in inc_edges[v]:
            if u in x:
                f = max(f, w - x[u])
        return max(0, f)

    def rec(t, total):
        if total >= best[0]:
            return
        if t == len(order):
            best[0] = total
            return
        # completion bound: every unassigned vertex must already pay its floor
        forced = 0
        for v in order[t:]:
            forced += floor_for(v)
        if total + forced >= best[0]:
            return
        v = order[t]
        lo = floor_for(v)
        for val in range(lo, hi[v] + 1):
            x[v] = val
            rec(t + 1, total + val)
            del x[v]

    rec(0, 0)
    return best[0]


def ewmvc(edges):
    """The oracle proper: both constructions, and they must agree."""
    a = ewmvc_product(edges)
    b = ewmvc_dfs(edges)
    if a != b:
        raise AssertionError(
            f"EWMVC oracle disagrees with itself: product={a} dfs={b} edges={edges}"
        )
    return a


def mvc(edges_unweighted):
    """Ordinary minimum vertex cover: EWMVC with every weight 1.

    This is Equation (9) at unit weights, which is what beta_2 computes over
    F_CG.  With w = 1 the box is prod_i [0,1], so the optimum is a 0/1 vector,
    i.e. a vertex cover in the usual sense.
    """
    return ewmvc([(1, i, j) for i, j in edges_unweighted])
