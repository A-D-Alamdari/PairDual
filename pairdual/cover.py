"""Lower bounds on the edge-weighted minimum vertex cover of H.

    EWMVC(H) = min sum_i x_i  s.t.  x_i + x_j >= w_ij on every edge, x_i in Z>=0

Every routine here returns a *lower* bound on that value, so L = SIC + lambda
stays valid whichever one is used.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def greedy_matching_bound(edges):
    """Weight of a greedy maximum-weight matching: a valid EWMVC lower bound.

    A matching's edges are vertex-disjoint, so each needs its own x mass.

    The sort key is a *total* order on edges, not just on weight.  Python's sort
    is stable, so ordering by `-w` alone would leave equal-weight edges in
    arrival order, and `bound._pool_map` collects pair results through
    `imap_unordered` -- the greedy could then pick a different matching, and
    report a different total, purely as a function of the worker count.
    Ordering by `(-w, i, j)` makes the choice depend only on the edge set.
    """
    used = set()
    total = 0
    for w, i, j in sorted(edges, key=lambda e: (-e[0], e[1], e[2])):
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        total += w
    return total


def _model(edges):
    nodes = sorted({i for _, i, _ in edges} | {j for _, _, j in edges})
    idx = {v: t for t, v in enumerate(nodes)}
    m = len(edges)
    rows = np.repeat(np.arange(m), 2)
    cols = np.empty(2 * m, dtype=np.int64)
    w = np.empty(m, dtype=float)
    hi = np.zeros(len(nodes))
    for e, (wt, i, j) in enumerate(edges):
        cols[2 * e] = idx[i]
        cols[2 * e + 1] = idx[j]
        w[e] = wt
        hi[idx[i]] = max(hi[idx[i]], wt)
        hi[idx[j]] = max(hi[idx[j]], wt)
    A = coo_matrix((np.ones(2 * m), (rows, cols)), shape=(m, len(nodes))).tocsr()
    return A, w, hi, len(nodes)


def bnb_bound(edges, node_limit=None, time_limit=None, max_edges=200000):
    """lambda_bnb by Equation (13), under the NODE limit N_cover.

    Section 4: "a partial branch-and-bound on
    Equation (9), run on a separate processor under a node limit N_cover".

    A wall-clock limit makes the answer a function of how loaded
    the machine is, and can return a valid-but-useless 0 at a 1 ms limit.  A node limit cannot do that, which is why
    Section 4 specifies one.

    `time_limit` is retained as a SAFETY cutoff only.  It defaults to None --
    off -- and when it fires the method string says so, so that a
    machine-dependent answer is never silently mixed with a reproducible one.

    Returns (value, method).  `method` is one of `empty`, `too many edges`,
    `bnb_exhausted` (the optimum, proved), `bnb_node_limit`, or
    `bnb_TIME_LIMIT` (the safety cutoff fired -- not reproducible).
    """
    node_limit = N_COVER_DEFAULT if node_limit is None else node_limit
    lam, info = bnb_partial(edges, node_limit=node_limit,
                            time_limit=time_limit, max_edges=max_edges)
    if lam is None:
        return None, info["stopped"]
    if info["stopped"] == "empty":
        return 0, "empty"
    if info["stopped"].startswith("TIME LIMIT"):
        return lam, "bnb_TIME_LIMIT"
    return lam, "bnb_exhausted" if info["proved_optimal"] else "bnb_node_limit"


def ewmvc_bound(edges, node_limit=None, time_limit=None, max_edges=200000):
    """Best available lower bound on EWMVC(H) and the method that produced it.

    This is beta_1: the maximum of the greedy matching and the branch and
    bound.  Returns (lambda, method).  `milp_exact` is EWMVC itself;
    `milp_dual` is the branch-and-bound dual bound after the time limit; both
    are valid, as is the greedy matching fallback.
    """
    edges = [(int(w), int(i), int(j)) for w, i, j in edges if w > 0]
    if not edges:
        return 0, "empty"
    match = greedy_matching_bound(edges)
    val, method = bnb_bound(edges, node_limit=node_limit, time_limit=time_limit,
                            max_edges=max_edges)
    if val is not None and val >= match:
        return val, method
    return match, "matching"

# ---------------------------------------------------------------------------
# Equation (13): the partial branch and bound, with both terms.
#
# Section 4:
#
#   "The second is a partial branch-and-bound on Equation (9), run on a separate
#    processor under a node limit N_cover.  When the limit stops it, every
#    feasible solution falls into one of three cases: it is the incumbent, it
#    lies in a still-open subproblem, or it lies in one already pruned, in which
#    case its value is at least that of the incumbent.  The smallest value any
#    solution can have is therefore
#        lambda_bnb = min{ z_inc, min_{q in Q} z_q }
#    ... The incumbent term cannot be dropped, since once any open bound exceeds
#    z_inc, the incumbent returns the smallest value."
#
# That last sentence is a SOUNDNESS requirement, not a tightness one.  Once
# every open bound exceeds z_inc, `min_q z_q` alone is strictly greater than the
# optimum -- the search has proved the incumbent optimal -- so reporting it
# without the incumbent term would report a lower bound ABOVE C*, and L would
# not be admissible.  A1 constructs that case and reports it.
#
# scipy.optimize.milp cannot supply this: it runs to completion and exposes no
# open subproblems.  Using HiGHS's own `mip_dual_bound` instead would be a
# different quantity that coincides with the optimum only when the solve closes.

N_COVER_DEFAULT = 100_000        # Section 6's N_cover


def _lp_bound(A, w, lo, hi):
    """LP relaxation of Eq. (9) restricted to the box [lo, hi].

    Returns (objective, x, status).  On success `status` is 0; on failure the
    objective and the point are None and `status` is `linprog`'s own, which the
    caller MUST look at.

    WHY THE STATUS IS RETURNED AND NOT JUST A None.  `linprog` sets
    `success = False` for four different things: iteration limit (1), the
    problem appearing infeasible (2), appearing unbounded (3), and numerical
    difficulty (4).  Only 2 licenses the caller to drop the node.  Returning
    `(None, None)` for all four and pruning in `bnb_partial` on any of them
    removes a subproblem from Q whose solutions
    were never bounded -- and Eq. (13) then minimizes over too small a set and
    can report a value ABOVE the true optimum.  That is inadmissible and is not
    what Section 5 proves.  Status 3 cannot arise here (the box is bounded and
    the objective is a non-negative sum), so the live distinction is 2 against
    1 and 4.

    The relaxation is a valid lower bound on every integer solution inside the
    box, which is what makes a node's bound admissible.
    """
    from scipy.optimize import linprog
    res = linprog(
        c=np.ones(len(lo)),
        A_ub=-A, b_ub=-w,                 # -(x_i + x_j) <= -w_ij
        bounds=list(zip(lo, hi)),
        method="highs",
    )
    if not res.success or res.x is None:
        # `success` True with `x` None should not happen; call it numerical (4)
        # rather than reading a status of 0 as "solved".
        st = int(getattr(res, "status", 4))
        return None, None, (st if st else 4)
    return float(res.fun), res.x, 0


def bnb_partial(edges, node_limit=N_COVER_DEFAULT, time_limit=None,
                max_edges=200000):
    """(lambda_bnb, info) by Equation (13).

    `node_limit` is N_cover, a count of branch-and-bound nodes expanded -- the
    limit Section 4 specifies.  `time_limit`, if given, is a SAFETY cutoff only;
    when it fires it is recorded in `info["stopped"]`, because a wall clock makes
    the answer depend on the machine and that has to be visible rather than
    inferred.

    `info` carries z_inc, the minimum open bound, the node count, and why the
    search stopped, so a caller can tell a proven optimum from a truncation.
    """
    import heapq
    import time as _time

    edges = [(int(w), int(i), int(j)) for w, i, j in edges if w > 0]
    if not edges:
        return 0, {"stopped": "empty", "z_inc": 0, "min_open": None,
                   "nodes": 0, "proved_optimal": True, "n_open": 0}
    if len(edges) > max_edges:
        return None, {"stopped": "too many edges", "z_inc": None,
                      "min_open": None, "nodes": 0, "proved_optimal": False,
                      "n_open": 0}

    A, w, hi0, nv = _model(edges)
    lo0 = np.zeros(nv)     # A stays sparse: densifying it is O(edges x vertices)

    # x_i = maxw_i is always feasible, so an incumbent exists from the start and
    # Equation (13)'s first term is defined at every node count, including zero.
    z_inc = float(hi0.sum())
    t0 = _time.perf_counter()

    root_val, root_x, root_st = _lp_bound(A, w, lo0, hi0)
    if root_val is None:
        # x = hi satisfies every row, so the ROOT box is never genuinely
        # infeasible and `root_st == 2` cannot honestly arise here; a failure at
        # the root is numerical.  Either way the caller gets None and falls back
        # to the greedy bound, which is admissible whatever happened.
        return None, {"stopped": "root infeasible", "z_inc": None,
                      "min_open": None, "nodes": 0, "proved_optimal": False,
                      "n_open": 0, "n_lp_failures": 0 if root_st == 2 else 1}

    def integral(x):
        return bool(np.all(np.abs(x - np.round(x)) < 1e-6))

    def round_up(x):
        """A feasible integer point from any LP point: ceil is feasible because
        ceil(x_i) + ceil(x_j) >= x_i + x_j >= w_ij."""
        return float(np.ceil(x - 1e-9).sum())

    z_inc = min(z_inc, round_up(root_x))
    tie = 0
    open_q = [(math.ceil(root_val - 1e-6), tie, lo0, hi0)]
    nodes = 0
    stopped = "exhausted"
    # Nodes whose LP could not be SOLVED, as opposed to nodes proved infeasible.
    # They are still open: `stuck` holds a valid lower bound for each, and they
    # enter Q in the Equation (13) minimization below.  See the note at the
    # pruning site.
    stuck = []
    n_lp_fail = 0

    while open_q:
        if nodes >= node_limit:
            stopped = "node limit"
            break
        if time_limit is not None and _time.perf_counter() - t0 > time_limit:
            stopped = "TIME LIMIT (safety cutoff)"
            break
        zq, _t, lo, hi = heapq.heappop(open_q)
        nodes += 1
        if zq >= z_inc:
            continue                      # pruned: cannot beat the incumbent
        val, x, st = _lp_bound(A, w, lo, hi)
        if val is None:
            if st == 2:
                continue                  # pruned: the box is infeasible, so it
                                          # holds no solution to leave out of Q
            # NOT infeasible -- the LP could not be solved (iteration limit or
            # numerical difficulty).  Dropping the node would remove a
            # subproblem from Q whose solutions nothing bounds, and Equation
            # (13) would then minimize over too small a set and could report a
            # value ABOVE the optimum.  So the node STAYS OPEN, carrying the
            # bound it was popped with.
            #
            # `zq` is a valid lower bound on every integer point of this node's
            # box: it is ceil of the LP optimum over the PARENT box, which
            # contains this one, so it bounds this subproblem from below and is
            # exactly the `z_q` Equation (13) asks for.  It is not re-expanded,
            # so the search terminates; it is not proved optimal either, which
            # `proved_optimal` below records.
            #
            # NOTE the incumbent-only alternative is NOT sound while work
            # remains: `z_inc` is the objective of a FEASIBLE point, hence an
            # UPPER bound on the optimum.  Equation (13) is a minimum precisely
            # so the incumbent term can only lower the reported value, never
            # stand alone with subproblems still open.
            stuck.append(zq)
            n_lp_fail += 1
            continue
        bound = math.ceil(val - 1e-6)
        if bound >= z_inc:
            continue
        z_inc = min(z_inc, round_up(x))
        if integral(x):
            z_inc = min(z_inc, float(np.round(x).sum()))
            continue                      # this subproblem is solved
        frac = int(np.argmax(np.abs(x - np.round(x))))
        v = x[frac]
        left_lo, left_hi = lo.copy(), hi.copy()
        left_hi[frac] = math.floor(v)
        right_lo, right_hi = lo.copy(), hi.copy()
        right_lo[frac] = math.ceil(v)
        for nlo, nhi in ((left_lo, left_hi), (right_lo, right_hi)):
            if nlo[frac] > nhi[frac]:
                continue
            tie += 1
            heapq.heappush(open_q, (bound, tie, nlo, nhi))

    # Equation (13), both terms.  Q is EVERY still-open subproblem: a node that
    # was popped and pruned is not open, and by the clause its solutions are
    # already worth at least z_inc.  Filtering Q by `< z_inc` would be a
    # different quantity.
    # A node whose LP failed is OPEN, so its bound belongs in this minimum
    # alongside the queue's.
    open_bounds = [q[0] for q in open_q] + stuck
    min_open = min(open_bounds) if open_bounds else None
    if min_open is None:
        lam = int(z_inc)                  # nothing open: the incumbent is optimal
    else:
        lam = int(min(z_inc, min_open))
    return lam, {
        "stopped": stopped,
        "z_inc": int(z_inc),
        "min_open": int(min_open) if min_open is not None else None,
        "nodes": nodes,
        "n_open": len(open_q) + len(stuck),
        # An unsolved node leaves a subproblem unexplored, so the search has
        # NOT proved the incumbent optimal even if the queue drained.  The
        # value stays admissible because `min_open` bounds that subproblem;
        # what changes is only the claim made about it.
        "proved_optimal": stopped == "exhausted" and not stuck,
        "incumbent_binds": min_open is not None and z_inc <= min_open,
        "n_lp_failures": n_lp_fail,
        "seconds": round(_time.perf_counter() - t0, 3),
    }
