"""Lower bounds on the overlapping-hypergraph master, the generalization of H.

For a family C of subsets of the agents, each S in C carrying a weight w_S,

    H(C) = min sum_{i=1..k} x_i  s.t.  sum_{i in S} x_i >= w_S for every S in C,
                                       x in Z_{>=0}^k .

With w_S = Delta-hat_S -- the value `groupsolve.delta_group` returns for S --
`SIC(I) + H(C) <= C*(I)` for ANY family C, overlapping or not.  The derivation
is the same restriction argument that
Prop. 5.3 (Root bound) uses for pairs: x*_i = T*_i - d_i, taken from an optimal
plan, is feasible for every row at once, because restricting a valid solution
for I to any B removes conditions but violates none (Section 3), so
sum_{i in S} x*_i >= c*_S - sum_{i in S} d_i >= Delta-hat_S for every S.

WHY THE SUBSETS MAY OVERLAP.  The single point x* satisfies every row of the
program simultaneously, so nothing in the argument asks the S to be pairwise
disjoint.  Disjointness is what the beta_3 component (not part of the method)
assumes, and it is why that component is a SUM over clusters rather than a cover; a sum can
charge the same delay twice and so is not admissible without disjointness
(Prop. 5.5).  H(C) charges it once by construction.  No routine in this module
imposes disjointness on the rows.

    |S| = 2 IS THE PAIR CASE.  H over a family of two-element sets and
    EWMVC(F, Delta-hat) of Eq. (9) are the same program written twice, so this
    module must agree with `cover.py` on every edge set, at every node limit.
    That is a design requirement, not an analogy: see the identity requirement
    of the method definition, Section 1.3.  It is met by generalizing cover.py node
    for node rather than by dispatching on |S|, and this module accordingly
    calls nothing in cover.py except to import the one shared constant.

SELF-LOOPS, AND THE ONE PLACE THIS MODULE DELIBERATELY DIFFERS FROM cover.py.
A row is `(w, S)` with `S` a SET, so `(w, (i, i))` names the one-element set
`{i}` and this module solves

    x_i >= w .

`cover.py` on the same edge solves `2 x_i >= w`, because `cover._model` writes
the column index twice and `coo_matrix` SUMS duplicate entries.  An independent check measured 894 value mismatches over 12 000 randomized comparisons and
every one of them contained a self-loop; duplicated and reversed edges agree.

THIS MODULE'S READING IS THE CORRECT ONE for a set-indexed constraint.  It is
what Eq. (9) says when the index set has one element, and it is what makes the
|S| = 1 case of the admissibility argument work: the initial incumbent
`x_i = max{w_S : S contains i}` satisfies `x_i >= w_S` exactly, and
`sum_{i in S} x*_i >= Delta-hat_S` at |S| = 1 reads `x*_i >= Delta-hat_{i}`.
`cover`'s is what a sparse-matrix constructor happens to do with a repeated
index, not anything the program says.

SO THE IDENTITY REQUIREMENT IS SCOPED, NOT VIOLATED.  the method definition's identity is
stated for the edge lists `bound.py` PRODUCES, and self-loops lie outside that
set by construction:

  * `filter.candidate_pairs` returns pairs with `i < j`;
  * the deferred-pair phase replaces an existing edge's weight in place rather
    than appending a second entry, so no `(w, i, i)` can arise there either;
  * a group naming one agent twice is rejected by `groupsolve.solve_group`
    (`len(set(goals)) != k`) and raises `Unsolvable` in `compute_bound` long
    before it could reach this module.

A self-loop is therefore a violated contract on inputs the artifact never
constructs, and not a wrong number anywhere.
section 12.2.

`cover.py` is not modified by this module.  The handling of a failed LP in
`_lp_bound` and `bnb_partial` is identical here.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

# The one permitted dependency on cover.py: N_cover has ONE definition, so a
# change to Section 6's parameter moves both modules at once.
from .cover import N_COVER_DEFAULT

__all__ = [
    "N_COVER_DEFAULT",
    "normalize_rows",
    "disjoint_family",
    "disjoint_family_bound",
    "hyper_bnb_partial",
    "hyper_bnb_bound",
    "hyper_bound",
]


def normalize_rows(rows):
    """The canonical form of a row family: `[(w, S), ...]`, sorted by `(-w, S)`.

    A row is `(w, S)` with `w` a Python int and `S` a tuple of distinct agent
    indices in strictly increasing order.  This accepts `S` as any iterable of
    ints and applies four reductions, none of which changes H(C):

      * `w <= 0` is dropped.  `sum_{i in S} x_i >= w` with `w <= 0` is implied
        by `x >= 0`, so the row constrains nothing.
      * `S` is sorted and DE-DUPLICATED.  A row is `(w, S)` with `S` a SET, so
        `(3, (0, 0, 1))` names the set {0, 1} and means `x_0 + x_1 >= 3`.  The
        repeated index is a way of writing the set, not a second constraint and
        not a coefficient of two.
      * Two rows on the same `S` collapse to the larger `w`: the stronger
        constraint implies the weaker one, so keeping the maximum loses nothing
        and keeping both is redundant.
      * The result is sorted by `(-w, S)`, a TOTAL order on rows.  Every
        consumer here reads the list in order, and `bound._pool_map` collects
        group results through `imap_unordered`, so an order that depended on
        arrival would make `disjoint_family_bound` -- and the constraint row
        order of the LP -- a function of the worker count.  `cover.py` carries
        the same note for the same reason.

    Every other function in this module calls this first, so each of them may
    assume the canonical form.

    Raises ValueError on a row whose `S` is empty: `len(S) >= 1` is part of the
    row type, and an empty row with `w > 0` is an infeasible constraint, not a
    vacuous one.  Silently dropping it would replace an infeasible program by a
    feasible one without saying so.

    A REPEATED AGENT IS DE-DUPLICATED AND NOT REFUSED.  Refusing it
    would contradict the "sorted and de-duplicated" contract and would reject
    a well-formed input, since `(3, (0, 0, 1))` is a legitimate way to
    write the set {0, 1}.  What the repeated index
    means, and how this module differs from `cover.py` on it, is in the module
    docstring above under SELF-LOOPS.
    """
    best = {}
    for w, S in rows:
        w = int(w)
        if w <= 0:
            continue
        key = tuple(sorted({int(a) for a in S}))
        if not key:
            raise ValueError(f"row with weight {w} has an empty agent set; "
                             f"a row must name at least one agent")
        prev = best.get(key)
        if prev is None or w > prev:
            best[key] = w
    return sorted(((w, S) for S, w in best.items()), key=lambda r: (-r[0], r[1]))


def disjoint_family(rows):
    """The greedy disjoint subfamily itself, as canonical rows in accepted order.

    `disjoint_family_bound` is its total weight, and is what the method definition
    names; this exists because a caller sometimes needs the CERTIFICATE and not
    only its value -- how many rows the greedy accepted, and which ones.  The
    walk, the ordering and the acceptance rule are here and nowhere else, so the
    two cannot drift apart.

    The subfamily returned is pairwise disjoint by construction.  That is a
    property of the certificate, not a requirement on `rows`, which may overlap
    freely.
    """
    used = set()
    out = []
    for w, S in normalize_rows(rows):
        if used.isdisjoint(S):
            used.update(S)
            out.append((w, S))
    return out


def disjoint_family_bound(rows):
    """Weight of a greedy disjoint subfamily: a valid lower bound on H(C).

    The generalization of `cover.greedy_matching_bound`.  Walk the canonical
    rows in order and accept a row when its set shares no agent with any row
    already accepted; return the total accepted weight.

    WHY IT IS A LOWER BOUND.  Let D be the accepted subfamily and x any feasible
    point.  The sets of D are pairwise disjoint and x is non-negative, so

        sum_{i=1..k} x_i  >=  sum_{S in D} sum_{i in S} x_i  >=  sum_{S in D} w_S ,

    the first step because each variable appears in at most one inner sum and no
    variable is negative, the second because x satisfies the row of each S.  The
    right-hand side is what this returns, and the left-hand side is the
    objective of every feasible point, so it is at most H(C).  This is Prop. 5.4
    (the matching bound) with `{a_i, a_j}` read as an arbitrary S; nothing in
    that proof used |S| = 2.

    Note what is NOT claimed: the subfamily is greedy, not a maximum-weight
    disjoint subfamily, and the bound is valid either way.  Disjointness is a
    property of the subfamily this routine selects, never a requirement on the
    input -- the rows of C may overlap freely.

    The ordering is `(-w, S)`, which `normalize_rows` already produced.  It is a
    total order on rows and depends only on the row set, not on the order in
    which the rows arrived.
    """
    return sum(w for w, _S in disjoint_family(rows))


# ---------------------------------------------------------------------------
# Equation (13), generalized: the partial branch and bound, with both terms.
#
# Section 4 (4-Section.tex, eq:bnb):
#
#   "When the limit stops it, every feasible solution is the incumbent, lies in
#    a still-open subproblem, or lies in a pruned one and is therefore no better
#    than the incumbent, so the smallest value any solution can have is
#        lambda_bnb = min{ z_inc, min_{q in Q} z_q }
#    ... The incumbent term cannot be dropped, since once any open bound exceeds
#    z_inc, the incumbent returns the smallest value."
#
# That is a SOUNDNESS requirement, not a tightness one, and it does not mention
# the size of a row: the three-way case analysis is over the search tree, not
# over the constraint matrix, so it carries over to H(C) unchanged.  `cover.py`
# records the same reasoning for the |S| = 2 case.
#
# scipy.optimize.milp cannot supply this: it runs to completion and exposes no
# open subproblems.


def _model(rows):
    """The constraint matrix of H(C) over the canonical rows.

    Returns `(A, w, hi, n_vars)` with `A` the m x n_vars incidence matrix of the
    family (`A[e, i] = 1` iff agent i is in row e), `w` the weight vector, and
    `hi_i = max{ w_S : S contains i }` the box's upper corner.

    A is built sparse and stays sparse: densifying it is O(rows x agents), and
    the row sets are small.

    WHY `hi` MAY BE IMPOSED AS A BOX WITHOUT LOSING AN OPTIMUM.  Let x be any
    feasible point and x'_i = min(x_i, hi_i).  Fix a row S.  If some i in S has
    x_i >= w_S, then hi_i >= w_S too (i is in S, so w_S is one of the weights
    the max ranges over), hence x'_i >= w_S and the row holds on x'.  Otherwise
    every i in S has x_i < w_S <= hi_i, so x'_i = x_i on all of S and the row
    holds because it held on x.  So x' is feasible and no more costly, and the
    box [0, hi] contains an optimal solution.  The same argument at |S| = 2 is
    what makes `cover._model`'s box admissible.
    """
    nodes = sorted({a for _w, S in rows for a in S})
    idx = {v: t for t, v in enumerate(nodes)}
    m = len(rows)
    # One matrix entry per (row, member), so the row index is repeated |S| times
    # rather than exactly twice as in the pair case.
    ri = []
    ci = []
    w = np.empty(m, dtype=float)
    hi = np.zeros(len(nodes))
    for e, (wt, S) in enumerate(rows):
        w[e] = wt
        for a in S:
            c = idx[a]
            ri.append(e)
            ci.append(c)
            hi[c] = max(hi[c], wt)
    A = coo_matrix(
        (np.ones(len(ri)), (np.array(ri, dtype=np.int64),
                            np.array(ci, dtype=np.int64))),
        shape=(m, len(nodes)),
    ).tocsr()
    return A, w, hi, len(nodes)


def _lp_bound(A, w, lo, hi):
    """LP relaxation of H(C) restricted to the box [lo, hi].

    Returns (objective, x, status).  On success `status` is 0; on failure the
    objective and the point are None and `status` is `linprog`'s own, which the
    caller MUST look at.

    WHY THE STATUS IS RETURNED AND NOT JUST A None.  `linprog` sets
    `success = False` for four different things: iteration limit (1), the
    problem appearing infeasible (2), appearing unbounded (3), and numerical
    difficulty (4).  Only 2 licenses the caller to drop the node; dropping the
    others removes a subproblem from Q that nothing bounds, and Equation (13)
    then minimizes over too small a set and can report a value ABOVE the true
    optimum -- inadmissible, and not what Section 5 proves.  Status 3 cannot
    arise here (bounded box, non-negative objective), so the live distinction is
    2 against 1 and 4.  The same applies to both
    this module and `cover.py`; both are handled identically.

    THE EXPOSURE HERE IS STRICTLY LARGER THAN cover.py's, because a row of this
    module's matrix carries |S| non-zeros rather than exactly two.

    The relaxation is a valid lower bound on every integer solution inside the
    box, which is what makes a node's bound admissible.
    """
    res = linprog(
        c=np.ones(len(lo)),
        A_ub=-A, b_ub=-w,                 # -(sum_{i in S} x_i) <= -w_S
        bounds=list(zip(lo, hi)),
        method="highs",
    )
    if not res.success or res.x is None:
        # `success` True with `x` None should not happen; call it numerical (4)
        # rather than reading a status of 0 as "solved".
        st = int(getattr(res, "status", 4))
        return None, None, (st if st else 4)
    return float(res.fun), res.x, 0


def hyper_bnb_partial(rows, node_limit=N_COVER_DEFAULT, time_limit=None,
                      max_rows=200000):
    """(lambda_bnb, info) by Equation (13), over an arbitrary row family.

    `node_limit` is N_cover, a count of branch-and-bound nodes expanded -- the
    limit Section 4 specifies.  `time_limit`, if given, is a SAFETY cutoff only;
    when it fires it is recorded in `info["stopped"]`, because a wall clock makes
    the answer depend on the machine and that has to be visible rather than
    inferred.  `max_rows` plays the role of `cover.bnb_partial`'s `max_edges`,
    and its `stopped` string is deliberately the same one -- `too many edges` --
    so that the two modules' outputs are comparable without translation.

    `info` carries z_inc, the minimum open bound, the node count, and why the
    search stopped, so a caller can tell a proven optimum from a truncation.
    Its keys are exactly `cover.bnb_partial`'s, path for path.
    """
    import heapq
    import time as _time

    rows = normalize_rows(rows)
    if not rows:
        return 0, {"stopped": "empty", "z_inc": 0, "min_open": None,
                   "nodes": 0, "proved_optimal": True, "n_open": 0}
    if len(rows) > max_rows:
        return None, {"stopped": "too many edges", "z_inc": None,
                      "min_open": None, "nodes": 0, "proved_optimal": False,
                      "n_open": 0}

    A, w, hi0, nv = _model(rows)
    lo0 = np.zeros(nv)

    # x_i = hi_i is always feasible, so an incumbent exists from the start and
    # Equation (13)'s first term is defined at every node count, including zero.
    #
    # FEASIBILITY AT ANY ROW SIZE.  For a row S, every i in S has hi_i >= w_S,
    # and |S| >= 1, so sum_{i in S} hi_i >= hi_i >= w_S for any single member i.
    # The pair case of `cover.bnb_partial` is the |S| = 2 instance of this; the
    # only row for which the inequality is tight rather than slack is |S| = 1,
    # where the row reads x_i >= w_S and the construction meets it exactly when
    # w_S is the largest weight at i.  A |S| = 1 row is therefore a plain lower
    # bound on one variable, admitted by the program and by this construction
    # with nothing special done for it.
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
        """A feasible integer point from any LP point.

        The ceiling is feasible at ANY row size: ceil is monotone and
        ceil(y) >= y coordinatewise, so for every row S

            sum_{i in S} ceil(x_i) >= sum_{i in S} x_i >= w_S ,

        and the left side is an integer point in Z_{>=0} because x >= 0.  The
        pair identity `ceil(x_i) + ceil(x_j) >= x_i + x_j >= w_ij` that
        `cover.bnb_partial` records is the |S| = 2 case; nothing in the argument
        counts the members.  The 1e-9 slack keeps a coordinate the LP returned
        as 3.0000000001 from being rounded to 4.
        """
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
            # THIS MODULE'S EXPOSURE IS STRICTLY LARGER THAN cover.py's.  A row
            # here carries |S| non-zeros rather than exactly two, so the
            # constraint matrix is denser and less well conditioned at the same
            # row count, and the LP is correspondingly likelier to come back 1
            # or 4.  The handling is identical in both modules so that the two
            # searches stay comparable node for node, but it matters more here.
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
            # PROVABLY UNREACHABLE, AND KEPT ON PURPOSE.  Neither child can be
            # empty.  Every box bound is an integer -- `lo0` is zeros, `hi0` is
            # integer weights, and each child sets `floor(v)` or `ceil(v)` -- and
            # the LP respects the box, so `lo[frac] <= v <= hi[frac]`.  The left
            # child has `lo[frac] <= floor(v)` because `lo[frac]` is an integer
            # at most `v`; the right child has `ceil(v) <= hi[frac]` because
            # `hi[frac]` is an integer at least `v`.  That branch is unreachable.
            #
            # It stays because the method definition's identity is argued NODE FOR NODE
            # against `cover.bnb_partial`, which carries the same two lines, and
            # `cover.py` carries the same guard.  Deleting the
            # guard on one side only would put a difference between two searches
            # whose sameness is the design requirement, to save a comparison
            # that never fires.  Remove it from both at once or from neither.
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


def hyper_bnb_bound(rows, node_limit=None, time_limit=None, max_rows=200000):
    """lambda_bnb by Equation (13) over a row family, under the NODE limit.

    The generalization of `cover.bnb_bound`, with the same return contract.
    Returns (value, method).  `method` is one of `empty`, `too many edges`,
    `bnb_exhausted` (the optimum, proved), `bnb_node_limit`, or
    `bnb_TIME_LIMIT` (the safety cutoff fired -- not reproducible).
    """
    node_limit = N_COVER_DEFAULT if node_limit is None else node_limit
    lam, info = hyper_bnb_partial(rows, node_limit=node_limit,
                                  time_limit=time_limit, max_rows=max_rows)
    if lam is None:
        return None, info["stopped"]
    if info["stopped"] == "empty":
        return 0, "empty"
    if info["stopped"].startswith("TIME LIMIT"):
        return lam, "bnb_TIME_LIMIT"
    return lam, "bnb_exhausted" if info["proved_optimal"] else "bnb_node_limit"


def hyper_bound(rows, node_limit=None, time_limit=None, max_rows=200000):
    """Best available lower bound on H(C) and the method that produced it.

    The generalization of `cover.ewmvc_bound`: the maximum of the greedy
    disjoint subfamily and the partial branch and bound.  Returns (value,
    method), with `method` one of `empty`, `too many edges`, `bnb_exhausted`,
    `bnb_node_limit`, `bnb_TIME_LIMIT`, or `disjoint` -- the last being
    `cover.ewmvc_bound`'s `matching` under the name the general case gives it.

    On a family of two-element rows this is EWMVC(F, Delta-hat) and must return
    what `cover.ewmvc_bound` returns on the same edge list, at every node limit
    and every time limit.  That identity is not implemented; it is what remains
    when the pair case is not special-cased.
    """
    rows = normalize_rows(rows)
    if not rows:
        return 0, "empty"
    disj = disjoint_family_bound(rows)
    val, method = hyper_bnb_bound(rows, node_limit=node_limit,
                                  time_limit=time_limit, max_rows=max_rows)
    if val is not None and val >= disj:
        return val, method
    return disj, "disjoint"
