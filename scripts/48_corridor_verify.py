#!/usr/bin/env python3
"""Generate the corridor family I_n and verify the pairwise wall exactly.

    python3 scripts/48_corridor_verify.py --max-n 3

Section 5 proves two inequalities about a family of one-dimensional corridors
with a single passing place: the true interaction delay is cubic in n while the
COMPLETE exact pairwise cover is only quadratic.  Both are asymptotic, so at
small n they say nothing; what small n CAN do is catch an indexing slip or a
terminal-semantics error in the construction itself, which is the failure mode
that cannot be caught by reading the algebra.

This script therefore builds the graph and the instance straight from the
formulas printed in the text -- not from `pairdual.bench`, which would inherit
any defect in the code under test -- and then, for each n it can close:

  * checks every individual distance is 3n+1 and SIC(I_n) = 6n^2+2n;
  * computes every exact pair weight Delta_ij with the pair CBS, requiring
    OPTIMAL status, and cross-checks each one against `verify/oracles`, which
    imports nothing from `pairdual/`;
  * checks same-block weights are zero and every cross-block weight obeys the
    explicit schedule bound Delta_{L_i R_j} <= 4n+5-i-j;
  * solves EWMVC(F*, Delta) to proved optimality over the COMPLETE pair set;
  * solves the full 2n-agent instance to proved optimality for C*(I_n), giving
    the true delay D(I_n) = C*(I_n) - SIC(I_n);
  * reports the recovered share EWMVC/D, and for n >= 4 also checks the two
    inequalities of the proposition directly.

C* comes from the joint-state oracle, not from the group CBS, and the reason is
worth stating: this family is CBS's worst case by construction.  A corridor with
one passing place is exactly the structure that makes the high-level tree
explode, and the group CBS does not close n=2 within four million nodes.  The
oracle's budget is the joint state space instead, which stays small precisely
because the corridor admits so few orderings.  Where the CBS DOES close, the two
must agree, and the script asserts it.

Every reported row is exact.  A row is written only when the pair searches, the
cover, and the 2n-agent search all prove optimality; anything else raises rather
than recording a truncated value as if it were the optimum.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pairdual.cover import ewmvc_bound  # noqa: E402
from pairdual.groupsolve import solve_group  # noqa: E402
from pairdual.twoagent import OPTIMAL, delta  # noqa: E402
from verify.oracles import multi_agent as k_oracle  # noqa: E402
from verify.oracles import two_agent as oracle  # noqa: E402

FIELDS = [
    "n", "n_agents", "n_vertices", "sic", "c_star", "delay",
    "cover", "recovered_share", "n_positive_pairs", "max_cross_weight",
    "delay_lower_bound", "cover_upper_bound", "bounds_apply", "bounds_hold",
    "cover_method", "pair_status", "cbs_crosscheck",
]


def corridor_graph(n):
    """G_n: a path v_0..v_{4n} plus a pendant p adjacent to v_{2n}.

    Vertex v_x has id x; the pendant has id 4n+1.  Returned as the
    (n_vertices, nbr_list) pair the solvers expect, plus the pendant id.
    """
    n_v = 4 * n + 2
    pendant = 4 * n + 1
    nbrs = [[] for _ in range(n_v)]
    for x in range(4 * n):
        nbrs[x].append(x + 1)
        nbrs[x + 1].append(x)
    nbrs[2 * n].append(pendant)
    nbrs[pendant].append(2 * n)
    return n_v, [tuple(sorted(a)) for a in nbrs], pendant


def corridor_instance(n):
    """I_n: agents L_1..L_n then R_1..R_n, as parallel start/goal lists.

    s(L_i) = v_{i-1}, g(L_i) = v_{3n+i}; s(R_j) = v_{4n+1-j}, g(R_j) = v_{n-j}.
    The label list records which block each index belongs to, so the same-block
    and cross-block checks below cannot silently drift out of step with it.
    """
    starts, goals, labels = [], [], []
    for i in range(1, n + 1):
        starts.append(i - 1)
        goals.append(3 * n + i)
        labels.append(("L", i))
    for j in range(1, n + 1):
        starts.append(4 * n + 1 - j)
        goals.append(n - j)
        labels.append(("R", j))
    return starts, goals, labels


def bfs(nbr_list, n_v, source):
    """Distance from every vertex to `source`; the solvers' heuristic array."""
    from collections import deque
    dist = [1 << 29] * n_v
    dist[source] = 0
    q = deque([source])
    while q:
        u = q.popleft()
        for w in nbr_list[u]:
            if dist[w] > dist[u] + 1:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist


def verify_bounds_only(n, pair_nodes, cover_nodes):
    """Check the two inequalities of the proposition without computing C*.

    The optimum is what makes large n unreachable: an exact joint-state search
    over 2n agents exhausts memory well before the interesting sizes.  It is
    also not needed.  The cover bound is a statement about the pair weights
    alone, and the delay bound is confirmed whenever the complete cover --
    itself a valid lower bound on D(I_n) by Proposition 5.1 -- already meets it.
    That tests both inequalities at and above the threshold n >= 4, which no
    case with a computed optimum reaches.
    """
    n_v, nbr_list, _pendant = corridor_graph(n)
    starts, goals, labels = corridor_instance(n)
    k = len(starts)
    hs = [bfs(nbr_list, n_v, g) for g in goals]
    ds = [hs[a][starts[a]] for a in range(k)]
    for a in range(k):
        if ds[a] != 3 * n + 1:
            raise AssertionError("n=%d: distance %d != %d" % (n, ds[a], 3*n+1))
    sic = sum(ds)
    if sic != 6 * n * n + 2 * n:
        raise AssertionError("n=%d: SIC %d != %d" % (n, sic, 6*n*n+2*n))

    edges, max_cross = [], 0
    for a in range(k):
        for b in range(a + 1, k):
            w, status, _exp = delta(
                nbr_list, n_v, starts[a], goals[a], hs[a], ds[a],
                starts[b], goals[b], hs[b], ds[b], node_limit=pair_nodes)
            if status != OPTIMAL:
                raise RuntimeError("n=%d: pair not exact (%s)" % (n, status))
            same = labels[a][0] == labels[b][0]
            if same and w != 0:
                raise AssertionError("n=%d: same-block weight %d" % (n, w))
            if not same:
                i, j = labels[a][1], labels[b][1]
                if w > 4 * n + 5 - i - j:
                    raise AssertionError(
                        "n=%d: L_%d,R_%d weight %d exceeds %d"
                        % (n, i, j, w, 4*n+5-i-j))
                max_cross = max(max_cross, w)
            if w > 0:
                edges.append((w, a, b))

    cover, method = ewmvc_bound(edges, node_limit=cover_nodes)
    if method not in ("bnb_exhausted", "empty"):
        raise RuntimeError("n=%d: cover not exact (%s)" % (n, method))
    delay_lb = (n * n - 3 * n - 1) * (n - 3) / 2.0
    cover_ub = n * (4 * n + 4)
    return {
        "n": n, "n_agents": k, "n_vertices": n_v, "sic": sic,
        "c_star": "", "delay": "", "cover": cover, "recovered_share": "",
        "n_positive_pairs": len(edges), "max_cross_weight": max_cross,
        "delay_lower_bound": delay_lb, "cover_upper_bound": cover_ub,
        "bounds_apply": n >= 4,
        "bounds_hold": (cover <= cover_ub) and (cover >= delay_lb),
        "cover_method": method, "pair_status": "all_optimal",
        "cbs_crosscheck": "not run",
    }


def verify(n, pair_nodes, group_nodes, cover_nodes):
    n_v, nbr_list, _pendant = corridor_graph(n)
    starts, goals, labels = corridor_instance(n)
    k = len(starts)
    hs = [bfs(nbr_list, n_v, g) for g in goals]
    ds = [hs[a][starts[a]] for a in range(k)]

    for a in range(k):
        if ds[a] != 3 * n + 1:
            raise AssertionError(
                f"n={n} agent {labels[a]} has distance {ds[a]}, expected {3*n+1}")
    sic = sum(ds)
    if sic != 6 * n * n + 2 * n:
        raise AssertionError(f"n={n} SIC {sic} != {6*n*n+2*n}")

    # An adjacency dict for the independent oracle, which knows nothing of
    # nbr_list or of the ids above beyond what is passed here.
    adj = {v: list(nbr_list[v]) for v in range(n_v)}

    edges = []
    max_cross = 0
    for a in range(k):
        for b in range(a + 1, k):
            w, status, _exp = delta(
                nbr_list, n_v, starts[a], goals[a], hs[a], ds[a],
                starts[b], goals[b], hs[b], ds[b], node_limit=pair_nodes)
            if status != OPTIMAL:
                raise RuntimeError(
                    f"n={n} pair {labels[a]},{labels[b]} not exact: {status}")
            soc, ostat = oracle.optimal(
                adj, starts[a], goals[a], starts[b], goals[b])
            if ostat != oracle.OPTIMAL:
                raise RuntimeError(f"n={n} oracle failed: {ostat}")
            if soc - (ds[a] + ds[b]) != w:
                raise AssertionError(
                    f"n={n} pair {labels[a]},{labels[b]}: CBS {w} != "
                    f"oracle {soc - (ds[a] + ds[b])}")
            same_block = labels[a][0] == labels[b][0]
            if same_block and w != 0:
                raise AssertionError(
                    f"n={n} same-block pair {labels[a]},{labels[b]} has weight {w}")
            if not same_block:
                i, j = labels[a][1], labels[b][1]
                if w > 4 * n + 5 - i - j:
                    raise AssertionError(
                        f"n={n} cross pair L_{i},R_{j} weight {w} exceeds the "
                        f"schedule bound {4*n+5-i-j}")
                max_cross = max(max_cross, w)
            if w > 0:
                edges.append((w, a, b))

    cover, cover_method = ewmvc_bound(edges, node_limit=cover_nodes)
    if cover_method not in ("bnb_exhausted", "empty"):
        raise RuntimeError(f"n={n} cover not proved optimal: {cover_method}")

    c_star, ostatus = k_oracle.optimal(adj, starts, goals)
    if ostatus != k_oracle.OPTIMAL:
        raise RuntimeError(f"n={n} full instance not solved exactly: {ostatus}")

    # The group CBS is the cross-check, not the source.  It closes n=1 and is
    # then overwhelmed, which is the expected behavior on this family and is
    # recorded rather than treated as a failure.
    cbs_value, gstatus, _exp = solve_group(
        nbr_list, n_v, starts, goals, hs, node_limit=group_nodes)
    if gstatus == OPTIMAL:
        if cbs_value != c_star:
            raise AssertionError(
                f"n={n} group CBS {cbs_value} != oracle {c_star}")
        crosscheck = "agrees"
    else:
        if cbs_value > c_star:
            raise AssertionError(
                f"n={n} group CBS lower bound {cbs_value} exceeds optimum {c_star}")
        crosscheck = f"cbs_{gstatus}_lb_{cbs_value}"

    delay = c_star - sic
    if delay < cover:
        raise AssertionError(
            f"n={n} complete pairwise cover {cover} exceeds true delay {delay}")

    delay_lb = (n * n - 3 * n - 1) * (n - 3) / 2.0
    cover_ub = n * (4 * n + 4)
    applies = n >= 4
    hold = (not applies) or (delay >= delay_lb and cover <= cover_ub)
    return {
        "n": n,
        "n_agents": k,
        "n_vertices": n_v,
        "sic": sic,
        "c_star": c_star,
        "delay": delay,
        "cover": cover,
        "recovered_share": round(cover / delay, 6) if delay else "",
        "n_positive_pairs": len(edges),
        "max_cross_weight": max_cross,
        "delay_lower_bound": delay_lb,
        "cover_upper_bound": cover_ub,
        "bounds_apply": applies,
        "bounds_hold": hold,
        "cover_method": cover_method,
        "pair_status": "all_optimal",
        "cbs_crosscheck": crosscheck,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-n", type=int, default=3)
    ap.add_argument("--min-n", type=int, default=1)
    ap.add_argument("--pair-nodes", type=int, default=200000)
    ap.add_argument("--group-nodes", type=int, default=200000)
    ap.add_argument("--cover-nodes", type=int, default=1000000)
    ap.add_argument("--out", default="results/corridor_verify.csv")
    ap.add_argument("--bounds-only", action="store_true",
                    help="check the inequalities without computing C*")
    args = ap.parse_args()

    rows = []
    for n in range(args.min_n, args.max_n + 1):
        row = (verify_bounds_only(n, args.pair_nodes, args.cover_nodes)
               if args.bounds_only else
               verify(n, args.pair_nodes, args.group_nodes,
                      args.cover_nodes))
        rows.append(row)
        print(f"n={n}: agents={row['n_agents']} SIC={row['sic']} "
              f"C*={row['c_star']} D={row['delay']} cover={row['cover']} "
              f"share={row['recovered_share']}", flush=True)

    out = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {out}; run scripts/46_revision_analysis.py for the table")


if __name__ == "__main__":
    main()
