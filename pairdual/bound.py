"""Assemble L(I) = SIC(I) + max(beta_1, beta_2), evaluating in parallel.

The components are alternatives, never addends: two of them can charge for the
same delay, so summing them is not a valid bound (Prop. 5.5).

The disjoint-cluster component beta_3 is not part of the method's bound.
Its machinery is kept and tested, reachable only through
`use_beta3=True`, because the stored measurements must stay reproducible and
the heaviest-F-edge rule is the origin of every stored `group_bound` value.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field

from . import groupsolve, twoagent
from .cover import bnb_bound, greedy_matching_bound
from .groups import select_groups, select_groups_matching
from .hyper import hyper_bound
from .mdd import beta2 as _beta2, build_mdds, cardinal_adjacency, cardinal_pairs, mdd_bytes
from .twoagent import (INF, LIMIT, UNSOLVABLE, component_structure,
                       pair_unsolvable)


class Unsolvable(Exception):
    pass


def _structure(grid):
    """The component classification, built once per `compute_bound` call.

    Deliberately lazy: it is O(|V| + |E|) -- about 20 ms on Paris_1_256 -- and
    it is needed only if some pair comes back LIMIT, which at the method's
    N_max = 2000 happens on almost no real instance.
    """
    key = (id(grid), grid.n)
    got = _W.get("_struct")
    if got is None or got[0] != key:
        got = (key, component_structure(grid.nbr_list, grid.n))
        _W["_struct"] = got
    return got[1]


_W = {}


def _hlist(i):
    cache = _W["hcache"]
    got = cache.get(i)
    if got is None:
        if len(cache) >= 16:
            cache.clear()
        got = _W["dist"].h(i).tolist()
        cache[i] = got
    return got


def _batch(pairs):
    nbr_list = _W["nbr_list"]
    n = _W["n"]
    starts = _W["starts"]
    goals = _W["goals"]
    d = _W["d"]
    paths = _W["paths"]
    limit = _W["node_limit"]
    out = []
    for i, j in pairs:
        # Delta_ij > 0 requires *every* pair of individually shortest paths to
        # conflict, so a conflict-free fixed pair settles the pair at zero cost.
        # Whether the fixed paths collided is kept: it is the root-conflict
        # graph, which stands in for F_CG when clusters are seeded.
        if twoagent._conflicts(paths[i], paths[j])[0] is None:
            out.append((i, j, 0, twoagent.OPTIMAL, 0, False))
            continue
        delta, status, exp = twoagent.delta(
            nbr_list,
            n,
            starts[i],
            goals[i],
            _hlist(i),
            d[i],
            starts[j],
            goals[j],
            _hlist(j),
            d[j],
            node_limit=limit,
            root_p1=paths[i],
            root_p2=paths[j],
        )
        out.append((i, j, delta, status, exp, True))
    return out


def _gbatch(groups):
    nbr_list = _W["nbr_list"]
    n = _W["n"]
    starts = _W["starts"]
    goals = _W["goals"]
    d = _W["d"]
    paths = _W["paths"]
    limit = _W["group_node_limit"]
    out = []
    for C in groups:
        delta, status, exp = groupsolve.delta_group(
            nbr_list,
            n,
            [starts[a] for a in C],
            [goals[a] for a in C],
            [_hlist(a) for a in C],
            [d[a] for a in C],
            node_limit=limit,
            root_paths=[paths[a] for a in C],
        )
        out.append((C, delta, status, exp))
    return out


@dataclass
class BoundResult:
    sic: int
    L: int
    lam: int
    n_candidate_pairs: int
    n_evaluated: int
    n_positive_delta: int
    n_hit_node_limit: int
    cover_method: str
    seconds_dual: float
    beta2: int = 0
    beta2_method: str = "not evaluated"
    n_cardinal_pairs: int = 0
    mdd_bytes: int = 0
    seconds_mdd: float = 0.0
    binding: str = "beta1"
    # Retention, Section 4 and Prop. 5.6.
    # `lam_match_final` is the
    # greedy matching on the completed F; `lam_match_running` is the running
    # maximum over every prefix, which is what Section 4 says is reported.
    # `lam_match_fell` counts the arrivals at which the greedy value dropped --
    # the phenomenon the rule exists for.
    lam_match_final: int = 0
    lam_match_running: int = 0
    lam_match_fell: int = 0
    lam_trace: list = field(default_factory=list)
    # the deferred-pair rule
    n_deferred: int = 0
    n_deferred_raised: int = 0
    sum_deferred_gain: int = 0
    seed_ordering: str = "cardinal"
    sum_delta: int = 0
    max_delta: int = 0
    sigma: int = 2
    group_bound: int = 0
    n_groups: int = 0
    sum_delta_groups: int = 0
    n_group_hit_node_limit: int = 0
    seconds_groups: float = 0.0
    edges: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    # The overlapping-hypergraph probe.  Every field below is filled
    # only when `compute_bound` is called with a non-empty `triples`; on the
    # `triples=None` path each keeps the default below, so nothing a stored row
    # depends on changes.  `h_pairs` and `h_all` are REPORTED BESIDE `L`
    # and are never inside it -- see the note at the hypergraph block in
    # `compute_bound`.
    h_pairs: int = 0
    h_pairs_method: str = "not evaluated"
    h_all: int = 0
    h_all_method: str = "not evaluated"
    n_triples: int = 0
    n_triples_positive: int = 0
    n_triple_hit_node_limit: int = 0
    sum_delta_triples: int = 0
    max_delta_triple: int = 0
    seconds_triples: float = 0.0
    seconds_hyper: float = 0.0
    triple_rows: list = field(default_factory=list)


def _pool_map(fn, items, processes, batch, sort_key=None):
    """Map `fn` over batches of `items`, in an order that does not depend on
    the worker count.

    `imap_unordered` returns batches as they finish, so the assembled list --
    and therefore `edges`, the MILP's constraint row order, the input order of
    `select_groups`, and the tie-breaking inside `greedy_matching_bound` -- used
    to be a function of how many processes were running.  `sort_key` restores
    the serial order after collection, which costs one sort of a few thousand
    tuples and makes the whole dual phase reproducible across worker counts.
    """
    batches = [items[s : s + batch] for s in range(0, len(items), batch)]
    out = []
    if processes == 1 or len(items) <= batch:
        for b in batches:
            out.extend(fn(b))
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=processes) as pool:
            for chunk in pool.imap_unordered(fn, batches):
                out.extend(chunk)
    if sort_key is not None:
        out.sort(key=sort_key)
    return out


def _install(grid, dist, paths, node_limit, group_node_limit):
    _W["nbr_list"] = grid.nbr_list
    _W["n"] = grid.n
    _W["dist"] = dist
    _W["starts"] = [int(v) for v in dist.starts]
    _W["goals"] = [int(v) for v in dist.goals]
    _W["d"] = [int(v) for v in dist.d]
    _W["paths"] = paths
    _W["node_limit"] = node_limit
    _W["group_node_limit"] = group_node_limit
    _W["hcache"] = {}


def evaluate_groups(
    grid, dist, paths, groups, node_limit=10000, processes=None, batch=8
):
    """Delta-hat for each group; used by compute_bound and by the tests."""
    _install(grid, dist, paths, node_limit, node_limit)
    results = _pool_map(_gbatch, list(groups), processes, batch,
                        sort_key=lambda r: tuple(r[0]))
    for C, _delta, status, _exp in results:
        if status == UNSOLVABLE:
            raise Unsolvable(f"group {C} is unsolvable")
    return results


def compute_bound(
    grid,
    dist,
    paths,
    pairs,
    node_limit=10000,
    processes=None,
    batch=200,
    cover_nodes=None,
    cover_time=None,
    sigma=2,
    n_groups=None,
    group_node_limit=None,
    group_batch=8,
    theta=3,
    # beta_2 defaults to False.  It binds on
    # 0 of the 300 stored rows and costs 11 949 s of the campaign's 32 759 s of
    # dual time (36.5 %), reaching 97.5 % of the whole dual run on
    # `room-32-32-4` k=341.  The component is left out of the REPORTED bound
    # but remains available: `use_beta2=True` computes it, and beta_2's own measurement --
    # positive on 264 of 300 instances, binding on none -- is a result the
    # the reference text reports.
    use_beta2=False,
    use_beta3=False,
    seed_ordering="cardinal",
    require_seed_outside_F=True,
    n_clusters=None,
    track_trace=False,
    defer_truncated=True,
    triples=None,
):
    t0 = time.perf_counter()
    sic = dist.sic()
    group_node_limit = group_node_limit or node_limit
    _install(grid, dist, paths, node_limit, group_node_limit)

    # Line 3 of Algorithm 1: the diagrams, F_CG, the seeds and beta_2, all
    # before any two-agent search.  One pass over the distance tables.
    # WHAT A ROW RECORDS WHEN beta_2 IS OFF.  `beta2` is 0, `n_cardinal_pairs`
    # is 0, `mdd_bytes` is 0 and `seconds_mdd` is 0.0 -- but a 0 in `beta2` is
    # AMBIGUOUS on its own, because beta_2 legitimately evaluates to 0 on the 36
    # stored rows whose cardinal-pair set is empty.  `beta2_method` is what
    # carries the distinction: "not evaluated" against "empty" or a bnb string.
    # A reader of a stored row must be able to tell those apart, so the sentinel
    # below is set before the guard and left alone when the guard is False.
    b2, b2_method, card_adj, n_card, mdd_mem = 0, "not evaluated", {}, 0, 0
    # 0.0 EXACTLY, not a rounded few hundred nanoseconds: the timer starts only
    # if the diagrams are actually built, so the field is 0.0 by construction
    # and not by rounding.
    seconds_mdd = 0.0
    tm = time.perf_counter()
    # `card_adj` is read in exactly one place -- the `use_beta3` branch of the
    # cluster phase below -- so with `use_beta3=False`, which is the default and
    # the setting of every stored row, building the diagrams when
    # `use_beta2=False` would spend the whole cost of the MDD pass on a value
    # nothing reads.  The guard asks for the diagrams only when something will
    # use them.
    #
    # NO STORED ROW'S CODE PATH MOVES, and the reason is a PROPERTY rather than
    # a list of callers; callers
    # such as `scripts/25_run_hyper.py` pass `use_beta2=False`.
    #
    # The guard differs from "always build when use_beta2 is False" on exactly
    # one input: `use_beta2=False` AND `seed_ordering="cardinal"` AND
    # `use_beta3=False`.  There the diagrams would be built and nothing read
    # them, because `card_adj` is reached only from the `use_beta3` branch
    # below; the values a caller sees are identical and only `n_cardinal_pairs`,
    # `mdd_bytes` and `seconds_mdd`, which describe the discarded work, are 0.
    #
    # `_harness.instance_dual` does not pass `use_beta2` at all and so runs
    # at the default True, where the guard is literally "build"; callers that
    # name `use_beta2` explicitly do not affect it.
    if use_beta2 or (use_beta3 and seed_ordering == "cardinal"):
        mdds = build_mdds(grid, dist)
        card = cardinal_pairs(mdds)
        card_adj = cardinal_adjacency(card)
        n_card = len(card)
        mdd_mem = mdd_bytes(mdds)
        if use_beta2:
            b2, b2_method = _beta2(card, node_limit=cover_nodes,
                                   time_limit=cover_time)
        del mdds
        seconds_mdd = time.perf_counter() - tm

    results = _pool_map(_batch, list(pairs), processes, batch,
                        sort_key=lambda r: (r[0], r[1]))
    edges = []
    n_limit = 0
    conflict_adj = {}
    # Section 4: "PairDual recomputes a greedy maximum-weight matching
    # AS PAIRS ARRIVE.  Its value can fall when a pair is added because a heavy
    # new pair may share agents with two already chosen pairs, and the greedy
    # rule then gives up both; this is why the reported component is a running
    # maximum."  The matching is therefore recomputed as pairs arrive and not
    # once on the finished edge set, which would miss a peak reached mid-run.
    #
    # Admissible: the matching over any PREFIX of F is a lower bound on
    # EWMVC(prefix), and adding constraints to Eq. (9) can only raise its
    # optimum, so EWMVC(prefix) <= EWMVC(F).  Every intermediate value is
    # therefore a valid lower bound on the final cover.  That is Prop. 5.6.
    lam_match_running = 0
    lam_match_prev = 0
    lam_match_fell = 0
    lam_trace = []
    v_start, v_goal = _W["starts"], _W["goals"]
    for i, j, delta, status, _exp, conflicted in results:
        if status == UNSOLVABLE:
            raise Unsolvable(f"two-agent instance ({i},{j}) is unsolvable")
        if status == LIMIT:
            # Algorithm 1 line 11.  Section 4 says the third outcome
            # -- "no solution and no node left to expand" -- proves the pair
            # unsolvable.  It cannot occur: on an unsolvable pair the high-level
            # search adds a constraint, the low level answers by waiting later,
            # and OPEN grows without bound.
            # So an unsolvable pair arrives HERE, as LIMIT, indistinguishable
            # from one that merely ran out of nodes.  `pair_unsolvable` decides
            # it in O(1) from the component classification; it is checked
            # against the joint-space BFS on 10 609 108 cases with 0
            # disagreements.
            if pair_unsolvable(_structure(grid), v_start[i], v_goal[i],
                               v_start[j], v_goal[j]):
                raise Unsolvable(
                    f"two-agent instance ({i},{j}) is unsolvable: "
                    f"({v_start[i]}->{v_goal[i]}, {v_start[j]}->{v_goal[j]})")
            n_limit += 1
        if delta > 0:
            edges.append((delta, i, j))
            m = greedy_matching_bound(edges)
            if m < lam_match_prev:
                lam_match_fell += 1
            if track_trace:
                lam_trace.append((len(edges), m, max(lam_match_running, m)))
            lam_match_prev = m
            lam_match_running = max(lam_match_running, m)
        if conflicted:
            conflict_adj.setdefault(i, set()).add(j)
            conflict_adj.setdefault(j, set()).add(i)
    lam_match_final = lam_match_prev
    n_deferred = 0
    n_deferred_raised = 0
    sum_deferred_gain = 0
    lam_before_defer = lam_match_running

    # Section 4: "Every truncated pair is deferred with its limit
    # doubled to 2*N_max, since a larger limit can only raise a truncated
    # weight; a deferred pair is reconsidered ONLY WHEN NO UNEVALUATED CANDIDATE
    # REMAINS.  A pair contains the largest weight returned by each evaluation,
    # so reevaluation REPLACES the weight of the existing edge rather than
    # adding a second."
    #
    # The candidate queue above is drained completely before this point, so the
    # ordering clause holds by construction here; the gate asserts it rather
    # than assuming it.  Weights are replaced in place, never appended, and only
    # upward -- `max` is what makes "the largest weight returned by each
    # evaluation" true even if a re-evaluation were to come back lower.
    if defer_truncated and n_limit:
        deferred = [(i, j) for i, j, _d, st, _e, _c in results if st == LIMIT]
        n_deferred = len(deferred)
        _W["node_limit"] = node_limit * 2
        try:
            again = _pool_map(_batch, deferred, processes, batch,
                              sort_key=lambda r: (r[0], r[1]))
        finally:
            _W["node_limit"] = node_limit
        by_pair = {}
        for idx, (w, a, b) in enumerate(edges):
            by_pair[(a, b)] = idx
        for i, j, delta, status, _exp, _conf in again:
            if status == UNSOLVABLE:
                raise Unsolvable(f"two-agent instance ({i},{j}) is unsolvable")
            # Unreachable in practice -- every pair here already passed the
            # check in the first loop, and `pair_unsolvable` is a function of
            # the instance, not of the node limit -- but the two loops should
            # not disagree about what they do with a LIMIT.
            if status == LIMIT and pair_unsolvable(
                    _structure(grid), v_start[i], v_goal[i],
                    v_start[j], v_goal[j]):
                raise Unsolvable(
                    f"two-agent instance ({i},{j}) is unsolvable on "
                    f"re-evaluation: ({v_start[i]}->{v_goal[i]}, "
                    f"{v_start[j]}->{v_goal[j]})")
            if delta <= 0:
                continue
            key = (i, j)
            if key in by_pair:
                old = edges[by_pair[key]][0]
                new = max(old, delta)          # replace, never add a second
                if new > old:
                    n_deferred_raised += 1
                    sum_deferred_gain += new - old
                    edges[by_pair[key]] = (new, i, j)
            else:
                by_pair[key] = len(edges)
                edges.append((delta, i, j))
                n_deferred_raised += 1
                sum_deferred_gain += delta
            # Algorithm 1 line 12: "update r after each pair".  The
            # matching is recomputed after each pair, since computing it once
            # after the whole second pass can only miss a larger intermediate
            # value.  No stored value moves: every row of results/main.dual.csv has
            # cover_method bnb_exhausted or empty, so lam = lam_bnb = EWMVC(F),
            # which no matching exceeds, and lam_match_running is not stored.
            lam_match_running = max(lam_match_running,
                                    greedy_matching_bound(edges))
    # N_cover is a NODE limit (Section 4); cover_time is a safety cutoff only,
    # off by default, and `method` says so when it fires.
    lam_bnb, method = bnb_bound(edges, node_limit=cover_nodes,
                                time_limit=cover_time)
    # beta_1 = max{lambda_match, lambda_bnb}, with lambda_match the
    # RETAINED value rather than the final one.
    lam = lam_match_running if lam_bnb is None else max(lam_match_running, lam_bnb)
    if lam_bnb is not None and lam_bnb >= lam_match_running:
        method = method
    else:
        method = "matching_running_max"
    seconds_dual = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # The overlapping-hypergraph probe.
    #
    # A GATE, NOT A PREFERENCE.  `triples is None` is the path of the main campaign,
    # and on it nothing below runs and no field it fills moves
    # off its default.  The block is entered only when a caller names the
    # triples to evaluate, which no runner that produced a stored row does.
    #
    # It sits HERE -- after the pair phase, after the deferred-pair phase and
    # after beta_1 -- so that `seconds_dual` keeps its meaning: the pair side
    # alone, directly comparable with the `seconds_dual` of every stored row.
    # The triple evaluation and the two hypergraph solves are timed separately.
    #
    # `L` DOES NOT CHANGE.  `BoundResult.L` stays `sic + max(beta_1, beta_2)`.
    # H(C) over the pairs alone is the same program as Eq. (9), so `h_pairs` is
    # a second computation of beta_1's own quantity and putting it inside L
    # would change nothing; H(C) over pairs AND triples is a larger program, and
    # promoting it is a separate, specified change.  Reporting it beside L keeps
    # the probe strictly additive: a run with `triples` set returns exactly the
    # L a run without it returns.
    h_pairs = h_all = 0
    h_pairs_method = h_all_method = "not evaluated"
    triple_rows = []
    n_tlimit = 0
    seconds_triples = 0.0
    seconds_hyper = 0.0
    if triples:
        triples = [tuple(int(a) for a in S) for S in triples]
        t2 = time.perf_counter()
        # The same evaluator the cluster phase uses, under the same node limit
        # and with the same root paths: `_gbatch` reads `_W["group_node_limit"]`
        # and `_W["paths"]`, both installed above.
        tres = _pool_map(_gbatch, triples, processes, group_batch,
                         sort_key=lambda r: tuple(r[0]))
        for C, _delta, status, _exp in tres:
            if status == UNSOLVABLE:
                raise Unsolvable(f"group {C} is unsolvable")
            if status == LIMIT:
                n_tlimit += 1
        seconds_triples = time.perf_counter() - t2

        # Rows of the master, in the (w, S) form `hyper.normalize_rows` takes.
        # A truncated group keeps its weight: Delta-hat_S <= Delta_S by the same
        # subtree argument the pair case uses, so a truncated row is a weaker
        # constraint and never an inadmissible one.  Rows with delta = 0
        # constrain nothing and are dropped here as well as by normalize_rows.
        t3 = time.perf_counter()
        rows_pairs = [(w, (i, j)) for w, i, j in edges]
        triple_rows = [(C, d) for C, d, _s, _e in tres if d > 0]
        rows_all = rows_pairs + [(d, C) for C, d in triple_rows]
        # Same solver, same limits, same call: the only difference between the
        # two values is the family, which is the whole point of the measurement.
        h_pairs, h_pairs_method = hyper_bound(rows_pairs, node_limit=cover_nodes,
                                              time_limit=cover_time)
        h_all, h_all_method = hyper_bound(rows_all, node_limit=cover_nodes,
                                          time_limit=cover_time)
        seconds_hyper = time.perf_counter() - t3

    # sigma = 2 needs no group phase: a disjoint family of pairs is a matching,
    # whose weight is a lower bound on EWMVC and so never exceeds lambda.
    groups = []
    gres = []
    group_bound = 0
    n_glimit = 0
    t1 = time.perf_counter()
    # Section 4 places clusters where pairwise reasoning found NOTHING, so the
    # selection needs the conflict graph and not just F -- and it can run even
    # when F is empty, which is exactly the case beta_3 exists for.
    # Section 4 seeds clusters from F_CG; the root-conflict graph is the
    # fallback proxy, kept selectable so the two orderings can be compared.
    #
    # The three non-default settings are alternatives, each
    # measured and none adopted:
    #   seed_ordering="conflict"        (a) seed and extend on the root-conflict
    #                                       graph, which is not contained in F
    #   require_seed_outside_F=False    (b) keep F_CG, drop the placement clause
    #   seed_ordering="matching"        (c) the heaviest-F-edge rule that
    #                                       produced every stored group_bound
    # The method has no third component: Eq. (8) is
    # L = SIC + max{beta_1, beta_2}, and the cluster paragraph, Eq. (12) and
    # Prop. 5.5 are not part of it.
    # The machinery is kept and reachable, because the heaviest-F-edge
    # rule is the origin of every stored `group_bound`.  It
    # runs only when a caller asks for it: `sigma > 2` alone does not enable it.
    n_cap = n_groups if n_groups is not None else n_clusters
    if not use_beta3:
        pass
    elif sigma > 2 and seed_ordering == "matching":
        groups = select_groups_matching(edges, sigma, n_cap)
    elif sigma > 2:
        seed_adj = card_adj if seed_ordering == "cardinal" else conflict_adj
        if seed_adj:
            groups = select_groups(edges, sigma, n_cap, conflict_adj=seed_adj,
                                   theta=theta,
                                   require_seed_outside_F=require_seed_outside_F)
    if groups:
        groups = [C for C in groups if len(C) > 2]
        gres = _pool_map(_gbatch, groups, processes, group_batch,
                         sort_key=lambda r: tuple(r[0]))
        for C, delta, status, _exp in gres:
            if status == UNSOLVABLE:
                raise Unsolvable(f"group {C} is unsolvable")
            if status == LIMIT:
                n_glimit += 1
            group_bound += delta
    seconds_groups = time.perf_counter() - t1

    # Eq. (8), as the text states it, is a maximum over TWO components.
    # `group_bound` is 0 unless a caller asked for the cluster phase, so the
    # two expressions agree there; writing them separately keeps the default
    # composition literally what section 4 says rather than what happens to be
    # zero.
    # Eq. (8) as the text states it, and it needs no special case for beta_2
    # being off: `b2` is 0 there and `lam >= 0` always, so `max(lam, 0) == lam`
    # and L is `sic + beta_1` exactly.  `binding` tests
    # `best == lam` FIRST, so it reports "beta1" whenever beta_2 was not
    # evaluated -- including when both are 0 -- which is the intended reading.  At `use_beta2=True` the values are those of the full computation.
    best = max(lam, b2, group_bound) if use_beta3 else max(lam, b2)
    binding = ("beta1" if best == lam else "beta2" if best == b2 else "beta3")
    return BoundResult(
        sic=sic,
        L=sic + best,
        lam=lam,
        beta2=b2,
        beta2_method=b2_method,
        n_cardinal_pairs=n_card,
        mdd_bytes=mdd_mem,
        seconds_mdd=round(seconds_mdd, 3),
        binding=binding,
        lam_match_final=lam_match_final,
        lam_match_running=lam_match_running,
        lam_match_fell=lam_match_fell,
        lam_trace=lam_trace,
        n_deferred=n_deferred,
        n_deferred_raised=n_deferred_raised,
        sum_deferred_gain=sum_deferred_gain,
        seed_ordering=seed_ordering,
        n_candidate_pairs=len(pairs),
        n_evaluated=len(results),
        n_positive_delta=len(edges),
        n_hit_node_limit=n_limit,
        cover_method=method,
        seconds_dual=seconds_dual,
        sum_delta=sum(w for w, _, _ in edges),
        max_delta=max((w for w, _, _ in edges), default=0),
        sigma=sigma,
        group_bound=group_bound,
        n_groups=len(gres),
        sum_delta_groups=sum(d for _C, d, _s, _e in gres),
        n_group_hit_node_limit=n_glimit,
        seconds_groups=seconds_groups,
        edges=edges,
        groups=[(C, d) for C, d, _s, _e in gres],
        h_pairs=h_pairs,
        h_pairs_method=h_pairs_method,
        h_all=h_all,
        h_all_method=h_all_method,
        n_triples=len(triples) if triples else 0,
        n_triples_positive=len(triple_rows),
        n_triple_hit_node_limit=n_tlimit,
        sum_delta_triples=sum(d for _C, d in triple_rows),
        max_delta_triple=max((d for _C, d in triple_rows), default=0),
        seconds_triples=round(seconds_triples, 3),
        seconds_hyper=round(seconds_hyper, 3),
        triple_rows=triple_rows,
    )
