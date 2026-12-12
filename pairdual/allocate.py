"""Equation (11): dividing processor time between the dual and primal sides.

NOT THE DEFAULT, AND MUST NOT BECOME ONE.  Section 6 runs the dual side
unbudgeted to exhaustion, so every campaign number is produced without this
module.  It exists so the allocation rule the text specifies can be measured,
and so the cost of sharing a machine between the two sides -- which
produces worse plans -- is measured rather than hidden.

The rule.  Over the most recent `w` processor-seconds, let r_L be the increase
in L per processor-second given to the dual side and r_U the decrease in U per
processor-second given to the primal side.  Since gamma = U/L - 1, one further
processor-second on the dual lowers gamma by about r_L*U/L^2 and one on the
primal by about r_U/L, so the dual gets the slice when

    r_L * (U / L)  >=  r_U

and the primal otherwise.  A floor of `phi` processor-seconds per window on each
side keeps both rates measurable, and until both are defined the split is equal.

The dual share is spent in the order Section 4 gives: candidate pairs while any
remain, then deferred pairs, then clusters while seeds remain, otherwise the
cover branch and bound.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import twoagent
from .cover import ewmvc_bound, greedy_matching_bound
from .filter import candidate_pairs
from .groups import select_groups
from .mdd import beta2 as _beta2, build_mdds, cardinal_adjacency, cardinal_pairs
from .sic import shortest_paths
from .twoagent import LIMIT, OPTIMAL, UNSOLVABLE


@dataclass
class Sample:
    t: float
    L: int
    U: int
    gamma: float
    side: str


@dataclass
class AllocationResult:
    sic: int
    L: int
    U: int
    beta1: int
    beta2: int
    beta3: int
    binding: str
    seconds_dual: float
    seconds_primal: float
    n_evaluated: int
    n_pairs: int
    policy: str
    trace: list = field(default_factory=list)


class _DualWorker:
    """The dual side as a resumable unit of work, in Section 4's order."""

    def __init__(self, grid, dist, paths, pairs, node_limit, cover_time,
                 sigma, theta, n_clusters, use_beta2, use_beta3=False,
                 cover_nodes=None):
        self.grid, self.dist, self.paths = grid, dist, paths
        self.queue = list(pairs)
        self.deferred = []
        self.node_limit = node_limit
        self.cover_time = cover_time
        self.sigma, self.theta, self.n_clusters = sigma, theta, n_clusters
        self.edges = []
        self.conflict_adj = {}
        self.beta1 = self.beta2 = self.beta3 = 0
        self.n_evaluated = 0
        # beta_3 is not part of the method's bound.
        # Section 4's second allocation stage names THREE kinds of work, so an
        # empty cluster list rather than the "not yet formed" sentinel is the
        # starting state: the branch is skipped and `exhausted` still reads it.
        # `use_beta3=True` adds a fourth kind of work (cluster formation).
        self.use_beta3 = use_beta3
        self.clusters_left = None if use_beta3 else []
        self.cover_done = False
        self.unsolvable = False

        mdds = build_mdds(grid, dist)
        card = cardinal_pairs(mdds)
        self.card_adj = cardinal_adjacency(card)
        if use_beta2:
            # Section 4 puts a NODE limit N_cover on the cover
            # branch-and-bound, not a wall clock, so beta_2 does not depend on
            # the machine.  `cover_nodes` is the node limit; `cover_time` stays
            # reachable as the safety cutoff `cover.bnb_bound` documents, and is
            # off by default
            self.beta2, _m = _beta2(card, node_limit=cover_nodes,
                                    time_limit=cover_time)
        del mdds

    def exhausted(self):
        """True only when all FOUR kinds of work are done.

        Section 4: "evaluating candidate pairs while any remain;
        re-evaluating deferred pairs; forming clusters while seeds remain; and
        otherwise advancing the cover branch-and-bound.  When all four are
        exhausted, the dual side stops."

        Testing `not self.clusters_left` would be wrong: `clusters_left`
        starts as None, so `not None` is True and the worker would declare itself
        exhausted BEFORE `step` had reached the line that forms the clusters,
        and the cluster phase would never happen.  A
        not-yet-formed cluster list is unfinished work, not absent work, and the
        cover is the fourth kind.
        """
        if self.queue or self.deferred:
            return False
        if self.clusters_left is None:
            return False            # clusters have not been formed yet
        if self.clusters_left:
            return False
        return self.cover_done

    def step(self, deadline):
        """Do dual work until `deadline`; return True if anything was done."""
        did = False
        while time.perf_counter() < deadline:
            if self.queue:
                i, j = self.queue.pop(0)
                self._pair(i, j, self.node_limit)
            elif self.deferred:
                i, j, lim = self.deferred.pop(0)
                self._pair(i, j, lim)
            elif self.clusters_left is None:
                self.clusters_left = [
                    C for C in select_groups(
                        self.edges, self.sigma, self.n_clusters,
                        conflict_adj=self.card_adj, theta=self.theta)
                    if len(C) > 2
                ] if self.sigma > 2 else []
                continue
            elif self.clusters_left:
                self._cluster(self.clusters_left.pop(0))
            else:
                # the fourth kind of work: advance the cover branch and bound.
                # N_cover is a NODE limit (A2), so this is reproducible; the
                # limit grows each visit so repeated slices make progress
                # instead of redoing the same search.
                self.cover_nodes = getattr(self, "cover_nodes", 100) * 4
                lam, _m = ewmvc_bound(self.edges, node_limit=self.cover_nodes)
                before = self.beta1
                self.beta1 = max(self.beta1, lam)
                if self.cover_nodes >= 100_000 and self.beta1 == before:
                    self.cover_done = True
                return True
            did = True
            if self.unsolvable:
                return did
        return did

    def _pair(self, i, j, limit):
        d = self.dist
        if twoagent._conflicts(self.paths[i], self.paths[j])[0] is None:
            self.n_evaluated += 1
            return
        delta, status, _e = twoagent.delta(
            self.grid.nbr_list, self.grid.n,
            int(d.starts[i]), int(d.goals[i]), d.h(i).tolist(), int(d.d[i]),
            int(d.starts[j]), int(d.goals[j]), d.h(j).tolist(), int(d.d[j]),
            node_limit=limit, root_p1=self.paths[i], root_p2=self.paths[j],
        )
        self.n_evaluated += 1
        if status == UNSOLVABLE:
            self.unsolvable = True
            return
        if delta > 0:
            self.edges = [e for e in self.edges if (e[1], e[2]) != (i, j)]
            self.edges.append((delta, i, j))
            self.beta1 = max(self.beta1, greedy_matching_bound(self.edges))
        if status == LIMIT and limit < self.node_limit * 2:
            # Section 4: "Every truncated pair is deferred with its limit
            # doubled TO 2N_max", and Algorithm 1 line 13: "defer the pair with
            # limit 2N_max".  Both name a VALUE, so a pair is deferred at most
            # once and never past 2N_max, as in `bound.compute_bound`.  An
            # uncapped re-queue at `limit * 2` would let a single pair run at
            # 2000, 4000, ... and make the slice holding it unbounded in wall
            # clock.
            self.deferred.append((i, j, self.node_limit * 2))

    def _cluster(self, C):
        from . import groupsolve
        d = self.dist
        delta, status, _e = groupsolve.delta_group(
            self.grid.nbr_list, self.grid.n,
            [int(d.starts[a]) for a in C], [int(d.goals[a]) for a in C],
            [d.h(a).tolist() for a in C], [int(d.d[a]) for a in C],
            node_limit=self.node_limit,
            root_paths=[self.paths[a] for a in C],
        )
        if status == UNSOLVABLE:
            self.unsolvable = True
            return
        self.beta3 += delta

    def value(self):
        # Eq. (8) is a maximum over two components.  beta_3 is 0 unless the
        # cluster branch was asked for, so the two agree there; writing it
        # explicitly keeps the default composition what section 4 says.
        if self.use_beta3:
            return max(self.beta1, self.beta2, self.beta3)
        return max(self.beta1, self.beta2)


def run(grid, dist, map_name, scen_id, k, starts, goals,
        total_seconds=300.0, policy="eq11", w=10.0, phi=2.0,
        slice_seconds=2.0, node_limit=2000, cover_time=None,
        cover_nodes=None,
        sigma=3, theta=3, n_clusters=200, use_beta2=True, use_beta3=False,
        dt=8, dx=4, seed=0, family=None):
    """Interleave the two sides under one of three policies.

    policy: "eq11"      Equation (11)
            "equal"     alternate slices
            "dual-first" dual to exhaustion, then primal
    """
    from . import primal

    paths = shortest_paths(grid, dist)
    pairs = candidate_pairs(grid, paths, dt=dt, dx=dx)
    sic = dist.sic()
    dual = _DualWorker(grid, dist, paths, pairs, node_limit, cover_time,
                       sigma, theta, n_clusters, use_beta2, use_beta3,
                       cover_nodes)

    t_start = time.perf_counter()
    L = sic + dual.value()
    U = None
    spent = {"dual": 0.0, "primal": 0.0}
    win = {"dual": [], "primal": []}  # (seconds, delta) within the window
    trace = []
    primal_budget = max(slice_seconds, 5.0)

    def record(side):
        g = (U - L) / L if (U and L) else float("nan")
        trace.append(Sample(round(time.perf_counter() - t_start, 3), L, U or -1,
                            round(g, 6) if g == g else -1.0, side))

    # the primal must produce something before gamma exists at all
    U, secs, _detail = primal.best(
        grid, map_name, scen_id, k, starts, goals,
        lacam_time=primal_budget, lns_time=0, seed=seed, family=family)
    spent["primal"] += secs
    # NOTHING is appended to win["primal"] here, and that is the point.  This
    # probe establishes U; it does not measure a RATE of improvement, because
    # there is no previous U to improve on.  Recording it as (secs, 0.0) would
    # make `_rate` return 0.0 rather than None, so the `rL is None or rU is
    # None` guard below would never fire and Equation (11) would reduce to
    # `r_L * (U/L) >= 0`, true for every r_L >= 0, which makes the allocation
    # dual-first.  With the window left empty the equal-split branch governs
    # the opening, and Equation (11) takes over as soon as a primal slice has
    # produced a real gain to measure.
    #
    # `spent["primal"]` still records the probe: it consumed processor time,
    # and the allocation divides processor time.
    record("primal")

    while time.perf_counter() - t_start < total_seconds:
        remaining = total_seconds - (time.perf_counter() - t_start)
        if remaining <= 0:
            break
        rL = _rate(win["dual"], w)
        rU = _rate(win["primal"], w)
        if policy == "dual-first":
            side = "dual" if not dual.exhausted() else "primal"
        elif policy == "equal":
            side = "dual" if spent["dual"] <= spent["primal"] else "primal"
        else:  # eq11
            if dual.exhausted():
                side = "primal"
            elif rL is None or rU is None:
                side = "dual" if spent["dual"] <= spent["primal"] else "primal"
            elif spent["dual"] < phi:
                side = "dual"
            elif spent["primal"] < phi:
                side = "primal"
            else:
                side = "dual" if rL * (U / L) >= rU else "primal"
        if side == "dual" and dual.exhausted():
            side = "primal"

        sl = min(slice_seconds, remaining)
        if side == "dual":
            before = L
            t0 = time.perf_counter()
            dual.step(time.perf_counter() + sl)
            used = time.perf_counter() - t0
            L = max(L, sic + dual.value())
            spent["dual"] += used
            win["dual"].append((used, L - before))
            if dual.unsolvable:
                break
        else:
            before = U
            prev_budget = primal_budget
            primal_budget = min(max(primal_budget * 1.5, sl), remaining, 300.0)
            if primal_budget <= prev_budget:
                if dual.exhausted():
                    # NEITHER side can make progress, and neither ever will
                    # again, so the loop ends here instead of spinning out the
                    # rest of the budget.  Both conditions are absorbing:
                    # `exhausted()` only becomes True once the queue, the
                    # deferred list and the cover are all finished and nothing
                    # adds work back, and `primal_budget <= prev_budget` means
                    # the budget has been clamped by `remaining` or by the 300 s
                    # cap, after which it can only fall, since `remaining` only
                    # falls.  Past this point the loop only repeats
                    # dual-side samples that move neither L nor U, so continuing
                    # would report dual time in which nothing happened.
                    break
                # Re-running at the same budget reproduces the same plan and
                # buys nothing; spend the slice on the dual instead of burning
                # it on a restart.
                side = "dual"
                t0 = time.perf_counter()
                dual.step(time.perf_counter() + sl)
                used = time.perf_counter() - t0
                L = max(L, sic + dual.value())
                # Charge what the slice USED, not the budget it was offered.
                # Charging the full slice (`spent["dual"] += sl`) would bill a
                # full slice for a slice that did nothing: once the deferral is
                # capped the dual returns early on every spin, and
                # `seconds_dual` would overstate a 60 s run.  The loop
                # itself is bounded by wall clock, so nothing runs long -- but
                # the reported figure, and the rate window Equation (11)
                # reads, would both be wrong.
                spent["dual"] += used
                record(side)
                continue
            t0 = time.perf_counter()
            try:
                cost, _secs, _d = primal.best(
                    grid, map_name, scen_id, k, starts, goals,
                    lacam_time=primal_budget, lns_time=primal_budget,
                    seed=seed, family=family)
                U = min(U, cost)
            except Exception:
                pass
            used = time.perf_counter() - t0
            spent["primal"] += used
            # r_U must be a rate of PROGRESS, not of restarts.  Neither LaCAM3
            # nor MAPF-LNS2 can resume from a plan, so every primal slice reruns
            # the instance from scratch at a larger budget; charging the whole
            # rerun to the improvement makes r_U fall as the budget grows even
            # when the solver is improving steadily.  The new work in a rerun is
            # the INCREMENT over the previous budget, so that is what the rate
            # is measured against.  `spent` still records real wall time,
            # because that is what the allocation is dividing.
            new_work = max(primal_budget - prev_budget, 1e-9)
            win["primal"].append((new_work, before - U))
        record(side)

    best = dual.value()
    binding = ("beta1" if best == dual.beta1 else
               "beta2" if best == dual.beta2 else "beta3")
    return AllocationResult(
        sic=sic, L=L, U=U,
        beta1=dual.beta1, beta2=dual.beta2, beta3=dual.beta3, binding=binding,
        seconds_dual=round(spent["dual"], 2),
        seconds_primal=round(spent["primal"], 2),
        n_evaluated=dual.n_evaluated, n_pairs=len(pairs),
        policy=policy, trace=trace,
    )


def _rate(window, w):
    """Change per processor-second over the most recent w processor-seconds."""
    secs = 0.0
    gain = 0.0
    for s, g in reversed(window):
        secs += s
        gain += g
        if secs >= w:
            break
    if secs <= 0:
        return None
    return gain / secs
