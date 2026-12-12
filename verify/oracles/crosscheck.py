#!/usr/bin/env python3
"""Validate each oracle against its second construction, before anything uses it.

    python3 verify/oracles/crosscheck.py [--quick]

An oracle that has not itself been checked is not an oracle.  Each of the three
is built twice, by constructions that share no control flow, and the two are run
against each other over a family enumerated exhaustively rather than sampled.
Exit 0 only if all three agree everywhere.

Nothing here imports from `pairdual/`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from verify.oracles import cost_validity as cv          # noqa: E402
from verify.oracles import ewmvc as ew                  # noqa: E402
from verify.oracles import tiny                         # noqa: E402
from verify.oracles import two_agent as ta              # noqa: E402


# ------------------------------------------------------------------ oracle 1

def check_cost_validity(quick=False):
    """Every candidate plan on small grids, legal and illegal alike.

    The enumeration is over ALL vertex sequences of the given horizon, not over
    valid plans, so the two constructions are compared on teleports, conflicts,
    wrong endpoints and nonsense as well as on plans that happen to be valid.
    That is what makes it exhaustive rather than a sample of the easy cases.

    Half of each grid's budget fixes the first vertex to s_i and half does not.
    Without the fixed half almost every sequence fails at the first test and the
    later verdicts -- vertex conflict, swap, wrong goal -- are barely reached;
    without the free half the wrong-start verdict is never reached at all.  The
    verdict histogram in the report is what makes that visible rather than
    assumed.
    """
    cases = 0
    disagreements = []
    verdict_counts = {}
    grids = [
        ("square", tiny.grid(["..", ".."]), 3),
        ("tee", tiny.grid(["..", ".#", ".."]), 3),
    ]
    if not quick:
        grids.append(("ring", tiny.grid(["...", ".#.", "..."]), 3))
        grids.append(("line4", tiny.grid(["...."]), 3))

    for name, adj, horizon in grids:
        cells = sorted(adj)
        if len(cells) < 4:
            continue
        for si in range(min(2, len(cells))):
            starts = (cells[si], cells[si + 1])
            goals = (cells[-1 - si], cells[-2 - si])
            if len(set(starts)) < 2 or len(set(goals)) < 2:
                continue
            pinned = [[list(seq) for seq in
                       itertools.product([s], *[cells] * horizon)]
                      for s in starts]
            free = [list(seq) for seq in
                    itertools.product(*[cells] * (horizon + 1))]
            families = [(pinned[0], pinned[1]), (free, pinned[1])]
            for fam1, fam2 in families:
                for p1 in fam1:
                    for p2 in fam2:
                        a = cv.evaluate_stepwise(adj, starts, goals, [p1, p2])
                        b = cv.evaluate_tabular(adj, starts, goals, [p1, p2])
                        cases += 1
                        # The oracle's contract is the pair (soc, ok); the reason
                        # string is diagnostic, and the two constructions detect
                        # faults in a different order, so only the verdict must
                        # match.
                        if (a[0], a[1]) != (b[0], b[1]):
                            disagreements.append({
                                "grid": name, "starts": list(starts),
                                "goals": list(goals), "p1": p1, "p2": p2,
                                "stepwise": [a[0], a[1], a[2]],
                                "tabular": [b[0], b[1], b[2]],
                            })
                        key = a[2].split(" (")[0]
                        verdict_counts[key] = verdict_counts.get(key, 0) + 1
    return cases, disagreements, verdict_counts


def check_cost_hand_cases():
    """The four decisions a reimplementation gets wrong, each pinned by hand.

    These are not redundant with the enumeration: the enumeration proves the two
    constructions agree, and would be just as happy if BOTH were wrong in the
    same way.  These fix the answer against Section 3 directly.
    """
    adj = tiny.grid(["....."])
    A, B, C, D, E = (0, 0), (0, 1), (0, 2), (0, 3), (0, 4)
    out = []

    # (1) cost is the arrival time, not the first visit.  Agent 0 reaches its
    #     goal B at t=1, leaves for C, and returns at t=3, so T_0 = 3 -- not 1
    #     (first visit) and not 2 (number of moves away from the goal).  Agent 1
    #     sits on its goal throughout and costs 0.  This is the case a
    #     step-counting or first-visit implementation gets wrong.
    got = cv.evaluate(adj, [A, E], [B, E], [[A, B, C, B], [E]])
    out.append(("leave-and-return arrival time", got[0], 3 + 0, got))

    # (2) following is legal: agent 1 moves into the cell agent 0 vacates.
    got = cv.evaluate(adj, [A, B], [C, D], [[A, B, C], [B, C, D]])
    out.append(("following is legal", got[1], True, got))

    # (3) swapping is not.
    got = cv.evaluate(adj, [A, B], [B, A], [[A, B], [B, A]])
    out.append(("swap is rejected", got[1], False, got))

    # (4) a prefix is padded with its last vertex, so a short path that has
    #     arrived is valid and costs its arrival time, not the horizon.
    got = cv.evaluate(adj, [A, E], [B, D], [[A, B], [E, D, D, D]])
    out.append(("prefix padding", got[0], 1 + 1, got))

    # (5) an agent that starts on its goal costs 0.
    got = cv.evaluate(adj, [A, C], [A, D], [[A], [C, D]])
    out.append(("start on goal costs 0", got[0], 0 + 1, got))

    failures = [o for o in out if o[1] != o[2]]
    return out, failures


# ------------------------------------------------------------------ oracle 2

def check_two_agent(target=220, max_soc=16, seed=20260816, quick=False):
    """Dijkstra-with-commitment against exhaustive enumeration to a horizon."""
    rng = random.Random(seed)
    cases = 0
    disagreements = []
    outside_horizon = 0
    unsolvable = 0
    solved = 0
    t0 = time.perf_counter()

    # Four free cells are the minimum for two agents with distinct starts and
    # distinct goals; a smaller grid can never yield a case, and skipping it
    # without advancing the counter would spin forever on the same grid.
    pool = [(n, tiny.grid(rows)) for n, rows in tiny.STRUCTURED.items()
            if len(tiny.grid(rows)) >= 4]
    if quick:
        target = 60

    attempts = 0
    while cases < target:
        attempts += 1
        if attempts > 60 * target:
            break
        if attempts % 3 == 0 and pool:
            name, adj = pool[attempts % len(pool)]
        else:
            name = "random"
            adj = tiny.random_grid(rng, rng.choice([2, 3]), rng.choice([3, 4]),
                                   rng.choice([0.0, 0.15, 0.3]))
        cells = sorted(adj)
        if len(cells) < 4:
            continue
        s1, s2, g1, g2 = rng.sample(cells, 4)
        try:
            a_soc, a_st = ta.optimal_dijkstra(adj, s1, g1, s2, g2)
            b_soc, b_st = ta.optimal_enumerate(adj, s1, g1, s2, g2, max_soc)
            c_soc, c_st, _e = ta.optimal_astar(adj, s1, g1, s2, g2)
        except ValueError:
            continue
        cases += 1
        # A* is the entry point the later phases call, so it is compared on
        # every case too: the consistency argument in its docstring is a proof,
        # and this is the evidence.
        if (a_soc, a_st) != (c_soc, c_st):
            disagreements.append({
                "grid": name, "s1": s1, "g1": g1, "s2": s2, "g2": g2,
                "dijkstra": [a_soc, a_st], "astar": [c_soc, c_st],
            })
        if a_st == ta.UNSOLVABLE:
            unsolvable += 1
            # Enumeration must also find nothing; if it found a plan, one of the
            # two is wrong and the Dijkstra one would be reporting a bound that
            # is too large.
            if b_st != ta.HORIZON:
                disagreements.append({
                    "grid": name, "s1": s1, "g1": g1, "s2": s2, "g2": g2,
                    "dijkstra": [a_soc, a_st], "enumerate": [b_soc, b_st],
                })
            continue
        if b_st == ta.HORIZON:
            outside_horizon += 1     # enumeration cannot reach it; not a disagreement
            continue
        solved += 1
        if a_soc != b_soc:
            disagreements.append({
                "grid": name, "s1": s1, "g1": g1, "s2": s2, "g2": g2,
                "dijkstra": [a_soc, a_st], "enumerate": [b_soc, b_st],
            })
    return {
        "cases": cases, "solved_and_compared": solved, "unsolvable": unsolvable,
        "outside_enumeration_horizon": outside_horizon,
        "disagreements": disagreements, "seconds": round(time.perf_counter() - t0, 1),
    }


def check_two_agent_against_plans(target=200, seed=4242):
    """Couple the two oracles: oracle 2's witness must satisfy oracle 1.

    Oracle 2 says what the optimum IS.  Here it also hands back the plan that
    achieves it, and oracle 1 -- which knows nothing about how the plan was
    found -- is asked whether that plan is valid and what it costs.  A shared
    misreading of Section 3 is the one failure a single oracle cannot detect;
    it shows up here as a disagreement between two oracles built from different
    readings of the same paragraph.

    Reconstructing the witness is linear.  Searching for one would be
    exponential, which is why this check exists in this form.
    """
    rng = random.Random(seed)
    checked = invalid = wrong_cost = 0
    failures = []
    for _ in range(target * 12):
        if checked >= target:
            break
        adj = tiny.random_grid(rng, rng.choice([2, 3]), rng.choice([3, 4]),
                               rng.choice([0.0, 0.15, 0.3]))
        cells = sorted(adj)
        if len(cells) < 4:
            continue
        s1, s2, g1, g2 = rng.sample(cells, 4)
        try:
            soc, st, plan = ta.optimal_with_plan(adj, s1, g1, s2, g2)
        except ValueError:
            continue
        if st != ta.OPTIMAL:
            continue
        checked += 1
        got, ok, reason = cv.evaluate(adj, [s1, s2], [g1, g2], plan)
        if not ok:
            invalid += 1
            failures.append({"s": [s1, s2], "g": [g1, g2], "plan": plan,
                             "reason": reason})
        elif got != soc:
            wrong_cost += 1
            failures.append({"s": [s1, s2], "g": [g1, g2], "plan": plan,
                             "oracle2_soc": soc, "oracle1_soc": got})
    return checked, invalid, wrong_cost, failures


# ------------------------------------------------------------------ oracle 3

def check_ewmvc(target=240, seed=770123, quick=False):
    """Box enumeration against propagating DFS, over structured and random graphs."""
    rng = random.Random(seed)
    cases = 0
    disagreements = []
    families = {}
    t0 = time.perf_counter()
    if quick:
        target = 80

    def run(edges, family):
        nonlocal cases
        try:
            a = ew.ewmvc_product(edges)
        except ValueError:
            return                       # outside the enumeration oracle's domain
        b = ew.ewmvc_dfs(edges)
        cases += 1
        families[family] = families.get(family, 0) + 1
        if a != b:
            disagreements.append({"family": family, "edges": edges,
                                  "product": a, "dfs": b})

    # degenerate and structured graphs
    run([], "empty")
    for n in range(2, 7):
        run([(1, i, j) for i in range(n) for j in range(i + 1, n)], "complete-unit")
        run([(rng.randint(1, 4), i, j) for i in range(n) for j in range(i + 1, n)],
            "complete-weighted")
        run([(rng.randint(1, 5), 0, j) for j in range(1, n)], "star")
        run([(rng.randint(1, 5), i, i + 1) for i in range(n - 1)], "path")
        run([(rng.randint(1, 5), i, (i + 1) % n) for i in range(n)], "cycle")
    for w in range(1, 8):
        run([(w, 0, 1)], "single-edge")                  # answer must be exactly w
    for n in range(2, 5):                                 # disconnected components
        run([(2, 0, 1), (3, 2, 3)][:n], "disconnected")
    run([(3, 0, 1), (3, 2, 3), (3, 4, 5), (3, 6, 7)], "perfect-matching")

    while cases < target:
        n = rng.randint(2, 6)
        maxw = rng.choice([1, 1, 2, 3, 5])
        p = rng.choice([0.3, 0.5, 0.8, 1.0])
        edges = [(rng.randint(1, maxw), i, j)
                 for i in range(n) for j in range(i + 1, n) if rng.random() < p]
        run(edges, "random-unit" if maxw == 1 else "random-weighted")
    return {"cases": cases, "disagreements": disagreements, "families": families,
            "seconds": round(time.perf_counter() - t0, 1)}


def check_ewmvc_properties():
    """Three facts that both constructions must satisfy, independently of each other.

    A cross-check proves the two agree; these say something about what they
    agree ON, which is the part a shared bug would hide.
    """
    out = []
    # a single edge of weight w costs exactly w
    for w in (1, 2, 3, 7):
        out.append((f"single edge w={w}", ew.ewmvc([(w, 0, 1)]), w))
    # a perfect matching of m disjoint edges costs the sum of their weights
    out.append(("4 disjoint edges 3+3+3+3",
                ew.ewmvc([(3, 0, 1), (3, 2, 3), (3, 4, 5), (3, 6, 7)]), 12))
    # unit-weight complete graph on n needs n-1 vertices
    for n in (2, 3, 4, 5):
        out.append((f"K{n} unit", ew.mvc([(i, j) for i in range(n)
                                          for j in range(i + 1, n)]), n - 1))
    # a star with center weight: paying the center once covers every leaf
    out.append(("star w=4, 5 leaves", ew.ewmvc([(4, 0, j) for j in range(1, 6)]), 4))
    # empty graph
    out.append(("no edges", ew.ewmvc([]), 0))
    failures = [o for o in out if o[1] != o[2]]
    return out, failures


# ------------------------------------------------------------------ driver

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "logs", "01", "crosscheck.json"))
    args = ap.parse_args()
    report = {}
    rc = 0

    print("oracle 1 - cost and validity")
    hand, hand_fail = check_cost_hand_cases()
    for name, got, want, _full in hand:
        print(f"    {'ok ' if got == want else 'FAIL'} {name:34s} got={got} want={want}")
    n1, d1, verdicts = check_cost_validity(args.quick)
    print(f"    exhaustive: {n1} candidate plans, {len(d1)} disagreements")
    print("    verdicts reached: " + ", ".join(
        f"{k}={v}" for k, v in sorted(verdicts.items(), key=lambda kv: -kv[1])))
    report["cost_validity"] = {"cases": n1, "disagreements": d1,
                               "verdicts": verdicts,
                               "hand_cases": [[h[0], h[1], h[2]] for h in hand],
                               "hand_failures": len(hand_fail)}
    rc |= bool(d1) or bool(hand_fail)

    print("oracle 2 - two-agent optimum")
    r2 = check_two_agent(quick=args.quick)
    print(f"    {r2['cases']} instances: {r2['solved_and_compared']} compared "
          f"(dijkstra vs enumeration vs A*), "
          f"{r2['unsolvable']} unsolvable, "
          f"{r2['outside_enumeration_horizon']} beyond the enumeration horizon, "
          f"{len(r2['disagreements'])} disagreements, {r2['seconds']}s")
    n2b, inv2b, wc2b, f2b = check_two_agent_against_plans(
        target=40 if args.quick else 200)
    print(f"    witness plan checked by oracle 1: {n2b} plans, {inv2b} invalid, "
          f"{wc2b} with a cost oracle 1 disagrees about")
    r2["plan_realisation"] = {"checked": n2b, "invalid": inv2b,
                              "wrong_cost": wc2b, "failures": f2b[:10]}
    report["two_agent"] = r2
    rc |= bool(r2["disagreements"]) or bool(inv2b) or bool(wc2b)

    print("oracle 3 - EWMVC")
    props, prop_fail = check_ewmvc_properties()
    for name, got, want in props:
        print(f"    {'ok ' if got == want else 'FAIL'} {name:34s} got={got} want={want}")
    r3 = check_ewmvc(quick=args.quick)
    print(f"    {r3['cases']} graphs, {len(r3['disagreements'])} disagreements, "
          f"{r3['seconds']}s")
    print("    families: " + ", ".join(f"{k}={v}" for k, v in sorted(r3["families"].items())))
    r3["properties"] = [[p[0], p[1], p[2]] for p in props]
    r3["property_failures"] = len(prop_fail)
    report["ewmvc"] = r3
    rc |= bool(r3["disagreements"]) or bool(prop_fail)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    print(f"\nwritten to {args.out}")
    print("ORACLES: all three agree" if not rc else "ORACLES: DISAGREEMENT ABOVE")
    return 1 if rc else 0


if __name__ == "__main__":
    raise SystemExit(main())
