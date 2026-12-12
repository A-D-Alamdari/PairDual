#!/usr/bin/env python3
"""Compute the optimum C*(I_n) of the corridor family with an exact integer program.

    python3 scripts/57_corridor_ilp.py --n 1 2 3 4 5 --time-limit 7200

Why this exists.  The text proved D(I_n) = Omega(n^3) but measured D only at
n = 1, 2, 3, because every exact method tried stops there: the joint-state
search of `48_corridor_verify.py` ran out of memory at n = 4, the group CBS does
not close n = 2, and BCP2-MAPF (`56_corridor_optimum.py`) does not close n = 2
within two minutes either.  A corridor with one passing place makes every
agent's path depend on the order of all the others, which is hard for methods
that branch on conflicts or price single paths.  The graph is tiny, however, so
the classical time-expanded formulation is small enough to solve directly.

The formulation, written as an LP file for `gurobi_cl` (no Python bindings are
needed and nothing from `pairdual/` is imported):

  y[a,u,v,t] = 1   agent a moves from u at time t to v at time t+1 (v = u waits)
  flow conservation per agent, unit supply at s_a at t=0, unit demand at g_a at T
  vertex capacity      sum_a (arrivals of a at v at t)          <= 1
  no edge swap         sum_a y[a,u,v,t] + sum_a y[a,v,u,t]       <= 1
  z[a,t] = 1 only if a is at g_a at t and z[a,t] <= z[a,t+1], z[a,T] = 1,
  minimize  sum_a sum_{t<T} (1 - z[a,t])   = sum of arrival times.

Variables that cannot carry flow -- u farther than t from s_a, or v farther than
T-t-1 from g_a -- are not created.

The horizon.  The program at horizon T returns C_T, the best cost over plans of
makespan at most T, which can exceed C*.  A plan of makespan M > T has an agent
arriving at M while every other agent arrives no earlier than its distance, so
its cost is at least SIC - (3n+1) + M >= SIC + T - 3n.  Hence C_T = C* whenever
C_T - SIC <= T - 3n, and the script increases T until that condition holds; a
row is marked `proved_optimal` only then and only if the MIP gap is zero.

Every returned plan is re-checked here for vertex and swap collisions and its
cost recomputed, so the upper side of each row does not rest on the solver.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import re
import subprocess
import sys
import time
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUROBI = os.path.expanduser("~/gurobi1301/linux64/bin/gurobi_cl")
STAGE = os.path.join(ROOT, "data", "corridor_stage")
OUT = os.path.join(ROOT, "results", "corridor_ilp.csv")
KNOWN_C_STAR = {1: 11, 2: 53, 3: 143}   # joint-state search, corridor_verify.csv

FIELDS = ["n", "n_agents", "sic", "horizon", "status", "c_star", "obj_bound",
          "mip_gap", "delay", "horizon_sufficient", "proved_optimal",
          "plan_valid", "makespan", "delay_lower_bound_prop", "cover",
          "recovered_share", "seconds", "time_limit"]


def _load_48():
    spec = importlib.util.spec_from_file_location(
        "corridor_verify", os.path.join(ROOT, "scripts", "48_corridor_verify.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bfs(nbrs, src):
    dist = [None] * len(nbrs)
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for w in nbrs[u]:
            if dist[w] is None:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist


def build_lp(n, T, path):
    cv = _load_48()
    n_v, nbrs, _p = cv.corridor_graph(n)
    starts, goals, _ = cv.corridor_instance(n)
    k = len(starts)
    ds = [bfs(nbrs, s) for s in starts]
    dg = [bfs(nbrs, g) for g in goals]
    moves = {u: (u,) + tuple(nbrs[u]) for u in range(n_v)}

    y = {}                      # (a,u,v,t) -> name
    for a in range(k):
        for t in range(T):
            for u in range(n_v):
                if ds[a][u] > t:
                    continue
                for v in moves[u]:
                    if dg[a][v] > T - t - 1:
                        continue
                    y[(a, u, v, t)] = f"y{a}_{u}_{v}_{t}"
    out_of, into = {}, {}
    for (a, u, v, t), nm in y.items():
        out_of.setdefault((a, u, t), []).append(nm)
        into.setdefault((a, v, t + 1), []).append(nm)

    cons = []
    for a in range(k):
        cons.append(" + ".join(out_of.get((a, starts[a], 0), [])) + " = 1")
        for t in range(1, T):
            for v in range(n_v):
                i = into.get((a, v, t), [])
                o = out_of.get((a, v, t), [])
                if not i and not o:
                    continue
                if not i or not o:
                    # A vertex that can be entered but not left (or the reverse)
                    # carries no flow; fix its variables to zero.
                    for nm in i + o:
                        cons.append(f"{nm} = 0")
                    continue
                cons.append(" + ".join(i) + " - " + " - ".join(o) + " = 0")
        cons.append(" + ".join(into.get((a, goals[a], T), [])) + " = 1")
    for t in range(1, T + 1):
        for v in range(n_v):
            terms = [nm for a in range(k) for nm in into.get((a, v, t), [])]
            if len(terms) > 1:
                cons.append(" + ".join(terms) + " <= 1")
    for t in range(T):
        for u in range(n_v):
            for v in nbrs[u]:
                if v < u:
                    continue
                terms = [y[(a, x, w, t)] for a in range(k) for (x, w) in ((u, v), (v, u))
                         if (a, x, w, t) in y]
                if len(terms) > 1:
                    cons.append(" + ".join(terms) + " <= 1")
    z = {}
    for a in range(k):
        for t in range(T + 1):
            if t < dg[a][starts[a]]:
                continue        # cannot be at the goal before its distance
            z[(a, t)] = f"z{a}_{t}"
        for t in range(T + 1):
            if (a, t) not in z:
                continue
            at_goal = into.get((a, goals[a], t), []) if t > 0 else []
            if t == 0:
                cons.append(f"{z[(a, t)]} = {1 if starts[a] == goals[a] else 0}")
            else:
                cons.append(f"{z[(a, t)]} - " + " - ".join(at_goal) + " <= 0"
                            if at_goal else f"{z[(a, t)]} = 0")
            if t < T:
                cons.append(f"{z[(a, t)]} - {z[(a, t + 1)]} <= 0")
        cons.append(f"{z[(a, T)]} = 1")

    # objective: sum_a sum_{t<T} (1 - z) ; constant k*T dropped and added back
    obj = " - ".join(nm for (a, t), nm in z.items() if t < T)
    with open(path, "w") as fh:
        fh.write("\\ corridor I_%d, horizon %d\nMinimize\n obj: - %s\nSubject To\n"
                 % (n, T, obj))
        for i, c in enumerate(cons):
            fh.write(f" c{i}: {c}\n")
        fh.write("Binary\n")
        for nm in list(y.values()) + list(z.values()):
            fh.write(f" {nm}\n")
        fh.write("End\n")
    return dict(k=k, T=T, starts=starts, goals=goals, nbrs=nbrs, y=y,
                const=k * T, sic=sum(ds[a][goals[a]] for a in range(k)))


def solve(lp, sol, log, time_limit, threads):
    cmd = [GUROBI, f"TimeLimit={time_limit}", f"Threads={threads}", "MIPGap=0",
           "MIPGapAbs=0.5", f"ResultFile={sol}", f"LogFile={log}", lp]
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.path.join(os.path.dirname(os.path.dirname(GUROBI)), "lib")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    secs = time.perf_counter() - t0
    out = proc.stdout
    m = re.search(r"Best objective (\S+), best bound (\S+), gap (\S+)", out)
    if not m:
        raise RuntimeError(f"gurobi_cl gave no result:\n{out[-1500:]}")
    status = ("optimal" if "Optimal solution found" in out else
              "time_limit" if "Time limit reached" in out else
              "infeasible" if "Infeasible model" in out else "other")
    return status, m.group(1), m.group(2), m.group(3), secs


def read_plan(sol, info):
    vals = {}
    with open(sol) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            nm, v = line.split()
            vals[nm] = float(v)
    k, T = info["k"], info["T"]
    paths = [[None] * (T + 1) for _ in range(k)]
    for (a, u, v, t), nm in info["y"].items():
        if vals.get(nm, 0) > 0.5:
            paths[a][t], paths[a][t + 1] = u, v
    return paths


def check_plan(paths, info):
    """Independent re-check: moves legal, no vertex or swap collision; cost."""
    k, T, nbrs = info["k"], info["T"], info["nbrs"]
    for a in range(k):
        p = paths[a]
        if None in p or p[0] != info["starts"][a] or p[T] != info["goals"][a]:
            return False, None, None
        for t in range(T):
            if p[t + 1] != p[t] and p[t + 1] not in nbrs[p[t]]:
                return False, None, None
    for t in range(T + 1):
        if len({paths[a][t] for a in range(k)}) != k:
            return False, None, None
    for t in range(T):
        for a in range(k):
            for b in range(a + 1, k):
                if paths[a][t] == paths[b][t + 1] and paths[a][t + 1] == paths[b][t]:
                    return False, None, None
    arrivals = []
    for a in range(k):
        g, p = info["goals"][a], paths[a]
        t = T
        while t > 0 and p[t - 1] == g:
            t -= 1
        arrivals.append(t)
    return True, sum(arrivals), max(arrivals)


def covers():
    vals = {}
    for f in ("corridor_verify.csv", "corridor_bounds.csv"):
        with open(os.path.join(ROOT, "results", f)) as fh:
            for r in csv.DictReader(fh):
                vals[int(r["n"])] = int(r["cover"])
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--time-limit", type=float, default=7200)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=None,
                    help="first horizon tried; default 4n^3/1 + 4n")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(STAGE, exist_ok=True)
    cov = covers()
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for n in args.n:
            sic = 6 * n * n + 2 * n
            T = args.horizon or (4 * n ** 3 + 4 * n)
            while True:
                lp = os.path.join(STAGE, f"corridor-{n}-T{T}.lp")
                sol = lp.replace(".lp", ".sol")
                log = lp.replace(".lp", ".log")
                info = build_lp(n, T, lp)
                assert info["sic"] == sic
                status, best, bound, gap, secs = solve(lp, sol, log,
                                                       args.time_limit, args.threads)
                if status == "infeasible":
                    T = 2 * T
                    continue
                c_star = int(round(float(best))) + info["const"] if best != "-" else None
                c_bound = float(bound) + info["const"]
                valid, cost, mk = (False, None, None)
                if c_star is not None and os.path.exists(sol):
                    valid, cost, mk = check_plan(read_plan(sol, info), info)
                    if valid and cost != c_star:
                        raise RuntimeError(f"n={n}: plan cost {cost} != objective {c_star}")
                sufficient = c_star is not None and c_star - sic <= T - 3 * n
                if c_star is not None and not sufficient:
                    T = c_star - sic + 3 * n
                    print(f"n={n}: horizon too short, retrying with T={T}", flush=True)
                    continue
                break
            proved = status == "optimal" and sufficient and valid
            if n in KNOWN_C_STAR and proved and c_star != KNOWN_C_STAR[n]:
                raise RuntimeError(f"n={n}: C*={c_star} but the joint-state search "
                                   f"gave {KNOWN_C_STAR[n]}")
            delay = None if c_star is None else c_star - sic
            row = {
                "n": n, "n_agents": 2 * n, "sic": sic, "horizon": T, "status": status,
                "c_star": c_star, "obj_bound": round(c_bound, 3), "mip_gap": gap,
                "delay": delay, "horizon_sufficient": sufficient,
                "proved_optimal": proved, "plan_valid": valid, "makespan": mk,
                "delay_lower_bound_prop": 0.5 * (n * n - 3 * n - 1) * (n - 3) if n >= 4 else "",
                "cover": cov.get(n, ""),
                "recovered_share": "" if not delay else round(cov.get(n, 0) / delay, 6),
                "seconds": round(secs, 2), "time_limit": args.time_limit,
            }
            w.writerow(row)
            fh.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
