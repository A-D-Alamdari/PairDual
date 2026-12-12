"""Wrappers around the external primal solvers giving U(I).

Two are available -- LaCAM3 and MAPF-LNS2 -- and `best` runs both and keeps the
cheaper validated plan.  Every plan is re-validated and its cost recomputed
here; a solver's own reported cost is only kept for cross-checking.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time

from .bench import MAP_DIR, ROOT, SCEN_DIR, scen_path  # noqa: F401
from .validate import plan_cost

BIN = os.path.join(ROOT, "external", "lacam3", "build", "main")
LNS_BIN = os.path.join(ROOT, "external", "MAPF-LNS2", "build", "lns")


def _tag(family):
    """Family part of a plan file name; scen-random has no family suffix."""
    return "" if family in (None, "", "random") else f"__{family}"


def _parse(path, grid):
    with open(path) as fh:
        text = fh.read()
    m = re.search(r"^solved=(\d+)", text, re.M)
    if not m or m.group(1) != "1":
        raise RuntimeError("primal solver failed to find a plan")
    reported = int(re.search(r"^soc=(\d+)", text, re.M).group(1))
    body = text.split("solution=\n", 1)[1]
    steps = []
    for line in body.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        t, rest = line.split(":", 1)
        if not t.isdigit():
            continue
        conf = [
            grid.id_of(int(y), int(x))
            for x, y in re.findall(r"\((\d+),(\d+)\)", rest)
        ]
        steps.append((int(t), conf))
    steps.sort()
    if [t for t, _ in steps] != list(range(len(steps))):
        raise RuntimeError("primal plan has missing timesteps")
    k = len(steps[0][1])
    paths = [[c[a] for _, c in steps] for a in range(k)]
    return paths, reported


def solve(grid, map_name, scen_id, k, starts, goals, time_limit=30.0, seed=0,
          out_dir=None, family=None):
    """Run LaCAM3 and return (U, seconds, reported_soc)."""
    out_dir = out_dir or os.path.join(ROOT, "data", "plans")
    os.makedirs(out_dir, exist_ok=True)
    # the seed and the scenario family are part of the file name: two seeds, or
    # two families, of one instance are different runs and must not share a path
    out = os.path.join(
        out_dir, f"{map_name}{_tag(family)}__scen{scen_id}__k{k}__s{seed}.txt")
    cmd = [
        BIN,
        "-m", os.path.join(MAP_DIR, map_name + ".map"),
        "-i", scen_path(map_name, scen_id, family),
        "-N", str(k),
        "-t", str(time_limit),
        "-s", str(seed),
        "-o", out,
    ]
    # Remove any previous plan at this path first.  The name is a function of
    # (map, scenario, k, seed, family) only, so a re-run of the same instance
    # writes here again -- and a solver that exits 0 without writing would
    # otherwise be parsed as a success and return the PREVIOUS run's cost.
    if os.path.exists(out):
        os.remove(out)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=time_limit * 6 + 60)
    secs = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"lacam3 exited {proc.returncode}: {proc.stderr[-400:]}")
    if not os.path.exists(out):
        raise RuntimeError(
            f"lacam3 exited 0 but wrote no plan to {out}")
    paths, reported = _parse(out, grid)
    if len(paths) != k:
        raise RuntimeError(f"plan has {len(paths)} agents, expected {k}")
    for a in range(k):
        if paths[a][0] != int(starts[a]) or paths[a][-1] != int(goals[a]):
            raise RuntimeError(f"plan disagrees with the scenario for agent {a}")
    cost = plan_cost(grid, [int(v) for v in starts], [int(v) for v in goals], paths)
    return cost, secs, reported


def solve_lns(
    grid, map_name, scen_id, k, starts, goals, time_limit=60.0, seed=0, out_dir=None,
    max_iterations=1000000, family=None,
):
    """Run MAPF-LNS2 and return (U, seconds).

    MAPF-LNS2 has no CLI hook for reading an initial plan, so it is run as its
    own solver rather than as a post-processor for the LaCAM plan; `best` then
    keeps whichever plan is cheaper.  `--maxIterations` must be set explicitly:
    at its default of 0 the refinement loop stops after one iteration.
    """
    from .optimal import parse_agent_paths

    out_dir = out_dir or os.path.join(ROOT, "data", "plans")
    os.makedirs(out_dir, exist_ok=True)
    plan_path = os.path.join(
        out_dir,
        f"{map_name}{_tag(family)}__scen{scen_id}__k{k}__s{seed}__lns.txt")
    if os.path.exists(plan_path):
        os.remove(plan_path)
    cmd = [
        LNS_BIN,
        "-m", os.path.join(MAP_DIR, map_name + ".map"),
        "-a", scen_path(map_name, scen_id, family),
        "-k", str(k),
        "-t", str(time_limit),
        "--seed", str(seed),
        "--maxIterations", str(max_iterations),
        "--outputPaths", plan_path,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=time_limit * 6 + 120
    )
    secs = time.perf_counter() - t0
    if not os.path.exists(plan_path):
        raise RuntimeError(f"MAPF-LNS2 wrote no plan: {proc.stdout[-300:]}")
    paths = parse_agent_paths(plan_path, grid)
    if len(paths) != k:
        raise RuntimeError(f"LNS plan has {len(paths)} agents, expected {k}")
    starts = [int(v) for v in starts]
    goals = [int(v) for v in goals]
    for a in range(k):
        if paths[a][0] != starts[a] or paths[a][-1] != goals[a]:
            raise RuntimeError(f"LNS plan disagrees with the scenario for agent {a}")
    return plan_cost(grid, starts, goals, paths), secs


def best(
    grid, map_name, scen_id, k, starts, goals, lacam_time=60.0, lns_time=60.0,
    seed=0, family=None,
):
    """Best validated plan over the available primal solvers.

    Returns (U, seconds, detail) where detail maps solver name -> cost (or None
    if that solver failed).  A solver failing is recorded, not fatal, as long as
    at least one plan survives validation.
    """
    detail = {}
    total = 0.0
    # A solver that is not there is recorded, not passed over.  Otherwise
    # a row produced by one solver would be indistinguishable from a row where
    # both ran and this one lost.
    if lacam_time and not os.path.exists(BIN):
        detail["lacam3"] = None
        detail["lacam3_error"] = f"binary absent: {BIN}"
    if lns_time and not os.path.exists(LNS_BIN):
        detail["mapf-lns2"] = None
        detail["mapf-lns2_error"] = f"binary absent: {LNS_BIN}"
    # The two solvers run CONCURRENTLY, not one after the other.  They exchange
    # nothing: each is a subprocess over the same instance with its own time
    # limit, its own seed and its own output path (`...__s{seed}.txt` against
    # `...__s{seed}__lns.txt`), so neither can see or overwrite the other.  Run
    # in sequence this phase spent `lacam_time` using ~8.4 cores and then
    # `lns_time` using one, on a 24-core machine; run together it spends
    # max(lacam_time, lns_time) using ~9.4, and each solver gets exactly the
    # inputs and the wall-clock budget it had before.
    #
    # `total` is the SUM of the two solvers' elapsed times; the wall clock is
    # reported separately.
    _t_parallel = time.perf_counter()

    def _run_lacam():
        try:
            # LaCAM3 takes -s; a multi-seed campaign needs the seed to reach
            # both solvers.
            cost, secs, _rep = solve(
                grid, map_name, scen_id, k, starts, goals,
                time_limit=lacam_time, seed=seed, family=family,
            )
            detail["lacam3"] = cost
            detail["lacam3_seconds"] = secs
        except Exception as exc:  # a failed solver must not lose the other one
            detail["lacam3"] = None
            detail["lacam3_error"] = str(exc)[:200]

    def _run_lns():
        try:
            cost, secs = solve_lns(
                grid, map_name, scen_id, k, starts, goals,
                time_limit=lns_time, seed=seed, family=family,
            )
            detail["mapf-lns2"] = cost
            detail["mapf-lns2_seconds"] = secs
        except Exception as exc:
            detail["mapf-lns2"] = None
            detail["mapf-lns2_error"] = str(exc)[:200]

    threads = []
    if lacam_time and os.path.exists(BIN):
        threads.append(threading.Thread(target=_run_lacam, name="lacam3"))
    if lns_time and os.path.exists(LNS_BIN):
        threads.append(threading.Thread(target=_run_lns, name="mapf-lns2"))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total += detail.pop("lacam3_seconds", 0.0) + detail.pop("mapf-lns2_seconds", 0.0)
    _wall = round(time.perf_counter() - _t_parallel, 3)
    # `detail` is NOT a scratch dict: the caller computes
    #     costs = [v for key, v in detail.items()
    #              if not key.endswith("_error") and v is not None]
    # so anything put in it that is not a solver cost becomes a candidate for
    # min().  Writing the wall clock here would let
    # min(597, 597, 20.038) return 20.038 as U.  The wall clock is attached
    # AFTER the costs are taken, immediately before the return.
    costs = [v for key, v in detail.items() if not key.endswith("_error") and v is not None]
    if not costs:
        raise RuntimeError(f"no primal solver produced a valid plan: {detail}")
    # attached only now, after the costs have been taken: see the note above.
    # `detail` feeds min(), so a wall clock left in it would be a candidate
    # cost: a value such as 20.038 would be returned as U on an instance whose
    # plans both cost 597.
    detail["wall"] = _wall
    return min(costs), total, detail
