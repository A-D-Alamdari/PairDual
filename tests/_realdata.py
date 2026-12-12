"""Real MovingAI instances, real stored plans, and real optimal costs.

Shared by the V-HY / V-HA / V-HS / V-BT validators.  Nothing here is
a validator; the leading underscore keeps it out of
`scripts/41_check_validators.py`'s scan and out of pytest collection.

Three sources of ground truth, each produced by a program that is not under
test:

  `data/plans/<map>__scen<s>__k<k>.txt`   LaCAM3's own output.  A header of
      `key=value` lines carries `starts=`, `goals=` and `soc=`, then a
      `solution=` block with ONE LINE PER TIME STEP -- so every agent's row is
      padded to the common horizon, which is the input shape
      `hotspot.plan_arrivals` is specified against.  The header's `soc` is the
      arrival-time sum computed by LaCAM3, so it is an independent check on any
      re-derivation of T_i.

  `data/opt/<map>__scen<s>__k<k>.csv`     CBSH2-RTC's own output: `solution
      cost` is C*(I) and `root g value` is SIC(I), both computed by a solver
      that shares no code with this repository.

  `data/opt/<map>__scen<s>__k<k>_paths.txt`   the OPTIMAL plan itself, one line
      per agent.  This is what makes the Section 0 claim falsifiable at the
      level of an individual group rather than only in aggregate.

Parsing goes through `verify/oracles/{movingai,plans}.py`, the readers written
precisely so that an oracle is never fed by the code it is judging.
`pairdual.bench` is used only to turn (row, col) into the vertex ids the bound
code speaks, and the two are cross-checked against each other in
`optimal_instance` below.
"""
from __future__ import annotations

import csv
import functools
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")

_TAG = re.compile(r"^(?P<map>.+)__scen(?P<scen>\d+)__k(?P<k>\d+)$")


def have_data():
    return (os.path.isdir(os.path.join(DATA, "maps_raw"))
            and os.path.isdir(os.path.join(DATA, "scen_raw")))


def have_opt():
    return os.path.isdir(os.path.join(DATA, "opt"))


def have_plans():
    return os.path.isdir(os.path.join(DATA, "plans"))


# --------------------------------------------------------------------------
# instances

@functools.lru_cache(maxsize=8)
def grid_of(map_name):
    from pairdual.bench import load_map
    return load_map(map_name)


@functools.lru_cache(maxsize=64)
def instance(map_name, scen, k):
    """(grid, dist, starts, goals, paths) exactly as `scripts/_harness` builds it."""
    from pairdual.bench import load_scen, make_instance
    from pairdual.sic import compute_distances, shortest_paths

    grid = grid_of(map_name)
    starts, goals = make_instance(grid, load_scen(map_name, scen), k)
    dist = compute_distances(grid, starts, goals)
    return grid, dist, starts, goals, shortest_paths(grid, dist)


def candidates(grid, paths, dt=8, dx=4):
    from pairdual.filter import candidate_pairs
    return candidate_pairs(grid, paths, dt=dt, dx=dx)


@functools.lru_cache(maxsize=64)
def pair_edges(map_name, scen, k, node_limit=2000, dt=8, dx=4, cover_nodes=None):
    """The weighted pair set F of a real instance, and the BoundResult beside it.

    This is `compute_bound` on its EXISTING path -- no `triples` argument -- so
    it is the same computation that produced `results/main.dual.csv`.  Returned
    as a tuple of tuples so the cache cannot hand out a list a caller mutates.
    """
    from pairdual.bound import compute_bound

    grid, dist, _s, _g, paths = instance(map_name, scen, k)
    pairs = candidates(grid, paths, dt=dt, dx=dx)
    res = compute_bound(grid, dist, paths, pairs, node_limit=node_limit,
                        processes=1, cover_nodes=cover_nodes)
    return tuple((int(w), int(i), int(j)) for w, i, j in res.edges), res


# --------------------------------------------------------------------------
# stored plans (LaCAM3 format: padded to a common horizon)

def plan_path(map_name, scen, k, seed=None, lns=False):
    name = f"{map_name}__scen{scen}__k{k}"
    if seed is not None:
        name += f"__s{seed}"
    if lns:
        name += "__lns"
    return os.path.join(DATA, "plans", name + ".txt")


def padded_plan(map_name, scen, k, seed=None):
    """(paths, goals, soc) with vertices as ids, or None when no plan is stored.

    `paths` is padded to the common horizon, `goals[i]` is agent i's goal, and
    `soc` is the value LaCAM3 wrote in its own header.  The scenario's goals are
    checked against the header's, so a mis-paired agent list cannot pass.
    """
    from verify.oracles.plans import parse_lacam

    for cand in (plan_path(map_name, scen, k, seed=seed),
                 plan_path(map_name, scen, k, seed=0)):
        if os.path.exists(cand):
            path = cand
            break
    else:
        return None
    got = parse_lacam(path)
    if not got["solved"] or got["paths"] is None:
        return None
    grid = grid_of(map_name)
    ids = [[grid.id_of(r, c) for (r, c) in p] for p in got["paths"]]
    goals = [grid.id_of(r, c) for (r, c) in got["goals"]]
    if len(goals) != len(ids):
        raise ValueError(f"{path}: header lists {len(goals)} goals for {len(ids)} paths")
    _g2, dist_goals = None, None
    _grid, dist, _s, scen_goals, _p = instance(map_name, scen, len(ids))
    if [int(v) for v in scen_goals] != goals:
        raise ValueError(f"{path}: header goals disagree with the scenario file")
    return ids, goals, got["soc"], dist


def stored_plans(limit=None, min_k=20):
    """[(map, scen, k)] for which a padded LaCAM3 plan exists, deterministically.

    Sorted, so the sample does not depend on directory order.
    """
    out = []
    d = os.path.join(DATA, "plans")
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt") or "__lns" in fn:
            continue
        stem = fn[:-4]
        if stem.endswith("__s0"):
            stem = stem[:-4]
        m = _TAG.match(stem)
        if not m:
            continue
        k = int(m.group("k"))
        if k < min_k:
            continue
        row = (m.group("map"), int(m.group("scen")), k)
        if row not in out:
            out.append(row)
    out.sort()
    return out[:limit] if limit else out


# --------------------------------------------------------------------------
# optimal costs and optimal plans

_AG = re.compile(r"^Agent\s+(\d+)\s*:\s*(.*)$")
_PAIR = re.compile(r"\((\d+),\s*(\d+)\)")


def optimal_rows():
    """[(map, scen, k, SIC, C*, has_plan)] from data/opt, sorted by -D(I).

    `SIC` is CBSH2-RTC's `root g value` and `C*` its `solution cost`; the caller
    gets the most congested instances first, which is where admissibility is
    under the most strain.
    """
    out = []
    d = os.path.join(DATA, "opt")
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".csv"):
            continue
        m = _TAG.match(fn[:-4])
        if not m:
            continue
        with open(os.path.join(d, fn), newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        try:
            cstar = int(rows[0]["solution cost"])
            sic = int(rows[0]["root g value"])
        except (KeyError, ValueError):
            continue
        if cstar <= 0:
            continue
        out.append((m.group("map"), int(m.group("scen")), int(m.group("k")),
                    sic, cstar, os.path.exists(os.path.join(d, fn[:-4] + "_paths.txt"))))
    out.sort(key=lambda r: (-(r[4] - r[3]), r[0], r[1], r[2]))
    return out


def optimal_plan(map_name, scen, k):
    """(T, C*, SIC) for the stored OPTIMAL plan, with T[i] Section 3's arrival.

    Read with this module's own parser rather than `hotspot.plan_arrivals`,
    which is one of the things under test.  Three cross-checks are enforced
    here, and each of them would catch a mis-parse:

      * every agent's row starts at the scenario's start and ends at its goal;
      * consecutive positions are equal or 4-adjacent, and never on an obstacle;
      * sum_i T_i equals CBSH2-RTC's own `solution cost`.

    Raises rather than returning something wrong.
    """
    from verify.oracles.movingai import load_map as oracle_map

    tag = f"{map_name}__scen{scen}__k{k}"
    p = os.path.join(DATA, "opt", tag + "_paths.txt")
    if not os.path.exists(p):
        return None
    rows = {}
    with open(p) as fh:
        for line in fh:
            m = _AG.match(line.strip())
            if m:
                rows[int(m.group(1))] = [(int(a), int(b))
                                         for a, b in _PAIR.findall(m.group(2))]
    if sorted(rows) != list(range(len(rows))) or len(rows) != k:
        raise ValueError(f"{p}: expected agents 0..{k - 1}, got {len(rows)}")
    paths = [rows[i] for i in range(k)]

    adj, _h, _w = oracle_map(os.path.join(DATA, "maps_raw", map_name + ".map"))
    grid = grid_of(map_name)
    _g, _d, starts, goals, _pp = instance(map_name, scen, k)
    starts_rc = [tuple(int(v) for v in grid.rc[s]) for s in starts]
    goals_rc = [tuple(int(v) for v in grid.rc[g]) for g in goals]

    T = []
    for i, path in enumerate(paths):
        if path[0] != starts_rc[i]:
            raise ValueError(f"{p}: agent {i} starts at {path[0]}, scenario says {starts_rc[i]}")
        if path[-1] != goals_rc[i]:
            raise ValueError(f"{p}: agent {i} ends at {path[-1]}, scenario says {goals_rc[i]}")
        for t in range(len(path) - 1):
            u, v = path[t], path[t + 1]
            if u not in adj:
                raise ValueError(f"{p}: agent {i} stands on an obstacle at t={t}")
            if u != v and v not in adj[u]:
                raise ValueError(f"{p}: agent {i} teleports {u}->{v} at t={t}")
        g = goals_rc[i]
        moved = [t for t, v in enumerate(path) if v != g]
        T.append(1 + max(moved) if moved else 0)

    with open(os.path.join(DATA, "opt", tag + ".csv"), newline="") as fh:
        meta = list(csv.DictReader(fh))[0]
    cstar, sic = int(meta["solution cost"]), int(meta["root g value"])
    if sum(T) != cstar:
        raise ValueError(f"{p}: sum of arrival times is {sum(T)}, "
                         f"CBSH2-RTC reports solution cost {cstar}")
    return T, cstar, sic


# --------------------------------------------------------------------------
# stored campaign rows

def main_dual_rows():
    """The 300 stored dual rows of results/main.dual.csv, status ok only."""
    p = os.path.join(RESULTS, "main.dual.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="") as fh:
        return [r for r in csv.DictReader(fh) if r.get("status") == "ok"]


def main_rows():
    p = os.path.join(RESULTS, "main.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))
