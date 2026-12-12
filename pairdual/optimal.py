"""Wrapper around CBSH2-RTC, the optimal solver used to calibrate rho_hat.

Returns C* when the search closes, and CBS's own lower bound when it does not;
both are recomputed/validated here rather than trusted from the solver output.
"""
from __future__ import annotations

import os
import re
import subprocess
import time

from .bench import MAP_DIR, ROOT, scen_path
from .validate import plan_cost

BIN = os.path.join(ROOT, "external", "CBSH2-RTC", "build", "cbs")

_AGENT_RE = re.compile(r"^Agent\s+(\d+)\s*:\s*(.*)$")
_CELL_RE = re.compile(r"\((\d+),(\d+)\)")


def parse_agent_paths(path, grid):
    """Parse the `Agent i: (r,c)->(r,c)->...` format shared by CBSH2-RTC/LNS."""
    rows = {}
    with open(path) as fh:
        for line in fh:
            m = _AGENT_RE.match(line.strip())
            if not m:
                continue
            rows[int(m.group(1))] = [
                grid.id_of(int(r), int(c)) for r, c in _CELL_RE.findall(m.group(2))
            ]
    if not rows or sorted(rows) != list(range(len(rows))):
        raise RuntimeError(f"{path}: agent indices are not 0..k-1")
    return [rows[a] for a in range(len(rows))]


# CBSH2-RTC's result CSV, resolved BY NAME, not by position: a column
# inserted before a fixed index would otherwise be read silently as the
# solution cost, and a renamed header would be parsed as a data row.
# `pairdual/eecbs.py` does the same thing.
COST_COL = "solution cost"
LB_COL = "min f value"


def _read_result_csv(path):
    """(solution cost, min f value) from CBSH2-RTC's CSV, by column name.

    Returns (None, None) when the file has no data row.  Raises with the header
    it actually saw when a needed column is absent, rather than returning a
    number read from whichever column happens to sit at an index.
    """
    import csv as _csv
    with open(path, newline="") as fh:
        rows = list(_csv.DictReader(fh))
    if not rows:
        return None, None
    header = list(rows[0])
    for col in (COST_COL, LB_COL):
        if col not in header:
            raise RuntimeError(
                f"{path}: CBSH2-RTC result CSV has no {col!r} column; "
                f"header is {header}"
            )
    last = rows[-1]
    try:
        return int(float(last[COST_COL])), int(float(last[LB_COL]))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{path}: cannot read {COST_COL!r}/{LB_COL!r} from the last row "
            f"({last.get(COST_COL)!r}, {last.get(LB_COL)!r})"
        ) from exc


def _tag(family):
    """The family suffix used in output names; empty for the default."""
    return "" if family in (None, "random", "scen-random") else f"__{family}"


def solve(
    grid, map_name, scen_id, k, starts, goals, time_limit=60.0, out_dir=None,
    node_limit=None, family=None,
):
    """Run CBSH2-RTC.

    Returns (cost, lower_bound, seconds, solved).  `cost` is None when the
    search did not close; `lower_bound` is CBS's min f value, a valid lower
    bound on C* either way.
    """
    out_dir = out_dir or os.path.join(ROOT, "data", "opt")
    os.makedirs(out_dir, exist_ok=True)
    # The family belongs in the name, so an E8
    # (scen-even) calibration solves the scen-even instance and not the
    # scen-RANDOM one.  The cutoff is absent from the name,
    # so two runs at different --opt-time still share a path.
    stem = f"{map_name}{_tag(family)}__scen{scen_id}__k{k}"
    csv_path = os.path.join(out_dir, stem + ".csv")
    plan_path = os.path.join(out_dir, stem + "_paths.txt")
    for p in (csv_path, plan_path):
        if os.path.exists(p):
            os.remove(p)
    cmd = [
        BIN,
        "-m", os.path.join(MAP_DIR, map_name + ".map"),
        "-a", scen_path(map_name, scen_id, family),
        "-k", str(k),
        "-t", str(time_limit),
        "-o", csv_path,
        "--outputPaths", plan_path,
        "-s", "0",
    ]
    if node_limit:
        cmd += ["--nodeLimit", str(node_limit)]
    # Stale output would be read as this run's answer; see primal.solve.
    for stale in (csv_path, plan_path):
        if os.path.exists(stale):
            os.remove(stale)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=time_limit * 6 + 120)
    secs = time.perf_counter() - t0
    # A non-zero exit that also produced nothing is a failure to run, not a
    # search that did not close, and the two must not be reported
    # identically as `solved=False`.  A non-zero exit WITH
    # output is left alone: CBSH2-RTC signals an unclosed search that way.
    if proc.returncode != 0 and not os.path.exists(csv_path) \
            and not os.path.exists(plan_path):
        raise RuntimeError(
            f"CBSH2-RTC exited {proc.returncode} and produced no output: "
            f"{(proc.stderr or '')[-300:]}")

    # CBSH2-RTC writes its statistics row whether or not the search closed --
    # an unclosed run appears as `solution cost = -1` with a usable `min f
    # value`.  So no CSV at all means the solver did not run, which is a
    # different thing from a search that did not close, and reporting both as
    # `solved=False` would make unclosed calibration rows
    # indistinguishable from silent failures.
    if not os.path.exists(csv_path):
        raise RuntimeError(
            f"CBSH2-RTC exited {proc.returncode} but wrote no statistics file "
            f"to {csv_path}: {(proc.stderr or '')[-300:]}")
    cost_field, lb = _read_result_csv(csv_path)
    if cost_field is not None and cost_field < 0:
        return None, lb, secs, False
    if not os.path.exists(plan_path):
        return None, lb, secs, False
    paths = parse_agent_paths(plan_path, grid)
    if len(paths) != k:
        raise RuntimeError(f"optimal plan has {len(paths)} agents, expected {k}")
    starts = [int(v) for v in starts]
    goals = [int(v) for v in goals]
    for a in range(k):
        if paths[a][0] != starts[a] or paths[a][-1] != goals[a]:
            raise RuntimeError(f"optimal plan disagrees with the scenario for agent {a}")
    cost = plan_cost(grid, starts, goals, paths)
    return cost, lb, secs, True
