"""Wrapper around BCP2-MAPF, the current branch-and-cut-and-price solver.

BCP solves a path-based integer formulation whose restricted-master dual is a
global lower bound on the optimal sum of costs.  That bound is what this project
compares against; the plan BCP finds is incidental here.

Two things differ from `pairdual/eecbs.py`.  BCP2 prints its progress to standard
output rather than writing a statistics file, so the bound is parsed from the
run's own summary block.  And BCP2 resolves the map by name from the directory
holding the scenario file, so a staging directory with both is prepared here
rather than passing the two paths separately.

BCP2-MAPF (`bcp2-mapf`, the second version of `bcp-mapf`) needs only Gurobi for
the linear relaxation; `bcp-mapf` version 1 needs SCIP.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time

from .bench import MAP_DIR, ROOT, scen_path

BIN = os.path.join(ROOT, "external", "bcp2-mapf", "build", "bcp2-mapf")
STAGE = os.path.join(ROOT, "data", "bcp2_stage")

# The summary block BCP2 prints after the search.
SUMMARY = {
    "status": re.compile(r"^Status:\s+(.+?)\s*$", re.M),
    "lower": re.compile(r"^Lower bound:\s+(-?[\d.]+)\s*$", re.M),
    "upper": re.compile(r"^Upper bound:\s+(-?[\d.]+|inf)\s*$", re.M),
    "seconds": re.compile(r"^Solve time:\s+([\d.]+) seconds\s*$", re.M),
}
# The last progress row carries the bound when the run is cut off before the
# summary is printed.  Columns: time, iteration, closed, open, depth, columns,
# rows, master obj, lower bound, upper bound, found by, gap.
PROGRESS = re.compile(
    r"^\s*([\d.]+)\s*\|.*\|\s*(-?[\d.]+|-inf)\s*\|\s*(-?[\d.]+|inf)\s*\|"
    r"[^|]*\|[^|]*$", re.M)


def _stage(map_name, scen_id, family=None):
    """BCP2 reads the map from the scenario file's own directory."""
    os.makedirs(STAGE, exist_ok=True)
    for src in (os.path.join(MAP_DIR, map_name + ".map"),
                scen_path(map_name, scen_id, family)):
        dst = os.path.join(STAGE, os.path.basename(src))
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
    return os.path.join(STAGE,
                        os.path.basename(scen_path(map_name, scen_id, family)))


def lower_bound(map_name, scen_id, k, time_limit=60.0, family=None):
    """(dual bound, primal cost or None, seconds, status, detail).

    A run stopped by the time limit still leaves a valid dual bound behind, so
    the bound is reported beside the status rather than discarded.  When the
    summary block is absent the last progress row is used, and the detail says
    which of the two supplied the number.
    """
    if not os.path.exists(BIN):
        raise RuntimeError(
            f"BCP2-MAPF binary missing: {BIN}; see scripts/02_build_external.sh")
    scen = _stage(map_name, scen_id, family)
    cmd = [BIN, "--time-limit", str(time_limit), "--agent-limit", str(k), scen]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=time_limit * 6 + 120)
    secs = time.perf_counter() - t0
    out = proc.stdout or ""

    got = {k2: (m.group(1) if (m := r.search(out)) else None)
           for k2, r in SUMMARY.items()}
    source = "summary"
    if got["lower"] is None:
        rows = PROGRESS.findall(out)
        rows = [r for r in rows if r[1] not in ("-inf",)]
        if not rows:
            raise RuntimeError(
                f"BCP2 printed no usable bound (exit {proc.returncode}): "
                f"{(proc.stderr or out)[-300:]}")
        got["lower"], got["upper"] = rows[-1][1], rows[-1][2]
        source = "last progress row"

    lower = float(got["lower"])
    upper = None
    if got["upper"] not in (None, "inf"):
        upper = float(got["upper"])
    status = got["status"] or "cut off before the summary was printed"
    return (lower, upper, secs, status,
            f"bound read from the {source}; exit {proc.returncode}")
