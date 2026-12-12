"""Wrapper around EECBS, used only as a baseline lower bound (E7).

EECBS is a bounded-suboptimal CBS.  While it searches it maintains a lower
bound on the optimal sum of costs -- the minimum f value over its high-level
open list -- and that bound is what E7 compares against.  No claim of tightness
is made in either direction; the comparison shows what a bound of search origin
gives where both exist.

Nothing here is used by the dual side.  `pairdual/twoagent.py` is this project's
own two-agent CBS and calls no external solver.

THE OUTPUT COLUMN IS RESOLVED BY NAME, NOT BY POSITION.  EECBS writes a CSV
whose header has changed between revisions, so this parses the header and
raises with the header it actually saw when the column is absent, rather than
reading whichever column happens to sit at an index.
"""
from __future__ import annotations

import csv
import os
import subprocess
import time

from .bench import MAP_DIR, ROOT, scen_path

BIN = os.path.join(ROOT, "external", "EECBS", "build", "eecbs")

# EECBS has spelled the lower bound differently across revisions; the first of
# these that appears in the header is used, and the name used is reported.
LB_COLUMNS = ("min f value", "min f-value", "lower bound", "root f value")
COST_COLUMNS = ("solution cost", "cost", "sum of costs")


def _read_stats(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError(f"EECBS wrote no statistics row to {path}")
    return rows[-1]


def _pick(row, names, what):
    for n in names:
        for key in row:
            if key is not None and key.strip().lower() == n:
                v = row[key]
                if v not in (None, ""):
                    return float(v), key.strip()
    raise RuntimeError(
        f"EECBS output has no {what} column. Looked for {list(names)}; the "
        f"header was {sorted(k.strip() for k in row if k)}. Add the right name "
        f"to LB_COLUMNS/COST_COLUMNS in pairdual/eecbs.py.")


def lower_bound(map_name, scen_id, k, time_limit=60.0, suboptimality=1.2,
                family=None, out_dir=None):
    """(lower bound, solution cost or None, seconds, status, detail).

    A run that does not solve within the cutoff still leaves a valid lower
    bound behind, so `status` is reported beside the value rather than the
    value being discarded.
    """
    if not os.path.exists(BIN):
        raise RuntimeError(f"EECBS binary missing: {BIN}; run 02_build_external.sh")
    out_dir = out_dir or os.path.join(ROOT, "data", "eecbs")
    os.makedirs(out_dir, exist_ok=True)
    tag = "" if family in (None, "", "random") else f"__{family}"
    stats = os.path.join(out_dir, f"{map_name}{tag}__scen{scen_id}__k{k}.csv")
    if os.path.exists(stats):
        os.remove(stats)
    cmd = [
        BIN,
        "-m", os.path.join(MAP_DIR, map_name + ".map"),
        "-a", scen_path(map_name, scen_id, family),
        "-k", str(k),
        "-t", str(time_limit),
        "-o", stats,
        "--suboptimality", str(suboptimality),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=time_limit * 6 + 120)
    secs = time.perf_counter() - t0
    if not os.path.exists(stats):
        raise RuntimeError(
            f"EECBS wrote no statistics file (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-300:]}")
    row = _read_stats(stats)
    lb, lb_col = _pick(row, LB_COLUMNS, "lower bound")
    try:
        cost, _c = _pick(row, COST_COLUMNS, "solution cost")
    except RuntimeError:
        cost = None
    solved = cost is not None and cost > 0
    return (int(lb), int(cost) if solved else None, secs,
            "ok" if solved else "unsolved_within_cutoff",
            f"lb column '{lb_col}'; suboptimality {suboptimality}")
