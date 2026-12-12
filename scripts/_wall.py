"""The primal side's WALL clock, joined onto assembled rows.

Why this module exists.  `seconds_primal` on a row is the SUM of the two
solvers' elapsed times, and `pairdual/primal.py` keeps it that way on purpose.
The two solvers run concurrently, so the sum is 300 s while the side's elapsed
time is 150 s.

Section 6 calls this "the elapsed time consumed by each side", so everything
that reports it must use the wall clock.  That lives on the per-seed rows as
`seconds_total`, which `assemble()` does not carry into `main.csv`.  Three
different consumers needed the same join -- the tables and the
campaign checkpoint -- so it is written once here.

NOT in `scripts/_harness.py`, deliberately: that file is inside
`code_fingerprint()`, and a change to it makes every resume refuse.
"""
from __future__ import annotations

import collections
import os
import statistics

_CACHE = {}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def wall_index(primal_csv):
    """{(map, k, scenario): [wall seconds, ...]} from a primal phase file."""
    key = os.path.abspath(primal_csv)
    if key not in _CACHE:
        import csv
        idx = collections.defaultdict(list)
        if os.path.exists(primal_csv):
            with open(primal_csv, newline="") as fh:
                for r in csv.DictReader(fh):
                    if r.get("status") != "ok":
                        continue
                    v = _num(r.get("seconds_total"))
                    if v is not None:
                        idx[(r["map"], str(r["k"]), str(r["scenario"]))].append(v)
        _CACHE[key] = idx
    return _CACHE[key]


def primal_wall(row, primal_csv):
    """Median wall seconds over the seeds of `row`'s configuration, or None."""
    v = wall_index(primal_csv).get(
        (row.get("map"), str(row.get("k")), str(row.get("scenario"))))
    return statistics.median(v) if v else None
