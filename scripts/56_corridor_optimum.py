#!/usr/bin/env python3
"""Measure the true delay D(I_n) of the corridor family with BCP2-MAPF.

    python3 scripts/56_corridor_optimum.py --n 1 2 3 4 5 6 --time-limit 3600

Proposition 5.3 says D(I_n) grows cubically while the complete exact pairwise
cover grows quadratically.  `48_corridor_verify.py` measured the cover to n=12
but the optimum only to n=3: its joint-state search ran out of memory at n=4,
and the group CBS cannot close n=2, because a corridor with one passing place is
CBS's worst case by construction.  The cubic growth is therefore proved
analytically and measured only at small n.

BCP2 does not branch on conflicts the way CBS does; it prices paths into a
linear relaxation, and on a graph of 4n+2 vertices that relaxation is small.
This script writes I_n as a Moving AI grid -- the path v_0..v_{4n} is row 1, the
pendant p is the one free cell of row 0, above v_{2n} -- and asks BCP2 for the
optimum.  Two numbers come back: a dual bound, which is a valid lower bound on
C*(I_n) whether or not the run finishes, and a primal cost, which is an upper
bound.  When they meet, C*(I_n) is proved; when they do not, the row still
brackets D(I_n) and says so.

The grid is built from the formulas printed in Section 5 and checked against
`48_corridor_verify.corridor_instance` vertex by vertex, so the instance BCP2
sees is the instance the proposition is about.  At n=1..3 the known optima
(11, 53, 143, from the joint-state search) must be reproduced exactly, or the
script stops: a wrong encoding would otherwise produce plausible numbers.

The cover column is read from `results/corridor_bounds.csv` and
`results/corridor_verify.csv`, which computed it from the complete set of exact
pair delays; it is not recomputed here.

SERIAL: BCP2 runs with a wall-clock limit, so it takes the same machine-wide
lock as the other budgeted solvers.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pairdual.bcp2 import BIN, SUMMARY, PROGRESS  # noqa: E402

STAGE = os.path.join(ROOT, "data", "corridor_stage")
OUT = os.path.join(ROOT, "results", "corridor_optimum.csv")
KNOWN_C_STAR = {1: 11, 2: 53, 3: 143}   # joint-state search, corridor_verify.csv

FIELDS = ["n", "n_agents", "sic", "time_limit", "bcp2_status",
          "c_lower", "c_upper", "proved_optimal", "delay_lower", "delay_upper",
          "delay_lower_bound_prop", "cover", "share_upper", "seconds"]


def _load_48():
    spec = importlib.util.spec_from_file_location(
        "corridor_verify", os.path.join(ROOT, "scripts", "48_corridor_verify.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def grid_cells(n):
    """Grid cell (x, y) of every vertex id used by 48_corridor_verify."""
    cells = {x: (x, 1) for x in range(4 * n + 1)}
    cells[4 * n + 1] = (2 * n, 0)            # the pendant, above v_{2n}
    return cells


def write_instance(n):
    """Write corridor-n.map and corridor-n.scen; return the scenario path."""
    os.makedirs(STAGE, exist_ok=True)
    width, height = 4 * n + 1, 2
    rows = ["".join("." if x == 2 * n else "@" for x in range(width)),
            "." * width]
    name = f"corridor-{n}"
    with open(os.path.join(STAGE, name + ".map"), "w") as fh:
        fh.write(f"type octile\nheight {height}\nwidth {width}\nmap\n")
        fh.write("\n".join(rows) + "\n")

    cv = _load_48()
    starts, goals, _labels = cv.corridor_instance(n)
    n_v, nbrs, _p = cv.corridor_graph(n)
    cells = grid_cells(n)
    # The grid must have exactly the edges of G_n: 4-neighbor adjacency
    # between free cells, compared with the adjacency list of the definition.
    free = {c for c in cells.values()}
    inv = {c: v for v, c in cells.items()}
    for v in range(n_v):
        x, y = cells[v]
        grid_nbrs = sorted(inv[(x + dx, y + dy)]
                           for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                           if (x + dx, y + dy) in free)
        if tuple(grid_nbrs) != tuple(nbrs[v]):
            raise RuntimeError(f"grid adjacency differs from G_{n} at vertex {v}")
    with open(os.path.join(STAGE, name + ".scen"), "w") as fh:
        fh.write("version 1\n")
        for s, g in zip(starts, goals):
            (sx, sy), (gx, gy) = cells[s], cells[g]
            fh.write(f"0\t{name}.map\t{width}\t{height}\t"
                     f"{sx}\t{sy}\t{gx}\t{gy}\t{3 * n + 1}\n")
    return os.path.join(STAGE, name + ".scen"), len(starts)


def run_bcp2(scen, k, time_limit):
    import subprocess
    cmd = [BIN, "--time-limit", str(time_limit), "--agent-limit", str(k), scen]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=time_limit * 2 + 600)
    secs = time.perf_counter() - t0
    out = proc.stdout or ""
    with open(scen.replace(".scen", f".t{int(time_limit)}.log"), "w") as fh:
        fh.write(out + "\n--- stderr ---\n" + (proc.stderr or ""))
    got = {k2: (m.group(1) if (m := r.search(out)) else None)
           for k2, r in SUMMARY.items()}
    if got["lower"] is None:
        rows = [r for r in PROGRESS.findall(out) if r[1] != "-inf"]
        if not rows:
            raise RuntimeError(f"BCP2 printed no bound: {(proc.stderr or out)[-400:]}")
        got["lower"], got["upper"] = rows[-1][1], rows[-1][2]
        got["status"] = "cut off before the summary was printed"
    lower = float(got["lower"])
    upper = None if got["upper"] in (None, "inf") else float(got["upper"])
    return lower, upper, got["status"], secs


def cover_values():
    vals = {}
    for f in ("corridor_verify.csv", "corridor_bounds.csv"):
        with open(os.path.join(ROOT, "results", f)) as fh:
            for r in csv.DictReader(fh):
                vals[int(r["n"])] = int(r["cover"])
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--time-limit", type=float, default=3600)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    from scripts._harness import primal_lock
    primal_lock()
    covers = cover_values()
    done = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            done = {(int(r["n"]), float(r["time_limit"])): r
                    for r in csv.DictReader(fh)}
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for n in args.n:
            if (n, args.time_limit) in done:
                print(f"n={n}: already recorded, skipped")
                continue
            scen, k = write_instance(n)
            sic = 6 * n * n + 2 * n
            lo, up, st, secs = run_bcp2(scen, k, args.time_limit)
            c_lo = int(-(-lo // 1)) if abs(lo - round(lo)) > 1e-6 else int(round(lo))
            c_up = None if up is None else int(round(up))
            proved = c_up is not None and c_lo >= c_up
            if n in KNOWN_C_STAR:
                if c_lo > KNOWN_C_STAR[n] or (c_up is not None and c_up < KNOWN_C_STAR[n]):
                    raise RuntimeError(
                        f"n={n}: BCP2 bracket [{c_lo}, {c_up}] excludes the known "
                        f"optimum {KNOWN_C_STAR[n]}; the encoding is wrong")
            d_lo = c_lo - sic
            d_up = None if c_up is None else c_up - sic
            prop = 0.5 * (n * n - 3 * n - 1) * (n - 3) if n >= 4 else ""
            cov = covers.get(n, "")
            row = {
                "n": n, "n_agents": k, "sic": sic, "time_limit": args.time_limit,
                "bcp2_status": st, "c_lower": c_lo, "c_upper": "" if c_up is None else c_up,
                "proved_optimal": proved, "delay_lower": d_lo,
                "delay_upper": "" if d_up is None else d_up,
                "delay_lower_bound_prop": prop, "cover": cov,
                "share_upper": "" if cov == "" or d_lo <= 0 else round(cov / d_lo, 6),
                "seconds": round(secs, 2),
            }
            w.writerow(row)
            fh.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
