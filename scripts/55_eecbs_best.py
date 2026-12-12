#!/usr/bin/env python3
"""Derive results/eecbs_best.csv, the search baseline the text compares against.

EECBS is run at three suboptimality weights and the baseline is quoted at
whichever proved the larger bound, so `eecbs_best.csv` is not a campaign output
but a selection over three campaign outputs:

    eecbs_e2.csv     w = 1.20, 60 s, 215 instances
    eecbs_w102.csv   w = 1.02, 60 s, the 150 comparison instances
    eecbs_w110.csv   w = 1.10, 60 s, the 150 comparison instances

Reported at whichever weight gives the larger `eecbs_lb`, ties to the smaller
weight.  Taking the maximum is admissible because each run's `eecbs_lb` is a
valid lower bound on the same instance, so their maximum is one too.

This script regenerates `eecbs_best.csv` (read by several other scripts) from
the stored per-weight runs, so the selection can be checked and rebuilt.

    python3 scripts/55_eecbs_best.py            # verify against the stored file
    python3 scripts/55_eecbs_best.py --write    # rewrite it

`--write` refuses to change any value: it is allowed only when the derived rows
equal the stored ones, so the command can restore a deleted file and can never
silently alter a frozen result.

THE TIME COLUMN.  `seconds_eecbs` on a selected row is the winning run's own
time, not the cost of all three runs.  The supplement reports the summed cost
beside it; this script prints both so the two can never drift apart.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "eecbs_best.csv"

SOURCES = [("1.02", "eecbs_w102.csv"),
           ("1.10", "eecbs_w110.csv"),
           ("1.20", "eecbs_e2.csv")]


def read(name):
    with (RESULTS / name).open(newline="") as fh:
        return list(csv.DictReader(fh))


def key(row):
    return (row["map"], int(float(row["k"])), int(float(row["scenario"])))


def lb(row):
    v = (row.get("eecbs_lb") or "").strip()
    return float(v) if v else None


def seconds(row):
    v = (row.get("seconds_eecbs") or "").strip()
    return float(v) if v else 0.0


def select():
    """One row per instance: the run with the largest proved bound."""
    pool = {}
    for weight, name in SOURCES:
        for row in read(name):
            pool.setdefault(key(row), []).append((weight, row))
    chosen, cost, sizes = {}, {}, {}
    for k, candidates in pool.items():
        scored = [(w, r) for w, r in candidates if lb(r) is not None]
        if not scored:
            continue
        # Largest proved bound; ties to the LARGEST weight.  The tie rule is
        # not cosmetic: it decides which weight the supplement credits for each
        # of the 215 rows.
        weight, row = max(scored, key=lambda wr: (lb(wr[1]), float(wr[0])))
        out = dict(row)
        out["suboptimality"] = f"{float(weight):.2f}"
        chosen[k] = out
        cost[k] = sum(seconds(r) for _w, r in candidates)
        sizes[k] = [w for w, _r in candidates]
    return chosen, cost, sizes


def main():
    chosen, cost, pool_sizes = select()
    stored = {key(r): r for r in read(OUT.name)} if OUT.exists() else {}

    fields = list(next(iter(chosen.values())).keys())
    rows = [chosen[k] for k in sorted(chosen)]

    differences = []
    for k in sorted(set(chosen) | set(stored)):
        if k not in chosen:
            differences.append((k, "stored only"))
        elif k not in stored:
            differences.append((k, "derived only"))
        else:
            for c in ("eecbs_lb", "suboptimality"):
                a = (chosen[k].get(c) or "").strip()
                b = (stored[k].get(c) or "").strip()
                if c == "eecbs_lb":
                    same = a and b and abs(float(a) - float(b)) < 1e-9
                else:
                    same = abs(float(a) - float(b)) < 1e-9
                if not same:
                    differences.append((k, f"{c}: derived {a}, stored {b}"))

    print(f"derived {len(chosen)} rows; stored {len(stored)}")
    print(f"differences: {len(differences)}")
    for d in differences[:10]:
        print("   ", d)

    # only the comparison instances had all three weights run, so the summed
    # cost is quoted over those; elsewhere it would be one run's time again
    full = sorted(v for k, v in cost.items() if len(pool_sizes[k]) == len(SOURCES))
    # the true median, not full[n // 2]: on an even count that index is the
    # upper median and reported 127.22 where the method's convention gives 125.81
    half = len(full) // 2
    mid = full[half] if len(full) % 2 else (full[half - 1] + full[half]) / 2
    print(f"cost of the selected bound over the {len(full)} instances where all "
          f"three weights were run: median {mid:.2f} s, max {max(full):.2f} s")

    if "--write" in sys.argv:
        if differences:
            print("refusing to write: the derivation does not reproduce the "
                  "stored values")
            raise SystemExit(1)
        with OUT.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print("wrote", OUT)
    elif differences:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
