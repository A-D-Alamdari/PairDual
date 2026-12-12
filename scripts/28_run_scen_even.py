#!/usr/bin/env python3
"""E8: repeat one configuration per map on scen-even.

The check is whether any conclusion depends on the scenario family.  It runs
the SAME code as E2 -- this script only chooses the configurations and then
calls 24_run_main.py with them -- so a difference in the result cannot come
from a difference in the runner.

THE FAMILIES ARE NOT THE SAME SIZE, AND THAT BOUNDS WHAT E8 CAN SAY.
MovingAI's scen-even files carry far fewer agents than scen-random on most
maps: 100 against 409 on random-32-32-20, 130 against 341 on room-32-32-4.
E2's congested configurations therefore have no scen-even counterpart at all on
those maps.  This script picks, per map, the HIGHEST E2 configuration that
scen-even can supply, and reports every E2 configuration that has none.  The
check is real where it runs and silent about the congested end where the
benchmark does not reach; that is a property of the benchmark and is reported
rather than worked around.
"""
from __future__ import annotations

import argparse
import collections
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import ROOT, load_rows  # noqa: E402

from pairdual.bench import scen_path  # noqa: E402

FAMILY = "even"


def _file_capacity(map_name, family, scen_id):
    p = scen_path(map_name, scen_id, family)
    if not os.path.exists(p):
        return 0
    with open(p) as fh:
        return sum(1 for line in fh
                   if len(line.split()) >= 9 and not line.startswith("version"))


def family_capacity(map_name, family=FAMILY, scenarios=10):
    """Agents available in EVERY scenario file this run will use, 0 if absent.

    Reading scenario file 1 only would be wrong, because the run uses ten.
    The files are not the same size: measured on scen-even, file 1 is larger
    than the smallest of the ten on NINE of the eleven maps -- maze 230 against
    190, den312d 290 against 250, Paris_1_256 1030 against 1010.  A k chosen
    from file 1 can therefore exceed what file 7 supplies, and the run fails on
    a scenario rather than being reported as unreachable.

    No k on the current ladder exceeds the smallest file -- den312d has 6
    agents of margin and Paris 10 -- but a capacity check that is safe by luck
    is not a capacity check.
    """
    caps = [_file_capacity(map_name, family, s)
            for s in range(1, max(1, scenarios) + 1)]
    caps = [c for c in caps if c > 0]
    return min(caps) if caps else 0


def choose(main_csv, family=FAMILY, scenarios=10):
    """(chosen, unreachable): the highest E2 configuration each family supports."""
    rows = [r for r in load_rows(main_csv) if r.get("status_dual") == "ok"]
    if not rows:
        raise SystemExit(
            f"{main_csv} has no usable rows. E8 repeats a configuration from "
            f"E2, so E2 must run first.")
    per = collections.defaultdict(list)
    for r in rows:
        per[(r["map"], int(float(r["k"])))].append(r)

    by_map = collections.defaultdict(list)
    for (m, k), g in per.items():
        cs = [float(r["c"]) for r in g if r.get("c") not in (None, "")]
        by_map[m].append((k, statistics.median(cs) if cs else None))

    chosen, unreachable = [], []
    for m in sorted(by_map):
        cap = family_capacity(m, family, scenarios)
        fits = [(k, c) for k, c in by_map[m] if k <= cap]
        misses = [(k, c) for k, c in by_map[m] if k > cap]
        for k, c in sorted(misses):
            unreachable.append((m, k, c, cap))
        if fits:
            k, c = max(fits, key=lambda t: t[0])
            chosen.append((m, k, c, cap))
    return chosen, unreachable


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", default=os.path.join(ROOT, "results", "main.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "scen_even.csv"))
    ap.add_argument("--family", default=FAMILY)
    ap.add_argument("--scenarios", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lacam-time", type=float, default=150.0)
    ap.add_argument("--lns-time", type=float, default=150.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--timeout", type=float, default=7200.0)
    args = ap.parse_args()

    try:
        chosen, unreachable = choose(args.main, args.family, args.scenarios)
    except SystemExit:
        # 'E2 must run first' is the right answer at run time and the wrong one
        # for a smoke test, so --dry-run reports it and succeeds
        if not args.dry_run:
            raise
        print(f"E8 --dry-run: {args.main} has no usable rows yet, so the "
              f"configurations cannot be chosen. Capacity of scen-"
              f"{args.family} per map, which is what will bound the choice:")
        from pairdual.matrix import MAPS
        for m in MAPS:
            print(f"  {m:24s} {family_capacity(m, args.family):>6d} agents")
        return

    print(f"E8: one configuration per map on scen-{args.family}")
    print(f"{'map':24s} {'k chosen':>9s} {'median c in E2':>15s} "
          f"{'scen-' + args.family + ' capacity':>22s}")
    print("-" * 74)
    for m, k, c, cap in chosen:
        print(f"{m:24s} {k:>9d} {('%.4f' % c) if c is not None else '-':>15s} "
              f"{cap:>22d}")
    if unreachable:
        print(f"\nE2 configurations with no scen-{args.family} counterpart "
              f"(the family file is too small):")
        for m, k, c, cap in unreachable:
            print(f"  {m:24s} k={k:<6d} needs {k} agents, "
                  f"scen-{args.family} supplies {cap}"
                  + (f"   (median c in E2 {c:.4f})" if c is not None else ""))
        print("  E8 cannot speak for these; that is a property of the benchmark.")
    if not chosen:
        raise SystemExit("\nno configuration is reachable on this family")

    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "24_run_main.py"),
           "--configs", *[f"{m}:{k}" for m, k, _c, _cap in chosen],
           "--scenario-family", f"scen-{args.family}",
           "--scenarios", str(args.scenarios), "--seeds", str(args.seeds),
           "--lacam-time", str(args.lacam_time), "--lns-time", str(args.lns_time),
           "--workers", str(args.workers), "--timeout", str(args.timeout),
           "--out", args.out]
    if args.dry_run:
        cmd.append("--dry-run")
    print("\n" + " ".join(cmd) + "\n")
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
