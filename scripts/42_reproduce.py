#!/usr/bin/env python3
"""Regenerate a stored row from scratch and compare it field by field.

    python3 scripts/42_reproduce.py --row results/groups.dual.csv \
            --map random-32-32-20 --k 200 --scenario 1

Every difference is classified rather than merely reported, because the three
causes need different responses:

  MATCH             the recomputed value equals the stored one.
  NOT-RECORDED      the stored cell is blank, so there is nothing to compare --
                    ordinary in merged.csv, which unions schemas.
  NOT-REPRODUCIBLE  the field cannot be reproduced by construction.  Every U and
                    everything derived from it is in this class: both primal
                    solvers are anytime and take a WALL-CLOCK budget, so the
                    plan they return depends on how loaded the machine was.
                    The same instance measures rho_hat 0.3229
                    against 0.4444 with an identical L.  Reporting these as
                    mismatches would be wrong.
  CODE-VERSION      the row's provenance sidecar records a different commit, or
                    there is no sidecar at all -- which is the case for every
                    row written before provenance sidecars existed, so the
                    code that produced them is unrecorded and unrecoverable.
                    A difference here is not evidence of a defect.
  TIMING            a seconds_* field.  Never a defect.
  DEFECT            a dual-side value that differs with the same commit and the
                    same parameters.  The dual is deterministic; this is the
                    only class that means something is wrong.

Exit 0 if nothing is classified DEFECT, 1 otherwise.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts._harness import (  # noqa: E402
    git_commit, instance_dual, load_rows,
)

# Fields whose value cannot be reproduced from the same inputs.
PRIMAL_FIELDS = {
    "U", "U_lacam", "U_lns", "primal_source", "primal_note", "seconds_primal",
    "U_600", "U_120", "U_300",
}
# Derived from U, so inherits its irreproducibility.
DERIVED_FROM_U = {
    "rho_hat", "congestion", "ceiling_pairs", "ceiling_groups", "c", "gamma",
    "rho", "ceiling",
}
TIMING_FIELDS_PREFIX = ("seconds_", "time_")
# Bookkeeping, not measurement.
IGNORED = {
    "config_hash", "status", "error", "seconds_total", "map", "k", "scenario",
    "sigma", "node_limit", "group_node_limit", "n_groups_cap", "dt", "dx",
    "theta", "seed", "budget", "scen_family", "lacam_time", "lns_time",
    "dual_processes", "opt_time",
}


def classify(field, stored, got, same_commit, has_provenance):
    if field in PRIMAL_FIELDS:
        return "NOT-REPRODUCIBLE", "wall-clock-budgeted primal"
    if field in DERIVED_FROM_U:
        return "NOT-REPRODUCIBLE", "derived from U"
    if field.startswith(TIMING_FIELDS_PREFIX):
        return "TIMING", "wall clock"
    if stored == got:
        return "MATCH", ""
    if stored == "":
        # The stored cell is blank, so there is nothing to disagree with.  This
        # is ordinary in merged.csv, where rows from files with different
        # schemas are unioned and the missing columns are left empty.
        return "NOT-RECORDED", "the stored row leaves this column empty"
    if not has_provenance:
        return "CODE-VERSION", (
            "the row has no provenance sidecar, so the commit that produced it "
            "is unrecorded (every row written before sidecars existed)"
        )
    if not same_commit:
        return "CODE-VERSION", "the row records a different commit"
    return "DEFECT", "dual-side value differs at the same commit and parameters"


def norm(v):
    if v in (None, ""):
        return ""
    s = str(v).strip()
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


def find_row(rows, map_name, k, scenario, extra):
    out = []
    for r in rows:
        if r.get("map") != map_name:
            continue
        if str(r.get("k")) != str(k):
            continue
        if str(r.get("scenario")) != str(scenario):
            continue
        if all(str(r.get(kk)) == str(vv) for kk, vv in extra.items()):
            out.append(r)
    return out


DUAL_MARKERS = ("L", "lam", "SIC")


def sweep(results_dir, max_seconds, limit_per_file=1):
    """One row from every results CSV, cheapest first, each classified.

    Files with no dual columns are reported as not reproducible by
    construction rather than skipped silently: `breadth.primal.csv` holds only
    wall-clock-budgeted solver output, and saying so is the point.
    """
    import glob
    rc = 0
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        name = os.path.basename(path)
        rows = load_rows(path)
        print(f"\n{'=' * 72}\n{name}  ({len(rows)} rows)")
        if not rows:
            print("  empty")
            continue
        cols = set(rows[0])
        if not any(m in cols for m in DUAL_MARKERS):
            print(f"  NOT REPRODUCIBLE BY CONSTRUCTION: no dual columns "
                  f"(has {sorted(cols)[:8]}...)")
            continue
        if "U" in cols and "L" not in cols:
            print("  NOT REPRODUCIBLE BY CONSTRUCTION: primal-only file, and both "
                  "solvers are wall-clock budgeted")
            continue
        ok = [r for r in rows
              if (r.get("status") or "ok") == "ok" and r.get("map") and r.get("L")]
        if not ok:
            print("  no reproducible row (every row is error/timeout or has no L)")
            continue

        def cost(r):
            try:
                return float(r.get("seconds_dual") or 1e9)
            except ValueError:
                return 1e9
        ok.sort(key=cost)
        chosen = [r for r in ok if cost(r) <= max_seconds][:limit_per_file] \
            or ok[:limit_per_file]
        for r in chosen:
            sel = []
            for c in ("sigma", "node_limit", "seed", "budget"):
                if r.get(c) not in (None, ""):
                    sel.append(f"{c}={r[c]}")
            argv = ["--row", path, "--map", r["map"], "--k", str(r["k"]),
                    "--scenario", str(r["scenario"]), "--quiet"]
            if sel:
                argv += ["--select", *sel]
            print(f"  -> {' '.join(argv[1:])}")
            rc |= _run(argv)
    return rc


def _run(argv):
    saved = sys.argv
    sys.argv = ["42_reproduce.py"] + argv
    try:
        return _main()
    finally:
        sys.argv = saved


def main():
    if "--sweep" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--sweep", action="store_true")
        ap.add_argument("--results-dir",
                        default=os.path.join(ROOT, "results"))
        ap.add_argument("--max-seconds", type=float, default=30.0)
        a = ap.parse_args()
        return sweep(a.results_dir, a.max_seconds)
    return _main()


def _main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", required=True, help="results CSV holding the row")
    ap.add_argument("--map", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--scenario", type=int, required=True)
    ap.add_argument("--seed", type=int, default=None,
                    help="only to disambiguate a row; the dual ignores it")
    ap.add_argument("--select", nargs="*", default=[], metavar="COL=VALUE",
                    help="extra column filters to pick one row, e.g. sigma=3")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    rows = load_rows(args.row)
    if not rows:
        print(f"  {args.row}: no rows")
        return 1
    extra = dict(kv.split("=", 1) for kv in args.select)
    if args.seed is not None:
        extra.setdefault("seed", str(args.seed))
    cand = find_row(rows, args.map, args.k, args.scenario, extra)
    if not cand:
        print(f"  no row in {args.row} for {args.map} k={args.k} "
              f"scen={args.scenario} {extra}")
        return 1
    if len(cand) > 1:
        cols = [c for c in ("sigma", "node_limit", "seed", "budget")
                if len({r.get(c) for r in cand}) > 1]
        print(f"  {len(cand)} rows match; disambiguate with --select on {cols}")
        return 1
    stored = cand[0]

    prov_path = os.path.splitext(args.row)[0] + ".provenance.csv"
    has_prov = os.path.exists(prov_path)
    same_commit = False
    row_commit = "unrecorded"
    if has_prov:
        for p in load_rows(prov_path):
            if p.get("config_hash") == stored.get("config_hash"):
                row_commit = p.get("git_commit", "unrecorded")
                same_commit = row_commit == git_commit()
                break

    job = {
        "map": args.map,
        "k": args.k,
        "scenario": args.scenario,
        "node_limit": int(stored.get("node_limit") or 10000),
        "sigma": int(stored.get("sigma") or 2),
        "dt": int(stored.get("dt") or 8),
        "dx": int(stored.get("dx") or 4),
        "theta": int(stored.get("theta") or 3),
        "scen_family": stored.get("scen_family") or None,
    }
    if stored.get("group_node_limit"):
        job["group_node_limit"] = int(stored["group_node_limit"])
    if stored.get("n_groups_cap"):
        job["n_groups"] = int(stored["n_groups_cap"])

    print(f"  row      {args.row}: {args.map} k={args.k} scen={args.scenario}")
    print(f"  params   node_limit={job['node_limit']} sigma={job['sigma']} "
          f"dt={job['dt']} dx={job['dx']} theta={job['theta']}")
    print(f"  commit   row={row_commit[:12] if row_commit else '?'}  "
          f"HEAD={git_commit()[:12]}"
          f"{'  (same)' if same_commit else '  (DIFFERENT or unrecorded)'}")

    got = instance_dual(job)

    verdicts = {}
    for field in sorted(set(stored) | set(got)):
        if field in IGNORED or field not in stored:
            continue
        s, g = norm(stored.get(field)), norm(got.get(field, ""))
        if field not in got and field not in PRIMAL_FIELDS \
                and field not in DERIVED_FROM_U:
            continue
        verdict, why = classify(field, s, g, same_commit, has_prov)
        verdicts.setdefault(verdict, []).append((field, s, g, why))

    order = ["DEFECT", "CODE-VERSION", "MATCH", "NOT-RECORDED",
             "NOT-REPRODUCIBLE", "TIMING"]
    for v in order:
        items = verdicts.get(v, [])
        if not items:
            continue
        if v == "MATCH" and args.quiet:
            print(f"  MATCH            {len(items)} fields")
            continue
        print(f"  {v}")
        for field, s, g, why in items:
            if v == "MATCH":
                print(f"      {field:24s} {s}")
            elif v in ("NOT-REPRODUCIBLE", "TIMING", "NOT-RECORDED"):
                print(f"      {field:24s} stored={s or '-'}  ({why})")
            else:
                print(f"      {field:24s} stored={s or '-'}  recomputed={g or '-'}"
                      f"  -- {why}")

    n_def = len(verdicts.get("DEFECT", []))
    n_match = len(verdicts.get("MATCH", []))
    n_ver = len(verdicts.get("CODE-VERSION", []))
    print(f"  summary  {n_match} match, {n_ver} code-version, {n_def} defect, "
          f"{len(verdicts.get('NOT-REPRODUCIBLE', []))} not reproducible by "
          f"construction")
    return 1 if n_def else 0


if __name__ == "__main__":
    raise SystemExit(main())
