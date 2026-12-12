#!/usr/bin/env python3
"""Pull the MAPF Tracker's published per-instance bounds and store them.

WHY THIS EXISTS.  The method's motivation is that above the point where optimal
solvers stop closing instances, nothing better than the trivial bound SIC(I) is
available.  That is checkable: the community's own progress tracker
(tracker.pathfinding.ai, Shen et al., ICAPS 2023 System Demonstrations) publishes,
per benchmark instance, the largest lower bound anyone has submitted and the
smallest solution found.  This script pulls those records and puts them beside an
independently computed SIC, so the claim rests on a stored artifact rather than
on a live API that can change under us.

WHAT IS INDEPENDENT AND WHAT IS NOT.  The SIC in this file is computed here, by
a breadth-first search written in this module -- it does not call pairdual.sic,
pairdual.bench.load_map or the distance cache.  The one thing it does import is
the FREE_CHARS constant, so that "which map characters are traversable" has a
single definition in the repository rather than two.  The literal value is copied
into the manifest, so a reader never has to open the source to know what was
assumed.  The check that this BFS agrees with the convention every stored row was
produced under is not a matter of shared code: --check-against compares this
file's SIC to the SIC column of results/main.csv on every (map, k, scenario) cell
the two share, and the count of agreements goes in the manifest.

WHAT THE TRACKER'S LOWER BOUND COLUMN IS.  It is NOT homogeneous, and the text
must not treat it as one quantity.  The API exposes no per-algorithm attribution
(every attribution endpoint tried returns "Not found"), so the provenance that
can be recovered is what the instance record itself carries: `closed`,
`lower_algos` (a count of contributing algorithms), and `lower_date`.  Those,
plus whether the value is an integer and whether it equals SIC, separate the
column into the kinds that matter:

  * closed=true                      -- the instance is solved to optimality and
                                        the "bound" is the optimum;
  * closed=false, non-integral value -- an LP/dual bound harvested from an exact
                                        run that did not terminate;
  * closed=false, value == SIC       -- the trivial bound and nothing more.

Every one of those fields is written to the CSV so the split can be re-derived
without another pull.

FAILING LOUDLY.  The endpoint is third-party and undocumented.  Every response is
checked for shape before it is used, and any deviation aborts with the URL and
the first bytes of what came back.  A silent empty result would look exactly like
"the frontier is at k=0", which is the one failure mode that must not be possible.

Usage:
    python3 scripts/36_fetch_tracker.py --dry-run
    python3 scripts/36_fetch_tracker.py
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._harness import (ROOT, Sink, add_common_args, config_hash,  # noqa: E402
                              resume_done, set_run_context, write_manifest)
from pairdual.bench import FREE_CHARS  # noqa: E402  -- one definition, see above

# The tracker's web front end is a single-page app; its data lives here.  The
# bare tracker.pathfinding.ai/api returns 404, which is why this is not it.
DEFAULT_API = "https://fe2410d1.pathfinding.ai/api"

# The six maps of Section 6, plus den520d, which is the map lam2019bcp reports
# its largest agent counts on and therefore the one most likely to be checked.
DEFAULT_MAPS = [
    "empty-32-32",
    "random-32-32-20",
    "room-32-32-4",
    "maze-32-32-2",
    "den312d",
    "warehouse-10-20-10-2-1",
    "den520d",
]

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 4-connected, as the benchmark is

FIELDS = [
    "config_hash", "map", "scen_type", "scen_index", "k",
    "lb_published", "lb_integral", "lb_algos", "lb_date",
    "sol_published", "sol_algos", "sol_date", "closed", "empty",
    "sic_bfs", "lb_minus_sic", "lb_equals_sic", "sol_minus_sic", "gap_over_sic",
    "api_base", "pulled_utc", "status", "error",
]


# --------------------------------------------------------------------------
# the API, with every assumption checked

class TrackerError(SystemExit):
    pass


def _get(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": "PairDual/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as fh:
            raw = fh.read()
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
        raise TrackerError(
            f"MAPF Tracker unreachable at {url}: {exc}\n"
            f"  The endpoint is third-party and may have moved. Do not guess a "
            f"new one -- re-derive it from tracker.pathfinding.ai and pass it "
            f"with --api, or drop the claim."
        )
    try:
        return json.loads(raw)
    except ValueError:
        raise TrackerError(
            f"MAPF Tracker returned non-JSON at {url}.\n"
            f"  First 200 bytes: {raw[:200]!r}\n"
            f"  ('Not found' means the route has moved; see --api.)"
        )


def _need_list_of_dicts(obj, url, keys):
    if not isinstance(obj, list) or not obj:
        raise TrackerError(
            f"MAPF Tracker: expected a non-empty JSON list at {url}, got "
            f"{type(obj).__name__} of length {len(obj) if hasattr(obj, '__len__') else '?'}. "
            f"An empty result is indistinguishable from 'no bounds exist', so "
            f"this aborts rather than writing rows."
        )
    missing = [k for k in keys if k not in obj[0]]
    if missing:
        raise TrackerError(
            f"MAPF Tracker: records at {url} are missing {missing}; the schema "
            f"has changed. Present keys: {sorted(obj[0])}"
        )
    return obj


def fetch_scenarios(api, timeout):
    url = f"{api}/scenario"
    return _need_list_of_dicts(_get(url, timeout), url,
                               ["id", "map_name", "scen_type", "type_id"])


def fetch_instances(api, scen_id, timeout):
    url = f"{api}/instance/{scen_id}"
    return _need_list_of_dicts(
        _get(url, timeout), url,
        ["agents", "lower_cost", "solution_cost", "closed"])


# --------------------------------------------------------------------------
# SIC, computed here

def read_map(map_name):
    """(height, width, free) from a MovingAI .map, using FREE_CHARS."""
    path = os.path.join(ROOT, "data", "maps_raw", map_name + ".map")
    if not os.path.exists(path):
        raise TrackerError(
            f"missing {path}. Run scripts/01_fetch_benchmarks.py first.")
    lines = open(path).read().splitlines()
    h = w = body = None
    for i, line in enumerate(lines):
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "height":
            h = int(tok[1])
        elif tok[0] == "width":
            w = int(tok[1])
        elif tok[0] == "map":
            body = i + 1
            break
    if h is None or w is None or body is None:
        raise TrackerError(f"malformed map header: {path}")
    rows = lines[body:body + h]
    if len(rows) != h:
        raise TrackerError(f"{path}: expected {h} rows, got {len(rows)}")
    free = [[rows[r][c] in FREE_CHARS for c in range(w)] for r in range(h)]
    return h, w, free


def read_scen(map_name, scen_type, scen_index):
    """[(start_rc, goal_rc), ...] in file order. MovingAI stores (col, row)."""
    path = os.path.join(ROOT, "data", "scen_raw", f"scen-{scen_type}",
                        f"{map_name}-{scen_type}-{scen_index}.scen")
    if not os.path.exists(path):
        raise TrackerError(
            f"missing {path}. Run scripts/01_fetch_benchmarks.py first.")
    out = []
    for line in open(path):
        tok = line.split()
        if len(tok) < 9 or tok[0] == "version":
            continue
        sx, sy, gx, gy = int(tok[4]), int(tok[5]), int(tok[6]), int(tok[7])
        out.append(((sy, sx), (gy, gx)))
    if not out:
        raise TrackerError(f"{path} parsed to zero agents")
    return out


def bfs_from(h, w, free, src):
    """Unweighted 4-connected distances from one cell. Plain BFS, no imports."""
    dist = {src: 0}
    q = collections.deque([src])
    while q:
        r, c = q.popleft()
        d = dist[(r, c)] + 1
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and free[nr][nc] and (nr, nc) not in dist:
                dist[(nr, nc)] = d
                q.append((nr, nc))
    return dist


def sic_prefix(map_name, scen_type, scen_index, n_max):
    """sic[k] = SIC of the first k agents, for k = 1..n_max."""
    h, w, free = read_map(map_name)
    agents = read_scen(map_name, scen_type, scen_index)
    if len(agents) < n_max:
        raise TrackerError(
            f"{map_name}-{scen_type}-{scen_index} has {len(agents)} agents but "
            f"the tracker lists {n_max} instances")
    cache, running, out = {}, 0, {}
    for i, (s, g) in enumerate(agents[:n_max], start=1):
        if g not in cache:
            cache[g] = bfs_from(h, w, free, g)
        d = cache[g].get(s)
        if d is None:
            raise TrackerError(
                f"{map_name} agent {i}: goal {g} unreachable from start {s}; "
                f"the free-cell convention or the (row, col) order is wrong")
        running += d
        out[i] = running
    n_free = sum(1 for r in range(h) for c in range(w) if free[r][c])
    return out, n_free


# --------------------------------------------------------------------------

def sha256(path):
    hsh = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            hsh.update(blk)
    return hsh.hexdigest()


def cross_check(out_csv, main_csv):
    """Compare the SIC in `out_csv` to results/main.csv on every shared cell.

    A disagreement means this BFS is not the convention the stored rows were
    produced under, and the whole comparison is then not like-for-like.

    It reads the whole output file rather than only the rows this run wrote.  A
    resume that writes nothing would otherwise record "0 of 0 cells agree" in the
    manifest and overwrite a real check with a vacuous one -- a stored artifact
    silently losing the evidence that validated it.
    """
    if not os.path.exists(main_csv):
        return {"main_csv": main_csv, "present": False}
    rows_by_key = {}
    if os.path.exists(out_csv):
        with open(out_csv, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("sic_bfs"):
                    rows_by_key[(r["map"], r["scen_index"], r["k"])] = int(r["sic_bfs"])
    agree = disagree = 0
    examples = []
    with open(main_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["map"], r.get("scenario"), r["k"])
            mine = rows_by_key.get(key)
            if mine is None or not r.get("SIC"):
                continue
            if int(float(r["SIC"])) == mine:
                agree += 1
            else:
                disagree += 1
                if len(examples) < 10:
                    examples.append(
                        {"map": r["map"], "scenario": r["scenario"], "k": r["k"],
                         "main_csv_SIC": int(float(r["SIC"])), "this_script": mine})
    return {"main_csv": os.path.relpath(main_csv, ROOT), "present": True,
            "compared_against": os.path.relpath(out_csv, ROOT),
            "rows_in_output": len(rows_by_key),
            "overlapping_cells": agree + disagree, "agree": agree,
            "disagree": disagree, "disagreements": examples}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "tracker.csv")
    ap.add_argument("--api", default=DEFAULT_API,
                    help="tracker API base (default: %(default)s)")
    ap.add_argument("--maps", nargs="+", default=DEFAULT_MAPS)
    ap.add_argument("--scen-type", default="random", choices=["random", "even"])
    ap.add_argument("--scen-index", type=int, default=1)
    ap.add_argument("--http-timeout", type=float, default=120.0)
    ap.add_argument("--check-against",
                    default=os.path.join(ROOT, "results", "main.csv"),
                    help="results file whose SIC column this script's BFS must "
                         "reproduce exactly (default: %(default)s)")
    args = ap.parse_args()
    set_run_context(args)

    print(f"MAPF Tracker pull: {args.api}")
    print(f"  maps        : {len(args.maps)} -> {', '.join(args.maps)}")
    print(f"  scenario    : scen-{args.scen_type}, index {args.scen_index}")
    print(f"  free chars  : {''.join(sorted(FREE_CHARS))!r}  (4-connected)")
    print(f"  out         : {args.out}")

    scens = fetch_scenarios(args.api, args.http_timeout)
    chosen = {}
    for m in args.maps:
        hit = [s for s in scens
               if s["map_name"] == m and s["scen_type"] == args.scen_type
               and int(s["type_id"]) == args.scen_index]
        if not hit:
            have = sorted({s["map_name"] for s in scens})
            raise TrackerError(
                f"no scen-{args.scen_type}-{args.scen_index} for {m!r} in the "
                f"tracker's scenario list ({len(have)} maps present). Either the "
                f"map name changed or the scenario is not tracked.")
        chosen[m] = hit[0]

    if args.dry_run:
        print("\n  map                        scenario id                instances")
        total = 0
        for m in args.maps:
            s = chosen[m]
            total += int(s.get("instances") or 0)
            print(f"  {m:<26} {s['id']:<26} {s.get('instances')}")
        print(f"\n  {total} instance records would be pulled; "
              f"{len(args.maps)} maps' SIC would be computed by BFS.")
        print("  --dry-run: nothing fetched past /scenario, nothing written.")
        return

    done = resume_done(args)
    sink = Sink(args.out, FIELDS)  # noqa: F841 -- closed in the finally below
    pulled_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    n_written = n_skipped = 0
    per_map, files = {}, {}

    try:
        for m in args.maps:
            t0 = time.time()
            recs = fetch_instances(args.api, chosen[m]["id"], args.http_timeout)
            by_k = {int(r["agents"]): r for r in recs}
            n_max = max(by_k)
            sic, n_free = sic_prefix(m, args.scen_type, args.scen_index, n_max)
            files[m] = {
                "map": os.path.relpath(
                    os.path.join(ROOT, "data", "maps_raw", m + ".map"), ROOT),
                "map_sha256": sha256(os.path.join(ROOT, "data", "maps_raw", m + ".map")),
                "map_bytes": os.path.getsize(os.path.join(ROOT, "data", "maps_raw", m + ".map")),
                "scen": os.path.relpath(os.path.join(
                    ROOT, "data", "scen_raw", f"scen-{args.scen_type}",
                    f"{m}-{args.scen_type}-{args.scen_index}.scen"), ROOT),
                "scen_sha256": sha256(os.path.join(
                    ROOT, "data", "scen_raw", f"scen-{args.scen_type}",
                    f"{m}-{args.scen_type}-{args.scen_index}.scen")),
                "n_free_cells": n_free,
                "n_instances": len(recs),
            }
            wrote = 0
            for k in sorted(by_k):
                if args.limit and n_written >= args.limit:
                    break
                r = by_k[k]
                job = {"map": m, "scen_type": args.scen_type,
                       "scen_index": args.scen_index, "k": k, "api": args.api}
                ch = config_hash(job)
                if ch in done:
                    n_skipped += 1
                    continue
                lb, sol, s = r.get("lower_cost"), r.get("solution_cost"), sic[k]
                lb_f = None if lb in (None, "") else float(lb)
                sol_f = None if sol in (None, "") else float(sol)
                row = {
                    "config_hash": ch, "map": m, "scen_type": args.scen_type,
                    "scen_index": args.scen_index, "k": k,
                    "lb_published": lb, "sol_published": sol,
                    "lb_integral": ("" if lb_f is None
                                    else int(abs(lb_f - round(lb_f)) < 1e-9)),
                    "lb_algos": r.get("lower_algos"), "lb_date": r.get("lower_date"),
                    "sol_algos": r.get("solution_algos"),
                    "sol_date": r.get("solution_date"),
                    "closed": int(bool(r.get("closed"))),
                    "empty": int(bool(r.get("empty"))),
                    "sic_bfs": s,
                    "lb_minus_sic": "" if lb_f is None else round(lb_f - s, 6),
                    "lb_equals_sic": ("" if lb_f is None
                                      else int(abs(lb_f - s) < 1e-9)),
                    "sol_minus_sic": "" if sol_f is None else round(sol_f - s, 6),
                    "gap_over_sic": ("" if (sol_f is None or s == 0)
                                     else round((sol_f - s) / s, 8)),
                    "api_base": args.api, "pulled_utc": pulled_utc,
                    "status": "ok", "error": "",
                }
                # The tracker's own invariant, checked rather than assumed.
                if lb_f is not None and sol_f is not None and lb_f > sol_f + 1e-9:
                    row["status"] = "error"
                    row["error"] = f"published lower bound {lb} exceeds solution {sol}"
                # And ours: a published bound below the trivial one would mean
                # this BFS is wrong, not that the tracker is.
                if lb_f is not None and lb_f < s - 1e-9:
                    row["status"] = "error"
                    row["error"] = (f"published lower bound {lb} below BFS SIC {s}; "
                                    f"suspect the SIC convention, not the tracker")
                sink.write(row)
                n_written += 1
                wrote += 1
            per_map[m] = {"records": len(recs), "written": wrote,
                          "max_k": n_max, "seconds": round(time.time() - t0, 1)}
            print(f"  {m:<26} {len(recs):>5} records, {wrote:>5} written, "
                  f"{per_map[m]['seconds']:>6.1f}s")
    finally:
        sink.close()

    check = cross_check(args.out, args.check_against)
    if check.get("present") and check.get("disagree"):
        print(f"\n  SIC CROSS-CHECK FAILED: {check['disagree']} of "
              f"{check['overlapping_cells']} shared cells disagree with "
              f"{check['main_csv']}. The comparison is not like-for-like.")
        for e in check["disagreements"]:
            print(f"    {e}")
    elif check.get("present"):
        print(f"\n  SIC cross-check: {check['agree']}/{check['overlapping_cells']} "
              f"shared cells agree with {check['main_csv']}.")

    man = write_manifest(args.out, args, {
        "rows_in_output": check.get("rows_in_output"),
        "rows_written_this_run": n_written,
        "rows_skipped_resume": n_skipped,
        "maps": len(args.maps), "per_map": per_map,
    }, extra={
        "source": {
            "name": "MAPF Tracker",
            "api_base": args.api,
            "endpoints": [f"{args.api}/scenario",
                          f"{args.api}/instance/<scenario_id>"],
            "web": "http://tracker.pathfinding.ai",
            "paper": "Shen, Chen, Cheema, Harabor, Stuckey, "
                     "'Tracking Progress in Multi-Agent Path Finding', "
                     "ICAPS 2023 System Demonstrations; arXiv:2305.08446",
            "pulled_utc": pulled_utc,
            "scenario_ids": {m: chosen[m]["id"] for m in args.maps},
            "attribution_available": False,
            "attribution_note":
                "The API exposes no per-algorithm attribution for a lower "
                "bound: /instance/<instance_id>, /solution_path/<id>, "
                "/algorithm/<id>, /instance_algo/<id>, /submission/<id> and "
                "/ongoing_submission all return 'Not found'. The recoverable "
                "provenance is the instance record's own closed / lower_algos "
                "(a count of contributing algorithms) / lower_date fields, "
                "which are stored per row.",
        },
        "sic_convention": {
            "connectivity": "4-connected",
            "moves": list(MOVES),
            "free_chars": sorted(FREE_CHARS),
            "free_chars_source": "pairdual.bench.FREE_CHARS",
            "blocked": "every other character, including '@' and 'T'",
            "agent_order": "first k agents of the scenario file, in file order",
            "coordinates": "MovingAI .scen columns are (start_x, start_y, "
                           "goal_x, goal_y); x is the column and y is the row",
            "algorithm": "one breadth-first search per distinct goal cell, "
                         "memoised; SIC(k) is the running sum of dist(goal_i, "
                         "start_i) over the first k agents",
            "independent_of": ["pairdual.sic", "pairdual.bench.load_map",
                               "data/cache"],
        },
        "inputs": files,
        "sic_cross_check": check,
    })
    print(f"\n  {n_written} rows -> {args.out}")
    print(f"  manifest      -> {man}")


if __name__ == "__main__":
    main()
