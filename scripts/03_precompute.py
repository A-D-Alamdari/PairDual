#!/usr/bin/env python3
"""Precompute and cache the distance tables for every (map, scenario, k).

One cache entry per (map, scenario) at the largest k on that map's ladder; the
smaller counts on the ladder are prefixes of the same scenario and reuse it.
Everything downstream reads these instead of recomputing Dijkstra.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import (  # noqa: E402
    KEY, ROOT, Sink, add_common_args, config_hash, fmt_hms, load_done,
    run_phase, write_manifest,
    resume_done,
    set_run_context,
)

from pairdual.bench import CACHE_DIR, load_map, load_scen, make_instance  # noqa: E402
from pairdual.matrix import MAPS, calibration_matrix, ladder  # noqa: E402
from pairdual.sic import cached_distances  # noqa: E402

FIELDS = [KEY, "map", "k", "scenario", "n_free", "SIC", "cache_bytes",
          "seconds", "seconds_total", "status", "error"]


def build_jobs(maps, scenarios, include_calibration):
    ks = {}
    for m in maps:
        ks.setdefault(m, set()).update(ladder(m))
    if include_calibration:
        for m, k, _s in calibration_matrix(scenarios=1):
            ks.setdefault(m, set()).add(k)
    jobs = []
    for m in maps:
        kmax = max(ks[m])
        for s in range(1, scenarios + 1):
            job = {"map": m, "k": kmax, "scenario": s}
            job[KEY] = config_hash(job)
            jobs.append(job)
    return jobs


def work(job):
    t0 = time.perf_counter()
    grid = load_map(job["map"])
    agents = load_scen(job["map"], job["scenario"])
    starts, goals = make_instance(grid, agents, job["k"])
    dist, path = cached_distances(
        grid, job["map"], job["scenario"], job["k"], starts, goals
    )
    return {
        "n_free": grid.n,
        "SIC": dist.sic(),
        "cache_bytes": os.path.getsize(path),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "precompute.csv")
    ap.add_argument("--scenarios", type=int, default=10)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--with-calibration", action="store_true", default=True)
    args = ap.parse_args()
    set_run_context(args)

    maps = args.maps or MAPS
    jobs = build_jobs(maps, args.scenarios, args.with_calibration)
    if args.limit:
        jobs = jobs[: args.limit]
    done = resume_done(args)
    todo = [j for j in jobs if j[KEY] not in done]

    if args.dry_run:
        print(f"03_precompute: {len(jobs)} (map, scenario) cache entries, "
              f"{len(todo)} not yet done, {len(done)} cached")
        for m in maps:
            print(f"  {m:24s} kmax={max(ladder(m)):5d} x {args.scenarios} scenarios")
        # measured: one Dijkstra table per scenario, timed from the cache we have
        print(f"  estimated wall clock: {fmt_hms(len(todo) * 4.0)} "
              f"(measured 0.1-4 s per table; large maps dominate) "
              f"with {args.workers} workers -> {fmt_hms(len(todo) * 4.0 / max(1, args.workers))}")
        print(f"  cache directory: {CACHE_DIR}")
        return

    sink = Sink(args.out, FIELDS)
    counts = {"done": 0, "error": 0, "timeout": 0, "skipped": len(done)}

    def on_result(job, res):
        counts[{"ok": "done"}.get(res["status"], res["status"])] += 1
        sink.write({**job, **res})

    t0 = time.time()
    run_phase(todo, work, args.workers, args.timeout, True, on_result)
    sink.close()
    print(f"03_precompute: {counts} in {fmt_hms(time.time() - t0)}")
    print(write_manifest(args.out, args, counts))


if __name__ == "__main__":
    main()
