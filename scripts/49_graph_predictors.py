#!/usr/bin/env python3
"""Structural predictors of cover retention, measured on the pair graph.

    python3 scripts/49_graph_predictors.py

The empirical claim in Section 6 is that retention falls as positive pair
constraints overlap.  Overlap is a property of the graph, so it should be
possible to say, from the graph alone and before the cover is solved, whether
PairDual is likely to retain much of its evidence.

This script measures five quantities per instance and stores them beside the
exact retention they are meant to predict:

  * positive edges per agent, the coarsest measure of how much evidence exists;
  * maximum degree, the largest number of constraints meeting at one agent;
  * largest component size in agents, since the cover decomposes over
    components and a single large component is where sharing happens;
  * greedy matching weight divided by total weight, which is high when the
    positive edges are close to disjoint and low when they crowd together;
  * weight concentration, the share of total weight carried by the heaviest
    tenth of the edges.

The graph is not stored by the campaign, only its summary counts, so each
instance is recomputed here at the method's parameters.  The configurations are
the same ones used by the overlap null test, one per map, so the two mechanism
experiments describe the same graphs.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pairdual.bound import compute_bound  # noqa: E402
from pairdual.cover import ewmvc_bound, greedy_matching_bound  # noqa: E402
from pairdual.filter import candidate_pairs  # noqa: E402
from scripts._harness import load_instance  # noqa: E402

CONFIGS_LOW = [
    ("den312d", 24),
    ("empty-32-32", 61),
    ("maze-32-32-2", 13),
    ("random-32-32-20", 16),
    ("room-32-32-4", 14),
    ("warehouse-10-20-10-2-1", 57),
]

CONFIGS = [
    ("den312d", 244),
    ("empty-32-32", 225),
    ("maze-32-32-2", 67),
    ("random-32-32-20", 180),
    ("room-32-32-4", 102),
    ("warehouse-10-20-10-2-1", 285),
]

FIELDS = [
    "map", "k", "scenario", "n_edges", "sum_weight", "cover", "eta",
    "edges_per_agent", "max_degree", "largest_component",
    "matching_over_total", "matching", "unit_cover", "weight_concentration",
    "cover_method",
]


def components(edges):
    """Sizes of the connected components of the positive pair graph, in agents."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _w, u, v in edges:
        a, b = find(u), find(v)
        if a != b:
            parent[a] = b
    sizes = defaultdict(int)
    for node in list(parent):
        sizes[find(node)] += 1
    return sorted(sizes.values(), reverse=True)


def concentration(weights, share=0.1):
    """Fraction of total weight held by the heaviest `share` of the edges."""
    if not weights:
        return 0.0
    ordered = sorted(weights, reverse=True)
    top = max(1, int(math.ceil(share * len(ordered))))
    return sum(ordered[:top]) / sum(ordered)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/graph_predictors.csv")
    ap.add_argument("--scenarios", type=int, default=3)
    ap.add_argument("--low", action="store_true",
                    help="use the low-excess configuration of each map")
    args = ap.parse_args()

    configs = CONFIGS_LOW if args.low else CONFIGS
    jobs = [(m, k, s) for m, k in configs for s in range(1, args.scenarios + 1)]
    path = Path(args.out)
    done = set()
    if path.exists():
        with path.open(newline="") as fh:
            done = {(r["map"], int(r["k"]), int(r["scenario"]))
                    for r in csv.DictReader(fh)}
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for number, (map_name, k, scenario) in enumerate(jobs, 1):
            if (map_name, k, scenario) in done:
                continue
            job = {"map": map_name, "k": k, "scenario": scenario,
                   "scen_family": "random"}
            grid, dist, _starts, _goals, paths = load_instance(job)
            pairs = candidate_pairs(grid, paths, dt=8, dx=4)
            result = compute_bound(grid, dist, paths, pairs, node_limit=2000,
                                   processes=1, cover_nodes=100000,
                                   use_beta2=False, use_beta3=False)
            edges = [(int(w), int(u), int(v)) for w, u, v in result.edges if w > 0]
            total = sum(w for w, _u, _v in edges)
            if total <= 0:
                continue
            cover, method = ewmvc_bound(edges, node_limit=100000)
            if method != "bnb_exhausted":
                raise RuntimeError(f"cover not exact on {map_name}: {method}")
            # Unit weights on the same edge set give the dependency-graph
            # heuristic exactly.  DG dominates the conflict graph, so this is a
            # stronger baseline than a cardinal-conflict count and it needs no
            # decision diagrams.
            unit_cover, unit_method = ewmvc_bound(
                [(1, u, v) for _w, u, v in edges], node_limit=100000)
            if unit_method not in ("bnb_exhausted", "empty"):
                raise RuntimeError(f"unit cover not exact: {unit_method}")
            degree = defaultdict(int)
            for _w, u, v in edges:
                degree[u] += 1
                degree[v] += 1
            comp = components(edges)
            writer.writerow({
                "map": map_name, "k": k, "scenario": scenario,
                "n_edges": len(edges), "sum_weight": total,
                "cover": cover, "eta": cover / total,
                "edges_per_agent": len(edges) / k,
                "max_degree": max(degree.values()),
                "largest_component": comp[0] if comp else 0,
                "matching_over_total": greedy_matching_bound(edges) / total,
                "matching": greedy_matching_bound(edges),
                "unit_cover": unit_cover,
                "weight_concentration": concentration(
                    [w for w, _u, _v in edges]),
                "cover_method": method,
            })
            fh.flush()
            print(f"[{number}/{len(jobs)}] {map_name} k={k} s={scenario}: "
                  f"eta={cover/total:.3f} edges={len(edges)} "
                  f"maxdeg={max(degree.values())} comp={comp[0]}", flush=True)


if __name__ == "__main__":
    main()
