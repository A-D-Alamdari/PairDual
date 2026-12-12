"""Candidate pair selection from the fixed shortest paths.

Dropping a pair only removes covering constraints from H, so any subset of the
pairs still yields a valid lower bound; the filter is a speed device only.
Space proximity uses the Manhattan distance, which lower-bounds the graph
distance, so the candidate set is a superset of the delta_x-in-graph-distance
one -- erring toward evaluating more pairs, never fewer.
"""
from __future__ import annotations

from collections import defaultdict


def _offsets(dx):
    return [
        (dr, dc)
        for dr in range(-dx, dx + 1)
        for dc in range(-dx, dx + 1)
        if abs(dr) + abs(dc) <= dx
    ]


def candidate_pairs(grid, paths, dt=8, dx=4):
    """Pairs whose fixed shortest paths come within dx cells within ~dt steps.

    Agents occupy their goal from arrival to the horizon (the makespan of the
    fixed paths), so late arrivals near an already-parked agent are caught too.
    """
    node_id = grid.node_id
    rc = grid.rc
    H, W = grid.height, grid.width
    offs = _offsets(dx)
    horizon = max(len(p) - 1 for p in paths)
    nb = horizon // dt + 1

    occ = defaultdict(list)
    cells = []
    for i, p in enumerate(paths):
        per_bucket = defaultdict(set)
        for t, v in enumerate(p):
            per_bucket[t // dt].add(v)
        goal = p[-1]
        for b in range((len(p) - 1) // dt, nb + 1):
            per_bucket[b].add(goal)
        cells.append(per_bucket)
        for b, vs in per_bucket.items():
            for v in vs:
                occ[(v, b)].append(i)

    pairs = set()
    for i, per_bucket in enumerate(cells):
        for b, vs in per_bucket.items():
            dil = set()
            for v in vs:
                r0, c0 = int(rc[v, 0]), int(rc[v, 1])
                for dr, dc in offs:
                    r, c = r0 + dr, c0 + dc
                    if 0 <= r < H and 0 <= c < W:
                        u = int(node_id[r, c])
                        if u >= 0:
                            dil.add(u)
            for b2 in (b - 1, b, b + 1):
                for u in dil:
                    for j in occ.get((u, b2), ()):
                        if j > i:
                            pairs.add((i, j))
                        elif j < i:
                            pairs.add((j, i))
    return sorted(pairs)


def all_pairs(k):
    return [(i, j) for i in range(k) for j in range(i + 1, k)]
