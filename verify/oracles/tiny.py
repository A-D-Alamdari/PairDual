"""Tiny 4-connected grids, as plain adjacency dicts.

Deliberately not `pairdual.bench`: an oracle that builds its graphs with the
code under test would inherit any defect in that code and could not detect it.
Vertices are (row, col) tuples so a failing case prints readably.
"""
from __future__ import annotations


def grid(rows):
    """`['..#', '...']` -> {(r,c): [neighbors]}.  '#'/'@'/'T' are obstacles."""
    free = {(r, c) for r, line in enumerate(rows)
            for c, ch in enumerate(line) if ch not in "#@T"}
    adj = {}
    for (r, c) in sorted(free):
        adj[(r, c)] = [n for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                       if n in free]
    return adj


def random_grid(rng, height, width, density):
    rows = []
    for _ in range(height):
        rows.append("".join("#" if rng.random() < density else "."
                            for _ in range(width)))
    return grid(rows)


def connected_component(adj, v):
    seen, stack = {v}, [v]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return seen


def bfs_dist(adj, src):
    from collections import deque
    d = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in d:
                d[w] = d[u] + 1
                q.append(w)
    return d


# Structured cases that random sampling reaches rarely or never.  Each is a
# situation the two-agent optimum is known to find awkward.
STRUCTURED = {
    # one-wide corridor: a swap is impossible, so some pairs are unsolvable
    "corridor": ["....."],
    # corridor with one alcove: a swap is possible but must be paid for
    "alcove": [".....",
               "..#..",
               "..#.."],
    # ring: swaps are possible the long way round
    "ring": ["...",
             ".#.",
             "..."],
    # two rooms joined by a single doorway
    "doorway": ["..#..",
                ".....",
                "..#.."],
    # a dead end: an agent can be pushed into it and must come back out
    "deadend": ["....",
                "#.##"],
    # 2x2, the smallest graph with a cycle
    "square": ["..",
               ".."],
    # a path of three, where the middle vertex is the only meeting point
    "line3": ["..."],
}
