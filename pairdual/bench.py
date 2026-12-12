"""MovingAI benchmark loading: .map / .scen -> grid graph + agent list."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MAP_DIR = os.path.join(DATA_DIR, "maps_raw")
SCEN_ROOT = os.path.join(DATA_DIR, "scen_raw")
# the default scenario directory is scen-random; other families go through SCEN_ROOT
SCEN_DIR = os.path.join(SCEN_ROOT, "scen-random")
CACHE_DIR = os.path.join(DATA_DIR, "cache")

# MovingAI terrain: '.' and 'G' are traversable ground, everything else
# ('@', 'O', 'T', 'S', 'W') is blocked for the MAPF benchmark set.
FREE_CHARS = frozenset(".G")
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class Grid:
    """4-connected grid graph over the free cells of a MovingAI map."""

    name: str
    height: int
    width: int
    n: int
    node_id: np.ndarray  # (H, W) int32, -1 on blocked cells
    rc: np.ndarray  # (n, 2) int32, node -> (row, col)
    nbr: np.ndarray  # (n, 4) int32, -1 padded
    ndeg: np.ndarray  # (n,) int32
    nbr_list: list  # node -> tuple of neighbor ids (fast pure-python access)
    csr: sp.csr_matrix  # unweighted adjacency, for csgraph

    def id_of(self, r: int, c: int) -> int:
        v = int(self.node_id[r, c])
        if v < 0:
            raise ValueError(f"cell ({r},{c}) is blocked on {self.name}")
        return v


def grid_from_ascii(name: str, rows) -> Grid:
    """Build a Grid from a list of equal-length strings (used by the tests)."""
    height = len(rows)
    width = len(rows[0])
    free = np.zeros((height, width), dtype=bool)
    for r, row in enumerate(rows):
        if len(row) != width:
            raise ValueError("ragged map")
        for c, ch in enumerate(row):
            free[r, c] = ch in FREE_CHARS
    return _build(name, free)


def load_map(name: str, path: str | None = None) -> Grid:
    path = path or os.path.join(MAP_DIR, name + ".map")
    with open(path) as fh:
        lines = fh.read().splitlines()
    height = width = None
    body_at = None
    for i, line in enumerate(lines):
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "height":
            height = int(tok[1])
        elif tok[0] == "width":
            width = int(tok[1])
        elif tok[0] == "map":
            body_at = i + 1
            break
    if height is None or width is None or body_at is None:
        raise ValueError(f"malformed map header: {path}")
    body = lines[body_at : body_at + height]
    if len(body) != height:
        raise ValueError(f"{path}: expected {height} rows, got {len(body)}")
    free = np.zeros((height, width), dtype=bool)
    for r, row in enumerate(body):
        if len(row) < width:
            raise ValueError(f"{path}: row {r} shorter than width")
        for c in range(width):
            free[r, c] = row[c] in FREE_CHARS
    return _build(name, free)


def _build(name: str, free: np.ndarray) -> Grid:
    height, width = free.shape
    node_id = np.full((height, width), -1, dtype=np.int32)
    n = int(free.sum())
    node_id[free] = np.arange(n, dtype=np.int32)
    rr, cc = np.nonzero(free)
    rc = np.stack([rr, cc], axis=1).astype(np.int32)

    nbr = np.full((n, 4), -1, dtype=np.int32)
    ndeg = np.zeros(n, dtype=np.int32)
    for k, (dr, dc) in enumerate(MOVES):
        r2 = rr + dr
        c2 = cc + dc
        ok = (r2 >= 0) & (r2 < height) & (c2 >= 0) & (c2 < width)
        cand = np.full(n, -1, dtype=np.int32)
        cand[ok] = node_id[r2[ok], c2[ok]]
        nbr[:, k] = cand
    # compact the -1 padding to the right
    packed = np.full((n, 4), -1, dtype=np.int32)
    for i in range(n):
        row = [v for v in nbr[i] if v >= 0]
        ndeg[i] = len(row)
        packed[i, : len(row)] = row
    nbr = packed
    nbr_list = [tuple(int(v) for v in nbr[i, : ndeg[i]]) for i in range(n)]

    src = np.repeat(np.arange(n, dtype=np.int32), ndeg)
    dst = np.concatenate([nbr[i, : ndeg[i]] for i in range(n)]) if n else np.zeros(0, np.int32)
    csr = sp.csr_matrix(
        (np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n)
    )
    return Grid(name, height, width, n, node_id, rc, nbr, ndeg, nbr_list, csr)


def scen_path(map_name: str, scen_id: int, family: str | None = None) -> str:
    """MovingAI names both the directory and the file after the family."""
    fam = family or "random"
    return os.path.join(SCEN_ROOT, f"scen-{fam}",
                        f"{map_name}-{fam}-{scen_id}.scen")


def load_scen(map_name: str, scen_id: int, path: str | None = None,
              family: str | None = None):
    """Return agents as [(start_rc, goal_rc), ...] in scenario file order."""
    path = path or scen_path(map_name, scen_id, family)
    agents = []
    with open(path) as fh:
        for line in fh:
            tok = line.split()
            if len(tok) < 9 or tok[0] == "version":
                continue
            sx, sy, gx, gy = int(tok[4]), int(tok[5]), int(tok[6]), int(tok[7])
            agents.append(((sy, sx), (gy, gx)))  # MovingAI stores (col, row)
    return agents


def make_instance(grid: Grid, agents, k: int):
    """First k agents of a scenario as node-id arrays; validates distinctness."""
    if len(agents) < k:
        raise ValueError(f"scenario has {len(agents)} agents, need {k}")
    starts = np.array([grid.id_of(*a[0]) for a in agents[:k]], dtype=np.int32)
    goals = np.array([grid.id_of(*a[1]) for a in agents[:k]], dtype=np.int32)
    if len(set(starts.tolist())) != k:
        raise ValueError("duplicate start vertices")
    if len(set(goals.tolist())) != k:
        raise ValueError("duplicate goal vertices")
    return starts, goals
