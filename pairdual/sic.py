"""Single-agent shortest path distances, SIC(I), and the per-(map,scen) cache."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .bench import CACHE_DIR, Grid

INF = np.int32(1 << 29)


@dataclass
class Distances:
    """Distance-to-goal tables for the agents of one instance.

    ``table[row[i]]`` is the vector of distances from every vertex to agent i's
    goal; rows are shared between agents that happen to share a goal.
    """

    table: np.ndarray  # (u, n) int32
    row: np.ndarray  # (k,) int32, agent -> row of table
    d: np.ndarray  # (k,) int32, d_i = dist(s_i, g_i)
    starts: np.ndarray
    goals: np.ndarray

    @property
    def k(self) -> int:
        return len(self.d)

    def h(self, i: int) -> np.ndarray:
        return self.table[self.row[i]]

    def sic(self) -> int:
        return int(self.d.sum())


def compute_distances(grid: Grid, starts: np.ndarray, goals: np.ndarray) -> Distances:
    uniq, row = np.unique(goals, return_inverse=True)
    dist = dijkstra(grid.csr, directed=False, unweighted=True, indices=uniq)
    table = np.where(np.isfinite(dist), dist, float(INF)).astype(np.int32)
    d = table[row, starts]
    if (d >= INF).any():
        bad = int(np.nonzero(d >= INF)[0][0])
        raise ValueError(f"agent {bad}: goal unreachable from start")
    return Distances(table, row.astype(np.int32), d.astype(np.int32), starts, goals)


def _cache_tag(family: str | None) -> str:
    """The scenario family's part of a cache file name.

    `scen-random` gets NO tag, so its cache files keep their plain names;
    another family gets one, so its scenario 1 cannot be
    confused with scen-random's scenario 1.  The guard in cached_distances
    already catches such a mix-up and raises rather than returning the wrong
    distances -- but without this tag it would fire on every E8 instance and the
    experiment could not run at all.
    """
    return "" if family in (None, "", "random") else f"__{family}"


def _cache_path(map_name: str, scen_id: int, k: int, family: str | None = None) -> str:
    return os.path.join(
        CACHE_DIR, f"{map_name}{_cache_tag(family)}__scen{scen_id}__k{k}.npz")


def cached_distances(
    grid: Grid, map_name: str, scen_id: int, k: int, starts: np.ndarray,
    goals: np.ndarray, family: str | None = None
) -> tuple[Distances, str]:
    """Load, or compute and store, the distance tables for the first k agents.

    A cache built for k' >= k is reused (agents are a prefix of the scenario).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    prefix = f"{map_name}{_cache_tag(family)}__scen{scen_id}__k"
    best = None
    for fn in os.listdir(CACHE_DIR):
        if fn.startswith(prefix) and fn.endswith(".npz"):
            kk = int(fn[len(prefix) : -4])
            if kk >= k and (best is None or kk < best[0]):
                best = (kk, os.path.join(CACHE_DIR, fn))
    if best is not None:
        z = np.load(best[1])
        dist = Distances(
            z["table"], z["row"][:k], z["d"][:k], z["starts"][:k], z["goals"][:k]
        )
        if not np.array_equal(dist.starts, starts) or not np.array_equal(dist.goals, goals):
            raise ValueError(f"cache {best[1]} disagrees with scenario")
        return dist, best[1]

    dist = compute_distances(grid, starts, goals)
    path = _cache_path(map_name, scen_id, k, family)
    np.savez(
        path,
        table=dist.table,
        row=dist.row,
        d=dist.d,
        starts=dist.starts,
        goals=dist.goals,
    )
    return dist, path


def shortest_paths(grid: Grid, dist: Distances) -> list:
    """One fixed shortest path per agent, as a tuple of vertices s_i -> g_i."""
    paths = []
    for i in range(dist.k):
        h = dist.h(i)
        v = int(dist.starts[i])
        goal = int(dist.goals[i])
        path = [v]
        while v != goal:
            best = -1
            bh = h[v]
            for u in grid.nbr_list[v]:
                if h[u] < bh:
                    bh = h[u]
                    best = u
            if best < 0:
                raise ValueError("no descent step: inconsistent distance table")
            v = best
            path.append(v)
        paths.append(tuple(path))
    return paths
