"""The experiment matrix: which maps, and which agent counts on each.

The axis that matters is congestion, `(U - SIC) / SIC`, not the raw agent
count, so each ladder is derived from the number of free cells and clipped by
how many agents the scenario files actually contain.  Congestion is recorded
per instance so the analysis can plot against it directly.
"""
from __future__ import annotations

import os

from .bench import MAP_DIR, SCEN_DIR, load_map

# Four from the feasibility gate, plus six for breadth: open, cluttered, rooms,
# maze, warehouse, and large game maps.
MAPS = [
    "random-32-32-20",
    "room-32-32-4",
    "warehouse-10-20-10-2-1",
    "den520d",
    "empty-32-32",
    "den312d",
    "maze-32-32-2",
    "Paris_1_256",
    "Berlin_1_256",
    "brc202d",
    "ost003d",
]

# The feasibility-gate configurations.
GATE_CONFIGS = [
    ("random-32-32-20", 200),
    ("random-32-32-20", 400),
    ("den520d", 400),
    ("warehouse-10-20-10-2-1", 400),
    ("room-32-32-4", 200),
]

SMALL_FRACTIONS = (0.06, 0.12, 0.25, 0.37, 0.50, 0.60)
MEDIUM_FRACTIONS = (0.02, 0.04, 0.07, 0.12, 0.18, 0.25)
LARGE_LADDER = (100, 200, 400, 700, 1000)
SCEN_CAP = 1000


def scenario_size(map_name, scen_id=1):
    path = os.path.join(SCEN_DIR, f"{map_name}-random-{scen_id}.scen")
    with open(path) as fh:
        return sum(1 for line in fh if len(line.split()) >= 9 and not line.startswith("version"))


def ladder(map_name, n_free=None, cap=None):
    """Agent counts for one map: at least five points, low to high congestion."""
    if n_free is None:
        n_free = load_map(map_name).n
    if cap is None:
        cap = min(SCEN_CAP, scenario_size(map_name))
    if n_free > 6000:
        # on the big game maps the 1000-agent scenario files are the binding
        # constraint, not the free space
        return sorted({min(cap, k) for k in LARGE_LADDER})
    fractions = SMALL_FRACTIONS if n_free <= 1200 else MEDIUM_FRACTIONS
    return sorted({min(cap, max(20, int(round(f * n_free)))) for f in fractions})


# E1 samples congestion, so its ladder is deliberately wider and finer than the
# one the breadth run used.  The breadth ladder had five or six points chosen by
# density; density orders congestion only roughly, and choosing agent counts
# before measuring congestion can miss the congested regime.  These are candidates to choose FROM, not a campaign.
WIDE_SMALL = (0.02, 0.04, 0.06, 0.10, 0.15, 0.22, 0.30, 0.37, 0.45, 0.55)
WIDE_MEDIUM = (0.01, 0.02, 0.035, 0.05, 0.07, 0.10, 0.14, 0.18, 0.22, 0.26)
WIDE_LARGE = (50, 100, 200, 350, 500, 700, 850, 1000)


def wide_ladder(map_name, n_free=None, cap=None):
    """Candidate agent counts for E1: ten points, very sparse to as dense as
    the scenario file allows."""
    if n_free is None:
        n_free = load_map(map_name).n
    if cap is None:
        cap = min(SCEN_CAP, scenario_size(map_name))
    if n_free > 6000:
        return sorted({min(cap, k) for k in WIDE_LARGE})
    fractions = WIDE_SMALL if n_free <= 1200 else WIDE_MEDIUM
    return sorted({min(cap, max(10, int(round(f * n_free)))) for f in fractions})


def breadth_matrix(maps=None, scenarios=10):
    """[(map, k, scenario), ...] for the full characterization run."""
    jobs = []
    for m in maps or MAPS:
        for k in ladder(m):
            for s in range(1, scenarios + 1):
                jobs.append((m, k, s))
    return jobs


# Calibration needs instances an optimal solver can actually close.
CALIBRATION_MAPS = ("random-32-32-20", "room-32-32-4", "empty-32-32", "maze-32-32-2",
                    "den312d", "warehouse-10-20-10-2-1")
CALIBRATION_KS = (10, 20, 30, 40, 60, 80, 120)


def calibration_matrix(maps=None, ks=None, scenarios=10):
    jobs = []
    for m in maps or CALIBRATION_MAPS:
        cap = min(SCEN_CAP, scenario_size(m))
        for k in ks or CALIBRATION_KS:
            if k > cap:
                continue
            for s in range(1, scenarios + 1):
                jobs.append((m, k, s))
    return jobs
