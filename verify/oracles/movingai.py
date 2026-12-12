"""An independent reader for MovingAI `.map` and `.scen` files.

`pairdual/bench.py` already does this, and that is exactly why this exists: an
oracle fed by the code under test inherits any defect in that code.  If
`bench.load_map` transposed a map, or `make_instance` paired the wrong start
with the wrong goal, every oracle result computed on top of it would be wrong in
the same way and no comparison would show it.

Format, from the MovingAI benchmark description:

    type octile
    height H
    width W
    map
    <H lines of W characters>

Passable characters are `.` and `G`; `@`, `O`, `T`, `S` and `W` are not.
Movement here is 4-connected, matching Section 3's "move to an adjacent vertex".

Scenario rows are tab-separated:

    bucket  map  width  height  startx  starty  goalx  goaly  optimal_length

with x the COLUMN and y the ROW -- the transposition this reader exists to get
right independently.
"""
from __future__ import annotations

import os

# Only '.' and 'G' are passable in the MAPF benchmark convention (Stern et al.
# 2019); 'S' is swamp, which is passable for pathfinding but an obstacle for
# MAPF, so only '.' and 'G' are passable, as in `pairdual/bench.py`.  No map in
# data/maps_raw contains 'S' or 'G' at all (the 33 maps use only '.', '@' and
# 'T'), so the free-cell counts match exactly on all six maps checked.
PASSABLE = set(".G")


def load_map(path):
    """-> (adj, height, width) with vertices as (row, col) tuples."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    header = {}
    idx = 0
    while idx < len(lines) and lines[idx].strip() != "map":
        parts = lines[idx].split()
        if len(parts) == 2:
            header[parts[0]] = parts[1]
        idx += 1
    idx += 1
    height = int(header["height"])
    width = int(header["width"])
    rows = lines[idx: idx + height]
    if len(rows) != height:
        raise ValueError(f"{path}: expected {height} rows, found {len(rows)}")
    free = set()
    for r, line in enumerate(rows):
        if len(line) < width:
            raise ValueError(f"{path}: row {r} is {len(line)} wide, expected {width}")
        for c in range(width):
            if line[c] in PASSABLE:
                free.add((r, c))
    adj = {}
    for (r, c) in free:
        adj[(r, c)] = [n for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                       if n in free]
    return adj, height, width


def load_scen(path):
    """-> [(start_rc, goal_rc, optimal_length)] in file order."""
    out = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 9 or parts[0] == "version":
                continue
            sx, sy, gx, gy = (int(parts[4]), int(parts[5]),
                              int(parts[6]), int(parts[7]))
            # x is the column, y is the row
            out.append(((sy, sx), (gy, gx), float(parts[8])))
    return out


def instance(adj, agents, k):
    """The first k agents of a scenario, as (starts, goals).

    Section 3 requires distinct starts and distinct goals; MovingAI scenarios
    satisfy that within a bucket, and this checks rather than assumes it.
    """
    starts = [a[0] for a in agents[:k]]
    goals = [a[1] for a in agents[:k]]
    if len(starts) < k:
        raise ValueError(f"scenario has {len(starts)} agents, need {k}")
    if len(set(starts)) != k or len(set(goals)) != k:
        raise ValueError("scenario violates the distinctness Section 3 requires")
    missing = [v for v in starts + goals if v not in adj]
    if missing:
        raise ValueError(f"{len(missing)} start/goal cells are not passable")
    return starts, goals


def default_paths(root, map_name, scen_id, family="scen-random"):
    """Map and scenario paths for a family.

    MovingAI names the DIRECTORY and the FILE INFIX after the same family, so
    both have to move together: `scen-even/<map>-even-1.scen`.  A hardcoded
    `-random-` infix would build `scen-even/<map>-random-1.scen` for
    `family="scen-even"`, which does not exist.
    """
    infix = family[5:] if family.startswith("scen-") else (family or "random")
    return (os.path.join(root, "data", "maps_raw", f"{map_name}.map"),
            os.path.join(root, "data", "scen_raw", family,
                         f"{map_name}-{infix}-{scen_id}.scen"))
