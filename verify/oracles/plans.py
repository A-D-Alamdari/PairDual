"""Independent readers for the two plan-file formats in `data/`.

`pairdual/primal.py::_parse` and `pairdual/optimal.py::parse_agent_paths`
already read these, and that is why these exist.  The cost-validity checks compare
`validate.plan_cost` against oracle 1; if both sides were handed the plan by the
same parser, a parsing defect would move both answers the same way and the
comparison would show nothing.

Two formats are in use, and they disagree about coordinate order -- which is
itself worth reading carefully rather than copying:

  LaCAM3 (`<map>__scen<N>__k<K>__s<S>.txt`, and the older name without `__s`)
      a header of `key=value` lines, then

          solution=
          0:(x,y),(x,y),...
          1:(x,y),(x,y),...

      one line per TIME STEP, one coordinate per agent, and the pairs are
      (column, row).  The header also carries `starts=` and `goals=` in the same
      order and the same convention, plus `soc=`, so a LaCAM3 file states its
      own instance and its own answer -- both used below as cross-checks.

  CBSH2-RTC and MAPF-LNS2 (`*_paths.txt`, `*__lns.txt`)
          Agent 0: (r,c)->(r,c)->...

      one line per AGENT, and the pairs are (row, column).  CBSH2-RTC writes a
      space after the colon and MAPF-LNS2 does not.

Everything here returns vertices as `(row, col)` tuples, matching
`verify/oracles/movingai.py`.
"""
from __future__ import annotations

import re

_PAIR = re.compile(r"\((\d+),\s*(\d+)\)")
_AGENT = re.compile(r"^Agent\s+(\d+)\s*:\s*(.*)$")


def parse_lacam(path):
    """-> dict with paths, starts, goals, reported soc, solved flag.

    Rows of the solution block are time steps; the returned `paths` are indexed
    by agent, so this transposes.  Coordinates are (x, y) = (column, row) and
    are returned as (row, col).
    """
    with open(path) as fh:
        text = fh.read()
    header = {}
    for line in text.splitlines():
        if line.startswith("solution="):
            break
        if "=" in line:
            k, _, v = line.partition("=")
            header[k.strip()] = v.strip()

    solved = header.get("solved") == "1"
    reported = int(header["soc"]) if "soc" in header else None
    starts = [(int(y), int(x)) for x, y in _PAIR.findall(header.get("starts", ""))]
    goals = [(int(y), int(x)) for x, y in _PAIR.findall(header.get("goals", ""))]

    body = text.split("solution=\n", 1)
    if len(body) < 2:
        return {"paths": None, "starts": starts, "goals": goals,
                "soc": reported, "solved": solved}
    steps = {}
    for line in body[1].splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        t, _, rest = line.partition(":")
        if not t.isdigit():
            continue
        steps[int(t)] = [(int(y), int(x)) for x, y in _PAIR.findall(rest)]
    if not steps:
        return {"paths": None, "starts": starts, "goals": goals,
                "soc": reported, "solved": solved}
    if sorted(steps) != list(range(len(steps))):
        raise ValueError(f"{path}: time steps are not 0..T")
    k = len(steps[0])
    if any(len(c) != k for c in steps.values()):
        raise ValueError(f"{path}: time steps disagree about the agent count")
    paths = [[steps[t][a] for t in range(len(steps))] for a in range(k)]
    return {"paths": paths, "starts": starts, "goals": goals,
            "soc": reported, "solved": solved}


def parse_agent_rows(path):
    """-> [[(row, col), ...]] for the `Agent i: (r,c)->...` format."""
    rows = {}
    with open(path) as fh:
        for line in fh:
            m = _AGENT.match(line.strip())
            if not m:
                continue
            rows[int(m.group(1))] = [(int(r), int(c))
                                     for r, c in _PAIR.findall(m.group(2))]
    if not rows:
        raise ValueError(f"{path}: no agent rows")
    if sorted(rows) != list(range(len(rows))):
        raise ValueError(f"{path}: agent indices are not 0..k-1")
    return [rows[a] for a in range(len(rows))]


def read_plan(path):
    """Dispatch on content, not on the file name.

    Two naming conventions exist (with and without `__s<seed>`), and
    a reader that keys on the name would silently mis-handle the 1451 files
    that use the older one.
    """
    with open(path) as fh:
        head = fh.read(4096)
    if "solution=" in head or head.startswith("agents="):
        return parse_lacam(path)
    return {"paths": parse_agent_rows(path), "starts": None, "goals": None,
            "soc": None, "solved": True}
