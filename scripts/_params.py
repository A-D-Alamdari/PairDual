"""The method's parameters, in one place, with the method's value beside the code's.

The "reference" column is read from the parameter sentence of Section 6
(latex/src/6-Section.tex).

Six parameters are in use: delta_t, delta_x, N_max, N_cover, w and phi.  The
four that belong to the third lower-bound component (sigma, theta, n_C and
N^C_max), which is not part of the method, are listed below, marked INERT,
because the code still accepts them and every stored row carries them.

Used by `bin/pairdual params` and by the --help text of the runners, so that
"the method's default" is written down once instead of in twenty argparse calls.
"""
from __future__ import annotations

# name, symbol, reference value, where the code puts it, code default, note
PARAMS = [
    ("dt", "delta_t", "8", "filter.candidate_pairs(dt=)", "8",
     "matches"),
    ("dx", "delta_x", "4", "filter.candidate_pairs(dx=)", "4",
     "matches"),
    ("node_limit", "N_max", "2000", "bound.compute_bound(node_limit=)",
     "2000 everywhere",
     "N_max = 2000 in every runner and in gate.py"),
    ("cover_nodes", "N_cover", "1e5 nodes",
     "cover.bnb_bound(node_limit=) via compute_bound(cover_nodes=)",
     "100000 (cover.N_COVER_DEFAULT)",
     "a NODE limit on every path; cover_time is the safety cutoff that "
     "bnb_bound documents, off by default"),
    ("theta", "theta", "INERT", "groups.select_groups(theta=)",
     "3 via compute_bound; 1 in the select_groups signature itself",
     "belongs to beta_3 (not part of the method); unreachable unless use_beta3=True"),
    ("sigma", "sigma", "INERT", "bound.compute_bound(sigma=)",
     "2 (no cluster phase) in every runner and every stored row",
     "belongs to beta_3. sigma > 2 does not trigger a cluster phase, so "
     "results are identical at sigma 2, 3 and 4"),
    ("n_groups", "n_C", "INERT", "bound.compute_bound(n_groups=)",
     "None (unbounded)",
     "belongs to beta_3 (not part of the method)"),
    ("group_node_limit", "N^C_max", "INERT",
     "bound.compute_bound(group_node_limit=)",
     "None (defaults to node_limit)",
     "belongs to beta_3 (not part of the method)"),
    ("w", "w", "10", "allocate.run(w=)", "10",
     "Equation (11) only, in pairdual/allocate.py; reached by "
     "scripts/44_allocate.py, not by any runner"),
    ("phi", "phi", "2", "allocate.run(phi=)", "2",
     "Equation (11) only, in pairdual/allocate.py; reached by "
     "scripts/44_allocate.py, not by any runner"),
]

LATEX_SOURCE = (
    "latex/src/6-Section.tex, the parameter sentence, read "
    "directly. Four parameters are INERT (they belong to beta_3, which is not "
    "part of the method)."
)


def paper_default(name):
    for row in PARAMS:
        if row[0] == name:
            return row[2]
    return None


def help_suffix(name):
    """`(reference: X)` for an argparse help string, or '' if not a method parameter."""
    v = paper_default(name)
    return f" [reference {v}, UNVERIFIED -- see bin/pairdual params]" if v else ""


def table():
    hdr = ("parameter", "symbol", "reference", "code default", "note")
    rows = [(p[0], p[1], p[2], p[4], p[5]) for p in PARAMS]
    widths = [max(len(str(r[i])) for r in (hdr, *rows)) for i in range(4)]
    out = []
    fmt = "  {:<%d}  {:<%d}  {:<%d}  {:<%d}" % tuple(widths)
    out.append(fmt.format(*hdr[:4]))
    out.append("  " + "-" * (sum(widths) + 6))
    for r in rows:
        out.append(fmt.format(*[str(x) for x in r[:4]]))
        out.append(" " * (widths[0] + 4) + "note: " + r[4])
    return "\n".join(out)

# ---------------------------------------------------------------------------
# The `code default` column above is prose.  `live_defaults()` reads the
# defaults out of the runners' own `add_argument` calls, so the answer reported
# by `pairdual params` always matches the code.

import os as _os
import re as _re

_RUNNERS = ["24_run_main.py", "26_run_ablation.py", "27_run_budget_e3.py",
            "10_run_groups.py", "20_run_breadth.py", "21_run_calibration.py",
            "29_run_eecbs.py"]
_HERE = _os.path.dirname(_os.path.abspath(__file__))

# a default may be a list literal (`default=[2, 3, 4]` in 10_run_groups.py), so
# the pattern captures a whole bracketed list rather than stopping at a comma
_ARG = _re.compile(
    r"""add_argument\(\s*["']--([a-z0-9-]+)["'][^)]*?"""
    r"""default\s*=\s*(\[[^\]]*\]|[^,)]+)""",
    _re.S)


def live_defaults(param):
    """{runner: default} for one parameter, read from the runners' argparse.

    The flag is the parameter name with underscores as hyphens.  A runner that
    does not take the flag is absent from the result rather than reported as
    None, because "does not accept it" and "accepts it as None" are different
    facts.
    """
    flag = param.replace("_", "-")
    out = {}
    for r in _RUNNERS:
        path = _os.path.join(_HERE, r)
        if not _os.path.exists(path):
            continue
        try:
            src = open(path).read()
        except OSError:
            continue
        for name, default in _ARG.findall(src):
            if name == flag:
                out[r] = default.strip()
    return out


def live_table():
    """The same table, with the code column derived instead of transcribed."""
    lines = ["  parameter         symbol   reference  "
             "code default, read from each runner's argparse",
             "  " + "-" * 92]
    for row in PARAMS:
        name, sym, ref = row[0], row[1], row[2]
        live = live_defaults(name)
        if live:
            shown = "; ".join(f"{k.split('_')[0]}={v}" for k, v in sorted(live.items()))
        else:
            shown = "(no runner takes this flag)"
        lines.append(f"  {name:<17s} {sym:<8s} {ref:<10s} {shown}")
    lines.append("")
    lines.append("  runner numbers are the script prefixes: 10 groups, 20 breadth, "
                 "21 calibration,")
    lines.append("  24 main (E2), 26 ablation (E5/E6), 27 budget (E3), 29 EECBS (E7).")
    return "\n".join(lines)
