#!/usr/bin/env python3
"""tables/*.csv -> LaTeX table BODIES the text inputs.

Only the rows between \\midrule and \\bottomrule are emitted.  The column
specification, the header row, the caption and the label stay in
the method's own .tex files, so regenerating a table never rewrites the text and never
reformats it.  Each table's body goes to
`latex/tables/tab-<name>.tex` and the text carries

    \\input{tables/tab-main}

in place of the `to be filled from results` row.

An experiment that has not run produces a single `\\multicolumn` row saying so,
carried through from `33_make_tables.py`, which writes exactly that marker into
the CSV.  A table is never omitted and never invented.

The COLUMN COUNT of each spec below must equal the method's column
specification for that table; `--check` verifies it against the .tex rather
than trusting this file, because a mismatch is a LaTeX error a reader sees
before an author does.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(ROOT, "tables")
LATEX = os.path.join(ROOT, "latex")
FIGDIR = os.path.join(LATEX, "tables")   # generated table bodies, not figures
TEXDIR = os.path.join(LATEX, "src")


def num(x, nd=0):
    """A number for a table cell, keeping a half that the artifact holds.

    Rounding with `int(round(v))` would discard it (`tables/longbudget.csv`
    carries 10388.5).  A median over an even population lands on a half whenever
    the two middle values differ by an odd amount, and the producer that writes
    these files keeps it for exactly that reason; the formatter keeps it too.
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "--"
    if nd == 0:
        if abs(abs(v) - int(abs(v)) - 0.5) < 1e-9:
            whole = int(abs(v))
            return ("-" if v < 0 else "") + f"{whole:,}".replace(",", "\\,") + ".5"
        return f"{int(round(v)):,}".replace(",", "\\,")
    return f"{v:.{nd}f}"


def iqr(r, key, nd=4):
    """median with its interquartile range, the form Section 6 promises."""
    m = r.get(key)
    lo, hi = r.get(key + "_q1"), r.get(key + "_q3")
    if m in (None, ""):
        return "--"
    s = num(m, nd)
    if lo not in (None, "") and hi not in (None, ""):
        s += f" \\tiny{{[{num(lo, nd)}, {num(hi, nd)}]}}"
    return s


def _mb(x):
    """bytes -> MB, or None so the column prints -- rather than 0.00"""
    try:
        return float(x) / 1e6
    except (TypeError, ValueError):
        return None


def texesc(s):
    return (str(s).replace("_", "\\_").replace("&", "\\&")
            .replace("%", "\\%").replace("#", "\\#"))


# THE RUNNER'S NAMES ARE NOT THE LATEX'S NOTATION.  The ablation CSV carries
# the identifiers the code uses -- `beta_1`, `N_max=2000`, `dt=8, dx=4`,
# `node_limit`, `primal_budget` -- and `texesc` passed them through, so Table 5
# printed `beta_1 alone (pairwise cover)` in a document that writes $\beta_1$
# everywhere else, and the escaped underscores made the column wide enough to
# push the table 137pt past the margin.  The mapping is presentational and
# belongs here rather than in the runner, whose column values are data.
NOTATION = [
    (re.compile(r"\bbeta_1\b"), r"$\\beta_1$"),
    (re.compile(r"\bbeta_2\b"), r"$\\beta_2$"),
    (re.compile(r"\bN_max\s*=\s*(\d+)"), r"$N_{\\max}{=}\1$"),
    (re.compile(r"\bdt\s*=\s*(\d+)\s*,\s*dx\s*=\s*(\d+)"),
     r"$\\delta_t{=}\1,\\,\\delta_x{=}\2$"),
    (re.compile(r"\bnode_limit\b"), "node limit"),
    (re.compile(r"\bprimal_budget\b"), "primal budget"),
    (re.compile(r"\bbranch and bound alone\b"), "branch-and-bound alone"),
]


def notate(s):
    """A runner's setting or group name, in the method's own notation."""
    out = str(s)
    for pat, rep in NOTATION:
        out = pat.sub(rep, out)
    # escape only what the mapping did not already turn into maths
    parts, esc = re.split(r"(\$[^$]*\$)", out), []
    for i, part in enumerate(parts):
        esc.append(part if i % 2 else texesc(part))
    return "".join(esc)


SPECS = {
    "instances": {
        "label": "tab:instances",
        "cols": [
            # full names here: this table is where a reader resolves the short
            # form used by every other table
            ("Map", lambda r: "\\texttt{" + texesc(r["map"]) + "}"),
            ("$k$", lambda r: r["k"]),
            # density is the variable that explains where a planner stops:
            # maze-32-32-2 at 50 % is the one configuration on which neither
            # solver produces a plan, while three other maps at the same
            # density are solved on every scenario.
            ("density", lambda r: (f"{float(r['density']):.0%}".replace("%", "\\%")
                                   if r.get("density") else "")),
            ("$c(b)$ range", lambda r: f"{num(r.get('congestion_min'), 3)}--"
                                       f"{num(r.get('congestion_max'), 3)}"),
            # NOT "instances": this is how many E1 probe instances the
            # congestion estimate rests on, which is 1 on maze k=333 and 2 or 3
            # elsewhere.  The campaign itself runs ten scenarios and ten seeds
            # on every configuration.
            ("$n_{\\mathrm{E1}}$", lambda r: num(r.get("e1_instances"))),
        ],
    },
    "main": {
        "label": "tab:main",
        "group_first": True,
        # Section 6 states delta_t=8, delta_x=4, N_max=2000 for every row of
        # this table.  If main.csv ever holds two node limits the caption is
        # false and the medians are pooled across populations; refuse instead.
        "single": "node_limit",
        "cols": [
            ("Map", lambda r: shortmap(r["map"])),
            ("$k$", lambda r: r["k"]),
            ("$c(b)$", lambda r: num(r.get("c"), 3)),
            ("$\\mathrm{SIC}$", lambda r: num(r.get("SIC"))),
            ("$L-\\mathrm{SIC}$", lambda r: num(r.get("L_minus_SIC"))),
            ("$U-\\mathrm{SIC}$", lambda r: num(r.get("U_minus_SIC"))),
            ("$\\widehat{\\rho}(b)$", lambda r: iqr(r, "rho_hat", 3)),
            ("ceiling", lambda r: num(r.get("ceiling"), 3)),
            # Section 6 promises "the numbers of candidate and evaluated pairs"
            # and "the fraction of evaluations that reach the node limit".
            # Both appear in the generated tables, and the second is
            # load-bearing: the ceiling of Section 6 is valid only where every
            # candidate was evaluated, so a reader has to be able to see how
            # often the node limit stopped that.
            # Three candidate columns are omitted because they are constant:
            # `pairs` as "n/m" has n == m on all thirty rows (every candidate
            # is evaluated), `$N$-lim` is "0\%" on all thirty, and `compl.` is
            # "1.00/1.00" on twenty-nine rows and "1.00/0.00" on the row the
            # prose names.  A constant column is stated in the caption instead.
            ("pairs", lambda r: num(r.get("n_candidate_pairs"))),
            ("dual s", lambda r: num(r.get("seconds_dual"), 1)),
        ],
    },
    "calibration": {
        "label": "tab:calibration",
        # N_max is NOT a column: it is 2000 on every row of this population and
        # a column repeating one value 42 times is waste.  It goes in the
        # caption instead -- and `assert_single_population` below refuses to
        # emit at all if the CSV holds more than one node limit, so the
        # caption cannot quietly become false.
        "single": "node_limit",
        "cols": [
            ("Map", lambda r: shortmap(r["map"])),
            ("$k$", lambda r: r["k"]),
            ("$\\widehat{\\rho}(b)$", lambda r: num(r.get("rho_hat"), 3)),
            ("$\\rho(b)$", lambda r: num(r.get("rho"), 3)),
            ("excl.", lambda r: num(r.get("n_excluded_D0"))),
        ],
    },
    "baselines": {
        "label": "tab:baselines",
        "group_first": True,
        "cols": [
            ("Map", lambda r: shortmap(r["map"])),
            ("$k$", lambda r: r["k"]),
            ("EECBS", lambda r: num(r.get("eecbs_lb"))),
            # No BCP column.  BCP's root bound IS measured (results/
            # bcp_probe.csv), but a row here averages over scenarios and the
            # scenarios of one configuration have different SIC, so pooling it
            # would report a mean of incommensurable numbers.  Section 6
            # reports it per instance instead.
            ("this paper", lambda r: num(r.get("this_paper_L"))),
        ],
    },
    # ---- appendix tables ----
    "filtercurve": {
        "label": "tab:filtercurve",
        "cols": [
            ("$\\delta_t,\\delta_x$", lambda r: notate(r.get("setting", ""))),
            ("default", lambda r: "$\\dagger$" if r.get("is_default") == "yes" else ""),
            ("admitted", lambda r: num(r.get("n_candidate_pairs"))),
            ("carry weight", lambda r: num(r.get("n_positive_delta"))),
            ("$L-\\mathrm{SIC}$", lambda r: iqr(r, "L_minus_SIC", 1)),
        ],
    },
    "longbudget": {
        "label": "tab:longbudget",
        "cols": [
            ("Map", lambda r: shortmap(r.get("map", r.get("group", "")))),
            ("$k$", lambda r: num(r.get("k"))),
            ("budget", lambda r: notate(r.get("setting", ""))),
            ("$U-\\mathrm{SIC}$", lambda r: num(r.get("U_minus_SIC"))),
            ("$\\widehat{\\rho}(b)$", lambda r: num(r.get("rho_hat"), 3)),
            ("$\\gamma$", lambda r: num(r.get("gamma"), 4)),
        ],
    },
    "binding": {
        "label": "tab:binding",
        "cols": [
            ("band", lambda r: texesc(r.get("band", ""))),
            ("$n$", lambda r: num(r.get("n"))),
            ("cover", lambda r: num(r.get("cover"))),
            ("$\\beta_2$", lambda r: num(r.get("beta2"))),
            ("tied", lambda r: num(r.get("tied"))),
        ],
    },
    "dualcost": {
        "label": "tab:dualcost",
        "cols": [
            ("Map", lambda r: shortmap(r.get("map", ""))),
            ("$|V|$", lambda r: num(r.get("n_free"))),
            ("$k$", lambda r: r.get("k", "")),
            ("dual s", lambda r: num(r.get("seconds_dual"), 1)),
            ("diagrams s", lambda r: num(r.get("seconds_mdd"), 2)),
            ("diagrams MB", lambda r: num(_mb(r.get("mdd_bytes")), 2)),
        ],
    },
    "ablation": {
        "label": "tab:ablation",
        "cols": [
            ("Group", lambda r: notate(r.get("group", ""))),
            # the default setting is marked rather than given its own column,
            # so that "each setting against the default" is readable in four
            # columns without dropping the comparison
            ("Setting", lambda r: (notate(r.get("setting", "")) +
                                   ("~$\\dagger$" if r.get("is_default") == "yes"
                                    else ""))),
            ("$L-\\mathrm{SIC}$", lambda r: iqr(r, "L_minus_SIC", 1)),
            ("$\\widehat{\\rho}(b)$", lambda r: iqr(r, "rho_hat", 3)),
        ],
    },

    # Section 6's factorization of rho_hat.  Generated from
    # `tables/factorization.csv`; it reproduces that CSV at three decimals on
    # all 30 rows.
    #
    # THE TWO FACTORS ARE NOT INTERCHANGEABLE AND THE COLUMN ORDER SAYS SO.
    # `q_pair` contains U, a plan cost; `eta_cover` does not.  They sit either
    # side of `rho_hat`, which is their product, so a reader can check the
    # identity across a row -- and `33_make_tables.py` asserts it per instance
    # before any median is taken.  There is deliberately no combined column.
    "factorization": {
        "label": "tab:factorization",
        "cols": [
            ("Map", lambda r: shortmap(r.get("map", ""))),
            ("$k$", lambda r: r.get("k", "")),
            ("$c(b)$", lambda r: num(r.get("c"), 3)),
            ("$\\widehat{\\rho}(b)$", lambda r: num(r.get("rho_hat"), 3)),
            ("$q_{\\mathrm{pair}}$", lambda r: num(r.get("q_pair"), 3)),
            ("$\\eta_{\\mathrm{cover}}$", lambda r: num(r.get("eta_cover"), 3)),
            ("$|F|/k$", lambda r: num(r.get("F_per_k"), 3)),
        ],
    },
}


def campaign_maps():
    """The maps the campaign actually runs, from the one place that defines them.

    `tables/instances.csv` is written by E1, which measures ELEVEN maps to
    choose the agent counts.  The campaign runs six.  The filter keeps Table 1
    to those six."""
    p = os.path.join(ROOT, "results", "e2-jobset.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p)).get("maps")


def rows(p, filter_maps=None):
    if not os.path.exists(p):
        return []
    with open(p, newline="") as fh:
        rs = list(csv.DictReader(fh))
    if filter_maps is not None:
        rs = [r for r in rs if r.get("map") in filter_maps]
    return rs



# The benchmark's names are long enough to overflow a single-column table --
# `warehouse-10-20-10-2-1` alone is 22 characters.  Table 1 lists every map in
# full and is the reference; every other table uses the leading component,
# which is unique across the six.  Full-width tables are avoided because a table*
# can only be placed at the top of a page.
_SHORT = {"warehouse-10-20-10-2-1": "warehouse", "maze-32-32-2": "maze",
          "room-32-32-4": "room", "random-32-32-20": "random",
          "empty-32-32": "empty", "den312d": "den312d"}


def shortmap(name):
    return "\\texttt{" + texesc(_SHORT.get(name, name)) + "}"


def _marker(r):
    vals = list(r.values())
    first = vals[0] or ""
    note = r.get("note") or ""
    for s in (first, note):
        if "has not run" in s or "did not run" in s:
            return s
    # STRUCTURAL, not by phrase.  `write()` emits a marker row as
    # {cols[0]: note} with every other column empty, so that shape IS the
    # marker, so a note is
    # recognized by its shape and not by matching fixed phrases.
    rest = [v for v in vals[1:] if (v or "").strip()]
    if first.strip() and not rest and len(first.split()) >= 3:
        return first
    return None


def not_run(rs):
    """The did-not-run marker, if EVERY row carries one.

    `33_make_tables` writes it into the first cell for a table with one group
    and into `note` for a table with several -- the ablation CSV carries five
    such rows, one per group.  Testing only the single-row case emitted an
    EMPTY table body for that file, which must never happen: a
    float with no data must say so, not disappear.
    """
    if not rs:
        return None
    marks = [_marker(r) for r in rs]
    if all(marks):
        return marks[0]
    return None


def assert_single_population(name, spec, rs):
    """A table whose caption names a parameter must come from one value of it."""
    key = spec.get("single")
    if not key or not rs:
        return
    vals = sorted({(r.get(key) or "") for r in rs}) 
    vals = [v for v in vals if v != ""]
    if len(vals) > 1:
        raise SystemExit(
            f"{name}.csv holds {key} in {vals}: two populations in one table. "
            f"Refusing to emit. Rebuild the CSV from a single population.")


def emit(name, spec):
    rs = rows(os.path.join(TABLES, name + ".csv"),
              campaign_maps() if name == "instances" else None)
    assert_single_population(name, spec, rs)
    n = len(spec["cols"])
    lines = [f"% generated by scripts/35_make_latex.py from tables/{name}.csv",
             f"% {n} columns; the header and column spec live in the .tex"]
    marker = not_run(rs)
    if not rs:
        lines.append("\\multicolumn{%d}{@{}p{\\dimexpr\\linewidth-4\\tabcolsep}@{}}{\\emph{no "
                     "artifact for this table}}\\\\"
                     % n)
    elif marker:
        # p{\linewidth} rather than c: these markers are sentences, and a
        # centered \multicolumn cannot wrap, and these rows have to fit in the column.
        lines.append("\\multicolumn{%d}{@{}p{\\dimexpr\\linewidth-4\\tabcolsep}@{}}{\\emph{%s}}\\\\"
                     % (n, texesc(marker)))
    else:
        # THE MAP NAME REPEATS ONCE PER ROW AND IS THE SAME DOWN EACH GROUP.
        # Blanking the repeats is ordinary table typography and removes about
        # 350 characters across Tables 2 and 4 -- which, at the venue's
        # character limit, is not a cosmetic amount.  Only the leading column
        # is grouped, and only when the spec asks for it.
        prev = None
        for r in rs:
            if r.get("note") and "has not run" in r["note"]:
                continue
            cells = [fn(r) for _, fn in spec["cols"]]
            if spec.get("group_first") and cells[0] == prev:
                cells[0] = ""
            else:
                prev = cells[0]
            lines.append(" & ".join(cells) + " \\\\")
    out = os.path.join(FIGDIR, f"tab-{name}.tex")
    os.makedirs(FIGDIR, exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    return out, len(lines) - 2, n


def _paper_source():
    """Every .tex the two PDFs actually input, concatenated.

    Two points matter.  `src/review.tex`, if present, is not part of either
    PDF and is skipped.  SUPPLEMENTARY.tex sits beside `src/`, not inside it,
    and it carries some of the tables below, so the check reads it as well as
    `src/`.
    """
    src = ""
    for fn in sorted(os.listdir(TEXDIR)):
        if fn.endswith(".tex") and fn != "review.tex":
            src += open(os.path.join(TEXDIR, fn), errors="replace").read()
    for fn in ("MAIN.tex", "SUPPLEMENTARY.tex"):
        path = os.path.join(LATEX, fn)
        if os.path.isfile(path):
            src += open(path, errors="replace").read()
    return src


def check_columns():
    """The method's own column count for each label, read from the .tex.

    A table the text does not include is reported but is not an error.  The
    main text deliberately omits several aggregate
    tables, and the body files are still written so that the artifact can
    regenerate them; only a table that IS included with the wrong number of
    columns breaks the build.
    """
    src = _paper_source()
    bad = 0
    absent = []
    for name, spec in SPECS.items():
        lab = spec["label"]
        # Key the check on the body file the text INPUTS, not on a label.
        # The supplement inserts some of these
        # tables with no \label at all, so a label-driven check would report
        # them as missing.
        i = src.find("tables/tab-" + name + ".tex")
        if i < 0:
            absent.append(lab)
            continue
        # the column spec contains @{} groups, so [^}]* stops inside the
        # first one and reports zero columns.  Match one level of braces.
        # The tabular OPENS before the body is inserted, so look backward.
        ms = list(re.finditer(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}",
                              src[max(0, i - 1200):i]))
        if not ms:
            print(f"  {lab}: no tabular around tables/tab-{name}.tex")
            bad += 1
            continue
        m = ms[-1]
        colspec = re.sub(r"@\{[^}]*\}", "", m.group(1))
        got = len(re.findall(r"[lcrp]", colspec))
        want = len(spec["cols"])
        ok = got == want
        print(f"  {lab:18s} document {got} columns, emitter {want}  "
              f"{'ok' if ok else 'MISMATCH'}")
        bad += (not ok)
    if absent:
        print("  not included in either PDF (body still written): "
              + ", ".join(absent))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="only compare column counts against the .tex")
    a = ap.parse_args()
    print("35_make_latex: column counts against the text")
    bad = check_columns()
    if a.check:
        return 1 if bad else 0
    print("\nbodies written:")
    for name, spec in SPECS.items():
        out, nrows, ncols = emit(name, spec)
        print(f"  {os.path.relpath(out, ROOT):48s} {nrows:4d} rows x {ncols} cols")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
