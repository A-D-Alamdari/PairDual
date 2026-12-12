#!/usr/bin/env python3
"""Check that every table's column specification matches its generated body.

A tabular whose preamble declares five columns and whose generated body writes
six fields does not warn: XeTeX raises an error, writes a plausible page count
into the log, and produces no PDF at all.  This happens when a generator gains a column and the
hand-written preamble does not.  The
header row and the body come from different files, so nothing else compares
them.

    python3 verify/table_shapes.py
"""
from __future__ import annotations

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LATEX = os.path.join(ROOT, "latex")
FIGURES = os.path.join(LATEX, "figures")
# Generated table bodies are tables, not figures, and live beside them.
TABLES = os.path.join(LATEX, "tables")

FILES = ["MAIN.tex", "SUPPLEMENTARY.tex"] + [
    f"src/{i}-Section.tex" for i in range(1, 8)]

BEGIN = re.compile(r"\\begin\{tabular\}\{")
END = "\\end{tabular}"
INCLUDE = re.compile(r"\\csname @@input\\endcsname\s+figures/([\w.-]+)")
# A table body written into the text itself still has a generator behind it.
# The marker names that generator's output so this check can compare them: a
# regenerated table that no longer matches the printed one is a silent drift
# that nothing else would catch once the include is gone.
INLINED = re.compile(r"%\s*rows of tables/([\w.-]+), inlined")


# A booktabs command, matched as a command: a table LABEL may contain the
# word "rule", and a substring test silently drops that row from the check.
RULECMD = re.compile(r"^\\(?:top|mid|bottom|cmid)rule\b|^\\addlinespace\b")


def tabulars(text):
    """(column spec, body) for each tabular; the spec itself contains braces.

    A column spec is written `{@{}llrrr@{}}`, so a regex that stops at the
    first closing brace reads it as `@{` and reports zero columns for every
    table in the text.  The braces are matched by depth instead.
    """
    for m in BEGIN.finditer(text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        spec = text[m.end():i - 1]
        stop = text.find(END, i)
        if stop != -1:
            yield spec, text[i:stop]


def declared(spec):
    """Number of columns a tabular preamble declares."""
    spec = re.sub(r"@\{[^}]*\}", "", spec)
    spec = re.sub(r"[pmb]\{[^}]*\}", "c", spec)
    spec = re.sub(r"[|\s]", "", spec)
    return sum(1 for ch in spec if ch in "lcrX")


def fields(line):
    """Number of cells in one generated row."""
    line = line.strip()
    if line.endswith("\\\\"):
        line = line[:-2]
    depth, cells = 0, 1
    for ch in line:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "&" and depth == 0:
            cells += 1
    return cells


def main():
    problems, checked = [], 0
    for name in FILES:
        path = os.path.join(LATEX, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        for spec, body in tabulars(text):
            n = declared(spec)
            for row in body.split("\n"):
                if "\\\\" in row and "&" in row and not RULECMD.match(row.strip()):
                    got = fields(row)
                    checked += 1
                    if got != n:
                        problems.append(
                            (name, "header row", n, got, row.strip()[:70]))
                    break
            for marker in INLINED.finditer(body):
                include = marker.group(1)
                generated = os.path.join(TABLES, include)
                rest = body[marker.end():]
                stop = INLINED.search(rest)
                lines = (rest[:stop.start()] if stop else rest).split("\n")
                block = [r.strip() for r in lines
                         if r.strip() and not r.lstrip().startswith("%")
                         and not RULECMD.match(r.strip())]
                for row in lines:  # some generators state their own width
                    stated = re.match(r"%\s*(\d+) columns", row.strip())
                    if stated:
                        checked += 1
                        if int(stated.group(1)) != n:
                            problems.append(
                                (name, include, n, int(stated.group(1)),
                                 row.strip()[:70]))
                for i, row in enumerate(block, 1):
                    got = fields(row)
                    checked += 1
                    if got != n:
                        problems.append(
                            (name, f"{include} inlined:{i}", n, got, row[:70]))
                if not os.path.exists(generated):
                    problems.append((name, include, n, 0, "file is missing"))
                    continue
                with open(generated, encoding="utf-8") as fh:
                    want = [r.strip() for r in fh if r.strip()
                            and not r.lstrip().startswith("%")]
                if block != want:
                    for i, (a, b) in enumerate(
                            zip(block + [""] * len(want),
                                want + [""] * len(block)), 1):
                        if a != b:
                            problems.append(
                                (name, f"{include} inlined:{i}", n, n,
                                 f"printed {a[:34]!r} generated {b[:34]!r}"))
                    checked += 1

            for include in INCLUDE.findall(body):
                generated = os.path.join(FIGURES, include)
                if not os.path.exists(generated):
                    problems.append((name, include, n, 0, "file is missing"))
                    continue
                with open(generated, encoding="utf-8") as fh:
                    for i, row in enumerate(fh, 1):
                        if not row.strip():
                            continue
                        if row.lstrip().startswith("%"):
                            # some generators state their own width; use it
                            stated = re.match(r"%\s*(\d+) columns", row.strip())
                            if stated and int(stated.group(1)) != n:
                                problems.append(
                                    (name, f"{include}:{i}", n,
                                     int(stated.group(1)), row.strip()[:70]))
                                checked += 1
                            continue
                        got = fields(row)
                        checked += 1
                        if got != n:
                            problems.append(
                                (name, f"{include}:{i}", n, got,
                                 row.strip()[:70]))

    for name, where, want, got, row in problems:
        if want == got:  # an inlined row that no longer matches its generator
            print(f"  {name}  {where}: printed body differs from its generator")
        else:
            print(f"  {name}  {where}: preamble declares {want} columns, "
                  f"row has {got}")
        print(f"      {row}")
    print(f"\nchecked {checked} table rows; SHAPE MISMATCHES: {len(problems)}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
