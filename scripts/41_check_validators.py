#!/usr/bin/env python3
"""Fail if a validator exists that nothing runs.

`tests/test_mdd.py` defines `v_soundness`, `v_correctness`,
`v_admissibility` and `v_consistency`.  A validator that no collected test calls
runs only when someone types the filename by hand, so it silently stops
guarding anything.

The rule enforced here:

    every module-level function in tests/ named `v_*` or `test_*` must be
    reachable from a test that pytest actually collects.

A `test_*` function is reachable if pytest collected it.  A `v_*` validator is
reachable if some collected `test_*` function in the same module calls it,
directly or through another function in that module.  `main()` does not count:
it is the hand-run entry point, and a hand-run entry point is not run
by the suite.

Exit 0 when every validator is reachable, 1 otherwise.  No arguments.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")

VALIDATOR_PREFIXES = ("v_", "test_")


def module_functions(path):
    """{name: set of names it calls} for every module-level def in `path`."""
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)
    funcs = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    f = sub.func
                    if isinstance(f, ast.Name):
                        calls.add(f.id)
                    elif isinstance(f, ast.Attribute):
                        calls.add(f.attr)
            funcs[node.name] = calls
    return funcs


def reachable_from(seeds, funcs):
    """Everything the seed functions call, transitively, inside this module."""
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        name = stack.pop()
        for callee in funcs.get(name, ()):
            if callee not in seen:
                seen.add(callee)
                stack.append(callee)
    return seen


def collected_node_ids():
    """What pytest actually collects, as {module basename: {function names}}."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", TESTS, "--collect-only", "-q",
         "-p", "no:cacheprovider"],
        capture_output=True, text=True, cwd=ROOT,
    )
    out = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if "::" not in line:
            continue
        mod, _, rest = line.partition("::")
        fn = rest.split("[", 1)[0]
        out.setdefault(os.path.basename(mod), set()).add(fn)
    return out, proc


def main():
    if not os.path.isdir(TESTS):
        print(f"  no tests directory at {TESTS}")
        return 1

    collected, proc = collected_node_ids()
    if proc.returncode not in (0, 5):  # 5 = no tests collected
        print("  pytest --collect-only failed:")
        print("   ", (proc.stdout + proc.stderr).strip()[-600:].replace("\n", "\n    "))
        return 1

    problems = []
    total_validators = 0
    for fn in sorted(os.listdir(TESTS)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        path = os.path.join(TESTS, fn)
        funcs = module_functions(path)
        here = collected.get(fn, set())
        live = reachable_from(here, funcs)
        for name in sorted(funcs):
            if not name.startswith(VALIDATOR_PREFIXES):
                continue
            total_validators += 1
            if name.startswith("test_"):
                if name not in here:
                    problems.append(
                        f"{fn}::{name} matches the test naming convention but "
                        f"pytest did not collect it"
                    )
            elif name not in live:
                problems.append(
                    f"{fn}::{name} is a validator that no collected test "
                    f"reaches (collected here: "
                    f"{', '.join(sorted(here)) or 'nothing'})"
                )

    n_collected = sum(len(v) for v in collected.values())
    if problems:
        print(f"  UNCOLLECTED VALIDATORS: {len(problems)} of {total_validators} "
              f"({n_collected} tests collected)")
        for p in problems:
            print(f"    {p}")
        return 1
    print(f"  all {total_validators} validators in tests/ are reachable from "
          f"the {n_collected} tests pytest collects")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
