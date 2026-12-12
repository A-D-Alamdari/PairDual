#!/usr/bin/env python3
"""Every wrapper failure path, forced with a fake solver and OBSERVED.

Each case is observed one at a time and the row recorded.  Each case replaces the module's
binary constant with a shell script that fails in exactly one way, runs the
wrapper on a real smoke instance, and records what came back -- including what
`scripts/_harness.guarded` would turn it into, since that is what reaches a CSV.

Run: python3 verify/io_failure_paths.py
Writes verify/logs/06/failure-paths.{txt,json}.  No campaign, no solver.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pairdual import eecbs, optimal, primal                        # noqa: E402
from pairdual.bench import load_map, load_scen, make_instance      # noqa: E402

MAP, SCEN, K = "random-32-32-20", 1, 10


def _script(dirpath, name, body):
    p = os.path.join(dirpath, name)
    with open(p, "w") as fh:
        fh.write("#!/usr/bin/env bash\n" + body + "\n")
    os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return p


def _outfile(argv_flag, body_before="", body_after=""):
    """A fake solver that finds its own output path from the command line."""
    return (
        'out=""\n'
        'prev=""\n'
        'for a in "$@"; do\n'
        f'  if [ "$prev" = "{argv_flag}" ]; then out="$a"; fi\n'
        '  prev="$a"\n'
        'done\n'
        + body_before +
        'if [ -n "$out" ]; then\n'
        + body_after +
        'fi\n'
    )


def observe(label, fn, expect_ok=False):
    """Run fn(), record what came back or what it raised, and what guarded() makes of it."""
    from scripts._harness import guarded
    rec = {"case": label}
    try:
        rec["returned"] = repr(fn())
        rec["raised"] = None
    except BaseException as exc:                       # noqa: BLE001
        rec["returned"] = None
        rec["raised"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    row = guarded(lambda _j: {"value": fn()}, {}, timeout=0)
    rec["harness_status"] = row.get("status")
    rec["harness_error"] = (row.get("error") or "")[:110]
    # "Silent" means the failure left no trace a reader of the row could see:
    # it neither raised, nor produced an error status, nor put anything in the
    # returned detail.  A solver that fails and SAYS SO in `primal_note` is
    # recorded, not silent -- that distinction is the whole gate.
    trace = ""
    if rec["returned"]:
        r = rec["returned"]
        trace = "_error" if "_error" in r else ""
    # `expect_ok` marks a case whose correct outcome IS a clean return -- the
    # column-insertion case, where the point is that the by-name parse survives
    # it.  Counting that as a silent failure would invert the finding.
    rec["silent"] = (not expect_ok
                     and rec["raised"] is None
                     and rec["harness_status"] == "ok"
                     and not trace)
    rec["recorded_in_row"] = bool(trace)
    return rec


def main():
    grid = load_map(MAP)
    starts, goals = make_instance(grid, load_scen(MAP, SCEN), K)
    out = []
    tmp = tempfile.mkdtemp(prefix="pd-failpaths-")
    plans = os.path.join(tmp, "plans")
    os.makedirs(plans, exist_ok=True)

    def lacam(**kw):
        return primal.solve(grid, MAP, SCEN, K, starts, goals,
                            time_limit=1.0, out_dir=plans, **kw)

    saved = (primal.BIN, primal.LNS_BIN, optimal.BIN, eecbs.BIN)
    try:
        # ---------------------------------------------------- LaCAM3 (primal.solve)
        primal.BIN = os.path.join(tmp, "does-not-exist")
        out.append(observe("LaCAM3: binary absent", lambda: lacam()))

        primal.BIN = _script(tmp, "exit7", 'echo "boom" >&2\nexit 7')
        out.append(observe("LaCAM3: binary exits non-zero", lambda: lacam()))

        primal.BIN = _script(tmp, "nofile", 'exit 0')
        out.append(observe("LaCAM3: exits 0, writes no output", lambda: lacam()))

        # the same, but a STALE file from a previous run is sitting at the path
        stale = os.path.join(plans, f"{MAP}__scen{SCEN}__k{K}__s0.txt")
        with open(stale, "w") as fh:
            fh.write("solved=1\nsoc=999999\nsolution=\n0:" +
                     ",".join(f"({c},{r})" for r, c in
                              [tuple(int(x) for x in divmod(int(v), grid.width))
                               for v in starts]) + "\n")
        out.append(observe("LaCAM3: writes nothing, STALE output present",
                           lambda: lacam()))
        # `solve` removes the stale file itself; the
        # cleanup has to tolerate that.
        if os.path.exists(stale):
            os.remove(stale)

        primal.BIN = _script(tmp, "solved0", _outfile(
            "-o", body_after='  printf "solved=0\\nsoc=0\\n" > "$out"\n'))
        out.append(observe("LaCAM3: solved=0", lambda: lacam()))

        primal.BIN = _script(tmp, "trunc", _outfile(
            "-o", body_after='  printf "solved=1\\nsoc=100\\nsolution=\\n0:(1,1)\\n" > "$out"\n'))
        out.append(observe("LaCAM3: output truncated (1 agent, 1 step)",
                           lambda: lacam()))

        # a syntactically fine plan whose agents collide
        cells = [(int(v) // grid.width, int(v) % grid.width) for v in starts]
        same = cells[0]
        line0 = ",".join(f"({c},{r})" for r, c in cells)
        line1 = ",".join(f"({same[1]},{same[0]})" for _ in cells)
        primal.BIN = _script(tmp, "conflict", _outfile(
            "-o", body_after=f'  printf "solved=1\\nsoc=1\\nsolution=\\n'
                             f'0:{line0}\\n1:{line1}\\n" > "$out"\n'))
        out.append(observe("LaCAM3: plan with every agent on one cell",
                           lambda: lacam()))

        primal.BIN = _script(tmp, "hang", 'sleep 600')
        out.append(observe("LaCAM3: hangs past the subprocess timeout",
                           lambda: lacam()))

        # ---------------------------------------------------- primal.best
        primal.BIN = os.path.join(tmp, "does-not-exist")
        primal.LNS_BIN = os.path.join(tmp, "also-missing")
        out.append(observe(
            "primal.best: BOTH binaries absent",
            lambda: primal.best(grid, MAP, SCEN, K, starts, goals,
                                lacam_time=1.0, lns_time=1.0)))
        primal.LNS_BIN = saved[1]
        out.append(observe(
            "primal.best: LaCAM3 absent, LNS present",
            lambda: primal.best(grid, MAP, SCEN, K, starts, goals,
                                lacam_time=1.0, lns_time=1.0)))
        primal.BIN, primal.LNS_BIN = saved[0], saved[1]

        # ---------------------------------------------------- CBSH2-RTC (optimal.solve)
        opt_dir = os.path.join(tmp, "opt")
        os.makedirs(opt_dir, exist_ok=True)

        def cbs(**kw):
            return optimal.solve(grid, MAP, SCEN, K, starts, goals,
                                 time_limit=1.0, out_dir=opt_dir, **kw)

        optimal.BIN = os.path.join(tmp, "does-not-exist")
        out.append(observe("CBSH2-RTC: binary absent", lambda: cbs()))

        optimal.BIN = _script(tmp, "cbs_exit9", 'echo bad >&2\nexit 9')
        out.append(observe("CBSH2-RTC: binary exits non-zero", lambda: cbs()))

        HDR = ("runtime,#high-level expanded,#high-level generated,"
               "#low-level expanded,#low-level generated,solution cost,"
               "min f value,root g value,root f value")
        ROW = "0.01,1,3,10,20,665,665,665,665"
        optimal.BIN = _script(tmp, "cbs_renamed", _outfile(
            "-o", body_after=f'  printf "{HDR.replace("solution cost","total cost")}'
                             f'\\n{ROW}\\n" > "$out"\n'))
        out.append(observe("CBSH2-RTC: 'solution cost' column renamed",
                           lambda: cbs()))

        # A column inserted before index 5, WITH a genuine plan beside it, so the
        # effect measured is the parse and not the missing plan.  The plan comes
        # from one real CBSH2-RTC run; without it the case degenerates into
        # "solver did not close" and proves nothing about the parser.
        optimal.BIN = saved[2]
        real = cbs()
        genuine_plan = os.path.join(
            opt_dir, f"{MAP}__scen{SCEN}__k{K}_paths.txt")
        have_plan = os.path.exists(genuine_plan)
        if have_plan:
            keep = os.path.join(tmp, "genuine_paths.txt")
            shutil.copy(genuine_plan, keep)
            reordered = ("runtime,#high-level expanded,inserted-metric,"
                         "#high-level generated,#low-level expanded,"
                         "#low-level generated,solution cost,min f value,"
                         "root g value,root f value")
            ROW2 = f"0.01,1,999,3,10,20,{real[0]},{real[1]},{real[1]},{real[1]}"
            optimal.BIN = _script(tmp, "cbs_reordered", _outfile(
                "-o",
                body_after=(f'  printf "{reordered}\\n{ROW2}\\n" > "$out"\n'
                            f'  cp "{keep}" "${{out%.csv}}_paths.txt"\n')))
            rec = observe("CBSH2-RTC: a column inserted before index 5",
                          lambda: cbs(), expect_ok=True)
            rec["note"] = (f"real run returned cost={real[0]} lb={real[1]}; "
                           f"the parse must survive the insertion")
            out.append(rec)
        else:
            out.append({"case": "CBSH2-RTC: a column inserted before index 5",
                        "returned": None, "raised": None,
                        "harness_status": "not-run",
                        "harness_error": "no genuine plan available",
                        "silent": False, "recorded_in_row": False})

        optimal.BIN = _script(tmp, "cbs_nocsv", 'exit 0')
        out.append(observe("CBSH2-RTC: exits 0, writes no CSV and no plan",
                           lambda: cbs()))

        optimal.BIN = _script(tmp, "cbs_hang", 'sleep 600')
        out.append(observe("CBSH2-RTC: hangs past the subprocess timeout",
                           lambda: cbs()))
        optimal.BIN = saved[2]

        # ---------------------------------------------------- EECBS
        ee_dir = os.path.join(tmp, "eecbs")
        os.makedirs(ee_dir, exist_ok=True)

        def ee(**kw):
            return eecbs.lower_bound(MAP, SCEN, K, time_limit=1.0,
                                     out_dir=ee_dir, **kw)

        eecbs.BIN = os.path.join(tmp, "does-not-exist")
        out.append(observe("EECBS: binary absent", lambda: ee()))

        eecbs.BIN = _script(tmp, "ee_exit3", 'exit 3')
        out.append(observe("EECBS: binary exits non-zero", lambda: ee()))

        eecbs.BIN = _script(tmp, "ee_renamed", _outfile(
            "-o", body_after='  printf "runtime,cost\\n0.1,5\\n" > "$out"\n'))
        out.append(observe("EECBS: expected column absent", lambda: ee()))
        eecbs.BIN = saved[3]
    finally:
        primal.BIN, primal.LNS_BIN, optimal.BIN, eecbs.BIN = saved
        shutil.rmtree(tmp, ignore_errors=True)

    silent = [r for r in out if r["silent"]]
    print(f"{'case':52s} {'harness':9s} outcome")
    print("-" * 108)
    for r in out:
        what = r["raised"] or f"returned {r['returned']}"
        flag = "  <-- SILENT" if r["silent"] else ""
        print(f"{r['case']:52s} {str(r['harness_status']):9s} {what[:44]}{flag}")
    print()
    print(f"{len(out)} failure paths exercised, {len(silent)} silent")
    for r in silent:
        print(f"   SILENT: {r['case']} -> {r['returned']}")

    d = os.path.join(ROOT, "verify", "logs", "06")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "failure-paths.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
