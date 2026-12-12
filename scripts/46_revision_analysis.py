#!/usr/bin/env python3
"""Generate the tables and figures of the text and supplement."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# EECBS is reported at the best of the three suboptimality weights we ran, per
# instance.  At 1.2 it stops as soon as it has a 1.2-approximate solution and
# its bound is far weaker; using that weight alone flattered this method.
EECBS_FILE = "eecbs_best.csv"
OUT = ROOT / "latex" / "figures"
# Generated table bodies are tables.  They sit beside the figures rather
# than inside figures/, where they read as an unexplained pile of .tex.
TAB = ROOT / "latex" / "tables"

# Figures ship as raster.  600 dpi against a largest printed width of about
# 17 cm is roughly 4000 pixels across, so the page shows no pixel structure at
# the sizes these are placed at.  `Software: None` drops the one metadata field
# matplotlib writes into a PNG, which keeps regeneration byte-identical without
# needing SOURCE_DATE_EPOCH, as the PDF writer did.
PNG = dict(dpi=600, metadata={"Software": None})

SEED = 20260831



# The text names the two triple-selection rules; the CSV keeps the code names.
RULE_NAME = {"triangle": "triangle", "hotspot": "congestion"}

def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="") as fh:
        return list(csv.DictReader(fh))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def latex_row(*cells: object) -> str:
    return " & ".join(str(cell) for cell in cells) + r" \\"


def tex_map(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def write_text(name: str, lines: list[str]) -> None:
    TAB.mkdir(exist_ok=True)
    (TAB / name).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def blocked_ci(values: dict[tuple, list[float]], n_boot: int = 10000) -> tuple[float, float]:
    """Bootstrap whole configuration blocks while retaining all scenarios."""
    keys = sorted(values)
    rng = np.random.default_rng(SEED)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(len(keys), len(keys), replace=True)
        rows = [v for i in sample for v in values[keys[i]]]
        draws[b] = np.median(rows)
    return tuple(np.percentile(draws, [2.5, 97.5]))


def fixed_map_slope(rows: list[tuple[str, float, float]]) -> float:
    """OLS slope after adding fixed effects for all but one map."""
    maps = sorted({m for m, _x, _y in rows})
    design = []
    response = []
    for m, x, y in rows:
        design.append([1.0, x] + [float(m == name) for name in maps[1:]])
        response.append(y)
    return float(np.linalg.lstsq(np.asarray(design), np.asarray(response), rcond=None)[0][1])


def runtime_table() -> None:
    rows = read("main.dual.csv")
    stored = np.array([f(r, "seconds_dual") for r in rows])
    mdd = np.array([f(r, "seconds_mdd") for r in rows])
    final = np.maximum(0.0, stored - mdd)
    q = np.percentile(final, [25, 50, 75, 90, 95, 100])
    write_text("tab-revision-runtime.tex", [
        latex_row("Final pair+cover", f"{q[1]:.2f}", f"{q[0]:.2f}--{q[2]:.2f}",
                  f"{q[3]:.2f}", f"{q[4]:.2f}", f"{q[5]:.2f}"),
        latex_row("Retired MDD", f"{np.median(mdd):.2f}",
                  f"{np.percentile(mdd,25):.2f}--{np.percentile(mdd,75):.2f}",
                  f"{np.percentile(mdd,90):.2f}", f"{np.percentile(mdd,95):.2f}",
                  f"{np.max(mdd):.2f}"),
    ])

    order = np.sort(final)
    fig, ax = plt.subplots(figsize=(5.1, 2.55))
    ax.step(order, np.arange(1, len(order) + 1) / len(order), where="post",
            color="#18497A", linewidth=1.8)
    for cutoff in (60, 150, 600):
        ax.axvline(cutoff, color="#B45309", linewidth=.8, linestyle="--")
    # symlog, because one run finishes in 0 s and a plain log axis would drop
    # it.  With the default threshold matplotlib prints 10^0 on both sides of
    # the linear region, which reads as a duplicated tick; fix the ticks.
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xticks([0, 0.01, 0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(["0", "0.01", "0.1", "1", "10", "100", "1000"])
    # A symlog axis is symmetric about zero, and its automatic limits open the
    # whole negative branch, which is empty because time is not negative.  Clamp it at zero and let the right edge follow the data.
    ax.set_xlim(0, max(order) * 1.6)
    # the caption carries the axis explanation, so the label stays short enough
    # not to set the width of the whole figure
    ax.set_xlabel("final pair-and-cover wall time (s)")
    ax.set_ylabel("fraction completed")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig-runtime.png", bbox_inches="tight", **PNG)
    plt.close(fig)
    print("runtime percentiles", q.tolist(), "exceeds",
          [int(sum(final > t)) for t in (60, 150, 600)],
          "MDD total (not part of the method)", float(mdd.sum()))


def structural_figures() -> None:
    primary = [r for r in read("main.csv") if r["status_dual"] == "ok"]
    large = [r for r in read("cp1_large.csv") if r["status_dual"] == "ok"]

    fig, ax = plt.subplots(figsize=(5.3, 2.75))
    for rows, label, color in ((primary, "six maps, 666--5699 free cells", "#2a78d6"),
                               (large, "five maps, 13214--47540 free cells", "#eb6834")):
        usable = [r for r in rows if r["sum_delta_pairs"] and f(r, "sum_delta_pairs") > 0]
        x = [f(r, "n_positive_delta") / f(r, "k") for r in usable]
        y = [(f(r, "L") - f(r, "SIC")) / f(r, "sum_delta_pairs") for r in usable]
        ax.scatter(x, y, s=18, alpha=.85, color=color, edgecolor="white",
                   linewidth=.35, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("positively weighted pairs per agent")
    ax.set_ylabel("share the exact cover retains")
    ax.set_ylim(-.02, 1.03)
    ax.grid(alpha=.2)
    # This panel is a scatter, so an unframed legend puts two loose dots in the
    # data area.  The frame separates the key from the points.
    ax.legend(fontsize=7, frameon=True, framealpha=.95, facecolor="#fcfcfb",
              edgecolor="#dcdcd6")
    fig.tight_layout()
    fig.savefig(OUT / "fig-cover.png", bbox_inches="tight", **PNG)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.3, 2.75))
    for rows, label, color in ((primary, "six maps, 666--5699 free cells", "#2a78d6"),
                               (large, "five maps, 13214--47540 free cells", "#eb6834")):
        usable = [r for r in rows if r.get("status_primal") == "ok"
                  and r["U"] and f(r, "U") > f(r, "SIC")]
        x = [(f(r, "U") - f(r, "SIC")) / f(r, "SIC") for r in usable]
        y = [(f(r, "U") - f(r, "L")) / f(r, "L") for r in usable]
        ax.scatter(x, y, s=18, alpha=.85, color=color, edgecolor="white",
                   linewidth=.35, label=label)
    bounds = ax.get_xlim()
    lo = max(2e-4, bounds[0])
    hi = max(2.5, bounds[1])
    ax.plot([lo, hi], [lo, hi], color="#52514e", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"gap if $L=\mathrm{SIC}$")
    ax.set_ylabel(r"certified gap at final $L$")
    ax.grid(alpha=.2)
    # framed for the same reason as its companion panel: this is a scatter, and
    # the two panels sit side by side under one caption
    ax.legend(fontsize=7, frameon=True, framealpha=.95, facecolor="#fcfcfb",
              edgecolor="#dcdcd6")
    fig.tight_layout()
    fig.savefig(OUT / "fig-certified.png", bbox_inches="tight", **PNG)
    plt.close(fig)


def calibration_table() -> None:
    attempted = read("calibration_Nmax2000.csv")
    rows = [r for r in attempted if r["status"] == "ok"]
    closed = [r for r in rows if r["opt_solved"] == "1"]
    delayed = [r for r in closed if f(r, "C_star") > f(r, "SIC")]
    ratios = [f(r, "rho") / f(r, "rho_hat") for r in delayed if f(r, "rho_hat") > 0]
    write_text("tab-revision-calibration.tex", [
        latex_row("Attempted / evaluated / proved",
                  f"{len(attempted)} / {len(rows)} / {len(closed)}"),
        latex_row(r"Positive true delay $D>0$", len(delayed)),
        latex_row(r"Median $\widehat\rho$, then median $\rho$",
                  f"{np.median([f(r,'rho_hat') for r in delayed]):.3f} / "
                  f"{np.median([f(r,'rho') for r in delayed]):.3f}"),
        latex_row(r"Median (range) $\rho/\widehat\rho$",
                  f"{np.median(ratios):.3f} ({min(ratios):.3f}--{max(ratios):.3f})"),
    ])
    print("calibration", len(rows), len(closed), len(delayed),
          np.percentile(ratios, [0, 50, 100]).tolist())


def continuous_analysis() -> None:
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for r in read("main.csv"):
        if r["status_primal"] == "ok" and r["rho_hat"]:
            grouped[(r["map"], int(r["k"]))].append(r)
    config_rows = []
    for (map_name, _k), group in grouped.items():
        c = float(np.median([f(r, "c") for r in group]))
        rho = float(np.median([f(r, "rho_hat") for r in group]))
        if c > 0 and rho > 0:
            x = np.log10(c)
            clipped = np.clip(rho, 1e-3, 1 - 1e-3)
            y = float(np.log(clipped / (1 - clipped)))
            config_rows.append((map_name, x, y))
    point = fixed_map_slope(config_rows)
    by_map: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for row in config_rows:
        by_map[row[0]].append(row)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(10000):
        draw = []
        for map_name, values in by_map.items():
            idx = rng.choice(len(values), len(values), replace=True)
            draw.extend(values[i] for i in idx)
        boot.append(fixed_map_slope(draw))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    write_text("tab-revision-continuous.tex", [
        latex_row(r"$\logit(\widehat\rho)$ vs. $\log_{10}(e)$",
                  len(config_rows), f"{point:.2f}", f"[{lo:.2f}, {hi:.2f}]"),
    ])
    print("fixed-map continuous slope", len(config_rows), point, lo, hi)


def anytime_and_eecbs() -> None:
    path = RESULTS / "pairdual_anytime_e2_v2.csv"
    if not path.exists():
        print("anytime trace absent; skipping")
        return
    trace = read(path.name)
    checkpoints = {f(r, "checkpoint") for r in trace}
    instances = {(r["map"], r["k"], r["scenario"]) for r in trace}
    if len(trace) < len(checkpoints) * len(instances):
        print(f"anytime trace incomplete ({len(trace)} rows for "
              f"{len(instances)} instances at {len(checkpoints)} "
              f"checkpoints); skipping")
        return
    eecbs = {(r["map"], int(r["k"]), int(r["scenario"])): r
             for r in read(EECBS_FILE)}
    main = {(r["map"], int(r["k"]), int(r["scenario"])): r
            for r in read("main.csv")}
    trace_stage = {((r["map"], int(r["k"]), int(r["scenario"])),
                    f(r, "checkpoint")): r["stage"] for r in trace}
    by_t: dict[float, list[tuple[tuple, float]]] = defaultdict(list)
    for r in trace:
        key = (r["map"], int(r["k"]), int(r["scenario"]))
        if key not in main or main[key]["status_primal"] != "ok":
            continue
        denominator = f(main[key], "U") - f(r, "SIC")
        if denominator > 0:
            recovery = (f(r, "L") - f(r, "SIC")) / denominator
            by_t[f(r, "checkpoint")].append((key, recovery))

    ts = sorted(by_t)
    medians, lows, highs = [], [], []
    for t in ts:
        blocks: dict[tuple, list[float]] = defaultdict(list)
        for key, value in by_t[t]:
            blocks[key[:2]].append(value)
        medians.append(float(np.median([v for _key, v in by_t[t]])))
        lo, hi = blocked_ci(blocks)
        lows.append(lo)
        highs.append(hi)
    # The pooled label is computed from the data rather than written as a
    # literal, so that it tracks the population.
    pooled = len({key for key, _v in by_t[ts[0]]})
    fig, ax = plt.subplots(figsize=(5.1, 2.65))
    ax.plot(ts, medians, marker="o", color="#18497A", label=f"all ($n={pooled}$)")
    ax.fill_between(ts, lows, highs, color="#18497A", alpha=.18,
                    label="95% configuration bootstrap")
    finished = {k for k, _v in by_t[60.0]
                if trace_stage.get((k, 60.0)) == "complete"}
    for name, keep, color, style in (
            ("finished by 60 s", True, "#B45309", "--"),
            ("still running at 60 s", False, "#3D3D3D", ":")):
        curve = []
        for t in ts:
            vals = [v for k, v in by_t[t] if (k in finished) == keep]
            curve.append(float(np.median(vals)) if vals else np.nan)
        ax.plot(ts, curve, style, color=color, marker=".", label=name)
    # The curve on its own shows the pairwise bound improving and then
    # flattening; it does not show what it is being compared against.  The two
    # baselines are drawn on the same axis, over the same instances and the
    # same denominator, so the gap the section reports is visible.
    matched = {k for k, _v in by_t[ts[0]]}
    for fname, lbcol, label, color, style in (
            (EECBS_FILE, "eecbs_lb", "search bound, 60 s", "#7A1B6B", "-."),
            ("bcp2_t300_final.csv", "bcp2_dual", "relaxation bound", "#1B7A49", "-")):
        try:
            rows = read(fname)
        except FileNotFoundError:
            continue
        vals = []
        for r in rows:
            key = (r["map"], int(r["k"]), int(r["scenario"]))
            if key not in matched or key not in main:
                continue
            if r.get("status") not in (None, "", "ok"):
                continue
            den = f(main[key], "U") - f(main[key], "SIC")
            if den > 0 and r.get(lbcol):
                vals.append((f(r, lbcol) - f(main[key], "SIC")) / den)
        if vals:
            ax.axhline(float(np.median(vals)), color=color, linestyle=style,
                       linewidth=1.2, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("wall-clock checkpoint (s)")
    ax.set_ylabel("median observed recovery")
    ax.set_ylim(-.03, max(highs + [.7]) * 1.28)
    ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=6.4, ncol=2, loc="upper left",
              columnspacing=1.2, handlelength=1.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig-anytime.png", bbox_inches="tight", **PNG)
    plt.close(fig)

    r60 = {(r["map"], int(r["k"]), int(r["scenario"])): r
           for r in trace if f(r, "checkpoint") == 60}
    # the recovery curve above is restricted to instances with a validated
    # plan; the win count must use the same population, not merely whatever
    # appears in both files
    eecbs = {k: v for k, v in eecbs.items()
             if k in r60 and k in main and main[k]["status_primal"] == "ok"}
    diffs: dict[tuple, list[float]] = defaultdict(list)
    pd_inc, ee_inc = [], []
    wins = ties = losses = 0
    for key, er in eecbs.items():
        pr = r60[key]
        difference = f(pr, "L") - f(er, "eecbs_lb")
        diffs[key[:2]].append(difference)
        wins += difference > 0
        ties += difference == 0
        losses += difference < 0
        sic = f(pr, "SIC")
        pd_inc.append((f(pr, "L") - sic) / sic)
        ee_inc.append((f(er, "eecbs_lb") - sic) / sic)
    flat = [v for block in diffs.values() for v in block]
    ci = blocked_ci(diffs)
    # The equal-budget row lives in the regime table, which reports the same
    # comparison split by whether PairDual finished; a separate one-row file
    # would be generated and never included.

    finals = [r for r in trace if f(r, "checkpoint") == 150]
    phase_names = ["filter_seconds", "setup_seconds", "pair_search_seconds",
                   "matching_seconds", "cover_seconds"]
    write_text("tab-revision-phases.tex", [latex_row(*[
        f"{np.median([f(r, name) for r in finals]):.3f}" for name in phase_names
    ])])
    print("EECBS equal 60", wins, losses, ties, np.median(flat), ci,
          "anytime", list(zip(ts, medians)))


def bcp_table() -> None:
    rows = read("bcp_probe.csv")
    solved = [r for r in rows if "optimal solution found" in r["scip_status"]]
    aborted = [r for r in rows if "run aborted" in r["scip_status"]]
    timed = [r for r in rows if "time limit" in r["scip_status"]]
    write_text("tab-revision-bcp.tex", [
        latex_row("Optimum proved", len(solved), "0.1--31.1 s", r"dual equals $C^*$"),
        latex_row("Memory-aborted", len(aborted), "42.9--188.6 s", "last printed bound retained"),
        latex_row("Time-limited", len(timed), "300 s", "valid final dual bound"),
    ])
    print("BCP", len(rows), len(solved), len(aborted), len(timed))


def large_table() -> None:
    rows = read("cp1_large.csv")
    by_map = defaultdict(lambda: [0, 0])
    for r in rows:
        by_map[r["map"]][0] += 1
        by_map[r["map"]][1] += r["status_dual"] == "timeout"
    lines = [latex_row(tex_map(m), n, timed, n - timed)
             for m, (n, timed) in sorted(by_map.items())]
    n_timed = sum(r["status_dual"] == "timeout" for r in rows)
    lines.append(latex_row("All five maps", len(rows), n_timed, len(rows) - n_timed))
    write_text("tab-revision-large.tex", lines)
    print("large-map completion", len(rows), n_timed, dict(by_map))


def overlap_null_table() -> None:
    path = RESULTS / "overlap_null.csv"
    if not path.exists():
        print("overlap null absent; skipping")
        return
    rows = read(path.name)
    expected = 6 * 3 * 20
    if len(rows) < expected:
        print(f"overlap null incomplete ({len(rows)}/{expected}); skipping")
        return
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        grouped[(r["map"], int(r["k"]), int(r["scenario"]))].append(r)
    instance_values = []
    blocks: dict[tuple[str, int], list[float]] = defaultdict(list)
    for key, group in grouped.items():
        observed = f(group[0], "observed_eta")
        null = float(np.median([f(r, "null_eta") for r in group]))
        difference = observed - null
        instance_values.append((observed, null, difference))
        blocks[key[:2]].append(difference)
    lo, hi = blocked_ci(blocks)
    observed = np.median([x[0] for x in instance_values])
    null = np.median([x[1] for x in instance_values])
    difference = np.median([x[2] for x in instance_values])
    write_text("tab-revision-null.tex", [
        latex_row(f"{len(grouped)} / {len(rows)}", f"{observed:.3f}",
                  f"{null:.3f}", f"{difference:.3f} [{lo:.3f}, {hi:.3f}]"),
    ])
    print("overlap null", len(grouped), len(rows), observed, null,
          difference, (lo, hi))


PRIMARY_MAPS = ["den312d", "empty-32-32", "maze-32-32-2", "random-32-32-20",
                "room-32-32-4", "warehouse-10-20-10-2-1"]


def motivation_table() -> None:
    """The four rows of the public-record audit quoted in the introduction.

    The pull also covers `den520d`, which the primary campaign does not use and
    which the supplement reports separately as a contrast.  Every row here is
    restricted to the six primary maps, so that the count of records, the share
    whose bound equals SIC, the optimal frontier, and the plan excess are all
    statements about the same set of maps.
    """
    rows = [r for r in read("tracker.csv")
            if r["status"] == "ok" and r["map"] in PRIMARY_MAPS]
    equal = sum(int(r["lb_equals_sic"]) for r in rows)
    closed, largest = defaultdict(int), defaultdict(int)
    for r in rows:
        m, kk = r["map"], int(r["k"])
        if int(r["closed"]):
            closed[m] = max(closed[m], kk)
        largest[m] = max(largest[m], kk)
    excess = [100 * max(f(r, "gap_over_sic") for r in rows
                        if r["map"] == m and int(r["k"]) == largest[m])
              for m in PRIMARY_MAPS]
    frontier = [closed[m] for m in PRIMARY_MAPS]
    write_text("tab-revision-motivation.tex", [
        latex_row("Instance records inspected", f"{len(rows):,}"),
        latex_row("Records whose lower bound equals SIC",
                  f"{equal:,} ({100 * equal / len(rows):.1f}\\%)"),
        latex_row("Largest agent count proved optimal",
                  f"{min(frontier)}--{max(frontier)}"),
        latex_row("Plan cost above SIC at the largest count",
                  f"{min(excess):.1f}--{max(excess):.1f}\\%"),
    ])
    print("motivation", len(rows), equal, min(frontier), max(frontier),
          round(min(excess), 1), round(max(excess), 1), rows[0]["pulled_utc"])


def headline_table() -> None:
    """Per-map strength: increment, certified gap, and recovery with intervals."""
    rows = [r for r in read("main.csv") if r["status_primal"] == "ok"]
    lines = []
    for m in PRIMARY_MAPS:
        mine = [r for r in rows if r["map"] == m]
        increment = [f(r, "L") - f(r, "SIC") for r in mine]
        gap = [f(r, "gap_over_L") for r in mine]
        # rho_hat_undefined is "1" when U = SIC; the field is blank otherwise
        defined = [r for r in mine if r["rho_hat_undefined"] != "1"]
        blocks: dict[tuple, list[float]] = defaultdict(list)
        for r in defined:
            blocks[(r["map"], r["k"])].append(f(r, "rho_hat"))
        lo, hi = blocked_ci(blocks)
        lines.append(latex_row(
            tex_map(m), len(mine), f"{np.median(increment):.0f}",
            f"{np.median(gap):.4f}",
            f"{np.median([f(r, 'rho_hat') for r in defined]):.3f} "
            f"[{lo:.3f}, {hi:.3f}]"))
        print("headline", m, len(mine), round(np.median(increment)),
              round(np.median(gap), 4),
              round(np.median([f(r, "rho_hat") for r in defined]), 3), (lo, hi))
    write_text("tab-revision-headline.tex", lines)


def ablation_cost_table() -> None:
    """Bound AND runtime for each ablation setting, on the same 30 instances."""
    rows = read("ablation.csv")

    def final_seconds(r):
        return max(0.0, f(r, "seconds_dual") - f(r, "seconds_mdd"))

    def increment(r):
        return f(r, "L") - f(r, "SIC")

    lines = []
    for dt, dx in (("4", "2"), ("8", "4"), ("16", "8")):
        g = [r for r in rows
             if r["node_limit"] == "2000" and (r["dt"], r["dx"]) == (dt, dx)]
        lines.append(latex_row(
            f"$(\\delta_t,\\delta_x)=({dt},{dx})$" + (" (default)" if dt == "8" else ""),
            len(g), f"{np.median([increment(r) for r in g]):.1f}",
            f"{np.median([final_seconds(r) for r in g]):.1f}"))
    for limit in ("500", "2000", "8000"):
        g = [r for r in rows
             if r["node_limit"] == limit and (r["dt"], r["dx"]) == ("8", "4")]
        lines.append(latex_row(
            f"$N_{{\\max}}={limit}$" + (" (default)" if limit == "2000" else ""),
            len(g), f"{np.median([increment(r) for r in g]):.1f}",
            f"{np.median([final_seconds(r) for r in g]):.1f}"))
    write_text("tab-revision-ablation-cost.tex", lines)
    print("ablation cost", [(l.split("&")[0].strip(), l.split("&")[-1].strip())
                            for l in lines])


def leave_one_map_table() -> None:
    """The headline recovery claim refitted with each map removed in turn."""
    rows = [r for r in read("main.csv")
            if r["status_primal"] == "ok" and r["rho_hat_undefined"] != "1"]
    lines = []
    for label, keep in (("$e<0.01$", lambda r: f(r, "c") < 0.01),
                        ("$e\\ge0.01$", lambda r: f(r, "c") >= 0.01)):
        group = [r for r in rows if keep(r)]
        maps = sorted({r["map"] for r in group})
        refits = [float(np.median([f(r, "rho_hat") for r in group
                                   if r["map"] != m])) for m in maps]
        lines.append(latex_row(
            label, len(group),
            f"{np.median([f(r, 'rho_hat') for r in group]):.3f}",
            f"{min(refits):.3f}--{max(refits):.3f}"))
        print("leave-one-map-out", label, len(group), min(refits), max(refits))
    write_text("tab-revision-lomo.tex", lines)


def baseline_ladder_table() -> None:
    """E4: every lower bound on one common instance set, strength beside cost."""
    main = {(r["map"], int(r["k"]), int(r["scenario"])): r
            for r in read("main.csv")}
    dual = {(r["map"], int(r["k"]), int(r["scenario"])): r
            for r in read("main.dual.csv")}
    eecbs = {(r["map"], int(r["k"]), int(r["scenario"])): r
             for r in read(EECBS_FILE)}
    trace = {((r["map"], int(r["k"]), int(r["scenario"])), f(r, "checkpoint")): r
             for r in read("pairdual_anytime_e2_v2.csv")}
    # eecbs_e2.csv also covers configurations that have no anytime
    # trace, so the matched comparison is defined on the intersection only
    keys = sorted(set(eecbs) & {k for (k, _t) in trace} & set(main))
    sic = {k: f(main[k], "SIC") for k in keys}

    # Four columns only: the qualifications belong in the caption, where they
    # cannot be squeezed into an unreadable width.
    def row(label, values, seconds, _note):
        return latex_row(label, len(values), f"{np.median(values):.1f}", seconds)

    lines = [
        row("SIC", [0.0] * len(keys), "--", "shortest paths only"),
        row("CG lower bound", [f(dual[k], "beta2") for k in keys],
            f"{np.median([f(dual[k], 'seconds_mdd') for k in keys]):.2f}",
            "cardinal pairs, unit weights"),
        row("search bound at 60 s", [f(eecbs[k], "eecbs_lb") - sic[k] for k in keys],
            f"{np.median([f(eecbs[k], 'seconds_eecbs') for k in keys]):.2f}",
            "within a 60 s limit"),
        row("pairwise bound at 60 s",
            [f(trace[(k, 60.0)], "L") - sic[k] for k in keys], "60.00",
            "budget, not elapsed"),
        row("pairwise bound, exhausted", [f(main[k], "L") - sic[k] for k in keys],
            f"{np.median([max(0.0, f(dual[k], 'seconds_dual') - f(dual[k], 'seconds_mdd')) for k in keys]):.2f}",
            "no budget"),
    ]

    # BCP2 on the SAME 150 instances at the same 60-second budget.  The
    # row uses the matched campaign, which BCP2 completes.  Its dual never exceeds the validated
    # plan on any instance, which verify/check_numbers.py checks.
    matched = RESULTS / "bcp2_e2.csv"
    if matched.exists():
        b2 = {(r["map"], int(r["k"]), int(r["scenario"])): r
              for r in read(matched.name) if r["status"] == "ok"}
        common = [k for k in keys if k in b2]
        if common:
            lines.append(latex_row(
                "relaxation bound at 60 s", len(common),
                f"{np.median([f(b2[k], 'bcp2_dual') - sic[k] for k in common]):.1f}",
                f"{np.median([f(b2[k], 'seconds_bcp2') for k in common]):.2f}"))
            print("bcp2 matched ladder row:", len(common), "instances, median increment",
                  round(float(np.median([f(b2[k], "bcp2_dual") - sic[k]
                                         for k in common])), 1))

    write_text("tab-revision-baseline-ladder.tex", lines)
    print("baseline ladder rows:", len(lines), "common set", len(keys))


def predictor_table() -> None:
    """M4: can the graph say, before the cover is solved, how much it retains?"""
    path = RESULTS / "graph_predictors_v2.csv"
    if not path.exists() or len(read(path.name)) < 30:
        path = RESULTS / "graph_predictors.csv"
    if not path.exists():
        print("graph predictors absent; skipping")
        return
    from scipy.stats import spearmanr
    rows = read(path.name)
    eta = np.array([f(r, "eta") for r in rows])
    by_map: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_map[r["map"]].append(i)
    maps = sorted(by_map)
    rng = np.random.default_rng(SEED)
    named = [("edges_per_agent", "positive edges per agent"),
             ("max_degree", "maximum degree"),
             ("largest_component", "largest component"),
             ("weight_concentration", "weight concentration")]
    mot = np.array([f(r, "matching_over_total") for r in rows])
    ratio = mot / eta
    write_text("tab-revision-matching.tex", [
        latex_row("matching / exact cover", f"{np.median(ratio):.3f}",
                  f"{np.min(ratio):.3f}"),
        latex_row("error as an estimate of $\\eta$",
                  f"{np.median(np.abs(mot - eta)):.4f}", "--"),
    ])
    print("matching vs cover: median ratio", round(float(np.median(ratio)), 4),
          "min", round(float(np.min(ratio)), 4),
          "median abs error", round(float(np.median(np.abs(mot - eta))), 4))
    lines = []
    for col, label in named:
        x = np.array([f(r, col) for r in rows])
        rho = float(spearmanr(x, eta).statistic)
        draws = []
        for _ in range(10000):
            pick = rng.choice(len(maps), len(maps), replace=True)
            idx = [i for p in pick for i in by_map[maps[p]]]
            if len(set(np.round(x[idx], 9))) < 2:
                continue
            draws.append(float(spearmanr(x[idx], eta[idx]).statistic))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        lines.append(latex_row(label, f"{rho:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"))
        print("predictor", label, round(rho, 3), (round(lo, 3), round(hi, 3)))
    write_text("tab-revision-predictors.tex", lines)


def exclusion_table() -> None:
    """M2: name every population once, so no two medians share a bare count."""
    main = {(r["map"], r["k"], r["scenario"]): r for r in read("main.csv")}
    dual = {(r["map"], r["k"], r["scenario"]): r for r in read("main.dual.csv")}
    D = set(dual)
    E = {k for k, r in dual.items() if f(r, "n_positive_delta") > 0}
    P = {k for k, r in main.items() if r["status_primal"] == "ok"}
    R = {k for k in P if main[k]["rho_hat_undefined"] != "1"}
    write_text("tab-revision-exclusions.tex", [
        latex_row("$\\mathcal{D}$", len(D), "every dual run"),
        latex_row("$\\mathcal{E}$", len(E),
                  "$\\mathcal{D}$ with a positive pair edge"),
        latex_row("$\\mathcal{P}$", len(P),
                  "$\\mathcal{D}$ with a validated plan"),
        latex_row("$\\mathcal{R}$", len(R),
                  "$\\mathcal{P}$ with $U>\\SIC$"),
        latex_row("$\\mathcal{E}\\cap\\mathcal{P}$", len(E & P),
                  "both of the above"),
    ])
    print("exclusions D/E/P/R", len(D), len(E), len(P), len(R), "EnP", len(E & P))


def guarantee_table() -> None:
    """M1: what the certificate proves, which is the operational quantity."""
    main = [r for r in read("main.csv")
            if r["status_primal"] == "ok" and r["rho_hat_undefined"] != "1"]
    lines = []
    for label, keep in (("$e<0.01$", lambda r: f(r, "c") < 0.01),
                        ("$e\\ge0.01$", lambda r: f(r, "c") >= 0.01),
                        ("all", lambda r: True)):
        g = [r for r in main if keep(r)]
        sic_only = [(f(r, "U") - f(r, "SIC")) / f(r, "SIC") for r in g]
        with_pd = [f(r, "gap_over_L") for r in g]
        a, b = float(np.median(sic_only)), float(np.median(with_pd))
        lines.append(latex_row(label, len(g), f"{100*a:.2f}", f"{100*b:.2f}",
                               f"{100*(a-b)/a:.0f}"))
        print("guarantee", label, len(g), round(100*a, 2), round(100*b, 2))
    write_text("tab-revision-guarantee.tex", lines)


def regime_table() -> None:
    """M3/M4: the anytime curve and the race, split by whether PairDual finished."""
    trace = read("pairdual_anytime_e2_v2.csv")
    main = {(r["map"], r["k"], r["scenario"]): r for r in read("main.csv")}
    eecbs = {(r["map"], r["k"], r["scenario"]): r for r in read(EECBS_FILE)}
    at = {((r["map"], r["k"], r["scenario"]), f(r, "checkpoint")): r
          for r in trace}
    # the trace and eecbs_e2.csv both cover configurations outside the
    # primary campaign; recovery needs main.csv, so restrict to one
    # population rather than letting each quantity use what it can
    keys = sorted({(r["map"], r["k"], r["scenario"]) for r in trace}
                  & set(eecbs)
                  & {k for k, v in main.items()
                     if v["status_primal"] == "ok"})
    done = [k for k in keys if at[(k, 60.0)]["stage"] == "complete"]
    open_ = [k for k in keys if at[(k, 60.0)]["stage"] != "complete"]
    lines = []
    for label, S in ((f"all {len(keys)}", keys), ("finished by 60 s", done),
                     ("still running", open_)):
        rec = []
        for t in (60.0, 150.0):
            v = []
            for k in S:
                m = main.get(k)
                if not m or m["status_primal"] != "ok":
                    continue
                den = f(m, "U") - f(at[(k, t)], "SIC")
                if den > 0:
                    v.append((f(at[(k, t)], "L") - f(at[(k, t)], "SIC")) / den)
            rec.append(float(np.median(v)))
        diff = [f(at[(k, 60.0)], "L") - f(eecbs[k], "eecbs_lb") for k in S]
        w = sum(1 for x in diff if x > 0)
        loss = sum(1 for x in diff if x < 0)
        tie = sum(1 for x in diff if x == 0)
        blocks: dict[tuple, list[float]] = defaultdict(list)
        for k, d in zip(S, diff):
            blocks[k[:2]].append(d)
        lo, hi = blocked_ci(blocks)
        lines.append(latex_row(label, len(S), f"{rec[0]:.3f}", f"{rec[1]:.3f}",
                               f"{w}/{loss}/{tie}",
                               f"{np.median(diff):.0f} [{lo:.0f}, {hi:.0f}]"))
        print("regime", label, len(S), [round(x, 3) for x in rec],
              f"{w}/{loss}/{tie}")
    write_text("tab-revision-regime.tex", lines)


def dependency_graph_table() -> None:
    """M5: the exact DG bound, which dominates CG and needs no diagrams."""
    path = RESULTS / "graph_predictors_v2.csv"
    if not path.exists():
        print("DG comparison absent; skipping")
        return
    lines = []
    for label, name in (("high observed excess", "graph_predictors_v2.csv"),
                        ("low observed excess", "graph_predictors_low.csv")):
        if not (RESULTS / name).exists():
            continue
        rows = read(name)
        dg = np.array([f(r, "unit_cover") for r in rows])
        wdg = np.array([f(r, "cover") for r in rows])
        lines.append(latex_row(label, len(rows), f"{np.median(dg):.1f}",
                               f"{np.median(wdg):.1f}",
                               f"{np.median(dg / wdg):.3f}",
                               f"{int(np.sum(wdg > dg))}/{len(rows)}"))
        print("DG vs WDG", label, len(rows), float(np.median(dg)),
              float(np.median(wdg)), "strictly larger on",
              int(np.sum(wdg > dg)))
    write_text("tab-revision-dg.tex", lines)


def regime_rule_table() -> None:
    """N1: the selection rule, scored out of sample rather than on its own fit.

    The rule is a single threshold on candidate pairs per agent, which is known
    once the filter has run.  Choosing the threshold and reporting its accuracy
    on the same instances measures fit, not prediction, so the threshold is
    refitted inside a leave-one-out loop and scored only on the held-out
    instance.  The in-sample figure is reported beside it so the gap is visible.
    """
    trace = read("pairdual_anytime_e2_v2.csv")
    at = {((r["map"], int(r["k"]), int(r["scenario"])), f(r, "checkpoint")): r
          for r in trace}
    main = {(r["map"], int(r["k"]), int(r["scenario"])): r
            for r in read("main.csv")}
    eecbs = {(r["map"], int(r["k"]), int(r["scenario"])): r
             for r in read(EECBS_FILE)}
    keys = sorted({(r["map"], int(r["k"]), int(r["scenario"])) for r in trace}
                  & set(eecbs)
                  & {k for k, v in main.items()
                     if v["status_primal"] == "ok"})
    slow = np.array([at[(k, 60.0)]["stage"] != "complete" for k in keys])
    x = np.array([f(at[(k, 60.0)], "n_candidate_pairs") / k[1] for k in keys])
    grid = np.arange(0.5, float(x.max()) + 1.0, 0.5)

    def best_threshold(mask):
        return max(grid, key=lambda t: int(((x[mask] >= t) == slow[mask]).sum()))

    everything = np.ones(len(keys), dtype=bool)
    t_in = best_threshold(everything)
    in_sample = int(((x >= t_in) == slow).sum())
    correct = 0
    for i in range(len(keys)):
        mask = everything.copy()
        mask[i] = False
        correct += int((x[i] >= best_threshold(mask)) == slow[i])
    n = len(keys)
    write_text("tab-revision-rule.tex", [
        latex_row(f"threshold fitted and scored on all {n}", f"{t_in:.1f}",
                  f"{in_sample}/{n}"),
        latex_row("threshold refitted, scored out of sample", "--",
                  f"{correct}/{n}"),
    ])
    print("regime rule: in-sample", in_sample, "at", t_in,
          "| leave-one-out", correct)


def corridor_bounds_table() -> None:
    """The proposition's own inequalities, checked at and above its threshold."""
    path = RESULTS / "corridor_bounds.csv"
    if not path.exists():
        print("corridor bounds absent; skipping")
        return
    rows = read(path.name)
    lines = []
    for r in rows:
        n = int(r["n"])
        cover = f(r, "cover")
        lb = f(r, "delay_lower_bound")
        ub = f(r, "cover_upper_bound")
        if cover > ub:
            raise SystemExit(f"corridor n={n}: cover {cover} exceeds {ub}")
        lines.append(latex_row(
            n, r["n_agents"], r["n_positive_pairs"], f"{cover:.0f}",
            f"{ub:.0f}", f"{lb:.1f}",
            "yes" if cover >= lb else "--"))
    write_text("tab-revision-corridor-bounds.tex", lines)
    print("corridor bounds", [(int(r["n"]), int(f(r, "cover")),
                              f(r, "cover") >= f(r, "delay_lower_bound"))
                             for r in rows])


def facet_figure() -> None:
    """One panel per map, so the pooled view can be read against its parts.

    Generated from main.csv, with the axis named as Section 3 names it.
    """
    rows = [r for r in read("main.csv")
            if r["status_primal"] == "ok" and r["rho_hat_undefined"] != "1"]
    maps = sorted({r["map"] for r in rows})
    ncol = 3
    nrow = (len(maps) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 4.0),
                             sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), maps):
        mine = [r for r in rows if r["map"] == m]
        ax.scatter([f(r, "c") for r in mine], [f(r, "rho_hat") for r in mine],
                   s=9, color="#18497A", alpha=.75, edgecolors="none")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{m}  ($n={len(mine)}$)", fontsize=7)
        ax.grid(alpha=.2)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(maps):]:
        ax.set_visible(False)
    fig.supxlabel(r"observed relative excess  $e=(U-\mathrm{SIC})/\mathrm{SIC}$",
                  fontsize=8)
    fig.supylabel(r"observed recovery  $\widehat\rho$", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig-facets.png", bbox_inches="tight", **PNG)
    plt.close(fig)
    print("facets", len(rows), "instances over", len(maps), "maps")


def third_order_figure() -> None:
    """Certified weight added by triples against the cover objective gained.

    Q5 states the two medians, 1.218 and 1.015, in the text.  A reader cannot
    tell from two numbers whether the shortfall is uniform or driven by a few
    rows, so the per-row pairs are plotted against the diagonal on which added
    evidence would convert fully into a larger bound.
    """
    path = RESULTS / "hyper_probe60.csv"
    if not path.exists():
        print("third-order probe absent; skipping figure")
        return
    rows = [r for r in read(path.name)
            if r["status"] == "ok" and f(r, "n_triples") > 0
            and f(r, "sum_delta_pairs") > 0 and f(r, "h_pairs") > 0]
    if not rows:
        print("no usable third-order rows; skipping figure")
        return
    fig, ax = plt.subplots(figsize=(5.3, 2.75))
    for sel, color, label in (("triangle", "#2a78d6", "triangle rule"),
                               ("hotspot", "#eb6834", "congestion rule")):
        g = [r for r in rows if r["selector"] == sel]
        if not g:
            continue
        x = [f(r, "sum_delta_triples") for r in g]
        y = [f(r, "h_all") - f(r, "h_pairs") for r in g]
        ax.scatter(x, y, s=18, alpha=.85, color=color, edgecolor="white",
                   linewidth=.35, label=f"{label} ($n={len(g)}$)")
    xs = [f(r, "sum_delta_triples") for r in rows]
    ys = [f(r, "h_all") - f(r, "h_pairs") for r in rows]
    hi = max(xs) * 1.4
    ax.plot([1, hi], [1, hi], color="#52514e", linestyle="--", linewidth=1,
            label="added weight converts fully")
    nil = sum(1 for v in ys if v == 0)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(left=max(1, min([v for v in xs if v > 0], default=1) * .6),
                right=hi)
    ax.set_ylim(bottom=-.35)
    ax.set_xlabel("certified weight added by triples")
    ax.set_ylabel("cover objective gained")
    ax.grid(alpha=.2)
    # Upper left: the caption states how many gain nothing, and the corner is
    # the one region of this panel that no series enters.
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig-thirdorder.png", bbox_inches="tight", **PNG)
    plt.close(fig)
    print("third-order figure", len(rows), "rows;", nil, "gain nothing;",
          "median added weight", float(np.median(xs)),
          "median gained objective", float(np.median(ys)))


def third_order_table() -> None:
    """Third-order certificates, and what the covering program buys over sums.

    The closest prior work combines cluster certificates by summing them, which
    is admissible only over a family of pairwise-disjoint clusters.  The same
    family covered rather than summed is the quantity this table isolates, and
    it is measured on the same rows, so the two differ only in how the
    certificates are combined.
    """
    rows = [r for r in read("hyper_probe60.csv") if r["status"] == "ok"]

    def num(r, c):
        try:
            return float(r[c])
        except (ValueError, KeyError):
            return None

    rise = [(r, num(r, "rise_frac")) for r in rows]
    rise = [(r, v) for r, v in rise if v is not None]
    pos = sum(1 for _r, v in rise if v > 0)
    instances = len({(r["map"], r["k"], r["scenario"]) for r, _v in rise})
    pair = [(num(r, "h_all"), num(r, "disjoint_all")) for r, _v in rise]
    pair = [(a, b) for a, b in pair if a is not None and b and b > 0]
    ratio = [a / b for a, b in pair]
    lines = [
        latex_row("three-agent results raise the cover", f"{pos}/{len(rise)}",
                  f"{np.median([v for _r, v in rise]):.4f}"),
        latex_row("covering exceeds disjoint summing",
                  f"{sum(1 for a, b in pair if a > b)}/{len(pair)}",
                  f"{np.median(ratio):.3f}"),
    ]
    for sel in sorted({r["selector"] for r, _v in rise}):
        v = [x for r, x in rise if r["selector"] == sel]
        lines.append(latex_row(f"median rise, {RULE_NAME[sel]} rule", len(v),
                               f"{np.median(v):.4f}"))
    write_text("tab-revision-thirdorder.tex", lines)
    print("third order", instances, "instances,", len(rise), "rows; rise>0 on",
          pos, "; covering>disjoint on",
          sum(1 for a, b in pair if a > b), "of", len(pair),
          "median ratio", round(float(np.median(ratio)), 3))


def parallel_dual_table() -> None:
    """The same bound, computed with the parallelism the method already admits.

    Every dual time elsewhere in the text uses one process, which is the right
    number to set beside single-threaded EECBS.  It is not the cost of the
    method: the pair searches never communicate.  This table reports the same
    instances at eight workers, and checks that the bound is unchanged, so the
    only thing the extra cores buy is wall time.
    """
    path = RESULTS / "parallel_dual.csv"
    if not path.exists():
        print("parallel dual absent; skipping")
        return
    par = {(r["map"], r["k"], r["scenario"]): r for r in read(path.name)}
    dual = {(r["map"], r["k"], r["scenario"]): r for r in read("main.dual.csv")}
    keys = [k for k in par if k in dual]
    if not keys:
        print("parallel dual: no overlap with the campaign; skipping")
        return

    mismatched = [k for k in keys
                  if int(f(par[k], "lam")) != int(f(dual[k], "lam"))]
    if mismatched:
        raise SystemExit(
            f"parallel dual changed the bound on {len(mismatched)} instances; "
            "the worker count must not affect the value")

    one = np.array([max(0.0, f(dual[k], "seconds_dual") - f(dual[k], "seconds_mdd"))
                    for k in keys])
    many = np.array([f(par[k], "seconds") for k in keys])
    workers = int(f(par[keys[0]], "workers"))
    write_text("tab-revision-parallel.tex", [
        latex_row("one process", len(keys), f"{np.median(one):.2f}",
                  f"{np.percentile(one, 95):.2f}",
                  int(np.sum(one > 60)), int(np.sum(one > 150))),
        latex_row(f"{workers} processes", len(keys), f"{np.median(many):.2f}",
                  f"{np.percentile(many, 95):.2f}",
                  int(np.sum(many > 60)), int(np.sum(many > 150))),
    ])
    print("parallel dual", len(keys), "instances, bound identical on all;",
          "median", round(float(np.median(one)), 2), "->",
          round(float(np.median(many)), 2), "s;",
          "over 60 s:", int(np.sum(one > 60)), "->", int(np.sum(many > 60)))


def corridor_table() -> None:
    path = RESULTS / "corridor_verify.csv"
    if not path.exists():
        print("corridor verification absent; skipping")
        return
    rows = read(path.name)
    for r in rows:
        if r["pair_status"] != "all_optimal" or r["cover_method"] not in (
                "bnb_exhausted", "empty"):
            raise SystemExit(f"corridor row n={r['n']} is not exact")
    write_text("tab-revision-corridor.tex", [
        latex_row(r["n"], r["n_agents"], r["sic"], r["c_star"], r["delay"],
                  r["cover"], f"{float(r['recovered_share']):.3f}")
        for r in rows
    ])
    print("corridor", [(r["n"], r["c_star"], r["cover"],
                        round(float(r["recovered_share"]), 3)) for r in rows])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    motivation_table()
    exclusion_table()
    guarantee_table()
    regime_table()
    regime_rule_table()
    headline_table()
    runtime_table()
    structural_figures()
    facet_figure()
    calibration_table()
    continuous_analysis()
    anytime_and_eecbs()
    large_table()
    overlap_null_table()
    corridor_table()
    corridor_bounds_table()
    ablation_cost_table()
    leave_one_map_table()
    baseline_ladder_table()
    predictor_table()
    dependency_graph_table()
    third_order_table()
    third_order_figure()
    parallel_dual_table()


if __name__ == "__main__":
    main()
