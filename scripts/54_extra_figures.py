#!/usr/bin/env python3
"""Four figures for quantities the text states only as text.

  fig-factorization  the identity rho_hat = q_pair * eta_cover, one point per
                     instance, with curves of constant rho_hat.  Section 4
                     defines the identity and Section 6 reports its two factors
                     separately; nothing shows where an instance sits in the
                     plane they span, which is the only place the two causes of
                     a weak bound can be told apart by eye.
  fig-corridor       the corridor family: the complete exact cover against the
                     proved delay, and the share that follows.  Section 5 is the
                     only section with no figure, and its result is an asymptotic
                     statement that a table of nine rows does not make visible.
  fig-ladder         the four bounds on every one of the 150 comparison
                     instances.  Table 6 gives four medians; the medians do not
                     say whether the ordering holds per instance or only on
                     average, and the figure does.  Main text, beside that
                     table.
  fig-regime         recovery against the observed relative excess, with the
                     continuous fit drawn as it was fitted: one slope, one
                     intercept per map, on the axes of the model.  Section 6
                     reports that slope as a number and shows it nowhere; it is
                     the method's central empirical claim and its only figure in
                     the main text is per-map, in the supplement.

Every value is read from the frozen result files and joined exactly as
`verify/check_numbers.py` joins them, so a figure cannot disagree with a printed
number: the medians of `fig-ladder` are the ladder's 11, 85.0, 114.5 and 226.5,
and the points of `fig-factorization` satisfy the identity to within the
rounding of the stored rho_hat.

    python3 scripts/54_extra_figures.py
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

# Reproducible PDFs: see the same note in 31_make_figures.py.  This must run
# before matplotlib is imported, or the backend stamps the wall clock into the
# file and every regeneration reports as a change.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")   # 2025-01-01T00:00:00Z

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "latex" / "figures"

# The house palette of 31_make_figures.py, unchanged.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#dcdcd6"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.6,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def read(name):
    with (RESULTS / name).open(newline="") as fh:
        return list(csv.DictReader(fh))


def key(r):
    return (r["map"], int(float(r["k"])), int(float(r["scenario"])))


def num(r, c):
    """A field that may be empty: an instance with no plan has no U."""
    v = (r.get(c) or "").strip()
    return float(v) if v else None


def style(ax):
    ax.grid(alpha=.25, color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# see the note in 46_revision_analysis.py
PNG = dict(dpi=600, metadata={"Software": None})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", **PNG)
    plt.close(fig)
    print("wrote", (OUT / name).name)


def factorization():
    """Where each instance sits in the plane whose product is the recovery."""
    rows = [r for r in read("main.csv")
            if num(r, "U") and num(r, "SIC") and num(r, "sum_delta_pairs")
            and num(r, "U") > num(r, "SIC") and num(r, "sum_delta_pairs") > 0]
    q = np.array([num(r, "sum_delta_pairs") / (num(r, "U") - num(r, "SIC"))
                  for r in rows])
    eta = np.array([(num(r, "L") - num(r, "SIC")) / num(r, "sum_delta_pairs")
                    for r in rows])

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    lo, hi = q.min() * .6, q.max() * 1.6
    xs = np.geomspace(lo, hi, 400)
    for level in (0.01, 0.03, 0.1, 0.3, 1.0):
        ys = level / xs
        keep = (ys > 0) & (ys <= 1.02)
        if not keep.any():
            continue
        ax.plot(xs[keep], ys[keep], color=INK2, linewidth=.7, linestyle=":",
                alpha=.75, zorder=1)
        j = np.argmax(keep)
        ax.annotate(rf"$\widehat\rho={level:g}$", (xs[keep][0], ys[keep][0]),
                    color=INK2, fontsize=6.5, alpha=.9,
                    xytext=(2, 2), textcoords="offset points", zorder=1)
    ax.scatter(q, eta, s=20, color=SERIES[0], alpha=.8, linewidths=.4,
               edgecolors=SURFACE, zorder=3,
               label=f"one instance ($n={len(rows)}$)")
    ax.axvline(float(np.median(q)), color=INK2, linewidth=.7, alpha=.5)
    ax.axhline(float(np.median(eta)), color=INK2, linewidth=.7, alpha=.5)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel(r"$q_{\mathrm{pair}}=W/(U-\mathrm{SIC})$,"
                  "  certified pair delay against the observed excess")
    ax.set_ylabel(r"$\eta_{\mathrm{cover}}=(L-\mathrm{SIC})/W$")
    ax.legend(frameon=False, loc="lower left")
    style(ax)
    save(fig, "fig-factorization.png")


def corridor():
    """The proved cover against the proved delay, and the share that follows."""
    ex = {int(r["n"]): r for r in read("corridor_verify.csv")}
    bd = {int(r["n"]): r for r in read("corridor_bounds.csv")}

    n_ex = sorted(ex)
    n_bd = sorted(bd)
    cover_ex = [float(ex[n]["cover"]) for n in n_ex]
    cover_bd = [float(bd[n]["cover"]) for n in n_bd]
    delay_ex = [float(ex[n]["delay"]) for n in n_ex]
    delay_lb = [float(bd[n]["delay_lower_bound"]) for n in n_bd]

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))

    a.plot(n_ex + n_bd, cover_ex + cover_bd, color=SERIES[0], linewidth=1.1,
           marker="o", markersize=3.4, label="cover")
    a.plot(n_ex, delay_ex, color=SERIES[1], linewidth=1.1, marker="s",
           markersize=3.4, label="delay, exact")
    a.plot(n_bd, delay_lb, color=SERIES[1], linewidth=1.1, linestyle="--",
           marker="s", markersize=3.4, markerfacecolor=SURFACE,
           label="delay, proved bound")
    a.set_yscale("log")
    a.set_xlabel(r"$n$ (the family has $2n$ agents)")
    a.set_ylabel("cost units")
    # lower right: both series rise to the right, so the upper left is where
    # the steep exact-delay curve runs
    a.legend(frameon=False, loc="lower right")
    style(a)

    share_ex = [float(ex[n]["recovered_share"]) for n in n_ex]
    share_ub = [float(bd[n]["cover"]) / float(bd[n]["delay_lower_bound"])
                for n in n_bd]
    b.axhspan(1.0, 1.35, color=GRID, alpha=.55, zorder=0)
    b.annotate("bound above 1: no information", (1.2, 1.16), ha="left",
               va="center", color=INK2, fontsize=6.5)
    b.plot(n_ex, share_ex, color=SERIES[0], linewidth=1.1, marker="o",
           markersize=3.4, label="exact share")
    b.plot(n_bd, share_ub, color=SERIES[0], linewidth=1.1, linestyle="--",
           marker="o", markersize=3.4, markerfacecolor=SURFACE,
           label="upper bound on the share")
    b.axhline(1.0, color=INK2, linewidth=.7)
    b.set_ylim(0, 1.35)
    b.set_xlabel(r"$n$")
    b.set_ylabel(r"$\mathrm{EWMVC}(F^*,\Delta)/D(I_n)$")
    # Below the band and left of where the dashed bound descends: the exact
    # share has already fallen past 0.25 by n = 2, so this block of the panel
    # holds no data at all.
    b.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.10, 0.72))
    style(b)

    save(fig, "fig-corridor.png")


def ladder():
    """The four bounds on each comparison instance, ordered by the strongest."""
    main = {key(r): r for r in read("main.csv")}
    dual = {key(r): r for r in read("main.dual.csv")}
    eecbs = {key(r): r for r in read("eecbs_best.csv")}
    bcp2 = {key(r): r for r in read("bcp2_e2.csv") if r["status"] == "ok"}
    ks = [k for k in bcp2 if k in main]

    def sic(k):
        return float(main[k]["SIC"])

    series = [
        ("relaxation, BCP2", SERIES[2], "-",
         [float(bcp2[k]["bcp2_dual"]) - sic(k) for k in ks]),
        ("search bound, EECBS", SERIES[1], "-",
         [float(eecbs[k]["eecbs_lb"]) - sic(k) for k in ks]),
        ("pairwise bound", SERIES[0], "-",
         [float(dual[k]["L"]) - sic(k) for k in ks]),
        ("cardinal, unit weights", INK2, "--",
         [float(dual[k]["beta2"]) for k in ks]),
    ]
    order = np.argsort(series[0][3])

    # a main text figure: the width its sibling figures use, so it scales to
    # one SCITEPRESS column at the same effective type size
    fig, ax = plt.subplots(figsize=(5.3, 3.0))
    x = np.arange(1, len(ks) + 1)
    for label, color, ls, vals in series:
        v = np.array(vals, dtype=float)[order]
        ax.plot(x, np.maximum(v, 0.5), color=color, linewidth=1.15,
                linestyle=ls,
                label=f"{label}, median {np.median(vals):g}")
    ax.set_yscale("log")
    ax.set_xlim(1, len(ks))
    ax.set_xlabel("the 150 comparison instances, ordered by the relaxation")
    ax.set_ylabel(r"proved increment $L-\mathrm{SIC}$ (cost units)")
    # above the axes: at one column wide every in-axes corner is crossed by one
    # of the four series at some point along the 150
    ax.legend(frameon=False, ncol=2, fontsize=7,
              bbox_to_anchor=(0, 1.02, 1, 0.14), loc="lower left",
              mode="expand", borderaxespad=0, columnspacing=1.2,
              handlelength=1.8)
    style(ax)
    save(fig, "fig-ladder.png")


def regime():
    """Recovery against difficulty, on the axes the reported slope was fitted on.

    The model of Section 6 is an ordinary least squares of logit(rho_hat) on
    log10(e) over configuration medians, with a fixed effect for each map but
    one.  A single line through the cloud would not be that model, so the fit is
    drawn as it was estimated: one line per map, sharing the slope and differing
    only in intercept.  Plotting rho_hat on a logit axis makes those lines
    straight, which is the point of the transform and shows the reader what was
    assumed rather than only what was concluded.
    """
    from collections import defaultdict

    rows = [r for r in read("main.csv")
            if r["status_primal"] == "ok" and (r.get("rho_hat") or "").strip()]
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["map"], int(float(r["k"])))].append(r)

    inst_x, inst_y = [], []
    for r in rows:
        c, rho = num(r, "c"), num(r, "rho_hat")
        if c and c > 0 and rho and 0 < rho < 1:
            inst_x.append(c)
            inst_y.append(rho)

    cfg = []
    for (map_name, _k), group in grouped.items():
        c = float(np.median([num(r, "c") for r in group]))
        rho = float(np.median([num(r, "rho_hat") for r in group]))
        if c > 0 and rho > 0:
            clipped = min(max(rho, 1e-3), 1 - 1e-3)
            cfg.append((map_name, np.log10(c), float(np.log(clipped / (1 - clipped))),
                        c, rho))

    maps = sorted({m for m, _lx, _ly, _c, _r in cfg})
    design = np.array([[1.0, lx] + [float(m == name) for name in maps[1:]]
                       for m, lx, _ly, _c, _r in cfg])
    response = np.array([ly for _m, _lx, ly, _c, _r in cfg])
    beta = np.linalg.lstsq(design, response, rcond=None)[0]
    slope = float(beta[1])

    # a main text figure: drawn at the width the sibling figures use, so it
    # scales to one SCITEPRESS column at the same effective type size
    fig, ax = plt.subplots(figsize=(5.3, 2.9))
    ax.scatter(inst_x, inst_y, s=9, color=INK2, alpha=.22, linewidths=0,
               zorder=1, label=f"one instance ($n={len(inst_x)}$)")
    for j, name in enumerate(maps):
        xs = np.array([lx for m, lx, _ly, _c, _r in cfg if m == name])
        if xs.size < 2:
            continue
        intercept = beta[0] + (beta[1 + j] if j else 0.0)
        gx = np.linspace(xs.min(), xs.max(), 60)
        gy = 1 / (1 + np.exp(-(intercept + slope * gx)))
        ax.plot(10 ** gx, gy, color=SERIES[1], linewidth=1.0, alpha=.85,
                zorder=2, label="fit, one line per map" if j == 0 else None)
    ax.scatter([c for _m, _lx, _ly, c, _r in cfg],
               [r for _m, _lx, _ly, _c, r in cfg],
               s=34, color=SERIES[0], alpha=.95, linewidths=.5,
               edgecolors=SURFACE, zorder=3,
               label=f"configuration median ($n={len(cfg)}$)")
    ax.set_xscale("log")
    # the fit is linear in log-odds, so on a log axis it is a gentle curve;
    # a logit axis would straighten it at the cost of unreadable ticks
    ax.set_yscale("log")
    ax.set_xlabel(r"observed relative excess $e=(U-\mathrm{SIC})/\mathrm{SIC}$")
    ax.set_ylabel(r"observed recovery $\widehat\rho$")
    # mathtext, so the sign is a real minus rather than a hyphen, matching the
    # body text where the same slope is quoted
    ax.set_title(f"shared slope ${slope:.2f}$ in log-odds per decade of $e$",
                 loc="left", color=INK2)
    ax.legend(frameon=False, loc="lower left", fontsize=6.8)
    style(ax)
    save(fig, "fig-regime.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    factorization()
    corridor()
    ladder()
    regime()
