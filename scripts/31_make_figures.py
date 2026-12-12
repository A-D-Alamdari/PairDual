#!/usr/bin/env python3
"""The three figures.

  fig1_ceiling_vs_congestion   sum(Delta) / (U - SIC) against (U - SIC) / SIC,
                               one point per instance -- the main figure
  fig2_recovered_vs_congestion rho_hat against congestion
  fig3_sigma_comparison        sigma in {2,3,4} on the congested configurations

Color follows the data-viz rules: scatter uses the all-pairs pairlist, where
only three categorical slots clear the CVD floors, so per-map identity is
carried by small multiples (one panel per map, one series color) rather than
by an eleven-color legend.  sigma is exactly three series, so it uses slots
1-3 directly.  These are print figures for a document and commit to one light
surface rather than shipping a dark variant.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

# REPRODUCIBLE PDFs.  matplotlib stamps /CreationDate into every PDF it writes,
# so two runs over identical data produced identical PIXELS and different BYTES:
# the difference is exactly seven
# contiguous bytes per file, the digits of the date, at equal file length.  A
# packaging check that diffs the artifacts therefore reported every figure as
# changed on every run, which is a check that cannot fail usefully.
#
# matplotlib honors SOURCE_DATE_EPOCH (the reproducible-builds convention), and
# it must be in the environment BEFORE the PDF backend writes -- hence here,
# above `import matplotlib`, and not inside a function.
#
# WHY THIS LAYER AND NOT `reproduce.sh`.  `reproduce.sh` does not invoke the
# figure scripts at all; the figures are built by a wrapper script
# that calls this module directly, as does anyone regenerating one figure by
# hand.  Setting it in a shell wrapper would leave every one of those paths
# non-reproducible while appearing to fix the problem.  Setting it here makes
# the property belong to the figure generator, which is where it is claimed.
#
# `setdefault`, not assignment: a build system that pins its own date -- the
# usual reason SOURCE_DATE_EPOCH exists -- keeps it.  The fallback is a fixed
# instant chosen only for being fixed; nothing reads it as a real date, and the
# figures' actual provenance is PROVENANCE.json beside them.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")   # 2025-01-01T00:00:00Z

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import ROOT, load_rows  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#dcdcd6"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # validated all-pairs for three
MARK = dict(s=26, linewidths=0.5, edgecolors=SURFACE, alpha=0.85)

# One column of a two-column document is about 3.4 inches.  F1 and F2 are drawn at
# that size so that "readable at one column width" is a property of the figure
# rather than a hope about the person placing it.
COL_W = 3.4

# Eleven maps is far more than the three categorical slots that clear the
# color-vision floors, so map identity is carried by MARKER SHAPE, which has no
# such limit, and color is used only to separate the shapes that read alike.
MAP_MARKER = {
    "random-32-32-20": ("o", 0), "room-32-32-4": ("s", 1),
    "empty-32-32": ("^", 2), "maze-32-32-2": ("v", 0),
    "den312d": ("D", 1), "den520d": ("P", 2),
    "warehouse-10-20-10-2-1": ("X", 0), "ost003d": ("<", 1),
    "brc202d": (">", 2), "Berlin_1_256": ("h", 0), "Paris_1_256": ("*", 1),
}


def marker_for(m):
    return MAP_MARKER.get(m, ("o", 0))


def style(ax, xlabel, ylabel, title=None):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=6)


def num(row, col):
    v = row.get(col)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def usable(rows):
    return [r for r in rows if r.get("status") in (None, "", "ok")]


def points(rows, xcol, ycol):
    xy = [(num(r, xcol), num(r, ycol)) for r in rows]
    xy = [(x, y) for x, y in xy if x is not None and y is not None]
    return [p[0] for p in xy], [p[1] for p in xy]


def facet(rows, xcol, ycol, xlabel, ylabel, headline, path, ymax=None):
    maps = sorted({r["map"] for r in rows})
    n = len(maps) + 1
    ncol = min(4, n)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.7 * nrow),
                             squeeze=False, facecolor=SURFACE, layout="constrained")
    flat = [ax for row in axes for ax in row]

    allx, ally = points(rows, xcol, ycol)
    if not allx:
        raise SystemExit(f"no usable points for {ycol} vs {xcol}")
    xhi = max(allx) * 1.05
    yhi = ymax if ymax is not None else max(ally) * 1.05

    ax = flat[0]
    ax.scatter(allx, ally, color=SERIES[0], **MARK)
    style(ax, xlabel, ylabel, f"all maps  (n={len(allx)})")
    ax.set_xlim(0, xhi)
    ax.set_ylim(0, yhi)

    for i, m in enumerate(maps, start=1):
        ax = flat[i]
        xs, ys = points([r for r in rows if r["map"] == m], xcol, ycol)
        ax.scatter(xs, ys, color=SERIES[0], **MARK)
        style(ax, xlabel if i >= n - ncol else "", ylabel if i % ncol == 0 else "", m)
        ax.tick_params(labelleft=(i % ncol == 0), labelbottom=(i >= n - ncol))
        ax.set_xlim(0, xhi)
        ax.set_ylim(0, yhi)
    for ax in flat[n:]:
        ax.set_visible(False)

    fig.suptitle(headline, color=INK, fontsize=12, x=0.01, ha="left")
    fig.savefig(path + ".png", dpi=200, facecolor=SURFACE)
    fig.savefig(path + ".pdf", facecolor=SURFACE)
    plt.close(fig)
    return path + ".png"


def scatter_by_map(rows, xcol, ycol, xlabel, ylabel, headline, path,
                   ymax=None, logx=True):
    """One point per instance, one marker per map, log x.  F1 and F2."""
    maps = sorted({r["map"] for r in rows}, key=lambda m: list(MAP_MARKER).index(m)
                  if m in MAP_MARKER else 99)
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95), facecolor=SURFACE,
                           layout="constrained")
    n = 0
    for m in maps:
        xs, ys = points([r for r in rows if r["map"] == m], xcol, ycol)
        if logx:
            keep = [(x, y) for x, y in zip(xs, ys) if x > 0]
            xs = [p[0] for p in keep]
            ys = [p[1] for p in keep]
        if not xs:
            continue
        n += len(xs)
        mk, ci = marker_for(m)
        ax.scatter(xs, ys, marker=mk, color=SERIES[ci], s=13, linewidths=0.4,
                   edgecolors=SURFACE, alpha=0.8, label=m, zorder=3)
    if not n:
        raise SystemExit(f"no usable points for {ycol} vs {xcol}")
    if logx:
        ax.set_xscale("log")
    style(ax, xlabel, ylabel)
    if ymax is not None:
        ax.set_ylim(0, ymax)
    ax.set_title(headline, color=INK, fontsize=8, loc="left", pad=4)
    # below the axes, not inside them: at one column width there is no corner
    # of this scatter that is reliably empty, and a legend over data is a defect
    leg = ax.legend(frameon=False, fontsize=4.9, ncol=3, loc="upper center",
                    bbox_to_anchor=(0.5, -0.17), handletextpad=0.2,
                    columnspacing=0.7, labelspacing=0.3)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.savefig(path + ".png", dpi=300, facecolor=SURFACE)
    fig.savefig(path + ".pdf", facecolor=SURFACE)
    plt.close(fig)
    return path + ".png"


def certification_figure(rows, path, min_budget=120.0):
    """F3: the gap reported today against the gap this bound certifies.

    Configurations below `min_budget` are left out and counted in the subtitle,
    not dropped in silence: the calibration run used 10 s + 10 s on instances of
    10 to 120 agents, which is a different experiment from the characterization
    and would otherwise make up half the rows of a figure about it.
    """
    import statistics as st

    per = {}
    excluded = set()
    for r in rows:
        if r.get("status") != "ok" or str(r.get("sigma")) not in ("2", "2.0"):
            continue
        sic, L, U = num(r, "SIC"), num(r, "L"), num(r, "U")
        if None in (sic, L, U) or not sic or not L:
            continue
        b = float(r.get("primal_budget") or 0)
        key = (r["map"], int(float(r["k"])), b)
        if b < min_budget:
            excluded.add(key)
            continue
        per.setdefault(key, []).append(((U - sic) / sic, (U - L) / L))
    entries = []
    for key, v in per.items():
        today = st.median([a for a, _ in v])
        withb = st.median([b for _, b in v])
        if today <= 0:
            continue
        entries.append((today, withb, key))
    if not entries:
        return None
    entries.sort(key=lambda t: t[0])
    n_closed = sum(1 for _t, w, _k in entries if w <= 0)

    # a certified gap of exactly zero (L == U, the bound closed the instance)
    # has no place on a log axis; it is drawn on the floor and said so
    floor = min([w for _t, w, _k in entries if w > 0]
                + [t for t, _w, _k in entries]) / 3.0
    h = max(2.6, 0.145 * len(entries) + 1.15)
    fig, ax = plt.subplots(figsize=(COL_W * 2.0, h), facecolor=SURFACE,
                           layout="constrained")
    ys = range(len(entries))
    for y, (today, withb, _key) in zip(ys, entries):
        ax.plot([withb if withb > 0 else floor, today], [y, y],
                color=GRID, linewidth=1.6, zorder=1)
    ax.scatter([t for t, _, _ in entries], list(ys), s=24, color=SERIES[1],
               label="reported today   (U - SIC) / SIC", zorder=3,
               edgecolors=SURFACE, linewidths=0.4)
    solid = [(w, y) for y, (_t, w, _k) in zip(ys, entries) if w > 0]
    ax.scatter([w for w, _ in solid], [y for _, y in solid], s=24,
               color=SERIES[0], label="certified here   (U - L) / L", zorder=3,
               edgecolors=SURFACE, linewidths=0.4)
    zero = [y for y, (_t, w, _k) in zip(ys, entries) if w <= 0]
    if zero:
        ax.scatter([floor] * len(zero), zero, s=30, facecolors="none",
                   edgecolors=SERIES[0], linewidths=1.0, zorder=3,
                   label="certified gap is exactly zero")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([f"{m}  k={k}  {int(b)}s" for _, _, (m, k, b) in entries],
                       fontsize=5.6, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(left=floor / 1.6)
    style(ax, "optimality gap  (log scale)", "")
    ax.set_ylim(-0.8, len(entries) - 0.2)
    sub = (f"{len(entries)} configurations at a primal budget of "
           f"{int(min_budget)}s or more"
           + (f";\n{len(excluded)} configurations at a smaller budget "
              f"(the calibration run) are not shown" if excluded else "")
           + (f"; {n_closed} closed exactly" if n_closed else ""))
    ax.set_title("F3  how much of the reported gap is certified away\n" + sub,
                 color=INK, fontsize=8.5, loc="left", pad=4)
    leg = ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.savefig(path + ".png", dpi=300, facecolor=SURFACE)
    fig.savefig(path + ".pdf", facecolor=SURFACE)
    plt.close(fig)
    return path + ".png"


def sigma_figure(rows, path):
    sigmas = sorted({int(float(r["sigma"])) for r in rows if r.get("sigma")})
    configs = sorted({(r["map"], int(float(r["k"]))) for r in rows},
                     key=lambda t: (t[0], t[1]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE,
                                   layout="constrained")
    width = 0.8 / max(1, len(sigmas))
    xs = range(len(configs))
    import statistics

    for si, s in enumerate(sigmas):
        vals, vals2 = [], []
        for m, k in configs:
            g = [r for r in rows
                 if r["map"] == m and int(float(r["k"])) == k
                 and int(float(r["sigma"])) == s]
            bound = [max(num(r, "lam") or 0, num(r, "group_bound") or 0) for r in g]
            grp = [num(r, "group_bound") or 0 for r in g]
            vals.append(statistics.median(bound) if bound else 0)
            vals2.append(statistics.median(grp) if grp else 0)
        off = [x + si * width - 0.4 + width / 2 for x in xs]
        ax1.bar(off, vals, width * 0.92, color=SERIES[si % 3], label=f"sigma={s}", zorder=2)
        ax2.bar(off, vals2, width * 0.92, color=SERIES[si % 3], label=f"sigma={s}", zorder=2)

    labels = [f"{m}\nk={k}" for m, k in configs]
    for ax, ylab, title in (
        (ax1, "median L - SIC", "bound actually used: max(lambda, sum_C Delta_C)"),
        (ax2, "median sum_C Delta_C", "disjoint-group family alone"),
    ):
        style(ax, "", ylab, title)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=7, color=INK2)
        ax.set_xlim(-0.5, len(configs) - 0.5)
        ax.margins(y=0.12)
    handles, labs = ax1.get_legend_handles_labels()
    leg = fig.legend(handles, labs, frameon=False, fontsize=9, ncol=len(sigmas),
                     loc="upper right", bbox_to_anchor=(0.99, 1.0))
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.suptitle("group size sigma on the congested configurations",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.savefig(path + ".png", dpi=200, facecolor=SURFACE)
    fig.savefig(path + ".pdf", facecolor=SURFACE)
    plt.close(fig)
    return path + ".png"


# ===================================================== the method's two figures

# Section 3 fixes both reference lines: a bound is strong only if it recovers at
# least a quarter AND the instance is congested by at least one percent.  A
# large rho_hat to the left of the vertical line records that the instance had
# almost nothing to recover, not that the bound is strong.
RHO_LINE = 0.25
C_LINE = 0.01


def recovery_figure(rows, path, xcol="c"):
    """Figure 2: two panels on one logarithmic congestion axis."""
    maps = sorted({r["map"] for r in rows},
                  key=lambda m: list(MAP_MARKER).index(m)
                  if m in MAP_MARKER else 99)
    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=(COL_W, COL_W * 1.55), facecolor=SURFACE,
        sharex=True, layout="constrained")

    n = 0
    for m in maps:
        sub = [r for r in rows if r["map"] == m]
        mk, ci = marker_for(m)
        for ax, ycol in ((ax_a, "rho_hat"), (ax_b, "ceiling_pairs")):
            xs, ys = points(sub, xcol, ycol)
            keep = [(x, y) for x, y in zip(xs, ys) if x > 0]
            if not keep:
                continue
            ax.scatter([p[0] for p in keep], [p[1] for p in keep], marker=mk,
                       color=SERIES[ci], s=13, linewidths=0.4,
                       edgecolors=SURFACE, alpha=0.8, label=m, zorder=3)
        n += len(sub)
    if not n:
        raise SystemExit("no usable rows for the recovery figure")

    ax_a.axhline(RHO_LINE, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=2)
    for ax in (ax_a, ax_b):
        ax.axvline(C_LINE, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=2)
    ax_a.set_xscale("log")
    ax_a.set_ylim(0, 1.02)
    style(ax_a, "", r"$\hat{\rho}(b)$   $(L-\mathrm{SIC})/(U-\mathrm{SIC})$")
    style(ax_b, r"congestion  $c(b)=(U-\mathrm{SIC})/\mathrm{SIC}$",
          r"$q_{\mathrm{pair}}$   $\sum\hat{\Delta}_{ij}/(U-\mathrm{SIC})$")
    ax_a.set_title("(a)  recovered", color=INK, fontsize=8, loc="left", pad=3)
    ax_b.set_title("(b)  available from pairs", color=INK, fontsize=8,
                   loc="left", pad=3)
    ax_a.annotate(f"{RHO_LINE:g}", xy=(0.995, RHO_LINE), xycoords=("axes fraction", "data"),
                  ha="right", va="bottom", fontsize=5.5, color=INK2)

    handles, labels = ax_a.get_legend_handles_labels()
    leg = ax_b.legend(handles, labels, frameon=False, fontsize=4.9, ncol=3,
                      loc="upper center", bbox_to_anchor=(0.5, -0.24),
                      handletextpad=0.2, columnspacing=0.7, labelspacing=0.3)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.savefig(path, facecolor=SURFACE)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=300, facecolor=SURFACE)
    plt.close(fig)
    return path


def certification_paper_figure(rows, path, xcol="c"):
    """Figure 3: the reported ratio against the supported one, per configuration."""
    import statistics as st

    per = {}
    for r in rows:
        sic, L, U = num(r, "SIC"), num(r, "L"), num(r, "U")
        if None in (sic, L, U) or not sic or not L:
            continue
        per.setdefault((r["map"], int(float(r["k"]))), []).append(
            ((U - sic) / sic, (U - L) / L))
    entries = sorted(
        ((st.median([a for a, _ in v]), st.median([b for _, b in v]), key)
         for key, v in per.items() if st.median([a for a, _ in v]) > 0),
        key=lambda t: t[0])
    if not entries:
        return None

    floor = min([w for _t, w, _k in entries if w > 0]
                + [t for t, _w, _k in entries]) / 3.0
    # E2 produces about fifteen configurations, which is a 3.5 inch figure.  The
    # cap only matters when this is drawn over the whole merged set.
    h = min(9.0, max(2.4, 0.17 * len(entries) + 1.0))
    fig, ax = plt.subplots(figsize=(COL_W, h), facecolor=SURFACE,
                           layout="constrained")
    ys = range(len(entries))
    for y, (today, withb, _k) in zip(ys, entries):
        ax.plot([withb if withb > 0 else floor, today], [y, y],
                color=GRID, linewidth=1.5, zorder=1)
    ax.scatter([t for t, _, _ in entries], list(ys), s=18, color=SERIES[1],
               zorder=3, edgecolors=SURFACE, linewidths=0.4,
               label=r"reported today  $(U-\mathrm{SIC})/\mathrm{SIC}$")
    solid = [(w, y) for y, (_t, w, _k) in zip(ys, entries) if w > 0]
    ax.scatter([w for w, _ in solid], [y for _, y in solid], s=18,
               color=SERIES[0], zorder=3, edgecolors=SURFACE, linewidths=0.4,
               label=r"supported here  $(U-L)/L$")
    zero = [y for y, (_t, w, _k) in zip(ys, entries) if w <= 0]
    if zero:
        ax.scatter([floor] * len(zero), zero, s=22, facecolors="none",
                   edgecolors=SERIES[0], linewidths=0.9, zorder=3,
                   label="supported ratio is zero")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([f"{m} k={k}" for _, _, (m, k) in entries],
                       fontsize=5.2, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(left=floor / 1.6)
    ax.set_ylim(-0.8, len(entries) - 0.2)
    style(ax, "optimality gap (log)", "")
    # offset in inches, not axes fractions: an axes-fraction offset on a tall
    # figure puts the legend an inch and a half below the plot
    leg = ax.legend(frameon=False, fontsize=5.4, loc="upper center",
                    bbox_to_anchor=(0.5, -0.55 / h), ncol=1, handletextpad=0.2)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.savefig(path, facecolor=SURFACE)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=300, facecolor=SURFACE)
    plt.close(fig)
    return path



# --------------------------------------------------------------- provenance
# Which population each figure was drawn from, written beside the figures.
# Section 6 claims fig:facets decomposes fig:recovery, and that claim is only
# true if both came from the same rows -- which is checkable only if the source
# is recorded at draw time.  check_paper.py asserts it.
PROV = {}


def note_source(name, path, rows, extra=None):
    PROV[name] = {"source": os.path.relpath(path, ROOT), "rows": len(rows),
                  **(extra or {})}


def write_provenance(outdir):
    if not PROV:
        return
    import json as _json
    p = os.path.join(outdir, "PROVENANCE.json")
    old = {}
    if os.path.exists(p):
        try:
            old = _json.load(open(p))
        except Exception:
            old = {}
    old.update(PROV)
    with open(p, "w") as fh:
        _json.dump(old, fh, indent=1, sort_keys=True)
    print(f"  provenance -> {os.path.relpath(p, ROOT)}")

def paper_figures(args):
    """figures/recovery.pdf and figures/certification.pdf, from E2."""
    rows = load_rows(args.main)
    xcol = "c"
    if rows:
        both = [r for r in rows if r.get("status_dual") == "ok"
                and r.get("status_primal") == "ok"]
    else:
        # E2 has not run; draw from the merged set so the figures exist and are
        # checkable, labeled with where they came from
        both = [r for r in usable(load_rows(args.merged))
                if str(r.get("sigma")) in ("2", "2.0")]
        xcol = "congestion"
        print(f"  NOTE: {args.main} is absent; drawing from {args.merged} "
              f"instead. These are NOT E2's figures.")
    if not both:
        raise SystemExit("no rows with both sides finished")
    note_source("recovery", args.main if rows else args.merged, both,
                {"maps": sorted({r["map"] for r in both})})
    note_source("certification", args.main if rows else args.merged, both)
    os.makedirs(args.latexdir, exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)
    # CERTIFICATION IS AN ANALYSIS ARTIFACT, NOT A DELIVERABLE, and it is written to `--outdir` beside the other analysis figures
    # rather than into the method's figure directory.  No `.tex` inputs it: a
    # grep for \includegraphics over `src/` finds exactly two figures,
    # `figures/recovery` and `figures/facets-recovery`.  That is precisely the
    # position figA1 occupies: no .tex includes it, so shipping it
    # would put an unreferenced file in the submission package.  It is a
    # useful analysis artifact and a useless deliverable, so it is treated the
    # same way as figA1 and written outside the method's figure directory.
    #
    # Its provenance entry stays in the method's PROVENANCE.json, which is not an
    # inconsistency: that file already records `facets-ceiling` for figA1, which
    # is likewise generated and not shipped.  Provenance covers what was drawn,
    # not what was delivered.
    made = [recovery_figure(both, os.path.join(args.latexdir, "recovery.pdf"), xcol),
            certification_paper_figure(
                both, os.path.join(args.outdir, "certification.pdf"), xcol)]
    for p in made:
        if p:
            print("wrote", p, "and", os.path.splitext(p)[0] + ".png")
    print(f"  drawn over {len(both)} instances where both sides finished")
    write_provenance(args.latexdir)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merged", default=os.path.join(ROOT, "results", "merged.csv"),
                    help="30_analyze.py --merge output; the source for F1-F4")
    ap.add_argument("--breadth", default=os.path.join(ROOT, "results", "breadth.csv"))
    ap.add_argument("--groups", default=os.path.join(ROOT, "results", "groups.csv"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "figures"))
    ap.add_argument("--facets", action="store_true",
                    help="also write the per-map small multiples")
    ap.add_argument("--latex", action="store_true",
                    help="write figures/recovery.pdf and figures/certification.pdf")
    ap.add_argument("--main", default=os.path.join(ROOT, "results", "main.csv"))
    ap.add_argument("--latexdir", default=os.path.join(ROOT, "latex", "figures"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.latex:
        paper_figures(args)
        return

    os.makedirs(args.outdir, exist_ok=True)
    merged = usable(load_rows(args.merged))
    sig2 = [r for r in merged if str(r.get("sigma")) in ("2", "2.0")]
    if args.dry_run:
        print(f"31_make_figures: merged={len(merged)} usable rows from {args.merged}")
        print("  F1 ceiling vs congestion, F2 rho_hat vs congestion, "
              "F3 certification dumbbell, F4 sigma (only if sigma > 2 rows exist)")
        print("  estimated wall clock: seconds")
        return
    if not merged:
        raise SystemExit(f"no usable rows in {args.merged}; run 30_analyze.py --merge first")

    made = []
    made.append(scatter_by_map(
        sig2, "congestion", "ceiling_pairs",
        "congestion  (U - SIC) / SIC",
        "ceiling  sum(Delta) / (U - SIC)",
        "F1  the most any cover of H could give",
        os.path.join(args.outdir, "fig1_ceiling_vs_congestion"),
    ))
    made.append(scatter_by_map(
        sig2, "congestion", "rho_hat",
        "congestion  (U - SIC) / SIC",
        "rho_hat  (L - SIC) / (U - SIC)",
        "F2  bound actually recovered",
        os.path.join(args.outdir, "fig2_recovered_vs_congestion"),
        ymax=1.02,
    ))
    f3 = certification_figure(sig2, os.path.join(args.outdir, "fig3_certification"))
    if f3:
        made.append(f3)

    have_sigma = {int(float(r["sigma"])) for r in merged if r.get("sigma")}
    if len(have_sigma) > 1:
        keys = {(r["map"], r["k"]) for r in merged
                if r.get("sigma") and int(float(r["sigma"])) > 2}
        made.append(sigma_figure(
            [r for r in merged if (r["map"], r["k"]) in keys],
            os.path.join(args.outdir, "fig4_sigma_comparison")))
    else:
        print("skipping F4: the merged set has no sigma > 2 rows")

    if args.facets:
        # THE FACETS ARE E2's, NOT merged.csv's.
        #
        # Section 6 says fig:facets "repeats the first panel as small
        # multiples, one per map".  The first panel is drawn from E2's
        # main.csv; merged.csv is a DIFFERENT population -- 670 rows at
        # `node_limit = 10000` over 11 maps, while Section 4 fixes N_max = 2000
        # and the campaign runs 6 maps; drawing the facets from it would pool
        # across parameter sets.  main.csv names congestion `c`; merged.csv
        # names it `congestion`.
        frows, fx = sig2, "congestion"
        e2 = [r for r in load_rows(args.main)
              if r.get("status_dual") == "ok" and r.get("status_primal") == "ok"]
        if e2:
            frows, fx = e2, "c"
            print(f"  facets: {len(e2)} rows from {args.main} (E2)")
        else:
            print(f"  facets: NOTE -- {args.main} is absent, falling back to "
                  f"{args.merged}, which is node_limit=10000 and NOT E2's "
                  f"population. These are not the method's facets.")
        note_source("facets-recovery", args.main if e2 else args.merged, frows,
                    {"maps": sorted({r["map"] for r in frows})})
        note_source("facets-ceiling", args.main if e2 else args.merged, frows)
        made.append(facet(
            frows, fx, "ceiling_pairs",
            "congestion  (U - SIC) / SIC", "ceiling  sum(Delta) / (U - SIC)",
            "per map: the most any cover of H could give",
            os.path.join(args.outdir, "figA1_ceiling_facets")))
        made.append(facet(
            frows, fx, "rho_hat",
            "congestion  (U - SIC) / SIC", "rho_hat  (L - SIC) / (U - SIC)",
            "per map: bound actually recovered",
            os.path.join(args.outdir, "figA2_recovered_facets"), ymax=1.0))
    for p in made:
        print("wrote", p, "and", p[:-4] + ".pdf")
    write_provenance(args.outdir)


if __name__ == "__main__":
    main()
