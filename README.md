# PairDual

PairDual computes a lower bound `L` on the optimal sum of costs of a
Multi-Agent Path Finding (MAPF) instance from the exact optimal delays of small
sub-instances (pairs of agents), and uses it to certify how far a plan returned
by a large-scale solver can be from optimal. For an instance `I` it reports the
sum of individual shortest-path costs `SIC(I)`, the certified bound
`L(I) = SIC(I) + max(lambda, sum_C Delta_C)`, the cost `U(I)` of the best plan found
by LaCAM3 and MAPF-LNS2, the certified gap `(U - L) / L`, and the recovery
`rho_hat = (L - SIC) / (U - SIC)`. Here `Delta_ij` is the interaction delay of a
pair, `lambda` is a lower bound on the edge-weighted minimum vertex cover of the
graph of positive pair delays, and the `Delta_C` are delays of pairwise-disjoint
groups; the two alternatives are never added. The repository also contains the
corridor construction showing that this pairwise bound can certify only a `1/n`
fraction of the interaction delay, and the code that measures it on benchmark
instances.

## Requirements

| component | version used for the published results |
|---|---|
| OS | Linux (x86-64) |
| Python | 3.12.3 |
| numpy | 1.26.4 |
| scipy | 1.11.4 (`scipy.optimize.milp`/HiGHS is load-bearing; keep the pin) |
| matplotlib | 3.6.3 (figures only; built from source on Python 3.12) |
| pytest, ruff | 7.4.4, any recent ruff (tests; ruff is an optional linter) |
| C++ | g++ 13.3.0, cmake 3.28.3, Boost 1.83 (program_options, system, filesystem) |
| LaCAM3 | `55347c8a0f2601d2f8a1d822e47089e5f515542a` (primal solver) |
| MAPF-LNS2 | `1369823` (primal solver) |
| CBSH2-RTC | `a834df1` (optimal solver for calibration) |
| EECBS | `06ec70585dc4ad73177580a4ef91138335fd4d24` (search-bound baseline) |
| bcp-mapf / bcp2-mapf | `9b260a9` / `a47c15d` (branch-and-cut-and-price baseline; `bcp2-mapf` is needed only to re-run `scripts/51_run_bcp2.py`; `bcp-mapf` produced the stored `results/bcp_probe.csv` and is not run by any script) |


Each external solver is distributed under its own license and is fetched, not
redistributed.

## Installation

```bash
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install -r requirements.txt          # numpy, scipy, matplotlib (pinned)
python3 -m pip install -r requirements-dev.txt      # pytest, ruff (to run the checks)
python3 scripts/01_fetch_benchmarks.py              # downloads the MovingAI maps and scenarios, sha256-checked
python3 scripts/04_verify_benchmarks.py --archives  # every fetched file against data/benchmark_manifest.json
bash    scripts/02_build_external.sh                # clones and builds the four solvers at the pinned revisions
bash    scripts/03_build_cpp.sh                     # optional C++ two-agent solver (faster pair search)
python3 scripts/03_precompute.py                    # distance tables for data/cache (skips the 110 stored rows; the rest are built on demand)
export PATH="$PWD/bin:$PATH"
pairdual env                                        # confirms the pins match what is installed
```

`data/cache` (derived distance tables), `data/plans` (derived plan caches), `external/` (solver
checkouts) and the MovingAI benchmark files (`data/maps_raw`, `data/scen_raw`, `data/mapf-*.zip`) are not part of the
repository; the commands above recreate them.

### Benchmark data

The MovingAI MAPF benchmark (Stern et al., SoCS 2019, <https://movingai.com/benchmarks/mapf.html>) is the work of its own
authors and is used under their terms; this repository does not redistribute it. `scripts/01_fetch_benchmarks.py`
downloads the three archives (`mapf-map.zip`, `mapf-scen-random.zip`, `mapf-scen-even.zip`, about 19 MB, 1,683 files)
and checks each archive against a pinned SHA-256. `data/benchmark_manifest.json` lists the archives and, for every file
inside them, its path, size and SHA-256 as used for the published results; `scripts/04_verify_benchmarks.py [--archives]`
compares the files on disk with it and exits non-zero on any missing, differing or unlisted file, so you can confirm
that what you fetched is byte-identical to what produced the published results. The experiments that stage instances for
an external solver recreate their staging copies on demand.

## Reproducing the results

One instance (the dual side, then ten primal seeds; default row `maze-32-32-2`, `k = 13`):

```bash
./reproduce.sh                               # or: ./reproduce.sh <map> <k> <scenario>
```

One full configuration of the main campaign (a map and agent count, ten scenarios; `--dry-run` first prints the matrix and a time estimate):

```bash
python3 scripts/24_run_main.py --dry-run --maps maze-32-32-2 --agents 13
python3 scripts/24_run_main.py --maps maze-32-32-2 --agents 13 --out results/my_main.csv
```

The complete campaign is `python3 scripts/24_run_main.py` after
`python3 scripts/23_run_congestion.py` and `... --select`; the other experiments
are listed by `pairdual --help` and in the table of result files below. The
primal phase is deliberately serial.

This repository contains the code only. The frozen result files (`results/`), the tables
(`tables/`) and figures (`figures/`) built from them, the raw data under `data/` (except
`data/benchmark_manifest.json`) are not published here; they are listed in `.gitignore`. Every step below that
reads them (the table, figure and verification scripts, `reproduce.sh`, 
and most of `tests/`) needs a local copy of those folders; without them, run the experiments
listed above to regenerate the results.

Rebuild every table and figure from the results, then run the consistency checks:

```bash
python3 scripts/33_make_tables.py         # tables/*.csv from results/
python3 scripts/46_revision_analysis.py   # remaining generated tables and figures
python3 scripts/54_extra_figures.py       # corridor, factorization, ladder, regime figures
python3 verify/check_numbers.py           # 225 numbers recomputed from results/
python3 verify/no_contradictions.py       # no result stated twice with different values
python3 -m pytest tests -m "not slow" -q  # fast set: 33 tests, about 4 minutes
python3 -m pytest tests -q                   # full suite: 55 tests, roughly 2-3 hours serially
```

Figures. `scripts/46_revision_analysis.py` and `scripts/54_extra_figures.py` regenerate the figures from the stored results. Eight of the ten figures (`fig-anytime`, `fig-corridor`, `fig-facets`, `fig-factorization`, `fig-ladder`, `fig-regime`, `fig-runtime`, `fig-thirdorder`) are regenerated byte for byte with the pinned matplotlib 3.6.3 linked against a system FreeType 2.13 (as in the stored figures); a matplotlib wheel bundling an older FreeType (2.6.1) differs by about one pixel in all ten, so compare figures by pixel tolerance in that case. Two are not: `fig-cover.png` and `fig-certified.png` in the stored set show the six primary maps only, colored by map, and the script that drew them is not part of this repository. The released script draws the same two plots with the primary and the large-map campaign together; its output is not part of the stored figure set and is not stored here; regenerating reproduces it. The points of the two stored figures were matched against `results/main.csv` (all 290 and 267 plottable rows, and no large-map rows), so the data are present; only the plotting code for these two figures is missing.

## Core scripts versus additional code

Scripts that produce the reported results:
- `scripts/23_run_congestion.py`, `24_run_main.py`: instance selection and the main campaign.
- `scripts/21_run_calibration.py`, `26_run_ablation.py`, `27_run_budget_e3.py`: calibration, ablations, budget sweep.
- `scripts/29_run_eecbs.py`, `55_eecbs_best.py`, `51_run_bcp2.py`, `45_run_pairdual_anytime.py`: baselines and anytime comparison.
- `scripts/25_run_hyper.py`, `28_run_scen_even.py`: hypergraph probes and the second scenario set.
- `scripts/47_overlap_null.py`, `49_graph_predictors.py`, `50_parallel_dual.py`, `run_timing_campaigns.sh`: overlap null model, structural predictors, parallel pair search and the driver for the two timing campaigns.
- `scripts/48_corridor_verify.py`, `53_corridor_variants.py`: the corridor family.
- `scripts/36_fetch_tracker.py`: public tracker records.
- `scripts/33_make_tables.py`, `37_make_stats.py`, `46_revision_analysis.py`, `54_extra_figures.py`: tables and figures.
- `verify/check_numbers.py`, `verify/no_contradictions.py`: checks of the reported numbers and tables.

Code beyond the reported results (not used for any reported number):
- `scripts/56_corridor_optimum.py`, `scripts/57_corridor_ilp.py`: attempts to measure the corridor optimum for n >= 4 (BCP2-MAPF; integer program with `gurobi_cl`).
- `verify/io_failure_paths.py`, `verify/oracles/realmap_check.py`, `verify/prop51_bounded.py`: robustness and validation checks of the artifact itself.
- `scripts/00_gate_sigma.py`, `10_run_groups.py`, `20_run_breadth.py`, `22_run_primal_budget.py`, `30_analyze.py`, `31_make_figures.py`, `gate.py`: feasibility gate, group-bound, breadth and budget studies (their result files `gate.csv`, `groups.csv`, `breadth.csv`, `primal_budget.csv` are read by none of the table, figure or number-check scripts), and the first analysis script, which produced the files in `figures/` and `results/figures/`.

## Repository layout

| path | contents |
|---|---|
| `pairdual/` | the method: instance handling, candidate filter, two-agent solver, group solver, vertex cover, bound, solver wrappers |
| `src_cpp/` | C++ port of the two-agent solver |
| `scripts/` | numbered experiment, analysis and figure scripts; `02_build_external.sh` builds the solvers |
| `bin/` | `pairdual`, the single entry point (`pairdual --help`) |
| `tests/` | unit tests and comparisons against independent oracles |
| `verify/` | independent oracles, and checks of stored results and of the reported numbers |
| `data/` | `benchmark_manifest.json` (checksums of the MovingAI files, which are fetched); the rest (reference data, the corridor instances, caches) is not in the repository |
| `gate.py`, `reproduce.sh` | feasibility gate, single-row reproduction |


## Third-party components

`scripts/02_build_external.sh` downloads and builds the first four solvers listed below at the stated revisions. None of their source is part of this repository, and their own terms apply to those components. The two `bcp` solvers are not fetched or built by any script here: they are invoked as separate programs only by the optional baseline `scripts/51_run_bcp2.py` (and `scripts/56_corridor_optimum.py`), and only if you build `bcp2-mapf` yourself.

| component | revision | license |
|---|---|---|
| LaCAM3 | `55347c8a0f2601d2f8a1d822e47089e5f515542a` | MIT (AIST) |
| MAPF-LNS2 | `1369823` | USC research license: educational, research and non-profit use without fee; commercial use needs written permission from the USC Stevens Center for Innovation (its `PIBT` folder is MIT) |
| CBSH2-RTC | `a834df1` | USC research license, as above |
| EECBS | `06ec70585dc4ad73177580a4ef91138335fd4d24` | USC research license, as above |
| bcp-mapf (baseline results only) | `9b260a9` | GPL-3.0; needs SCIP 9.2.0 (Apache-2.0) and a Gurobi license. No script in this repository runs it; its measurements are stored in `results/bcp_probe.csv`. |
| bcp2-mapf (optional, baseline only) | `a47c15d` | PolyForm Noncommercial 1.0.0; needs a Gurobi license. Run as a separate program by `pairdual/bcp2.py`; not shipped. |

**Research-only terms of three solvers.** MAPF-LNS2, CBSH2-RTC and EECBS are distributed by their authors under a University of Southern California research license: free for educational, research and non-profit use, with commercial use requiring written permission from the USC Stevens Center for Innovation. `scripts/02_build_external.sh` downloads them under those terms and this repository grants you no rights to them. If you cannot accept those terms you cannot build these three solvers, and therefore cannot re-run the experiments that depend on them: the primal improvement from MAPF-LNS2 (`U` in the full comparison), the optimal costs from CBSH2-RTC (calibration) and the EECBS lower-bound baseline. The bound itself (`pairdual/`, the pair search, the cover and `L`) and all stored results, tables, figures and checked numbers remain reproducible without them, and LaCAM3 (MIT) alone gives a primal solution.

The MovingAI benchmark maps and scenarios are not part of this repository; they are fetched from movingai.com and keep the terms of their own authors (see `Benchmark data` above and `LICENSE`).

## License

The code, scripts, tests and documentation of this repository are released under the MIT License (see `LICENSE`). The license does not cover the third-party material listed in the scope paragraph of `LICENSE` (the public tracker records).
