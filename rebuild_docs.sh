#!/usr/bin/env bash
# Rebuild the text from frozen rows without rerunning the campaigns.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

LATEX_DIR="$PWD/latex"
OUT_DIR="$(readlink -m "${1:-build/docs}")"
MPL_CACHE_DIR="${TMPDIR:-/tmp}/pairdual-mpl-cache"
export MPLCONFIGDIR="$MPL_CACHE_DIR"
mkdir -p "$MPL_CACHE_DIR"

need=(
  results/main.csv
  results/main.dual.csv
  results/calibration_Nmax2000.csv
  results/eecbs_e2.csv
  results/pairdual_anytime_e2_v2.csv
  results/bcp_probe.csv
  results/cp1_large.csv
  results/overlap_null.csv
  results/corridor_verify.csv
  results/corridor_bounds.csv
  results/graph_predictors_v2.csv
  tables/stats.csv
)
for path in "${need[@]}"; do
  if [[ ! -s "$path" ]]; then
    echo "missing frozen evidence: $path" >&2
    exit 1
  fi
done

echo "== regenerate aggregate tables =="
python3 scripts/33_make_tables.py
python3 scripts/35_make_latex.py

echo "== regenerate analysis statistics, tables, and figures =="
python3 scripts/46_revision_analysis.py

echo "== regenerate the supplement figures =="
python3 scripts/54_extra_figures.py

echo "== re-derive the EECBS baseline selection from the three weight runs =="
python3 scripts/55_eecbs_best.py

echo "== check the prose against the writing rules =="
python3 verify/prose_style.py || echo "(style findings are reported only; the text sources are not modified)"

echo "== check every table against its generated body =="
python3 verify/table_shapes.py || echo "(shape findings are reported only; the text sources are not modified)"

echo "== check for the same result stated twice with different numbers =="
python3 verify/no_contradictions.py

echo "== recompute every number the text states =="
python3 verify/check_numbers.py

echo "== build main and supplementary PDFs =="
./build_docs.sh "$OUT_DIR"

echo "LaTeX source: $LATEX_DIR"
echo "main PDF:     $OUT_DIR/MAIN.pdf"
echo "supplement:   $OUT_DIR/SUPPLEMENTARY.pdf"
