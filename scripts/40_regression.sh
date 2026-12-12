#!/usr/bin/env bash
# Every test and every validator.  Run this before and after any change to the
# bound machinery; it is the only thing standing between a subtle bug and a
# table of meaningless numbers.
#
#   V1     two-agent CBS optimal              tests/test_twoagent.py    (~10 min)
#   V1g    |C|-agent CBS optimal              tests/test_groupsolve.py  (~4 min)
#   V2     SIC <= L <= C* on tiny instances   tests/test_bound.py       (~60 min)
#          + sigma=2 group/matching consistency, inside V2
#   V-MDD  diagrams, F_CG and beta_2, four checks:
#            1 soundness    no false cardinal, on real maps
#            2 correctness  each level vs BFS enumeration
#            3 admissibility SIC + beta_2 <= C*
#            4 consistency  beta_2 <= beta_1 with exact weights
#                                              tests/test_mdd.py        (~10 min)
#   G2     sigma=2 group family == greedy matching, on a real instance
#                                              scripts/00_gate_sigma.py (~1 min)
#   V-PC   validate.plan_cost, the one checker every U and every C* passes
#          through, against the independent oracle of verify/oracles/ on 200
#          stored plans, plus eight injected fault classes at 50 each
#                                              tests/test_plancost.py   (~3 min)
#   V-TA   twoagent.solve_pair against the same oracle family: Delta exact on
#          300 real pairs, 0 <= Delta-hat <= Delta at four node limits and
#          monotone in the limit, plus 120 cardinal pairs judged independently
#                                              tests/test_twoagent_oracle.py (~1 min)
#   V-FR   sic, filter and mdd: SIC exact on all 11 maps and against CBSH2-RTC;
#          every fixed path a legal walk of length d_i; the filter loses no
#          colliding pair at seven widths; 21k diagram levels on real maps;
#          320 cardinal pairs stratified by difficulty
#                                              tests/test_frontend_oracle.py (~8 min)
#   V-BD   cover, groups and bound: EWMVC exact vs brute force on 240 graphs,
#          all five cover branches forced, cluster disjointness over 51k agent
#          slots on 100 real instances, composition a maximum, and L identical
#          across 3 process counts x 3 runs
#                                              tests/test_bound_oracle.py (~20 min)
#
# The four V-MDD validators -- the ones covering one component of L --
# are collected by pytest, and
# 41_check_validators.py fails the run if a validator is ever added without one.
#
# This script does not modify any tracked artifact.  The three analysis writers
# are smoke-tested into a temporary directory: run without redirection they
# rewrite tables/*.csv, which a correctness check has
# no business doing.  It does write results/*.log, which is what those files are
# for.
#
# Usage: scripts/40_regression.sh [--quick]   (--quick runs V1, V1g, V-MDD-2 and
#                                              G2, skipping the hour-long ones)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1

mkdir -p results
TMPOUT="$(mktemp -d)"
trap 'rm -rf "$TMPOUT"' EXIT
FAIL=0
run() {
  name="$1"; shift
  log="results/regression_${name}.log"
  echo "== $name  ($*)"
  if "$@" > "$log" 2>&1; then
    tail -1 "$log"
  else
    echo "  FAILED -- see $log"; tail -5 "$log"; FAIL=1
  fi
}

echo "== import check"
python3 -c "
import pairdual.bench, pairdual.sic, pairdual.filter, pairdual.twoagent
import pairdual.groupsolve, pairdual.groups, pairdual.cover, pairdual.bound
import pairdual.primal, pairdual.optimal, pairdual.validate, pairdual.calibration
import pairdual.matrix, pairdual.eecbs, pairdual.mdd, pairdual.allocate, scripts._harness
print('  all modules import')" || FAIL=1

echo "== every validator is collected by something"
python3 scripts/41_check_validators.py || FAIL=1

# The runners each need a --dry-run that works from a clean checkout.  The
# ones defined on a previous experiment's output are given explicit --configs
# here, because 'E2 must run first' is the correct answer at run time and the
# wrong one for a smoke test.
echo "== script --dry-run check"
DRY=(
  "scripts/01_fetch_benchmarks.py"
  "scripts/03_precompute.py"
  "scripts/10_run_groups.py"
  "scripts/20_run_breadth.py"
  "scripts/21_run_calibration.py"
  "scripts/22_run_primal_budget.py"
  "scripts/23_run_congestion.py"
  "scripts/24_run_main.py --configs random-32-32-20:49"
  "scripts/26_run_ablation.py --configs random-32-32-20:49"
  "scripts/27_run_budget_e3.py --configs random-32-32-20:49"
  "scripts/28_run_scen_even.py"
  "scripts/29_run_eecbs.py"
  "scripts/31_make_figures.py"
)
for entry in "${DRY[@]}"; do
  set -- $entry
  s="$1"
  log="results/dryrun_$(basename "$s" .py).log"
  if python3 "$@" --dry-run > "$log" 2>&1; then
    echo "  ok   $entry"
  else
    echo "  FAIL $entry -- see $log"; FAIL=1
  fi
done

echo "== analysis writers run with whatever exists (into a temp dir)"
WRITERS=(
  "scripts/33_make_tables.py --outdir $TMPOUT"
)
for entry in "${WRITERS[@]}"; do
  set -- $entry
  s="$1"
  log="results/dryrun_$(basename "$s" .py).log"
  if python3 "$@" > "$log" 2>&1; then
    echo "  ok   $s"
  else
    echo "  FAIL $s -- see $log"; FAIL=1
  fi
done
bash scripts/02_build_external.sh --dry-run > results/dryrun_02_build_external.log 2>&1 \
  && echo "  ok   scripts/02_build_external.sh" || { echo "  FAIL scripts/02_build_external.sh"; FAIL=1; }

run V1  python3 tests/test_twoagent.py
run V1g python3 tests/test_groupsolve.py
run G2  python3 scripts/00_gate_sigma.py
run VPC python3 -m pytest tests/test_plancost.py -q -s -p no:cacheprovider
run VTA python3 -m pytest tests/test_twoagent_oracle.py -q -s -p no:cacheprovider
run VFR python3 -m pytest tests/test_frontend_oracle.py -q -s -p no:cacheprovider
run VBD python3 -m pytest tests/test_bound_oracle.py -q -s -p no:cacheprovider
if [ "$QUICK" = 0 ]; then
  run VMDD python3 tests/test_mdd.py
  run V2 python3 tests/test_bound.py
else
  echo "== V-MDD-2 only (--quick); V-MDD-1/3/4 and V2 skipped"
  run VMDD2 python3 -m pytest tests/test_mdd.py::test_v_mdd_2_correctness -q -p no:cacheprovider
fi

echo
if [ "$FAIL" = 0 ]; then echo "REGRESSION: all green"; else echo "REGRESSION: FAILURES ABOVE"; fi
exit "$FAIL"
