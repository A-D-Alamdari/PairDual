#!/usr/bin/env bash
# Run the two timing campaigns (anytime snapshots, parallel dual) strictly one
# at a time.
#
# Both measure wall-clock time under a budget, so two of them on one machine
# do not merely take longer -- they report different numbers.  A dual with
# eight workers stealing cores from a wall-clock-budgeted EECBS run also
# changes the rows of that run, so each campaign waits for the previous one
# instead of running in the background alongside it.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

LOG_DIR="${1:-${TMPDIR:-/tmp}/pairdual-timing}"
mkdir -p "$LOG_DIR"

wait_for() {                       # wait_for <pattern> <label>
  while pgrep -f "$1" > /dev/null; do sleep 30; done
  echo "$(date +%H:%M:%S)  $2 finished"
}

echo "$(date +%H:%M:%S)  waiting for any running EECBS campaign"
wait_for '2[9]_run_eecbs' "EECBS"

# ---- 1: anytime snapshots on the instances EECBS covers ---------------
echo "$(date +%H:%M:%S)  anytime snapshots"
python3 scripts/45_run_pairdual_anytime.py \
    --source results/eecbs_e2.csv \
    --out results/pairdual_anytime_e2_v2.csv \
    --scenarios 5 \
    > "$LOG_DIR/anytime.log" 2>&1
echo "$(date +%H:%M:%S)  anytime snapshots done: $(($(wc -l < results/pairdual_anytime_e2_v2.csv) - 1)) rows"

# ---- 2: the same bound with the parallelism the pair searches admit -----
echo "$(date +%H:%M:%S)  parallel dual, 8 workers"
python3 scripts/50_parallel_dual.py \
    --workers 8 \
    --source results/eecbs_e2.csv \
    --out results/parallel_dual.csv \
    > "$LOG_DIR/parallel.log" 2>&1
echo "$(date +%H:%M:%S)  parallel dual done: $(($(wc -l < results/parallel_dual.csv) - 1)) rows"

echo "$(date +%H:%M:%S)  all campaigns complete"
