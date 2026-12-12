#!/usr/bin/env bash
# Reproduce one row of Table 2 end to end, from a fresh checkout.
#
#   ./reproduce.sh                     # the default row: maze-32-32-2, k=13
#   ./reproduce.sh <map> <k> <scen>    # any configuration on the ladder
#
# Everything it needs that is not in the repository -- the MovingAI benchmark
# and the four external solvers -- it fetches and builds.  Nothing is assumed
# to be present except a C++ toolchain, cmake, and Python 3.12 with the pinned
# dependencies.
#
# It is idempotent: an archive already fetched is not fetched again, a binary
# already built is left alone, and a row already computed is skipped by the
# runner's own resume.  Running it twice is safe and the second run is fast.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

case "${1:-}" in -h|--help) sed -n '2,14p' "$0"; exit 0;; esac
MAP="${1:-maze-32-32-2}"; K="${2:-13}"; SCEN="${3:-1}"
OUT="results/reproduce_${MAP}_k${K}_s${SCEN}.csv"

hr() { printf '\n== %s ==\n' "$*"; }

hr "0. environment"
python3 - <<'PY'
import sys, platform
need = {"numpy": "1.26.4", "scipy": "1.11.4"}
print(f"  python   {sys.version.split()[0]}  (pinned: 3.12.3)")
print(f"  platform {platform.platform()}")
bad = 0
for mod, want in need.items():
    try:
        m = __import__(mod)
        got = m.__version__
    except Exception as e:
        print(f"  {mod:8s} MISSING ({e})"); bad += 1; continue
    mark = "" if got == want else "   <-- pinned " + want
    print(f"  {mod:8s} {got}{mark}")
    bad += got != want
if bad:
    print("\n  versions differ from requirements.txt.  scipy in particular is "
          "load-bearing: pairdual/cover.py calls scipy.optimize.milp, and a "
          "different HiGHS build can return a different bound on a timeout.")
    print("  install with:  python3 -m pip install -r requirements.txt")
PY
python3 -c "
import sys; sys.path.insert(0,'.')
from scripts._harness import code_fingerprint, git_commit
print(f'  code fingerprint {code_fingerprint()}   commit {git_commit()[:12]}')
print('  (every row in results/ records both; a row whose fingerprint differs')
print('   was produced by different code and is not comparable)')"

hr "1. benchmark"
python3 scripts/01_fetch_benchmarks.py

hr "2. external solvers"
bash scripts/02_build_external.sh
# the paths come from the modules that call them, so this cannot drift from
# the code the way a hardcoded list does
python3 - <<'PY2'
import os, sys
sys.path.insert(0, ".")
import pairdual.primal as p, pairdual.optimal as o, pairdual.eecbs as e
seen = []
for mod, label in ((p, "primal"), (o, "optimal"), (e, "eecbs")):
    for k, v in vars(mod).items():
        if k.endswith("BIN") and isinstance(v, str) and v not in seen:
            seen.append(v)
            ok = os.path.exists(v) and os.access(v, os.X_OK)
            print(f"  {'ok     ' if ok else 'MISSING'} {label:8s} "
                  f"{os.path.relpath(v)}")
PY2

hr "3. distance tables"
python3 scripts/03_precompute.py --maps "$MAP"

hr "4. the row: $MAP k=$K scenario=$SCEN, dual side then ten primal seeds"
python3 -u scripts/24_run_main.py --configs "$MAP:$K" --scenarios "$SCEN" \
        --seeds 10 --out "$OUT"

hr "5. the assembled row"
python3 - "$OUT" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print("  no row produced"); raise SystemExit(1)
r = rows[-1]
show = ["map", "k", "scenario", "SIC", "L", "U", "U_rule", "U_spread",
        "c", "rho_hat", "gamma", "ceiling_pairs", "seconds_dual",
        "seconds_primal", "status_dual", "status_primal"]
w = max(len(s) for s in show)
for key in show:
    print(f"  {key:{w}s}  {r.get(key, '')}")
sic, L, U = (float(r[x]) for x in ("SIC", "L", "U"))
assert sic <= L <= U, f"ADMISSIBILITY VIOLATED: SIC={sic} L={L} U={U}"
print(f"\n  SIC <= L <= U holds: {sic:.0f} <= {L:.0f} <= {U:.0f}")
PY

hr "done"
echo "  row written to $OUT"
echo "  U is NOT bit-reproducible: both primal solvers are anytime and take a"
echo "  wall-clock budget, so U varies with machine load.  L is reproducible"
echo "  wherever the dual side exhausts its work.  Compare a stored row with"
echo "  scripts/42_reproduce.py, which classifies each field rather than"
echo "  reporting load-dependent differences as mismatches."
