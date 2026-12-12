#!/usr/bin/env bash
# Clone and build the external solvers.  Idempotent: an existing binary is left
# alone unless --force is given.  A failure in one solver does not stop the
# others; the summary at the end says what is usable.
#
#   LaCAM3     -> primal U(I)                       external/lacam3/build/main
#   MAPF-LNS2  -> better primal U(I)                external/MAPF-LNS2/build/lns
#   CBSH2-RTC  -> optimal C(I) for calibration      external/CBSH2-RTC/build/cbs
#   EECBS      -> baseline lower bound for E7       external/EECBS/build/eecbs
#
# Dependencies: cmake >= 3.16, a C++17 compiler, and Boost (program_options,
# system, filesystem) for MAPF-LNS2, CBSH2-RTC and EECBS.
#   apt install build-essential cmake libboost-all-dev
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/external"
FORCE=0
DRY=0
JOBS="$(nproc 2>/dev/null || echo 4)"
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --dry-run) DRY=1 ;;
    -j*) JOBS="${arg#-j}" ;;
    *) echo "usage: $0 [--force] [--dry-run] [-jN]" >&2; exit 2 ;;
  esac
done

mkdir -p "$EXT"
declare -a NAMES=(lacam3 MAPF-LNS2 CBSH2-RTC EECBS)
declare -a URLS=(
  "https://github.com/Kei18/lacam3.git"
  "https://github.com/Jiaoyang-Li/MAPF-LNS2.git"
  "https://github.com/Jiaoyang-Li/CBSH2-RTC.git"
  "https://github.com/Jiaoyang-Li/EECBS.git"
)
declare -a PINS=(
  55347c8a0f2601d2f8a1d822e47089e5f515542a
  1369823
  a834df1
  06ec70585dc4ad73177580a4ef91138335fd4d24
)
declare -a TARGETS=(build/main build/lns build/cbs build/eecbs)
declare -a MAKEARGS=(main "" "" "")

if [ "$DRY" = 1 ]; then
  echo "would build, into $EXT:"
  for i in "${!NAMES[@]}"; do
    state=missing
    [ -x "$EXT/${NAMES[$i]}/${TARGETS[$i]}" ] && state=already-built
    printf '  %-12s %s -> %s (%s)\n' "${NAMES[$i]}" "${URLS[$i]}" "${TARGETS[$i]}" "$state"
  done
  echo "estimated wall clock: 3-8 minutes total with -j$JOBS"
  exit 0
fi

STATUS=()
for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"; url="${URLS[$i]}"; target="${TARGETS[$i]}"; margs="${MAKEARGS[$i]}"
  dir="$EXT/$name"
  if [ -x "$dir/$target" ] && [ "$FORCE" = 0 ]; then
    STATUS+=("$name: already built ($(git -C "$dir" rev-parse --short HEAD 2>/dev/null || echo '?'))")
    continue
  fi
  if [ ! -d "$dir/.git" ]; then
    echo "== cloning $name"
    git clone --recursive -q "$url" "$dir" || { STATUS+=("$name: CLONE FAILED"); continue; }
    git -C "$dir" checkout -q "${PINS[$i]}" \
      && git -C "$dir" submodule update --init --recursive -q \
      || { STATUS+=("$name: CHECKOUT ${PINS[$i]} FAILED"); continue; }
  fi
  echo "== building $name"
  log="$dir/build.log"
  if cmake -S "$dir" -B "$dir/build" -DCMAKE_BUILD_TYPE=Release > "$log" 2>&1 \
     && make -C "$dir/build" -j"$JOBS" $margs >> "$log" 2>&1 \
     && [ -x "$dir/$target" ]; then
    STATUS+=("$name: built ($(git -C "$dir" rev-parse --short HEAD))")
  else
    STATUS+=("$name: BUILD FAILED -- see $log")
    tail -20 "$log" >&2
  fi
done

echo
echo "== external build summary"
for s in "${STATUS[@]}"; do echo "  $s"; done
echo
echo "Resolve any failure above before running experiments;"
echo "21_run_calibration.py needs CBSH2-RTC, and 20/22 use LaCAM3 and MAPF-LNS2."
