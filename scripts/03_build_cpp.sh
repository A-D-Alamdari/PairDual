#!/usr/bin/env bash
# Build the optional C++ two-agent search.
#
#   bash scripts/03_build_cpp.sh
#
# This is NOT needed to reproduce any published number.  `pairdual/twoagent.py`
# is the reference implementation and produced every result in the text; this
# library exists only to separate the cost of the bound from the cost of the
# language, and `scripts/52_validate_cpp_pairs.py` checks that the two agree on
# the bound, the status and the expansion count of every pair it is given.
#
# -march=native is deliberate: the measurement is "what does this machine do
# with a compiled pair search", so the build is allowed to use this machine.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

command -v g++ >/dev/null || { echo "g++ not found" >&2; exit 1; }
mkdir -p build
g++ -O3 -DNDEBUG -march=native -shared -fPIC \
    src_cpp/twoagent.cpp -o build/libtwoagent.so
echo "built build/libtwoagent.so"
python3 - <<'PY'
import sys
sys.path.insert(0, ".")
from pairdual import twoagent_cpp
print("loads:", twoagent_cpp.available())
PY
echo "now validate it:  python3 scripts/52_validate_cpp_pairs.py"
