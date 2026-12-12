#!/usr/bin/env bash
# Build the text out of tree, so the repository keeps no build artifacts.
#
#   ./build_docs.sh [outdir]      # default: build/docs
#
# Two things are done to the COPY and never to the repository:
#   - EPS figures are converted to PDF, because tectonic's xdvipdfmx cannot
#     include EPS.  No .tex file is touched to make this work.
#   - SCITEPRESS.sty hard-codes `file=orcid.eps`, which xdvipdfmx cannot
#     include either, so the copy is pointed at the converted PDF.  This is a
#     build-harness edit; the template ships as its publisher wrote it.
#
# Requires: tectonic (0.17.0 produced the submitted PDF) and ghostscript.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
SRC="$PWD/latex"
# OUT is made absolute because the script later does `cd "$OUT"` and tests "$OUT/MAIN.pdf".
OUT="$(readlink -m "${1:-$PWD/build/docs}")"

# `rm -rf $OUT` follows, so refuse anything that is not a fresh or earlier
# build directory.  An outdir that already holds a .tex source is the
# repository itself, or someone's working copy, and is never a build target.
case "$OUT" in
  ""|"/"|"$PWD"|"$SRC") echo "refusing to build into '$OUT'" >&2; exit 1;; 
esac
if [ -e "$OUT" ] && [ ! -f "$OUT/.build-docs-stamp" ]; then
  echo "refusing to erase '$OUT': not a build directory made by this script" >&2
  exit 1
fi

command -v tectonic >/dev/null || { echo "tectonic not found" >&2; exit 1; }
command -v gs       >/dev/null || { echo "ghostscript (gs) not found" >&2; exit 1; }

rm -rf "$OUT"; mkdir -p "$OUT"; touch "$OUT/.build-docs-stamp"
cp "$SRC"/MAIN.tex "$SRC"/SUPPLEMENTARY.tex "$SRC"/references.bib \
   "$SRC"/SCITEPRESS.sty "$SRC"/SCITEPRESS.eps "$SRC"/orcid.eps \
   "$SRC"/apalike.bst "$SRC"/apalike.sty "$OUT"/
cp -r "$SRC"/src "$SRC"/figures "$OUT"/
rm -f "$OUT"/MAIN.log "$OUT"/MAIN.aux "$OUT"/MAIN.bbl "$OUT"/MAIN.blg "$OUT"/MAIN.pdf
cd "$OUT"
for f in *.eps; do
  [ -e "$f" ] || continue
  gs -q -dNOPAUSE -dBATCH -dEPSCrop -sDEVICE=pdfwrite \
     -sOutputFile="${f%.eps}.pdf" "$f" 2>/dev/null
done
sed -i 's/file=orcid\.eps/file=orcid.pdf/g' SCITEPRESS.sty

set +e
tectonic -X compile MAIN.tex --keep-logs --keep-intermediates > tectonic.out 2>&1
rc=$?
tectonic -X compile SUPPLEMENTARY.tex --keep-logs --keep-intermediates \
  > tectonic-supplement.out 2>&1
supp_rc=$?
set -e
echo "=== main rc=$rc supplementary rc=$supp_rc ==="
grep -o "Output written on MAIN.xdv ([0-9]* pages" MAIN.log | tail -1
echo "undefined references : $(grep -c "Reference .* undefined\|Citation .* undefined\|There were undefined references" MAIN.log || true)"
echo "overfull boxes       : $(grep -c "Overfull" MAIN.log || true)"
echo "underfull boxes      : $(grep -c "Underfull" MAIN.log || true)"
echo "LaTeX Warnings (ref) :"; grep -n "LaTeX Warning" MAIN.log | grep -vi "font" | head -20 || true
ls -la MAIN.pdf 2>/dev/null || true
# A .xdv is not a document.  XeTeX can halt on an error, leave a plausible
# "Output written on MAIN.xdv (13 pages)" in the log, and produce NO PDF -- so a build can
# look healthy in page counts and box statistics while having failed.
if [ ! -s "$OUT/MAIN.pdf" ]; then
  echo "*** NO PDF PRODUCED -- the build FAILED (rc=$rc) ***" >&2
  echo "    first error in the log:" >&2
  grep -m3 -n "^! " "$OUT/MAIN.log" >&2 || true
  exit 1
fi
if [ ! -s "$OUT/SUPPLEMENTARY.pdf" ]; then
  echo "*** NO SUPPLEMENTARY PDF PRODUCED (rc=$supp_rc) ***" >&2
  exit 1
fi
echo "  built in: $OUT"
