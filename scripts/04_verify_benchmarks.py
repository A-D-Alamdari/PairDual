#!/usr/bin/env python3
"""Check the fetched MovingAI benchmark files against data/benchmark_manifest.json.

The manifest lists every archive that scripts/01_fetch_benchmarks.py downloads
and every file inside them, with size and SHA-256.  A match means the files on
disk are byte-identical to the ones that produced the published results.

    python3 scripts/04_verify_benchmarks.py            # exit 0: all match
    python3 scripts/04_verify_benchmarks.py --archives # also check the .zip files

Reported: files that are missing, files whose size or SHA-256 differ, and
files present under data/maps_raw or data/scen_raw that the manifest does not list.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MANIFEST = os.path.join(DATA, "benchmark_manifest.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(archives=False, quiet=False):
    """Return (n_checked, problems) where problems is a list of strings."""
    with open(MANIFEST) as fh:
        man = json.load(fh)
    problems = []
    n = 0
    listed = set()
    for f in man["files"]:
        listed.add(f["path"])
        p = os.path.join(DATA, f["path"])
        n += 1
        if not os.path.exists(p):
            problems.append(f"missing   {f['path']}")
        elif os.path.getsize(p) != f["size"]:
            problems.append(f"size      {f['path']} ({os.path.getsize(p)} != {f['size']})")
        elif sha256(p) != f["sha256"]:
            problems.append(f"sha256    {f['path']}")
    for top in ("maps_raw", "scen_raw"):
        for r, _, fs in os.walk(os.path.join(DATA, top)):
            for name in fs:
                rel = os.path.relpath(os.path.join(r, name), DATA).replace(os.sep, "/")
                if rel not in listed:
                    problems.append(f"unlisted  {rel}")
    if archives:
        for a in man["archives"]:
            p = os.path.join(DATA, a["name"])
            n += 1
            if not os.path.exists(p):
                problems.append(f"missing   {a['name']}")
            elif sha256(p) != a["sha256"]:
                problems.append(f"sha256    {a['name']}")
    return n, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archives", action="store_true", help="also check the downloaded .zip files")
    args = ap.parse_args()
    n, problems = verify(archives=args.archives)
    for line in problems[:50]:
        print(line)
    if len(problems) > 50:
        print(f"... and {len(problems) - 50} more")
    if problems:
        print(f"MISMATCH: {len(problems)} problem(s) among {n} checked files")
        sys.exit(1)
    print(f"all {n} benchmark files match data/benchmark_manifest.json")


if __name__ == "__main__":
    main()
