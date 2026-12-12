#!/usr/bin/env python3
"""Fetch and unpack the MovingAI MAPF benchmark set (maps + random scenarios).

Cached: an archive that is already present with the recorded checksum is not
downloaded again.  Checksums are verified but a mismatch is a loud warning, not
a hard failure -- upstream may legitimately republish an archive.

After extraction every file is also checked against data/benchmark_manifest.json
(size and SHA-256 of each file that produced the published results); run
scripts/04_verify_benchmarks.py to repeat that check at any time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts._harness import ROOT, write_manifest  # noqa: E402

from pairdual.matrix import MAPS  # noqa: E402

DATA = os.path.join(ROOT, "data")
ARCHIVES = {
    "mapf-map.zip": (
        "https://movingai.com/benchmarks/mapf/mapf-map.zip",
        "9da2e4c5ce03aa4e063b3a283ce874590b36cc4f31a297fe7ecb00d105abf288",
        "maps_raw",
    ),
    "mapf-scen-random.zip": (
        "https://movingai.com/benchmarks/mapf/mapf-scen-random.zip",
        "20b7838f7a51f13e90a63ee138e9435fb4e41b0381becbc7313b7d3a7d859276",
        "scen_raw",
    ),
    # scen-even is needed only by E8, the scenario-family check.  This digest is
    # what was observed on fetching the archive, not a
    # value copied from elsewhere.
    "mapf-scen-even.zip": (
        "https://movingai.com/benchmarks/mapf/mapf-scen-even.zip",
        "249896aaf15ef2d9beb378f954f0b7ca17189c6dec1b76a78965bbdbe714ad75",
        "scen_raw",
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fetch.manifest.json"))
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    if args.dry_run:
        for name, (url, digest, dest) in ARCHIVES.items():
            have = os.path.exists(os.path.join(DATA, name))
            print(f"{name}: {'cached' if have and not args.force else 'download'} "
                  f"from {url} -> data/{dest}/")
        print(f"maps required by the experiment matrix: {len(MAPS)} -> {', '.join(MAPS)}")
        print("estimated wall clock: under a minute (8 MB download, local unzip)")
        return

    observed = {}
    for name, (url, digest, dest) in ARCHIVES.items():
        path = os.path.join(DATA, name)
        if args.force or not os.path.exists(path):
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
        got = sha256(path)
        observed[name] = got
        if digest is None:
            print(f"NOTE: {name} has no recorded digest; observed {got}. "
                  f"Paste it into ARCHIVES to pin this archive.", file=sys.stderr)
        elif got != digest:
            print(f"WARNING: {name} sha256 {got} != recorded {digest}", file=sys.stderr)
        target = os.path.join(DATA, dest)
        os.makedirs(target, exist_ok=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(target)
        print(f"{name}: sha256 {got[:16]}... -> data/{dest}/")

    missing = []
    from pairdual.bench import MAP_DIR, SCEN_DIR
    for m in MAPS:
        if not os.path.exists(os.path.join(MAP_DIR, m + ".map")):
            missing.append(m + ".map")
        for s in range(1, 26):
            p = os.path.join(SCEN_DIR, f"{m}-random-{s}.scen")
            if not os.path.exists(p):
                missing.append(os.path.basename(p))
                break
    if missing:
        raise SystemExit(f"missing after extraction: {missing[:8]}")
    print(f"all {len(MAPS)} maps and their scen-random files are present")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "verify_benchmarks", os.path.join(ROOT, "scripts", "04_verify_benchmarks.py"))
    vb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vb)
    n_checked, problems = vb.verify()
    if problems:
        print(f"WARNING: {len(problems)} benchmark file(s) differ from "
              f"data/benchmark_manifest.json (first: {problems[0]}); run "
              f"scripts/04_verify_benchmarks.py for the list", file=sys.stderr)
    else:
        print(f"all {n_checked} files match data/benchmark_manifest.json")
    write_manifest(args.out, args, {"archives": len(ARCHIVES), "maps": len(MAPS)},
                   extra={"sha256": observed})


if __name__ == "__main__":
    main()
