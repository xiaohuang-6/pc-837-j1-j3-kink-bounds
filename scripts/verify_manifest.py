#!/usr/bin/env python3
"""Deterministic SHA-256 manifest writer and verifier for PC-837."""
import argparse
import hashlib
import json
import os
import sys

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

SKIP_DIRS = {".git", "__pycache__"}
SKIP_FILES = {"manifest.json"}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1 << 16)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()

def scan_files(root):
    entries = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
        for fn in sorted(fns):
            if fn in SKIP_FILES:
                continue
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            entries[rel] = {"sha256": sha256_file(full), "bytes": os.path.getsize(full)}
    return entries

def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", metavar="DIR")
    g.add_argument("--check", metavar="DIR")
    args = ap.parse_args()

    if args.write:
        root = os.path.abspath(args.write)
        entries = scan_files(root)
        mf = {"schema": "pc-manifest/1", "count": len(entries), "files": entries}
        with open(os.path.join(root, "manifest.json"), "w") as f:
            json.dump(mf, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"WROTE manifest.json: {len(entries)} files")
    else:
        root = os.path.abspath(args.check)
        with open(os.path.join(root, "manifest.json")) as f:
            mf = json.load(f)
        expected = mf["files"]
        actual = scan_files(root)
        errors = []
        for k, v in expected.items():
            if k not in actual:
                errors.append(f"MISSING: {k}")
            elif actual[k] != v:
                errors.append(f"MODIFIED: {k}")
        for k in actual:
            if k not in expected:
                errors.append(f"EXTRA: {k}")
        if errors:
            for e in errors:
                print(e, file=sys.stderr)
            sys.exit(1)
        print(f"MANIFEST_OK: {len(expected)} files verified")

if __name__ == "__main__":
    main()
