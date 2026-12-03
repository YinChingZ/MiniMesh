#!/usr/bin/env python3
"""Verify SHA-256 integrity of all 285 frozen MiniMesh experimental artifacts.

Usage:
    python3 verify_sha256.py [--root /path/to/extracted/archive] [--verbose]

Exit codes:
    0  All 285/285 manifest entries verified cleanly.
    1  One or more files are missing, corrupted, or unreadable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

MANIFESTS = (
    ("v1.0-paper-freeze", "bundle_raw", "MANIFEST.json"),
    ("v1.1-paper-freeze", "bundle_v1_1", "MANIFEST_v1.1.json"),
    ("v1.2-paper-freeze", "bundle_v1_2", "MANIFEST_v1.2.json"),
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all(root: pathlib.Path, verbose: bool = False) -> int:
    total_expected = 0
    total_ok = 0
    failures: list[str] = []

    print(f"Verifying MiniMesh Zenodo artifact archive at: {root}")
    print("-" * 76)

    for label, subdir, manifest_name in MANIFESTS:
        bundle_dir = root / subdir
        manifest_path = bundle_dir / manifest_name
        if not manifest_path.is_file():
            failures.append(f"MISSING MANIFEST: {subdir}/{manifest_name}")
            print(f"[FAIL] {label:18s} ({subdir}/{manifest_name}): manifest not found")
            continue

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files", {})
        bundle_total = len(files)
        bundle_ok = 0
        total_expected += bundle_total

        for rel_path, meta in sorted(files.items()):
            expected_hash = meta["sha256"] if isinstance(meta, dict) else meta
            expected_bytes = meta.get("bytes") if isinstance(meta, dict) else None
            target = bundle_dir / rel_path

            if not target.is_file():
                failures.append(f"MISSING:  {subdir}/{rel_path}")
                continue

            if expected_bytes is not None and target.stat().st_size != expected_bytes:
                failures.append(
                    f"SIZE:     {subdir}/{rel_path} "
                    f"(got {target.stat().st_size}, expected {expected_bytes})"
                )
                continue

            actual_hash = sha256_file(target)
            if actual_hash != expected_hash:
                failures.append(
                    f"SHA-256:  {subdir}/{rel_path} "
                    f"(got {actual_hash}, expected {expected_hash})"
                )
                continue

            bundle_ok += 1
            total_ok += 1
            if verbose:
                print(f"  [OK] {subdir}/{rel_path}")

        status = "OK" if bundle_ok == bundle_total else "FAIL"
        commit = manifest.get("commit") or manifest.get("git_commit") or "unknown"
        print(
            f"[{status:4s}] {label:18s} | {bundle_ok:3d}/{bundle_total:3d} verified "
            f"| commit {commit[:7]} | {subdir}/{manifest_name}"
        )

    print("-" * 76)
    print(f"SUMMARY: {total_ok}/{total_expected} SHA-256 hashes verified.")

    if failures:
        print(f"\nFAILURES ({len(failures)}):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    if total_expected != 285 or total_ok != 285:
        print(
            f"\nUNEXPECTED FILE COUNT: expected 285/285, got {total_ok}/{total_expected}.",
            file=sys.stderr,
        )
        return 1

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent,
        help="Root directory containing bundle_raw/, bundle_v1_1/, and bundle_v1_2/.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print every verified file path.",
    )
    args = parser.parse_args()
    return verify_all(args.root.resolve(), verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
