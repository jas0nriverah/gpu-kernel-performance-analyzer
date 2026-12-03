#!/usr/bin/env python3
"""Verify the curated capture archive and every research-figure dependency."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT)}")


def compare_tables(published: Path, rebuilt: Path) -> None:
    import pandas as pd

    names = {p.name for p in published.glob("*.csv")}
    if not names or names != {p.name for p in rebuilt.glob("*.csv")}:
        raise ValueError("Published and rebuilt CSV inventories differ or are empty")
    for name in sorted(names):
        expected = pd.read_csv(published / name, float_precision="round_trip")
        actual = pd.read_csv(rebuilt / name, float_precision="round_trip")
        pd.testing.assert_index_equal(expected.columns, actual.columns, obj=name)
        for column in expected:
            pd.testing.assert_series_equal(
                expected[column], actual[column], obj=f"{name}: {column}",
                check_exact=not pd.api.types.is_float_dtype(expected[column]),
                rtol=2e-15, atol=1e-12,
            )
    print(f"Verified {len(names)} rebuilt calculation tables.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-tables", nargs=2, type=Path, metavar=("PUBLISHED", "REBUILT"))
    args = parser.parse_args()
    if args.compare_tables:
        compare_tables(*args.compare_tables)
        return

    archive = ROOT / "results/quality-2026-10-20"
    entries = (archive / "SHA256SUMS").read_text().splitlines()
    for line in entries:
        expected, relative = line.split("  ", 1)
        verify(archive / relative, expected)
    manifest = json.loads((ROOT / "results/research-2026-10-20/figure-manifest.json").read_text())
    verify(ROOT / manifest["generator"], manifest["generator_sha256"])
    for section in ("input_sha256", "output_sha256"):
        for relative, expected in manifest[section].items():
            verify(ROOT / relative, expected)
    print(f"Verified {len(entries)} archive files, {len(manifest['input_sha256'])} figure inputs, "
          f"{len(manifest['output_sha256'])} figure outputs and the generator.")


if __name__ == "__main__":
    main()
