#!/usr/bin/env python3
"""Recompute the study's GEMM and power-model tables from archived CSVs."""
from __future__ import annotations

import csv
from math import sqrt
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
QUALITY = RESULTS / "quality-2026-10-20"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def gemm_results() -> None:
    captures = {
        "H100": RESULTS / "h100-power-2026-09-22",
        "H200": QUALITY / "h200/power",
        "GH200": QUALITY / "gh200/power",
        "GB10": QUALITY / "spark/power",
        "H200 repeat": QUALITY / "h200-independent/power",
    }
    print("Sustained 2048 x 2048 FP32 GEMM (three trials per kernel)")
    print("| Capture | Naive J/launch | Tiled J/launch | Tiled throughput / naive | Energy reduction |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, capture in captures.items():
        rows = read_rows(capture / "summary.csv")
        throughput, energy = {}, {}
        for kernel in ("gemm_naive", "gemm_tiled"):
            trials = [
                r for r in rows if r["kernel"] == kernel and r["problem_size"] == "2048" and r["block_size"] == "16"
            ]
            trial_ids = sorted(r["trial"] for r in trials)
            if trial_ids != ["1", "2", "3"] or any(r["verification_passed"] != "True" for r in trials):
                raise ValueError(f"Expected three verified GEMM trials for {name} {kernel}")
            throughput[kernel] = mean(float(r["effective_gflops"]) for r in trials)
            energy[kernel] = mean(float(r["estimated_j_per_launch"]) for r in trials)
        gain = throughput["gemm_tiled"] / throughput["gemm_naive"]
        saving = 1 - energy["gemm_tiled"] / energy["gemm_naive"]
        print(f"| {name} | {energy['gemm_naive']:.3f} | {energy['gemm_tiled']:.3f} | {gain:.2f}× | {saving:.1%} |")


def prediction_results() -> None:
    evaluations = {
        "H200 repeat": QUALITY / "h200-independent/evaluation",
        "GH200": QUALITY / "gh200/known-device-challenge",
        "GB10": QUALITY / "spark/known-device-challenge",
    }
    print("\nFinal power estimates (RMSE over all steady rows in each capture)")
    print("| Capture | Rows | Forest RMSE (W) | Workload-mean RMSE (W) |")
    print("| --- | ---: | ---: | ---: |")
    for name, evaluation in evaluations.items():
        rows = read_rows(evaluation / "predictions.csv")
        scores = []
        for column in ("rf_unbounded_full_predicted_w", "pooled_training_workload_mean_predicted_w"):
            mse = mean((float(r[column]) - float(r["power_watts"])) ** 2 for r in rows)
            scores.append(sqrt(mse))
        print(f"| {name} | {len(rows):,} | {scores[0]:.2f} | {scores[1]:.2f} |")


if __name__ == "__main__":
    gemm_results()
    prediction_results()
