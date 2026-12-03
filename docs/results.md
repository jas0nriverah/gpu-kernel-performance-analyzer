# GPU performance and power findings

Across four NVIDIA GPUs, tiling improved both sustained throughput and estimated energy per launch for a 2048 × 2048 FP32 matrix multiply. Power prediction had a narrower success. A model trained on H100 and H200 telemetry improved on a simple workload average in a later H200 session. Its errors on previously unseen GPUs rule out applying that result across devices.

## Matrix multiply throughput and energy

The naive kernel reads its operands directly from global memory. The tiled kernel loads 16 × 16 blocks of both inputs into shared memory so threads can reuse them. Both compute the same product and check it against a CPU reference. The comparison is between these two custom FP32 implementations. [Naive kernel](../benchmarks/src/kernels/gemm_naive.cu) · [Tiled kernel](../benchmarks/src/kernels/gemm_tiled.cu) · [Correctness checks](correctness.md)

| Capture | Naive J/launch | Tiled J/launch | Tiled / naive throughput | Estimated energy reduction |
| --- | ---: | ---: | ---: | ---: |
| H100 | 1.496 | 0.856 | 1.51× | 42.8% |
| H200 | 1.375 | 0.811 | 1.51× | 41.0% |
| GH200 | 1.332 | 0.777 | 1.51× | 41.6% |
| GB10 | 0.972 | 0.559 | 1.36× | 42.4% |
| Later session on the same H200 | 1.379 | 0.812 | 1.51× | 41.1% |

Each entry averages three verified sustained trials per kernel. The throughput ratio divides mean tiled throughput by mean naive throughput. Energy reduction uses the two mean per-launch energy estimates. On H100, throughput rose from 5.41 to 8.19 TFLOP/s while mean sensor power fell from 471.4 to 408.0 W. Each energy estimate divides steady sensor watts by the whole-window launch rate, which includes host launch and synchronization overhead. GB10 reports GPU-only power. Comparisons within each device use the same sensor scope. [H100 trial data](../results/h100-power-2026-09-22/summary.csv) · [Other captures](../results/quality-2026-10-20/README.md) · [Measurement method](methodology.md#sustained-power-and-energy)

**Block-size tuning had a less decisive outcome.** For 67.1 million vector elements on H100, 256 threads per block gave the fastest confirmed launch at 0.288 ms, versus 0.296 ms for 512. Their discovery energy estimates overlapped under the study’s dispersion rule. The measurements support choosing 256 for speed and leave the minimum-energy block size unresolved. [Discovery and confirmation trials](../results/h100-autotune-2026-09-22/energy-review.md)

## Kernel timing

The timing sweep covers 74 configurations × 3 sweeps × 50 CUDA-event samples on each of four devices, for **44,400 timings**. To compare captures, take the mean of the 50 samples for each scenario and sweep, divide each candidate mean by its matching H100 mean, then take the median of the three ratios. A value above 1 means a longer runtime than H100. [Per-trial means and ratios](../results/research-2026-10-20/data/matched_timing_trials.csv)

| Workload | H200 / H100 | GH200 / H100 | GB10 / H100 |
| --- | ---: | ---: | ---: |
| Vector add, 67,108,864 elements, 256 threads per block | 0.814 | 0.884 | 11.265 |
| Tiled FP32 matrix multiply, 2048 × 2048, 16 × 16 threads per block | 1.000 | 1.000 | 3.258 |

H200’s 18.6% shorter vector-add time coexisted with near-identical tiled matrix-multiply times on H100, H200, and GH200. A device-wide speedup would hide that workload dependence. Hosts, toolkits, and collection dates differ. The trial ranges describe repeatability in these captures and cannot isolate the effect of the GPU architecture. [All 74 matched scenarios and ranges](../results/research-2026-10-20/data/matched_timing_ranges.csv)

![Runtime change relative to H100 for each matched configuration. Device panels have separate scales.](../results/research-2026-10-20/02_matched_timing.png)

## Power prediction

The model estimates contemporaneous GPU sensor power from utilization, clocks, temperature, workload, and GPU name. Development used 2,276 steady rows from H100 and the first H200 capture. Holding out entire GPU/trial groups selected a 64-tree random forest with 3.11 W mean development RMSE. Selection froze before the second H200 session. A separate selection procedure that held out entire devices chose the training workload mean. [Frozen selections, inputs, and split policy](model-card.md)

| Final capture | Steady rows | Forest RMSE | Training workload-mean RMSE |
| --- | ---: | ---: | ---: |
| Later session on the same H200 | 1,153 | 9.56 W | 23.16 W |
| Previously unseen GH200 | 1,237 | 42.99 W | 34.71 W |
| Previously unseen GB10 | 1,023 | 379.28 W | 391.27 W |

On the later H200 session, the forest reduced RMSE by **58.7%** relative to the workload baseline. Its mean absolute error was 2.32 W, but the worst error reached 75.27 W. All 24 errors above 25 W occurred during the first stencil trial. The low average error conceals a localized failure that matters if individual estimates drive decisions. [Every H200 prediction and residual](../results/research-2026-10-20/data/prospective_h200_errors.csv)

On GH200, the workload mean beat the forest. On GB10, even the lower of the two RMSEs exceeded the highest measured target, 102.46 W. The forest overpredicted every GB10 row. That device also lacked memory-clock readings throughout capture. These observations establish a transfer failure while leaving its cause unresolved. The API limits the published model to its H100/H200 profile. Only H200 has a prospective repeat-session test here. [External scores](../results/research-2026-10-20/data/external_device_metrics.csv) · [GB10 predictions](../results/quality-2026-10-20/spark/known-device-challenge/predictions.csv) · [Feature coverage](../results/research-2026-10-20/data/feature_domain_summary.csv)

## Evidence

The five power captures cover 120 verified workload windows, 10,301 raw sensor readings, and 5,689 retained steady rows. Adjacent readings are correlated. Trial ranges and row counts support descriptive comparisons, and the number of independent devices and sessions limits broader inference. The historical A100 timing capture is available separately. The queued A100 extension contributed no observations to this four-device study. [Capture inventory](../results/quality-2026-10-20/README.md) · [Historical A100 timing data](../results/a100-2026-04-28/) · [Warehouse integrity record](../results/quality-2026-10-20/warehouse/warehouse-final-verification.json)

From the repository root, reproduce the energy and model tables using Python’s standard library. The second command verifies the archived captures and figure dependencies.

```bash
python3 scripts/summarize_study.py
python3 scripts/verify_research_artifacts.py
```

[All figures and calculation tables](../results/research-2026-10-20/README.md) · [Rebuild the model and replay its predictions](reproducibility.md) · [Measurement and evaluation methods](methodology.md)
