# GPU Kernel Performance & Power Analyzer

A CUDA and Python toolkit for measuring how kernel optimizations change runtime and energy use. The same pipeline tests whether GPU telemetry can predict power on a later session or on different hardware.

**On an NVIDIA H100, a shared-memory tiled matrix multiply delivered 1.51× the sustained throughput of the naive kernel while using 42.8% less estimated energy per launch.** Both kernels computed the same 2048 × 2048 FP32 product. Across H200, GH200, and GB10, tiling also improved both measures. [Kernel implementation](benchmarks/src/kernels/gemm_tiled.cu) · [Measurements by GPU](docs/results.md#matrix-multiply-throughput-and-energy)

![Estimated energy per FP32 matrix multiply for naive and tiled kernels. Tiling used fewer joules per launch on H100, H200, GH200, and GB10.](results/research-2026-10-20/00_gemm_energy.png)

## Research findings

| Question | What the measurements showed |
| --- | --- |
| Does hardware change every workload equally? | On H200, a 67.1-million-element vector add took 18.6% less time than on H100. The 2048 × 2048 tiled matrix multiply was within 0.1% on those same captures. [Matched timing study](docs/results.md#kernel-timing) |
| Can telemetry estimate power in a later session? | On a second session on the same H200, a frozen random forest reached **9.56 W** root mean squared error (RMSE). Predicting each workload’s training mean gave **23.16 W**. [Model evaluation](docs/results.md#power-prediction) |
| Does that model transfer to a new GPU? | Forest RMSE rose to **42.99 W on GH200** and **379.28 W on GB10**. The serving API checks the GPU name against the H100/H200 model profile. [Model card](docs/model-card.md) |

The study includes 44,400 kernel timings on four GPUs and 120 sustained power windows across five captures. Timing comparisons describe the recorded hosts and toolchains. Energy estimates use the GPU power sensor and sustained launch rate. [Final findings](docs/results.md) · [Figure gallery and data](results/research-2026-10-20/README.md)

## Reproduce the headline numbers

From a checkout, these commands use only Python 3.10+ and the committed measurements.

```bash
python3 scripts/verify_research_artifacts.py
python3 scripts/summarize_study.py
```

The first command checks the archived evidence and figure hashes. The second recalculates the energy and prediction-error tables, including the unseen-device results. To rebuild the model weights and replay the archived predictions, use the [Linux reproduction instructions](docs/reproducibility.md).

## Inside the implementation

| Component | Engineering decisions |
| --- | --- |
| [CUDA/C++ kernels](benchmarks/src/kernels/) | Six kernels cover streaming memory, reduction, stencil, and matrix multiplication. CUDA events time launches. CPU references check outputs, including tile boundaries. [Correctness checks](docs/correctness.md) |
| [Python benchmark runner](src/gpu_kernel_analyzer/runner.py) | Each scenario runs in a bounded worker process. The controller checks its response and records raw timings. Interrupted sweeps validate the device, binary, and configuration before resuming. [Execution and recovery](docs/engineering.md) |
| [SQLite ingestion](src/gpu_power_pipeline/warehouse.py) | The importer checks capture hashes and identities, recomputes power summaries, and commits each capture in one transaction. Re-importing the same capture leaves counts stable. [Warehouse design](docs/warehouse.md) |
| [Model serving](src/gpu_power_pipeline/api.py) | FastAPI loads a versioned model and validates inputs and GPU names. In the archived in-process test, all 1,153 H200 predictions matched offline inference. [Parity record](results/quality-2026-10-20/h200-independent/api-parity.json) · [Serving guide](docs/serving.md) |

## Run a benchmark

Use an NVIDIA GPU, CUDA Toolkit, and CMake 3.21+. From a checkout with a Python virtual environment active, run the following commands.

```bash
python -m pip install -e .
cmake -S benchmarks -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
python -m gpu_kernel_analyzer benchmark sweep \
  --binary build/gpu_benchmark --scenarios configs/benchmark_scenarios.yaml \
  --outdir outputs/run
python -m gpu_kernel_analyzer artifacts validate --run-dir outputs/run
python -m gpu_kernel_analyzer analyze full --run-dir outputs/run
```

Open `outputs/run/REPORT.md` for the results. The [CPU fixture](docs/usage.md#cpu-fixture) exercises the same workflow with synthetic timings. The [usage guide](docs/usage.md) covers resuming a sweep, comparing runs, measuring power, and tuning block sizes.

## Data and citation

The [capture inventory](results/README.md) links to timing samples, power telemetry, model selections, and held-out predictions. Each [research figure](results/research-2026-10-20/README.md) includes a zoomable SVG and a calculation CSV. To cite a result, record the Git commit and the capture or table path alongside the [software citation](CITATION.cff).

## Development

The published research environment uses Python 3.11. CI runs the CPU test suite on Python 3.10–3.12, checks lint and archive integrity, and replays the frozen model on Linux.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,power,api,lint]' -c requirements-research.txt
python -m pytest -q
ruff check .
```

[Documentation](docs/README.md) · [CI runs](https://github.com/jas0nriverah/gpu-kernel-performance-analyzer/actions/workflows/ci.yml) · [MIT license](LICENSE) · [Third-party attribution](third_party/gpu-power-modeling/ORIGIN.md)
