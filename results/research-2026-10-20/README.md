# Research figures — measured evidence and model limits

Each figure links to its SVG, PNG, and calculation data. To reproduce the gallery, install the [research environment](../../docs/reproducibility.md) and run `python scripts/plot_research_results.py` from the repository root.

The [figure manifest](figure-manifest.json) records the generator, environment, calculation checks, and SHA-256 hashes of the inputs and exports.

## Matrix multiply energy

![Matrix multiply energy](00_gemm_energy.png)

Tiling reduced estimated energy per FP32 matrix multiply on all four GPUs. Bars show the mean of three sustained trials per kernel and device. Energy per launch divides steady sensor watts by sustained launches per second. GB10 reports GPU-only power.

[Zoomable SVG](00_gemm_energy.svg) · [PNG](00_gemm_energy.png) · [Calculation data (CSV)](data/power_tradeoff_trials.csv)

## Capture coverage

![Capture coverage](01_capture_coverage.png)

Captured observations and retained steady rows, with development and external/prospective roles explicitly separated. Each capture contains 24 verified workload windows across three trials. H100 and the first H200 session supplied development data. The H200 repeat tested a later session. GH200 and GB10 tested device transfer. Adjacent readings are correlated.

[Zoomable SVG](01_capture_coverage.svg) · [PNG](01_capture_coverage.png) · [Calculation data (CSV)](data/capture_coverage.csv)

## Matched timing scenarios

![Matched timing scenarios](02_matched_timing.png)

Runtime change = (GPU runtime / H100 runtime − 1) × 100%. Each dot is one matched scenario's median across three trial pairs; lines span the three values. All 74 scenarios per GPU are shown. Each panel uses its own linear range; 0% is H100 parity. Independent x-axis ranges. Trial ranges are not confidence intervals. Hosts, toolkits and capture dates differ.

[Zoomable SVG](02_matched_timing.svg) · [PNG](02_matched_timing.png) · [Calculation data (CSV)](data/matched_timing_ranges.csv)

## Power and energy tradeoffs

![Power and energy tradeoffs](03_power_energy_tradeoffs.png)

Each point represents a device/configuration; points and ranges are the median and full range of three trial summaries. Estimated joules per launch equal steady mean sensor watts divided by whole-window launch rate. Runtime includes host launch and synchronization overhead. Spark sensor measures GPU-only power; discrete-device captures use GPU-board telemetry. Neither is whole-system power. Ranges are not confidence intervals.

[Zoomable SVG](03_power_energy_tradeoffs.svg) · [PNG](03_power_energy_tradeoffs.png) · [Calculation data (CSV)](data/power_tradeoff_ranges.csv)

## Model selection

![Model selection](04_model_selection.png)

Bars are unweighted mean fold RMSE; dots show every held-out fold. RF denotes random forest and GB denotes gradient boosting. A workload mean wins the two-device objective. A forest wins the separate known-device objective. Both selections were frozen before their subsequent external/prospective tests. These are development/selection scores, not final-test accuracy. Axes have separate ranges; whole-trial validation retains other trials from the same GPU.

[Zoomable SVG](04_model_selection.svg) · [PNG](04_model_selection.png) · [Calculation data (CSV)](data/model_selection_summary.csv)

## Prospective H200 validation

![Prospective H200 validation](05_prospective_h200.png)

A frozen forest evaluated once on a later H200 capture: calibration, a logarithmic-count residual histogram, and per-workload signed-error distributions. All 1,153 rows are retained, including 24 errors above 25 W. Box whiskers span the full observed minimum/maximum; boxes span quartiles. Independent collection session on a known GPU; not an unseen-device test. No clipping, residual trimming, target adaptation or model refit.

[Zoomable SVG](05_prospective_h200.svg) · [PNG](05_prospective_h200.png) · [Calculation data (CSV)](data/prospective_h200_errors.csv)

## External-device results

![External-device results](06_external_device_failure.png)

Final RMSE on GH200 and Spark with separate axis ranges. The historical fixed H100 linear reference is shown retrospectively, not promoted to a new winner. The known-device forest is challenged off device without refitting; its low within-device score does not transfer. Axes deliberately differ. Spark wattage is GPU-only, not whole-SoC/system or necessarily the same sensor scope as discrete boards. No post-test tuning.

[Zoomable SVG](06_external_device_failure.svg) · [PNG](06_external_device_failure.png) · [Calculation data (CSV)](data/external_device_metrics.csv)

## Feature domains

![Feature domains](07_feature_domains.png)

Observed telemetry feature distributions by capture. Boxes span quartiles; whiskers include the full minimum/maximum. Static memory clocks distinguish the development GPUs. Spark's unsupported memory-clock sensor remains missing, not zero. These are input distributions, not feature importances or causal effects. No model weights are needed or inferred; no importance estimate is fabricated.

[Zoomable SVG](07_feature_domains.svg) · [PNG](07_feature_domains.png) · [Calculation data (CSV)](data/feature_domain_summary.csv)

## Interpretation limits

Device timing comparisons differ in architecture, host CPU, compiler/toolkit and capture date. Trial ranges and correlated rows are not confidence intervals or independent sample counts. Estimated energy combines steady sensor mean power with whole-window launch rate; it is not isolated per-kernel energy. Spark's sensor is GPU-only and excludes CPU/whole-system power. Development selection, known-device prospective validation and untouched external-device challenges answer different questions. Failures and full residual tails are retained. The archived A100 queue receipts contribute no observations to these figures. Fitted-model feature importance is omitted because no independently archived importance vector is available and weights are deliberately not required for reproduction.
