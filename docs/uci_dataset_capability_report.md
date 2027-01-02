---
title: UCI Dataset Capability Report
layout: default
nav_order: 11
---

# UCI Datasets → tinymind Examples

**Scope:** the tinymind example programs that are built around a UCI Machine
Learning Repository dataset — what each one does, which dataset it uses, and
how the data is sourced. This is the *as-built* record (one entry per runnable
example under `examples/`), not a survey of what *could* be built.

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/datasets).

---

## Data-source convention

Each example states one of three data modes:

- **Ships real data** — the UCI CSV is bundled in the example dir and copied
  into `./output/` by the Makefile; nothing to download.
- **Optional real data** — runs offline on a deterministic synthetic series by
  default; drop the named UCI file into `./output/` and the loader picks it up.
- **Synthetic, UCI-inspired** — reproduces the documented generative/failure
  rules of the UCI dataset; no real-data loader (the dataset's *phenomenon* is
  the subject, not its exact rows).

Most examples are the `NeuralNetwork<>` / `LstmNeuralNetwork<>` train-and-deploy
path run entirely in `QValue` **Q16.16 fixed-point**, the on-MCU shape. The
Japanese Vowels example is the exception that proves the rule: it trains
offline in float and then sweeps fixed-point formats to find the smallest one
(Q8.8) that holds the float accuracy.

---

## Examples

### Iris — species classifier
- **Dataset:** [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris) — 150 inst · 4 features · 3-class.
- **Model:** MLP 4→8→3, ReLU hidden, 3 sigmoid (argmax). z-score/3 input scaling, 30k iters.
- **Data:** ships real data (`iris.data`, ~4 KB).
- **Result:** 100% test accuracy (30/30). The smallest end-to-end fixed-point classifier.
- [`examples/iris`](https://github.com/danmcleran/tinymind/tree/master/examples/iris) · [page]({{ site.baseurl }}/examples/iris)

### Energy Efficiency — building-load regression
- **Dataset:** [UCI Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency) — 768 inst · 8 features · 2-target regression.
- **Model:** MLP 8→16→2, ReLU hidden, **2 linear** outputs (heating + cooling load). `LinearActivationPolicy` + `GradientClipByValue`.
- **Data:** ships real data (`ENB2012_data.csv`, ~35 KB).
- **Result:** heating R² ≈ 0.96, cooling R² ≈ 0.92 (ordinary least squares on the same split: 0.92, 0.89). tinymind's smallest regression example.
- [`examples/energy_efficiency`](https://github.com/danmcleran/tinymind/tree/master/examples/energy_efficiency) · [page]({{ site.baseurl }}/examples/energy_efficiency)

### Optical Handwritten Digits — 8×8 image classifier
- **Dataset:** [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) — 8×8 bitmaps (64 px, 0..16) · 10-class.
- **Model:** MLP 64→32→10, ReLU hidden, 10 sigmoid (argmax). Per-pixel z-score with constant-zero guard, 60k iters.
- **Data:** ships real data (`optdigits.tra` 3823 rows + `optdigits.tes` 1797 rows).
- **Result:** ~96% test accuracy (1728/1797). Real 64-feature image task in fixed-point.
- [`examples/optical_digits`](https://github.com/danmcleran/tinymind/tree/master/examples/optical_digits) · [page]({{ site.baseurl }}/examples/optical_digits)
- **int8 CNN from ONNX:** a residual CNN trained in PyTorch, quantized by ONNX Runtime and run from a generated `model.hpp` reaches 97.0% (1743/1797) with all activations in a 1,024-byte arena. [`examples/onnx_digits_int8`](https://github.com/danmcleran/tinymind/tree/master/examples/onnx_digits_int8) · [page]({{ site.baseurl }}/examples/onnx_digits_int8)

### Predictive Maintenance — binary failure classifier
- **Dataset:** [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) — milling-machine readings · binary (failure / no-failure).
- **Model:** MLP 10→24→1, ReLU hidden, single sigmoid. 5 process features + **3 physics product features** (power, overstrain, temp gap) + 2-dim variant one-hot. 50/50 balanced sampling for the ~3.4% failure rate.
- **Data:** optional real data (`ai4i2020.csv`); else synthesizes 10k rows from the documented HDF/PWF/OSF/TWF/RNF rules.
- **Result:** synthetic data (seed 7): recall 0.85, precision 0.65, F1 0.74; real CSV over seeds 1-10: recall 0.80, precision 0.65, F1 0.71.
- [`examples/predictive_maintenance`](https://github.com/danmcleran/tinymind/tree/master/examples/predictive_maintenance) · [page]({{ site.baseurl }}/examples/predictive_maintenance)

### Human Activity Recognition — recurrent (LSTM)
- **Dataset:** [UCI HAR Using Smartphones](https://archive.ics.uci.edu/dataset/240) — tri-axial accelerometer · activity classes.
- **Model:** Q16.16 **LSTM** 3→16 (tanh)→4 sigmoid, stateful per 32-step window, argmax at final step. Classes: WALKING / WALKING_UPSTAIRS / WALKING_DOWNSTAIRS / SITTING.
- **Data:** optional real data (long-format `har.csv`); else synthesizes accelerometer windows in which upstairs and downstairs are time reversals of each other, so only sample order separates them.
- **Result:** 100% test accuracy (200/200) on the default seed and 87.0% ± 20.1% over 10 seeds, against 50% with only the readout trained and 52.5% for a nearest centroid on per-axis mean + std. `LstmNeuralNetwork<>` for sequence classification.
- [`examples/har_activity`](https://github.com/danmcleran/tinymind/tree/master/examples/har_activity) · [page]({{ site.baseurl }}/examples/har_activity)

### Japanese Vowels — recurrent (Elman), offline-float → fixed-point sweep
- **Dataset:** [UCI Japanese Vowels](https://archive.ics.uci.edu/dataset/128/japanese+vowels) — 9 speakers · 12 LPC cepstrum coeffs · 7–29 frame sequences · 270 train / 370 test.
- **Model:** `ElmanNeuralNetwork` 12→16 (tanh, recurrent)→9 sigmoid, per-frame scores summed over the utterance, argmax speaker. z-score/3 input scaling.
- **Data:** ships real data (`ae.train` / `ae.test`).
- **Result:** the deployment-flow demo — trained offline in **double**, then swept across fixed-point formats. **Q8.8 matches double-precision accuracy exactly (92.97%)** in 1.2 KB of weights (4× smaller); Q4.4 scores 92.70% in 617 bytes. About a point below the Kudo et al. 1999 paper baseline (94.1%).
- [`examples/elman_vowels`](https://github.com/danmcleran/tinymind/tree/master/examples/elman_vowels) · [page]({{ site.baseurl }}/examples/elman_vowels)

### Air Quality Forecasting — recurrent (LSTM)
- **Dataset:** [UCI Air Quality](https://archive.ics.uci.edu/dataset/360) — hourly pollutant series.
- **Model:** Q16.16 **LSTM** 1→16 (tanh)→1 sigmoid, next-hour forecaster. 24-hour state reset per BPTT segment, series normalized to [0.1, 0.9].
- **Data:** optional real data (`AirQualityUCI.csv`, `CO(GT)` column, `;`-separated, decimal comma, `-200` = missing); else a synthetic daily-cycle CO series.
- **Result:** one-step-ahead MAE ≈ 0.070 over a 1.3–3.0 range.
- [`examples/air_quality`](https://github.com/danmcleran/tinymind/tree/master/examples/air_quality) · [page]({{ site.baseurl }}/examples/air_quality)

### Gas Sensor Array Drift — drift demonstration
- **Dataset:** [UCI Gas Sensor Array Drift](https://archive.ics.uci.edu/dataset/224) — 16 chemo-resistive sensors × 8 features, 36 months / 10 batches · 6-gas classification.
- **Model:** MLP 128→32→6, ReLU hidden, 6 sigmoid (argmax). Train on batch 1, evaluate every later batch; normalization fixed to batch-1 stats (deliberately *not* drift-corrected).
- **Data:** synthetic, UCI-inspired (per-batch multiplicative gain + additive offset stand in for sensor aging).
- **Result:** accuracy decays from ~1.0 (batch 1) to ~0.81 (batch 10) — the drift curve is the point.
- [`examples/gas_sensor_drift`](https://github.com/danmcleran/tinymind/tree/master/examples/gas_sensor_drift) · [page]({{ site.baseurl }}/examples/gas_sensor_drift)

---

## Summary

| Example | UCI dataset | Task | Capability | Data mode |
|---|---|---|---|---|
| Iris | Iris | 3-class | `NeuralNetwork<>` MLP | ships real |
| Energy Efficiency | Energy Efficiency | 2-target regression | MLP, linear readout | ships real |
| Optical Digits | Optical Digits (8×8) | 10-class image | MLP | ships real |
| Predictive Maintenance | AI4I 2020 | binary | MLP + physics features | optional real |
| HAR Activity | HAR Smartphones | seq classification | `LstmNeuralNetwork<>` | optional real |
| Japanese Vowels | Japanese Vowels | seq classification | `ElmanNeuralNetwork<>`, float→Q8.8 sweep | ships real |
| Air Quality | Air Quality | seq forecasting | `LstmNeuralNetwork<>` | optional real |
| Gas Sensor Drift | Gas Sensor Array Drift | 6-class + drift | MLP + batchnorm story | synthetic, UCI-inspired |

See the [Example Gallery]({{ site.baseurl }}/gallery) for the behavior plots, or
each example's own page for the full write-up.
