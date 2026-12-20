---
title: Autoencoder Anomaly Detection (int8)
parent: Examples
nav_order: 76
layout: default
---

# Autoencoder Anomaly Detection (int8)

A generated int8 autoencoder learns to copy normal images, and what it cannot copy raises an alarm. Normal images are the UCI optical digits 0 to 4. The anomalies are the digits 5 to 9 and normal digits with two columns lost, a patch inverted or noise on every pixel. Training needs no anomalies. [`QReconstructionError`]({{ site.baseurl }}/architectures/int8-quantization#autoencoder-reconstruction-error) computes the score in integer arithmetic.

## How it works

- **Model:** four dense layers, 64 to 48 to 8 to 48 to 64 values, trained in Keras on 1,537 digits and quantized by `TFLiteConverter`. The TFLite importer, with `reconstruction=True`, generates `model.hpp` and its `modelReconstructionError()`: 6,912 bytes of weights and a 112-byte arena.
- **Threshold:** `QScoreHistogram` collects the scores of 384 held-out normal digits and gives the conformal threshold for a 5% false alarm level. `QAbstentionGate` raises the alarms and keeps a moving average of their rate.
- **Baselines:** a full-covariance and a diagonal Gaussian (`QGaussianAnomaly`, `QDiagGaussianAnomaly`) fitted to the same digits.
- **Check:** every int8 output of the 4,500 test images equals TensorFlow Lite for Microcontrollers', or the program fails.

## Results

AUROC, the chance that an anomaly scores above a normal digit:

| Detector | unseen digit | lost columns | inverted patch | pixel noise |
|---|---:|---:|---:|---:|
| autoencoder, float | 0.962 | 0.948 | 0.992 | 0.945 |
| autoencoder, int8 | 0.962 | 0.948 | 0.992 | 0.946 |
| full Gaussian | 0.898 | 0.847 | 0.987 | 0.999 |
| diagonal Gaussian | 0.553 | 0.792 | 0.827 | 0.992 |

The autoencoder is better when the structure of an image is wrong, and the Gaussians are better at noise, which moves pixels that never move in normal digits. Over five training seeds the autoencoder's mean AUROC on unseen digits is 0.960 (worst 0.953).

At the 5% level the autoencoder flags 86.6% of the unseen digits and 8.0% of the normal test digits. The excess over 5% comes from the test digits' writers, whom neither the training nor the held-out digits include: the bound assumes that the calibration images resemble the ones seen later.

On the Cortex-M0+ (NUCLEO-L031K6, 32 MHz, `-O3`) the model takes 94,010 cycles per image (2.94 ms) and the score 2,209. On the Cortex-M4 (NUCLEO-F411RE) they take 37,309 cycles, or 25,271 with the Arm DSP backend, and 1,203.

![Autoencoder anomaly detection]({{ site.baseurl }}/assets/plots/tflite_autoencoder_digits_int8.png)

## Build and run

```bash
cd examples/tflite_autoencoder_digits_int8
make release
make run      # AUROC, alarms, agreement with TFLM, CSVs in output/
make plot     # needs matplotlib in a venv
```

[Source and full write-up](https://github.com/danmcleran/tinymind/tree/master/examples/tflite_autoencoder_digits_int8)
