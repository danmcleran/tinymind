---
title: On-device Vibration Anomaly Detection
parent: Examples
nav_order: 64
layout: default
---

# On-device Vibration Anomaly Detection

This is a sensor-node pipeline that learns what normal vibration looks like on the device itself, then raises alarms when it changes. Every step of it uses integer arithmetic only. The machine is synthetic: its speed wanders between 28 and 32 Hz and its load moves the level by ±6 dB. Three faults (bearing, imbalance and looseness) each grow from nothing to full severity.

## How it works

- `QLogMelSpectrogram<256, 32>` turns each 256-sample frame (3,200 Hz, hop 128) into 32 mel bands. The frame's mean band is subtracted, so the features describe the spectrum's shape rather than its level, and they are mapped onto int8.
- `QKMeansAnomalyTrainer<32, 8>` runs online k-means for 120 s, one frame at a time, and measures how much each feature varies around its centroid.
- The first `calibrate()` freezes the centroids and weights each feature inversely to that variance. Over the next 60 s, it measures each cluster's mean squared radius.
- The score is the weighted distance to the nearest centroid, divided by that cluster's radius, in Q8. The alarm threshold is 1.25 times the largest score seen over a further 60 s of normal running.
- Three comparison detectors are scored on the same features: the same trainer with the weights off (a plain Euclidean distance), and two Gaussians fitted on the host to the learning frames, one diagonal (`QDiagGaussianAnomaly`) and one with a full covariance matrix (`QGaussianAnomaly`).

## Check the sensor first

The example's sensor always works. On a real device, keep the windows of a faulty sensor away from the trainer and the score:

- **Stuck.** The standard deviation of the raw window, from `QTimeStats` in `cpp/qfeatures.hpp`, is near 0. It is seldom exactly 0, because the converter still adds a little noise. Measure a healthy sensor at rest, and set a minimum below its standard deviation and above the converter's noise alone. If the two are about the same, this check cannot tell a stuck sensor from one at rest.
- **Saturated.** Count the samples at the sensor's limits, such as 0 and 4095 for a 12-bit converter. The library does not know these limits.

A stuck sensor does the most harm while the trainer learns. A feature that barely moves then gets a weight of up to 256, so its normal values score as anomalies once the sensor works again. In a small simulation with four features of equal spread, one of them stuck during learning and calibration, a threshold that 0.1% of the samples passed while it was stuck was passed by 85% of the normal samples afterwards. The model stays that way until `reset()` and a new learning phase.

## Build and run

```bash
cd examples/vibration_anomaly
make release
make run
make plot      # needs matplotlib in a venv
```

## Output

![Vibration anomaly detection]({{ site.baseurl }}/assets/plots/vibration_anomaly.png)

The k-means learned on the device matches the diagonal Gaussian fitted on the host. It catches the bearing defect at 8% of full severity and looseness at 16%. It raises alarms on 70% of the imbalance fault's frames, with 0.17% false alarms in normal running.

The Euclidean k-means never raises a sustained alarm on the imbalance fault. That fault changes a few low-frequency bands, and an unweighted distance over 32 features loses the change among bands that vary a lot in normal running. The per-feature weights recover it.

Over machine seeds 11 to 15, the weighted k-means averages alarm rates of 92.1% (bearing), 65.4% (imbalance) and 85.0% (looseness), with 0.10 to 0.17% false alarms.

The full-covariance Gaussian also knows which combinations of band values occur in normal running, and the imbalance moves the bands in a combination that normal running does not produce. Over the same seeds it keeps 84.8% of the imbalance frames in alarm (65.2% for the diagonal Gaussian) and first alarms at 17% of full severity rather than 40%; its imbalance AUC is 0.967 against 0.941. It does slightly worse on looseness (80.2% against 85.1%). Its score is 204 bytes of code and 1,189 bytes of tables for 32 features, and takes 0.38 ms on the L031K6.

For a Cortex-M0+ at `-Os`, the detector is 1,318 bytes of code and the trainer 1,768 bytes of RAM, with at most 72 bytes of stack. With the log-mel front end, the node needs about 3.5 KB of RAM. On the NUCLEO-L031K6 at 32 MHz a k-means score takes 0.74 ms and a learning step 0.80 ms; with the 4.1 ms log-mel frame, scoring takes 6% of the CPU at 3.2 kHz ([`benchmarks/tier1_onboard`](https://github.com/danmcleran/tinymind/tree/master/benchmarks/tier1_onboard)).

[Source on GitHub](https://github.com/danmcleran/tinymind/tree/master/examples/vibration_anomaly)
