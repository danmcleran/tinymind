# vibration_anomaly (anomaly detection that learns "normal" on the device)

A vibration sensor node has to learn what normal looks like on the machine it is
bolted to, and then raise an alarm when that changes. This example runs that
pipeline on a synthetic machine, frame by frame, the way a node would.
Everything on the detection path uses integer arithmetic only:

  * `cpp/qmel.hpp` computes the log-mel features;
  * `cpp/qanomaly.hpp` learns the baseline and scores each frame.

## The machine

The signal is int16 at 3,200 samples per second. The motor's speed wanders
between 28 and 32 Hz, and its load moves the overall level by up to ±6 dB.
The spectrum has the running speed, three harmonics and broadband noise. Three
faults each grow from nothing to full severity over 60 seconds:

  * **bearing**: an outer-race defect. Impacts at 3.57x the running speed
    ring a damped 900 Hz resonance.
  * **imbalance**: the 1x component grows to three times its normal size.
  * **looseness**: half-order and 5x to 12x harmonics appear.

## The pipeline

1. **Features.** `QLogMelSpectrogram<256, 32>` takes each 256-sample frame
   (hop 128) and produces 32 mel bands from 5 to 1,600 Hz. The frame's mean
   band is subtracted, so the features describe the spectrum's shape rather
   than its level. They are then mapped to int8 at 1/8 nat per step.
2. **Learn (120 s).** `QKMeansAnomalyTrainer<32, 8>` learns 8 centroids
   with online k-means, one frame at a time. It also measures how much each
   feature varies around its centroid.
3. **Calibrate (60 s).** The trainer freezes the centroids and sets one
   weight per feature, inversely proportional to that feature's variance in
   normal running. It then measures each cluster's mean squared radius.
4. **Threshold (60 s).** The alarm threshold is the largest score seen,
   times 1.25.
5. **Test.** 60 s of normal running, then each fault, with 30 s of normal
   running between faults.

For comparison, three other detectors are scored on the same features:

  * the same trainer with the feature weights off, which gives a plain
    Euclidean distance;
  * a one-component diagonal Gaussian (`QDiagGaussianAnomaly`), fitted on
    the host to the 120 s of learning frames;
  * a one-component Gaussian with a full covariance matrix
    (`QGaussianAnomaly`), fitted to the same frames.

All use the same thresholding rule.

## Results

```
machine seed 11; learned 8 clusters from 2998 frames; thresholds: k-means 761 and 782 (Q8 radii^2), Gaussians 14051 and 10355 (Q8 nats)
kmeans     normal running: 3000 frames, false alarms 0.17%
kmeans     bearing  : AUC 0.984, alarms on 93.1% of frames, first sustained alarm at severity 0.08
kmeans     imbalance: AUC 0.943, alarms on 69.9% of frames, first sustained alarm at severity 0.36
kmeans     looseness: AUC 0.964, alarms on 85.5% of frames, first sustained alarm at severity 0.16
euclidean  normal running: 3000 frames, false alarms 0.10%
euclidean  bearing  : AUC 0.984, alarms on 92.2% of frames, first sustained alarm at severity 0.10
euclidean  imbalance: AUC 0.762, alarms on 0.1% of frames, first sustained alarm at severity -1.00
euclidean  looseness: AUC 0.960, alarms on 83.9% of frames, first sustained alarm at severity 0.17
gaussian   normal running: 3000 frames, false alarms 0.13%
gaussian   bearing  : AUC 0.984, alarms on 92.7% of frames, first sustained alarm at severity 0.08
gaussian   imbalance: AUC 0.946, alarms on 69.1% of frames, first sustained alarm at severity 0.36
gaussian   looseness: AUC 0.964, alarms on 85.5% of frames, first sustained alarm at severity 0.16
fullcov    normal running: 3000 frames, false alarms 0.10%
fullcov    bearing  : AUC 0.984, alarms on 91.5% of frames, first sustained alarm at severity 0.10
fullcov    imbalance: AUC 0.965, alarms on 83.9% of frames, first sustained alarm at severity 0.17
fullcov    looseness: AUC 0.957, alarms on 80.3% of frames, first sustained alarm at severity 0.22
```

A "sustained alarm" is 8 alarmed frames in a row, about a third of a second.
Severity -1.00 means no sustained alarm ever happened.

The k-means trained on the device does as well as the diagonal Gaussian
fitted on the host:

  * It catches the bearing defect at 8% of full severity and looseness at 16%.
  * The two detectors raise alarms on the same share of each fault, within
    1.1 percentage points.
  * False alarms in normal running stay at or below 0.17%.

The feature weights are what make this work. The imbalance changes a few
low-frequency bands, and in a plain Euclidean distance over 32 features
that change is lost among bands that vary a lot in normal running. The
Euclidean k-means never raises a sustained alarm on it. With the weights,
a band that is normally steady counts for more when it moves.

The full covariance goes one step further. The diagonal detectors judge
each band against its own normal range. The full covariance also knows
which combinations of band values occur in normal running, and the
imbalance moves the bands in a combination that normal running does not
produce. It catches the imbalance at 17% of full
severity rather than 36%, and keeps 83.9% of the imbalance frames in alarm
rather than 70%. It does slightly worse on looseness, which the diagonal
detectors already see well.

Over machine seeds 11 to 15, the averages hold:

| | Bearing | Imbalance | Looseness |
|---|---|---|---|
| Weighted k-means, alarm rate | 92.1% | 65.4% | 85.0% |
| Weighted k-means, first alarm at severity | 0.10 | 0.39 | 0.17 |
| Diagonal Gaussian, alarm rate | 92.3% | 65.2% | 85.1% |
| Full-covariance Gaussian, alarm rate | 91.9% | 84.8% | 80.2% |
| Full-covariance Gaussian, first alarm at severity | 0.09 | 0.17 | 0.22 |
| AUC, diagonal Gaussian | 0.985 | 0.941 | 0.969 |
| AUC, full-covariance Gaussian | 0.984 | 0.967 | 0.963 |

  * False alarms were 0.10–0.17% on every seed for the weighted k-means
    and both Gaussians.
  * The Euclidean k-means never raised a sustained alarm on the imbalance
    fault on any seed (AUC 0.76–0.78).

![Vibration anomaly detection](../../docs/assets/plots/vibration_anomaly.png)

Top: score divided by threshold over the test run, on a log scale; the
faults are shaded. Bottom left: the share of each fault's frames in alarm.
Bottom right: the severity at which each fault first raised a sustained
alarm.

## Cost on a Cortex-M0+

Built with `arm-none-eabi-g++ -mcpu=cortex-m0plus -Os`, for 32 features and
8 clusters:

  * **Code:** 1,318 bytes for learning, calibration and scoring, plus the
    Gaussian score.
  * **Stack:** at most 72 bytes.
  * **Trainer RAM:** 1,768 bytes, which holds the model it learns.

Together with the log-mel front end (1,710 bytes of code and a 1,028-byte
workspace) and a 512-byte frame buffer, the whole node fits in about 3.5 KB
of RAM. The STM32L031K6 has 8 KB.

The full-covariance Gaussian over 32 features is 204 bytes of code at
`-Os` and 1,189 bytes of tables (the 528-entry int16 lower triangle of the
whitening matrix, an offset per feature, a shift and a bias), with at most
40 bytes of stack.

On the NUCLEO-L031K6 at 32 MHz
([`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard), `-O3`), a
k-means score takes 23,570 cycles (0.74 ms), a learning step 25,550
(0.80 ms), a 4-component Gaussian score 12,435 (0.39 ms) and the
full-covariance Gaussian score 12,153 (0.38 ms). With the
131,239-cycle log-mel frame, scoring one frame takes 4.8 ms of the 80 ms
the frame lasts at 3.2 kHz: 6% of the CPU.

## Build and run

```bash
cd examples/vibration_anomaly
make release
make run       # writes output/vibration_anomaly.csv and output/vibration_anomaly_summary.csv
cd output && ./vibration_anomaly 12   # another machine seed (default 11)
make plot      # needs matplotlib in a venv
```

The signal is synthetic. A real machine needs a longer learning period that
covers all of its normal operating states.
