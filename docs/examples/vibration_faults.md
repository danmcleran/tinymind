---
title: Vibration Fault Classification
parent: Examples
nav_order: 75
layout: default
---

# Vibration Fault Classification

This example tells which fault a machine has (an outer-race bearing defect, imbalance or mechanical looseness), on machines the classifier was not trained on. It compares the integer sensor features of `cpp/qfeatures.hpp` with the log-mel front end, using the same classifier for each. The machines are synthetic. Each draws its own running speed (20 to 40 Hz), harmonic mix, bearing geometry, structural resonance (600 to 1,200 Hz), noise floor and load. The classifier is trained on four machines and tested on four others, for each of five fleets.

## How it works

- Each 256-sample frame (3,200 Hz, hop 128) gives five feature sets:
  - 32 log-mel bands (`vibration_anomaly`'s features);
  - 8 log-mel bands;
  - `QBandEnergies<256, 8>`: 8 rectangular bands with mel-spaced edges, less the broadband energy, plus the spectral centroid;
  - `QTimeStats<256>`: crest factor, skewness, kurtosis and zero crossings;
  - the bands and the statistics together.
- Each set is also tried less the machine's baseline: the mean of each feature over 30 s of normal running at commissioning, which a device keeps as a running sum.
- Each feature is mapped to int8 at 1/24 of its standard deviation per step. Then one full-covariance Gaussian per condition (`QGaussianAnomaly<F, 1>`) is fitted on the host, and a frame goes to the condition with the lowest score: a quadratic discriminant in integer arithmetic.
- The band counts were chosen on five validation fleets, and the results come from five other fleets.

## Build and run

```bash
cd examples/vibration_faults
make release
make run
make plot      # needs matplotlib in a venv
```

## Output

![Vibration fault classification]({{ site.baseurl }}/assets/plots/vibration_faults.png)

Results are the mean over five fleets, with the machine's baseline subtracted. Balanced accuracy is the mean recall over normal running and the faults from 25% of full severity on.

| Features | Normal running called normal | Balanced accuracy (worst fleet) | Classifier tables |
|---|---|---|---|
| `QBandEnergies`, 8 bands + centroid | 99.3% | 99.7% (99.2%) | 596 bytes |
| Log-mel, 8 bands | 98.7% | 99.1% (96.7%) | 500 bytes |
| Log-mel, 32 bands | 96.5% | 86.9% (75.5%) | 5,012 bytes |
| `QTimeStats`, 4 statistics | 65.2% | 70.3% (52.4%) | 196 bytes |
| Bands + statistics | 93.9% | 97.7% (94.6%) | 1,060 bytes |

What the results show:

- **The baseline is what carries the classifier over to a new machine.** Without it, each machine's own harmonic mix looks like a fault, and every spectral set loses 7 to 13 points of balanced accuracy.
- **Few, wide bands carry over better than many narrow ones.** The 32 log-mel bands fit the four training machines too closely. So do rectangular bands that give each low harmonic its own FFT bin: 16 of them, spaced geometrically, averaged 83.8% on the validation fleets.
- **Rectangular bands do as well as triangular mel filters at the same spacing.** On the Cortex-M0+ they also take 38% fewer cycles.
- **The time-domain statistics do not pay for themselves on this machine.**
  - On their own they catch the bearing defect, whose impacts raise the crest factor and kurtosis. They cannot reliably separate imbalance or looseness from normal running.
  - Added to the bands, they lower accuracy.
  - On the Cortex-M0+ they cost 60% as many cycles as the bands.

Cycles per frame, measured on the boards with every output bit-exact with the host ([`benchmarks/tier1_onboard`](https://github.com/danmcleran/tinymind/tree/master/benchmarks/tier1_onboard), `IMG=faults`, `-O3`):

| Workload | NUCLEO-L031K6 (Cortex-M0+) | NUCLEO-F411RE (Cortex-M4) |
|---|---|---|
| `QLogMelSpectrogram<256, 32>` | 130,800 | 39,322 |
| `QLogMelSpectrogram<256, 8>` | 122,102 | 36,947 |
| `QBandEnergies<256, 8>` | 75,866 | 35,077 |
| `QTimeStats<256>` | 45,542 | 16,341 |
| Classifier, 9 features | 6,641 | 2,451 |
| Classifier, 32 features | 49,807 | 29,312 |

On the L031K6 at 32 MHz, the bands and their classifier take 2.6 ms per 40 ms frame, 6.4% of the CPU. The 32-band log-mel pipeline takes 5.6 ms, 14%.

[Source on GitHub](https://github.com/danmcleran/tinymind/tree/master/examples/vibration_faults)
