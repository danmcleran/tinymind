# vibration_faults (which fault, on machines it was not trained on)

[`vibration_anomaly`](../vibration_anomaly) tells whether a machine has
changed. This example tells which fault it has: an outer-race bearing defect,
imbalance or mechanical looseness. The classifier is trained on four machines
and tested on four others. It compares the integer sensor features of
`cpp/qfeatures.hpp` with the log-mel front end of `cpp/qmel.hpp`. Everything
on the device path uses integer arithmetic only.

## The fleet

The machine is the synthetic one of `vibration_anomaly`: int16 samples at
3,200 per second, a running speed that wanders slowly, a load that moves the
level, the speed's harmonics and broadband noise. Here each machine draws its
own parameters from its seed:

  * running speed from 20 to 40 Hz, wandering by up to 1.5 Hz;
  * the size and phase of the 2x, 3x and 4x harmonics;
  * the bearing geometry: the defect strikes 3 to 5 times per revolution;
  * the structural resonance the impacts ring, from 600 to 1,200 Hz;
  * the noise floor and the load.

The faults are those of `vibration_anomaly`. The bearing defect rings the
resonance, imbalance grows the 1x component to three times its size, and
looseness adds a half-order and the 5x to 12x harmonics.

Each run starts with 30 s of normal running at commissioning. A training run
then has normal running and each fault from 20% to full severity. A test run
has 60 s of normal running, then each fault growing from nothing to full
severity over 60 s, with 30 s of normal running between faults. The
commissioning frames are not scored.

## The features

Each 256-sample frame (hop 128) is classified. Five feature sets are compared:

| Set | Front end | Features |
|---|---|---|
| `logmel32` | `QLogMelSpectrogram<256, 32>`, 5 to 1,600 Hz | 32 bands less their mean (`vibration_anomaly`'s features) |
| `logmel8` | `QLogMelSpectrogram<256, 8>`, 5 to 1,600 Hz | 8 bands less their mean |
| `bands` | `QBandEnergies<256, 8>`, rectangular bands with mel-spaced edges (FFT bins 1, 10, 20, 32, 46, 63, 81, 103, 129) | 8 band energies less the broadband energy, and the spectral centroid |
| `stats` | `QTimeStats<256>` | crest factor, skewness, excess kurtosis, zero crossings |
| `bands+stats` | both | 13 |

Each set is used in two modes:

  * **absolute:** the features as computed;
  * **baseline:** the machine's baseline is subtracted. The baseline is the
    mean of each feature over the 30 s of commissioning, which a device keeps
    as a running sum.

Each feature is mapped to int8 by an affine map fitted to the training frames,
at 1/24 of its standard deviation per step.

The classifier is one full-covariance Gaussian per condition
(`QGaussianAnomaly<F, 1>` from `cpp/qanomaly.hpp`), fitted on the host to
that condition's training frames. A frame goes to the condition with the
lowest score, which is the largest likelihood: a quadratic discriminant in
integer arithmetic. No set is given a different classifier.

### How the band counts were chosen

The feature counts were chosen on five validation fleets (seeds 1001, 2001,
3001, 4001 and 5001). The results below are on five other fleets (seeds 11,
211, 411, 611 and 811). On the validation fleets, with the baseline:

  * **Fewer bands were better.** Log-mel with 32 bands averaged 81.8%
    balanced accuracy, with 8 bands 98.2%. The more features, the more
    there is to fit from four machines, and the less it carries over to a
    machine with a different speed.
  * **Rectangular bands need the same spacing.** 16 rectangular bands spaced
    geometrically from bin 1 average 83.8%. That layout gives each of the
    lowest bands a single 12.5 Hz bin, so a harmonic moves between bands from
    one machine to the next. 8 rectangular bands with mel-spaced edges
    average 99.3%.

## Results

```
mean over 5 fleets: recall on normal running, and on each fault by severity; balanced = mean
recall over normal running and the faults at 25% of full severity or more (worst fleet in
brackets)
mode     set         feat  normal fault       0-25%  25-50%  50-75% 75-100%  balanced (worst)
absolute logmel32      32   85.0% bearing     10.1%   25.7%   29.0%   33.4%
                                  imbalance   38.4%   75.3%   88.7%   99.1%
                                  looseness   21.1%   85.1%   97.2%   99.4%     74.0% (65.4%)
absolute logmel8        8   91.0% bearing     47.3%   82.9%   89.4%   93.4%
                                  imbalance   19.8%   58.9%   86.6%   95.4%
                                  looseness   32.5%   96.9%  100.0%  100.0%     89.7% (86.2%)
absolute bands          9   89.4% bearing     58.3%  100.0%  100.0%  100.0%
                                  imbalance   26.2%   63.0%   87.2%   98.2%
                                  looseness   27.1%   96.5%  100.0%  100.0%     92.7% (86.2%)
absolute stats          4   52.9% bearing     39.8%   92.0%   97.4%  100.0%
                                  imbalance   31.6%   64.3%   81.0%   89.0%
                                  looseness   28.2%   49.3%   62.6%   65.9%     71.7% (67.0%)
absolute bands+stats   13   77.6% bearing     60.7%   99.9%  100.0%  100.0%
                                  imbalance   32.7%   70.9%   89.4%   97.0%
                                  looseness   36.1%   96.4%  100.0%  100.0%     90.5% (83.9%)
baseline logmel32      32   96.5% bearing     19.4%   40.8%   55.3%   65.5%
                                  imbalance   64.0%  100.0%  100.0%  100.0%
                                  looseness   29.9%   92.8%   99.2%   99.9%     86.9% (75.5%)
baseline logmel8        8   98.7% bearing     56.4%   94.2%   99.5%   99.9%
                                  imbalance   41.0%   99.0%  100.0%  100.0%
                                  looseness   44.9%   99.9%  100.0%  100.0%     99.1% (96.7%)
baseline bands          9   99.3% bearing     61.8%   99.8%  100.0%  100.0%
                                  imbalance   52.5%   99.9%  100.0%  100.0%
                                  looseness   34.5%   98.4%  100.0%  100.0%     99.7% (99.2%)
baseline stats          4   65.2% bearing     40.0%   94.1%   99.8%  100.0%
                                  imbalance   33.4%   50.2%   54.0%   56.7%
                                  looseness   23.9%   51.8%   68.5%   73.1%     70.3% (52.4%)
baseline bands+stats   13   93.9% bearing     62.9%  100.0%  100.0%  100.0%
                                  imbalance   51.6%   96.8%   96.8%   98.7%
                                  looseness   36.1%   98.4%  100.0%  100.0%     97.7% (94.6%)
classifier tables (int8 map and four Gaussians): logmel32 5012 bytes, logmel8 500 bytes, bands 596 bytes, stats 196 bytes, bands+stats 1060 bytes
```

Balanced accuracy is the mean recall over normal running and the three
faults at 25% of full severity or more. A fault below 25% of full severity
is often still too small to tell from normal running. The table gives the
mean over the five fleets, with the worst fleet in brackets.

**The baseline is what makes the classifier carry over to a new machine.**
Without it, every set calls normal running a fault on some machines: each
machine's own harmonic mix looks to the classifier like an imbalance or
looseness. Subtracting the machine's own normal running leaves the change,
which is what the faults have in common across machines. For every spectral
set it raises balanced accuracy by 7 to 13 points.

**The rectangular bands do as well as the log-mel bands, for less.** With
the baseline, the 8 bands and centroid of `QBandEnergies` reach 99.7%
balanced accuracy, and 99.2% on the worst fleet. They call 99.3% of normal
running normal, and from 25% of full severity on they classify at least 98%
of each fault's frames correctly. The 8
log-mel bands reach 99.1% (worst fleet 96.7%). The 32 log-mel bands of
`vibration_anomaly` fit the four training machines too closely and reach
86.9%. On two fleets of the five they classify fewer than half of the
bearing defect's frames correctly even at full severity, calling most of the
rest imbalance. On the Cortex-M0+ the rectangular bands also take 38% fewer
cycles than the 8 log-mel bands (see below).

**The time-domain statistics do not pay for themselves here.** On their own
they catch the bearing defect, since its impacts raise the crest factor and
kurtosis: 94% of its frames at 25% to 50% of full severity, and nearly all
above. But they cannot reliably tell imbalance or looseness from normal
running. Those faults change the harmonics and
leave the waveform's shape statistics nearly as they were. Added to the
bands, they lower the accuracy, from 99.7% to 97.7%, because they are noisy
over a 256-sample frame and give the classifier more to fit from four
machines. On the Cortex-M0+ they also cost 60% as many cycles as the
bands. A
signal whose faults show in its waveform's shape and not in its spectrum
would need them; this one does not.

![Vibration fault classification](../../docs/assets/plots/vibration_faults.png)

Top: the true condition and each set's prediction over the test run of
machine 111 (fleet 11), with its baseline. Bottom left: recall on the three
faults by severity, the mean over five fleets. Bottom right: balanced
accuracy with and without the baseline; the whisker drops to the worst
fleet.

## Cost on the boards

Cycles per call, median of 33, from
[`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard) (`IMG=faults`,
`-O3`, arm-none-eabi-gcc 13.2.1). Every output matched the host's
bit for bit.

| Workload | NUCLEO-L031K6, Cortex-M0+ | NUCLEO-F411RE, Cortex-M4 |
|---|---|---|
| `QLogMelSpectrogram<256, 32>` | 130,800 | 39,322 |
| `QLogMelSpectrogram<256, 8>` | 122,102 | 36,947 |
| `QBandEnergies<256, 8>` with the spectral summary | 75,866 | 35,077 |
| `QTimeStats<256>` | 45,542 | 16,341 |
| Classifier, 9 features, 4 conditions | 6,641 | 2,451 |
| Classifier, 32 features, 4 conditions | 49,807 | 29,312 |

A frame arrives every 40 ms (128 new samples at 3,200 per second):

  * **`bands`** (the bands plus the 9-feature classifier) takes 82,507
    cycles on the L031K6 at 32 MHz: 2.6 ms, 6.4% of the CPU.
  * **`logmel32`** (the 32-band front end and its classifier) takes
    180,607 cycles: 5.6 ms, 14%.
  * On the F411 at 100 MHz they take 0.38 ms and 0.69 ms.

The FFT is most of the work on the Cortex-M4, so there the three spectral
front ends are within 12% of each other. On the Cortex-M0+, which has no
64-bit multiply, the log-mel filters' 64-bit weighted sums cost more, and the
rectangular bands, which only add, take 38% fewer cycles than 8 log-mel
bands. `QTimeStats` is exact to its last bit, with a 128-bit sum of fourth
powers; on the Cortex-M0+ it forms its cubes and fourth powers from 32-bit
products.

Memory, for a Cortex-M0+:

  * **Code at `-Os`:** `QBandEnergies::forward` is 600 bytes and
    `QLogMelSpectrogram::forward` 472. Both share the 864-byte real FFT and
    252 bytes of log code and table. `QTimeStats` is about 3.4 KB.
  * **Tables in flash:** the window and twiddles take 1,024 bytes, shared
    by both front ends. The bands add 32 bytes; 8 log-mel bands add 480
    (448 of filter weights) and 32 log-mel bands 620. The classifier
    tables take 596 bytes for the 9 band features and 5,012 bytes for the
    32 log-mel bands.
  * **RAM:** the front ends share a 1,028-byte workspace. The baseline is
    one int32 per feature. The deepest stack above the harness's own on the
    L031K6 at `-O3` is 200 bytes for the bands, 112 for log-mel, 92 for the
    classifier, and 552 for `QTimeStats`.

## Build and run

```bash
cd examples/vibration_faults
make release
make run        # the five fleets; writes output/vibration_faults.csv (fleet 11's test frames),
                # output/vibration_faults_summary.csv and output/vibration_faults_confusion.csv
cd output && ./vibration_faults 1001   # one fleet: train on machines 1001-1004, test on 1101-1104
make plot       # needs matplotlib in a venv
```

The signal is synthetic, and the faults are built from the same parts on
every machine. A real fleet differs in more ways (mounting, sensor
orientation, operating states), and needs training data from machines like
the ones it will run on.
