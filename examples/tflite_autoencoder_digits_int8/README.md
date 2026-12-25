# tflite_autoencoder_digits_int8

Anomaly detection with a generated int8 autoencoder. The network learns to
copy normal images, here the optical digits 0 to 4, through a layer of eight
values. It has never learned to copy anything else, so the distance between
an image and its copy is an anomaly score. No anomaly is needed for training.

Keras trains the model, TensorFlow's `TFLiteConverter` quantizes it to an
int8 `.tflite` file, and `apps/import_tflite` generates `weights.hpp` and
`model.hpp` from it with `reconstruction=True`. That option also writes
`modelReconstructionError(input, output)`, which uses `QReconstructionError`
(`cpp/qanomaly.hpp`): the root mean squared error between the input and the
output, in integer arithmetic.

## The data

The digits are the 8 x 8 UCI optical digits of
[`examples/optical_digits`](../optical_digits). The model trains on 1,537 of
`optdigits.tra`'s digits 0 to 4. Every fifth one, 384 in all, is held out to
set the alarm threshold. The test images come from `optdigits.tes`, whose
digits were written by other people:

| Set | Images | What it is |
|---|---:|---|
| normal digit | 901 | digits 0 to 4 |
| unseen digit | 896 | digits 5 to 9 |
| lost columns | 901 | a normal digit with two neighbouring columns reading 0 |
| inverted patch | 901 | a normal digit with a 3 x 3 patch inverted |
| pixel noise | 901 | a normal digit with every pixel moved by up to 6 of 16 |

A 32-bit linear congruential generator makes the damage, and the C++ program
repeats it, so the damaged images need no data file.

## The model

`Dense 48, ReLU` -> `Dense 8, ReLU` -> `Dense 48, ReLU` -> `Dense 64,
sigmoid`, trained for 150 epochs (Adam, cosine decay, mean squared error,
seed 1, deterministic ops). The layer sizes were chosen on the training
digits alone. The int8 model has 6,912 bytes of weights and runs in a
112-byte arena.

Two other detectors from `cpp/qanomaly.hpp` are the baselines, fitted to the
same 1,537 digits and run on the same int8 inputs: one full-covariance
Gaussian (`QGaussianAnomaly<64, 1>`, 4,421 bytes of tables) and one diagonal
Gaussian (`QDiagGaussianAnomaly<64, 1>`, 324 bytes).

## Results

```
test images:                4500 (901 normal)
outputs equal to TFLM's:    4500 of 4500 images
threshold:                  49.69 output steps, from 384 held-out normal digits (5% level)
arena / weights:            112 / 6912 bytes

AUROC               unseen digit   lost columns   inverted patch pixel noise
autoencoder, float  0.962          0.948          0.992          0.945
autoencoder, int8   0.962          0.948          0.992          0.946
full Gaussian       0.898          0.847          0.987          0.999
diagonal Gaussian   0.553          0.792          0.827          0.992

flagged             normal digit   unseen digit   lost columns   inverted patch pixel noise
autoencoder         8.0            86.6           85.5           98.8           79.2           %
full Gaussian       4.3            33.8           24.2           91.6           100.0          %
diagonal Gaussian   3.6            7.4            8.0            43.7           95.4           %
```

AUROC is the chance that an anomaly scores above a normal image. "Flagged" is
the share of images above a threshold set on the held-out digits with
`QScoreHistogram::conformalThreshold()` at a 5% false alarm level.

  * Quantizing to int8 costs nothing: each AUROC is within 0.001 of the
    float model's. Every int8 output of all 4,500 images equals TensorFlow
    Lite for Microcontrollers', and the scores add up to the sums that the
    importer's Python code computes from those outputs.
  * The autoencoder is the better detector for an image whose structure is
    wrong: an unseen digit, or lost columns.
  * The Gaussians are better at noise. Noise moves many pixels that are
    always 0 in normal digits, which is exactly what a per-pixel variance
    measures, while the autoencoder spreads its error evenly over all 64
    pixels. If noise is the fault you expect, use the cheaper detector.
  * The autoencoder flags 8.0% of the normal test digits, above the 5%
    level. The conformal bound holds when the held-out images and the later
    ones are exchangeable. Here they are not: the held-out digits share
    their writers with the training digits, and the test digits were
    written by other people. Hold out whole writers (or machines, or
    sites), not random samples, when the device will meet new ones.

The float models over five training seeds, and with the two halves of the
digits swapped (`make study`; mean, and the worst seed in brackets):

| Normal digits | Detector | unseen digit | lost columns | inverted patch | pixel noise |
|---|---|---:|---:|---:|---:|
| 0 to 4 | autoencoder | 0.960 (0.953) | 0.938 (0.930) | 0.994 (0.988) | 0.963 (0.934) |
| | full Gaussian | 0.898 | 0.847 | 0.987 | 0.999 |
| | diagonal Gaussian | 0.553 | 0.792 | 0.827 | 0.992 |
| 5 to 9 | autoencoder | 0.950 (0.928) | 0.961 (0.953) | 0.991 (0.990) | 0.966 (0.957) |
| | full Gaussian | 0.880 | 0.922 | 0.981 | 1.000 |
| | diagonal Gaussian | 0.709 | 0.838 | 0.854 | 0.995 |

## Cost

Cycles per image on the boards of
[`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard)
(`IMG=autoencoder`, GCC 13.2.1 at `-O3`; every output and score matches the
host's):

| | Cortex-M0+ (L031K6, 32 MHz) | Cortex-M4 (F411RE, 100 MHz) | Cortex-M7 (H753ZI, 400 MHz) |
|---|---:|---:|---:|
| Autoencoder | 94,010 (2.94 ms) | 37,204 | 20,128 |
| Autoencoder, Arm DSP backend | - | 25,811 | 13,016 |
| Reconstruction error | 2,209 (0.07 ms) | 1,141 | 1,035 |

The score adds 2.3% to the model's time on the Cortex-M0+.

![Reconstructions, scores, AUROC and the alarm rate](../../docs/assets/plots/tflite_autoencoder_digits_int8.png)

On the left are three images of each set, each beside the model's copy and
the error between them in int8 output steps. On the right: the scores of the
five sets with the alarm threshold, the AUROC of the three detectors, and
the moving average of `QAbstentionGate`'s alarm rate over a stream whose
middle third is unseen digits.

## Build and run

```bash
make release
make run      # AUROC, alarms, agreement with TFLM, CSVs in output/
make bench    # output/tflite_autoencoder_digits_int8_bench.csv: nanoseconds per image on the host
make golden   # output/tflite_autoencoder_digits_int8.golden: scores of the first 16 images of each set
make plot     # output/tflite_autoencoder_digits_int8.png (needs matplotlib in a venv)
```

`make run` writes `output/tflite_autoencoder_digits_int8.csv` (AUROC and
flagged share per detector and set) and, with the suffixes `_scores`,
`_images` and `_stream`, the data behind the plot. The program fails unless
every output equals TFLM's.

The model and its score need neither `TINYMIND_ENABLE_FLOAT` nor
`TINYMIND_ENABLE_STD`. The program sets both because it fits the Gaussian
baselines on the host.

## Regenerating the model

The `.tflite` model, the generated headers and `reference.hpp` are committed.
`make regenerate` rebuilds them and `make study` repeats the five-seed
table; both need `apps/import_tflite`'s venv with TensorFlow and
`tflite-micro`. Training is deterministic, so the files come back byte for
byte.
