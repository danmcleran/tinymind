# tflite_mobilenet_v3_int8

A scaled-down MobileNetV3 classifies the UCI optical digits, and none of the
model code is written by hand. Keras trains it, TensorFlow's
`TFLiteConverter` quantizes it to an int8 `.tflite` model, and
`apps/import_tflite` generates two headers from that file:

  * `weights.hpp` holds the int8 weights, int32 biases and requantizers;
  * `model.hpp` holds one `constexpr` layer object per layer, a static memory
    plan that gives every activation a fixed offset in one arena, and
    `forward(input, output, arena)`.

`tflite_mobilenet_v3_int8.cpp` reads the test set, maps each pixel through
the input table, calls `forward()`, and compares all ten outputs of every
digit with the outputs TensorFlow Lite for Microcontrollers (TFLM) computed
for the same digit. The program fails unless every one of them is equal. It
also records the squeeze-excite gates through `forward()`'s per-layer hook.

## The model

The network keeps MobileNetV3's building blocks at the size of an 8x8x1
digit. Keras' own `MobileNetV3Small` needs inputs of 32x32 and more, so
`train.py` builds the blocks directly:

  * stem: `Conv 3x3 (16)` with hard-swish;
  * bneck 1: `depthwise 3x3, stride 2` (8x8 to 4x4) with ReLU, a
    squeeze-excite gate (global average pool, `Conv 1x1 (8)` with ReLU,
    `Conv 1x1 (16)`, hard-sigmoid, multiplied back onto the map), and a
    linear `Conv 1x1 (16)` projection;
  * bneck 2: `Conv 1x1 (64)` expansion with ReLU, `depthwise 3x3` with ReLU,
    and a linear `Conv 1x1 (24)` projection;
  * bneck 3: `Conv 1x1 (72)` expansion with hard-swish, `depthwise 5x5` with
    hard-swish, a squeeze-excite gate (`Conv 1x1 (24)`, `Conv 1x1 (72)`), a
    linear `Conv 1x1 (24)` projection, and a residual add;
  * head: `Conv 1x1 (96)` with hard-swish, global average pooling,
    `Dense (64)` with hard-swish, `Dense (10)`, softmax.

Batch normalization follows every convolution in training, as in
MobileNetV3, and the converter folds it into the convolutions. Every
convolution uses SAME padding. `train.py` trains the model in Keras (Adam
with a cosine schedule, 80 epochs, seed 1, deterministic ops), 23,786
parameters, and converts it with full-integer int8 quantization (int8 input
and output, 512 calibration digits).

The converter writes 30 operators: `CONV_2D` x11, `DEPTHWISE_CONV_2D` x3,
`HARD_SWISH` x5, `MEAN` x3 (the global pools, two keeping their dimensions
for the gates), `MUL` x4, `ADD`, `FULLY_CONNECTED` x2 and `SOFTMAX`. Keras'
`hard_sigmoid` becomes a convolution with a fused ReLU6 (its +3 folded into
the bias) followed by a `MUL` by the constant 1/6; the gate itself is a
broadcast `MUL` of the `[1, H, W, C]` map by the `[1, 1, 1, C]` gate. The
importer maps them onto `QConv2DPerChannel` and the pointwise kernels,
`QDepthwiseConv2D` (padded), a 256-entry table of TFLM's integer
`HARD_SWISH`, TFLM's integer mean, `QMulBroadcast`, `QAdd`, `QDense` and
`QSoftmaxFixedPoint1D`.

## Results

```
test digits:                    1797
tinymind int8 accuracy:         0.9839
TFLM int8 accuracy:             0.9839
float (Keras) accuracy:         0.9827
same 10 outputs as TFLM:        1797 of 1797 digits (0 of 17970 outputs differ)
same class as Keras:            1795 of 1797
layers:                         30
activation arena:               2688 bytes (unshared 15380, busiest layer 2688)
weights:                        21738 bytes
```

All 17,970 outputs equal TFLM's. The 30 layers' activations share a
2,688-byte arena, against 15,380 bytes with one buffer per layer output;
2,688 bytes is the minimum, the bytes live while the busiest layer runs.

![squeeze-excite gates and confusion](../../docs/assets/plots/tflite_mobilenet_v3_int8.png)

On the left is the confusion matrix of the generated model on the 1,797
test digits. On the right are the two squeeze-excite gates: for each digit,
the mean value each channel's gate takes (0 shuts the channel, 1 passes it),
minus that channel's mean over all digits. The first gate, after the stride-2
depthwise layer, barely depends on the digit: its per-digit means stay
between 0.41 and 0.56, and no digit moves a channel's gate more than 0.023
from that channel's mean. The second, after the 5x5 depthwise layer in the
third block, does: its means run from 0.22 to 0.81, and single channels open
or close by up to 0.25 for one digit (channel 10 opens for the ones, channel
30 shuts for the fours).

On the boards ([`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard),
`IMG=mnv3`, arm-none-eabi-gcc 13.2.1 at `-O3`; the outputs of the first eight
test digits match TFLM's):

| | Cycles | Time | Stack |
|---|---:|---:|---:|
| Cortex-M4, scalar kernels (NUCLEO-F411RE, 100 MHz) | 1,213,197 | 12.3 ms | 640 B |
| Cortex-M4, Arm DSP backend | 896,682 | 9.1 ms | 528 B |
| Cortex-M7, scalar kernels (NUCLEO-H753ZI, 400 MHz) | 786,761 | 2.0 ms | 656 B |
| Cortex-M7, Arm DSP backend | 563,631 | 1.5 ms | 512 B |

Compiled at `-Os`, a translation unit holding only `model.hpp` and a `main`
that calls `forward` is 39,580 bytes of code and read-only data on a
Cortex-M0+ (39,098 on a Cortex-M4), 21,738 of them weights and most of the
rest the per-channel requantizers, with 2,762 bytes of `.bss`. That is more
than the 32 KB of flash on the NUCLEO-L031K6, so the Cortex-M0+ board does
not run it; a part with 64 KB does. On the host (x86-64, `-O3`, scalar
kernels) one inference takes 62 microseconds.

## Build and run

```bash
make release
make run      # accuracy, agreement with TFLM, CSVs in output/
make bench    # output/tflite_mobilenet_v3_int8_bench.csv: microseconds per inference on the host
make golden   # output/tflite_mobilenet_v3_int8.golden: int8 outputs of the first 16 test digits
make plot     # output/tflite_mobilenet_v3_int8.png (needs matplotlib in a venv)
```

`make run` writes `output/tflite_mobilenet_v3_int8.csv` (one row per test
digit: label, the tinymind, TFLM and Keras predictions, whether all ten
outputs matched TFLM's, and the winning softmax output),
`output/tflite_mobilenet_v3_int8_gates.csv` (each gate's mean value per digit
and channel) and `output/tflite_mobilenet_v3_int8_summary.csv`.

The model is built with `TINYMIND_ENABLE_FLOAT=0` and
`TINYMIND_ENABLE_STD=0`; only the driver's file I/O, timer and the gate
averages are hosted.

## Regenerating the model

The `.tflite` model (`models/mobilenet_v3_int8.tflite`), the generated
headers and `reference.hpp` (the input table, the gate layers, the Keras
predictions and TFLM's outputs for every test digit) are committed, so
building the example needs no Python. To retrain and regenerate them, use a
virtual environment with `numpy`, `tensorflow` and `tflite-micro` (never the
system Python):

```bash
python3 -m venv .venv && .venv/bin/pip install -r ../../apps/import_tflite/requirements.txt
make regenerate PY=.venv/bin/python
```

With TensorFlow 2.21 a second run reproduces the model and every header byte
for byte.
