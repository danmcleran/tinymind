---
title: Generated MobileNetV3 (int8 TFLite)
parent: Examples
nav_order: 62
layout: default
---

# Generated MobileNetV3 (int8 TFLite)

A scaled-down MobileNetV3 classifies the UCI optical digits from an int8 `.tflite` file, and none of the model code is written by hand: Keras trains it, TensorFlow's `TFLiteConverter` quantizes it, and `apps/import_tflite` generates `weights.hpp` and `model.hpp` (the layer objects, a static memory plan for every activation, and `forward(input, output, arena)`). Every output the generated model computes equals the one TensorFlow Lite for Microcontrollers (TFLM) computes for the same input.

## How it works

- Model, on 8x8x1 input: a `Conv 3x3 (16)` stem with hard-swish; three inverted-residual blocks: a stride-2 `depthwise 3x3` with ReLU, a squeeze-excite gate and a `Conv 1x1` projection; a `Conv 1x1 (64)` expansion, `depthwise 3x3` and projection to 24; a `Conv 1x1 (72)` expansion with hard-swish, `depthwise 5x5` with hard-swish, a squeeze-excite gate, a projection to 24 and a residual add; then a `Conv 1x1 (96)` head with hard-swish, global average pooling, `Dense (64)` with hard-swish, `Dense (10)` and softmax. Batch normalization follows every convolution in training and is folded by the converter; every convolution uses SAME padding. 23,786 parameters, trained in Keras (Adam, cosine schedule, 80 epochs, seed 1).
- The converter writes 30 operators: `CONV_2D`, `DEPTHWISE_CONV_2D`, `HARD_SWISH`, `MEAN`, `MUL`, `ADD`, `FULLY_CONNECTED` and `SOFTMAX`. Keras' `hard_sigmoid` becomes a convolution with a fused ReLU6 and a `MUL` by the constant 1/6, and the gate a broadcast `MUL` of the `[1, H, W, C]` map by the `[1, 1, 1, C]` gate. The importer maps them onto the convolution and depthwise kernels, a 256-entry table holding TFLM's integer `HARD_SWISH` for every input, TFLM's integer mean, `QMulBroadcast`, `QAdd`, `QDense` and `QSoftmaxFixedPoint1D`.
- `tflite_mobilenet_v3_int8.cpp` reads `optdigits.tes`, maps each pixel through the input table, calls `forward()`, and compares all ten outputs of every digit with TFLM's, which `train.py` recorded in `reference.hpp`; it exits with an error if any differs. `forward()`'s per-layer hook records the squeeze-excite gates. It is built with `TINYMIND_ENABLE_FLOAT=0` and `TINYMIND_ENABLE_STD=0`.

## Results

All 17,970 test outputs equal TFLM's, and the model is 98.4% accurate (the float Keras model: 98.3%). The 30 layers' activations share a 2,688-byte arena, against 15,380 bytes with one buffer per output. The weights are 21,738 bytes.

![MobileNetV3 squeeze-excite gates and confusion]({{ site.baseurl }}/assets/plots/tflite_mobilenet_v3_int8.png)

On the left is the confusion matrix on the 1,797 test digits. On the right are the two squeeze-excite gates: for each digit, each channel's mean gate minus that channel's mean over all digits. The first gate barely depends on the digit (no digit moves a channel more than 0.023); the second, in the third block, opens or shuts single channels by up to 0.25 for one digit.

On a Cortex-M4 at 100 MHz (NUCLEO-F411RE, `-O3`) one inference takes 1,415,032 cycles (14.2 ms) with scalar kernels and 910,571 (9.1 ms) with the Arm DSP backend; on a Cortex-M7 at 400 MHz (NUCLEO-H753ZI) 899,490 (2.2 ms) and 586,351 (1.5 ms). Its outputs match TFLM's on both boards. At `-Os` the model is 39,580 bytes of code and read-only data on a Cortex-M0+, more than the 32 KB of flash of the NUCLEO-L031K6; a part with 64 KB runs it.

## Build and run

```bash
cd examples/tflite_mobilenet_v3_int8
make release
make run
make bench     # microseconds per inference on the host
make golden    # int8 outputs of the first 16 test digits
make plot      # needs matplotlib in a venv
```

The `.tflite` model, the generated headers and the TFLM reference are committed. `make regenerate PY=<venv python>` retrains and regenerates them byte for byte; the venv needs `numpy`, `tensorflow` and `tflite-micro`.

[Source on GitHub](https://github.com/danmcleran/tinymind/tree/master/examples/tflite_mobilenet_v3_int8)
