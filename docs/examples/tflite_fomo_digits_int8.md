---
title: FOMO Detection (int8 digit scenes)
parent: Examples
nav_order: 74
layout: default
---

# FOMO Detection (int8 digit scenes)

A generated int8 model finds and classifies the digits in 32 x 32 scenes and reports each as a centroid, in the style of Edge Impulse's FOMO ("Faster Objects, More Objects"). The model ends in a softmax over the background and the ten digits at every cell of an 8 x 8 grid, and [`QFomoDecoder`]({{ site.baseurl }}/architectures/int8-quantization#fomo-centroid-detection) turns that map into detections. Every int8 output equals TensorFlow Lite for Microcontrollers'.

## How it works

- **Scenes:** one to four UCI optical digits (8 x 8 pixels, never overlapping) and 16 pixels of faint clutter in each 32 x 32 scene. A 32-bit LCG composes 8,000 training scenes from `optdigits.tra` and 600 test scenes (1,522 digits) from `optdigits.tes`; the C++ program composes the test scenes again with the same generator. A digit's target is the cell holding its middle pixel.
- **Model:** four convolutions (two at stride 2) and a 1 x 1 class layer, then the per-cell softmax. Keras trains it for 100 epochs with object cells weighted 100 times background cells, and `TFLiteConverter` quantizes it to int8. The TFLite importer, with `fomo=10`, generates `model.hpp`, whose softmax is `QSoftmaxFixedPoint1D<64, 11>` (one row per cell), and a `ModelFomoDecoder` typedef for the 8 x 8 x 11 grid.
- **Decoder:** each cell takes its best digit score; cells at or above the threshold (probability 0.5) are grouped by class into 4-connected regions, and each region becomes a detection with its class, peak score, cell count and score-weighted centroid in 1/256 of a cell, strongest first, at most ten.
- **Driver:** `tflite_fomo_digits_int8.cpp` runs the model on every test scene, checks a hash of its outputs and the number of detections against what `train.py` recorded from TFLM (`reference.hpp`), and scores the detections. It is built with `TINYMIND_ENABLE_FLOAT=0` and `TINYMIND_ENABLE_STD=0`.

## Results

| measure | value |
|---|---:|
| outputs equal to TFLM's | 600 of 600 scenes |
| digits found | 1,453 of 1,522 |
| false detections | 56 |
| precision / recall / F1 | 0.963 / 0.955 / 0.959 |
| mean centroid error | 1.66 pixels |
| activation arena / weights | 8,960 / 15,344 bytes |
| model / decoder on the build host (`-O3`) | 207 µs / 0.26 µs per scene |

A detection is right when its class is a digit's and its centroid lies inside that digit's 8 x 8 box. With 4-pixel cells, a centroid in the middle of the right cell can be up to 2.8 pixels from the middle of the digit. Most digits light a single cell (24 of the 1,509 detections have two), so the centroid is usually the middle of that cell.

![FOMO detections and the threshold curve]({{ site.baseurl }}/assets/plots/tflite_fomo_digits_int8.png)

On the left, the first twelve test scenes: each digit's box dashed, and each detection's centroid with its class, green when right and red when wrong. On the right, precision and recall over all test scenes as the threshold moves.

## Build and run

```bash
cd examples/tflite_fomo_digits_int8
make release
make run
make bench     # microseconds per scene for the model and the decoder on the host
make golden    # the detections in the first 16 scenes
make plot      # needs matplotlib in a venv
```

The `.tflite` model, the generated headers and the TFLite Micro reference are committed; `make regenerate` retrains the model and rewrites them in `apps/import_tflite`'s venv, byte for byte.
