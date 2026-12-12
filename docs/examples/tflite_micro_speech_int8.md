---
title: micro_speech from TFLite Micro (int8 keywords)
parent: Examples
nav_order: 73
layout: default
---

# micro_speech from TFLite Micro (int8 keywords)

TensorFlow Lite for Microcontrollers' `micro_speech` example runs on tinymind from the audio samples to the keyword scores, and every value equals TFLite Micro's. Both of its models are read by tinymind's importers: the audio preprocessor becomes a `QMicroFrontend` configuration, and the int8 keyword model becomes a generated `model.hpp`. No code in either half is written by hand.

## How it works

- **Audio:** TFLite Micro's four test recordings, one second each at 16 kHz: "yes", "no", silence and noise.
- **Front end:** `apps/import_tflite/tinymind_import_frontend.py` reads `audio_preprocessor_int8.tflite` and writes `frontend.hpp` for a `QMicroFrontend<480, 512, 40>` (`cpp/qmicrofrontend.hpp`).
  - Each 30 ms frame, advancing by 20 ms, is windowed, scaled, transformed by a 512-point int16 FFT with kissfft's rounding and summed into 40 mel channels.
  - The square roots of the channels are noise-reduced against a per-channel estimate carried from frame to frame, gain-controlled by PCAN, logged and mapped to the model's int8 input.
  - It takes 4,912 bytes of RAM and 4,256 bytes of tables.
- **Model:** `micro_speech_quantized.tflite` through the TFLite importer: a convolution of 8 filters of 10 x 8 with stride 2 over 49 x 40 features, a dense layer to four outputs and a softmax over silence, unknown, "yes" and "no". A 4,004-byte arena and 16,640 bytes of weights.
- **Driver:** `tflite_micro_speech_int8.cpp` scores each recording, then runs one front end over a five-second stream of all four and scores the last second every 40 ms. It compares every feature and score with TFLite Micro's interpreter (`reference.hpp`) and fails if any differs. It is built with `TINYMIND_ENABLE_FLOAT=0` and `TINYMIND_ENABLE_STD=0`.

## Results

| recording | silence | unknown | yes | no | result |
|---|---:|---:|---:|---:|---|
| yes | 0.000 | 0.000 | 0.996 | 0.000 | yes |
| no | 0.000 | 0.055 | 0.000 | 0.945 | no |
| silence | 0.336 | 0.234 | 0.234 | 0.195 | silence |
| noise | 0.969 | 0.012 | 0.008 | 0.012 | silence |

- **Bit-exact:** all 7,840 features and 16 scores of the recordings, and the 404 scores of the 101 stream windows, equal TFLite Micro's.
- **Between words:** the window holding the second of noise that follows "yes" puts "yes" first at 0.41, and the windows that add the quiet start of "no" reach 0.55. TFLite Micro scores them the same; the same noise through a fresh front end scores silence at 0.97. A product would average the scores over several windows and apply a threshold, as TFLite Micro's keyword spotting demos do.
- **On the Cortex-M4 (NUCLEO-F411RE, 100 MHz, `-O3`):** the front end takes 1.3 ms per frame, 6.5% of the 20 ms between frames; the model takes 15.4 ms per second of features with scalar kernels and 9.8 ms with the Arm DSP backend. The board checks its features and scores against TFLite Micro's. See [`benchmarks/tier1_onboard`](https://github.com/danmcleran/tinymind/tree/master/benchmarks/tier1_onboard).
- **On the Cortex-M7 (NUCLEO-H753ZI, 400 MHz, `-O3`):** the front end takes 0.21 ms per frame and the model 1.77 ms per second of features with scalar kernels and 1.35 ms with SMLAD, so scoring every frame takes 7.8% of the CPU.

![micro_speech features and stream scores]({{ site.baseurl }}/assets/plots/tflite_micro_speech_int8.png)

The top row shows each recording's 49 frames of features; the bottom row shows the four scores along the stream, each window plotted at the time its second ends.

## Build and run

```bash
cd examples/tflite_micro_speech_int8
make release
make run
make bench     # microseconds per front-end frame and per inference on the host
make golden    # the int8 scores of every stream window
make plot      # needs matplotlib in a venv
```

The two models and the recordings are TensorFlow Lite for Microcontrollers' own, copied unmodified and distributed under the Apache License 2.0 (`LICENSE-THIRD-PARTY` in the example's directory). The generated headers and the TFLite Micro reference are committed; `make regenerate` rewrites them in `apps/import_tflite`'s venv.
