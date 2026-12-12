# tflite_micro_speech_int8

TensorFlow Lite for Microcontrollers' `micro_speech` example on tinymind, from
the audio samples to the keyword scores, with no code written by hand for
either half. Both of TFLite Micro's models are read by tinymind's importers:

  * `models/audio_preprocessor_int8.tflite`, TFLite Micro's audio front end
    as a graph of its signal library's operators, becomes `frontend.hpp`
    (`apps/import_tflite/tinymind_import_frontend.py`): the window, FFT
    twiddles, mel filter bank, noise-reduction and gain-control parameters
    of a `tinymind::QMicroFrontend<480, 512, 40>`;
  * `models/micro_speech_quantized.tflite`, the int8 keyword model, becomes
    `model.hpp` and `weights.hpp` (`apps/import_tflite/tinymind_import_tflite.py`).

`tflite_micro_speech_int8.cpp` reads TFLite Micro's four test recordings
(`testdata/`, one second of 16 kHz audio each), turns each into 49 frames of
40 int8 features, scores them with the model, and compares every feature and
every score with what TFLite Micro's own interpreter gave for the same audio
(`reference.hpp`). It then runs one front end over a five-second stream of
all four recordings and scores the last second every 40 ms, against TFLite
Micro's scores for the same stream. The program fails unless every value is
equal.

## The pipeline

Each 30 ms frame (480 samples) advances by 20 ms (320 samples). The front end
windows it, scales it up to use the int16 range, takes a 512-point int16 FFT
with kissfft's rounding, sums the energies into 40 mel channels, takes their
square roots, subtracts a per-channel noise estimate that it carries from
frame to frame, applies PCAN gain control and a log, and maps the result to
the model's int8 input. The model is a convolution (8 filters of 10 x 8,
stride 2) over the 49 x 40 features, a dense layer to four outputs, and a
softmax over silence, unknown, "yes" and "no".

Everything is integer arithmetic. The program is built with
`TINYMIND_ENABLE_FLOAT=0` and `TINYMIND_ENABLE_STD=0`; only its file I/O is
hosted. The front end holds 4,912 bytes of RAM (work buffers and the noise
estimate) and 4,256 bytes of tables; the model needs a 4,004-byte arena and
16,640 bytes of weights.

## Results

```
recording  silence unknown    yes     no   result   matches TFLM
yes         0.000   0.000   0.996   0.000   yes      yes
no          0.000   0.055   0.000   0.945   no       yes
silence     0.336   0.234   0.234   0.195   silence  yes
noise       0.969   0.012   0.008   0.012   silence  yes
stream: 249 frames, 101 windows scored, every score matches TFLM
```

All 7,840 features of the four recordings and all their scores equal TFLite
Micro's, and so do the 404 scores along the stream.

![features and stream scores](../../docs/assets/plots/tflite_micro_speech_int8.png)

The top row shows the features of each recording, one column per 20 ms
frame. The bottom row shows the four scores along the stream: silence, "yes",
noise, "no" and silence, one second each, with each window's scores plotted at
the time its second ends.

The stream shows what the model does between words, and TFLite Micro scores
it identically. The window that holds the second of noise alone, ending at
2.99 s, puts "yes" first at 0.41, and the windows that add the quiet start of
the "no" recording reach 0.55, while the same noise recording run on its own
through a fresh front end scores silence at 0.97. The front end's state
differs between the two: in the stream its noise estimate has followed the
"yes" before it. A product would add what TFLite Micro's full keyword
spotting demo adds on top of the model, such as averaging the scores over
several windows and a detection threshold.

## Timing on the boards

`benchmarks/tier1_onboard` (`IMG=speech`) runs the same front end and model on
the NUCLEO-F411RE (100 MHz) and checks the "yes" recording's features and
scores against `reference.hpp` on the board. At `-O3` the front end takes 1.3
ms per frame, 6.5% of the 20 ms between frames, and the model takes 15.4 ms
per second of features with the scalar kernels and 9.8 ms with the Arm DSP
backend (SMLAD). Scoring every other frame, as the stream above does, then
takes about 30% of the CPU. On the NUCLEO-H753ZI (Cortex-M7, 400 MHz) the
front end takes 0.21 ms per frame and the model 1.77 ms with the scalar
kernels and 1.35 ms with SMLAD, so scoring every frame takes 7.8% of the CPU.

## Build and run

```bash
make release
make run      # scores, agreement with TFLM, CSVs in output/
make bench    # output/tflite_micro_speech_int8_bench.csv: microseconds per front-end frame and per inference on the host
make golden   # output/tflite_micro_speech_int8.golden: the int8 scores of every stream window
make plot     # output/tflite_micro_speech_int8.png (needs matplotlib in a venv)
```

`make run` writes `output/tflite_micro_speech_int8_features.csv` (one row per
frame of each recording: the recording, the frame, and its 40 features) and
`output/tflite_micro_speech_int8_stream.csv` (one row per scored window: the
window, the time its second ends, and the four scores out of 256).

## Regenerating

`make regenerate` (`regenerate.py`, in `apps/import_tflite`'s venv with
TensorFlow and the `tflite-micro` package) rewrites `frontend.hpp`,
`model.hpp` and `weights.hpp` from the two models, and `reference.hpp` by
running TFLite Micro's interpreter on the recordings and the stream. The
committed headers are what it writes.

## Attribution

The two models and the four recordings are TensorFlow Lite for
Microcontrollers' own, copied unmodified from its `micro_speech` example
(commit `18811372beeed5d8a05f9b356f079a369c099540`). They are Copyright The
TensorFlow Authors and are distributed under the Apache License 2.0; see
[`LICENSE-THIRD-PARTY`](LICENSE-THIRD-PARTY), which names each file and
carries the licence. The keyword model was trained by the TensorFlow authors
on the Speech Commands dataset (Pete Warden, Google), released under the
Creative Commons Attribution 4.0 licence. The generated headers carry the
models' parameters and TFLite Micro's outputs; the rest of this directory is
tinymind's, under its MIT licence.
