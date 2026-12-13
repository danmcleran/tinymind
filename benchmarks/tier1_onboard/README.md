# The Tier 1 work on the board

Cycles per call, measured on three Cortex-M boards, for what #295 to #300 added:

* the generated digits model of [`examples/onnx_digits_int8`](../../examples/onnx_digits_int8) in its four
  variants: int8 (`model.hpp`), int8 with every weight layer on packed int4 weights (`model_int4.hpp`), with
  every weight layer on 3-bit palettized weights (`model_palette.hpp`), the int8 model bound at run time from
  its weight blob (`model_blob.hpp`, with the bind timed too), and int16
  activations with int8 weights, 16x8 (`model_int16x8.hpp`);
* test-time adaptation of the same int8 model (`model_adapt.hpp`, `IMG=tta`, #355 and #356): its three
  convolutions and its depthwise layer adapted by `cpp/qtta.hpp`, with `forward()`, `calibrate()` and
  `forwardAdapted()` timed on frames under a simulated sensor drift;
* a 256-sample log-mel frame with 32 bands (`QLogMelSpectrogram<256, 32>`, pre-emphasis 0.97) and its 13
  MFCCs (`QMfcc<32, 13>`), the configuration of `examples/vibration_anomaly`;
* anomaly scores over 32 int8 features: `QKMeansAnomaly<32, 8>` (weighted, with a model the host trained with
  `QKMeansAnomalyTrainer`), `QDiagGaussianAnomaly<32, 4>`, the full-covariance `QGaussianAnomaly<32, 1>`, and one
  on-device learning step,
  `QKMeansAnomalyTrainer<32, 8>::learn`;
* detection post-processing, `QDetectionPostProcess` (`IMG=detect`): a small detector's heads, 8 x 8 cells
  x 3 anchors (192) with 3 classes and a background column, in the fast and the regular form (10
  detections, score threshold 0.5, IoU 0.6), and on the F411 and the H753 SSD MobileNet v1's shape, 1,917 anchors over
  six feature maps with 90 classes and a background column, with the TF Object Detection API's export
  settings (fast form, 10 detections, score threshold 1e-8, so every anchor is a candidate, IoU 0.6);
* TensorFlow Lite Micro's micro_speech on the F411 and the H753 (`IMG=speech`,
  [`examples/tflite_micro_speech_int8`](../../examples/tflite_micro_speech_int8)): its audio front end
  (`QMicroFrontend<480, 512, 40>`) on one 30 ms frame, and its keyword model on one second of features.

## Boards and method

* **NUCLEO-F411RE**: STM32F411RE, Cortex-M4F at 100 MHz, 3 flash wait states with the ART accelerator on.
  Cycles from the DWT cycle counter. Built twice: with the library's defaults (scalar kernels) and with
  `DSP=1`, which sets `TINYMIND_ENABLE_SIMD_ARM_DSP=1` (SMLAD dot products for int8 x int8).
* **NUCLEO-L031K6**: STM32L031K6, Cortex-M0+ at 32 MHz, 1 flash wait state, 32 KB of flash and 8 KB of RAM. The
  board code extends SysTick to a 32-bit cycle counter.
* **NUCLEO-H753ZI**: STM32H753ZI, Cortex-M7 at 400 MHz, 2 flash wait states, instruction and data caches on,
  data and stack in the 128 KB DTCM (the F411's RAM budget). Cycles from the DWT cycle counter. Built with
  and without `DSP=1`, like the F411, and runs every image the F411 runs; its figures are in
  [NUCLEO-H753ZI](#nucleo-h753zi-cortex-m7-400-mhz) below.
* arm-none-eabi-gcc 13.2.1, `-std=c++14`, at `-O2` and `-O3`. The board support and the ST-LINK selection are
  shared with [`../framework_comparison_f411`](../framework_comparison_f411).
* One workload group per image (`IMG=int8 | int4 | palette | blob | mnv3 | 16x8 | tta | features | detect | speech`), so that each fits the L031K6's flash (all but `mnv3` and `speech`, which need more than its 32 KB; the L031's `detect` image leaves out SSD MobileNet's shape, and its `tta` image fits at `-O2` only and leaves out `forward()` and `calibrate()`).
  On the F411 and the H753 the model images also time each layer on its own (`LAYERS=1`, too big for the L031K6): the
  seven layer objects of the generated model, called in `forward()`'s order, each in its own `noinline`
  function, with the final output checked against `forward()`'s.
* Inputs: the first 8 test digits of the optical digits set, mapped through the models' input tables; 8
  synthetic vibration frames (two tones and noise) whose level falls 6 dB per frame, so quiet frames are
  timed too; 8 feature vectors near the trained clusters. Each figure is the median of 33 calls cycling
  through the 8 inputs, after one untimed warm-up. Minimum and maximum are within 0.15% of the median for
  every workload except the learning step (2%), whose work depends on how far a sample sits from its
  nearest centroid.
* Each workload sits in its own `noinline` function and is timed alone.
* Exactness: a host program (`gen_tables.cpp`) builds the tables with the library's host builders, trains
  the k-means model, and hashes every workload's outputs over the 8 inputs (for learning, the trainer's
  centroids and counts after the timed calls). The board recomputes the hashes, and `make run` fails unless
  every one matches. Every result below matched.

## Results

The digits model's figures (int8, int4 and 16x8) were re-measured after the four-row SMLAD kernel for dense
layers, which the int8 model's fc layer now uses; the 16x8 figures did not move, except by 22 cycles on the
L031 at -O2. The log-mel and anomaly figures were re-measured when the full-covariance Gaussian was added; the
others moved by at most 16 cycles (code placement).
Cycles per call; milliseconds at the board's clock in brackets.

### Digits model (`examples/onnx_digits_int8`)

| | F411 -O3 scalar | F411 -O3 DSP | F411 -O2 scalar | F411 -O2 DSP | L031 -O3 | L031 -O2 |
|---|---:|---:|---:|---:|---:|---:|
| int8 | 477,010 (4.77) | 166,055 (1.66) | 490,431 | 189,958 | 755,739 (23.6) | 788,671 (24.6) |
| int4 | 454,288 (4.54) | 172,028 (1.72) | 466,757 | 193,590 | 778,803 (24.3) | 809,169 (25.3) |
| int4 dense layer only, #306 | 484,344 | 170,377 | 501,290 | 192,477 | 780,075 | 818,340 |
| palettized, 3-bit | 482,218 (4.82) | 183,503 (1.84) | 485,446 | 220,218 | 823,192 (25.7) | 823,837 (25.7) |
| 16x8 | 452,807 (4.53) | 202,690 (2.03) | 541,952 | 243,774 | 853,668 (26.7) | 1,021,008 (31.9) |
| 16x8 at #304 | 470,563 | 220,380 | 559,546 | 261,051 | 906,538 | 1,079,017 |
| 16x8 at #303 | 552,158 | 314,476 | 630,391 | 333,536 | 1,106,337 | 1,269,623 |
| 16x8 at #300 | 561,802 | 561,802 | 660,141 | 660,141 | 1,202,720 | 1,407,416 |
| int4 / int8 | 0.95 | 1.04 | 0.95 | 1.02 | 1.03 | 1.03 |
| palettized / int8 | 1.01 | 1.11 | 0.99 | 1.16 | 1.09 | 1.04 |
| 16x8 / int8 | 0.95 | 1.22 | 1.11 | 1.28 | 1.13 | 1.29 |

### MobileNetV3 (`examples/tflite_mobilenet_v3_int8`, `IMG=mnv3`)

A 30-layer scaled-down MobileNetV3 (hard-swish, two squeeze-excite gates, stride-2 and 5x5 depthwise
convolutions, a residual add) generated from an int8 `.tflite` file. Its expected hash is TFLM's own outputs
for the same eight test digits, so a match is a match with TFLite Micro; both builds matched. Built without
per-layer timing (`LAYERS=0`).

| | F411 -O3 scalar | F411 -O3 DSP |
|---|---:|---:|
| Cycles | 1,415,032 (14.2 ms) | 910,571 (9.1 ms) |
| Stack above the harness | 444 B | 528 B |

The model is 21,738 weight bytes and 39,580 bytes of code and read-only data at `-Os` on the Cortex-M0+, so
the L031K6's 32 KB of flash cannot hold it.

### Weight blob (`model_blob.hpp`)

The blob image builds without per-layer timing (`LAYERS=0`; its layers are built from `ModelParams` inside
`forward()`), so its int8 comparison is an int8 image built the same way, whose F411 figures differ by a
few hundred cycles from the `LAYERS=1` ones above. The blob is the int8 model's, so its outputs hash as the
int8 image's, and they matched.

| | F411 -O3 scalar | F411 -O3 DSP | F411 -O2 scalar | F411 -O2 DSP | L031 -O3 | L031 -O2 |
|---|---:|---:|---:|---:|---:|---:|
| int8, `LAYERS=0` | 476,031 | 165,476 | 482,216 | 182,216 | 755,739 | 788,671 |
| bound to its blob | 478,564 | 176,577 | 494,606 | 193,573 | 818,154 | 851,486 |
| blob / int8 | 1.005 | 1.067 | 1.026 | 1.062 | 1.083 | 1.080 |
| bind (CRCs and decode, 4,316 bytes) | 72,502 | 72,502 | 68,586 | 68,574 | 109,247 | 118,001 |

`ModelParams` is 892 bytes of RAM. The L031 -O3 image is 28,860 bytes of flash, 3.8 KB under the part's 32 KB.

### Per layer, F411 -O3

| Layer (MACs) | int8 scalar | int8 DSP | int4 DSP | palette scalar | palette DSP | 16x8 scalar | 16x8 DSP | 16x8 DSP at #303 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c1_conv 3x3, 1 -> 8 (4,608) | 40,011 | 30,020 | 30,085 | 43,293 | 31,040 | 35,141 | 32,511 | 60,980 |
| c2_conv 3x3, 8 -> 8 (36,864) | 381,281 | 96,736 | 96,043 | 368,447 | 96,168 | 345,821 | 115,427 | 159,332 |
| add (512 elements) | 12,349 | 12,349 | 12,349 | 12,353 | 12,353 | 17,331 | 17,315 | 35,036 |
| maxpool 2x2 | 2,075 | 2,067 | 2,070 | 2,067 | 2,066 | 2,113 | 2,112 | 2,112 |
| dw_conv 3x3 (1,152) | 9,054 | 9,050 | 9,983 | 10,756 | 10,763 | 10,495 | 10,484 | 17,762 |
| pw_conv 1x1, 8 -> 16 (2,048) | 15,750 | 10,201 | 15,607 | 17,137 | 10,836 | 17,781 | 13,784 | 28,736 |
| fc 256 -> 10 (2,560) | 17,395 | 6,925 | 7,598 | 29,507 | 21,548 | 23,616 | 11,533 | 11,530 |

At #300, before any 16x8 DSP path, the model's 16x8 layers took 62,423, 378,204, 43,750, 2,113, 17,997, 30,523
and 24,844 cycles, with and without `DSP=1` alike.

### Log-mel front end and anomaly scores

| | F411 -O3 | F411 -O2 | L031 -O3 | L031 -O2 |
|---|---:|---:|---:|---:|
| Log-mel frame, 256 samples, 32 bands | 46,947 (0.47) | 47,594 | 185,172 (5.79) | 187,724 |
| MFCC, 32 bands -> 13 | 2,742 | 2,774 | 33,567 (1.05) | 33,561 |
| k-means score, 32 features x 8 clusters | 3,577 | 3,902 | 23,570 (0.74) | 23,684 |
| Gaussian score, 32 features x 4 components | 1,964 | 2,479 | 12,435 (0.39) | 13,330 |
| Full-covariance Gaussian score, 32 features x 1 component | 5,686 (0.06) | 6,368 | 12,153 (0.38) | 11,170 |
| k-means learning step, 32 x 8 | 2,930 | 3,033 | 25,550 (0.80) | 25,823 |

These use no int8 x int8 dot product, so `DSP=1` leaves them unchanged (the DSP figures are identical).

The MFCC and the k-means learning step were rewritten after a comparison with clang, which ran them in about half of GCC's cycles. The learning step squared each 64-bit centroid distance, and GCC emitted a full 64 x 64 multiply per feature where clang proved the difference fits 32 bits; computing it in 32 bits gives one `smlal` with either compiler, and the step went from 5,461 to 2,930 cycles on the F411, 4,129 to 2,058 on the H753 and 30,702 to 25,550 on the L031. GCC does not unroll the MFCC's one-row dot product at -O3, so `QMfcc` now computes two coefficients per pass, sharing each log-mel load: 4,112 to 2,742 cycles on the F411 and 1,854 to 1,187 on the H753. Four rows per pass took GCC's F411 figure to 2,251 but clang's from 2,233 to 3,245, and on the L031 any pairing was slower (two 64-bit accumulators per row spill Thumb-1's eight low registers), so the Cortex-M0+ keeps one row and its code is unchanged. Every output still matches the host bit for bit.

### micro_speech (`IMG=speech`, F411)

| | -O3 | -O3 DSP | -O2 | -O2 DSP |
|---|---:|---:|---:|---:|
| Front end, one 30 ms frame (480 samples, 512-point FFT, 40 channels) | 130,756 (1.31 ms) | 130,757 | 132,724 | 132,520 |
| Keyword model, 49 x 40 features -> 4 scores | 1,543,644 (15.4 ms) | 977,175 (9.8 ms) | 1,535,270 | 999,116 |

The input is micro_speech's "yes" recording. Its 49 frames go through a fresh front end first, and those
features and the model's four scores must equal the ones TFLM's interpreter gave on the host (the
example's `reference.hpp`); every timed frame then continues the front end's noise estimate, as a stream
does. The front end keeps 4,912 bytes of RAM (work buffers and the noise estimate), the features 1,960 and
the model's arena 4,004. Changing one sample of the recording inside a frame makes both checks fail on the
board.

### Detection post-processing (`IMG=detect`)

The heads are synthetic int8 frames shaped like an SSD's: a confident background column, low class
scores, and a few objects whose runs of 13 neighbouring anchors score one class high, so that
suppression has work to do; 4 inputs for the small detector, 2 for SSD MobileNet's shape (174 KB of
scores each, read from flash: the F411's 128 KB of RAM cannot hold one). Every input yields the full
10 detections. Timings depend on the input: the minimum is up to 32% below the median for the small
detector, and every call is within 0.7% of the median for SSD MobileNet's shape.

| | F411 -O3 | F411 -O2 | L031 -O3 | L031 -O2 | Scratch |
|---|---:|---:|---:|---:|---:|
| 192 anchors x 3 classes, fast | 75,411 (0.75) | 77,260 | 616,184 (19.3) | 649,158 | 6,632 B |
| 192 anchors x 3 classes, regular | 88,855 (0.89) | 88,018 | 700,163 (21.9) | 727,128 | 6,180 B |
| 1,917 anchors x 90 classes, fast | 3,663,992 (36.6) | 3,742,139 | | | 56,656 B |

The first version (#331) took 154,049, 153,876 and 7,139,792 cycles on the F411 at -O3, and 1,419,295
and 1,229,162 on the L031. Three changes, which leave every output as it was (the golden tests against
TFLite Micro still pass, and the board hashes did not change), took those times down:

* decoding read `y / y_scale` from a 256-entry table instead of dividing in double (a decode is now four
  double multiplies and two double adds; on a Cortex-M4 double arithmetic is software);
* each box's area is computed once, and a pair of boxes that do not overlap skips the division;
* the best of 90 class scores is kept in four running maxima (SSD MobileNet's shape: 4.12M to 3.66M).

Before them, on SSD MobileNet's shape, decoding all 1,917 boxes took 2.96M cycles and the best-class scan
over 172,530 scores 1.41M. The scratch includes the regular form's accumulator, 5 bytes per slot; the stack
above the harness is 200 bytes on the F411 and 240 to 264 bytes on the L031. The L031 -O3 image is 31,452
bytes of flash.

### On-device training (`IMG=train`)

One training step of `examples/int8_on_device_training`'s models: `forward()` over the trained
parameters in RAM, then the generated `backward()`, with fixed float deltas (target class at 0.9, the
others at -0.1, so neither side needs a softmax; the masks come from each forward pass). One step per
digit on the first 8 test digits must leave a model whose logits hash to the host's; the image and
`gen_tables` are built with `-ffp-contract=off`, since the F411's FPU would otherwise fuse multiplies
and adds the host does not. The F411 runs every method in one image; the L031 one per method
(`TRAIN=<method>`), at -O2, the only level at which they fit its 32 KB of flash.

| Method | F411 -O3 forward | F411 -O3 backward | F411 -O2 backward | L031 -O2 forward | L031 -O2 backward |
|---|---:|---:|---:|---:|---:|
| `head` | 436,604 | 125,708 (1.3) | 121,462 | 786,719 | 2,553,297 (79.8) |
| `bias` | 440,548 | 69,851 (0.7) | 78,490 | 789,093 | 1,654,986 (51.7) |
| `bias_head` | 437,359 | 194,452 (1.9) | 206,501 | 786,216 | 4,210,514 (131.6) |
| `sparse` | 435,673 | 200,352 (2.0) | 213,597 | 788,810 | 4,370,444 (136.6) |
| `last_two` | 435,776 | 192,889 (1.9) | 202,160 | 788,947 | 4,105,902 (128.3) |
| `all_bias_head` | 436,728 | 304,138 (3.0) | 344,258 | | |

`all_bias_head` trains through the residual `Add` (every bias and the dense weights): its 1,536 float
deltas and 2,048-byte arena do not fit the L031, so it runs on the F411 only.

With `VALUE=q` the same methods run with q12.20 fixed-point deltas (`model_<method>_q.hpp`, no floating
point), and the L031 images fit at -O3 too. `backward()`, float against q12.20:

| Method | F411 -O3 | F411 -O2 | L031 -O3 | L031 -O2 |
|---|---:|---:|---:|---:|
| `head` | 125,708 / 99,135 | 121,462 / 102,559 | / 758,098 | 2,553,297 / 757,503 |
| `bias` | 69,851 / 53,526 | 78,490 / 61,255 | / 372,237 | 1,654,986 / 400,755 |
| `bias_head` | 194,452 / 163,581 | 206,501 / 163,926 | / 1,140,826 | 4,210,514 / 1,171,650 |
| `sparse` | 200,352 / 159,534 | 213,597 / 170,086 | / 1,177,852 | 4,370,444 / 1,215,168 |
| `last_two` | 192,889 / 145,939 | 202,160 / 169,514 | / 1,140,928 | 4,105,902 / 1,167,620 |
| `all_bias_head` | 304,138 / 245,418 | 344,258 / 303,203 |  |  |

On the F411 at -O3 `forward()` takes 435,673 to 450,757 cycles, against 477,010 for the inference-only
digits model in its own image: the parameters in RAM do not slow it, and images that hold different code
time differently. The L031 has no FPU: its float deltas run in software, and a step costs 3.1 to 6.5 inferences
against 1.16 to 1.46 on the F411; with q12.20 deltas, 1.5 to 2.5 on the L031. The first version of the float rounding converted every weight step
through `int64_t`, a library call per weight on the Cortex-M4: head-only `backward()` took 626,760
cycles at -O3 before it converted through `int32_t` (clamped at 2^30).

### Test-time adaptation (`IMG=tta`)

`model_adapt.hpp` is the int8 model with its three convolutions and its depthwise layer adapted, the
statistics taken from every fourth output pixel (`adapt_pixel_step=4`). The image calibrates on the eight
clean digits, starts adapting with momentum 2^-3, and runs three passes over the same digits under a drift
of the sensor (each pixel intensity x read as 0.75 x + 0.1), observing every other frame; the outputs hash
as the host's, and on the F411 the board's own calibration must also reproduce the host's targets exactly.
The L031's flash holds `forwardAdapted()` alone, so its image takes the host's targets, and its
`forward()` figure is the int8 image's. `LAYERS=0`, as for the blob image.

| | F411 -O3 scalar | F411 -O3 DSP | F411 -O2 scalar | F411 -O2 DSP | L031 -O2 |
|---|---:|---:|---:|---:|---:|
| `forward()` | 440,221 | 165,651 | 492,540 | 190,049 | 788,671 |
| `forwardAdapted()`, observing the frame | 560,572 | 287,965 | 686,738 | 381,738 | 1,163,952 |
| `forwardAdapted()`, not observing | 438,990 | 164,494 | 494,097 | 189,181 | 790,783 |
| `calibrate()` | 538,222 | 266,603 | 654,008 | 349,267 | |
| observing / `forward()` | 1.27 | 1.74 | 1.39 | 2.01 | 1.48 |

Observing a frame costs a fixed amount of work, with or without the DSP backend: a scalar pass that
recomputes the four layers' accumulators at the sampled pixels, then the per-channel update. The pixel step
sets its size (F411 -O3, observing minus not observing):

| `adapt_pixel_step` | scalar | DSP |
|---:|---:|---:|
| 1 | 386,081 | 387,008 |
| 2 | 214,433 | 214,535 |
| 4 | 121,582 | 123,471 |

A frame that is not observed runs on the adapted parameters at `forward()`'s cost, so a device that
observes one frame in N pays 1/N of that pass per frame. The adaptation holds 1,344 bytes of RAM (per
adapted channel a requantizer, a bias and two 64-bit statistics, over 40 channels) and its targets 640
bytes; the calibration's 672 bytes are needed only while calibrating. The L031 -O2 image is 29,396 bytes
of flash.

### NUCLEO-H753ZI (Cortex-M7, 400 MHz)

The same images, measured at #376 with the same compiler; every output hash matched. Cycles per call,
milliseconds at 400 MHz in brackets. Each layer's own time is in the `results/raw_*_h753_*_layers.txt`
files.

| Digits model | -O3 scalar | -O3 DSP | -O2 scalar | -O2 DSP |
|---|---:|---:|---:|---:|
| int8 | 244,187 (0.61) | 101,201 (0.25) | 257,549 | 115,434 |
| int4 | 216,030 (0.54) | 105,748 (0.26) | 242,301 | 120,003 |
| palettized, 3-bit | 237,409 (0.59) | 116,480 (0.29) | 260,243 | 140,647 |
| 16x8 | 216,105 (0.54) | 108,384 (0.27) | 265,686 | 130,645 |
| int4 / int8 | 0.88 | 1.04 | 0.94 | 1.04 |
| palettized / int8 | 0.97 | 1.15 | 1.01 | 1.22 |
| 16x8 / int8 | 0.88 | 1.07 | 1.03 | 1.13 |
| int8, `LAYERS=0` | 242,472 | 98,871 | 255,467 | 112,324 |
| bound to its blob (`LAYERS=0`) | 224,284 | 106,888 | 264,115 | 119,694 |
| blob / int8 | 0.925 | 1.081 | 1.034 | 1.066 |
| bind (CRCs and decode) | 57,428 | 57,417 | 57,483 | 57,485 |
| MobileNetV3 (`IMG=mnv3`) | 899,490 (2.25) | 586,351 (1.47) | 971,336 | 666,464 |

| Other workloads | -O3 | -O2 |
|---|---:|---:|
| Log-mel frame, 256 samples, 32 bands | 27,082 (0.07) | 28,392 |
| MFCC, 32 bands -> 13 | 1,187 | 1,421 |
| k-means score, 32 features x 8 clusters | 2,026 | 1,768 |
| Gaussian score, 32 features x 4 components | 1,022 | 1,424 |
| Full-covariance Gaussian score, 32 features x 1 component | 2,463 | 3,045 |
| k-means learning step, 32 x 8 | 2,058 | 2,114 |
| micro_speech front end, one 30 ms frame | 83,821 (0.21) | 88,559 |
| micro_speech keyword model, scalar | 706,549 (1.77) | 741,411 |
| micro_speech keyword model, DSP | 539,145 (1.35) | 538,026 |
| Detection, 192 anchors x 3 classes, fast | 48,447 (0.12) | 51,123 |
| Detection, 192 anchors x 3 classes, regular | 52,723 (0.13) | 54,778 |
| Detection, 1,917 anchors x 90 classes, fast | 2,399,863 (6.00) | 2,537,348 |

The log-mel, anomaly and detection workloads use no int8 x int8 dot product, and their `DSP=1` figures are
identical; the micro_speech front end's differ by at most 185 cycles.

The -O3 k-means and Gaussian scores rose from 1,771 and 894 cycles when the MFCC and learning-step changes moved
them to new addresses: their code is identical, instruction for instruction, to the earlier build's, which still
gives 1,771 and 894 when run again. The -O2 figures did not move.

On-device training (`IMG=train`, scalar build; one image holds every method, as on the F411). `backward()`
with float deltas, and float against q12.20:

| Method | -O3 forward | -O3 backward | -O2 backward | -O3 float / q12.20 | -O2 float / q12.20 |
|---|---:|---:|---:|---:|---:|
| `head` | 219,473 | 144,163 (0.36) | 144,140 | 144,163 / 75,688 | 144,140 / 78,490 |
| `bias` | 219,551 | 60,571 (0.15) | 65,311 | 60,571 / 30,604 | 65,311 / 33,492 |
| `bias_head` | 219,826 | 204,415 (0.51) | 208,310 | 204,415 / 102,230 | 208,310 / 110,876 |
| `sparse` | 219,270 | 210,660 (0.53) | 217,514 | 210,660 / 105,046 | 217,514 / 116,005 |
| `last_two` | 218,966 | 188,108 (0.47) | 207,991 | 188,108 / 99,737 | 207,991 / 108,611 |
| `all_bias_head` | 229,598 | 282,245 (0.71) | 313,542 | 282,245 / 149,654 | 313,542 / 186,789 |

Test-time adaptation (`IMG=tta`, `adapt_pixel_step=4`):

| | -O3 scalar | -O3 DSP | -O2 scalar | -O2 DSP |
|---|---:|---:|---:|---:|
| `forward()` | 243,029 | 99,512 | 259,374 | 117,441 |
| `forwardAdapted()`, observing the frame | 294,985 | 171,661 | 370,896 | 229,252 |
| `forwardAdapted()`, not observing | 223,924 | 101,223 | 259,375 | 117,486 |
| `calibrate()` | 305,735 | 163,704 | 349,751 | 208,002 |
| observing / `forward()` | 1.21 | 1.73 | 1.43 | 1.95 |

What the Cortex-M7 changes:

* **Inference takes 1.5 to 2.4 times fewer cycles than on the F411, and SMLAD gains less.** The
  scalar int8 digits model takes 1.95 times fewer cycles than on the F411 at -O3 and the SMLAD one 1.64
  times fewer, so the DSP backend cuts the model's cycles 2.41 times on the M7 against 2.87 times on the M4:
  the M7 issues two instructions per cycle, which helps the scalar kernels more than the SMLAD ones.
  MobileNetV3 and detection take 1.5 to 1.7 times fewer cycles, the log-mel frame 1.73 times, the anomaly
  scores 2.0 to 2.4 times; the k-means learning step only 1.3 times.
* **16x8 costs far less over int8 than on the F411.** With the DSP backend 16x8 costs 7%
  more than int8 with the DSP backend (22% on the F411), int4 4% (also 4%), palettized weights 15% (11%).
  Without the DSP backend at -O3 int4 and 16x8 are both 12% faster than int8.
* **Some figures move with code placement.** At -O3 with scalar kernels the blob model is 7.5% faster than
  the int8 model it is built from, and `forwardAdapted()` without observing is 8% faster than
  `forward()` in the same image, although each does the same arithmetic as the other or more; at -O2 and
  with SMLAD the order is as expected. Compare H753 images that hold the same code, or read the per-layer
  files.
* **Float training gains nothing from the M7.** Float `backward()` takes 0.87 to 1.15 times its F411 cycles
  while the forward pass takes half, so a step costs 1.28 to 1.96 inferences (1.16 to 1.46 on the F411) for
  the five methods that also run on the L031. q12.20 deltas halve `backward()` (0.50 to 0.53 of the float
  figure at -O3).
* **micro_speech can score every frame.** The front end takes 1% of each 20 ms frame and the keyword model
  1.35 ms with SMLAD, so scoring every frame takes 7.8% of the CPU.

### Stack

The deepest stack each workload adds, above what the harness itself uses at the same point (`-O3`):

| | F411 DSP | L031 | H753 DSP |
|---|---:|---:|---:|
| digits int8 | 636 B | 1,420 B | 636 B |
| digits int4 | 1,340 B | 2,092 B | 1,372 B |
| digits palettized | 1,164 B | 1,964 B | 1,164 B |
| digits 16x8 | 936 B | 1,460 B | 936 B |
| digits, `forwardAdapted()` | 740 B | 1,444 B (-O2) | 728 B |
| log-mel frame | 88 B | 148 B | 96 B |
| micro_speech front end frame | 332 B | | 328 B |
| micro_speech keyword model | 756 B | | 760 B |
| MFCC, k-means, both Gaussians, learning | 0 to 36 B | 0 to 36 B | 0 B |

## What the numbers say

* **int4 halves the weights and costs almost no time; it costs stack.** Since #307 every weight layer of the
  int4 model is int4 (1,704 weight bytes against 3,408). Each convolution unpacks its weights onto the stack
  for the length of its call (`QConv2DInt4`, up to `TINYMIND_INT4_CONV_UNPACK_MAX_BYTES`, 1,024 by default)
  and runs the int8 kernels, so its time is the int8 layer's plus one pass over its weights; the depthwise
  layer unpacks one channel's taps at a time. The dense layer computes from its packed weights, on SMLAD
  with the DSP backend since #306 (7.6k cycles, 23.8k with the scalar kernel before): two masks spread a
  word of eight packed weights into four halfword pairs, and two rows share one widening of the input. The
  int8 fc layer now takes 6.9k cycles (8.4k before the four-row kernel), so with the DSP backend the int4
  model is 3.6% slower than int8; it is 3.1% slower on the Cortex-M0+ and 4.8% faster than int8 on the F411
  without the DSP backend (its c2_conv runs the same int8 kernel over the unpacked weights on the stack in
  346k cycles, against 381k over the int8 weights in flash). The price is the unpacked weights on the
  stack, 576 bytes for c2_conv: the deepest stack grows by 704 bytes on the F411 and 672 on the L031. A first version that
  computed every convolution from the packed nibbles directly was 38% slower than int8 with the DSP backend
  and 43% slower on the Cortex-M0+.
* **Palettized weights reach int4's size with no retraining and cost decoding time on every call.** 3-bit
  indices into per-channel tables take the weights to 1,678 bytes (int4: 1,704) and keep 97.3% accuracy
  without fine-tuning. Each layer decodes its weights onto the stack and runs the int8 kernels, so the
  convolutions take the int8 time plus one pass over their weights (c2_conv, 576 weights decoded whole, is
  even faster than int8 without the DSP backend: 368k against 381k, as int4's is). The dense layer's 2,560
  weights are decoded a row at a time on every call, eight indices from three bytes per step, about 5.7
  cycles a weight on the M4: 21.5k cycles against int8's 6.9k with SMLAD. The model is 1.1% slower than int8
  on the F411 with scalar kernels, 10.5% with the DSP backend and 8.9% on the Cortex-M0+ (`-O3`); at `-O2`
  1.0% faster, 15.9% slower and 4.5% slower. With a bit-at-a-time index reader the dense layer took 40.2k
  cycles with SMLAD. The decoded convolution weights add 528 bytes of stack on the F411 and 544 on the L031.
* **A weight blob costs a bind once and a few percent per call.** Binding checks the header and payload
  CRCs (a 16-entry table, four bits per step) and decodes 51 requantizers and every bias into RAM: 0.7 ms on
  the F411 and 3.4 ms on the L031, once per update. The bound model then reads its parameters at run time
  instead of folding them: 0.5% slower than int8 with scalar kernels on the F411, 6.7% with SMLAD and 8.3% on
  the Cortex-M0+. Inlined at every field, the decoders made the L031's `bindWeights` 2.3 KB and the -O3
  image overflowed the 32 KB flash by 688 bytes; out of line, the image is 28,860 bytes. `QAdd` keeps its
  out-of-line reference loop in the blob image (1.5 KB on the Cortex-M0+), which the int8 image's constants
  let the compiler drop.
* **16x8 costs 22% on the F411 with the DSP backend, 13% on the Cortex-M0+, and nothing on the F411 without
  it** (5% less than scalar int8: the 16x8 c2_conv, 346k cycles, beats the scalar int8 one, 381k). At #300
  these were 3.28 times, 58% and 17%. #303 added an SMLAD kernel for the int16 x int8 dot product (zero
  point 0, as TFLite's 16x8 scheme has; c2_conv 378k -> 159k cycles, fc 25k -> 12k), a one-rounding form of
  `QAdd`'s int16 input rescale (43.8k -> 35.0k) and 32-bit depthwise windows. #304 requantizes every 16x8
  convolution output with one 32 x 32 -> 64 multiply-accumulate (`detail::FastRequantizer64`, SMLAL on the
  M4) whenever the layer's bias and weights bound the accumulator inside int32, as they do here: the output
  is the high word of acc * M + 2^31 + zero_point * 2^32, with M the Q0.15 multiplier scaled by 2^(17 -
  shift), in place of the 64-bit clamp, multiply and shifts. With SMLAD that took c1_conv from 61.0k to
  32.5k cycles, c2_conv from 159k to 115k, dw_conv from 17.8k to 10.5k and pw_conv from 28.7k to 13.8k;
  on the Cortex-M0+, which has no 64-bit multiply, the same result comes from two 16 x 16 multiplies in
  32 bits. #305 halved the add, 35.0k -> 17.3k cycles: `FastAddInput`'s SMLAL form now covers int16 at
  TFLite's left shift of 15 (`FastAddInputWide`), and for TFLite's int16 ADD the input with the larger
  scale, whose ratio is exactly 1/2, is rescaled with a shift alone, the other with one SMLAL, and the
  output with one more, clamped once (a fused ReLU included). The add is still 1.4 times the int8 one; the
  16x8 c2_conv is 1.19 times the int8 one with SMLAD, which reads four int8 activations per load to the
  16x8 kernel's two.
* **The audio front end fits a Cortex-M0+ in real time.** At 3.2 kHz a 256-sample frame lasts 80 ms; the
  log-mel frame and a k-means score take 6.5 ms of it at 32 MHz (8% of the CPU), and learning one frame
  takes 1 ms more. On the F411 the same work takes 0.5 ms.
* **micro_speech runs in real time on the F411 with room to spare.** A new frame arrives every 20 ms; the
  front end takes 1.3 ms of it (6.5% of the CPU). Scoring the last second takes 15.4 ms with scalar kernels
  and 9.8 ms with SMLAD, so with the DSP backend the model can score every other frame, every 40 ms as the
  example's stream does, at about 30% of the CPU with the front end included.

* **Test-time adaptation costs a fixed pass per observed frame, so the DSP backend makes it relatively
  dearer.** At pixel step 4 observing a frame adds 122k cycles on the F411 (-O3), 27% of the scalar model
  and 74% of the DSP one, because the observing pass recomputes accumulators in scalar code whichever
  backend the layers use; a frame that is not observed costs what `forward()` does. Observing every
  fourth frame brings it to 7% and 19%.

## Reproduce it

```bash
cd benchmarks/tier1_onboard
make all-run                        # F411, -O3, scalar kernels: every image
make DSP=1 all-run                  # F411 with the Arm DSP backend
make BOARD=l031 LEVEL=O2 all-run    # Cortex-M0+
make BOARD=l031 IMG=features run    # one image
make BOARD=l031 LEVEL=O2 IMG=train TRAIN=sparse run   # one training method on the L031
make BOARD=l031 IMG=train VALUE=q TRAIN=sparse run    # the same with q12.20 deltas
make BOARD=h753 all-run             # Cortex-M7 (also DSP=1, LEVEL=O2)
make TOOLCHAIN=clang IMG=features run   # the same image built by clang++
```

`make run` writes `results/raw_<img>_<board>_<level>[_dsp][_layers][_q][_<method>][_clang].txt`. `TOOLCHAIN=clang`
compiles with clang++ through `../framework_comparison_f411/clang-arm-cxx` (`-munaligned-access` where the core has
it, `-fshort-enums`, GCC's libstdc++ headers, the GCC driver to link), into its own build directory. The probe serials come from
`../framework_comparison_f411/local.mk` (`STLINK_f411`, `STLINK_l031`, `STLINK_h753`) or `STLINK=<serial>`.
