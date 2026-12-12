# onnx_digits_int8 (ONNX model -> generated tinymind model with a planned arena)

A small residual int8 CNN classifies the UCI optical digits (8x8 bitmaps,
1,797 test digits). Everything the C++ program runs is generated from an
ONNX model that ONNX Runtime quantized:

  * `weights.hpp` holds the int8 weights, int32 biases and requantizers
    (`apps/import_onnx/tinymind_import_onnx.py`);
  * `model.hpp` holds one `constexpr` tinymind layer object per layer, a
    static memory plan for every intermediate activation, and
    `forward(input, output, arena)` (`apps/import_onnx/tinymind_model_codegen.py`);
  * `model_int4.hpp` is the model fine-tuned with int4 quantization-aware
    training, every weight layer on packed, per-channel int4 weights
    (`QConv2DInt4`, `QDepthwiseConv2DInt4`, `QDenseInt4`), in namespace
    `digits::int4`. It includes `weights.hpp` but reads none of its
    constants.
  * `model_palette.hpp` is the int8 model with every weight layer on
    palettized weights (`QConv2DPalettized`, `QDepthwiseConv2DPalettized`,
    `QDensePalettized`): each output channel's int8 codes clustered after
    training to at most 8 values, stored as 3-bit indices into a per-channel
    int8 table, in namespace `digits::palette`. No retraining; it reads the
    int8 model's biases and requantizers from `weights.hpp`.
  * `model_blob.hpp` is the int8 model with no trained value in its code, in
    namespace `digits::blob`: `bindWeights()` fills its `ModelParams` from a
    weight blob at run time. `models/digits_int8.bin` is the int8 model's
    blob and `models/digits_qat_int8.bin` the QAT model's (the same
    architecture, other weights), which the driver binds as an update.
  * `model_int16x8.hpp` is the same model with int16 activations and its
    int8 weights (TFLite's 16x8 scheme), in namespace `digits::int16x8`. It
    shares `weights.hpp` too.
  * `model_adapt.hpp` is the int8 model with test-time adaptation
    (`cpp/qtta.hpp`) of its three convolutions and its depthwise layer,
    statistics from every fourth output pixel, in namespace `digits::tta`.
    It shares `weights.hpp`. The driver calibrates it on the first 64 test
    digits and checks that, before it observes a frame, `forwardAdapted()`
    gives `forward()`'s logits on every digit;
    `benchmarks/tier1_onboard` (`IMG=tta`) times it on drifted digits.
  * `reference.hpp` holds the input quantization tables; for each test
    digit, the class the float PyTorch model and ONNX Runtime's int8 model
    predict; and, for the first 256 digits, the logits of the int8-weight
    model computed with float activations.

`onnx_digits_int8.cpp` reads the test set, maps each pixel onto the
model's int8 input grid, calls `forward()`, and compares the result with
the labels and with ONNX Runtime. It is built with `TINYMIND_ENABLE_FLOAT=0`
and `TINYMIND_ENABLE_STD=0`, so the generated model uses neither.

## The model

```
input 8x8x1
  -> Conv 3x3 (8 filters) + ReLU                 c1_Conv
  -> Conv 3x3 (8) + ReLU, added to its input     c2_Conv, Add
  -> MaxPool 2x2                                 MaxPool
  -> depthwise Conv 3x3 + ReLU                   dw_Conv
  -> pointwise Conv 1x1 (16) + ReLU              pw_Conv
  -> flatten -> dense (10 logits)                fc_Gemm
```

Training uses PyTorch (Adam, cosine schedule, 60 epochs, seed 1) on the
3,823 training digits. ONNX Runtime's `quantize_static` then quantizes the
model in QDQ format with per-channel weights, calibrated on 512 training
digits.

## Results

```
test digits:                    1797
tinymind int8 accuracy:         0.9699
ONNX Runtime int8 accuracy:     0.9699
float (PyTorch) accuracy:       0.9699
same class as ONNX Runtime:     1795 of 1797
activation arena:               1024 bytes (unshared 2048, busiest layer 1024)
int4 weights accuracy:          0.9705 (same class as int8 on 1784 of 1797)
palettized accuracy:            0.9733 (same class as int8 on 1770 of 1797)
weights:                        3408 bytes int8, 1704 bytes in int4, 1678 bytes palettized
weight blob:                    4316 bytes, ModelParams 928 bytes of RAM
blob-bound int8 model:          same logits as model.hpp on 1797 of 1797
corrupted update:               refused (bad payload CRC); the bound weights stay
update to the QAT weights:      model version 2, accuracy 0.9711
16x8 accuracy:                  0.9688 (arena 2048 bytes, same weights)
same class as the float model:  int8 1791, 16x8 1795 of 1797
logit error vs float activations (first 256 digits): mean 0.1619 int8, 0.00128 16x8; max 0.6565 int8, 0.00633 16x8
```

The generated int8 model is as accurate as the float model. It predicts the
same class as ONNX Runtime for all but two digits. On both, ONNX Runtime's
two highest int8 logits are one step apart (69 and 70, 61 and 62), so a
requantization that the two runtimes round differently decides the class.
tinymind is right on one of the two digits and ONNX Runtime on the other.

The memory plan puts all seven layers' activations in 1,024 bytes. Giving
each output its own buffer would take 2,048 bytes. 1,024 bytes is also the
minimum: the first convolution's output and the second convolution's output
are both live while the residual `Add` runs, and each is 512 bytes. The `Add`
writes its result over the first convolution's output, which it is the last
layer to read.

![Memory plan and test confusion](../../docs/assets/plots/onnx_digits_int8.png)

At the top left, each box is one arena buffer. It spans the layers its
output is live for and sits at the bytes it occupies. At the top right is the
confusion matrix of the generated int8 model. The bottom panel is the
16x8 model's logit error next to the int8 model's, described below.

Compiled for a Cortex-M0+ (`arm-none-eabi-g++ -std=c++14 -mcpu=cortex-m0plus
-mthumb -Os -ffunction-sections -fdata-sections -c`), a translation unit
holding only `model.hpp`, static input, output and arena buffers, and a
`main` that calls `forward` is 7,326 bytes of code and read-only data
(kernels, weights, requantizers and layer objects). It has no `.data`, and
its 1,098 bytes of `.bss` are the arena plus the input and output buffers.
Nothing is allocated on the heap.

### int4 weights

`model_int4.hpp` puts every weight layer (the three convolutions, the
depthwise layer and the dense layer) on symmetric int4, with one scale per
output channel, and stores two weights per byte. `train.py` fine-tunes the
trained model for 10 more epochs at a tenth of its learning rate with every
weight held on its int4 grid (quantization-aware training,
[`apps/import_onnx/tinymind_qat.py`](../../apps/import_onnx/tinymind_qat.py)),
then exports and quantizes it like the int8 model:

| | int8 | int4 |
|---|---|---|
| Accuracy | 97.0% | 97.1% (1 error fewer in 1,797) |
| Same class as the int8 model | | 1,784 of 1,797 digits |
| Weight bytes | 3,408 | 1,704 |
| Cortex-M0+ code and read-only data | 7,326 bytes | 5,814 bytes |

That is 21% less flash for the whole model, but only 174 bytes less than
with the dense layer alone in int4 (5,988 bytes): the convolutions save 424
weight bytes and spend most of them on the code that runs them, the int8
kernels plus the unpacking. On the boards
([`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard), `-O3`) it
costs little time:

| | int8 | int4 |
|---|---:|---:|
| Cortex-M0+ (NUCLEO-L031K6, 32 MHz) | 755,739 cycles (23.6 ms) | 778,803 cycles (24.3 ms) |
| Cortex-M4, scalar kernels (NUCLEO-F411RE, 100 MHz) | 477,010 (4.8 ms) | 454,288 (4.5 ms) |
| Cortex-M4, Arm DSP backend | 166,055 (1.7 ms) | 172,028 (1.7 ms) |
| Cortex-M7, scalar kernels (NUCLEO-H753ZI, 400 MHz) | 244,187 (0.61 ms) | 216,030 (0.54 ms) |
| Cortex-M7, Arm DSP backend | 101,201 (0.25 ms) | 105,748 (0.26 ms) |

The dense layer computes from its packed weights, on SMLAD with the Arm DSP
backend. Each convolution unpacks its weights (at most 576 bytes here) onto
the stack for the length of its call and runs the int8 kernels over them,
which costs one pass over the weights and that much stack: the model's
deepest stack grows from 636 to 1,340 bytes on the Cortex-M4 (1,372 on the
Cortex-M7) and from 1,420
to 2,092 on the Cortex-M0+. A layer with more than
`TINYMIND_INT4_CONV_UNPACK_MAX_BYTES` weights (1,024 by default) computes
from the packed weights instead, more slowly.

Without the fine-tuning, requantizing the trained model's weights to int4
after training (`int4_dense` and `int4_conv` on the int8 model) gives 96.7%
for this seed, but that seed is the kind one. Over training seeds 1 to 10,
measured through the whole pipeline (train, quantize, generate, run the C++
model on the 1,797 test digits):

| Seeds 1 to 10 | Mean accuracy | Standard deviation | Worst seed |
|---|---:|---:|---:|
| int8 | 96.83% | 0.39 | 96.22% |
| int4 requantized after training | 95.11% | 1.36 | 92.54% |
| int4 with quantization-aware training | 96.46% | 0.39 | 95.94% |

Quantization-aware training wins on every seed, by 0.33 to 3.45 points, and
brings int4 to within 0.37 points of int8 on average. The code generator can
also convert the dense layers alone (`int4_dense=True` without
`int4_conv=True`): on this seed's model that gives 96.8% for 2,128 weight
bytes.

### Palettized weights

`model_palette.hpp` stores every weight layer as palettized int8
([`cpp/qpalette.hpp`](../../cpp/qpalette.hpp)): each weight is a 3-bit index
into an 8-entry table of int8 codes, one table per output channel, in
TFLite Micro's LUT compression layout. The code generator builds it from
the int8 ONNX model after training (`palette_bits=3`): it clusters each
channel's int8 codes into at most 8 groups by exact 1-D k-means (the
grouping with the least squared error, found by dynamic programming over
the sorted codes) and replaces each code by its group's rounded mean. The
scales, biases and requantizers stay the int8 model's, so nothing is
recalibrated and nothing is retrained. Each layer decodes its weights onto
the stack (the whole tensor for a convolution of up to 1,024 weights, one
row at a time for the dense layer) and runs the int8 kernels over them.

| | int8 | int4 (QAT) | palettized, 3-bit |
|---|---:|---:|---:|
| Accuracy | 97.0% | 97.1% | 97.3% (6 errors fewer than int8 in 1,797) |
| Same class as the int8 model | | 1,784 of 1,797 | 1,770 of 1,797 |
| Retraining | | 10 epochs of QAT | none |
| Weight bytes | 3,408 | 1,704 | 1,678 (1,278 of indices, 400 of tables) |

Compiled for a Cortex-M0+ as above, `model_palette.hpp` is 6,284 bytes of
code and read-only data.

Palettization reaches int4's weight bytes with no fine-tuning, where int4
requantized after training loses 1.7 points on average over 10 seeds
(below). int4 rounds every channel onto 15 evenly spaced levels; the
palette puts its 8 levels where that channel's weights are. The tables
cost 8 bytes per output channel, which is why the two smallest layers (72
weights each, 27 bytes of indices) take more bytes palettized than in
int8; the code generator palettizes every weight layer it is asked to.
Lower and higher widths, measured the same way (post-training, the whole
1,797-digit test set):

| Index width | One table per channel | One table per layer |
|---|---|---|
| 2 bits | 95.1%, 1,052 bytes | 79.5%, 872 bytes |
| 3 bits | 97.3%, 1,678 bytes | 93.1%, 1,318 bytes |
| 4 bits | 96.8%, 2,264 bytes | 96.9%, 1,784 bytes |
| 5 bits | 97.1%, 2,978 bytes | 97.1%, 2,290 bytes |

On the boards ([`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard),
`-O3`):

| | int8 | palettized, 3-bit |
|---|---:|---:|
| Cortex-M0+ (NUCLEO-L031K6, 32 MHz) | 755,739 cycles (23.6 ms) | 823,192 cycles (25.7 ms) |
| Cortex-M4, scalar kernels (NUCLEO-F411RE, 100 MHz) | 477,010 (4.8 ms) | 482,218 (4.8 ms) |
| Cortex-M4, Arm DSP backend | 166,055 (1.7 ms) | 183,503 (1.8 ms) |
| Cortex-M7, scalar kernels (NUCLEO-H753ZI, 400 MHz) | 244,187 (0.61 ms) | 237,409 (0.59 ms) |
| Cortex-M7, Arm DSP backend | 101,201 (0.25 ms) | 116,480 (0.29 ms) |

The convolutions run at the int8 layers' speed plus one pass over their
weights. Nearly all of the difference is the dense layer, whose 2,560
weights are decoded on every call (21.5k cycles against 6.9k with the DSP
backend, about 5.7 cycles per weight): it costs 1.1% with scalar kernels,
10.5% with the DSP backend and 8.9% on the Cortex-M0+. The decoded
convolution weights cost stack, as int4's unpacked ones do: the deepest
stack grows from 636 to 1,164 bytes on the Cortex-M4 and from 1,420 to
1,964 on the Cortex-M0+.

### Weight blobs

`model_blob.hpp` is the int8 model generated with `weights_blob=True`
([`cpp/qweightblob.hpp`](../../cpp/qweightblob.hpp)): its code holds no
trained value, and `bindWeights(blob, size, params)` fills a `ModelParams`
from a weight blob at run time. A model retrained with the same
architecture then ships as a new blob, over the air or from another flash
bank, without rebuilding the firmware. The driver does what an updating
device does:

1. It binds `models/digits_int8.bin`, the int8 model's own blob; the bound
   model gives the same logits as `model.hpp` on every test digit.
2. It takes an update, `models/digits_qat_int8.bin`, the blob of the model
   fine-tuned with int4 quantization-aware training, which has the same
   architecture and different weights. With one bit flipped, `bindWeights`
   refuses it (`bad payload CRC`) and the int8 weights stay bound.
3. The intact copy binds, its header reports model version 2, and the same
   code now scores 97.1%.

The blob is 4,316 bytes: a 32-byte header with a layout hash of the
architecture and CRC-32s, then every trained value. The weights are read in
place, so they stay in flash; biases, requantizers and the other int32
values are decoded into `ModelParams`, 892 bytes of RAM on Arm (928 on the
64-bit host). The code bound to it is 4,484 bytes of code and read-only data
on a Cortex-M0+ at `-Os`, with the blob in its own flash slot. On the boards
([`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard), `-O3`, against
an int8 image built the same way):

| | int8 | bound to its blob | bind |
|---|---:|---:|---:|
| Cortex-M0+ (NUCLEO-L031K6, 32 MHz) | 755,739 cycles | 818,154 (+8.3%) | 109,247 (3.4 ms) |
| Cortex-M4, scalar kernels (NUCLEO-F411RE, 100 MHz) | 476,031 | 478,564 (+0.5%) | 72,502 (0.7 ms) |
| Cortex-M4, Arm DSP backend | 165,476 | 176,577 (+6.7%) | 72,502 |
| Cortex-M7, scalar kernels (NUCLEO-H753ZI, 400 MHz) | 242,472 | 224,284 (-7.5%) | 57,428 (0.14 ms) |
| Cortex-M7, Arm DSP backend | 98,871 | 106,888 (+8.1%) | 57,417 |

On the Cortex-M7 with scalar kernels the bound model comes out faster: the
two images place their code differently, and the M7's timings move with code
placement (see the bench's README). Otherwise the bound model is slower,
because the parameters are no longer constants
the compiler can fold, and `QAdd` keeps the out-of-line reference loop that
the constants proved it never needs. Binding is mostly the CRC over the
4,284-byte payload. CRC-32 detects corruption, not tampering: authenticate a
blob that arrives over an untrusted channel before binding it.

### int16 activations (16x8)

`model_int16x8.hpp` keeps the int8 weights and runs every activation in
int16, as TFLite's 16x8 scheme does. The code generator derives it from the
same int8 ONNX model with no recalibration. Each activation tensor gets a
symmetric int16 grid over the real range its int8 grid covered, 256 times
finer, and each layer clamps to that range, so a ReLU that the int8 model
folded into a zero point of -128 still clamps at zero. Biases become int64,
and each layer requantizes its int64 accumulator with TFLite's 64-bit
rounding.

Both quantized models approximate the same thing: the int8 weights run with
real-valued activations, each clipped to its calibrated range.
`reference.hpp` holds those logits for the first 256 test digits, computed
in float by `float_reference` in the code generator:

| | int8 | 16x8 |
|---|---|---|
| Mean logit error (logits span about 73) | 0.162 | 0.0013 (126x smaller) |
| Largest logit error | 0.657 | 0.0063 |
| Same class as the float PyTorch model | 1,791 of 1,797 | 1,795 of 1,797 |
| Accuracy | 97.0% | 96.9% (2 more errors in 1,797) |
| Activation arena | 1,024 bytes | 2,048 bytes |
| Weight bytes | 3,408 | 3,408 |
| Cortex-M0+ code and read-only data | 7,326 bytes | 9,638 bytes |
| Cortex-M0+ `.bss` | 1,098 bytes | 2,196 bytes |

For a classifier this small, int8 activations already cost nothing in
accuracy, so the 16x8 model is no more accurate. What 16-bit activations
buy is precision in the outputs: a regression target, a spectrogram feature
or a control signal that int8's 256 steps would quantize coarsely. The
price is twice the activation RAM, and 2,312 bytes more code: the 64-bit
requantization, a second copy of each layer's output loop for the fast
32-bit form, and the int16 add's loops. The weights do not change. The dot products stay in 32 bits,
summing blocks of 256 terms before widening. On the boards
([`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard), `-O3`):

| | int8 | 16x8 |
|---|---:|---:|
| Cortex-M0+ (NUCLEO-L031K6, 32 MHz) | 755,739 cycles (23.6 ms) | 853,668 cycles (26.7 ms) |
| Cortex-M4, scalar kernels (NUCLEO-F411RE, 100 MHz) | 477,010 (4.8 ms) | 452,807 (4.5 ms) |
| Cortex-M4, Arm DSP backend | 166,055 (1.7 ms) | 202,690 (2.0 ms) |
| Cortex-M7, scalar kernels (NUCLEO-H753ZI, 400 MHz) | 244,187 (0.61 ms) | 216,105 (0.54 ms) |
| Cortex-M7, Arm DSP backend | 101,201 (0.25 ms) | 108,384 (0.27 ms) |

With the Arm DSP backend the 16x8 convolutions and dense layer use SMLAD on
int16 activation pairs, and each convolution output is requantized with one
32 x 32 -> 64 multiply-accumulate while its accumulator provably fits int32.
The int16 add rescales one input with a shift and the other with one SMLAL.
Each 16x8 load still carries two activations to int8's four: the 16x8 model
is 22% slower than int8 there, 13% slower on the Cortex-M0+, and 5% faster
without the DSP backend. The per-layer split is in the bench README.

### Test-time adaptation under sensor drift

`model_adapt.hpp` adds test-time adaptation (`cpp/qtta.hpp`, after FORGE)
to the int8 model's three convolutions and its depthwise layer.
`./onnx_digits_int8 --drift` (`make drift`) measures it on the real test
digits under a simulated drift of the sensor: each pixel intensity x in
[0, 1] is read as gain * x + offset, clipped to [0, 1], for gains from 1 to
0.4 and offsets of -26, 0, 26, 51 and 77 input steps (1/255 each, so
-0.10 to +0.30). The clean targets come from the first
256 training digits, which the test stream never contains. The adapted
model observes every frame with momentum 2^-5, and is run over 10 shuffled
orders of the test set; the shipped model's accuracy does not depend on the
order.

| gain, then offset | -0.10 | 0 | +0.10 | +0.20 | +0.30 |
|---|---:|---:|---:|---:|---:|
| 1.0 | 97.0 / 97.0 | 97.0 / 97.2 | 96.8 / 96.9 | 94.9 / 96.2 | 89.4 / 94.9 |
| 0.8 | 96.4 / 97.0 | 97.1 / 97.1 | 96.9 / 97.0 | 95.5 / 96.9 | 90.9 / 96.2 |
| 0.6 | 90.7 / 96.9 | 95.7 / 97.2 | 96.5 / 97.0 | 95.0 / 96.7 | 90.3 / 96.2 |
| 0.4 | 69.6 / 96.0 | 86.5 / 97.2 | 91.1 / 96.9 | 90.9 / 96.2 | 82.8 / 95.5 |

Each cell is the shipped model's accuracy (%), then the adapted model's
mean over the 10 orders, whose standard deviation is at most 0.25 points.
Averaged over the 20 drifts the shipped model scores 92.0% and the adapted
one 96.6%. Where nothing has drifted the adaptation costs nothing (97.0%
shipped, 97.2% adapted), and no cell loses more than 0.04 points to it.
Observing one frame in four, which cuts the observing pass's cost by four
on the board, averages 96.5% (worst cell 94.7%).

On a stream whose drift grows (the gain falls from 1 to 0.4 and the offset
from 0 to -0.10 across the test digits, in file order) the shipped model
scores 92.1% overall and 74.7% on the last 300 digits; the adapted model
scores 96.7% and 95.7%.

On the NUCLEO-F411RE observing a frame costs 122k cycles on top of
`forward()`'s 440k (scalar kernels, `-O3`) or 166k (Arm DSP backend), and on the
NUCLEO-H753ZI (Cortex-M7) 71k on top of 243k or 100k; see
[`benchmarks/tier1_onboard`](../../benchmarks/tier1_onboard). The drift here
is simulated on the 8 x 8 digits, which are themselves counts of set pixels
in 4 x 4 blocks rather than a sensor's raw readings, so it shows what the
adaptation recovers for a gain and offset shift, not every kind of drift a
real sensor has.

### Uncertainty: flagging wrong predictions on a stream

`./onnx_digits_int8 --uncertainty` (`make uncertainty`) measures how well
three scores from `cpp/quncertainty.hpp` flag the frames whose prediction is
wrong. The test digits are real, but the stream is simulated: a camera
watches each digit for 6 frames, every frame adds its own pixel noise (each
0-16 count moves by up to 3, clipped), and the digits follow one another in
a fixed shuffle. Three conditions: no drift; a fixed drift (gain 0.6, offset
+0.10, as in the drift study); and drift episodes of 50 digits, alternately
undrifted and drifted by a gain and offset drawn from the drift grid.

The scores, each larger for a less certain frame:

  * max-softmax: `qMaxProbUncertainty` on the integer softmax of the logits;
  * logit margin: `qMarginUncertainty`, the gap between the two largest
    logits;
  * temporal: `QTemporalUncertainty` over the softmax and the 256 values of
    the layer before the classifier (Jensen-Shannon divergence, feature
    drift and class flips at lags 1, 2 and 4), with the margin as its
    confidence input, combined by a logistic map.

The combiner in `uncertainty_combiner.hpp` was fitted on 22,938 frames of the
training digits in drift episodes (`make uncertainty-fit`, which runs
`fit_uncertainty.py` with `apps/uncertainty`). The host fitter recomputes
every frame's features with its Python mirror first, and they equal the
tracker's on every frame. AUROC is the chance that a wrong frame scores above
a right one (0.5 is chance), as the mean and standard deviation over 5 noise
seeds:

| drift | accuracy | max-softmax | logit margin | temporal |
|---|---:|---:|---:|---:|
| none | 95.5% | 0.891 ± 0.008 | 0.939 ± 0.003 | 0.950 ± 0.002 |
| fixed | 93.1% | 0.904 ± 0.005 | 0.917 ± 0.003 | 0.929 ± 0.001 |
| episodes | 92.0% | 0.891 ± 0.009 | 0.912 ± 0.008 | 0.924 ± 0.008 |

The temporal score ranks wrong frames best in every condition, by about
0.01 over the margin and 0.02 to 0.06 over max-softmax. In accuracy that is
small: abstaining on the least certain 10% of the frames in drift episodes
keeps 96.4% accurate with the temporal score against 95.9% with either
single-frame score, and at 20% the three are within 0.2 points (98.2% to
98.3%). Most of the gain over max-softmax comes from the margin itself: the
int8 softmax saturates near a probability of 1 and ties many confident
frames, which is why the tracker is given the margin as its confidence
input.

As a drift alarm, a threshold chosen to abstain on a tenth of the clean
training frames abstains on 12.1% of the clean test frames (slightly more,
since the model fits its training digits better) and on 25.8% under the fixed
drift and 23.8% in drift episodes, with the temporal score; the two
single-frame scores behave alike.

The noise, the frame count and the episodes are choices made for this
demonstration, and the digits are 4 x 4 block counts rather than a camera's
frames, so the figures show the method working on real digits, not the gain
to expect from a real camera stream.

## Build and run

```bash
cd examples/onnx_digits_int8
make release
make run      # accuracy, agreement with ONNX Runtime, CSVs in output/
make bench    # output/onnx_digits_int8_bench.csv: microseconds per inference on the host
make golden   # output/onnx_digits_int8.golden: int8 logits of the first 16 test digits
make drift    # output/onnx_digits_int8_drift.csv and _drift_stream.csv: accuracy under sensor drift
make uncertainty  # output/onnx_digits_int8_uncertainty.csv and _uncertainty_curve.csv
make uncertainty-fit PY=<venv python>  # refit uncertainty_combiner.hpp (numpy); rebuild after it
make plot     # output/onnx_digits_int8.png, and _drift.png / _uncertainty.png after those runs (needs matplotlib in a venv)
```

`make run` writes `output/onnx_digits_int8.csv` (one row per test digit:
label, the int8, int4 and 16x8 predictions, ONNX Runtime and float
predictions, and the 64 pixels), `output/onnx_digits_int8_plan.csv` (the
arena buffers), `output/onnx_digits_int8_summary.csv` (arena, unshared and
busiest-layer bytes, accuracies and logit errors) and
`output/onnx_digits_int8_logits.csv` (each of the first 256 digits' logits
from the float-activation reference, the int8 model and the 16x8 model).
`make drift` writes `output/onnx_digits_int8_drift.csv` (one row per gain
and offset: the shipped accuracy, and the adapted accuracy's mean, standard
deviation and minimum over the 10 orders, every frame and one in four
observed) and `output/onnx_digits_int8_drift_stream.csv` (one row per digit
of the growing drift: its gain and offset, and whether each model was
right). `make uncertainty` writes `output/onnx_digits_int8_uncertainty.csv`
(one row per drift condition and score: accuracy, AUROC mean and standard
deviation over the 5 noise seeds, accuracy at 10% and 20% abstention, and
the clean-data gate's abstention rate and the accuracy of the frames it
accepts) and `output/onnx_digits_int8_uncertainty_curve.csv` (accuracy
against the fraction abstained on, drift episodes, one seed);
`--uncertainty-train` writes the training frames the fitter reads.

## Regenerating the model

The generated headers are committed, so building the example needs no
Python. So are the ONNX models they are generated from, in `models/`: the
trained model in float (`digits_fp32.onnx`) and as ONNX Runtime quantized it
(`digits_int8.onnx`), and the same pair for the int4 QAT model
(`digits_qat_fp32.onnx`, `digits_qat_int8.onnx`). Another importer can be
checked against them without retraining, which would not reproduce these
weights under a different PyTorch version. To retrain and regenerate them, use a virtual environment with
`torch`, `onnx`, `onnxruntime` and `numpy` (never the system Python):

```bash
python3 -m venv .venv && .venv/bin/pip install numpy torch onnx onnxruntime
make regenerate PY=.venv/bin/python
```
