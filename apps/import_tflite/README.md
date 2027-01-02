# tinymind_import_tflite (TFLite -> tinymind int8)

Importer for int8 TensorFlow Lite models, as `TFLiteConverter` writes them
with full-integer quantization, and for 16x8 ones (int16 activations, int8
weights; see [16x8 models](#16x8-models)). It turns a `.tflite` file into the same layer
records the ONNX importer produces, and `apps/import_onnx/tinymind_model_codegen.py`
writes two headers from them:

  * `weights.hpp`: the int8 weights, int32 biases, per-tensor activation
    grids and the requantizers;
  * `model.hpp`: one `constexpr` layer object per layer, a static memory plan
    that puts every activation in one caller-owned arena, and
    `forward(input, output, arena)`.

The generated model computes what TensorFlow Lite for Microcontrollers (TFLM)
computes, bit for bit, when both round the same way (see
[Rounding](#rounding)). Every constant is derived the way TFLM's kernels
derive it: requantizer multipliers from the float scales in double, the clamps
of fused activations, MEAN's multiplier with 1/area folded in, and LOGISTIC
and TANH evaluated in TFLM's fixed-point arithmetic into 256-entry tables. The
tests compare the generated program with TFLM's own interpreter.

Reading a model needs only numpy: `tflite_flatbuffer.py` decodes the
flatbuffer without TensorFlow.

## Will my model import?

| Your model | |
|---|---|
| int8 from `TFLiteConverter` with a representative dataset and `TFLITE_BUILTINS_INT8` | yes |
| The same with int16 activations (16x8) | yes, see [16x8 models](#16x8-models) |
| A float or float16 model, dynamic-range quantization, or uint8 | no: convert it with full-integer quantization first |
| `Conv2D`, `DepthwiseConv2D`, `Conv1D`, `Dense`, pooling, residual adds, concatenations | yes |
| An `LSTM` | only as the fused `UNIDIRECTIONAL_SEQUENCE_LSTM`, see [Supported operators](#supported-operators) |
| More than one input, or more than one output | no, except the outputs of SSD post-processing |

Every refusal is a `ValueError` that names the operator and the reason.
[Supported operators](#supported-operators) has the full list.

## Rounding

TFLM rescales an int32 accumulator by a multiplier and a shift. Until
2026-12-16 it rounded twice by default, once after the multiply and once after
the shift. [tflite-micro #3933](https://github.com/tensorflow/tflite-micro/pull/3933)
made it round once. A generated model can do either; the build decides:

| Build the generated model with | It agrees with |
|---|---|
| `TINYMIND_SINGLE_ROUNDING=0` (the default) | the pip package up to `tflite-micro==0.dev20261214014540`; TFLM's source before that change, or later source built with `TFLITE_SINGLE_ROUNDING=0` (Makefile), `-DTFLM_SINGLE_ROUNDING=OFF` (CMake) or `--//tensorflow/lite/micro:with_single_rounding=False` (Bazel) |
| `TINYMIND_SINGLE_ROUNDING=1` | later pip packages, and TFLM's source since that change with its default options |

The importer has no option for this. Two generated constants can depend on the
rounding: the table of a `LEAKY_RELU`, and the multiplier of an int8 softmax
whose input scale is above 16. Where they do, the generated header holds both
and picks one with `#if TINYMIND_SINGLE_ROUNDING`. A weight blob holds one set
of constants, those for double rounding, so a model generated with
`--weights-blob` that has such a layer refuses to compile with
`TINYMIND_SINGLE_ROUNDING=1`.

With the wrong setting some int8 outputs differ: one rescale by at most one step,
a model's output by more once the difference has passed through later layers. 16x8 models can
differ too: in `ADD`, in `MEAN` over up to 65,536 positions, in layers with int32
biases, and in a `SOFTMAX` whose input scale times beta is below about 7.6e-5.
The int64 rescaling of the other 16x8 layers is the same in both. The audio front end is not affected. TensorFlow Lite's
own reference kernels still round twice as of TensorFlow 2.22.1.

The tests read the installed `tflite-micro` version and build the generated
models to match. `requirements.txt` pins the last build that rounds twice and
`requirements-single-rounding.txt` the first that rounds once; run the tests in
a venv of each.

## Usage

```bash
python3 tinymind_import_tflite.py model.tflite --namespace mymodel --out-dir gen/
```

or from Python:

```python
import tinymind_import_tflite as tt
layers, generated = tt.import_tflite_model_with_code(
    "model.tflite", "gen/weights.hpp", "gen/model.hpp", "mymodel")
print(generated.plan.arena_size)
```

Then, in C++ (built with `TINYMIND_ENABLE_QUANTIZATION=1`; `FLOAT=0` and
`STD=0` work):

```cpp
#include "model.hpp"
alignas(mymodel::kModelArenaAlignment) int8_t arena[mymodel::kModelArenaSize];
mymodel::forward(input, output, arena);   // int8 NHWC in, int8 out
```

`--include-dir tinymind` makes the generated code include the library's headers
as `<tinymind/qdense.hpp>` instead of `"qdense.hpp"`.

`kModelArenaSize` does not include the stack; the ONNX importer's README
explains how to measure it, and a comment at the top of `model.hpp` names the
model's largest stack buffer.

`--train LAYER=WHAT` (repeatable; `WHAT` is `bias`, `weights` or a list of
output channels such as `0,2`) generates a trainable model, with
`--train-value-type float|double|q12.20` (any `qI.F` of 16 or 32 bits) for the deltas; from Python, pass
`trainable={...}`. The model then has `initTrainable()`, a `ModelTrainable`
that `forward()` takes first, `crossEntropyDeltas()` for a softmax output and
`backward()`, which takes one SGD step on the trained layers' int8 weights
and int32 biases (see the ONNX importer's README for the rules). On the
committed digits model, training the last convolution's biases and two of
its channels and the dense layer keeps 1,416 bytes of parameters in RAM and
1,088 bytes of float delta scratch, and the arena stays 1,536 bytes.

`--uncertainty` also writes `modelUncertainty(output, predicted)`, the
output's uncertainty score from `cpp/quncertainty.hpp` (larger is less
certain): the largest probability turned around when the model ends in a
`SOFTMAX`, the gap between the two largest outputs turned around otherwise.
An `ARG_MAX` or detection output is refused. From Python, pass
`uncertainty=True`.

`--reconstruction` is for an autoencoder, a model whose output copies its
input: it also writes `modelReconstructionError(input, output)`, the root
mean squared error between the two from `cpp/qanomaly.hpp`, an anomaly score
(larger is more anomalous). The output must have the input's shape; a
softmax, an `ARG_MAX`, detections, `--streaming` and `--weights-blob` are
refused. From Python, pass `reconstruction=True`;
`tinymind_model_codegen.reconstruction_scores()` computes the same scores
on the host.

`--adapt LAYER[,LAYER...]` (repeatable) adapts convolution and depthwise
layers at test time (`cpp/qtta.hpp`): the model then has `calibrate()`,
`initAdaptation()` and `forwardAdapted()` beside `forward()`, and
`--adapt-pixel-step N` takes the statistics from every N-th output pixel;
from Python, pass `adapt=[...]` and `adapt_pixel_step`. See the ONNX
importer's README for the method and the rules.

A convolution or pooling layer whose input dies with it may write its output
over that input, starting far enough below it that it only overwrites input
rows already read (`cpp/qoverlap.hpp`). The planner does this only where it
makes the arena smaller, and the generated header checks each such layer
with a `static_assert`. `--overlap-all` (`overlap="all"`) does the same for
depthwise and pointwise layers, running each one that overlaps in bands of
`--overlap-band-rows` output rows (`cpp/qbanded.hpp`): smaller arenas, slower
layers (the keyword-spotting DS-CNN: 11,840 bytes instead of 16,000, 19%
more cycles on the F411). `--no-overlap` (`overlap=False` from Python) keeps
every output apart from its input; see the ONNX importer's README.

`--row-stream` (`row_stream=True`) runs the first layers as one row-streamed
stage (`cpp/qrowband.hpp`): each of their output rows is computed just
before the next layer needs it, so their outputs live in windows of a few
rows and only the stage's last output exists in full. The planner picks the
stage length with the smallest arena; `--row-stream N` streams the first N
layers. TFLM's `person_detect` needs 17,664 bytes with its first twelve
layers streamed, instead of 55,296 (46,080 with `--overlap-all`); the stage
runs slower: on the F411 with SMLAD the whole model takes 13.9% more cycles
at -O3 and 5.8% more at -O2, still fewer than TFLM with CMSIS-NN
(`benchmarks/framework_comparison_f411`, `SUITE=person`). See the ONNX
importer's README.

A model with a float input and output (QUANTIZE first, DEQUANTIZE last) is
imported from the int8 tensors behind them: quantize the input with
`kModelInputScale` / `kModelInputZeroPoint` and read the output on
`kModelOutputScale` / `kModelOutputZeroPoint`.

## Per-layer hooks and running one layer at a time

`forward()` has an overload that takes a hook, an object with two members:

```cpp
struct Timing
{
    void before(std::size_t) { start = cycles(); }
    void after(std::size_t layer, const int8_t* out, std::size_t size) { took[layer] = cycles() - start; }
    uint32_t start;
    uint32_t took[mymodel::kModelLayerCount];
};
Timing timing;
mymodel::forward(input, output, arena, timing);
```

`after()` receives the layer's output, valid until a later layer reuses its
bytes; `kModelLayerNames`, `kModelLayerOutputSize`, `kModelLayerOutputScale`
and `kModelLayerOutputZeroPoint` describe it, so a hook can trace activations
as well as time layers. The plain `forward(input, output, arena)` passes
`ModelNoHook`, whose empty members compile away.

`forwardLayer(i, input, output, arena)` runs layer `i` alone; calling it for
0, 1, ..., `kModelLayerCount - 1` computes what `forward()` does, so the work
can be spread across RTOS ticks or between radio events. Leave the arena
alone between the calls, and keep the input valid until layer
`kModelInputLastReader` has run.

## Streaming

A model over a window of frames (audio, vibration, any time series) that is
rerun on every new frame recomputes every frame but the newest.
`--streaming` (`streaming=True`) generates `step()` instead of `forward()`:

```bash
python3 tinymind_import_tflite.py model.tflite --namespace mymodel --out-dir gen/
python3 tinymind_import_tflite.py model.tflite --namespace mymodel --out-dir gen/ \
    --streaming --nested-namespace stream --model-header model_stream.hpp
```

```cpp
#include "model_stream.hpp"
namespace S = mymodel::stream;
alignas(S::kModelStateAlignment) int8_t state[S::kModelStateSize];
alignas(S::kModelArenaAlignment) int8_t arena[S::kModelArenaSize];
S::reset(state);
// for every new frame of S::kModelInputSize values:
S::step(frame, output, state, arena);   // valid from frame S::kModelReceptiveFrames on
```

The time axis is the input's height, or its width when the height is 1 (as
Keras' `Conv1D` converts, with `EXPAND_DIMS`). Every layer that slides a
window of K frames along time (a convolution, a depthwise convolution, a pool,
or a mean or a dense layer over the frames that remain) must have stride 1 and
no padding along time. Such a layer then reads K frames and writes one: the
tensor it reads keeps its last K frames, in order, in the caller-owned state,
so the layer reads them as one contiguous tensor and runs the same kernel
with the same requantizer as `forward()`. Each `step()` moves every history
back one frame and appends the newest. The streamed output equals
`forward()`'s for the window that ends at that frame, bit for bit, from
frame `kModelReceptiveFrames` after `reset()` on. A layer that strides or pads
along time, a softmax over several frames, or a reshape across the time axis
is refused with `ValueError`.

The MLPerf Tiny streaming wake word model imports and streams with no
hand-written code: `forward()` needs a 1,200-byte input window and a
6,656-byte arena, while `step()` needs a 40-byte frame, a 160-byte arena and
3,960 bytes of state, and does about an eighteenth of the multiply-adds per
frame. `examples/tflite_streaming_int8` and
`benchmarks/framework_comparison_f411` (`SUITE=mlperf`) run it.

## Layout

```
apps/import_tflite/
    README.md
    Makefile                  # make test PY=<venv python>
    requirements.txt          # the tests' packages, with a tflite-micro that rounds twice
    requirements-single-rounding.txt  # the same with one that rounds once
    test_import_tflite.py     # tests against TensorFlow's schema reader and TFLM
    tflite_flatbuffer.py      # .tflite flatbuffer reader (numpy only)
    tinymind_import_tflite.py # model -> records -> weights.hpp + model.hpp
```

## Supported operators

| TFLite | tinymind |
|---|---|
| `CONV_2D` (SAME or VALID, strides; fused NONE / RELU / RELU6 / RELU_N1_TO_1) | `QConv2D`, or `QConv2DPerChannel` for per-channel weights; `QPointwiseConv2D` / `QPointwiseConv2DPerChannel` for an unpadded stride-1 1x1 kernel |
| `DEPTHWISE_CONV_2D` (depth multiplier 1) | `QDepthwiseConv2D` |
| `DEPTHWISE_CONV_2D` with a depth multiplier over a one-channel input (as `person_detect` starts) | `QConv2D` / `QConv2DPerChannel`, the plain convolution it is |
| `TRANSPOSE_CONV` (a constant or run-time-computed output shape, SAME or VALID, an optional bias) | `QConvTranspose2D`, with TFLM's padding |
| `CONV_2D` / `DEPTHWISE_CONV_2D` with dilation, groups (a filter depth that divides the input's) or a depth multiplier above 1; the `SPACE_TO_BATCH_ND` -> convolution -> `BATCH_TO_SPACE_ND` the converter writes for a Keras dilated convolution | `QConv2DGeneral` |
| `FULLY_CONNECTED` | `QDense`, or `QConv2DPerChannel` with a 1x1 kernel for per-channel weights; on a sequence or a map (a Keras `Dense` on `[1, T, C]`), a 1x1 convolution over its rows |
| `ADD` (same shapes) | `QAdd` |
| `ADD` with a constant (scalar or channel vector) or a broadcast `[1, 1, 1, C]` operand | `QAddBroadcast` |
| `MUL`: element-wise, by a constant scalar (Keras' `hard_sigmoid`), or by a `[1, 1, 1, C]` channel vector (a squeeze-excite gate) | `QMulBroadcast` |
| `SUB`: element-wise, by a constant (scalar, channel vector or one value for each of the map's), or of a map from such a constant or from a `[1, 1, 1, C]` vector (fused NONE / RELU / RELU6) | `QSubBroadcast` (`Reversed` when the broadcast or constant operand is the minuend): `ADD`'s parameters with the rescaled inputs subtracted |
| `MAXIMUM`, `MINIMUM`: element-wise, or by a constant as for `SUB`; every operand on the output's grid | `QMinMaxBroadcast` on the stored values |
| `LEAKY_RELU` (any slope, negative included) | a 256-entry table of TFLM's results |
| `DEQUANTIZE` -> `ELU` -> `QUANTIZE`, as TFLiteConverter writes an ELU (it has no quantized form of it) | one 256-entry table of what TFLM computes for the three, so no float runs on the target. Refused if another operator reads either float tensor |
| `TFLM_DECODE` (TFLite Micro's LUT compression) | decoded on the host; compressed weights run palettized at the same width (see [Compressed models](#compressed-models-tflm_decode)) |
| `PRELU` with an int8 slope per channel, per element or for the whole tensor | `QPRelu` |
| `PAD`, `PADV2` (a constant pad value) over H, W and the channels | `QPad2D` with channel pads, filling with the zero point (or `PADV2`'s value) |
| `RESIZE_NEAREST_NEIGHBOR` (any sizes; `align_corners`, `half_pixel_centers`) | `QResizeNearest2D` with index tables the importer computes in float32, as TFLM does: float32 rounds the scale below the exact quotient for some sizes (26 rows to 22 maps output row 11 to input row 12), so the tables reproduce TFLM's choice rather than the exact one |
| `RESIZE_BILINEAR` (any sizes; `align_corners` or `half_pixel_centers`) | `QResizeBilinear2D`, TFLM's integer kernel (Q10 coordinates, the Q20 sum rounded half away from zero); a size for which that kernel reads past the input (for one input row, an output of 55, 58, 62 or some larger number of rows) is refused |
| `SPLIT`, `SPLIT_V` along any axis; outputs on the input's grid | one `QSlice` per output |
| `TRANSPOSE` of up to five dimensions, if at most four remain once the size-1 dimensions are dropped and the dimensions that stay together are merged | `QTranspose` (four dimensions, a permutation as template parameters) |
| `BATCH_MATMUL` of two activations, or of an activation by a constant right operand (TFLiteConverter writes a single constant matrix as `FULLY_CONNECTED`; a constant with a batch dimension stays `BATCH_MATMUL`); `adj_x`, `adj_y`; batch dimensions that each operand has all of or none of | `QBatchMatMul`: the exact int32 sum and one `Requantizer`, as TFLM computes it |
| `UNIDIRECTIONAL_SEQUENCE_LSTM`: int8 input, hidden state and output, per-tensor int8 weights, an int16 cell state on a power-of-two scale, the TANH cell activation, an optional cell clip, a batch of one sequence (time-major or not) | `QLSTMSequence`: TFLM's integer LSTM (gates in Q3.12 through TFLM's int16 sigmoid and tanh, the cell state in int16), every step's hidden state as the output |
| `SVDF`: int8 input and output, per-tensor int8 feature weights, int8 or int16 time weights and state, an int32 bias, a batch of one frame | `QSVDF`: TFLM's integer kernel, one frame per call, the state kept between calls in the generated `ModelState` |
| `STRIDED_SLICE` (strides of 1) and `SLICE` along one axis, on one grid; a Keras `LSTM` without `return_sequences` reads its last step this way | `QSlice` |
| `REDUCE_MAX` over a contiguous run of axes (Keras' `GlobalMaxPooling2D`, or the channels) | `QReduceMax` |
| `ARG_MAX` over one axis of at most 128 values, int32 or int64 indices (the model's output) | `QArgMax`, the lowest index among equal maxima; the indices are written to the int8 output, on the grid scale 1, zero point 0 |
| `CONCATENATION` along the channel axis, or along an axis with only 1s before it (SSD's `[1, anchors, 4]` heads joined along the anchors); inputs on the output's grid, as TFLM requires | one `QConcatSlice` per input |
| `TFLite_Detection_PostProcess` (custom; the model's last operator, after a `DEQUANTIZE` of each int8 head) | `QDetectionPostProcess`: box decoding and fast or regular non-maximum suppression into a `ModelDetections` (see below) |
| `HARD_SWISH` | a 256-entry table of TFLM's int16 fixed-point results |
| `GELU` (exact or `approximate`) | a 256-entry table from `buildQGeluLUT`'s Python mirror: the table TensorFlow Lite's int8 GELU kernel builds. TFLM has no GELU kernel, so these models are checked against TensorFlow Lite's reference kernels |
| `MAX_POOL_2D`, `AVERAGE_POOL_2D` (`VALID` or `SAME`) | `QMaxPool2D`, with a table after it for a fused activation that clamps; `QAvgPool2D` / `QGlobalAvgPool2D`; a padded window covers its input taps only, and an average divides by their count, as TFLM's do |
| `MEAN` over H and W (Keras' `GlobalAveragePooling2D`), or over other neighboring axes with only 1s before them (`GlobalAveragePooling1D`) | a window sum through one `Requantizer`, as TFLM computes it; past 8,421,504 positions (65,536 at 16x8), where TFLM's 32-bit sum can overflow, the sum and the `Requantizer` are 64-bit |
| `SOFTMAX` (the model's output), over the last axis | `QSoftmaxFixedPoint1D`, one row per position of the other axes: a `[1, H, W, C]` map (a FOMO model's per-cell class scores) is H x W rows; `--fomo N` also writes `ModelFomoDecoder` (`cpp/qfomo.hpp`) for that grid |
| `LOGISTIC`, `TANH` | 256-entry tables of TFLM's fixed-point results |
| `RELU` | `qrelu` when input and output share a grid, otherwise a 256-entry table |
| `RELU6` | a 256-entry table of TensorFlow Lite's results. TFLM's kernel clamps without rescaling, so it is wrong when the grids differ; the two agree when they do not |
| `TILE` along one axis, if the axis has size 1 or only 1s before it (the converter writes Keras' `UpSampling2D` and `UpSampling1D` with it) | `QResizeNearest2D`. TFLM has no TILE kernel |
| `RESHAPE`, `SQUEEZE`, `EXPAND_DIMS` between sizes fixed in the model | no layer |
| `QUANTIZE` / `DEQUANTIZE` at the model's input / output | dropped (see above) |
| `SHAPE` / `STRIDED_SLICE` / `PACK` feeding a `RESHAPE`'s shape | ignored (Keras' `Flatten` computes its shape at run time) |

TFLite flattens in NHWC order, as tinymind does, so a dense layer after a
convolution needs no column permutation.

A weight layer sums in `int32_t`, as TFLM's does. The importer bounds that sum
from the layer's own weights, zero point and bias, and refuses a layer whose
sum some input could overflow (about 66,000 inputs of full-scale weights).

Three values can leave their type in a model the importer accepts. TFLM's
wrap, which gives a wrong output; tinymind takes the nearest value that fits,
so **there its output differs from TFLM's**. Everywhere else the two are
bit-exact, and the importer warns about a model that can get there:

- The sum of a 16x8 layer with `int32_t` biases, from 517 inputs of full-scale
  weights. tinymind forms it exactly, bias included, and limits it to
  `int32_t`. Ordinary inputs stay within it.
- The time sum of an `SVDF` with an int16 state, which three full-scale frames
  of history can take past `int32_t`. It is handled the same way.
- A history value of an `SVDF` with an int8 state whose zero point is not 0:
  the value is limited to int8 before the zero point is added, and TFLM stores
  -50 - 128 as 78. tinymind stores -128. This happens in ordinary models, and
  the stored value stays in the history for the layer's whole memory.

TFLiteConverter fuses an LSTM into `UNIDIRECTIONAL_SEQUENCE_LSTM` only when it
comes from Keras 2 (the `tf_keras` package, with a fixed batch size of 1): a
Keras 3 `LSTM` converts to a `WHILE` loop, whose int8 calibration crashes in
TensorFlow 2.21. An LSTM with peephole connections, a projection, layer
normalization or no input gate (CIFG) is refused, as is a cell scale that is
not a power of two, which TFLM requires too. `QLSTMSequence::forward()`
starts each call from TFLM's initial state (hidden state at its zero point,
cell state 0), which is what a fresh TFLM interpreter computes; `step()`
advances caller-owned state one time step. A gate's sum of
products and bias that leaves `int32_t` is limited to it, where TFLM's wraps;
only a bias close to 2^31 can cause that.

TensorFlow has no SVDF layer, so an `SVDF` comes from a hand-built or
third-party model, such as the keyword-spotting models TFLM benchmarks with.
TFLM keeps its state in a variable tensor from one `Invoke()` to the next,
each call consuming one frame; the generated model does the same with a
`ModelState` the caller owns: `forward()` takes it after the output, and
`reset(state)` writes TFLM's initial state (the zero point in an int8 state,
0 in an int16 one) and must be called before the first frame. A stored
value that leaves [-128, 127] is limited to it, where TFLM's wraps (see
above). TFLM's int8 kernel ignores a fused activation, and so does the generated code. An
SVDF without a bias (which TFLM refuses), with a float (hybrid) input or with
per-channel feature weights is refused, and a model with an SVDF cannot be
generated with `activation_bits=16`, streaming, `--train` or a detection head.

The importer follows the TFLM of tflite-micro #3274 (October 2026) and
later, which computes the rescales of `SVDF`, `LEAKY_RELU` and the LSTM's
gates in double from the float32 scales. A TFLM built before that change took
them in float32, so its output can differ from the generated model's by one
step on an occasional input.

A Keras dilated convolution is the one place where tinymind and TFLM part:
the converter writes it as `SPACE_TO_BATCH_ND` -> convolution ->
`BATCH_TO_SPACE_ND` and declares a batch of 1 on the blocked tensors, where
the real batch is the block's area. TensorFlow Lite resizes the tensors at run
time and computes the dilated convolution; TFLM allocates the declared shapes
and convolves only one of the blocks, so most of its outputs are wrong.
tinymind folds the three operators into one dilated convolution and matches
TensorFlow Lite's reference kernels bit for bit.

## Detection models

An SSD-style detector converted to int8 ends in TensorFlow Lite's
`TFLite_Detection_PostProcess` custom operator: its two int8 heads (box
encodings `[1, anchors, 4]` and class scores `[1, anchors, classes]`) are
dequantized, decoded against constant float anchors and suppressed, and the
model writes four float outputs. The importer reads the operator's flexbuffer
options (`tflite_flatbuffer.read_flexbuffer_map`, numpy-free), drops the two
`DEQUANTIZE`s, and ends the records with a `DetectionPostProcess` record; the
code generator runs it as `cpp/qdetection.hpp`'s `QDetectionPostProcess` on
the int8 heads, which computes TFLite Micro's detections bit for bit:

```cpp
alignas(model::kModelArenaAlignment) static int8_t arena[model::kModelArenaSize];
model::ModelDetections detections;          // tinymind::QDetections<kModelMaxDetections>
model::forward(input, detections, arena);
for (std::size_t k = 0; k < detections.count; ++k)
{
    // detections.boxes[k] (ymin, xmin, ymax, xmax), classes[k], scores[k]
}
```

The anchors and the `0.5 * exp(h / h_scale)` tables are constants in
`model.hpp`, and the post-processing step's working memory (29 bytes per
anchor) is planned into the arena, where it reuses the trunk's dead
activations. The importer refuses `max_classes_per_detection` above 1 in the
fast form (TFLite Micro writes the second class at the wrong output offset),
an IoU threshold outside (0, 1], non-constant or non-float anchors, and an
anchor that some int8 encoding could decode to an empty box (TFLite Micro
fails the operator on one; the importer proves on the host that none can, so
the generated code does not check). A detection model excludes
`activation_bits=16`, `streaming` and `weights_blob`.

## 16x8 models

A model converted with TFLite's 16x8 scheme
(`EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8`: int16
activations with zero point 0, int8 weights, int64 biases) is imported as
such, and `model.hpp` runs it on int16 activations, bit-exact with TFLM:

| TFLite (int16) | tinymind |
|---|---|
| `CONV_2D`, `DEPTHWISE_CONV_2D` (depth multiplier 1), `FULLY_CONNECTED` | the int8 layers with `int16_t` activations, an `int64_t` accumulator and `Requantizer<int64_t, int16_t>` (TFLite's 64-bit `MultiplyByQuantizedMultiplier`) |
| the same with int32 biases (the converter's `_experimental_full_integer_quantization_bias_type = tf.int32`) | an `int32_t` accumulator and `Requantizer<int32_t, int16_t>`, as TFLM accumulates them; refused for `DEPTHWISE_CONV_2D`, whose TFLM kernel reads its bias as int64 whatever its type |
| `ADD` (same shapes) | `QAdd<int16_t, ...>` with TFLM's int16 parameters (left shift 15) |
| `MAX_POOL_2D`, `AVERAGE_POOL_2D` (`VALID` or `SAME`), `MEAN` over H and W | as for int8, on `int16_t` |
| `LOGISTIC`, `TANH` (output scale 2^-15) | `qSigmoidInt16` / `qTanhInt16`: TFLM's own int16 kernels, a 256-entry sigmoid table interpolated on a rescaled input |
| `SOFTMAX` (the model's output; output scale 2^-15) | `QSoftmaxInt16<Rows, N, QSoftmaxInt16MicroTables>`, a row per position as for int8: TFLM builds its reciprocal table in float, which puts two of its 513 entries one step from TensorFlow Lite's |
| `RELU`, reshapes, `QUANTIZE` / `DEQUANTIZE` at a float boundary | as for int8 |

The weights header holds the int64 (or int32) biases, and `model.hpp` takes
`int16_t` input, output and arena. A 16x8 model's other operators are refused
by name (`MUL`, `SUB`, `MAXIMUM`, `MINIMUM`, `LEAKY_RELU`, `PRELU`, `PAD`, `RESIZE_NEAREST_NEIGHBOR`, `RESIZE_BILINEAR`, `SPLIT`, `SPLIT_V`, `TRANSPOSE`, `BATCH_MATMUL`, `UNIDIRECTIONAL_SEQUENCE_LSTM`, `SVDF`, `STRIDED_SLICE`, `SLICE`, `REDUCE_MAX`, `ARG_MAX`, `CONCATENATION`, `HARD_SWISH`, `GELU`, `TRANSPOSE_CONV`, `TFLite_Detection_PostProcess`, `TILE`, `RELU6`, a `RELU` that changes the grid, a dense layer on a sequence, a clamped max pool, a broadcast
or constant `ADD`, a dilated or grouped convolution, a depth multiplier above
1), as are a model that mixes int8 and int16 activations and the code
generator's int8-only options (`int4_dense`, `int4_conv`, `palette_bits`,
`weights_blob`, `streaming`). This differs from the ONNX code generator's
`activation_bits=16`, which widens an int8 model's grids: here the grids,
clamps and biases are the converter's.

## Compressed models (TFLM_DECODE)

TFLite Micro's compression tool (`tflite_micro.compression.compress`) stores
a constant tensor as packed indices into value tables, with a `TFLM_DECODE`
operator that rebuilds the tensor in the arena before the layer that reads
it. Of its three methods only the LUT one is implemented in the tool; its
Huffman and pruning compressors are stubs. The importer reads the LUT
method:

  * Each `TFLM_DECODE` output is decoded on the host, as TFLM's
    `DecodeStateLut` decodes it (a big-endian stream of 1- to 7-bit
    indices, a value table per channel or one per tensor, in the tensor's
    own type), so every compressed constant, biases included, is the
    tensor TFLM computes with.
  * A `CONV_2D`, `DEPTHWISE_CONV_2D` or `FULLY_CONNECTED` whose weights
    were compressed runs palettized (`cpp/qpalette.hpp`) with the tool's
    index width, one table per output channel or one per layer as the tool
    wrote them. `qpalette.hpp` uses TFLite Micro's LUT layout, so the
    generated weights take the same bytes as TFLM's compressed tensors
    (index bytes plus value tables), and each layer decodes its weights on
    the stack as it reads them, where TFLM decodes the whole tensor into
    its arena.
  * `--decode-luts` (`lut_palettes=False`) stores the decoded weights as
    plain int8 instead. A palettized convolution decodes one filter at a
    time and reads its whole input for each, so it never writes over its
    input; when the arena matters more than flash, the plain weights let
    the planner overlap those convolutions again.

On MLPerf Tiny's ResNet-8 with every weight tensor clustered to 16 values
per output channel and compressed by TFLM's tool at 4 bits (bit-exact with
TFLM running the compressed model either way):

| | Weight bytes | Arena |
|---|---:|---:|
| Plain int8 (the uncompressed model) | 77,360 | 33,792 |
| Compressed, palettized (default) | 44,056 | 49,152 |
| Compressed, `--decode-luts` | 77,360 | 33,792 |

TFLM's own arena grows from 55,984 to 62,160 bytes for the compressed
model, the decoded weights' buffer. On the keyword-spotting DS-CNN, whose
layers have 64 channels of few weights each, 4-bit tables take the weights
only from 22,016 to 18,448 bytes, and at 5 bits they outgrow the int8
weights.

Every size of the input but the batch's must be fixed. The converter writes a
free size as 1 and marks it only in the tensor's shape signature; a model with
one is refused. Convert it with a fixed input shape.

Two layouts are refused, because TFLite Micro's kernel reads them
otherwise than the tool wrote them: the kernel ignores the table axis in
the metadata and takes one table per quantization scale along the
quantized dimension, so one table on a per-channel tensor, or tables along
another axis than the quantized dimension (the tool allows the last axis of
a `CONV_2D`'s weights), make TFLM run other weights than were encoded. The
Huffman and pruning decode types, and any custom one, are refused by name.

The tool also merges the operator codes of a model whose converter wrote
only `deprecated_builtin_code` (the MLPerf Tiny reference models): every
operator of the compressed model then reads as `SOFTMAX`, in TFLM as here.
Set each `builtin_code` before compressing such a model (the tests'
`builtin_opcodes()` does).

## Audio front end

`tinymind_import_frontend.py` imports the other half of TFLite Micro's
micro_speech example: its audio preprocessor model, a graph of the signal
library's operators that turns 30 ms of 16 kHz audio into one row of 40
features. The result is a header for `QMicroFrontend` (`cpp/qmicrofrontend.hpp`):

```bash
.venv/bin/python tinymind_import_frontend.py audio_preprocessor_int8.tflite \
    --namespace micro_speech_frontend --out frontend.hpp
```

```cpp
#include "frontend.hpp"

static micro_speech_frontend::Frontend frontend;   // work buffers and the noise estimate
frontend.init(micro_speech_frontend::kFrontendConfig);
int8_t features[micro_speech_frontend::kFrontendChannels];
frontend.process(frame, features);                 // one 480-sample frame per call
```

`examples/tflite_micro_speech_int8` runs this front end with micro_speech's
imported keyword model, on TFLite Micro's recordings and on a stream of
them, against TFLite Micro's features and scores.

The chain it accepts is the one TFLite Micro's `audio_preprocessor.py`
builds: `SignalWindow`, an optional `RESHAPE`, `SignalFftAutoScale`,
`SignalRfft` (int16), `SignalEnergy`, the `CAST` / `STRIDED_SLICE` /
`CONCATENATION` / `CAST` that zeroes the bins outside the energy range,
`SignalFilterBank`, `SignalFilterBankSquareRoot`,
`SignalFilterBankSpectralSubtraction`, `SignalPCAN`, `SignalFilterBankLog`,
and either nothing more (int16 output, `processLog()`) or the integer
mapping to int8 (`CAST`, `MUL`, `ADD`, `DIV`, `ADD`, `MINIMUM`, `MAXIMUM`,
`CAST`; `process()`). The window, filter bank and PCAN gain tables are
copied out of the model, the parameters out of the operators' options, and
the FFT twiddles are kissfft's (`floor(0.5 + 32767 cos)`, as TFLM computes
them when it starts). Anything else is refused, naming the operator: another
operator order, a float FFT, an energy range the zeroing does not match, or
a filter bank channel that reads bins TFLM's `SignalEnergy` leaves
unwritten when the graph does not zero them.

The front end's output equals TFLite Micro's for every frame, and the noise
estimate it carries from frame to frame equals TFLM's state: call `reset()`
where TFLM's interpreter would be reset. `make test-frontend` checks this
(next section).

## A fixed batch size

A Keras model converted with its batch size left open can compute shapes at
run time (`UpSampling2D`, a `Reshape` with a free size, a dense layer on a
sequence). The file then states -1 for those sizes, and the numbers beside them
are only the converter's guess, so the importer refuses the model. Give the
model a batch size of 1, which fixes every size. For a model that is already
trained:

```python
x = tf.keras.Input(batch_shape=(1, *model.input_shape[1:]))
converter = tf.lite.TFLiteConverter.from_keras_model(tf.keras.Model(x, model(x)))
```

A new model can say so itself: `tf.keras.Input(shape, batch_size=1)`.

## Refusals

Anything else raises `ValueError` naming the operator and the reason; a layer
is never skipped. Refused: sizes known only at run time (see above), uint8
tensors, a weight zero point other than 0, an `ADD` or `MUL` broadcast other than a scalar or a last-axis vector, a softmax that is not the model's output, a
`QUANTIZE` between two layers (but around an `ELU`), models with more than one subgraph or input,
or more than one output (but for a detection model's four), and every
operator not in the table.

`int4_dense` / `int4_conv` (`--int4-dense`, `--int4-conv`) requantize those
layers' weights to packed int4 as for an ONNX model; the result then no
longer matches TFLM bit for bit. `palette_bits` / `palette_per_channel`
(`--palette-bits N`, `--palette-per-tensor`) store the weight layers as
palettized int8 (`cpp/qpalette.hpp`), in the layout of TFLite Micro's own
LUT compression: the model still matches TFLM bit for bit when every output
channel already takes at most 2^N distinct codes (a weight-clustered
model), and each channel's codes are clustered by 1-D k-means first when it
does not. `weights_blob` (`--weights-blob`, writing `--blob`, `weights.bin` by
default) generates code that binds every trained value from a weight blob at
run time (`cpp/qweightblob.hpp`), for weights updated after the firmware
ships; `--blob-for HASH` writes only the blob of a retrained model for code
whose `kModelLayoutHash` is `HASH`, and refuses a model of another
architecture. `--model-version` sets the version in the blob's header.
An int8 TFLite model cannot be widened with `activation_bits=16`; convert it
as a 16x8 model instead.

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make test PY=.venv/bin/python
make test-random PY=.venv/bin/python COUNT=300
```

A nightly CI job (`.github/workflows/importers-nightly.yml`) runs both, with
each of the two `tflite-micro` versions.

Random models (`make test-random`, `random_models.py`): each seed is a small
random Keras model, converted, imported, compiled and run on random inputs.
Its outputs must equal one of TensorFlow Lite's reference kernels, TensorFlow
Lite's optimized kernels and TFLite Micro exactly. Three references are needed
because they differ from one another: TensorFlow Lite's reference kernels round
a dense layer once and the optimized ones twice, and TFLite Micro lacks some
operators. Where TFLite Micro cannot run the model or computes it wrongly
(`TILE`, `GELU`, `RELU6`), TensorFlow Lite may round a layer differently from
tinymind, and later layers can add to that. There the double-rounding build is
compared, and its outputs may be 2.5 steps from the closest reference on
average, or a tenth of them more than one step; a wrong order, size or constant
gives more.
A model the
importer refuses passes, and the reasons are counted. `SEED=N COUNT=1` repeats
one model.

Front end (`make test-frontend PY=.venv/bin/python`, `test_import_frontend.py`):

  * Preprocessor models are built operator by operator and run on streams
    of silence, noise at every level, tones, full-scale and -32768 frames
    (which trip TFLM's largest-magnitude search) and random frames, with
    resets mid-stream; every feature of every frame must equal TFLM's
    interpreter's. The models cover micro_speech's configuration (512-point
    FFT, radix-4 stages only), a 256-point FFT whose last stage is radix 2
    with int16 output and the noise estimate clamped, 64- and 1024-point
    FFTs with windows above 1.0 and random gain tables, and channels that
    read the zeroed bins outside the energy range. With `TINYMIND_TFLM_DIR`
    set to a TFLite Micro checkout, micro_speech's own
    `audio_preprocessor_int8.tflite` is run on its four recordings too.
  * Seventeen planted defects in `cpp/qmicrofrontend.hpp` (FFT rounding,
    butterfly direction and twiddles, int16 wrap-around, the -32768
    search, smoothing order, clamping, square root rounding and shortcut,
    PCAN, log rounding, unzeroed bins, the int8 mapping, reset and the
    most-significant-bit of 0) each fail it; a change to the log table is
    caught by the C++ suite's check of the table against its formula.
  * The importer refuses an energy range the zeroing does not match,
    unwritten bins, and an operator outside the chain.

TFLite importer (`make test`):

  * The flatbuffer reader returns what TensorFlow's generated schema reader
    returns, field by field, for every tensor and operator.
  * The LOGISTIC and TANH tables equal TFLM's output for all 256 inputs at 7
    calibrations each, and the MEAN requantizer equals TFLM's output on six
    shapes at two calibrations each.
  * Keras models covering every operator above are converted, imported,
    generated, compiled freestanding with `-Werror` and run on random int8
    inputs (48 per model, half uniform and half on the calibration's spread);
    every output must equal TFLM's. Their weights and biases are
    randomized first, because the converter drops an untrained layer's zero
    bias. A hand-narrowed clamp checks that the fused-activation clamp is
    emitted.
  * `--train` on the committed digits model generates a trainable model
    that compiles with `-Werror` and, after 30 float steps toward one
    class on one input, raises that class's output from -128 to 127; bad
    `--train` items are refused. (The exact comparison with PyTorch's
    autograd runs in `apps/import_onnx`, which parses the same model.)
  * `--adapt` on the committed digits model, with its three convolutions
    and its depthwise layer adapted, compiles with `-Werror`; `calibrate()`
    and a frame adapted against its own statistics both give exactly
    `forward()`'s outputs; a dense layer and `--streaming` are refused.
  * When the MLPerf Tiny reference models are present (`make mlperf-models`
    in `benchmarks/framework_comparison_f411`, or a directory in
    `TINYMIND_MLPERF_TFLITE_DIR`), the keyword-spotting DS-CNN and ResNet-8
    are imported with no hand-written code and must match TFLM on every
    output. They do: the DS-CNN in a 16,000-byte arena (72,076 bytes with one
    buffer per output), ResNet-8 in 33,792 (114,764), its convolutions
    writing over inputs that die with them (49,152 with `--no-overlap`).
    With `--overlap-all` the DS-CNN matches as well, in 11,840 bytes.
    The streaming wake word model must match as well, both as `forward()`
    and streamed one frame at a time.
  * A chain whose convolution, average pool and max pool each have one
    output row compiles and matches TFLM with overlap on: each starts a
    whole output row below its input. The planner once placed such a layer
    at no displacement, and the generated header failed its own
    `static_assert`.
  * Uncertainty scores: with `uncertainty=True`, `modelUncertainty()` on a
    softmax model, a logit model and both as 16x8 equals the score computed
    from TFLM's outputs by its definition, with the predicted class, and an
    `ARG_MAX` output is refused. The tests were shown to fail with the margin
    used after a softmax, one output left out of the score, and the refusal
    removed.
  * Reconstruction errors: with `reconstruction=True`,
    `modelReconstructionError()` on a dense autoencoder, a convolutional one
    with 3-channel maps and the dense one as 16x8 equals the error computed
    in float from TFLM's outputs and the tensors' grids, to the rounding the
    header documents, and equals the Python mirror exactly; outputs of
    another size or shape, a softmax, an `ARG_MAX` and a weight blob are
    refused.
  * LUT compression: Keras models with their weights clustered and
    compressed by TFLite Micro's own tool (4-bit tables per channel with the
    biases compressed too; 2-, 3- and 7-bit tables per tensor on per-tensor
    models) are imported and must match TFLM running the compressed model on
    every output, with every weight layer palettized at the tool's width and
    the generated weight bytes equal to TFLM's compressed bytes;
    `--decode-luts` and `weights_blob` keep plain int8 weights and match as
    well. The decoder is checked against the tool's own packing for every
    index width, int8 / int16 / int32 values, short tables and tables along
    the first and last axes, and malformed metadata and the layouts TFLM
    reads otherwise are refused. With the MLPerf models present, ResNet-8
    compressed at 4 bits pins the table above. The tests were shown to fail
    with the indices read little-endian, the channel taken along the first
    axis, the index width not passed on, per-channel tables ignored, and the
    layout check removed.
  * The half-pixel nearest resize goes to a fractional size (12 x 10 to
    23 x 17): doubling exactly, its indices equal those without the flag, so
    a kernel that ignored the flag would pass. Dropping the flag makes 229
    of 240 outputs differ from TFLM.
  * Every model driver also runs the model one `forwardLayer()` at a time
    over fresh garbage, overwriting the input after `kModelInputLastReader`,
    and requires the same output; and it checks that the hook is called once
    per layer, in order, with the layer's output size.
  * Streaming: three Keras models are streamed frame by frame and every
    output must equal `forward()`'s over the window ending there and TFLM's:
    time along the height with a tensor read by windows of 3 and 5 frames, a
    residual add, max and average pools, a mean and a dense layer over time;
    Keras `Conv1D` layers (time along the width); and a sequence-to-sequence
    model whose output depends on only 5 of its 20 frames, checked from the
    5th frame on. Each sequence runs twice with different bytes in the state
    before `reset()`, and the outputs, warm-up included, must be the same.
  * SAME pooling: a model with 3x3 / 2 and 2x2 max pools and 3x3 / 1 and 2x3
    average pools, all SAME over odd sizes, so every split and every border
    divisor occurs, is bit-exact with TFLM, and so is its weight-blob build;
    swapping the SAME split fails it.
  * A MobileNetV3 block with a YOLO-style concatenation: `HARD_SWISH`, a
    squeeze-excite gate (`MEAN` keeping dims, 1x1 convolutions, `hard_sigmoid`
    lowered to a clamped convolution and a `MUL` by a constant, a broadcast
    `MUL`), an element-wise `MUL` and a three-way `CONCATENATION`, bit-exact
    with TFLM in its `constexpr` and weight-blob builds (swapping the `MUL`
    zero points fails it). `HARD_SWISH`'s table equals TFLM's output for every
    input at seven input ranges, which take both of its shift branches
    (rounding where TFLM truncates fails it).
  * Detection: two SSD-style detectors (a two-head Keras model with the
    `TFLite_Detection_PostProcess` operator, `DEQUANTIZE`s and float anchors
    grafted on): one feature map with a background column and fast NMS (288
    anchors), and two feature maps joined along the anchor axis with no
    background column, regular NMS, a per-class limit and unequal y / x and
    h / w scales (360 anchors). For 24 inputs each, every count, box, class
    and score from `forward()` and from `forwardLayer()` over every layer
    equals TFLite Micro's; the counts run from 15 to 100. Moving the score
    threshold by one step, building the w table from h_scale, swapping
    y_scale and x_scale, placing the scratch over a head or reversing the
    concatenation fails it. `max_classes_per_detection` 2, an IoU threshold
    of 0 and a zero-height anchor are refused. `read_flexbuffer_map` equals
    the flatbuffers package's decoder on 300 random maps.
  * ELU: an EEGNet with its two ELUs, also as a weight blob, and a streaming
    model with ELUs, bit-exact with TFLM. The importer's table equals TFLM's
    for every int8 input at seven calibrated grids and 201 patched ones.
  * GELU: an exact GELU after a convolution and a tanh-approximate one after
    a dense layer, bit-exact with TensorFlow Lite's reference kernels in the
    `constexpr` and weight-blob builds (TFLM refuses the model: it has no
    GELU kernel). The importer's table equals TensorFlow Lite's for every
    int8 input, in both forms, at the grids the converter calibrates for
    seven input ranges and at 100 random scale pairs per form written into
    the converted model.
  * A broadcast `ADD` (a map plus its own pooled `[1, 1, 1, C]` vector, the
    vector first) and an `ADD` of a constant scalar with a fused ReLU, bit-exact
    with TFLM.
  * A dilated convolution (SAME, through `SPACE_TO_BATCH_ND`), a dilated
    depthwise one (dilations 2 and 3), a grouped one and a depthwise one with
    depth multiplier 2, bit-exact with TensorFlow Lite's reference kernels in
    the `constexpr` and weight-blob builds; the grouped and depth-multiplier
    ones alone bit-exact with TFLM too. Reading every group's input from the
    first group's channels fails it.
  * A depthwise convolution with depth multiplier 6 over a one-channel input,
    imported as a plain convolution, bit-exact with TFLM, and refused in a
    16x8 model. TFLM's `person_detect` (a MobileNet v1 over 96x96 grey
    images, whose first depthwise layer has depth multiplier 8 over one
    channel) is bit-exact with TFLM in a 55,296-byte arena (46,080 with
    `--overlap-all`, 17,664 with `--row-stream`, which streams its first
    twelve layers through windows of three rows and one) when a TensorFlow
    Lite Micro tree is present (`TINYMIND_TFLM_DIR`).
  * Transposed convolutions (`Conv2DTranspose`: SAME 3x3 at stride 2 with a
    fused ReLU, VALID 2x2 at stride 2, VALID 3x3 at strides 1 and 2),
    bit-exact with TFLM in the `constexpr` and weight-blob builds. Shifting
    the output-to-input mapping by one row fails it.
  * SVDF: five hand-built models (an int16 state; int8 states at zero points
    -50 and 40; rank 3 with a memory of 10; two SVDFs with different state
    types between dense layers) are streamed 30 frames through TFLM's
    interpreter and through the generated model, in the `constexpr` and
    weight-blob builds; every output must equal TFLM's, except where a value
    of TFLM's wraps. Those come from a Python kernel that must equal TFLM
    when it wraps as TFLM does, and the generated model when it takes the
    nearest value instead. After `reset()` the first frame must give the
    first output again. When
    TFLM's source tree is present (`TINYMIND_TFLM_DIR`, by default
    `../mcu-nn-bench/tflite-micro` beside the repository), its two keyword
    benchmark models, cut at five points, are held to the same (TFLM's sums
    wrap in them on random frames). A bias chosen
    so that the double and float32 output rescales give different outputs
    shows that TFLM uses the double one. Wrapping the int8 state instead of
    limiting it, or taking the rescales in float32, fails them; the SVDFs
    TFLM or the generator refuses are refused.
  * Double-precision rescales: for `LEAKY_RELU`, scale pairs where the
    double and float32 multipliers give different tables (one on the
    identity side, one on the alpha side, for a negative and a positive
    slope) are written into the model, and TFLM's output for every int8
    input equals the importer's table and not the float32 one. For the LSTM,
    a 32-unit LSTM whose whole output sequence is the model's output is
    built with the importer's multipliers and with float32 ones and run on
    10,000 inputs; on every input where the two builds differ, TFLM agrees
    with the importer's. Taking either op's rescales in float32 fails them.
  * Refusals: an unsupported op raises `ValueError`, and so do a stride or
    padding along time, a single-frame input and a model that starts with a
    dense layer when streaming.
  * 16x8: the residual CNN, the sigmoid model with `MEAN`, the tanh MLP with
    float I/O, the average-pool model and the SAME-pooling model, converted
    as 16x8, match TFLM on every output for 32 int16 inputs each (half
    uniform over int16), and two of them do with int32 biases; the fused ReLU
    clamps at the int16 zero point, and a hand-narrowed clamp is emitted. The
    Python mirror of `qSigmoidInt16` / `qTanhInt16` equals TFLM for every
    int16 input at a general and a power-of-two input scale each. Softmax
    rows on which TFLM and TensorFlow Lite disagree (their reciprocal tables
    differ in two entries) come out as TFLM's. The int16 depthwise
    convolution with an int32 bias, `MUL`, `CONCATENATION`, `GELU`, dilated, grouped
    and transposed convolutions are refused, and so are the int8-only
    generator options. Planting a full-range clamp, a wrong `MEAN` shift or
    TensorFlow Lite's softmax tables fails them.

The tests were shown to fail on planted defects: a wrong depthwise weight
transpose, a swapped SAME padding split in either axis, a logistic table one
step off, and a MEAN shift off by one; and, for streaming and stepping, an
input or layer history slid by the wrong amount or not at all, a wrong
window offset into a history, a receptive field one frame short, a reset
that skips a history, a history one frame short, a wrong size passed to the
hook, and a wrong last reader of the input. One plant passed: computing the
requantizer multiplier from a float product of the scales instead of TFLM's
double product changes the result too rarely for these inputs to show it.

`examples/tflite_digits_int8` runs a model this importer generated in CI, and
`examples/tflite_streaming_int8` a streaming one.
