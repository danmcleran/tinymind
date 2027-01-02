# tinymind_import_onnx (ONNX -> tinymind int8)

Phase 15 importer for ONNX models quantized by ONNX Runtime's
`onnxruntime.quantization.quantize_static(...)`. It reads both of ONNX
Runtime's output formats -- QDQ (the default) and QOperator -- and emits a
tinymind-format `weights.hpp` for tinymind's int8 layers:

  * int8 symmetric weights (zero point 0), per tensor or per output channel
  * int32 biases at scale `input_scale * weight_scale`
  * per-tensor `(scale, zero_point)` for every activation tensor
  * the Requantizer `(multiplier, shift)` for every weight layer, so the
    deployable build needs no float at start-up

## Will my model import?

| Your model | |
|---|---|
| int8 from `quantize_static`, with `QuantType.QInt8` for activations and weights | yes |
| A float model, a dynamically quantized one, or uint8 activations | no: quantize it statically to int8 first |
| Two-dimensional convolutions over `[N, C, H, W]`, fully connected layers | yes |
| One-dimensional convolutions over `[N, C, L]` (PyTorch's `Conv1d`, `MaxPool1d`, `AvgPool1d`) | yes, as maps of height 1 |
| `Conv3d`, `LSTM`, `GRU` | no |
| `BatchNorm` | yes, once it is folded into its convolution, as torch's exporter does in evaluation mode |
| Residual adds, concatenations, squeeze-and-excite gates | yes |
| More than one input, or more than one output | no |
| An input whose height, width or length is not fixed | no: fix it first, see below |

Every refusal is a `ValueError` that names the node and the reason. The full
list of operators is under [Supported ops](#supported-ops).

tinymind holds a map with its channels last. Give a `[N, C, H, W]` model its
input in H, W, C order and a `[N, C, L]` model in L, C order; an output that is
a map comes back the same way.

## Layout

```
apps/import_onnx/
    README.md
    Makefile                  # make test PY=<venv python>
    test_import_onnx.py       # end-to-end tests against ONNX Runtime
    tinymind_import_onnx.py   # parser + weights.hpp emitter
    tinymind_model_codegen.py # model.hpp: layer objects, memory plan, forward()
```

## Supported ops

| ONNX (QDQ form / QOperator form) | tinymind |
|---|---|
| `Conv` / `QLinearConv` (group 1, dilation 1; explicit pads or `auto_pad` `SAME_UPPER` / `SAME_LOWER` / `VALID`) | `QConv2D`, or `QConv2DPerChannel` for per-channel weights |
| `Conv` / `QLinearConv` with group = channels = filters (depthwise) | `QDepthwiseConv2D` (weights `[C][KH][KW]`, one requantizer per channel) |
| The 1D forms of `Conv`, `ConvTranspose`, `MaxPool` and `AveragePool` over `[N, C, L]`, with the element-wise operators, constants, `Concat` of channels, `Slice`, `Split`, `Pad`, `Softmax`, `ReduceMean` / `ReduceMax`, `GlobalAveragePool`, `Flatten` and `Squeeze` between them | the 2D records, over maps of height 1 |
| `ConvTranspose` (QDQ; group 1, dilation 1, explicit pads and `output_padding`) | `QConvTranspose2D` (OHWI weights, per-channel along the output channels); ONNX Runtime has no `QLinearConvTranspose`, so a QOperator model keeps it in float, which is refused |
| `Conv` / `QLinearConv` with dilations, or a group other than 1 and depthwise (grouped, depth multiplier, dilated depthwise) | `QConv2DGeneral` (OHWI weights over C / group input channels per filter) |
| `MaxPool` (QDQ, or on the int8 tensor in QOperator form; padded, `auto_pad` `SAME_*` or `ceil_mode` 1, whose overhanging last window becomes end padding) | `QMaxPool2D`, padded taps skipped; input and output share one grid |
| `AveragePool` / `QLinearAveragePool` padded (`ceil_mode` too) with `count_include_pad` 0 (ONNX's default) | an `AvgPool2D` record for `QAvgPool2D`'s padded form, each window divided by the number of its input taps; input and output share one grid |
| `AveragePool` / `QLinearAveragePool` unpadded or with `count_include_pad` 1, `GlobalAveragePool` / `QLinearGlobalAveragePool` (`ceil_mode` 0), and `ReduceMean` over H and W (PyTorch's `x.mean((2, 3))`) | an `AveragePool` record for `QDepthwiseConv2D` (see below), padding with the zero point |
| `Add` / `QLinearAdd` of two activations (same shape) | an `Add` record for `QAdd` with `buildQAddParams` |
| `Add` / `QLinearAdd` with a constant operand (a scalar, a `[1, C, 1, 1]` vector or a full tensor; a `Constant` node that ONNX Runtime quantizes at run time is evaluated as it would be) or a broadcast `[1, C, 1, 1]` activation | an `Add` record for `QAddBroadcast` |
| `Mul` / `QLinearMul`: element-wise, by a constant, or by a `[1, C, 1, 1]` channel vector (a squeeze-excite gate) | a `Mul` record for `QMulBroadcast` |
| `Sub` (ONNX Runtime keeps it in float, between DequantizeLinear inputs and a QuantizeLinear) of two activations, of an activation and a constant, or with a broadcast `[1, C, 1, 1]` operand, either side | a `Sub` record for `QSubBroadcast`, TFLite's integer SUB, within one step of ONNX Runtime's float result (a constant operand is quantized to int8 at its own scale); a scalar constant becomes a `Lookup` table, which is exact |
| `Max`, `Min` of two operands (float, as `Sub`), a constant (scalar, `[1, C, 1, 1]` or full) or a broadcast `[1, C, 1, 1]` activation | a `Maximum` / `Minimum` record for `QMinMaxBroadcast` on the output's grid, behind a `Lookup` table for each activation on another grid; quantizing keeps the order of two values, so this equals ONNX Runtime for every input |
| `PRelu` (float, as `Sub`) with a constant slope, a scalar or one per channel | a `PRelu` record for `QPRelu`, TFLite's integer PRELU, the slope quantized to int8, within one step of ONNX Runtime |
| `LeakyRelu` / `QLinearLeakyRelu` | a 256-entry table of ONNX Runtime's float evaluation, rounded half to even: ONNX Runtime fuses DequantizeLinear -> LeakyRelu -> QuantizeLinear into `QLinearLeakyRelu`, whose table is the same |
| `Elu` (any `alpha`, between a DequantizeLinear and a QuantizeLinear) | a 256-entry table of ONNX Runtime's float evaluation, rounded half to even: ONNX Runtime has no quantized Elu and leaves it in float |
| `Pad` with `mode=constant` (pads and value constant, or shape arithmetic on constants and static shapes, which the importer folds) | a `Pad` record for `QPad`; the pads of a 4-D map's H, W and C axes, not its batch |
| `Resize` with `mode=nearest`, any `coordinate_transformation_mode` but `tf_crop_and_resize` and `half_pixel_symmetric`, any `nearest_mode`, from `sizes` or `scales` | a `ResizeNearest` record for `QResizeNearest2D` with ONNX Runtime's input index for each output row and column, computed as it computes them in float32; equal to ONNX Runtime |
| `Resize` with `mode=linear`, `half_pixel`, `pytorch_half_pixel`, `align_corners` or `asymmetric`, in QDQ form | a `ResizeBilinear` record for `QResizeBilinear2D`, TFLite's integer kernel, within one step of ONNX Runtime's float interpolation. In QOperator form ONNX Runtime interpolates the int8 tensor and truncates toward zero, a bias that grows through the layers after it, so it is refused there |
| `Split`, `Slice` along one axis with step 1 | a `Slice` record per output, for `QSlice` |
| `Transpose` | a `Transpose` record for `QTranspose`, after dropping size-1 axes and merging the ones that stay together (at most 4 remain) |
| `MatMul` of two activations (QDQ), `QLinearMatMul` whose B is an activation | a `BatchMatMul` record for `QBatchMatMul`, TFLite's integer BATCH_MATMUL, within one step of ONNX Runtime; batch dimensions that each operand has all of or none of. A 4-D operand with more than one channel is moved from NHWC to ONNX's NCHW by a `Transpose` record first, and the result back |
| `ReduceMax` over axes adjacent in NHWC order (H and W, C, W, ...) | a `ReduceMax` record for `QReduceMax` on the input's grid; ONNX Runtime leaves it in float and quantizes the result onto a grid of its own, so a `Lookup` table follows. Quantizing keeps the order of two values, so this equals ONNX Runtime |
| `ArgMax` over one axis, as the model's output (`select_last_index=0`) | an `ArgMax` record for `QArgMax`, whose int8 output holds indices up to 127; equal to ONNX Runtime |
| `Concat` / `QLinearConcat` along the channel axis (axis 1) of 4D maps | a `Concat` record: one `QConcatSlice` per input, or `QConcatSliceRequantized` for an input on another grid |
| `HardSigmoid`, `HardSwish` (between a DequantizeLinear and a QuantizeLinear, as ONNX Runtime quantizes them) | a 256-entry table of the float formula ONNX Runtime evaluates, rounded half to even |
| `Gelu` (opset 20; `approximate` `none` or `tanh`; between a DequantizeLinear and a QuantizeLinear) | a 256-entry table from `gelu_lut`, the mirror of `buildQGeluLUT`: the table TensorFlow Lite's int8 GELU kernel builds, which equals ONNX Runtime's DequantizeLinear -> Gelu -> QuantizeLinear for every input in the tests. Below opset 20 torch exports GELU as `Erf` or `Tanh` arithmetic, which is refused |
| `Gemm` / `QGemm`, `MatMul` / `QLinearMatMul` | `QDense`, or (per-channel) `QConv2DPerChannel<..., 1, 1, NumInputs, 1, 1, 1, 1, NumOutputs>`, a dense layer with one requantizer per output |
| `MatMul` + bias `Add` / `QLinearMatMul` + `QLinearAdd` | folded into one dense layer with that bias |
| `Relu` / `Sigmoid` / `Tanh` / `Softmax` / `QLinearSigmoid` / `QLinearSoftmax` (the last axis, or the channels of a `[N, C, H, W]` map, one row per pixel as a FOMO model's per-cell class scores need) | activation records with the input and output `(scale, zero_point)` the graph uses; build the int8 LUTs (`buildQSigmoidLUT`, ...) or the softmax (`buildQSoftmaxFixedPointParams`) from them |
| `Flatten`, `Reshape` to 2D, `Identity` | no layer (see the layout notes) |

Anything else raises `ValueError`; a layer is never skipped silently. The
importer also refuses a nonzero weight zero point (tinymind weights are
symmetric), uint8 tensors (quantize with `QuantType.QInt8` for both
weights and activations), a `group` that does not divide the channels,
dilated pooling, `ceil_mode` average pooling with
`count_include_pad` 1, a padding of a whole pooling window, a padded
`count_include_pad` 0 `AveragePool` that changes the grid, a `Gemm` with
`transA` / `alpha` / `beta` other than 0 / 1 / 1, an `Add` or `Mul`
broadcast other than a scalar or a `[1, C, 1, 1]` vector, a `Softmax` over another axis than the last (or, on a 4-D map, than the channels), and a weight layer whose
output is not quantized.

`quantize_static` does not quantize `Sub`, `Max`, `Min` or `PRelu`: ONNX
Runtime computes them in float, and their result is quantized only by the
QuantizeLinear of the quantized op that reads it. The importer takes one
such op between DequantizeLinear inputs and a single QuantizeLinear, which
is what a model gets when a convolution, pooling or other quantized layer
follows the op. Two of them in a row (a `Sub` feeding a `Max`) are one float
computation with no int8 tensor between them, and are refused, as is such an
op whose result is the model's output, a `Max` or `Min` of more than two
inputs and a `PRelu` whose slope is not a constant. The `Lookup` record is a
256-entry int8 table from one grid to another: a requantization, or a `Sub`
of a scalar. Pad, Resize, Split, Slice and Transpose move values without arithmetic
(but for a linear Resize), so they keep the input's grid. The axes of a 4-D
tensor are mapped from ONNX's NCHW to tinymind's NHWC; a flattened map,
which tinymind holds in H, W, C order while ONNX indexes it in C, H, W
order, may be padded, split or sliced only when one of the orders is
trivial (one channel, or one pixel). In QOperator form ONNX Runtime leaves
`Slice` in float and quantizes its result onto a grid of its own, and a
chain of such ops (a `Slice` feeding a `Transpose`) stays in float until
one QuantizeLinear; the importer moves the int8 values on the input's grid
and appends a `Lookup` table that requantizes them, which is exact. A
`ReduceMax` joins such a chain the same way, and one whose result is
flattened for a `Gemm` is followed through the float `Flatten`. A reduction
or ArgMax result of rank below 4 must keep its axes in ONNX's order (a
`ReduceMax` over W of an NCHW map without `keepdims` would be held as
[H, C] and is refused; with `keepdims` it stays a map).

`quantize_static` leaves an `LSTM` in float (ONNX Runtime
quantizes one only dynamically, which a static int8 model cannot express),
so an ONNX LSTM is refused; ONNX has no SVDF operator.

Every layer must read the model's input or an earlier layer's output in the
`(scale, zero_point)` that layer wrote it in. A tensor that ONNX Runtime
requantizes between two layers (a `QuantizeLinear` to another grid on the
way) is refused: no record carries that step, and a network built from the
records would compute something else. Each record's `sources` lists the
layers it reads (`-1` for the model's input; an `Add` has two), which is
what a residual network needs to wire its buffers; the header's comment for
each layer names them.

An average pool becomes a depthwise convolution whose taps all weigh
`AVG_POOL_WEIGHT` (64) and whose requantizer scales the window sum by
`input_scale / (64 * area * output_scale)`. ONNX Runtime gives an average
pool's output its own grid, which `QAvgPool2D` and `QGlobalAvgPool2D` (they
keep the input's grid) cannot express; the requantizer does the average and
the change of grid in one rounding. The weight is 64 rather than 1 so the
ratio stays below 1/4: at a larger ratio the requantizer's shift is 0 or 1
and its doubling multiply rounds to half a step first. On the test model a
weight of 1 left 77% of the 2x2 pool's outputs equal to ONNX Runtime's in
QOperator form; 64 leaves 98.6%. A window of more than 131,586 taps takes a
smaller power of two, so that its sum fits the layer's `int32_t` for any
input, and one of more than 8,421,504 taps is refused.

Layout notes:

  * Conv weights are emitted OHWI `[F][KH][KW][C]` (ONNX stores OIHW) and
    dense weights `[out][in]` (`MatMul` stores `[in][out]`).
  * tinymind tensors are NHWC; feed the network NHWC input even though the
    ONNX model takes NCHW. A dense layer fed by a flattened 4D tensor gets
    its weight columns permuted from ONNX's NCHW flattening order to NHWC,
    and a constant with one value for each of a map's, flattened or not, is
    permuted the same way. A model whose output is a flattened map is refused,
    because its values would come out in H, W, C order where ONNX's are in
    C, H, W: end the model at the map. So is an element-wise op of a flattened
    map and a dense layer's output, which tinymind holds in different orders.
    Maps of one channel or one pixel are accepted, since the orders agree.
  * Every size of the input but the batch's must be fixed. A model exported
    with a dynamic height or width is refused; give it a shape first, for
    example with `python -m onnxruntime.tools.make_dynamic_shape_fixed`.
  * ONNX Runtime fuses a `Relu` after a `Conv` or `Gemm` into that layer's
    output range (zero point at the bottom of the int8 range), so the
    requantizer's clamp applies it and no separate layer appears.
  * A folded `MatMul` + bias `Add` rounds once, where ONNX Runtime
    quantizes the `MatMul` result to its own calibrated range and then adds
    the bias, so the two can differ when an input drives the `MatMul` result
    outside that range.
  * A weight layer sums in `int32_t`. A bias that does not fit it, or a layer
    whose sum some input could overflow (about 66,000 inputs of full-scale
    weights), is refused, with or without `model.hpp`.

For every weight layer `k<name>_...` the header carries the input and
output scale / zero point, the geometry (`InputHeight` ... `OutputWidth`
for a conv, `NumInputs` / `NumOutputs` for a dense layer), `PerChannel`,
`WeightScale` / `Multiplier` / `Shift` (or the per-channel arrays
`WeightScales` / `Multipliers` / `Shifts`), `Weights`, `HasBias` and
`Biases`.

## Whole-model code generation (`model.hpp`)

`weights.hpp` holds every constant, but a network built from it still needs
someone to choose each layer type, wire each layer to the buffers its
`sources` name, and decide where every activation lives.
`tinymind_model_codegen.py` writes that program as a second header:

```python
from tinymind_model_codegen import import_onnx_model_with_code

layers, generated = import_onnx_model_with_code(
    "my_model_int8.onnx", "weights.hpp", "model.hpp", namespace="my_model")
print(generated.plan.arena_size)   # bytes of activation RAM the model needs
```

```cpp
#include "model.hpp"

alignas(my_model::kModelArenaAlignment) static int8_t arena[my_model::kModelArenaSize];

my_model::forward(input, output, arena);   // int8 NHWC in, int8 out
```

The library's headers are included by their plain names (`"qdense.hpp"`). Pass
`include_dir="tinymind"` to get `<tinymind/qdense.hpp>` instead, for a project
that keeps `cpp/` off its include path.

`kModelArenaSize` does not include the stack. A padded convolution keeps
`KernelHeight` padded input rows there, at most
`TINYMIND_CONV_PAD_BAND_MAX_BYTES` (4,096 by default; a larger layer does not
compile), and a comment at the top of `model.hpp` names the largest such buffer
of your model. The call frames come on top and depend on the compiler: build
`forward()` with `-fstack-usage` and your own flags, and read the `.su` file
before you choose the stack size of an RTOS task, which is often only 1 to 2 KB.

`model.hpp` contains:

  * one `constexpr` layer object per record (`QConv2D`, `QConv2DPerChannel`,
    `QDepthwiseConv2D`, `QDense`, `QMaxPool2D`, `QAdd`,
    `QSoftmaxFixedPoint1D`) with its weights, biases and requantizers bound
    at compile time. The objects live in flash, and the compiler folds their
    fields into the kernels;
  * the Sigmoid and Tanh lookup tables and the `QAdd` and softmax parameters,
    computed in Python by mirrors of `buildQSigmoidLUT`, `buildQTanhLUT`,
    `buildQAddParams` and `buildQSoftmaxFixedPointParams` (and the importer's
    `gelu_lut` mirrors `buildQGeluLUT`, both forms). The tests check
    each mirror against the C++ builder over 300 random scale pairs, and the
    generated model builds with `TINYMIND_ENABLE_FLOAT=0` and
    `TINYMIND_ENABLE_STD=0`;
  * a static memory plan. Every intermediate activation gets a fixed offset
    in one caller-owned arena, and two activations share bytes when no layer
    needs both at once. A layer's output is live from the layer that writes it
    to the last layer that reads it. An element-wise layer (`Relu`, `Sigmoid`,
    `Tanh`, `Add`) writes over an input that dies there. Placement is TFLite
    Micro's greedy-by-size. A convolution or pooling layer whose one input
    dies with it may also write over that input: these kernels write their
    output rows in order and never read an input row again once they have
    moved past it, so an output that starts far enough below its input (the
    displacement, `QOverlap<Layer>::displacement()` in `cpp/qoverlap.hpp`)
    only lands on input rows already read. The planner also places the
    buffers with those overlaps allowed and keeps the smaller arena, so a
    model never needs more than without them; for each layer it overlaps, the
    header `static_assert`s that its kernel is one that keeps this order and
    that its output sits at least the displacement below. MLPerf Tiny's
    ResNet-8 needs 33,792 bytes this way instead of 49,152. Depthwise,
    pointwise, global pooling, dilated, grouped, int4 and palettized
    convolutions read their whole input more than once and are never
    overlapped by default. `overlap="all"` (`--overlap-all`) overlaps the
    depthwise and pointwise layers too: those that then share bytes with
    their input run one band of `overlap_band_rows` output rows at a time
    (`QBanded`, `cpp/qbanded.hpp`), each band the same kernel over the input
    rows it reads, so the outputs are unchanged. Banding repeats each
    channel's set-up once per band, so it costs speed: on the F411 at `-O3`,
    MLPerf Tiny's keyword-spotting DS-CNN needs an 11,840-byte arena instead
    of 16,000 and takes 9.52M cycles instead of 7.98M with the Arm DSP
    backend (19% more), 17.07M instead of 15.70M without it (9% more); with
    two-row bands, 14,400 bytes and 8.91M cycles. Int8 models without
    training or adaptation only. `overlap=False` (`--no-overlap` on the
    TFLite importer's command line) keeps every output apart from its
    input. `row_stream=True` (`--row-stream` on the TFLite importer's
    command line) runs the first layers as one row-streamed stage
    (`cpp/qrowband.hpp`): each of their output rows is computed just before
    the next layer needs it, from a window of the rows that layer reads at
    once (`QRowWindow`), so only the stage's last output exists in full and
    the large early activations of a vision model never do. The stage is a
    chain from the model's input of convolutions, depthwise layers and
    pools, each output read only by the next; the planner tries every length
    and keeps the one with the smallest arena, or no stage when none is
    smaller, and `row_stream=N` streams the first N layers. TFLM's
    `person_detect` needs 17,664 bytes this way, with its first twelve
    layers streamed, instead of 55,296. Nothing is recomputed, but each row
    repeats its layer's per-row set-up and the windows slide by copying
    rows, so the stage runs slower: person_detect takes 13.9% more cycles
    on the F411 at -O3 (5.8% at -O2), in 28,048 bytes of RAM against
    TFLM's 83,908 (`benchmarks/framework_comparison_f411`, `SUITE=person`).
    `forwardLayer(0)` runs the whole stage
    and the hooks report the stage's inner outputs as `nullptr`. Int8
    models without int4 convolutions, streaming, weight blobs, training,
    adaptation or an SVDF. The header states
    the arena size, the size with one buffer per output
    (`kModelUnsharedSize`), and the bytes live during the busiest layer, an
    overlapped pair counted at the least it can take (`kModelPeakLiveSize`),
    which no plan can go below;
  * with `reconstruction=True`, for an autoencoder,
    `modelReconstructionError(input, output)`: the root mean squared error
    between the two from `cpp/qanomaly.hpp`, an anomaly score. The graph's
    output must have its input's shape. A map of several channels against a
    vector is refused, since `model.hpp` keeps the map in NHWC order and the
    vector in the graph's; so are a softmax or `ArgMax` output, streaming
    and weight blobs. `reconstruction_scores()` computes the same scores on
    the host;
  * `kModelBuffers` (offset, size, live range and the layers stored in each
    buffer) and `kModelLayerNames`, for debugging and plotting;
  * `static_assert`s that each layer type's output size matches the size
    that was planned for it.

`int4_dense=True` runs every dense layer as a `QDenseInt4` (`cpp/qint4.hpp`)
over packed int4 weights, emitted into `model.hpp`, which halves those
layers' weight bytes; `int4_conv=True` does the same for every convolution
(`QConv2DInt4`, 1x1 ones included) and depthwise layer
(`QDepthwiseConv2DInt4`). Average pools keep their int8 form. The int8
weights are dequantized, given one symmetric int4 scale per output channel
(max |w| / 7 over a dense row, a filter or a depthwise channel), and rounded
to codes in -7..7. Each bias moves to the new accumulator scale, and each
requantizer to `input_scale * s4 / output_scale` (`requantize_int4`). A
channel whose int8 codes are all below 7 gets a finer scale and so a larger
bias; the layer is refused if that no longer fits `int32_t`. This
is post-training requantization with no retraining, so it costs some
accuracy. On `examples/onnx_digits_int8` the model's weights drop from 3,408
to 2,128 bytes with `int4_dense` (97.0% to 96.8% accuracy) and to 1,704
bytes with both (96.7%, and 95.1% on average over 10 training seeds against
96.8% for int8). Quantization-aware training recovers most of that; see
below. `nested_namespace="int4"` lets
the int4 variant share a `weights.hpp` with the int8 one, and
`kModelWeightBytes` gives the weight bytes each variant reads.

`palette_bits=N` (1 to 7) runs every dense, convolution and depthwise layer
over palettized weights (`cpp/qpalette.hpp`: `QDensePalettized`,
`QConv2DPalettized`, `QDepthwiseConv2DPalettized`), emitted into `model.hpp`
as N-bit indices into int8 value tables in TFLite Micro's LUT compression
layout. `palettize_int8` clusters each output channel's int8 codes (each
layer's, with `palette_per_channel=False`) into at most 2^N groups by exact
1-D k-means, the grouping with the least squared error, found by dynamic
programming over the sorted distinct codes, and replaces each code by its
group's mean rounded to an integer. The table values are int8 codes on the
layer's own scales, so the biases and requantizers are the int8 model's and
nothing is recalibrated; a layer whose channels already hold at most 2^N
distinct codes is reproduced exactly. Each table takes the length of the
longest one in its layer (TFLite Micro's value-table stride). On
`examples/onnx_digits_int8`, 3-bit per-channel palettes take the weights
from 3,408 to 1,678 bytes with no retraining and score 97.3% against 97.0%
for int8; 2-bit ones take 1,052 bytes for 95.1%. The tables cost 2^N bytes
per output channel, so a small layer can grow: it is palettized all the
same. `palette_bits` excludes `activation_bits=16`, `int4_dense`,
`int4_conv` and `streaming`.

`weights_blob=True` writes a `model.hpp` with no trained value in it, for
weights that are updated after the firmware ships (`cpp/qweightblob.hpp`).
Every value training can move (weights, biases, requantizers, zero points,
the add and softmax parameters, activation tables, pooling clamps, and the
model's input and output grids) is a member of a generated `ModelParams`;
`bindWeights(blob, size, params)` checks a weight blob and fills it, and
`forward(params, input, output, arena)` and `forwardLayer(layer, params,
...)` take it first. The int8 arrays point into the blob, which must stay in
place; int32 values and requantizers are decoded into `ModelParams` (RAM).
The header no longer has `kModelInputScale` and the other grid constants or
the per-layer output grids, which a new blob may change; `ModelParams` has
the input and output grids, and `kModelLayoutHash`, `kModelBlobPayloadSize`
and `kModelBlobSize` describe the blob it binds. `GeneratedModel.blob` is
the blob of the records the code was generated from, and
`weights_blob(layers, palette_bits, palette_per_channel, model_version,
layout_hash)` writes one for any records: given the deployed code's layout
hash, it refuses records of another architecture. The layout hash covers
layer kinds, C++ types, sources and every field's kind and count, but not
layer names or values, so a model retrained and re-exported with the same
architecture binds into the same code. It works with `palette_bits` (the
tables then always have 2^N entries) and excludes `activation_bits=16`,
`int4_dense`, `int4_conv` and `streaming`. On `examples/onnx_digits_int8`
the blob is 4,316 bytes and `ModelParams` 892 bytes of RAM.

`trainable={layer: what}` makes the model trainable on the device
(`cpp/qtrain.hpp`). `what` is `"bias"`, `"weights"` (the biases and every
weight) or a list of output channels (the biases and those channels'
weights); dense, convolution and depthwise layers train. The trained
parameters live in a generated `ModelTrainable` in RAM, filled by
`initTrainable(params)`, and `forward(params, input, output, arena)` and
`forwardLayer(layer, params, ...)` take it first. After `forward()`,
`backward(params, input, output, arena, deltas, learningRate)` takes the
logits' deltas (`-dL/dz` in real units, in the first `kModelLogitSize`
elements of `kModelDeltaSize` values of scratch; `crossEntropyDeltas(output,
label, deltas)` writes them for a model that ends in a softmax) and takes
one SGD step on every trained parameter, passing deltas from the logits
down every layer on a path from a trained layer to them: dense,
convolution, depthwise, pooling (max, average, `MEAN`), `Relu` and `Add`
records (residual blocks included). A tensor several of those layers read
takes the sum of their deltas, and each tensor's deltas get an offset in
the scratch from their live range (planned several ways, the smallest
kept; for a chain it is the bytes live at the busiest step). The tensors
`backward()` reads stay live in the arena to the end of the model, so the
arena can grow. Deltas are
`train_value_type`: `"float"`, `"double"`, or `"qI.F"`, a signed fixed-point `QValue` of 16 or 32 bits
such as `"q12.20"`, with products rounded to nearest, which needs no floating point on the target (on
a Cortex-M0+, `backward()` runs 3.4 to 4.1 times faster than with float). Its scale tables are
compile-time constants in flash; a format that cannot hold a model's inverse scales, or keeps one of
its scales to fewer than 128 steps, is refused. A `Concat`, `Mul`,
lookup-table activation, or broadcast or constant `Add` between the logits
and a trained layer is refused, as is a trained layer that does not feed
the logits,
as are `activation_bits=16`, int4, palettes, `streaming`, `weights_blob`
and detection models. Training listed channels still keeps the layer's whole
weight tensor in RAM, since the layer reads it as one array.

`adapt=[layer, ...]` adapts convolution and depthwise layers at test time
(`cpp/qtta.hpp`, after FORGE, TMLR 2026): when the input drifts (a sensor's
gain or offset, the lighting), each adapted layer's per-channel accumulator
statistics are steered back to the ones measured on clean data by rewriting
its requantizers and biases, with no gradients. The model then also has
`calibrate(calib, input, output, arena)`, which runs `forward()` on a clean
frame while adding it to a `ModelCalibration`; `calibrationTargets(calib,
targets)`, which copies the measured `ModelAdaptationTargets` out;
`initAdaptation(adapt, targets, momentumShift)`; and `forwardAdapted(adapt,
input, output, arena, observe = true)`, which folds the frame into the
running statistics (EMA momentum 2^-momentumShift per observed frame) and
runs the model on the adapted parameters. With `observe` false the frame
runs on the parameters as they are, at `forward()`'s cost, so a device can
observe one frame in N; on the F411 observing costs a fixed pass, 122k
cycles for the digits model at pixel step 4 (see
`benchmarks/tier1_onboard`). `forward()` is unchanged. A `ModelAdaptation` holds, per
adapted channel, a requantizer, a bias and two 64-bit statistics in RAM.
`adapt_pixel_step` takes the statistics from every N-th output pixel, which
costs about 1/N of an adapted layer's multiply-accumulates in a scalar pass.
A per-tensor convolution that is adapted runs as its per-channel form, with
the same arithmetic. Dense layers, dilated or grouped convolutions, layers
with fewer than two sampled output pixels, and `activation_bits=16`, int4,
palettes, `streaming`, `weights_blob`, training, detection and SVDF models
are refused.

### Quantization-aware training for int4

`tinymind_qat.py` (needs torch) trains a PyTorch model for the int4 options.
`prepare_int4_qat(model)` holds the weight of every `Conv2d` and `Linear` on
exactly the grid `requantize_int4` will put it on (per output channel, scale
max |w| / 7, codes -7..7, ties away from zero), with a straight-through
gradient; fine-tune for a few epochs, then `finalize_int4_qat(model)` bakes
the grid values in and the model exports as usual. Weights on that grid pass
through ONNX Runtime's per-channel int8 quantization and `requantize_int4`
unchanged: the int8 scale is 7 / 127 of the int4 one, so int4 code k becomes
int8 code round(18.14 k), which rounds back to k. Activations are not
fake-quantized; int8 activations already cost this example nothing.

`examples/onnx_digits_int8/train.py` fine-tunes for 10 epochs at a tenth of
the training learning rate (fixed before measuring). Over training seeds 1 to
10, measured on the generated C++ model:

| Seeds 1 to 10 | Mean accuracy | Standard deviation | Worst seed |
|---|---:|---:|---:|
| int8 | 96.83% | 0.39 | 96.22% |
| int4 requantized after training | 95.11% | 1.36 | 92.54% |
| int4 with quantization-aware training | 96.46% | 0.39 | 95.94% |

It wins on every seed, by 0.33 to 3.45 points.

`activation_bits=16` generates the model with int16 activations and its
int8 weights, TFLite's 16x8 scheme, from the same int8 records and with no
recalibration:

  * every activation tensor gets a symmetric int16 grid over the real range
    its int8 grid covered, `[(-128 - zp) * s, (127 - zp) * s]`, so the int16
    scale is `max(|lo|, |hi|) / 32767` (`int16_grid`). The layer that writes
    the tensor clamps to that range, so a ReLU that the int8 model folded into
    a zero point of -128 still clamps at zero;
  * weight layers keep their int8 weights. Each bias `b`, held at
    `input_scale * weight_scale`, becomes the int64 `round(b * input_scale /
    s_in16)`, and each requantizer becomes a `Requantizer<int64_t, int16_t>`
    for `s_in16 * weight_scale / s_out16` (`requantize_16x8`). A ratio of
    2^7 or more, beyond TFLite's 64-bit requantizer, raises;
  * `Add` uses TFLite's int16 parameters (`left_shift` 15, zero points 0),
    `MaxPool` and `Relu` run on int16, and `Sigmoid` / `Tanh` get 513-entry
    int16 tables (`activation_lut16`, mirroring `buildQLUT16`) read by
    `qApplyLUT16`;
  * a `Softmax` (only the model's output may be one) becomes a
    `QSoftmaxInt16`, TFLite's int16 softmax, writing probabilities on the
    2^-15 grid with zero point 0 (`softmax16_params` mirrors
    `buildQSoftmaxInt16Params`); combining `activation_bits=16` with
    `int4_dense` or `int4_conv` raises.

The model's interface then takes `int16_t` buffers. `ModelActivationType`
names the activation type in every generated model, and `kModelArenaSize`
stays in bytes. `float_reference(layers, x)` runs the records in float, with
the int8 weights, real activations and each layer clipped to its int8
range: both the int8 and the 16x8 model approximate it, so it measures what
each model's activation grids cost. On `examples/onnx_digits_int8` the 16x8
logits are 126 times closer to it than the int8 logits, for twice the
activation arena.

Include `model.hpp` (and `weights.hpp`) from one translation unit: the
constants are namespace-scope `constexpr`, so every translation unit that
includes them carries its own copy in flash.

The model's input and output are caller-owned and outside the arena. The
first layers read `input` directly, and the last layer writes `output`. The
arena needs no initialization and no contents carried between calls.
Pass `in_place=False` to give every output its own region, and `alignment=`
to change the 4-byte alignment of every offset.

On `examples/onnx_digits_int8` (a residual CNN on the optical digits) the
plan needs 1,024 bytes of the 2,048 that one buffer per output would take,
which equals the busiest layer's live bytes. Compiled for a Cortex-M0+ at
`-Os`, the model and its weights are 7.3 KB of flash (6.0 KB with
`int4_dense=True`, 5.8 KB with `int4_dense` and `int4_conv`, 6.3 KB with
3-bit palettes, 9.6 KB with `activation_bits=16`), with no `.data` and no
heap.

The generator refuses a `Relu` whose output grid differs from its input's
(no record carries that rescale) and a layer that reads a softmax's output
(tinymind's softmax writes the 1/256 grid whatever the graph calibrated).

## Tests

`make test PY=<python>` with a virtual environment holding `numpy`,
`torch`, `onnx` and `onnxruntime` (never the system Python). The tests
export small PyTorch models, quantize them in both formats, per tensor and
per channel, import them, compile a C++ program that builds the matching
tinymind layer chain from the emitted header, and run both runtimes on the
same int8 inputs. The outputs agree to within 1 LSB (about 97% exactly;
ONNX Runtime and tinymind round the requantization differently). The test
model has a non-square kernel with unequal strides and padding, a second
convolution, a `Flatten` into a dense layer and a bias-free `MatMul`, so a
wrong weight layout, pad order or flattening order fails it.

A residual model (convolution, max pooling, a depthwise and a pointwise
convolution added back to their input, average and global average pooling, a
dense layer, with and without a softmax) runs through a C++ program that
wires every record by its `sources` onto `QConv2D`, `QMaxPool2D`,
`QDepthwiseConv2D`, `QAdd`, `QDense` and `QSoftmaxFixedPoint1D`. In QOperator
form the outputs agree with ONNX Runtime's to within 1 LSB (about 94%
exactly). In QDQ form ONNX Runtime averages in float and rounds ties to
even, where the integer pool rounds them away from zero (one output in eight
of a 2x2 pool), and the global pool and dense layer after it carry that
difference: within 3 LSB, more than half exact. Softmax probabilities agree
to within 3/256. A model with ResNet's padded 3x3 / 2 max pool and padded
3x3 average pools of both `count_include_pad` kinds, over odd sizes, matches
ONNX Runtime to within 1 LSB (98% exactly), and so does the same model with
`auto_pad` `SAME_UPPER` on its convolution and `SAME_LOWER` on its max pool
(swapping the two splits fails it). `ceil_mode` max and average pools over
odd sizes, whose last windows overhang the input, match ONNX Runtime to within
1 LSB (98% exactly; dropping the overhang fails it), and so do `Add`s of a
per-channel parameter, of a scalar constant and of a pooled `[1, C, 1, 1]`
activation, within 1 LSB in QDQ form and exactly in QOperator form. Further
cases check the refusals: `ceil_mode` average pooling with
`count_include_pad` 1, a group that does not divide the channels, an
unsupported op, a
softmax over another axis, and a tensor requantized between two layers.

`modelReconstructionError()` on a convolutional autoencoder of 3-channel maps
equals the error computed in float from the model's grids, to the rounding
the header documents, and equals `reconstruction_scores()` exactly; an
encoder of the same maps with a dense output is refused.

The model code generation tests build `model.hpp` for the same models,
freestanding (`FLOAT=0`, `STD=0`), and require its outputs to equal the
hand-wired program's exactly. They do this with and without in-place
layers, for a chain, for the residual model in every format, and for a model
with standalone Sigmoid and Tanh layers, which agrees with ONNX Runtime to
within 1 LSB. Under AddressSanitizer and UBSan the model runs clean in
exactly `kModelArenaSize` bytes, and an arena 4 bytes short is reported. The
planner tests need no onnx. They check hand-built graphs and 400 random
graphs, with and without in-place layers, against a simulator that tags
every arena byte with the layer that wrote it and fails when a layer reads
an input that was overwritten. Planting a planner bug (every buffer at offset
0) fails both the simulator and the compiled comparisons. The planner's
overlap displacement must equal the one `cpp/qoverlap.hpp` asserts for every
geometry of a sweep, banded and not, including layers with one output row,
which the planner once placed at no displacement at all.

Five more cover `int4_dense`, `int4_conv` and quantization-aware training:

* Two clamp the weights so that int4 holds them exactly (|w| <= 7, with a 7
  in every output channel): the dense layers alone, and every weight layer
  of the chain and residual models, per-channel and per-tensor. The int4
  model must then equal the int8 model bit for bit, which checks the
  packing order, rows and filters that start mid-byte, the biases and the
  requantizers. Swapping the nibble order, or reversing a depthwise layer's
  packed weights, fails them.
* Two run the real requantization against ONNX Runtime: correlation 0.996,
  mean error 3 LSB, with the dense layers in int4 or every weight layer.
* `tinymind_qat`: a chain and a residual model, finalized by
  `prepare_int4_qat` / `finalize_int4_qat`, exported and quantized by ONNX
  Runtime and requantized by `requantize_int4`, must keep every weight
  within 0.03 of an int4 step of where QAT put it (the int8 rounding of an
  int4 code is at most 0.5 / 18.1 of a step); the same models without QAT
  move by more than 0.3 of a step. A QAT grid of max |w| / 6 instead of / 7
  fails it.

A MobileNetV3-style block with a YOLO-style concatenation (hard-swish, a
squeeze-excite gate with its broadcast `Mul`, an element-wise `Mul`, a `Mul`
by a constant and a three-way `Concat`) matches ONNX Runtime to within 1 LSB
(70% exactly; ONNX Runtime multiplies and averages in float) in QDQ and
QOperator form at opset 13, where hard-swish exports as `x * HardSigmoid(x)`,
and in QDQ form at opset 14 with a `HardSwish` op; its weight-blob build
equals its `constexpr` build. A `HardSigmoid` `beta` off by 0.1 fails it.

A model with an ELU after each of two convolutions, of alpha 1 and 0.5,
matches ONNX Runtime to within 1 LSB (93% exactly) in QDQ and QOperator form.
Each ELU record's table equals ONNX Runtime's DequantizeLinear -> Elu ->
QuantizeLinear for every int8 input, as it does on 200 random grids and alphas.

A model with an exact GELU after one convolution and a tanh-approximate one
after the next, exported at opset 20 (a `Gelu` op), matches ONNX Runtime to
within 1 LSB (93% exactly) in QDQ and QOperator form, and each GELU record's
table equals ONNX Runtime's DequantizeLinear -> Gelu -> QuantizeLinear for
every int8 input on that record's grids; its weight-blob build equals its
`constexpr` build. The same model exported at opset 17 is refused.

A model with a dilated convolution, a grouped one (4 groups), a depthwise one
with depth multiplier 2 and a dilated depthwise one (dilations 2 and 3)
matches ONNX Runtime to within 1 LSB (99% exactly) in QDQ and QOperator form.

A model of three transposed convolutions (3x3 at stride 2 with padding 1 and
`output_padding` 1, 2x2 at stride 2, 3x3 at strides 1 and 2) matches ONNX
Runtime exactly in QDQ form; its QOperator form is refused.

A torch model with a pad of H and W and one of the channels (exported as
shape arithmetic the importer folds), a nearest resize to a size, a
bilinear 2x resize (QDQ form only), a channel split recombined in reverse,
a slice along H and a transpose of H and W matches ONNX Runtime within
2 LSB in QDQ form and 1 LSB in QOperator form, its weight-blob build equal
to its `constexpr` build. Hand-built graphs check the moves exactly, on
random int8 inputs in QDQ and QOperator form: pads of H and W, of the
channels and with a value; splits along C, H and W; slices along W (from a
negative start) and C; transposes of H and W, to NHWC and back; a slice and
a transpose in float quantized once onto another grid; and 80 nearest
resizes, every coordinate transformation and rounding mode, up and down by
whole and fractional ratios, from sizes and from scales, all equal to ONNX
Runtime. Swapping the pads, transposing to the wrong memory order, rounding
ties up in `round_prefer_floor`, an off-by-one negative slice start and an
off-by-one requantization table each fail it. Linear resizes are within 1
LSB of ONNX Runtime (84% to 94% exactly) for `half_pixel`,
`pytorch_half_pixel`, `align_corners` and `asymmetric`, and refused in
QOperator form. A reflect pad, a strided slice, a slice along two axes and
a slice of a flattened map are refused.

An attention-style torch model (a map times the transpose of another, then
times a one-channel map broadcast over the channels, then a `ReduceMax`
over H and W flattened into a `Gemm`) matches ONNX Runtime within 1 LSB
(98% exactly) in QDQ and QOperator form. Hand-built `MatMul` and
`QLinearMatMul` graphs on two grids, a map with channels times its own
transpose and times a one-channel slice, are within 1 LSB for every output
(99.5% exactly). `ReduceMax` over C, over H and W and over W, with and
without `keepdims`, onto the input's grid and onto another, and `ArgMax`
over C, H and W, in QDQ and QOperator form, equal ONNX Runtime. Leaving the
operands in NHWC, not moving the result back, a 2% rescale error and a
reduction placed by ONNX axis instead of memory axis each fail them. A
`ReduceMax` over C and H, one over W without `keepdims`, an `ArgMax` with
`select_last_index` and an `ArgMax` a later op reads are refused.

Three models cover the element-wise ops ONNX Runtime leaves in float: a `Sub`
of two maps on different grids and a `Max` of two operands on other grids
than its output; a `Min` with a per-channel constant, a `Sub` of a scalar and
a per-channel `PRelu`; and a `Sub` with a broadcast `[1, C, 1, 1]` minuend
and one of a per-channel constant. Each matches ONNX Runtime to within 1 LSB
(81% to 87% exactly), or 2 LSB for the third, whose global average pool
rounds ties as the other pooling models do, in QDQ and QOperator form, and
its weight-blob build equals its `constexpr` build. Hand-built graphs run
every int8 input: a `LeakyRelu` (and a `QLinearLeakyRelu`), a `Max` whose
operands are both requantized, a `Min` with a constant and a `Sub` of a
scalar equal ONNX Runtime for all 256, on grids where half of the
requantized values are ties; rounding them half up, or skipping one
operand's requantization, fails it. A `Sub` of two activations and a
`PRelu` are within one step of ONNX Runtime for every input. Two float ops
in a row, a `Max` of three inputs and a `PRelu` whose slope is an
activation are refused.

Five cover `trainable`. Each runs one `backward()` step of a generated
model and compares every trained bias and weight with PyTorch's autograd on
the dequantized chain, each tensor taking its int8 value from the C++
forward pass and every clamp passing deltas only where its output is off the
clamp; then a second step from the first step's parameters, with
`forward()` checked against the inference-only model built from the updated
records:

* A chain of convolution, max pool, depthwise, pointwise, two average pools
  and a dense layer with a softmax, per channel (cross-entropy deltas), and
  per tensor with no softmax (given deltas): every layer kind trains (biases,
  listed channels, every weight).
* The same chain with a padded max pool, a standalone `Relu` record and a
  TFLite-style `AvgPool2D` record.
* The committed TFLite digits model (`examples/tflite_digits_int8`), whose
  chain after its residual `Add` is convolution, `MEAN` and dense.
* Thirty steps on one sample must raise its class's softmax output, and
  every tensor `backward()` reads must stay live to the end of the arena
  plan.
* Through residual `Add`s: a ResNet-style block whose input feeds both the
  branch and the `Add`, and the committed digits model with its first
  convolution feeding the second and the `Add`, train every layer kind
  around them exactly as autograd does. Writing instead of adding a second
  reader's deltas, an `Add` that feeds one operand, an unmasked `Add`, or
  a delta buffer whose lifetime starts at its last reader fails them (the
  last through a check that re-derives every buffer's lifetime and finds
  two live buffers sharing bytes), and on the digits model's last block
  the delta scratch must reach the busiest step's 384 values, which
  greedy placement from the bottom misses.
* Refusals: a trained layer that does not feed the logits, a constant
  `Add` operand, unknown layers, out-of-range channels, a lookup-table
  activation, and the excluded options.
* q12.20 deltas, on the chain and the TFLite digits model: one step against
  autograd's on the same forward pass and deltas, every parameter within 2
  units plus 5% of its step (fixed point keeps a delta scaled by a weight
  scale near 0.002 to a few dozen steps); 30 steps raise the target class;
  the model builds with `FLOAT=0` and `STD=0`; and q16.16, q2.30, q10.10 and
  a non-format are refused. Overflowing the bias step, shifting the softmax
  grid by a bit, halving the constants or truncating products fails it.

Four cover `adapt` on the chain model, per channel and per tensor:
`forward()` and `calibrate()` compute exactly what the model without
`adapt` computes; a frame adapted against its own statistics with momentum
1 comes out unchanged, at a pixel step of 1 and of 2; over a stream under an
input gain of 0.6 and offset of 0.25, the adapted model's logits stay within
0.79 steps of the clean frames' on average where the shipped model's are off
by 3.55; and bad `adapt` lists and options are refused. Observing a layer's
output instead of its input, leaving out the adapted biases or the update,
or slowing the momentum fails them.

Four cover `weights_blob`:

* Blob-bound models must equal their `constexpr` builds bit for bit: the
  chain model, the residual model per-tensor and with a softmax (that one
  under ASan and UBSan), the sigmoid / tanh model and a palettized residual
  model, with the blob loaded at an odd address. Packing the biases
  big-endian fails it.
* A residual model trained from another seed binds into the first model's
  code and computes exactly what its own `constexpr` build computes;
  `weights_blob` refuses another architecture given the first one's layout
  hash, and `bindWeights` reports `layout mismatch` for it and for the same
  model palettized.
* Eleven planted defects, each refused with its own status: payload and
  header bit flips, two truncations, a wrong magic and format version, and,
  with the CRCs recomputed, a requantizer shift of 40, a negative
  multiplier, qmin above qmax, an add shift of 31 and an input zero point of
  200. Dropping the shift range check fails it.
* `weights_blob` with `int4_dense`, `int4_conv`, `activation_bits=16` or
  `streaming` is refused.

Three cover `palette_bits`:

* The chain and residual models, per-channel and per-tensor weights, with
  2-, 3-, 4- and 5-bit indices and both table modes, have their weights
  snapped to the palette first (`palettize_int8` applied twice must not
  move a code): the palettized model must then equal the int8 model bit for
  bit, which checks the index packing (rows and filters that start
  mid-byte), the tables, every layer kind and `kModelWeightBytes`.
* Real clustering of a trained model against ONNX Runtime: 4-bit palettes
  give correlation 0.9999 and a mean error of 0.28 LSB (int4: 0.996 and 3
  LSB), and 2-bit ones less.
* Widths outside 1 to 7, and `palette_bits` with `int4_dense` or
  `activation_bits=16`, are refused.

The clustering itself is checked against brute force: over 300 random
small sets of codes and counts, `_cluster_1d`'s grouping has the least
squared error of every assignment.

Five cover `activation_bits=16`:

* The chain, residual (per-channel and per-tensor) and sigmoid / tanh
  models are generated both ways and compared with `float_reference`. The
  16x8 model's largest error must stay below 5e-4 of the output range and
  its mean error must be at least 40 times smaller than the int8 model's
  (measured: 70 to 190 times). Dropping the clamp to the int8 range,
  misscaling a bias by 2%, swapping the `Add` inputs' scales or misscaling
  a LUT by 1% fails it.
* The residual model runs clean under ASan and UBSan.
* `activation_lut16` must equal `buildQSigmoidLUT16` / `buildQTanhLUT16`
  entry for entry over 63 grids (spacing the knots as TFLite does fails
  it), and `int16_grid` is checked on a ReLU-fused grid.
* A residual model ending in a softmax tracks `float_reference` 60 to 110
  times more closely at 16 bits than at 8 over four runs (mean error 1.1e-5
  to 1.6e-5 of the probability range against 0.9e-3 to 1.5e-3); its largest
  error must stay below 2e-4. Computing the softmax's parameters from the
  int8 input scale instead of the int16 one fails it.
* `int4_dense`, `int4_conv` and a width other than 8 or 16 are refused.

`make test-random PY=.venv/bin/python COUNT=300` (`random_models.py`) exports,
quantizes, imports and runs random PyTorch models and compares them with ONNX
Runtime. ONNX Runtime computes some layers in float, so a model fails when its
outputs are more than 2.5 steps apart on average or more than 20 at most, which
a wrong order, size or constant exceeds. A refused model passes, and the
reasons are counted.

Pull requests do not run these tests, because torch and onnxruntime are large;
a nightly CI job (`.github/workflows/importers-nightly.yml`) runs both.
`examples/onnx_digits_int8` commits a generated `model.hpp`, which `make
check` and the clang example build compile and run.

## Quick example

```python
from tinymind_import_onnx import import_onnx_model

layers = import_onnx_model(
    model_path="my_model_int8.onnx",
    output_path="weights.hpp",
    namespace="my_model",
    meta={"NumInputs": 224, "NumChannels": 3},
)
```

## Requirements

`onnx` Python package is imported lazily inside `parse_onnx_model`, so
the rest of the module (the emitter) is usable without it.

## TensorFlow / Keras via ONNX

TensorFlow and Keras models reach this importer through `tf2onnx` plus
the ONNX runtime's static-quantization API. Recipe:

```bash
pip install tf2onnx onnx onnxruntime

# 1. Export your TF / Keras model to ONNX.
python -m tf2onnx.convert \
    --saved-model path/to/saved_model \
    --output model.onnx \
    --opset 13
```

```python
# 2. Post-training quantize (QDQ or QOperator, int8 weights and activations).
from onnxruntime.quantization import (
    quantize_static, QuantFormat, QuantType, CalibrationDataReader,
)

class MyCalibReader(CalibrationDataReader):
    def __init__(self, dataset):
        self._it = iter([{"input": x} for x in dataset])
    def get_next(self):
        return next(self._it, None)

quantize_static(
    "model.onnx", "model_int8.onnx",
    calibration_data_reader=MyCalibReader(calib_inputs),
    quant_format=QuantFormat.QDQ,
    weight_type=QuantType.QInt8,
    activation_type=QuantType.QInt8,
    per_channel=False,   # True maps to QConv2DPerChannel
)
```

```python
# 3. Emit weights.hpp.
from tinymind_import_onnx import import_onnx_model
import_onnx_model(
    model_path="model_int8.onnx",
    output_path="weights.hpp",
    namespace="my_model",
)
```

The same recipe works for any framework that ONNX targets: JAX (via
`jax2onnx`), MXNet, PaddlePaddle, etc.

## Hybrid int8 + Q-format models

The ONNX importer covers the int8 layers. If the deployable target
inserts a Q-format hidden tier between two int8 layers (see
`apps/import_pytorch/README.md` for the `QFormatDense` / `HybridBoundary`
descriptors and `examples/mixed_precision_mlp_int8_qformat/` for the
runnable C++ counterpart), parse the ONNX model with this importer
to recover the int8 layers, then chain the result through the PyTorch
importer's emitter passing the extra `boundaries` list.
