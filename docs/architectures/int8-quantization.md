---
title: Int8 Affine Quantization
layout: default
parent: Architectures
nav_order: 5
---

# Int8 Affine Quantization

> **Real-world use:** a MobileNet-style image classifier trained in PyTorch ships to a Cortex-M with no FPU. Post-training int8 calibration maps the trained float weights onto an int8 grid, so the deployed model keeps its accuracy while every inference op stays pure integer — the same TFLite-shape path the rest of the embedded ecosystem expects.

tinymind ships a TFLite / CMSIS-NN style **post-training int8** layer family that lives alongside the existing `QValue` Q-format pipeline and the float pipeline. Weights and activations are int8, accumulators are int32, and a per-layer integer **Requantizer** (Q0.31 multiplier + shift) rescales between layers without any floating-point math on the inference path.

This is a different kind of "quantization" than [BinaryDense / TernaryDense]({{ site.baseurl }}/architectures/quantized-networks). Those layers binarize / ternarize the weights themselves (1- or 2-bit storage, multiply-free MACs). The int8 path keeps a full integer multiply-accumulate but maps the float distribution onto an int8 grid via a calibrated `(scale, zero_point)` per tensor.

| Path | Storage | Multiply | Calibration | When it shines |
|---|---|---|---|---|
| `BinaryDense` | 1-bit packed | XNOR + popcount | None (sign of latent weight) | Wide layers on ARMv7-M with popcount |
| `TernaryDense` | 2-bit packed | conditional add/sub | Threshold percentile | Sparse layers, multiply-free |
| **Int8 affine** (this page) | int8 weights + int8 activations | int8*int8 -> int32 MAC | Per-tensor / per-channel scale + zero_point | Drop-in TFLite-shape deployment, MobileNet-style CNN |

![Transformer int8 parity]({{ site.baseurl }}/assets/plots/transformer_int8_parity.png)

*`examples/transformer_encoder_int8`: the pure-integer int8 block tracks the float reference closely; per-element quantization error stays small. More in the [Example Gallery]({{ site.baseurl }}/gallery).*

## Q-format vs. Affine Quantization

Both are "fixed-point", but they live in different layers of the abstraction stack:

- **`QValue` Q-format** (existing tinymind): a compile-time bit split. `QValue<8, 8, true>` *is* an int16 with a fixed binary point. There is no runtime scale, no zero_point, no per-tensor metadata — every value in the program shares the same grid. You pick the resolution once at the type level and the compiler propagates it.
- **Int8 affine quantization** (this page): each tensor carries its own runtime `(scale, zero_point)` pair fit from observed min/max during calibration. `real = scale * (q - zero_point)`. Different tensors in the same model use different grids. The layer between them rescales with an integer `(multiplier, shift)` triple computed from the surrounding scales.

The two coexist; nothing in `qformat.hpp` or any single-`ValueType` layer changed when the int8 path was added.

## Feature Gate

The whole int8 path is behind one preprocessor flag in `cpp/include/tinymind_platform.hpp`:

```c
#define TINYMIND_ENABLE_QUANTIZATION 1
```

The deployable inference shape is `TINYMIND_ENABLE_QUANTIZATION=1, TINYMIND_ENABLE_FLOAT=0, TINYMIND_ENABLE_STD=0` — int8 weights and activations, int32 accumulators, integer requantization, no `<cmath>`. Calibration helpers in [`cpp/include/qcalibration.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/include/qcalibration.hpp) are additionally gated on `FLOAT && STD` so they only build host-side.

The `unit_test/embedded` regression matrix exercises this corner as the `quant_freestanding` build, alongside the four pre-existing `(FLOAT, STD)` corners.

## Affine Model

```
real = scale * (q - zero_point)
```

`scale` is a positive float chosen during calibration; `zero_point` is the integer storage value that decodes back to `0.0`. With `int8` storage, `q` lives in `[-128, 127]` and `zero_point` is also clamped into that range so the float zero is always representable on the grid.

For weights tinymind follows the TFLite convention: **symmetric** (`zero_point = 0`), `qmax_signed = 127`, `-128` deliberately unused so a weight can be safely negated. For activations tinymind uses **asymmetric** `(scale, zero_point)`, with the observed range "nudged" to include zero before fitting.

Once a layer's input scale `s_in`, weight scale `s_w`, and output scale `s_out` are fit, the integer requantization ratio is:

```
ratio = (s_in * s_w) / s_out
```

`quantizeMultiplier(ratio, multiplier, shift)` turns that float ratio into a Q0.31 multiplier and a shift exponent, both `int32`. At runtime, the layer multiplies its int32 accumulator by the multiplier with `saturatingRoundingDoublingHighMul`, applies `roundingDivideByPOT`, adds the destination `zero_point`, and saturates to `[qmin, qmax]`. Pure integer; the same code that ran on the host runs on a Cortex-M0 with no FPU.

## Core Types

[`cpp/qaffine.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qaffine.hpp) provides the runtime primitives:

```cpp
template<typename StorageType_>
struct QAffineTensor
{
    typedef StorageType_ StorageType;
#if TINYMIND_ENABLE_FLOAT
    float scale;          // host-only calibration metadata
#endif
    StorageType zero_point;
};

template<typename SrcAccum_, typename DstStorage_>
struct Requantizer
{
    int32_t multiplier;
    int32_t shift;
    DstStorageType zero_point;
    DstStorageType qmin;
    DstStorageType qmax;

    DstStorageType apply(SrcAccumType acc) const;
};
```

Note that `scale` is compiled out under `TINYMIND_ENABLE_FLOAT=0` — the freestanding inference binary holds only the integer `zero_point` plus the `(multiplier, shift)` from each layer's `Requantizer`.

The two helpers `saturatingRoundingDoublingHighMul` and `roundingDivideByPOT` follow the gemmlowp / TFLite reference semantics bit-for-bit; tests in `unit_test/quantization/` lock that down. TFLite Micro rounded this way by default until 2026-12-16 and now rounds once, so "bit-exact with TFLite Micro" on this site means a TFLite Micro that rounds the way the tinymind build does (see [Rounding once or twice](#rounding-once-or-twice) below). For the common case of `multiplier >= 0` and `shift >= 2` (a scale ratio below 0.25, which covers typical conv and dense layers), `Requantizer::apply` computes both roundings as one: `roundingHighMulDivideByPOT` adds a sign-dependent constant to the 64-bit product and shifts its high word. That is an `SMLAL` and an `ASR` on Cortex-M4, and the result is bit-identical to the two-step form, ties included.

### Rounding once or twice

TFLite Micro has two ways to rescale an int32 value with a right shift, and tinymind has both. Define `TINYMIND_SINGLE_ROUNDING=1` for the whole program to get the second one:

| `TINYMIND_SINGLE_ROUNDING` | Kind | What it computes | TFLite Micro that agrees |
|---|---|---|---|
| 0 (default) | `DoubleRounding` | rounds after the high multiply and again after the shift | before 2026-12-16, or built with `TFLITE_SINGLE_ROUNDING=0` |
| 1 | `SingleRounding` | rounds `x * multiplier / 2^(31 + shift)` once, to the nearest integer, ties up | the default since then |

One rescale differs by at most one step between the two, and only for a right shift of 1 or more; the larger the shift, the rarer the difference. Through several layers a difference can grow: in [`tflite_digits_int8`](https://github.com/danmcleran/tinymind/tree/master/examples/tflite_digits_int8) 568 of 17,970 outputs change, the largest by 34 of 255 steps. The setting also decides how `QResizeBilinear2D` rounds a negative tie and where `buildQSoftmaxFixedPointParams` caps its multiplier, because TFLite Micro ties both to the same option. The int64 rescaling of 16x8 layers is the same in both. Some 16x8 layers rescale an int32 value, though, and follow the setting: `QAdd`, a `QGlobalAvgPool2D` with an int32 accumulator that is imported from a `MEAN`, layers with int32 biases, and `QSoftmaxInt16` where its input scale times beta is below about 7.6e-5, so that its shift goes to the right. With the default, every layer compiles to the code it compiled to before the option existed.

The layers take their kind from the macro, so files built with different settings must not be linked into one program. Code that calls the primitives can name a kind itself: `multiplyByQuantizedMultiplier<SingleRounding>(x, multiplier, shift)` and `Requantizer<int32_t, int8_t, SingleRounding>`. A model generated by the importers in `apps/` works with either setting, except that a weight blob with a `LEAKY_RELU`, or with an int8 softmax whose input scale is above 16, holds the constants of the default and refuses to compile with the other.

`Requantizer` accepts any multiplier, shift, zero point and clamp bounds. The host-side builders take the zero point and bounds as `int32` and limit them to what the output type holds. Past 31 to the right every accumulator scales to 0, and past 31 to the left it saturates as it does at 31. The weight layers test their requantizers' shifts once per `forward()`, together with the biases, and run their fast kernels only when every one lies in that range. `quantizeMultiplier` always returns a shift from -31 to 31: a ratio below 2^-31 rounds every int32 accumulator to 0, so it becomes multiplier 0, and a left shift beyond 31 would saturate every non-zero accumulator anyway. A CBMC proof ([`unit_test/formal/requantizer`](https://github.com/danmcleran/tinymind/tree/master/unit_test/formal/requantizer)) shows `Requantizer::apply` (int8, uint8, int16 and int32 storage) and `multiplyByQuantizedMultiplier` free of undefined behaviour and equal to their definition, gemmlowp's two roundings or a single one, computed exactly in int64, for every accumulator, multiplier, zero point and clamp bound, at every shift in that range and at several past each end. Writing it found two out-of-contract cases that were undefined behaviour before v16.7.

`QAdd` uses the same idea for its inputs. TFLite ADD rescales each input with `multiplyByQuantizedMultiplier`, two roundings and a branch on the shift's sign; when the multiplier is non-negative, the shift is 0 to 31 and the left-shifted input stays within 2^30 (always true for int8 inputs at TFLite's `left_shift` of 20), `QAdd` composes them into one 64-bit rounding, and requantizes the sum with the single-rounding requantizer the convolutions use. The same CBMC proof covers the input step for every input, zero point, left shift and multiplier in that domain; any other parameters take the reference loop. On the F411 the three residual adds of the MLPerf Tiny ResNet-8 dropped by 21–42%, to a third of CMSIS-NN's cycles (see [benchmarks]({{ site.baseurl }}/benchmarks)).

Dense layers (`QDense`, and the pointwise layers on a single pixel) call the requantizer once per output, so `apply`'s saturating path, which typical layers never take, still sits in their output loop. On Thumb-1 (Cortex-M0/M0+) that cost GCC at `-O2` registers its dot product needed, and the L031 MLP ran 36% slower. With `TINYMIND_SPLIT_REQUANTIZER_FORMS`, on by default for GCC on Thumb-1 only, those layers check `Requantizer::oneRounding()` once per layer and run a copy of the loop without that path, which gives the same result. Other compilers and cores measured slower with the split and keep a single loop.

**No sum wraps.** A weight layer checks its biases at the start of every `forward()`. If one leaves the `int32_t` accumulator too little room for the layer's largest possible sum, or the layer has more than 65,793 weights per output, it takes a slower path that sums in 64 bits and limits the result to `int32_t`. Ordinary biases are nowhere near that, and the layer then runs its usual kernel; the check cost 0.1% to 5.5% of whole-model time on the NUCLEO boards, the most on a small MLP, and the extra path 1.2 to 2.5 KB of code.

The other int8 layers (recurrent cells, attention, mixture of experts, neuro-fuzzy, state space, normalization) add their biases, and the rescaled halves of a gate or a state update, in 64 bits and limit the result to `int32_t`, so a bias at the end of the range saturates the output instead of changing its sign. A recurrent cell, router or neuro-fuzzy layer with more inputs than its accumulator can sum does not compile.

## Layer Family

All layers are templated on `<InputType, WeightType, AccumType, OutputType>` (plus shape/size constants). Each carries its own `Requantizer` and accepts caller-owned weight / bias / lookup-table buffers — the same model can be built once on the host and re-used across many MCU targets.

### Core layers

| Header | Layer | Notes |
|---|---|---|
| [`qdense.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qdense.hpp) | `QDense` | Fully-connected; per-tensor weight scale |
| [`qconv2d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qconv2d.hpp) | `QConv2D` | NHWC, VALID padding, per-tensor weight scale |
| [`qdepthwiseconv2d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qdepthwiseconv2d.hpp) | `QDepthwiseConv2D` | **Per-channel** weight scale (TFLite mandates) |
| [`qpointwiseconv2d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qpointwiseconv2d.hpp) | `QPointwiseConv2D` | 1x1 conv, per-tensor weight scale |
| [`qpool2d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qpool2d.hpp) | `QMaxPool2D`, `QAvgPool2D`, `QGlobalAvgPool2D` | Max needs no requantizer (input/output share scale); avg rounds the integer sum. Both take optional padding (TFLite SAME, ONNX pads): a padded tap is no tap, and a padded average divides by its window's input taps. An average's `AccumType` must hold the sum of a window, checked at compile time: `int32_t` holds up to 256x256 int16 or 4096x4096 int8 values, and a larger window needs `int64_t` |
| [`qactivations.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qactivations.hpp) | `qrelu`, `qrelu6`, `qApplyLUT` | Pointwise + 256-entry int8 LUTs for sigmoid / tanh; `clampForRelu` folds the activation into the upstream `Requantizer`'s saturation pass |

Per-channel scales for `QDepthwiseConv2D` are mandatory in TFLite for accuracy reasons (the absolute weight magnitudes vary wildly across depthwise channels). The depthwise layer carries a `Requantizer` array of length `NumChannels`; everything else uses a single per-tensor `Requantizer`.

A depthwise layer with a one-dimensional kernel at stride 1, such as a filter along time over a sensor signal, has a kernel of its own: it lines the samples of a channel up in memory and sums four neighbouring windows at once. On a Cortex-M4 at 100 MHz the 43-sample filter of [`tflite_eegnet_int8`]({{ site.baseurl }}/examples/tflite_eegnet_int8) takes 1.8 ms, where TFLite Micro with CMSIS-NN takes 12.0 ms ([Benchmarks]({{ site.baseurl }}/benchmarks#eegnet-motor-imagery-eeg)).

### Per-channel siblings and composition ops

| Header | Layer | Notes |
|---|---|---|
| [`qconv2d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qconv2d.hpp) | `QConv2DPerChannel` | Same template signature as `QConv2D` but `requantizers[NumFilters]`. Use when ResNet/MobileNet-style accuracy demands per-channel weight scale on the standard conv. |
| [`qpointwiseconv2d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qpointwiseconv2d.hpp) | `QPointwiseConv2DPerChannel` | Per-channel sibling of the 1x1 conv |
| [`qadd.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qadd.hpp) | `QAdd`, `QAddBroadcast`, `QSub`, `QSubBroadcast` | TFLite ADD semantics — `left_shift` plus three (multiplier, shift) triples. Residual skips; `QAddBroadcast` takes a scalar or per-channel operand B (an add of a constant or of a pooled vector); `QSub` / `QSubBroadcast` are TFLite SUB, the same parameters with the rescaled inputs subtracted |
| [`qminmax.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qminmax.hpp) | `QMinMaxBroadcast`, `QReduceMax`, `QArgMax` | TFLite MAXIMUM / MINIMUM (element-wise or broadcast), REDUCE_MAX over a contiguous run of axes, and ARG_MAX (the lowest index among equal maxima); no rescale, as TFLite keeps their operands on one grid |
| [`qprelu.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qprelu.hpp) | `QPRelu` | TFLite PRELU: an int8 slope per channel, per element or for the whole tensor, one Requantizer per branch |
| [`qconvgeneral.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qconvgeneral.hpp) | `QConv2DGeneral` | Dilation and groups: dilated, grouped and depth-multiplier convolutions, one dot product of C / groups channels per kernel tap; TFLite Micro's reference CONV_2D results |
| [`qconvtranspose2d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qconvtranspose2d.hpp) | `QConvTranspose2D` | Transposed convolution (upsampling), per-channel, output size a parameter; each output gathers its taps' dot products, which equals TFLite Micro's TRANSPOSE_CONV with no scratch buffer |
| [`qmul.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qmul.hpp) | `QMul`, `QMulBroadcast` | Single-Requantizer elementwise multiply; `QMulBroadcast` pairs `a[i]` with `b[i % NB]`, a scalar or a per-channel vector (a squeeze-excite gate), as TFLite Micro's broadcasting MUL |
| [`qconcat.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qconcat.hpp) | `QConcat2_2D`, `QConcatSlice`, `QConcatSliceRequantized` | Channel-axis concat with a per-input rescaler; the slices write one input each into its channels of an N-input concat, copied (TFLite Micro's int8 CONCATENATION, on one grid) or rescaled |
| [`qresize.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qresize.hpp) | `QResizeNearest2D`, `QResizeBilinear2D` | TFLite RESIZE_NEAREST_NEIGHBOR (index tables, which the TFLite importer computes as TFLite does in float32) and RESIZE_BILINEAR (TFLite's integer kernel); upsampling for decoders and feature pyramids, no rescale |
| [`qlayout.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qlayout.hpp) | `QSlice`, `QTranspose` | One piece of a split along any axis, and a 4-D permutation; copies on one grid, as TFLite's SPLIT / SPLIT_V and TRANSPOSE |
| [`qbatchmatmul.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qbatchmatmul.hpp) | `QBatchMatMul` | TFLite's int8 BATCH_MATMUL: the product of two activations (an attention layer's Q x K^T), either one stored transposed, a batch of one broadcast, through one Requantizer |
| [`qpad.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qpad.hpp) | `QPad2D` | Constant pad over H and W and, optionally, the channels. Padded cells get the input's `zero_point` so they decode to true zero in the affine domain |

### Normalization

| Header | Layer | Notes |
|---|---|---|
| [`qbatchnorm.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qbatchnorm.hpp) | `QBatchNorm1D`, `QBatchNorm2D` | Per-channel `(multiplier, shift, bias_addend)` triple, built host-side from float `gamma / beta / mean / variance`. Standalone BN that cannot be folded. |
| [`qlayernorm.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qlayernorm.hpp) | `QLayerNorm1D` | Pure-integer layer normalization whose every output is the exact value rounded to the nearest output step: neither the mean nor the variance is rounded, so rows with an outlier and rows that span a single step keep their content. 8- or 16-bit inputs, up to 65,536 features. Per-feature gamma (int16, with an exponent shared by the vector that `quantizeLayerNormGamma` chooses), per-feature beta (int32 in output scale) |
| [`qsoftmax.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qsoftmax.hpp) | `QSoftmax1D` | Two-pass int8 softmax: per-row max-subtract, 256-entry int32 exp LUT, int64 sum, TFLite output convention (scale 1/256, zp -128) |

`foldBatchNorm` (in `qcalibration.hpp`) is the matching host-side helper: fuse a `Conv2D` + `BatchNorm` pair into one fused `Conv2D` **pre-quantization** so the deployed graph never sees a BN layer.

### Quantized recurrent cells

| Header | Layer | Notes |
|---|---|---|
| [`qlstm.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qlstm.hpp) | `QLSTMCell` | Four gates (i, f, g, o) in TFLite ordering. Each gate carries two rescalers into a shared LUT input scale, routes the pre-activation int32 through the sigmoid / tanh LUTs. Cell-state storage `int8_t` (deployable default) or `int16_t` (long unroll horizons, gate `TINYMIND_ENABLE_INT16_ACCUM=1`) |
| [`qlstmsequence.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qlstmsequence.hpp) | `QLSTMSequence` | TensorFlow Lite Micro's integer LSTM (`UNIDIRECTIONAL_SEQUENCE_LSTM`): int16 Q3.12 gates through TFLM's int16 sigmoid and tanh, an int16 cell state on a power-of-two scale with an optional clip, int8 hidden state; a whole sequence, or one `step()` at a time |
| [`qsvdf.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qsvdf.hpp) | `QSVDF` | TensorFlow Lite Micro's integer SVDF (the keyword-spotting models' rank-R factorized dense layer over the last `MemorySize` frames): int8 input and output, an int8 or int16 state in a caller-owned buffer, one frame per `forward()`, `reset()` to TFLM's initial state. A time sum that does not fit int32, or a history value that does not fit an int8 state, takes the nearest value that does. TFLM's wrap, so there, and only there, the outputs differ from TFLM's; an int8 state with a zero point other than 0 can reach that in ordinary use, and the code generator warns about a model that can |
| [`qgru.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qgru.hpp) | `QGRUCell` | Three gates (r, z, n) in canonical ordering. Reset-before-multiply formulation. `(1 - z)` computed exactly in the sigmoid grid as `-z` |
| [`qcfc.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qcfc.hpp) | `QCfCCell` | Closed-form continuous-time (liquid) cell. Backbone trunk + two tanh heads + a sigmoid time-gate + the `(1 - t) * ff1 + t * ff2` interpolation. Regular-sampling deployable form: the elapsed time `ts` is folded into the time-gate-A requantizer and the combined time bias at calibration. Reuses the QGRU `(1 - t) == 128 - t` sigmoid-grid identity |

Standalone single-step cells; the caller owns the time loop and the hidden / cell state buffers. The matching `buildQLSTMParams` / `buildQGRUParams` / `buildQCfCParams` host helpers turn float scales into the gate-by-gate (multiplier, shift) triples.

#### Why the gate LUT output conventions are pinned

Unlike every other activation grid in the library, the sigmoid and tanh **output** conventions used by the recurrent cells are `constexpr` constants in the headers rather than calibration outputs:

```cpp
static constexpr int32_t kQLstmSigmoidZeroPoint = -128;  // scale 1/256
static constexpr int32_t kQLstmTanhZeroPoint    =    0;  // scale 1/128
```

A gate output is always consumed by an elementwise product (`f * c_prev`, `i * g`, `o * tanh(c)`, `z * h_prev`), never by another MAC. Pinning the grid means the scale of each of those products is known at compile time, so `buildQLSTMParams` derives every rescaler in closed form — `sig * tanh / cell_scale` for `i * g`, `sig * tanh / hidden_scale` for the output — instead of needing a measured activation range per product. The cell math is therefore bit-stable across calibrations.

The pinned zero point also makes a gate complement exact. `QGRUCell` needs `(1 - z)`. On the sigmoid grid the centered value of `z` is `z_q - (-128) = z_q + 128`, and `1.0` is 256 units at scale `1/256`, so the centered complement falls out as a subtraction:

```
one_minus_z = 256 - (z_q + 128) = 128 - z_q
```

One subtraction, no second table, and no additional quantization error. `QCfCCell` reuses the identity for its `(1 - t)` time-gate interpolation.

### Quantized attention + FFT

| Header | Layer | Notes |
|---|---|---|
| [`qfft1d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qfft1d.hpp) | `QFFT1D<N>`, `QRFFT1D<N>` | Radix-2 DIT FFT on int16 buffers with Q1.15 twiddle factors. Scaled butterflies (shift-by-1 per stage; total 1/N) keep the working register bounded. `magnitudeSquared` emits int32. Inverse via conjugate trick. `QRFFT1D` is the real-input forward transform: N/2 + 1 bins at about half the work |
| [`qattention1d.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qattention1d.hpp) | `QAttention1D` | Linear (ReLU-kernel) self-attention, int8 counterpart of `selfattention1d.hpp`. ReLU on Q'/K' folded into the requantizer by raising `qmin = zero_point`. With int8 projections an int32 accumulator holds a sequence of up to 33,025 tokens; a longer one does not compile and needs a 64-bit `AccumStorage` |
| [`qattention_softmax.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qattention_softmax.hpp) | `QAttentionSoftmax1D` | Standard softmax attention. Score requantizer folds the `1 / sqrt(d_k)` factor via `qAttentionInvSqrt(P)`. Uses the same 256-entry int32 exp LUT as `QSoftmax1D` |
| [`qmha.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qmha.hpp) | `QMultiHeadLinearAttention1D` | `NumHeads` independent `QAttention1D` heads run sequentially; per-head outputs stacked along the projection axis. Scratch buffers reused across heads |

See the [Transformer Encoder (int8)](https://github.com/danmcleran/tinymind/tree/master/examples/transformer_encoder_int8) example for an end-to-end encoder block (`QLayerNorm1D` → `QAttention1D` → `QAdd` → `QLayerNorm1D` → `QDense` → `qrelu` → `QDense` → `QAdd`).

## Int4 Weights and 16x8 Activations

Two variants of the int8 layers trade bytes for precision in opposite directions.

| Header | Layer | Notes |
|---|---|---|
| [`qint4.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qint4.hpp) | `QDenseInt4`, `QConv2DInt4`, `QDepthwiseConv2DInt4` | int4 weights packed two per byte in TFLite / ONNX nibble order, per-channel scales, int8 activations. Half the weight bytes of int8. A small convolution unpacks its weights onto the stack and runs the int8 kernels, so it runs at int8's speed; with the Arm DSP backend the dense layer runs on SMLAD straight from the packed weights |
| [`qaffine.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qaffine.hpp) | `Requantizer<int64_t, int16_t>` | TFLite's 16x8 scheme: `QDense`, `QConv2D` / `QConv2DPerChannel`, `QDepthwiseConv2D`, `QMaxPool2D` and `QAdd` take int16 activations and int8 weights, and the requantizer computes exactly what TFLite's 64-bit `MultiplyByQuantizedMultiplier` does |
| [`qactivations.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qactivations.hpp) | `qApplyLUT16`, `qSigmoidInt16`, `qTanhInt16` | TFLite's 513-entry interpolated int16 lookup, for sigmoid and tanh on int16 activations; `qSigmoidInt16` / `qTanhInt16` are TFLite Micro's own int16 LOGISTIC and TANH (a 256-entry sigmoid table interpolated on a rescaled input), bit-exact with outputs TFLite Micro produced |
| [`qsoftmax_fixedpoint.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qsoftmax_fixedpoint.hpp) | `QSoftmaxInt16` | TFLite's int16 softmax, bit for bit: it matched every output of 2,400 rows that TFLite's own interpreter produced. Its exp and 1 / (1 + x) tables ship as constants (`qsoftmax16_tables.hpp`); output scale 2^-15, zero point 0. With `QSoftmaxInt16MicroTables` it is TFLite Micro's instead, whose reciprocal table, built in float, differs in two entries |

`QSoftmaxInt16` has TFLite's accuracy too, which falls when a row is long. The exp table ends at -10, and every input further behind the row's largest one still counts as 2/32768. If all inputs but one are that far behind, the largest gets 0.999 of 10 inputs, 0.994 of 100, 0.94 of 1,000 and 0.45 of 20,000, where almost 1 is right. The order of the outputs is not affected.

The ONNX code generator produces either variant from an int8 ONNX Runtime model: `int4_dense` and `int4_conv` requantize the weights to int4 per output channel, and `activation_bits=16` gives every activation a symmetric int16 grid over the range its int8 grid covered, with no recalibration. On [`onnx_digits_int8`]({{ site.baseurl }}/examples/onnx_digits_int8) the int4 model halves the weights to 1,704 bytes, and the 16x8 model's logits are 126 times closer than int8's to the same weights run with float activations, for twice the activation RAM.

The TFLite importer also takes a model TFLite's converter wrote in the 16x8 scheme (`EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8`) and keeps its own int16 grids, clamps and int64 (or int32) biases: convolution, depthwise, dense, `ADD`, max and average pooling, `MEAN`, `SOFTMAX`, `LOGISTIC`, `TANH` and `RELU` match TFLite Micro bit for bit ([importer README](https://github.com/danmcleran/tinymind/tree/master/apps/import_tflite#16x8-models)).

Requantizing trained weights to int4 costs accuracy the training never saw. [`apps/import_onnx/tinymind_qat.py`](https://github.com/danmcleran/tinymind/blob/master/apps/import_onnx/tinymind_qat.py) is quantization-aware training for the int4 options, in PyTorch: it holds every `Conv2d` and `Linear` weight on exactly the grid the code generator will use, with a straight-through gradient, for a few epochs of fine-tuning. On the digits model over training seeds 1 to 10, int4 averages 96.46% with it against 95.11% without it and 96.83% for int8, and it wins on every seed.

## Palettized Weights

[`qpalette.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qpalette.hpp) stores a weight layer as small indices into tables of int8 codes, the layout TFLite Micro's DECODE operator reads for its LUT compression.

| Layer | Notes |
|---|---|
| `QDensePalettized<In, Accum, Out, NumInputs, NumOutputs, Bits, PerChannelTables, TableStride>` | One requantizer per output. Decodes one row at a time onto the stack (four with the Arm DSP backend's four-row kernel) and runs the int8 single-pixel kernel over it; a row longer than `TINYMIND_PALETTE_DECODE_MAX_BYTES` is decoded and summed in pieces |
| `QConv2DPalettized<..., Bits, PerChannelTables, TableStride>` | `QConv2DPerChannel`'s parameters. A tensor of up to `TINYMIND_PALETTE_DECODE_MAX_BYTES` (1,024) weights is decoded whole and the int8 layer runs over it (the pointwise kernels for an unpadded stride-1 1x1 kernel); a larger one is decoded one filter at a time |
| `QDepthwiseConv2DPalettized<..., Bits, PerChannelTables, TableStride>` | `QDepthwiseConv2D` with the `PaletteWeights` storage tag: each channel's taps are decoded before its pixels are swept |

The indices are 1 to 7 bits wide, packed as one big-endian bit stream (element 0 in the top bits of byte 0); a table holds `TableStride` int8 entries (2^Bits by default) and serves one output channel or the whole tensor. Because the table values are int8 codes on the layer's own scales, a palettized layer computes exactly what the int8 layer computes over the decoded weights, with the same biases and requantizers. That makes palettization a post-training step with no recalibration: the code generators' `palette_bits=N` clusters each output channel's int8 codes into at most 2^N groups by exact 1-D k-means (dynamic programming over the sorted distinct codes) and replaces each code by its group's rounded mean. A model whose channels already take few enough distinct codes, such as one trained with weight clustering, is reproduced exactly.

On [`onnx_digits_int8`]({{ site.baseurl }}/examples/onnx_digits_int8), with no retraining:

| | int8 | int4 (QAT) | palettized, 3-bit | palettized, 2-bit |
|---|---:|---:|---:|---:|
| Accuracy | 97.0% | 97.1% | 97.3% | 95.1% |
| Weight bytes | 3,408 | 1,704 | 1,678 | 1,052 |

The 3-bit model compiles to 6,284 bytes of code and read-only data for a Cortex-M0+ at `-Os`.

int4 needs quantization-aware training to keep that accuracy: requantized after training it averages 1.7 points below int8 over 10 seeds. The tables cost 2^N bytes per output channel, so on a layer with few weights per channel they can outweigh the saving. The decoding costs time on every call: the 3-bit model takes 6.3% longer than int8 on a Cortex-M4 with scalar kernels, 10.6% with the Arm DSP backend and 9.6% on a Cortex-M0+, nearly all of it in the dense layer, whose 2,560 weights are decoded at about 5.7 cycles each. The decoded convolution weights cost stack, 528 to 544 bytes more than int8 at the deepest point.

### Models compressed by TFLite Micro

TFLite Micro's compression tool stores a weight tensor in this same layout and inserts a `TFLM_DECODE` operator that rebuilds the int8 tensor in the arena before the layer runs. The TFLite importer reads such a model: it decodes every `TFLM_DECODE` output on the host, and each compressed convolution, depthwise or fully connected layer runs palettized at the tool's index width, so the generated weights take exactly the bytes of TFLM's compressed tensors and the outputs equal TFLM's on the compressed model. TFLM decodes each tensor into its arena; the palettized layers decode on the stack as they read.

On MLPerf Tiny's ResNet-8 with every weight tensor clustered to 16 values per output channel and compressed at 4 bits:

| | Weight bytes | tinymind arena | TFLM arena |
|---|---:|---:|---:|
| Uncompressed | 77,360 | 33,792 | 55,984 |
| Compressed, palettized | 44,056 | 49,152 | 62,160 |
| Compressed, `--decode-luts` | 77,360 | 33,792 | |

A palettized convolution decodes one filter at a time and reads its whole input for each, so the memory planner cannot let it write over its input; `--decode-luts` (`lut_palettes=False`) stores the decoded int8 weights instead when RAM matters more than flash. Only the LUT method is supported (TFLM's Huffman and pruning compressors are not implemented), and two layouts are refused because TFLM's kernel ignores the table axis in the metadata and decodes them as other weights than were encoded: one table on a per-channel tensor, and tables along another axis than the quantized dimension. The [importer's README](https://github.com/danmcleran/tinymind/blob/master/apps/import_tflite/README.md#compressed-models-tflm_decode) has the details.

## Weight Blobs

A generated model normally holds its weights as `constexpr` arrays in `model.hpp`, so new weights mean a new firmware build. With `weights_blob=True` the code generators (ONNX, TFLite, PyTorch) write a `model.hpp` with no trained value in it. Every value that training can move is a member of a `ModelParams` struct: weights, biases, requantizers, zero points, `QAdd` and softmax parameters, activation tables, pooling clamps, and the model's input and output grids. The generated `bindWeights(blob, size, params)` fills that struct from a weight blob at run time, and `forward(params, input, output, arena)` runs the model with it. A model retrained with the same architecture ships as a new blob, over the air or from another flash bank, and the code stays as it is.

[`qweightblob.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qweightblob.hpp) holds what `bindWeights` uses: the header check, a 16-entry-table CRC-32 (zlib's), and field decoders. The blob has a 32-byte little-endian header: the magic `TMWB`, a format version, a layout hash of the architecture, the payload size, a model version of the writer's choosing, and CRC-32s of the payload and of the header. `bindWeights` returns a `WeightBlobStatus` for each way a blob can be wrong:

| Status | Cause |
|---|---|
| `TooSmall` | shorter than its header and announced payload |
| `BadMagic`, `BadHeaderCrc` | not a blob, or a corrupt header |
| `UnsupportedVersion` | a format version this code does not read |
| `LayoutMismatch` | built for another architecture (layer kinds, shapes, field kinds and counts; not names or values) |
| `BadPayloadSize`, `BadPayloadCrc` | a payload of the wrong size, or corrupt |
| `ParameterOutOfRange` | a requantizer with a negative multiplier, a shift outside [-31, 31] or qmin above qmax, an add shift above 22, a softmax shift outside [0, 31], or a zero point outside int8 |

Anything but `Ok` leaves the params unusable, so a device keeps the previous `ModelParams` until a new blob binds. The int8 arrays (weights, palette indices and tables, activation tables) are read in place, so they stay in flash and the blob must stay where it is. int32 values and requantizers are decoded byte by byte into `ModelParams` in RAM, so the blob needs no alignment and the host's endianness does not matter. In blob mode palette tables always have 2^Bits entries, so no index can read past its table. CRC-32 detects corruption, not tampering: a blob from an untrusted channel should be authenticated by the update mechanism before it is bound. On the host, `weights_blob(layers, layout_hash=...)` writes a blob and refuses records whose architecture differs from the deployed code's `kModelLayoutHash`; the TFLite importer's command line does the same with `--blob-for HASH`.

On [`onnx_digits_int8`]({{ site.baseurl }}/examples/onnx_digits_int8) the blob is 4,316 bytes, `ModelParams` takes 892 bytes of RAM on Arm, and the code bound to it is 4,484 bytes on a Cortex-M0+ at `-Os`. Bound to the blob of the QAT-trained model (the same architecture, other weights), the code computes exactly what that model's own `constexpr` build computes. Binding takes 72k cycles on a Cortex-M4 (0.7 ms at 100 MHz), 57k on a Cortex-M7 (0.14 ms at 400 MHz) and 109k on a Cortex-M0+ (3.4 ms at 32 MHz), mostly the CRC. The bound model is slower than the `constexpr` one because the compiler can no longer fold the parameters: 6.9% on a Cortex-M4 with scalar kernels, 6.7% with the Arm DSP backend (5.4% and 8.1% on a Cortex-M7) and 8.7% on a Cortex-M0+ at `-O3`. `weights_blob` covers int8 activations with int8 or palettized weights; it excludes `activation_bits=16`, int4 weights and streaming.

## Detection Post-Processing

An SSD-style detector ends in two int8 heads, box encodings (y, x, h, w relative to an anchor) and class scores, and TensorFlow Lite runs its `TFLite_Detection_PostProcess` custom operator on them: decode each box against its anchor, then non-maximum suppression. TFLite Micro's kernel takes float inputs, so an int8 model dequantizes both heads first and the kernel works in float. [`qdetection.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qdetection.hpp) reads the int8 heads and produces TFLite Micro's outputs exactly:

```cpp
typedef tinymind::QDetectionPostProcess<NumAnchors, NumClasses + 1, NumClasses,
                                        10, /*RegularNms*/ false> Post;
// Host: buildQDetectionCenterTable(boxScale, boxZp, 10.0f, center) (y_scale = x_scale = 10)
// and buildQDetectionHalfSizeTable(boxScale, boxZp, 5.0f, halfSize) (h_scale = w_scale = 5).
static double center[256];
static double halfSize[256];
const Post post = {{center, center, halfSize, halfSize, anchors,
                    scoreScale, scoreZp, scoreThresholdQ, 0.6f}};
static Post::Scratch scratch;   // 29 bytes per anchor
Post::OutputType detections;    // boxes, classes, scores, count
post.forward(boxHead, scoreHead, detections, scratch);
```

- **Decoding** follows TFLite Micro's arithmetic: `ycenter = y / y_scale * anchor_h + anchor_y` in double, rounded to float, and `half_h = 0.5 * exp(h / h_scale) * anchor_h`. `y / y_scale` and `0.5 * exp(...)` are read from 256-entry tables indexed by the int8 encoding, built on the host with the same double arithmetic, so a decode is four double multiplies and two double adds and the target needs no `<cmath>`. A box is decoded the first time suppression or the output needs it, and its area is computed then, once.
- **Scores stay int8.** Dequantizing is strictly increasing, so thresholding, sorting and suppression compare int8 values. `qDetectionScoreThreshold` turns the float threshold into the smallest int8 score kept, ties in int8 are ties in float, and the sort is a stable counting sort over the 256 values, which keeps TFLite Micro's tie order (anchor order). Only reported scores are dequantized.
- **Fast and regular NMS.** The fast form suppresses over each anchor's best class (the first of equal ones); the regular form suppresses each class on its own (at most `DetectionsPerClass`) and keeps the `MaxDetections` best, ties in the order they were found.
- **Validity.** TFLite Micro fails the operator if any decoded box is empty. `qDetectionBoxesAlwaysValid` checks on the host that no int8 encoding can produce one for any anchor, so `forward()` does not repeat the check.
- **Limits.** One class per detection in the fast form (`max_classes_per_detection` 1, what SSD exports use): TFLite Micro's kernel writes a second class per detection at the wrong output offset.

The TFLite importer maps the `TFLite_Detection_PostProcess` operator at the end of an int8 detector onto this layer: the generated `forward(input, detections, arena)` fills a `ModelDetections`, with the anchors and tables as constants and the scratch planned into the arena, where it reuses the trunk's dead activations (see the [importer README](https://github.com/danmcleran/tinymind/tree/master/apps/import_tflite#detection-models)).

On the board (`benchmarks/tier1_onboard`, `IMG=detect`, cycles per call at `-O3`):

| | Cortex-M4 (F411, 100 MHz) | Cortex-M7 (H753, 400 MHz) | Cortex-M0+ (L031, 32 MHz) | Scratch |
|---|---:|---:|---:|---:|
| 192 anchors x 3 classes, fast NMS | 75,411 (0.75 ms) | 48,447 (0.12 ms) | 616,184 (19.3 ms) | 6,632 B |
| 192 anchors x 3 classes, regular NMS | 88,855 (0.89 ms) | 52,723 (0.13 ms) | 700,163 (21.9 ms) | 6,180 B |
| 1,917 anchors x 90 classes (SSD MobileNet v1), fast NMS, every anchor a candidate | 3,663,992 (36.6 ms) | 2,399,863 (6.0 ms) | | 56,656 B |

The unit tests compare every count, box, class and score with TFLite Micro's on 44 input sets over eleven configurations: both forms, with and without a background column, a box stride of 6, a per-class limit, coarse score grids with many ties, identical boxes at an IoU threshold of 1, scores on the threshold, and four different y, x, h and w scales. Swapping the tie order, suppressing at an IoU equal to the threshold, moving the threshold by one step, taking the last of equal classes, decoding in float, reading a center table for the wrong coordinate, giving both boxes of a pair the same area or dropping one of the class scan's running maxima each fails them.

## FOMO Centroid Detection

A FOMO model (Edge Impulse's "Faster Objects, More Objects") detects objects as points rather than boxes. It ends in a softmax over the classes of every cell of a coarse grid, typically the input downscaled 8 times, with class 0 the background. [`qfomo.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qfomo.hpp) turns that int8 map into detections:

```cpp
typedef tinymind::QFomoDecoder<GridHeight, GridWidth, Classes, /*MaxDetections*/ 10> Decoder;
const Decoder decoder = {/*threshold*/ 0, /*minCells*/ 1, /*connectDiagonals*/ false};  // 0 = probability 0.5
static Decoder::Workspace workspace;     // 3 bytes per cell
tinymind::QFomoDetection found[Decoder::MaxDetections];
const std::size_t n = decoder.decode(output, found, workspace);
// found[k]: class, best score, cells, centroid (y, x) in 1/256 cell;
// tinymind::qFomoToPixels(found[k].x, 8) is the centroid in input pixels.
```

- **A cell's class** is its best foreground score (the lower class on ties); the cell counts when that score is at least the threshold. The background's own score plays no part. Scores are compared as stored, so a probability threshold of t/256 is the int8 value t - 128.
- **Groups** are touching cells of the same class, 4-connected or, with `connectDiagonals`, 8-connected; a group smaller than `minCells` is dropped. Each group is one detection: its class, its best score, its size and its centroid, the cell centres weighted by their probabilities, rounded to 1/256 of a cell.
- **Order and limit.** Detections come strongest first, groups of equal score in raster order of their first cell, and only the `MaxDetections` strongest are kept.
- **Memory.** The decoder is the threshold and two flags; the caller's workspace holds a byte of class and a two-byte stack entry per cell, so the flood fill needs no recursion and no allocation.

The importers turn a model's per-cell softmax into a `QSoftmaxFixedPoint1D` over one row per cell (TFLite's `SOFTMAX` over the last axis of `[1, H, W, C]`, ONNX's `Softmax` over the channels of `[1, C, H, W]`), and `fomo=N` (`--fomo N` on the TFLite importer's command line) also writes `ModelFomoDecoder`, the decoder for the model's grid keeping at most N detections. The unit tests check groups, connectivity, centroids, thresholds, ties and the limit by hand; the TFLite importer's tests check that a FOMO-shaped model's outputs equal TFLite Micro's and that the decoder gives what its Python mirror (`fomo_decode` in the code generator) gives on them under five settings. Making the threshold exclusive, dropping vertical neighbours, truncating the centroid, counting the background, reversing either tie order or running the softmax over the whole map each fails them.

## Test-Time Adaptation

A convolution whose BatchNorm was folded into it at export no longer renormalizes its output, so when the input distribution moves (a sensor's gain or offset drifts, the lighting changes, a microphone is swapped) the shift passes straight through the network. FORGE (Rehan et al., "FORGE: Forward-Only Test-Time Adaptation for Integer-Only Vision Models on Microcontrollers", TMLR 2026) restores the renormalization at test time: it keeps a running mean and variance of each channel of a folded convolution's output and maps them back onto the channel's clean-data statistics, with no gradients and no weight changes. On ResNet-20 and CIFAR-10-C it lifts int8 accuracy from 50.4% to 71.3%.

[`qtta.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qtta.hpp) does the same in integer arithmetic. The paper's reference firmware recalibrates in float, on dequantized activations, after convolutions that run without their ReLU clamp; here instead:

- The statistics are taken on the int32 accumulator, before the requantizer clamps it, so a fused ReLU (as in every imported TFLite and ONNX model) does not bias them. A scalar pass recomputes the accumulator of every `PixelStep`-th output pixel, which costs about 1/`PixelStep` of the layer's multiply-accumulates while adapting.
- The correction acc' = a (acc - running mean) + target mean, with a = sqrt(target variance / running variance) clamped to [1/16, 8], folds exactly into each channel's requantizer (its multiplier times a) and bias (plus target mean / a - running mean). The adapter holds those in RAM and points the layer at them, so the layer runs its usual kernel.
- The targets are measured from clean frames by `QTTACalibrator`, with the same estimator the adapter runs (the mean of per-frame means and of per-frame variances), so a clean stream leaves the layer where it was and no between-frame variance term is left over at a batch size of one. The accumulators may take any int32 value; a standard deviation above about 1.9 * 10^8 is held at that limit.

```cpp
typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 10, 10, 3, 3, 3, 1, 1, 16> Conv;
Conv conv = {weights, biases, 0, requantizers};   // a writable layer object

// Once, on clean data (host or device):
tinymind::QTTACalibrator<Conv, 4> calib;
calib.reset();
for (const int8_t* frame : cleanFrames) calib.observe(conv, frame);

// On the device, per frame, before the layer runs:
static tinymind::QTTAAdapter<Conv, 4> tta;
tta.attach(conv, calib.targets, 7);  // EMA momentum 2^-7
tta.observe(conv, input);
tta.update();
conv.forward(input, output);
```

Adapt layers in forward order, each observed on the input it is about to receive. `reset()` returns a layer to its source parameters. Supported layers are `QConv2DPerChannel`, `QDepthwiseConv2D` and `QPointwiseConv2DPerChannel` with int32 accumulators. A layer that cannot be changed (a generated model's layers are `constexpr`) is adapted with `init(layer, targets, shift)` instead of `attach()`, running a copy of the layer whose requantizers and biases point at the adapter's. The importers do this for you: `--adapt` (TFLite) or `adapt=[...]` (any importer's code generation) adds `calibrate()`, `initAdaptation()` and `forwardAdapted()` to the generated model; `forwardAdapted(..., false)` runs a frame on the adapted parameters without observing it, at `forward()`'s cost. On the NUCLEO-F411RE, observing a frame of the `onnx_digits_int8` model with its four convolutions adapted at pixel step 4 costs 132k cycles at -O3 on top of `forward()`'s 235k (scalar) or 162k (Arm DSP backend), because the observing pass is scalar code whichever backend the layers use; the adaptation holds 1,344 bytes of RAM and its targets 640. The pixel step sets the cost (386k cycles at step 1 and 214k at step 2, in an earlier version where step 4 took 122k), and observing one frame in N divides it by N. On the NUCLEO-H753ZI (Cortex-M7, 400 MHz) observing costs 77k cycles on top of `forward()`'s 131k (scalar) or 99k (Arm DSP backend). The figures are in `benchmarks/tier1_onboard`. On a small quantized conv, depthwise and pointwise chain with its input under a gain of 0.6 and an offset of 0.25, `forwardAdapted()` keeps the logits within 0.79 steps of the clean ones on average, against 3.55 for the shipped model. On real data, the `onnx_digits_int8` example (`make drift`) reads the optical digits through a simulated drift of the sensor's gain and offset: over 20 drifts the shipped model averages 92.0% (worst 69.6%) and the adapted one 96.6% (worst 94.9%), and on undrifted digits the adaptation costs nothing (97.0% shipped, 97.2% adapted). Adaptation can still hurt a stream that has not shifted; the paper gates it on whether it raises the classifier's mean confidence over a first window of frames, which is left to the application. The unit tests check that adapted outputs on frames shifted by x' = g x + o reproduce the clean outputs to within one step, including through a fused ReLU.

## Uncertainty Gating

[`quncertainty.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/quncertainty.hpp) decides from a classifier's own output whether to act on a prediction or to abstain. It needs no extra trained parameters and no floating point.

| Piece | What it does |
|---|---|
| `qMarginUncertainty` | 255 minus the gap between the two largest int8 outputs (65535 minus it for int16), so a larger score is less certain; also returns the predicted class |
| `qMaxProbUncertainty` | 127 minus the largest softmax output (32767 for int16): on TFLite's int8 softmax grid, 255 - 256 p_max |
| `QScoreHistogram` | counts scores on clean data and gives the split-conformal threshold for an abstention rate alpha: with calibration and test frames exchangeable, at most a fraction alpha of clean frames score above it; 256 bins of `uint16_t` take 512 bytes, so it can be filled on the device |
| `QStreamingQuantile` | tracks the score a chosen fraction of frames lies above, one frame at a time, with the stochastic quantile rule; its steps are exact (24 fractional bits), so a budget as small as 1/65536 works |
| `QAbstentionGate` | abstains when a score is above its threshold and keeps a moving average of its abstention rate |

There are two ways to use the threshold. A fixed threshold from clean data keeps clean abstention at or below alpha, and under a distribution shift the abstention rate climbs above alpha: `QAbstentionGate`'s moving average is then a drift alarm. A tracked threshold (`QStreamingQuantile`) follows whatever the device sees and holds the abstention rate near the chosen budget, so the device abstains on its least certain frames instead.

```cpp
#include "quncertainty.hpp"

tinymind::QScoreHistogram<256> hist;                  // clean calibration frames
for (/* each clean frame */;;)
{
    model::forward(frame, out, arena);
    hist.add(tinymind::qMarginUncertainty(out, model::kModelOutputSize));
}
tinymind::QAbstentionGate gate;
gate.init(hist.conformalThreshold(6554u), 6u);        // alpha = 0.1, rate over ~64 frames

std::size_t cls;
model::forward(frame, out, arena);
if (!gate.abstain(tinymind::qMarginUncertainty(out, model::kModelOutputSize, &cls)))
{
    act(cls);
}
// gate.rateQ16 well above 6554: the inputs no longer look like the clean data.
```

The code generators write `modelUncertainty(output, predicted)` into `model.hpp` with `uncertainty=True` (`--uncertainty` on the TFLite importer): the max-probability score when the model ends in a softmax, the margin otherwise. These single-frame scores are the confidence part of TCUQ (Lamaakal et al., arXiv 2508.12905).

### Temporal uncertainty

A stream adds information a single frame lacks: a classifier that is out of its depth tends to change its mind from one frame to the next even while each frame looks confident. `QTemporalUncertainty<Classes, Features, T>` keeps the last four frames and computes four integer features for each new one (Q16, 0 to 1):

| Feature | What it measures |
|---|---|
| disagreement | Jensen-Shannon divergence between this frame's probabilities and those 1, 2 and 4 frames back |
| drift | cosine drift of a feature vector (a hidden layer's output) at the same lags; 0 when `Features` is 0 |
| flips | how often the predicted class differs at those lags |
| confidence | 1 - the largest probability |

Lags 1, 2 and 4 are weighted 4, 2 and 1. A logistic map turns the four features into a score in [0, 255], so it goes into the same `QScoreHistogram<256>` and `QAbstentionGate` as the single-frame scores. Its weights come from `apps/uncertainty/tinymind_uncertainty.py`, which computes the same features bit for bit on recorded frames labelled 1 (wrong or out of distribution) or 0, fits the map, and writes the weights as a header. Unlike TCUQ, the confidence is a fourth input to the logistic map rather than blended in afterwards, so one fit sets the balance.

```cpp
#include "quncertainty.hpp"
#include "uncertainty_combiner.hpp"   // written by tinymind_uncertainty.py

tinymind::QTemporalUncertainty<model::kModelOutputSize, 32> tcuq;  // 32 hidden features
tcuq.init(-128, kHiddenZeroPoint);  // softmax zero point, feature zero point
tcuq.setCombiner(kUncertaintyWeights, kUncertaintyBias);

std::size_t cls;
const uint8_t score = tcuq.update(probabilities, hidden, &cls);
if (!gate.abstain(score))
{
    act(cls);
}
```

The probabilities are a softmax output as stored (zero point -128 on TFLite's int8 grid). Memory is four frames of `Classes + Features` values plus `3 * Classes` 32-bit words of scratch. `observe()` and `update()` take an optional fourth argument, a Q16 confidence that replaces 1 - p_max: pass the logit margin (`qMarginUncertainty(logits, n) * 257`), since an int8 softmax saturates near a probability of 1 and ties many confident frames.

On the optical digits watched for 6 noisy frames each ([`onnx_digits_int8`]({{ site.baseurl }}/examples/onnx_digits_int8#uncertainty-on-a-stream), `make uncertainty`), the temporal score with the margin as its confidence ranks wrong predictions at an AUROC of 0.950, against 0.939 for the margin alone and 0.891 for max-softmax, and keeps its lead under drift (0.924 against 0.912 and 0.891 in drift episodes). The gain in accuracy at a fixed abstention rate is smaller, half a point at 10%.

## Autoencoder Reconstruction Error

An autoencoder is a network trained to copy normal data through a narrow middle layer. It copies an anomaly badly, so the distance between its input and its output is an anomaly score, learned from normal data alone. `QReconstructionError` in [`qanomaly.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qanomaly.hpp) computes that distance from a quantized model's input and output.

The two sit on different int8 grids, so the stored values cannot simply be subtracted. The scorer first brings the input onto the output's grid with a Q20 multiplier, then returns the root mean squared error as a `uint16_t`: in 1/256 of an output step for int8 models, in whole steps for 16x8 models, and 65535 for anything larger. It is integer-only and needs no memory beyond the input, which `forward()` leaves unchanged.

The importers write it into `model.hpp` with `reconstruction=True` (`--reconstruction` on the TFLite importer):

```cpp
#include "model.hpp"          // generated with reconstruction=True
#include "quncertainty.hpp"   // the threshold and the gate

tinymind::QScoreHistogram<1024> hist;                 // held-out normal frames
for (/* each normal frame */;;)
{
    model::forward(frame, out, arena);
    hist.add(model::modelReconstructionError(frame, out) >> 4);
}
tinymind::QAbstentionGate gate;
gate.init(hist.conformalThreshold(655u), 6u);         // at most 1% false alarms

model::forward(frame, out, arena);
if (gate.abstain(model::modelReconstructionError(frame, out) >> 4))
{
    raiseAlarm();
}
```

The shift trades resolution for histogram bins: 1,024 bins of 1/16 step cover errors up to 64 output steps, and larger ones share the last bin. The bound on false alarms is `QScoreHistogram`'s, and holds when the calibration frames and the frames seen later are exchangeable. To score a clip of several windows by its mean squared error, pass the total on from window to window, `total = kModelReconstruction.squaredError(frame, out, n, total)`, and the last one to `score(total, count)`. The total stops at the largest 64-bit value, so a clip has no length limit.

The generators refuse a model whose output does not have its input's shape, one that ends in a softmax, an argmax or detections, and a ratio of input to output scale above 8, where the output could not cover the input's range. The ONNX importer also refuses a model that maps a multi-channel image to a vector or back, because the generated model keeps the image in NHWC order and the vector in the graph's order. Weight blobs, whose grids are known only once a blob is bound, and streaming models are not covered. On the host, `reconstruction_scores()` in `tinymind_model_codegen.py` computes the same scores bit for bit.

On the optical digits ([`tflite_autoencoder_digits_int8`]({{ site.baseurl }}/examples/tflite_autoencoder_digits_int8)), an int8 autoencoder trained on the digits 0 to 4 ranks the digits 5 to 9 above them with an AUROC of 0.962, against 0.898 for a full-covariance Gaussian on the same pixels. The Gaussian is better at pixel noise (0.999 against 0.946), so the kind of anomaly decides which detector to use. The score of 64 values takes 2,209 cycles on the Cortex-M0+ and 1,141 on the Cortex-M4.

For a variational autoencoder, export the path through the latent mean: that is a plain autoencoder, and its reconstruction error is the score to use.

## A Minimal int8 Pipeline

```cpp
#include "qaffine.hpp"
#include "qdense.hpp"
#include "qactivations.hpp"

typedef tinymind::QDense<int8_t, int8_t, int32_t, int8_t, 2, 4> Fc1;
typedef tinymind::QDense<int8_t, int8_t, int32_t, int8_t, 4, 1> Fc2;

Fc1 fc1;
fc1.weights          = kFc1Weights;       // host-calibrated int8 row-major
fc1.biases           = kFc1Biases;        // int32, scale = s_in * s_w1
fc1.input_zero_point = kInputZeroPoint;
fc1.requantizer      = /* (multiplier, shift, hidden_zp, -128, 127) */;

Fc2 fc2;
fc2.weights          = kFc2Weights;
fc2.biases           = kFc2Biases;
fc2.input_zero_point = kHiddenZeroPoint;
fc2.requantizer      = /* (multiplier, shift, logit_zp, -128, 127) */;

int8_t  input_q[2], hidden_q[4], logit_q[1], output_q[1];
fc1.forward(input_q, hidden_q);
tinymind::qreluBuffer(hidden_q, 4, kHiddenZeroPoint);   // ReLU = clamp at zero_point
fc2.forward(hidden_q, logit_q);
output_q[0] = tinymind::qApplyLUT(logit_q[0], sigmoidLUT);
```

Every value on this path is integer. The `Requantizer` triples and the sigmoid LUT are computed once on the host (or by an offline tool) and embedded as `const` data on the MCU. See [PyTorch -> tinymind int8 (XOR)]({{ site.baseurl }}/getting-started/pytorch-quant-xor) for the full end-to-end example with PyTorch training, calibration, and weight emission.

## Activation Functions

ReLU and ReLU6 are clamps in the integer domain. Two ways to apply them:

1. **Pointwise**: `qreluBuffer(buf, n, zero_point)` (and `qrelu6Buffer(..., q_six)`) loop over the buffer and clamp.
2. **Fused**: `clampForRelu(zero_point, qmin, qmax)` raises the upstream `Requantizer`'s `qmin` to `zero_point` so the saturation step that already runs at the end of the upstream layer covers the activation. No second pass over the buffer — this is what TFLite and CMSIS-NN do.

Sigmoid and tanh use **256-entry int8 lookup tables**. The host-side builders (`buildQSigmoidLUT`, `buildQTanhLUT`) walk every int8 input value, dequantize via the input's `(scale, zero_point)`, apply the float reference, and requantize into the destination tensor's grid. Runtime lookup is a single load:

```cpp
int8_t sigmoidLUT[tinymind::kQActivationLUTSize];   // 256 bytes
tinymind::buildQSigmoidLUT(input_scale, input_zp,
                           1.0f / 256.0f, -128,     // covers (0, 1) at full int8 res
                           sigmoidLUT);
int8_t y = tinymind::qApplyLUT(x, sigmoidLUT);
```

GELU uses the same table form: `buildQGeluLUT(input_scale, input_zp, output_scale, output_zp, approximate, lut)` builds the table TensorFlow Lite's int8 GELU kernel builds, exact (erf) or with the tanh approximation, entry for entry. Both importers emit it for a GELU layer (TFLite's `GELU`, ONNX's opset-20 `Gelu`). The output range is about [-0.17, max input], so its grid comes from calibration.

ELU, `x` above zero and `alpha * (exp(x) - 1)` below, is a table too: `buildQEluLUT(input_scale, input_zp, output_scale, output_zp, alpha, lut)`. Neither TFLiteConverter nor ONNX Runtime quantizes ELU. Both leave it in float between a dequantize and a quantize step, which calls `exp` for every negative value at run time; the importers replace the three steps with one 256-byte table that gives the same int8 result for every input. Networks for EEG signals such as EEGNet use ELU; [this example]({{ site.baseurl }}/examples/tflite_eegnet_int8) runs one. The output range is [-alpha, max input], so its grid comes from calibration as well.

The LUTs themselves are pure data — drop them into flash on the MCU and the inference binary needs neither `<cmath>` nor float math.

## Calibration

[`cpp/include/qcalibration.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/include/qcalibration.hpp) gives you the host-side bridge from a float reference to the integer constants the deployable binary consumes. All helpers gated on `TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD` so the deployable inference binary never pulls in float math.

### Range estimation

| Helper | Purpose |
|---|---|
| `RangeObserver` | Streaming min/max accumulator. Sweep the float model over a representative dataset |
| `PercentileObserver` | Records every sample. `rangeAtPercentile(lo_pct, hi_pct, ...)` for outlier-clipped bounds. Use on heavy-tail activations (post-softmax, large-receptive-field conv) so a handful of extreme samples do not waste the int8 grid |
| `KLDivergenceObserver` | TensorRT-style entropy calibration. Two passes (`observeAbsRange`, `observeHistogram`); `computeThreshold` sweeps T in `[128, 2048]` over a 2048-bin histogram and returns the T that minimizes KL between the clipped float distribution and its int8-quantized form. Output absmax feeds `computeAffineParamsSymmetric` |

### Affine fit + quantize

| Helper | Purpose |
|---|---|
| `computeAffineParamsAsymmetric(fmin, fmax, qmin, qmax)` | Activation calibration. Extends the range to include zero so `zero_point` lands on the grid |
| `computeAffineParamsSymmetric(fmin, fmax, qmax_signed)` | Weight calibration. `zero_point = 0`, `qmax_signed = 127` |
| `computePerChannelSymmetricScales(weights, num_channels, ...)` | Per-channel weight scales for depthwise / `QConv2DPerChannel` |
| `quantize<DstStorage>(x, scale, zp, qmin, qmax)`, `quantizeBuffer(...)` | Float → int8 with `std::lround` rounding, and saturation to `[qmin, qmax]` and to the output type |

### Rescaler / composition

| Helper | Purpose |
|---|---|
| `buildRequantizer<DstStorage>(s_in, s_w, s_out, out_zp, qmin, qmax)` | Standard per-layer requantizer |
| `buildRescaler(s_in, s_out, out_zp, qmin, qmax)` | Pure rescale (no weight component) — for `QConcat2_2D` / `QPad2D` |
| `buildQAddParams(s_a, s_b, s_out, left_shift = 20)` | TFLite ADD's three (multiplier, shift) triples around a fixed `left_shift` |
| `buildQMulRequantizer(s_a, s_b, s_out, out_zp, qmin, qmax)` | Elementwise multiply requantizer |

### Folding + equalization

| Helper | Purpose |
|---|---|
| `foldBatchNorm(conv_w, conv_b, bn_gamma, bn_beta, bn_mean, bn_var, eps, ...)` | Fold a `Conv2D` + `BatchNorm` pair into one fused `Conv2D` pre-quantization. Deployed graph never sees a BN layer |
| `crossLayerEqualizeDense(W1, b1, W2, in, mid, out)` | Nagel-paper cross-layer equalization. Per intermediate channel `c`, compute `r1 = max\|W1[c, :]\|`, `r2 = max\|W2[:, c]\|`, `s = sqrt(r1 / r2)`, scale `W1[c, :] /= s; b1[c] /= s; W2[:, c] *= s`. Output preserved under ReLU / identity (positively homogeneous). Zero-row channels skipped |
| `crossLayerEqualizeConv2D(...)` | Same equalization, conv variant |

### Normalization + softmax + RNN + FFT host params

| Helper | Purpose |
|---|---|
| `buildQBatchNormChannelParams(gamma, beta, mean, var, eps, in_scale, out_scale, ...)` | Per-channel int32 triple for standalone `QBatchNorm` (when fold is not appropriate) |
| `buildQSoftmaxExpLUT(in_scale, lut_out)` | 256-entry int32 exp table for `QSoftmax1D` |
| `QLSTMScales` / `QLSTMParams` / `buildQLSTMParams` / `quantizeQLSTMBiases` | Decompose per-gate float scales into the (multiplier, shift) triples `QLSTMCell` consumes |
| `QGRUScales` / `QGRUParams` / `buildQGRUParams` / `quantizeQGRUBiases` | Same for `QGRUCell` |
| `QCfCScales` / `QCfCParams` / `buildQCfCParams` / `quantizeQCfCBias` / `quantizeQCfCTimeBias` | Build the `QCfCCell` requantizer triples (with `ts` folded into time-gate-A) and the int32 backbone / head / combined-time biases |
| `buildQFFTTwiddles(n, cos_out, sin_out)` | Q1.15 sin/cos table for `QFFT1D` and `QRFFT1D` |
| `QAttention1DScales` / `QAttentionSoftmaxScales` / `qAttentionInvSqrt(P)` | Score-scaling helper for softmax attention |

### Unusable scales

A scale has to be finite and above zero. With any other scale (0, a negative number, an infinity, a NaN) a layer's output says nothing about its input, and nothing on the device can notice. The host-side functions report it:

- Functions that write tables or parameters through a pointer or a reference (`buildQLSTMParams`, `buildQSigmoidLUT`, `buildQDetectionCenterTable`, `quantizeQGRUBiases` and so on) return `false` for such a scale, and for a NaN or an infinity among the coefficients or biases they convert. What they write then is defined but of no use.
- Functions that return their result by value (`buildRequantizer`, `buildRescaler`, `buildQMulRequantizer`, `buildQAddParams`, `computeAffineParams*`) cannot report it. Test the scale with `isUsableScale(scale)` from `qaffine.hpp`.
- A reversed range (`fmin` above `fmax`, or `qmin` above `qmax`) makes `computeAffineParamsAsymmetric` return a NaN scale. An end given as 0 is not reversed: `(0, fmax)` with a negative `fmax` is what a ReLU makes of inputs that are all negative, and gives the grid of an all-zero tensor.
- A NaN among the calibration samples or weights is kept, not skipped: the three observers, `computeAffineParams*`, `computePerChannelSymmetricScales` and `quantizeInt4PerChannel` then give a NaN, which `isUsableScale` refuses.

```cpp
const tinymind::AffineParams out = tinymind::computeAffineParamsAsymmetric(obs.min_value, obs.max_value, -128, 127);
if (!tinymind::isUsableScale(out.scale) || !tinymind::buildQSigmoidLUT(in.scale, in.zero_point, out.scale, out.zero_point, lut))
{
    // The calibration data or the model holds a NaN or an infinity.
}
```

Typical workflow:

1. Train the model in float (PyTorch, NumPy, whatever).
2. Sweep a representative input set through the float forward pass; pipe each tensor's activations through a `RangeObserver`.
3. Call `computeAffineParamsAsymmetric` per activation tensor; `computeAffineParamsSymmetric` per weight tensor (`computePerChannelSymmetricScales` for depthwise).
4. `quantizeBuffer` weights to int8; quantize biases as `int32` at `bias_scale = input_scale * weight_scale`.
5. `buildRequantizer` for each layer; emit the resulting `(multiplier, shift, zero_point)` triple as a constant.
6. (For sigmoid / tanh / GELU / ELU) `buildQSigmoidLUT` / `buildQTanhLUT` / `buildQGeluLUT` / `buildQEluLUT` and emit the 256-byte table as a constant.
7. The MCU binary defines `TINYMIND_ENABLE_QUANTIZATION=1, TINYMIND_ENABLE_FLOAT=0, TINYMIND_ENABLE_STD=0` and consumes the embedded constants.

The `examples/pytorch_quant/xor/` tutorial walks through the full pipeline, including the bit-identical Python `lround` shim that matches the C++ `std::lround` rounding.

## Deployment Footprint

The int8 path's flash story is roughly **4x smaller weights** plus a small fixed overhead for the `Requantizer` tables versus a `float` pipeline of the same shape. RAM scales similarly for activations (int8 vs float32). Compared against the existing Q8.8 (`QValue<8, 8, true>`) pipeline, weights are 2x smaller and activations are 2x smaller, with the bonus that the layer-to-layer rescale lets each tensor pick its own dynamic range instead of every value sharing the Q8.8 grid.

A side-by-side comparison runs in [`examples/kws_cortex_m_int8/`](https://github.com/danmcleran/tinymind/tree/master/examples/kws_cortex_m_int8) — same MobileNet-style depthwise-separable pipeline as the float `examples/kws_cortex_m/`, same CSV cycle/byte report format, every layer replaced with its `Q*` counterpart. See the [Keyword Spotting CNN (int8)]({{ site.baseurl }}/getting-started/keyword-spotting-int8) walkthrough for what the numbers look like.

## SIMD acceleration

ISA-capability-gated SIMD specializations live inside the inner reduction loop of `QDense`, `QConv2D`, `QConv2DPerChannel`, and both `QPointwiseConv2D` variants. Every gate defaults to `0`; with all gates off the layer bodies fall back to a scalar dispatch that emits **byte-identical** output to the scalar reference. Backend precedence: x86 `AVX512_VNNI > AVX512F > AVX_VNNI > AVX2 > scalar`; Arm `SVE > NEON_DOTPROD > NEON > HELIUM_MVE_I > ARM_DSP > scalar`. The orthogonal `TINYMIND_ENABLE_OPENMP=1` gate adds outer-loop parallelism on the output-filter axis. See [SIMD Backends]({{ site.baseurl }}/architectures/simd-backends) for the gate matrix, prerequisite chain, bit-exactness invariant, and the `examples/perf_matrix/` bench harness.

## Mixed precision and fp16 storage

[`cpp/qbridge.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qbridge.hpp) provides pointwise converters at layer boundaries between the int8 affine pipeline, the `QValue` Q-format pipeline, float, and a software half-precision storage tier (`affineDequantize` / `affineQuantize`, `qValueToFloat` / `floatToQValue`, `qValueToAffine` / `affineToQValue`, plus `fp16` / `bf16` counterparts when `TINYMIND_ENABLE_FP16=1`). This is what enables hybrid pipelines like *int8 affine CNN frontend → fp16 attention head → int8 classifier*. See [Mixed Precision]({{ site.baseurl }}/architectures/mixed-precision) for the converter list, the fp16/bf16 storage tier, and the `mixed_precision_kws` exemplar.

## Importer tooling

Two host-side importers in `apps/` consume already-trained float / QDQ models and emit a tinymind-format `weights.hpp` that snaps into the `Q*` layer family. Per-layer calibration picks any of `MinMaxObserver` / `PercentileObserver` / `KLDivergenceObserver`; Conv2D-then-BatchNorm2D pairs auto-fuse via `foldBatchNorm` before quantization.

- [`apps/import_pytorch/tinymind_import.py`](https://github.com/danmcleran/tinymind/tree/master/apps/import_pytorch) — caller assembles layer descriptors from a `torch.state_dict` and a numpy forward callable. A model may start with one `nn.LSTM`, which becomes a `QLSTMCell` ([`examples/import_lstm_demo/`](https://github.com/danmcleran/tinymind/tree/master/examples/import_lstm_demo)). No PyTorch dependency at module import.
- [`apps/import_onnx/tinymind_import_onnx.py`](https://github.com/danmcleran/tinymind/tree/master/apps/import_onnx) — ONNX importer for models quantized by `onnxruntime.quantization.quantize_static`, QDQ or QOperator format. Maps `Conv` / `Gemm` / `MatMul` (+ bias `Add`) to `QConv2D` / `QConv2DPerChannel` / `QDense` in tinymind's OHWI / `[out][in]` / NHWC layouts, depthwise `Conv` to `QDepthwiseConv2D`, `MaxPool` to `QMaxPool2D`, average and global average pooling to a `QDepthwiseConv2D` with equal taps (ONNX Runtime gives the pooled output its own grid, which `QAvgPool2D` cannot express), and a residual `Add` to `QAdd`. It checks that each layer reads an earlier layer's output in the grid that layer wrote it in, records which layers each one reads, and refuses anything it cannot map exactly. The `onnx` package is imported lazily so the emitter half is usable without it.

The [PyTorch → tinymind int8 (importer)]({{ site.baseurl }}/getting-started/pytorch-importer) walkthrough runs the full flow end-to-end with `examples/import_demo/`.

## What Is Not Included

The int8 path is intentionally minimal:

- **Quantization-aware training only for int4 weights** — the int8 and 16x8 paths are post-training: train in your favorite float framework, calibrate and import. `tinymind_qat.py` covers the int4 weight options, and fake-quantizes no activations.
- **int4 and int16 are limited** — most layers here are int8 weights, int8 activations, int32 accumulators. Packed int4 weights and palettized weights exist for dense, convolution and depthwise layers, and int16 activations with int8 weights (TFLite's 16x8) for dense, convolution, depthwise, max pooling, add, LUT activations and softmax (see [Int4 Weights and 16x8 Activations](#int4-weights-and-16x8-activations)). (Mixed precision *is* supported via the `qbridge.hpp` converters into the `QValue` Q-format pipeline and the `fp16_t` / `bf16_t` storage tier — see [Mixed Precision]({{ site.baseurl }}/architectures/mixed-precision).)
- **No whole-graph conv+bn+relu auto-fusion pass** — each layer is standalone. ReLU folds into the upstream `Requantizer` via `clampForRelu`; Conv2D + BatchNorm fuses **pre-quantization** via `foldBatchNorm`. The library never walks the graph to do this for you — the importer / caller stitches the fused weights together at calibration time.
- **No runtime CPU dispatch** — SIMD gates are compile-time; the library compiles for one ISA per build. Fat-binary dispatch is the caller's problem.

## Tests and Examples

### Tests

- [`unit_test/quantization/`](https://github.com/danmcleran/tinymind/tree/master/unit_test/quantization) — Boost.Test suite. Covers `Requantizer` round-trip; per-tensor and per-channel calibration; `QConv2D` / `QConv2DPerChannel` / `QDepthwiseConv2D` / `QPointwiseConv2D` / `QPool2D` / `QDense` float parity; sigmoid / tanh LUT builders; the GELU LUT builder against TensorFlow Lite's tables (`gen_qgelu_golden.py`); `QDetectionPostProcess` against TFLite Micro's `TFLite_Detection_PostProcess` (`gen_qdetection_golden.py`); `foldBatchNorm` parity vs unfused conv→BN; `QBatchNorm2D` / `QLayerNorm1D` / `QSoftmax1D` parity; `QLSTMCell` / `QLSTMCell` int16-state drift / `QGRUCell` / `QCfCCell`; Q1.15 twiddle / `QFFT1D` magnitude + round-trip / `QAttention1D` / `QAttentionSoftmax1D` / `QMultiHeadLinearAttention1D`; SIMD dispatch parity, INT8 extreme-value patterns, `activeBackendName()`; `PercentileObserver` + `KLDivergenceObserver` + `crossLayerEqualize*`; `QTTACalibrator` statistics against a reference, and `QTTAAdapter` recovery of clean outputs under an input gain and offset shift.
- [`unit_test/embedded/`](https://github.com/danmcleran/tinymind/tree/master/unit_test/embedded) — Eight-corner cross-build matrix: `freestanding`, `no_stdlib`, `no_fpu`, `hosted`, `quant_freestanding`, `fp16_freestanding`, `int16_accum_freestanding`, `simd_disabled`. Plus a `simd_prereq_regressions` make target locking the static_assert prerequisite chain via compile-failure checks.
- [`unit_test/integration/`](https://github.com/danmcleran/tinymind/tree/master/unit_test/integration) — Golden-byte suite. One fixture per exemplar shells out to `make golden` and asserts the int8 byte stream matches a baked-in expected string. Catches silent regressions in the inference path regardless of which SIMD backend dispatch resolves to.

### Examples

- [`examples/pytorch_quant/xor/`](https://github.com/danmcleran/tinymind/tree/master/examples/pytorch_quant/xor) — End-to-end PyTorch training + per-tensor calibration + `weights.hpp` emission + pure-integer C++ inference. Good entry point.
- [`examples/kws_cortex_m_int8/`](https://github.com/danmcleran/tinymind/tree/master/examples/kws_cortex_m_int8) — Full MobileNet-style depthwise-separable pipeline in int8, with a CSV cycle/byte report directly comparable to the float `kws_cortex_m`.
- [`examples/resnet_block_int8/`](https://github.com/danmcleran/tinymind/tree/master/examples/resnet_block_int8) — int8 residual block: `QPad2D` → `QConv2DPerChannel` → `qrelu` → `QPad2D` → `QConv2DPerChannel` → `QAdd` skip → `qrelu`. Reports max-abs error vs the float reference.
- [`examples/transformer_encoder_int8/`](https://github.com/danmcleran/tinymind/tree/master/examples/transformer_encoder_int8) — int8 transformer encoder block (LayerNorm + linear attention + Add + LayerNorm + Dense + ReLU + Dense + Add). ~0.7% max-abs error vs the float reference on the bundled dataset.
- [`examples/perf_matrix/`](https://github.com/danmcleran/tinymind/tree/master/examples/perf_matrix) — SIMD bench. Builds the same int8 `QConv2D` + `QDense` block under each enabled `TINYMIND_ENABLE_SIMD_*` combination and emits one CSV row per backend with `output_checksum` (invariant across backends) and per-call timing.
- [`examples/import_demo/`](https://github.com/danmcleran/tinymind/tree/master/examples/import_demo) — Importer end-to-end. C++ binary exercises `RangeObserver` + `PercentileObserver` + `KLDivergenceObserver` + `crossLayerEqualizeDense` on a deterministic 3-8-4-2 MLP; `demo.py` drives `apps/import_pytorch/tinymind_import` from a real `torch.state_dict`.
- [`examples/resnet18_block_int8/`](https://github.com/danmcleran/tinymind/tree/master/examples/resnet18_block_int8) — int8 ResNet-18-shaped stem + one basic-block stage. `make run` / `make bench` / `make golden`.
- [`examples/mobilenetv2_int8/`](https://github.com/danmcleran/tinymind/tree/master/examples/mobilenetv2_int8) — int8 MobileNetV2-shaped pipeline: stride-2 stem + stride-1 inverted-residual block with skip + stride-2 inverted-residual block + GAP + dense.
- [`examples/mixed_precision_kws/`](https://github.com/danmcleran/tinymind/tree/master/examples/mixed_precision_kws) — int8 `QDense` frontend → `affineI8ToFp16` bridge → fp16 linear-attention head with residual + mean-pool → `fp16ToAffineI8` bridge → int8 classifier. Requires `TINYMIND_ENABLE_FP16=1`.

## See Also

- [SIMD Backends]({{ site.baseurl }}/architectures/simd-backends) — capability-gated SIMD specializations.
- [Mixed Precision]({{ site.baseurl }}/architectures/mixed-precision) — qbridge converters + fp16/bf16 storage tier.
- [Quantized Networks (Binary / Ternary)]({{ site.baseurl }}/architectures/quantized-networks) — extreme-quantization siblings; pick this path when you need 32x compression and a multiply-free MAC.
- [Q-Format (Fixed-Point)]({{ site.baseurl }}/q-format) — the existing `QValue` pipeline. Affine quantization composes with this via `qbridge.hpp`; `QValue` predates the int8 path.
- [PyTorch Interoperability]({{ site.baseurl }}/training/pytorch-interop) — float / Q-format weight import. For the int8 path, see [PyTorch → tinymind int8 (importer)]({{ site.baseurl }}/getting-started/pytorch-importer).
