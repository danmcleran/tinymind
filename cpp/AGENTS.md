# cpp

The library. Repo-wide rules (C++14 floor, SGD rounding, style, workflow) are in
the root `AGENTS.md`; the optional tiers are described in `docs/ARCHITECTURE.md`
and the SIMD backends in `include/simd/AGENTS.md`.

## Header rules

- When adding a new header to `cpp/`, include `"include/tinymind_platform.hpp"` first and gate any `<cmath>`/`<type_traits>`/`std::` use; for SFINAE on `is_floating_point`, use `tinymind::enable_if` and `tinymind::is_floating_point` from `cpp/include/tinymind_traits.hpp` so the layer compiles at `STD=0`.
- Float-typed Adam/RMSprop/Xavier require both `FLOAT && STD`.
- Every header uses `#pragma once` (no `#ifndef` guards) and carries its own `<cstddef>`/`<cstdint>` includes; `header-selfcheck` compiles each one standalone.
- No heap allocation on the embedded paths: never add `malloc` or a heap `new`. The `heapfree` gate `nm`-asserts that the freestanding and quantization objects reference neither; `<vector>` and file I/O exist only behind `TINYMIND_ENABLE_HOSTED_IO`.
- All code lives in the `tinymind` namespace; internal helpers are in `tinymind::detail`.
- `cpp/lookupTables.cpp` is the only `.cpp` file in the core library. Fixed-point LUT activations are switched on per format with `-DTINYMIND_USE_<FUNCTION>_<I>_<F>=1` (for example `TINYMIND_USE_TANH_8_8`, `TINYMIND_USE_SIGMOID_16_16`), and the binary must link `lookupTables.cpp`; see the Makefile of any example for the flags.
- An `int8_t` store may alias any object, `*this` included, so a member read inside a loop that stores int8 is reloaded every iteration unless it is copied to a local first (`QDense::forward` explains it). Copy a member out only after measuring the change on the F411: in `QAvgPool2D` the copied clamp bounds took registers from the window pointers, which spilled to the stack, and the layer got 7% slower. It makes no difference when the layer object is a visible `const` with constant initializers, as the importers emit, because the compiler already folds those members -- as long as `forward()` is small enough to be inlined into its caller. Keep a rarely taken fallback out of line with `TINYMIND_NOINLINE` (see `QAdd::forward`): with the reference loop inlined beside the fast loop, `QAdd::forward` stopped being inlined, lost its constants, and ran 41% slower on the F411.
- A kernel that calls `Requantizer::apply` once per output carries its saturating path's code into the loop even when it never runs. On Thumb-1 at `-O2` that spilled the dense layers' dot product (the L031 MLP ran 36% slower after #230), so `QDense` and the single-pixel pointwise layers check `oneRounding()` once per layer and, under `TINYMIND_SPLIT_REQUANTIZER_FORMS` (default on for GCC on Thumb-1 only, and on in `unit_test/quantization`), run a copy of the loop that calls `applyOneRounding()`. Clang on the Cortex-M0+ and GCC on the Cortex-M4 both measured slower with the split over a whole model, so they keep the single loop and compile to the same code as before. The loops are written inline, not as templated helpers: a helper instantiated per layer type that some test never drives fails the coverage gate's 100% function floor.
- A layer's speed can move with code elsewhere in the model, because a generated model inlines every layer into one function. Adding a single-output path to `QDepthwiseConv2D` (for one layer of the MLPerf Tiny streaming wake word model) left a different, 10-row depthwise layer's tap loop rolled at `-O3` and took it from 152k to 227k cycles on the F411; unrolling the kernel-row loop up to 16 rows (it was 8) brought it to 123k at `-O3` and 125k at `-O2`. After a change to any layer, time a whole model on the board, not only the layer you changed.
- Do not add two rescaled values, a rescaled value and a bias, or a sum and a bias in `int32_t`: `multiplyByQuantizedMultiplier` returns values up to the ends of `int32_t`, and a bias can lie anywhere in it. Use `detail::limitedSum` (`qaffine.hpp`) for rescaled values and `detail::addBias` or `detail::biasedSum` (`qexactsum.hpp`) for a sum of products; start such a sum at 0, not at the bias. A clamp after the addition comes too late, because the wrapped value has the other sign.
- Do not cast a real value to an integer unless its range is known: past the integer type that is undefined, and on x86 a large positive value becomes the smallest integer. Host-side builders use `detail::roundToInt32` or `detail::roundToRange` (`qaffine.hpp`); conversions that also run on a target use `detail::roundFloatToRange` (`qbridge.hpp`) or `ValueConverter`, which limit the float before they convert it.
- A mean over values of the layer's own type goes through `detail::MeanSum` (`include/tinymind_mean.hpp`), not `sum += x; sum / n`. In Q8.8 four values of 100.0 already overflow the sum, and a count of 128 or more is not a Q8.8 number. `QValue` wraps by design, so no sanitizer reports either one.
- A sum of integer products whose length is a template parameter gets a `static_assert` against `detail::WeightedSum` or `detail::ValueProductSum` (`qaffine.hpp`), which count how many products `AccumType` holds for the actual storage types. Do not exempt a storage type: the check of the attention layers skipped `int16_t`, where an `int32_t` cannot hold even one product at its largest.
- A difference of two `QValue`s can be too large for the format: in Q8.8, 100 - (-100) wraps to -56 and 64 - (-64) to -128, whose negation is -128 again. No sanitizer reports it. Where the inputs can lie anywhere in the format, check the difference before using it, as `anfis_detail::Distance` (`anfis.hpp`), `detail::SoftmaxExp` (`activationFunctions.hpp`) and `detail::WideArithmetic` (`widearithmetic.hpp`) do; a check after the subtraction, such as `|x - c| >= 4 * sigma`, tests the wrapped value. A square leaves the format sooner still: in Q8.8 a difference of 11.4 is enough. Sum squares with `detail::WideArithmetic`, which holds a difference as an unsigned magnitude and the sum in at least 64 bits, and limit the result to the format at the end.
- An error that training follows, `target - output`, goes through `detail::LimitedDifference` (`widearithmetic.hpp`), which stops at the end of the format. Wrapped, it has the wrong sign and the weights move away from the target. The deltas of int8 on-device training are summed by `detail::QTrainArithmetic` (`qtrain.hpp`), which adds in the format only where nothing can leave it and otherwise in int64; add a new backward pass through it.
- A 16x8 layer with an int32 accumulator sums in `detail::LayerSum<Input, Accum>::type` (int64) and passes `detail::SumLimit<Accum>::of(sum)` to its requantizer (`qaffine.hpp`). A new weight layer uses both; for int8 inputs they are the accumulator itself and change nothing. Where TensorFlow Lite Micro wraps a value, tinymind takes the nearest one that fits, and the documentation says that the outputs differ there.
- A bias is run-time data: it can come from a weight blob or from on-device training, so a limit on it is checked at run time. A new weight layer calls `detail::needsExactForward()` at the start of `forward()`, which also tests the requantizers' shifts, and leaves what its kernel cannot compute to `detail::exactForward()` (`qexactsum.hpp`), as every layer in `qconv2d.hpp`, `qdense.hpp`, `qdepthwiseconv2d.hpp` and the others does. To test a kernel against it, make `needsExactForward()` return true in a scratch copy and run `unit_test/quantization`.
- `Requantizer` stays an aggregate. A constructor, even a `constexpr` one beside `= default`, makes GCC guard a function-local `static Requantizer rqs[N];` with `__cxa_guard_acquire`, and a bare-metal build with `-nostdlib` no longer links; only the QEMU gates (`helium_qemu`, `arm_dsp_qemu`) notice. `apply()` takes any shift. `detail::RequantizerInRange::apply()` does not test it and is only for a kernel behind `needsExactForward()`.
- Deltas are minus the derivative of the loss, and `updateWeights()` adds the learning rate times the gradient, so the rate is positive. A trainable layer has `backward()`, which also writes the deltas of its input, so that a layer in front of it can train.
- A percentage template parameter is not `fromInteger(P) / fromInteger(100)`: 100 is not a number in Q4.12 or any other signed format with fewer than 8 integer bits. Use `detail::ConstantRatio<ValueType>::of(P, 100u)` (`widearithmetic.hpp`).
- Do not put `__restrict` on a public signature. Several APIs promise that buffers may overlap (`cfc.hpp` and `ltc.hpp` state, `foldBatchNorm` in place, the FFTs, element-wise layers with `out == a`), and breaking a restrict promise is silent undefined behaviour that no sanitizer reports.
- Warning names that exist in only one compiler must use `TINYMIND_DISABLE_WARNING_GCC_ONLY` / `_CLANG_ONLY` from `include/compiler.h` — the plain `TINYMIND_DISABLE_WARNING` form errors on the compiler that does not own the name (`-Wunknown-warning-option` under `-Werror`).

## Platform Feature Gates

Preprocessor macros in `cpp/include/tinymind_platform.hpp` control optional hosted dependencies and per-ISA SIMD specializations. **All default to 0** (freestanding, scalar); hosted Makefiles set `=1` selectively.

- `TINYMIND_ENABLE_FLOAT` — `float`/`double` as `ValueType`
- `TINYMIND_ENABLE_STD` — `<cmath>`, `<type_traits>`, `namespace std::`
- `TINYMIND_ENABLE_HOSTED_IO` — `<fstream>`, `<vector>`, `<cstdlib>`, `<cstdio>` (file weight serialization)
- `TINYMIND_ENABLE_OSTREAMS` — `<ostream>` and `QValue::operator<<`
- `TINYMIND_ENABLE_HOSTED_RAND` — `<cstdlib>` `rand()` (Dropout training mode, ScheduledSampling, Xavier)
- `TINYMIND_ENABLE_QUANTIZATION` — `cpp/q*.hpp` int8 quantization layer family + `Requantizer`. Calibration helpers in `cpp/include/qcalibration.hpp` are additionally gated on `FLOAT && STD` (host-only). Existing fixed-point and float pipelines are unaffected.
- `TINYMIND_SINGLE_ROUNDING` — rescale int32 values with one rounding (TFLite Micro's default since 2026-12-16) instead of two. It selects `DefaultRounding` in `qaffine.hpp`, for the whole program; source files that disagree about it, or about `TINYMIND_ENABLE_FLOAT`, do not link (`make -C unit_test/embedded settings_mismatch`). Put the single form beside the double one (`detail::RoundsOnce<Rounding>::value ? ... : ...`) and leave the double one as it is: turning `multiplyByQuantizedMultiplier` itself into a template, or adding locals to the code both kinds share, changed what GCC emitted for the default. Compare the object code of the examples function by function after touching it. `make check-single-rounding` tests it.
- `TINYMIND_ENABLE_FP16` — Phase 9 half-precision storage tier: `fp16_t` (IEEE 754 binary16) and `bf16_t` (bfloat16) in `cpp/include/tinymind_fp16.hpp`, with float conversion helpers. Storage tier; Phase 14's `simd_neon_fp16.hpp` provides the matching vector specialization. Conversion helpers additionally require `TINYMIND_ENABLE_FLOAT`.
- `TINYMIND_ENABLE_INT16_ACCUM` — Phase 12 wide carry-state for `QLSTMCell` (cell-state stored as `int16_t` rather than `int8_t`). The cell template itself only needs the C++ type, so the gate purely controls whether the embedded regression matrix advertises the int16 corner; targets without an int16 storage path simply do not instantiate the wide template.
- `TINYMIND_ENABLE_SIMD_*` — Phase 14 ISA-capability SIMD gates (NEON, NEON dot product, NEON fp16, SVE, SVE2, Helium MVE-I/MVE-F, Arm DSP, RISC-V Vector, AVX2, AVX-VNNI, AVX-512F, AVX-512 VNNI). Gates name ISA extensions, never CPU models; scalar fallback is byte-identical when every gate is off. Full list, prerequisite chain and validation: `cpp/include/simd/AGENTS.md`.
- `TINYMIND_ENABLE_OPENMP` — Phase 14 OpenMP parallelization of the output-filter loop in `QConv2D` / `QConv2DPerChannel` via `TINYMIND_PARALLEL_FOR_OUTER` in `cpp/include/threading.hpp`. Orthogonal to every SIMD gate; caller passes `-fopenmp` separately.

`unit_test/embedded` is the regression guard for these gates; see `unit_test/embedded/AGENTS.md`.

## Architecture Overview

tinymind is a **header-only C++ template library** for neural networks and Q-learning, designed for embedded systems with no FPU, GPU, or vectorized instruction requirements. The design is inspired by Andrei Alexandrescu's policy-based design from *Modern C++ Design*.

The optional tiers below are summarized only in `docs/ARCHITECTURE.md`: int8 **Quantization** (`cpp/q*.hpp` family + `qcalibration.hpp`), **Recurrent Quantization** (`QLSTMCell` / `QGRUCell`), **Liquid Time-Constant** (`ltc.hpp`) and **Closed-form Continuous-time** (`cfc.hpp` / `qcfc.hpp`) cells, int8 **Attention + FFT** (`qattention*.hpp` / `qfft1d.hpp` / `qmha.hpp`), the fixed-point **log-mel / MFCC front end** (`qmel.hpp`), integer **sensor features** (time-domain statistics and rectangular band energies, `qfeatures.hpp`), TFLite Micro's **micro_speech audio front end**, bit-exact (`qmicrofrontend.hpp`), int8 **anomaly scores** with on-device k-means learning (`qanomaly.hpp`), **uncertainty gating** (margin and max-probability scores, a conformal threshold, a streaming quantile and an abstention gate, `quncertainty.hpp`), SSD **detection post-processing** (box decoding and non-maximum suppression with TFLite Micro's results, `qdetection.hpp`), **on-device training of int8 layers** (backward passes, pool backward, and bias-only / sparse SGD updates, `qtrain.hpp`; the code generators' `trainable=` writes a model's `backward()`), **packed int4 weights** (`qint4.hpp`), **palettized weights** (`qpalette.hpp`), **weight blobs** for over-the-air weight updates (`qweightblob.hpp`), **16x8** int16 activations with int8 weights (`Requantizer<int64_t, ...>` in `qaffine.hpp`, `qApplyLUT16`, `qSigmoidInt16` and `qTanhInt16` in `qactivations.hpp`), int8 **Transformer Decoder / seq2seq** (`qcausalattention1d.hpp` / `qcausalattention_softmax.hpp` / `qcrossattention.hpp` / `qkvcache.hpp`), int8 **State-Space / S4-lite** (`qssm.hpp`), int8 **Decision Trees / GBDT** (`qtree.hpp`), int8 **Neuro-Fuzzy** (`qanfis.hpp`), **Mixed-Precision Bridges** (`qbridge.hpp` / `tinymind_fp16.hpp`), the **SIMD Performance Backend** (`cpp/include/simd/`), and the calibration/importer tooling (`apps/import_pytorch`, `apps/import_onnx`, `apps/import_trees`).

### Core Library (`cpp/`)

- **`qformat.hpp`** — Fixed-point arithmetic templates. Supports Q8.8, Q16.16, Q24.8, Q32.32, and other formats (up to 128-bit). Also supports `float` as a value type.
- **`neuralnet.hpp`** — The main neural network template (~5000 lines). Supports feed-forward and recurrent networks. Network topology, value type, activation function, and other policies are all template parameters.
- **`qlearn.hpp`** — Q-learning on numbered states, with a Q-table or a network (`QValueNeuralNetworkPolicy`). `experience_t::terminal` ends an episode.
- **`deepqlearn.hpp`** — `DeepQLearner`: deep Q-learning on observations (arrays of values), with a replay memory of fixed size, Double DQN targets and a target network without training state.
- **`activationFunctions.hpp`**, **`fixedPointTransferFunctions.hpp`** — Activation functions (sigmoid, tanh, ReLU, etc.) and the transfer functions of a fixed-point network.
- **`floatingPointTransferFunctions.hpp`** — The same for `float` and `double` networks: it specializes `Constants`, the tanh and sigmoid policies and `ZeroToleranceCalculator` for both types. No library header may include it, because programs that specialize those templates themselves would stop compiling.
- **`random.hpp`** — `UniformRandomWeights`, a weight generator for any signed Q format, `float` and `double` that needs neither `<random>` nor `rand()`.
- **`lookupTables.cpp`** — Large pre-computed lookup tables for fixed-point activation functions (sigmoid, tanh, exp, log, sin, cos). This is the only `.cpp` file in the core library; everything else is headers.
- **`lookupFunctions.hpp`** — `LogLookup` (log via mantissa and exponent) and `TrigLookup` (sin/cos via reduction by pi/2 into a quarter-wave table), over the whole range of a signed Q format. The activation tables clamp to [-6, 6); these do not.
- **`cpp/include/nnproperties.hpp`** — Weights in and out of a network: text and binary weight files (`TINYMIND_ENABLE_HOSTED_IO`) and `setNetworkWeights`, which takes the same values from an array and needs no gate. `loadNetworkWeights` returns `false` unless the file is exactly this network's weights. Also `ValueConverter`, between real and fixed-point values.
- **`cpp/include/tinymind_rounding.hpp`** — `multiplyRoundNearest` / `multiplyRoundTowardZero`, the only way an SGD step is built (see the root `AGENTS.md`).
- **`kan.hpp`**, **`bspline.hpp`**, **`kanTransferFunctions.hpp`** — Kolmogorov-Arnold networks (see `KAN.md`).
- **`adam.hpp`**, **`rmsprop.hpp`**, **`gradientClipping.hpp`**, **`weightDecay.hpp`**, **`learningRateSchedule.hpp`**, **`earlyStopping.hpp`**, **`teacherForcing.hpp`**, **`xavier.hpp`** — optional training policies, detected at compile time by SFINAE in `tinymind::detail`; a network opts in through its template parameters, never a runtime check.
- **`dual.hpp`**, **`multidual.hpp`**, **`revdual.hpp`**, **`pinn.hpp`** — forward- and reverse-mode automatic differentiation and the PINN building blocks.
- **`moe.hpp`** — `MixtureOfExperts` with a pluggable expert type.

### Standalone Composable Layers (`cpp/`)

These layers sit outside the neural network template and can be chained into pipelines:

- **`conv1d.hpp`** — 1D convolution layer for time-series feature extraction.
- **`pool1d.hpp`** — `MaxPool1D` and `AvgPool1D` for downsampling.
- **`upsample1d.hpp`** — `UpsampleNearest1D` (repeat; no arithmetic, holds at `FLOAT=0`/`STD=0`) and `UpsampleLinear1D` (interpolated; QValue/float arithmetic) for integer-factor upsampling. The decoder-side counterpart to `pool1d.hpp`; a cheap, checkerboard-free alternative to a transposed convolution.
- **`conv2d.hpp`** — 2D convolution for spectrograms/images, NHWC layout, VALID padding.
- **`depthwiseconv2d.hpp`** / **`pointwiseconv2d.hpp`** — MobileNet-style depthwise-separable blocks.
- **`pool2d.hpp`** — `MaxPool2D`, `AvgPool2D`, and `GlobalAvgPool2D` (GAP replaces the big flatten-to-dense matrix).
- **`anfis.hpp`** — Adaptive Neuro-Fuzzy Inference System (Takagi-Sugeno), inference only. `Anfis<ValueType, NumberOfInputs, NumberOfMembershipFunctionsPerInput, NumberOfRules, MembershipFunctionPolicy, FirstOrderConsequent, NumberOfOutputs>` plus four membership-function policies (`Triangular`, `Trapezoidal`, `GeneralizedBell`, `Gaussian`) and `AnfisFullGridRuleTable`. Rule base is an explicit `uint8_t` antecedent table (supports offline pruning + don't-care antecedents), not an implicit `M^N` grid. Triangular / trapezoidal / bell are arithmetic-only and hold at `FLOAT=0`/`STD=0`; the Gaussian rides the integer exp LUT. Training (hybrid least-squares + gradient descent) is host-side only.
- **`selfattention1d.hpp`** — Linear self-attention layer using ReLU kernel feature map (no softmax). O(N*D*P + N*P^2) complexity. Supports both float and Q-format.
- **`fft1d.hpp`** — Radix-2 decimation-in-time FFT with compile-time bit-reversal tables and scaled butterfly stages. Twiddle factors injected externally for Q-format compatibility.
- **`batchnorm.hpp`** — Batch normalization with training/inference modes. In fixed point, variances and the backward sums are formed in a wider integer (`detail::BatchNormArithmetic`), and what does not fit the format is stored as its nearest value.
- **`layerweights.hpp`** — `detail::LayerWeights`: the weights of the standalone layers above and, if the layer is declared `IsTrainable` (the last template parameter, default true), a gradient for each.
- **`widearithmetic.hpp`** — `detail::RoundedOnce`: products of three values, a product over a divisor, `start + a * b` and the blend of two values, each at full width, rounded to nearest once and limited to the format; used by Adam, RMSprop, `L2WeightDecay` and the Q-learning update. `detail::WideArithmetic`: differences, squares and sums of squares for values anywhere in a fixed-point format; used by `error.hpp`, `batchnorm.hpp` and `prototypehead.hpp`. `detail::LimitedDifference` is `a - b` limited to the format, for output errors; `detail::ConstantRatio` forms constants such as a percentage over 100. `detail::ExactSum` is a sum of products: exact for up to 2^32 terms of any size, rounded to nearest once by `value()` and limited to the format. Every Q-format layer and network sums through it. Its `dividedBy()` divides it by a `detail::ValueTotal`, an exact sum of single values, for a weighted average whose sums do not fit the format although the average does (`anfis.hpp`). `detail::LimitedProduct` and `detail::LimitedAddition` are one product and one addition, `detail::LimitedStep` an SGD step, `detail::MomentumStep` the change of a weight trained with momentum, and `detail::LimitToFormat` the range check they all use. The final rounding of a sum and the momentum step are out of line (`TINYMIND_NOINLINE`), because inlined into every layer they tripled the code of a training network.
- **`dropout.hpp`** — Inverted dropout regularization.
- **`binarylayer.hpp`** — Binary neural network layer (XNOR+popcount).
- **`ternarylayer.hpp`** — Ternary neural network layer ({-1,0,+1} weights).
- **`densehead.hpp`** — `DenseHead`: a trainable dense head for head-only fine-tuning on top of a frozen model's embedding. Loss policies `SoftmaxCrossEntropyHeadLoss` (default; exp LUT in fixed point, tails beyond the table cut to 0) and `SquaredErrorHeadLoss` (arithmetic only). The SGD update is fused into the backward pass, so there is no gradient buffer. In fixed point nothing wraps, whatever the inputs and weights: sums, steps and weights are limited to the format, and `predict()` compares the logits before they are limited.
- **`prototypehead.hpp`** — `PrototypeHead`: a gradient-free nearest-class-mean head (running mean per class, optional count cap that turns it into a moving average), with `SquaredEuclideanDistance` or `ManhattanDistance`. In fixed point, differences are unsigned magnitudes and `predict()` compares sums in a wider integer (`detail::PrototypeArithmetic`, on `detail::WideArithmetic`), so inputs anywhere in the format work.

### Design Pattern

Neural networks are configured through a properties struct that bundles all template policies:

```cpp
// Example: define NN properties
struct XorNNProperties {
    typedef QValue<8, 8, false> ValueType;  // Q8.8 fixed-point
    static constexpr size_t NumberOfInputs = 2;
    static constexpr size_t NumberOfOutputs = 1;
    // ... layer sizes, learning rate, etc.
};
// Then instantiate:
typedef NeuralNet<XorNNProperties> XorNN;
```

Networks are instantiated entirely through template parameters: no virtual functions, no runtime polymorphism.

### Recurrent networks

- Each LSTM/GRU gate has its own weight matrices (not a shared pre-activation); sharing collapses the output to a constant.
- Call `resetState()` between independent sequences.
- Weight files have a defined order, documented in `cpp/include/nnproperties.hpp` (`NetworkPropertiesFileManager`, `RecurrentNetworkPropertiesFileManager`).
