<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tinymind_logo_darkmode.png">
    <img src="docs/assets/tinymind_logo_lightmode.png" alt="tinymind logo" width="140">
  </picture>
</p>

# tinymind

[![Static & Dynamic Analysis](https://github.com/danmcleran/tinymind/actions/workflows/analysis.yml/badge.svg)](https://github.com/danmcleran/tinymind/actions/workflows/analysis.yml)
[![CodeQL](https://github.com/danmcleran/tinymind/actions/workflows/codeql.yml/badge.svg)](https://github.com/danmcleran/tinymind/actions/workflows/codeql.yml)
[![Fuzz (nightly exploratory)](https://github.com/danmcleran/tinymind/actions/workflows/fuzz-nightly.yml/badge.svg)](https://github.com/danmcleran/tinymind/actions/workflows/fuzz-nightly.yml)

A header-only C++ template library for neural networks, Kolmogorov-Arnold Networks (KAN), LSTM and GRU recurrent networks, liquid neural networks (LTC and CfC continuous-time cells), linear self-attention, FFT-based signal processing, 1D and 2D convolutions (including MobileNet-style depthwise-separable blocks), binary and ternary neural networks, and Q-learning, designed for embedded systems with no FPU, GPU, or vectorized instruction requirements.

Inspired by Andrei Alexandrescu's policy-based design from [Modern C++ Design](https://en.wikipedia.org/wiki/Modern_C%2B%2B_Design), tinymind uses template metaprogramming to produce zero-overhead abstractions where network topology, value type, activation functions, and training policies are all compile-time parameters.

To hear about new releases, open the **Watch** menu at the top of this page on GitHub, choose **Custom** and tick **Releases**. Past releases are on the [releases page](https://github.com/danmcleran/tinymind/releases). If you use a feed reader, add this address to it: `https://github.com/danmcleran/tinymind/releases.atom`

## Features

### Neural Networks

- **Feed-forward networks** with arbitrary depth and width
- **1D convolution layer** for time-series feature extraction (sensor data, IMU, ECG), with backpropagation
- **1D pooling layers** (`MaxPool1D`, `AvgPool1D`) for downsampling with multi-channel support and backpropagation
- **1D upsampling layers** (`UpsampleNearest1D`, `UpsampleLinear1D`) for integer-factor upsampling with backpropagation -- the decoder-side counterpart to pooling, a cheap alternative to a transposed convolution
- **2D convolution layer** (`Conv2D`) with NHWC layout (channel-last) for spectrograms, images, and time-frequency tiles -- MFCC/keyword-spotting and small vision workloads, with backpropagation
- **Depthwise-separable blocks** (`DepthwiseConv2D` + `PointwiseConv2D`) -- MobileNet-style ~8-9x MAC reduction vs. full 2D convolution at K=3
- **2D pooling layers** (`MaxPool2D`, `AvgPool2D`, `GlobalAvgPool2D`) with backpropagation -- GAP replaces the flatten-to-dense matrix that dominates flash in small CNNs
- **Linear self-attention** (`SelfAttention1D`) using ReLU kernel feature map -- O(N*P^2) instead of O(N^2*D), no softmax/exp required, works with Q-format fixed-point
- **FFT layer** (`FFT1D`) with radix-2 decimation-in-time, compile-time bit-reversal tables, and scaled butterfly stages for fixed-point overflow prevention -- frequency-domain feature extraction for signal processing pipelines
- **Mixture-of-Experts** (`MixtureOfExperts`, `TopKMixtureOfExperts` in `moe.hpp`) -- a linear router picks the top-1 or top-k experts per input; experts are pluggable through a template-template parameter. The int8 counterparts in `qmoe.hpp` are pure integer: `QMixtureOfExperts` routes by argmax over the int32 router logits (no softmax), so every expert stays resident but only the chosen one computes; `QTopKMixtureOfExperts` runs the k best and blends them with a softmax gate taken from an exp lookup table
- **Kolmogorov-Arnold Networks (KAN)** with learnable B-spline activation functions on edges
- **Neuro-fuzzy inference** (`Anfis`) -- Takagi-Sugeno ANFIS with triangular / trapezoidal / generalized-bell / Gaussian membership functions, an explicit prunable rule table, and readable per-rule firing strengths; inference only, one divide per output
- **Recurrent neural networks** (Elman) with configurable recurrent connection depth
- **LSTM networks** with gated cell state, supporting single and multi-layer configurations
- **GRU networks** (Gated Recurrent Unit) with 3-gate architecture -- ~25% less memory than LSTM per hidden neuron
- **Binary neural networks** (`BinaryDense`) with XNOR+popcount forward pass -- 32x weight memory reduction via bit packing, no multiplication needed
- **Ternary neural networks** (`TernaryDense`) with {-1, 0, +1} weights -- 16x weight memory reduction via 2-bit packing, multiply-free forward pass using conditional add/subtract/skip
- **Heterogeneous hidden layers** via `HiddenLayers<N0, N1, ...>` for different neuron counts per layer (`MultilayerPerceptron` is a convenience alias for uniform layers)
- **Mini-batch training** -- with `BatchSize` = B, the gradients of B samples are accumulated and the weights move once per batch by their mean (feed-forward and recurrent networks)
- **Softmax output** for multi-class classification, up to 127 classes in Q8.8 and 32,767 in Q16.16 (more do not compile)
- **Logit-ranked predictions** -- `getPredictedClass()` returns the argmax of the output layer's pre-activations (`getOutputPreActivations()`), so two confident outputs that the saturated sigmoid table maps to the same value are still told apart
- **Xavier weight initialization** (uniform and normal distributions)
- **Weight import/export** in CSV and binary formats for all network types (MLP, LSTM, GRU, KAN; interoperable with PyTorch)

### Training Policies

- **Adam optimizer** with per-parameter adaptive learning rates for every weight and bias (`AdamOptimizerFloat` for double, `AdamOptimizer` for fixed-point, whose defaults are computed for each Q format)
- **RMSprop optimizer** with per-parameter adaptive learning rates via running average of squared gradients (`RmsPropOptimizerFloat` for double, `RmsPropOptimizer` for fixed-point) -- often preferred over Adam for recurrent networks
- **Dropout regularization** via `Dropout<ValueType, Size, DropoutPercent>` (on every target: the random numbers need no C library) -- inverted dropout with training/inference mode toggle, no scaling needed at inference time
- **Gradient clipping** via configurable `GradientClipByValue` policy to prevent exploding gradients (especially critical for fixed-point)
- **L2 weight decay** (ridge regularization) via `L2WeightDecay` policy to prevent weight overflow and reduce overfitting
- **Learning rate scheduling** with `StepDecaySchedule` (multiply by decay factor every N steps) and `FixedLearningRatePolicy` (default)
- **Early stopping** via `EarlyStopping<ValueType, Patience>` to detect convergence and save compute cycles
- **Head-only fine-tuning** via `DenseHead` (a trainable dense layer with softmax cross-entropy or squared error) and `PrototypeHead` (a gradient-free nearest-class-mean classifier): a frozen model's embedding feeds a head that adapts on the device from a few labelled samples, in under 1,200 bytes for a 32-value embedding and 6 classes in Q16.16 (see the [on-device fine-tuning guide](https://danmcleran.github.io/tinymind/training/on-device-fine-tuning)). Below the head, `cpp/qtrain.hpp` trains the int8 layers themselves (dense, convolution, depthwise, through max and average pools) in their deployed form: backward passes and SGD steps on the int8 weights and int32 biases, taken in real units and written back in integer units (the Quantization-Aware Scaling step of MIT's "On-Device Training Under 256KB Memory"), for bias-only or sparse updates; checked against PyTorch's autograd. The ONNX, TFLite and PyTorch code generators' `trainable=` (`--train` on the TFLite command line) writes the backward pass for an imported model, through residual blocks, with float or fixed-point (`q12.20`, no floating point) deltas
- **Uncertainty gating** (`cpp/quncertainty.hpp`): decide from a classifier's own int8 or int16 output whether to act on a prediction or abstain, in integer arithmetic with no extra trained parameters. `qMarginUncertainty` (the gap between the two largest logits) and `qMaxProbUncertainty` (the largest softmax probability) give a score where larger is less certain; `QScoreHistogram` turns scores on clean data into a split-conformal threshold for a chosen abstention rate (256 bins in 512 bytes, so it also runs on the device); `QStreamingQuantile` tracks a quantile of the scores one frame at a time; `QAbstentionGate` abstains above a threshold and keeps a moving average of its abstention rate, which climbs above the chosen rate when the inputs drift. The code generators write `modelUncertainty()` for a model with `uncertainty=True` (`--uncertainty` on the TFLite importer). `QTemporalUncertainty` adds the temporal part of TCUQ: over the last four frames it measures how far the probabilities disagree (Jensen-Shannon divergence at lags 1, 2 and 4), how far a feature vector drifts (cosine), and how often the predicted class flips, and combines them with the confidence through a logistic map whose integer weights `apps/uncertainty/tinymind_uncertainty.py` fits on the host, giving a score in [0, 255] for the same histogram and gate. On a simulated camera stream of the real optical test digits (`examples/onnx_digits_int8`, `make uncertainty`) it ranks wrong predictions at an AUROC of 0.950, against 0.939 for the logit margin alone and 0.891 for max-softmax.
- **Test-time adaptation** via `QTTAAdapter` (`cpp/qtta.hpp`): when a sensor's gain or offset drifts, an int8 convolution's per-channel accumulator statistics are steered back to the ones measured on clean data, in the manner of FORGE (TMLR 2026), with no gradients and no weight changes. Everything is integer: the statistics are taken on the int32 accumulator (so a fused ReLU does not bias them) and the correction is folded into each channel's requantizer and bias, so the layer keeps its normal kernel. On the optical digits under a simulated drift of the sensor's gain and offset, the generated digits model keeps 96.0% accuracy where the shipped one falls to 69.6% (`examples/onnx_digits_int8`, `make drift`)
- **Teacher forcing / scheduled sampling** via `ScheduledSampling` for recurrent training -- linearly decays from ground truth to model predictions
- **Recurrent training** truncates backpropagation through time to one step: each step's gradient treats h_{t-1} (and an LSTM's c_{t-1}) as inputs, so longer dependencies are carried by the recurrent state rather than by gradients flowing back through earlier steps. That is enough to learn from the last two or three steps; for longer dependencies, train in PyTorch and import the weights ([measurements](https://danmcleran.github.io/tinymind/architectures/lstm-gru))
- **Layers in front of a network** train with it: `NeuralNetwork::getInputDeltas()` gives the deltas that the convolution, attention, pooling, batch normalization, dropout, binary and ternary layers take in `backward()` and pass on, so a pipeline such as convolution, attention, network learns end to end (see [Training a Pipeline of Layers](https://danmcleran.github.io/tinymind/neural-networks#training-a-pipeline-of-layers))
- All policies are optional template parameters with null/no-op defaults for full backward compatibility
- Policies are extracted from `TransferFunctionsPolicy` via SFINAE traits -- existing user code compiles unchanged

### Kolmogorov-Arnold Networks (KAN)

- Based on the [Kolmogorov-Arnold representation theorem](https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Arnold_representation_theorem)
- Learnable B-spline activation functions on edges, pure summation at nodes
- Edge function: `phi(x) = w_b * SiLU(x) + w_s * spline(x)`
- Configurable spline degree (`SplineDegree`) and grid resolution (`GridSize`)
- Piecewise linear specialization (`SplineDegree=1`) for fixed-point targets
- SiLU activation reuses existing sigmoid lookup tables -- no new tables needed
- Supports both training and inference-only modes via `IsTrainable` template parameter
- Same user-facing API as `MultilayerPerceptron`: `feedForward`, `trainNetwork`, `calculateError`, `getLearnedValues`

### Neuro-Fuzzy Inference (ANFIS)

- Takagi-Sugeno ANFIS (Jang, 1993) as a standalone composable layer -- five feed-forward stages, no state between calls, no dynamic allocation, data-independent latency
- Membership function policies: `TriangularMembershipFunction`, `TrapezoidalMembershipFunction`, `GeneralizedBellMembershipFunction` (compile-time exponent, so no `pow()`), `GaussianMembershipFunction` (rides the integer exp lookup table)
- The first three are arithmetic-only and hold at `TINYMIND_ENABLE_FLOAT=0` / `TINYMIND_ENABLE_STD=0`
- Zeroth-order (constant) and first-order (linear) consequents, with multiple outputs sharing one premise layer
- Rule base is an explicit `uint8_t` antecedent table, so an offline pruning pass can ship only the rules that carry weight; `AnfisFullGridRuleTable` fills a full `M^N` grid when that is what is wanted, and a `DontCareIndex` antecedent drops an input from a rule
- Normalization and defuzzification fused into one divide per output -- faster and far more accurate in a narrow Q format than a per-rule reciprocal
- Per-rule firing strengths survive the call: ask which rules explain a given output
- Inference only -- the hybrid least-squares/gradient-descent fit belongs on a host, as with the rest of the deployment path
- Host trainer in [`apps/anfis_train/`](apps/anfis_train/) (numpy): exact least-squares consequents, normalized premise descent, rule pruning by mean firing strength, emits the frozen arrays as a header
- Demo: [`examples/anfis_mackey_glass/`](examples/anfis_mackey_glass/) runs Jang's own 1993 benchmark in 16 rules and 448 bytes of Q16.16 -- test RMSE 0.004066 (double) vs 0.004080 (Q16.16) -- and shows why the rule table is explicit: an oversized 81-rule grid scores test RMSE 0.636, pruning to 25 rules brings it to 0.004793

### Forward-Mode Autodiff (Physics-Informed Neural Networks)

- `Dual<ValueType>` (`cpp/dual.hpp`) -- forward-mode automatic-differentiation dual number, carrying a value and its derivative with respect to one seeded input direction
- Built purely from the value type's `+`, `-`, `*`, `/`, so it works identically for `float`/`double` and fixed-point `QValue`; freestanding-clean (no `<cmath>`, STD, or FLOAT required -- runs in the deployable MCU build)
- Elementary functions over duals: `tanh` / `sigmoid` (`cpp/dualActivations.hpp`) and `exp` / `sin` / `cos` / `sqrt` (`cpp/dualmath.hpp`), each with analytic derivatives -- enough for SIREN-style fields and PDEs with exp/trig source terms (`sin`/`cos`/`exp` for `float`/`double`; `sqrt` for all types incl. fixed-point)
- Nested `Dual<Dual<...>>` yields 2nd- and higher-order derivatives, including mixed partials (`d²u/dx dy`) via per-level seed directions
- Provides the input-coordinate derivatives (`du/dx`, `d^2u/dx^2`) a PDE residual needs -- the basis for [Physics-Informed Neural Networks](https://en.wikipedia.org/wiki/Physics-informed_neural_networks). Primary deployment is train-offline / inference-only (a plain forward pass of `u(x, t)`) in `double` (exact) or Q-format (quantized)
- Reusable training machinery (`cpp/pinn.hpp`): `PinnMlp` is a Dual-differentiable MLP (differentiates w.r.t. inputs *and* weights, and runs plain inference); `sgdStep` is a PDE-agnostic momentum-SGD step that gets the **exact** loss gradient w.r.t. all weights in one pass via vector forward-mode (`MultiDual<V,N>`, `cpp/multidual.hpp`) -- no finite-difference error
- `tinymind::pinn::forwardAs` makes a **stock** trained `NeuralNetwork` (feed-forward, any hidden layer widths) input-differentiable: re-evaluates it in any scalar type via the public weight getters, so `Dual` inputs give `du/dx` -- purely additive, the network's own forward/train path is untouched
- Higher-order ergonomics: `Jet<V,Order>` (`cpp/taylor.hpp`) gives arbitrary-order single-variable derivatives (`u_xxx`...) in one sweep; `RevVar` (`cpp/revdual.hpp`) is a tape-based reverse-mode scalar that computes the loss gradient w.r.t. all weights in one backward pass (composes under `Dual` for reverse-over-forward; host-only), with `pinn::sgdStepReverse` as the reverse-mode trainer step
- Host PINN training is ordinary host code (no device needed): [`examples/pinn_heat1d/`](examples/pinn_heat1d/) `make train` fits the 1-D heat equation `u_t - nu*u_xx`, driving the PINN loss down ~50x to ~2.5% solution error, then benchmarks the residual in Q16.16 fixed point against the `double` residual (~6e-3)
- Unit-tested end to end in [`unit_test/pinn/`](unit_test/pinn/): `PinnMlp` forward / input-derivative / weight-gradient parity, `sgdStep` vs `sgdStepReverse` agreement, and an automated heat-equation residual convergence gate (the pass/fail counterpart of the example) -- on top of the scalar autodiff coverage in [`unit_test/dual/`](unit_test/dual/)
- See [`docs/pinn-feasibility.md`](docs/pinn-feasibility.md) for the full feasibility analysis and deployment paths

### Liquid Neural Networks (Continuous-Time)

Continuous-time recurrent cells from the MIT liquid-network line of work. Both are standalone single-step cells (`step<S>` / `forward`); the caller owns the state buffer and the time loop, matching the `QLSTMCell` / `QGRUCell` convention. The float cells are written scalar-templated in the PINN style, so they **train through the existing autodiff machinery** (`MultiDual` / `RevVar` + `pinn::sgdStep` / `sgdStepReverse`) with no hand-written backprop.

- **Liquid Time-Constant (LTC)** -- `LtcCell<NumInputs, NumState, Act>` (`cpp/ltc.hpp`), the fused (semi-implicit Euler) ODE solver from Hasani et al., *Liquid Time-constant Networks* (AAAI 2021). Per-neuron `dx/dt = -[1/tau + f]*x + f*A`; the fused step `x(t+dt) = (x + dt*f*A) / (1 + dt*(1/tau + f))` is unconditionally stable (denominator > 1) with no inner iteration. `step<S>` infers in `double`/`float`/`QValue` and differentiates through `Dual`/`MultiDual`/`RevVar` (reverse-mode training behind `-DTINYMIND_LTC_REVERSE_TRAINING=1`). The float / fixed-point liquid tier
- **Closed-form Continuous-time (CfC)** -- `CfCCell<NumInputs, NumState, BackboneDim, ...>` (`cpp/cfc.hpp`), the solver-free sibling from Hasani et al., *Closed-form continuous-time neural networks* (Nature MI 2022). Backbone trunk over `[input ++ h_prev]`, two tanh heads, a time-gate `t = sigmoid(tA*ts + tB)`, and the interpolation `h' = (1-t)*ff1 + t*ff2`. The per-step elapsed time `ts` is a runtime scalar, so **irregular sampling** is supported directly. Same scalar-templated autodiff story as LTC (training behind `-DTINYMIND_CFC_REVERSE_TRAINING=1`)
- **int8 deployable CfC** -- `QCfCCell<...>` (`cpp/qcfc.hpp`), the pure-integer counterpart (regular-sampling form: `ts` folded into the time-A requantizer at calibration). Each MAC carries its own `Requantizer` into the shared sigmoid/tanh LUT input scale; freestanding-safe under `FLOAT=0 STD=0`. Host calibration via `QCfCScales` / `buildQCfCParams` / `quantizeQCfCBias` / `quantizeQCfCTimeBias`. (LTC's continuous `1/tau` dynamics deliberately stay float / fixed-point; CfC is the int8 tier)
- Demos: [`examples/ltc_sequence/`](examples/ltc_sequence/) (LTC trained to a leaky-integrator step response, loss down about 257,000x) and [`examples/cfc_sequence/`](examples/cfc_sequence/) (CfC trained on irregularly sampled sequences where the elapsed time `ts` matters; 11.4x lower held-out MSE than the same cell blind to `ts`), both through `pinn::sgdStepReverse`; [`examples/qcfc_liquid_int8/`](examples/qcfc_liquid_int8/) is the int8 deployment exemplar (host calibration → pure-integer `QCfCCell` forward, `make run`/`bench`/`golden`)

### Fixed-Point Arithmetic

- `QValue<IntegerBits, FractionalBits, IsSigned>` template supporting Q8.8, Q16.16, Q24.8, Q32.32, and other formats up to 64 bits in total (multiplication and division widen into a 128-bit intermediate)
- Full operator overloading (`+`, `-`, `*`, `/`, comparisons)
- Configurable rounding (`TruncatePolicy`, `RoundUpPolicy`) and saturation (`WrapPolicy`, `MinMaxSaturatePolicy`) policies
- Pre-computed lookup tables for sigmoid, tanh, exp, log, sin and cos for the 8-, 16-, 32- and 64-bit formats; table entries saturate rather than wrap, and log, sin and cos reduce their input into the table's interval first (`lookupFunctions.hpp`), so they stay accurate across the whole format
- Also supports `float` and `double` as value types for prototyping

### Post-Training Int8 Quantization (optional, `TINYMIND_ENABLE_QUANTIZATION=1`)

A parallel TFLite/CMSIS-NN style affine quantization path that runs **alongside** the existing single-`ValueType` pipeline (no changes to `QValue`, `NeuralNetwork<>`, or any current layer):

- **Convolution / dense family** -- `QConv2D`, `QConv2DPerChannel`, `QDepthwiseConv2D` (per-channel weight scale, TFLite mandate), `QPointwiseConv2D`, `QPointwiseConv2DPerChannel`, `QMaxPool2D`, `QAvgPool2D`, `QGlobalAvgPool2D`, `QDense` -- int8 weights/activations, int32 accumulators, integer requantization between layers via gemmlowp-style `Requantizer<int32, int8>` (Q0.31 multiplier + shift). The convolutions and `QDepthwiseConv2D` take optional `PadTop/PadBottom/PadLeft/PadRight` template parameters for TFLite SAME padding (input zero point), with no separate pad pass or padded copy; `QMaxPool2D` and `QAvgPool2D` take them too, where a padded tap is no tap and a padded average divides by the window's input taps, as TFLite Micro's SAME pooling and ONNX's `count_include_pad=0` do; `QConv2DGeneral` (`cpp/qconvgeneral.hpp`) adds dilation and groups for what those leave out (dilated, grouped and depth-multiplier convolutions), as TFLite Micro's reference CONV_2D computes them; `QConvTranspose2D` (`cpp/qconvtranspose2d.hpp`) is the transposed convolution of decoders and segmentation heads, TFLite Micro's TRANSPOSE_CONV results gathered per output instead of scattered into an int32 buffer of the whole output
- **Composition ops** -- `QAdd` (TFLite ADD semantics, left_shift + 3 multiplier/shift triples) and `QAddBroadcast` (a scalar, constant or per-channel operand B, as TFLite Micro's broadcasting ADD), `QMul` (single-Requantizer elementwise multiply) and `QMulBroadcast` (a scalar or per-channel operand B, as TFLite Micro's broadcasting MUL: MobileNetV3's squeeze-excite gate and the multiply by a constant that hard_sigmoid lowers to), `QConcat2_2D` (channel-axis concat with per-input rescaler) and `QConcatSlice` / `QConcatSliceRequantized` (one input of an N-input channel concat each, copied or rescaled into its channels), `QPad2D` (constant pad using input zero_point so padded cells decode to true zero, over H, W and optionally the channels), `QSub` / `QSubBroadcast` (TFLite SUB: ADD's parameters with the rescaled inputs subtracted), `QMinMaxBroadcast`, `QReduceMax` and `QArgMax` (TFLite MAXIMUM / MINIMUM, REDUCE_MAX and ARG_MAX on the stored values) , `QPRelu` (TFLite PRELU, an int8 slope per channel or element), `QResizeNearest2D` / `QResizeBilinear2D` (TFLite RESIZE_NEAREST_NEIGHBOR and RESIZE_BILINEAR: upsampling for decoders and feature pyramids), `QSlice` and `QTranspose` (TFLite SPLIT / SPLIT_V and TRANSPOSE) and `QBatchMatMul` (TFLite BATCH_MATMUL: an attention layer's product of two activations)
- **Normalization** -- `QBatchNorm1D` / `QBatchNorm2D` (per-channel (multiplier, shift, bias) triple), `QLayerNorm1D` (pure integer, each output rounded once from the exact value), `QSoftmax1D` (two-pass int8->int8 softmax via 256-entry int32 exp LUT, output 1/256, zp -128), `QSoftmaxFixedPoint1D` (bit-exact with the TFLite int8 softmax)
- **Recurrent cells** -- `QLSTMCell` (4 gates, TFLite ordering, int8 or int16 cell state via `TINYMIND_ENABLE_INT16_ACCUM=1`), `QGRUCell` (3 gates, reset-before-multiply), and `QCfCCell` (closed-form continuous-time: backbone trunk + tanh heads + folded-`ts` time-gate + interpolation). Standalone single-step; caller owns time loop and hidden/cell buffers. `QLSTMSequence` is TensorFlow Lite Micro's integer LSTM instead (int16 gates and cell state, int8 hidden state), over a whole sequence or one `step()` at a time, which the TFLite importer emits for `UNIDIRECTIONAL_SEQUENCE_LSTM`, and `QSVDF` is its integer SVDF (a rank-R factorization of a dense layer over the last frames, int8 or int16 state in a caller-owned buffer, one frame per call), which it emits for `SVDF`
- **Attention + FFT** -- `QFFT1D` (radix-2 DIT on int16 buffers, Q1.15 twiddles, scaled butterflies), `QRFFT1D` (real-input FFT: N/2 + 1 bins at about half the work), `QAttention1D` (int8 linear-attention with ReLU kernel), `QAttentionSoftmax1D` (standard softmax attention with `1/sqrt(d_k)` folded into score Requantizer), `QMultiHeadLinearAttention1D` (stacks N heads)
- **TFLite Micro audio front end** (`cpp/qmicrofrontend.hpp`) -- `QMicroFrontend<WindowSize, FftLength, Channels>` is the audio front end of TFLite Micro's micro_speech example in integer arithmetic that gives TFLite Micro's features bit for bit: window, auto scaling, a 16-bit FFT with kissfft's per-stage rounding, energy, a mel filter bank summed in 64 bits, square root, a per-channel noise estimate carried from frame to frame, PCAN automatic gain control, a natural log and the mapping to the model's int8 input. `apps/import_tflite/tinymind_import_frontend.py` reads every table and parameter out of TFLite Micro's audio preprocessor model, and the front end matches TFLM's interpreter on every frame of a stream, for 64- to 1024-point FFTs, int8 or int16 output and the noise estimate clamped or not. micro_speech's configuration (480-sample window, 512-point FFT, 40 channels) takes 4.9 KB of RAM and 4.3 KB of tables
- **Audio and vibration front end** (`cpp/qmel.hpp`) -- `QLogMelSpectrogram<N, NumBands>` turns a frame of N int16 samples into natural-log mel energies (int16, Q8): pre-emphasis and a Q1.15 window computed exactly in 64 bits, a per-frame block scale so quiet frames reach the FFT at full scale, `QRFFT1D`, a sparse triangular mel filterbank summed in 64 bits, and a fixed-point log whose scaling is undone exactly. `QMfcc<NumBands, NumCoeffs>` applies an orthonormal DCT-II. The definition is torchaudio's `MelSpectrogram` (power 2, HTK mel scale) followed by a natural log, and host builders (`buildQHannWindow`, `buildQMelFilterbank`, `buildQDctMatrix`) make the tables. Bands within 20 dB of a frame's loudest band agree with the float definition to 0.01 nats at every input level; for N = 256 and 32 bands the Cortex-M0+ code is 1.7 KB and the workspace 1 KB
- **Sensor feature extraction** (`cpp/qfeatures.hpp`) -- the summaries a vibration, IMU or other sensor model is usually fed instead of raw samples, in integer arithmetic. `QTimeStats<N>` gives one window's mean, RMS, standard deviation, peak deviation from the mean, peak-to-peak, crest factor, skewness, excess kurtosis (both as `scipy.stats` computes them by default) and zero crossings about the mean, in Q8 (or `FracBits`); any window length from 2 to 16,384 samples works, and every feature is exact up to its final rounding (skewness and kurtosis come from exact integer central moments, with a 128-bit sum of fourth powers). `QBandEnergies<N, NumBands>` takes a frame through a Q1.15 window, a per-frame block scale and `QRFFT1D`, and returns natural-log energies in rectangular bands of FFT bins (linear, log-spaced, or placed around a machine's running speed), plus the broadband log energy, the spectral centroid and the peak bin over a chosen range of bins. Host builders make the band tables from bin edges, from frequencies, or log-spaced. `apps/features/tinymind_features.py` computes every feature bit for bit in Python, so a model is trained on exactly the numbers the device will compute. [`examples/vibration_faults`](examples/vibration_faults) classifies machine faults on machines the classifier was not trained on: 8 rectangular bands match 8 log-mel bands (99.7% against 99.1% balanced accuracy) in 38% fewer cycles on a Cortex-M0+
- **Anomaly detection** (`cpp/qanomaly.hpp`) -- `QKMeansAnomaly` scores an int8 feature vector by its distance to the nearest of K centroids, in units of that cluster's mean squared radius and with a weight per feature (a diagonal Mahalanobis distance); `QKMeansAnomalyTrainer` learns the centroids, the feature weights and the radii on the device, one sample at a time, in integer arithmetic with no buffered data; `QDiagGaussianAnomaly` scores the negative log-likelihood under a mixture of diagonal Gaussians fitted on the host (`buildQDiagGaussianAnomaly`, e.g. from scikit-learn's `GaussianMixture`), and `QGaussianAnomaly` does the same with full covariance matrices (`buildQGaussianAnomaly`), which also catches a sample whose features break their normal correlations; `QReconstructionError` scores an autoencoder by the root mean squared error between its input and its output, each on its own int8 or int16 grid, and the code generators write it as `modelReconstructionError()` with `reconstruction=True` (`--reconstruction` on the TFLite importer). For 32 features and 8 clusters the Cortex-M0+ code is 1.3 KB and the trainer 1.3 KB of RAM
- **FOMO centroid detection** (`cpp/qfomo.hpp`) -- `QFomoDecoder<GridHeight, GridWidth, Classes, MaxDetections>` turns a FOMO model's per-cell int8 class map (Edge Impulse's "Faster Objects, More Objects", class 0 the background) into detections: cells whose best foreground score reaches a threshold, grouped by class into 4- or 8-connected regions, each reported with its class, best score, size and probability-weighted centroid in 1/256 of a cell, strongest first. Integer only, 3 bytes of caller-owned workspace per cell, no recursion. The importers run a per-cell softmax as one row per cell, and `fomo=N` (`--fomo N`) also generates the decoder for the model's grid
- **Detection post-processing** (`cpp/qdetection.hpp`) -- `QDetectionPostProcess` decodes an SSD-style int8 detector's box encodings against its anchors and runs non-maximum suppression, fast or regular, which is the work of TensorFlow Lite's `TFLite_Detection_PostProcess` operator. Every count, box, class and score equals TFLite Micro's on 44 input sets, ties and scores on the threshold included. Scores are thresholded, sorted (a stable counting sort) and suppressed as int8 values, and boxes are decoded only when needed, in the same double arithmetic as TFLite Micro, with `exp` read from a 256-entry table built on the host. The scratch is 29 bytes per anchor (57 KB for SSD MobileNet's 1,917 anchors), and `qDetectionBoxesAlwaysValid` proves on the host that no int8 encoding decodes to an empty box, the check TFLite Micro repeats on every call. A 192-anchor, 3-class detector's step takes 75k cycles on a Cortex-M4 (0.75 ms at 100 MHz) and 616k on a Cortex-M0+ (19 ms at 32 MHz); SSD MobileNet's shape, 1,917 anchors x 90 classes, 3.66M on the Cortex-M4 (`benchmarks/tier1_onboard`, `IMG=detect`)
- **Palettized weights** (`cpp/qpalette.hpp`) -- `QDensePalettized`, `QConv2DPalettized` and `QDepthwiseConv2DPalettized`: each weight a 1- to 7-bit index into a table of int8 codes, one table per output channel or one per layer, in TFLite Micro's LUT compression layout (one big-endian bit stream of indices, tables of a fixed stride). The table values are int8 codes on the layer's own scales, so the layers are bit-exact with the int8 layers over the decoded weights and keep their biases and requantizers. Each layer decodes its weights onto the stack, at most `TINYMIND_PALETTE_DECODE_MAX_BYTES` (1,024) at a time (a whole small convolution, a filter of a larger one, one dense row, or four with the Arm DSP backend's four-row kernel), and runs the int8 kernels over them. The ONNX, TFLite and PyTorch code generators take `palette_bits=N`: `palettize_int8` clusters each channel's int8 codes after training by exact 1-D k-means, with no retraining. The TFLite importer also reads models compressed by TensorFlow Lite Micro's own tool (`TFLM_DECODE`, LUT method): each compressed weight layer runs palettized at the tool's index width, in exactly TFLM's compressed bytes, bit-exact with TFLM running the compressed model, and decoded as the layer reads it rather than into the arena. On `examples/onnx_digits_int8`, 3-bit palettes take the weights from 3,408 to 1,678 bytes (int4's size) and score 97.3% against 97.0% for int8, where int4 requantized after training averages 1.7 points below int8; the model takes 6.3% longer than int8 on a Cortex-M4 with scalar kernels, 10.6% with the DSP backend and 9.6% on a Cortex-M0+, almost all of it the dense layer's weights decoded on every call (`benchmarks/tier1_onboard`)
- **Weight blobs for over-the-air updates** (`cpp/qweightblob.hpp`) -- the ONNX, TFLite and PyTorch code generators' `weights_blob=True` writes a `model.hpp` that keeps no trained value in its code: weights, biases, requantizers, zero points, the add and softmax parameters, activation tables and the model's input and output grids are members of a `ModelParams` struct, which the generated `bindWeights(blob, size, params)` fills from a weight blob at run time. A model retrained with the same architecture then ships as a new blob, with no rebuild. The blob has a 32-byte header (magic, format version, a layout hash of the architecture, payload size, model version, and CRC-32s of the payload and the header), and `bindWeights` refuses a blob that is truncated, corrupt, of another format version or for another architecture, and any requantizer, shift or clamp the layers are not defined for. int8 arrays (weights, palette indices and tables, activation tables) are read in place, so they stay in flash; int32 values and requantizers are decoded into `ModelParams` in RAM, so the blob needs no alignment and does not depend on endianness. `weights_blob()` writes a blob and checks it against the deployed code's `kModelLayoutHash`. CRC-32 detects corruption, not tampering: authenticate the blob in the update path. On `examples/onnx_digits_int8` the blob is 4,316 bytes and `ModelParams` 892 bytes of RAM; the code bound to it is 4,484 bytes on a Cortex-M0+ at `-Os`, a bind takes 0.7 ms on a Cortex-M4 at 100 MHz and 3.4 ms on a Cortex-M0+ at 32 MHz, and the bound model runs 6.9% slower than the constexpr one on a Cortex-M4 with scalar kernels, 6.7% with the DSP backend and 8.7% on a Cortex-M0+ (`benchmarks/tier1_onboard`), the cost of parameters the compiler can no longer fold
- **Packed int4 weights** (`cpp/qint4.hpp`) -- `QDenseInt4`, `QConv2DInt4` (per-channel, pointwise with a 1x1 kernel) and `QDepthwiseConv2DInt4`: layers over int4 weights packed two per byte in TFLite / ONNX order (element k in the low nibble when k is even, each weight tensor packed as one), int8 activations, int32 accumulation and one requantizer per output channel; bit-exact with the int8 layers for the same weight values, at half the weight flash. `packInt4` / `unpackInt4`, and `quantizeInt4PerChannel` (host) for symmetric per-channel codes in -7..7. The ONNX code generator's `int4_dense=True` and `int4_conv=True` requantize dense and convolution layers to per-channel int4; on `examples/onnx_digits_int8` both together take the model's weights from 3,408 to 1,704 bytes, and with quantization-aware training (`apps/import_onnx/tinymind_qat.py`) the int4 model averages 96.46% accuracy over 10 training seeds against 96.83% for int8 (95.11% without it). A convolution of up to 1,024 weights (`TINYMIND_INT4_CONV_UNPACK_MAX_BYTES`) unpacks them onto the stack for its call and runs the int8 kernels; the dense layer's dot product runs on SMLAD with the Arm DSP backend (eight weights per word load, two rows per pass). On the boards the int4 model takes 3.6% longer than int8 on a Cortex-M4 with the DSP backend, 3.5% longer on a Cortex-M0+ and 1.1% longer on a Cortex-M4 without it, for 672 to 704 more bytes of stack (`benchmarks/tier1_onboard`)
- **int16 activations with int8 weights (16x8)** -- TFLite's 16x8 scheme on the existing layers: `QDense`, `QConv2D` / `QConv2DPerChannel`, `QDepthwiseConv2D`, `QMaxPool2D` and `QAdd` take int16 activations, int8 weights and (except `QAdd`) an int64 accumulator, and `QSoftmaxInt16` is TFLite's int16 softmax, bit for bit (checked against rows TFLite itself produced). `Requantizer<int64_t, int16_t>` computes exactly what TFLite's 64-bit `MultiplyByQuantizedMultiplier` computes; the int16 x int8 dot product sums blocks of 256 terms in int32 before widening, so Cortex-M0+ makes no 64-bit multiply per term. `qApplyLUT16` is TFLite's 513-entry interpolated int16 lookup, and `buildQSigmoidLUT16` / `buildQTanhLUT16` (host) fill it with samples on its knots, within 2 output steps of the function. `qSigmoidInt16` / `qTanhInt16` are TFLite Micro's own int16 LOGISTIC and TANH, and `QSoftmaxInt16MicroTables` gives `QSoftmaxInt16` TFLite Micro's float-built tables; the TFLite importer uses them to run a model converted in the 16x8 scheme bit for bit with TFLite Micro. The ONNX code generator's `activation_bits=16` turns an int8 ONNX Runtime model into a 16x8 one without recalibration; on `examples/onnx_digits_int8` its logits are 126x closer to the same weights run with float activations, for twice the activation RAM. On the boards that model is 10% faster than int8 on a Cortex-M0+ and 5.7% slower on a Cortex-M4 with scalar kernels; with the Arm DSP backend, which runs the 16x8 dot product on SMLAD and requantizes with SMLAL, it is 25% slower (`benchmarks/tier1_onboard`)
- **Requantizer contract** -- `Requantizer` takes any multiplier, shift, zero point and clamp bounds. `quantizeMultiplier` (and the PyTorch importer's `quantize_multiplier`) always returns a shift in -31..31. A CBMC proof (`unit_test/formal/requantizer`) shows `apply()`, and `QAdd`'s one-rounding input rescaling, free of undefined behaviour and equal to their definition, computed exactly, for every input at every shift in that range and at several past each end, in both rounding kinds
- **Both of TensorFlow Lite Micro's roundings** -- TensorFlow Lite Micro rounds an int32 rescale once by default since December 2026, and rounded twice before. tinymind matches either one: double rounding is the default, `TINYMIND_SINGLE_ROUNDING=1` selects single rounding for the whole program, and models generated by the importers follow the setting (a weight blob for a model with a `LEAKY_RELU`, or with an int8 softmax whose input scale is above 16, works with the default only)
- **Transformer input layers** -- `QEmbedding` (int8 token-id gather from a `[Vocab, E]` table, optional requantizer onto a downstream grid) and `QPositionalEncoding1D` (fused affine add of a sinusoidal or learned positional table; host `sinusoidalPositionalTable()` generator)
- **Activations** -- `qrelu` / `qrelu6` plus `clampForRelu` / `clampForRelu6` helpers that fold the activation into the upstream Requantizer's saturation pass; 256-entry int8 sigmoid / tanh / GELU / ELU LUTs via `buildQSigmoidLUT` / `buildQTanhLUT` / `buildQGeluLUT` / `buildQEluLUT` (GELU's is TensorFlow Lite's int8 table, exact or tanh-approximate; ELU's holds TFLite Micro's results) + `qApplyLUT` / `qApplyLUTBuffer` -- no `<cmath>` on the inference path
- **Host-side calibration** (`cpp/include/qcalibration.hpp`, gated on `FLOAT && STD`) -- `RangeObserver`, `PercentileObserver`, `KLDivergenceObserver` (TensorRT entropy), `crossLayerEqualizeDense` / `crossLayerEqualizeConv2D` (Nagel CLE), `computeAffineParamsAsymmetric` / `Symmetric`, `computePerChannelSymmetricScales`, `quantizeBuffer`, `buildRequantizer`, `buildRescaler`, `buildQAddParams`, `buildQMulRequantizer`, `foldBatchNorm` (Conv2D+BN fusion), `buildQBatchNormChannelParams`, `buildQSoftmaxExpLUT`, `buildQSoftmaxFixedPointParams`, `buildQLSTMParams` / `quantizeQLSTMBiases`, `buildQGRUParams` / `quantizeQGRUBiases`, `buildQCfCParams` / `quantizeQCfCBias` / `quantizeQCfCTimeBias`, `buildQFFTTwiddles`, `qAttentionInvSqrt`
- **Pure integer at runtime**: deployable shape is `TINYMIND_ENABLE_QUANTIZATION=1, FLOAT=0, STD=0`; `unit_test/embedded` exercises this corner as `quant_freestanding`; `unit_test/quantization` Boost.Test suite covers the math (Requantizer round-trip, per-channel depthwise, calibration, Phase 11-15 ops, SIMD bit-exactness)
- **End-to-end examples**:
  - [`examples/pytorch_quant/xor/`](examples/pytorch_quant/xor/) -- PyTorch float training + per-tensor calibration + `weights.hpp` emission, then a pure-integer C++ forward pass through `QDense` + `qrelu` + `QDense` + int8 sigmoid LUT
  - [`examples/kws_cortex_m_int8/`](examples/kws_cortex_m_int8/) -- side-by-side counterpart to `examples/kws_cortex_m/`; same MobileNet-style KWS pipeline, comparable CSV cycle/byte report, ~4x smaller weight footprint on the convolutional layers
  - [`examples/onnx_digits_int8/`](examples/onnx_digits_int8/) -- a residual CNN trained in PyTorch, quantized by ONNX Runtime, and run from the generated `model.hpp` (layer objects, a static activation memory plan and `forward()`): 97.0% on the UCI optical digits, the same class as ONNX Runtime on 1,795 of 1,797 test digits, all activations in a 1,024-byte arena
  - [`examples/int8_on_device_training/`](examples/int8_on_device_training/) -- the int8 digits model trained on the device after its input shifts, through the generated `backward()`, six ways (head, biases, both, a sparse update, the last two layers, every bias through the residual trunk) from 1 to 10 labelled digits per class. A photometric shift (blur, black level, gain) takes it from 97.0% to 73.8%, and training the biases alone (136 bytes) brings it back to 91.7% while keeping 94.9% on the original digits; moved one pixel as well, it falls to 19.8%, and the biases with the head reach 77.8% against 67.1% for the head alone. A step takes 4.4 ms forward plus 0.7 to 2.0 ms backward on a 100 MHz Cortex-M4
  - [`examples/tflite_digits_int8/`](examples/tflite_digits_int8/) -- a residual CNN trained in Keras, converted to an int8 `.tflite` model by `TFLiteConverter`, and run from the `model.hpp` the TFLite importer generated: 96.1% on the UCI optical digits, all 17,970 test outputs equal to TensorFlow Lite for Microcontrollers', all activations in a 1,536-byte arena. `make run`, `make bench`, `make golden`
  - [`examples/tflite_mobilenet_v3_int8/`](examples/tflite_mobilenet_v3_int8/) -- a scaled-down MobileNetV3 (hard-swish, squeeze-excite gates with their broadcast multiply, stride-2 and 5x5 depthwise convolutions, a residual block) trained in Keras, converted to an int8 `.tflite` model, and run from the generated `model.hpp`: all 17,970 test outputs equal TFLM's, 98.4% accurate, a 2,688-byte arena, 9.1 ms per digit on a Cortex-M4 with the Arm DSP backend
  - [`examples/tflite_streaming_int8/`](examples/tflite_streaming_int8/) -- a 1D CNN that detects a bearing fault in a synthetic vibration signal, run one 20 ms frame per `step()` from the `model_stream.hpp` the TFLite importer generated, beside `forward()` over the whole 32-frame window from the same `.tflite` file: every output of both equals TensorFlow Lite for Microcontrollers', `step()` needs 600 bytes of RAM against 1,408, and on the build host it takes about 0.9 µs per frame against 10.7 µs. `make run`, `make bench`, `make golden`
  - [`examples/tflite_micro_speech_int8/`](examples/tflite_micro_speech_int8/) -- TensorFlow Lite for Microcontrollers' micro_speech from audio to keyword: its audio preprocessor imported as a `QMicroFrontend` and its int8 keyword model as a generated `model.hpp`, run on its four recordings and on a five-second stream of them; every feature and score equals TFLM's. On the F411 the front end takes 1.3 ms per 20 ms frame and the model 9.8 ms with SMLAD. `make run`, `make plot`
  - [`examples/tflite_fomo_digits_int8/`](examples/tflite_fomo_digits_int8/) -- FOMO-style detection: a Keras model ending in a softmax at every cell of an 8 x 8 grid, imported from its int8 `.tflite` file with `fomo=10`, finds the digits in 32 x 32 scenes and `QFomoDecoder` reports them as centroids: precision 0.963 and recall 0.955 on 1,522 test digits, a mean centroid error of 1.66 pixels, every output equal to TFLM's, an 8,960-byte arena. `make run`, `make bench`, `make golden`
  - [`examples/tflite_autoencoder_digits_int8/`](examples/tflite_autoencoder_digits_int8/) -- anomaly detection with an int8 autoencoder: trained on the digits 0 to 4 alone and imported from its `.tflite` file with `reconstruction=True`, it ranks unseen digits above normal ones with an AUROC of 0.962, against 0.898 for a full-covariance Gaussian, which in turn is better at pixel noise. Every output equals TFLM's, and on the Cortex-M0+ the model takes 2.9 ms and its score 0.07 ms. `make run`, `make bench`, `make golden`
  - [`examples/tflite_eegnet_int8/`](examples/tflite_eegnet_int8/) -- EEGNet with ELU tells apart three imagined movements and rest from 2 seconds of EEG on 38 electrodes, imported from its int8 `.tflite` file: 64.4% mean accuracy over five folds of people it was not trained on (chance is 25%), every output equal to TFLM's. Combining the electrodes before filtering in time, the same function in float, cuts input plus arena from 38,306 to 7,490 bytes and the time on the F411 from 82.8 to 4.7 ms. `make run`, `make bench`, `make golden`
  - [`examples/tflite_ecg_int8/`](examples/tflite_ecg_int8/) -- a network with 720 bytes of weights sorts heartbeats into normal, early and ventricular ones, imported from its int8 `.tflite` file. On 22 people it was not trained on it finds 88.7% of the ventricular beats and 72.3% of those alarms are right; its early-beat output does not carry over to new people. Every output equals TFLM's. 9.1 ms per beat on the Cortex-M0+, where TFLM does not fit, and 0.87 ms on the F411 against 1.66 ms for TFLM with CMSIS-NN. `make run`, `make bench`, `make golden`
  - [`examples/resnet_block_int8/`](examples/resnet_block_int8/) -- int8 residual block (`QPad2D` -> `QConv2DPerChannel` -> `qrelu` -> `QPad2D` -> `QConv2DPerChannel` -> `QAdd` -> `qrelu`) with per-channel weight scales
  - [`examples/resnet18_block_int8/`](examples/resnet18_block_int8/) -- int8 ResNet-18-shaped stem + one basic-block stage. `make run`, `make bench`, `make golden`
  - [`examples/mobilenetv2_int8/`](examples/mobilenetv2_int8/) -- int8 MobileNetV2 inverted-residual block sequence with linear bottlenecks
  - [`examples/transformer_encoder_int8/`](examples/transformer_encoder_int8/) -- int8 encoder block: `QLayerNorm1D` -> `QAttention1D` -> `QAdd` -> `QLayerNorm1D` -> `QDense` + `qrelu` -> `QDense` -> `QAdd`. ~0.7% max-abs error vs float on bundled dataset
  - [`examples/transformer_encoder_stack_int8/`](examples/transformer_encoder_stack_int8/) -- end-to-end from token ids: `QEmbedding` -> `QPositionalEncoding1D` (sinusoidal) -> N grid-chained linear-attention encoder blocks. ~1% max-abs error vs float
  - [`examples/transformer_encoder_stack_softmax_int8/`](examples/transformer_encoder_stack_softmax_int8/) -- same stack with `QAttentionSoftmax1D` (int8 score grid + exp LUT + 1/256 probability grid). ~1% max-abs error vs float
  - [`examples/seq2seq_int8/`](examples/seq2seq_int8/) -- int8 encoder-decoder (seq2seq): encoder memory -> decoder block (`QCausalAttention1D` causal self-attn + `QCrossAttention1D` cross-attn + FFN). Asserts the O(1) KV-cache `step()` decode matches the full-sequence `forward()` byte-for-byte. ~0.6% max-abs error vs float
  - [`examples/seq2seq_softmax_int8/`](examples/seq2seq_softmax_int8/) -- softmax-decoder variant: `QCausalAttentionSoftmax1D` (growing KV cache) + `QCrossAttentionSoftmax1D` + exp LUTs. Same incremental==full-sequence byte-identical check. ~0.7% max-abs error vs float
  - [`examples/tiny_generate_int8/`](examples/tiny_generate_int8/) -- decoder-only nano-LM: autoregressive greedy decode via `QCausalAttention1D::step()` over a fixed E×E KV state (O(1) attention memory, any length). int8 greedy decode reproduces the float reference's tokens (48/48)
  - [`examples/state_space_int8/`](examples/state_space_int8/) -- diagonal state-space (S4-lite): `QStateSpace1D` (LTI) + `QSelectiveStateSpace1D` (input-gated) streaming sequence filter, O(1) state for any length; int8 `step()` matches full-sequence `forward()` byte-for-byte. ~0.8% max-abs error vs float
  - [`examples/gbdt_tabular_int8/`](examples/gbdt_tabular_int8/) -- int8 gradient-boosted decision trees (`QGBDT` over `QDecisionTree`): tabular 3-class ensemble, compare+branch inference (no MACs), quantized thresholds reproduce the float tree's decision regions (~98% over a dense grid; rest are boundary cells)
  - [`examples/mixed_precision_kws/`](examples/mixed_precision_kws/) -- mixed-precision: int8 frontend -> fp16 attention head -> int8 classifier. Exercises Phase 9 qbridge converters
  - [`examples/mixed_precision_mlp_int8_qformat/`](examples/mixed_precision_mlp_int8_qformat/) -- hybrid int8 affine <-> Q8.8 via Phase 17 pure-integer bridges. Deployable at `QUANT=1 FLOAT=0 STD=0`
  - [`examples/import_demo/`](examples/import_demo/) -- end-to-end Phase 15 importer flow. 3-8-4-2 MLP, three observers + CLE, ~0.004 max-abs error vs float
  - [`examples/import_lstm_demo/`](examples/import_lstm_demo/) -- importer flow for a sequence model: one `nn.LSTM` (3 inputs, 8 hidden, 24 steps) and a linear head become `QLSTMCell` + `QDense`; 0.063 (int16 cell) and 0.074 (int8 cell) max-abs output error vs float
  - [`examples/perf_matrix/`](examples/perf_matrix/) -- SIMD gate bench. Same int8 conv + dense block under each enabled `TINYMIND_ENABLE_SIMD_*` combo, emits CSV per backend with invariant `output_checksum`
  - [`unit_test/integration/`](unit_test/integration/) -- Phase 16/17 golden-byte regression suite. Locks twelve exemplars' output byte-for-byte across SIMD gate combos and compilers (the int8 exemplars plus the Q16.16 ANFIS one)

### Mixed-Precision Bridges (optional, `TINYMIND_ENABLE_FP16=1` and/or `TINYMIND_ENABLE_FLOAT=1`)

Composability between the previously orphaned `QValue` (Q-format) and `QAffineTensor` (int8 affine) pipelines, plus a half-precision storage tier:

- **`cpp/qbridge.hpp`** -- pointwise type converters at layer boundaries: `affineDequantize` / `affineQuantize`, `qValueToFloat` / `floatToQValue`, `qValueToAffine` / `affineToQValue`, buffer-batch versions. Float path gated on `TINYMIND_ENABLE_FLOAT`. Pure-integer parallel path gated on `TINYMIND_ENABLE_QUANTIZATION` (independent of `FLOAT`): `affineToQValueInt` / `qValueToAffineInt` reuse the gemmlowp Q0.31 `multiplyByQuantizedMultiplier` primitive so the deployable freestanding shape `FLOAT=0 STD=0 QUANT=1` can mix Q-format and int8 affine tiers without `<cmath>`
- **`cpp/include/tinymind_fp16.hpp`** -- software-only `fp16_t` (IEEE 754 binary16) and `bf16_t` (bfloat16) storage structs over `uint16_t`. Conversion helpers handle normals, subnormals, Inf, NaN. SIMD specialization via Phase 14's `simd_neon_fp16.hpp` on NEON FEAT_FP16 targets
- **Bridge variants** -- `fp16ToAffineI8`, `affineI8ToFp16`, `bf16ToAffineI8`, `affineI8ToBf16` when `TINYMIND_ENABLE_FP16=1`

### SIMD Performance Backend (optional, `TINYMIND_ENABLE_SIMD_*=1`)

ISA-capability-gated SIMD specializations on the inner reduction loop of `QDense`, `QConv2D`, `QConv2DPerChannel`, `QPointwiseConv2D`, `QPointwiseConv2DPerChannel`. Every gate defaults to `0`; with all gates off the layer bodies fall back to a scalar dispatch that emits **byte-identical** output to the pre-SIMD build.

- **Gates** -- `TINYMIND_ENABLE_SIMD_NEON`, `_NEON_DOTPROD`, `_NEON_FP16`, `_SVE`, `_SVE2`, `_HELIUM_MVE_I`, `_HELIUM_MVE_F`, `_ARM_DSP`, `_RVV`, `_AVX2`, `_AVX_VNNI`, `_AVX512F`, `_AVX512_VNNI`, plus the orthogonal `TINYMIND_ENABLE_OPENMP`
- **Prerequisite chain** -- each `simd_*.hpp` opens with a `static_assert` enforcing Arm's dependency table: `DOTPROD` requires `NEON`; `SVE`/`SVE2`/FP16-vector require `NEON`; `AVX_VNNI` requires `AVX2`; `AVX512_VNNI` requires `AVX512F`; the two Helium gates are M-profile only and mutually exclusive with `NEON`/`SVE`; `ARM_DSP` requires a target that defines `__ARM_FEATURE_DSP` (refused on Cortex-M0/M0+/M3/M23); `RVV` requires a RISC-V target that defines `__riscv_vector`. Misconfiguration fails at compile time
- **Dispatch** -- public entry point `tinymind::simd::int8DotWithZeroPoint` in `cpp/include/simd/simd_dispatch.hpp`. Backend precedence on x86: `AVX512_VNNI > AVX512F > AVX_VNNI > AVX2 > scalar`; on Arm: `SVE > NEON_DOTPROD > NEON > HELIUM_MVE_I > ARM_DSP > scalar` (SVE requires the NEON gate, so it must come first to be selectable); on RISC-V: `RVV > scalar`. `activeBackendName()` reports the resolved choice
- **Bit-exactness** -- every integer backend is bit-exact with the scalar reference. AVX2 avoids `PMADDUBSW` (saturates); AVX-VNNI / AVX-512-VNNI use the uint8-shift trick so `VPDPBUSD` reduces exactly. Float SIMD reductions are not bit-exact -- invariant applies to integer paths only
- **Filters along time** -- a `QDepthwiseConv2D` with a one-dimensional kernel at stride 1 lines the samples of a channel up in memory and sums four neighbouring windows at once, with an SMLAD kernel on Cortex-M4 / M7 and a portable one on cores without a vector unit. On a Cortex-M4 at 100 MHz the 43-sample filter of [`examples/tflite_eegnet_int8`](examples/tflite_eegnet_int8/) takes 1.8 ms
- **Validated by execution** -- every Arm backend and AVX2 runs in CI, not just compiles: AVX2 on the x86 runner; NEON, NEON dot product, NEON fp16 and SVE on an arm64 runner (SVE also under `qemu-aarch64` at 128/256/512/2048-bit vectors); the Cortex-M SMLAD and Helium MVE-I / MVE-F backends on QEMU's Cortex-M4 and Cortex-M55 machines; the RISC-V vector backend under `qemu-riscv64`, with the V extension and with Zve32x alone, at several vector lengths. Each is checked bit-exact against the scalar reference, and the SMLAD backend is also formally proven equal to it. The AVX-512 backends are compiled in CI but run only on a host that has the instructions, and AVX-VNNI is not run in CI. See [Quality Gates](#quality-gates)
- **Threading** -- `cpp/include/threading.hpp` exposes `TINYMIND_PARALLEL_FOR_OUTER` (expands to `#pragma omp parallel for` when `TINYMIND_ENABLE_OPENMP=1`, nothing otherwise). Wired on the output-filter loop of `QConv2D` / `QConv2DPerChannel`. Orthogonal to every SIMD gate; caller passes `-fopenmp`
- **No runtime CPU dispatch** -- library compiles for one ISA per build; fat-binary dispatch is the caller's problem. No `__builtin_cpu_supports` / `getauxval` in library headers; the build system maps `-march=` flags to `TINYMIND_ENABLE_SIMD_*=1`

### Importer Tooling

- **`apps/import_pytorch/tinymind_import.py`** -- PyTorch -> tinymind int8 importer (pure-numpy core). Caller assembles `Dense` / `Conv2D` / `BatchNorm2D` / `ReLU` / `Sigmoid` / `Tanh` / `Softmax` descriptors carrying numpy weights from `torch.state_dict`. A model may start with one `nn.LSTM` (`LSTM` descriptor, int16 or int8 cell state), which becomes a `QLSTMCell`; bidirectional, projected and stacked LSTMs are rejected. `fuse_layers` folds Conv2D-then-BatchNorm pairs. `calibrate` streams data through the float reference with `MinMaxObserver` / `PercentileObserver` / `KLDivergenceObserver` per layer. `emit_weights_header` writes a tinymind-format `weights.hpp`, and `generate_model` also writes a whole `model.hpp` (constexpr layers, planned arena, `forward()`) through the ONNX code generator, ReLUs folded into the layer before them; its `activation_bits=16`, `int4_dense` and `int4_conv` options apply. No PyTorch dependency at module import
- **`apps/import_onnx/tinymind_import_onnx.py`** -- ONNX importer for models quantized by `onnxruntime.quantization.quantize_static`, in either QDQ (the default) or QOperator format. Maps `Conv` / `Gemm` / `MatMul` (+ bias `Add`) to `QConv2D` / `QConv2DPerChannel` / `QDense` with OHWI conv and `[out][in]` dense weights, depthwise `Conv` to `QDepthwiseConv2D`, dilated and grouped `Conv` to `QConv2DGeneral`, QDQ `ConvTranspose` to `QConvTranspose2D`, `MaxPool` (padded, `auto_pad` `SAME_*` and `ceil_mode` included) to `QMaxPool2D`, average and global average pooling to a `QDepthwiseConv2D` that averages and changes grid in one rounding (or to `QAvgPool2D` when padded), a residual `Add` to `QAdd` (`QAddBroadcast` for a broadcast or constant operand), `Mul` to `QMulBroadcast`, `Concat` to `QConcatSlice` (`QConcatSliceRequantized` for an input on another grid), `Sub` to `QSubBroadcast` (a table for a scalar constant), `Max` / `Min` to `QMinMaxBroadcast` after a table onto the output's grid for each operand on another (exact, since quantizing keeps the order of two values), `PRelu` with a constant slope to `QPRelu`, constant `Pad` to `QPad`, nearest `Resize` to `QResizeNearest2D` with ONNX Runtime's index for every coordinate transformation and rounding mode, linear `Resize` (QDQ) to `QResizeBilinear2D`, `Split` and one-axis `Slice` to `QSlice`, `Transpose` to `QTranspose` (folding the shape arithmetic torch exports for pads and sizes), a `MatMul` of two activations (`QLinearMatMul`) to `QBatchMatMul`, `ReduceMax` to `QReduceMax` (exact, after a table onto the output's grid) and a final `ArgMax` to `QArgMax`, and `LeakyRelu` / `HardSigmoid` / `HardSwish` / `Gelu` (opset 20) to lookup tables; checks that each layer reads an earlier layer's output in the grid it was written in, and records which layers each one reads; permutes a flattened NCHW input to NHWC order, carries per-channel scales and precomputed requantizers, and raises `ValueError` for any op or setting it cannot map exactly. `make test` (with a torch + onnxruntime venv) compiles the emitted header and matches ONNX Runtime to 1 LSB (3 LSB for a residual model with average pooling in QDQ form, where ONNX Runtime averages in float and rounds ties to even). The `onnx` package is imported lazily inside `parse_onnx_model`
- **`apps/import_onnx/tinymind_model_codegen.py`** -- whole-model code generation for the records the ONNX importer parses. Writes `model.hpp`: one `constexpr` layer object per layer (weights, biases and requantizers bound at compile time, so the objects sit in flash), the Sigmoid / Tanh lookup tables and the `QAdd` / softmax parameters (computed by Python mirrors of the host builders, checked against them, so the model builds with `FLOAT=0`, `STD=0`), a static memory plan that puts every intermediate activation at a fixed offset in one caller-owned arena (greedy-by-size placement over live ranges, element-wise layers written over an input that dies there, and a convolution or pool written over its dying input where that makes the arena smaller, starting far enough below it that it only overwrites rows already read: MLPerf Tiny's ResNet-8 in 33,792 bytes instead of 49,152; with `overlap="all"`, depthwise and pointwise layers too, run in bands of rows by `QBanded`, which puts the keyword-spotting DS-CNN in 11,840 bytes instead of 16,000 at 19% more cycles on a Cortex-M4), and `forward(input, output, arena)`, with an overload that calls a hook before and after every layer (to time layers or trace activations; the default hook compiles away) and `forwardLayer(i, ...)`, which runs one layer at a time so the work can be spread across ticks. An unpadded stride-1 1x1 convolution becomes a `QPointwiseConv2D` / `QPointwiseConv2DPerChannel`. With `streaming=True` it writes `step(frame, output, state, arena)` instead: for a model over a window of frames whose layers have stride 1 and no padding along time, each call takes one new frame and computes one frame per layer, keeping each tensor's last frames in a caller-owned state, and its outputs equal `forward()`'s over the window ending at that frame, bit for bit. `row_stream` runs the model's first convolutions, depthwise layers and pools as one row-streamed stage (`cpp/qrowband.hpp`), their outputs in windows of a few rows, at the stage length that gives the smallest arena: TFLM's `person_detect` needs 17,664 bytes instead of 55,296. The header states the arena size, the size with one buffer per output and the bytes live during the busiest layer. The tests require the generated model to equal a hand-wired program bit for bit, run it clean under ASan and UBSan, and check the planner on 400 random graphs against a byte-tagging simulator. `examples/onnx_digits_int8` runs a generated model in CI
- **`apps/import_trees/tinymind_import_trees.py`** -- tree-ensemble importer. scikit-learn decision trees, random forests, extra trees and gradient boosting, XGBoost and LightGBM, as classifiers or regressors, and scikit-learn's `IsolationForest` (summed path length, `kAnomalyThreshold` from `offset_`, `predict()` 1 for an outlier), become a C++14 header of `QStaticDecisionTree` / `QStaticGBDT` pools that runs under every qtree policy (inline, compact, walk). Integer features reproduce every split exactly; calibrated float features go onto a per-feature int8 / uint8 / int16 grid. `verify()` compiles the header and checks it bit-exact against the importer's reference
- **`apps/uncertainty/tinymind_uncertainty.py`** -- fits the combiner of `QTemporalUncertainty`. It mirrors the header's integer features bit for bit, fits a logistic map by Newton's method on frames labelled wrong or out of distribution, quantizes it to Q12 and writes the weights as a C++ header; `make test` (numpy, host g++) checks the mirror against the compiled header and the fitted score against confidence alone
- **`apps/features/tinymind_features.py`** -- the Python mirror of `cpp/qfeatures.hpp`: `time_stats` and `BandEnergies` compute the header's features bit for bit from recorded windows, for training a model on the host, and the table builders and `write_tables_header` give the device the same window, twiddle and band tables; `make test` (numpy, host g++) checks every function against the compiled header
- **`apps/import_tflite/tinymind_import_frontend.py`** -- reads TFLite Micro's audio preprocessor model (the signal library's `SignalWindow`, `SignalFftAutoScale`, `SignalRfft`, `SignalEnergy`, `SignalFilterBank`, `SignalFilterBankSquareRoot`, `SignalFilterBankSpectralSubtraction`, `SignalPCAN` and `SignalFilterBankLog`, then an optional integer mapping to int8) and writes a header of `QMicroFrontend`'s tables and parameters, with kissfft's FFT twiddles; anything outside that chain is refused. `make test-frontend` checks the front end against TFLM's interpreter bit for bit on streams of frames; it needs a tensorflow + tflite-micro venv and is not run in CI
- **`apps/import_tflite/tinymind_import_tflite.py`** -- TensorFlow Lite importer for int8 `.tflite` models (full-integer `TFLiteConverter` output) and 16x8 ones (int16 activations, int8 weights, int64 or int32 biases: convolution, depthwise, dense, `ADD`, pooling, `MEAN`, `SOFTMAX`, `LOGISTIC`, `TANH` and `RELU` on the model's own int16 grids, bit-exact with TFLM). Reads the flatbuffer with numpy alone (`tflite_flatbuffer.py`, checked field by field against TensorFlow's schema reader) and maps `CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, `ADD`, `MAX_POOL_2D`, `AVERAGE_POOL_2D`, `MEAN` over H and W, `SOFTMAX`, `LOGISTIC`, `TANH`, `RELU`, `RESHAPE` / `SQUEEZE` / `EXPAND_DIMS` (Keras' `Conv1D`), `MUL`, `SUB`, `MAXIMUM`, `MINIMUM`, `LEAKY_RELU`, `PRELU`, `PAD` / `PADV2`, `RESIZE_NEAREST_NEIGHBOR`, `RESIZE_BILINEAR`, `SPLIT` / `SPLIT_V`, `TRANSPOSE`, `BATCH_MATMUL`, `UNIDIRECTIONAL_SEQUENCE_LSTM` (a Keras 2 LSTM, TFLM's integer arithmetic), `SVDF` (one frame per call, its state carried between calls in a `ModelState` the caller owns), `STRIDED_SLICE` / `SLICE` along one axis, `REDUCE_MAX`, `ARG_MAX` (the model's output), `CONCATENATION`, `HARD_SWISH`, `GELU`, `TRANSPOSE_CONV`, TFLite Micro's `TFLM_DECODE` (LUT-compressed weights, run palettized at the compressor's width) and the `TFLite_Detection_PostProcess` custom operator of an SSD-style detector (whose generated `forward()` fills a `ModelDetections` of boxes, classes and scores with `QDetectionPostProcess`) onto the ONNX importer's records (dilated, grouped and depth-multiplier convolutions, SAME pooling, and broadcast or constant `ADD` and `MUL` included; the `SPACE_TO_BATCH_ND` -> convolution -> `BATCH_TO_SPACE_ND` a Keras dilated convolution converts to is folded back into one dilated convolution), so `tinymind_model_codegen` writes `weights.hpp` and `model.hpp`. Every constant is derived as TFLM's kernels derive it (double-precision requantizer multipliers, fused RELU / RELU6 clamps, MEAN's 1/area multiplier, LOGISTIC and TANH tables evaluated in TFLM's fixed-point arithmetic), and the generated model matches TFLM's own interpreter bit for bit, whether TFLM rounds twice, its default until 2026-12-16, or once, its default since (`TINYMIND_SINGLE_ROUNDING=1`; see [Rounding](apps/import_tflite/README.md#rounding)) (a model with `GELU`, which TFLM has no kernel for, matches TensorFlow Lite's reference kernels instead), including the MLPerf Tiny keyword-spotting DS-CNN, ResNet-8 and streaming wake word reference models imported with no hand-written code. `--streaming` generates the streaming form. `make test` needs a tensorflow + tflite-micro venv and is not run in CI; `examples/tflite_digits_int8` runs a generated model in CI

### Activation Functions

| Function | Policy Class | Range |
|----------|-------------|-------|
| Linear | `LinearActivationPolicy` | (-inf, inf) |
| ReLU | `ReluActivationPolicy` | [0, inf) |
| Capped ReLU | `CappedReluActivationPolicy` | [0, max] |
| Sigmoid | `SigmoidActivationPolicy` | (0, 1) |
| Tanh | `TanhActivationPolicy` | (-1, 1) |
| ELU | `EluActivationPolicy` | (-1, inf) |
| GELU | `GeluActivationPolicy` | (-0.17, inf) |
| SiLU | `SiLUActivationPolicy` | (-0.28, inf) |
| Softmax | `SoftmaxActivationPolicy` | (0, 1) per class |

Fixed-point activations use pre-computed lookup tables for speed. Floating-point activations use standard math functions. Capped ReLU's cap is a whole number (`CappedReluActivationPolicy<ValueType, 6>` is ReLU6). GELU's derivative is taken at the pre-activation, which feed-forward and Elman layers keep for it. Softmax is the `ClassifierOutputLayerConfiguration` output and trains with cross-entropy.

### Q-Learning

- Tabular Q-learning with configurable reward and learning policies
- Deep Q-Network (DQN) for numbered states, with a network in place of the Q-table (`QValueNeuralNetworkPolicy`)
- Deep Q-learning on observations such as sensor readings (`DeepQLearner` in `deepqlearn.hpp`) -- a replay memory of fixed size, transitions that end an episode, Double DQN targets, and a target network that carries nothing only training needs; [`examples/dqn_cartpole/`](examples/dqn_cartpole/) balances a pole with it in Q16.16

### Benchmark Harness (`cpp/include/bench/`)

- **`bench::readCycleCounter()`** -- reads ARM Cortex-M `DWT->CYCCNT` when built with `-DTINYMIND_BENCH_CORTEX_M`, falls back to `std::chrono::steady_clock` nanoseconds on the host
- **`bench::paintStack` / `bench::stackHighWater`** -- canary-based stack watermarking for worst-case RAM measurement on MCUs
- **`bench::LayerStat` + `writeHeader/writeRow`** -- CSV layer stats (name, weight bytes, activation bytes, cycles) that target any sink with `operator<<` (works with `std::ostream` on host and a minimal UART wrapper on MCU, no `<iostream>` dependency required)
- See [`examples/kws_cortex_m/`](examples/kws_cortex_m/) for an end-to-end KWS-style pipeline using the harness, and [`examples/kws_cortex_m_int8/`](examples/kws_cortex_m_int8/) for the int8 quantized counterpart with comparable CSV output

## Quick Start

Every block below compiles as it stands: one with a `main` is a whole program, the others go inside a function. `make check` builds and runs them all (`tools/check_readme_code.py`). The include paths are `cpp/` and `cpp/include/`; a fixed-point `tanh` or `sigmoid` also needs its table, for example `-DTINYMIND_USE_TANH_8_8=1` and `cpp/lookupTables.cpp`, and `float` or `double` networks need `-DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1`.

### Feed-Forward Network (XOR)

```cpp
#include <cstdlib>
#include <iostream>

#include "qformat.hpp"
#include "neuralnet.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "random.hpp"

// A Q8.8 fixed-point XOR network. Build it from the repository root with
//   g++ -Icpp -Icpp/include -DTINYMIND_USE_TANH_8_8=1 xor.cpp cpp/lookupTables.cpp
typedef tinymind::QValue<8, 8, true> ValueType;
typedef tinymind::FixedPointTransferFunctions<
    ValueType,
    tinymind::UniformRandomWeights<ValueType>,
    tinymind::TanhActivationPolicy<ValueType>,
    tinymind::TanhActivationPolicy<ValueType>> TransferFunctions;

// 2 inputs, 3 hidden neurons, 1 output
typedef tinymind::NeuralNetwork<ValueType, 2, tinymind::HiddenLayers<3>, 1,
    TransferFunctions> XorNetwork;

int main()
{
    // QValue(integer, fraction): ValueType(1, 0) is 1.0. Assigning a bare integer
    // (inputs[0] = 1) would set the raw value, i.e. 1/256 in Q8.8, and a real
    // number (inputs[0] = 0.5) does not compile: use ValueType::fromReal(0.5).
    const ValueType zero(0, 0), one(1, 0);
    const ValueType inputs[4][2] = {{zero, zero}, {zero, one}, {one, zero}, {one, one}};
    const ValueType targets[4][1] = {{zero}, {one}, {one}, {zero}};

    XorNetwork nn;

    // Training: show the network the four patterns in random order. In a fixed
    // order it often settles on the same answer for all of them.
    for (int i = 0; i < 20000; ++i)
    {
        const int pattern = std::rand() % 4;
        nn.feedForward(inputs[pattern]);
        nn.trainNetwork(targets[pattern]);
    }

    // Inference: an output above one half is a 1 (128 is 0.5 in Q8.8)
    int wrong = 0;
    for (int i = 0; i < 4; ++i)
    {
        ValueType output[1];
        nn.feedForward(inputs[i]);
        nn.getLearnedValues(output);
        const bool learned = output[0].getValue() > 128;
        wrong += (learned != (targets[i][0] == one));
        std::cout << "pattern " << i << ": " << output[0].getValue() / 256.0 << std::endl;
    }

    return wrong;
}
```

### Kolmogorov-Arnold Network (XOR)

```cpp
#include <cstdlib>
#include <iostream>

#include "qformat.hpp"
#include "kan.hpp"
#include "kanTransferFunctions.hpp"
#include "random.hpp"

// A Q16.16 fixed-point KAN (B-spline training saturates in Q8.8;
// see examples/kan_xor)
typedef tinymind::QValue<16, 16, true> ValueType;
typedef tinymind::KanTransferFunctions<
    ValueType,
    tinymind::UniformRandomWeights<ValueType>,
    1> TransferFunctions;  // 1 output neuron

// 2 inputs, 5 hidden neurons, 1 output
// GridSize=5, SplineDegree=1 (piecewise linear, best for fixed-point)
typedef tinymind::KolmogorovArnoldNetwork<
    ValueType, 2, 1, 5, 1,
    TransferFunctions,
    true,  // trainable
    1,     // batch size (must be 1: weights update on every trainNetwork call)
    5,     // grid size
    1      // spline degree
> KanNetwork;

int main()
{
    const ValueType zero(0, 0), one(1, 0);
    const ValueType inputs[4][2] = {{zero, zero}, {zero, one}, {one, zero}, {one, one}};
    const ValueType targets[4][1] = {{zero}, {one}, {one}, {zero}};

    KanNetwork kan;

    // A KAN has several weights per connection that all act on the same output,
    // so the default learning rate of 0.15 makes it diverge. This is 0.01.
    kan.setLearningRate(ValueType(0, 655));

    // Training (same API as NeuralNetwork)
    for (int i = 0; i < 20000; ++i)
    {
        const int pattern = std::rand() % 4;
        kan.feedForward(inputs[pattern]);
        kan.trainNetwork(targets[pattern]);
    }

    // Inference: an output above one half is a 1 (32768 is 0.5 in Q16.16)
    int wrong = 0;
    for (int i = 0; i < 4; ++i)
    {
        ValueType output[1];
        kan.feedForward(inputs[i]);
        kan.getLearnedValues(output);
        const bool learned = output[0].getValue() > 32768;
        wrong += (learned != (targets[i][0] == one));
        std::cout << "pattern " << i << ": " << output[0].getValue() / 65536.0 << std::endl;
    }

    return wrong;
}
```

### LSTM Network (Sequence Prediction)

```cpp
#include <cmath>
#include <iostream>

#include "neuralnet.hpp"
#include "floatingPointTransferFunctions.hpp"
#include "random.hpp"

// Float and double networks: build with -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
typedef tinymind::FloatingPointTransferFunctions<
    double,
    tinymind::UniformRandomWeights,
    tinymind::TanhActivationPolicy,
    tinymind::TanhActivationPolicy> FloatTransferFunctions;

// Floating-point LSTM with 16 hidden neurons
typedef tinymind::LstmNeuralNetwork<double, 1,
    tinymind::HiddenLayers<16>, 1,
    FloatTransferFunctions> LstmNetwork;

int main()
{
    // Predict the next sample of a sine wave from the current one
    const int sequenceLength = 50;
    double sequence[sequenceLength];
    for (int t = 0; t < sequenceLength; ++t)
    {
        sequence[t] = 0.8 * std::sin(0.25 * t);
    }

    LstmNetwork nn;
    double output[1];
    double meanSquaredError = 0.0;

    // Sequential training: feed one timestep at a time
    for (int epoch = 0; epoch < 2000; ++epoch)
    {
        nn.resetState();  // clean state each epoch
        meanSquaredError = 0.0;
        for (int t = 0; t < sequenceLength - 1; ++t)
        {
            nn.feedForward(&sequence[t]);
            nn.getLearnedValues(output);
            const double error = sequence[t + 1] - output[0];
            meanSquaredError += error * error / (sequenceLength - 1);
            nn.trainNetwork(&sequence[t + 1]);
        }
    }

    std::cout << "mean squared error: " << meanSquaredError << std::endl;

    return (meanSquaredError < 0.01) ? 0 : 1;
}
```

### Multi-Layer LSTM

```cpp
#include "neuralnet.hpp"
#include "floatingPointTransferFunctions.hpp"
#include "random.hpp"

typedef tinymind::FloatingPointTransferFunctions<
    double,
    tinymind::UniformRandomWeights,
    tinymind::TanhActivationPolicy,
    tinymind::TanhActivationPolicy> FloatTransferFunctions;

// Two LSTM hidden layers: 16 neurons -> 8 neurons -> output
typedef tinymind::LstmNeuralNetwork<double, 2,
    tinymind::HiddenLayers<16, 8>, 1,
    FloatTransferFunctions> DeepLstmNetwork;

// Three LSTM hidden layers
typedef tinymind::LstmNeuralNetwork<double, 2,
    tinymind::HiddenLayers<32, 16, 8>, 1,
    FloatTransferFunctions> DeeperLstmNetwork;

DeepLstmNetwork deep;
DeeperLstmNetwork deeper;
```

Stacks work the same way for `GruNeuralNetwork` and `RecurrentNeuralNetwork` (Elman). Every hidden layer is recurrent, with its own recurrent weights and gates, and every weight trains: one training step matches central finite differences for every weight of an LSTM<4,3>, GRU<4,3>, Elman<4,3> and LSTM<3,4,2> (`test_suite_recurrent_extras` in `unit_test/nn`). `resetState()` clears h (and the LSTM cell state) of every layer, and `setWeights` and the weight files cover every layer.

### GRU Network

```cpp
#include "neuralnet.hpp"
#include "floatingPointTransferFunctions.hpp"
#include "random.hpp"

typedef tinymind::FloatingPointTransferFunctions<
    double,
    tinymind::UniformRandomWeights,
    tinymind::TanhActivationPolicy,
    tinymind::TanhActivationPolicy> FloatTransferFunctions;

// GRU with 8 hidden neurons -- ~25% smaller than equivalent LSTM
typedef tinymind::GruNeuralNetwork<double, 2,
    tinymind::HiddenLayers<8>, 1,
    FloatTransferFunctions> GruNetwork;

GruNetwork nn;
const int sequenceLength = 8;
const double sequence[sequenceLength] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};

// Sequential training (same API as LSTM): two samples in, the next one out
for (int epoch = 0; epoch < 1000; ++epoch)
{
    nn.resetState();
    for (int t = 0; t < sequenceLength - 2; ++t)
    {
        nn.feedForward(&sequence[t]);
        nn.trainNetwork(&sequence[t + 2]);
    }
}
```

### Liquid Cell (CfC, Irregular Sampling)

```cpp
#include "cfc.hpp"

// 1 input, 4 state neurons, backbone width 8. Caller owns the flat parameter
// array (type double here) and the state buffer; step<S> is scalar-templated.
typedef tinymind::cfc::CfCCell<1, 4, 8> Cell;
double params[Cell::NumParams] = {};   // [W_bx][W_bh][b_b][W1 b1][W2 b2][WA bA][WB bB]
// ... load trained params ...

// Samples need not be evenly spaced: each comes with the time since the last
const size_t sequenceLength = 3;
const double sample[sequenceLength] = {0.5, -0.2, 0.1};
const double elapsed[sequenceLength] = {1.0, 0.3, 2.5};

double state[4] = {0, 0, 0, 0};
for (size_t t = 0; t < sequenceLength; ++t)
{
    double next[4];
    const double ts = elapsed[t];      // per-step elapsed time feeds the time-gate
    Cell::step<double>(params, &sample[t], state, next, ts);
    for (size_t i = 0; i < 4; ++i)
    {
        state[i] = next[i];
    }
    // `state` is the cell output; add a readout layer downstream
}
// Train through the existing autodiff: build the loss in RevVar and call
// pinn::sgdStepReverse (define TINYMIND_CFC_REVERSE_TRAINING=1). The LTC cell
// (cpp/ltc.hpp) and int8 QCfCCell (cpp/qcfc.hpp) follow the same pattern.
```

### Training with Gradient Clipping and Weight Decay

```cpp
#include "qformat.hpp"
#include "neuralnet.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "random.hpp"

typedef tinymind::QValue<8, 8, true> ValueType;

// Enable gradient clipping [-1, 1] and L2 weight decay (lambda ~ 1/256)
typedef tinymind::FixedPointTransferFunctions<
    ValueType,
    tinymind::UniformRandomWeights<ValueType>,
    tinymind::TanhActivationPolicy<ValueType>,
    tinymind::TanhActivationPolicy<ValueType>,
    1,                                                  // NumberOfOutputNeurons
    tinymind::DefaultNetworkInitializer<ValueType>,     // initializer
    tinymind::MeanSquaredErrorCalculator<ValueType, 1>, // error calculator
    tinymind::ZeroToleranceCalculator<ValueType>,       // zero tolerance
    tinymind::GradientClipByValue<ValueType>,           // gradient clipping
    tinymind::L2WeightDecay<ValueType>,                 // weight decay
    tinymind::StepDecaySchedule<ValueType, 5000>        // LR decay every 5000 steps
> TransferFunctions;

typedef tinymind::NeuralNetwork<ValueType, 2, tinymind::HiddenLayers<5>, 1,
    TransferFunctions> RegularizedNetwork;

RegularizedNetwork nn;
```

### 1D Convolution (Sensor Feature Extraction)

```cpp
#include "conv1d.hpp"
#include "neuralnet.hpp"
#include "floatingPointTransferFunctions.hpp"
#include "random.hpp"

// 100-point sensor input, kernel=5, stride=2, 8 filters
typedef tinymind::Conv1D<double, 100, 5, 2, 8> ConvType;
// Output: 8 filters * 48 positions = 384 features

ConvType conv;
conv.initializeWeights<tinymind::UniformRandomWeights<double>>();

double sensorData[100] = {};            // your samples
double features[ConvType::OutputSize];  // 384

conv.forward(sensorData, features);

// Feed features into a classifier with 4 outputs
typedef tinymind::FloatingPointTransferFunctions<
    double,
    tinymind::UniformRandomWeights,
    tinymind::TanhActivationPolicy,
    tinymind::TanhActivationPolicy,
    4> TransferFunctions;
typedef tinymind::NeuralNetwork<double, 384, tinymind::HiddenLayers<32>, 4,
    TransferFunctions> Classifier;
Classifier nn;
nn.feedForward(features);
```

### Conv1D + Pool1D + Dropout Pipeline

```cpp
#include "conv1d.hpp"
#include "pool1d.hpp"
#include "dropout.hpp"

// Conv1D: 100-point input, kernel=5, stride=1, 4 filters -> 96 * 4 = 384 outputs
typedef tinymind::Conv1D<double, 100, 5, 1, 4> ConvType;

// MaxPool1D: pool size 2, stride 2, 4 channels -> 48 * 4 = 192 outputs
typedef tinymind::MaxPool1D<double, ConvType::OutputLength, 2, 2, 4> PoolType;

// Dropout: 50% dropout on the 192 pooled features
typedef tinymind::Dropout<double, PoolType::OutputSize, 50> DropoutType;

ConvType conv;
PoolType pool;
DropoutType dropout;

double sensorData[100] = {};            // your samples
double convOut[ConvType::OutputSize];   // 384
double poolOut[PoolType::OutputSize];   // 192
double dropOut[PoolType::OutputSize];   // 192

// Forward pipeline
conv.forward(sensorData, convOut);
pool.forward(convOut, poolOut);
dropout.forward(poolOut, dropOut);  // applies mask during training

// Switch to inference (no dropout)
dropout.setTraining(false);
dropout.forward(poolOut, dropOut);  // identity pass-through
```

### Depthwise-Separable 2D CNN (Keyword Spotting)

```cpp
#include "conv2d.hpp"
#include "depthwiseconv2d.hpp"
#include "pointwiseconv2d.hpp"
#include "pool2d.hpp"

// Input: 20x20x1 (e.g., MFCC tile). Output: 10 class logits.
using Conv1 = tinymind::Conv2D<float, 20, 20, 1, 3, 3, 1, 1, 8>;   // -> 18x18x8
using Pool1 = tinymind::MaxPool2D<float, 18, 18, 8, 2, 2>;          // -> 9x9x8
using Dw    = tinymind::DepthwiseConv2D<float, 9, 9, 8, 3, 3>;      // -> 7x7x8
using Pw    = tinymind::PointwiseConv2D<float, 7, 7, 8, 16>;        // -> 7x7x16
using Gap   = tinymind::GlobalAvgPool2D<float, 7, 7, 16>;           // -> 16
using Dense = tinymind::PointwiseConv2D<float, 1, 1, 16, 10>;       // -> 10

Conv1 conv1; Pool1 pool1; Dw dw; Pw pw; Gap gap; Dense dense;

float input[20 * 20] = {};
float b1[Conv1::OutputSize], b2[Pool1::OutputSize], b3[Dw::OutputSize];
float b4[Pw::OutputSize],    b5[Gap::OutputSize],   logits[Dense::OutputSize];

conv1.forward(input, b1);
pool1.forward(b1, b2);
dw.forward(b2, b3);
pw.forward(b3, b4);
gap.forward(b4, b5);
dense.forward(b5, logits);
```

See [`examples/kws_cortex_m/`](examples/kws_cortex_m/) for the full runnable version with per-layer cycle counts and a port stub for Cortex-M targets.

### Linear Self-Attention (Sequence Processing)

```cpp
#include "selfattention1d.hpp"
#include "random.hpp"

// 32 time steps, 16-dim embedding, 8-dim projections
typedef tinymind::SelfAttention1D<double, 32, 16, 8> AttnType;

AttnType attn;

// Set projection weights (W_q, W_k, W_v)
for (size_t proj = 0; proj < 3; ++proj)
{
    for (size_t r = 0; r < 16; ++r)
    {
        for (size_t c = 0; c < 8; ++c)
        {
            attn.setProjectionWeight(proj, r, c, tinymind::UniformRandomWeights<double>::generateRandomWeight());
        }
    }
}

double sequence[32 * 16] = {};  // input: 32 time steps x 16 features
double attended[32 * 8];        // output: 32 time steps x 8 features

attn.forward(sequence, attended);

// `attended` is the input of whatever follows, such as a classifier
```

### Conv1D + Self-Attention Pipeline

```cpp
#include "conv1d.hpp"
#include "selfattention1d.hpp"

// Conv1D extracts features, self-attention models dependencies
typedef tinymind::Conv1D<double, 128, 5, 2, 4> ConvType;
// Conv output: 4 filters * 62 positions = 248 values
// Reshape as: 62 time steps x 4 features
typedef tinymind::SelfAttention1D<double, 62, 4, 4> AttnType;

ConvType conv;
AttnType attn;

double sensorData[128] = {};           // your samples
double convOut[ConvType::OutputSize];   // 248
double attnInput[62 * 4];              // reshaped
double attnOut[AttnType::OutputSize];  // 248

conv.forward(sensorData, convOut);
// Reshape filter-major to time-step-major
for (size_t t = 0; t < 62; ++t)
{
    for (size_t f = 0; f < 4; ++f)
    {
        attnInput[t * 4 + f] = convOut[f * 62 + t];
    }
}
attn.forward(attnInput, attnOut);
```

### Self-Attention with Fixed-Point (Q16.16)

```cpp
#include "qformat.hpp"
#include "selfattention1d.hpp"

typedef tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> ValueType;
typedef tinymind::SelfAttention1D<ValueType, 16, 8, 4> AttnType;

AttnType attn;

// Set identity projections
for (size_t proj = 0; proj < 3; ++proj)
{
    for (size_t r = 0; r < 8; ++r)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            attn.setProjectionWeight(proj, r, c,
                (r == c) ? ValueType(1, 0) : ValueType(0, 0));
        }
    }
}

ValueType input[16 * 8];
ValueType output[16 * 4];
attn.forward(input, output);
```

### FFT (Frequency-Domain Feature Extraction)

```cpp
#include "fft1d.hpp"
#include <cmath>

// 128-point FFT for sensor signal analysis
const size_t N = 128;
const double pi = 3.14159265358979323846;
tinymind::FFT1D<double, N> fft;

// Compute twiddle factors
double cosTable[N / 2], sinTable[N / 2];
for (size_t k = 0; k < N / 2; ++k)
{
    cosTable[k] = std::cos(-2.0 * pi * k / N);
    sinTable[k] = std::sin(-2.0 * pi * k / N);
}
fft.setTwiddleFactors(cosTable, sinTable);

double real[N] = {}; // your samples
double imag[N] = {}; // zero for real-valued input

fft.forward(real, imag);

// Compute power spectrum (avoids sqrt for fixed-point compatibility)
double magSq[N];
tinymind::FFT1D<double, N>::magnitudeSquared(real, imag, magSq);

// The first N/2 + 1 bins are the features of a real signal
```

### ANFIS (Neuro-Fuzzy Control)

```cpp
#include "anfis.hpp"

// 2 inputs (error, error rate), 3 triangular membership functions each
// ("negative", "zero", "positive"), the full 9-rule grid, linear consequents.
typedef tinymind::TriangularMembershipFunction<double> MfType;
typedef tinymind::AnfisFullGridRuleTable<2, 3> GridType;
typedef tinymind::Anfis<double, 2, 3, GridType::NumberOfRules, MfType, true, 1> AnfisType;

// Premise parameters: [input][membershipFunction]{a, b, c}
const double premise[AnfisType::NumberOfPremiseParameters] = {
    -2.0, -1.0,  0.0,   -1.0, 0.0, 1.0,   0.0, 1.0, 2.0,   // error
    -2.0, -1.0,  0.0,   -1.0, 0.0, 1.0,   0.0, 1.0, 2.0};  // error rate

uint8_t ruleTable[GridType::RuleTableSize];
GridType::generate(ruleTable);   // or ship a pruned table from the host

// Consequent parameters: [rule][output]{p0, p1, q} -- learned offline,
// 9 * 3 values, all zero here
const double consequent[AnfisType::NumberOfConsequentParameters] = {};

AnfisType anfis(premise, ruleTable, consequent);

const double input[2] = {0.4, -0.1};   // error, error rate
double output[1];
anfis.forward(input, output);

// Why did it say that? Read the rule base back.
const size_t rule = anfis.getDominantRule();
const double share = anfis.getNormalizedFiringStrength(rule);
```

### Binary Dense Layer (Multiplication-Free)

```cpp
#include "binarylayer.hpp"

// 64 inputs, 16 outputs -- weights stored as packed bits (128 bytes vs 8 KB full-precision)
tinymind::BinaryDense<double, 64, 16> layer;

// Initialize latent weights (real-valued, used during training)
layer.setLatentWeight(0, 0, 0.5);   // will binarize to +1
layer.setLatentWeight(0, 1, -0.3);  // will binarize to -1
// ... set all latent weights

layer.binarizeWeights();  // pack sign(latent_weight) into bits

double input[64] = {}, output[16];
layer.forward(input, output);  // XNOR + popcount, no multiplication

// Training with straight-through estimator (STE)
double outputDeltas[16] = {}, inputDeltas[64];  // deltas from the loss
layer.backward(outputDeltas, input, inputDeltas);
layer.updateWeights(0.01);  // updates latent weights, then re-binarizes
```

### Ternary Dense Layer (Multiply-Free with Sparsity)

```cpp
#include "ternarylayer.hpp"

// 64 inputs, 16 outputs, 50% threshold -- weights are {-1, 0, +1}
tinymind::TernaryDense<double, 64, 16, 50> layer;

// Initialize latent weights
layer.setLatentWeight(0, 0, 0.9);   // large magnitude -> +1 or -1
layer.setLatentWeight(0, 1, 0.01);  // small magnitude -> 0 (pruned)
// ... set all latent weights

layer.ternarizeWeights();  // threshold-based: |w| < thresh*mean -> 0

double input[64] = {}, output[16];
layer.forward(input, output);  // conditional add/subtract/skip, no multiply

// Training with STE
double outputDeltas[16] = {}, inputDeltas[64];  // deltas from the loss
layer.backward(outputDeltas, input, inputDeltas);
layer.updateWeights(0.01);
```

### RMSprop Optimizer

```cpp
#include "rmsprop.hpp"
#include "qformat.hpp"
#include "neuralnet.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "floatingPointTransferFunctions.hpp"
#include "random.hpp"

// Floating-point RMSprop
typedef tinymind::FloatingPointTransferFunctions<
    double, tinymind::UniformRandomWeights,
    tinymind::TanhActivationPolicy,
    tinymind::TanhActivationPolicy> BaseTF;

struct RmsPropTF : public BaseTF
{
    typedef tinymind::RmsPropOptimizerFloat<double> OptimizerPolicyType;
};

typedef tinymind::NeuralNetwork<double, 2, tinymind::HiddenLayers<5>, 1, RmsPropTF> Network;
Network nn;

// Fixed-point RMSprop (defaults: decay 0.9 and Adam's epsilon, computed for
// the Q format; in Q16.16 that is decay = 58982/65536, epsilon = 2560/65536)
typedef tinymind::QValue<16, 16, true> QType;
typedef tinymind::FixedPointTransferFunctions<
    QType, tinymind::UniformRandomWeights<QType>,
    tinymind::TanhActivationPolicy<QType>,
    tinymind::TanhActivationPolicy<QType>,
    1,                                                  // NumberOfOutputNeurons
    tinymind::DefaultNetworkInitializer<QType>,
    tinymind::MeanSquaredErrorCalculator<QType, 1>,
    tinymind::ZeroToleranceCalculator<QType>,
    tinymind::NullGradientClippingPolicy<QType>,
    tinymind::NullWeightDecayPolicy<QType>,
    tinymind::FixedLearningRatePolicy<QType>,
    tinymind::RmsPropOptimizer<QType>                   // RMSprop optimizer
> FixedPointTF;

typedef tinymind::NeuralNetwork<QType, 2, tinymind::HiddenLayers<5>, 1, FixedPointTF> FixedPointNetwork;
FixedPointNetwork fixedPointNn;
```

### Q-Learning (Maze)

```cpp
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "qformat.hpp"
#include "qlearn.hpp"

// A corridor of four rooms, 0 to 3. Going right from room 2 earns a reward of 1.
typedef tinymind::QValue<16, 16, true> ValueType;
const uint8_t left = 0, right = 1, goal = 3;

// How the learner explores: a random action this percentage of the time
template<typename ActionType>
struct ExplorationPolicy
{
    size_t getRandomActionDecisionPoint() const { return percent; }
    void setRandomActionDecisionPoint(const size_t newPercent) { percent = newPercent; }
    ActionType randInt(const ActionType low, const ActionType high)
    {
        return static_cast<ActionType>(low + (std::rand() % (high - low + 1)));
    }

    size_t percent;
};

typedef tinymind::QLearningEnvironment<
    uint8_t,    // state type
    uint8_t,    // action type
    ValueType,
    4,          // number of states
    2,          // number of actions
    ExplorationPolicy> EnvironmentBase;

// Your problem: which actions a state allows, and what an action does
struct Corridor : public EnvironmentBase
{
    Corridor(const ValueType& learningRate, const ValueType& discountFactor, const size_t percentRandom) :
        EnvironmentBase(learningRate, discountFactor, percentRandom)
    {
    }

    size_t getValidActionsForState(const uint8_t state, uint8_t* actions) const
    {
        if (state == goal)
        {
            return 0;   // the episode is over
        }
        actions[0] = left;
        actions[1] = right;
        return 2;
    }

    void takeAction(experience_t& experience)
    {
        const uint8_t state = experience.state;
        room = (experience.action == right) ? static_cast<uint8_t>(state + 1)
                                            : static_cast<uint8_t>(state ? state - 1 : 0);
    }

    uint8_t room;
};

int main()
{
    // Learning rate 0.5, discount factor 0.5 (32768 is 0.5 in Q16.16), all actions random
    const ValueType half(0, 32768), zero(0, 0), one(1, 0);
    tinymind::QLearner<Corridor> learner(half, half, 100);

    for (int episode = 0; episode < 200; ++episode)
    {
        uint8_t state = 0;
        learner.startNewEpisode();
        while (state != goal)
        {
            Corridor::experience_t experience;
            experience.state = state;
            experience.action = learner.takeAction(state);
            experience.newState = learner.getEnvironment().room;
            experience.reward = (experience.newState == goal) ? one : zero;
            learner.updateFromExperience(experience);
            state = experience.newState;
        }
    }

    // The reward is worth half as much with every room it is further away
    int wrong = 0;
    for (uint8_t state = 0; state < goal; ++state)
    {
        const ValueType goLeft = learner.getQValue(state, left);
        const ValueType goRight = learner.getQValue(state, right);
        wrong += !(goRight > goLeft);
        std::cout << "room " << int(state) << ": left " << goLeft.getValue() / 65536.0
                  << ", right " << goRight.getValue() / 65536.0 << std::endl;
    }

    return wrong;
}
```

### PINN Residual via Forward-Mode Autodiff

```cpp
#include <cmath>
#include <iostream>

#include "dual.hpp"
#include "dualActivations.hpp"

typedef tinymind::Dual<double> D1;    // first order:  value + d/dx
typedef tinymind::Dual<D1>     D2;    // second order: nest once more

// A field u(x, t) -- here a trained PINN's forward pass would go.
// wx and wt are its weights: this toy one is a single neuron.
template<typename S> S u(const S& x, const S& t, const S& wx, const S& wt)
{
    return tinymind::DualScalarActivation<S>::tanhValue(wx * x + wt * t);
}

int main()
{
    const double x0 = 0.7, t0 = 0.2, nu = 0.3;
    const double wx = 1.5, wt = 0.3;

    // du/dt: seed t, hold x constant.
    const double u_t = u(D1(x0), D1(t0, 1.0), D1(wx), D1(wt)).deriv;

    // d^2u/dx^2: nested dual seeded on x at both levels.
    const D2 x(D1(x0, 1.0), D1(1.0));
    const D2 t = D2(D1(t0));
    const double u_xx = u(x, t, D2(D1(wx)), D2(D1(wt))).deriv.deriv;

    const double residual = u_t - nu * u_xx;   // heat-equation PDE residual

    // Inference (no autodiff): just evaluate u in double or fixed point.
    const double value = u(x0, t0, wx, wt);

    std::cout << "u " << value << ", residual " << residual << std::endl;

    // tanh' = 1 - tanh^2 and tanh'' = -2 tanh (1 - tanh^2), by hand
    const double slope = 1.0 - value * value;
    const double expected = wt * slope + nu * wx * wx * 2.0 * value * slope;
    return (std::fabs(residual - expected) < 1e-12) ? 0 : 1;
}
```

## Network Types

| Type | Class | Description |
|------|-------|-------------|
| Feed-forward | `NeuralNetwork` | Standard MLP with configurable layers (`MultilayerPerceptron` alias for uniform layers) |
| 1D Convolution | `Conv1D` | Time-series feature extraction with configurable kernel/stride/filters |
| 2D Convolution | `Conv2D` | NHWC 2D convolution for spectrograms, images, time-frequency tiles |
| Depthwise Conv2D | `DepthwiseConv2D` | Per-channel 2D kernel, no cross-channel mixing (MobileNet block) |
| Pointwise Conv2D | `PointwiseConv2D` | 1x1 Conv2D for channel mixing; doubles as a 1x1-input dense layer |
| Max Pooling | `MaxPool1D` | Downsampling via maximum value selection with argmax tracking |
| Average Pooling | `AvgPool1D` | Downsampling via mean with uniform gradient distribution |
| 2D Max Pool | `MaxPool2D` | 2D downsampling via maximum with argmax tracking |
| 2D Avg Pool | `AvgPool2D` | 2D downsampling via mean with uniform gradient distribution |
| Global Avg Pool | `GlobalAvgPool2D` | Collapse HxW to per-channel mean; replaces flatten-to-dense |
| Dropout | `Dropout` | Inverted dropout regularization with training/inference mode |
| Self-Attention | `SelfAttention1D` | Linear attention with ReLU kernel feature map |
| FFT | `FFT1D` | Radix-2 FFT with scaled butterfly for frequency-domain feature extraction |
| Binary Dense | `BinaryDense` | XNOR+popcount dense layer with 1-bit packed weights |
| Ternary Dense | `TernaryDense` | Multiply-free dense layer with 2-bit packed {-1,0,+1} weights |
| KAN | `KolmogorovArnoldNetwork` | Learnable B-spline activations on edges |
| ANFIS | `Anfis` | Takagi-Sugeno neuro-fuzzy inference with a prunable rule table |
| Elman RNN | `ElmanNeuralNetwork` | Simple recurrent with depth-1 feedback |
| Recurrent | `RecurrentNeuralNetwork` | Configurable recurrent connection depth |
| LSTM | `LstmNeuralNetwork` | Long Short-Term Memory with 4 gates |
| GRU | `GruNeuralNetwork` | Gated Recurrent Unit with 3 gates |

All network types support both fixed-point and floating-point value types.

## Architecture

### Policy-Based Design

Every aspect of the network is controlled by template parameters:

```
NeuralNetwork<
    ValueType,              // QValue<8,8,true>, double, float
    NumberOfInputs,         // compile-time input count
    HiddenLayersDescriptor, // HiddenLayers<N0, N1, ...>
    NumberOfOutputs,        // compile-time output count
    TransferFunctionsPolicy,// activation + training policy
    IsTrainable,            // true/false (inference-only mode)
    BatchSize,              // samples per weight update (mean gradient)
    HasRecurrentLayer,      // enables recurrent connections
    HiddenLayerConfig,      // NonRecurrent/Recurrent/GRU/LSTM
    RecurrentConnectionDepth, // 1 for recurrent networks (h_{t-1}); 0 otherwise
    OutputLayerConfiguration // FeedForward/Classifier(softmax)
>
```

### Zero Overhead

The heterogeneous layer chain (`LayerChain`/`EmptyLayerChain`) compiles to the exact same binary size as uniform array-based storage:

**MLP sizes (double):**

| Configuration | Size (bytes) |
|---|---|
| 2 -> 5 -> 1 (1 hidden) | 896 |
| 2 -> 3 -> 1 (Elman RNN) | 936 |
| 2 -> 5 -> 1 (non-trainable) | 272 |

**KAN vs MLP XOR comparison (Q8.8):**

| | MLP [2]->[3]->[1] | KAN [2]->[5]->[1] G=5 k=1 |
|---|---|---|
| Trainable | 152 bytes | 1,056 bytes |
| Inference-only | 50 bytes | 312 bytes |
| Trainable params | 13 weights | 120 (coefficients + edge weights) |
| Params per edge | 1 scalar | 8 (6 spline coefficients + w_b + w_s) |

**Liquid cells (LTC / CfC) -- parameter bytes:**

These are pointer-shaped structs over a caller-owned flat parameter array, so the footprint is the parameter array (`NumParams x sizeof(ValueType)`), not object `sizeof` -- not directly comparable to the LSTM/GRU object sizes. Each row includes a `NumState -> 1` linear readout.

| Cell (config) | Total params | Q8.8 | `double` |
|---|---|---|---|
| LTC `LtcCell<2,3>` + readout | 28 | 56 bytes | 224 bytes |
| CfC `CfCCell<2,3,4>` + readout | 88 | 176 bytes | 704 bytes |
| LTC `LtcCell<4,8>` + readout | 129 | 258 bytes | 1,032 bytes |
| CfC `CfCCell<4,8,16>` + readout | 761 | 1,522 bytes | 6,088 bytes |

The int8 `QCfCCell<...,2,3,4>` deployable form is 120 bytes of parameters (68 `int8` weights + 13 `int32` biases) plus the two 256-entry sigmoid/tanh LUTs (512 bytes) shared across the whole model. See [docs/size-comparison.md](docs/size-comparison.md#liquid-cells-continuous-time-ltc--cfc) for the full breakdown and the measurement-basis note.

## Visualizing the examples

Every runnable example writes a **header-row CSV** to its `output/` directory and ships a small `plot.py` that renders an appealing graph of the network's behavior (learning curves, fit overlays, int8-vs-float parity, decision surfaces, per-layer cost/footprint bars, RL trajectories, confusion matrices, PDE fields). The C++ side owns the numbers; the Python side only visualizes — so you can drop the CSV into pandas / a spreadsheet / your own tooling and ignore the scripts.

```bash
cd examples/ltc_sequence && make run && make plot   # writes output/*.csv and a PNG
```

The plot scripts share one style module, [`examples/plotting/tinymind_plot.py`](examples/plotting/tinymind_plot.py) (matplotlib only; headless-safe — it falls back to the Agg backend and just writes the PNG when there is no display). `unit_test/nn/nn_plot.py` is the generic per-column network-trajectory viewer (`make plot-trajectory` in `examples/xor`).

matplotlib is the only extra dependency. If your Python already has it, the plot scripts run as-is; otherwise install it — a venv or pyenv is the clean way to add it without touching the system Python.

## Building

### Requirements

- C++14 or later for the library (`cpp/`). This is enforced, not assumed: `tinymind_platform.hpp` stops a pre-C++14 build with an `#error`, and the `check-cxx14` CI gate compiles every header at `-std=c++14 -pedantic-errors` and builds and runs the test suites and examples at `-std=c++14`. The unit tests and examples build at C++14 too; the host tools under `apps/` may need more (`apps/activation` uses C++17 `std::filesystem` and sets `-std=c++17` itself).
  - One C++14 rule worth knowing: the compile-time constants on tinymind types (`NumOutputs`, `Length`, `NumStages` and the like) are `static constexpr` members, meant to be used by value. Before C++17, using one by reference (passing it to `std::max`, binding it to a `const&`, taking its address) needs an out-of-class definition in your code, as with any C++14 library; C++17 makes them implicitly inline. Copy it into a local first to avoid both.
- [Boost.Test](https://www.boost.org/doc/libs/release/libs/test/) (for unit tests only)
- Set `BOOST_HOME` environment variable to your Boost installation path

### Using tinymind from your build system

tinymind is header-only: put `cpp/` and `cpp/include/` on the include path and set the feature macros you need. The one source file, `cpp/lookupTables.cpp`, holds the fixed-point activation lookup tables and compiles to an empty object unless a `TINYMIND_USE_<FUNCTION>_<I>_<F>` flag is set. Whatever the build system, define the feature macros (`TINYMIND_ENABLE_*`, all 0 by default) and the table flags for the whole build, so the library's source and yours agree. The repository also packages tinymind for these build systems; a CI job per system builds a small consumer from [`packaging/`](packaging/) that runs a self-test (the generated streaming model of `examples/tflite_streaming_int8` must reproduce every output TFLite Micro computed), and runs it where the target can run.

- **How to include the headers.** Write `#include <tinymind/qdense.hpp>`. The names without the directory work as well (`#include "qdense.hpp"`) and are what the examples and the generated code use, but some of them are common (`log.hpp`, `error.hpp`, `random.hpp`), and a project with a header of the same name gets one of the two, depending on the order of the include paths. Every package below offers both forms. In CMake, `-DTINYMIND_FLAT_HEADERS=OFF` leaves only the `tinymind/` form. Without a package, put `src/` on the include path instead of `cpp/` and `cpp/include/`. The importers write `#include <tinymind/...>` into a generated model when they are given `include_dir="tinymind"` (`--include-dir tinymind` on the command line).
- **CMake** (3.14 or later). `add_subdirectory()`, `FetchContent`, or `find_package(tinymind)` after `cmake --install`, then link `tinymind::tinymind`:

  ```cmake
  include(FetchContent)
  FetchContent_Declare(tinymind GIT_REPOSITORY https://github.com/danmcleran/tinymind.git GIT_TAG v29.6)
  FetchContent_MakeAvailable(tinymind)
  target_link_libraries(app PRIVATE tinymind::tinymind)
  target_compile_definitions(app PRIVATE TINYMIND_ENABLE_QUANTIZATION=1)
  ```

  v20.0 is the first release with these build files; earlier tags lack them, so pin v20.0 or later (or `master`). The `TINYMIND_ENABLE_*` CMake options (all `OFF`) put a feature macro on `tinymind::tinymind` itself, so every target that links it gets it. For lookup tables, list them in `TINYMIND_LOOKUP_TABLES` (for example `-DTINYMIND_LOOKUP_TABLES="TINYMIND_USE_TANH_8_8;TINYMIND_USE_SIGMOID_8_8"`) and link `tinymind::lookup_tables`, which compiles `cpp/lookupTables.cpp` with them and passes them on. The top-level `CMakeLists.txt` only packages the library; the tests and examples are built by the Makefiles.
- **Zephyr.** The repository is a Zephyr module (`zephyr/module.yml`). Add it to your west manifest (or to `ZEPHYR_EXTRA_MODULES`) and set, in `prj.conf`, `CONFIG_CPP=y`, `CONFIG_STD_CPP14=y` (or newer) and `CONFIG_TINYMIND=y`. `CONFIG_TINYMIND_QUANTIZATION` (on by default), `CONFIG_TINYMIND_FLOAT`, `CONFIG_TINYMIND_STD` and `CONFIG_TINYMIND_SIMD_ARM_DSP` set the feature macros, and `CONFIG_TINYMIND_LOOKUP_TABLES="TINYMIND_USE_TANH_8_8 ..."` compiles the tables. CI builds the sample for `qemu_cortex_m3` with Zephyr v4.3.2 and runs it under QEMU.
- **ESP-IDF** (5.0 or later). The repository root is an ESP-IDF component (its `CMakeLists.txt` calls `idf_component_register` under ESP-IDF, and `idf_component.yml` describes it). Put the checkout in your project's `components/` directory as `tinymind`, or name its parent in `EXTRA_COMPONENT_DIRS` (the component takes its directory's name), and add `REQUIRES tinymind`. Set the macros for every component in the project's `CMakeLists.txt`, after including `project.cmake` and before `project()`: `idf_build_set_property(COMPILE_DEFINITIONS "TINYMIND_ENABLE_QUANTIZATION=1" APPEND)`. CI builds the sample for the ESP32-S3 with ESP-IDF v5.5.6 and runs it under Espressif's QEMU.
- **PlatformIO.** `library.json` describes the library: `lib_deps = https://github.com/danmcleran/tinymind.git#v29.6`, and the macros in `build_flags`, which reach the library's sources too. CI builds the sample for the host and runs it, and builds it for a NUCLEO-F411RE with STM32Cube.
- **Arduino.** `library.properties` describes the library; install it from a ZIP of the repository or clone it into your `libraries/` folder. Arduino puts only the library's `src/` on the include path, so `src/` holds a forwarding header for every header in `cpp/` and `cpp/include/` (written by `tools/gen_src_forwarders.py`), and `#include <tinymind.h>` followed by `#include <tinymind/qdense.hpp>` (or a generated `model.hpp`) works. The Arduino IDE has no project-wide flags, so define the feature macros at the top of the sketch, before the first tinymind header; lookup tables need build flags (`arduino-cli compile --build-property compiler.cpp.extra_flags=-DTINYMIND_USE_TANH_8_8=1`). The core must compile C++14 or later: the Arduino Mbed OS cores do, the AVR cores (C++11) do not. CI compiles the sample for a Nano 33 BLE.

The version in `CMakeLists.txt`, `library.json`, `library.properties` and `idf_component.yml` must agree; `tools/check_package_versions.py` checks it, and a release sets all four to the new version before it is tagged.

### Build and Run Tests

```bash
# Build and run everything
make check

# Individual test suites
cd unit_test/nn && make clean && make && make run
cd unit_test/qformat && make clean && make && make run
cd unit_test/qlearn && make clean && make && make run
cd unit_test/dual && make clean && make && make run     # forward-mode autodiff
```

### Build Examples

```bash
cd examples/xor && make clean && make
cd examples/kan_xor && make clean && make
cd examples/gru_xor && make clean && make
cd examples/lstm_sinusoid && make clean && make
cd examples/maze && make clean && make
cd examples/dqn_maze && make clean && make
cd examples/kws_cortex_m && make clean && make
cd examples/kws_cortex_m_int8 && make clean && make
cd examples/pytorch_quant/xor && make clean && make
cd examples/predictive_maintenance && make clean && make
cd examples/resnet_block_int8 && make clean && make
cd examples/resnet18_block_int8 && make clean && make
cd examples/mobilenetv2_int8 && make clean && make
cd examples/transformer_encoder_int8 && make clean && make
cd examples/transformer_encoder_stack_int8 && make clean && make
cd examples/transformer_encoder_stack_softmax_int8 && make clean && make
cd examples/seq2seq_int8 && make clean && make
cd examples/seq2seq_softmax_int8 && make clean && make
cd examples/tiny_generate_int8 && make clean && make
cd examples/state_space_int8 && make clean && make
cd examples/gbdt_tabular_int8 && make clean && make
cd examples/mixed_precision_kws && make clean && make
cd examples/mixed_precision_mlp_int8_qformat && make clean && make
cd examples/import_demo && make clean && make
cd examples/perf_matrix && make clean && make
cd examples/pinn_heat1d && make clean && make          # PINN residual via autodiff
```

### Compiler Flags

- Debug: `-Wall -Wextra -Werror -Wpedantic -ggdb`
- Release: `-Wall -Wextra -Werror -Wpedantic -O3`

Both GCC and Clang are built and tested in CI, on the host and (build-only) for
Cortex-M via `arm-none-eabi-g++`. Because tinymind is header-only, your
toolchain compiles these headers directly — so both compilers are kept warning
clean at `-Werror`, not merely working.

### Warning-Suppression Macros (`include/compiler.h`)

Portable push/pop diagnostics wrappers, mainly for quarantining warnings from
third-party headers you cannot edit. They expand to the right pragma on
GCC/Clang, the `__pragma(warning(...))` form on MSVC, and to nothing on an
unrecognized compiler.

| Macro | Effect |
|---|---|
| `TINYMIND_DISABLE_WARNING_PUSH` / `_POP` | Save and restore diagnostic state; always pair them |
| `TINYMIND_DISABLE_WARNING(w)` | Generic form — quoted `-W` name on GCC/Clang, numeric code on MSVC |
| `TINYMIND_DISABLE_WARNING_GCC_CLANG(w)` | Quoted `-W` name; no-op on MSVC |
| `TINYMIND_DISABLE_WARNING_MSVC(code)` | Numeric warning code; no-op on GCC/Clang |
| `TINYMIND_DISABLE_WARNING_GCC_ONLY(w)` | Applied only by GCC; no-op on Clang and MSVC |
| `TINYMIND_DISABLE_WARNING_CLANG_ONLY(w)` | Applied only by Clang; no-op on GCC and MSVC |

<!-- not compiled: needs Boost -->
```cpp
#include "compiler.h"

TINYMIND_DISABLE_WARNING_PUSH
TINYMIND_DISABLE_WARNING_GCC_ONLY("-Wdangling-reference")   // GCC 13+ only
#include <boost/test/included/unit_test.hpp>
TINYMIND_DISABLE_WARNING_POP
```

**Use the `_GCC_ONLY` / `_CLANG_ONLY` forms whenever a warning name exists in
only one compiler.** Naming a warning the other compiler does not recognize is
itself a diagnostic — `-Wunknown-warning-option` on Clang, `-Wpragmas` on GCC —
which becomes a hard error under `-Werror`. `-Wdangling-reference` (GCC 13+) and
`-Wtautological-compare` (Clang) are both in that category. The generic
`TINYMIND_DISABLE_WARNING` form is correct only for names both compilers share.

Note that Clang also defines `__GNUC__`, so any code branching on the compiler
must test `__clang__` first; the macros above already do.

### Platform Feature Gates

tinymind compiles cleanly on freestanding embedded targets that lack an FPU, a hosted C++ stdlib, or a C runtime `rand()`. Preprocessor macros control which dependencies are pulled in. **All default to 0** so embedded targets get the strictest configuration out of the box; hosted users opt in via `-DTINYMIND_ENABLE_*=1`. The gates are orthogonal — pick exactly the subset your toolchain (and ISA) provides.

| Macro | What it enables |
|---|---|
| `TINYMIND_ENABLE_FLOAT` | `float`/`double` as `ValueType` (in addition to `QValue`); `ValueParser`/`ValueConverter` float specializations |
| `TINYMIND_ENABLE_STD` | `<cmath>`, `<type_traits>`, `namespace std::`; required for the float-typed `Adam`/`RMSprop`/`Xavier` paths (which need `std::sqrt`) |
| `TINYMIND_ENABLE_HOSTED_IO` | `<fstream>`, `<vector>`, `<cstdlib>`, `<cstdio>`; required for the weight files of `NetworkPropertiesFileManager` (loading weights from an array needs no gate) |
| `TINYMIND_ENABLE_OSTREAMS` | `<ostream>` and `QValue::operator<<` for debug printing |
| `TINYMIND_ENABLE_HOSTED_RAND` | `<cstdlib>` `rand()`/`RAND_MAX`; required by `Xavier` only. `Dropout`, `ScheduledSampling` and `UniformRandomWeights` have their own generator (`random.hpp`) |
| `TINYMIND_ENABLE_QUANTIZATION` | Parallel int8 quantization layer family (`cpp/q*.hpp`) plus `Requantizer`. Calibration helpers in `cpp/include/qcalibration.hpp` are additionally gated on `FLOAT && STD` (host-only) |
| `TINYMIND_ENABLE_FP16` | `fp16_t` (IEEE 754 binary16) and `bf16_t` (bfloat16) storage tier in `cpp/include/tinymind_fp16.hpp`. Conversion helpers additionally require `TINYMIND_ENABLE_FLOAT` |
| `TINYMIND_SINGLE_ROUNDING` | Rescale int32 values in the int8 path with one rounding, as TensorFlow Lite Micro does by default since December 2026, instead of two. Set it for the whole program |
| `TINYMIND_CHECK_QVALUE_OVERFLOW` | Call `void tinymind::onQValueOverflow()`, which your program defines, whenever the result of a `QValue` operator does not fit its format and wraps. For finding overflow in your own fixed-point arithmetic in a test build; results are unchanged |
| `TINYMIND_ENABLE_INT16_ACCUM` | Wide cell-state for `QLSTMCell` (cell stored as `int16_t` rather than `int8_t`) for long unroll horizons |
| `TINYMIND_ENABLE_SIMD_NEON` | Arm NEON int8 dot-product specialization |
| `TINYMIND_ENABLE_SIMD_NEON_DOTPROD` | Arm NEON FEAT_DOTPROD (`SDOT`/`UDOT`); requires `_NEON` |
| `TINYMIND_ENABLE_SIMD_NEON_FP16` | Arm NEON FEAT_FP16 vector arithmetic; requires `_NEON` |
| `TINYMIND_ENABLE_SIMD_SVE` / `_SVE2` | Arm Scalable Vector Extension; requires `_NEON` |
| `TINYMIND_ENABLE_SIMD_HELIUM_MVE_I` / `_MVE_F` | M-profile Helium MVE (integer/float). Mutually exclusive with `_NEON`/`_SVE` |
| `TINYMIND_ENABLE_SIMD_ARM_DSP` | Arm DSP extension (`SMLAD`/`SXTB16`) int8 dot product for Cortex-M4/M7/M33/M35P. Requires a target defining `__ARM_FEATURE_DSP`; with Clang bare-metal also pass `-munaligned-access` |
| `TINYMIND_ENABLE_SIMD_RVV` | RISC-V Vector extension (V, or Zve32x and up) int8 dot product, vector-length agnostic. Requires a target defining `__riscv_vector` |
| `TINYMIND_ENABLE_SIMD_AVX2` | x86 AVX2 |
| `TINYMIND_ENABLE_SIMD_AVX_VNNI` | AVX-VNNI (`VPDPBUSD`); requires `_AVX2` |
| `TINYMIND_ENABLE_SIMD_AVX512F` | x86 AVX-512 Foundation |
| `TINYMIND_ENABLE_SIMD_AVX512_VNNI` | AVX-512-VNNI; requires `_AVX512F` |
| `TINYMIND_ENABLE_OPENMP` | OpenMP parallelization of the output-filter loop in `QConv2D` / `QConv2DPerChannel`. Orthogonal to every SIMD gate; caller passes `-fopenmp` separately |

With all gates at 0, no header in `cpp/` includes anything beyond `<cstddef>`, `<cstdint>`, and placement `<new>` — all required by freestanding C++, and all that Zephyr's minimal C++ library ships; `make -C unit_test/embedded freestanding_headers` checks it for every `STD=0` corner. With `FLOAT=1, STD=0` you get an FPU-but-no-stdlib build for float forward-pass inference. With `QUANT=1, FLOAT=0, STD=0` you get the deployable int8 inference shape (no float, no calibration helpers). The `unit_test/embedded` matrix builds and runs **eight corners** (`freestanding`, `no_stdlib`, `no_fpu`, `hosted`, `quant_freestanding`, `fp16_freestanding`, `int16_accum_freestanding`, `simd_disabled`) as part of `make check`. A separate `simd_prereq_regressions` target locks the static_assert prerequisite chain via compile-failure checks (e.g. `AVX_VNNI=1, AVX2=0` must fail to compile).

## Quality Gates

Every push and pull request runs the [Static & Dynamic Analysis](.github/workflows/analysis.yml) workflow plus a separate [CodeQL](.github/workflows/codeql.yml) scan. The bar is split into **blocking** gates (a failure fails the merge) and **advisory** gates (`continue-on-error: true` — findings are surfaced as uploaded report artifacts but never block).

| Gate | Tool | Status | Reproduce locally |
|---|---|---|---|
| Memory / UB sanitizers | Clang ASan + UBSan over all runtime suites + int8 examples | **Blocking** | `make sanitize` |
| Data races | Clang TSan over the OpenMP-parallelized conv path | **Blocking** | `make tsan` |
| SIMD correctness | ASan+UBSan with the AVX2 backend active + scalar-vs-AVX2 differential fuzz | **Blocking** | `make sanitize-avx2` / `make -C fuzz fuzz TARGET=fuzz_simd_avx2_diff` |
| Static analysis | cppcheck (warning + portability), all headers | **Blocking** | `make cppcheck` |
| Coverage floor | gcov + lcov, `cpp/` line/function floors | **Blocking** | `make coverage && make coverage-check` |
| Formal proofs | CBMC over the fixed-point `qformat` kernels | **Blocking** | `make -C formal prove` |
| Fuzzing | libFuzzer int8 kernel harnesses with property checks (exact reference oracles, permutation equivariance, softmax mass and order), committed corpus replayed under ASan+UBSan; nightly exploratory run | **Blocking** | `make -C fuzz replay` / `make -C fuzz fuzz-ci` |
| Cross-build agreement | The fuzz corpus through unsanitized g++ and Clang builds at `-O0` and `-O3`; output digests must match | **Blocking** | `make -C fuzz agree` |
| Exhaustive sweeps | Every input of small domains (LUT activations per format, requantizer fast paths, int8 dot per SIMD lane, softmax rows, layernorm sqrt); every int32 accumulator nightly | **Blocking** | `make -C unit_test/exhaustive && make -C unit_test/exhaustive run` / `make -C unit_test/exhaustive full` |
| Property-check reachability | Every fuzz property check must execute on the committed corpus (gcov) | **Blocking** | `make -C fuzz check-coverage` |
| Uninitialized reads | Clang MemorySanitizer over the embedded gate corners and the fuzz corpus, `-O0` | **Blocking** | `make check-msan` |
| Cortex-M4 SMLAD path | QEMU `mps2-an386`: bit-exact vs scalar, plus GCC and Clang UBSan images in trap mode | **Blocking** | `make -C unit_test/embedded arm_dsp_qemu` |
| Cortex-M55 Helium paths | QEMU `mps3-an547`: MVE-I int8 dot bit-exact vs scalar (per lane, every length 0-80, layers end to end), MVE-F fp32 dot bit-exact vs a model of its lane arithmetic; GCC and Clang, plus UBSan trap-mode images | **Blocking** | `make -C unit_test/embedded helium_qemu` |
| RISC-V vector backend | `qemu-riscv64`: the int8 dot product dispatched and called directly, bit-exact for every lane, length 0-300 and offset, with the V extension at VLEN 128/256/512/1024 and with Zve32x alone at 64/128/512; the quantization suite with the layers dispatched to it; GCC and Clang | **Blocking** | `make check-simd-rvv` |
| Arm A-profile SIMD | NEON, NEON dot product, NEON fp16 and SVE on a GitHub arm64 runner: int8 suites and golden-output examples under ASan+UBSan with each backend dispatched, every backend also called directly against the scalar reference (every lane, every length 0-300, every offset), SVE additionally under `qemu-aarch64` at 128/256/512/2048-bit vectors (dispatched and direct, plus the quantization suite) | **Blocking** | `make check-simd-arm` (aarch64 host) |
| SMLAD equivalence proof | CBMC proves the SMLAD `int8DotWithZeroPoint` equals the scalar reference for every input (lengths 0-8, misaligned, big-endian; 4 planted defects must be caught). Bitwuzla pinned by hash | **Blocking** | `make -C unit_test/formal/arm_dsp_dot ci` |
| Requantizer proof | CBMC proves `Requantizer::apply` (int8, uint8, int16, int32 storage), `multiplyByQuantizedMultiplier` and `QAdd`'s one-rounding input rescaling free of undefined behaviour and equal to their definition computed exactly, rounding twice or once, for every accumulator, multiplier, zero point and clamp bound at every shift -31..31 and at four past each end (10 planted defects must be caught). Needs Bitwuzla; see its README | Opt-in; a quick subset runs in the SMLAD proof's CI job | `make -C unit_test/formal/requantizer -j16` |
| C++14 language floor | Every header at `-std=c++14 -pedantic-errors`; suites and examples built and run at C++14 | **Blocking** | `make check-cxx14` |
| Optimized g++ builds | Every suite, the embedded gate corners and every example built with g++ `-Werror` at `-O2` and `-O3`, where GCC's flow-sensitive warnings (`-Wmaybe-uninitialized`, `-Wstringop-overflow`) run | **Blocking** | `make check-gcc-opt` |
| Importer and host-tool tests | The code generator's, importers' and feature mirrors' tests that need only numpy and g++, including generated models at the size limits of their sums; the ONNX and TFLite importers' comparisons with ONNX Runtime, TensorFlow Lite and TFLite Micro, on their test models and on random ones, run nightly | **Blocking** | `make check-host-tools` / `make -C apps/import_tflite test test-random` |
| Header self-containment | Each `cpp/**/*.hpp` compiled on its own behind the platform header, the lookup-table headers again with every table gate on, and every class template of the fixed-point and training headers instantiated with only its own header included | **Blocking** | `make header-selfcheck` |
| README code | Every C++ block of this file and of the documentation's front page compiles with `-Werror`, runs, and, where it trains something, has learned it | **Blocking** | `make check-readme` |
| Heap-free guarantee | `nm` asserts the freestanding and quantized objects reference no `malloc` / `operator new`; the `STD=0` corners and the packaging self-test include no C++ standard header beyond `<cstddef>`, `<cstdint>` and `<new>` | **Blocking** | `make -C unit_test/embedded heapfree freestanding_headers` |
| Cortex-M cross-compile | Cortex-M0+/M4/M33, soft and hard float ABIs, with `arm-none-eabi-g++` and `clang++ --target=arm-none-eabi` | **Blocking** | `make -C unit_test/embedded arm_crosscompile arm_crosscompile_clang` |
| Second toolchain | Clang build + run of the embedded matrix and the Boost suites | **Blocking** | `make check-clang` |
| Second toolchain (examples) | Every example built with Clang (discovered from the tree) | **Blocking** | `make check-clang-examples` |
| Second toolchain (SIMD) | Clang build + run with the AVX2 backend active | **Blocking** | `make check-clang-avx2` |
| Single rounding | With `TINYMIND_SINGLE_ROUNDING=1`: the quantization suite (scalar and AVX2, under ASan and UBSan), the exhaustive suite, and an imported model against the outputs of a TensorFlow Lite Micro that rounds once | **Blocking** | `make check-single-rounding` |
| Cross-compiler bit-exactness | int8 exemplars built with Clang must reproduce the committed golden bytes | **Blocking** | `make check-clang-integration` |
| Semantic code scan | GitHub CodeQL (C/C++) | **Blocking** | — (cloud) |
| MISRA C:2012 | cppcheck MISRA addon (advisory against C++17 template code) | Advisory | `make misra` |
| Lint + clang static analyzer | clang-tidy (`bugprone-*`, `cert-*`, `clang-analyzer-*`, narrowing/init) | Advisory | `make tidy` |
| Conversion warnings | `-Wconversion` / `-Wsign-conversion` / `-Wdouble-promotion` over the fixed-point paths | Advisory | `make warnings-strict` |
| Stack usage | `-fstack-usage` report of the deepest frames for the Cortex-M4 int8 shape | Advisory | `make -C unit_test/embedded stack_usage` |
| Packaging | The [Packaging](.github/workflows/packaging.yml) workflow: a consumer built through CMake (`add_subdirectory` and an installed `find_package`), PlatformIO (host and NUCLEO-F411RE), Arduino (Nano 33 BLE), Zephyr (`qemu_cortex_m3`) and ESP-IDF (ESP32-S3), running the shared self-test where the target runs; `src/` forwarders and the four manifests' versions checked | **Blocking** for Zephyr (`Packaging: Zephyr`, the strictest C++ library), advisory for the rest | see [`packaging/README.md`](packaging/README.md) |

The jobs run on GitHub's `ubuntu-latest` image and use that Ubuntu release's compilers and analyzers, which can be newer than a developer machine's: the move to Ubuntu 26.04 brought GCC 15 (defaulting to `-march=x86-64-v3`) and cppcheck 2.19, and each reported failures the older tools did not. The same `-march` turns on FMA, so float and double results differ in their last bits from a host without it; the fixed-point and int8 paths are unaffected. `make check-ci-image` runs `make check`, `cppcheck`, `header-selfcheck`, `check-cxx14`, `check-clang`, `check-gcc-opt` and `make -C fuzz agree` inside a podman container built with the same packages (`tools/ci-image.sh`, `tools/ci-image/Containerfile`), on a copy of the working tree, so they fail locally before a push. `tools/ci-image.sh <command>` runs any other command there.

Some defects in this library were found outside these gates, by two sister projects. [tinymind-rs](https://github.com/danmcleran/tinymind-rs) ports the library to Rust and compares the two bit for bit. [tinymind-rattle](https://github.com/danmcleran/tinymind-rattle) proves what many functions of an adapted copy of that port return, for every input that their contracts allow, with [Rattle](https://github.com/anthropics/rattle), a research-preview verified language from Anthropic. A proof holds only for certain inputs, and comparing those limits with the C++ has often shown one that it did not check. Both projects led to fixes here: in the average pools (#399), softmax training (#416), `PrototypeHead` (#421), the attention layers (#427), the integer softmax layers (#442), the int8 LSTM and GRU cells (#443), the int16 sigmoid and tanh (#444), the state-space layers (#445), the conversions between fixed point and int8 (#446), the audio and vibration front end (#447), scheduled sampling (#450), test-time adaptation (#452), detection post-processing (#458, #467), Q formats that cannot represent 1 (#460), the rounding of floats to integers (#461, #462), the mel filter bank builder (#464), the handling of NaNs, unusable scales and reversed ranges in the host-side builders and the PyTorch importer (#467, #476, #477, #479), the padded pools (#474), the default settings of the fixed-point RMSprop (#475) and Q-learning (#478). The proofs cover the Rust copy, not this library, and nothing here depends on them.

The clang-tidy gate runs the **Clang Static Analyzer** engine in-process via its `clang-analyzer-*` checks — there is no separate `scan-build` pass. The full enforced matrix (build flags, the eight-corner embedded regression set) runs under `make check`.

Two notes on the sanitizer gates. ASan and UBSan do not cover **reads of uninitialized memory**; that is what the MSan gate is for. MSan is scoped to `unit_test/embedded` because it requires every linked object to be instrumented, and against a stock libstdc++ the Boost-based suites abort inside Boost's own static initialization before reaching library code. It runs at `-O0` deliberately: at `-O1` and above the optimizer folds an undefined read away before instrumentation observes it, so a deliberately planted uninitialized read is reported at `-O0` and missed at `-O1`. Raising that optimization level would leave the gate green and blind.

## Project Structure

```
tinymind/
  cpp/                          # Core library headers
    neuralnet.hpp               # Neural network templates (~4500 lines)
    kan.hpp                     # Kolmogorov-Arnold Network templates
    bspline.hpp                 # B-spline evaluation engine (De Boor algorithm)
    kanTransferFunctions.hpp    # KAN transfer functions and SiLU activation
    conv1d.hpp                  # 1D convolution layer
    conv2d.hpp                  # 2D convolution layer (NHWC, VALID padding)
    depthwiseconv2d.hpp         # Depthwise 2D convolution (per-channel kernels)
    pointwiseconv2d.hpp         # 1x1 pointwise convolution (channel mixing / dense)
    pool1d.hpp                  # MaxPool1D and AvgPool1D layers
    pool2d.hpp                  # MaxPool2D, AvgPool2D, GlobalAvgPool2D
    selfattention1d.hpp         # Linear self-attention layer
    anfis.hpp                   # Takagi-Sugeno ANFIS + membership function policies
    fft1d.hpp                   # Radix-2 FFT with compile-time bit-reversal tables
    batchnorm.hpp               # Batch normalization (training/inference)
    binarylayer.hpp             # Binary neural network layer (XNOR+popcount)
    ternarylayer.hpp            # Ternary neural network layer ({-1,0,+1} weights)
    densehead.hpp               # DenseHead: trainable classifier head for on-device fine-tuning
    prototypehead.hpp           # PrototypeHead: nearest-class-mean head, gradient-free adaptation
    qformat.hpp                 # Fixed-point arithmetic
    layerweights.hpp            # Weights and optional gradients of the standalone layers
    widearithmetic.hpp          # Exact sums of products, differences and squares in a wider integer (every Q-format layer, mean squared error, batch norm, prototypes), limited output errors, and steps rounded once (Adam, RMSprop, weight decay, Q-learning)
    qlearn.hpp                  # Q-learning and DQN on numbered states
    deepqlearn.hpp              # DeepQLearner: deep Q-learning on observations, with a replay memory
    qaffine.hpp                 # Affine quantization primitives + Requantizer (TINYMIND_ENABLE_QUANTIZATION)
    qexactsum.hpp               # Weight layers' check of biases and requantizer shifts, and the 64-bit path for those that do not fit
    qconv2d.hpp                 # Quantized 2D convolution (per-tensor + per-channel)
    qdepthwiseconv2d.hpp        # Quantized depthwise 2D conv (per-channel weight scale, TFLite mandate)
    qpointwiseconv2d.hpp        # Quantized 1x1 pointwise conv (per-tensor + per-channel)
    qpool2d.hpp                 # QMaxPool2D, QAvgPool2D (both optionally padded), QGlobalAvgPool2D
    qdense.hpp                  # Quantized fully-connected layer
    qactivations.hpp            # Quantized ReLU / ReLU6 + fused-clamp helpers + int8 sigmoid/tanh LUTs
    qadd.hpp                    # QAdd (TFLite ADD semantics), QSub / QSubBroadcast (TFLite SUB)
    qmul.hpp                    # QMul (elementwise int8 multiply), QMulBroadcast (scalar / per-channel B)
    qminmax.hpp                 # QMinMaxBroadcast (MAXIMUM / MINIMUM), QReduceMax, QArgMax
    qprelu.hpp                  # QPRelu (PReLU with an int8 slope per channel or element)
    qresize.hpp                 # QResizeNearest2D (index tables), QResizeBilinear2D (TFLite's integer kernel)
    qlayout.hpp                 # QSlice (one piece of a split), QTranspose (4-D permutation)
    qbatchmatmul.hpp            # QBatchMatMul (int8 product of two activations, TFLite BATCH_MATMUL)
    qconcat.hpp                 # QConcat2_2D (channel-axis concat), QConcatSlice(Requantized) for N inputs
    qconvgeneral.hpp            # QConv2DGeneral: dilated / grouped / depth-multiplier convolution
    qconvtranspose2d.hpp        # QConvTranspose2D: transposed convolution (TRANSPOSE_CONV, ConvTranspose)
    qpad.hpp                    # QPad2D (constant pad using zero_point; H, W and channels)
    qbatchnorm.hpp              # QBatchNorm1D / QBatchNorm2D (standalone, non-fused)
    qlayernorm.hpp              # QLayerNorm1D (exact integer row statistics, one rounding)
    qsoftmax.hpp                # QSoftmax1D (two-pass int8->int8 via int32 exp LUT)
    qsoftmax_fixedpoint.hpp     # QSoftmaxFixedPoint1D / QSoftmaxInt16 (bit-exact with the TFLite int8 / int16 softmax)
    qsoftmax16_tables.hpp       # QSoftmaxInt16's exp and 1 / (1 + x) tables, TFLite's own
    qlstm.hpp                   # QLSTMCell (int8 or int16 cell state)
    qlstmsequence.hpp           # QLSTMSequence (TFLite's int8 UNIDIRECTIONAL_SEQUENCE_LSTM, int16 gates and cell)
    qsvdf.hpp                   # QSVDF (TFLite's int8 SVDF, int8 or int16 state kept between calls)
    qgru.hpp                    # QGRUCell (3 gates, reset-before-multiply)
    qfft1d.hpp                  # QFFT1D (int16 radix-2 DIT, Q1.15 twiddles), QRFFT1D (real input)
    qmel.hpp                    # QLogMelSpectrogram + QMfcc: fixed-point log-mel / MFCC front end on QRFFT1D
    qfeatures.hpp               # QTimeStats + QBandEnergies: integer sensor features (moments, crest, band energies, centroid)
    qmicrofrontend.hpp          # QMicroFrontend: TFLite Micro's micro_speech audio front end, bit-exact
    qanomaly.hpp                # QKMeansAnomaly (+ on-device trainer), QDiagGaussianAnomaly, QGaussianAnomaly, QReconstructionError (autoencoders): int8 anomaly scores
    qdetection.hpp              # QDetectionPostProcess: SSD box decoding + non-maximum suppression, TFLite Micro's results
    qfomo.hpp                   # QFomoDecoder: FOMO per-cell class map -> centroid detections
    qoverlap.hpp                # QOverlap<Layer>: whether a conv / pool may write its output over its input, and how far below
    qbanded.hpp                 # QBanded<Layer, Rows>: depthwise / pointwise layers run in bands of rows, so they may overlap their input too
    qrowband.hpp                # QRowBandRun<Layer, Rows>: one band of a conv / pool layer's output rows from only the input rows it reads
    qtta.hpp                    # QTTAAdapter / QTTACalibrator: integer test-time adaptation of per-channel conv, depthwise, pointwise layers
    quncertainty.hpp            # margin / max-probability uncertainty scores, conformal threshold, streaming quantile, abstention gate, temporal (TCUQ) score
    qtrain.hpp                  # QBackward: backward passes + bias-only / sparse SGD updates of int8 dense, conv, depthwise layers; pool backward
    qint4.hpp                   # QDenseInt4 / QConv2DInt4 / QDepthwiseConv2DInt4 over packed int4 weights; pack / unpack / per-channel quantize
    qpalette.hpp                # QDensePalettized / QConv2DPalettized / QDepthwiseConv2DPalettized: N-bit indices into int8 tables (TFLM LUT layout)
    qweightblob.hpp             # weight blob header check, CRC-32 and field decoders for weights_blob models (OTA updates)
                                # (16x8: Requantizer<int64_t, int16_t> in qaffine.hpp, qApplyLUT16 in qactivations.hpp)
    qattention1d.hpp            # QAttention1D (int8 linear attention)
    qattention_softmax.hpp      # QAttentionSoftmax1D (standard softmax attention)
    qcausalattention1d.hpp      # QCausalAttention1D (causal linear self-attn, O(1) KV state)
    qcausalattention_softmax.hpp # QCausalAttentionSoftmax1D (causal softmax + KV cache)
    qcrossattention.hpp         # QCrossAttention1D / QCrossAttentionSoftmax1D (encoder-decoder)
    qkvcache.hpp                # QLinearKVState / QSoftmaxKVCache (autoregressive decode state)
    qssm.hpp                    # QStateSpace1D / QSelectiveStateSpace1D (diagonal state-space, S4-lite)
    qtree.hpp                   # QDecisionTree / QGBDT (int8 decision trees + boosted ensemble); QStatic* compile-time variants
    qmha.hpp                    # QMultiHeadLinearAttention1D
    qbridge.hpp                 # Mixed-precision bridges (qformat <-> affine <-> fp16/bf16/float)
    activationFunctions.hpp     # Activation function policies (9 functions)
    fixedPointTransferFunctions.hpp # Transfer functions of a fixed-point network
    floatingPointTransferFunctions.hpp # The same for float and double networks, with their activation policies
    adam.hpp                    # Adam optimizer policy
    rmsprop.hpp                 # RMSprop optimizer policy
    dropout.hpp                 # Inverted dropout regularization layer
    gradientClipping.hpp        # Gradient clipping policies
    weightDecay.hpp             # L2 weight decay policies
    learningRateSchedule.hpp    # Learning rate scheduling policies
    earlyStopping.hpp           # Early stopping convergence monitor
    teacherForcing.hpp          # Scheduled sampling for recurrent training
    networkStats.hpp            # Compile-time network statistics
    xavier.hpp                  # Xavier weight initialization
    lookupFunctions.hpp         # Range-reduced log, sin and cos over the lookup tables
    lookupTables.cpp            # Pre-computed activation tables (~1.6 MB)
    include/                    # Support headers
      tinymind_platform.hpp     # Platform feature gates (FLOAT/STD/HOSTED_IO/OSTREAMS/HOSTED_RAND/QUANTIZATION/FP16/INT16_ACCUM/SIMD_*/OPENMP), TINYMIND_NOINLINE
      tinymind_traits.hpp       # Minimal in-house enable_if / is_floating_point for STD=0 builds
      tinymind_fp16.hpp         # fp16_t / bf16_t storage structs + float converters
      threading.hpp             # TINYMIND_PARALLEL_FOR_OUTER OpenMP macro
      tinymind_isqrt.hpp        # integer square root shared by the feature and anomaly headers
      tinymind_mean.hpp         # fixed-point mean summed in a wider integer (average pools, ternary threshold, batch statistics)
      tinymind_rounding.hpp     # SGD step rounding: learning rate x gradient to nearest, momentum toward zero (QValue overloads in qformat.hpp), and float to nearest integer without a library
      nnproperties.hpp          # Weight file manager (MLP, LSTM, GRU, KAN)
      qcalibration.hpp          # Host-only int8 calibration (RangeObserver, PercentileObserver, KLDivergenceObserver, CLE, fold, ...)
      constants.hpp, limits.hpp, random.hpp, ...
      simd/                     # ISA-capability SIMD specializations (Phase 14)
        simd_dispatch.hpp       # Public entry + active backend selection
        simd_neon.hpp, simd_neon_dotprod.hpp, simd_neon_fp16.hpp
        simd_sve.hpp, simd_sve2.hpp
        simd_helium_mve_i.hpp, simd_helium_mve_f.hpp
        simd_arm_dsp.hpp        # Cortex-M4/M7/M33 SMLAD (DSP extension)
        simd_rvv.hpp            # RISC-V Vector (V, or Zve32x and up)
        simd_avx2.hpp, simd_avx_vnni.hpp
        simd_avx512f.hpp, simd_avx512_vnni.hpp
      bench/                    # Benchmark harness
        platform.hpp            # Cycle counter (Cortex-M DWT / host chrono) + stack watermarks
        report.hpp              # LayerStat CSV rows and ScopedTimer
  examples/
    xor/                        # MLP XOR gate learning
    kan_xor/                    # KAN XOR gate learning
    anfis_mackey_glass/         # Mackey-Glass ANFIS (Jang's benchmark, 16 rules, 448 B)
    gru_xor/                    # GRU XOR gate learning
    lstm_sinusoid/              # LSTM sinusoid prediction
    lstm_sinusoid_float/        # LSTM sinusoid: float (double) vs Q16.16 side by side
    elman_temporal_xor/         # Elman vs MLP on temporal XOR (recurrent memory demo)
    elman_vowels/               # Elman speaker ID: offline float training -> Q8.8 fixed-point inference
    maze/                       # Tabular Q-learning maze solver
    dqn_maze/                   # Deep Q-Network maze solver
    dqn_cartpole/               # Deep Q-learning on measured values: a pole balanced on a cart
    kws_cortex_m/               # Depthwise-separable CNN pipeline with bench harness
    kws_cortex_m_int8/          # int8 quantized counterpart of kws_cortex_m (parallel Q* layers)
    predictive_maintenance/     # Binary classifier on AI4I 2020 dataset (Q16.16 MLP)
    iris/                       # Iris species classifier (Q16.16 MLP)
    energy_efficiency/          # Two-output building energy-load regressor (UCI, Q16.16 MLP)
    optical_digits/             # Handwritten-digit classifier (UCI, Q16.16 MLP)
    gas_sensor_drift/           # Six-way gas classifier showing sensor drift across batches, then adapting on the device (UCI, Q16.16 MLP)
    air_quality/                # Next-hour pollutant forecaster (Q16.16 LSTM)
    har_activity/               # Human-activity recognition from accelerometer sequences (Q16.16 LSTM)
    ltc_sequence/               # Liquid Time-Constant cell fit to a leaky-integrator step response
    cfc_sequence/               # CfC cell on irregularly sampled sequences (vs a ts-blind ablation)
    qcfc_liquid_int8/           # int8 CfC liquid-cell deployment exemplar
    pinn_heat1d/                # 1-D heat-equation residual via forward-mode autodiff (PINN building block)
    anfis_mackey_glass_int8/    # The Mackey-Glass ANFIS through qanfis.hpp (a documented negative result)
    pytorch/                    # PyTorch weight import (MLP + GRU export, Q-format pipeline)
    pytorch_quant/xor/          # PyTorch -> int8 affine quantization end-to-end (XOR)
    resnet_block_int8/          # int8 residual block (Phase 10 per-channel + QAdd)
    resnet18_block_int8/        # int8 ResNet-18-shaped stem + basic block
    mobilenetv2_int8/           # int8 MobileNetV2 inverted-residual sequence
    transformer_encoder_int8/   # int8 transformer encoder block (LayerNorm + attention + dense)
    transformer_encoder_stack_int8/         # int8 encoder stack from token ids (embedding + positions + N blocks)
    transformer_encoder_stack_softmax_int8/ # The same stack with softmax self-attention
    seq2seq_int8/               # int8 encoder-decoder (causal self + cross-attn, O(1) KV-cache decode)
    seq2seq_softmax_int8/       # seq2seq with softmax decoder (growing KV cache + exp LUT)
    tiny_generate_int8/         # int8 decoder-only nano-LM, autoregressive greedy decode via step()
    state_space_int8/           # int8 diagonal state-space (S4-lite): LTI + selective, O(1) streaming
    gbdt_tabular_int8/          # int8 gradient-boosted decision trees (tabular, compare+branch)
    mixed_precision_kws/        # int8 -> fp16 -> int8 KWS (Phase 9 qbridge)
    mixed_precision_mlp_int8_qformat/ # Hybrid int8 affine <-> Q8.8 (Phase 17 integer bridges)
    import_demo/                # End-to-end Phase 15 importer (3-8-4-2 MLP, three observers + CLE)
    moe_regimes_int8/           # int8 top-1 Mixture-of-Experts: a linear router picks one of three experts
    import_moe_demo/            # PyTorch importer -> QMixtureOfExperts, reproduced by the C++ runtime
    import_lstm_demo/           # PyTorch importer: nn.LSTM + head -> QLSTMCell + QDense, int16 and int8 cell
    logmel_vibration/           # Fixed-point log-mel + MFCC of a synthetic vibration run vs the float definition
    vibration_anomaly/          # Log-mel features + k-means learned on the device: faults detected in a synthetic machine
    vibration_faults/           # Which fault, on unseen machines: integer band energies and statistics vs log-mel
    onnx_digits_int8/           # ONNX model -> generated model.hpp (layer objects, planned arena, forward)
    int8_on_device_training/    # The digits model trained on the device after its input shifts (generated backward())
    tflite_digits_int8/         # int8 .tflite model -> generated model.hpp, every output equal to TFLM's
    tflite_mobilenet_v3_int8/   # MobileNetV3 (hard-swish, squeeze-excite) from .tflite, every output equal to TFLM's
    tflite_streaming_int8/      # The same model run one frame per step(): fault detection on a vibration stream
    tflite_micro_speech_int8/   # TFLite Micro's micro_speech: imported front end + keyword model, every value equal to TFLM's
    tflite_fomo_digits_int8/    # FOMO detection: digits in 32 x 32 scenes as centroids (QFomoDecoder), outputs equal to TFLM's
    tflite_autoencoder_digits_int8/  # Anomaly detection by an autoencoder's reconstruction error, outputs equal to TFLM's
    tflite_eegnet_int8/         # EEGNet with ELU on motor imagery EEG, in two layer orders, outputs equal to TFLM's
    tflite_ecg_int8/            # Heartbeat classes from an ECG, trained and tested on different people, outputs equal to TFLM's
    perf_matrix/                # SIMD gate bench (CSV per backend, invariant output_checksum)
  unit_test/
    nn/                         # Neural network tests (251 test cases)
    kan/                        # KAN tests (20 test cases)
    qformat/                    # Fixed-point type tests (static_assert)
    qlearn/                     # Q-learning tests
    quantization/               # int8 path: Requantizer, calibration, Q* layer correctness, SIMD bit-exactness
    lookuptable/                # Activation lookup-table generator regressions, random weights, float transfer functions
    embedded/                   # Eight-corner (FLOAT, STD, QUANT, FP16, INT16_ACCUM, SIMD_*) regression matrix + simd_prereq_regressions;
                                #   qemu_m/: bare-metal SMLAD (Cortex-M4) and Helium (Cortex-M55) tests run under QEMU
    integration/                # Golden-byte regression suite (twelve exemplars, shared across compilers)
    qformat_oracle/             # Differential oracle: QValue vs an exact 128-bit reference, plus a nightly seeded soak
    exhaustive/                 # Every input of small domains (LUTs, requantizer fast paths, int8 dot per SIMD backend)
    formal/                     # CBMC proofs: SMLAD dot product == scalar (CI), requantizer UB-free (opt-in)
    dual/                       # Forward-mode autodiff (dual numbers)
    pinn/                       # Physics-informed residuals and the reverse-mode trainer
    ltc/                        # Liquid Time-Constant cell
    cfc/                        # Closed-form Continuous-time cell
    overflow/                   # Every Q-format layer, loss and optimizer on extreme values, built to report a QValue that wraps
  formal/                       # CBMC proofs over the fixed-point qformat kernels
  fuzz/                         # libFuzzer int8 kernel harnesses, committed corpus, cross-build agreement, MSan replay
  benchmarks/
    framework_comparison_f411/  # tinymind vs TFLM (CMSIS-NN / reference) vs emlearn on a NUCLEO-F411RE, NUCLEO-L031K6 and NUCLEO-H753ZI
  tools/                        # CI runner-image container (ci-image.sh), compile-commands filter, Pages generators, size_report/ (regenerates docs/size-comparison.md), src/ forwarder generator, package version check
  packaging/                    # Consumers that build tinymind through CMake, PlatformIO, Arduino, Zephyr and ESP-IDF in CI, and their shared self-test
  src/                          # Arduino / PlatformIO layout: generated forwarding headers to cpp/ and cpp/include/, tinymind.h, the lookup-table source
  zephyr/                       # Zephyr module (module.yml, Kconfig, CMakeLists.txt)
  cmake/                        # tinymindConfig.cmake template for find_package
  CMakeLists.txt                # CMake package (tinymind::tinymind) and ESP-IDF component
  library.json                  # PlatformIO manifest
  library.properties            # Arduino manifest
  idf_component.yml             # ESP-IDF component manifest
  docs/                         # GitHub Pages site: architecture reference, example gallery, benchmarks
  apps/
    activation/                 # Lookup table generator tool
    import_pytorch/             # PyTorch -> tinymind int8 importer (numpy core)
    import_onnx/                # ONNX Runtime-quantized ONNX (QDQ / QOperator) -> tinymind int8 importer + model.hpp code generation
    import_tflite/              # int8 TensorFlow Lite (.tflite) -> tinymind int8 importer, bit-exact with TFLM
    anfis_train/                # Host ANFIS trainer (hybrid LSE + premise descent, numpy)
    import_trees/               # scikit-learn / XGBoost / LightGBM trees -> qtree.hpp pools
    uncertainty/                # fits QTemporalUncertainty's combiner (numpy), bit-exact mirror of its features
    features/                   # bit-exact Python mirror of qfeatures.hpp, for computing training features on the host
```

## Documentation

- [AGENTS.md](AGENTS.md) -- Rules for coding agents: build commands, language floor, training-arithmetic and style rules (`CLAUDE.md` imports it; subdirectories carry their own)
- [KAN.md](KAN.md) -- KAN implementation plan and summary
- [LSTM.md](LSTM.md) -- LSTM implementation analysis and improvement roadmap
- [QUANTIZATION.md](QUANTIZATION.md) -- Post-training int8 quantization plan and design notes
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) -- Long-form reference: every optional tier, the full test matrix, every example
- [docs/benchmarks.md](docs/benchmarks.md) -- On-target comparison against TFLM and emlearn (Cortex-M4 and Cortex-M0+)
- [CONTRIBUTING.md](CONTRIBUTING.md) -- How to report a bug, set up a build and open a pull request
- [SECURITY.md](SECURITY.md) -- How to report a vulnerability
- [Project site](https://danmcleran.github.io/tinymind/) -- Documentation, architecture guides, and example gallery

## Contributing

Bug reports, questions and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up a build, the rules for code, and what to run before opening a pull request.

## License

MIT License. See individual source files for copyright notices.
