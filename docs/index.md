---
title: tinymind
layout: default
nav_order: 1
---

<img src="{{ site.baseurl }}/assets/tinymind_logo.png" alt="tinymind logo" width="160" style="display:block;margin:0 auto 1rem;">

# Machine Learning for Embedded Systems
{: .fs-9 }

**tinymind** is a header-only C++ template library for neural networks and machine learning, designed for embedded systems with no FPU, GPU, or OS requirements.
{: .fs-6 .fw-300 }

[Get Started]({{ site.baseurl }}/getting-started/xor-under-4kb){: .btn .btn-primary .fs-5 .mb-4 .mb-md-0 .mr-2 }
[View on GitHub](https://github.com/danmcleran/tinymind){: .btn .fs-5 .mb-4 .mb-md-0 }
[Example Gallery]({{ site.baseurl }}/gallery){: .btn .fs-5 .mb-4 .mb-md-0 }

To hear about new releases, open the **Watch** menu at the top of the [GitHub repository](https://github.com/danmcleran/tinymind), choose **Custom** and tick **Releases**. Past releases are on the [releases page](https://github.com/danmcleran/tinymind/releases). If you use a feed reader, add this address to it: `https://github.com/danmcleran/tinymind/releases.atom`

---

## Why tinymind?

Most ML frameworks assume abundant resources: gigabytes of RAM, a GPU, an operating system, floating-point hardware. tinymind assumes none of these. It targets the opposite end of the spectrum -- microcontrollers and embedded processors where every byte matters.

| | tinymind (Q8.8 MLP) | TF Lite Micro | PyTorch |
|---|---|---|---|
| Minimum footprint | 50 bytes (inference) | ~50-100 KB | ~100 MB |
| Trainable XOR network | 152 bytes | N/A (inference only) | ~100 MB |
| Requires FPU | No | Recommended | Yes |
| Requires OS | No | No | Yes |
| Runtime library | None (header-only) | ~50 KB interpreter | ~100 MB |
| GPU required | No | No | Recommended |

Because tinymind is a header-only template library, there is no runtime library to link. The compiler generates code only for the specific network topology, value type, and activation functions you use. Unused features are never compiled.

Preprocessor capability gates control optional dependencies on the FPU, the C++ stdlib (`<cmath>` / `<type_traits>` / `namespace std`), file I/O, ostreams, `rand()`, the [int8 affine quantization]({{ site.baseurl }}/architectures/int8-quantization) layer family, the [fp16/bf16 storage tier]({{ site.baseurl }}/architectures/mixed-precision), the int16 cell-state variant of `QLSTMCell`, OpenMP outer-loop parallelism, and per-ISA [SIMD specializations]({{ site.baseurl }}/architectures/simd-backends) (NEON / NEON_DOTPROD / NEON_FP16 / SVE / SVE2 / Helium MVE_I / MVE_F / ARM_DSP / RVV / AVX2 / AVX_VNNI / AVX512F / AVX512_VNNI). All default off — a freestanding build pulls in only `<cstddef>` and `<cstdint>` with byte-identical output to the scalar reference. See the [README's Platform Feature Gates](https://github.com/danmcleran/tinymind#platform-feature-gates) section for the full matrix.

## What Fits Where?

tinymind networks are small enough to deploy on the most constrained microcontrollers:

| Target Device | Flash | RAM | What Fits |
|---|---|---|---|
| ARM Cortex-M0+ (e.g. STM32L0) | 16-64 KB | 4-8 KB | MLP, Elman, Q-learner (inference and training) |
| ARM Cortex-M4 (e.g. STM32L4) | 256 KB-1 MB | 64-128 KB | All architectures including LSTM, GRU, KAN, DQN |
| ARM Cortex-M7 (e.g. STM32H7) | 1-2 MB | 512 KB+ | Multiple networks, full Conv1D pipelines, on-device training |

## Code Quality

[![Static & Dynamic Analysis](https://github.com/danmcleran/tinymind/actions/workflows/analysis.yml/badge.svg)](https://github.com/danmcleran/tinymind/actions/workflows/analysis.yml)
[![CodeQL](https://github.com/danmcleran/tinymind/actions/workflows/codeql.yml/badge.svg)](https://github.com/danmcleran/tinymind/actions/workflows/codeql.yml)
[![Fuzz (nightly exploratory)](https://github.com/danmcleran/tinymind/actions/workflows/fuzz-nightly.yml/badge.svg)](https://github.com/danmcleran/tinymind/actions/workflows/fuzz-nightly.yml)

Every push and pull request is gated. **Blocking** gates (must pass to merge):

- **Sanitizers:** Clang ASan + UBSan over every runtime suite and the int8 examples, TSan over the OpenMP conv path, and MemorySanitizer over the embedded corners and the fuzz corpus.
- **Formal proofs:** CBMC proofs of the fixed-point kernels, and a CBMC proof that the Cortex-M SMLAD int8 dot product equals the scalar reference for every input. A further proof, that the requantizer and `QAdd`'s input rescaling are free of undefined behaviour and exact for every input in both rounding kinds, is run by hand (73 minutes on 12 cores), with a quick subset in CI.
- **Proofs of the Rust port:** [tinymind-rattle](https://github.com/danmcleran/tinymind-rattle) proves what many functions of an adapted copy of the port [tinymind-rs](https://github.com/danmcleran/tinymind-rs) return, for every input that their contracts allow, with Anthropic's research language [Rattle](https://github.com/anthropics/rattle). It is not a gate and does not cover the C++, but it has led to fixes here, in the average pools, softmax training, the prototype head, the attention, recurrent and state-space layers, the integer softmax, the int16 sigmoid and tanh, the conversions between fixed point and int8, the audio and vibration front end, scheduled sampling, test-time adaptation, detection post-processing, Q formats that cannot represent 1, the rounding of floats to integers, the handling of NaNs in the host-side table builders and the padded pools.
- **Fuzzing and exhaustive checks:** libFuzzer harnesses over the int8 kernels whose property checks run on every committed corpus input, a cross-compiler and cross-optimization-level output agreement check over the same corpus, and exhaustive sweeps over every input of small domains.
- **SIMD backends, executed:** AVX2 under ASan+UBSan plus a scalar-vs-AVX2 differential fuzz harness; NEON, NEON dot product, NEON fp16 and SVE on an arm64 runner (SVE also at four vector lengths under QEMU); the SMLAD and Helium backends on emulated Cortex-M4 and Cortex-M55 bare-metal targets; the RISC-V vector backend under QEMU with the V extension and with the embedded Zve32x profile alone, at several vector lengths. See [how the backends are validated]({{ site.baseurl }}/architectures/simd-backends#how-the-backends-are-validated).
- **Portability:** a second compiler (Clang) for the suites, the golden-byte exemplars and every example; Cortex-M0+/M4/M33 cross-compiles with GCC and Clang; a Zephyr build on emulated Cortex-M3 against Zephyr's minimal C++ library; every suite and example built with g++ `-Werror` at `-O2` and `-O3`; the C++14 language floor; each header compiling on its own; and a check that the freestanding build never allocates from the heap.
- **Single rounding:** the int8 suites and an imported model again with TensorFlow Lite Micro's newer rounding, `TINYMIND_SINGLE_ROUNDING=1`.
- **Importers and code generation:** the tests that need only numpy and g++, including generated models at the size limits of their sums.
- **Static analysis and coverage:** cppcheck, an lcov coverage floor, and a CodeQL semantic scan.

**Advisory** gates (surfaced as report artifacts, never blocking): MISRA C:2012, clang-tidy (which also runs the Clang Static Analyzer via its `clang-analyzer-*` checks), conversion warnings and a stack-usage report. See the [README's Quality Gates](https://github.com/danmcleran/tinymind#quality-gates) section for the full matrix and the `make` target that reproduces each one locally.

## Network Architectures

| Type | Class | Notes |
|---|---|---|
| Feed-forward | [`NeuralNetwork`]({{ site.baseurl }}/neural-networks) | Arbitrary depth/width (`MultilayerPerceptron` alias for uniform layers) |
| 1D Convolution | [`Conv1D`]({{ site.baseurl }}/architectures/conv-pooling) | Time-series feature extraction |
| 2D Convolution | [`Conv2D`]({{ site.baseurl }}/architectures/conv-pooling) | Spectrograms, images, time-frequency tiles (NHWC) |
| Depthwise-Separable | [`DepthwiseConv2D` + `PointwiseConv2D`]({{ site.baseurl }}/architectures/conv-pooling) | MobileNet-style block, ~8-9x MAC reduction |
| Max/Avg Pooling | [`MaxPool1D`, `AvgPool1D`]({{ site.baseurl }}/architectures/conv-pooling) | 1D downsampling |
| 2D Pooling | [`MaxPool2D`, `AvgPool2D`, `GlobalAvgPool2D`]({{ site.baseurl }}/architectures/conv-pooling) | 2D downsampling; GAP replaces flatten-to-dense |
| Binary Dense | [`BinaryDense`]({{ site.baseurl }}/architectures/quantized-networks) | XNOR+popcount (1-bit, 32x compression) |
| Ternary Dense | [`TernaryDense`]({{ site.baseurl }}/architectures/quantized-networks) | Multiply-free ({-1,0,+1}, 16x compression) |
| Int8 Affine | [`QDense`, `QConv2D`, `QDepthwiseConv2D`, ...]({{ site.baseurl }}/architectures/int8-quantization) | TFLite/CMSIS-NN style post-training int8 (per-tensor / per-channel calibration, integer Requantizer). Composition ops: `QConv2DPerChannel`, `QConv2DGeneral` (dilated, grouped, depth multiplier), `QConvTranspose2D`, padded `QMaxPool2D`/`QAvgPool2D`, `QAdd`/`QMul` and their broadcast forms, `QConcat`/`QConcatSlice`/`QPad`, `QBatchNorm`/`QLayerNorm`/`QSoftmax` and `foldBatchNorm`; sigmoid, tanh, GELU and ELU lookup tables (`buildQGeluLUT`, TensorFlow Lite's int8 GELU table; `buildQEluLUT`) |
| Int8 Recurrent | [`QLSTMCell`, `QGRUCell`, `QCfCCell`]({{ site.baseurl }}/architectures/int8-quantization) | Single-step int8 cells, TFLite gate ordering. Int16 cell-state variant for long unrolls; `QCfCCell` is the closed-form continuous-time (liquid) cell |
| Int8 Attention + FFT | [`QFFT1D`, `QRFFT1D`, `QAttention1D`, `QAttentionSoftmax1D`, `QMultiHeadLinearAttention1D`]({{ site.baseurl }}/architectures/int8-quantization) | Q1.15 twiddle FFT, linear and softmax attention, multi-head stack |
| Palettized Weights | [`QDensePalettized`, `QConv2DPalettized`, `QDepthwiseConv2DPalettized`]({{ site.baseurl }}/architectures/int8-quantization#palettized-weights) | 1- to 7-bit indices into int8 tables in TFLite Micro's LUT compression layout, bit-exact with the int8 layers over the decoded weights; the code generators cluster a trained int8 model's weights with no retraining (digits CNN: 3-bit, 1,678 weight bytes against 3,408, accuracy 97.3% against 97.0%) |
| Weight Blobs (OTA) | [`bindWeights`, `ModelParams`, `qweightblob.hpp`]({{ site.baseurl }}/architectures/int8-quantization#weight-blobs) | Generated code with no trained value in it: a CRC-checked weight blob, tied to its architecture by a layout hash, fills it at run time, so a retrained model ships without a rebuild (digits CNN: 4,316-byte blob, 892 bytes of RAM, bind 3.4 ms on a Cortex-M0+) |
| Int4 Weights + 16x8 Activations | [`QDenseInt4`, `QConv2DInt4`, `QDepthwiseConv2DInt4`, `QSoftmaxInt16`]({{ site.baseurl }}/architectures/int8-quantization#int4-weights-and-16x8-activations) | Packed int4 weights at half the bytes of int8, quantization-aware training for them, and TFLite's 16x8 scheme (int16 activations, int8 weights) on the int8 layers, with TFLite's int16 softmax bit for bit and TFLite Micro's int16 sigmoid, tanh and softmax for imported 16x8 models |
| TFLite Micro Audio Front End | [`QMicroFrontend`]({{ site.baseurl }}/examples/tflite_micro_speech_int8) | micro_speech's audio front end (window, 16-bit FFT, mel filter bank, noise reduction, PCAN, log), bit-exact with TFLite Micro's signal library; the importer reads its tables from TFLM's preprocessor model, and the micro_speech example runs it with the imported keyword model |
| Log-Mel / MFCC Front End | [`QLogMelSpectrogram`, `QMfcc`]({{ site.baseurl }}/examples/logmel_vibration) | Log-mel spectrograms and MFCCs from int16 frames in integer arithmetic only, defined as torchaudio's `MelSpectrogram` followed by a natural log |
| Sensor Features | [`QTimeStats`, `QBandEnergies`]({{ site.baseurl }}/examples/vibration_faults) | Time-domain statistics (mean, RMS, peak, crest factor, skewness, kurtosis, zero crossings) exact to the last bit, and log energies in rectangular bands of FFT bins with the spectral centroid and peak, from int16 windows in integer arithmetic only; a bit-exact Python mirror computes the same features for training. On fault classification across machines, 8 bands match 8 log-mel bands with 38% fewer cycles on a Cortex-M0+ |
| Int8 Anomaly Scoring | [`QKMeansAnomaly`, `QKMeansAnomalyTrainer`, `QDiagGaussianAnomaly`, `QGaussianAnomaly`]({{ site.baseurl }}/examples/vibration_anomaly), [`QReconstructionError`]({{ site.baseurl }}/architectures/int8-quantization#autoencoder-reconstruction-error) | Distance to the nearest learned centroid or a Gaussian-mixture likelihood, diagonal or full-covariance; the k-means model learns on the device, one sample at a time, with no buffered data. An imported autoencoder is scored by its reconstruction error ([example]({{ site.baseurl }}/examples/tflite_autoencoder_digits_int8)). scikit-learn's `IsolationForest` exports through the tree importer |
| Detection Post-Processing | [`QDetectionPostProcess`]({{ site.baseurl }}/architectures/int8-quantization#detection-post-processing) | SSD box decoding against anchors and non-maximum suppression (fast or regular), every output equal to TFLite Micro's `TFLite_Detection_PostProcess`; scores sorted and suppressed as int8, 29 bytes of scratch per anchor; 0.75 ms for 192 anchors on a Cortex-M4 at 100 MHz |
| FOMO Centroid Detection | [`QFomoDecoder`]({{ site.baseurl }}/architectures/int8-quantization#fomo-centroid-detection) | A FOMO model's per-cell class map to object centroids: thresholded cells grouped by class, each group's probability-weighted centroid, strongest first; the importers generate the decoder for the model's grid |
| Whole-Model Code Generation | [`model.hpp` from ONNX, PyTorch]({{ site.baseurl }}/examples/onnx_digits_int8) or [TFLite]({{ site.baseurl }}/examples/tflite_digits_int8) | One `constexpr` layer object per layer, a static memory plan for every activation and a `forward()`, generated from an ONNX Runtime model, the PyTorch importer's descriptors or an int8 or 16x8 `.tflite` file (bit-exact with TFLite Micro), an SSD detector ending in `TFLite_Detection_PostProcess` included, as an int8, 16x8, int4-weight or palettized model, or with its weights in an over-the-air blob, with a per-layer hook and a one-layer-at-a-time `forwardLayer()`. The memory plan lets a convolution or pool write its output over an input that is no longer needed (ResNet-8: 49,152 bytes of arena against 33,792), and depthwise and pointwise layers can do the same by running in bands of rows (`overlap="all"`; KWS DS-CNN: 16,000 bytes against 11,840). The first convolutions, depthwise layers and pools can also run as one row-streamed stage that keeps only a window of rows of each tensor between them (`row_stream`; TFLM's `person_detect`: 17,664 bytes of arena against 55,296). A model can also be generated trainable on the device, with a `backward()` for the layers named, or with test-time adaptation for the layers named (`adapt=`), or with an uncertainty score for its output (`uncertainty=True`). |
| Streaming Inference | [`step()` from a `.tflite` or ONNX model]({{ site.baseurl }}/examples/tflite_streaming_int8) | A model over a window of frames runs one new frame per call, keeping each layer's last frames in a caller-owned state; every output equals the whole-window model's, bit for bit |
| Uncertainty Gating | [`QAbstentionGate`, `QScoreHistogram`]({{ site.baseurl }}/architectures/int8-quantization#uncertainty-gating) | Decide from a classifier's own output whether to act or abstain: a margin or max-probability score, a split-conformal threshold from clean data (on the host or on the device), a streaming quantile, and a moving abstention rate that rises when the inputs drift; `QTemporalUncertainty` adds how much the output and features change over the last four frames, combined by a logistic map fitted on the host; integer only, no extra trained layers |
| Test-Time Adaptation | [`QTTAAdapter`, `QTTACalibrator`]({{ site.baseurl }}/architectures/int8-quantization#test-time-adaptation) | When a sensor's gain or offset drifts, an int8 convolution's per-channel statistics are steered back to those measured on clean data, in integer arithmetic, with no gradients and no weight changes (FORGE). On the optical digits under simulated drift, accuracy averaged over 20 drift settings rises from 92.0% to 96.6% |
| Mixed Precision | [`qbridge`, `fp16_t`, `bf16_t`]({{ site.baseurl }}/architectures/mixed-precision) | Pointwise converters between int8 affine / Q-format / float / fp16 / bf16 |
| SIMD Backends | [NEON / SVE / Helium / RISC-V Vector / AVX2 / AVX-512]({{ site.baseurl }}/architectures/simd-backends) | ISA-capability gates, byte-identical to scalar |
| Linear Self-Attention | [`SelfAttention1D`]({{ site.baseurl }}/architectures/self-attention) | ReLU-kernel attention, no softmax; float or Q-format |
| 1D Upsampling | [`UpsampleNearest1D`, `UpsampleLinear1D`]({{ site.baseurl }}/architectures/conv-pooling) | Integer-factor upsampling; the decoder-side counterpart to pooling |
| Mixture of Experts | [`MixtureOfExperts`, `QMixtureOfExperts`, ...]({{ site.baseurl }}/architectures/mixture-of-experts) | A router picks the top-1 or top-k experts; int8 top-1 routes by argmax over int32 logits |
| Int8 Transformer Decoder | [`QCausalAttention1D`, `QCrossAttention1D`, ...]({{ site.baseurl }}/architectures/transformer-decoder) | Causal self-attention, cross-attention and an incremental KV-cache decode (O(1) state with linear attention) |
| Int8 State-Space | [`QStateSpace1D`, `QSelectiveStateSpace1D`]({{ site.baseurl }}/architectures/state-space) | Diagonal S4-lite streaming filter with O(1) state |
| Int8 Decision Trees / GBDT | [`QDecisionTree`, `QGBDT`, `QStaticGBDT`]({{ site.baseurl }}/architectures/decision-trees) | Compare-and-branch inference, no MACs; importer for scikit-learn / XGBoost / LightGBM |
| ANFIS | [`Anfis`]({{ site.baseurl }}/architectures/anfis) | Takagi-Sugeno neuro-fuzzy inference with readable rules |
| KAN | [`KolmogorovArnoldNetwork`]({{ site.baseurl }}/architectures/kan) | Learnable B-spline activations |
| FFT | [`FFT1D`]({{ site.baseurl }}/architectures/fft) | Frequency-domain feature extraction for signal processing |
| Elman RNN | [`ElmanNeuralNetwork`]({{ site.baseurl }}/architectures/lstm-gru) | Simple recurrent feedback |
| LSTM | [`LstmNeuralNetwork`]({{ site.baseurl }}/architectures/lstm-gru) | 4-gate architecture |
| GRU | [`GruNeuralNetwork`]({{ site.baseurl }}/architectures/lstm-gru) | 3-gate architecture (~25% less memory) |
| Liquid (LTC / CfC) | [`LtcCell`, `CfCCell`]({{ site.baseurl }}/architectures/lstm-gru#liquid-neural-networks-continuous-time) | Continuous-time cells (fused ODE solver / closed-form). Irregular sampling; train via reverse-mode autodiff; int8 `QCfCCell` for deployment |
| Reinforcement Learning | [`DeepQLearner`]({{ site.baseurl }}/examples/dqn_cartpole), [`QLearner`]({{ site.baseurl }}/getting-started/q-learning-under-1kb) | Deep Q-learning on measured values with a fixed-size replay memory, and Q-learning on numbered states with a table or a network |
| On-Device Fine-Tuning | [`DenseHead`, `PrototypeHead`, `QBackward`]({{ site.baseurl }}/training/on-device-fine-tuning) | Adapt a frozen model on the device from a few labelled samples: a trainable dense head (SGD, softmax cross-entropy) or a gradient-free nearest-class-mean head; under 1,200 bytes for a 32-value embedding and 6 classes in Q16.16. Below the head, `QBackward` trains the int8 layers in their deployed form: bias-only or sparse SGD on int8 weights and int32 biases, checked against PyTorch's autograd, and the code generators write the backward pass for an imported model (`trainable=`), through residual blocks, with float or fixed-point (`q12.20`) deltas |
| Forward-mode Autodiff (PINN) | [`Dual`, `tanh(Dual)` / `sigmoid(Dual)`]({{ site.baseurl }}/pinn-feasibility) | Input-coordinate derivatives (`du/dx`, `d²u/dx²`) for PDE residuals; float or fixed-point, freestanding-clean |

## Quick Start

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
    // (inputs[0] = 1) would set the raw value, i.e. 1/256 in Q8.8.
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

See the [Neural Network in Under 4KB]({{ site.baseurl }}/getting-started/xor-under-4kb) tutorial for a complete walkthrough. To pull tinymind into a CMake, Zephyr, ESP-IDF, PlatformIO or Arduino project, see [Using tinymind from Your Build System]({{ site.baseurl }}/getting-started/build-systems).

## Train in PyTorch, Deploy in tinymind

For many embedded applications, the optimal workflow is:

1. **Train** with PyTorch on a workstation with GPU acceleration
2. **Export** weights to a text file, converting to fixed-point Q-format -- or to int8 with per-tensor / per-channel `(scale, zero_point)` calibration
3. **Deploy** in tinymind C++ as a non-trainable network at 40-60% less memory, or as a pure-integer int8 pipeline with the [`Q*` layer family]({{ site.baseurl }}/architectures/int8-quantization)

See [PyTorch Interoperability]({{ site.baseurl }}/training/pytorch-interop) for the Q-format flow, [PyTorch → tinymind int8 (XOR)]({{ site.baseurl }}/getting-started/pytorch-quant-xor) for the from-scratch affine int8 walkthrough, and [PyTorch → tinymind int8 (importer)]({{ site.baseurl }}/getting-started/pytorch-importer) for the production importer flow that consumes a `torch.state_dict` directly and runs calibration with `PercentileObserver` / `KLDivergenceObserver` + cross-layer equalization.

## Activation Function Lookup Tables

Fixed-point activation functions (sigmoid, tanh, exp, log) and trigonometric functions (sin, cos) are implemented via pre-computed lookup tables with linear interpolation -- no FPU or math library needed. The sigmoid, tanh and exp tables hold 96 entries over [-6, 6); log and sin/cos reduce their input first and read 65-entry tables over one octave and one quarter wave, so they hold across the whole format. Compile-time preprocessor switches ensure you only pay for the tables you use (192 bytes for a Q8.8 tanh table). See [Activation Function Lookup Tables]({{ site.baseurl }}/activation-luts) for the full details on table generation, runtime lookup, and memory footprint.

## Design Philosophy

tinymind is inspired by Andrei Alexandrescu's [Modern C++ Design](https://en.wikipedia.org/wiki/Modern_C%2B%2B_Design). Neural networks are configured through policy classes as template parameters, allowing compile-time specialization that eliminates unused code and data. You only pay for what you use.
