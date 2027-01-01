---
title: On-Target Benchmarks
layout: default
nav_order: 14
---

# On-Target Benchmarks: tinymind vs TFLM vs emlearn

tinymind, TensorFlow Lite for Microcontrollers (TFLM, now LiteRT for Microcontrollers) and emlearn were run on the same microcontrollers: a Cortex-M4F (NUCLEO-F411RE) and a [Cortex-M0+](#cortex-m0-nucleo-l031k6) (NUCLEO-L031K6), and later a [Cortex-M7](#cortex-m7-nucleo-h753zi) (NUCLEO-H753ZI). Every framework executed the same models, and the int8 frameworks used the same int8 weights. Everything was measured on the board; nothing was simulated.

{: .note }
Re-measured 2026-12-14 at #388: the framework comparisons were re-run whole on all three boards, and every tier1 image whose code #388 changed; the rest were checked identical, instruction for instruction. At #390 (2026-12-14) the x86 host timings of tinymind were re-run; its Cortex-M images were checked identical to #389's. At #386 (2026-12-13) the framework comparisons were also re-run whole on all three boards, and the tier1 workloads' scalar and Cortex-M0+ images too; tier1's F411 and H753 SMLAD images were checked byte-identical to the previous build and not re-run; the x86 host timings of tinymind were re-run, and TFLM's were not. The code is in [`benchmarks/framework_comparison_f411`](https://github.com/danmcleran/tinymind/tree/master/benchmarks/framework_comparison_f411). These are numbers from three boards, one compiler and five models. They describe this setup, not every workload. Updated after [#192](https://github.com/danmcleran/tinymind/pull/192), [#195](https://github.com/danmcleran/tinymind/pull/195), [#198](https://github.com/danmcleran/tinymind/pull/198), [#199](https://github.com/danmcleran/tinymind/pull/199), [#202](https://github.com/danmcleran/tinymind/pull/202), [#204](https://github.com/danmcleran/tinymind/pull/204), [#208](https://github.com/danmcleran/tinymind/pull/208), [#210](https://github.com/danmcleran/tinymind/pull/210) and [#211](https://github.com/danmcleran/tinymind/pull/211), nine tinymind fixes this benchmark prompted (see [what changed](#what-changed-since-the-first-run)), after [#229](https://github.com/danmcleran/tinymind/pull/229) and [#273](https://github.com/danmcleran/tinymind/pull/273), which the MLPerf Tiny models prompted, after [#275](https://github.com/danmcleran/tinymind/pull/275), a Cortex-M0+ fix an earlier refresh prompted, after #386, which made the portable scalar kernels faster, and after #388, which sped up the scalar dense and pointwise layers and the strided depthwise layers.

Since these runs, v29.0 added checks of biases (#432) and requantizer shifts (#437) to every int8 weight layer. They run once per layer call, so they cost a small model the most. The framework comparison tables on this page are from before the checks. These are the models timed again, with the same results bit for bit:

| Board | Model | Flags | Before | v29.0 |
|---|---|---|---:|---:|
| F411 | MLP, scalar | `-O2` | 14,347 | 15,322 (+6.8%) |
| F411 | MLP, scalar | `-O3` | 13,464 | 14,304 (+6.2%) |
| F411 | MLP, SMLAD | `-O2` | 10,037 | 10,940 (+9.0%) |
| F411 | MLP, SMLAD | `-O3` | 9,664 | 10,373 (+7.3%) |
| F411 | KWS, scalar | `-O2` | 203,532 | 204,796 (+0.6%) |
| F411 | KWS, scalar | `-O3` | 178,691 | 180,564 (+1.0%) |
| F411 | KWS, SMLAD | `-O3` | 166,194 | 169,464 (+2.0%) |
| F411 | MLPerf Tiny KWS, SMLAD | `-O3` | 7,970,167 | 8,092,150 (+1.5%) |
| F411 | ResNet-8, scalar | `-O3` | 49,285,640 | 50,026,039 (+1.5%) |
| L031 | MLP | `-O2` | 33,010 | 35,198 (+6.6%) |
| L031 | MLP | `-O3` | 32,644 | 35,503 (+8.8%) |

The images also grow, by 1.2 to 2.5 KB for the bias check. The H753 was timed again later, [with both kinds of rounding](#double-and-single-rounding).

## Double and single rounding

tinymind can rescale int32 values with one rounding, as TFLite Micro does since 2026-12-16, or with two, which is still its default ([Rounding once or twice](architectures/int8-quantization.md#rounding-once-or-twice)). These are the same models built both ways, in cycles per inference, measured on 2026-12-31 with GCC. The outputs matched the host's for the same kind of rounding, hash for hash.

| Board | Model | Flags | Double (default) | Single |
|---|---|---|---:|---:|
| F411 | MLP, scalar | `-O3` | 14,304 | 14,586 (+2.0%) |
| F411 | MLP, SMLAD | `-O3` | 10,373 | 10,461 (+0.8%) |
| F411 | KWS, scalar | `-O3` | 180,564 | 189,481 (+4.9%) |
| F411 | KWS, SMLAD | `-O3` | 169,464 | 178,309 (+5.2%) |
| F411 | MLPerf Tiny KWS, scalar | `-O3` | 12,147,189 | 12,890,193 (+6.1%) |
| F411 | MLPerf Tiny KWS, SMLAD | `-O3` | 8,092,150 | 7,808,420 (−3.5%) |
| F411 | ResNet-8, scalar | `-O3` | 50,026,039 | 49,862,764 (−0.3%) |
| F411 | ResNet-8, SMLAD | `-O3` | 27,131,755 | 26,737,153 (−1.5%) |
| H753 | MLP, scalar | `-O3` | 7,749 | 7,840 (+1.2%) |
| H753 | MLP, SMLAD | `-O3` | 5,110 | 5,077 (−0.6%) |
| H753 | KWS, scalar | `-O3` | 114,938 | 118,513 (+3.1%) |
| H753 | KWS, SMLAD | `-O3` | 106,325 | 110,552 (+4.0%) |
| H753 | MLPerf Tiny KWS, scalar | `-O3` | 6,528,907 | 6,624,770 (+1.5%) |
| H753 | MLPerf Tiny KWS, SMLAD | `-O3` | 4,645,670 | 4,647,047 (0.0%) |
| H753 | ResNet-8, scalar | `-O3` | 27,153,151 | 26,991,838 (−0.6%) |
| H753 | ResNet-8, SMLAD | `-O3` | 16,729,004 | 17,003,647 (+1.6%) |
| L031 | MLP | `-O2` | 35,198 | 34,546 (−1.9%) |
| L031 | MLP | `-O3` | 35,503 | 35,122 (−1.1%) |
| L031 | KWS | `-O2` | 786,350 | 737,218 (−6.2%) |
| L031 | KWS | `-O3` | 713,074 | 664,319 (−6.8%) |

Neither kind is faster everywhere. On the Cortex-M0+, single rounding saves 1% to 7%, because one rounding takes fewer instructions there. On the Cortex-M4 and Cortex-M7 it lies between 3.5% faster and 6.1% slower, depending on the model and on whether SMLAD is on, so choose the kind that matches the TFLite Micro your model has to agree with, not the faster one. On the F411, the KWS model's extra cycles are all in its first layer, the 3x3 convolution over one input channel (109k cycles with double rounding, 121k with single); its other layers take the same time within 2%. The images' code and constants differ by less than 0.7 KB in the MLP and the KWS model. The default's images are byte for byte those from before the option existed.

`make ROUNDING=single` in `benchmarks/framework_comparison_f411` builds the tinymind images with single rounding.

## Setup

| | |
|---|---|
| Board | NUCLEO-F411RE: STM32F411RE, Cortex-M4F at 100 MHz, 3 flash wait states with the ART accelerator on |
| Compiler | arm-none-eabi-gcc 13.2.1, `-mcpu=cortex-m4 -mfloat-abi=hard -mfpu=fpv4-sp-d16` (Clang 18.1.3 [below](#tinymind-under-clang)) |
| Timing | DWT cycle counter; median of 33 warm inferences (spread under 0.1%) |
| tinymind | master @ #386, int8 layer family, with and without the `TINYMIND_ENABLE_SIMD_ARM_DSP` (SMLAD) backend |
| TFLM | tflite-micro @ `18811372` (2026-10-12), with CMSIS-NN kernels and with reference kernels |
| emlearn | 0.23.2 (`eml_net`, float32) |
| Converter | TensorFlow 2.21, post-training int8 quantization with default settings (per-channel weights) |

### Models

- **MLP 64 → 32 → 16 → 10** (ReLU), trained on the scikit-learn digits dataset and evaluated on 360 held-out samples. All three frameworks run it. The digits are scikit-learn's copy of the UCI [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) dataset (Alpaydin and Kaynak, 1998), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Keyword-spotting-style CNN** with the same shape as [`examples/kws_cortex_m_int8`](https://github.com/danmcleran/tinymind/tree/master/examples/kws_cortex_m_int8): 20×20×1 input → conv 3×3×8 → max-pool 2×2 → depthwise 3×3 → pointwise 8→16 → average-pool → dense 10. It uses random weights, so it measures speed and exactness, not accuracy. tinymind and TFLM only; emlearn has no convolution.

### Keeping it fair

1. Each network starts as **one float model**. TFLite quantizes it to int8.
2. The int8 weights, int32 biases and requantization multipliers/shifts are copied **unchanged** out of the `.tflite` file into tinymind's `QConv2DPerChannel`, `QDepthwiseConv2D`, `QPointwiseConv2DPerChannel` and pooling layers. Both runtimes therefore execute the same integer arithmetic.
3. On the board, the int8 outputs of every test sample are folded into a hash. **tinymind and TFLM (CMSIS-NN and reference kernels) produce identical hashes for both models at every optimization level.** The results are bit-exact, so accuracy is identical by construction. TFLM is built from commit `1881137` (2026-10-12), before it [switched its default to single rounding](https://github.com/tensorflow/tflite-micro/pull/3933), which changes some int8 outputs.
4. The optimization level is applied to every framework at once. tinymind and emlearn are compiled at `-O2` or `-O3`. TFLM is linked either against its default release build (kernels `-O2`, core `-Os`) or against a rebuild with every level forced to `-O3`.
5. **Code + weights** is the image size minus an empty-harness image, minus the embedded test data. **RAM** is `.data + .bss` plus peak stack, minus the same harness. The TFLM tensor arena is the smallest size `AllocateTensors()` accepts, found by bisecting on the board.
6. emlearn's final softmax is replaced with identity so that every backend returns logits. The predicted class is unchanged.

## Results

### MLP (digits, 360 test samples)

| Framework | Cycles `-O2` | Cycles `-O3` | Time `-O3` | Code + weights | RAM | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| tinymind int8 (scalar) | 14,347 | 13,464 | 135 µs | 6.9–9.4 KB | 164 B | 96.11% |
| **tinymind int8 (+SMLAD)** | **10,037** | **9,664** | **97 µs** | 5.8–7.7 KB | 188 B | 96.11% |
| TFLM int8 (CMSIS-NN) | 14,075 | 14,030 | 140 µs | 36.7–40.6 KB | 2,600 B | 96.11% |
| TFLM int8 (reference) | 32,084 | 31,411 | 314 µs | 25.7–29.6 KB | 2,152 B | 96.11% |
| TFLM float32 | 27,902 | 28,059 | 281 µs | 43.2–47.3 KB | 1,824 B | 96.11% |
| emlearn float32 | 40,527 | 40,529 | 405 µs | 14.4–14.7 KB | 892 B | 96.11% |

### KWS-style CNN

| Framework | Cycles `-O2` | Cycles `-O3` | Time `-O3` | Code + weights | RAM |
|---|---:|---:|---:|---:|---:|
| tinymind int8 (scalar) | 203,532 | 178,691 | 1.79 ms | 9.1–10.8 KB | 5,224 B |
| **tinymind int8 (+SMLAD)** | **191,119** | **166,194** | **1.66 ms** | 8.2–9.1 KB | 5,224 B |
| TFLM int8 (CMSIS-NN) | 573,396 | 576,368 | 5.76 ms | 84.5–91.6 KB | 6,288 B |
| TFLM int8 (reference) | 2,459,339 | 2,435,580 | 24.4 ms | 41.1–46.2 KB | 5,668 B |
| TFLM float32 | 2,136,067 | 2,159,717 | 21.6 ms | 84.3–91.6 KB | 15,128 B |

Code + weights ranges are `-O2` / `-O3`.

TFLM also spends 133k–163k cycles (1.3–1.6 ms) in `AllocateTensors()` once at boot. tinymind has no setup step, because its layers are `const` aggregates initialized at compile time.

### Per-layer cycles, KWS CNN

Each layer was timed separately, behind its own non-inlined call.

| Layer | tinymind +SMLAD `-O2` | tinymind +SMLAD `-O3` | TFLM CMSIS-NN `-O2` | TFLM CMSIS-NN `-O3` |
|---|---:|---:|---:|---:|
| conv 3×3, 1→8 | 129,768 | **109,321** | 434,553 | 435,387 |
| max-pool 2×2 | 10,157 | **10,156** | 35,807 | 36,383 |
| depthwise 3×3 | 20,666 | **20,660** | 39,208 | 40,909 |
| pointwise 8→16 | 29,879 | **27,485** | 53,212 | 53,863 |
| average-pool | **2,269** | 2,281 | 8,875 | 7,921 |
| dense 16→10 | 958 | **953** | 2,097 | 2,031 |

## What the numbers say

**tinymind with the SMLAD backend is faster than TFLM with CMSIS-NN on every layer, at both optimization levels.** On the MLP it is 31% faster (9.7k vs 14.0k cycles at `-O3`). On the CNN it is 71% faster at `-O3` (166k vs 576k, 3.5× the speed) and 67% faster at `-O2`. Code + weights are 6–11 KB against 37–92 KB (4–10× smaller), because there is no interpreter or flatbuffer parser, and no unused kernel variants get linked in.

**Without SMLAD,** tinymind's portable scalar build still runs the CNN 69% faster than TFLM with CMSIS-NN (179k vs 576k cycles at `-O3`), and since #388 the MLP 4% faster too (13.5k vs 14.0k), for 3.5 KB more code at `-O3`.

**Where the time goes now.** The single-channel 3×3 stem is still about two thirds of the CNN's time, at 25% of CMSIS-NN's cost for the same layer (109k vs 435k cycles) since [#389](https://github.com/danmcleran/tinymind/pull/389) computes four outputs per pass straight from the input rows, for about 2.8 KB more code.

**Build tinymind at `-O3`.** The MLP runs within 4% at either level with SMLAD and 7% without, and the CNN is 15% slower at `-O2` with SMLAD (191k vs 166k) and 14% without it (204k vs 179k). tinymind's kernels are templates compiled in your own translation unit, so the optimizer's choices are part of its performance; CMSIS-NN's kernels ship precompiled and barely move between levels.

**RAM is close on the CNN.** tinymind keeps every intermediate activation buffer static. TFLM's arena planner reuses buffers but carries interpreter state. Alternating between two buffers (2,592 B and 784 B instead of 4,432 B) would save about 1 KB.

**Among the float runtimes,** TFLM float32 is faster than emlearn on the MLP. emlearn has the smallest float footprint, and almost all of it is the weights themselves.

## MLPerf® Tiny reference models

The models above were built for this benchmark. To check the comparison on standard models, the F411 also runs three of the [MLPerf Tiny](https://github.com/mlcommons/tiny) reference int8 models, unmodified, with tinymind and with TFLM: keyword spotting (DS-CNN, 49×10 MFCC input, 12 classes), image classification (ResNet-8, 32×32×3 input, 10 classes) and, [below](#streaming-wake-word), streaming wake word.

{: .note }
**These are not MLPerf results.** They were not produced with the MLPerf Tiny benchmark runner or under its rules: there is no accuracy run on the benchmark datasets and no energy measurement, and MLCommons has not verified them. They compare two inference stacks on the same reference models and the same inputs, and should not be compared with published MLPerf Tiny scores. MLPerf® is a registered trademark of MLCommons Association in the United States and other countries; see [mlcommons.org](https://mlcommons.org).

How they were run:

- **Same arithmetic.** A generator reads each `.tflite` and rebuilds the graph from tinymind layers, using the model's own int8 weights and int32 biases and the requantizer multipliers TFLM derives from its scales. Every output of every image matched between tinymind and TFLM, with CMSIS-NN and with reference kernels, at `-O2` and `-O3`.
- **Inputs.** 8 seeded random int8 tensors per model, not dataset samples. This measures latency, memory and agreement; accuracy is a property of the reference models, and it is MLCommons' to report.
- **Not redistributed.** The models are Apache-2.0 (MLCommons). The repository has the generator, not the models: `make mlperf-models` downloads them at a pinned commit and checks their SHA-256.

`-O3`, 100 MHz. RAM is static RAM plus peak stack, and includes TFLM's tensor arena. Flash includes the weights.

| Model | Framework | Cycles | ms | Flash | RAM |
|---|---|---:|---:|---:|---:|
| Keyword spotting (DS-CNN) | **tinymind +SMLAD** | **7,970,167** | **79.7** | **53,416** | **17,268** |
| | tinymind scalar | 11,640,086 | 116.4 | 53,352 | 17,256 |
| | TFLM CMSIS-NN | 9,583,099 | 95.8 | 148,864 | 24,432 |
| | TFLM reference | 67,484,238 | 674.8 | 101,944 | 23,828 |
| Image classification (ResNet-8) | **tinymind +SMLAD** | **26,373,751** | **263.7** | **112,884** | **54,440** |
| | tinymind scalar | 49,285,640 | 492.9 | 111,388 | 54,384 |
| | TFLM CMSIS-NN | 37,372,049 | 373.7 | 191,212 | 56,608 |
| | TFLM reference | 191,555,451 | 1,915.6 | 155,412 | 55,396 |

Per-layer cycles for the image classification model, `-O3` (each layer timed separately):

| Layer | tinymind +SMLAD | TFLM CMSIS-NN |
|---|---:|---:|
| conv 3×3, 3→16 | 1,920,193 | 2,837,416 |
| conv 3×3, 16→16 (×2) | 5,020,704 | 6,984,937 |
| conv 3×3 stride 2, 16→32 | 2,545,177 | 3,171,053 |
| conv 3×3, 32→32 | 4,414,753 | 5,718,998 |
| conv 1×1 stride 2, 16→32 | 490,899 | 677,296 |
| conv 3×3 stride 2, 32→64 | 2,239,423 | 2,747,445 |
| conv 3×3, 64→64 | 4,222,239 | 5,213,962 |
| conv 1×1 stride 2, 32→64 | 450,110 | 533,502 |
| residual add (32×32×16) | 442,425 | 1,407,630 |
| residual add (16×16×32) | 213,055 | 702,260 |
| residual add (8×8×64) | 102,458 | 350,923 |

What these numbers say:

- **tinymind takes 16.8% fewer cycles than CMSIS-NN on keyword spotting and 29.4% fewer on image classification**, and fewer on every layer of both models at `-O2` and `-O3`. It needs 36% of TFLM's flash on keyword spotting and 59% on image classification, and less RAM on both (17.3 against 24.4 KB, and 54.4 against 56.6 KB).
- **The first run lost image classification by 16%.** Before this suite, tinymind's 3×3 convolutions over 16 to 64 channels computed one output at a time, and SAME padding needed a separate pass and a padded copy of each input. Three changes closed it, all bit-exact:
  - The convolutions now compute two filters by two output pixels per pass through an SMLAD kernel, so each load feeds two multiplies, as CMSIS-NN does. The kernel is a separate function on purpose: inlined into the layer, it competed with the surrounding loops for registers, and these layers' cost swung by 30% with unrelated code changes. The 1×1 convolutions over 32 or more channels use the same kernel.
  - Padding is folded into the convolution and depthwise layers (`PadTop` … `PadRight` template parameters). A ring of padded rows on the stack replaces the 12 KB and 18 KB padded copies that had put tinymind's RAM above TFLM's.
  - A new `QSoftmaxFixedPoint1D` reproduces the TFLite int8 softmax exactly, so a model that ends in a softmax can be checked against TFLM bit for bit.
- **The residual adds take a third of CMSIS-NN's cycles** since [#273](https://github.com/danmcleran/tinymind/pull/273). `QAdd` rescaled each input with a two-step rounding and a branch on the shift's sign; for TFLite ADD without a fused activation, each input is now one 64-bit rounding (an `SMLAL` and a shift), proved equal to the reference by CBMC, and the output uses the same single-rounding requantizer as the convolutions. The three adds dropped from 557k, 336k and 176k cycles to 442k, 213k and 102k, bit-exact.


### Streaming wake word

MLPerf Tiny v1.3 added a streaming wake word model: 40 log-mel energies per 32 ms frame, 30 frames per window, four depthwise-separable blocks along time and a three-class softmax. The reference firmware reruns the whole window every frame, about 826,000 multiply-adds. The benchmark rules allow keeping intermediate activations between frames instead, and the TFLite importer's `--streaming` mode generates exactly that: `step()` takes one new frame and keeps each layer's last frames in a 3,960-byte state, for about 46,000 multiply-adds per frame. Both `step()` and `forward()` come from the unmodified `.tflite` file with no hand-written code, and every image's outputs equal TFLM's.

`-O3`, 100 MHz, cycles per new 32 ms frame:

| Framework | Cycles | ms | Share of the frame | Flash | RAM |
|---|---:|---:|---:|---:|---:|
| **tinymind `step()` +SMLAD** | **164,422** | **1.6** | **5.1%** | **71,680** | **4,308** |
| tinymind `forward()` +SMLAD, whole window | 2,110,104 | 21.1 | 65.9% | 78,080 | 8,228 |
| TFLM CMSIS-NN, whole window | 2,917,973 | 29.2 | 91.2% | 165,920 | 17,984 |
| TFLM reference, whole window | 14,480,446 | 144.8 | 453% | 119,512 | 16,292 |

- **Streamed, tinymind takes 17.7 times fewer cycles per frame than TFLM with CMSIS-NN rerunning the window**, and a quarter of its RAM. The core is busy 5% of each frame instead of 91%.
- **Over the whole window, tinymind still takes 27.7% fewer cycles than CMSIS-NN.** That needed one fix: the code generator had emitted the 1×1 convolutions as general convolutions, 30% slower than CMSIS-NN; it now uses the pointwise kernels.
- **Single-pixel layers:** every layer of a step runs on one frame. A four-row SMLAD kernel for dense and single-pixel pointwise layers, and a separate path for a depthwise layer with one output pixel, took a step from 225k cycles to 170k. That depthwise path then subtracted the zero point from each input instead of reading every weight twice, and on the DSP extension handles four channels per tap from one word load, which took a step to 164k. The two 128-to-128 1×1 convolutions are 57% of it, at 2.8 cycles per multiply-add against 2.2 when they sweep 24 pixels.

Reproduce with `make mlperf-models`, then `make SUITE=mlperf LEVEL=O3 run`; full tables, `-O2` included, are in [`results/REPORT_mlperf.md`](https://github.com/danmcleran/tinymind/blob/master/benchmarks/framework_comparison_f411/results/REPORT_mlperf.md).

## Person detection with row-streamed execution

TFLite Micro's person detection model (a MobileNet v1 over 96×96 grey images) is mostly memory: its first layers' outputs are 18 to 36 KB each. The TFLite importer's `--row-stream` option runs those layers interleaved one output row at a time, keeping each tensor between them as a window of the rows its reader needs, so they never exist in full. `SUITE=person` runs the model under three arena plans, each from the unmodified `.tflite` file, and with TFLM. Every image's outputs equal TFLM's.

`-O3`, 100 MHz:

| Framework | Cycles | ms | Flash | RAM |
|---|---:|---:|---:|---:|
| tinymind +SMLAD, default arena plan | **22,175,144** | **224.8** | 287,776 | 65,672 |
| tinymind +SMLAD, overlap=all | 22,023,156 | 221.7 | 289,892 | 56,456 |
| **tinymind +SMLAD, row-streamed** | 24,969,016 | 251.8 | 309,112 | **28,008** |
| TFLM CMSIS-NN | 29,257,710 | 292.6 | 381,416 | 83,908 |

- **Row-streamed, tinymind needs a third of TFLM's RAM and still takes 13.9% fewer cycles** than TFLM with CMSIS-NN (14.6% at `-O2`). The planned arena falls from 55,296 to 17,664 bytes; RAM here also counts the 9,216-byte input buffer and the stack.
- **The price is time and flash:** 12.0% more cycles than the default plan at `-O3` (5.2% at `-O2`), all in the twelve streamed layers, which repeat their per-row set-up for every row, and 21 KB more flash at `-O3` for the band variants of each layer.

Reproduce with `make person-models`, then `make SUITE=person LEVEL=O3 run`; full tables, `-O2` and per layer, are in [`results/REPORT_person.md`](https://github.com/danmcleran/tinymind/blob/master/benchmarks/framework_comparison_f411/results/REPORT_person.md).

## EEGNet: motor imagery EEG

[`examples/tflite_eegnet_int8`]({{ site.baseurl }}/examples/tflite_eegnet_int8) classifies imagined movements from EEG with EEGNet and ELU. `SUITE=eeg` runs its two int8 models: the published layer order, which filters each electrode in time first, and the same network with the electrodes combined first. Every output equals TFLM's.

`-O3`, 100 MHz:

| Framework | Published order: cycles | ms | RAM | Electrodes first: cycles | ms | RAM |
|---|---:|---:|---:|---:|---:|---:|
| tinymind +SMLAD | **8,281,624** | **82.8** | 40,872 | **465,345** | **4.7** | **8,364** |
| tinymind scalar | 11,717,875 | 117.2 | 40,812 | 712,455 | 7.1 | 8,368 |
| TFLM CMSIS-NN | 23,690,328 | 236.9 | 41,856 | 2,253,851 | 22.5 | 18,640 |
| TFLM reference | 124,686,694 | 1,246.9 | 41,048 | 6,802,672 | 68.0 | 18,200 |

- **Electrodes first is 17.8 times faster in tinymind and needs a fifth of the RAM.** TFLM gains from it too: 10.5 times faster, in less than half the RAM. It is a change to the model, not to a framework.
- **With the electrodes first, tinymind takes 79.4% fewer cycles than TFLM with CMSIS-NN** (78.0% at `-O2`). The largest part of the difference is the 43-sample depthwise filter along time: 184,849 cycles against 1,202,461. tinymind lines the samples of a channel up in memory and sums four neighbouring windows at once; before it did, this layer took 1,305,262 cycles and the model 1,626,778.
- **ELU is the next largest.** `TFLiteConverter` leaves ELU in float, so TFLM spends 546,015 cycles on dequantize, ELU and quantize steps where tinymind's two tables take 12,282.
- **In the published order tinymind takes 65.0% fewer cycles**, nearly all of it in the first layer, which has one input channel: 7,355,540 cycles against 21,311,541.

Reproduce with `make SUITE=eeg LEVEL=O3 run`; full tables, `-O2` and per layer, are in [`results/REPORT_eeg.md`](https://github.com/danmcleran/tinymind/blob/master/benchmarks/framework_comparison_f411/results/REPORT_eeg.md).

## Heartbeat classifier

[`examples/tflite_ecg_int8`]({{ site.baseurl }}/examples/tflite_ecg_int8) sorts heartbeats into three classes with 720 bytes of weights. `SUITE=ecg` runs it on all three boards, and every output equals TFLM's. Cycles per beat, `-O3`:

| Board | tinymind scalar | tinymind +SMLAD | TFLM CMSIS-NN | TFLM reference |
|---|---:|---:|---:|---:|
| F411, Cortex-M4 at 100 MHz | 110,107 | **86,588** (0.87 ms) | 165,777 (1.66 ms) | 506,390 |
| H753, Cortex-M7 at 400 MHz | 63,997 | **53,962** (0.13 ms) | 106,867 (0.27 ms) | 322,480 |
| L031, Cortex-M0+ at 32 MHz | **292,703** (9.1 ms) | no SMLAD | does not fit | does not fit |

- **tinymind takes 47.8% fewer cycles than TFLM with CMSIS-NN on the F411** (39.2% at `-O2`) and 49.5% fewer on the H753 (40.9%). More than half of the difference on the F411 is in the four depthwise layers: 16,511 cycles against 60,563.
- **The first convolution is the largest layer and nearly the same in both**: 56,456 cycles against 65,329. It has two input channels and seven taps.
- **RAM on the F411 is 1,028 bytes against 8,528**, with the input and the stack. Code and weights take 18.5 KB against 130.8 KB.
- **TFLM does not fit the L031.** It would need 85,760 bytes of flash with its reference kernels at `-O2`, where the board has 32,768. tinymind needs 19,680.

Reproduce with `make SUITE=ecg LEVEL=O3 run` (add `BOARD=h753` or `BOARD=l031`); full tables, `-O2` and per layer, are in [`results/REPORT_ecg.md`](https://github.com/danmcleran/tinymind/blob/master/benchmarks/framework_comparison_f411/results/REPORT_ecg.md) and its `_h753_ecg` and `_l031_ecg` siblings.

## Cortex-M7: NUCLEO-H753ZI

The same images also run on a NUCLEO-H753ZI: a Cortex-M7 at 400 MHz with its caches on and data in its 128 KB tightly coupled RAM, the F411's RAM budget. Every output matches TFLM's. `-O3` cycles, tinymind with SMLAD against TFLM with CMSIS-NN:

| Model | tinymind | TFLM CMSIS-NN | tinymind fewer cycles |
|---|---:|---:|---:|
| MLP | 4,850 | 7,677 | 36.8% |
| MLPerf KWS DS-CNN | 4,567,546 | 5,506,628 | 17.1% |
| MLPerf IC ResNet-8 | 17,140,872 | 21,285,012 | 19.5% |
| MLPerf streaming wake word (whole window) | 1,280,122 | 1,631,439 | 21.5% |
| person_detect, row-streamed | 14,841,214 | 16,486,785 | 10.0% |

At `-O2` the keyword spotting DS-CNN is a tie (0.4% more cycles than CMSIS-NN); everything else is faster at both levels. Row streaming costs person_detect 8.2% at `-O3` on the M7 (12.0% on the F411). Reproduce with `make BOARD=h753 tflm-libs`, then `make BOARD=h753 [SUITE=mlperf|person] LEVEL=O3 run`; tables in [`results/REPORT_h753.md`](https://github.com/danmcleran/tinymind/blob/master/benchmarks/framework_comparison_f411/results/REPORT_h753.md) and its `_mlperf` and `_person` siblings.

## Cortex-M0+: NUCLEO-L031K6

The same harness, backends and models on the smallest class of part, plus one model that emlearn can also run in integer arithmetic.

| | |
|---|---|
| Board | NUCLEO-L031K6: STM32L031K6, Cortex-M0+ (ARMv6-M) at 32 MHz, 1 flash wait state with prefetch on; 32 KB flash, 8 KB SRAM; no FPU, no DSP extension, no hardware divide |
| Compiler | arm-none-eabi-gcc 13.2.1, `-mcpu=cortex-m0plus -mthumb -mfloat-abi=soft` |
| Timing | The M0+ has no DWT cycle counter: SysTick runs at the core clock over its full 24-bit range and its interrupt counts wraps, giving a free-running 32-bit cycle count (checked on the board against a 3-cycle busy loop and for monotonicity across ~110k wraps) |
| Test sets | The first 32 MLP and random-forest samples (360 do not fit in 32 KB of flash next to the code); all 8 KWS samples |
| tinymind | master @ #386, scalar int8 (ARMv6-M has no SMLAD) |

### MLP (digits, first 32 test samples)

| Framework | Cycles `-O2` | Cycles `-O3` | Time `-O3` | Code + weights | RAM | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **tinymind int8** | **33,010** | **32,644** | **1.02 ms** | 6.1–7.6 KB | 368 B | 96.88% |
| TFLM int8 (CMSIS-NN) | does not fit | does not fit | - | 39.2–43.4 KB | 1,872+ B | - |
| TFLM int8 (reference) | does not fit | does not fit | - | 33.9–38.3 KB | 1,776+ B | - |
| TFLM float32 | does not fit | does not fit | - | 45.7–50.0 KB | 1,392+ B | - |
| emlearn float32 (software float) | 712,272 | 707,113 | 22.1 ms | 18.7–19.0 KB | 972 B | 96.88% |

### KWS-style CNN

| Framework | Cycles `-O2` | Cycles `-O3` | Time `-O3` | Code + weights | RAM |
|---|---:|---:|---:|---:|---:|
| **tinymind int8** | **783,015** | **711,057** | **22.2 ms** | 7.7–8.1 KB | 5,588 B |
| TFLM int8 (CMSIS-NN) | does not fit | does not fit | - | 83.0–90.5 KB | 5,136+ B |
| TFLM int8 (reference) | does not fit | does not fit | - | 51.1–57.1 KB | 5,072+ B |
| TFLM float32 | does not fit | does not fit | - | 82.9–90.3 KB | 14,448+ B |

"Does not fit" sizes come from linking the same images against an unbounded memory map; their RAM is static RAM, tensor arena included, without stack, so it is a floor.

### Random forest (10 trees, depth 6, digits, first 32 test samples)

emlearn has no int8 MLP, so the MLP row above is int8 against software float. Trees are the model both libraries run in pure integer arithmetic: one scikit-learn `RandomForestClassifier` with majority voting, on integer features, emitted for each. Each backend's predictions match its own host reference on the board.

| Framework | Cycles `-O2` | Cycles `-O3` | Time `-O3` | Code + weights | RAM | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| tinymind int8, run-time walk (`QDecisionTree`) | 2,581 | 2,524 | 79 µs | 12.8–12.9 KB | 80 B | 96.88% |
| **tinymind int8, compile-time compact (`QStaticDecisionTree`, `QTreeCompactEval`)** | 1,705 | 1,649 | 52 µs | **3.0–3.1 KB** | **72 B** | 96.88% |
| tinymind int8, compile-time inline (`QStaticDecisionTree`, `QTreeInlineEval`) | 919 | 872 | 27 µs | 6.8–8.3 KB | 120 B | 96.88% |
| **tinymind uint8, compile-time inline (`QStaticDecisionTree`, `QTreeInlineEval`)** | **872** | 845 | 26 µs | 6.2–7.9 KB | 112 B | 96.88% |
| emlearn int16, inline (generated if/else) | 917 | **841** | 26 µs | 6.0–8.3 KB | 184 B | 96.88% |
| emlearn int16, loadable | 6,267 | 6,409 | 200 µs | 7.1–7.1 KB | 336 B | 96.88% |

A tree walk's length depends on the input, so the spread between fastest and slowest inference is 7–10% here (26% for emlearn's `loadable`), against under 0.1% for the networks.

### What the M0+ numbers say

**Only tinymind fits the networks.** TFLM's runtime plus the MLP alone needs 34–50 KB, more than the part's 32 KB of flash before the harness or a test input is added. tinymind runs the MLP in 7.6 KB and the CNN in 7.7 KB at `-O2`, bit-exact with the host and the F411 on a core that has no unaligned access.

**On the MLP, int8 against software float is 22×** (33.0k vs 712k cycles at `-O2`). That is not int8 against int8, since emlearn has no int8 MLP; it is what each library offers for this network on a part without an FPU.

**The random forest went from a 3× loss to a tie.** The first run walked the forest with `QDecisionTree`: about 20 Thumb-1 instructions per node and a full 12-byte node per leaf, against emlearn's generated load, compare-immediate and branch. [`QStaticDecisionTree`]({{ site.baseurl }}/architectures/decision-trees#compile-time-models) (#223) generates that same code from the same node pool at compile time, so the pool is not stored at all. It is 2.9× faster than the walk in about half its size. With `uint8_t` features, which load with Thumb-1's immediate-offset `LDRB` instead of a register-offset `LDRSB`, it beats emlearn at `-O2` (872 vs 917 cycles), is within 0.5% at `-O3` (845 vs 841), is smaller at `-O3` (7.9 vs 8.3 KB) and uses less RAM (112 vs 184 B). When flash matters more than cycles, the compact policy packs the same pool at compile time into 4-byte decision nodes in pre-order and a deduplicated int8 leaf table: the whole forest is 3.0 KB, half of emlearn's smallest and a quarter of the walk, at 1.5× the walk's speed and about half of inline's. Against emlearn's data-driven `loadable` method it is 3.7–3.9× faster in 42% of the flash. The model is also checked when it compiles: a split on a feature the input does not have, or a child index outside the pool, is a build error instead of an out-of-bounds read.

**The MLP is 7–9% faster than in the previous measurement, after first being 36% slower.** Re-measured at `6a8b522`, it took 48.6k cycles at `-O2` against 35.6k before. Building each library change since then on the board placed the jump at [#230](https://github.com/danmcleran/tinymind/pull/230), which grew `Requantizer::apply`'s saturating path (scale ratios of 0.25 and up, which the MLP never takes). The dense layers call `apply` once per output, so that path's code sat in the output loop, and on Thumb-1, whose instructions mostly reach eight registers, GCC at `-O2` spilled the dot product beside it. [#275](https://github.com/danmcleran/tinymind/pull/275) checks once per layer whether every requantizer takes the one-rounding path and then runs a copy of the loop without the saturating code, for GCC on Thumb-1 only: 33.0k cycles at `-O2` and 32.6k at `-O3`, against 35.6k and 36.0k before #230, bit-exact, for 0.9 KB more flash at `-O2`.

**M0+ against M4F.** At `-O3` the MLP takes 2.4× the cycles of the F411's scalar build and the CNN 4.0×; since #388 the F411's dense layers sum four weight rows per input read, and since #389 its single-channel stem computes four outputs per pass, both of which the Cortex-M0+ build leaves out. Requantization's 64-bit multiply becomes a library call (`__aeabi_lmul`) on ARMv6-M, and the 3×3 stem is 67% of the CNN, so those are where M0+ tuning would start.

## Newer workloads: int4, 16x8, log-mel and anomaly scores

[`benchmarks/tier1_onboard`](https://github.com/danmcleran/tinymind/tree/master/benchmarks/tier1_onboard) times what [#295](https://github.com/danmcleran/tinymind/pull/295) to [#300](https://github.com/danmcleran/tinymind/pull/300) added (with the later 16x8 and int4 speed-ups), tinymind against itself, on the same three boards at `-O3`. Every output matched the host's bit for bit. Cycles per call:

| | NUCLEO-F411RE, scalar | NUCLEO-F411RE, Arm DSP | NUCLEO-L031K6 | NUCLEO-H753ZI, scalar | NUCLEO-H753ZI, Arm DSP |
|---|---:|---:|---:|---:|---:|
| Digits CNN ([`onnx_digits_int8`]({{ site.baseurl }}/examples/onnx_digits_int8)), int8 | 233,161 | 162,063 | 745,360 | 130,357 | 99,395 |
| Same, every weight layer on packed int4 weights | 241,842 | 167,748 | 778,395 | 142,328 | 104,724 |
| Same, every weight layer on 3-bit palettized weights | 247,949 | 179,224 | 817,039 | 147,226 | 114,026 |
| Same int8 model, every trained value bound from a weight blob | 245,498 | 172,803 | 814,970 | 136,212 | 103,149 |
| Same, int16 activations (16x8) | 246,343 | 202,690 | 673,564 | 147,345 | 108,384 |
| Log-mel frame, 256 samples, 32 bands | 39,086 | 39,086 | 131,239 | 22,968 | 22,968 |
| k-means anomaly score, 32 features x 8 clusters | 3,559 | 3,559 | 23,570 | 2,026 | 2,026 |
| k-means learning step | 2,930 | 2,930 | 25,550 | 2,058 | 2,058 |

int4 halves the weights; it is 3.5% slower than int8 with the DSP backend, whose int8 dense layer now runs a four-row SMLAD kernel, 4.4% slower on the Cortex-M0+ and 3.7% slower on the Cortex-M4 with scalar kernels; its convolutions unpack their weights onto the stack, which costs 672 to 704 bytes of stack. 3-bit palettized weights take the same bytes as int4 with no retraining; decoding them costs 6.3% with scalar kernels, 10.6% with the DSP backend and 9.6% on the Cortex-M0+, almost all of it in the dense layer. Binding the int8 model from a 4,316-byte weight blob, for updates without a rebuild, takes 0.7 ms on the Cortex-M4 and 3.4 ms on the Cortex-M0+, and the bound model runs 5.2% to 9.3% slower than the `constexpr` one, measured against an int8 image built the same way (233,367, 162,530 and 745,360 cycles). 16x8 is 5.7% slower than scalar int8 on the Cortex-M4, 10% faster on the Cortex-M0+, and 25% slower than int8 with the DSP backend, where both use SMLAD but each 16x8 load carries half as many activations. A log-mel frame plus a k-means score takes 4.8 ms on the Cortex-M0+ at 32 MHz, 6% of an 80 ms frame at 3.2 kHz. The Cortex-M7 takes 1.6 to 1.9 times fewer cycles than the Cortex-M4 on the digits models, at four times the clock, and 1.4 to 1.8 times fewer on the audio and anomaly workloads. The DSP backend gains less on it (1.3 times for int8, against 1.4 on the Cortex-M4) because the dual-issue core runs the scalar kernels faster, and 16x8 costs only 9% more than int8 with SMLAD. Per-layer cycles, `-O2` figures and stack use are in the [bench README](https://github.com/danmcleran/tinymind/tree/master/benchmarks/tier1_onboard).

## tinymind under Clang

Every table above is GCC. `make TOOLCHAIN=clang` rebuilds the tinymind images with Clang 18.1.3 instead (TFLM and emlearn stay on GCC), linked against the same newlib and startup code, and every one of them is bit-exact with the GCC build on both boards.

Two settings matter. **`-munaligned-access`**: Clang's bare-metal Arm target assumes strict alignment unless told otherwise, so without it every 32-bit load in the SMLAD backend becomes four byte loads, and the MLP with SMLAD took 23,098 cycles, slower than Clang's own scalar build (22,054). The bench's `clang-arm-cxx` passes it on every core that has unaligned access; the Cortex-M0+ does not. **`-fshort-enums`**: GCC's `arm-none-eabi` target uses short enums and newlib is built that way, so a Clang object without it does not match the C library's ABI.

`-O3`, cycles:

| Board | Model | GCC 13.2.1 | Clang 18.1.3 | Clang vs GCC |
|---|---|---:|---:|---:|
| F411 | MLP, scalar | 13,464 | 17,920 | +33.1% |
| | MLP, +SMLAD | 9,664 | 11,862 | +22.7% |
| | KWS CNN, scalar | 178,691 | 195,764 | +9.6% |
| | KWS CNN, +SMLAD | 166,194 | 184,178 | +10.8% |
| | MLPerf keyword spotting, +SMLAD | 7,970,167 | 10,300,329 | +29.2% |
| | MLPerf image classification, +SMLAD | 26,373,751 | 38,141,984 | +44.6% |
| | MLPerf streaming wake word, `step()` +SMLAD | 164,422 | 218,916 | +33.1% |
| L031 | MLP | 32,644 | 39,339 | +20.5% |
| | KWS CNN | 711,057 | 765,472 | +7.7% |
| | Random forest, compile-time inline (uint8) | 845 | 930 | +10.1% |
| | Random forest, run-time walk | 2,524 | 2,310 | −8.5% |

**Build tinymind with GCC where you can.** Clang is slower on every network, by 8–45%, and most on the SMLAD builds. Built with Clang, tinymind no longer beats TFLM with CMSIS-NN (built with GCC) on the MLPerf models: 10.3M against 9.6M cycles on keyword spotting and 38.1M against 37.4M on image classification. It still beats it on the two models built for this benchmark (11.9k against 14.0k on the MLP, 184k against 576k on the CNN), and streamed on the wake word model (219k against 2.92M per frame). The main gaps are not yet explained; one visible difference is that Clang calls `Requantizer::apply` out of line where GCC inlines it. The Cortex-M0+ fix in #275 is not applied under Clang, which ran the MLP 7–18% slower with it.

## On an x86 host

The same int8 MLP and KWS CNN also run on the build host: `make host-bench` times tinymind per x86 SIMD backend, and `make host-bench-tflm` times TFLM's x86 Linux library with its reference kernels and with CMSIS-NN, whose portable C paths are what run on x86. Both reproduce the same output hashes, so they are bit-exact on x86 as on the boards. i7-11850H, g++ 13.3, `-O3`, ns per inference:

| Build | MLP | KWS CNN |
|---|---:|---:|
| tinymind scalar | 350 | 12,699 |
| **tinymind AVX2** | 309 | **3,949** |
| tinymind AVX-512 VNNI | **228** | 3,957 |
| TFLM CMSIS-NN (portable C) | 870 | 30,285 |
| TFLM reference | 1,094 | 89,990 |

- **On the CNN, tinymind's AVX2 build takes 7.7 times fewer ns than TFLM with CMSIS-NN,** and 22.8 times fewer than TFLM's reference kernels; the scalar build takes 2.4 and 7.1 times fewer. TFLM has no x86 vector kernels, so the vector rows compare against portable C. The CNN is mostly a 3×3 single-channel stem whose nine-tap dot products are too short for a vector dot product; since #390 the AVX2 build computes eight filters per vector instead, which makes the whole CNN 3.2 times faster than the scalar build.
- **On the MLP, the gap is 2.5 times scalar to CMSIS-NN.** The model is under 0.4 µs of work for tinymind, so TFLM's fixed cost per `Invoke()` may be a large part of its time; the harness does not separate it. `-O2` rows and the per-layer split are in [the bench README](https://github.com/danmcleran/tinymind/tree/master/benchmarks/framework_comparison_f411#x86-host-timing).

## What changed since the first run

The first runs (tinymind before #192) exposed four weak spots. All four are fixed, along with five follow-ups. Every int8 output hash is unchanged, so every fix is bit-exact.

| tinymind | First run | Now |
|---|---:|---:|
| MLP +SMLAD `-O2` | 24,591 | 10,037 |
| MLP +SMLAD `-O3` | 12,278 | 9,664 |
| MLP scalar `-O3` | 33,154 | 13,464 |
| CNN +SMLAD `-O2` | 831,570 | 191,119 |
| CNN +SMLAD `-O3` | 422,449 | 166,194 |
| CNN scalar `-O3` | 445,579 | 178,691 |

- **[#192](https://github.com/danmcleran/tinymind/pull/192), SMLAD inner loop.** At `-O2` the int8 dot product stayed rolled inside each layer's output loop, where the requantizer's hoisted constants left it about three scratch registers. In the disassembly it issued 2 SMLADs per iteration, stored each loaded word to the stack and read it back, and reloaded its loop bound from memory on every pass. How badly depended on unrelated surrounding code: with identical kernels the MLP measured anywhere from 14.5k to 24.6k cycles. The loop is now unrolled with a pragma (so `-O2` compiles it like `-O3`), and the input zero point is folded into `SXTAB16`, the way CMSIS-NN does it.
- **[#195](https://github.com/danmcleran/tinymind/pull/195), convolution windows.** The conv layers called the dot product once per kernel tap, so the single-channel 3×3 stem ran nine length-1 dot products per output, none of them long enough to use SMLAD. Each output pixel's kernel window is now gathered into a small contiguous patch once (up to 64 bytes; larger windows run one dot product per kernel row instead) and reused by every filter.
- **[#198](https://github.com/danmcleran/tinymind/pull/198), depthwise and pointwise loops.** Both computed one output at a time, so every output re-fetched its filter's weights and requantizer. Pointwise now runs filter-outer, and depthwise runs channel-outer with the input zero point folded into the bias once per channel (`Σw·(x−zp) = Σw·x − zp·Σw`). Depthwise went from 58k to 31k cycles and pointwise from 67k to 44k, both now ahead of CMSIS-NN.
- **[#199](https://github.com/danmcleran/tinymind/pull/199), scalar dot product.** The portable scalar dot product got the same unroll hint as the SMLAD loop: the scalar MLP dropped from 31k–33k to 21.5k cycles.
- **[#202](https://github.com/danmcleran/tinymind/pull/202), convolution tiles.** After #195 the stem still reloaded every filter's weights, bias and requantizer at every output pixel. The patch path now gathers a tile of windows (up to `TINYMIND_CONV_TILE_MAX_BYTES`, 256 bytes by default, which is a whole output row for this stem) and sweeps it one filter at a time. The stem dropped from 260k to 177k cycles at `-O3`, for about 0.2 KB more peak stack.
- **[#204](https://github.com/danmcleran/tinymind/pull/204), pooling loops.** At `-O2` the pooling window loops stayed rolled. With the same unroll hints as the conv kernels, max-pool went from 14.5k to 10.2k cycles and the average pool from 7.2k to 2.3k, level with `-O3`.
- **[#208](https://github.com/danmcleran/tinymind/pull/208), requantization.** Every int8 output rounded twice, gemmlowp style: a rounding high multiply, then a rounding shift with a mask, threshold and compare. In the stem that was about 30 instructions per output, with seven constants spilled to the stack. For a multiplier ≥ 0 and a right shift of at least 2, which covers every layer here, the two roundings combine exactly into one 64-bit rounding: an `SMLAL` and an `ASR` on the M4, with a bit-identical result. The stem dropped from 177k to 158k cycles at `-O3`, depthwise from 31k to 23k and pointwise from 44k to 39k. The MLP dropped from 11.2k to 10.2k.
- **[#210](https://github.com/danmcleran/tinymind/pull/210), stem registers.** The stem's output loop still reloaded state on every output. An int8 output store may alias the int8 weight array, so the compiler re-read the filter's weights after each store; the scalar build re-read all nine. And the requantizer kept six values live, which spilled to the stack. The filter's weights are now copied into a local array, which a store cannot alias, and the requantizer is decoded once per filter: the zero point goes into the rounding constant, and the clamp to the int8 range is a single `SSAT`. Layers with a fused activation clamp keep the general path. The stem dropped from 158k to 128k cycles at `-O3` and from 190k to 132k at `-O2`.
- **[#211](https://github.com/danmcleran/tinymind/pull/211), pointwise and depthwise registers.** The same two fixes applied to the other conv kernels. Pointwise dropped from 39k to 26k cycles at `-O3` (41k to 23k at `-O2`) and depthwise from 23k to 21k.
- **[#388](https://github.com/danmcleran/tinymind/pull/388), scalar dense layers.** Without a SIMD backend, a dense layer read each input once per output row. It now reads it once for four rows, so each input costs one load and one subtraction for four products: the scalar MLP dropped from 21.0k to 13.5k cycles at `-O3`, for 3.5 KB more code.
- **[#389](https://github.com/danmcleran/tinymind/pull/389), single-channel stem.** The stem gathered each output's 3×3 window into a buffer before its dot product. It now keeps each filter's nine weights in a local array with the zero point folded into the bias, and computes four adjacent outputs per pass straight from the input rows, with the taps unrolled. It runs in scalar builds and with the Arm DSP backend, since SMLAD gains nothing on nine taps. The stem dropped from 151k to 109k cycles scalar and from 126k to 109k with SMLAD at `-O3`, for about 2.8 KB more code.
- **[#390](https://github.com/danmcleran/tinymind/pull/390), x86 stem.** The stem's nine-tap dot products were too short for the x86 vector backends, so their builds gathered each window and ran it through the scalar code, and at `-O3` the AVX2 build took 7.4% more time than the scalar build on the CNN. With AVX2 the stem now computes eight filters per vector: each output pixel is one vector of eight int32 sums, built two taps at a time with `_mm256_madd_epi16` from input pairs widened once per output row, and the eight sums are requantized together, bit-exact with the scalar requantizer and each filter's clamp, then written with one store. At `-O3` on the x86 host the stem dropped from 10.5k to 1.1k ns and the CNN from 13.5k to 3.9k. The Cortex-M code is unchanged.

## Integration notes

- **emlearn:** `pip install emlearn`, convert a scikit-learn model, include one header. Integration takes minutes. It covers MLPs and tree ensembles in float.
- **TFLM:** clone and build with `make` (the build downloads CMSIS, CMSIS-NN and flatbuffers). Model conversion needs a full TensorFlow install. Details that cost time in this exercise:
  - `arena_used_bytes()` reported 100–300 B less than the minimum arena `AllocateTensors()` accepts.
  - The per-operator profiler is compiled out of release builds, so a separate `release_with_logs` library is needed to profile.
  - A Keras `Flatten` with a dynamic batch dimension adds shape-computation operators unless the model is built with `batch_size=1`.
- **tinymind:** header-only, with nothing to build or link. The first models here predate its `.tflite` importer: the bridges that copied their int8 parameters into tinymind layers (`gen/make_models.py`, and `gen/make_mlperf.py` for the MLPerf Tiny KWS and ResNet-8 models) were written for this benchmark. The streaming wake word, person detection and EEGNet models come from that importer. tinymind ships [TFLite, PyTorch, ONNX and tree-ensemble importers](https://github.com/danmcleran/tinymind/tree/master/apps); the tree importer covers scikit-learn, XGBoost and LightGBM.

## Reproduce it

Everything is in [`benchmarks/framework_comparison_f411`](https://github.com/danmcleran/tinymind/tree/master/benchmarks/framework_comparison_f411): bare-metal board support, a timing harness, one backend per framework, the model generator, and the raw results behind these tables. With `arm-none-eabi-gcc`, `openocd` and a NUCLEO-F411RE attached:

```
cd benchmarks/framework_comparison_f411
make deps            # Python venv + TFLM clone at the pinned revision + TFLM libraries
make host-check      # tinymind int8 outputs reproduce the expected hashes
make LEVEL=O3 run    # build, flash and capture every image
```

For the MLPerf Tiny reference models, `make mlperf-models` downloads them and `make SUITE=mlperf LEVEL=O3 run` writes `results/raw_mlperf_O3.txt`. For person detection, `make person-models` generates its headers from the TFLM tree and `make SUITE=person LEVEL=O3 run` writes `results/raw_person_O3.txt`.

On a NUCLEO-L031K6, `make BOARD=l031 LEVEL=O3 run` builds and runs the Cortex-M0+ images (`results/raw_l031_O3.txt`), and `make BOARD=l031 fit` reports what the images that do not fit would need.

Adding `TOOLCHAIN=clang` to any of these runs builds the tinymind images with Clang and writes `results/raw_*_clang.txt`.

The generated model headers are committed, so the firmware builds without TensorFlow; `make deps` is only needed for the TFLM and emlearn images.

## A note on host references

TensorFlow's pip `tf.lite.Interpreter` differs from all three on-device int8 paths by ±1 LSB on 35 of 3,600 MLP outputs: its fully-connected kernel rounds once where TFLM, CMSIS-NN and tinymind round twice. If you validate an MCU int8 pipeline against the desktop interpreter, expect occasional last-bit differences that are not bugs.
