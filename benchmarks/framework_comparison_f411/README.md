# Framework comparison on NUCLEO-F411RE: tinymind vs TFLM vs emlearn

On-target benchmark of tinymind against TensorFlow Lite for Microcontrollers (TFLM, now LiteRT for
Microcontrollers) with CMSIS-NN and with reference kernels, and against emlearn. The board is a
NUCLEO-F411RE: STM32F411RE, Cortex-M4F at 100 MHz, 3 flash wait states with the ART accelerator on.
The toolchain is arm-none-eabi-gcc 13.2.1 with the hard-float ABI. Cycles come from the DWT cycle
counter, as the median of 33 warm inferences (spread < 0.1%).

Write-up: https://danmcleran.github.io/tinymind/benchmarks.html

Versions: tinymind (this repo; results below at `6a8b522`, tinymind figures re-measured at #386 and #388) · TFLM @ `18811372` (2026-10-12) with its pinned CMSIS-NN ·
emlearn 0.23.2 · TensorFlow 2.21 (converter only) · scikit-learn 1.9.1.

v29.0 added checks to every int8 weight layer that make the small MLP 6% to 9% slower and the CNNs up to
2%. The tables below are from before them; the new timings are at the top of the write-up.

`ROUNDING=single` builds the tinymind images with `TINYMIND_SINGLE_ROUNDING=1` (`make ROUNDING=single
LEVEL=O3 run`, any board and suite) in build directories and results files of their own. The cycles of
both kinds are in the write-up, under "Double and single rounding".

A second board, a Cortex-M0+ NUCLEO-L031K6 with 32 KB of flash, runs the same comparison; see
[Cortex-M0+: NUCLEO-L031K6](#cortex-m0-nucleo-l031k6). A third, a Cortex-M7 NUCLEO-H753ZI, runs every
F411 suite; see [Cortex-M7: NUCLEO-H753ZI](#cortex-m7-nucleo-h753zi).

This folder lives outside `examples/` on purpose. The top-level build and `check-clang-examples` build
every Makefile under `examples/` with the host compiler, and this one targets Arm only. CI does not build
it.

## Method

* One float model per network is the source of truth (`gen/make_models.py`). The MLP is trained on
  scikit-learn digits. The KWS CNN has random weights, so it measures speed and exactness only.
* The digits data is scikit-learn's copy of the UCI "Optical Recognition of Handwritten Digits" dataset
  (E. Alpaydin and C. Kaynak, 1998, https://doi.org/10.24432/C50P49), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `gen/out/mlp_data.h` and `gen/out/rf_data.h`
  contain 360 of its samples with their labels, as raw pixels, scaled floats or int8, and carry the same credit.
* TFLite post-training int8 quantization with TF 2.21 defaults: per-channel weights for both conv and dense.
* The **same int8 weights, biases and requantizer multipliers** are lifted out of the `.tflite` file and
  emitted as tinymind `QConv2DPerChannel` / `QDepthwiseConv2D` / `QPointwiseConv2DPerChannel` / pool layers
  (`gen/out/*_tinymind.hpp`). These are `const` aggregates in flash, so there is no setup step. Both
  runtimes run identical integer math, so their int8 outputs must hash-match on the board. They do, for
  every sample in every build. `make host-check` reproduces the expected hashes on the host.
* emlearn gets the same scikit-learn float MLP (it has no int8 MLP). Its final softmax is patched to identity at build time so
  that every backend returns logits; the argmax is unchanged.
* `LEVEL=O2|O3` sets the optimization level for every framework together. tinymind and emlearn translation
  units get `-O2`/`-O3`. TFLM links its own default release build (kernels `-O2`, core `-Os`) or a rebuild
  with every level forced to `-O3`.
* `flash` = image − empty-harness image − embedded test-set bytes, i.e. runtime code + weights.
  `RAM` = (.data + .bss − baseline) + (peak stack − baseline). TFLM tensor arenas are the minimum
  `AllocateTensors()` accepts, bisected on the board (`make probe`).
* `gen/out/` is committed: the generator is deterministic (re-running it reproduces every file byte for
  byte), and committing the output means the firmware builds without TensorFlow.

## Results

The tables below come from `results/raw_O2.txt` and `results/raw_O3.txt`, measured 2026-11-12 at tinymind
`6a8b522` (after #192, #195, #198, #199, #202, #204, #208, #210 and #211; see finding 3 for what changed since
the first run). The tinymind figures were re-measured 2026-12-13 at #386 and 2026-12-14 at #388.

## MLP 64-32-16-10, sklearn digits (360 test samples)

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | acc | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 14,347 | 13,464 | 135 | 6,948 / 9,352 | 164 | 96.11% | yes |
| tinymind int8 (+SMLAD) | 10,037 | 9,664 | 97 | 5,780 / 7,676 | 188 | 96.11% | yes |
| TFLM int8 (CMSIS-NN) | 14,075 | 14,030 | 140 | 36,736 / 40,624 | 2,600 | 96.11% | yes |
| TFLM int8 (reference) | 32,084 | 31,411 | 314 | 25,664 / 29,552 | 2,152 | 96.11% | yes |
| TFLM float32 | 27,902 | 28,059 | 281 | 43,228 / 47,276 | 1,824 | 96.11% | n/a (float) |
| emlearn float32 | 40,527 | 40,529 | 405 | 14,392 / 14,736 | 892 | 96.11% | n/a (float) |

### Per-layer cycles (mlp, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| fc0 | 10,610 | 9,946 | 7,288 | 6,846 | 8,592 | 8,556 |
| fc1 | 3,153 | 2,824 | 2,237 | 1,985 | 3,421 | 3,384 |
| fc2 | 1,518 | 1,060 | 958 | 965 | 2,076 | 2,039 |

## KWS CNN 20x20x1 -> conv3x3x8 -> maxpool -> dw3x3 -> pw16 -> avgpool -> fc10

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 203,532 | 178,691 | 1,787 | 9,120 / 10,808 | 5,224 | yes |
| tinymind int8 (+SMLAD) | 191,119 | 166,194 | 1,662 | 8,248 / 9,080 | 5,224 | yes |
| TFLM int8 (CMSIS-NN) | 573,396 | 576,368 | 5,764 | 84,488 / 91,640 | 6,288 | yes |
| TFLM int8 (reference) | 2,459,339 | 2,435,580 | 24,356 | 41,088 / 46,192 | 5,668 | yes |
| TFLM float32 | 2,136,067 | 2,159,717 | 21,597 | 84,324 / 91,604 | 15,128 | n/a (float) |

### Per-layer cycles (kws, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| conv3x3 | 129,708 | 109,339 | 129,768 | 109,321 | 434,553 | 435,387 |
| maxpool | 10,162 | 10,157 | 10,157 | 10,156 | 35,807 | 36,383 |
| dwconv3x3 | 20,666 | 20,668 | 20,666 | 20,660 | 39,208 | 40,909 |
| pwconv | 40,744 | 35,710 | 29,879 | 27,485 | 53,212 | 53,863 |
| avgpool | 2,267 | 2,281 | 2,269 | 2,281 | 8,875 | 7,921 |
| fc | 1,511 | 1,057 | 958 | 953 | 2,097 | 2,031 |


TFLM setup (`AllocateTensors`) costs 133k–163k cycles (1.3–1.6 ms) once at boot. tinymind has no setup step.

## Findings

1. **Bit-exact.** tinymind and TFLM (both CMSIS-NN and reference kernels) produce identical int8 outputs on
   the board, so accuracy is identical (96.11%). The pip TFLite *host* interpreter differs by ±1 LSB on
   35/3600 MLP outputs: its fully-connected kernel uses single rounding, while TFLM, CMSIS-NN and tinymind
   use double rounding. (TFLM rounds once by default since 2026-12-16; the Makefile's `TFLM_REV` is older.)
2. **tinymind+SMLAD is faster than TFLM+CMSIS-NN on every layer, at both levels:** MLP 9.7k vs 14.0k cycles
   at `-O3` (−31%); KWS 166k vs 576k at `-O3` (−71%) and 191k vs 573k at `-O2` (−67%). The portable scalar
   build still takes 69% fewer cycles than CMSIS-NN on KWS (179k), and on the MLP it (13.5k) takes 4% fewer
   too (#388). The MLP is within 4% across `-O2`/`-O3` with SMLAD and 7% without; the KWS model is 14–15%
   slower at `-O2`, with and without SMLAD. Use `-O3`.
3. **What changed since the first run** (all bit-exact, hashes unchanged): MLP+SMLAD `-O2` 24,591 → 10,037,
   MLP scalar `-O3` 33,154 → 13,464, KWS+SMLAD `-O2` 831,570 → 191,119, KWS+SMLAD `-O3` 422,449 → 166,194.
   - #192: the SMLAD inner loop stayed rolled at `-O2` inside each layer's output loop and spilled to the
     stack (2 SMLADs per iteration; the MLP measured 14.5k–24.6k cycles across builds with identical
     kernels). Now pragma-unrolled, with the zero point folded into `SXTAB16`.
   - #195: conv called the dot product once per kernel tap (nine length-1 dots per output for the Cin=1
     stem). Each pixel's kernel window is now gathered once (≤ 64 B; larger windows run one dot per
     kernel row) and reused by every filter.
   - #198: pointwise now runs filter-outer (weights, bias and requantizer stay in locals across pixels;
     single-pixel/dense layers keep the per-output form), and depthwise runs channel-outer with the zero
     point folded into the bias. Depthwise 58k → 31k, pointwise 67k → 44k at `-O3`.
   - #199: the portable scalar dot product got the same unroll hint (scalar MLP 31k–33k → 21.5k).
   - #202: the conv patch path gathers a whole tile of windows (up to `TINYMIND_CONV_TILE_MAX_BYTES`,
     default 256 B; a whole output row for this stem) and sweeps it filter-outer, so each filter's
     weights, bias and requantizer are loaded once per tile instead of once per pixel. Stem 260k → 177k
     at `-O3`, for about 0.2 KB more peak stack.
   - #204: the pooling window loops got the same unroll hint. At `-O2`, max-pool 14.5k → 10.2k and the
     global average pool 7.2k → 2.3k, now level with `-O3`.
   - #208: `Requantizer::apply` fuses gemmlowp's two roundings (rounding high multiply, then rounding
     shift) into one exact 64-bit rounding when multiplier ≥ 0 and shift ≥ 2 (every layer here): an
     `SMLAL` and an `ASR` on the M4 instead of about 30 instructions with seven stack reloads. Stem 177k →
     158k, depthwise 31k → 23k, pointwise 44k → 39k at `-O3`; MLP 11.2k → 10.2k.
   - #210: the stem's output loop reloaded the filter's weights after every int8 output store (the
     store may alias the weights) and spilled six requantizer values. Weights now go in a local, and
     `detail::FastRequantizer` decodes the requantizer once per filter (zero point folded into the
     rounding constant, clamp as one `SSAT`; fused-activation clamps keep the general path). Stem
     158k → 128k at `-O3`, 190k → 132k at `-O2`.
   - #211: the same two fixes for pointwise and depthwise. Pointwise 39k → 26k at `-O3` (41k → 23k at
     `-O2`), depthwise 23k → 21k.
   - #386: in a build with no SIMD backend, the conv patch path folds the zero point into each filter's
     bias once, so every tap is a multiply-accumulate without a subtraction. Scalar stem 184k → 151k at
     `-O3` (188k → 167k at `-O2`), scalar KWS 255k → 236k. The fold applies only to windows of up to 16
     taps: on the MLPerf models' 27- and 40-tap stems it made the layer slower. The SMLAD images' code is
     unchanged.
   - #388: without a SIMD backend, dense layers (and single-pixel pointwise layers) sum four weight rows
     per input read, and pointwise layers of up to 16 channels fold the zero point into the bias. Scalar
     MLP 21.0k → 13.5k at `-O3` (20.6k → 14.3k at `-O2`), for 3.5 KB more code at `-O3` (1.1 KB at
     `-O2`); scalar pointwise 41.8k → 35.7k. The SMLAD images' code is unchanged.
   - #389: single-channel convolutions of up to 16 taps no longer gather windows. Each filter's weights
     go in a local array with the zero point folded into the bias, and the kernel computes four adjacent
     outputs per pass straight from the input rows, the taps fully unrolled; a padded layer first copies
     the band of rows it reads, with the zero point in the border. It runs in scalar builds and with the
     Arm DSP backend (SMLAD gains nothing on a 9-tap dot product), but not on Thumb-1, where it made the
     L031's stem 8% slower. Stem 151k → 109k scalar and 126k → 109k with SMLAD at `-O3` (167k → 130k and
     135k → 130k at `-O2`); KWS 232k → 179k scalar and 182k → 166k with SMLAD. The kernel takes about
     2.8 KB more code. The MLPerf models' 27- and 40-tap stems keep the gather path, on which they are
     faster. The person detection stem (padded, stride 2) gains 13 to 29% at `-O3` but nothing at `-O2`,
     where GCC keeps the row function out of line: 1,050,930 cycles against 989,069 on the F411 and
     609,158 against 602,779 on the H753, 0.3% of the model. Forcing it inline took those to 803,783 and
     448,166 but made the KWS stem 9% slower at `-O2` and 31% slower under Clang, so it stays as it is.
4. **Per layer (KWS):** tinymind wins every layer. The Cin=1 3×3 stem is still about two thirds of the
   model's time (109k at `-O3`, 25% of CMSIS-NN's 435k).
5. **Code + weights: 4–10× smaller than TFLM with CMSIS-NN.** tinymind is 5.8–9.4 KB (MLP; the four-row SMLAD
   kernel for its two larger dense layers takes 1.8 KB of it at `-O3`) and 8.2–10.8 KB (KWS; about 2.8 KB of it the single-channel stem kernel of #389) including weights; the scalar builds are the larger ones since #388. TFLM is
   26–41 KB (MLP) and 41–92 KB (KWS): the interpreter, the flatbuffer parser and every CMSIS-NN type
   variant that the kernel dispatch references (s4/s16 conv, ...) all get linked. emlearn is 14 KB, almost
   all of it float weights.
6. **RAM:** MLP: tinymind ~130 B vs TFLM 2.2–2.6 KB. KWS: tinymind 5.3 KB vs TFLM 5.7–6.3 KB. tinymind keeps
   every intermediate buffer static (no reuse); TFLM's arena planner reuses buffers but carries
   interpreter state. A ping-pong buffer pair (2,592 B + 784 B instead of 4,432 B) would save about 1 KB.
7. **Float:** TFLM float32 (27.9k) beats emlearn (40.5k) on the MLP; emlearn walks its weights
   column-strided, but its code is tiny. TFLM float KWS is 2.1M cycles because this CMSIS-NN build has its
   float kernels disabled and falls back to the reference float kernels.

## x86 host timing

`make host-bench` builds `host/tm_host_bench.cpp` once per optimization level and x86 SIMD backend, runs
each pinned to one core, and writes `results/host_x86.txt`. It times the same generated models the
firmware runs: whole-model ns per inference for both networks, then ns per call for each KWS layer (each
layer out of line, as on the board), as the median of 41 timed repetitions. Each build must reproduce the
expected output hashes or `make` fails, so a backend that is fast but wrong cannot report a number.
Backends are cumulative (`avx512_vnni` also enables AVX2 and AVX-512F, as a build for that CPU would). A
backend the CPU lacks per `/proc/cpuinfo` is still compiled but is skipped, not run. Override the set with
`HOST_BACKENDS=...` and the levels with `HOST_LEVELS=...`.

`make host-bench-tflm` times TFLM on the same two models: `host/tflm_host_bench.cpp` linked against TFLM's
x86 Linux library, built at the pinned revision with the reference kernels and with CMSIS-NN, at TFLM's
release flags (kernels -O2, core -Os) for the O2 rows and with every level forced to -O3 for the O3 rows,
as `tflm-libs` builds the Cortex-M libraries. It builds the libraries on first use and writes
`results/host_x86_tflm.txt`. CMSIS-NN has no x86 code, so on the host it runs its portable C paths,
compiled for baseline x86-64 like tinymind's scalar build. TFLM must reproduce tinymind's output hashes or
`make` fails: the two are bit-exact on x86 too.

Committed run: i7-11850H, g++ 13.3, tinymind at #390 (TFLM rows from the earlier run at `a3d03bb`), ns per inference:

| Build | MLP -O2 | MLP -O3 | KWS -O2 | KWS -O3 |
|---|---:|---:|---:|---:|
| tinymind scalar | 395 | 350 | 14,555 | 12,699 |
| tinymind AVX2 | 344 | 309 | **5,462** | **3,949** |
| tinymind AVX-512F | 313 | 331 | 5,612 | 3,964 |
| tinymind AVX-512 VNNI | **192** | 228 | 5,598 | 3,957 |
| TFLM CMSIS-NN (portable C) | 996 | 870 | 31,792 | 30,285 |
| TFLM reference | 1,498 | 1,094 | 93,563 | 89,990 |

* **tinymind's AVX2 build takes 7.7 times fewer ns than TFLM with CMSIS-NN on the KWS CNN at -O3,** and
  22.8 times fewer than TFLM's reference kernels; the scalar build takes 2.4 and 7.1 times fewer. TFLM
  has no x86 vector kernels, so the vector rows compare against portable C. On the MLP the scalar build
  is 2.5 times faster than CMSIS-NN at -O3 and AVX-512 VNNI 5.2 times at -O2. The MLP is under 0.4 µs of
  work for tinymind, so TFLM's fixed cost per `Invoke()` may be a large part of its time there; this
  harness does not separate it.

* **Both models gain from wide vectors.** The MLP's dot products are 16–64 elements, so AVX-512 VNNI is
  2.1× scalar at -O2. Since #388 the scalar MLP sums four weight rows per input read, as on the Cortex-M
  boards; on this host that made it about 5% faster at -O3 and 5% slower at -O2 (repeated runs). KWS is
  about 70% stem conv in the scalar build, whose dot products are 9 elements long (one 3×3 window, one
  input channel), too short for any x86 backend's dot product. Since #390 the AVX2 build computes the stem
  eight filters per vector instead: each output pixel is one vector of eight int32 sums, built two taps at
  a time from input pairs widened once per row, and requantized eight lanes at once. The stem dropped
  from 10,540 to 1,130 ns at -O3 (10,086 to 1,221 at -O2), and the whole CNN is now 3.2 times faster
  than scalar at -O3 and 2.7 times at -O2. The stem is 29% of the AVX2 CNN; depthwise and pointwise,
  about 1.3k ns each, are most of the rest. The AVX-512 builds also enable AVX2 and take the same path,
  so the three vector builds are within 0.4% of each other on KWS at -O3. The scalar build keeps the
  four-outputs-per-pass stem of #389 (8.8k ns at -O3).
* **AVX-512 needs `-mavx512vl`.** Without it GCC cannot use EVEX-encoded 256- and 128-bit instructions
  for loop tails, and the VNNI MLP is about 16% slower. The Makefile passes it.
* **Expect about ±5% from code layout.** Repeat runs of one binary agree within 1%, but the same library
  code built into a different harness binary moved KWS by about 5%. Treat differences smaller than that as
  noise.
* **Scalar max-pool at -O2 is 4.9× slower than at -O3** (380 vs 78 ns): GCC does not vectorize it at -O2
  with baseline x86-64 flags, but does once `-mavx2` is on. It is about 2% of KWS.

## Cortex-M0+: NUCLEO-L031K6

The same harness, backends and models on the smallest class of part: an STM32L031K6, Cortex-M0+ (ARMv6-M)
at 32 MHz with one flash wait state and prefetch on, 32 KB flash, 8 KB SRAM, no FPU, no DSP extension,
no hardware divide. `make BOARD=l031 LEVEL=O2|O3 run` → `results/raw_l031_<LEVEL>.txt`;
`report.py l031` → `results/REPORT_l031.md`, which also has the per-layer tables.

What differs from the F411 run:

* **Timing:** the M0+ has no DWT cycle counter. `board/board_l031k6.cpp` runs SysTick at the core clock
  over its full 24-bit range and counts wraps in its interrupt, so `board_cycles()` is a free-running 32-bit
  cycle count like CYCCNT. A wrap that has happened but not yet been counted is caught by reading the
  counter with interrupts masked and checking the pending SysTick bit. Checked on the board with a scratch
  firmware: a busy loop measures exactly 3 cycles per iteration over 1M and 10M iterations (spanning
  wraps), and with a 1024-cycle SysTick period, 2M back-to-back reads never go backwards across ~110k
  wraps. With the pending-bit check removed, 29,631 of them do. An empty `be_invoke` measures 44 cycles.
* **Test set:** 360 MLP samples are 23 KB as int8 and 92 KB as float, so the L031 images carry the first
  32 (`gen/subset.py`, applied at build time). Accuracy below is over those 32. The expected tinymind hash
  for that prefix is in `fw/backend.hpp` and checked by `make host-check`. KWS keeps all 8 samples.
* **What does not fit:** no TFLM image links into 32 KB. `make BOARD=l031 fit` links each one with the same
  flags against an unbounded memory map (`board/unbounded.ld`), so the table can say how much it would
  need. Their RAM column is static RAM (tensor arena included) without stack, so it is a floor.
* There are no `+SMLAD` images: ARMv6-M has no SMLAD, and the `ARM_DSP` gate refuses to build there.

### MLP 64-32-16-10, sklearn digits (32 test samples)

| Framework | O2 cycles | O3 cycles | O3 us @32MHz | flash O2 / O3 (B) | RAM (B) | acc | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 33,010 | 32,644 | 1,020 | 7,596 / 6,136 | 368 | 96.88% | yes |
| TFLM int8 (CMSIS-NN) | does not fit | does not fit | - | 39,160 / 43,444 | 1,872+ | - | - |
| TFLM int8 (reference) | does not fit | does not fit | - | 33,944 / 38,292 | 1,776+ | - | - |
| TFLM float32 | does not fit | does not fit | - | 45,700 / 49,984 | 1,392+ | - | - |
| emlearn float32 (only MLP path; software float) | 712,272 | 707,113 | 22,097 | 18,720 / 18,988 | 972 | 96.88% | n/a (float) |

### KWS CNN 20x20x1 -> conv3x3x8 -> maxpool -> dw3x3 -> pw16 -> avgpool -> fc10

| Framework | O2 cycles | O3 cycles | O3 us @32MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 783,015 | 711,057 | 22,221 | 7,672 / 8,148 | 5,588 | yes |
| TFLM int8 (CMSIS-NN) | does not fit | does not fit | - | 83,000 / 90,468 | 5,136+ | - |
| TFLM int8 (reference) | does not fit | does not fit | - | 51,072 / 57,052 | 5,072+ | - |
| TFLM float32 | does not fit | does not fit | - | 82,852 / 90,304 | 14,448+ | - |

### Random forest, 10 trees, depth 6, sklearn digits, integer features (32 test samples)

emlearn has no int8 MLP: its float net is its only working MLP path (`eml_net_forward_q16`, behind
`use_fixedpoint=True`, is unimplemented stubs in 0.23.2). Trees are the model both libraries run in pure
integer arithmetic, so `gen/make_trees.py` trains one scikit-learn `RandomForestClassifier` (majority vote)
and emits it for both. tinymind gets it two ways, plus a vote loop (`qtree.hpp` has no forest helper): one
`tinymind::QDecisionTree` per tree walking a `QTreeNode<int8_t>` pool at run time (`tm_rf`), and the same
pool as `constexpr` data in one `tinymind::QStaticDecisionTree` per tree with the default `QTreeInlineEval`
policy (#223), which expands every node at compile time into a compare against an immediate threshold and a
branch (`tm_rf_inline`; `tm_rf_inline_u8` reads the same bytes as `uint8_t`), and with the
`QTreeCompactEval` policy, which walks a packed copy of the pool built at compile time: decision nodes only,
4 bytes each, in pre-order, and a deduplicated int8 leaf table (`tm_rf_compact`, `tm_rf_compact_u8`). emlearn runs through
`emlearn.convert()` with both of its methods: `inline` (one generated if/else function per tree, integer votes) and `loadable` (node data walked by
`eml_trees_predict`, which tallies votes in float). Features are 2 x the pixel value; see friction below for
why. Each backend's predictions hash-match its own host reference on the board.

| Framework | O2 cycles | O3 cycles | O3 us @32MHz | flash O2 / O3 (B) | RAM (B) | acc | matches own host reference |
|---|---:|---:|---:|---:|---:|---:|---|
| tinymind int8 (QDecisionTree x10 + vote) | 2,581 | 2,524 | 79 | 12,800 / 12,912 | 80 | 96.88% | yes |
| tinymind int8 (QStaticDecisionTree compact x10 + vote) | 1,705 | 1,649 | 52 | 2,984 / 3,080 | 72 | 96.88% | yes |
| tinymind uint8 (QStaticDecisionTree compact x10 + vote) | 1,705 | 1,649 | 52 | 2,984 / 3,080 | 72 | 96.88% | yes |
| tinymind int8 (QStaticDecisionTree inline x10 + vote) | 919 | 872 | 27 | 6,832 / 8,340 | 120 | 96.88% | yes |
| tinymind uint8 (QStaticDecisionTree inline x10 + vote) | 872 | 845 | 26 | 6,180 / 7,924 | 112 | 96.88% | yes |
| emlearn int16 (inline) | 917 | 841 | 26 | 6,032 / 8,256 | 184 | 96.88% | yes |
| emlearn int16 (loadable) | 6,267 | 6,409 | 200 | 7,148 / 7,140 | 336 | 96.88% | yes |

Cycles are the median over 33 inferences of different samples. A tree walk's length depends on the input,
so the min-max spread is 7-10% (26% for `loadable`, whose float vote tally also varies), against < 0.1% for
the networks.

Per layer at `-O3` (cycles): MLP fc0 23,185 / fc1 6,956 / fc2 2,696; KWS conv3x3 480,397, maxpool 24,921,
dwconv3x3 72,544, pwconv 127,511, avgpool 5,756, fc 2,696.

Findings:

1. **Only tinymind fits.** TFLM's runtime plus model alone needs 33.9 KB (reference kernels, MLP, `-O2`)
   to 90 KB, more than the part's 32 KB of flash before the harness or a single test input is added.
   tinymind needs 7.6 KB for the MLP and 7.7 KB for the KWS CNN, both at `-O2`. Thumb-1 code is larger
   than Thumb-2: TFLM's reference MLP grows from 25.7 KB on the M4 to 33.9 KB here (+32%); tinymind's MLP
   from 5.8 KB to 7.6 KB (6.1 KB at `-O3`).
2. **Bit-exact on ARMv6-M.** Both tinymind int8 models hash-match the host and the F411 on the M0+, with no
   alignment faults on a core that has no unaligned access.
3. **MLP: int8 vs software float.** On a part without an FPU, tinymind's int8 MLP runs in 32.6k cycles
   at `-O3` (1.0 ms) and emlearn's float MLP in 707k (22 ms): 22x. That is not an int8-vs-int8 comparison, since
   emlearn has no int8 MLP; it is what each library offers for this network on this part. Both get 31/32 of
   the subset right.
4. **M0+ vs M4F, cycles at `-O3`.** MLP 32,644 vs 13,464 (2.4x); KWS 711,057 vs 178,691
   (4.0x), against tinymind's scalar build on the F411. At 32 MHz the KWS CNN takes 22.2 ms. Since #388
   the code is no longer the same: the F411's dense layers sum four rows per input read, and since #389
   its single-channel stem computes four outputs per pass; the Cortex-M0+ leaves out both.
   Requantization's 64-bit multiply is a libgcc call (`__aeabi_lmul`) on ARMv6-M, and the KWS stem is
   67% of the network; both are where M0+ tuning would start. Folding the zero point into the stem's
   bias (#386) took the stem from 510,808 to 480,397 cycles. The four-accumulator scalar dot product
   that the F411 build uses is left off on Thumb-1, where it measured slower.
5. **The MLP lost 36% at `-O2` and got it back (#275).** Re-measured at `6a8b522` it took 48,619 cycles at
   `-O2` against 35,637 before; building each library commit since then placed the jump at #230, which
   grew `Requantizer::apply`'s saturating path. The dense layers call `apply` once per output, so that
   path's code sat in the output loop even though the MLP never takes it, and on Thumb-1 GCC spilled the
   dot product beside it. #275 checks once per layer whether every requantizer takes the one-rounding
   path and runs a copy of the loop without the saturating code (GCC on Thumb-1 only): 33,010 at `-O2`
   and 32,644 at `-O3`, faster than before #230 at both levels, for 0.9 KB more flash at `-O2`.
6. **Trees: tinymind's inline forest ties emlearn's.** The first run (#221) walked the forest:
   2,524 cycles at `-O3` to emlearn's generated if/else at 841 (3.0x), in 12.8 KB of flash to 6.0 KB. A
   walked `QTreeNode` costs about 20 Thumb-1 instructions (four loads, index arithmetic for the 12-byte node
   stride, the walk's cycle guard), and every leaf is a full 12-byte node, where an inline node is a load, a
   compare against an immediate and a branch. `QStaticDecisionTree` with `QTreeInlineEval` (#223) generates
   that same code from the same node pool at compile time, and the pool itself is not stored: 872 cycles at
   `-O3` (2.9x faster than the walk) and 919 at `-O2`, where emlearn takes 917. Read as `uint8_t`, the
   features load with Thumb-1's immediate-offset `LDRB` instead of a register-offset `LDRSB`, one
   instruction less per node: 872 at `-O2` (ahead of emlearn's 917) and 845 at `-O3` (emlearn 841, within
   0.5%), in 7.9 KB at `-O3` against emlearn's 8.3 KB and 6.2 KB at `-O2` against 6.0 KB. It also takes
   less RAM (112 B to 184 B). Where flash matters more than cycles, `QTreeCompactEval` packs the same
   pool at compile time into 4-byte decision nodes in pre-order (so the walk needs no cycle guard) and a
   deduplicated int8 leaf table: the whole forest is 3.0 KB at `-O2`, half of emlearn's smallest (6.0 KB)
   and a quarter of the 12-byte-node walk, at 1,705 / 1,649 cycles, 1.5x faster than that walk and about
   half the speed of inline. The compact walk reads each node's feature index at run time, so `uint8_t`
   features gain nothing there; both builds are the same code. Against emlearn's data-driven `loadable`
   method, the compact walk is 3.7-3.9x faster in 42% of the flash, and even the 12-byte-node walk is 2.5x
   faster, though that gap is mostly emlearn tallying votes in software float. Accuracy is identical on the subset; over
   all 360 test samples, emlearn's predictions agree with the forest on 358 (see friction).

## MLPerf® Tiny reference models (F411)

The two models above were built for this benchmark. `SUITE=mlperf` runs standard ones instead: the
MLPerf Tiny reference int8 models for keyword spotting (DS-CNN, 49x10 MFCC input, 12 classes) and image
classification (ResNet-8, 32x32x3 CIFAR-10 input, 10 classes), and the streaming wake word model below,
taken unmodified from [mlcommons/tiny](https://github.com/mlcommons/tiny) at a pinned commit.

**These are not MLPerf results.** They were not produced with the MLPerf Tiny runner or under its rules
(no accuracy run on the dataset, no energy measurement), and MLCommons has not verified them. They compare
two inference stacks on the same reference model and inputs. MLPerf® is a registered trademark of MLCommons
Association in the United States and other countries; see [mlcommons.org](https://mlcommons.org).

* **Same arithmetic.** `gen/make_mlperf.py` reads each `.tflite` and rebuilds the graph from tinymind layers,
  using the model's own int8 weights and int32 biases, and the requantizer multipliers derived from its
  scales the same way TFLM derives them. The graphs end in a softmax, which `QSoftmaxFixedPoint1D`
  (`cpp/qsoftmax_fixedpoint.hpp`) reproduces bit-exactly. RESHAPE becomes a buffer alias. SAME padding
  goes into the convolution and depthwise layers' padding parameters, which pad with the input zero point
  as TFLM does. Activations share one arena, planned from tensor lifetimes like TFLM's.
* **Inputs.** 8 seeded random int8 tensors per model, not dataset samples: this measures latency, memory
  and agreement, and the reference models' accuracy is MLCommons' to report. Every image's output hash
  matches tinymind's host hash, which also matches the TFLite interpreter's reference kernels. The table
  shows `yes` only for a hash computed on the board.
* **Not committed.** The models are Apache-2.0 (MLCommons), so neither they nor the headers generated
  from them are in this repository. `make mlperf-models` downloads them, checks their SHA-256, and
  writes `gen/mlperf/`, which is gitignored.

O3, 100 MHz. RAM is static RAM plus peak stack, and for TFLM that includes the tensor arena. Flash excludes
the test inputs and includes the weights: tinymind holds them as const arrays, TFLM inside the flatbuffer.
Full tables, O2 and per layer, are in [`results/REPORT_mlperf.md`](results/REPORT_mlperf.md).

| Model | Framework | Cycles | ms | Flash | RAM | Bit-exact |
|---|---|---:|---:|---:|---:|---|
| KWS DS-CNN | tinymind +SMLAD | **7,970,167** | **79.7** | **53,416** | 17,268 | yes |
| | tinymind scalar | 11,640,086 | 116.4 | 53,352 | 17,256 | yes |
| | TFLM CMSIS-NN | 9,583,099 | 95.8 | 148,864 | 24,432 | yes |
| | TFLM reference | 67,484,238 | 674.8 | 101,944 | 23,828 | yes |
| IC ResNet-8 | tinymind +SMLAD | **26,373,751** | **263.7** | **112,884** | 54,440 | yes |
| | tinymind scalar | 49,285,640 | 492.9 | 111,388 | 54,384 | yes |
| | TFLM CMSIS-NN | 37,372,049 | 373.7 | 191,212 | 56,608 | yes |
| | TFLM reference | 191,555,451 | 1,915.6 | 155,412 | 55,396 | yes |

* **tinymind with SMLAD against TFLM with CMSIS-NN:** 16.8% fewer cycles on keyword spotting and 29.4% fewer
  on image classification. At O2 and O3, it takes fewer cycles on every layer of both models.
* **Memory:** 36% (keyword spotting) and 59% (image classification) of TFLM's flash, and 29% and 4% less
  RAM. TFLM's RAM is mostly its arena; tinymind's is its planned activation arena (16,000 and 49,152 B)
  plus up to 2 KB of stack for the padded-row bands.
* **The 3x3 convolutions over 16 to 64 channels** are most of image classification:
  - 5.02M cycles against CMSIS-NN's 6.98M (16 channels), 4.41M against 5.72M (32) and 4.22M against 5.21M (64).
  - Their kernel windows are too big to gather into a patch, so tinymind reads them in place: two filters
    by two output pixels per pass through an out-of-line SMLAD kernel (`simd::ConvRows2x2`), so each load
    feeds two multiplies, as CMSIS-NN's `arm_convolve_s8` does.
  - The kernel is out of line on purpose. Inlined into the layer, it competed with the surrounding loops
    for registers, and whether its accumulators spilled swung these layers by 30% with unrelated changes.
* **Keyword spotting:**
  - The 1x1 64→64 convolutions take the same 2x2 kernel: 1.24M cycles against CMSIS-NN's 1.30M.
  - Each depthwise layer takes 451k against 728k, and the 10x4 stride-2 stem 1.24M against 1.41M.
* **Without SMLAD,** the portable build blocks two filters by two output pixels in plain C, four
  accumulators in one loop, for the 3x3 convolutions and the wide 1x1 convolutions (#386). That took it
  from 15.7M to 11.6M cycles on keyword spotting and from 85.3M to 49.3M on image classification, still
  21% and 32% more than CMSIS-NN.
* **Padding** is folded into the layers: a ring of KH padded rows on the stack replaces the padded copy
  of each input. That removes a 218k-cycle (keyword spotting) and 390k-cycle (image classification) copy
  pass, and the 12 KB and 18 KB padded tensors that had put tinymind's RAM above TFLM's.

### Streaming wake word (MLPerf Tiny v1.3)

The third reference model detects a wake word in a stream of audio: 40 log-mel energies per 32 ms frame,
30 frames per window, four depthwise-separable blocks along time (depthwise kernels of 3, 5, 10 and 15
frames, then 1x1 convolutions of 128, 128, 128 and 32 filters, VALID padding and stride 1), a dense layer
and a softmax over three classes. The reference firmware shifts its 1,200-byte window by one frame every
32 ms and reruns the whole model, about 826,000 multiply-adds. The benchmark rules allow a submission to
keep intermediate activations between frames instead.

This model goes through the TFLite importer (`apps/import_tflite`), not `gen/make_mlperf.py`'s own
translator, twice over one weights header: `forward()` over the whole window, and `step()`
(`--streaming`), which takes one new frame and keeps each layer's last frames in a state, for about
46,000 multiply-adds per frame. The 8 test inputs are consecutive windows over one sequence of random
quiet frames (uniform frames saturate the softmax); the `step()` images replay the frames before each
window untimed and time the step that completes it. Every image gives the same output hash, which is also
the TFLite interpreter's.

O3, 100 MHz:

| Framework | Cycles per 32 ms frame | ms | Share of the 32 ms | Flash | RAM | Bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind `step()` +SMLAD | **164,422** | **1.6** | **5.1%** | **71,680** | **4,308** | yes |
| tinymind `step()` scalar | 235,568 | 2.4 | 7.4% | 71,720 | 4,264 | yes |
| tinymind `forward()` +SMLAD (whole window) | 2,110,104 | 21.1 | 65.9% | 78,080 | 8,228 | yes |
| tinymind `forward()` scalar (whole window) | 3,266,795 | 32.7 | 102% | 77,764 | 8,168 | yes |
| TFLM CMSIS-NN (whole window) | 2,917,973 | 29.2 | 91.2% | 165,920 | 17,984 | yes |
| TFLM reference (whole window) | 14,480,446 | 144.8 | 453% | 119,512 | 16,292 | yes |

* **Streamed, tinymind takes 17.7 times fewer cycles per frame than TFLM with CMSIS-NN rerunning the
  window,** and 12.8 times fewer than its own whole-window `forward()`. At 100 MHz that leaves the core
  idle 95% of each 32 ms frame instead of 9%, and it needs a quarter of TFLM's RAM. The arithmetic per
  output is unchanged, so the outputs are the same.
* **Over the whole window, tinymind takes 27.7% fewer cycles than CMSIS-NN.** The 1x1 convolutions run
  as `QPointwiseConv2DPerChannel` (the code generator emitted them as general convolutions at first,
  30% slower than CMSIS-NN), and the depthwise layers take between a quarter and two thirds of
  CMSIS-NN's cycles.
* **Single-pixel layers.** A step runs every layer on one frame, and the kernels written for sweeping
  many pixels did poorly there: the 128-to-128 1x1 convolutions took 58k cycles each (3.5 per
  multiply-add, against 2.2 when they sweep 24 pixels), and the depthwise layers 15 to 34 cycles per
  multiply-add, most of it per-channel setup. A four-row SMLAD kernel for dense and single-pixel
  pointwise layers (each input word widened once for four weight rows) took those two 1x1 convolutions
  to 46k and 47k, and a separate path for a depthwise layer with one output pixel took the four depthwise layers
  from 71k cycles to 45k. Together they took a step from 225k cycles to 170k. That depthwise path then
  subtracted the zero point from each input instead of reading every weight a second time to fold it
  into the bias, and on the DSP extension handles four channels per tap with one word load (SXTAB16
  widens it, SMLABB and SMLATB multiply each lane by its channel's weight), which took a step to 164k
  (169k at -O2, from 192k). The two 128-to-128 1x1 convolutions are 57% of a step, at 2.8 cycles per
  multiply-add, history move included; that is close to what the four-row kernel can do with its
  weights in flash.

## Person detection: row-streamed execution (F411)

`SUITE=person` runs TFLite Micro's person detection model (`person_detect.tflite`, a MobileNet v1 over
96x96 grey images with a two-class softmax), taken unmodified from the TFLM tree `make deps` checks out.
It goes through the TFLite importer three times over one weights header, once per arena plan:

* **default:** convolutions and pools write over an input that dies with them (55,296-byte arena);
* **overlap=all:** depthwise and pointwise layers do too, in bands of one output row (46,080 bytes);
* **row-streamed** (`--row-stream`): the first 12 layers run interleaved one output row at a time, and
  each tensor between them is kept as a window of the rows its reader needs (17,664 bytes).

The 4 test inputs are seeded random int8 images, not camera frames. TensorFlow Lite's Python interpreter
refuses this model (its depthwise filters carry per-channel scales on axis 3), so the expected hash comes
from tinymind on the host (`make host-check-person`, which also checks that the three plans agree), and
TFLM reproduces it on the board. The model is Apache-2.0 (the TensorFlow Authors); `make person-models`
writes the headers into the gitignored `gen/person/`.

O3, 100 MHz. RAM is static RAM plus peak stack, and includes tinymind's 9,216-byte input buffer, which
TFLM keeps in its arena. Full tables, O2 and per layer, are in
[`results/REPORT_person.md`](results/REPORT_person.md).

| Framework | Cycles | ms | Flash | RAM | Bit-exact |
|---|---:|---:|---:|---:|---|
| tinymind +SMLAD, default plan | **22,175,144** | **224.8** | 287,776 | 65,672 | yes |
| tinymind +SMLAD, overlap=all | 22,023,156 | 221.7 | 289,892 | 56,456 | yes |
| tinymind +SMLAD, row-streamed | 24,969,016 | 251.8 | 309,112 | **28,008** | yes |
| tinymind scalar, row-streamed | 33,370,255 | 336.8 | 312,040 | 28,088 | yes |
| TFLM CMSIS-NN | 29,257,710 | 292.6 | 381,416 | 83,908 | yes |
| TFLM reference | 156,276,754 | 1,562.8 | 343,264 | 83,316 | yes |

* **Row streaming cuts RAM to a third of TFLM's** (28,008 against 83,908 bytes, and 43% of tinymind's
  default plan), and still takes 13.9% fewer cycles than TFLM with CMSIS-NN (14.6% at -O2).
* **It costs time:** 12.0% more cycles than the default plan at -O3 and 5.2% at -O2, all of it in the
  streamed layers, which run one output row per call (10.0% and 17.1% more than the same 12 layers
  unstreamed, from the per-layer profile). At -O3 the stage's twelve kernels are inlined into one loop,
  and the profiled build, whose per-layer hook changes those inlining decisions, ran it 1.8M cycles
  faster; keeping each layer's band step out of line saved 4.4% at -O3 but cost 1.1% at -O2, so it was
  not adopted.
* **Flash** grows by 21 KB at -O3 (10 KB at -O2): each layer's edge bands and its uniform middle are
  separate instantiations of the layer.

## EEGNet: motor imagery EEG (F411)

`SUITE=eeg` runs the two int8 models of [`examples/tflite_eegnet_int8`](../../examples/tflite_eegnet_int8/):
EEGNet with ELU, 107 samples x 38 electrodes to 4 classes, in the published layer order and with the
electrodes combined first. The models, the generated headers and the 20 test trials are committed there, so
the suite needs no download beyond TFLM. The expected hash is that of the outputs TFLM's Python interpreter
gave, and every image reproduces it on the board.

O3, 100 MHz. RAM is static RAM plus peak stack, and includes tinymind's 4,066-byte input buffer, which TFLM
keeps in its arena. Full tables, O2, flash and per layer, are in
[`results/REPORT_eeg.md`](results/REPORT_eeg.md).

| Framework | Published order: cycles | ms | RAM | Electrodes first: cycles | ms | RAM |
|---|---:|---:|---:|---:|---:|---:|
| tinymind +SMLAD | **8,281,624** | **82.8** | 40,872 | **465,345** | **4.7** | **8,364** |
| tinymind scalar | 11,717,875 | 117.2 | 40,812 | 712,455 | 7.1 | 8,368 |
| TFLM CMSIS-NN | 23,690,328 | 236.9 | 41,856 | 2,253,851 | 22.5 | 18,640 |
| TFLM reference | 124,686,694 | 1,246.9 | 41,048 | 6,802,672 | 68.0 | 18,200 |

* **Electrodes first is 17.8 times faster in tinymind and needs a fifth of the RAM.** TFLM gains from it
  too: 10.5 times faster, in less than half the RAM. It is a change to the model, not to a framework.
* **With the electrodes first, tinymind takes 79.4% fewer cycles than TFLM with CMSIS-NN** (78.0% at `-O2`).
  The largest part of the difference is the 43-sample depthwise filter along time: 184,849 cycles against
  1,202,461. tinymind lines the samples of a channel up in memory and sums four neighbouring windows at
  once; before it did, this layer took 1,305,262 cycles and the model 1,626,778.
* **ELU is the next largest.** `TFLiteConverter` leaves ELU in float, so TFLM spends 546,015 cycles on
  dequantize, ELU and quantize steps where tinymind's two tables take 12,282.
* **In the published order tinymind takes 65.0% fewer cycles**, nearly all of it in the first layer, which
  has one input channel: 7,355,540 cycles against 21,311,541.

## Heartbeat classifier (all three boards)

`SUITE=ecg` runs the int8 model of [`examples/tflite_ecg_int8`](../../examples/tflite_ecg_int8/): 80 ECG samples
with two values each and five timing values, to 3 classes. The model, the generated header and the 60 test
beats are committed there. The L031 runs the first 12 of them. Every image reproduces the outputs of TFLM's
Python interpreter on the board.

Cycles per beat, `-O3`. Full tables, `-O2`, flash and per layer, are in
[`results/REPORT_ecg.md`](results/REPORT_ecg.md), [`results/REPORT_h753_ecg.md`](results/REPORT_h753_ecg.md) and
[`results/REPORT_l031_ecg.md`](results/REPORT_l031_ecg.md).

| Board | tinymind scalar | tinymind +SMLAD | TFLM CMSIS-NN | TFLM reference |
|---|---:|---:|---:|---:|
| F411, Cortex-M4 at 100 MHz | 110,107 | **86,588** (0.87 ms) | 165,777 (1.66 ms) | 506,390 |
| H753, Cortex-M7 at 400 MHz | 63,997 | **53,962** (0.13 ms) | 106,867 (0.27 ms) | 322,480 |
| L031, Cortex-M0+ at 32 MHz | **292,703** (9.1 ms) | no SMLAD | does not fit | does not fit |

* **tinymind takes 47.8% fewer cycles than TFLM with CMSIS-NN on the F411** (39.2% at `-O2`) and 49.5% fewer on the
  H753 (40.9%). More than half of the difference on the F411 is in the four depthwise layers: 16,511 cycles against 60,563.
* **The first convolution is the largest layer and nearly the same in both**: 56,456 cycles against 65,329. It has two
  input channels and seven taps.
* **RAM on the F411 is 1,028 bytes against 8,528**, with the input and the stack. Code and weights take 18.5 KB against
  130.8 KB.
* **TFLM does not fit the L031.** It would need 85,760 bytes of flash with its reference kernels at `-O2`, where the board
  has 32,768. tinymind needs 19,680.

## Cortex-M7: NUCLEO-H753ZI

`BOARD=h753` runs the default, `SUITE=mlperf` and `SUITE=person` image sets on a NUCLEO-H753ZI:
STM32H753ZI, Cortex-M7 at 400 MHz with its instruction and data caches on, flash at two wait states,
the double-precision FPU (`-mfpu=fpv5-d16`). `board/board_h753zi.cpp` sets the clocks from the HSI
through PLL1 (AXI and AHB at 200 MHz, every APB at 100 MHz) and puts the ST-LINK's virtual COM port on
USART3; the M7's DWT ignores writes until its lock access register is unlocked. `.data`, `.bss` and the
stack live in the 128 KB DTCM, the same RAM budget as the F411, so every image that fits one fits the
other. TFLM links libraries built for `cortex-m7+fp` (`make BOARD=h753 tflm-libs`); its smallest
arenas, bisected on this board, equal the F411's.

Every image's output hash matches, on every model and at both levels. Cycles at -O3 (and -O2 where the
order changes); full tables in [`results/REPORT_h753.md`](results/REPORT_h753.md),
[`results/REPORT_h753_mlperf.md`](results/REPORT_h753_mlperf.md) and
[`results/REPORT_h753_person.md`](results/REPORT_h753_person.md):

| Model | tinymind +SMLAD | TFLM CMSIS-NN | tinymind fewer cycles |
|---|---:|---:|---:|
| MLP 64-32-16-10 | 4,850 | 7,677 | 36.8% |
| KWS CNN (this benchmark's) | 104,839 | 363,757 | 71.2% |
| MLPerf KWS DS-CNN | 4,567,546 | 5,506,628 | 17.1% (-O2: 0.4% more) |
| MLPerf IC ResNet-8 | 17,140,872 | 21,285,012 | 19.5% |
| MLPerf streaming wake word, whole window | 1,280,122 | 1,631,439 | 21.5% |
| MLPerf streaming wake word, `step()` | 105,810 | 1,631,439 (whole window) | 15.4x |
| person_detect, default arena plan | 13,710,880 | 16,486,785 | 16.8% |
| person_detect, row-streamed | 14,841,214 | 16,486,785 | 10.0% |

* **At -O2 the MLPerf keyword spotting model is a tie** (5,370,316 cycles against CMSIS-NN's 5,349,524);
  at -O3 tinymind takes 17.1% fewer. Everywhere else tinymind takes fewer cycles at both levels.
* **The single-channel stem kernel (#389) costs the KWS model 3.2% at -O2 with SMLAD** (126,428
  cycles against 122,476; the stem 84.7k against 80.8k), the one KWS build it does not speed up; at -O3
  it takes 104,839 against 111,410, and the scalar build 114,267 against 138,378.
* **Row streaming costs less on the M7:** person_detect row-streamed takes 8.2% more cycles than the
  default plan at -O3 and 1.5% at -O2 (12.0% and 5.2% on the F411), in 28,000 bytes of RAM against
  TFLM's 83,924.

## Clang (tinymind only)

`make TOOLCHAIN=clang ... run` builds only the tinymind images, with Clang, into `<build dir>-clang` and
writes `results/raw_*_clang.txt`; TFLM and emlearn are left out. `./clang-arm-cxx` stands in for
`arm-none-eabi-g++` on the compile-and-link line: it compiles each source with `clang++
--target=arm-none-eabi`, borrows the installed GCC's newlib and libstdc++ headers (asked from
`arm-none-eabi-g++` for the same `-mcpu`/`-mfloat-abi`/`-mfpu`, as `unit_test/embedded` does), and links
with the GCC driver, so the linker script, startup code and C library are the same. It adds:

* `-munaligned-access` on every core that has unaligned access (not ARMv6-M or ARMv8-M Baseline). Clang's
  bare-metal target assumes strict alignment by default, so the SMLAD backend's word loads become four
  byte loads each: `tm_mlp_dsp` took 23,098 cycles without it, slower than Clang's scalar build (22,054),
  and 12,280 with it at the time (11,862 since the four-row dense kernel).
* `-fshort-enums`, the enum ABI GCC's `arm-none-eabi` target and newlib use; without it the linker
  reports a mismatch against `libc_nano`.

Every Clang image is bit-exact with the GCC build. Cycles (`infer_med`), Clang 18.1.3 against GCC 13.2.1:

| Board | Image | GCC O2 | Clang O2 | GCC O3 | Clang O3 |
|---|---|---:|---:|---:|---:|
| F411 | tm_mlp | 14,347 | 18,739 | 13,464 | 17,920 |
| F411 | tm_mlp_dsp | 10,037 | 12,915 | 9,664 | 11,862 |
| F411 | tm_kws | 203,532 | 198,257 | 178,691 | 195,764 |
| F411 | tm_kws_dsp | 191,119 | 186,688 | 166,194 | 184,178 |
| F411 | tm_mlperf_kws | 12,732,372 | 14,002,728 | 11,640,086 | 13,487,715 |
| F411 | tm_mlperf_kws_dsp | 9,002,425 | 10,403,395 | 7,970,167 | 10,300,329 |
| F411 | tm_mlperf_ic | 53,819,096 | 61,032,342 | 49,285,640 | 61,071,184 |
| F411 | tm_mlperf_ic_dsp | 27,697,964 | 40,354,619 | 26,373,751 | 38,141,984 |
| F411 | tm_mlperf_sww | 3,292,983 | 3,631,487 | 3,266,795 | 3,618,618 |
| F411 | tm_mlperf_sww_dsp | 2,163,792 | 2,710,890 | 2,110,104 | 2,710,324 |
| F411 | tm_mlperf_sww_stream | 245,133 | 327,561 | 235,568 | 320,010 |
| F411 | tm_mlperf_sww_stream_dsp | 169,193 | 234,274 | 164,422 | 218,916 |
| L031 | tm_mlp | 33,010 | 38,907 | 32,644 | 39,339 |
| L031 | tm_kws | 783,015 | 766,853 | 711,057 | 765,472 |
| L031 | tm_rf | 2,581 | 2,309 | 2,524 | 2,310 |
| L031 | tm_rf_inline_u8 | 872 | 945 | 845 | 930 |
| L031 | tm_rf_compact | 1,705 | 1,838 | 1,649 | 1,839 |

Clang is slower on every network at `-O3`, by 8-45%, and most on the SMLAD builds; with it, tinymind loses
to TFLM+CMSIS-NN (GCC) on both MLPerf models. Why is not yet established; Clang calls
`Requantizer::apply` out of line where GCC inlines it. #275's Cortex-M0+ fix (finding 5) is not applied
under Clang, which ran the MLP 7-18% slower with it. The single-channel stem kernel of #389 keeps its
requantizer in a local copy, without which Clang reloaded its fields for every output (stem 170k cycles
instead of 117k), and is forced inline into its row loop; at `-O2` Clang's KWS images now take fewer
cycles than GCC's. The portable kernels of #386 speed up Clang's scalar
builds too: at `-O3` image classification went from 88.2M to 61.0M cycles and keyword spotting from
19.5M to 13.5M.

The first Clang run exposed a harness bug: the empty `for (;;) {}` after the report is undefined behaviour
in C++ (forward progress), Clang deleted it, and the L031 images fell through into the next function and
printed garbage after `# end bench`. Every idle loop in `fw/` and `board/` now contains an empty
`asm volatile`; the GCC images compile to identical code.

## Integration friction observed

* **emlearn:** `pip install emlearn`, `emlearn.convert(model).save()`, include one header. Minutes.
  MLPs are float only; trees take `int16_t` features. Tree thresholds are cast to `int16_t` (truncated)
  and the split is `x < t`, where scikit-learn's is `x <= t`. On raw digits pixels, a threshold of 3.5
  becomes 3 and `x == 3` goes the wrong way: the forest above drops from 90.6% to 76.4% accuracy.
  Doubling the features makes every threshold an integer, which recovers it, but a test value that lands
  exactly on an even threshold still splits differently (2 of 360 test samples here). tinymind's
  `x <= floor(t)` is exact for any threshold.
* **TFLM:** `git clone` + `make ... microlite`, which downloads CMSIS, CMSIS-NN and flatbuffers. Converting
  needs full TensorFlow (~600 MB). Pitfalls hit here:
  - there is no pip `tflite-micro`
  - the schema header lives in `tensorflow/lite/micro/schema/`
  - the lib is built with `-funsigned-char`
  - a Keras `Flatten` with a dynamic batch adds SHAPE/STRIDED_SLICE/PACK ops unless `batch_size=1`
  - `arena_used_bytes()` under-reports the minimum arena by 100–300 B
  - the per-op profiler is compiled out of release builds (`TF_LITE_STRIP_ERROR_STRINGS`), so it needs a
    `release_with_logs` lib
* **tinymind:** header-only and has no `.tflite` importer. The TFLite→tinymind bridge in
  `gen/make_models.py` was written for this benchmark (tinymind ships PyTorch/ONNX importers in `apps/`).

## Reproduce

Needs `arm-none-eabi-gcc`, `openocd`, a NUCLEO-F411RE on USB, and Python 3 with `venv`.

```
cd benchmarks/framework_comparison_f411
make deps                      # .venv (tensorflow-cpu, emlearn, scikit-learn, numpy),
                               # TFLM clone at the pinned revision, six TFLM libs
make host-check                # tinymind int8 outputs match the expected hashes
make host-bench                # x86 host timing per SIMD backend -> results/host_x86.txt
make host-bench-tflm           # TFLM on x86, reference and CMSIS-NN -> results/host_x86_tflm.txt
make LEVEL=O2 run              # build + flash + capture -> results/raw_O2.txt
make LEVEL=O3 run              # -> results/raw_O3.txt
.venv/bin/python -I report.py  # -> results/REPORT.md

make BOARD=l031 tflm-libs      # TFLM libs for Cortex-M0+ (only `make fit` needs them)
make BOARD=l031 LEVEL=O2 run   # NUCLEO-L031K6 -> results/raw_l031_O2.txt (runs `make fit` too)
make BOARD=l031 LEVEL=O3 run
.venv/bin/python -I report.py l031  # -> results/REPORT_l031.md

make mlperf-models             # fetch + verify the MLPerf Tiny reference models, write gen/mlperf/
make host-check-mlperf         # tinymind outputs match the expected hashes
make SUITE=mlperf LEVEL=O2 run # -> results/raw_mlperf_O2.txt
make SUITE=mlperf LEVEL=O3 run # -> results/raw_mlperf_O3.txt
.venv/bin/python -I report.py mlperf  # -> results/REPORT_mlperf.md

make person-models             # TFLM's person_detect through the importer, three arena plans -> gen/person/
make host-check-person         # every plan reproduces the expected hash
make SUITE=person LEVEL=O2 run # -> results/raw_person_O2.txt
make SUITE=person LEVEL=O3 run # -> results/raw_person_O3.txt
.venv/bin/python -I report.py person  # -> results/REPORT_person.md

make SUITE=eeg LEVEL=O2 run    # examples/tflite_eegnet_int8's models -> results/raw_eeg_O2.txt
make SUITE=eeg LEVEL=O3 run    # -> results/raw_eeg_O3.txt
.venv/bin/python -I report.py eeg  # -> results/REPORT_eeg.md

make SUITE=ecg LEVEL=O3 run    # examples/tflite_ecg_int8's model; also BOARD=h753, BOARD=l031
.venv/bin/python -I report.py ecg  # also h753-ecg, l031-ecg -> results/REPORT*_ecg.md

make BOARD=h753 tflm-libs      # TFLM libs for the Cortex-M7
make BOARD=h753 LEVEL=O3 run   # NUCLEO-H753ZI -> results/raw_h753_O3.txt
make BOARD=h753 SUITE=mlperf LEVEL=O3 run  # -> results/raw_h753_mlperf_O3.txt
make BOARD=h753 SUITE=person LEVEL=O3 run  # -> results/raw_h753_person_O3.txt
.venv/bin/python -I report.py h753  # also h753-mlperf, h753-person -> results/REPORT_h753*.md

make TOOLCHAIN=clang LEVEL=O3 run             # tinymind images with Clang -> results/raw_O3_clang.txt
make TOOLCHAIN=clang SUITE=mlperf LEVEL=O3 run  # -> results/raw_mlperf_O3_clang.txt
make TOOLCHAIN=clang BOARD=l031 LEVEL=O3 run    # -> results/raw_l031_O3_clang.txt
```

`run1` only flashes the image already in the build directory; it does not rebuild it. To compare two
versions of the headers, build each into its own directory (`make TM=<tree> B=<dir> <dir>/<image>.elf`)
and flash with the matching `B=`.

A run stops capturing at each image's end marker; `CAPTURE_MAX` (default 180 s) only bounds a hung image.
TFLM's reference kernels on the image classification model take about 90 s.

`make models` regenerates `gen/out/` from scratch (needs the venv). `make probe` re-bisects the TFLM arena
sizes; update the `ARENA_*` values in the Makefile if they change.

With a single ST-LINK attached, `run` finds it. With several, the Makefile refuses to guess and asks for
`STLINK=<serial>` (`make stlink` lists the attached probes and their ports). Put `STLINK = <serial>` in an
untracked `local.mk` to stop repeating it, or one `STLINK_f411` / `STLINK_l031` / `STLINK_h753` per board. openocd and the serial capture both follow that serial, so
replugging, which renumbers `/dev/ttyACM*`, cannot point them at different boards.

## Layout

| Path | What |
|---|---|
| `board/` | Bare-metal F411, L031 and H753 support: clock, the UART on the ST-LINK VCP (USART2, USART3 on the H753), cycle counter (DWT / SysTick), caches on the H753, stack painting, linker scripts (`sections.ld` shared, `unbounded.ld` for `make fit`) |
| `fw/harness.cpp` | Times one backend and prints a `key=value` report |
| `fw/be_*.c*` | One backend per framework: tinymind, TFLM, emlearn, empty baseline |
| `gen/make_models.py` | Trains/quantizes the models and emits every framework's headers into `gen/out/` |
| `gen/make_trees.py` | Trains the random forest and emits it for tinymind and emlearn (`make models` runs it) |
| `gen/subset.py` | Cuts a test set down to its first N samples for the L031 build |
| `gen/make_mlperf.py` | Fetches the MLPerf Tiny reference models and translates them into `gen/mlperf/` (`make mlperf-models`, not committed); the streaming wake word model through `apps/import_tflite`, as `forward()` and as `step()` |
| `gen/make_person.py` | TFLite Micro's person detection model through `apps/import_tflite` under three arena plans: default, overlap=all, row-streamed (`make person-models`, not committed) |
| `fw/be_tinymind_person.cpp` | tinymind backend for it: `-DVARIANT_ALL`, `-DVARIANT_ROWS` pick the plan |
| `host/tm_check_person.cpp` | Host hash check of the three plans (`make host-check-person`) |
| `fw/be_tinymind_import.cpp` | tinymind backend for the committed models of `examples/tflite_ecg_int8` (`-DMODEL_ECG`) and `examples/tflite_eegnet_int8` (`-DMODEL_EEG`, `-DVARIANT_SWAPPED` for the electrodes first) |
| `gen/flatbuffer_header.py` | Writes a committed `.tflite` file as a C array for TFLM (`gen/eeg/`, `gen/ecg/`, not committed) |
| `fw/be_tinymind_sww.cpp` | tinymind backend for the streaming wake word model: `forward()` over the window, or `step()` over one frame (`-DSTREAM`); `-DPROFILE` times layers through the generated model's hook |
| `host/tm_check.cpp` | Host-side tinymind hash check |
| `host/tm_check_mlperf.cpp` | The same for the MLPerf models (`make host-check-mlperf`) |
| `host/tm_host_bench.cpp` | Host timing of tinymind, per x86 SIMD backend (`make host-bench`) |
| `host/tflm_host_bench.cpp` | Host timing of TFLM, reference and CMSIS-NN kernels (`make host-bench-tflm`) |
| `report.py` | `results/raw_<LEVEL>.txt` → `results/REPORT.md`; `report.py l031` → `results/REPORT_l031.md`; `report.py mlperf` → `results/REPORT_mlperf.md`; `report.py person` → `results/REPORT_person.md`; `report.py eeg` → `results/REPORT_eeg.md`; `report.py ecg` → `results/REPORT_ecg.md` |
