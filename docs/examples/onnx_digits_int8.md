---
title: Generated ONNX Model (int8 digits)
parent: Examples
nav_order: 62
layout: default
---

# Generated ONNX Model (int8 digits)

A residual int8 CNN classifies the UCI optical digits, and none of the model code is written by hand. PyTorch trains it, ONNX Runtime quantizes it, and `apps/import_onnx` generates two headers: `weights.hpp` holds the constants, and `model.hpp` holds the layer objects, a static memory plan for every activation, and `forward(input, output, arena)`.

## How it works

- Model: `Conv 3x3 (8)` → a residual block (`Conv 3x3 (8)` added back to its input) → `MaxPool 2x2` → a depthwise-separable block (`depthwise 3x3` → `pointwise 1x1 (16)`) → flatten → `dense (10)`, on 8x8x1 input. `train.py` trains it in PyTorch (Adam, 60 epochs, seed 1) and quantizes it with `onnxruntime.quantization.quantize_static` (QDQ, per-channel weights, 512 calibration digits).
- `tinymind_import_onnx.parse_onnx_model` turns the quantized graph into records. `tinymind_model_codegen.emit_model_header` then gives each record a `constexpr` tinymind layer object (`QConv2DPerChannel`, `QAdd`, `QMaxPool2D`, `QDepthwiseConv2D`). Weights, biases and requantizers are bound at compile time, so the objects live in flash.
- The memory planner treats a layer's output as live from the layer that writes it to the last layer that reads it. Buffers are placed largest first, each at the lowest offset clear of every buffer it is live beside, which is TFLite Micro's greedy-by-size placement. The residual `Add` writes its result over the first convolution's output, because the `Add` is the last layer to read that output.
- `onnx_digits_int8.cpp` reads `optdigits.tes`, maps each pixel through the generated input table, and calls `forward()`. It is built with `TINYMIND_ENABLE_FLOAT=0` and `TINYMIND_ENABLE_STD=0`.

## Build and run

```bash
cd examples/onnx_digits_int8
make release
make run
make bench     # microseconds per inference on the host
make golden    # int8 logits of the first 16 test digits
make drift     # accuracy under a simulated sensor drift, with test-time adaptation
make uncertainty  # how well three uncertainty scores flag wrong predictions on a stream
make plot      # needs matplotlib in a venv
```

The generated headers are committed, and so are the ONNX models they are generated from (`models/`: the float and ONNX Runtime int8 models, and the same pair for the int4 QAT model), so another importer can be checked against the same weights without retraining. `make regenerate PY=<venv python>` retrains the model and regenerates them; the venv needs `torch`, `onnx`, `onnxruntime` and `numpy`.

## Output

```
tinymind int8 accuracy:         0.9699
ONNX Runtime int8 accuracy:     0.9699
float (PyTorch) accuracy:       0.9699
same class as ONNX Runtime:     1795 of 1797
activation arena:               1024 bytes (unshared 2048, busiest layer 1024)
int4 weights accuracy:          0.9705 (same class as int8 on 1784 of 1797)
weights:                        3408 bytes int8, 1704 bytes in int4
16x8 accuracy:                  0.9688 (arena 2048 bytes, same weights)
same class as the float model:  int8 1791, 16x8 1795 of 1797
logit error vs float activations (first 256 digits): mean 0.1619 int8, 0.00128 16x8; max 0.6565 int8, 0.00633 16x8
```

![Memory plan and test confusion]({{ site.baseurl }}/assets/plots/onnx_digits_int8.png)

At the top left is the memory plan. Each box is one arena buffer, drawn across the layers its output is live for and at the bytes it occupies. The seven activations fit in 1,024 bytes, half of the 2,048 that one buffer per output would take. No plan can do better, because the two 512-byte convolution outputs are both live while the residual `Add` runs. At the top right is the confusion matrix of the generated int8 model, which matches the float model's 97.0%. The generated model predicts a different class from ONNX Runtime on only two digits. On both of them, ONNX Runtime's two highest int8 logits are one step apart.

For a Cortex-M0+ (`arm-none-eabi-g++ -std=c++14 -mcpu=cortex-m0plus -mthumb -Os -ffunction-sections -fdata-sections -c`), `model.hpp` with static buffers and a `main` that calls `forward` compiles to 7,326 bytes of code and read-only data. It has no `.data`, its 1,098 bytes of `.bss` are the arena plus the input and output buffers, and it makes no heap allocation.

`model_int4.hpp` runs every weight layer on packed per-channel int4 weights (`QConv2DInt4`, `QDepthwiseConv2DInt4`, `QDenseInt4`). That halves the weights to 1,704 bytes and brings the Cortex-M0+ footprint to 5,814 bytes, 21% less (but only 174 bytes less than with the dense layer alone in int4, since each convolution runs the int8 kernels on its unpacked weights). `train.py` fine-tunes the trained model for 10 epochs with its weights held on their int4 grids (quantization-aware training, `apps/import_onnx/tinymind_qat.py`) before generating it: the int4 model scores 97.1% against int8's 97.0% and predicts the same class as the int8 one for 1,784 of 1,797 digits. Over training seeds 1 to 10 it averages 96.46% against 96.83% for int8 and 95.11% for int4 requantized after training without the fine-tuning, and beats the latter on every seed. Each convolution unpacks its weights onto the stack for the length of its call and runs the int8 kernels, so the model runs close to int8's speed: at `-O3` it takes 778k cycles on the Cortex-M0+ against 745k for int8 (+4.4%), 253k against 244k on the Cortex-M4 with scalar kernels (+3.8%), and 172k against 166k with the Arm DSP backend (+3.6%; there the int8 dense layer runs a four-row SMLAD kernel and the int4 one SMLAD from its packed weights). On the Cortex-M7 it takes 151k against 139k with scalar kernels (+9.3%) and 107k against 101k with the DSP backend (+5.9%). The cost is stack: the model's deepest stack grows from 636 to 1,340 bytes on the Cortex-M4 and from 1,420 to 2,092 on the Cortex-M0+ ([`benchmarks/tier1_onboard`](https://github.com/danmcleran/tinymind/tree/master/benchmarks/tier1_onboard)).

`model_palette.hpp` is the int8 model with every weight layer palettized ([`qpalette.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qpalette.hpp), TFLite Micro's LUT compression layout): the code generator (`palette_bits=3`) clusters each output channel's int8 codes after training into at most 8 values by exact 1-D k-means and stores 3-bit indices into a per-channel int8 table, keeping the int8 model's scales, biases and requantizers. With no retraining it scores 97.3% (six errors fewer than int8) for 1,678 weight bytes, int4's size, where int4 requantized after training averages 1.7 points below int8 over 10 seeds; the Cortex-M0+ footprint is 6,284 bytes. With 2-bit indices it keeps 95.1% for 1,052 weight bytes. Each layer decodes its weights onto the stack and runs the int8 kernels: at `-O3` the model takes 817k cycles on the Cortex-M0+ against 745k (+9.6%), 258k against 244k on the Cortex-M4 with scalar kernels (+5.9%), and 184k against 166k with the Arm DSP backend (+10.5%); on the Cortex-M7, 156k against 139k with scalar kernels (+12.9%) and 116k against 101k with the DSP backend (+15.1%), nearly all of it the dense layer's 2,560 weights decoded on every call. The deepest stack grows from 636 to 1,164 bytes on the Cortex-M4 and from 1,420 to 1,964 on the Cortex-M0+.

`model_blob.hpp` is the int8 model generated with `weights_blob=True` ([`qweightblob.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qweightblob.hpp)): its code holds no trained value, and `bindWeights()` fills a `ModelParams` from a 4,316-byte weight blob at run time, so a retrained model ships as a new blob without a rebuild. The driver binds the int8 model's blob, which gives the same logits as `model.hpp` on every digit, then takes an update to the QAT model's blob (the same architecture, other weights): a copy with one bit flipped is refused with `bad payload CRC` and the int8 weights stay bound, and the intact copy binds and scores 97.1%. The weights stay in flash; `ModelParams` takes 892 bytes of RAM on Arm, and the code is 4,484 bytes on a Cortex-M0+ at `-Os`. A bind takes 3.4 ms on the Cortex-M0+, 0.7 ms on the Cortex-M4 and 0.14 ms on the Cortex-M7; the bound model runs 8.7% slower than the `constexpr` one on the Cortex-M0+, 6.9% on the Cortex-M4 with scalar kernels and 6.7% with the Arm DSP backend (5.4% and 8.1% on the Cortex-M7), because its parameters are no longer constants the compiler can fold.

`model_int16x8.hpp` is the same model with int16 activations and its int8 weights (TFLite's 16x8 scheme), generated from the same int8 records without recalibration: each activation gets a symmetric int16 grid over the real range its int8 grid covered, 256 times finer, and each layer clamps to that range. The bottom panel compares both models with the int8 weights run on float activations, computed for the first 256 digits by `float_reference` in the code generator. The 16x8 logits are 126 times closer on average (mean error 0.0013 against 0.162, on logits that span about 73), and the 16x8 model picks the float PyTorch model's class on 1,795 digits against 1,791. Its accuracy is 96.9%, two errors more than int8: on a classifier this small int8 activations already cost nothing, and the gain is the precision of the outputs, which a regression or feature-extraction model would keep. It costs twice the activation RAM (2,048-byte arena, 2,196 bytes of `.bss`) and 2,312 bytes more code (9,638 bytes on the Cortex-M0+); the weights are unchanged. At `-O3` it takes 674k cycles on the Cortex-M0+ against 745k for int8 (10% less), and on the Cortex-M4 246k against 244k with scalar kernels (1.1% more) and 203k against 166k with the Arm DSP backend (+22%). On the Cortex-M7 the gap with SMLAD is smaller: 108k against 101k (+7.1%), and 147k against 139k with scalar kernels (+6.4%).

`model_adapt.hpp` adds test-time adaptation ([`qtta.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qtta.hpp), after FORGE) to the int8 model's three convolutions and its depthwise layer: each adapted layer's per-channel accumulator statistics are steered back to the ones measured on clean data by rewriting its requantizers and biases, with no gradients. `make drift` measures it on the real test digits under a simulated drift of the sensor, each pixel intensity x in [0, 1] read as gain x + offset, with targets measured on 256 training digits and the adapted model run over 10 shuffled orders of the test set.

![Test-time adaptation under sensor drift]({{ site.baseurl }}/assets/plots/onnx_digits_int8_drift.png)

The top panels are accuracy over the drift grid. The shipped model falls to 69.6% at a gain of 0.4 and an offset of -0.10, and averages 92.0% over the 20 drifts; the adapted model's worst cell is 94.9% and its average 96.6%, with a standard deviation over the orders of at most 0.25 points. On undrifted digits it scores 97.2% against the shipped 97.0%, and no cell loses more than 0.04 points to the adaptation. The bottom panel is a drift that grows across the stream: over the last 300 digits the shipped model is at 74.7% and the adapted one at 95.7%. Observing only one frame in four, which divides the observing pass's cost by four, scores the same 96.7% on that stream and averages 96.5% over the grid. On the NUCLEO-F411RE observing a frame costs 123k cycles on top of `forward()`'s 242k with scalar kernels or 166k with the Arm DSP backend, and on the NUCLEO-H753ZI (Cortex-M7) 72k on top of 137k, or 71k on top of 100k. The digits are 4 x 4 block counts rather than a sensor's raw readings, so this shows what the adaptation recovers for a gain and offset shift, not every kind of drift a real sensor has.

### Uncertainty on a stream

`make uncertainty` measures how well three scores from [`quncertainty.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/quncertainty.hpp) flag wrong predictions: max-softmax on the integer softmax, the logit margin, and the temporal `QTemporalUncertainty` score (Jensen-Shannon divergence, feature drift and class flips over the last four frames, with the margin as its confidence input), whose combiner was fitted on 22,938 frames of the training digits. The test digits are real; the stream is simulated, each digit seen for 6 frames with per-frame pixel noise, with no drift, a fixed drift (gain 0.6, offset +0.10), or drift episodes of 50 digits.

![Uncertainty scores on a simulated camera stream]({{ site.baseurl }}/assets/plots/onnx_digits_int8_uncertainty.png)

The temporal score has the highest AUROC in every condition (mean of 5 noise seeds): 0.950 with no drift against 0.939 for the margin and 0.891 for max-softmax, 0.929 against 0.917 and 0.904 under the fixed drift, and 0.924 against 0.912 and 0.891 in drift episodes. In accuracy the gain is small: abstaining on the least certain 10% of the frames in drift episodes keeps 96.4% accurate with the temporal score against 95.9% with either single-frame score. Most of the gain over max-softmax comes from the margin, since the int8 softmax saturates near a probability of 1. A threshold set to abstain on a tenth of the clean training frames abstains on 12.1% of clean test frames and on 25.8% under the fixed drift, so its abstention rate also works as a drift alarm. The noise, frame count and episodes are choices made for this demonstration, so these figures show the method on real digits rather than the gain to expect from a real camera stream.

[Source on GitHub](https://github.com/danmcleran/tinymind/tree/master/examples/onnx_digits_int8)
