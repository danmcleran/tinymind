---
title: On-Device Fine-Tuning
layout: default
parent: Training & Deployment
nav_order: 3
---

# On-Device Fine-Tuning

A model trained on the host meets data on the device that it never saw: a sensor ages, a user moves differently, a new class appears. Retraining the whole network on a microcontroller is expensive. It needs the training state for every layer and backpropagation through all of them. **Head-only fine-tuning** keeps the shipped model frozen and adapts only a small classifier on top of its embedding, from a few labelled samples, on the device.

tinymind provides two heads for this, both standalone layers that sit after any model that produces an embedding: an int8 pipeline (through the [mixed-precision bridges]({{ site.baseurl }}/architectures/mixed-precision)), a `QValue` network, or anything else.

| Head | Header | How it learns | RAM (32-value embedding, 6 classes, Q16.16) |
|---|---|---|---|
| `DenseHead` | `cpp/densehead.hpp` | SGD on a dense layer, softmax cross-entropy or squared error | 792 bytes |
| `PrototypeHead` | `cpp/prototypehead.hpp` | One running-mean embedding per class, nearest mean wins | 1,168 bytes |

Nothing is backpropagated through the frozen model, so there are no stored activations and no gradients for it. `DenseHead` fuses its update into the backward pass and keeps no gradient buffer, so its RAM is its parameters: (inputs&nbsp;+&nbsp;1)&nbsp;&times;&nbsp;outputs values. Neither head allocates.

## DenseHead

```cpp
#include "densehead.hpp"

typedef tinymind::QValue<16, 16, true> ValueType;
typedef tinymind::DenseHead<ValueType, 32, 6> HeadType;   // softmax cross-entropy

HeadType head;
head.loadWeights(shippedWeights, shippedBiases);  // the shipped head, kept in flash

// On the device, for each labelled sample:
backbone(sample, embedding);                       // frozen model -> 32 values
head.trainClass(embedding, label, learningRate);   // one SGD step

const size_t predicted = head.predict(embedding);
```

- **Loss policies.** `SoftmaxCrossEntropyHeadLoss` (the default) subtracts the largest logit before `exp`, so no fixed-point format overflows however large the logits grow. In fixed point it uses the exp lookup table: define `TINYMIND_USE_EXP_<I>_<F>` and link `lookupTables.cpp`. A class more than 6 behind the largest logit, beyond the table, gets probability 0, so a well-separated head stops moving instead of growing its logits until the format wraps. The softmax sums one value of up to 1 per class in the head's own type, so it can train at most 127 classes in Q8.8 and 32,767 in Q16.16. A `DenseHead` with more does not compile when it is trained; one that only predicts has no limit. If you call `SoftmaxCrossEntropyHeadLoss::probabilities()` yourself with more than its `MaximumNumberOfClasses`, the sum stops at the end of the format: every probability stays between 0 and 1, but together they add up to more than 1. `SquaredErrorHeadLoss` is a linear output with squared error. It needs no lookup table and holds at `TINYMIND_ENABLE_FLOAT=0`, `TINYMIND_ENABLE_STD=0`.
- **The step.** Each parameter moves by learning rate &times; (delta &times; input), rounded to nearest by `multiplyRoundNearest` as every trainable layer in tinymind does. There is no momentum.
- **Undoing an adaptation.** `loadWeights()` restores the shipped head bit for bit. Keep the shipped parameters in flash rather than spend RAM on a copy.
- **Adapting more than the head.** `train()` and `trainClass()` take an optional `inputDeltas` buffer that receives the gradient with respect to the embedding, computed before the update; `backward()` gives the same thing on its own. The gas sensor example uses it to train the biases of the backbone's last layer.
- **Range.** `QValue` wraps on overflow by default, but the head does not. A logit or an input gradient is summed in a wider integer and then limited to the format, and a weight that would leave the format stops at its end. `predict()` compares the sums before they are limited, so it picks the right class even when several logits are too large for the format. Training on limited values is less accurate, so keep the embedding and the logits well inside the format all the same: z-scored inputs and a Q16.16 head are the working recipe, and Q8.8 is too narrow for a wide head.

## PrototypeHead

```cpp
#include "prototypehead.hpp"

typedef tinymind::PrototypeHead<ValueType, 32, 6> PrototypeType;  // squared Euclidean

PrototypeType head;
backbone(sample, embedding);
head.learn(embedding, label);                     // fold into the class mean
const size_t predicted = head.predict(embedding);  // nearest prototype
```

- There is no learning rate and no epoch count. One pass over the labelled samples is the whole training.
- A class can be added on the device at any time, and a class never learned is never predicted. `predict()` returns the number of classes when nothing has been learned.
- `setMaximumCount(n)` caps each class's count. Past the cap the prototype becomes an exponential moving average with weight 1/n, so it keeps tracking a slowly drifting input instead of freezing on old samples. A fixed-point prototype keeps the remainder of each step, two bytes per value, so it follows even a slow drift at the largest cap: in Q8.8, a step is less than one unit of the format once n is above 256 times the distance to the sample.
- `setPrototype()` loads a shipped prototype with the weight it carries against new samples. `forget()` removes one class.
- `ManhattanDistance` replaces the default `SquaredEuclideanDistance` when multiplies are expensive.
- The embedding can lie anywhere in the format. `predict()` compares the distances of these two policies in a wider integer, so a narrow format such as Q8.8 still finds the nearest prototype when a squared distance is past its largest value; `distance()` then returns that largest value. A distance policy of your own is compared as it returns, so its result must fit the format.

## Which one, measured

The [gas sensor drift example]({{ site.baseurl }}/examples/gas_sensor_drift) adapts a Q16.16 128&nbsp;&rarr;&nbsp;32&nbsp;&rarr;&nbsp;6 classifier to a drifted batch from 1 to 20 labelled samples per class. On its synthetic data, batch 10 accuracy over 10 data seeds:

| Method | 1 per class | 5 per class |
|---|---|---|
| No adaptation | 0.770 &plusmn; 0.054 | 0.770 &plusmn; 0.054 |
| `PrototypeHead` | 0.987 &plusmn; 0.007 | 0.998 &plusmn; 0.002 |
| `DenseHead` | 0.937 &plusmn; 0.016 | 0.987 &plusmn; 0.005 |
| Backbone biases only | 0.881 &plusmn; 0.022 | 0.966 &plusmn; 0.015 |
| Biases + `DenseHead` | 0.942 &plusmn; 0.015 | 0.988 &plusmn; 0.005 |
| Re-normalized inputs (whole batch, unlabelled) | 0.929 &plusmn; 0.043 | 0.929 &plusmn; 0.043 |

How to choose:

- **Start with `PrototypeHead`** when the frozen model's embedding still separates the classes and they have only moved: drift, a new user, few-shot classes. It is the cheapest to run and was the most accurate here.
- **Use `DenseHead`** when the head must keep what it knew while it learns something new. After adapting to the drifted batch it still classified the original batch perfectly; the `PrototypeHead`, which moves its class means, did not (0.72 to 0.77 on average over the 10 seeds).
- **Adapt more than the head** when the embedding itself stops separating the classes. On this data it never did, so the biases added almost nothing. Published work on real data (TinyTL, MCUNetV3, BioTrain) finds that updating more than the last layer gives higher accuracy than the last layer alone.

## Memory, against training the whole network

For the gas example's network in Q16.16:

| Configuration | Bytes |
|---|---|
| Trainable `MultilayerPerceptron` 128&nbsp;&rarr;&nbsp;32&nbsp;&rarr;&nbsp;6 | 73,400 |
| Inference-only `MultilayerPerceptron` 128&nbsp;&rarr;&nbsp;32&nbsp;&rarr;&nbsp;6 | 20,032 |
| `DenseHead<Q16.16, 32, 6>` | 792 |
| `PrototypeHead<Q16.16, 32, 6>` | 1,168 |

An inference-only model plus a head adapts in 28% of the RAM that training the whole network takes. With an int8 backbone whose weights stay in flash, the head is most of the RAM that adaptation needs.

## Beyond the head: training the int8 layers

A head adapts what the backbone's embedding already separates. When the input itself shifts, the int8 layers under the head can train too, in their deployed form: [`qtrain.hpp`](https://github.com/danmcleran/tinymind/blob/master/cpp/qtrain.hpp) gives the backward pass and the SGD step for `QDense`, `QPointwiseConv2D`, `QPointwiseConv2DPerChannel` (what the importers emit for a dense layer), `QConv2D`, `QConv2DPerChannel` and `QDepthwiseConv2D`, with int8 weights and activations and int32 biases left as they are, and passes deltas through max and average pools (`QMaxPoolBackward`, `QAvgPoolBackward`).

```cpp
#include "qtrain.hpp"

typedef tinymind::QBackward<LayerType, float> Backward;    // or double, or a QValue
// Built on the host from the model's scales: s_x, 1 / s_x, s_w[c], 1 / s_w[c].
const tinymind::QTrainScales<float> scales = {sx, 1.0f / sx, weightScales, inverseWeightScales};

// deltas = -dL/d(output), in real units, from the head's backward() or the next layer.
tinymind::qMaskSaturatedDeltas(layerOutput, requantizers, pixels, channels, deltas);
Backward::inputDeltas(weights, scales, deltas, inputDeltas);          // before the weights change
Backward::updateBiases(biases, scales, deltas, learningRate);
Backward::updateWeights(weights, layerInput, inputZeroPoint, scales, deltas, learningRate,
                        selectedChannels, selectedCount);             // nullptr: every channel
```

- **The real gradient, written in integer units.** The layer is treated as its dequantized self, so a delta is the one float training would see. A step is taken in real units, then written into the parameter's own units: `b_q += round(lr x sum(delta) / (s_x s_w))` and `W_q += round(lr x sum(delta x x) / s_w)`. In the integer parameter's units this is the step of Quantization-Aware Scaling (Lin et al., "On-Device Training Under 256KB Memory", 2022), which scales the integer gradients by `s_w^-2` and `(s_w s_x)^-2` so that SGD on the int8 graph behaves like SGD in float.
- **Sparse updates.** What trains is the caller's choice: biases alone (they need no stored input activation), or the weights of selected layers or selected output channels. Backpropagating to a layer needs the int8 outputs of the layers above it, for the mask.
- **Clamps.** A requantized output is a clamp of the accumulator, and a fused ReLU or ReLU6 is the same clamp. `qMaskSaturatedDeltas` zeroes the delta of every output on its clamp, which is ReLU's derivative for a fused ReLU and the straight-through estimator with a saturation mask otherwise.
- **Rounding.** The learning-rate product rounds to nearest (`multiplyRoundNearest`), and so does the integer step, so a weight step under half an LSB is lost. Weights saturate to [-127, 127], biases to int32.

`unit_test/quantization` checks the input deltas and the updated weights and biases against PyTorch's autograd on the dequantized layers (`gen_qtrain_golden.py`: dense, pointwise over 9 pixels, convolutions and depthwise layers padded and strided, max and average pools with ties and padding, saturation), in double, float and Q16.16, and trains an int8 layer to a target through its biases alone and through two of its weight channels.

### A generated backward()

The ONNX, TFLite and PyTorch code generators write the backward pass for a whole imported model. Name the layers to train (`trainable={"conv5": [0, 2], "fc7": "weights"}` from Python, or `--train conv5=0,2 --train fc7=weights` on the TFLite importer's command line) and `model.hpp` gains:

```cpp
static mymodel::ModelTrainable params;                       // the trained parameters, in RAM
static mymodel::ModelTrainValue deltas[mymodel::kModelDeltaSize];
mymodel::initTrainable(params);                              // the shipped values

mymodel::forward(params, input, output, arena);
mymodel::crossEntropyDeltas(output, label, deltas);          // for a softmax model
mymodel::backward(params, input, output, arena, deltas, 0.05f);
```

Deltas are float, double, or a fixed-point `QValue` (`train_value_type="q12.20"`), for parts without an FPU. `backward()` walks from the logits down to the earliest trained layer, through every dense, convolution, depthwise, pooling, ReLU and residual `Add` layer on a path from a trained layer to the logits (a tensor read by several of them takes the sum of their deltas), masking every clamp, passing deltas down with the current weights and stepping every trained bias and weight. The tensors it reads stay live in the arena after `forward()`. On the TFLite digits model, training the last convolution's biases and two of its channels and the dense layer keeps 1,416 bytes of parameters in RAM and 1,088 bytes of float delta scratch, and the arena stays 1,536 bytes. Each step of the generated code gives the parameters PyTorch's autograd gives on the dequantized model, checked in `apps/import_onnx`'s tests.

### Which layers to train, measured

The [int8 on-device training example]({{ site.baseurl }}/examples/int8_on_device_training) trains the int8 digits model after its input shifts, six ways, over 10 draws of the labelled shots. Which update wins depends on the shift. After a photometric change (blur, black level, gain), training the biases alone recovers the most, 73.8% to 91.7% at 10 shots per class, keeps 94.9% on the original digits, and trains 136 bytes. When the image also moves by a pixel, the biases reach only 51.9%, and the biases with the head (77.8%) or a sparse update of a quarter of the pointwise channels with the head (77.2%) beat the head alone (67.1%); training every bias through the residual trunk as well adds a little (79.1%) and needs 6 KB of deltas. On a 100 MHz Cortex-M4 a training step is the 4.4 ms inference plus 0.7 to 2.0 ms of `backward()` (3.0 ms through the residual trunk); on a 32 MHz Cortex-M0+, without an FPU, the float deltas cost 52 to 137 ms, and q12.20 fixed-point deltas (`train_value_type="q12.20"`, no floating point at all) 12.5 to 38 ms, with the same accuracy to within 1.8 points.

## What the application still owns

- **Saving the adapted head.** Writing it to flash, how often, and the wear that causes are the application's decisions; the heads only expose their parameters.
- **Forgetting.** A few samples can overwrite what the shipped head knew. Keep a handful of samples from the original classes and train on them alongside the new ones, or reload the shipped head when adaptation goes wrong.
- **Label quality.** Every method here trusts its labels; a wrong label on the device is a wrong update.
