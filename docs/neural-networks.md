---
title: Neural Networks
layout: default
nav_order: 2
---

# Neural Networks

Years ago, I began writing C++ template libraries with the goal of instantiating and running neural networks and machine learning algorithms within embedded systems. I did not have an FPU (floating point unit), GPU (graphics processing unit), or any vectorized instructions(e.g. SIMD) at my disposal so I needed to ensure I could run these algorithms with only a very simple CPU. Memory to store code and data was also highly constrained in my environment. I didn't have room to store code and data that I wasn't going to use.

My inspiration for these libraries was Andrei Alexandrescu's [Modern C++ Design](https://en.wikipedia.org/wiki/Modern_C%2B%2B_Design). This book was my first exposure to the power of C++ templates and [template metaprogramming](https://en.wikipedia.org/wiki/Template_metaprogramming). In the book he describes how to design your code using policy classes as template parameters to customize behavior. This fit my needs perfectly since I wanted the code to be scalable from one problem to the next (e.g. resolution, activation function(s), etc.) I also used this technique to make the code within these libraries as small and efficient as possible.

# Overview

Neural networks within [tinymind](https://github.com/danmcleran/tinymind) are implemented using C++ templates and customized via template parameters, both types as well as policy classes. Since the code is implemented using C++ templates, this allows us to instantiate neural networks within a very small code and data footprint. You only compile what you need and do not have to lug around a huge runtime library which contains a bunch of code you may never use. You can define a very specific set of neural network(s) for a very specific set of type(s) and that's all you pay for.

## Compile-Time Specialization: You Only Pay for What You Use

Traditional ML frameworks (TensorFlow Lite, ONNX Runtime, etc.) ship a runtime interpreter that supports every possible layer type, activation function, and data type. You link this entire runtime even if you only use a fraction of it. On embedded systems with 16-64 KB of flash, this overhead alone can consume the entire budget.

tinymind takes the opposite approach. Because everything is a C++ template, the compiler generates machine code only for the exact configuration you instantiate:

- **Using only tanh activation?** Only the tanh lookup table is compiled (192 bytes for Q8.8). Sigmoid, exp, and log tables are excluded entirely.
- **Inference only (no training)?** Set `IsTrainable=false` and all backpropagation code, gradient storage, and delta weight tracking are eliminated. A 1,008-byte trainable MLP becomes a 360-byte inference engine -- a 64% reduction.
- **Where the weights are.** A `NeuralNetwork` holds its weights, so they take RAM even with `IsTrainable=false`: loading them from a constant array copies them out of flash. A 32-64-8 network in Q8.8 takes about 5.5 KB of RAM for inference and 21.5 KB for training. If the weights do not fit in RAM and the device does not train, use the int8 layers (`QDense`, `QConv2D` and the others), which read constant weights where they are, and need RAM only for activations.
- **Single hidden layer?** Multi-layer management code is never generated.
- **No recurrent connections?** LSTM/GRU gate logic is never compiled.

This is why a complete XOR neural network (code + data + lookup tables) fits in [under 4KB]({{ site.baseurl }}/getting-started/xor-under-4kb) and a Q-learner fits in [under 1KB]({{ site.baseurl }}/getting-started/q-learning-under-1kb). There is no minimum library overhead -- the floor is determined entirely by your network's topology and type.

## Neural Network Template Parameters

The primary neural network template is `NeuralNetwork`, which supports heterogeneous hidden layer sizes via the `HiddenLayers<N0, N1, ...>` variadic template. `MultilayerPerceptron` is a convenience alias for `NeuralNetwork` with uniform hidden layers.

```cpp
template<
        typename ValueType,
        size_t NumberOfInputs,
        typename HiddenLayersDescriptor,
        size_t NumberOfOutputs,
        typename TransferFunctionsPolicy,
        bool IsTrainable = true,
        size_t BatchSize = 1,
        bool HasRecurrentLayer = false,
        hiddenLayerConfiguration_e HiddenLayerConfig = NonRecurrentHiddenLayerConfig,
        size_t RecurrentConnectionDepth = 0,
        outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
        >
class NeuralNetwork
{
...
```

**ValueType** - The underlying value type used by the neural network. It could be: int, float, or some other user-defined type like a QValue type. Any type will work as long as it supports the required operators.

**NumberOfInputs** - Number of input neurons in the neural network.

**HiddenLayersDescriptor** - A `HiddenLayers<N0, N1, ...>` type specifying the number of neurons in each hidden layer. Each layer can have a different size (e.g., `HiddenLayers<16, 8, 4>`). For uniform layers, the `MultilayerPerceptron` alias accepts the traditional `NumberOfHiddenLayers` and `NumberOfNeuronsInHiddenLayers` scalar parameters.

**NumberOfOutputs** - Number of output neurons in the neural network.

**TransferFunctionsPolicy** - Policy class which provides certain functionality the neural network needs: Random number generation, initial weight values, neural network activation functions, etc.

**IsTrainable** - Compile time flag to indicate whether or not the neural network is trainable. Non-trainable neural networks consume less space as code and data required for trainable neural networks is not compiled into the binary image. tinymind neural networks can have their weights, biases, etc. loaded from the outside world so that non-trainable neural networks can have their values initialized to trained ones. Training neural networks offline and instantiating untrainable neural networks within the embedded device can save a lot of code and data space.

**BatchSize** - Mini-batch size for trainable neural networks. Each `trainNetwork` call computes its sample's gradient; with `BatchSize` = B the gradients of B consecutive calls are summed, and on the B-th call the weights (biases included) move once by the mean gradient, rounded to nearest. In fixed point the sum is limited to the format. `BatchSize` = 1 updates on every call.

**HasRecurrentLayer** - Compile time flag which configures the neural network's hidden as either purely feed-forward or recurrent.

**HiddenLayerConfig** - Hidden layer configuration parameter to choose between: Feed-forward, simple recurrent, GRU, or LSTM hidden layer type.

**RecurrentConnectionDepth** - 0 for a feed-forward network. A recurrent network must use 1: its recurrent layer holds h_{t-1}, one step back. Other values fail to compile, because deeper histories are not implemented.

**OutputLayerConfiguration** - Output layer configuration which configures the neural network's output layer as either feed forward or classifier type.

### MultilayerPerceptron Alias

`MultilayerPerceptron` is a backward-compatible alias for `NeuralNetwork` with uniform hidden layers:

```cpp
// These two are equivalent:
typedef tinymind::MultilayerPerceptron<ValueType, 2, 1, 3, 1, TF> MyNN;
typedef tinymind::NeuralNetwork<ValueType, 2, tinymind::HiddenLayers<3>, 1, TF> MyNN;
```

### Usage Examples

```cpp
// Single hidden layer with 5 neurons
typedef tinymind::NeuralNetwork<ValueType, 2, tinymind::HiddenLayers<5>, 1,
    TransferFunctionsType> SingleLayerNN;

// Two hidden layers: 8 neurons then 4 neurons
typedef tinymind::NeuralNetwork<ValueType, 2, tinymind::HiddenLayers<8, 4>, 1,
    TransferFunctionsType> TwoLayerNN;

// Three hidden layers: 16 -> 8 -> 4
typedef tinymind::NeuralNetwork<ValueType, 2, tinymind::HiddenLayers<16, 8, 4>, 1,
    TransferFunctionsType> ThreeLayerNN;
```

### Picking a class

After `feedForward()`, `getLearnedValues()` returns the output layer's activations and `getOutputPreActivations()` returns the logits underneath them, recomputed from the last hidden layer so they match the output layer bit for bit. A classifier should call `getPredictedClass()`, the argmax of the logits (ties go to the lower index), rather than take the argmax of `getLearnedValues()`. The fixed-point sigmoid lookup table is flat beyond ±6, so every confident output reads the same value there and an argmax over them can only take the first. In `gas_sensor_drift` that tied 10% of the batch-10 samples and cost 3.9 points of batch-10 accuracy (mean over 10 seeds, better on every one). Because the output activation is monotonic, the logits give the same order as the activations wherever the activations do not tie, so nothing else changes.

`NeuralNetwork` is also the base class for the recurrent network templates: `LstmNeuralNetwork`, `GruNeuralNetwork`, `ElmanNeuralNetwork`, and `RecurrentNeuralNetwork`. See the [LSTM and GRU Recurrent Networks]({{ site.baseurl }}/architectures/lstm-gru) page for details.

# Training Policies

The `TransferFunctionsPolicy` template parameter now supports additional optional policies for controlling the training process. These are extracted via SFINAE traits, so existing code that doesn't use them compiles unchanged:

```cpp
typedef tinymind::FixedPointTransferFunctions<
    ValueType,
    RandomNumberGeneratorPolicy,          // weight initialization RNG
    HiddenNeuronActivationPolicy,         // e.g. TanhActivationPolicy
    OutputNeuronActivationPolicy,         // e.g. SigmoidActivationPolicy
    NumberOfOutputNeurons,                // default: 1
    NetworkInitializationPolicy,          // default: DefaultNetworkInitializer
    ErrorCalculatorPolicy,                // default: MeanSquaredErrorCalculator
    ZeroTolerancePolicy,                  // default: ZeroToleranceCalculator
    GradientClippingPolicy,               // default: NullGradientClippingPolicy
    WeightDecayPolicy,                    // default: NullWeightDecayPolicy
    LearningRateSchedulePolicy,           // default: FixedLearningRatePolicy
    OptimizerPolicy                       // default: NullOptimizerPolicy (SGD)
> TransferFunctionsType;
```

For the weight initialization, `tinymind::UniformRandomWeights<ValueType>` (`cpp/random.hpp`) draws from [-0.5, 0.5) in any signed Q format, `float` or `double`. Every run draws the same weights unless you call its `seed()` first. A `float` or `double` network takes its transfer functions from `cpp/floatingPointTransferFunctions.hpp`, which also holds the activation policies for both types.

The new training policies include:
- **Gradient clipping** (`GradientClipByValue`) -- clamps gradients to prevent overflow
- **L2 weight decay** (`L2WeightDecay`) -- ridge regularization
- **Learning rate scheduling** (`StepDecaySchedule`) -- multiplicative decay at intervals
- **Optimizers** (`AdamOptimizer`, `RmsPropOptimizer`) -- adaptive per-parameter learning rates

With the default SGD optimizer each weight moves by `learningRate x gradient + momentumRate x (last delta) + accelerationRate x (the delta before)`; `DefaultNetworkInitializer` sets 0.25, 0.5 and 0.0625 in every Q format that has these values. In one with fewer than four fractional bits the last one is 0, and one without 0.25 is refused at compile time. In fixed point these products are rounded by fixed rules (`include/tinymind_rounding.hpp`, QValue overloads in `qformat.hpp`), whatever the format's rounding policy; the standalone layers (`Conv1D`, `Conv2D`, `DepthwiseConv2D`, `PointwiseConv2D`, `SelfAttention1D`, `BatchNorm1D`, `BinaryDense`, `TernaryDense`) round their `learningRate x gradient` step the same way:

- **Gradient step: to nearest, ties away from zero** (`multiplyRoundNearest`). The default `TruncatePolicy` floors, so a step smaller than one LSB was 0 when positive and a full -1 LSB when negative, and every weight with a small gradient drifted down by about half an LSB per step. In Q8.8 that swamps the gradient: the `xor` example built in Q8.8 trained on 25 of 100 seeds with it and on 100 of 100 without. In Q16.16 it is smaller but not harmless: `har_activity`'s learning rate had been tuned against it, and once the bias was gone it needed 0.1 instead of 0.05. Rounding toward zero also removes the drift but loses every step below one LSB; to nearest only steps below half an LSB are lost.
- **Momentum terms: toward zero** (`multiplyRoundTowardZero`). A delta that no gradient refreshes must decay to exactly zero. Rounded with the format's own policy (or to nearest), 0.5 x (+1 LSB) rounds back up to +1 LSB under `RoundUpPolicy` (and 0.5 x (-1 LSB) back down under `TruncatePolicy`), which kept every such weight drifting by an LSB per step and made long recurrent training runs saturate.

`AdamOptimizer`, `RmsPropOptimizer` and `L2WeightDecay` follow the same idea: each step is formed at full width and rounded to nearest once (`detail::RoundedOnce` in `widearithmetic.hpp`), and only Adam's first moment decays toward zero, for the reason given for momentum. So does the Q-learning update.

Momentum is still a hyperparameter: an effective step of about `learningRate / (1 - momentumRate)` is too large for some tasks, and `har_activity`, `lstm_sinusoid` and `lstm_sinusoid_float` train with plain SGD.

See the [Advanced Training Techniques]({{ site.baseurl }}/training/training-techniques) page for detailed documentation and examples.

# Training a Pipeline of Layers

The standalone layers (convolutions, self-attention, pooling, upsampling, batch normalization, dropout, binary and ternary dense layers) can stand in front of a `NeuralNetwork` or a `DenseHead` and train with it. They share one convention:

- A **delta** is minus the derivative of the loss. At the end of the pipeline that is `target - output`; anywhere else it is what the next layer passed back.
- `backward()` takes the deltas of a layer's output, forms the gradients of its weights and writes the deltas of its input.
- `updateWeights(learningRate)` adds the learning rate times the gradient, so the **learning rate is positive**. With a negative one the loss rises.

`trainNetwork()` updates the network's own weights, and `getInputDeltas()` then returns the deltas of its inputs, formed from the weights before that update. Call `backward()` on every layer before you update any of them.

```cpp
#include "conv2d.hpp"
#include "selfattention1d.hpp"
#include "neuralnet.hpp"

typedef tinymind::Conv2D<double, 1, 12, 1, 1, 3, 1, 1, 3> Conv;      // 12 samples to 10 steps of 3 channels
typedef tinymind::SelfAttention1D<double, 10, 3, 3> Attention;       // 10 steps of 3 values
typedef tinymind::NeuralNetwork<double, 30, tinymind::HiddenLayers<6>, 2, TransferFunctions> Network;

// Forward
conv.forward(input, features);
attention.forward(features, attended);
network.feedForward(attended);

// Backward, from the loss to the input
double attendedDeltas[Attention::OutputSize], featureDeltas[Conv::OutputSize];
network.trainNetwork(target);
network.getInputDeltas(attendedDeltas);
attention.backward(attendedDeltas, featureDeltas);
conv.backward(featureDeltas, input, nullptr);   // nothing in front of it needs deltas

attention.updateWeights(0.01);
conv.updateWeights(0.01);
```

`Conv1D` writes its output filter by filter and `SelfAttention1D` reads step by step, so between those two, swap the axes of the outputs and, on the way back, of the deltas; the channel-last 2D layers need no swap. A network with `BatchSize` above 1 updates itself once per batch, but the standalone layers do not accumulate gradients: each `backward()` replaces them. With a recurrent network the input deltas cover the current time step, as its own training does. `IsTrainable = false` leaves the backward pass out, and a call to it, to `trainNetwork()` or to a setter of a training rate does not compile.

`KolmogorovArnoldNetwork`, `MixtureOfExperts`, `Anfis` and `FFT1D` have no deltas for their inputs, so nothing in front of them can be trained through them.

# How a Fixed-Point Sum Is Formed

Every weighted sum, in the forward pass and in training, is formed exactly in a wider integer, rounded to the nearest value of the format once, and limited to the format (`detail::ExactSum` in `cpp/widearithmetic.hpp`). A sum that does not fit becomes the largest or smallest value instead of wrapping. The value type's own rounding and overflow policies apply to the code you write with `QValue`, not to these sums.

Up to v29.6 each product was rounded with the value type's policy before it was added. The default policy rounds down, so every sum came out too small by about half a step per term, and a sum outside the format wrapped. Results therefore differ from earlier versions in their last bits, and a network trained in a narrow format can differ by more. A learning rate that was tuned against the old arithmetic may need tuning again: `har_activity` went from 0.1 to 0.15.

The same holds outside the sums. No layer, activation, loss, optimizer or network wraps, whatever its inputs, weights and learning rate; a result that does not fit becomes the nearest value the format has. `unit_test/overflow` checks it with values from the whole range of several formats. Three consequences are worth knowing:

- GELU and SiLU beyond the range of the sigmoid table return their limits, `x` above it and 0 below it.
- Adam and RMSprop limit a gradient to the largest value whose square fits the format (11.3 in Q8.8, 181 in Q16.16). They divide the gradient by the root of its mean square, so the step is about as large as it would be without the limit.
- Your own arithmetic with `QValue` still wraps, unless the type has `MinMaxSaturatePolicy`. To find the place, build a test with `TINYMIND_CHECK_QVALUE_OVERFLOW=1` and define `void tinymind::onQValueOverflow()`: every operator whose result does not fit calls it. A breakpoint or an `abort()` there shows the expression.

The exact sum has a price on a microcontroller. Instruction counts for a 16-16-4 network, before and after, from an emulated Cortex-M with GCC 13.2:

| Target | Format | One prediction, `-O2` | One prediction, `-Os` |
|---|---|---|---|
| Cortex-M4 | Q8.8 | 3,348 → 2,772 | 14,529 → 3,192 |
| Cortex-M4 | Q16.16 | 3,266 → 4,662 | 17,022 → 7,928 |
| Cortex-M0+ | Q8.8 | 4,156 → 5,252 | 15,536 → 8,181 |
| Cortex-M0+ | Q16.16 | 6,484 → 12,308 | 18,828 → 15,054 |

One training step takes 1.4 to 1.7 times as many instructions as before at `-O2`, and 0.5 to 0.8 times as many at `-Os`. At `-O3` the difference is larger, because the old sums were unrolled into very little code: on a NUCLEO-F411RE (Cortex-M4), an 8-4-8 network in Q16.16 went from 539 to 1,236 cycles for a prediction and from 5,336 to 7,852 for a training step. With 8-bit weights and activations, the int8 layers (`cpp/q*.hpp`) are faster and smaller than any Q format.

# Activation Functions

tinymind supports the following activation functions, all available for both fixed-point (via lookup tables) and floating-point:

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

ELU uses the exp lookup table for fixed-point types and `std::exp` for `float`/`double`. GELU approximates `x * sigmoid(1.702 * x)` using the existing sigmoid lookup table. SiLU computes `x * sigmoid(x)` and is used internally by KAN edge functions.

- **Capped ReLU** takes the cap as a whole number, `CappedReluActivationPolicy<ValueType, 6>` for ReLU6, for fixed-point and floating-point types alike. Its derivative is 0 at and beyond the cap.
- **GELU**'s derivative is a function of the pre-activation, not of the output (GELU is not one-to-one below zero). Feed-forward and Elman hidden layers and the feed-forward output layer keep each neuron's pre-activation when their policy is GELU and pass it to the derivative; LSTM layers reject GELU at compile time. Other policies' derivatives are taken at the output, and their layers store nothing extra.
- **Softmax** is the output of `ClassifierOutputLayerConfiguration` and trains with cross-entropy loss: the output delta is `target - output`. The largest score is subtracted before `exp`, so large scores do not overflow. In fixed point a class more than 6 behind the largest gets probability 0, and the type must be able to sum one value of up to 1 per class: at most 127 classes in Q8.8 and 32,767 in Q16.16. A network with more outputs does not compile. GELU and Softmax use `std::exp` for `float`/`double`.

### Accuracy of the fixed-point softmax

In fixed point, the largest probability can come out too high, and the more classes a network has, the further off it can be. A class 6 or more behind the largest score (in Q8.8, about 5.5) gets probability 0, although its true share can be up to 0.0025 of the largest one (in Q8.8, 0.004). One such class hardly matters, but many of them together do.

| Classes | Largest error, Q16.16 | Largest error, Q8.8 |
|---|---|---|
| 2 | 0.003 | 0.010 |
| 10 | 0.022 | 0.037 |
| 30 | 0.067 | 0.106 |
| 100 | 0.197 | 0.287 |

These are the largest errors found by comparing `SoftmaxActivationPolicy` with the exact softmax on 50,000 random rows per format and number of classes, and on rows in which every class but one has the same score. In the worst Q16.16 row with 100 classes, 99 of them are 6 behind the largest, which gets 1.0 where 0.80 is right.

The predicted class does not suffer: no class gets a larger probability than the one with the largest score. The error matters if your code uses the probability itself, for example to reject uncertain predictions. With many classes, choose such a threshold from the probabilities that the fixed-point network gives on calibration data, not from those of the float model. `DenseHead` has the same softmax and the same errors.

For the Rust port of this library, bounds on the error are [proved for any number of classes](https://danmcleran.github.io/tinymind-rattle/what-is-proved#how-close-the-probabilities-are-to-the-true-softmax).

# Additional Network Types

Beyond the feed-forward and recurrent architectures described above, tinymind also provides:

- **[Kolmogorov-Arnold Networks]({{ site.baseurl }}/architectures/kan)** -- learnable B-spline activation functions on edges
- **[Convolutional and Pooling Layers]({{ site.baseurl }}/architectures/conv-pooling)** -- Conv1D, MaxPool1D, AvgPool1D, BatchNorm1D, Dropout, plus Conv2D / DepthwiseConv2D / PointwiseConv2D and 2D pooling (MaxPool2D, AvgPool2D, GlobalAvgPool2D)
- **[Linear Self-Attention]({{ site.baseurl }}/architectures/self-attention)** -- SelfAttention1D with ReLU kernel feature map
- **[Quantized Neural Networks]({{ site.baseurl }}/architectures/quantized-networks)** -- BinaryDense and TernaryDense layers
