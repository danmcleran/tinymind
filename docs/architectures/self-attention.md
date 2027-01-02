---
title: Linear Self-Attention
layout: default
parent: Architectures
nav_order: 5
---

# Linear Self-Attention

> **Real-world use:** a wearable gesture sensor fuses several IMU channels over a short motion window, learning which channel matters at each timestep. The ReLU-kernel linear attention does this at O(N) cost instead of the quadratic cost of softmax attention, so a Cortex-M0 keeps up at sensor rates with no exponential or division on the inference path.

tinymind provides `SelfAttention1D`, a standalone composable layer that implements linear self-attention for sequence processing. It uses a ReLU kernel feature map instead of softmax, reducing complexity from O(N^2 * D) to O(N * D * P + N * P^2) and eliminating the need for exponential or division operations -- making it practical for fixed-point targets.

## Why Linear Attention?

Standard self-attention computes:

```
Attention(Q, K, V) = softmax(Q * K^T / sqrt(d)) * V
```

The `Q * K^T` product creates an N x N matrix, which is O(N^2) in both compute and memory. On an MCU with kilobytes of SRAM, this is infeasible for any non-trivial sequence length.

Linear attention replaces softmax with a kernel feature map `phi()` and reorders the computation:

```
Standard:  (phi(Q) * phi(K)^T) * V    -- O(N^2 * P) -- N x N intermediate
Linear:    phi(Q) * (phi(K)^T * V)    -- O(N * P^2) -- P x P intermediate
```

By computing `K^T * V` first (a P x P matrix, where P = ProjectionDim), the N x N matrix is never formed. When P << N, this is a massive reduction.

tinymind uses `phi(x) = ReLU(x)`, which:
- Is already a native activation function in the library
- Requires no lookup tables, no exp, no division
- Works identically for both float and Q-format fixed-point types
- Guarantees non-negative keys and queries (required for valid attention kernels)

## Template Declaration

```cpp
template<
    typename ValueType,
    size_t SequenceLength,
    size_t EmbeddingDim,
    size_t ProjectionDim>
class SelfAttention1D
```

**Template Parameters:**
- `ValueType` -- Numeric type (`QValue`, `float`, or `double`)
- `SequenceLength` -- Number of input time steps (N)
- `EmbeddingDim` -- Input feature dimension per time step (D)
- `ProjectionDim` -- Dimension of Q, K, V projections (P)

**Static Properties:**
- `InputSize = SequenceLength * EmbeddingDim`
- `OutputSize = SequenceLength * ProjectionDim`
- `WeightsPerProjection = EmbeddingDim * ProjectionDim`
- `TotalWeights = 3 * WeightsPerProjection` (W_q, W_k, W_v)
- `TotalBiases = 3 * ProjectionDim` (b_q, b_k, b_v)

## Forward Pass

The forward pass performs five steps:

```
Q' = ReLU(X * W_q + b_q)     N x P    -- query projection
K' = ReLU(X * W_k + b_k)     N x P    -- key projection
V  = X * W_v + b_v            N x P    -- value projection (no activation)
KV = K'^T * V                 P x P    -- associative product
Out = Q' * KV                 N x P    -- attended output
```

All operations are matrix multiplications and ReLU -- both of which Q-format handles natively. There is no softmax, no exponential, and no division in the forward pass.

## Example: Floating-Point

```cpp
#include "selfattention1d.hpp"

// 4 time steps, 2-dim embedding, 2-dim projections
tinymind::SelfAttention1D<double, 4, 2, 2> attn;

// Set W_q = W_k = W_v = identity
for (size_t proj = 0; proj < 3; ++proj)
{
    attn.setProjectionWeight(proj, 0, 0, 1.0);
    attn.setProjectionWeight(proj, 0, 1, 0.0);
    attn.setProjectionWeight(proj, 1, 0, 0.0);
    attn.setProjectionWeight(proj, 1, 1, 1.0);
}

double input[8] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
double output[8];

attn.forward(input, output);
// With identity projections on positive input:
// Q' = K' = V = X, KV = X^T * X, Out = X * (X^T * X)
```

## Example: Fixed-Point (Q16.16)

```cpp
#include "selfattention1d.hpp"

typedef tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> ValueType;
tinymind::SelfAttention1D<ValueType, 4, 2, 2> attn;

// Set identity projections
for (size_t proj = 0; proj < 3; ++proj)
{
    attn.setProjectionWeight(proj, 0, 0, ValueType(1, 0));
    attn.setProjectionWeight(proj, 0, 1, ValueType(0));
    attn.setProjectionWeight(proj, 1, 0, ValueType(0));
    attn.setProjectionWeight(proj, 1, 1, ValueType(1, 0));
}

ValueType input[8];
input[0] = ValueType(1, 0); input[1] = ValueType(2, 0);
input[2] = ValueType(3, 0); input[3] = ValueType(4, 0);
input[4] = ValueType(5, 0); input[5] = ValueType(6, 0);
input[6] = ValueType(7, 0); input[7] = ValueType(8, 0);

ValueType output[8];
attn.forward(input, output);
```

## Pipeline: Conv1D + Self-Attention

Self-attention pairs naturally with Conv1D for sensor processing pipelines where Conv1D extracts local features and self-attention models temporal dependencies:

```cpp
#include "conv1d.hpp"
#include "selfattention1d.hpp"
#include "neuralnet.hpp"

// Conv1D: extract features from 128-point sensor input
typedef tinymind::Conv1D<double, 128, 5, 2, 4> ConvType;
// Output: 62 positions x 4 filters = 248 values

// Self-attention: model dependencies across 62 time steps
typedef tinymind::SelfAttention1D<double, 62, 4, 4> AttnType;
// Output: 62 x 4 = 248 values

ConvType conv;
AttnType attn;

double sensorData[128];
double convOut[ConvType::OutputSize];
double attnInput[62 * 4]; // reshaped from filter-major to time-step-major
double attnOut[AttnType::OutputSize];

conv.forward(sensorData, convOut);

// Reshape conv output (filter-major) to attention input (time-step-major)
for (size_t t = 0; t < 62; ++t)
    for (size_t f = 0; f < 4; ++f)
        attnInput[t * 4 + f] = convOut[f * 62 + t];

attn.forward(attnInput, attnOut);

// Feed into classifier
classifier.feedForward(attnOut);
```

## Backward Pass and Training

`SelfAttention1D` supports full backpropagation via `backward()` and SGD weight updates. Deltas are minus the derivative of the loss (`target - output`, or what the next layer passes back), so the learning rate is positive:

```cpp
// After forward pass
double outputDeltas[AttnType::OutputSize]; // from the next layer, such as NeuralNetwork::getInputDeltas()
double inputDeltas[AttnType::InputSize];   // for the layer in front

attn.backward(outputDeltas, inputDeltas);
attn.updateWeights(0.01);
```

`computeGradients(outputDeltas)` does the same without the input deltas. [Training a Pipeline of Layers]({{ site.baseurl }}/neural-networks#training-a-pipeline-of-layers) shows a convolution, attention and a network trained together.

The backward pass computes gradients for all three projection matrices (W_q, W_k, W_v) and their biases by backpropagating through the linear attention computation.

## Weight Accessors

Weights can be accessed by flat index or by projection/row/column:

```cpp
// Structured access: projection (0=Q, 1=K, 2=V), row, column
attn.setProjectionWeight(0, row, col, value);  // W_q
attn.setProjectionWeight(1, row, col, value);  // W_k
attn.setProjectionWeight(2, row, col, value);  // W_v

// Bias access: projection, index
attn.setProjectionBias(0, idx, value);  // b_q
attn.setProjectionBias(1, idx, value);  // b_k
attn.setProjectionBias(2, idx, value);  // b_v

// Flat access (for serialization)
attn.setWeight(flatIndex, value);
attn.setBias(flatIndex, value);
```

## Memory Footprint

All storage is statically allocated. The total footprint includes weights, gradients, biases, and cached intermediate values for backpropagation:

| Component | Count | Purpose |
|---|---|---|
| W_q, W_k, W_v | 3 * D * P | Projection weights |
| Gradients | 3 * D * P | Weight gradients |
| b_q, b_k, b_v | 3 * P | Projection biases |
| Bias gradients | 3 * P | Bias gradients |
| Input cache | N * D | Cached for backward pass |
| Q', K', V | 3 * N * P | Projection outputs |
| KV | P * P | Associative product |

**Total values = 6*D*P + 6*P + N*D + 3*N*P + P^2**

The gradients and the input cache are for training only. Pass `false` as the last template parameter, `IsTrainable`, and the layer does not have them: **3*D*P + 3*P + 3*N*P + P^2** values. Training such a layer does not compile.

### Recommended Configurations

| Target | ValueType | N | D | P | Weights | RAM, trainable | RAM, inference only |
|---|---|---|---|---|---|---|---|
| Small MCU (Cortex-M0, 8-32KB) | Q8.8 | 16 | 8 | 4 | 96 | 1,104 bytes | 632 bytes |
| Mid-range MCU (Cortex-M4, 64-256KB) | Q16.16 | 32 | 16 | 8 | 384 | 8.4 KB | 4.8 KB |
| Large MCU (Cortex-M7, 256KB+) | Q16.16 | 64 | 32 | 16 | 1,536 | 33.4 KB | 19.2 KB |

## Q-Format Considerations

### Range

Each sum is formed exactly, in an integer wide enough for every product, and then rounded to the format once. A sum that does not fit the format becomes its largest or smallest value. Nothing wraps, whatever the format's own rounding and overflow policies are, but a limited value is still a wrong one, so the values should stay in range:

| Sum | Terms | Stays in the format when |
|---|---|---|
| Projections `Q`, `K`, `V` | `D` products and a bias | the weighted sum of one time step is in range |
| `K'^T V` | `N` products, one per time step | `N * mean(K' * V)` is in range |
| Output | `P` products | the weighted sum of a row of `K'^T V` is in range |

The middle one is the one to watch, because it grows with the sequence length. In Q8.8 (up to 128) a sequence of 32 steps leaves the format as soon as `K'` and `V` average 2. In Q16.16 (up to 32768) the same sequence has room for averages of 32.

**Use Q16.16 unless you have checked the ranges of your inputs and weights.**

### Why No Softmax?

Softmax requires:
1. Exponential function (exp) for each element
2. Sum across the sequence
3. Division to normalize

In fixed-point, all three are expensive and introduce quantization noise. Linear attention with ReLU avoids all of them -- the entire forward pass is multiply-accumulate plus ReLU comparison, both of which Q-format handles natively with no lookup tables.

## Performance Estimates

### ARM Cortex-A53 (1.2 GHz)

Mid-range config (Q16.16, N=32, D=16, P=8), 16,384 total MACs:

| Scenario | Estimate |
|---|---|
| Scalar, -O3, WrapPolicy | ~48 us |
| Scalar, -O3, MinMaxSaturatePolicy | ~75 us |
| Auto-vectorized inner loops | ~30 us |

### ARM Cortex-M0 (48 MHz)

| Config | Estimate |
|---|---|
| Q8.8, N=16, D=8, P=4, 1-cycle MUL | ~170 us |
| Q16.16, N=32, D=16, P=8, 1-cycle MUL | ~8.5 ms |

The Q8.8 small config is real-time capable at 100-1000 Hz sensor rates on M0. The Q16.16 mid-range config is better suited for M3/M4 or higher for real-time use.

## Use Cases

- **Sensor fusion** -- attend across multiple IMU/accelerometer channels to learn per-timestep channel importance
- **Anomaly detection** -- attend across a time window of sensor readings to identify unusual patterns
- **Keyword spotting** -- attend across audio feature frames (after Conv1D feature extraction)
- **Sequence classification** -- replace or augment GRU for fixed-length sequence tasks with lower latency (no sequential dependency in the forward pass)

## Int8 Quantized Counterpart

tinymind ships pure-integer int8 attention alongside `SelfAttention1D`:

- `QAttention1D` — int8 linear (ReLU-kernel) attention. Same shape and math; ReLU on Q'/K' folded into the requantizer by raising `qmin = zero_point`. Caller-owned weight, bias, and scratch buffers.
- `QAttentionSoftmax1D` — standard softmax attention. Score requantizer folds the `1 / sqrt(d_k)` factor via `qAttentionInvSqrt(P)`; softmax uses the same 256-entry int32 exp LUT as `QSoftmax1D`.
- `QMultiHeadLinearAttention1D` — stacks `NumHeads` independent `QAttention1D` heads along the projection axis. Scratch buffers reused across heads since they run sequentially.

`AccumType` has to hold every sum of the layer with each value at its extreme, and a layer whose sums could overflow does not compile. For int8 projections and an `int32_t` that is up to 65,793 embedding values and 33,025 projection values per token, and 33,025 tokens. `int16_t` projections need an `int64_t`. The causal and cross-attention layers have the same checks, except that the causal linear form has no limit on tokens: its running sum stops at the end of the type. The checks do not count a bias, so keep biases well below the end of `AccumType`.

See [Int8 Affine Quantization]({{ site.baseurl }}/architectures/int8-quantization) for the full int8 layer family and the `examples/transformer_encoder_int8/` end-to-end encoder block.
