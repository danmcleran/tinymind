---
title: LSTM & GRU
layout: default
parent: Architectures
nav_order: 1
---

# LSTM and GRU Recurrent Networks

> **Real-world use:** a battery-powered sleep tracker classifies sleep stages on the wrist from a continuous PPG and accelerometer stream. An 808-byte GRU carries the temporal context across the night, so the device decides locally — no radio, no cloud round-trip — and the battery lasts because nothing leaves the chip.

tinymind provides three recurrent neural network architectures for learning from sequential data: Elman (simple recurrent), LSTM (Long Short-Term Memory), and GRU (Gated Recurrent Unit). All are implemented as C++ templates and support both fixed-point and floating-point value types.

Recurrent networks maintain internal state across time steps, making them suitable for tasks like sequence prediction, time-series forecasting, and temporal pattern recognition. The key architectural difference from feed-forward networks is that hidden neurons receive feedback connections from the previous time step.

## Embedded Use Cases

On resource-constrained embedded systems, recurrent networks enable on-device temporal intelligence without cloud connectivity:

- **Wearable health monitoring** -- ECG arrhythmia detection, heart rate prediction, sleep stage classification running continuously on a battery-powered sensor
- **Predictive maintenance** -- vibration pattern analysis on industrial equipment, detecting bearing wear or motor degradation before failure
- **Sensor time-series** -- temperature/pressure trend prediction on IoT nodes, enabling local decision-making without network round-trips
- **Embedded control** -- adaptive motor control, robotic joint coordination, and real-time signal processing

A trainable GRU (2->3->1) in Q8.8 fixed-point takes just 570 bytes -- small enough to run on virtually any microcontroller, with no FPU, GPU, or OS required. For inference-only deployment after training in PyTorch, the memory footprint drops further to 174 bytes.

# Recurrent Network Templates

## ElmanNeuralNetwork

The simplest recurrent architecture. A single hidden layer receives feedback from its own output at the previous time step. Recurrent connection depth is fixed to 1.

```cpp
template<
    typename ValueType,
    size_t NumberOfInputs,
    size_t NumberOfNeuronsInHiddenLayer,
    size_t NumberOfOutputs,
    typename TransferFunctionsPolicy,
    bool IsTrainable = true,
    size_t BatchSize = 1,
    outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
>
class ElmanNeuralNetwork
```

The [Temporal XOR]({{ site.baseurl }}/examples/elman_temporal_xor) example
([elman_temporal_xor.cpp](https://github.com/danmcleran/tinymind/blob/master/examples/elman_temporal_xor/elman_temporal_xor.cpp))
shows what the recurrent connection buys: trained to predict `x[t] XOR x[t-1]`
from a stream that only ever exposes `x[t]`, the Elman network reaches 100% while
a feed-forward MLP of the same shape — having no memory of `x[t-1]` — is stuck at
chance.

## LstmNeuralNetwork

LSTM networks use 4 gates (input, forget, output, cell candidate) to control information flow. This allows them to learn long-term dependencies that simple recurrent networks struggle with. LSTM supports multi-layer configurations via `HiddenLayers<N0, N1, ...>`.

```cpp
template<
    typename ValueType,
    size_t NumberOfInputs,
    typename HiddenLayersDescriptor,
    size_t NumberOfOutputs,
    typename TransferFunctionsPolicy,
    bool IsTrainable = true,
    size_t BatchSize = 1,
    size_t RecurrentConnectionDepth = 1,
    outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
>
class LstmNeuralNetwork
```

## GruNeuralNetwork

GRU networks use 3 gates (update, reset, candidate) -- simpler than LSTM's 4 gates. GRU uses ~25% less memory per hidden neuron than LSTM while achieving comparable performance on many tasks. GRU is often preferred for resource-constrained embedded systems.

```cpp
template<
    typename ValueType,
    size_t NumberOfInputs,
    typename HiddenLayersDescriptor,
    size_t NumberOfOutputs,
    typename TransferFunctionsPolicy,
    bool IsTrainable = true,
    size_t BatchSize = 1,
    size_t RecurrentConnectionDepth = 1,
    outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
>
class GruNeuralNetwork
```

## Template Parameters

**ValueType** - The numeric type used by the network. Can be a `QValue` fixed-point type, `float`, or `double`.

**NumberOfInputs** - Number of input neurons.

**HiddenLayersDescriptor** - Specifies hidden layer sizes. Use `HiddenLayers<N>` for a single hidden layer with N neurons, or `HiddenLayers<N0, N1, ...>` for multiple hidden layers with different sizes.

**NumberOfOutputs** - Number of output neurons.

**TransferFunctionsPolicy** - Policy class providing activation functions, random number generation, optimizer, error calculation, gradient clipping, weight decay, and learning rate schedule.

**IsTrainable** - When `false`, training code is omitted entirely, reducing binary size. Non-trainable networks can still load pre-trained weights.

**BatchSize** - Number of time steps whose gradients are averaged into one weight update. With `BatchSize` = B, `trainNetwork` accumulates each step's gradient and the weights move once every B calls, by the mean.

**RecurrentConnectionDepth** - Must be 1 (the default). A recurrent layer holds h_{t-1}, one step back; any other value fails to compile, because deeper histories are not implemented.

Training truncates backpropagation through time to one step: each `trainNetwork` call computes the gradient of the current step's error with h_{t-1} (and an LSTM's c_{t-1}) treated as inputs. Dependencies longer than one step are carried by the recurrent state, not by gradients flowing back through earlier steps.

In practice this trains a network to use the last few steps, not more. As a test, a network of 8 units saw +1 or -1 in the first step, random values of ±0.5 afterwards, and had to give the sign of the first value a number of steps later. After 20,000 sequences in `double`, over five starting points, this many runs were right at least 99% of the time (the better of two learning rates, 0.05 and 0.01):

| Steps between the value and the answer | LSTM | GRU |
|---|---|---|
| 1 | 5 of 5 | 5 of 5 |
| 2 | 5 of 5 | 5 of 5 |
| 3 | 4 of 5 | 5 of 5 |
| 5 | 1 of 5 | 3 of 5 |
| 10 | 0 of 5 | 0 of 5 |

If the answer depends on more than about three steps back, train the network elsewhere with full backpropagation through time and load its weights: see [PyTorch interoperability]({{ site.baseurl }}/training/pytorch-interop). The forward pass has no such limit.

**OutputLayerConfiguration** - `FeedForwardOutputLayerConfiguration` for regression, `ClassifierOutputLayerConfiguration` for softmax classification.

# Hidden Layer Configuration

tinymind supports heterogeneous hidden layer sizes using the `HiddenLayers` variadic template:

```cpp
// Single hidden layer with 16 neurons
typedef tinymind::LstmNeuralNetwork<ValueType, 1,
    tinymind::HiddenLayers<16>, 1,
    TransferFunctionsType> SingleLayerLstm;

// Two hidden layers: 16 neurons then 8 neurons
typedef tinymind::LstmNeuralNetwork<ValueType, 2,
    tinymind::HiddenLayers<16, 8>, 1,
    TransferFunctionsType> TwoLayerLstm;

// Three hidden layers: 32 -> 16 -> 8
typedef tinymind::LstmNeuralNetwork<ValueType, 2,
    tinymind::HiddenLayers<32, 16, 8>, 1,
    TransferFunctionsType> ThreeLayerLstm;
```

Stacks work the same way for GRU and Elman (`RecurrentNeuralNetwork`) networks. Every hidden layer is recurrent: it has its own recurrent layer and gates, and its outputs feed every gate of the next layer. Every weight of every layer trains; the unit tests check one training step of LSTM<4,3>, GRU<4,3>, Elman<4,3> and LSTM<3,4,2> networks against central finite differences for every weight, and check that `resetState()`, `setWeights` and the weight files cover every layer.

# LSTM Example: Sinusoid Prediction

This example trains an LSTM to predict the next value in a sinusoidal sequence. Source code: [lstm_sinusoid.cpp](https://github.com/danmcleran/tinymind/blob/master/examples/lstm_sinusoid/lstm_sinusoid.cpp).

## Network Definition

```cpp
typedef tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> ValueType;

// Learning rate 0.1, no momentum (see the example source for why).
template<typename VT>
struct SinusoidNetworkInitializer : public tinymind::DefaultNetworkInitializer<VT>
{
    static VT initialLearningRate() { static const VT rate(0, 6554); return rate; }
    static VT initialMomentumRate() { return tinymind::Constants<VT>::zero(); }
    static VT initialAccelerationRate() { return tinymind::Constants<VT>::zero(); }
};

typedef tinymind::FixedPointTransferFunctions<
    ValueType,
    RandomGen<ValueType>,
    tinymind::TanhActivationPolicy<ValueType>,
    tinymind::SigmoidActivationPolicy<ValueType>,
    1,
    SinusoidNetworkInitializer<ValueType>,
    tinymind::MeanSquaredErrorCalculator<ValueType, 1>,
    tinymind::ZeroToleranceCalculator<ValueType>,
    tinymind::GradientClipByValue<ValueType>> TransferFunctionsType;

typedef tinymind::LstmNeuralNetwork<
    ValueType, 1,
    tinymind::HiddenLayers<16>,
    1,
    TransferFunctionsType> LstmNetworkType;
```

## Training Loop

```cpp
LstmNetworkType lstmNet;
ValueType input[1], target[1];

for (unsigned epoch = 0; epoch < TRAINING_EPOCHS; ++epoch)
{
    for (size_t t = 0; t < NUM_SAMPLES; ++t)
    {
        input[0] = sinSamples[t];
        target[0] = sinSamples[(t + 1) % NUM_SAMPLES];

        lstmNet.feedForward(&input[0]);
        lstmNet.trainNetwork(&target[0]);   // train on every step
    }
}
```

Training on every step matters. An earlier version skipped steps whose error was inside the fixed-point zero tolerance; that kept training stable at the default learning rate but left the gates barely trained, with a one-step error about five times worse.

`trainNetwork` backpropagates one step through time: h_{t-1} (and the LSTM's c_{t-1}) are treated as inputs to the step, not traced back further. Every weight trains: the input, bias and recurrent weights of each gate, through that gate's own delta from the cell equations, and the hidden-to-output weights and bias.

## Building The Example

```bash
cd examples/lstm_sinusoid
make        # debug build
make release # optimized build
cd output
./lstm_sinusoid
```

## Floating-Point vs Q16.16

A companion example, [lstm_sinusoid_float.cpp](https://github.com/danmcleran/tinymind/blob/master/examples/lstm_sinusoid_float/lstm_sinusoid_float.cpp), trains the *same* LSTM twice on this task — once with `ValueType = double`, once with `QValue<16, 16>` — from identical seeds and inits, and overlays both on one chart. It is the only example that runs a recurrent network in floating-point. In free-run the float net holds the oscillation across both periods while the Q16.16 net lags in phase in the second, making the quantization cost visible directly. See the [LSTM Sinusoid (Float vs Q16.16)]({{ site.baseurl }}/examples/lstm_sinusoid_float) example page.

# GRU Example: XOR

This example trains a GRU to predict the XOR function with early stopping. Source code: [gru_xor.cpp](https://github.com/danmcleran/tinymind/blob/master/examples/gru_xor/gru_xor.cpp).

## Training With Early Stopping

```cpp
GruNetworkType gruNet;
tinymind::EarlyStopping<ValueType, 5000> stopper;

for (unsigned i = 0; i < TRAINING_ITERATIONS; ++i)
{
    generateXorValues(values[0], values[1], output[0]);

    gruNet.feedForward(&values[0]);
    error = gruNet.calculateError(&output[0]);

    if (!TransferFunctionsType::isWithinZeroTolerance(error))
    {
        gruNet.trainNetwork(&output[0]);
    }

    if (stopper.shouldStop(error))
    {
        break; // converged, stop training early
    }
}
```

# Size Comparison

| Architecture | Hidden | Trainable (double) | Trainable (Q8.8) | Non-trainable (Q8.8) |
|---|---|---|---|---|
| MLP (2->5->1) | 5 | 896 bytes | 224 bytes | 70 bytes |
| Elman (2->3->1) | 3 | 936 bytes | 234 bytes | 72 bytes |
| LSTM (2->3->1) | 3 | 2,904 bytes | 726 bytes | 216 bytes |
| GRU (2->3->1) | 3 | 2,280 bytes | 570 bytes | 174 bytes |

GRU uses about 20% less memory than LSTM (3 gates vs 4 gates). Even a trainable LSTM in Q8.8 fixed-point fits in under 1 KB.

# Resetting State

Recurrent networks accumulate internal state across time steps. When starting a new sequence, reset the state:

```cpp
lstmNet.resetState();   // clears cell state and hidden state
gruNet.resetState();    // clears hidden state
elmanNet.resetState();  // clears hidden state (also RecurrentNeuralNetwork)
```

In a stacked network `resetState()` clears every hidden layer, not only the last.

# Weight Import/Export

Trained recurrent network weights can be saved and loaded using `RecurrentNetworkPropertiesFileManager`:

```cpp
typedef tinymind::RecurrentNetworkPropertiesFileManager<LstmNetworkType> FileManager;

// Save weights
std::ofstream outFile("lstm_weights.txt");
FileManager::storeNetworkWeights(lstmNet, outFile);

// Load weights
std::ifstream inFile("lstm_weights.txt");
const bool complete = FileManager::template loadNetworkWeights<ValueType, ValueType>(lstmNet, inFile);
```

`complete` is `false` unless the file holds exactly one number for each weight. `FileManager::setNetworkWeights(lstmNet, array)` takes the same values from a constant array, for a target without a file system.

The file holds every weight: input, input bias, then (for a stacked network) each inner layer's weights into the next layer, their bias and the inner layer's recurrent weights, then the last layer's recurrent weights, the output weights and the output bias. A single hidden layer keeps the original layout. Floating-point weights are written with 17 significant digits, so a `double` reads back exactly. `NetworkPropertiesFileManager` also saves recurrent networks: it writes the feed-forward weights first and appends every recurrent layer's weights.

See the [Weight Import Export and PyTorch Interoperability]({{ site.baseurl }}/training/pytorch-interop) page for details on the weight file format and PyTorch export scripts.

# Liquid Neural Networks (Continuous-Time)

Beyond the gated RNNs above, tinymind ships two **continuous-time** recurrent cells from the MIT liquid-network line of work. Instead of a discrete gate update, a liquid cell models each neuron as an ODE whose effective time constant depends on the input — well suited to **irregularly-sampled** time series (sensors that report at varying intervals, event streams). Both are standalone single-step cells: the caller owns the state buffer and the time loop, exactly like `QLSTMCell` / `QGRUCell`.

The float cells are written **scalar-templated** in the PINN style (`step<S>`), so the one forward pass serves `double` / `float` / fixed-point `QValue` inference *and* differentiates through the existing autodiff types (`Dual`, `MultiDual`, `RevVar`). They therefore **train through the existing reverse-mode trainer** `pinn::sgdStepReverse` with no hand-written backprop.

## LtcCell (Liquid Time-Constant)

`LtcCell<NumInputs, NumState, Act>` (`cpp/ltc.hpp`) — the fused (semi-implicit Euler) ODE solver from Hasani et al., *Liquid Time-constant Networks* (AAAI 2021). Per-neuron dynamics:

```
dx_i/dt = -[ 1/tau_i + f_i(x, I) ] * x_i + f_i(x, I) * A_i
f_i      = Act( W_in[i,:] . I + W_rec[i,:] . x + b_i )
```

The fused step advances in closed form with no inner iteration and is unconditionally stable (denominator > 1) for `dt, tau > 0`:

```
x_i(t+dt) = ( x_i + dt * f_i * A_i ) / ( 1 + dt * ( 1/tau_i + f_i ) )
```

Reverse-mode training is enabled with `-DTINYMIND_LTC_REVERSE_TRAINING=1`. LTC's continuous `1/tau` dynamics stay in the float / fixed-point tiers (they resist int8); CfC is the int8-deployable liquid cell.

## CfCCell (Closed-form Continuous-time)

`CfCCell<NumInputs, NumState, BackboneDim, ...>` (`cpp/cfc.hpp`) — the solver-free sibling from Hasani et al., *Closed-form continuous-time neural networks* (Nature MI 2022). A backbone trunk over `[input ++ h_prev]` feeds two tanh heads and a time-gate, interpolated by the gate:

```
x1   = tanh( W_bx . input + W_bh . h_prev + b_b )
ff1  = tanh( W1 . x1 + b1 )
ff2  = tanh( W2 . x1 + b2 )
t    = sigmoid( (W_A . x1) * ts + (W_B . x1) + b_time )
h'   = (1 - t) * ff1 + t * ff2
```

The per-step elapsed time `ts` is a runtime scalar feeding the time-gate, so irregular sampling is handled directly. Reverse-mode training is enabled with `-DTINYMIND_CFC_REVERSE_TRAINING=1`.

The [`examples/ltc_sequence/`](https://github.com/danmcleran/tinymind/tree/master/examples/ltc_sequence) and [`examples/cfc_sequence/`](https://github.com/danmcleran/tinymind/tree/master/examples/cfc_sequence) demos train each cell + a linear readout through `pinn::sgdStepReverse` — the CfC demo feeds a varying `ts` per step.

![LTC behavior]({{ site.baseurl }}/assets/plots/ltc_behavior.png)

![int8 QCfC parity]({{ site.baseurl }}/assets/plots/qcfc_int8_parity.png)

The int8 [`examples/qcfc_liquid_int8/`](https://github.com/danmcleran/tinymind/tree/master/examples/qcfc_liquid_int8) deployment exemplar tracks the float reference within ~2% of the hidden state's dynamic range — a few int8 LSBs. See the [Example Gallery]({{ site.baseurl }}/gallery) for more.

# Int8 Quantized Counterparts

For inference-only deployment that does not need the trainable Q-format pipeline at all, tinymind ships pure-integer int8 cells alongside `LstmNeuralNetwork` / `GruNeuralNetwork`:

- `QLSTMCell` — four gates (i, f, g, o) in TFLite ordering. Two rescalers per gate (input-MAC + recurrent-MAC) into a shared sigmoid / tanh LUT input scale; cell update via two `multiplyByQuantizedMultiplier` calls. Cell-state storage `int8_t` (default) or `int16_t` for long unroll horizons (gate `TINYMIND_ENABLE_INT16_ACCUM=1`).
- `QGRUCell` — three gates (r, z, n) in canonical ordering. Reset-before-multiply formulation, `(1 - z_t)` computed exactly in the sigmoid grid as `-z_t`.
- `QCfCCell` — int8 closed-form continuous-time (liquid) cell. Backbone trunk + two tanh heads + a sigmoid time-gate + the `(1 - t) * ff1 + t * ff2` interpolation; the elapsed time `ts` is folded into the time-gate-A requantizer at calibration (regular-sampling deployable form). Reuses the QGRU `(1 - t) == 128 - t` sigmoid-grid identity.

A trained PyTorch model that starts with one `nn.LSTM` imports straight onto `QLSTMCell`: the [PyTorch importer]({{ site.baseurl }}/getting-started/pytorch-importer#sequence-models-one-nnlstm-first) calibrates the hidden and cell states over whole sequences and emits per-gate int8 weights, and [`examples/import_lstm_demo/`](https://github.com/danmcleran/tinymind/tree/master/examples/import_lstm_demo) runs the result. A PyTorch `nn.GRU` does not map onto `QGRUCell`: PyTorch applies the reset gate after the recurrent product, `QGRUCell` before it.

All are single-step cells; the caller owns the time loop and the hidden / cell state buffers. See [Int8 Affine Quantization]({{ site.baseurl }}/architectures/int8-quantization) for the full int8 layer family and `buildQLSTMParams` / `buildQGRUParams` / `buildQCfCParams` host-side calibration helpers.

## Calibrating an int8 Cell

Every constant the device consumes is derived once on the host. You supply the float scales; the helper turns them into the integer `(multiplier, shift)` pairs the cell reads. These helpers need `TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD`, so they run in the calibration build only — the deployed binary sees integers.

```cpp
constexpr std::size_t I = 10;   // inputs
constexpr std::size_t H = 16;   // hidden units

tinymind::QLSTMScales sc;
sc.input_scale     = 1.0f / 127.0f;   // activation grids
sc.hidden_scale    = 1.0f / 127.0f;
sc.cell_scale      = 4.0f / 127.0f;
sc.lut_input_scale = 8.0f / 127.0f;   // shared pre-activation grid
for (std::size_t g = 0; g < 4; ++g)
{
    // Symmetric per-gate weight scales: max |w| over the gate block / 127.
    sc.w_input_scale    [g] = absmax(w_in  + g * H * I, H * I) / 127.0f;
    sc.w_recurrent_scale[g] = absmax(w_rec + g * H * H, H * H) / 127.0f;
}

tinymind::QLSTMParams p;
tinymind::buildQLSTMParams(sc, p);                    // every multiplier / shift

int32_t biases_q[4 * H];
tinymind::quantizeQLSTMBiases(bias, H, sc.lut_input_scale, biases_q);
```

Biases land directly in the LUT input scale as int32, so they add to the rescaled accumulators with no further conversion. The `(multiplier, shift)` pairs, the quantized weights, the biases, and the sigmoid / tanh tables are then assigned to the cell's fields — see the `qlstm_single_step_parity_with_float_reference` test in [`unit_test/quantization/`](https://github.com/danmcleran/tinymind/tree/master/unit_test/quantization) for the complete field-by-field wiring. `buildQGRUParams` / `quantizeQGRUBiases` are the three-gate equivalents.

## int8 Cell Footprint

Weights are one byte each and biases four, so the deployed size follows directly from the cell shape. For a cell with 10 inputs and 16 hidden units:

| | `QLSTMCell` (4 gates) | `QGRUCell` (3 gates) |
|---|---|---|
| Input weights | 640 B | 480 B |
| Recurrent weights | 1,024 B | 768 B |
| Biases (int32) | 256 B | 192 B |
| Sigmoid + tanh LUTs | 512 B | 512 B |
| **Constants total** | **2,432 B** | **1,952 B** |
| State (RAM) | 32 B | 16 B |
| Scratch (stack) | 64 B | 64 B |
| MACs per timestep | 1,664 | 1,248 |

The LUTs are shared across every cell in the model, so a second layer adds only its own weights and biases. The GRU runs about 25% lighter on both counts — the usual reason it wins on a constrained target.

Two properties are worth calling out. The per-timestep cost depends only on the cell shape, never on how many samples have already been processed: a recurrent cell is the one architecture whose inference cost does not grow with sequence length. And nothing in that table is heap — the state buffers are the caller's, and the scratch is a compile-time-sized stack array inside `forward`.

Selecting the wide cell state costs `2 * NumHidden` bytes for the cell buffer instead of `NumHidden` — 32 B rather than 16 B here, taking the LSTM's total state to 48 B — and resolves the same cell dynamic range 256 times more finely. The quantization suite drives the `int16_t` variant for 256 consecutive timesteps against a float reference, asserting both a bounded drift and that no unit pins to the saturation rail.
