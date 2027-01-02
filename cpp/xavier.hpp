/**
* Copyright (c) 2025 Dan McLeran
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*/

#pragma once

#include "include/tinymind_platform.hpp"

#include <cstddef>

// Xavier needs three things at once: float arithmetic for the limit/sample
// values, std::sqrt from <cmath> to compute the limit, and rand()/RAND_MAX
// from <cstdlib> for the uniform sample. If any one of those is unavailable
// on the target, the whole initializer compiles out.
#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD && TINYMIND_ENABLE_HOSTED_RAND

#include <cmath>
#include <cstdlib>

namespace tinymind {

// Forward declaration: definition lives in neuralnet.hpp.
template<size_t...> struct HiddenLayers;

namespace detail {

/**
 * XavierStages computes per-stage metrics for a network with NumberOfInputs
 * inputs, the given HiddenLayers<...> descriptor, and NumberOfOutputs outputs.
 *
 * A "stage" is the set of weights between two adjacent layers. For L hidden
 * layers there are L+1 stages (input->H[0], H[0]->H[1], ..., H[L-1]->O).
 *
 * Each source layer carries a bias neuron, so the weight count for stage k is
 * (LayerSize(k) + 1) * LayerSize(k+1), times the number of gates if the next
 * layer is a hidden one. The Xavier fan-sum at stage k is
 * LayerSize(k) + LayerSize(k+1): each gate has a weight matrix of its own.
 *
 * One more stage follows for the numbers an output layer draws and drops, one
 * per output. A recurrent network then has a stage for the last hidden layer's
 * weights on its own outputs, and one for each hidden layer before it, in
 * order.
 */
template<size_t NumberOfInputs, typename HiddenLayersDesc, size_t NumberOfOutputs, size_t NumberOfGates = 1, bool HasRecurrentLayer = false>
struct XavierStages;

// The layer, as XavierStages::layerSize() counts, whose recurrent weights
// stage k draws.
constexpr size_t xavierRecurrentLayer(const size_t k, const size_t numberOfHiddenLayers)
{
    return (k == numberOfHiddenLayers + 2) ? numberOfHiddenLayers : (k - numberOfHiddenLayers - 2);
}

template<size_t NumberOfInputs, size_t NumberOfOutputs, size_t... Sizes, size_t NumberOfGates, bool HasRecurrentLayer>
struct XavierStages<NumberOfInputs, HiddenLayers<Sizes...>, NumberOfOutputs, NumberOfGates, HasRecurrentLayer>
{
    static_assert(NumberOfGates > 0, "A hidden layer has at least one connection per neuron.");

    static constexpr size_t NumberOfHiddenLayers = sizeof...(Sizes);
    static constexpr size_t Count = NumberOfHiddenLayers + 2 + (HasRecurrentLayer ? NumberOfHiddenLayers : 0);

    static constexpr size_t layerSize(const size_t k)
    {
        constexpr size_t sizes[] = { NumberOfInputs, Sizes..., NumberOfOutputs };
        return sizes[k];
    }

    static constexpr size_t stageWeightCount(const size_t k)
    {
        return (k < NumberOfHiddenLayers) ? ((layerSize(k) + 1) * layerSize(k + 1) * NumberOfGates)
             : ((k == NumberOfHiddenLayers) ? ((layerSize(k) + 1) * NumberOfOutputs)
             : ((k == NumberOfHiddenLayers + 1) ? NumberOfOutputs
             : (layerSize(xavierRecurrentLayer(k, NumberOfHiddenLayers)) * layerSize(xavierRecurrentLayer(k, NumberOfHiddenLayers)) * NumberOfGates)));
    }

    static constexpr size_t stageFanSum(const size_t k)
    {
        return (k <= NumberOfHiddenLayers) ? (layerSize(k) + layerSize(k + 1))
             : ((k == NumberOfHiddenLayers + 1) ? (layerSize(k - 1) + NumberOfOutputs)
             : (2 * layerSize(xavierRecurrentLayer(k, NumberOfHiddenLayers))));
    }
};

template<size_t Count, size_t Size, size_t... Accumulated>
struct UniformHiddenLayersForXavier
{
    typedef typename UniformHiddenLayersForXavier<Count - 1, Size, Size, Accumulated...>::type type;
};

template<size_t Size, size_t... Accumulated>
struct UniformHiddenLayersForXavier<0, Size, Accumulated...>
{
    typedef HiddenLayers<Accumulated...> type;
};

} // namespace detail

/**
 * XavierWeightInitializerForLayers — Xavier weight initializer that supports
 * heterogeneous hidden layer widths via the same HiddenLayers<S0, S1, ...>
 * descriptor used by NeuralNetwork in neuralnet.hpp.
 *
 * Each call to generateUniformWeight()/generateNormalWeight() emits one weight
 * for the next outgoing connection, advancing through the layer pairs in the
 * same order the network's initializeWeights() chain visits them:
 *   input layer -> first hidden, first hidden -> second hidden, ...,
 *   last hidden -> output, then the recurrent weights. Both regular neurons
 *   and per-layer bias neurons contribute to each stage's weight count. After
 *   the last weight it starts over, for the next network of the same shape.
 *
 * A recurrent network needs the last two parameters, or the weights of one
 * layer get the range of another: NumberOfGates is 4 for an LSTM, 3 for a GRU
 * and 1 otherwise, and HasRecurrentLayer is true for all three kinds
 * (Elman, GRU and LSTM).
 */
template<size_t NumberOfInputs, typename HiddenLayersDesc, size_t NumberOfOutputs, size_t NumberOfGates = 1, bool HasRecurrentLayer = false>
struct XavierWeightInitializerForLayers;

template<size_t NumberOfInputs, size_t NumberOfOutputs, size_t... Sizes, size_t NumberOfGates, bool HasRecurrentLayer>
struct XavierWeightInitializerForLayers<NumberOfInputs, HiddenLayers<Sizes...>, NumberOfOutputs, NumberOfGates, HasRecurrentLayer>
{
private:
    typedef detail::XavierStages<NumberOfInputs, HiddenLayers<Sizes...>, NumberOfOutputs, NumberOfGates, HasRecurrentLayer> Stages;

    size_t mWeightInStage;
    size_t mStage;

    void advance()
    {
        ++mWeightInStage;
        if (mWeightInStage >= Stages::stageWeightCount(mStage))
        {
            mWeightInStage = 0;
            ++mStage;
            if (mStage >= Stages::Count)
            {
                mStage = 0;
            }
        }
    }

public:
    XavierWeightInitializerForLayers() : mWeightInStage(0), mStage(0)
    {
    }

    double generateUniformWeight()
    {
        const double fanSum = static_cast<double>(Stages::stageFanSum(mStage));
        const double limit = std::sqrt(6.0 / fanSum);
        const double randomValue = ((static_cast<double>(rand()) / RAND_MAX) * 2.0 * limit) - limit;

        advance();

        return randomValue;
    }

    // Glorot normal: N(0, sigma^2) with sigma = sqrt(2 / (fan_in + fan_out)),
    // drawn with the Box-Muller transform from two rand() values per weight.
    double generateNormalWeight()
    {
        static const double twoPi = 6.283185307179586;
        const double fanSum = static_cast<double>(Stages::stageFanSum(mStage));
        const double sigma = std::sqrt(2.0 / fanSum);
        // u1 in (0, 1] so log(u1) is finite; u2 in [0, 1).
        const double u1 = (static_cast<double>(rand()) + 1.0) / (static_cast<double>(RAND_MAX) + 1.0);
        const double u2 = static_cast<double>(rand()) / (static_cast<double>(RAND_MAX) + 1.0);
        const double standardNormal = std::sqrt(-2.0 * std::log(u1)) * std::cos(twoPi * u2);

        advance();

        return sigma * standardNormal;
    }
};

/**
 * XavierWeightInitializer — backward-compatible alias for the uniform-width
 * case. NumberOfNeuronsInHiddenLayers is used for every hidden layer.
 */
template<
            size_t NumberOfInputs,
            size_t NumberOfHiddenLayers,
            size_t NumberOfNeuronsInHiddenLayers,
            size_t NumberOfOutputs>
using XavierWeightInitializer = XavierWeightInitializerForLayers<
        NumberOfInputs,
        typename detail::UniformHiddenLayersForXavier<NumberOfHiddenLayers, NumberOfNeuronsInHiddenLayers>::type,
        NumberOfOutputs>;

} // namespace tinymind

#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD && TINYMIND_ENABLE_HOSTED_RAND
