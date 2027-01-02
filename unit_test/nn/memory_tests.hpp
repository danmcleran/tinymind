/**
* Copyright (c) 2027 Dan McLeran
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

// What a network and a layer keep in memory, and that reading a network does
// not need write access to it. Included from nn_unit_test.cpp.

#pragma once

#include "conv1d.hpp"
#include "conv2d.hpp"
#include "depthwiseconv2d.hpp"
#include "pointwiseconv2d.hpp"
#include "selfattention1d.hpp"

namespace memory_tests
{
    typedef tinymind::QValue<8, 8, true> Q8_8;

    // 1, 2, 3, ... in raw units, and how many were asked for.
    struct Counting
    {
        static unsigned& count()
        {
            static unsigned drawn = 0;
            return drawn;
        }

        static Q8_8 generateRandomWeight()
        {
            return Q8_8::fromRaw(static_cast<int>(++count()));
        }
    };

    typedef tinymind::FixedPointTransferFunctions<Q8_8, Counting, tinymind::TanhActivationPolicy<Q8_8>,
                                                  tinymind::TanhActivationPolicy<Q8_8>, 2> Functions;

    // The layer that trains and the one that only runs give the same output.
    template<typename Trains, typename Runs, size_t InputSize>
    void sameOutput()
    {
        static Trains trains;
        static Runs runs;
        for (size_t i = 0; i < Trains::TotalWeights; ++i)
        {
            const Q8_8 weight = Q8_8::fromRaw((static_cast<int>(i) * 37) % 200 - 100);
            trains.setWeight(i, weight);
            runs.setWeight(i, weight);
        }

        Q8_8 input[InputSize];
        for (size_t i = 0; i < InputSize; ++i)
        {
            input[i] = Q8_8::fromRaw((static_cast<int>(i) * 53) % 500 - 250);
        }

        Q8_8 expected[Trains::OutputSize];
        Q8_8 output[Trains::OutputSize];
        trains.forward(input, expected);
        runs.forward(input, output);
        bool nonZero = false;
        for (size_t i = 0; i < Trains::OutputSize; ++i)
        {
            BOOST_TEST(output[i].getValue() == expected[i].getValue());
            nonZero = nonZero || (output[i].getValue() != 0);
        }
        BOOST_TEST(nonZero);

        Counting::count() = 0;
        runs.template initializeWeights<Counting>();
        BOOST_TEST(Counting::count() == Runs::TotalWeights + 0u);
        BOOST_TEST(runs.getWeight(0).getValue() == 1);
    }

    template<typename NetworkType>
    int firstWeight(const NetworkType& network)
    {
        return network.getHiddenLayerWeightForNeuronAndConnection(0, 0, 0).getValue();
    }
}

BOOST_AUTO_TEST_SUITE(memory_suite)

BOOST_AUTO_TEST_CASE(test_case_layer_without_gradients)
{
    using namespace memory_tests;

    typedef tinymind::Conv1D<Q8_8, 32, 5, 2, 3> Conv1;
    typedef tinymind::Conv1D<Q8_8, 32, 5, 2, 3, false> Conv1Runs;
    static_assert(sizeof(Conv1Runs) == Conv1Runs::TotalWeights * sizeof(Q8_8), "the weights and nothing else");
    static_assert(sizeof(Conv1) == 2 * sizeof(Conv1Runs), "a gradient for each weight");

    typedef tinymind::Conv2D<Q8_8, 6, 5, 2, 3, 2, 1, 1, 4> Conv2;
    typedef tinymind::Conv2D<Q8_8, 6, 5, 2, 3, 2, 1, 1, 4, false> Conv2Runs;
    static_assert(sizeof(Conv2Runs) == Conv2Runs::TotalWeights * sizeof(Q8_8), "the weights and nothing else");
    static_assert(sizeof(Conv2) == 2 * sizeof(Conv2Runs), "a gradient for each weight");

    typedef tinymind::DepthwiseConv2D<Q8_8, 6, 5, 2, 3, 2> Depthwise;
    typedef tinymind::DepthwiseConv2D<Q8_8, 6, 5, 2, 3, 2, 1, 1, false> DepthwiseRuns;
    static_assert(sizeof(DepthwiseRuns) == DepthwiseRuns::TotalWeights * sizeof(Q8_8), "the weights and nothing else");
    static_assert(sizeof(Depthwise) == 2 * sizeof(DepthwiseRuns), "a gradient for each weight");

    typedef tinymind::PointwiseConv2D<Q8_8, 3, 4, 5, 2> Pointwise;
    typedef tinymind::PointwiseConv2D<Q8_8, 3, 4, 5, 2, false> PointwiseRuns;
    static_assert(sizeof(PointwiseRuns) == PointwiseRuns::TotalWeights * sizeof(Q8_8), "the weights and nothing else");
    static_assert(sizeof(Pointwise) == 2 * sizeof(PointwiseRuns), "a gradient for each weight");

    // Three projections and their product stay: forward() works in them.
    typedef tinymind::SelfAttention1D<Q8_8, 6, 4, 3> Attention;
    typedef tinymind::SelfAttention1D<Q8_8, 6, 4, 3, false> AttentionRuns;
    static_assert(sizeof(AttentionRuns) == (AttentionRuns::TotalWeights + AttentionRuns::TotalBiases + 3 * 6 * 3 + 3 * 3) * sizeof(Q8_8),
                  "weights, biases and working memory");
    static_assert(sizeof(Attention) == sizeof(AttentionRuns) + (Attention::TotalWeights + Attention::TotalBiases + Attention::InputSize) * sizeof(Q8_8),
                  "gradients and the input");

    sameOutput<Conv1, Conv1Runs, 32>();
    sameOutput<Conv2, Conv2Runs, Conv2::InputSize>();
    sameOutput<Depthwise, DepthwiseRuns, Depthwise::InputSize>();
    sameOutput<Pointwise, PointwiseRuns, Pointwise::InputSize>();
    sameOutput<Attention, AttentionRuns, Attention::InputSize>();
}

// An output neuron holds its output and, in a network that trains, its error.
BOOST_AUTO_TEST_CASE(test_case_output_neuron_has_no_connection)
{
    using namespace memory_tests;

    typedef tinymind::MultilayerPerceptron<Q8_8, 3, 1, 4, 2, Functions, false> Runs;
    typedef tinymind::MultilayerPerceptron<Q8_8, 3, 1, 4, 2, Functions, true> Trains;
    static_assert(sizeof(Runs::NeuralNetworkOutputLayerType) == 2 * sizeof(Q8_8), "two outputs");
    static_assert(sizeof(Trains::NeuralNetworkOutputLayerType) == 2 * 2 * sizeof(Q8_8), "two outputs and their errors");

    // (3 + 1) * 4 weights into the hidden layer, (4 + 1) * 2 into the output
    // layer, and one number drawn and dropped for each output neuron, so that
    // a seed gives the weights it always gave.
    Counting::count() = 0;
    static Trains trains;
    BOOST_TEST(Counting::count() == 28u);

    const Trains& readOnly = trains;
    BOOST_TEST(firstWeight(readOnly) == 17);
    BOOST_TEST(readOnly.getHiddenLayerBiasNeuronWeightForConnection(0, 1).getValue() == 26);
    BOOST_TEST(readOnly.getLastHiddenLayer().getWeightForNeuronAndConnection(3, 1).getValue() == 24);

    static Trains copy;
    copy.setWeights(readOnly);
    BOOST_TEST(firstWeight(copy) == 17);
}

BOOST_AUTO_TEST_SUITE_END()
