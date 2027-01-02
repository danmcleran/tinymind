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

// What every trainable layer promises: deltas are minus the derivative of the
// loss, a layer's backward pass turns its output's deltas into its input's, and
// a positive learning rate lowers the loss. Included from nn_unit_test.cpp.

#pragma once

#include <cmath>

#include "binarylayer.hpp"
#include "conv1d.hpp"
#include "conv2d.hpp"
#include "densehead.hpp"
#include "depthwiseconv2d.hpp"
#include "pointwiseconv2d.hpp"
#include "selfattention1d.hpp"
#include "ternarylayer.hpp"

namespace training_contract_tests
{
    typedef tinymind::QValue<16, 16, true> Q16_16;

    // Repeatable values in [-1, 1).
    struct Uniform
    {
        static unsigned& state()
        {
            static unsigned value = 1u;
            return value;
        }

        static double next()
        {
            state() = state() * 1103515245u + 12345u;
            return static_cast<double>((state() >> 16) & 0x7FFFu) / 16384.0 - 1.0;
        }

        static double generateRandomWeight()
        {
            return next();
        }
    };

    // One signature for the backward pass of both kinds of layer: the attention
    // layer keeps its input, the others are given it again.
    template<typename Layer>
    void backward(Layer& layer, const double* deltas, const double* input, double* inputDeltas)
    {
        layer.backward(deltas, input, inputDeltas);
    }

    template<size_t N, size_t D, size_t P>
    void backward(tinymind::SelfAttention1D<double, N, D, P>& layer, const double* deltas, const double*, double* inputDeltas)
    {
        layer.backward(deltas, inputDeltas);
    }

    template<size_t Size>
    double squaredError(const double (&output)[Size], const double (&target)[Size])
    {
        double loss = 0.0;
        for (size_t i = 0; i < Size; ++i)
        {
            loss += 0.5 * (output[i] - target[i]) * (output[i] - target[i]);
        }

        return loss;
    }

    // Input deltas against differences of the loss, then steps with a positive
    // learning rate.
    template<typename Layer, size_t InputSize, size_t OutputSize>
    void checkLayer(const double learningRate)
    {
        static Layer layer;
        double input[InputSize], output[OutputSize], target[OutputSize], deltas[OutputSize], inputDeltas[InputSize];

        Uniform::state() = 7u;
        layer.template initializeWeights<Uniform>();
        for (double& v : input) { v = Uniform::next(); }
        for (double& v : target) { v = Uniform::next(); }

        layer.forward(input, output);
        for (size_t i = 0; i < OutputSize; ++i)
        {
            deltas[i] = target[i] - output[i];
        }
        for (double& v : inputDeltas) { v = 99.0; }
        backward(layer, deltas, input, inputDeltas);

        const double h = 1e-6;
        for (size_t i = 0; i < InputSize; ++i)
        {
            const double x = input[i];
            input[i] = x + h;
            layer.forward(input, output);
            const double above = squaredError(output, target);
            input[i] = x - h;
            layer.forward(input, output);
            const double below = squaredError(output, target);
            input[i] = x;
            BOOST_TEST(std::fabs(inputDeltas[i] + (above - below) / (2.0 * h)) < 1e-6);
        }

        layer.forward(input, output);
        double loss = squaredError(output, target);
        const double first = loss;
        for (unsigned step = 0; step < 50u; ++step)
        {
            for (size_t i = 0; i < OutputSize; ++i)
            {
                deltas[i] = target[i] - output[i];
            }
            backward(layer, deltas, input, nullptr);
            layer.updateWeights(learningRate);
            layer.forward(input, output);
            const double next = squaredError(output, target);
            BOOST_TEST(next <= loss);
            loss = next;
        }
        BOOST_TEST(loss < 0.9 * first);
    }

    void rebuild(tinymind::BinaryDense<double, 8, 3>& layer)
    {
        layer.binarizeWeights();
    }

    void rebuild(tinymind::TernaryDense<double, 8, 3, 50>& layer)
    {
        layer.ternarizeWeights();
    }

    // The layers with binary and ternary weights: their loss falls in jumps.
    template<typename Layer, size_t InputSize, size_t OutputSize>
    void checkMultiplyFreeLayer(const double learningRate)
    {
        static Layer layer;
        double input[InputSize], output[OutputSize], target[OutputSize], deltas[OutputSize];

        Uniform::state() = 11u;
        for (size_t i = 0; i < InputSize; ++i)
        {
            for (size_t j = 0; j < OutputSize; ++j)
            {
                layer.setLatentWeight(j, i, Uniform::next());
            }
        }
        rebuild(layer);
        for (double& v : input) { v = Uniform::next(); }
        for (double& v : target) { v = 3.0 * Uniform::next(); }

        layer.forward(input, output);
        const double first = squaredError(output, target);
        for (unsigned step = 0; step < 50u; ++step)
        {
            for (size_t i = 0; i < OutputSize; ++i)
            {
                deltas[i] = target[i] - output[i];
            }
            layer.backward(deltas, input, nullptr);
            layer.updateWeights(learningRate);
            layer.forward(input, output);
        }
        BOOST_TEST(squaredError(output, target) < 0.5 * first);
    }

    typedef test_suite_tier1_features::RecurrentGradientCheckTransferFunctions Functions;

    // trainNetwork()'s input deltas against differences of the loss. They must
    // belong to the weights before the update, so the network also learns.
    template<typename Network, size_t Inputs, size_t Outputs>
    void checkNetwork(const double learningRate)
    {
        static Network network;
        const double target[2] = {0.9, 0.2};
        double input[Inputs], output[Outputs], deltas[Inputs];

        network.setLearningRate(learningRate);
        Uniform::state() = 5u;
        for (double& v : input) { v = Uniform::next(); }

        const double h = 1e-5;
        double expected[Inputs];
        for (size_t i = 0; i < Inputs; ++i)
        {
            double loss[2];
            for (size_t side = 0; side < 2; ++side)
            {
                double moved[Inputs];
                for (size_t k = 0; k < Inputs; ++k) { moved[k] = input[k]; }
                moved[i] += side ? h : -h;
                network.resetState();
                network.feedForward(moved);
                network.getLearnedValues(output);
                loss[side] = 0.0;
                for (size_t k = 0; k < Outputs; ++k)
                {
                    loss[side] += 0.5 * (output[k] - target[k]) * (output[k] - target[k]);
                }
            }
            expected[i] = -(loss[1] - loss[0]) / (2.0 * h);
        }

        network.resetState();
        network.feedForward(input);
        network.trainNetwork(target);
        network.getInputDeltas(deltas);
        double largest = 0.0;
        for (size_t i = 0; i < Inputs; ++i)
        {
            BOOST_TEST(std::fabs(deltas[i] - expected[i]) < 1e-6);
            largest = (std::fabs(expected[i]) > largest) ? std::fabs(expected[i]) : largest;
        }
        BOOST_TEST(largest > 1e-4);
    }
}

BOOST_AUTO_TEST_CASE(test_case_layer_deltas_and_learning_rate_sign)
{
    using namespace training_contract_tests;

    checkLayer<tinymind::Conv1D<double, 11, 3, 1, 2>, 11, 18>(0.05);
    checkLayer<tinymind::Conv1D<double, 12, 3, 4, 2>, 12, 6>(0.1);      // input 3 and 7 are not read
    checkLayer<tinymind::Conv1D<double, 12, 4, 3, 3>, 12, 9>(0.1);
    checkLayer<tinymind::Conv2D<double, 5, 6, 2, 2, 3, 1, 2, 3>, 60, 24>(0.05);
    checkLayer<tinymind::Conv2D<double, 7, 7, 1, 2, 2, 3, 3, 2>, 49, 8>(0.1);
    checkLayer<tinymind::DepthwiseConv2D<double, 5, 6, 3, 3, 2, 2, 1>, 90, 30>(0.05);
    checkLayer<tinymind::DepthwiseConv2D<double, 7, 7, 2, 2, 2, 3, 3>, 98, 8>(0.1);
    checkLayer<tinymind::PointwiseConv2D<double, 3, 2, 4, 3>, 24, 18>(0.05);
    checkLayer<tinymind::SelfAttention1D<double, 4, 3, 2>, 12, 8>(0.05);
    checkLayer<tinymind::SelfAttention1D<double, 3, 2, 4>, 6, 12>(0.05);

    checkMultiplyFreeLayer<tinymind::BinaryDense<double, 8, 3>, 8, 3>(0.02);
    checkMultiplyFreeLayer<tinymind::TernaryDense<double, 8, 3, 50>, 8, 3>(0.02);
}

BOOST_AUTO_TEST_CASE(test_case_network_input_deltas)
{
    using namespace training_contract_tests;

    checkNetwork<tinymind::NeuralNetwork<double, 3, tinymind::HiddenLayers<4>, 2, Functions>, 3, 2>(0.5);
    checkNetwork<tinymind::NeuralNetwork<double, 3, tinymind::HiddenLayers<5, 4>, 2, Functions>, 3, 2>(0.5);
    checkNetwork<tinymind::ElmanNeuralNetwork<double, 3, 4, 2, Functions>, 3, 2>(0.5);
    checkNetwork<tinymind::LstmNeuralNetwork<double, 3, tinymind::HiddenLayers<4>, 2, Functions>, 3, 2>(0.5);
    checkNetwork<tinymind::LstmNeuralNetwork<double, 3, tinymind::HiddenLayers<4, 3>, 2, Functions>, 3, 2>(0.5);
    checkNetwork<tinymind::GruNeuralNetwork<double, 3, tinymind::HiddenLayers<4>, 2, Functions>, 3, 2>(0.5);
}

// A convolution, attention and a network, each trained from the deltas of the
// next: the sign of a slope, at any position, that no single layer is given.
BOOST_AUTO_TEST_CASE(test_case_train_through_three_layers)
{
    using namespace training_contract_tests;

    typedef tinymind::Conv2D<double, 1, 12, 1, 1, 3, 1, 1, 3> Conv;       // 10 positions of 3 channels
    typedef tinymind::SelfAttention1D<double, 10, 3, 3> Attention;
    typedef tinymind::NeuralNetwork<double, 30, tinymind::HiddenLayers<6>, 2, Functions> Network;
    static Conv conv;
    static Attention attention;
    static Network network;

    Uniform::state() = 3u;
    conv.initializeWeights<Uniform>();
    attention.initializeWeights<Uniform>();
    network.setLearningRate(0.1);
    network.setMomentumRate(0.0);
    network.setAccelerationRate(0.0);

    double first = 0.0, last = 0.0;
    unsigned right = 0;
    for (unsigned epoch = 0; epoch < 60u; ++epoch)
    {
        last = 0.0;
        right = 0;
        for (unsigned sample = 0; sample < 40u; ++sample)
        {
            Uniform::state() = 1000u + sample;
            double input[12], features[Conv::OutputSize], attended[Attention::OutputSize], output[2];
            const bool up = (sample % 2u) != 0u;
            const double offset = Uniform::next();
            for (size_t i = 0; i < 12; ++i)
            {
                input[i] = offset + (up ? 0.08 : -0.08) * static_cast<double>(i) + 0.1 * Uniform::next();
            }
            const double target[2] = {up ? 1.0 : 0.0, up ? 0.0 : 1.0};

            conv.forward(input, features);
            attention.forward(features, attended);
            network.feedForward(attended);
            network.getLearnedValues(output);
            last += squaredError(output, target);
            right += ((output[0] > output[1]) == up) ? 1u : 0u;

            double attendedDeltas[Attention::OutputSize], featureDeltas[Conv::OutputSize];
            network.trainNetwork(target);
            network.getInputDeltas(attendedDeltas);
            attention.backward(attendedDeltas, featureDeltas);
            conv.backward(featureDeltas, input, nullptr);
            attention.updateWeights(0.01);
            conv.updateWeights(0.01);
        }
        first = (epoch == 0u) ? last : first;
    }
    BOOST_TEST(last < 0.1 * first);
    BOOST_TEST(right == 40u);

    // The deltas that arrive in front of the convolution are those of the whole
    // pipeline.
    double input[12], features[Conv::OutputSize], attended[Attention::OutputSize], output[2], expected[12], deltas[12];
    const double target[2] = {0.3, 0.6};
    const double h = 1e-5;
    for (double& v : input) { v = Uniform::next(); }
    for (size_t i = 0; i < 12; ++i)
    {
        double loss[2];
        const double x = input[i];
        for (size_t side = 0; side < 2; ++side)
        {
            input[i] = side ? (x + h) : (x - h);
            conv.forward(input, features);
            attention.forward(features, attended);
            network.feedForward(attended);
            network.getLearnedValues(output);
            loss[side] = squaredError(output, target);
        }
        input[i] = x;
        expected[i] = (loss[0] - loss[1]) / (2.0 * h);
    }
    conv.forward(input, features);
    attention.forward(features, attended);
    network.feedForward(attended);
    network.trainNetwork(target);

    double attendedDeltas[Attention::OutputSize], featureDeltas[Conv::OutputSize];
    network.getInputDeltas(attendedDeltas);
    attention.backward(attendedDeltas, featureDeltas);
    conv.backward(featureDeltas, input, deltas);
    for (size_t i = 0; i < 12; ++i)
    {
        BOOST_TEST(std::fabs(deltas[i] - expected[i]) < 1e-6);
    }
}

// The attention layer's input deltas in fixed point, against the same layer in
// double.
BOOST_AUTO_TEST_CASE(test_case_attention_input_deltas_fixed_point)
{
    using namespace training_contract_tests;

    tinymind::SelfAttention1D<double, 4, 3, 2> reference;
    tinymind::SelfAttention1D<Q16_16, 4, 3, 2> layer;
    Uniform::state() = 9u;
    double input[12], output[8], deltas[8], inputDeltas[12];
    Q16_16 inputQ[12], outputQ[8], deltasQ[8], inputDeltasQ[12];

    for (size_t i = 0; i < 18; ++i)
    {
        const double w = Uniform::next();
        reference.setWeight(i, w);
        layer.setWeight(i, tinymind::ValueConverter<double, Q16_16>::convertToDestinationType(w));
    }
    for (size_t i = 0; i < 12; ++i)
    {
        input[i] = Uniform::next();
        inputQ[i] = tinymind::ValueConverter<double, Q16_16>::convertToDestinationType(input[i]);
    }
    for (size_t i = 0; i < 8; ++i)
    {
        deltas[i] = Uniform::next();
        deltasQ[i] = tinymind::ValueConverter<double, Q16_16>::convertToDestinationType(deltas[i]);
    }

    reference.forward(input, output);
    reference.backward(deltas, inputDeltas);
    layer.forward(inputQ, outputQ);
    layer.backward(deltasQ, inputDeltasQ);
    for (size_t i = 0; i < 12; ++i)
    {
        BOOST_TEST(std::fabs(static_cast<double>(inputDeltasQ[i].getValue()) / 65536.0 - inputDeltas[i]) < 2e-3);
    }
}
