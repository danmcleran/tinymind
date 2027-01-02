/**
* Copyright (c) 2026 Dan McLeran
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

// Included by nn_unit_test.cpp. Training errors and constants that do not fit
// the fixed-point format (detail::LimitedDifference and detail::ConstantRatio
// in cpp/widearithmetic.hpp). A target can be further from the output than
// the format can express; the difference wrapped, and the weights moved away
// from the target. 100 is not a number in Q4.12, so a percentage must not be
// formed as a quotient of two QValues.

#include <random>

namespace output_error_range_tests
{
    typedef tinymind::QValue<8, 8, true> Q88;
    typedef tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy, tinymind::MinMaxSaturatePolicy> Q88Saturating;
    typedef tinymind::QValue<8, 8, false> UQ88;
    typedef tinymind::QValue<5, 7, true> Q57;
    typedef tinymind::QValue<8, 16, true> Q816;
    typedef tinymind::QValue<16, 16, true> Q1616;
    typedef tinymind::QValue<16, 16, false> UQ1616;
    typedef tinymind::QValue<32, 32, true> Q3232;
    typedef tinymind::QValue<4, 12, true> Q412;

    typedef tinymind::FixedPointTransferFunctions<
        Q88,
        UniformRealRandomNumberGenerator<Q88>,
        tinymind::ReluActivationPolicy<Q88>,
        tinymind::LinearActivationPolicy<Q88>,
        1> TransferFunctions;
    typedef tinymind::MultilayerPerceptron<Q88, 1, 1, 1, 1, TransferFunctions> Network;

    template<typename V>
    double toDouble(const V& value)
    {
        return static_cast<double>(value.getValue()) / static_cast<double>(1ull << V::NumberOfFractionalBits);
    }

    // What an output layer calculator needs of its layer.
    struct OutputLayer
    {
        static const size_t NumberOfNeuronsInLayer = 2;

        Q88 getOutputValueForNeuron(const size_t neuron) const { return outputs[neuron]; }
        Q88 getActivationDerivativeArgumentForNeuron(const size_t neuron) const { return outputs[neuron]; }
        void setNodeDeltaForNeuron(const size_t neuron, const Q88& delta) { deltas[neuron] = delta; }

        Q88 outputs[2];
        Q88 deltas[2];
    };

    // a - b against exact integers, at the ends of the format and between.
    template<typename V>
    void checkDifferences()
    {
        const __int128_t lowest = static_cast<__int128_t>(V::QFormatMinValue());
        const __int128_t highest = static_cast<__int128_t>(V::QFormatMaxValue());
        std::mt19937_64 generator(3);
        unsigned wrong = 0;
        for (unsigned trial = 0; trial < 4000; ++trial)
        {
            __int128_t raw[2];
            V value[2];
            for (size_t k = 0; k < 2; ++k)
            {
                const uint64_t draw = generator();
                raw[k] = (draw % 8 == 0) ? lowest : ((draw % 8 == 1) ? highest : (lowest + static_cast<__int128_t>(draw >> 3) % (highest - lowest + 1)));
                value[k].setValue(static_cast<typename V::FullWidthValueType>(raw[k]));
            }
            const __int128_t exact = raw[0] - raw[1];
            const __int128_t expected = (exact < lowest) ? lowest : ((exact > highest) ? highest : exact);
            const V difference = tinymind::detail::LimitedDifference<V>::of(value[0], value[1]);
            wrong += (static_cast<__int128_t>(difference.getValue()) == expected) ? 0u : 1u;
        }
        BOOST_TEST(wrong == 0u);
    }
}

BOOST_AUTO_TEST_SUITE(test_suite_output_error_range)

BOOST_AUTO_TEST_CASE(test_case_limited_difference)
{
    using namespace output_error_range_tests;

    checkDifferences<Q88>();
    checkDifferences<Q88Saturating>();
    checkDifferences<UQ88>();
    checkDifferences<Q57>();
    checkDifferences<Q816>();
    checkDifferences<Q1616>();
    checkDifferences<UQ1616>();
    checkDifferences<Q3232>();
}

BOOST_AUTO_TEST_CASE(test_case_network_trains_toward_a_far_target)
{
    using namespace output_error_range_tests;

    // The output starts at -60 and the target is 100. The error, 160, came
    // out as -96, so the first step went down.
    srand(RANDOM_SEED);
    static Network nn;
    nn.setLearningRate(Q88(0, 64));
    nn.setMomentumRate(Q88(0, 0));
    nn.setAccelerationRate(Q88(0, 0));
    nn.getInputLayer().setWeightForNeuronAndConnection(0, 0, Q88(1, 0));
    nn.getInputLayer().setBiasNeuronWeightForConnection(0, Q88(0, 0));
    nn.getLastHiddenLayer().setWeightForNeuronAndConnection(0, 0, Q88(0, 0));
    nn.getLastHiddenLayer().setBiasNeuronWeightForConnection(0, Q88(-60, 0));

    // An input of 0 leaves the bias as the only weight that trains.
    const Q88 input(0, 0);
    const Q88 target(100, 0);
    Q88 output;
    nn.feedForward(&input);
    nn.getLearnedValues(&output);
    BOOST_TEST(toDouble(output) == -60.0);

    double previous = -60.0;
    for (int step = 0; step < 30; ++step)
    {
        nn.trainNetwork(&target);
        nn.feedForward(&input);
        nn.getLearnedValues(&output);
        BOOST_REQUIRE_GE(toDouble(output), previous);
        previous = toDouble(output);
    }
    BOOST_TEST(std::abs(previous - 100.0) < 0.1);
}

BOOST_AUTO_TEST_CASE(test_case_output_deltas_far_from_target)
{
    using namespace output_error_range_tests;

    const Q88 targets[2] = {Q88(100, 0), Q88(-100, 0)};
    OutputLayer layer;
    layer.outputs[0] = Q88(-60, 0);
    layer.outputs[1] = Q88(60, 0);

    tinymind::OutputLayerNodeDeltasCalculator<TransferFunctions, OutputLayer>::calculateOutputLayerNodeDeltas(layer, targets);
    BOOST_TEST(layer.deltas[0].getValue() == Q88::QFormatMaxValue());
    BOOST_TEST(layer.deltas[1].getValue() == Q88::QFormatMinValue());

    BOOST_TEST(TransferFunctions::calculateOutputGradient(targets[0], layer.outputs[0]).getValue() == Q88::QFormatMaxValue());
    BOOST_TEST(TransferFunctions::calculateOutputGradient(targets[1], layer.outputs[1]).getValue() == Q88::QFormatMinValue());

    Q88 deltas[2];
    tinymind::SquaredErrorHeadLoss<Q88>::outputDeltas(layer.outputs, targets, deltas, 2);
    BOOST_TEST(deltas[0].getValue() == Q88::QFormatMaxValue());
    BOOST_TEST(deltas[1].getValue() == Q88::QFormatMinValue());
}

BOOST_AUTO_TEST_CASE(test_case_percentages_in_narrow_formats)
{
    using namespace output_error_range_tests;

    // 100 / 80 in Q4.12 was 4 / 0: kept values were scaled by 8, not 1.25.
    srand(RANDOM_SEED);
    tinymind::Dropout<Q412, 64, 20> dropout;
    Q412 values[64];
    Q412 kept[64];
    for (size_t i = 0; i < 64; ++i)
    {
        values[i] = Q412(1, 0);
    }
    dropout.forward(values, kept);
    unsigned wrong = 0;
    for (size_t i = 0; i < 64; ++i)
    {
        wrong += (toDouble(kept[i]) == (dropout.getMask(i) ? 1.25 : 0.0)) ? 0u : 1u;
    }
    BOOST_TEST(wrong == 0u);

    // Weights of +-1 and +-0.1 have a mean size of 0.55; 30% of it is 0.165, so the
    // small ones become 0. The threshold was negative, and none did.
    tinymind::TernaryDense<Q412, 4, 1, 30> layer;
    for (size_t i = 0; i < 4; ++i)
    {
        const Q412 size = (i % 2 == 0) ? Q412(1, 0) : Q412(0, 410);
        layer.setLatentWeight(0, i, (i < 2) ? size : Q412(Q412(0, 0) - size));
    }
    layer.ternarizeWeights();
    for (size_t i = 0; i < 4; ++i)
    {
        BOOST_TEST((layer.getTernaryWeight(0, i) == tinymind::detail::TERNARY_ZERO) == (i % 2 == 1));
    }

    // Scaling by 100 / 1 does not fit Q4.12: the largest value it has.
    BOOST_TEST(tinymind::detail::ConstantRatio<Q412>::of(100u, 1u).getValue() == Q412::QFormatMaxValue());
    BOOST_TEST(tinymind::detail::ConstantRatio<Q88>::of(100u, 1u).getValue() == Q88(100, 0).getValue());
}

BOOST_AUTO_TEST_SUITE_END()
