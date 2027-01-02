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

#pragma once

// UniformRandomWeights (random.hpp) and the float and double transfer functions
// (floatingPointTransferFunctions.hpp). They are tested here and not in
// unit_test/nn because that suite specializes Constants<double> and the
// activation policies itself, which the header also does.

#include "neuralnet.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "floatingPointTransferFunctions.hpp"
#include "random.hpp"

namespace {

template<typename ValueType>
struct WeightAsDouble
{
    static double of(const ValueType& value)
    {
        return static_cast<double>(value.getValue()) / std::ldexp(1.0, ValueType::NumberOfFractionalBits);
    }
};

template<>
struct WeightAsDouble<float>
{
    static double of(const float value) { return value; }
};

template<>
struct WeightAsDouble<double>
{
    static double of(const double value) { return value; }
};

// The bounds allow for 65536 draws: the mean's standard error is 0.0011, and a
// coarse format rounds toward 0, which costs the deviation up to one step.
template<typename ValueType>
void checkWeightsAreUniform(const double step)
{
    typedef tinymind::UniformRandomWeights<ValueType> Weights;
    const int count = 65536;
    double sum = 0.0, squares = 0.0, low = 1.0, high = -1.0;

    Weights::seed(7u);
    for (int i = 0; i < count; ++i)
    {
        const double weight = WeightAsDouble<ValueType>::of(Weights::generateRandomWeight());
        sum += weight;
        squares += weight * weight;
        low = std::min(low, weight);
        high = std::max(high, weight);
    }

    BOOST_TEST(low >= -0.5);
    BOOST_TEST(high < 0.5);
    BOOST_TEST(low <= -0.5 + step + 0.001);
    BOOST_TEST(high >= 0.5 - step - 0.001);
    BOOST_TEST(std::fabs(sum / count) < 0.006);
    BOOST_TEST(std::fabs(std::sqrt(squares / count) - std::sqrt(1.0 / 12.0)) < 0.005 + step);

    // The same seed draws the same weights, another seed other ones.
    double first[8], again[8], other[8];
    Weights::seed(1u);
    for (double& weight : first) { weight = WeightAsDouble<ValueType>::of(Weights::generateRandomWeight()); }
    Weights::seed(1u);
    for (double& weight : again) { weight = WeightAsDouble<ValueType>::of(Weights::generateRandomWeight()); }
    Weights::seed(2u);
    for (double& weight : other) { weight = WeightAsDouble<ValueType>::of(Weights::generateRandomWeight()); }
    BOOST_TEST(std::equal(first, first + 8, again));
    BOOST_TEST(!std::equal(first, first + 8, other));
}

template<typename ValueType>
struct FloatNetwork
{
    typedef tinymind::FloatingPointTransferFunctions<
        ValueType,
        tinymind::UniformRandomWeights,
        tinymind::TanhActivationPolicy,
        tinymind::SigmoidActivationPolicy> TransferFunctions;
    typedef tinymind::NeuralNetwork<ValueType, 2, tinymind::HiddenLayers<4>, 1, TransferFunctions> Type;
};

template<typename ValueType>
void checkFloatTransferFunctions()
{
    typedef typename FloatNetwork<ValueType>::TransferFunctions TF;
    const ValueType x = static_cast<ValueType>(0.3);
    const double tolerance = 1e-6;

    BOOST_TEST(std::fabs(TF::hiddenNeuronActivationFunction(x) - std::tanh(0.3)) < tolerance);
    BOOST_TEST(std::fabs(TF::outputNeuronActivationFunction(x) - 1.0 / (1.0 + std::exp(-0.3))) < tolerance);
    // The derivatives take the activation's output.
    BOOST_TEST(std::fabs(TF::hiddenNeuronActivationFunctionDerivative(x) - 0.91) < tolerance);
    BOOST_TEST(std::fabs(TF::outputNeuronActivationFunctionDerivative(x) - 0.21) < tolerance);
    BOOST_TEST(std::fabs(TF::calculateOutputGradient(static_cast<ValueType>(1), x) - 0.7 * 0.21) < tolerance);

    const ValueType target[1] = {static_cast<ValueType>(1)};
    BOOST_TEST(std::fabs(TF::calculateError(target, &x) - 0.49) < tolerance);
    BOOST_TEST(TF::isWithinZeroTolerance(static_cast<ValueType>(0.00005)));
    BOOST_TEST(TF::isWithinZeroTolerance(static_cast<ValueType>(-0.00005)));
    BOOST_TEST(!TF::isWithinZeroTolerance(static_cast<ValueType>(0.001)));
    BOOST_TEST(!TF::isWithinZeroTolerance(static_cast<ValueType>(-0.001)));

    BOOST_TEST(TF::negate(x) == -x);
    BOOST_TEST(TF::noOpDeltaWeight() == static_cast<ValueType>(1));
    BOOST_TEST(TF::noOpWeight() == static_cast<ValueType>(1));
    BOOST_TEST(TF::initialOutputValue() == static_cast<ValueType>(0));
    BOOST_TEST(tinymind::Constants<ValueType>::one() == static_cast<ValueType>(1));
    BOOST_TEST(tinymind::Constants<ValueType>::negativeOne() == static_cast<ValueType>(-1));
    BOOST_TEST(tinymind::Constants<ValueType>::zero() == static_cast<ValueType>(0));
}

template<typename ValueType>
void checkFloatNetworkLearnsXor()
{
    const ValueType inputs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const ValueType targets[4][1] = {{0}, {1}, {1}, {0}};
    unsigned seedsThatLearned = 0;

    for (uint32_t seed = 1; seed <= 10; ++seed)
    {
        tinymind::UniformRandomWeights<ValueType>::seed(seed);
        typename FloatNetwork<ValueType>::Type nn;
        uint32_t random = seed;
        for (int i = 0; i < 40000; ++i)
        {
            random = (random * 1103515245u) + 12345u;
            const uint32_t pattern = (random >> 16) & 3u;
            nn.feedForward(inputs[pattern]);
            nn.trainNetwork(targets[pattern]);
        }
        bool learned = true;
        for (int pattern = 0; pattern < 4; ++pattern)
        {
            ValueType output[1];
            nn.feedForward(inputs[pattern]);
            nn.getLearnedValues(output);
            learned = learned && ((output[0] > static_cast<ValueType>(0.5)) == (targets[pattern][0] > static_cast<ValueType>(0.5)));
        }
        seedsThatLearned += learned ? 1u : 0u;
    }

    BOOST_TEST(seedsThatLearned >= 9u);
}

} // namespace

BOOST_AUTO_TEST_SUITE(test_suite_transfer_functions)

BOOST_AUTO_TEST_CASE(test_case_random_weights_are_uniform)
{
    checkWeightsAreUniform<QValue<4, 4, true>>(0.0625);
    checkWeightsAreUniform<QValue<8, 8, true>>(0.00390625);
    checkWeightsAreUniform<QValue<24, 8, true>>(0.00390625);
    checkWeightsAreUniform<QValue<1, 15, true>>(0.0);
    checkWeightsAreUniform<QValue<16, 16, true>>(0.0);
    checkWeightsAreUniform<QValue<8, 24, true, tinymind::RoundUpPolicy>>(0.0);
    checkWeightsAreUniform<QValue<32, 32, true>>(0.0);
    checkWeightsAreUniform<float>(0.0);
    checkWeightsAreUniform<double>(0.0);
}

// seed() mixes this value to 0, a state that the generator never leaves.
BOOST_AUTO_TEST_CASE(test_case_random_weights_survive_the_zero_state)
{
    typedef tinymind::UniformRandomWeights<double> Weights;
    Weights::seed(0x61C88647u);
    Weights::generateRandomWeight();
    Weights::generateRandomWeight();
    const double third = Weights::generateRandomWeight();
    const double fourth = Weights::generateRandomWeight();
    BOOST_TEST(third != fourth);
}

BOOST_AUTO_TEST_CASE(test_case_float_transfer_functions)
{
    checkFloatTransferFunctions<float>();
    checkFloatTransferFunctions<double>();
}

BOOST_AUTO_TEST_CASE(test_case_float_networks_learn_xor)
{
    checkFloatNetworkLearnsXor<float>();
    checkFloatNetworkLearnsXor<double>();
}

BOOST_AUTO_TEST_SUITE_END()
