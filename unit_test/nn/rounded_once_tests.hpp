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

// detail::RoundedOnce against exact integer arithmetic, and the training rules
// built on it (Adam, RMSprop, L2 weight decay) under the default policies.
// Included from nn_unit_test.cpp after optimizers_tests.hpp.

#pragma once

namespace rounded_once_tests
{
    typedef __int128_t Exact;

    // numerator / denominator (> 0) to nearest, ties away from zero, limited to Q.
    template<typename Q>
    long long nearest(const Exact numerator, const Exact denominator)
    {
        const Exact size = (numerator < 0) ? -numerator : numerator;
        const Exact rounded = (2 * size + denominator) / (2 * denominator);
        const Exact result = (numerator < 0) ? -rounded : rounded;
        const Exact low = static_cast<Exact>(Q::QFormatMinValue());
        const Exact high = static_cast<Exact>(Q::QFormatMaxValue());

        return static_cast<long long>((result < low) ? low : ((result > high) ? high : result));
    }

    template<typename Q>
    Q raw(const long long value)
    {
        Q result;
        result.setValue(static_cast<typename Q::FullWidthValueType>(value));
        return result;
    }

    // How many of the results for a, b and c differ from the exact ones.
    template<typename Q>
    unsigned wrong(const long long a, const long long b, const long long c)
    {
        typedef tinymind::detail::RoundedOnce<Q> Rounded;
        const Exact one = static_cast<Exact>(1) << Q::NumberOfFractionalBits;
        const Exact ab = static_cast<Exact>(a) * b;
        const long long low = static_cast<long long>(Q::QFormatMinValue());
        const long long high = static_cast<long long>(Q::QFormatMaxValue());
        const long long rate = (c < 0) ? 0 : ((c > static_cast<long long>(one)) ? static_cast<long long>(one) : c);
        unsigned count = 0;

        // a * b / 2^frac keeps the bits below the binary point until c is
        // applied, then drops what is below an LSB before the last rounding,
        // so the result is within one LSB of nearest, and equal to it unless
        // the exact value is within 2^-frac LSBs of a tie.
        const long long product = static_cast<long long>(Rounded::product(raw<Q>(a), raw<Q>(b), raw<Q>(c)).getValue());
        const Exact size = ((ab * c) < 0) ? -(ab * c) : (ab * c);
        const Exact kept = (size >> Q::NumberOfFractionalBits) * (((ab * c) < 0) ? -1 : 1);
        count += (product != nearest<Q>(kept, one)) ? 1u : 0u;

        const long long quotient = static_cast<long long>(Rounded::productOver(raw<Q>(a), raw<Q>(b), raw<Q>(c)).getValue());
        const long long expectedQuotient = (ab == 0) ? 0 : ((c > 0) ? nearest<Q>(ab, static_cast<Exact>(c)) : ((ab < 0) ? low : high));
        count += (quotient != expectedQuotient) ? 1u : 0u;

        const long long blend = static_cast<long long>(Rounded::blend(raw<Q>(a), raw<Q>(b), raw<Q>(c)).getValue());
        count += (blend != nearest<Q>((one - rate) * a + static_cast<Exact>(rate) * b, one)) ? 1u : 0u;

        const long long start = static_cast<long long>(Rounded::sumWithProduct(raw<Q>(c), raw<Q>(a), raw<Q>(b)).getValue());
        const Exact change = (((ab < 0) ? -ab : ab) + (one / 2)) >> Q::NumberOfFractionalBits;
        count += (start != nearest<Q>(static_cast<Exact>(c) + ((ab < 0) ? -change : change), 1)) ? 1u : 0u;

        return count;
    }

    // Every combination of the ends of the format, the values next to them,
    // those around 0 and 1, and random ones.
    template<typename Q>
    unsigned wrongOverRange()
    {
        const long long low = static_cast<long long>(Q::QFormatMinValue());
        const long long high = static_cast<long long>(Q::QFormatMaxValue());
        const long long one = 1ll << Q::NumberOfFractionalBits;
        std::vector<long long> values = {low, low + 1, high - 1, high, 0, 1, 2, 3, one / 2, one - 1, one, one + 1};
        if (low < 0)
        {
            values.insert(values.end(), {-1, -2, -3, -one / 2, 1 - one, -one, -one - 1});
        }
        std::mt19937_64 generator(7u);
        std::uniform_int_distribution<long long> any(low, high);
        for (int i = 0; i < 40; ++i)
        {
            values.push_back(any(generator));
        }

        unsigned count = 0;
        for (long long a : values)
        {
            for (long long b : values)
            {
                for (long long c : values)
                {
                    if ((a >= low) && (a <= high) && (b >= low) && (b <= high) && (c >= low) && (c <= high))
                    {
                        count += wrong<Q>(a, b, c);
                    }
                }
            }
        }
        return count;
    }

    template<typename Optimizer, typename Q>
    double weightAfter(const std::vector<double>& gradients, const double learningRate)
    {
        Optimizer optimizer;
        optimizer_tests::OneParameterLayer<Q> layer;
        for (const double gradient : gradients)
        {
            optimizer.step();
            optimizer.template updateWeights<void>(layer, 0, 0, optimizer_tests::fromDouble<Q>(gradient), optimizer_tests::fromDouble<Q>(learningRate));
        }
        return optimizer_tests::toDouble(layer.weight);
    }

    // Each gradient is followed by its exact opposite, so nothing should move.
    inline std::vector<double> cancellingGradients(const double size, const unsigned seed)
    {
        std::mt19937 generator(seed);
        std::vector<double> gradients;
        for (int i = 0; i < 5000; ++i)
        {
            const double raw = std::floor((2.0 * static_cast<double>(generator()) / 4294967296.0 - 1.0) * size * 65536.0);
            gradients.push_back(raw / 65536.0);
            gradients.push_back(-raw / 65536.0);
        }
        return gradients;
    }
}

BOOST_AUTO_TEST_SUITE(test_suite_rounded_once)

BOOST_AUTO_TEST_CASE(test_case_rounded_once_matches_exact_arithmetic)
{
    using rounded_once_tests::wrongOverRange;

    BOOST_TEST((wrongOverRange<tinymind::QValue<4, 4, true> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<4, 4, false> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<8, 8, true> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<8, 8, false> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<1, 15, true> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<16, 16, true> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<16, 16, false> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<24, 8, true> >()) == 0u);
    BOOST_TEST((wrongOverRange<tinymind::QValue<1, 31, true> >()) == 0u);
    // A format that does not fill its word.
    BOOST_TEST((wrongOverRange<tinymind::QValue<5, 7, true> >()) == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_rounded_once_64_bit_format)
{
    typedef tinymind::QValue<32, 32, true> Q;
    typedef tinymind::detail::RoundedOnce<Q> Rounded;
    const Q two(2, 0);
    const Q minusThree(-3, 0);
    const Q small = rounded_once_tests::raw<Q>(3);
    const Q largest = rounded_once_tests::raw<Q>(Q::QFormatMaxValue());
    const Q smallest = rounded_once_tests::raw<Q>(Q::QFormatMinValue());

    BOOST_TEST(Rounded::product(two, minusThree, two).getValue() == Q(-12, 0).getValue());
    BOOST_TEST(Rounded::product(small, Q(0, 1ull << 31), Q(1, 0)).getValue() == 2); // 1.5 LSB
    BOOST_TEST(Rounded::product(largest, largest, largest).getValue() == Q::QFormatMaxValue());
    BOOST_TEST(Rounded::product(smallest, largest, largest).getValue() == Q::QFormatMinValue());
    BOOST_TEST(Rounded::product(smallest, smallest, smallest).getValue() == Q::QFormatMinValue());
    BOOST_TEST(Rounded::productOver(two, minusThree, two).getValue() == minusThree.getValue());
    BOOST_TEST(Rounded::productOver(smallest, smallest, small).getValue() == Q::QFormatMaxValue());
    BOOST_TEST(Rounded::blend(smallest, largest, Q(1, 0)).getValue() == Q::QFormatMaxValue());
    BOOST_TEST(Rounded::blend(smallest, largest, Q(0, 0)).getValue() == Q::QFormatMinValue());
    BOOST_TEST(Rounded::sumWithProduct(largest, two, two).getValue() == Q::QFormatMaxValue());
}

// One gradient, then none. The first moment used to stop at -9 LSBs instead of
// 0, and learningRate x moment to round to -1 LSB: after one gradient of -0.01
// the weight fell by 3.8 in 10,000 steps.
BOOST_AUTO_TEST_CASE(test_case_fixed_point_optimizers_rest_without_a_gradient)
{
    typedef tinymind::QValue<16, 16, true> Q;
    using rounded_once_tests::weightAfter;
    std::vector<double> gradients(10001, 0.0);

    for (const double first : {-0.01, 0.01, -1.0, 1.0})
    {
        gradients[0] = first;
        const double adam = weightAfter<tinymind::AdamOptimizer<Q>, Q>(gradients, 0.001);
        const double rmsProp = weightAfter<tinymind::RmsPropOptimizer<Q>, Q>(gradients, 0.001);
        // Textbook Adam moves about 10 learning rates in all after one
        // gradient: its decaying first moment is worth that many steps.
        BOOST_TEST(std::fabs(adam) < 0.011);
        BOOST_TEST(std::fabs(rmsProp) < 0.004);
        // The same distance in both directions.
        gradients[0] = -first;
        BOOST_TEST(adam == -(weightAfter<tinymind::AdamOptimizer<Q>, Q>(gradients, 0.001)));
        BOOST_TEST(rmsProp == -(weightAfter<tinymind::RmsPropOptimizer<Q>, Q>(gradients, 0.001)));
    }
}

// Gradients that cancel exactly. Adam used to end between -1.0 and -3.8 and
// RMSprop between -0.8 and -1.9, where double stays within 0.01 of 0.
BOOST_AUTO_TEST_CASE(test_case_fixed_point_optimizers_do_not_drift)
{
    typedef tinymind::QValue<16, 16, true> Q;
    using rounded_once_tests::weightAfter;

    for (const double size : {0.1, 0.01, 0.001})
    {
        for (const double learningRate : {0.01, 0.001})
        {
            double adam = 0.0;
            double rmsProp = 0.0;
            for (unsigned seed = 1; seed <= 10; ++seed)
            {
                const std::vector<double> gradients = rounded_once_tests::cancellingGradients(size, seed);
                adam += weightAfter<tinymind::AdamOptimizer<Q>, Q>(gradients, learningRate) / 10.0;
                rmsProp += weightAfter<tinymind::RmsPropOptimizer<Q>, Q>(gradients, learningRate) / 10.0;
            }
            BOOST_TEST_INFO("gradients up to " << size << ", learning rate " << learningRate);
            BOOST_TEST(std::fabs(adam) < 0.02);
            BOOST_TEST_INFO("gradients up to " << size << ", learning rate " << learningRate);
            BOOST_TEST(std::fabs(rmsProp) < 0.02);
        }
    }
}

// learningRate x lambda is below one LSB at ordinary settings. It used to be
// rounded before the weight was applied, so a weight of 100 never changed.
BOOST_AUTO_TEST_CASE(test_case_weight_decay_below_one_lsb)
{
    typedef tinymind::QValue<16, 16, true> Q16;
    typedef tinymind::QValue<8, 8, true> Q8;
    Q16 up(100, 0);
    Q16 down(-100, 0);
    for (int i = 0; i < 10000; ++i)
    {
        up = tinymind::L2WeightDecay<Q16>::applyDecay(up, Q16(0, 655));
        down = tinymind::L2WeightDecay<Q16>::applyDecay(down, Q16(0, 655));
    }
    BOOST_TEST(optimizer_tests::toDouble(up) == 100.0 * std::pow(1.0 - (655.0 / 65536.0) * (66.0 / 65536.0), 10000.0), boost::test_tools::tolerance(0.001));
    BOOST_TEST(up.getValue() == -down.getValue());

    // Q8.8, learning rate 0.25: one step takes weight / 1024 off, to nearest.
    BOOST_TEST(tinymind::L2WeightDecay<Q8>::applyDecay(Q8(100, 0), Q8(0, 64)).getValue() == 25600 - 25);
    BOOST_TEST(tinymind::L2WeightDecay<Q8>::applyDecay(Q8(-100, 0), Q8(0, 64)).getValue() == -25600 + 25);
    // The documented limit: half an LSB is taken at a weight of 2, not below.
    BOOST_TEST(tinymind::L2WeightDecay<Q8>::applyDecay(Q8(2, 0), Q8(0, 64)).getValue() == 511);
    BOOST_TEST(tinymind::L2WeightDecay<Q8>::applyDecay(Q8(1, 255), Q8(0, 64)).getValue() == 511);
}

BOOST_AUTO_TEST_SUITE_END()

namespace rounded_once_tests
{
    // A 1-1-1 linear network whose input weight and bias weights start one
    // step from an end of the format and are pushed past it.
    template<typename Optimizer>
    void checkWeightsStopAtTheEnd(const int sign)
    {
        typedef tinymind::QValue<8, 8, true> Q;
        typedef tinymind::FixedPointTransferFunctions<Q,
                                                      tinymind::UniformRandomWeights<Q>,
                                                      tinymind::LinearActivationPolicy<Q>,
                                                      tinymind::LinearActivationPolicy<Q>,
                                                      1,
                                                      tinymind::DefaultNetworkInitializer<Q>,
                                                      tinymind::MeanSquaredErrorCalculator<Q, 1>,
                                                      tinymind::ZeroToleranceCalculator<Q>,
                                                      tinymind::NullGradientClippingPolicy<Q>,
                                                      tinymind::NullWeightDecayPolicy<Q>,
                                                      tinymind::FixedLearningRatePolicy<Q>,
                                                      Optimizer> Functions;
        typedef tinymind::NeuralNetwork<Q, 1, tinymind::HiddenLayers<1>, 1, Functions> Network;
        const Q nearTheEnd = raw<Q>(sign * 32760);
        const Q end = (sign > 0) ? raw<Q>(32767) : raw<Q>(-32768);
        const Q input = raw<Q>(256);
        Network network;

        network.setLearningRate(raw<Q>(64));
        network.getInputLayer().setWeightForNeuronAndConnection(0, 0, nearTheEnd);
        network.getInputLayer().setBiasNeuronWeightForConnection(0, nearTheEnd);
        network.getLastHiddenLayer().setWeightForNeuronAndConnection(0, 0, raw<Q>(2));
        network.getLastHiddenLayer().setBiasNeuronWeightForConnection(0, raw<Q>(0));

        const Q target = raw<Q>(sign * 25600);
        network.feedForward(&input);
        network.trainNetwork(&target);

        const Q weight = network.getInputLayer().getWeightForNeuronAndConnection(0, 0);
        const Q bias = network.getInputLayer().getBiasNeuronWeightForConnection(0);
        BOOST_TEST(weight.getValue() == end.getValue());
        BOOST_TEST(bias.getValue() == end.getValue());
    }
}

BOOST_AUTO_TEST_CASE(test_case_weights_stop_at_the_end_of_the_format)
{
    using namespace rounded_once_tests;
    typedef tinymind::QValue<8, 8, true> Q;

    for (int sign = -1; sign <= 1; sign += 2)
    {
        checkWeightsStopAtTheEnd<tinymind::NullOptimizerPolicy<Q> >(sign);
        checkWeightsStopAtTheEnd<tinymind::AdamOptimizer<Q> >(sign);
        checkWeightsStopAtTheEnd<tinymind::RmsPropOptimizer<Q> >(sign);
    }
}

BOOST_AUTO_TEST_CASE(test_case_mean_rounded_to_nearest)
{
    using namespace rounded_once_tests;
    typedef tinymind::QValue<8, 8, true> Q;
    typedef tinymind::QValue<16, 16, true> Wide;
    unsigned wrongValues = 0;

    for (long long value = -32768; value <= 32767; ++value)
    {
        for (size_t count = 1; count <= 33u; ++count)
        {
            const Q mean = tinymind::detail::divideByCountNearest(raw<Q>(value), count);
            wrongValues += (static_cast<long long>(mean.getValue()) != nearest<Q>(value, static_cast<Exact>(count))) ? 1u : 0u;
        }
    }
    BOOST_TEST(wrongValues == 0u);

    const Wide mean = tinymind::detail::divideByCountNearest(raw<Wide>(-2147483647LL - 1LL), 7u);
    BOOST_TEST(static_cast<long long>(mean.getValue()) == nearest<Wide>(static_cast<Exact>(-2147483647LL - 1LL), 7));
    BOOST_TEST(tinymind::detail::divideByCountNearest(1.0, 4u) == 0.25);
}

namespace rounded_once_tests
{
    // The limit keeps every gradient whose square fits the format, and gives
    // the largest such value, with the gradient's sign, for any other one.
    template<typename Q>
    void checkSquareFits()
    {
        typedef tinymind::detail::SquareFits<Q> Fits;
        const long long end = static_cast<long long>(Q::QFormatMaxValue());
        const long long largest = static_cast<long long>(Fits::limit(raw<Q>(end)).getValue());
        const Exact one = static_cast<Exact>(1) << Q::NumberOfFractionalBits;

        BOOST_TEST((static_cast<Exact>(largest) * largest <= end * one));
        BOOST_TEST((static_cast<Exact>(largest + 1) * (largest + 1) > end * one));
        for (long long value = largest - 2; value <= largest + 2; ++value)
        {
            const long long expected = (value > largest) ? largest : value;
            BOOST_TEST(static_cast<long long>(Fits::limit(raw<Q>(value)).getValue()) == expected);
            BOOST_TEST(static_cast<long long>(Fits::limit(raw<Q>(-value)).getValue()) == -expected);
        }
        BOOST_TEST(static_cast<long long>(Fits::limit(raw<Q>(-end - 1)).getValue()) == -largest);
    }
}

BOOST_AUTO_TEST_CASE(test_case_a_limited_gradient_has_a_square_that_fits)
{
    using namespace rounded_once_tests;

    checkSquareFits<tinymind::QValue<8, 8, true> >();
    checkSquareFits<tinymind::QValue<4, 12, true> >();
    checkSquareFits<tinymind::QValue<16, 16, true> >();
    checkSquareFits<tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> >();
}
