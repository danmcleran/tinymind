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

// Included by nn_unit_test.cpp. Means whose sum, or whose count, does not fit
// the fixed-point format they are taken in (cpp/include/tinymind_mean.hpp), and
// means of squares, whose terms may not fit either (cpp/widearithmetic.hpp).
// QValue wraps by design, so no sanitizer reports a mean that overflows: the
// inputs here sit at the ends of the format, which random ones rarely reach.

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace wide_mean_tests
{
    typedef tinymind::QValue<8, 8, true> Q88;
    typedef tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy, tinymind::MinMaxSaturatePolicy> Q88Saturating;
    typedef tinymind::QValue<8, 8, false> UQ88;
    typedef tinymind::QValue<4, 4, true> Q44;
    typedef tinymind::QValue<16, 16, true> Q1616;
    typedef tinymind::QValue<32, 32, true> Q3232;

    template<typename V>
    V raw(const long long value)
    {
        return V(static_cast<typename V::FullWidthFieldType>(value));
    }

    // Every average pool over Count values, against the sum in 128 bits: all
    // of them at each end of the format, then a mix of both ends.
    template<typename V, size_t H, size_t W>
    void checkPools()
    {
        static const size_t Count = H * W;
        const long long lowest = static_cast<long long>(V::QFormatMinValue());
        const long long highest = static_cast<long long>(V::QFormatMaxValue());
        std::vector<V> input(Count);
        for (int kind = 0; kind < 3; ++kind)
        {
            __int128_t sum = 0;
            for (size_t i = 0; i < Count; ++i)
            {
                const long long value = (kind == 0) ? lowest : (((kind == 1) || (i % 3 != 0)) ? highest : lowest);
                input[i] = raw<V>(value);
                sum += value;
            }
            const long long expected = static_cast<long long>(sum / static_cast<__int128_t>(Count));

            V output;
            tinymind::AvgPool1D<V, Count, Count> pool1d;
            pool1d.forward(input.data(), &output);
            BOOST_TEST(static_cast<long long>(output.getValue()) == expected);

            tinymind::AvgPool2D<V, H, W, 1, H, W> pool2d;
            pool2d.forward(input.data(), &output);
            BOOST_TEST(static_cast<long long>(output.getValue()) == expected);

            tinymind::GlobalAvgPool2D<V, H, W, 1> global;
            global.forward(input.data(), &output);
            BOOST_TEST(static_cast<long long>(output.getValue()) == expected);

            // Each input's gradient is the output's over the count.
            std::vector<V> deltas(Count);
            const V delta = raw<V>(highest);
            const long long share = highest / static_cast<long long>(Count);
            pool1d.backward(&delta, deltas.data());
            BOOST_TEST(static_cast<long long>(deltas[Count - 1].getValue()) == share);
            pool2d.backward(&delta, deltas.data());
            BOOST_TEST(static_cast<long long>(deltas[Count - 1].getValue()) == share);
            global.backward(&delta, deltas.data());
            BOOST_TEST(static_cast<long long>(deltas[Count - 1].getValue()) == share);
        }
    }
}

BOOST_AUTO_TEST_CASE(test_case_avgpool_wide_sum)
{
    using namespace wide_mean_tests;

    // Four values of 100.0 averaged to -28.0, and an 8 x 8 map of 2.0 to -2.0.
    const Q88 hundred[4] = {Q88(100, 0), Q88(100, 0), Q88(100, 0), Q88(100, 0)};
    Q88 output;
    tinymind::AvgPool2D<Q88, 2, 2, 1, 2, 2> pool;
    pool.forward(hundred, &output);
    BOOST_TEST(output.getValue() == Q88(100, 0).getValue());

    std::vector<Q88> twos(64, Q88(2, 0));
    tinymind::GlobalAvgPool2D<Q88, 8, 8, 1> global;
    global.forward(twos.data(), &output);
    BOOST_TEST(output.getValue() == Q88(2, 0).getValue());

    // A small window, then counts past the format's own largest number: 128
    // and 256 are -128 and 0 in Q8.8.
    checkPools<Q88, 2, 2>();
    checkPools<Q88, 8, 16>();
    checkPools<Q88, 16, 16>();
    checkPools<Q88Saturating, 2, 2>();
    checkPools<Q88Saturating, 16, 16>();
    checkPools<UQ88, 16, 16>();
    checkPools<Q44, 4, 4>();
    checkPools<Q1616, 16, 16>();
    checkPools<Q1616, 256, 129>();
    checkPools<Q3232, 16, 16>();

    // The most 16-bit words an int32_t sum takes, and one more.
    checkPools<Q88, 128, 256>();
    checkPools<Q88, 1, 32769>();
}

BOOST_AUTO_TEST_CASE(test_case_global_avgpool_wide_sum_channels)
{
    using namespace wide_mean_tests;

    // Channels are summed apart: each holds its own constant. 19 channels are
    // one full block and a part.
    static const size_t Channels = 19;
    std::vector<Q88> input(16 * 16 * Channels);
    for (size_t i = 0; i < input.size(); ++i)
    {
        input[i] = Q88(static_cast<Q88::FixedPartFieldType>(127 - 12 * static_cast<int>(i % Channels)), 0u);
    }
    Q88 output[Channels];
    tinymind::GlobalAvgPool2D<Q88, 16, 16, Channels> pool;
    pool.forward(input.data(), output);
    for (size_t c = 0; c < Channels; ++c)
    {
        BOOST_TEST(output[c].getValue() == (127 - 12 * static_cast<int>(c)) * 256);
    }
}

namespace wide_mean_tests
{
    // Alternate weights of 1.0 and about 0.1. The mean is about 0.55, so half
    // of it zeroes the small ones, whatever the number of weights.
    template<size_t Inputs, size_t Outputs>
    void checkTernaryThreshold()
    {
        static tinymind::TernaryDense<Q88, Inputs, Outputs, 50> layer;
        for (size_t i = 0; i < Inputs * Outputs; ++i)
        {
            layer.setLatentWeight(i / Inputs, i % Inputs, (i % 2 == 0) ? Q88(1, 0) : Q88(0, 26));
        }
        layer.ternarizeWeights();
        size_t zeros = 0;
        for (size_t i = 0; i < Inputs * Outputs; ++i)
        {
            zeros += (layer.getTernaryWeight(i / Inputs, i % Inputs) == tinymind::detail::TERNARY_ZERO) ? 1u : 0u;
        }
        BOOST_TEST(zeros == Inputs * Outputs / 2);
    }
}

BOOST_AUTO_TEST_CASE(test_case_ternary_threshold_many_weights)
{
    wide_mean_tests::checkTernaryThreshold<8, 8>();
    wide_mean_tests::checkTernaryThreshold<16, 8>();
    wide_mean_tests::checkTernaryThreshold<16, 16>();
    wide_mean_tests::checkTernaryThreshold<32, 24>();
}

BOOST_AUTO_TEST_CASE(test_case_batchnorm_wide_batch)
{
    using namespace wide_mean_tests;

    // 160 samples alternating between 6.0 and 10.0: mean 8, variance 4. The
    // samples sum to 1,280 and their squared deviations to 640, both past
    // Q8.8, and 160 itself is not a Q8.8 number.
    static const size_t Batch = 160;
    static tinymind::BatchNorm1D<Q88, 1, 50, 1, Batch> fixed;
    static tinymind::BatchNorm1D<double, 1, 50, 1, Batch> reference;
    std::vector<Q88> x(Batch), y(Batch), dy(Batch), dx(Batch);
    std::vector<double> xd(Batch), yd(Batch), dyd(Batch), dxd(Batch);
    for (size_t i = 0; i < Batch; ++i)
    {
        const int value = (i % 2 == 0) ? 6 : 10;
        x[i] = Q88(static_cast<Q88::FixedPartFieldType>(value), 0u);
        xd[i] = value;
        dy[i] = Q88(0, (i % 4 == 0) ? 128u : 0u);
        dyd[i] = (i % 4 == 0) ? 0.5 : 0.0;
    }
    fixed.forwardBatch(x.data(), y.data(), Batch);
    reference.forwardBatch(xd.data(), yd.data(), Batch);
    for (size_t i = 0; i < Batch; ++i)
    {
        BOOST_TEST(static_cast<double>(y[i].getValue()) / 256.0 == yd[i], boost::test_tools::tolerance(0.03));
    }
    fixed.backwardBatch(dy.data(), dx.data(), Batch);
    reference.backwardBatch(dyd.data(), dxd.data(), Batch);
    for (size_t i = 0; i < Batch; ++i)
    {
        BOOST_TEST(std::abs(static_cast<double>(dx[i].getValue()) / 256.0 - dxd[i]) < 0.35);
    }
    BOOST_TEST(static_cast<double>(fixed.getRunningMean(0).getValue()) / 256.0 == reference.getRunningMean(0),
               boost::test_tools::tolerance(0.02));
    BOOST_TEST(static_cast<double>(fixed.getRunningVariance(0).getValue()) / 256.0 == reference.getRunningVariance(0),
               boost::test_tools::tolerance(0.02));
}

namespace wide_mean_tests
{
    template<typename V>
    double toDouble(const V& value)
    {
        return static_cast<double>(value.getValue()) / static_cast<double>(1ull << V::NumberOfFractionalBits);
    }

    // The mean squared error of four outputs against exact integers, for
    // values over the whole range and over smaller and smaller parts of it.
    template<typename V, bool RoundsUp>
    void checkMeanSquaredError()
    {
        static const unsigned Bits = V::NumberOfFixedBits + V::NumberOfFractionalBits;
        const __int128_t lowest = static_cast<__int128_t>(V::QFormatMinValue());
        const __int128_t highest = static_cast<__int128_t>(V::QFormatMaxValue());
        std::mt19937_64 generator(5);
        unsigned wrong = 0;
        for (unsigned trial = 0; trial < 4000; ++trial)
        {
            V target[4];
            V output[4];
            __uint128_t sum = 0;
            for (size_t i = 0; i < 4; ++i)
            {
                __int128_t pair[2];
                for (size_t k = 0; k < 2; ++k)
                {
                    const uint64_t draw = generator();
                    pair[k] = (draw % 8 == 0) ? lowest : ((draw % 8 == 1) ? highest : (lowest + static_cast<__int128_t>(draw >> 3) % (highest - lowest + 1)));
                    pair[k] >>= (trial % Bits);
                }
                target[i] = raw<V>(static_cast<long long>(pair[0]));
                output[i] = raw<V>(static_cast<long long>(pair[1]));
                const __uint128_t difference = static_cast<__uint128_t>((pair[0] > pair[1]) ? (pair[0] - pair[1]) : (pair[1] - pair[0]));
                const __uint128_t square = difference * difference;
                // Past this point the calculator does not round up the last bit.
                const bool roundUp = RoundsUp && (square <= ((static_cast<__uint128_t>(1) << (2 * Bits - 2))))
                                  && (((square >> (V::NumberOfFractionalBits - 1)) & 1) != 0);
                sum += (square >> V::NumberOfFractionalBits) + (roundUp ? 1 : 0);
            }
            const __uint128_t mean = sum / 4;
            const __int128_t expected = (mean > static_cast<__uint128_t>(highest)) ? highest : static_cast<__int128_t>(mean);
            const V error = tinymind::MeanSquaredErrorCalculator<V, 4>::calculateError(target, output);
            wrong += (static_cast<__int128_t>(error.getValue()) == expected) ? 0u : 1u;
        }
        BOOST_TEST(wrong == 0u);
    }
}

BOOST_AUTO_TEST_CASE(test_case_mean_squared_error_whole_range)
{
    using namespace wide_mean_tests;

    // 12^2 / 2 came out as -56, and 16^2 as 0: a converged network.
    const Q88 target[2] = {Q88(12, 0), Q88(0, 0)};
    const Q88 zeros[2] = {Q88(0, 0), Q88(0, 0)};
    const Q88 sixteen(16, 0);
    BOOST_TEST((tinymind::MeanSquaredErrorCalculator<Q88, 2>::calculateError(target, zeros).getValue()) == Q88(72, 0).getValue());
    BOOST_TEST((tinymind::MeanSquaredErrorCalculator<Q88, 1>::calculateError(&sixteen, zeros).getValue()) == Q88::QFormatMaxValue());

    // An output above its target, in a format without negative values.
    const UQ88 one(1, 0);
    const UQ88 three(3, 0);
    BOOST_TEST((tinymind::MeanSquaredErrorCalculator<UQ88, 1>::calculateError(&one, &three).getValue()) == UQ88(4, 0).getValue());

    checkMeanSquaredError<Q88, false>();
    checkMeanSquaredError<Q88Saturating, true>();
    checkMeanSquaredError<UQ88, false>();
    checkMeanSquaredError<Q44, false>();
    checkMeanSquaredError<tinymind::QValue<5, 7, true>, false>();
    checkMeanSquaredError<tinymind::QValue<8, 16, true>, false>();
    checkMeanSquaredError<Q1616, false>();
    checkMeanSquaredError<tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy>, true>();
    checkMeanSquaredError<tinymind::QValue<16, 16, false>, false>();
}

namespace wide_mean_tests
{
    // Training forward and backward passes, on a batch and on one sample,
    // against double, with inputs within
    // +-inputRange and deltas within +-deltaRange. Q8.8 keeps few digits of
    // 1 / (standard deviation), so outputs are allowed the error of one LSB
    // in it and deltas a fixed error. The momentum, 0.1, is off by up to one
    // LSB too, which the running statistics are allowed.
    template<typename V, size_t Batch>
    void checkBatchNorm(const double inputRange, const double deltaRange, const double deltaTolerance)
    {
        static const double Scale = static_cast<double>(1ull << V::NumberOfFractionalBits);
        std::mt19937 generator(9);
        const double highest = toDouble(raw<V>(static_cast<long long>(V::QFormatMaxValue())));
        unsigned wrongOutputs = 0;
        unsigned wrongStatistics = 0;
        unsigned wrongDeltas = 0;
        for (unsigned trial = 0; trial < 200; ++trial)
        {
            tinymind::BatchNorm1D<V, 1, 10, 1, Batch> fixed;
            tinymind::BatchNorm1D<double, 1, 10, 1, Batch> reference;
            std::vector<V> x(Batch), y(Batch), dy(Batch), dx(Batch);
            std::vector<double> xd(Batch), yd(Batch), dyd(Batch), dxd(Batch);
            for (size_t i = 0; i < Batch; ++i)
            {
                const double u = static_cast<double>(generator() % 20001u) / 10000.0 - 1.0;
                const double v = static_cast<double>(generator() % 20001u) / 10000.0 - 1.0;
                x[i] = raw<V>(static_cast<long long>(u * inputRange * Scale));
                dy[i] = raw<V>(static_cast<long long>(v * deltaRange * Scale));
                xd[i] = toDouble(x[i]);
                dyd[i] = toDouble(dy[i]);
            }
            fixed.forwardBatch(x.data(), y.data(), Batch);
            reference.forwardBatch(xd.data(), yd.data(), Batch);
            for (size_t i = 0; i < Batch; ++i)
            {
                wrongOutputs += (std::abs(toDouble(y[i]) - yd[i]) > (2.0 * inputRange + 4.0) / Scale + 0.01) ? 1u : 0u;
            }
            const double variance = std::min(reference.getRunningVariance(0), highest);
            wrongStatistics += (std::abs(toDouble(fixed.getRunningMean(0)) - reference.getRunningMean(0)) > (inputRange + 4.0) / Scale) ? 1u : 0u;
            wrongStatistics += (std::abs(toDouble(fixed.getRunningVariance(0)) - variance) > (4.0 * inputRange * inputRange + 4.0) / Scale) ? 1u : 0u;

            fixed.backwardBatch(dy.data(), dx.data(), Batch);
            reference.backwardBatch(dyd.data(), dxd.data(), Batch);
            for (size_t i = 0; i < Batch; ++i)
            {
                wrongDeltas += (std::abs(toDouble(dx[i]) - dxd[i]) > deltaTolerance) ? 1u : 0u;
            }

            // One sample against running statistics of mean 0 and variance 1.
            fixed.setRunningMean(0, V(0, 0));
            fixed.setRunningVariance(0, V(1, 0));
            reference.setRunningMean(0, 0.0);
            reference.setRunningVariance(0, 1.0);
            fixed.forward(x.data(), y.data());
            reference.forward(xd.data(), yd.data());
            const double sampleVariance = std::min(reference.getRunningVariance(0), highest);
            wrongOutputs += (std::abs(toDouble(y[0]) - yd[0]) > (2.0 * inputRange + 4.0) / Scale + 0.01) ? 1u : 0u;
            wrongStatistics += (std::abs(toDouble(fixed.getRunningMean(0)) - reference.getRunningMean(0)) > (inputRange + 4.0) / Scale) ? 1u : 0u;
            wrongStatistics += (std::abs(toDouble(fixed.getRunningVariance(0)) - sampleVariance) > (4.0 * inputRange * inputRange + 4.0) / Scale) ? 1u : 0u;
        }
        BOOST_TEST(wrongOutputs == 0u);
        BOOST_TEST(wrongStatistics == 0u);
        BOOST_TEST(wrongDeltas == 0u);
    }
}

BOOST_AUTO_TEST_CASE(test_case_batchnorm_inputs_far_from_mean)
{
    using namespace wide_mean_tests;

    // One input of 16 among 0s and 1s gave 80 and -48 instead of -0.27 and 2.63.
    tinymind::BatchNorm1D<Q88, 1, 10, 1, 8> outlier;
    Q88 x[8];
    Q88 y[8];
    for (size_t i = 0; i < 8; ++i)
    {
        x[i] = (i == 7) ? Q88(16, 0) : Q88(static_cast<Q88::FixedPartFieldType>(i % 2), 0u);
    }
    outlier.forwardBatch(x, y, 8);
    BOOST_TEST(std::abs(toDouble(y[5]) - (-0.27)) < 0.03);
    BOOST_TEST(std::abs(toDouble(y[6]) - (-0.46)) < 0.03);
    BOOST_TEST(std::abs(toDouble(y[7]) - 2.63) < 0.05);

    // Up to the ends of the format, where the variance is far past it.
    checkBatchNorm<Q88, 8>(3.0, 1.0, 0.1);
    checkBatchNorm<Q88, 8>(30.0, 1.0, 0.1);
    checkBatchNorm<Q88, 8>(127.0, 1.0, 0.1);
    checkBatchNorm<Q1616, 8>(3.0, 1.0, 0.01);
    checkBatchNorm<Q1616, 8>(300.0, 1.0, 0.01);
    checkBatchNorm<Q1616, 8>(32000.0, 1.0, 0.01);

    // Batch size times delta, and the sums over the batch, are past Q8.8.
    checkBatchNorm<Q88, 128>(3.0, 1.0, 0.3);
    checkBatchNorm<Q88, 128>(3.0, 4.0, 1.0);
    checkBatchNorm<Q3232, 8>(30.0, 1.0, 0.01);
}

BOOST_AUTO_TEST_CASE(test_case_batchnorm_single_sample_far_from_mean)
{
    using namespace wide_mean_tests;

    // Mean -100, variance 1, sample 100: 200 is past the format, and the old
    // difference was -56.
    tinymind::BatchNorm1D<Q88, 1> layer;
    layer.setRunningMean(0, Q88(-100, 0));
    const Q88 x(100, 0);
    const Q88 delta(1, 0);
    Q88 y;
    Q88 dx;
    layer.forward(&x, &y);
    BOOST_TEST(y.getValue() == Q88::QFormatMaxValue());
    // -100 + 0.1 x 200, with 0.1 stored as 25 / 256.
    BOOST_TEST(std::abs(toDouble(layer.getRunningMean(0)) - (-80.47)) < 0.01);
    // 0.9 x (1 + 0.1 x 200^2) is far past the format.
    BOOST_TEST(layer.getRunningVariance(0).getValue() == Q88::QFormatMaxValue());
    layer.backward(&delta, &dx);
    BOOST_TEST(std::abs(toDouble(dx) - 0.995) < 0.02);

    // A running variance at the top of the format, plus epsilon.
    layer.setTraining(false);
    layer.setRunningMean(0, Q88(0, 0));
    layer.forward(&x, &y);
    BOOST_TEST(std::abs(toDouble(y) - 100.0 / 11.31) < 0.5);

    // Below the mean: the step is taken down, not wrapped up.
    layer.setTraining(true);
    layer.setRunningMean(0, Q88(100, 0));
    layer.setRunningVariance(0, Q88(1, 0));
    const Q88 low(-100, 0);
    layer.forward(&low, &y);
    BOOST_TEST(y.getValue() == Q88::QFormatMinValue());
    BOOST_TEST(std::abs(toDouble(layer.getRunningMean(0)) - 80.47) < 0.01);

    // Gradients that add up past the format stay at its end.
    const Q88 large(100, 0);
    layer.backward(&large, &dx);
    layer.backward(&large, &dx);
    BOOST_TEST(layer.getBetaGradient(0).getValue() == Q88::QFormatMaxValue());
    BOOST_TEST(layer.getGammaGradient(0).getValue() == Q88::QFormatMinValue());
}

BOOST_AUTO_TEST_CASE(test_case_batchnorm_narrow_and_unsigned_formats)
{
    using namespace wide_mean_tests;
    typedef tinymind::QValue<4, 12, true> Q412;

    // Momentum and epsilon were 10 / 100 and 1 / 100 in the format, and 100
    // is not a Q4.12 number: momentum came out as -1.5.
    tinymind::BatchNorm1D<Q412, 1, 10, 1, 4> narrow;
    const Q412 two(2, 0);
    Q412 y;
    narrow.forward(&two, &y);
    BOOST_TEST(std::abs(toDouble(y) - 1.99) < 0.01);
    BOOST_TEST(std::abs(toDouble(narrow.getRunningMean(0)) - 0.2) < 0.001);
    BOOST_TEST(std::abs(toDouble(narrow.getRunningVariance(0)) - 1.26) < 0.002);

    // 1 / sqrt(epsilon) is 10, past Q4.12.
    narrow.setTraining(false);
    narrow.setRunningMean(0, Q412(0, 0));
    narrow.setRunningVariance(0, Q412(0, 0));
    const Q412 half(0, 2048);
    narrow.forward(&half, &y);
    BOOST_TEST(std::abs(toDouble(y) - 4.0) < 0.01);

    checkBatchNorm<Q412, 4>(7.0, 1.0, 0.03);

    // Q4.4 has no 0.01, so epsilon is 0 there. 0 and 2 have mean 1 and
    // variance 1; momentum is stored as 1 / 16.
    tinymind::BatchNorm1D<Q44, 1, 10, 1, 4> coarse;
    const Q44 pairs[4] = {Q44(0, 0), Q44(2, 0), Q44(0, 0), Q44(2, 0)};
    Q44 normalized[4];
    coarse.forwardBatch(pairs, normalized, 4);
    BOOST_TEST(toDouble(normalized[0]) == -1.0);
    BOOST_TEST(toDouble(normalized[3]) == 1.0);
    BOOST_TEST(toDouble(coarse.getRunningMean(0)) == 0.0625);
    BOOST_TEST(toDouble(coarse.getRunningVariance(0)) == 1.0);
    coarse.forward(&pairs[1], normalized);
    // 0.0625 + (2 - 0.0625) / 16 = 0.184, and the format has 0.1875.
    BOOST_TEST(toDouble(coarse.getRunningMean(0)) == 0.1875);

    // With a variance of 0 as well, 1 / 0 is the largest value.
    coarse.setTraining(false);
    coarse.setRunningMean(0, Q44(0, 0));
    coarse.setRunningVariance(0, Q44(0, 0));
    const Q44 one(1, 0);
    Q44 z;
    coarse.forward(&one, &z);
    BOOST_TEST(z.getValue() == Q44::QFormatMaxValue());

    // Without negative values an input below the mean comes out as 0.
    tinymind::BatchNorm1D<UQ88, 1, 10, 1, 4> positive;
    const UQ88 x[4] = {UQ88(0, 0), UQ88(200, 0), UQ88(0, 0), UQ88(200, 0)};
    UQ88 out[4];
    positive.forwardBatch(x, out, 4);
    BOOST_TEST(out[0].getValue() == 0);
    BOOST_TEST(std::abs(toDouble(out[1]) - 1.0) < 0.25);
    positive.setRunningMean(0, UQ88(200, 0));
    positive.forward(&x[0], &out[0]);
    BOOST_TEST(std::abs(toDouble(positive.getRunningMean(0)) - 180.47) < 0.01);
}
