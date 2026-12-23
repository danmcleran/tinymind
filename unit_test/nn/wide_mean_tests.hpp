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
// the fixed-point format they are taken in (cpp/include/tinymind_mean.hpp).
// QValue wraps by design, so no sanitizer reports a mean that overflows: the
// inputs here sit at the ends of the format, which random ones rarely reach.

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
