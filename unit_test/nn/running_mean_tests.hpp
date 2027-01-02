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

// Running means over long streams, against exact ones. A step is often smaller
// than one unit of the format, and a mean that drops such steps stops following
// its input. Included by nn_unit_test.cpp.

BOOST_AUTO_TEST_SUITE(test_suite_running_mean)

namespace running_mean_tests
{
    template<typename Q>
    double real(const Q& value)
    {
        return static_cast<double>(value.getValue()) / static_cast<double>(1ULL << Q::NumberOfFractionalBits);
    }

    // The prototype is the exact sum over the count, rounded to nearest, for
    // every count a head can have.
    template<typename Q>
    void checkMean(const unsigned seed, const int64_t low, const int64_t high, const uint32_t samples)
    {
        typedef typename Q::FullWidthValueType Raw;
        std::mt19937_64 generator(seed);
        tinymind::PrototypeHead<Q, 1, 1> head;
        double sum = 0.0;
        unsigned wrong = 0;
        for (uint32_t n = 1; n <= samples; ++n)
        {
            const int64_t raw = low + static_cast<int64_t>(generator() % static_cast<uint64_t>(high - low + 1));
            const Q input = Q::fromRaw(static_cast<Raw>(raw));
            sum += static_cast<double>(raw);
            head.learn(&input, 0);
            const double mean = static_cast<double>(head.getPrototype(0, 0).getValue());
            wrong += (std::abs(mean - sum / static_cast<double>(n)) > 0.5001) ? 1u : 0u;
        }
        BOOST_TEST(wrong == 0u);
    }

    // With a full count the prototype is a moving average with weight 1 / cap.
    // It stays within one unit of the same average in double, which also
    // means that it gets there after a change, however small.
    template<typename Q>
    void checkMovingAverage(const uint16_t cap, const double from, const double to, const double noise)
    {
        std::mt19937 generator(cap);
        std::uniform_real_distribution<double> spread(-noise, noise);
        tinymind::PrototypeHead<Q, 1, 1> head;
        head.setMaximumCount(cap);
        const Q start = Q::fromReal(from);
        head.setPrototype(0, &start, cap);
        double average = real(start);
        double worst = 0.0;
        for (uint32_t i = 0; i < 12u * cap; ++i)
        {
            const Q input = Q::fromReal(to + spread(generator));
            head.learn(&input, 0);
            average += (real(input) - average) / static_cast<double>(cap);
            worst = std::max(worst, std::abs(real(head.getPrototype(0, 0)) - average));
        }
        const double unit = 1.0 / static_cast<double>(1ULL << Q::NumberOfFractionalBits);
        BOOST_TEST(worst <= 1.001 * unit);
        BOOST_TEST(std::abs(real(head.getPrototype(0, 0)) - to) <= noise + 2.0 * unit);
    }

    // The same for batch normalization's mean and variance.
    template<typename Q, unsigned MomentumPercent, size_t Batch>
    void checkBatchNormStatistics(const double center, const double spread)
    {
        // The momentum as the format holds it.
        const double unit = 1.0 / static_cast<double>(1ULL << Q::NumberOfFractionalBits);
        const double alpha = real(tinymind::detail::ConstantRatio<Q>::of(MomentumPercent, 100u));
        std::mt19937 generator(MomentumPercent);
        std::normal_distribution<double> draw(0.0, 1.0);
        tinymind::BatchNorm1D<Q, 1, MomentumPercent, 1, Batch> layer;
        double mean = 0.0;
        double variance = 1.0;
        for (size_t step = 0; step < 4000; ++step)
        {
            Q input[Batch];
            Q output[Batch];
            double batchMean = 0.0;
            for (size_t i = 0; i < Batch; ++i)
            {
                input[i] = Q::fromReal(center + (spread * draw(generator)));
                batchMean += real(input[i]) / static_cast<double>(Batch);
            }
            double squares = 0.0;
            for (size_t i = 0; i < Batch; ++i)
            {
                squares += (real(input[i]) - batchMean) * (real(input[i]) - batchMean);
            }
            layer.forwardBatch(&input[0], &output[0], Batch);
            const double distance = batchMean - mean;
            variance = (Batch == 1) ? ((1.0 - alpha) * (variance + alpha * distance * distance))
                                    : ((1.0 - alpha) * variance + alpha * squares / static_cast<double>(Batch - ((Batch > 1) ? 1 : 0)));
            mean += alpha * distance;
        }
        BOOST_TEST(std::abs(real(layer.getRunningMean(0)) - mean) <= 2.0 * unit);
        // Each square loses up to one unit when it is rounded.
        BOOST_TEST(std::abs(real(layer.getRunningVariance(0)) - variance) <= 3.0 * unit);
    }
}

BOOST_AUTO_TEST_CASE(test_case_prototype_is_the_exact_mean)
{
    using namespace running_mean_tests;
    typedef tinymind::QValue<8, 8, true> Q8_8;
    typedef tinymind::QValue<4, 4, true> Q4_4;
    typedef tinymind::QValue<8, 8, false> UQ8_8;
    typedef tinymind::QValue<16, 16, true> Q16_16;

    checkMean<Q8_8>(1u, -300, 300, 65535u);
    checkMean<Q8_8>(2u, -32768, 32767, 65535u);
    checkMean<Q4_4>(3u, -128, 127, 65535u);
    checkMean<UQ8_8>(4u, 0, 65535, 65535u);
    checkMean<Q16_16>(5u, -(static_cast<int64_t>(1) << 31), (static_cast<int64_t>(1) << 31) - 1, 65535u);
#ifdef __SIZEOF_INT128__
    checkMean<tinymind::QValue<32, 32, true> >(6u, -1000, 1000, 65535u);
#endif
}

BOOST_AUTO_TEST_CASE(test_case_prototype_moving_average_follows_its_input)
{
    using namespace running_mean_tests;
    typedef tinymind::QValue<8, 8, true> Q8_8;
    typedef tinymind::QValue<16, 16, true> Q16_16;

    checkMovingAverage<Q8_8>(1u, 0.0, 1.0, 0.0);
    checkMovingAverage<Q8_8>(2u, 1.0, -1.0, 0.1);
    checkMovingAverage<Q8_8>(256u, 0.0, 1.0, 0.1);
    checkMovingAverage<Q8_8>(1000u, 0.0, 0.05, 0.0);
    checkMovingAverage<Q8_8>(65535u, 0.0, -0.05, 0.0);
    checkMovingAverage<Q8_8>(65535u, -128.0, 127.996, 0.0);
    checkMovingAverage<Q16_16>(65535u, 0.0, 0.001, 0.0);

    // Data that arrives in sessions, as an outside review found it: 200
    // samples near 0, then 2,000 near 1. Q8.8 stayed at 0.13.
    std::mt19937 generator(11u);
    std::normal_distribution<double> noise(0.0, 0.1);
    tinymind::PrototypeHead<Q8_8, 1, 1> head;
    for (int i = 0; i < 2200; ++i)
    {
        const Q8_8 input = Q8_8::fromReal(((i < 200) ? 0.0 : 1.0) + noise(generator));
        head.learn(&input, 0);
    }
    BOOST_TEST(std::abs(real(head.getPrototype(0, 0)) - 2000.0 / 2200.0) < 0.02);
}

BOOST_AUTO_TEST_CASE(test_case_prototype_cap_lowered_while_learning)
{
    using namespace running_mean_tests;
    typedef tinymind::QValue<8, 8, true> Q8_8;
    std::mt19937 generator(12u);

    // The remainder belongs to the count: both change together, and the
    // prototype does not.
    for (unsigned trial = 0; trial < 500; ++trial)
    {
        tinymind::PrototypeHead<Q8_8, 1, 1> head;
        for (unsigned i = 0; i < 300; ++i)
        {
            const Q8_8 input = Q8_8::fromRaw((generator() & 1u) ? 32767 : 32700);
            head.learn(&input, 0);
        }
        const Q8_8 before = head.getPrototype(0, 0);
        head.setMaximumCount(static_cast<uint16_t>(1u + generator() % 20u));
        BOOST_TEST((head.getPrototype(0, 0) == before));
        const Q8_8 largest = Q8_8::fromRaw(32767);
        for (unsigned i = 0; i < 400; ++i)
        {
            head.learn(&largest, 0);
            BOOST_REQUIRE(head.getPrototype(0, 0).getValue() >= before.getValue());
        }
        BOOST_TEST(head.getPrototype(0, 0).getValue() == 32767);
    }
}

BOOST_AUTO_TEST_CASE(test_case_batchnorm_statistics_follow_their_input)
{
    using namespace running_mean_tests;
    typedef tinymind::QValue<8, 8, true> Q8_8;
    typedef tinymind::QValue<16, 16, true> Q16_16;

    checkBatchNormStatistics<Q8_8, 10, 1>(1.0, 0.5);
    checkBatchNormStatistics<Q8_8, 1, 1>(0.15, 0.0);
    checkBatchNormStatistics<Q8_8, 1, 1>(-3.0, 1.5);
    checkBatchNormStatistics<Q8_8, 1, 16>(0.1, 0.7);
    checkBatchNormStatistics<Q8_8, 100, 4>(0.1, 0.7);
    checkBatchNormStatistics<Q16_16, 1, 1>(0.0005, 0.0);
    checkBatchNormStatistics<Q16_16, 1, 16>(2.0, 1.0);
}

BOOST_AUTO_TEST_SUITE_END()
