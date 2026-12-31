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

/*
 * SingleRounding and DoubleRounding (qaffine.hpp), named, so that one build
 * checks both kinds. `make single` builds the whole suite with SingleRounding
 * as the default kind (TINYMIND_SINGLE_ROUNDING=1).
 */

#pragma once

namespace qsinglerounding_test
{
    using tinymind::DoubleRounding;
    using tinymind::SingleRounding;

    // SingleRounding from its definition: x * m / 2^(31 + shift) to the nearest
    // integer, ties up, by the quotient and remainder of a division that
    // rounds down.
    inline int32_t nearest(int32_t x, int32_t m, int32_t shift)
    {
        const int64_t product = static_cast<int64_t>(x) * m;
        const int64_t divisor = static_cast<int64_t>(1) << (31 + shift);
        int64_t quotient = product / divisor;
        int64_t remainder = product % divisor;
        if (remainder < 0)
        {
            remainder += divisor;
            --quotient;
        }
        return static_cast<int32_t>(quotient + ((remainder >= divisor - remainder) ? 1 : 0));
    }

    // DoubleRounding from gemmlowp's definition.
    inline int32_t twoSteps(int32_t x, int32_t m, int32_t shift)
    {
        if ((x == INT32_MIN) && (m == INT32_MIN))
        {
            return tinymind::roundingDivideByPOT(INT32_MAX, shift);
        }
        const int64_t product = static_cast<int64_t>(x) * m;
        const int64_t nudge = (product >= 0) ? (1 << 30) : (1 - (1 << 30));
        const int64_t high = (product + nudge) / (static_cast<int64_t>(1) << 31);
        const int64_t divisor = static_cast<int64_t>(1) << shift;
        const int64_t half = divisor / 2;
        return static_cast<int32_t>((high >= 0) ? (high + half) / divisor : -((-high + half) / divisor));
    }

    struct Random
    {
        uint32_t s;

        int32_t next()
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            return static_cast<int32_t>(s);
        }
    };

    const int32_t kCorners[] =
    {
        INT32_MIN, INT32_MIN + 1, -(1 << 30) - 1, -(1 << 30), -(1 << 30) + 1, -65536, -22870, -3, -2, -1,
        0, 1, 2, 3, 22870, 65535, (1 << 29), (1 << 30) - 1, 1 << 30, (1 << 30) + 1, 1820867126, INT32_MAX - 1, INT32_MAX
    };
}

BOOST_AUTO_TEST_CASE(single_rounding_matches_its_definition)
{
    using namespace qsinglerounding_test;
    std::size_t wrongSingle = 0;
    std::size_t wrongDouble = 0;
    std::size_t apart = 0;
    std::size_t tooFar = 0;
    std::size_t cases = 0;
    const auto check = [&](int32_t x, int32_t m, int32_t shift)
    {
        const int32_t once = tinymind::multiplyByQuantizedMultiplier<SingleRounding>(x, m, shift);
        const int32_t twice = tinymind::multiplyByQuantizedMultiplier<DoubleRounding>(x, m, shift);
        ++cases;
        wrongSingle += (once != nearest(x, m, shift)) ? 1u : 0u;
        wrongDouble += (twice != twoSteps(x, m, shift)) ? 1u : 0u;
        apart += (once != twice) ? 1u : 0u;
        const int64_t distance = static_cast<int64_t>(once) - twice;
        tooFar += ((distance > 1) || (distance < -1)) ? 1u : 0u;
    };

    Random random = {0x2545F491u};
    for (int32_t shift = 1; shift <= 31; ++shift)
    {
        // Multipliers of both signs: qssm.hpp has negative ones.
        for (const int32_t x : kCorners)
        {
            for (const int32_t m : kCorners)
            {
                check(x, m, shift);
            }
        }
        // Powers of two as multipliers put every kind of tie in reach.
        for (int32_t x = -2100; x <= 2100; ++x)
        {
            check(x, 1 << 30, shift);
            check(x, -(1 << 30), shift);
            check(x * (1 << 19), 1 << 29, shift);
        }
        for (int i = 0; i < 30000; ++i)
        {
            const int32_t x = random.next();
            const int32_t m = random.next();
            check(x, m, shift);
            check(x >> (i & 31), m & INT32_MAX, shift);
        }
    }
    BOOST_TEST(cases > 2000000u);
    BOOST_TEST(wrongSingle == 0u);
    BOOST_TEST(wrongDouble == 0u);
    BOOST_TEST(tooFar == 0u);
    BOOST_TEST(apart > 1000u);

    // TensorFlow Lite Micro's own examples of the difference.
    BOOST_TEST(tinymind::multiplyByQuantizedMultiplier<SingleRounding>(22870, 1820867126, 7) == 151);
    BOOST_TEST(tinymind::multiplyByQuantizedMultiplier<DoubleRounding>(22870, 1820867126, 7) == 152);
    BOOST_TEST(tinymind::multiplyByQuantizedMultiplier<SingleRounding>(-2, 1 << 30, 1) == 0);
    BOOST_TEST(tinymind::multiplyByQuantizedMultiplier<DoubleRounding>(-2, 1 << 30, 1) == -1);
}

BOOST_AUTO_TEST_CASE(single_rounding_outside_the_right_shifts)
{
    using namespace qsinglerounding_test;
    // Without a right shift both kinds are one function, saturation included;
    // past 31 to the right every value scales to 0 in both.
    std::size_t wrong = 0;
    Random random = {0x1234567u};
    const int32_t shifts[] = {INT32_MIN, -33, -32, -31, -30, -8, -2, -1, 0, 32, 33, INT32_MAX};
    for (const int32_t shift : shifts)
    {
        for (int i = 0; i < 20000; ++i)
        {
            const int32_t x = random.next() >> (i & 31);
            const int32_t m = random.next();
            const int32_t once = tinymind::multiplyByQuantizedMultiplier<SingleRounding>(x, m, shift);
            wrong += (once != tinymind::multiplyByQuantizedMultiplier<DoubleRounding>(x, m, shift)) ? 1u : 0u;
            wrong += ((shift > 31) && (once != 0)) ? 1u : 0u;
            // floor((x * m + 2^(30 - left)) / 2^(31 - left)), where x * 2^left fits.
            if ((shift <= 0) && (shift >= -30))
            {
                const int64_t shifted = static_cast<int64_t>(x) * (static_cast<int64_t>(1) << -shift);
                if ((shifted >= INT32_MIN) && (shifted <= INT32_MAX) && !((shifted == INT32_MIN) && (m == INT32_MIN)))
                {
                    const int64_t half = static_cast<int64_t>(1) << (30 + shift);
                    const int64_t sum = static_cast<int64_t>(x) * m + half;
                    wrong += (once != static_cast<int32_t>(sum >> (31 + shift))) ? 1u : 0u;
                }
            }
        }
    }
    BOOST_TEST(wrong == 0u);
}

namespace qsinglerounding_test
{
    // Requantizer::apply and the prepared form that the kernels run, against
    // the scaled value, the zero point and the clamp in int64.
    template<typename Dst>
    void checkRequantizer(uint32_t seed)
    {
        typedef tinymind::detail::StorageRange<Dst> Range;
        typedef tinymind::Requantizer<int32_t, Dst, SingleRounding> Rq;
        const int32_t lowest = Range::min;
        const int32_t highest = Range::max;
        Random random = {seed};
        std::size_t wrong = 0;
        std::size_t wrongFast = 0;
        std::size_t fastCases = 0;
        for (int i = 0; i < 60000; ++i)
        {
            Rq rq;
            rq.multiplier = random.next();
            if ((i % 3) != 0)
            {
                rq.multiplier &= INT32_MAX;
            }
            rq.shift = static_cast<int32_t>(static_cast<uint32_t>(random.next()) % 31u) + 1;
            rq.zero_point = static_cast<Dst>(random.next());
            rq.qmin = static_cast<Dst>(lowest);
            rq.qmax = static_cast<Dst>(highest);
            if ((i % 5) == 0)
            {
                rq.qmin = static_cast<Dst>(lowest + 9);
                rq.qmax = static_cast<Dst>(highest - 20);
            }
            tinymind::detail::FastRequantizer<Dst, SingleRounding> fast = tinymind::detail::FastRequantizer<Dst, SingleRounding>();
            const bool useFast = fast.init(rq);
            for (int k = 0; k < 24; ++k)
            {
                // The corners, then values whose results lie near the range.
                const int32_t acc = (k < 23) && ((i % 7) == 0) ? kCorners[k]
                    : (random.next() >> (32 - ((rq.shift + 9 < 32) ? rq.shift + 9 : 32)));
                const int64_t scaled = static_cast<int64_t>(nearest(acc, rq.multiplier, rq.shift)) + rq.zero_point;
                const int64_t limited = (scaled < rq.qmin) ? rq.qmin : ((scaled > rq.qmax) ? rq.qmax : scaled);
                wrong += (static_cast<int64_t>(rq.apply(acc)) != limited) ? 1u : 0u;
                wrong += (static_cast<int64_t>(tinymind::detail::RequantizerInRange::apply(rq, acc)) != limited) ? 1u : 0u;
                if (rq.oneRounding())
                {
                    wrong += (static_cast<int64_t>(tinymind::detail::RequantizerInRange::applyOneRounding(rq, acc))
                              != limited) ? 1u : 0u;
                }
                if (useFast)
                {
                    ++fastCases;
                    wrongFast += (static_cast<int64_t>(fast.apply(acc)) != limited) ? 1u : 0u;
                    wrongFast += (static_cast<int64_t>(fast.applyUnsaturated(acc)) != scaled) ? 1u : 0u;
                }
            }
        }
        BOOST_TEST(wrong == 0u);
        BOOST_TEST(wrongFast == 0u);
        BOOST_TEST(fastCases > 100000u);
    }

    // QAdd's prepared inputs, against the rescale of (q - zp) << left_shift.
    template<typename Storage, template<typename, typename> class Input>
    void checkAddInput(const int32_t* leftShifts, std::size_t count, int32_t step)
    {
        typedef tinymind::detail::StorageRange<Storage> Range;
        const int32_t lowest = Range::min;
        const int32_t highest = Range::max;
        const int32_t multipliers[] = {0, 1, 1 << 29, 1 << 30, (1 << 30) + 1, 1610612736, 1820867126, INT32_MAX};
        const int32_t zeroPoints[] = {0, 3, lowest, highest};
        std::size_t wrong = 0;
        std::size_t accepted = 0;
        for (std::size_t l = 0; l < count; ++l)
        {
            for (int32_t shift = 0; shift <= 31; ++shift)
            {
                for (const int32_t m : multipliers)
                {
                    for (const int32_t zp : zeroPoints)
                    {
                        Input<Storage, SingleRounding> input;
                        if (!input.init(static_cast<Storage>(zp), leftShifts[l], m, shift))
                        {
                            continue;
                        }
                        ++accepted;
                        for (int32_t q = lowest; q <= highest; q += step)
                        {
                            const int32_t x = (q - zp) * (static_cast<int32_t>(1) << leftShifts[l]);
                            wrong += (input.apply(q) != nearest(x, m, shift)) ? 1u : 0u;
                        }
                    }
                }
            }
        }
        BOOST_TEST(accepted > 200u);
        BOOST_TEST(wrong == 0u);
    }
}

BOOST_AUTO_TEST_CASE(single_rounding_requantizers)
{
    qsinglerounding_test::checkRequantizer<int8_t>(0x51ED2701u);
    qsinglerounding_test::checkRequantizer<uint8_t>(0x0BADF00Du);
    qsinglerounding_test::checkRequantizer<int16_t>(0x7F4A7C15u);
}

BOOST_AUTO_TEST_CASE(single_rounding_add_inputs)
{
    const int32_t left8[] = {0, 1, 13, 20, 21};
    const int32_t left16[] = {0, 1, 13, 14, 15};
    qsinglerounding_test::checkAddInput<int8_t, tinymind::detail::FastAddInput>(left8, 5, 1);
    qsinglerounding_test::checkAddInput<uint8_t, tinymind::detail::FastAddInput>(left8, 5, 1);
    qsinglerounding_test::checkAddInput<int16_t, tinymind::detail::FastAddInputWide>(left16, 5, 37);
    qsinglerounding_test::checkAddInput<int16_t, tinymind::detail::FastAddInputZeroPoint0>(left16, 5, 37);
}

BOOST_AUTO_TEST_CASE(single_rounding_bilinear_ties)
{
    using tinymind::detail::roundBilinearSum;
    using tinymind::DoubleRounding;
    using tinymind::SingleRounding;
    const int32_t half = 1 << 19;
    BOOST_TEST(roundBilinearSum<SingleRounding>(-half) == 0);
    BOOST_TEST(roundBilinearSum<DoubleRounding>(-half) == -1);
    BOOST_TEST(roundBilinearSum<SingleRounding>(-5 * half) == -2);
    BOOST_TEST(roundBilinearSum<DoubleRounding>(-5 * half) == -3);
    // Apart from ties below 0 the two agree.
    const int32_t sums[] = {0, 1, half - 1, half, half + 1, 3 * half, -1, -half + 1, -half - 1, 127 << 20, -(128 << 20)};
    for (const int32_t sum : sums)
    {
        BOOST_TEST(roundBilinearSum<SingleRounding>(sum) == roundBilinearSum<DoubleRounding>(sum));
    }
}

#if TINYMIND_ENABLE_SIMD_AVX2
BOOST_AUTO_TEST_CASE(single_rounding_avx2_requantizer)
{
    using namespace qsinglerounding_test;
    Random random = {0x9E3779B9u};
    std::size_t wrong = 0;
    for (int i = 0; i < 40000; ++i)
    {
        tinymind::detail::FastRequantizer<int8_t, SingleRounding> lanes[8];
        int32_t multiplier[8];
        uint32_t nudgeHigh[8];
        int32_t highShift[8];
        int8_t qmin[8];
        int8_t qmax[8];
        int32_t acc[8];
        for (int k = 0; k < 8; ++k)
        {
            const tinymind::Requantizer<int32_t, int8_t, SingleRounding> rq =
                {(k == 7) ? 0 : (random.next() & INT32_MAX), 2 + ((i + k) % 18), static_cast<int8_t>(random.next()), -128, 127};
            BOOST_REQUIRE(lanes[k].init(rq));
            multiplier[k] = lanes[k].multiplier;
            nudgeHigh[k] = lanes[k].nudgeHigh;
            highShift[k] = lanes[k].highShift;
            qmin[k] = static_cast<int8_t>((k % 2 == 0) ? -128 : -100);
            qmax[k] = static_cast<int8_t>((k % 3 == 0) ? 127 : 90);
            acc[k] = random.next() >> (22 - ((i + k) % 18));
        }
        tinymind::simd::avx2::FastRequantizer8<true> eight;
        eight.init(multiplier, nudgeHigh, highShift, qmin, qmax);
        int8_t out[16];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out),
                         eight.apply(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc))));
        for (int k = 0; k < 8; ++k)
        {
            int8_t want = lanes[k].apply(acc[k]);
            want = (want < qmin[k]) ? qmin[k] : ((want > qmax[k]) ? qmax[k] : want);
            wrong += (out[k] != want) ? 1u : 0u;
        }
    }
    BOOST_TEST(wrong == 0u);
}
#endif

BOOST_AUTO_TEST_CASE(single_rounding_is_the_default_kind_when_asked_for)
{
    using namespace qsinglerounding_test;
    const bool single = (TINYMIND_SINGLE_ROUNDING != 0);
    BOOST_TEST(tinymind::multiplyByQuantizedMultiplier(22870, 1820867126, 7) == (single ? 151 : 152));

    // An accumulator whose requantized value depends on the kind, through a
    // layer: 22870 = 1 * 22870 as a bias.
    typedef tinymind::QDense<int8_t, int8_t, int32_t, int8_t, 1, 1> Dense;
    const int8_t weight[1] = {0};
    const int32_t bias[1] = {22870};
    Dense dense = Dense();
    dense.weights = weight;
    dense.biases = bias;
    dense.requantizer.multiplier = 1820867126;
    dense.requantizer.shift = 7;
    dense.requantizer.zero_point = -100;
    dense.requantizer.qmin = -128;
    dense.requantizer.qmax = 127;
    const int8_t in[1] = {0};
    int8_t out[1] = {0};
    dense.forward(in, out);
    BOOST_TEST(out[0] == (single ? 51 : 52));

    // An element-wise add: 22870 and 0, each rescaled by the same ratio.
    tinymind::QAdd<int16_t, int16_t, int16_t, 1> add = tinymind::QAdd<int16_t, int16_t, int16_t, 1>();
    add.input_a_multiplier = 1820867126;
    add.input_a_shift = 7;
    add.input_b_multiplier = 1820867126;
    add.input_b_shift = 7;
    add.output_requantizer.multiplier = 1 << 30;
    add.output_requantizer.shift = -1;
    add.output_requantizer.qmin = -32768;
    add.output_requantizer.qmax = 32767;
    const int16_t a[1] = {22870};
    const int16_t b[1] = {0};
    int16_t sum[1] = {0};
    add.forward(a, b, sum);
    BOOST_TEST(sum[0] == (single ? 151 : 152));
}
