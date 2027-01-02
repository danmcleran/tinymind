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

// QLayerNorm1D against the exact result: rows with an outlier, rows whose
// values differ by one step, gammas of any size, 8- and 16-bit inputs, and
// rows of up to 65536 features. Each output must be the exact value rounded to
// the nearest output step, or limited to the output's range.

namespace qlayernorm_test {

    template<typename In, std::size_t Features>
    struct Row
    {
        std::vector<In> input;
        std::vector<float> gamma;
        std::vector<float> beta;
        float epsilon;
        float inputScale;
        float outputScale;

        Row() : input(Features), gamma(Features, 1.0f), beta(Features, 0.0f), epsilon(1e-5f), inputScale(0.05f), outputScale(0.05f)
        {
        }

        /** The largest distance of an output from the exact value, in output steps. */
        template<typename Out>
        double worst(const int32_t lowest, const int32_t highest, const int32_t zeroPoint) const
        {
            std::vector<int16_t> scales(Features);
            std::vector<int32_t> offsets(Features);
            int32_t exponent = 99;
            BOOST_REQUIRE(tinymind::quantizeLayerNormGamma(gamma.data(), Features, scales.data(), exponent));
            BOOST_REQUIRE(tinymind::quantizeLayerNormBeta(beta.data(), Features, outputScale, offsets.data()));
            tinymind::QLayerNorm1D<In, Out, 1, Features> layer;
            layer.gamma = scales.data();
            layer.beta = offsets.data();
            layer.epsilon_q16 = tinymind::quantizeLayerNormEpsilon(epsilon, inputScale);
            BOOST_REQUIRE(tinymind::buildQLayerNormOutputParams(outputScale, exponent, layer.output_multiplier, layer.output_shift));
            layer.output_zero_point = static_cast<Out>(zeroPoint);
            layer.qmin = static_cast<Out>(lowest);
            layer.qmax = static_cast<Out>(highest);
            std::vector<Out> output(Features);
            layer.forward(input.data(), output.data());

            long double mean = 0;
            for (std::size_t i = 0; i < Features; ++i) { mean += input[i]; }
            mean /= Features;
            long double variance = 0;
            for (std::size_t i = 0; i < Features; ++i) { variance += (input[i] - mean) * (input[i] - mean); }
            variance /= Features;
            const long double root = std::sqrt(variance + static_cast<long double>(layer.epsilon_q16) / 65536.0L);
            long double worstError = 0;
            for (std::size_t i = 0; i < Features; ++i)
            {
                const long double scale = std::ldexp(static_cast<long double>(scales[i]), exponent - 14);
                long double want = scale * (input[i] - mean) / root / outputScale + offsets[i] + zeroPoint;
                want = std::min<long double>(std::max<long double>(want, lowest), highest);
                worstError = std::max<long double>(worstError, std::fabs(static_cast<long double>(output[i]) - want));
            }
            return static_cast<double>(worstError);
        }
    };

    template<typename In, std::size_t Features>
    void checkRandomRows(std::mt19937& rng, const int rows)
    {
        double worst8 = 0;
        double worst16 = 0;
        for (int k = 0; k < rows; ++k)
        {
            Row<In, Features> row;
            const double lowest = static_cast<double>(std::numeric_limits<In>::min());
            const double highest = static_cast<double>(std::numeric_limits<In>::max());
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            // From rows that differ by a step to rows that fill the type.
            const double spread = std::pow(highest - lowest, unit(rng));
            const double start = lowest + unit(rng) * (highest - lowest - spread);
            for (std::size_t i = 0; i < Features; ++i)
            {
                row.input[i] = static_cast<In>(std::floor(start + unit(rng) * spread));
            }
            if (k % 3 == 0)
            {
                row.input[Features / 2] = std::numeric_limits<In>::max();
            }
            const float size = std::ldexp(1.0f, static_cast<int>(rng() % 20u) - 8);
            for (std::size_t i = 0; i < Features; ++i)
            {
                row.gamma[i] = size * static_cast<float>(2.0 * unit(rng) - 1.0);
                row.beta[i] = size * static_cast<float>(2.0 * unit(rng) - 1.0);
            }
            row.inputScale = std::ldexp(1.0f, -static_cast<int>(rng() % 12u));
            row.epsilon = (k % 2 == 0) ? 1e-5f : 1e-2f;
            row.outputScale = size * 0.04f;
            worst8 = std::max(worst8, row.template worst<int8_t>(-128, 127, static_cast<int>(rng() % 41u) - 20));
            row.outputScale = size * 0.001f;
            worst16 = std::max(worst16, row.template worst<int16_t>(-32768, 32767, 0));
        }
        BOOST_TEST_CONTEXT(Features << " features of " << sizeof(In) << " bytes")
        {
            BOOST_TEST(worst8 <= 0.501);
            BOOST_TEST(worst16 <= 0.51);
        }
    }
}

BOOST_AUTO_TEST_CASE(qlayernorm_random_rows_match_exact_values)
{
    using namespace qlayernorm_test;
    std::mt19937 rng(20270101u);
    checkRandomRows<int8_t, 1>(rng, 20);
    checkRandomRows<int8_t, 2>(rng, 300);
    checkRandomRows<int8_t, 7>(rng, 300);
    checkRandomRows<int8_t, 64>(rng, 300);
    checkRandomRows<int8_t, 768>(rng, 60);
    checkRandomRows<uint8_t, 33>(rng, 200);
    checkRandomRows<int16_t, 64>(rng, 300);
    checkRandomRows<int16_t, 500>(rng, 60);
}

BOOST_AUTO_TEST_CASE(qlayernorm_outlier_is_not_limited_to_8)
{
    // One value of 256 stands out by almost 16 standard deviations.
    qlayernorm_test::Row<int8_t, 256> row;
    for (std::size_t i = 0; i < 256; ++i) { row.input[i] = (i % 2 == 0) ? -1 : 1; }
    row.input[7] = 100;
    row.outputScale = 0.13f;
    BOOST_TEST(row.worst<int8_t>(-128, 127, 0) <= 0.501);
}

BOOST_AUTO_TEST_CASE(qlayernorm_keeps_a_row_that_spans_one_step)
{
    qlayernorm_test::Row<int8_t, 64> row;
    for (std::size_t i = 0; i < 64; ++i) { row.input[i] = (i % 2 == 0) ? 11 : 10; }
    row.outputScale = 0.02f;
    BOOST_TEST(row.worst<int8_t>(-128, 127, 0) <= 0.501);
}

BOOST_AUTO_TEST_CASE(qlayernorm_longest_row_of_the_largest_values)
{
    // Every intermediate at its largest: 65536 features at both ends of the
    // type, the largest epsilon, and one value of 65536 that stands out.
    {
        qlayernorm_test::Row<int16_t, 65536> row;
        for (std::size_t i = 0; i < 65536; ++i) { row.input[i] = (i % 2 == 0) ? INT16_MIN : INT16_MAX; }
        BOOST_TEST(row.worst<int8_t>(-128, 127, 0) <= 0.501);
        row.inputScale = 1e-20f;
        BOOST_TEST(row.worst<int8_t>(-128, 127, 0) <= 0.501);
        std::fill(row.input.begin(), row.input.end(), static_cast<int16_t>(INT16_MIN));
        row.input[123] = INT16_MAX;
        row.inputScale = 0.05f;
        row.outputScale = 2.1f;
        BOOST_TEST(row.worst<int8_t>(-128, 127, 0) <= 0.501);
    }
    {
        qlayernorm_test::Row<uint8_t, 65536> row;
        for (std::size_t i = 0; i < 65536; ++i) { row.input[i] = (i < 65000) ? 255 : 0; }
        row.outputScale = 0.1f;
        BOOST_TEST(row.worst<int8_t>(-128, 127, 0) <= 0.501);
    }
}

BOOST_AUTO_TEST_CASE(qlayernorm_final_scaling_is_rounded_and_limited)
{
    std::mt19937_64 rng(7u);
    long failures = 0;
    for (int k = 0; k < 400000; ++k)
    {
        const int bits = static_cast<int>(rng() % 49u);
        const int64_t magnitude = (bits == 0) ? 0 : static_cast<int64_t>(rng() >> (64 - bits));
        const int64_t x = ((rng() & 1u) != 0u) ? -magnitude : magnitude;
        const int32_t multiplier = (k % 50 == 0) ? static_cast<int32_t>(rng() & 1u)
                                                 : static_cast<int32_t>((1u << 30) | static_cast<uint32_t>(rng() >> 34));
        const int32_t shift = static_cast<int32_t>(rng() % 120u) - 60;
        const int32_t got = tinymind::detail::scaleNormalized(x, multiplier, shift);

        // x * multiplier / 2^(41 + shift).
        const long double exact = std::ldexp(static_cast<long double>(x) * static_cast<long double>(multiplier), -41 - shift);
        const long double limited = std::min<long double>(std::max<long double>(exact, INT32_MIN), INT32_MAX);
        // The product is cut off 16 bits down.
        const long double slack = std::ldexp(1.0L, -(25 + shift));
        failures += (std::fabs(static_cast<long double>(got) - limited) <= 0.5L + slack) ? 0 : 1;
    }
    BOOST_TEST(failures == 0);

    const int32_t one = 1 << 30; // with a shift of 0, x / 2^11
    BOOST_TEST(tinymind::detail::scaleNormalized(3 * 1024, one, 0) == 2);   // 1.5, ties away from zero
    BOOST_TEST(tinymind::detail::scaleNormalized(-3 * 1024, one, 0) == -2);
    BOOST_TEST(tinymind::detail::scaleNormalized(1024, one, 0) == 1);
    BOOST_TEST(tinymind::detail::scaleNormalized(1023, one, 0) == 0);
    BOOST_TEST(tinymind::detail::scaleNormalized(1, one, INT32_MIN) == INT32_MAX);
    BOOST_TEST(tinymind::detail::scaleNormalized(-1, one, INT32_MIN) == INT32_MIN);
    BOOST_TEST(tinymind::detail::scaleNormalized(0, one, INT32_MIN) == 0);
    BOOST_TEST(tinymind::detail::scaleNormalized(INT64_C(1) << 47, one, INT32_MAX) == 0);
    BOOST_TEST(tinymind::detail::scaleNormalized(1 << 20, -one, 0) == 0);
}

BOOST_AUTO_TEST_CASE(qlayernorm_gamma_is_refused_or_gets_an_exponent)
{
    int16_t q[3];
    int32_t exponent = 0;
    const float fits[3] = {-2.0f, 1.0f, 1.99993f};
    BOOST_TEST(tinymind::quantizeLayerNormGamma(fits, 3, q));
    BOOST_TEST(q[0] == -32768);
    BOOST_TEST(q[1] == 16384);
    BOOST_TEST(q[2] == 32767);

    // Before, these were limited to just below 2 and nobody was told.
    const float large[3] = {3.0f, 0.5f, -1.0f};
    BOOST_TEST(!tinymind::quantizeLayerNormGamma(large, 3, q));
    BOOST_TEST(tinymind::quantizeLayerNormGamma(large, 3, q, exponent));
    BOOST_TEST(exponent == 1);
    BOOST_TEST(q[0] == 24576);
    BOOST_TEST(q[1] == 4096);
    BOOST_TEST(q[2] == -8192);

    // Small gammas get more fractional bits, and one that would round up to
    // 32768 one less.
    const float small[3] = {0.01f, 0.0f, 0.0f};
    BOOST_TEST(tinymind::quantizeLayerNormGamma(small, 3, q, exponent));
    BOOST_TEST(exponent == -7);
    BOOST_TEST(q[0] == 20972);
    const float edge[3] = {1.999999f, 0.0f, 0.0f};
    BOOST_TEST(tinymind::quantizeLayerNormGamma(edge, 3, q, exponent));
    BOOST_TEST(exponent == 1);
    BOOST_TEST(q[0] == 16384);
    const float zeros[3] = {0.0f, 0.0f, 0.0f};
    BOOST_TEST(tinymind::quantizeLayerNormGamma(zeros, 3, q, exponent));
    BOOST_TEST(exponent == 0);

    const float bad[2] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
    for (const float value : bad)
    {
        const float gamma[3] = {1.0f, value, 1.0f};
        BOOST_TEST(!tinymind::quantizeLayerNormGamma(gamma, 3, q));
        BOOST_TEST(!tinymind::quantizeLayerNormGamma(gamma, 3, q, exponent));
    }
}

BOOST_AUTO_TEST_CASE(qlayernorm_epsilon_is_limited_on_both_sides)
{
    BOOST_TEST(tinymind::quantizeLayerNormEpsilon(0.0f, 0.1f) == 1);
    BOOST_TEST(tinymind::quantizeLayerNormEpsilon(std::numeric_limits<float>::quiet_NaN(), 0.1f) == 1);
    BOOST_TEST(tinymind::quantizeLayerNormEpsilon(0.25f, 0.5f) == 65536);
    BOOST_TEST(tinymind::quantizeLayerNormEpsilon(1.0f, 1e-20f) == (INT64_C(1) << 46) - 1);
    BOOST_TEST(tinymind::quantizeLayerNormEpsilon(1.0f, 0.0f) == (INT64_C(1) << 46) - 1);

    // The layer limits what it is given: a row of equal values gives beta
    // whatever the epsilon, 0 and negative ones included.
    const int16_t gamma[2] = {16384, 16384};
    const int32_t beta[2] = {5, -5};
    const int8_t equal[2] = {9, 9};
    const int8_t spread[2] = {9, 11};
    const int64_t epsilons[5] = {INT64_MIN, 0, 1, INT64_C(1) << 46, INT64_MAX};
    for (const int64_t epsilon : epsilons)
    {
        tinymind::QLayerNorm1D<int8_t, int8_t, 1, 2> layer = {gamma, beta, epsilon, 1 << 30, 18, 0, -128, 127};
        int8_t out[2];
        layer.forward(equal, out);
        BOOST_TEST(static_cast<int>(out[0]) == 5);
        BOOST_TEST(static_cast<int>(out[1]) == -5);
        layer.forward(spread, out);
        BOOST_TEST(static_cast<int>(out[0]) <= 5);
        BOOST_TEST(static_cast<int>(out[1]) >= -5);
    }
}
