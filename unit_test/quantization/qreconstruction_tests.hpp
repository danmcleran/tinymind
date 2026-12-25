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

// Tests for QReconstructionError in cpp/qanomaly.hpp. Included by
// quantization_unit_test.cpp inside its test suite.

namespace qreconstruction_test
{
    // The score from its definition, in floating point: the root mean
    // squared difference of the two real vectors, in output steps, times
    // unit (256 for int8, 1 for int16).
    template<typename T>
    double referenceScore(const std::vector<T>& x, const std::vector<T>& y, float sx, int32_t zx, float sy,
                          int32_t zy, double unit)
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            const double e = (static_cast<double>(sx) * (x[i] - zx) - static_cast<double>(sy) * (y[i] - zy)) / sy;
            sum += e * e;
        }
        return std::min(65535.0, unit * std::sqrt(sum / static_cast<double>(x.size())));
    }

    template<typename T>
    void compareWithDefinition(double unit, double tolerance, double minRatio, double maxRatio, unsigned seed)
    {
        const int32_t lo = std::numeric_limits<T>::min();
        const int32_t hi = std::numeric_limits<T>::max();
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int32_t> value(lo, hi);
        std::uniform_int_distribution<int32_t> small(-6, 6);
        std::uniform_real_distribution<double> logRatio(std::log(minRatio), std::log(maxRatio));
        std::size_t distinct = 0;
        uint16_t previous = 0;
        for (int trial = 0; trial < 3000; ++trial)
        {
            const std::size_t n = 1u + static_cast<std::size_t>(trial % 97);
            const float sy = 0.0371f;
            const float sx = static_cast<float>(sy * std::exp(logRatio(rng)));
            const int32_t zx = value(rng);
            const int32_t zy = value(rng);
            std::vector<T> x(n);
            std::vector<T> y(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                x[i] = static_cast<T>(value(rng));
                // Half of the trials reconstruct the input to a few steps.
                const double exact = static_cast<double>(sx) * (x[i] - zx) / sy + zy + small(rng);
                const double held = std::max<double>(lo, std::min<double>(hi, std::floor(exact + 0.5)));
                y[i] = (trial & 1) ? static_cast<T>(held) : static_cast<T>(value(rng));
            }
            ::tinymind::QReconstructionError<T> model = {0, 0, 0};
            BOOST_REQUIRE(::tinymind::buildQReconstructionError(sx, zx, sy, zy, model));
            const uint16_t score = model.score(x.data(), y.data(), n);
            const double want = referenceScore(x, y, sx, zx, sy, zy, unit);
            BOOST_REQUIRE_MESSAGE(std::fabs(want - static_cast<double>(score)) <= tolerance,
                                  "trial " << trial << " score " << score << " reference " << want);
            distinct += (score != previous) ? 1u : 0u;
            previous = score;
        }
        BOOST_TEST(distinct > 2000u);
    }
}

BOOST_AUTO_TEST_CASE(qreconstruction_error_matches_its_definition)
{
    // Each int8 difference is rounded to 1/16 step (so off by at most 1/32,
    // 8 units of the score) and the root is floored (1 unit); the multiplier's
    // own rounding is below 255 * 2^-21 of a step.
    qreconstruction_test::compareWithDefinition<int8_t>(256.0, 9.1, 0.05, 8.0, 21u);
    // Each int16 difference is rounded to a whole step (at most 1/2, plus
    // 65535 * 2^-21 for the multiplier), then the root is floored.
    qreconstruction_test::compareWithDefinition<int16_t>(1.0, 1.6, 0.05, 8.0, 22u);
}

BOOST_AUTO_TEST_CASE(qreconstruction_error_exact_values)
{
    // Equal grids: the difference is an integer, so every step is exact.
    const ::tinymind::QReconstructionError<int8_t> same = {1 << 20, 3, 3};
    const int8_t x[4] = {10, -20, 30, 127};
    const int8_t y[4] = {13, -20, 26, 127};  // errors 3, 0, 4, 0: mean square 25 / 4
    BOOST_TEST(same.squaredError(x, y, 4) == 25u * 256u);
    BOOST_TEST(same.score(x, y, 4) == 640u);  // 2.5 steps
    BOOST_TEST(same.score(x, x, 4) == 0u);

    // Different grids for one real vector: x on a grid of twice the step.
    const ::tinymind::QReconstructionError<int8_t> scaled = {2 << 20, -10, 7};
    const int8_t coarse[3] = {-10, 0, -30};  // 0, 20 and -40 output steps
    const int8_t fine[3] = {7, 27, -33};
    BOOST_TEST(scaled.score(coarse, fine, 3) == 0u);
    const int8_t off[3] = {7, 28, -33};
    BOOST_TEST(scaled.squaredError(coarse, off, 3) == 256u);
    BOOST_TEST(scaled.score(coarse, off, 3) == 147u);  // floor(256 / sqrt(3))

    // A clip: the mean squared error over two windows, not the mean score.
    const uint64_t clip = same.squaredError(x, x, 4, same.squaredError(x, y, 4));
    BOOST_TEST(clip == same.squaredError(x, y, 4));
    BOOST_TEST(::tinymind::QReconstructionError<int8_t>::score(clip, 8u) == 452u);  // floor(256 sqrt(25 / 8))
    BOOST_TEST(::tinymind::QReconstructionError<int8_t>::score(5u, 0u) == 0u);

    // 16x8: whole output steps.
    const ::tinymind::QReconstructionError<int16_t> wide = {1 << 20, 0, 0};
    const int16_t wx[2] = {1000, -32768};
    const int16_t wy[2] = {1300, -32368};
    BOOST_TEST(wide.squaredError(wx, wy, 2) == 250000u);
    BOOST_TEST(wide.score(wx, wy, 2) == 353u);  // floor(500 / sqrt(2))
}

BOOST_AUTO_TEST_CASE(qreconstruction_error_extremes)
{
    // The largest int8 difference, 255 input steps of 8 output steps and 255
    // output steps the other way: nothing overflows and the score saturates.
    const ::tinymind::QReconstructionError<int8_t> most = {8 << 20, -128, 127};
    const int8_t top[2] = {127, 127};
    const int8_t bottom[2] = {-128, -128};
    BOOST_TEST(most.squaredError(top, bottom, 2) == 2u * 36720ull * 36720ull);
    BOOST_TEST(most.score(top, bottom, 2) == 65535u);
    const ::tinymind::QReconstructionError<int8_t> least = {8 << 20, 127, -128};
    BOOST_TEST(least.squaredError(bottom, top, 2) == 2u * 36720ull * 36720ull);

    const ::tinymind::QReconstructionError<int16_t> wide = {8 << 20, -32768, 32767};
    const int16_t wtop[1] = {32767};
    const int16_t wbottom[1] = {-32768};
    BOOST_TEST(wide.squaredError(wtop, wbottom, 1) == 589815ull * 589815ull);
    BOOST_TEST(wide.score(wtop, wbottom, 1) == 65535u);

    // Where the saturation starts: 256 steps for int8, 65536 for int16, at
    // any count.
    typedef ::tinymind::QReconstructionError<int8_t> Narrow;
    typedef ::tinymind::QReconstructionError<int16_t> Wide;
    const uint32_t counts[4] = {1u, 3u, 65536u, 4294967295u};
    for (const uint32_t count : counts)
    {
        BOOST_TEST(Narrow::score((static_cast<uint64_t>(count) << 24) - 1u, count) == 65535u);
        BOOST_TEST(Narrow::score(static_cast<uint64_t>(count) << 24, count) == 65535u);
        BOOST_TEST(Narrow::score(static_cast<uint64_t>(count) << 22, count) == 32768u);
        BOOST_TEST(Wide::score(static_cast<uint64_t>(count) << 32, count) == 65535u);
        BOOST_TEST(Wide::score(static_cast<uint64_t>(count) << 30, count) == 32768u);
        BOOST_TEST(Wide::score(count, count) == 1u);
    }
    BOOST_TEST(Narrow::score(UINT64_MAX, 7u) == 65535u);
}

BOOST_AUTO_TEST_CASE(qreconstruction_error_of_very_long_inputs)
{
    // The largest int16 error wrapped the sum past 53,025,905 values, and the
    // score fell from 65535 to 5182 (#423).
    typedef ::tinymind::QReconstructionError<int16_t> Wide;
    const Wide wide = {8 << 20, -32768, 32767};
    const size_t fits = 53025905u;
    const size_t count = 53030000u;
    {
        const std::vector<int16_t> top(count, static_cast<int16_t>(32767));
        const std::vector<int16_t> bottom(count, static_cast<int16_t>(-32768));
        BOOST_TEST(wide.squaredError(top.data(), bottom.data(), fits) == fits * (589815ull * 589815ull));
        const uint64_t sum = wide.squaredError(top.data(), bottom.data(), count);
        BOOST_TEST(sum == UINT64_MAX);
        BOOST_TEST(Wide::score(sum, static_cast<uint32_t>(count)) == 65535u);
        BOOST_TEST(wide.score(top.data(), bottom.data(), count) == 65535u);
        BOOST_TEST(wide.score(top.data(), bottom.data(), fits) == 65535u);

        // Two windows that each fit: their total stops at the end too.
        const uint64_t half = wide.squaredError(top.data(), bottom.data(), count / 2u);
        BOOST_TEST(half == (count / 2u) * (589815ull * 589815ull));
        BOOST_TEST(wide.squaredError(top.data(), bottom.data(), count / 2u, half) == UINT64_MAX);
        BOOST_TEST(wide.squaredError(top.data(), bottom.data(), 1u, UINT64_MAX - 1u) == UINT64_MAX);
        BOOST_TEST(wide.squaredErrorInBlocks(top.data(), bottom.data(), 3u, 1u, UINT64_MAX - 1u) == UINT64_MAX);
    }

    // The sum does not depend on the blocks it is formed in.
    const int8_t x[7] = {10, -20, 30, 127, -128, 5, 0};
    const int8_t y[7] = {13, -20, 26, -128, 127, 5, 1};
    const ::tinymind::QReconstructionError<int8_t> narrow = {1 << 20, 3, 3};
    for (size_t block = 1; block <= 8; ++block)
    {
        BOOST_TEST(narrow.squaredErrorInBlocks(x, y, 7, block) == narrow.squaredError(x, y, 7));
    }
    // A block size that cannot be used does not hang or overflow.
    BOOST_TEST(narrow.squaredErrorInBlocks(x, y, 7, 0) == narrow.squaredError(x, y, 7));
    BOOST_TEST(narrow.squaredErrorInBlocks(x, y, 7, SIZE_MAX) == narrow.squaredError(x, y, 7));

    // Counts past 32 bits: 2^32 values were scored as 0 values, which is 0.
    const uint64_t many = static_cast<uint64_t>(1) << 32;
    BOOST_TEST(Wide::score(many * 10000u, many) == 100u);
    BOOST_TEST(Wide::score(many * 6u * 10000u, many * 6u) == 100u);
    BOOST_TEST(Wide::score(UINT64_MAX, many * 6u) == 65535u);
    BOOST_TEST(Wide::score(30000u, 3u) == 100u);
    typedef ::tinymind::QReconstructionError<int8_t> Narrow;
    BOOST_TEST(Narrow::score(many * 256u * 25u, many) == 1280u);  // 5 steps
}

// A multiplier or a zero point outside its range counts as the nearest one
// inside it; a multiplier above 2^23 used to overflow the 32-bit product.
BOOST_AUTO_TEST_CASE(qreconstruction_error_fields_out_of_range)
{
    typedef ::tinymind::QReconstructionError<int8_t> Narrow;
    typedef ::tinymind::QReconstructionError<int16_t> Wide;
    const int8_t in[4] = {127, -128, 0, 55};
    const int8_t out[4] = {-128, 127, 3, -7};
    const Narrow bad[3] = {{INT32_MAX, INT32_MIN, INT32_MAX}, {0, 128, -129}, {INT32_MIN, 0, 0}};
    const Narrow good[3] = {{1 << 23, -128, 127}, {1, 127, -128}, {1, 0, 0}};
    const int16_t wideIn[4] = {32767, -32768, 0, 55};
    const int16_t wideOut[4] = {-32768, 32767, 3, -7};
    const Wide wideBad[2] = {{INT32_MAX, INT32_MIN, INT32_MAX}, {-5, 32768, -32769}};
    const Wide wideGood[2] = {{1 << 23, -32768, 32767}, {1, 32767, -32768}};
    for (int i = 0; i < 3; ++i)
    {
        BOOST_TEST(bad[i].squaredError(in, out, 4u) == good[i].squaredError(in, out, 4u));
    }
    for (int i = 0; i < 2; ++i)
    {
        BOOST_TEST(wideBad[i].squaredError(wideIn, wideOut, 4u) == wideGood[i].squaredError(wideIn, wideOut, 4u));
    }
}

BOOST_AUTO_TEST_CASE(qreconstruction_error_builder_refuses_grids_it_cannot_score)
{
    const ::tinymind::QReconstructionError<int8_t> before = {11, 12, 13};
    ::tinymind::QReconstructionError<int8_t> m = before;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    BOOST_TEST(!::tinymind::buildQReconstructionError(0.0f, 0, 1.0f, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(1.0f, 0, 0.0f, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(-1.0f, 0, 1.0f, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(nan, 0, 1.0f, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(1.0f, 0, nan, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(inf, 0, inf, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(1.0f, 0, inf, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(8.1f, 0, 1.0f, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(1.0f, 0, 4194304.0f, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(1.0f, 128, 1.0f, 0, m));
    BOOST_TEST(!::tinymind::buildQReconstructionError(1.0f, 0, 1.0f, -129, m));
    BOOST_TEST(m.multiplier == 11);
    BOOST_TEST(m.input_zero_point == 12);
    BOOST_TEST(m.output_zero_point == 13);
    BOOST_TEST(::tinymind::buildQReconstructionError(8.0f, -128, 1.0f, 127, m));
    BOOST_TEST(m.multiplier == 8388608);
    BOOST_TEST(m.input_zero_point == -128);
    BOOST_TEST(m.output_zero_point == 127);
    BOOST_TEST(::tinymind::buildQReconstructionError(0.5f, 0, 1.0f, 0, m));
    BOOST_TEST(m.multiplier == 524288);
    ::tinymind::QReconstructionError<int16_t> w = {0, 0, 0};
    BOOST_TEST(::tinymind::buildQReconstructionError(1.0f, -32768, 1.0f, 32767, w));
    BOOST_TEST(!::tinymind::buildQReconstructionError(1.0f, 32768, 1.0f, 0, w));
}
