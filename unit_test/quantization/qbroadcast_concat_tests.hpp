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


// Tests for QMulBroadcast (cpp/qmul.hpp), QAddBroadcast (cpp/qadd.hpp) and QConcatSlice /
// QConcatSliceRequantized (cpp/qconcat.hpp). Included by
// quantization_unit_test.cpp inside its test suite, after <random> and
// <vector>.

namespace qbroadcast_concat_test
{
    template<std::size_t N, std::size_t NB>
    void checkMul(std::mt19937& rng)
    {
        std::uniform_int_distribution<int> value(-128, 127);
        std::vector<int8_t> a(N);
        std::vector<int8_t> b(NB);
        for (int8_t& v : a) { v = static_cast<int8_t>(value(rng)); }
        for (int8_t& v : b) { v = static_cast<int8_t>(value(rng)); }
        a[0] = -128;
        b[0] = 127;
        const tinymind::Requantizer<int32_t, int8_t> rq = {1518500250, 14, -7, -128, 127};
        const tinymind::QMulBroadcast<int8_t, int8_t, int8_t, N, NB> layer = {-5, 12, rq};
        std::vector<int8_t> got(N + 1, 0x55);
        layer.forward(a.data(), b.data(), got.data());
        bool same = true;
        for (std::size_t i = 0; i < N; ++i)
        {
            const int32_t prod = (static_cast<int32_t>(a[i]) + 5) * (static_cast<int32_t>(b[i % NB]) - 12);
            same = same && (got[i] == rq.apply(prod));
        }
        BOOST_TEST(same, "N " << N << " NB " << NB);
        BOOST_TEST(got[N] == 0x55);
        if (NB == N)
        {
            // No broadcast: QMul's results.
            const tinymind::QMul<int8_t, int8_t, int8_t, N> plain = {-5, 12, rq};
            std::vector<int8_t> want(N);
            plain.forward(a.data(), b.data(), want.data());
            BOOST_TEST(std::equal(want.begin(), want.end(), got.begin()));
        }
    }
}

BOOST_AUTO_TEST_CASE(qmul_broadcast)
{
    std::mt19937 rng(71);
    qbroadcast_concat_test::checkMul<12, 1>(rng);      // a scalar
    qbroadcast_concat_test::checkMul<8 * 8 * 6, 6>(rng); // a squeeze-excite gate
    qbroadcast_concat_test::checkMul<10, 10>(rng);      // elementwise
}

BOOST_AUTO_TEST_CASE(qconcat_slices)
{
    // Three inputs of 2, 3 and 1 channels over 5 pixels: the first two
    // copied, the third requantized onto the output grid.
    const std::size_t P = 5;
    int8_t a[P * 2];
    int8_t b[P * 3];
    int8_t c[P * 1];
    for (std::size_t i = 0; i < P * 2; ++i) { a[i] = static_cast<int8_t>(10 * i - 40); }
    for (std::size_t i = 0; i < P * 3; ++i) { b[i] = static_cast<int8_t>(-7 * static_cast<int>(i) + 50); }
    for (std::size_t i = 0; i < P; ++i) { c[i] = static_cast<int8_t>(i == 0 ? -128 : 25 * i); }
    int8_t out[P * 6 + 1];
    std::fill(out, out + P * 6 + 1, static_cast<int8_t>(0x55));
    const tinymind::QConcatSlice<int8_t, P, 2, 6, 0> sa = {};
    const tinymind::QConcatSlice<int8_t, P, 3, 6, 2> sb = {};
    // Scale ratio 0.5 (multiplier 2^30, shift 0), input zp 4, output zp -3.
    const tinymind::QConcatSliceRequantized<int8_t, int8_t, P, 1, 6, 5> sc = {4, {1 << 30, 0, -3, -128, 127}};
    sa.forward(a, out);
    sb.forward(b, out);
    sc.forward(c, out);
    bool same = true;
    for (std::size_t p = 0; p < P; ++p)
    {
        same = same && out[p * 6 + 0] == a[p * 2] && out[p * 6 + 1] == a[p * 2 + 1];
        same = same && out[p * 6 + 2] == b[p * 3] && out[p * 6 + 3] == b[p * 3 + 1] && out[p * 6 + 4] == b[p * 3 + 2];
        const int32_t half = static_cast<int32_t>(c[p]) - 4;
        // round(half / 2), ties away from zero, then the zero point.
        const int32_t want = ((half >= 0) ? (half + 1) / 2 : -((-half + 1) / 2)) - 3;
        same = same && out[p * 6 + 5] == static_cast<int8_t>(want);
    }
    BOOST_TEST(same);
    BOOST_TEST(out[P * 6] == 0x55);
}

namespace qbroadcast_concat_test
{
    // QAddBroadcast against QAdd over B tiled to A's size: the same
    // parameters, so the same outputs, on the fast path and (with a fused
    // clamp, which the fast output form does not take) the reference loop.
    template<std::size_t N, std::size_t NB>
    void checkAdd(std::mt19937& rng, float sa, float sb, float sy, int8_t qmin, int8_t qmax)
    {
        std::uniform_int_distribution<int> value(-128, 127);
        std::vector<int8_t> a(N);
        std::vector<int8_t> b(NB);
        std::vector<int8_t> tiled(N);
        for (int8_t& v : a) { v = static_cast<int8_t>(value(rng)); }
        for (int8_t& v : b) { v = static_cast<int8_t>(value(rng)); }
        for (std::size_t i = 0; i < N; ++i) { tiled[i] = b[i % NB]; }
        const tinymind::QAddParams p = tinymind::buildQAddParams(sa, sb, sy);
        const tinymind::Requantizer<int32_t, int8_t> rq = {p.output_multiplier, p.output_shift, -3, qmin, qmax};
        const tinymind::QAddBroadcast<int8_t, int8_t, int8_t, N, NB> layer = {
            7, -12, p.left_shift, p.input_a_multiplier, p.input_a_shift, p.input_b_multiplier, p.input_b_shift, rq};
        const tinymind::QAdd<int8_t, int8_t, int8_t, N> plain = {
            7, -12, p.left_shift, p.input_a_multiplier, p.input_a_shift, p.input_b_multiplier, p.input_b_shift, rq};
        std::vector<int8_t> got(N + 1, 0x55);
        std::vector<int8_t> want(N);
        layer.forward(a.data(), b.data(), got.data());
        plain.forward(a.data(), tiled.data(), want.data());
        BOOST_TEST(std::equal(want.begin(), want.end(), got.begin()), "N " << N << " NB " << NB);
        BOOST_TEST(got[N] == 0x55);
    }
}

BOOST_AUTO_TEST_CASE(qadd_broadcast)
{
    std::mt19937 rng(72);
    qbroadcast_concat_test::checkAdd<12, 1>(rng, 0.05f, 0.02f, 0.06f, -128, 127);        // scalar, fast path
    qbroadcast_concat_test::checkAdd<8 * 8 * 6, 6>(rng, 0.03f, 0.11f, 0.12f, -128, 127); // channel vector
    qbroadcast_concat_test::checkAdd<8 * 8 * 6, 6>(rng, 0.03f, 0.11f, 0.12f, -40, 90);   // clamped: reference loop
    qbroadcast_concat_test::checkAdd<10, 10>(rng, 0.04f, 0.04f, 0.09f, -128, 127);       // element-wise
}
