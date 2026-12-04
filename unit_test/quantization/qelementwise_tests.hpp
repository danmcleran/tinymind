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

// Tests for QSub / QSubBroadcast (cpp/qadd.hpp), QMinMaxBroadcast, QReduceMax
// and QArgMax (cpp/qminmax.hpp), QPRelu (cpp/qprelu.hpp) and QPad2D's channel
// pads (cpp/qpad.hpp). Included by quantization_unit_test.cpp inside its test
// suite, after <random> and <vector>.

namespace qelementwise_test
{
    // TFLite's SUB for one pair, written out: each input shifted left and
    // rescaled, the difference requantized.
    inline int8_t subReference(int8_t a, int8_t b, int8_t zpA, int8_t zpB,
                               const tinymind::QAddParams& p, const tinymind::Requantizer<int32_t, int8_t>& rq)
    {
        const int32_t sa = tinymind::multiplyByQuantizedMultiplier(
            (static_cast<int32_t>(a) - zpA) * (1 << p.left_shift), p.input_a_multiplier, p.input_a_shift);
        const int32_t sb = tinymind::multiplyByQuantizedMultiplier(
            (static_cast<int32_t>(b) - zpB) * (1 << p.left_shift), p.input_b_multiplier, p.input_b_shift);
        return rq.apply(sa - sb);
    }

    // Every int8 pair through QSub, against subReference.
    inline bool subEveryPair(float scaleA, float scaleB, float scaleOut, int8_t zpA, int8_t zpB, int8_t zpOut,
                             int8_t qmin, int8_t qmax)
    {
        const tinymind::QAddParams p = tinymind::buildQAddParams(scaleA, scaleB, scaleOut);
        const tinymind::Requantizer<int32_t, int8_t> rq = {p.output_multiplier, p.output_shift, zpOut, qmin, qmax};
        static int8_t a[65536];
        static int8_t b[65536];
        static int8_t out[65536];
        for (int i = 0; i < 65536; ++i)
        {
            a[i] = static_cast<int8_t>((i >> 8) - 128);
            b[i] = static_cast<int8_t>((i & 0xFF) - 128);
        }
        const tinymind::QSub<int8_t, int8_t, int8_t, 65536> layer = {
            zpA, zpB, p.left_shift, p.input_a_multiplier, p.input_a_shift,
            p.input_b_multiplier, p.input_b_shift, rq};
        layer.forward(a, b, out);
        bool same = true;
        for (int i = 0; i < 65536; ++i)
        {
            same = same && (out[i] == subReference(a[i], b[i], zpA, zpB, p, rq));
        }
        return same;
    }

    template<std::size_t N, std::size_t NB, bool Reversed>
    bool subBroadcast(std::mt19937& rng, int8_t qmin)
    {
        std::uniform_int_distribution<int> value(-128, 127);
        std::vector<int8_t> a(N);
        std::vector<int8_t> b(NB);
        for (int8_t& v : a) { v = static_cast<int8_t>(value(rng)); }
        for (int8_t& v : b) { v = static_cast<int8_t>(value(rng)); }
        a[0] = -128;
        b[0] = 127;
        const tinymind::QAddParams p = tinymind::buildQAddParams(0.07f, 0.03f, 0.09f);
        const tinymind::Requantizer<int32_t, int8_t> rq = {p.output_multiplier, p.output_shift, 3, qmin, 127};
        const tinymind::QSubBroadcast<int8_t, int8_t, int8_t, N, NB, Reversed> layer = {
            -9, 14, p.left_shift, p.input_a_multiplier, p.input_a_shift,
            p.input_b_multiplier, p.input_b_shift, rq};
        std::vector<int8_t> got(N + 1, 0x55);
        layer.forward(a.data(), b.data(), got.data());
        // The reversed form is b - a: the reference with the operands, and
        // their parameters, swapped.
        tinymind::QAddParams swapped = p;
        swapped.input_a_multiplier = p.input_b_multiplier;
        swapped.input_a_shift = p.input_b_shift;
        swapped.input_b_multiplier = p.input_a_multiplier;
        swapped.input_b_shift = p.input_a_shift;
        bool same = (got[N] == 0x55);
        for (std::size_t i = 0; i < N; ++i)
        {
            const int8_t want = Reversed ? subReference(b[i % NB], a[i], 14, -9, swapped, rq)
                                         : subReference(a[i], b[i % NB], -9, 14, p, rq);
            same = same && (got[i] == want);
        }
        return same;
    }
}

BOOST_AUTO_TEST_CASE(qsub_every_pair)
{
    // Fast forms (no fused clamp), with A's scale the larger and the smaller,
    // and the reference loop (a fused ReLU-style clamp stops the fast output
    // form).
    BOOST_TEST(qelementwise_test::subEveryPair(0.05f, 0.02f, 0.06f, 3, -7, -2, -128, 127));
    BOOST_TEST(qelementwise_test::subEveryPair(0.011f, 0.04f, 0.035f, -128, 127, 5, -128, 127));
    BOOST_TEST(qelementwise_test::subEveryPair(0.02f, 0.02f, 0.01f, 0, 0, 0, -128, 127));
    BOOST_TEST(qelementwise_test::subEveryPair(0.05f, 0.02f, 0.06f, 3, -7, -2, -2, 127));
}

BOOST_AUTO_TEST_CASE(qsub_broadcast)
{
    std::mt19937 rng(73);
    BOOST_TEST((qelementwise_test::subBroadcast<12, 1, false>(rng, -128)));       // minus a scalar
    BOOST_TEST((qelementwise_test::subBroadcast<7 * 5 * 6, 6, false>(rng, -128))); // minus a channel vector
    BOOST_TEST((qelementwise_test::subBroadcast<7 * 5 * 6, 6, true>(rng, -128)));  // a channel vector minus a map
    BOOST_TEST((qelementwise_test::subBroadcast<7 * 5 * 6, 6, true>(rng, 3)));     // reference loop
    BOOST_TEST((qelementwise_test::subBroadcast<7 * 5 * 6, 6, false>(rng, 3)));
}

BOOST_AUTO_TEST_CASE(qminmax_broadcast)
{
    int8_t a[12];
    int8_t b[3] = {-128, 0, 127};
    for (int i = 0; i < 12; ++i) { a[i] = static_cast<int8_t>(23 * i - 128); }
    int8_t mx[12];
    int8_t mn[12];
    const tinymind::QMinMaxBroadcast<int8_t, 12, 3, true> maximum = {};
    const tinymind::QMinMaxBroadcast<int8_t, 12, 3, false> minimum = {};
    maximum.forward(a, b, mx);
    minimum.forward(a, b, mn);
    bool same = true;
    for (int i = 0; i < 12; ++i)
    {
        same = same && mx[i] == std::max(a[i], b[i % 3]) && mn[i] == std::min(a[i], b[i % 3]);
    }
    BOOST_TEST(same);
    // In place, element-wise.
    int8_t c[12];
    for (int i = 0; i < 12; ++i) { c[i] = static_cast<int8_t>(50 - 9 * i); }
    const tinymind::QMinMaxBroadcast<int8_t, 12, 12, true> inPlace = {};
    inPlace.forward(a, c, a);
    same = true;
    for (int i = 0; i < 12; ++i)
    {
        same = same && a[i] == std::max(static_cast<int8_t>(23 * i - 128), c[i]);
    }
    BOOST_TEST(same);
}

BOOST_AUTO_TEST_CASE(qreduce_max_and_argmax)
{
    // A [2][3][4] tensor: the maximum over the middle axis, over the last, and
    // the argmax over the middle with a tie (the lowest index wins).
    int8_t in[24];
    for (int i = 0; i < 24; ++i) { in[i] = static_cast<int8_t>((i * 37) % 251 - 125); }
    in[1 * 4 + 2] = 100;
    in[2 * 4 + 2] = 100;
    int8_t out[8];
    const tinymind::QReduceMax<int8_t, 2, 3, 4> middle = {};
    middle.forward(in, out);
    bool same = true;
    for (int o = 0; o < 2; ++o)
    {
        for (int i = 0; i < 4; ++i)
        {
            int8_t m = -128;
            for (int r = 0; r < 3; ++r) { m = std::max(m, in[(o * 3 + r) * 4 + i]); }
            same = same && out[o * 4 + i] == m;
        }
    }
    BOOST_TEST(same);
    int8_t last[6];
    const tinymind::QReduceMax<int8_t, 6, 4, 1> channels = {};
    channels.forward(in, last);
    same = true;
    for (int o = 0; o < 6; ++o)
    {
        same = same && last[o] == *std::max_element(in + o * 4, in + o * 4 + 4);
    }
    BOOST_TEST(same);
    int8_t idx[8];
    const tinymind::QArgMax<int8_t, int8_t, 2, 3, 4> argmax = {};
    argmax.forward(in, idx);
    BOOST_TEST(idx[2] == 1); // 100 at r = 1 and r = 2: the first
    same = true;
    for (int o = 0; o < 2; ++o)
    {
        for (int i = 0; i < 4; ++i)
        {
            int best = 0;
            for (int r = 1; r < 3; ++r)
            {
                if (in[(o * 3 + r) * 4 + i] > in[(o * 3 + best) * 4 + i]) { best = r; }
            }
            same = same && idx[o * 4 + i] == best;
        }
    }
    BOOST_TEST(same);
}

BOOST_AUTO_TEST_CASE(qprelu_every_input)
{
    // Every int8 input against every alpha in a per-channel slope vector of
    // 256 values: the positive branch scales up (a left shift), the negative
    // one by input * (alpha - zp_alpha).
    static int8_t in[256 * 256];
    static int8_t alpha[256];
    static int8_t out[256 * 256];
    for (int a = 0; a < 256; ++a) { alpha[a] = static_cast<int8_t>(a - 128); }
    for (int i = 0; i < 256 * 256; ++i) { in[i] = static_cast<int8_t>((i >> 8) - 128); }
    const tinymind::Requantizer<int32_t, int8_t> pos = {1610612736, -1, -4, -128, 127};
    const tinymind::Requantizer<int32_t, int8_t> neg = {1374389535, 9, -4, -128, 127};
    const tinymind::QPRelu<int8_t, int8_t, 256 * 256, 256> layer = {6, -11, pos, neg};
    layer.forward(in, alpha, out);
    bool same = true;
    for (int i = 0; i < 256 * 256; ++i)
    {
        const int32_t x = static_cast<int32_t>(in[i]) - 6;
        const int8_t want = (x >= 0) ? pos.apply(x) : neg.apply(x * (static_cast<int32_t>(alpha[i % 256]) + 11));
        same = same && out[i] == want;
    }
    BOOST_TEST(same);
}

BOOST_AUTO_TEST_CASE(qpad_channels)
{
    // 2x3 pixels of 2 channels, one row on top, one column right, one channel
    // in front and two behind.
    int8_t in[2 * 3 * 2];
    for (int i = 0; i < 12; ++i) { in[i] = static_cast<int8_t>(i + 1); }
    const tinymind::QPad2D<int8_t, 2, 3, 2, 1, 0, 0, 1, 1, 2> pad = {-7};
    typedef tinymind::QPad2D<int8_t, 2, 3, 2, 1, 0, 0, 1, 1, 2> P;
    // Copies: BOOST_TEST binds by reference, which needs a definition of
    // the static constexpr members under C++14.
    const std::size_t outputChannels = P::OutputChannels;
    const std::size_t outputSize = P::OutputSize;
    BOOST_TEST(outputChannels == 5u);
    BOOST_TEST(outputSize == 3u * 4u * 5u);
    int8_t out[3 * 4 * 5 + 1];
    out[3 * 4 * 5] = 0x55;
    pad.forward(in, out);
    bool same = true;
    for (int h = 0; h < 3; ++h)
    {
        for (int w = 0; w < 4; ++w)
        {
            for (int c = 0; c < 5; ++c)
            {
                const bool inside = h >= 1 && w < 3 && c >= 1 && c < 3;
                const int8_t want = inside ? in[((h - 1) * 3 + w) * 2 + (c - 1)] : static_cast<int8_t>(-7);
                same = same && out[(h * 4 + w) * 5 + c] == want;
            }
        }
    }
    BOOST_TEST(same);
    BOOST_TEST(out[3 * 4 * 5] == 0x55);
}
