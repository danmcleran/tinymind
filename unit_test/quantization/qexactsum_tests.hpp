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

// Tests for the int8 weight layers when a bias, or the number of weights per
// output, leaves the int32 accumulator too little room (qexactsum.hpp): the
// layer takes the exact sum, limited to int32 once. Included by
// quantization_unit_test.cpp inside its test suite, after
// qsum16x8_tests.hpp, whose shapes, weights and biases it uses.

namespace qexactsum_test
{
    using qsum16x8_test::Shape;
    using qsum16x8_test::Seen;
    typedef tinymind::Requantizer<int32_t, int8_t> Rq;

    // Any forward or transposed convolution, summed in int64. For a
    // transposed one, padT and padL are its padding and OH x OW its output.
    std::vector<int8_t> naive(const Shape& s, std::size_t OH, std::size_t OW, bool transposed,
                              const std::vector<int8_t>& x, const std::vector<int8_t>& w, const int32_t* bias,
                              int8_t zp, const std::vector<Rq>& rqs, Seen& seen)
    {
        const std::size_t per = s.C / s.groups;
        std::vector<int64_t> sums(OH * OW * s.F);
        for (std::size_t o = 0; o < sums.size(); ++o)
        {
            sums[o] = (bias != nullptr) ? bias[o % s.F] : 0;
        }
        // Every pair of an input pixel and a tap, to the output it reaches.
        for (std::size_t i = 0; i < s.H * s.W * s.KH * s.KW; ++i)
        {
            const long kw = static_cast<long>(i % s.KW);
            const long kh = static_cast<long>(i / s.KW % s.KH);
            const long ix = static_cast<long>(i / (s.KW * s.KH) % s.W);
            const long iy = static_cast<long>(i / (s.KW * s.KH) / s.W);
            const long sh = static_cast<long>(s.SH), sw = static_cast<long>(s.SW), d = static_cast<long>(s.dilation);
            long oy = iy * sh - static_cast<long>(s.padT) + kh;
            long ox = ix * sw - static_cast<long>(s.padL) + kw;
            if (!transposed)
            {
                oy = iy + static_cast<long>(s.padT) - kh * d;
                ox = ix + static_cast<long>(s.padL) - kw * d;
                if (oy < 0 || ox < 0 || oy % sh != 0 || ox % sw != 0)
                {
                    continue;
                }
                oy /= sh;
                ox /= sw;
            }
            if (oy < 0 || ox < 0 || oy >= static_cast<long>(OH) || ox >= static_cast<long>(OW))
            {
                continue;
            }
            for (std::size_t f = 0; f < s.F; ++f)
            {
                for (std::size_t c = 0; c < per; ++c)
                {
                    const std::size_t channel = f / (s.F / s.groups) * per + c;
                    const std::size_t at = ((f * s.KH + static_cast<std::size_t>(kh)) * s.KW + static_cast<std::size_t>(kw)) * per + c;
                    sums[(static_cast<std::size_t>(oy) * OW + static_cast<std::size_t>(ox)) * s.F + f] +=
                        static_cast<int64_t>(w[at]) * (x[i / (s.KW * s.KH) * s.C + channel] - zp);
                }
            }
        }
        std::vector<int8_t> out;
        for (std::size_t o = 0; o < sums.size(); ++o)
        {
            const int64_t largest = INT32_MAX;
            const int64_t smallest = INT32_MIN;
            ++((sums[o] > largest || sums[o] < smallest) ? seen.limited : seen.fit);
            out.push_back(rqs[o % s.F].apply(static_cast<int32_t>(std::min(largest, std::max(smallest, sums[o])))));
        }
        return out;
    }

    // With this requantizer a sum at either end of int32 gives +-64, and a
    // wrapped one the other sign.
    void setRequantizers(tinymind::Requantizer<int32_t, int8_t>& layer, const std::vector<Rq>& rqs)
    {
        layer = rqs[0];
    }

    void setRequantizers(const Rq*& layer, const std::vector<Rq>& rqs)
    {
        layer = rqs.data();
    }

    template<typename Layer, typename Requantizers>
    void run(Layer& layer, Requantizers& requantizers, const Shape& s, std::size_t OH, std::size_t OW,
             bool transposed, const std::vector<int8_t>& w, int seed)
    {
        std::mt19937 rng(static_cast<unsigned>(seed));
        std::uniform_int_distribution<int> any(-128, 127);
        const Rq rq = {1 << 30, 24, 0, -128, 127};
        std::vector<Rq> rqs(s.F, rq);
        setRequantizers(requantizers, rqs);
        Seen seen = {0, 0};
        for (unsigned round = 0; round < 18; ++round)
        {
            const int8_t zeroPoints[3] = {-128, 127, 5};
            const int8_t zp = zeroPoints[round % 3];
            const std::vector<int32_t> bias = qsum16x8_test::makeBiases(s.F, round);
            std::vector<int8_t> x(s.H * s.W * s.C);
            for (std::size_t i = 0; i < x.size(); ++i)
            {
                const int kinds[3] = {127, -128, any(rng)};
                x[i] = static_cast<int8_t>(kinds[(round / 3) % 3]);
            }
            layer.biases = (round == 17) ? nullptr : bias.data();
            layer.input_zero_point = zp;
            std::vector<int8_t> got(OH * OW * s.F);
            layer.forward(x.data(), got.data());
            BOOST_TEST((got == naive(s, OH, OW, transposed, x, w, layer.biases, zp, rqs, seen)));
        }
        BOOST_TEST(seen.fit > 0u);
        BOOST_TEST(seen.limited > 0u);

        // Shifts at and past the ends of [-32, 31], in every filter and, where
        // each has its own, in the last one only. The biases fit or are absent.
        const int32_t shifts[] = {31, 32, 33, 64, INT32_MAX, -31, -32, -33, -64, INT32_MIN};
        const bool perFilter = std::is_pointer<Requantizers>::value;
        const std::vector<int32_t> bias(s.F, 1000);
        std::vector<int8_t> x(s.H * s.W * s.C);
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            x[i] = static_cast<int8_t>(any(rng));
        }
        layer.input_zero_point = 5;
        for (const int32_t shift : shifts)
        {
            for (unsigned kind = 0; kind < (perFilter ? 4u : 2u); ++kind)
            {
                for (std::size_t f = 0; f < s.F; ++f)
                {
                    rqs[f].shift = ((kind < 2) || (f + 1 == s.F)) ? shift : 12;
                }
                setRequantizers(requantizers, rqs);
                layer.biases = (kind % 2 == 0) ? bias.data() : nullptr;
                std::vector<int8_t> got(OH * OW * s.F);
                layer.forward(x.data(), got.data());
                BOOST_TEST((got == naive(s, OH, OW, transposed, x, w, layer.biases, 5, rqs, seen)),
                           "shift " << shift << ", kind " << kind);
            }
        }
    }

    template<typename Layer>
    void eachFilter(const Shape& s, int seed)
    {
        std::mt19937 rng(static_cast<unsigned>(seed));
        const std::vector<int8_t> w = qsum16x8_test::makeWeights(s.F, s.KH * s.KW * (s.C / s.groups), -128, 127, rng);
        Layer layer;
        layer.weights = w.data();
        run(layer, layer.requantizers, s, Layer::OutputHeight, Layer::OutputWidth, false, w, seed);
    }

    template<typename Layer>
    void wholeTensor(const Shape& s, std::size_t OH, std::size_t OW, int seed)
    {
        std::mt19937 rng(static_cast<unsigned>(seed));
        const std::vector<int8_t> w = qsum16x8_test::makeWeights(s.F, s.KH * s.KW * s.C, -128, 127, rng);
        Layer layer;
        layer.weights = w.data();
        run(layer, layer.requantizer, s, OH, OW, false, w, seed);
    }

    // Whether three biases need the exact path, with ordinary requantizers;
    // the same for one requantizer and for one per filter.
    template<typename Room>
    bool needsExact(const int32_t* biases)
    {
        const Rq rqs[3] = {{1 << 30, 24, 0, -128, 127}, {1 << 30, 0, 0, -128, 127}, {1 << 30, -5, 0, -128, 127}};
        const bool each = tinymind::detail::needsExactForward<Room, true>(biases, rqs, 3);
        BOOST_TEST((tinymind::detail::needsExactForward<Room, false>(biases, rqs, 3)) == each);
        return each;
    }

    // The largest and smallest sums of n products, and the biases around the
    // int32 limits next to them.
    template<std::size_t N>
    void denseAtTheLimit()
    {
        typedef tinymind::QDense<int8_t, int8_t, int32_t, int8_t, N, 1> Layer;
        const Rq rq = {1 << 30, 24, 0, -128, 127};
        const std::vector<int8_t> w(N, -128);
        for (int sign = -1; sign <= 1; sign += 2)
        {
            const std::vector<int8_t> x(N, static_cast<int8_t>((sign > 0) ? -128 : 127));
            const int8_t zp = static_cast<int8_t>((sign > 0) ? 127 : -128);
            const int64_t products = sign * static_cast<int64_t>(N) * 128 * 255;
            const int64_t rail = (sign > 0) ? INT32_MAX : INT32_MIN;
            for (int64_t extra = -2; extra <= 2; ++extra)
            {
                const int32_t bias = static_cast<int32_t>(
                    std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, rail - products + extra)));
                const Layer layer = {w.data(), &bias, zp, rq};
                int8_t y = 0;
                layer.forward(x.data(), &y);
                BOOST_TEST(static_cast<int>(y) == sign * 64);
            }
        }
#if defined(TINYMIND_SIMD_INT8_DOT_ROWS4)
        // forward() tries the four-row kernel first, which declines one output.
        const bool declined = !tinymind::detail::denseRows4<int8_t, int8_t, int32_t, int8_t, N, 1, 0>(
            nullptr, nullptr, nullptr, nullptr, 0, nullptr, tinymind::detail::Rows4Tag<false>());
        BOOST_TEST(declined);
#endif
    }
}

BOOST_AUTO_TEST_CASE(qexactsum_bias_check)
{
    using qexactsum_test::needsExact;
    typedef tinymind::detail::BiasRoom<int8_t, int8_t, int32_t, 1> One;
    typedef tinymind::detail::BiasRoom<int8_t, int8_t, int32_t, 65793> Last;
    typedef tinymind::detail::BiasRoom<int8_t, int8_t, int32_t, 65794> Past;
    typedef tinymind::detail::BiasRoom<int16_t, int8_t, int32_t, 1000000> Wide;
    typedef tinymind::detail::BiasRoom<int8_t, tinymind::Int4Weights, int32_t, 1052688> Int4;
    // INT32_MAX - 65793 * 128 * 255 is 127, so its limit is 127 itself.
    const int32_t oneLimit = One::limit;
    const int32_t lastLimit = Last::limit;
    BOOST_TEST(oneLimit == (1 << 30) - 1);
    BOOST_TEST(lastLimit == 127);
    static_assert(!One::none && !Last::none && Past::none && Wide::all && !One::all && !Int4::none, "");

    int32_t biases[3] = {lastLimit, 0, -lastLimit - 1};
    BOOST_TEST(!needsExact<Last>(biases));
    biases[1] = lastLimit + 1;
    BOOST_TEST(needsExact<Last>(biases));
    BOOST_TEST(!needsExact<One>(biases));
    biases[1] = -lastLimit - 2;
    BOOST_TEST(needsExact<Last>(biases));
    biases[1] = INT32_MIN;
    BOOST_TEST(needsExact<One>(biases));
    const int32_t* none = nullptr;
    BOOST_TEST(!needsExact<Last>(none));
    BOOST_TEST(needsExact<Past>(none));
    BOOST_TEST(!needsExact<Wide>(biases));

    // A shift past [-32, 31] in any requantizer, whatever the biases.
    typedef tinymind::Requantizer<int32_t, int8_t> Rq;
    const int32_t inside[] = {-32, -31, 0, 31};
    const int32_t outside[] = {-33, 32, 64, INT32_MIN, INT32_MAX};
    biases[1] = 0;
    for (std::size_t at = 0; at < 3; ++at)
    {
        Rq rqs[3] = {{1, 0, 0, -128, 127}, {1, -32, 0, -128, 127}, {1, 31, 0, -128, 127}};
        for (const int32_t shift : inside)
        {
            rqs[at].shift = shift;
            BOOST_TEST(!(tinymind::detail::needsExactForward<Last, true>(biases, rqs, 3)));
            BOOST_TEST(!(tinymind::detail::needsExactForward<Last, true>(none, rqs, 3)));
            BOOST_TEST(!(tinymind::detail::needsExactForward<Wide, true>(biases, rqs, 3)));
            BOOST_TEST(!(tinymind::detail::needsExactForward<Last, false>(biases, rqs + at, 3)));
            BOOST_TEST(!(tinymind::detail::needsExactForward<Last, false>(none, rqs + at, 3)));
        }
        for (const int32_t shift : outside)
        {
            rqs[at].shift = shift;
            BOOST_TEST((tinymind::detail::needsExactForward<Last, true>(biases, rqs, 3)));
            BOOST_TEST((tinymind::detail::needsExactForward<Last, true>(none, rqs, 3)));
            BOOST_TEST((tinymind::detail::needsExactForward<Wide, true>(biases, rqs, 3)));
            BOOST_TEST((tinymind::detail::needsExactForward<Last, false>(biases, rqs + at, 3)));
            BOOST_TEST((tinymind::detail::needsExactForward<Last, false>(none, rqs + at, 3)));
        }
    }
}

BOOST_AUTO_TEST_CASE(qexactsum_dense)
{
    const qexactsum_test::Shape s = {1, 1, 40, 1, 1, 1, 1, 7, 0, 0, 0, 0, 1, 1};
    qexactsum_test::wholeTensor<tinymind::QDense<int8_t, int8_t, int32_t, int8_t, 40, 7> >(s, 1, 1, 1);
    qexactsum_test::denseAtTheLimit<1>();
    qexactsum_test::denseAtTheLimit<65793>();
    qexactsum_test::denseAtTheLimit<65794>();
    qexactsum_test::denseAtTheLimit<200000>(); // the products alone pass int32
}

BOOST_AUTO_TEST_CASE(qexactsum_conv)
{
    using namespace qexactsum_test;
    const Shape s = {7, 6, 3, 3, 3, 2, 1, 5, 1, 0, 1, 1, 1, 1};
    eachFilter<tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 7, 6, 3, 3, 3, 2, 1, 5, 1, 0, 1, 1> >(s, 10);
    typedef tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, 7, 6, 3, 3, 3, 2, 1, 5, 1, 0, 1, 1> Tensor;
    wholeTensor<Tensor>(s, Tensor::OutputHeight, Tensor::OutputWidth, 20);
    const Shape p = {3, 2, 20, 1, 1, 1, 1, 5, 0, 0, 0, 0, 1, 1};
    eachFilter<tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 3, 2, 20, 5> >(p, 30);
    wholeTensor<tinymind::QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, 3, 2, 20, 5> >(p, 3, 2, 40);
    const Shape d = {7, 6, 5, 3, 2, 2, 1, 5, 1, 1, 0, 1, 1, 5};
    eachFilter<tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 7, 6, 5, 3, 2, 2, 1, 1, 1, 0, 1> >(d, 50);
    // The depthwise kernel that runs along the lines.
    const Shape l = {64, 2, 3, 33, 1, 1, 1, 3, 16, 16, 0, 0, 1, 3};
    eachFilter<tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 64, 2, 3, 33, 1, 1, 1, 16, 16, 0, 0> >(l, 60);
    const Shape g = {9, 8, 6, 3, 2, 2, 1, 4, 2, 1, 1, 0, 2, 2};
    eachFilter<tinymind::QConv2DGeneral<int8_t, int32_t, int8_t, 9, 8, 6, 3, 2, 2, 1, 4, 2, 1, 1, 0, 2, 2, 2> >(g, 70);
}

BOOST_AUTO_TEST_CASE(qexactsum_transposed_conv)
{
    const qexactsum_test::Shape s = {4, 5, 3, 3, 4, 2, 3, 5, 1, 0, 2, 0, 1, 1};
    std::mt19937 rng(80);
    const std::vector<int8_t> w = qsum16x8_test::makeWeights(5, 36, -128, 127, rng);
    tinymind::QConvTranspose2D<int8_t, int32_t, int8_t, 4, 5, 3, 3, 4, 2, 3, 5, 1, 2, 9, 13> layer;
    layer.weights = w.data();
    qexactsum_test::run(layer, layer.requantizers, s, 9, 13, true, w, 80);
}

BOOST_AUTO_TEST_CASE(qexactsum_int4_weights)
{
    std::mt19937 rng(90);
    const std::vector<int8_t> w = qsum16x8_test::makeWeights(5, 1200, -8, 7, rng);
    std::vector<uint8_t> packed(w.size() / 2 + 1);
    tinymind::packInt4(w.data(), w.size(), packed.data());

    const qexactsum_test::Shape dense = {1, 1, 1200, 1, 1, 1, 1, 5, 0, 0, 0, 0, 1, 1};
    tinymind::QDenseInt4<int8_t, int32_t, int8_t, 1200, 5> layer;
    layer.weights = packed.data();
    qexactsum_test::run(layer, layer.requantizers, dense, 1, 1, false, w, 91);

    // Too many weights to unpack at once.
    const qexactsum_test::Shape s = {5, 6, 100, 3, 4, 2, 1, 5, 1, 0, 1, 0, 1, 1};
    typedef tinymind::QConv2DInt4<int8_t, int32_t, int8_t, 5, 6, 100, 3, 4, 2, 1, 5, 1, 0, 1, 0> Conv;
    static_assert(!Conv::UnpacksWeights, "");
    Conv conv;
    conv.weights = packed.data();
    qexactsum_test::run(conv, conv.requantizers, s, Conv::OutputHeight, Conv::OutputWidth, false, w, 92);

    const qexactsum_test::Shape d = {6, 5, 5, 3, 3, 1, 1, 5, 1, 1, 1, 1, 1, 5};
    const std::vector<int8_t> dw(w.begin() + 1200, w.begin() + 1245);
    tinymind::packInt4(dw.data(), dw.size(), packed.data());
    typedef tinymind::QDepthwiseConv2D<int8_t, tinymind::Int4Weights, int32_t, int8_t, 6, 5, 5, 3, 3, 1, 1, 1, 1, 1, 1>
        Depthwise;
    Depthwise depthwise;
    depthwise.weights = packed.data();
    qexactsum_test::run(depthwise, depthwise.requantizers, d, 6, 5, false, dw, 93);
}

BOOST_AUTO_TEST_CASE(qexactsum_palettized_weights)
{
    // Two-bit indices; one table of three entries per 1,200 weights.
    std::mt19937 rng(100);
    std::vector<int8_t> values(3 * 5);
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        values[i] = static_cast<int8_t>((i % 3 == 0) ? -128 : ((i % 3 == 1) ? 127 : static_cast<int>(rng() % 200) - 100));
    }
    std::vector<uint8_t> indices(6000);
    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        indices[i] = static_cast<uint8_t>(rng() % 3);
    }
    std::vector<uint8_t> packed(tinymind::palettePackedBytes(indices.size(), 2));
    tinymind::packPaletteIndices(indices.data(), indices.size(), 2, packed.data());
    const tinymind::PaletteTensor tensor = {packed.data(), values.data()};
    const auto decode = [&](std::size_t n, std::size_t perTable)
    {
        std::vector<int8_t> w(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            w[i] = values[i / perTable * 3 + indices[i]];
        }
        return w;
    };

    // Longer than the decoding buffer, so decoded in pieces.
    const qexactsum_test::Shape dense = {1, 1, 1200, 1, 1, 1, 1, 5, 0, 0, 0, 0, 1, 1};
    typedef tinymind::QDensePalettized<int8_t, int32_t, int8_t, 1200, 5, 2, true, 3> Dense;
    static_assert(Dense::Chunked, "");
    Dense layer;
    layer.weights = tensor;
    qexactsum_test::run(layer, layer.requantizers, dense, 1, 1, false, decode(6000, 1200), 101);

    const qexactsum_test::Shape s = {5, 6, 40, 3, 4, 2, 1, 5, 1, 0, 1, 0, 1, 1};
    typedef tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, 5, 6, 40, 3, 4, 2, 1, 5, 1, 0, 1, 0, 2, true, 3> Conv;
    static_assert(!Conv::DecodesWhole, "");
    Conv conv;
    conv.weights = tensor;
    qexactsum_test::run(conv, conv.requantizers, s, Conv::OutputHeight, Conv::OutputWidth, false, decode(2400, 480), 102);

    const qexactsum_test::Shape d = {6, 5, 5, 3, 3, 1, 1, 5, 1, 1, 1, 1, 1, 5};
    tinymind::QDepthwiseConv2DPalettized<int8_t, int32_t, int8_t, 6, 5, 5, 3, 3, 1, 1, 1, 1, 1, 1, 2, false, 3> depthwise;
    depthwise.weights = tensor;
    qexactsum_test::run(depthwise, depthwise.requantizers, d, 6, 5, false, decode(45, 45), 103);
}

BOOST_AUTO_TEST_CASE(qexactsum_int64_biases)
{
    // The 16x8 layers with an int64 accumulator: biases at its ends.
    typedef tinymind::QDense<int16_t, int8_t, int64_t, int16_t, 3, 6> Layer;
    const tinymind::Requantizer<int64_t, int16_t> rq = {1 << 30, 31, 0, -32768, 32767};
    std::vector<int8_t> w(18, 127);
    const int64_t biases[6] = {INT64_MAX, INT64_MIN, INT64_MAX - 5, INT64_MIN + 5, 0, -(static_cast<int64_t>(1) << 62) - 1};
    for (int sign = -1; sign <= 1; sign += 2)
    {
        const std::vector<int16_t> x(3, static_cast<int16_t>(sign * 32767));
        const Layer layer = {w.data(), biases, 0, rq};
        int16_t y[6];
        layer.forward(x.data(), y);
        // 2^47 / 2^32, the requantizer's own limit, is past int16.
        const int16_t expected[6] = {32767, -32768, 32767, -32768, 0, -32768};
        BOOST_TEST(std::equal(y, y + 6, expected));

        // Ordinary biases, which leave the layer to its own kernel. The
        // scale is 2^-32, so the products alone round to 0.
        const int64_t ordinary[6] = {0, static_cast<int64_t>(1) << 40, -(static_cast<int64_t>(1) << 40), 0, 0, 0};
        const Layer usual = {w.data(), ordinary, 0, rq};
        usual.forward(x.data(), y);
        const int16_t expectedUsual[6] = {0, 256, -256, 0, 0, 0};
        BOOST_TEST(std::equal(y, y + 6, expectedUsual));
    }
    BOOST_TEST(tinymind::detail::addBias<int64_t>(-7, INT64_MAX) == INT64_MAX - 7);
    BOOST_TEST(tinymind::detail::addBias<int64_t>(7, INT64_MAX) == INT64_MAX);
    BOOST_TEST(tinymind::detail::addBias<int64_t>(5, INT64_MAX - 5) == INT64_MAX);
    BOOST_TEST(tinymind::detail::addBias<int64_t>(7, INT64_MIN) == INT64_MIN + 7);
    BOOST_TEST(tinymind::detail::addBias<int64_t>(-7, INT64_MIN) == INT64_MIN);
    BOOST_TEST(tinymind::detail::addBias<int64_t>(-5, INT64_MIN + 5) == INT64_MIN);
}

BOOST_AUTO_TEST_CASE(qexactsum_equals_the_kernels_of_int16_layers)
{
    // An int16 layer with an int32 accumulator sums in 64 bits already, so it
    // never needs the exact path, which gives the same as its kernel.
    typedef tinymind::QDense<int16_t, int8_t, int32_t, int16_t, 24, 5> Layer;
    const tinymind::Requantizer<int32_t, int16_t> rq = {1 << 30, 16, 0, -32768, 32767};
    const int8_t values[3] = {-8, 3, 7};
    std::mt19937 rng(120);
    std::vector<uint8_t> indices(120);
    std::vector<int8_t> w(120);
    for (std::size_t i = 0; i < w.size(); ++i)
    {
        indices[i] = static_cast<uint8_t>(rng() % 3);
        w[i] = values[indices[i]];
    }
    std::vector<uint8_t> int4(60);
    tinymind::packInt4(w.data(), w.size(), int4.data());
    std::vector<uint8_t> packed(tinymind::palettePackedBytes(indices.size(), 2));
    tinymind::packPaletteIndices(indices.data(), indices.size(), 2, packed.data());
    const tinymind::PaletteTensor palette = {packed.data(), values};
    const tinymind::detail::SumShape shape = {1, 1, 24, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 5, 1, false, false, 2, 120, 3};
    for (unsigned round = 0; round < 20; ++round)
    {
        const std::vector<int32_t> bias = qsum16x8_test::makeBiases(5, round);
        const std::vector<int16_t> x = qsum16x8_test::makeInput(24, round, rng);
        const Layer layer = {w.data(), bias.data(), 0, rq};
        int16_t kernel[5];
        int16_t exact[3][5];
        layer.forward(x.data(), kernel);
        tinymind::detail::exactForward<int8_t, int16_t, int32_t, int16_t>(shape, x.data(), exact[0], w.data(), bias.data(), 0, &rq);
        tinymind::detail::exactForward<tinymind::Int4Weights, int16_t, int32_t, int16_t>(
            shape, x.data(), exact[1], int4.data(), bias.data(), 0, &rq);
        tinymind::detail::exactForward<tinymind::PaletteTensor, int16_t, int32_t, int16_t>(
            shape, x.data(), exact[2], palette, bias.data(), 0, &rq);
        for (std::size_t kind = 0; kind < 3; ++kind)
        {
            BOOST_TEST(std::equal(kernel, kernel + 5, exact[kind]), "weights " << kind << ", round " << round);
        }
    }
}

BOOST_AUTO_TEST_CASE(qexactsum_keeps_the_order_overlapping_buffers_need)
{
    // Output rows larger than input rows, written over the dead input.
    typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 7, 6, 3, 3, 3, 1, 1, 5, 1, 1, 1, 1> Conv;
    typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 7, 6, 3, 3, 3, 1, 1, 1, 1, 1, 1> Depthwise;
    typedef tinymind::QBanded<Depthwise, 2> Banded;
    std::mt19937 rng(110);
    const std::vector<int8_t> w = qsum16x8_test::makeWeights(5, 27, -128, 127, rng);
    const tinymind::Requantizer<int32_t, int8_t> rq = {1 << 30, 24, 0, -128, 127};
    const std::vector<tinymind::Requantizer<int32_t, int8_t> > rqs(5, rq);
    std::vector<int8_t> x(Conv::InputSize);
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        x[i] = static_cast<int8_t>(rng());
    }

    // The exact path, then the layers' own kernels.
    for (int kernels = 0; kernels < 2; ++kernels)
    {
        const std::vector<int32_t> bias = kernels ? std::vector<int32_t>(5, 70000) : qsum16x8_test::makeBiases(5, 0);
        const Conv conv = {w.data(), bias.data(), -128, rqs.data()};
        std::vector<int8_t> apart(Conv::OutputSize);
        conv.forward(x.data(), apart.data());
        const std::size_t d = tinymind::QOverlap<Conv>::displacement();
        std::vector<int8_t> buffer(std::max(d + x.size(), apart.size()));
        std::copy(x.begin(), x.end(), buffer.begin() + static_cast<std::ptrdiff_t>(d));
        conv.forward(buffer.data() + d, buffer.data());
        BOOST_TEST(std::equal(apart.begin(), apart.end(), buffer.begin()));

        const Depthwise depthwise = {w.data(), bias.data(), -128, rqs.data()};
        const Banded banded = {depthwise};
        std::vector<int8_t> depthwiseApart(Depthwise::OutputSize);
        depthwise.forward(x.data(), depthwiseApart.data());
        const std::size_t bd = tinymind::QOverlap<Banded>::displacement();
        std::vector<int8_t> bandBuffer(bd + x.size());
        std::copy(x.begin(), x.end(), bandBuffer.begin() + static_cast<std::ptrdiff_t>(bd));
        banded.forward(bandBuffer.data() + bd, bandBuffer.data());
        BOOST_TEST(std::equal(depthwiseApart.begin(), depthwiseApart.end(), bandBuffer.begin()));
    }
}
