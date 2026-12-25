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

// Tests for the 16x8 layers with an int32 accumulator (int32 biases), whose
// sums can pass int32: the layer takes the exact sum, bias included, limited
// to int32 once. Included by quantization_unit_test.cpp inside its test suite.

namespace qsum16x8_test
{
    typedef tinymind::Requantizer<int32_t, int16_t> Rq;

    struct Shape
    {
        std::size_t H, W, C, KH, KW, SH, SW, F, padT, padB, padL, padR, dilation, groups;
    };

    // The counts of outputs whose exact sum fits int32 and does not.
    struct Seen
    {
        std::size_t fit;
        std::size_t limited;
    };

    int16_t expected(int64_t sum, const Rq& rq, Seen& seen)
    {
        const int64_t largest = INT32_MAX;
        const int64_t smallest = INT32_MIN;
        ++((sum > largest || sum < smallest) ? seen.limited : seen.fit);
        return rq.apply(static_cast<int32_t>(std::min(largest, std::max(smallest, sum))));
    }

    // Any forward convolution, summed in int64. groups == C is a depthwise one.
    std::vector<int16_t> naive(const Shape& s, const std::vector<int16_t>& x, const std::vector<int8_t>& w,
                               const std::vector<int32_t>& bias, int16_t zp, const std::vector<Rq>& rqs, Seen& seen)
    {
        const std::size_t OH = (s.H + s.padT + s.padB - (s.KH - 1) * s.dilation - 1) / s.SH + 1;
        const std::size_t OW = (s.W + s.padL + s.padR - (s.KW - 1) * s.dilation - 1) / s.SW + 1;
        const std::size_t per = s.C / s.groups;
        std::vector<int16_t> out;
        for (std::size_t o = 0; o < OH * OW * s.F; ++o)
        {
            const std::size_t f = o % s.F;
            const std::size_t ow = (o / s.F) % OW;
            const std::size_t oh = (o / s.F) / OW;
            int64_t sum = bias[f];
            for (std::size_t k = 0; k < s.KH * s.KW * per; ++k)
            {
                const std::size_t py = oh * s.SH + (k / per / s.KW) * s.dilation;
                const std::size_t px = ow * s.SW + (k / per % s.KW) * s.dilation;
                if (py < s.padT || py >= s.padT + s.H || px < s.padL || px >= s.padL + s.W)
                {
                    continue;
                }
                const std::size_t c = f / (s.F / s.groups) * per + k % per;
                const int64_t xv = x[((py - s.padT) * s.W + px - s.padL) * s.C + c];
                sum += (xv - zp) * w[f * s.KH * s.KW * per + k];
            }
            out.push_back(expected(sum, rqs[f], seen));
        }
        return out;
    }

    // Weights at one end, at the other, and random, by filter.
    std::vector<int8_t> makeWeights(std::size_t filters, std::size_t per, int lowest, int highest, std::mt19937& rng)
    {
        std::uniform_int_distribution<int> any(lowest, highest);
        std::vector<int8_t> w(filters * per);
        for (std::size_t i = 0; i < w.size(); ++i)
        {
            const std::size_t kind = (i / per) % 3;
            w[i] = static_cast<int8_t>((kind == 0) ? highest : ((kind == 1) ? lowest : any(rng)));
        }
        return w;
    }

    std::vector<int32_t> makeBiases(std::size_t n, unsigned round)
    {
        const int32_t values[5] = {INT32_MAX, INT32_MIN, 0, -1000000, 70000};
        std::vector<int32_t> b(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            b[i] = values[(i + round) % 5];
        }
        return b;
    }

    std::vector<int16_t> makeInput(std::size_t n, unsigned round, std::mt19937& rng)
    {
        std::uniform_int_distribution<int> any(-32768, 32767);
        std::uniform_int_distribution<int> small(-300, 300);
        std::vector<int16_t> x(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const int kinds[4] = {32767, -32768, any(rng), small(rng)};
            x[i] = static_cast<int16_t>(kinds[round % 4]);
        }
        return x;
    }

    // An int32 sum of either sign at the limit gives about +-16384. The
    // clamped form keeps a filter from the fast requantizer.
    std::vector<Rq> makeRequantizers(std::size_t n, bool allFast)
    {
        std::vector<Rq> rqs(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const Rq rq = {1 << 30, 16, 0, -32768, static_cast<int16_t>((allFast || i % 4 != 3) ? 32767 : 12000)};
            rqs[i] = rq;
        }
        return rqs;
    }

    // Full-scale and ordinary inputs, extreme biases and zero points through
    // a layer with one requantizer per filter.
    template<typename Layer>
    void run(Layer& layer, const Shape& s, const std::vector<int8_t>& w, bool allFast, std::size_t outputs,
             std::mt19937& rng)
    {
        const std::vector<Rq> rqs = makeRequantizers(s.F, allFast);
        layer.requantizers = rqs.data();
        Seen seen = {0, 0};
        for (unsigned round = 0; round < 20; ++round)
        {
            const int16_t zeroPoints[3] = {0, 0, static_cast<int16_t>((round & 1u) ? 32767 : -32768)};
            const int16_t zp = zeroPoints[round % 3];
            const std::vector<int32_t> bias = makeBiases(s.F, round);
            const std::vector<int16_t> x = makeInput(s.H * s.W * s.C, round, rng);
            layer.biases = bias.data();
            layer.input_zero_point = zp;
            std::vector<int16_t> got(outputs);
            layer.forward(x.data(), got.data());
            BOOST_TEST((got == naive(s, x, w, bias, zp, rqs, seen)));
        }
        BOOST_TEST(seen.fit > 0u);
        BOOST_TEST(seen.limited > 0u);
    }

    template<typename Layer>
    void perFilter(const Shape& s, int seed)
    {
        std::mt19937 rng(static_cast<unsigned>(seed));
        const std::size_t per = s.KH * s.KW * (s.C / s.groups);
        const std::vector<int8_t> w = makeWeights(s.F, per, -128, 127, rng);
        for (int fast = 0; fast < 2; ++fast)
        {
            Layer layer;
            layer.weights = w.data();
            run(layer, s, w, fast != 0, Layer::OutputSize, rng);
        }
    }

    // The layers with one requantizer for every output.
    template<typename Layer>
    void perTensor(const Shape& s, std::size_t outputs, int seed)
    {
        std::mt19937 rng(static_cast<unsigned>(seed));
        const std::vector<int8_t> w = makeWeights(s.F, s.KH * s.KW * s.C, -128, 127, rng);
        const int16_t zeroPoints[3] = {0, -32768, 32767};
        Seen seen = {0, 0};
        for (unsigned round = 0; round < 24; ++round)
        {
            const Rq rq = {1 << 30, 16, 0, -32768, static_cast<int16_t>((round < 12) ? 32767 : 12000)};
            const std::vector<int32_t> bias = makeBiases(s.F, round);
            const std::vector<int16_t> x = makeInput(s.H * s.W * s.C, round, rng);
            const Layer layer = {w.data(), bias.data(), zeroPoints[round % 3], rq};
            std::vector<int16_t> got(outputs);
            layer.forward(x.data(), got.data());
            BOOST_TEST((got == naive(s, x, w, bias, zeroPoints[round % 3], std::vector<Rq>(s.F, rq), seen)));
        }
        BOOST_TEST(seen.fit > 0u);
        BOOST_TEST(seen.limited > 0u);
    }

    template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t S,
             std::size_t F, std::size_t P>
    void conv(int seed)
    {
        const Shape s = {H, W, C, KH, KW, S, S, F, P, P, P, P, 1, 1};
        perFilter<tinymind::QConv2DPerChannel<int16_t, int8_t, int32_t, int16_t,
                                              H, W, C, KH, KW, S, S, F, P, P, P, P> >(s, seed);
        typedef tinymind::QConv2D<int16_t, int8_t, int32_t, int16_t, H, W, C, KH, KW, S, S, F, P, P, P, P> Tensor;
        perTensor<Tensor>(s, Tensor::OutputSize, seed + 1);
    }

    template<std::size_t H, std::size_t W, std::size_t C, std::size_t F>
    void pointwise(int seed)
    {
        const Shape s = {H, W, C, 1, 1, 1, 1, F, 0, 0, 0, 0, 1, 1};
        perFilter<tinymind::QPointwiseConv2DPerChannel<int16_t, int8_t, int32_t, int16_t, H, W, C, F> >(s, seed);
        typedef tinymind::QPointwiseConv2D<int16_t, int8_t, int32_t, int16_t, H, W, C, F> Tensor;
        perTensor<Tensor>(s, Tensor::OutputSize, seed + 1);
    }

    template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t S,
             std::size_t PH, std::size_t PW>
    void depthwise(int seed)
    {
        const Shape s = {H, W, C, KH, KW, S, S, C, PH, PH, PW, PW, 1, C};
        perFilter<tinymind::QDepthwiseConv2D<int16_t, int8_t, int32_t, int16_t,
                                             H, W, C, KH, KW, S, S, PH, PH, PW, PW> >(s, seed);
    }
}

BOOST_AUTO_TEST_CASE(qsum16x8_dense)
{
    const qsum16x8_test::Shape s = {1, 1, 600, 1, 1, 1, 1, 7, 0, 0, 0, 0, 1, 1};
    typedef tinymind::QDense<int16_t, int8_t, int32_t, int16_t, 600, 7> Layer;
    qsum16x8_test::perTensor<Layer>(s, 7, 1);
}

BOOST_AUTO_TEST_CASE(qsum16x8_dense_at_the_limit)
{
    // 516 full-scale products and a bias that brings the sum to one below
    // INT32_MAX, to it, and to one past it, which TensorFlow Lite Micro wraps.
    typedef tinymind::QDense<int16_t, int8_t, int32_t, int16_t, 516, 1> Layer;
    const std::vector<int8_t> w(516, 127);
    const std::vector<int16_t> x(516, 32767);
    const int32_t spare = static_cast<int32_t>(INT32_MAX - static_cast<int64_t>(516) * 127 * 32767);
    const qsum16x8_test::Rq rq = {1 << 30, 16, 0, -32768, 32767};
    BOOST_TEST_REQUIRE(spare > 0);
    for (int32_t extra = -1; extra <= 1; ++extra)
    {
        const int32_t bias = spare + extra;
        const Layer layer = {w.data(), &bias, 0, rq};
        int16_t y = 0;
        layer.forward(x.data(), &y);
        BOOST_TEST(y == 16384);
    }
}

BOOST_AUTO_TEST_CASE(qsum16x8_conv)
{
    qsum16x8_test::conv<5, 6, 2, 3, 3, 1, 5, 0>(10);   // short windows, gathered
    qsum16x8_test::conv<7, 7, 3, 3, 3, 2, 4, 1>(20);   // padded, strided
    qsum16x8_test::conv<6, 6, 40, 4, 4, 1, 5, 1>(30);  // 640 taps, filter pairs, odd width and count
    qsum16x8_test::conv<5, 7, 40, 4, 4, 1, 4, 0>(40);  // the same, even
}

BOOST_AUTO_TEST_CASE(qsum16x8_pointwise)
{
    qsum16x8_test::pointwise<1, 1, 600, 5>(50);
    qsum16x8_test::pointwise<3, 3, 8, 5>(60);
    qsum16x8_test::pointwise<3, 3, 600, 5>(70);
    qsum16x8_test::pointwise<2, 2, 600, 4>(80);
}

BOOST_AUTO_TEST_CASE(qsum16x8_depthwise)
{
    qsum16x8_test::depthwise<7, 7, 5, 3, 3, 1, 0, 0>(90);
    qsum16x8_test::depthwise<7, 7, 5, 3, 3, 1, 1, 1>(100);
    qsum16x8_test::depthwise<7, 7, 5, 3, 3, 2, 1, 1>(110);
    qsum16x8_test::depthwise<3, 3, 5, 3, 3, 1, 0, 0>(120);
    qsum16x8_test::depthwise<64, 2, 4, 43, 1, 1, 21, 0>(130); // along the lines
    qsum16x8_test::depthwise<2, 64, 4, 1, 43, 1, 0, 21>(140);
    qsum16x8_test::depthwise<26, 24, 4, 25, 23, 1, 0, 0>(150); // 575 taps, summed in int64
    qsum16x8_test::depthwise<25, 23, 4, 25, 23, 1, 0, 0>(160);
    qsum16x8_test::depthwise<26, 24, 4, 25, 23, 1, 2, 2>(170);
    qsum16x8_test::depthwise<26, 24, 4, 25, 23, 2, 2, 2>(180);
}

BOOST_AUTO_TEST_CASE(qsum16x8_general_and_transposed_conv)
{
    typedef tinymind::QConv2DGeneral<int16_t, int32_t, int16_t,
                                     9, 9, 40, 4, 4, 1, 1, 4, 1, 1, 1, 1, 2, 2, 1> Dilated;
    const qsum16x8_test::Shape dilated = {9, 9, 40, 4, 4, 1, 1, 4, 1, 1, 1, 1, 2, 1};
    qsum16x8_test::perFilter<Dilated>(dilated, 190);
    typedef tinymind::QConv2DGeneral<int16_t, int32_t, int16_t,
                                     5, 5, 80, 4, 4, 1, 1, 4, 0, 0, 0, 0, 1, 1, 2> Grouped;
    const qsum16x8_test::Shape grouped = {5, 5, 80, 4, 4, 1, 1, 4, 0, 0, 0, 0, 1, 2};
    qsum16x8_test::perFilter<Grouped>(grouped, 200);

    // A 1x1 input under a 1x1 kernel: a transposed convolution is a dense layer.
    typedef tinymind::QConvTranspose2D<int16_t, int32_t, int16_t, 1, 1, 600, 1, 1, 1, 1, 5, 0, 0, 1, 1>
        Transposed;
    const qsum16x8_test::Shape dense = {1, 1, 600, 1, 1, 1, 1, 5, 0, 0, 0, 0, 1, 1};
    qsum16x8_test::perFilter<Transposed>(dense, 210);
}

BOOST_AUTO_TEST_CASE(qsum16x8_int4_weights)
{
    // An int4 weight takes 16 times as many products. 9,001 also passes the
    // 4,096 a block of dotInt4 sums in int32.
    std::mt19937 rng(220);
    const qsum16x8_test::Shape dense = {1, 1, 9001, 1, 1, 1, 1, 5, 0, 0, 0, 0, 1, 1};
    const std::vector<int8_t> w = qsum16x8_test::makeWeights(5, 9001, -8, 7, rng);
    std::vector<uint8_t> packed(w.size() / 2 + 1);
    tinymind::packInt4(w.data(), w.size(), packed.data());
    tinymind::QDenseInt4<int16_t, int32_t, int16_t, 9001, 5> layer;
    layer.weights = packed.data();
    qsum16x8_test::run(layer, dense, w, false, 5, rng);

    const qsum16x8_test::Shape s = {5, 5, 600, 4, 4, 1, 1, 3, 0, 0, 0, 0, 1, 1};
    const std::vector<int8_t> cw = qsum16x8_test::makeWeights(3, 9600, -8, 7, rng);
    std::vector<uint8_t> cpacked(cw.size() / 2 + 1);
    tinymind::packInt4(cw.data(), cw.size(), cpacked.data());
    tinymind::QConv2DInt4<int16_t, int32_t, int16_t, 5, 5, 600, 4, 4, 1, 1, 3> conv;
    conv.weights = cpacked.data();
    qsum16x8_test::run(conv, s, cw, false, 12, rng);
}

BOOST_AUTO_TEST_CASE(qsum16x8_palettized_weights)
{
    // Weights of -128 and 127 from a one-bit palette.
    std::mt19937 rng(230);
    const int8_t values[2] = {-128, 127};
    const std::size_t n = 4 * 640;
    std::vector<uint8_t> indices(n);
    std::vector<int8_t> w(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        indices[i] = static_cast<uint8_t>((i / 640 < 2) ? i / 640 : rng() & 1u);
        w[i] = values[indices[i]];
    }
    std::vector<uint8_t> packed(tinymind::palettePackedBytes(n, 1));
    tinymind::packPaletteIndices(indices.data(), n, 1, packed.data());
    const tinymind::PaletteTensor tensor = {packed.data(), values};

    const qsum16x8_test::Shape dense = {1, 1, 640, 1, 1, 1, 1, 4, 0, 0, 0, 0, 1, 1};
    tinymind::QDensePalettized<int16_t, int32_t, int16_t, 640, 4, 1, false> layer;
    layer.weights = tensor;
    qsum16x8_test::run(layer, dense, w, false, 4, rng);

    const qsum16x8_test::Shape s = {5, 5, 40, 4, 4, 1, 1, 4, 0, 0, 0, 0, 1, 1};
    tinymind::QConv2DPalettized<int16_t, int32_t, int16_t, 5, 5, 40, 4, 4, 1, 1, 4, 0, 0, 0, 0, 1, false> conv;
    conv.weights = tensor;
    qsum16x8_test::run(conv, s, w, false, 16, rng);
}
