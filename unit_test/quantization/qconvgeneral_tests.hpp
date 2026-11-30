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


// Tests for QConv2DGeneral (cpp/qconvgeneral.hpp). Included by
// quantization_unit_test.cpp inside its test suite, after <algorithm>,
// <random> and <vector>.

namespace qconvgeneral_test
{
    // TFLite Micro's reference int8 CONV_2D (reference_integer_ops::
    // ConvPerChannel) with groups and dilation, signed window origins.
    void reference(const std::vector<int8_t>& x, int H, int W, int C, const std::vector<int8_t>& w, int F, int KH,
                   int KW, int SH, int SW, int PT, int PL, int DH, int DW, int G, int OH, int OW,
                   const std::vector<int32_t>& bias, int zp,
                   const std::vector<tinymind::Requantizer<int32_t, int8_t> >& rqs, std::vector<int8_t>& y)
    {
        const int cg = C / G;
        const int fg = F / G;
        y.assign(static_cast<std::size_t>(OH * OW * F), 0);
        for (int oy = 0; oy < OH; ++oy)
        {
            for (int ox = 0; ox < OW; ++ox)
            {
                for (int f = 0; f < F; ++f)
                {
                    const int g = f / fg;
                    int32_t acc = 0;
                    for (int ky = 0; ky < KH; ++ky)
                    {
                        const int iy = oy * SH - PT + DH * ky;
                        for (int kx = 0; kx < KW; ++kx)
                        {
                            const int ix = ox * SW - PL + DW * kx;
                            if (iy < 0 || iy >= H || ix < 0 || ix >= W)
                            {
                                continue;
                            }
                            for (int c = 0; c < cg; ++c)
                            {
                                acc += (static_cast<int32_t>(x[static_cast<std::size_t>((iy * W + ix) * C + g * cg + c)]) - zp) *
                                       w[static_cast<std::size_t>(((f * KH + ky) * KW + kx) * cg + c)];
                            }
                        }
                    }
                    y[static_cast<std::size_t>((oy * OW + ox) * F + f)] = rqs[static_cast<std::size_t>(f)].apply(acc + bias[static_cast<std::size_t>(f)]);
                }
            }
        }
    }

    template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
             std::size_t SW, std::size_t F, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR,
             std::size_t DH, std::size_t DW, std::size_t G>
    void check(std::mt19937& rng)
    {
        typedef tinymind::QConv2DGeneral<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR, DH, DW, G>
            Layer;
        std::uniform_int_distribution<int> value(-128, 127);
        std::uniform_int_distribution<int32_t> bias(-30000, 30000);
        std::uniform_int_distribution<int32_t> shift(7, 13);
        std::uniform_int_distribution<int32_t> mult(1 << 29, (1 << 30) + (1 << 29));
        std::vector<int8_t> x(H * W * C);
        std::vector<int8_t> w(Layer::TotalWeights);
        std::vector<int32_t> b(F);
        std::vector<tinymind::Requantizer<int32_t, int8_t> > rqs(F);
        for (int8_t& v : x) { v = static_cast<int8_t>(value(rng)); }
        for (int8_t& v : w) { v = static_cast<int8_t>(value(rng)); }
        for (std::size_t f = 0; f < F; ++f)
        {
            b[f] = bias(rng);
            rqs[f].multiplier = mult(rng);
            rqs[f].shift = shift(rng);
            rqs[f].zero_point = static_cast<int8_t>(value(rng) / 8);
            rqs[f].qmin = -128;
            rqs[f].qmax = 127;
        }
        for (int zp : {-128, 9})
        {
            const Layer layer = {w.data(), b.data(), static_cast<int8_t>(zp), rqs.data()};
            const std::size_t outSize = Layer::OutputSize;
            std::vector<int8_t> got(outSize + 1, 0x55);
            std::vector<int8_t> want;
            layer.forward(x.data(), got.data());
            reference(x, H, W, C, w, F, KH, KW, SH, SW, PT, PL, DH, DW, G, Layer::OutputHeight, Layer::OutputWidth,
                      b, zp, rqs, want);
            BOOST_TEST(std::equal(want.begin(), want.end(), got.begin()),
                       H << "x" << W << "x" << C << " k" << KH << "x" << KW << " d" << DH << "x" << DW << " g" << G);
            BOOST_TEST(got[outSize] == 0x55);
        }
    }
}

BOOST_AUTO_TEST_CASE(qconv_general_matches_tflite_reference)
{
    std::mt19937 rng(81);
    // Dilated (TFLite SAME padding over a dilated 3x3, and VALID), grouped,
    // depthwise with a depth multiplier, dilated and grouped together,
    // strided, and a dilation of 2 by 3.
    qconvgeneral_test::check<9, 9, 4, 3, 3, 1, 1, 6, 2, 2, 2, 2, 2, 2, 1>(rng);
    qconvgeneral_test::check<11, 8, 3, 3, 3, 1, 1, 5, 0, 0, 0, 0, 3, 2, 1>(rng);
    qconvgeneral_test::check<7, 7, 8, 3, 3, 1, 1, 12, 1, 1, 1, 1, 1, 1, 4>(rng);
    qconvgeneral_test::check<6, 5, 4, 3, 3, 2, 1, 8, 1, 1, 1, 1, 1, 1, 4>(rng);   // depth multiplier 2
    qconvgeneral_test::check<10, 9, 6, 3, 2, 2, 2, 9, 2, 2, 1, 1, 2, 2, 3>(rng);
    qconvgeneral_test::check<8, 8, 2, 1, 1, 1, 1, 4, 0, 0, 0, 0, 1, 1, 2>(rng);   // grouped 1x1
}

BOOST_AUTO_TEST_CASE(qconv_general_equals_the_fast_layers)
{
    // Groups = 1, dilation 1: QConv2DPerChannel's results; Groups = C with
    // one filter per channel: QDepthwiseConv2D's ([C][KH][KW] is OHWI with
    // one input channel per filter).
    std::mt19937 rng(82);
    std::uniform_int_distribution<int> value(-128, 127);
    std::vector<int8_t> x(7 * 6 * 4);
    std::vector<int8_t> w(5 * 3 * 3 * 4);
    std::vector<int32_t> b(5, 1234);
    std::vector<tinymind::Requantizer<int32_t, int8_t> > rqs(5, tinymind::Requantizer<int32_t, int8_t>{1518500250, 10, 3, -128, 127});
    for (int8_t& v : x) { v = static_cast<int8_t>(value(rng)); }
    for (int8_t& v : w) { v = static_cast<int8_t>(value(rng)); }
    const tinymind::QConv2DGeneral<int8_t, int32_t, int8_t, 7, 6, 4, 3, 3, 1, 2, 5, 1, 1, 1, 1> general = {
        w.data(), b.data(), -20, rqs.data()};
    tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 7, 6, 4, 3, 3, 1, 2, 5, 1, 1, 1, 1> fast;
    fast.weights = w.data();
    fast.biases = b.data();
    fast.input_zero_point = -20;
    fast.requantizers = rqs.data();
    int8_t got[7 * 3 * 5];
    int8_t want[7 * 3 * 5];
    general.forward(x.data(), got);
    fast.forward(x.data(), want);
    BOOST_TEST(std::equal(want, want + sizeof(want), got));

    std::vector<tinymind::Requantizer<int32_t, int8_t> > rq4(4, rqs[0]);
    const tinymind::QConv2DGeneral<int8_t, int32_t, int8_t, 7, 6, 4, 3, 3, 1, 1, 4, 1, 1, 1, 1, 1, 1, 4> grouped = {
        w.data(), b.data(), -20, rq4.data()};
    const tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 7, 6, 4, 3, 3, 1, 1, 1, 1, 1, 1> dw = {
        w.data(), b.data(), -20, rq4.data()};
    int8_t got4[7 * 6 * 4];
    int8_t want4[7 * 6 * 4];
    grouped.forward(x.data(), got4);
    dw.forward(x.data(), want4);
    BOOST_TEST(std::equal(want4, want4 + sizeof(want4), got4));
}
