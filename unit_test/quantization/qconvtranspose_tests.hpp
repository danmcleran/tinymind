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


// Tests for QConvTranspose2D (cpp/qconvtranspose2d.hpp). Included by
// quantization_unit_test.cpp inside its test suite, after <algorithm>,
// <random> and <vector>.

namespace qconvtranspose_test
{
    // TFLite Micro's reference int8 TRANSPOSE_CONV: scatter every input pixel
    // into an int32 scratch buffer of the whole output, then add the bias and
    // requantize.
    void reference(const std::vector<int8_t>& x, int H, int W, int C, const std::vector<int8_t>& w, int F, int KH,
                   int KW, int SH, int SW, int PT, int PL, int OH, int OW, const std::vector<int32_t>& bias, int zp,
                   const std::vector<tinymind::Requantizer<int32_t, int8_t> >& rqs, std::vector<int8_t>& y)
    {
        std::vector<int32_t> scratch(static_cast<std::size_t>(OH * OW * F), 0);
        for (int iy = 0; iy < H; ++iy)
        {
            for (int ix = 0; ix < W; ++ix)
            {
                for (int c = 0; c < C; ++c)
                {
                    for (int ky = 0; ky < KH; ++ky)
                    {
                        for (int kx = 0; kx < KW; ++kx)
                        {
                            for (int f = 0; f < F; ++f)
                            {
                                const int oy = iy * SH - PT + ky;
                                const int ox = ix * SW - PL + kx;
                                if (oy >= 0 && oy < OH && ox >= 0 && ox < OW)
                                {
                                    scratch[static_cast<std::size_t>((oy * OW + ox) * F + f)] +=
                                        (static_cast<int32_t>(x[static_cast<std::size_t>((iy * W + ix) * C + c)]) - zp) *
                                        w[static_cast<std::size_t>(((f * KH + ky) * KW + kx) * C + c)];
                                }
                            }
                        }
                    }
                }
            }
        }
        y.assign(scratch.size(), 0);
        for (std::size_t i = 0; i < scratch.size(); ++i)
        {
            const std::size_t f = i % static_cast<std::size_t>(F);
            y[i] = rqs[f].apply(scratch[i] + bias[f]);
        }
    }

    template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
             std::size_t SW, std::size_t F, std::size_t PT, std::size_t PL, std::size_t OH, std::size_t OW>
    void check(std::mt19937& rng)
    {
        typedef tinymind::QConvTranspose2D<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PL, OH, OW> Layer;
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
        for (int zp : {-128, 11})
        {
            const Layer layer = {w.data(), b.data(), static_cast<int8_t>(zp), rqs.data()};
            std::vector<int8_t> got(Layer::OutputSize + 1, 0x55);
            std::vector<int8_t> want;
            layer.forward(x.data(), got.data());
            reference(x, H, W, C, w, F, KH, KW, SH, SW, PT, PL, OH, OW, b, zp, rqs, want);
            BOOST_TEST(std::equal(want.begin(), want.end(), got.begin()),
                       H << "x" << W << "x" << C << " k" << KH << "x" << KW << " s" << SH << "x" << SW);
            BOOST_TEST(got[Layer::OutputSize] == 0x55);
        }
    }
}

BOOST_AUTO_TEST_CASE(qconv_transpose_matches_tflite_reference)
{
    std::mt19937 rng(91);
    // 2x upsampling with a 3x3 kernel (TFLite SAME: pad 1, output 2H x 2W)
    // and a 2x2 kernel (no overlap), VALID (output (H - 1) * S + K), a 4x4
    // kernel at stride 2 with pad 1, unequal strides, an output extended by
    // ONNX's output_padding, and stride 1.
    qconvtranspose_test::check<4, 5, 3, 3, 3, 2, 2, 6, 1, 1, 8, 10>(rng);
    qconvtranspose_test::check<3, 4, 2, 2, 2, 2, 2, 5, 0, 0, 6, 8>(rng);
    qconvtranspose_test::check<3, 3, 4, 3, 3, 2, 2, 4, 0, 0, 7, 7>(rng);
    qconvtranspose_test::check<5, 4, 3, 4, 4, 2, 2, 3, 1, 1, 10, 8>(rng);
    qconvtranspose_test::check<3, 6, 2, 3, 2, 3, 1, 4, 1, 0, 8, 7>(rng);
    qconvtranspose_test::check<4, 4, 2, 3, 3, 2, 2, 2, 1, 1, 8, 8>(rng);
    qconvtranspose_test::check<5, 5, 3, 3, 3, 1, 1, 4, 1, 1, 5, 5>(rng);
}
