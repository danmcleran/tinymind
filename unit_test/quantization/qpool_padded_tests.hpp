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

// Tests for the padded forms of QMaxPool2D and QAvgPool2D (cpp/qpool2d.hpp).
// Included by quantization_unit_test.cpp inside its test suite, after
// <algorithm>, <random> and <vector>.

namespace qpool_padded_test
{
    // TFLite Micro's reference int8 MaxPool / AveragePool loops, with signed
    // window origins (reference_integer_ops::MaxPool / AveragePool).
    template<bool Average>
    void reference(const std::vector<int8_t>& x, int H, int W, int C, int KH, int KW, int SH, int SW, int PT,
                   int PL, int OH, int OW, int qmin, int qmax, std::vector<int8_t>& y)
    {
        y.assign(static_cast<std::size_t>(OH * OW * C), 0);
        for (int oy = 0; oy < OH; ++oy)
        {
            for (int ox = 0; ox < OW; ++ox)
            {
                for (int c = 0; c < C; ++c)
                {
                    const int x0 = ox * SW - PL;
                    const int y0 = oy * SH - PT;
                    const int fx0 = std::max(0, -x0);
                    const int fx1 = std::min(KW, W - x0);
                    const int fy0 = std::max(0, -y0);
                    const int fy1 = std::min(KH, H - y0);
                    int acc = Average ? 0 : -128;
                    int count = 0;
                    for (int fy = fy0; fy < fy1; ++fy)
                    {
                        for (int fx = fx0; fx < fx1; ++fx)
                        {
                            const int v = x[static_cast<std::size_t>(((y0 + fy) * W + (x0 + fx)) * C + c)];
                            acc = Average ? acc + v : std::max(acc, v);
                            ++count;
                        }
                    }
                    if (Average)
                    {
                        acc = acc > 0 ? (acc + count / 2) / count : (acc - count / 2) / count;
                    }
                    acc = std::max(acc, qmin);
                    acc = std::min(acc, qmax);
                    y[static_cast<std::size_t>((oy * OW + ox) * C + c)] = static_cast<int8_t>(acc);
                }
            }
        }
    }

    template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
             std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    void check(std::mt19937& rng)
    {
        typedef tinymind::QMaxPool2D<int8_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR> Max;
        typedef tinymind::QAvgPool2D<int8_t, int32_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR> Avg;
        const std::size_t outSize = Max::OutputSize;
        const std::size_t avgSize = Avg::OutputSize;
        BOOST_TEST(outSize == avgSize);
        const int OH = static_cast<int>(Max::OutputHeight);
        const int OW = static_cast<int>(Max::OutputWidth);
        std::uniform_int_distribution<int> value(-128, 127);
        for (int trial = 0; trial < 6; ++trial)
        {
            std::vector<int8_t> x(H * W * C);
            for (int8_t& v : x)
            {
                v = static_cast<int8_t>(value(rng));
            }
            if (trial == 0)
            {
                std::fill(x.begin(), x.end(), static_cast<int8_t>(-128)); // every tap the minimum
            }
            const int qmin = (trial == 3) ? -20 : -128;
            const int qmax = (trial == 3) ? 50 : 127;
            std::vector<int8_t> want;
            std::vector<int8_t> got(outSize + 1, 0x55);
            const Max maxPool = {};
            maxPool.forward(x.data(), got.data());
            reference<false>(x, H, W, C, KH, KW, SH, SW, PT, PL, OH, OW, -128, 127, want);
            BOOST_TEST(std::equal(want.begin(), want.end(), got.begin()), "max " << H << "x" << W << " k" << KH);
            BOOST_TEST(got[outSize] == 0x55);
            const Avg avgPool = {static_cast<int8_t>(qmin), static_cast<int8_t>(qmax)};
            avgPool.forward(x.data(), got.data());
            reference<true>(x, H, W, C, KH, KW, SH, SW, PT, PL, OH, OW, qmin, qmax, want);
            BOOST_TEST(std::equal(want.begin(), want.end(), got.begin()), "avg " << H << "x" << W << " k" << KH);
            BOOST_TEST(got[outSize] == 0x55);
        }
    }
}

BOOST_AUTO_TEST_CASE(qpool_padded_matches_tflite_reference)
{
    std::mt19937 rng(61);
    // TFLite SAME pooling shapes (pad_before = total / 2, the extra row or
    // column after), ResNet's 3x3 / 2 stem pool, ONNX-style asymmetric pads,
    // and an unpadded layer, which must keep its old results.
    qpool_padded_test::check<7, 7, 3, 3, 3, 2, 2, 1, 1, 1, 1>(rng);
    qpool_padded_test::check<8, 8, 4, 3, 3, 2, 2, 0, 1, 0, 1>(rng);
    qpool_padded_test::check<5, 6, 2, 2, 2, 2, 2, 0, 1, 0, 0>(rng);
    qpool_padded_test::check<6, 5, 3, 3, 3, 1, 1, 1, 1, 1, 1>(rng);
    qpool_padded_test::check<4, 9, 1, 2, 3, 1, 2, 1, 0, 2, 1>(rng);
    qpool_padded_test::check<6, 6, 2, 2, 2, 2, 2, 0, 0, 0, 0>(rng);
    // One output row and column, every tap but one padding.
    qpool_padded_test::check<1, 1, 5, 2, 2, 1, 1, 1, 0, 1, 0>(rng);
    // The smallest input, one pixel, padded on every side.
    qpool_padded_test::check<1, 1, 3, 2, 2, 1, 1, 1, 1, 1, 1>(rng);
}
