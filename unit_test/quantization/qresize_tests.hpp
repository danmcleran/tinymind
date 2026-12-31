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

// Tests for QResizeNearest2D and QResizeBilinear2D (cpp/qresize.hpp).
// Included by quantization_unit_test.cpp inside its test suite, after
// <random> and <vector>.

namespace qresize_test
{
    // TFLite's reference_ops::ResizeBilinearInteger, transcribed with its
    // int64 products, for one [H][W][C] map.
    inline std::vector<int8_t> bilinearReference(const std::vector<int8_t>& in, int ih, int iw, int c,
                                                 int oh, int ow, bool align, bool half)
    {
        int32_t hs = ((1 << 10) * ih + oh / 2) / oh;
        int32_t ws = ((1 << 10) * iw + ow / 2) / ow;
        if (align && oh > 1)
        {
            hs = ((1 << 10) * (ih - 1) + (oh - 1) / 2) / (oh - 1);
        }
        if (align && ow > 1)
        {
            ws = ((1 << 10) * (iw - 1) + (ow - 1) / 2) / (ow - 1);
        }
        const auto taps = [half](int32_t v, int32_t scale, int32_t size, int32_t& s, int32_t& lo, int32_t& hi)
        {
            s = half ? v * scale + scale / 2 - (1 << 9) : v * scale;
            lo = std::max<int32_t>(s / (1 << 10), 0);
            hi = std::min<int32_t>((s + (1 << 10) - 1) / (1 << 10), size - 1);
        };
        std::vector<int8_t> out(static_cast<std::size_t>(oh * ow * c));
        for (int y = 0; y < oh; ++y)
        {
            int32_t iy, y0, y1;
            taps(y, hs, ih, iy, y0, y1);
            for (int x = 0; x < ow; ++x)
            {
                int32_t ix, x0, x1;
                taps(x, ws, iw, ix, x0, x1);
                for (int k = 0; k < c; ++k)
                {
                    const auto at = [&](int32_t yy, int32_t xx)
                    {
                        return static_cast<int64_t>(in[static_cast<std::size_t>((yy * iw + xx) * c + k)]);
                    };
                    const int64_t sum = at(y0, x0) * ((1 << 10) - (iy - (1 << 10) * y0)) * ((1 << 10) - (ix - (1 << 10) * x0))
                                      + at(y1, x0) * (iy - (1 << 10) * y0) * ((1 << 10) - (ix - (1 << 10) * x0))
                                      + at(y0, x1) * ((1 << 10) - (iy - (1 << 10) * y0)) * (ix - (1 << 10) * x0)
                                      + at(y1, x1) * (iy - (1 << 10) * y0) * (ix - (1 << 10) * x0);
                    // TFLite Micro's two builds: ties up, or away from zero.
                    const int64_t round = (sum > 0) ? (1 << 19) : -(1 << 19);
                    const int64_t nearest = tinymind::detail::RoundsOnce<tinymind::DefaultRounding>::value
                        ? ((sum + (1 << 19)) >> 20) : ((sum + round) / (1 << 20));
                    out[static_cast<std::size_t>((y * ow + x) * c + k)] = static_cast<int8_t>(nearest);
                }
            }
        }
        return out;
    }

    template<typename Layer>
    void checkBilinear(bool align, bool half, std::mt19937& rng)
    {
        std::uniform_int_distribution<int> dist(-128, 127);
        std::vector<int8_t> in(Layer::InputSize);
        for (int round = 0; round < 8; ++round)
        {
            for (std::size_t i = 0; i < in.size(); ++i)
            {
                // Extremes first, so the largest products are covered.
                in[i] = static_cast<int8_t>(round == 0 ? -128 : (round == 1 ? 127 : dist(rng)));
            }
            std::vector<int8_t> out(Layer::OutputSize);
            const Layer layer = {};
            layer.forward(in.data(), out.data());
            const std::vector<int8_t> want = bilinearReference(
                in, static_cast<int>(Layer::InputHeight), static_cast<int>(Layer::InputWidth),
                static_cast<int>(Layer::Channels), static_cast<int>(Layer::OutputHeight),
                static_cast<int>(Layer::OutputWidth), align, half);
            BOOST_TEST(out == want, boost::test_tools::per_element());
        }
    }
} // namespace qresize_test

BOOST_AUTO_TEST_CASE(qresize_bilinear_matches_tflite)
{
    using tinymind::QResizeBilinear2D;
    std::mt19937 rng(41);
    // Up and down, integer and fractional factors, every flag TFLite allows.
    qresize_test::checkBilinear<QResizeBilinear2D<int8_t, 3, 4, 2, 7, 9>>(false, false, rng);
    qresize_test::checkBilinear<QResizeBilinear2D<int8_t, 3, 4, 2, 7, 9, true, false>>(true, false, rng);
    qresize_test::checkBilinear<QResizeBilinear2D<int8_t, 3, 4, 2, 7, 9, false, true>>(false, true, rng);
    qresize_test::checkBilinear<QResizeBilinear2D<int8_t, 9, 8, 3, 4, 5, false, true>>(false, true, rng);
    qresize_test::checkBilinear<QResizeBilinear2D<int8_t, 5, 1, 1, 1, 6, true, false>>(true, false, rng);
}

BOOST_AUTO_TEST_CASE(qresize_bilinear_clamps_the_lower_tap)
{
    // One row resized to 62: TFLite's lower tap for the last rows is input
    // row 1, past the input. The clamp reads row 0 for both taps, whose
    // weights sum to one, so every output row is the input row.
    typedef tinymind::QResizeBilinear2D<int8_t, 1, 2, 3, 62, 2> Layer;
    const int8_t in[6] = {-128, 127, 5, 64, -7, 0};
    int8_t out[62 * 2 * 3];
    const Layer layer = {};
    layer.forward(in, out);
    for (std::size_t y = 0; y < 62; ++y)
    {
        for (std::size_t i = 0; i < 6; ++i)
        {
            BOOST_TEST(out[y * 6 + i] == in[i]);
        }
    }
}

BOOST_AUTO_TEST_CASE(qresize_nearest_follows_its_tables)
{
    // Rows doubled, columns reversed: the layer copies whatever the tables
    // say, channel by channel.
    typedef tinymind::QResizeNearest2D<int8_t, 2, 3, 2, 4, 3> Layer;
    static const uint16_t rows[4] = {0, 0, 1, 1};
    static const uint16_t columns[3] = {2, 1, 0};
    const Layer layer = {rows, columns};
    int8_t in[12];
    for (int i = 0; i < 12; ++i)
    {
        in[i] = static_cast<int8_t>(i * 10 - 60);
    }
    int8_t out[24];
    layer.forward(in, out);
    for (std::size_t y = 0; y < 4; ++y)
    {
        for (std::size_t x = 0; x < 3; ++x)
        {
            for (std::size_t k = 0; k < 2; ++k)
            {
                BOOST_TEST(out[(y * 3 + x) * 2 + k] == in[(rows[y] * 3u + columns[x]) * 2u + k]);
            }
        }
    }
    const std::size_t outputSize = Layer::OutputSize;
    BOOST_TEST(outputSize == 24u);
}
