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

// Tests for cpp/qfomo.hpp, centroid detection from a per-cell class map.
// That the decoder equals its Python mirror on real model outputs is checked
// by apps/import_tflite/test_import_tflite.py. Included by
// quantization_unit_test.cpp inside its test suite.

namespace qfomo_test
{
    // A 4 x 5 grid of three classes (background, A, B), every score -128.
    typedef ::tinymind::QFomoDecoder<4, 5, 3, 3> Grid;

    struct Map
    {
        int8_t s[Grid::Cells * Grid::Classes];

        Map()
        {
            for (std::size_t i = 0; i < sizeof(s); ++i)
            {
                s[i] = -128;
            }
        }

        void set(std::size_t r, std::size_t c, std::size_t cls, int score)
        {
            s[(r * Grid::GridWidth + c) * Grid::Classes + cls] = static_cast<int8_t>(score);
        }
    };
}

BOOST_AUTO_TEST_CASE(qfomo_groups_and_weighted_centroids)
{
    using namespace qfomo_test;
    Map m;
    // Group A: (0,0) 100, (0,1) 0, (1,1) 50, 4-connected.
    m.set(0, 0, 1, 100);
    m.set(0, 1, 1, 0);
    m.set(1, 1, 1, 50);
    // A single cell of class B at (3,4); a cell below the threshold at (3,0).
    m.set(3, 4, 2, 120);
    m.set(3, 0, 2, -1);
    const Grid d = {0, 1, false};
    Grid::Workspace ws;
    ::tinymind::QFomoDetection out[Grid::MaxDetections];
    const std::size_t n = d.decode(m.s, out, ws);
    BOOST_TEST(n == 2u);
    // Strongest first: B (120), then A (100).
    BOOST_TEST(out[0].classIndex == 2u);
    BOOST_TEST(out[0].score == 120);
    BOOST_TEST(out[0].cells == 1u);
    BOOST_TEST(out[0].y == 3u * 256u + 128u);
    BOOST_TEST(out[0].x == 4u * 256u + 128u);
    BOOST_TEST(out[1].classIndex == 1u);
    BOOST_TEST(out[1].score == 100);
    BOOST_TEST(out[1].cells == 3u);
    // Weights 228, 128, 178: y = 128 (228 + 128 + 3 x 178) / 534, x likewise.
    BOOST_TEST(out[1].y == static_cast<uint16_t>((890u * 128u + 267u) / 534u));
    BOOST_TEST(out[1].x == static_cast<uint16_t>((1146u * 128u + 267u) / 534u));
    // The threshold is inclusive.
    const Grid low = {-1, 1, false};
    BOOST_TEST(low.decode(m.s, out, ws) == 3u);
    BOOST_TEST(::tinymind::qFomoToPixels(out[0].x, 8u) == 36u);  // column 4.5 at 8 pixels a cell
}

BOOST_AUTO_TEST_CASE(qfomo_connectivity_classes_and_minimum_size)
{
    using namespace qfomo_test;
    Map m;
    // Two diagonal cells of A, and an A cell next to a B cell.
    m.set(0, 0, 1, 10);
    m.set(1, 1, 1, 10);
    m.set(3, 2, 1, 10);
    m.set(3, 3, 2, 10);
    Grid::Workspace ws;
    ::tinymind::QFomoDetection out[Grid::MaxDetections];
    const Grid four = {0, 1, false};
    BOOST_TEST(four.decode(m.s, out, ws) == 3u);  // capped at MaxDetections: four groups
    const Grid eight = {0, 1, true};
    BOOST_TEST(eight.decode(m.s, out, ws) == 3u);  // the diagonal pair joins; B stays apart
    std::size_t pairs = 0;
    for (std::size_t k = 0; k < 3u; ++k)
    {
        pairs += (out[k].cells == 2u) ? 1u : 0u;
    }
    BOOST_TEST(pairs == 1u);
    const Grid big = {0, 2, true};
    BOOST_TEST(big.decode(m.s, out, ws) == 1u);
    BOOST_TEST(out[0].cells == 2u);
    BOOST_TEST(out[0].y == 256u);  // between rows 0 and 1
    BOOST_TEST(out[0].x == 256u);

    // A cell's class is its best foreground score; ties go to the lower class.
    Map t;
    t.set(2, 2, 1, 40);
    t.set(2, 2, 2, 40);
    BOOST_TEST(four.decode(t.s, out, ws) == 1u);
    BOOST_TEST(out[0].classIndex == 1u);
    // The background's score plays no part.
    t.set(2, 2, 0, 127);
    BOOST_TEST(four.decode(t.s, out, ws) == 1u);
}

BOOST_AUTO_TEST_CASE(qfomo_keeps_the_strongest_detections)
{
    using namespace qfomo_test;
    Map m;
    // Five separate single cells, scores in raster order 10, 50, 30, 50, 90.
    const int scores[5] = {10, 50, 30, 50, 90};
    for (std::size_t k = 0; k < 5u; ++k)
    {
        m.set(2u * (k / 3u), 2u * (k % 3u), 1, scores[k]);
    }
    const Grid d = {0, 1, false};
    Grid::Workspace ws;
    ::tinymind::QFomoDetection out[Grid::MaxDetections];
    BOOST_TEST(d.decode(m.s, out, ws) == 3u);
    BOOST_TEST(out[0].score == 90);
    // Equal scores keep raster order: (0,2) before (2,0).
    BOOST_TEST(out[1].score == 50);
    BOOST_TEST(out[1].x == 2u * 256u + 128u);
    BOOST_TEST(out[2].score == 50);
    BOOST_TEST(out[2].y == 2u * 256u + 128u);

    // At a threshold of -128 every cell is foreground and every weight may
    // be 0: the whole grid is one group with the plain mean as its centroid.
    Map flat;
    const Grid all = {-128, 1, false};
    BOOST_TEST(all.decode(flat.s, out, ws) == 1u);
    BOOST_TEST(out[0].cells == Grid::Cells);
    BOOST_TEST(out[0].y == 2u * 256u);
    BOOST_TEST(out[0].x == static_cast<uint16_t>(5u * 256u / 2u));
}

// Cells too large for the 32-bit product, which wrapped; past UINT32_MAX there
// is nothing larger to return.
BOOST_AUTO_TEST_CASE(qfomo_to_pixels_large_cells)
{
    BOOST_TEST(::tinymind::qFomoToPixels(65535u, 70000u) == 17919727u);
    BOOST_TEST(::tinymind::qFomoToPixels(65535u, 65537u) == 16777216u);
    BOOST_TEST(::tinymind::qFomoToPixels(256u, UINT32_MAX) == UINT32_MAX);
    BOOST_TEST(::tinymind::qFomoToPixels(65535u, UINT32_MAX) == UINT32_MAX);
    BOOST_TEST(::tinymind::qFomoToPixels(0u, UINT32_MAX) == 0u);
}
