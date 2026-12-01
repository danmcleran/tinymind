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

// buildQGeluLUT against the tables TensorFlow Lite's int8 GELU kernel builds
// (gen_qgelu_golden.py; TFLite Micro has no GELU kernel), exact and with the
// tanh approximation. Some cases are ones where a table built with the cubic
// term fused into one multiply-add, or with GELU in double, differs from
// TensorFlow Lite's. Included from quantization_unit_test.cpp, which supplies
// Boost.Test and <cstring>.

#include "qgelu_golden.hpp"

namespace qgelu_test
{
    float floatOf(uint32_t bits)
    {
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
}

BOOST_AUTO_TEST_CASE(qgelu_lut_matches_tflite_golden)
{
    std::size_t separating[2] = {0, 0};
    for (std::size_t c = 0; c < qgelu_golden::kCaseCount; ++c)
    {
        const qgelu_golden::Case& g = qgelu_golden::kCases[c];
        int8_t lut[tinymind::kQActivationLUTSize];
        tinymind::buildQGeluLUT(qgelu_test::floatOf(g.inputScaleBits), g.inputZeroPoint,
                                qgelu_test::floatOf(g.outputScaleBits), g.outputZeroPoint, g.approximate, lut);
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < tinymind::kQActivationLUTSize; ++i)
        {
            mismatches += (lut[i] != g.table[i]) ? 1u : 0u;
        }
        BOOST_TEST_INFO("case " << c << (g.approximate ? " (approximate)" : " (exact)"));
        BOOST_TEST(mismatches == 0u);
        if (g.separatesVariant)
        {
            ++separating[g.approximate ? 1 : 0];
        }
    }
    // Both forms carry cases that a fused or a double evaluation gets wrong.
    BOOST_TEST(separating[0] > 0u);
    BOOST_TEST(separating[1] > 0u);
}

BOOST_AUTO_TEST_CASE(qgelu_lut_shape)
{
    // Input grid 1/16 from -8 to about 8, output 1/16 with zero point -125:
    // GELU(0) = 0 sits on the zero point, the negative lobe bottoms out
    // near -0.17 (-3 steps, the bottom of int8), and large inputs pass
    // through unchanged.
    int8_t lut[tinymind::kQActivationLUTSize];
    for (int form = 0; form < 2; ++form)
    {
        tinymind::buildQGeluLUT(1.0f / 16.0f, 0, 1.0f / 16.0f, -125, form == 1, lut);
        BOOST_TEST(lut[128] == -125);                                  // input 0
        BOOST_TEST(lut[128 + 127] == 2);                               // 7.94 stays 127 steps up
        BOOST_TEST(lut[128 - 128] == -125);                            // GELU(-8) rounds to 0
        int lowest = 127;
        for (std::size_t i = 0; i < tinymind::kQActivationLUTSize; ++i)
        {
            lowest = (lut[i] < lowest) ? lut[i] : lowest;
        }
        BOOST_TEST(lowest == -128);                                    // -0.17 / (1/16) = -2.7 -> -3
    }
}
