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

// buildQEluLUT against the tables TensorFlow Lite Micro computes for DEQUANTIZE
// -> ELU -> QUANTIZE (gen_qelu_golden.py). Some cases are ones where a table
// built with the reciprocal of the output scale, or with exp(x) - 1 in float,
// differs from TFLite Micro's. Included from quantization_unit_test.cpp, which
// supplies Boost.Test and <cstring>.

#include "qelu_golden.hpp"

namespace qelu_test
{
    float floatOf(uint32_t bits)
    {
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
}

BOOST_AUTO_TEST_CASE(qelu_lut_matches_tflm_golden)
{
    for (std::size_t c = 0; c < qelu_golden::kCaseCount; ++c)
    {
        const qelu_golden::Case& g = qelu_golden::kCases[c];
        int8_t lut[tinymind::kQActivationLUTSize];
        tinymind::buildQEluLUT(qelu_test::floatOf(g.inputScaleBits), g.inputZeroPoint,
                               qelu_test::floatOf(g.outputScaleBits), g.outputZeroPoint, 1.0f, lut);
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < tinymind::kQActivationLUTSize; ++i)
        {
            mismatches += (lut[i] != g.table[i]) ? 1u : 0u;
        }
        BOOST_TEST_INFO("case " << c);
        BOOST_TEST(mismatches == 0u);
    }
}

BOOST_AUTO_TEST_CASE(qelu_lut_shape_and_alpha)
{
    // Input grid 1/16 from -8 to about 8, output 1/16 with zero point -96:
    // inputs at and above zero pass through until int8 saturates, and the
    // negative side falls to -alpha.
    int8_t lut[tinymind::kQActivationLUTSize];
    const float alphas[3] = {0.5f, 1.0f, 1.5f};
    for (int a = 0; a < 3; ++a)
    {
        tinymind::buildQEluLUT(1.0f / 16.0f, 0, 1.0f / 16.0f, -96, alphas[a], lut);
        for (int x = 0; x < 128; ++x)
        {
            BOOST_TEST(lut[128 + x] == -96 + x);
        }
        // -alpha, 8, 16 and 24 steps below zero, to within the e^-8 left.
        BOOST_TEST(lut[0] == -96 - 8 * (a + 1));
        // -1 in: alpha * (1 / e - 1) = -0.632 alpha, in steps of 1/16.
        BOOST_TEST(lut[128 - 16] == -96 + static_cast<int>(std::lround(16.0 * alphas[a] * std::expm1(-1.0))));
        for (int i = 1; i < 256; ++i)
        {
            BOOST_TEST(lut[i] >= lut[i - 1]);
        }
    }

    // A coarse input grid on a fine output grid saturates at both ends.
    tinymind::buildQEluLUT(0.5f, 0, 1.0f / 512.0f, 0, 1.0f, lut);
    BOOST_TEST(lut[0] == -128);
    BOOST_TEST(lut[128] == 0);
    BOOST_TEST(lut[255] == 127);
}
