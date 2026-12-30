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

// Compile-time checks of the pools (cpp/qpool2d.hpp): the accumulators of
// QAvgPool2D / QGlobalAvgPool2D and the input size of the padded pools. Driven
// by the qpool_static_regressions make target.
//
// Built clean, it instantiates the largest int16_t pools an int32_t
// accumulator holds and larger ones with an int64_t, padded pools over a single
// pixel, and the backward passes (cpp/qtrain.hpp) of the largest window whose
// tap count is an int. Each QPOOL_BAD_* build asks an int32_t for one value too
// many, a padded pool for a map without rows or columns, or a backward pass for
// a window that it cannot serve, and must fail to compile. The results are
// tested in unit_test/quantization/qpool_wide_sum_tests.hpp and
// qpool_padded_tests.hpp.

#define TINYMIND_ENABLE_QUANTIZATION 1

#include "qpool2d.hpp"
#include "qtrain.hpp"

namespace
{
    typedef tinymind::QGlobalAvgPool2D<int16_t, int32_t, 256, 256, 1> LargestGlobal;
    typedef tinymind::QAvgPool2D<int16_t, int32_t, 512, 512, 1, 256, 256> LargestWindow;
    typedef tinymind::QGlobalAvgPool2D<int16_t, int64_t, 1, 65537, 1> WideGlobal;
    typedef tinymind::QAvgPool2D<int16_t, int64_t, 1, 65537, 1, 1, 65537> WideWindow;
    // The window is larger than the input: it sums 256 x 256 values at most.
    typedef tinymind::QAvgPool2D<int16_t, int32_t, 256, 256, 1, 257, 257, 1, 1, 1, 1, 1, 1> PaddedWindow;

    // One pixel is the smallest input: every padded window holds it.
    typedef tinymind::QMaxPool2D<int8_t, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1> SmallestMax;
    typedef tinymind::QAvgPool2D<int8_t, int32_t, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1> SmallestAvg;

    // 2^31 - 1 taps is the most that a backward pass accepts.
    typedef tinymind::QValue<16, 16, true> Delta;
    typedef tinymind::QMaxPoolBackward<Delta, 1, 2147483647, 1, 1, 2147483647, 1, 1, 0, 0, 0, 0> LargestMaxBackward;
    typedef tinymind::QAvgPoolBackward<float, 1, 2147483647, 1, 1, 2147483647, 1, 1, 0, 0, 0, 0> LargestAvgBackward;

#if defined(QPOOL_BAD_GLOBAL)
    typedef tinymind::QGlobalAvgPool2D<int16_t, int32_t, 1, 65537, 1> Bad;
#elif defined(QPOOL_BAD_WINDOW)
    typedef tinymind::QAvgPool2D<int16_t, int32_t, 1, 65537, 1, 1, 65537> Bad;
#elif defined(QPOOL_BAD_PADDED)
    typedef tinymind::QAvgPool2D<int16_t, int32_t, 257, 256, 1, 257, 256, 1, 1, 1, 0, 0, 0> Bad;
#elif defined(QPOOL_BAD_MAX_NO_ROWS)
    // The padding alone is as large as the window, which would hold no tap.
    typedef tinymind::QMaxPool2D<int8_t, 0, 2, 1, 2, 2, 1, 1, 1, 1, 0, 0> Bad;
#elif defined(QPOOL_BAD_MAX_NO_COLUMNS)
    typedef tinymind::QMaxPool2D<int8_t, 2, 0, 1, 2, 2, 1, 1, 0, 0, 1, 1> Bad;
#elif defined(QPOOL_BAD_AVG_NO_ROWS)
    typedef tinymind::QAvgPool2D<int8_t, int32_t, 0, 2, 1, 2, 2, 1, 1, 1, 1, 0, 0> Bad;
#elif defined(QPOOL_BAD_AVG_NO_COLUMNS)
    typedef tinymind::QAvgPool2D<int8_t, int32_t, 2, 0, 1, 2, 2, 1, 1, 0, 0, 1, 1> Bad;
#elif defined(QPOOL_BAD_MAX_BACKWARD)
    typedef tinymind::QMaxPoolBackward<Delta, 65536, 32768, 1, 65536, 32768, 1, 1, 0, 0, 0, 0> Bad;
#elif defined(QPOOL_BAD_AVG_BACKWARD)
    typedef tinymind::QAvgPoolBackward<float, 65536, 32768, 1, 65536, 32768, 1, 1, 0, 0, 0, 0> Bad;
#elif defined(QPOOL_BAD_BACKWARD_PADDING)
    // The first window would lie in the padding and have no taps.
    typedef tinymind::QAvgPoolBackward<float, 4, 4, 1, 2, 2, 2, 2, 2, 0, 0, 0> Bad;
#else
    typedef LargestGlobal Bad;
#endif

    const std::size_t sizes[] = {sizeof(LargestGlobal), sizeof(LargestWindow), sizeof(WideGlobal),
                                 sizeof(WideWindow), sizeof(PaddedWindow), sizeof(SmallestMax),
                                 sizeof(SmallestAvg), sizeof(LargestMaxBackward), sizeof(LargestAvgBackward),
                                 sizeof(Bad)};
}

int main()
{
    return (sizes[0] == sizeof(int16_t) * 2u) ? 0 : 1;
}
