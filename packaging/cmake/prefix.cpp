/**
* Copyright (c) 2027 Dan McLeran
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

// Includes the headers as <tinymind/name.hpp>: one of cpp/, which includes
// others itself, and one of cpp/include/. check_headers.hpp, which CMake
// writes, looks for all of them.

#include <cstdint>
#include <cstdio>

#include <tinymind/qdense.hpp>
#include <tinymind/tinymind_isqrt.hpp>

#include "check_headers.hpp"

int main()
{
    // One output: (100 * 2 + 50 * 4) * 0.5 = 200, limited to 127; then the
    // same with a multiplier of 0.25, which gives 100.
    typedef tinymind::QDense<std::int8_t, std::int8_t, std::int32_t, std::int8_t, 2, 1> Layer;
    static const std::int8_t weights[2] = {2, 4};
    static const std::int32_t biases[1] = {0};
    static const std::int8_t input[2] = {100, 50};
    std::int8_t output[2] = {0, 0};
    for (int i = 0; i < 2; ++i)
    {
        Layer layer = Layer();
        layer.weights = weights;
        layer.biases = biases;
        layer.requantizer.multiplier = 1 << 30;
        layer.requantizer.shift = (i == 0) ? 0 : 1;
        layer.requantizer.qmin = -128;
        layer.requantizer.qmax = 127;
        layer.forward(input, output + i);
    }
    const bool pass = output[0] == 127 && output[1] == 100;
    std::printf("outputs %d and %d: %s\n", output[0], output[1], pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
