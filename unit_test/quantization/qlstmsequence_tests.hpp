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


// Tests for QLSTMSequence (cpp/qlstmsequence.hpp). Included by
// quantization_unit_test.cpp inside its test suite. The expected values come
// from the TFLite importer's Python mirror of TensorFlow Lite Micro's integer
// LSTM (apps/import_tflite), which matches TFLM bit for bit; the importer's
// own tests compare generated models against TFLM directly.

namespace qlstmsequence_test
{
    static const int8_t kWx[] = {
        44, 78, -122, 79, -8, 4, 33, -55, 122, -114, -57, -30, 18, -23, -94, -116, -127, -115, -90, 127, -79, 39,
        64, -68, -56, -17, -60, 121, -82, 101, 76, 88, -98, -27, 33, -2, 42, 45, 42, -112, 117, 14, 103, -58, -35,
        97, -80, -111};
    static const int8_t kWh[] = {
        -32, 46, -96, 94, -41, -70, 11, 101, 98, 95, -49, -123, 71, 53, 69, -127, -118, 1, -42, -16, 110, -76, 7,
        -45, -52, 78, -88, -47, -97, -89, -56, 51, 20, -13, -84, 76, 76, -67, -112, -46, -90, 76, 5, 2, -53, 2, 119,
        -67, 68, -124, -47, 110, 95, -106, 87, 88, -12, -34, 122, 115, 45, -26, -74, 111};
    static const int32_t kB[] = {
        -1388, 336, 1047, -1560, -1110, 1448, -1816, 1046, 2667, 1105, 877, -218, 2807, -1669, -865, 845};
    static const int8_t kX[] = {
        39, -101, -87, 49, 87, 34, 110, -32, -44, 76, -118, -79, -79, -29, -88, 76, 88, -31};
    static const int8_t kOut[] = {
        -3, -3, -3, -101, -99, 94, -3, -3, -64, -3, 86, -98, -3, -3, 62, -120, -3, 120, -3, -89, -4, -3, 98, -68};
    static const int8_t kOutClipped[] = {
        -3, -3, -3, -40, -39, 33, -3, -3, 33, -3, 34, -39, -3, -3, 34, -39, -3, 33, -3, 33, -40, -7, 34, 34};
    static const int16_t kCell[] = {
        -17, -1592, 2226, -1149};
    static const int16_t kCellClipped[] = {
        -600, -600, 600, 600};

    // Three inputs, four hidden units, six steps; input zero point 5, hidden
    // zero point -3, cell scale 2^-11 (so the cell's tanh multiplier is
    // 3 << 1), and gate rescales large enough that a gate's input half or
    // recurrent half overflows int16 on its own: clamping each half before
    // the sum, as TFLite Micro does, changes 12 of the 24 outputs.
    typedef tinymind::QLSTMSequence<int8_t, 3, 4, 6> Layer;

    inline Layer makeLayer(const int32_t clip)
    {
        const Layer layer = {kWx, kWh, kB, 5, -3,
            {1649267456, 1924145408, 1099511680, 1236950656}, {-4, -4, -5, -5},
            {1715238144, 1509409536, 1303580928, 1097752448}, {-1, -1, -1, -1},
            1073741824, 14, 1073741824, 18, 6, 0, 1075462564, 22, clip};
        return layer;
    }
}

BOOST_AUTO_TEST_CASE(qlstm_sequence_matches_tflite)
{
    using namespace qlstmsequence_test;
    for (int clipped = 0; clipped < 2; ++clipped)
    {
        const Layer layer = makeLayer(clipped ? 600 : 0);
        const int8_t* want = clipped ? kOutClipped : kOut;
        const int16_t* want_cell = clipped ? kCellClipped : kCell;

        int8_t out[24];
        layer.forward(kX, out);
        for (std::size_t i = 0; i < 24; ++i)
        {
            BOOST_TEST(static_cast<int>(out[i]) == static_cast<int>(want[i]));
        }

        // step() from reset() is forward(), and leaves the final cell state.
        int8_t hidden[4];
        int16_t cell[4];
        layer.reset(hidden, cell);
        for (std::size_t h = 0; h < 4; ++h)
        {
            BOOST_TEST(static_cast<int>(hidden[h]) == -3);
            BOOST_TEST(static_cast<int>(cell[h]) == 0);
        }
        for (std::size_t t = 0; t < 6; ++t)
        {
            layer.step(kX + 3 * t, hidden, cell);
            for (std::size_t h = 0; h < 4; ++h)
            {
                BOOST_TEST(static_cast<int>(hidden[h]) == static_cast<int>(want[4 * t + h]));
            }
        }
        for (std::size_t h = 0; h < 4; ++h)
        {
            BOOST_TEST(static_cast<int>(cell[h]) == static_cast<int>(want_cell[h]));
            if (clipped)
            {
                BOOST_TEST(cell[h] <= 600);
                BOOST_TEST(cell[h] >= -600);
            }
        }
    }
    // The clip changes outputs, so the clipped case tests something.
    int differ = 0;
    for (std::size_t i = 0; i < 24; ++i)
    {
        differ += (kOut[i] != kOutClipped[i]) ? 1 : 0;
    }
    BOOST_TEST(differ == 14);
}
