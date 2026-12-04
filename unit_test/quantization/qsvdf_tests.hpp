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


// Tests for QSVDF (cpp/qsvdf.hpp). Included by quantization_unit_test.cpp
// inside its test suite. The weights, frames and expected outputs come from
// TensorFlow Lite Micro's interpreter run on a one-SVDF model built by the
// TFLite importer's tests (apps/import_tflite, svdf_net with seeds 3 and 5),
// carrying its state from one Invoke() to the next; the importer's own tests
// compare whole generated models against TFLM over longer streams.

namespace qsvdf_test
{
    static const int8_t kWf8[] = {
        79, -106, -82, -67, -81, 77, 94, 21, -117, -103, -43, -17, 31, -5, -60, -87, 49, 60, -119, -99, -12, -28, 99, 4,
        -20, -18, 42, 22, -83, 61};
    static const int8_t kWt8[] = {
        65, 116, 73, -55, -46, 38, 38, 50, 94, -53, 112, -127, -108, 121, 113, -51, -92, -47, -117, 100, 41, 22, -65, -7};
    static const int32_t kB8[] = {
        -1239, 1093, -103};
    static const int8_t kX8[] = {
        13, -48, -109, -71, 56, -82, 10, 92, 6, 91, -46, -102, -104, -54, 23, 41, 28, 51, 78, -16, -90, -5, 9, 61,
        -128, -16, -124, 117, 95, -49, -51, -100, 71, -64, -41, -114, 73, 108, -127, 38};
    static const int8_t kOut8[] = {
        -25, -14, -25, -32, -26, -13, -8, -19, -27, 10, -17, -11, -2, -33, -18, -23, -14, -11, -29, -17, -25, -16, -22, -31};
    static const int8_t kWf16[] = {
        44, 78, -122, 79, -8, 4, 33, -55, 122, -114, -57, -30, 18, -23, -94, -116, -127, -115, -90, 127, -79, 39, 64, -68,
        -56, -17, -60, 121, -82, 101};
    static const int16_t kWt16[] = {
        19509, 22559, -25183, -7051, 8390, -457, 10870, 11579, 10677, -28783, 30087, 3643,
        26444, -14978, -9075, 24880, -20519, -28559, -8264, 11743, -24756, 24254, -10417, -17870};
    static const int32_t kB16[] = {
        177, 1581, 1535};
    static const int8_t kX16[] = {
        -57, 35, 125, 125, 52, -104, 36, 1, -6, -27, -61, -76, 46, 98, -91, 10, 16, 28, -66, -55, -31, 14, 91, 59,
        -74, -78, -70, -61, 74, -45, -64, 3, 71, -12, -127, -2, -29, 25, 103, 73};
    static const int8_t kOut16[] = {
        -5, -111, -48, 24, 12, -8, 19, 51, 26, 23, -119, -128, 10, -94, -94, 40, 103, -18, -33, -76, -45, 72, -84, -128};

    // Five inputs, three units of rank 2 (six filters), a memory of four
    // frames, eight frames. The int8 state's zero point is -50, so a
    // feature value above 77 wraps when it is stored, as TFLite Micro's kernel
    // does: clamping it instead changes 4 of the 24 outputs.
    typedef tinymind::QSVDF<int8_t, int8_t, 5, 3, 2, 4> Layer8;
    typedef tinymind::QSVDF<int8_t, int16_t, 5, 3, 2, 4> Layer16;

    inline Layer8 makeLayer8()
    {
        const Layer8 layer = {kWf8, kWt8, kB8, -3, -50, -20, 1832519535, 8, 1319413894, 9};
        return layer;
    }

    inline Layer16 makeLayer16()
    {
        const Layer16 layer = {kWf16, kWt16, kB16, -3, 0, -20, 1073741918, 0, 1801439800, 21};
        return layer;
    }

    template<typename L>
    void checkStream(const L& layer, const int8_t* frames, const int8_t* expected)
    {
        typename L::StateType state[L::StateSize];
        int8_t out[3];
        layer.reset(state);
        for (std::size_t t = 0; t < 8; ++t)
        {
            layer.forward(frames + t * 5, state, out);
            for (std::size_t u = 0; u < 3; ++u)
            {
                BOOST_TEST(static_cast<int>(out[u]) == static_cast<int>(expected[t * 3 + u]));
            }
        }
        // reset() restarts the stream: the first frame gives the first output again.
        layer.reset(state);
        layer.forward(frames, state, out);
        for (std::size_t u = 0; u < 3; ++u)
        {
            BOOST_TEST(static_cast<int>(out[u]) == static_cast<int>(expected[u]));
        }
    }
}

BOOST_AUTO_TEST_CASE(qsvdf_int8_state_matches_tflite)
{
    qsvdf_test::checkStream(qsvdf_test::makeLayer8(), qsvdf_test::kX8, qsvdf_test::kOut8);
}

BOOST_AUTO_TEST_CASE(qsvdf_int16_state_matches_tflite)
{
    qsvdf_test::checkStream(qsvdf_test::makeLayer16(), qsvdf_test::kX16, qsvdf_test::kOut16);
}

BOOST_AUTO_TEST_CASE(qsvdf_reset_writes_tflite_initial_state)
{
    const qsvdf_test::Layer8 layer8 = qsvdf_test::makeLayer8();
    int8_t state8[qsvdf_test::Layer8::StateSize];
    layer8.reset(state8);
    const qsvdf_test::Layer16 layer16 = qsvdf_test::makeLayer16();
    int16_t state16[qsvdf_test::Layer16::StateSize];
    layer16.reset(state16);
    const std::size_t n = qsvdf_test::Layer8::StateSize;
    BOOST_TEST(n == 24u);
    for (std::size_t k = 0; k < n; ++k)
    {
        BOOST_TEST(static_cast<int>(state8[k]) == -50);
        BOOST_TEST(static_cast<int>(state16[k]) == 0);
    }
}
