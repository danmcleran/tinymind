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

#pragma once

// Included by quantization_unit_test.cpp. Limits that used to be the caller's
// to keep: token ids, buffers that must not overlap, and sequence state that
// had to be reset() before its first use.

BOOST_AUTO_TEST_SUITE(stated_limits)

BOOST_AUTO_TEST_CASE(qembedding_refuses_ids_outside_the_vocabulary)
{
    const int8_t table[6] = {10, 11, -5, -6, 20, 21};
    const int32_t tokens[6] = {2, 3, -1, 0, INT32_MIN, INT32_MAX};
    tinymind::QEmbedding<int8_t, int8_t, 3, 2> embedding;
    embedding.table = table;
    embedding.requantizer = nullptr;

    int8_t out[12];
    for (int8_t& value : out)
    {
        value = 99;
    }
    BOOST_TEST(!embedding.forward(tokens, 6, out));
    const int8_t plain[12] = {20, 21, 0, 0, 0, 0, 10, 11, 0, 0, 0, 0};
    BOOST_TEST(out == plain, boost::test_tools::per_element());

    // On a rescaled output grid the code for 0 is the zero point.
    const tinymind::Requantizer<int32_t, int8_t> requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, -7, -128, 127);
    embedding.requantizer = &requantizer;
    BOOST_TEST(!embedding.forward(tokens, 6, out));
    const int8_t shifted[12] = {13, 14, -7, -7, -7, -7, 3, 4, -7, -7, -7, -7};
    BOOST_TEST(out == shifted, boost::test_tools::per_element());

    // The largest id is the last row.
    BOOST_TEST(embedding.forward(tokens, 1, out));
}

BOOST_AUTO_TEST_CASE(qrfft_refuses_overlapping_buffers)
{
    typedef tinymind::QRFFT1D<8> Fft;
    int16_t cosTable[Fft::HalfLength], sinTable[Fft::HalfLength];
    tinymind::buildQFFTTwiddles(8, cosTable, sinTable);
    const Fft fft = {cosTable, sinTable};

    int16_t buffer[8 + 2 * Fft::NumBins];
    for (std::size_t i = 0; i < sizeof(buffer) / sizeof(buffer[0]); ++i)
    {
        buffer[i] = static_cast<int16_t>(100 * i);
    }
    int16_t* const input = buffer;
    int16_t* const real = buffer + 8;
    int16_t* const imag = real + Fft::NumBins;

    // One sample shared, from either side, and the same buffer twice.
    BOOST_TEST(!fft.forward(input + 1, real, imag));
    BOOST_TEST(!fft.forward(real - 7, real, imag));
    BOOST_TEST(!fft.forward(input, imag, real - 1));
    BOOST_TEST(!fft.forward(input, real, real));
    BOOST_TEST(!fft.forward(input, real, imag - 1));
    BOOST_TEST(!fft.forward(imag - 7, imag, real - 5));
    for (std::size_t i = 0; i < sizeof(buffer) / sizeof(buffer[0]); ++i)
    {
        BOOST_TEST(buffer[i] == static_cast<int16_t>(100 * i));
    }

    // Side by side is no overlap, in either order.
    BOOST_TEST(fft.forward(input, real, imag));
    BOOST_TEST(fft.forward(input, imag, real));
}

BOOST_AUTO_TEST_CASE(sequence_state_starts_empty)
{
    // Built over memory that is not zero.
    typedef tinymind::QSoftmaxKVCache<int8_t, 4, 2> Cache;
    typedef tinymind::QLinearKVState<int32_t, 3> Linear;
    typedef tinymind::QSSMState<int32_t, 5> Recurrent;
    typedef tinymind::QRowWindow<int8_t, 4, 2> Window;
    alignas(16) unsigned char memory[256];

    std::memset(memory, 0xA5, sizeof(memory));
    const Cache* const cache = new (memory) Cache;
    BOOST_TEST(cache->length == 0u);
    BOOST_TEST(!cache->full());

    std::memset(memory, 0xA5, sizeof(memory));
    const Linear* const linear = new (memory) Linear;
    for (std::size_t i = 0; i < Linear::Size; ++i)
    {
        BOOST_TEST(linear->kv[i] == 0);
    }

    std::memset(memory, 0xA5, sizeof(memory));
    const Recurrent* const recurrent = new (memory) Recurrent;
    for (std::size_t c = 0; c < 5; ++c)
    {
        BOOST_TEST(recurrent->s[c] == 0);
    }

    int8_t rows[8];
    Window window = {rows};
    BOOST_TEST(window.push() == rows);
    BOOST_TEST(window.row(0) == rows);
}

BOOST_AUTO_TEST_CASE(qadd_reference_stops_at_int32)
{
    // Unit rescaling of both inputs with left shifts and multipliers past
    // int32: the output is at the end of its range, never the other one.
    const int32_t half = 1 << 30; // 0.5
    const tinymind::Requantizer<int32_t, int8_t> plain = {half, 20, 0, -128, 127};
    const int8_t high[2] = {127, 127};
    const int8_t low[2] = {-128, -128};
    int8_t out[2];

    const int32_t leftShifts[5] = {24, 25, 30, 31, 1000};
    for (const int32_t leftShift : leftShifts)
    {
        // shift -1 doubles: 2 * 0.5 * (q << leftShift).
        tinymind::detail::qaddReference(high, high, out, 2, static_cast<int8_t>(0), static_cast<int8_t>(0), leftShift,
                                        half, -1, half, -1, plain);
        BOOST_TEST(out[0] == 127);
        tinymind::detail::qaddReference(low, low, out, 2, static_cast<int8_t>(0), static_cast<int8_t>(0), leftShift,
                                        half, -1, half, -1, plain);
        BOOST_TEST(out[0] == -128);
        tinymind::detail::qsubReference(low, high, out, 2, false, static_cast<int8_t>(0), static_cast<int8_t>(0), leftShift,
                                        half, -1, half, -1, plain);
        BOOST_TEST(out[0] == -128);
        tinymind::detail::qsubReference(low, high, out, 2, true, static_cast<int8_t>(0), static_cast<int8_t>(0), leftShift,
                                        half, -1, half, -1, plain);
        BOOST_TEST(out[1] == 127);
        // x - x is 0, INT32_MIN - INT32_MIN included.
        tinymind::detail::qsubReference(low, low, out, 2, false, static_cast<int8_t>(0), static_cast<int8_t>(0), leftShift,
                                        half, -1, half, -1, plain);
        BOOST_TEST(out[0] == 0);
    }

    // A negative left shift counts as 0: 100 + 27.
    const int8_t a[1] = {100};
    const int8_t b[1] = {27};
    const tinymind::Requantizer<int32_t, int8_t> same = {half, -1, 0, -128, 127};
    tinymind::detail::qaddReference(a, b, out, 1, static_cast<int8_t>(0), static_cast<int8_t>(0), -5, half, -1, half, -1, same);
    BOOST_TEST(out[0] == 127);
}

BOOST_AUTO_TEST_CASE(qadd_params_limit_the_left_shift)
{
    // As the layer does, so that both compute with the same shift.
    const int32_t shifts[6][2] = {{INT32_MIN, 0}, {-1, 0}, {32, 31}, {63, 31}, {64, 31}, {INT32_MAX, 31}};
    for (const auto& shift : shifts)
    {
        const tinymind::QAddParams p = tinymind::buildQAddParams(0.02f, 0.05f, 0.06f, shift[0]);
        const tinymind::QAddParams q = tinymind::buildQAddParams(0.02f, 0.05f, 0.06f, shift[1]);
        BOOST_TEST(p.left_shift == shift[1]);
        BOOST_TEST(p.output_multiplier == q.output_multiplier);
        BOOST_TEST(p.output_shift == q.output_shift);
    }
}

BOOST_AUTO_TEST_CASE(qsoftmax_fixed_point_takes_any_scale)
{
    const int8_t input[4] = {-128, 0, 5, 127};
    const double scales[6] = {1e-300, 1e-12, 1.4e-8, 0.1, 16.0, 1e300};
    for (const double scale : scales)
    {
        tinymind::QSoftmaxFixedPoint1D<1, 4> softmax;
        tinymind::buildQSoftmaxFixedPointParams(scale, 1.0, softmax.input_multiplier, softmax.input_left_shift, softmax.diff_min);
        BOOST_TEST(softmax.input_left_shift >= 0);

        int8_t out[4];
        softmax.forward(input, out);
        double sum = 0.0;
        for (const int8_t value : input)
        {
            sum += std::exp((value - 127) * scale);
        }
        for (std::size_t i = 0; i < 4; ++i)
        {
            const double expected = std::exp((input[i] - 127) * scale) / sum;
            BOOST_TEST(std::fabs((out[i] + 128) / 256.0 - expected) <= 1.0 / 256.0);
        }
    }

    // Fields no builder writes: the shift is limited, and so is the radius.
    tinymind::QSoftmaxFixedPoint1D<1, 4> odd = {1 << 30, 200, INT32_MIN};
    int8_t out[4];
    odd.forward(input, out);
    BOOST_TEST(out[3] == 127);
    BOOST_TEST(out[0] == -128);
    odd.input_left_shift = -200;
    odd.forward(input, out);
    BOOST_TEST(out[3] == out[0]);
}

BOOST_AUTO_TEST_CASE(qsoftmax_fixed_point_limits_the_radius_and_the_multiplier)
{
    const int8_t input[4] = {-128, 126, 127, 127};

    // A radius of 0 counts the row's maximum only, and so does one above it.
    const int32_t radii[4] = {0, 1, 255, INT32_MAX};
    for (const int32_t radius : radii)
    {
        const tinymind::QSoftmaxFixedPoint1D<1, 4> softmax = {1 << 30, 20, radius};
        int8_t out[4] = {1, 1, 1, 1};
        softmax.forward(input, out);
        BOOST_TEST(out[0] == -128);
        BOOST_TEST(out[1] == -128);
        BOOST_TEST(out[2] == 0);
        BOOST_TEST(out[3] == 0);
    }

    // A multiplier of 0 gives every class the same share, and so does one below it.
    const int32_t multipliers[5] = {0, -1, -(1 << 30), -INT32_MAX, INT32_MIN};
    const int32_t shifts[3] = {0, 22, 30};
    for (const int32_t multiplier : multipliers)
    {
        for (const int32_t shift : shifts)
        {
            const tinymind::QSoftmaxFixedPoint1D<1, 4> softmax = {multiplier, shift, -1};
            int8_t out[4] = {1, 1, 1, 1};
            const int8_t near[4] = {126, 126, 127, 127};
            softmax.forward(near, out);
            for (const int8_t share : out)
            {
                BOOST_TEST(share == -64);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(qsoftmax_int16_limits_the_multiplier)
{
    const int16_t input[4] = {32767, -32768, 0, 100};
    const int32_t multipliers[5] = {0, -1, -(1 << 30), -INT32_MAX, INT32_MIN};
    const int32_t shifts[7] = {INT32_MIN, -31, -16, 0, 8, 31, INT32_MAX};
    for (const int32_t multiplier : multipliers)
    {
        for (const int32_t shift : shifts)
        {
            const tinymind::QSoftmaxInt16<1, 4> softmax = {multiplier, shift};
            int16_t out[4] = {1, 1, 1, 1};
            softmax.forward(input, out);
            for (const int16_t share : out)
            {
                BOOST_TEST(share == 8192);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(rounding_divide_takes_any_exponent)
{
    const int32_t half = 1 << 30;
    const int32_t values[13] = {INT32_MIN, INT32_MIN + 1, -half - 1, -half, -half + 1, -1, 0,
                                1, half - 1, half, half + 1, INT32_MAX - 1, INT32_MAX};
    for (const int32_t x : values)
    {
        BOOST_TEST(tinymind::roundingDivideByPOT(x, INT32_MIN) == x);
        BOOST_TEST(tinymind::roundingDivideByPOT(x, 31) == tinymind::detail::roundingDivideByPOTInRange(x, 31));
        BOOST_TEST(tinymind::roundingDivideByPOT(x, 32) == tinymind::roundingDivideByPOT(x, 31));
        BOOST_TEST(tinymind::roundingDivideByPOT(x, INT32_MAX) == tinymind::roundingDivideByPOT(x, 31));

        // The fused form, inside its range and outside it.
        const int32_t multipliers[5] = {INT32_MIN, -1, 0, 1 << 30, INT32_MAX};
        const int32_t exponents[9] = {INT32_MIN, -1, 0, 1, 2, 31, 32, 33, INT32_MAX};
        for (const int32_t multiplier : multipliers)
        {
            for (const int32_t exponent : exponents)
            {
                BOOST_TEST(tinymind::roundingHighMulDivideByPOT(x, multiplier, exponent) ==
                           tinymind::roundingDivideByPOT(tinymind::saturatingRoundingDoublingHighMul(x, multiplier), exponent));
            }
        }
    }
    BOOST_TEST(tinymind::roundingDivideByPOT(INT32_MIN, 31) == -1);
    BOOST_TEST(tinymind::roundingDivideByPOT(INT32_MAX, 31) == 1);
}

BOOST_AUTO_TEST_CASE(sigmoid_tanh_int16_take_any_multiplier_and_shift)
{
    // sigmoid and tanh of what the parameters scale x to, 2^9 * 24 steps
    // (2^8 * 48 for tanh, which is sigmoid of the double) being 1.
    const int16_t inputs[9] = {-32768, -32767, -100, -1, 0, 1, 100, 32766, 32767};
    const int32_t multipliers[12] = {INT32_MIN, -INT32_MAX, -32768, -1, 0, 1, 32767, 32768, 65535, 65536, 1 << 30, INT32_MAX};
    const int32_t shifts[8] = {INT32_MIN, -1, 0, 1, 30, 31, 32, INT32_MAX};
    for (const int32_t multiplier : multipliers)
    {
        for (const int32_t shift : shifts)
        {
            const int32_t limited = (shift < 0) ? 0 : ((shift > 31) ? 31 : shift);
            for (const int16_t x : inputs)
            {
                const double real = std::ldexp(static_cast<double>(x) * multiplier, -limited) / 12288.0;
                const double sigmoid = 32768.0 / (1.0 + std::exp(-real));
                const double tanh = 32768.0 * std::tanh(real);
                const double steps = 6.0; // of 2^-15: the table's error and the input's rounding
                BOOST_TEST(std::fabs(tinymind::qSigmoidInt16(x, multiplier, shift) - sigmoid) <= steps);
                BOOST_TEST(std::fabs(tinymind::qTanhInt16(x, multiplier, shift) - tanh) <= steps);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(sigmoid_tanh_int16_params_take_any_scale)
{
    // A scale of 5.4 is the smallest whose multiplier TFLite Micro's int32
    // product overflows with, for the most negative input.
    const float infinity = std::numeric_limits<float>::infinity();
    const float scales[10] = {1e-45f, 1e-30f, 1.0f / 4096.0f, 2.5f, 2.7f, 4.0f, 5.4f, 174763.0f, 3e38f, infinity};
    const int16_t inputs[7] = {-32768, -100, -1, 0, 1, 100, 32767};
    for (const float scale : scales)
    {
        int32_t multiplier = -1;
        int32_t shift = -1;
        tinymind::buildQSigmoidInt16Params(scale, multiplier, shift);
        BOOST_TEST(shift >= 0);
        BOOST_TEST(shift <= 31);
        int32_t tanhMultiplier = -1;
        int32_t tanhShift = -1;
        tinymind::buildQTanhInt16Params(scale, tanhMultiplier, tanhShift);
        for (const int16_t x : inputs)
        {
            const double real = (x == 0) ? 0.0 : static_cast<double>(x) * static_cast<double>(scale);
            BOOST_TEST(std::fabs(tinymind::qSigmoidInt16(x, multiplier, shift) - 32768.0 / (1.0 + std::exp(-real))) <= 6.0);
            BOOST_TEST(std::fabs(tinymind::qTanhInt16(x, tanhMultiplier, tanhShift) - 32768.0 * std::tanh(real)) <= 6.0);
        }
    }

    // No scale at all.
    const float none[4] = {0.0f, -1.0f, -infinity, std::numeric_limits<float>::quiet_NaN()};
    for (const float scale : none)
    {
        int32_t multiplier = -1;
        int32_t shift = -1;
        tinymind::buildQSigmoidInt16Params(scale, multiplier, shift);
        BOOST_TEST(shift >= 0);
        BOOST_TEST(shift <= 31);
        BOOST_TEST(tinymind::qSigmoidInt16(0, multiplier, shift) == 16384);
    }
}

// Limits of 32 bits, with T holding only smallest to largest.
template<typename T>
static void checkOutputLimits(int32_t smallest, int32_t largest)
{
    typedef tinymind::QValue<16, 16, true> Q;
    const int32_t values[11] = {INT32_MIN, -32769, -32768, -129, -1, 0, 127, 128, 255, 65536, INT32_MAX};
    for (const int32_t v : values)
    {
        const int32_t held = (v < smallest) ? smallest : ((v > largest) ? largest : v);
        BOOST_TEST(static_cast<int64_t>(tinymind::detail::limitedToStorage<T>(v)) == held);

        const tinymind::Requantizer<int32_t, T> r = tinymind::buildRequantizer<T>(1.0f, 1.0f, 1.0f, v, v, v);
        BOOST_TEST(static_cast<int64_t>(r.zero_point) == held);
        BOOST_TEST(static_cast<int64_t>(r.qmin) == held);
        BOOST_TEST(static_cast<int64_t>(r.qmax) == held);
        const tinymind::Requantizer<int32_t, T> m = tinymind::buildQMulRequantizer<T>(1.0f, 1.0f, 1.0f, v, v, v);
        BOOST_TEST(static_cast<int64_t>(m.zero_point) == held);
        BOOST_TEST(static_cast<int64_t>(m.qmin) == held);
        BOOST_TEST(static_cast<int64_t>(m.qmax) == held);

        // Every result is v.
        BOOST_TEST(static_cast<int64_t>(tinymind::quantize<T>(1.0f, 1.0f, 0, v, v)) == held);
        BOOST_TEST(static_cast<int64_t>(tinymind::affineQuantize<T>(1.0f, 1.0f, 0, v, v)) == held);
        BOOST_TEST(static_cast<int64_t>(tinymind::qValueToAffine<Q, T>(Q(1, 0), 1.0f, 0, v, v)) == held);
        const tinymind::QValueToAffineIntParams<Q> p = tinymind::buildQValueToAffineIntParams<Q>(1.0f, 0, v, v);
        BOOST_TEST(static_cast<int64_t>(tinymind::qValueToAffineInt<Q, T>(Q(1, 0), p)) == held);
    }

    // Limits past the type's own do not limit any further.
    const float inputs[5] = {-1e6f, -3.0f, 0.0f, 100.0f, 1e6f};
    for (const float x : inputs)
    {
        BOOST_TEST(tinymind::quantize<T>(x, 1.0f, 0, INT32_MIN, INT32_MAX) == tinymind::quantize<T>(x, 1.0f, 0, smallest, largest));
        BOOST_TEST(tinymind::affineQuantize<T>(x, 1.0f, 0, INT32_MIN, INT32_MAX) == tinymind::affineQuantize<T>(x, 1.0f, 0, smallest, largest));
    }
}

BOOST_AUTO_TEST_CASE(output_limits_stop_at_the_output_type)
{
    checkOutputLimits<int8_t>(-128, 127);
    checkOutputLimits<uint8_t>(0, 255);
    checkOutputLimits<int16_t>(-32768, 32767);
    checkOutputLimits<uint16_t>(0, 65535);
    checkOutputLimits<int32_t>(INT32_MIN, INT32_MAX);
    checkOutputLimits<uint32_t>(0, INT32_MAX);
}

BOOST_AUTO_TEST_SUITE_END()
