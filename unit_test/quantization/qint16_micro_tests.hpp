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

// TFLite Micro's int16 LOGISTIC, TANH and SOFTMAX: qSigmoidInt16,
// qTanhInt16 and QSoftmaxInt16 with QSoftmaxInt16MicroTables, against
// outputs TFLM itself produced (gen_qint16_micro_golden.py), against a
// transcription of TFLM's reference kernels over every int16 input, and
// their tables against the builders. Included from
// quantization_unit_test.cpp, which supplies Boost.Test, <cstring> and
// <vector>.

#include "qint16_micro_golden.hpp"

namespace qint16_micro_test
{
    float scaleOf(uint32_t bits)
    {
        float scale;
        std::memcpy(&scale, &bits, sizeof(scale));
        return scale;
    }

    // TFLM's reference_integer_ops::Logistic for one int16 input, written
    // from its source with its own types; (multiplier, shift) as TFLM's
    // preparation leaves them (a zero multiplier is the power-of-two form).
    int16_t referenceLogistic(int16_t x, int32_t multiplier, int32_t shift)
    {
        if (multiplier == 0)
        {
            multiplier = 3 << shift;
            shift = 0;
        }
        const int32_t round = (shift > 0) ? 1 << (shift - 1) : 0;
        const int32_t input = (static_cast<int32_t>(x) * multiplier + round) >> shift;
        const uint32_t absInput = static_cast<uint32_t>((input < 0) ? -input : input);
        const uint32_t uh = absInput >> 9;
        uint32_t result;
        if (uh >= 255)
        {
            result = 0x7FFF << 10;
        }
        else
        {
            const uint32_t ua = tinymind::detail::kQSigmoidInt16Table[uh];
            const uint32_t ub = tinymind::detail::kQSigmoidInt16Table[uh + 1];
            result = (ua << 9) + (absInput & 0x1ff) * (ub - ua);
        }
        result = (input >= 0) ? (result + (1 << 9)) : ((1 << (16 + 9)) - result + (1 << 9) - 1);
        result >>= 10;
        return static_cast<int16_t>(result);
    }

    // TFLM's reference_integer_ops::Tanh for one int16 input.
    int16_t referenceTanh(int16_t x, int32_t multiplier, int32_t shift)
    {
        if (multiplier == 0)
        {
            multiplier = 3 << shift;
            shift = 0;
        }
        const int32_t round = (shift > 0) ? 1 << (shift - 1) : 0;
        const int32_t input = (static_cast<int32_t>(x) * multiplier + round) >> shift;
        const uint32_t absInput = static_cast<uint32_t>((input < 0) ? -input : input);
        const uint32_t uh = absInput >> 8;
        int32_t result;
        if (uh >= 255)
        {
            result = 0xFFFF << 8;
        }
        else
        {
            const uint32_t ua = tinymind::detail::kQSigmoidInt16Table[uh];
            const uint32_t ub = tinymind::detail::kQSigmoidInt16Table[uh + 1];
            const uint8_t ut = static_cast<uint8_t>(absInput & 0xFF);
            result = static_cast<int32_t>((ua << 8) + ut * (ub - ua));
        }
        result = (input >= 0) ? (result - (1 << (14 + 9)) + (1 << (9 - 2)))
                              : (-result + (1 << (14 + 9)) + (1 << (9 - 2)) - 1);
        result >>= (9 - 1);
        return static_cast<int16_t>(result);
    }

    template<std::size_t N>
    std::size_t activationMismatches(bool sigmoid, uint32_t scaleBits, const int16_t (&input)[N],
                                     const int16_t (&output)[N])
    {
        int32_t multiplier = 0;
        int32_t shift = 0;
        if (sigmoid)
        {
            tinymind::buildQSigmoidInt16Params(scaleOf(scaleBits), multiplier, shift);
        }
        else
        {
            tinymind::buildQTanhInt16Params(scaleOf(scaleBits), multiplier, shift);
        }
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < N; ++i)
        {
            const int16_t got = sigmoid ? tinymind::qSigmoidInt16(input[i], multiplier, shift)
                                        : tinymind::qTanhInt16(input[i], multiplier, shift);
            mismatches += (got != output[i]) ? 1u : 0u;
        }
        return mismatches;
    }

    template<std::size_t F, typename Tables, std::size_t N>
    std::size_t softmaxMismatches(uint32_t scaleBits, const int16_t (&input)[N], const int16_t (&output)[N])
    {
        static_assert(N % F == 0, "whole rows");
        tinymind::QSoftmaxInt16<1, F, Tables> layer;
        tinymind::buildQSoftmaxInt16Params(static_cast<double>(scaleOf(scaleBits)), 1.0, layer.input_multiplier,
                                           layer.input_shift);
        std::size_t mismatches = 0;
        for (std::size_t r = 0; r < N / F; ++r)
        {
            int16_t got[F];
            layer.forward(input + r * F, got);
            for (std::size_t i = 0; i < F; ++i)
            {
                mismatches += (got[i] != output[r * F + i]) ? 1u : 0u;
            }
        }
        return mismatches;
    }
}

BOOST_AUTO_TEST_CASE(qsigmoid_int16_table_matches_builder)
{
    std::vector<uint16_t> table(tinymind::kQSigmoidInt16TableSize);
    tinymind::buildQSigmoidInt16Table(table.data());
    std::size_t differences = 0;
    for (std::size_t i = 0; i < table.size(); ++i)
    {
        differences += (table[i] != tinymind::detail::kQSigmoidInt16Table[i]) ? 1u : 0u;
    }
    BOOST_TEST(differences == 0u);
    BOOST_TEST(tinymind::detail::kQSigmoidInt16Table[0] == 32768u);
    BOOST_TEST(tinymind::detail::kQSigmoidInt16Table[255] == 65535u);
}

BOOST_AUTO_TEST_CASE(qsigmoid_int16_params)
{
    int32_t multiplier = 0;
    int32_t shift = 0;
    // 2^-12 is the one power of two TFLM's LOGISTIC keeps exact: 3 << 0.
    tinymind::buildQSigmoidInt16Params(1.0f / 4096.0f, multiplier, shift);
    BOOST_TEST(multiplier == 3);
    BOOST_TEST(shift == 0);
    // TANH also keeps 2^-11 exact: 3 << 1.
    tinymind::buildQTanhInt16Params(1.0f / 2048.0f, multiplier, shift);
    BOOST_TEST(multiplier == 6);
    BOOST_TEST(shift == 0);
    // LOGISTIC does not: 2^-11 takes the general multiplier, which lands in
    // (32767 / 2, 32767].
    tinymind::buildQSigmoidInt16Params(1.0f / 2048.0f, multiplier, shift);
    BOOST_TEST(multiplier == 24576);
    BOOST_TEST(shift == 12);
    tinymind::buildQTanhInt16Params(0.000274666585f, multiplier, shift);
    BOOST_TEST(multiplier > 16383);
    BOOST_TEST(multiplier <= 32767);
}

BOOST_AUTO_TEST_CASE(qsigmoid_qtanh_int16_match_tflm_golden)
{
    namespace g = qint16_micro_golden;
    using qint16_micro_test::activationMismatches;
    BOOST_TEST(activationMismatches(true, g::kSigmoid0ScaleBits, g::kSigmoid0Input, g::kSigmoid0Output) == 0u);
    BOOST_TEST(activationMismatches(true, g::kSigmoid1ScaleBits, g::kSigmoid1Input, g::kSigmoid1Output) == 0u);
    BOOST_TEST(activationMismatches(true, g::kSigmoid2ScaleBits, g::kSigmoid2Input, g::kSigmoid2Output) == 0u);
    BOOST_TEST(activationMismatches(true, g::kSigmoid3ScaleBits, g::kSigmoid3Input, g::kSigmoid3Output) == 0u);
    BOOST_TEST(activationMismatches(false, g::kTanh4ScaleBits, g::kTanh4Input, g::kTanh4Output) == 0u);
    BOOST_TEST(activationMismatches(false, g::kTanh5ScaleBits, g::kTanh5Input, g::kTanh5Output) == 0u);
    BOOST_TEST(activationMismatches(false, g::kTanh6ScaleBits, g::kTanh6Input, g::kTanh6Output) == 0u);
    BOOST_TEST(activationMismatches(false, g::kTanh7ScaleBits, g::kTanh7Input, g::kTanh7Output) == 0u);
}

BOOST_AUTO_TEST_CASE(qsigmoid_qtanh_int16_match_reference_every_input)
{
    // Every int16 input, at each parameter form: the exact power-of-two ones
    // (multiplier 0 in TFLM's encoding) and general multipliers with small
    // and large shifts.
    struct Case
    {
        int32_t multiplier;
        int32_t shift;
    };
    // The last three are past the multipliers of an input scale below 2.67,
    // up to the largest whose product with every int16 TFLM's int32 holds.
    const Case cases[] = {{0, 0}, {0, 1}, {16384, 1}, {24576, 12}, {32767, 15}, {20000, 3}, {17000, 30},
                          {32768, 0}, {49152, 0}, {65535, 0}};
    std::size_t mismatches = 0;
    for (const Case& c : cases)
    {
        const int32_t m = (c.multiplier == 0) ? (3 << c.shift) : c.multiplier;
        const int32_t s = (c.multiplier == 0) ? 0 : c.shift;
        for (int32_t v = -32768; v <= 32767; ++v)
        {
            const int16_t x = static_cast<int16_t>(v);
            mismatches += (tinymind::qSigmoidInt16(x, m, s) != qint16_micro_test::referenceLogistic(x, c.multiplier, c.shift)) ? 1u : 0u;
            mismatches += (tinymind::qTanhInt16(x, m, s) != qint16_micro_test::referenceTanh(x, c.multiplier, c.shift)) ? 1u : 0u;
        }
    }
    BOOST_TEST(mismatches == 0u);
}

BOOST_AUTO_TEST_CASE(qsoftmax16_micro_tables_match_builder)
{
    std::vector<int16_t> expLut(tinymind::detail::kQSoftmaxInt16LUTSize);
    std::vector<int16_t> reciprocalLut(tinymind::detail::kQSoftmaxInt16LUTSize);
    tinymind::buildQSoftmaxInt16MicroLUTs(expLut.data(), reciprocalLut.data());
    std::size_t differences = 0;
    std::size_t fromTFLite = 0;
    for (std::size_t i = 0; i < expLut.size(); ++i)
    {
        differences += (expLut[i] != tinymind::QSoftmaxInt16MicroTables::exp()[i]) ? 1u : 0u;
        differences += (reciprocalLut[i] != tinymind::QSoftmaxInt16MicroTables::reciprocal()[i]) ? 1u : 0u;
        fromTFLite += (tinymind::QSoftmaxInt16MicroTables::reciprocal()[i] !=
                       tinymind::QSoftmaxInt16TFLiteTables::reciprocal()[i]) ? 1u : 0u;
    }
    BOOST_TEST(differences == 0u);
    BOOST_TEST(fromTFLite == 2u);
}

BOOST_AUTO_TEST_CASE(qsoftmax16_micro_matches_tflm_golden)
{
    namespace g = qint16_micro_golden;
    using qint16_micro_test::softmaxMismatches;
    typedef tinymind::QSoftmaxInt16MicroTables Micro;
    typedef tinymind::QSoftmaxInt16TFLiteTables TFLite;
    BOOST_TEST((softmaxMismatches<g::kSoftmax0Features, Micro>(g::kSoftmax0ScaleBits, g::kSoftmax0Input,
                                                               g::kSoftmax0Output)) == 0u);
    BOOST_TEST((softmaxMismatches<g::kSoftmax1Features, Micro>(g::kSoftmax1ScaleBits, g::kSoftmax1Input,
                                                               g::kSoftmax1Output)) == 0u);
    BOOST_TEST((softmaxMismatches<g::kSoftmax2Features, Micro>(g::kSoftmax2ScaleBits, g::kSoftmax2Input,
                                                               g::kSoftmax2Output)) == 0u);
    // The golden rows reach the two reciprocal entries the tables disagree
    // on: TensorFlow Lite's tables miss some of TFLM's outputs.
    const std::size_t withTFLiteTables =
        softmaxMismatches<g::kSoftmax0Features, TFLite>(g::kSoftmax0ScaleBits, g::kSoftmax0Input, g::kSoftmax0Output) +
        softmaxMismatches<g::kSoftmax1Features, TFLite>(g::kSoftmax1ScaleBits, g::kSoftmax1Input, g::kSoftmax1Output) +
        softmaxMismatches<g::kSoftmax2Features, TFLite>(g::kSoftmax2ScaleBits, g::kSoftmax2Input, g::kSoftmax2Output);
    BOOST_TEST(withTFLiteTables > 0u);
}
