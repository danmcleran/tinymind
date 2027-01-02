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

// Tests for the conversions from real values to integers: the calibration
// helpers in include/qcalibration.hpp, the builders beside the layers, and the
// bridges in qbridge.hpp. A value past the integer type gives its nearest end;
// converted unchecked, a large positive one came out as the smallest.
// Included by quantization_unit_test.cpp inside its test suite.

BOOST_AUTO_TEST_CASE(qhostvalues_rounding)
{
    using tinymind::detail::roundToInt32;
    using tinymind::detail::roundToRange;
    BOOST_TEST(roundToInt32(2.5) == 3);
    BOOST_TEST(roundToInt32(-2.5) == -3);
    BOOST_TEST(roundToInt32(2147483646.4) == INT32_MAX - 1);
    BOOST_TEST(roundToInt32(2147483647.0) == INT32_MAX);
    BOOST_TEST(roundToInt32(2147483648.0) == INT32_MAX);
    BOOST_TEST(roundToInt32(-2147483647.4) == INT32_MIN + 1);
    BOOST_TEST(roundToInt32(-2147483649.0) == INT32_MIN);
    BOOST_TEST(roundToInt32(1e300) == INT32_MAX);
    BOOST_TEST(roundToInt32(-std::numeric_limits<double>::infinity()) == INT32_MIN);
    BOOST_TEST(roundToInt32(std::numeric_limits<double>::quiet_NaN()) == 0);
    BOOST_TEST(roundToRange(127.4, -128, 127) == 127);
    BOOST_TEST(roundToRange(-128.6, -128, 127) == -128);
    BOOST_TEST(roundToRange(std::numeric_limits<double>::quiet_NaN(), 1, 127) == 1);
}

BOOST_AUTO_TEST_CASE(qhostvalues_multiplier_of_no_number)
{
    int32_t multiplier = 5;
    int32_t shift = 5;
    tinymind::quantizeMultiplier(std::numeric_limits<double>::infinity(), multiplier, shift);
    BOOST_TEST(tinymind::multiplyByQuantizedMultiplier(1, multiplier, shift) == INT32_MAX - 1);
    BOOST_TEST(tinymind::multiplyByQuantizedMultiplier(0, multiplier, shift) == 0);
    tinymind::quantizeMultiplier(std::numeric_limits<double>::quiet_NaN(), multiplier, shift);
    BOOST_TEST(tinymind::multiplyByQuantizedMultiplier(INT32_MAX, multiplier, shift) == 0);
}

BOOST_AUTO_TEST_CASE(qhostvalues_calibration)
{
    BOOST_TEST(static_cast<int>(tinymind::quantize<int8_t>(1e10f, 1e-12f, 0, -128, 127)) == 127);
    BOOST_TEST(static_cast<int>(tinymind::quantize<int8_t>(-1e10f, 1e-12f, 0, -128, 127)) == -128);
    BOOST_TEST(static_cast<int>(tinymind::quantize<int8_t>(0.3f, 0.1f, -7, -128, 127)) == -4);
    BOOST_TEST(tinymind::dequantize<int32_t>(INT32_MAX, 1.0f, -1) == 2147483648.0f);
    BOOST_TEST(tinymind::computeQuantizedThreshold(6.0f, 1e-12f, 5) == INT32_MAX);
    BOOST_TEST(tinymind::computeQuantizedThreshold(6.0f, 0.1f, 5) == 65);
    BOOST_TEST(static_cast<int>(tinymind::qSaturateRoundToInt8(1e30f)) == 127);

    // Every bias helper: far past int32 on either side, and one that fits.
    const float real[4] = {1e12f, -1e12f, 3e6f, 1.0f};
    const int32_t expected[4] = {INT32_MAX, INT32_MIN, INT32_MAX, 1000};
    int32_t b[4];
    tinymind::quantizeQLSTMBiases(real, 1, 1e-3f, b);
    BOOST_TEST(std::equal(b, b + 4, expected));
    tinymind::quantizeQGRUBiases(real, 1, 1e-3f, b);
    BOOST_TEST(std::equal(b, b + 3, expected));
    tinymind::quantizeQCfCBias(real, 4, 1e-3f, b);
    BOOST_TEST(std::equal(b, b + 4, expected));
    const float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    tinymind::quantizeQCfCTimeBias(real, zeros, 4, 1.0, 1e-3f, b);
    BOOST_TEST(std::equal(b, b + 4, expected));
    tinymind::quantizeLayerNormBeta(real, 4, 1e-3f, b);
    BOOST_TEST(std::equal(b, b + 4, expected));
    BOOST_TEST(tinymind::quantizeLayerNormEpsilon(1.0f, 1e-10f) == (INT64_C(1) << 46) - 1);
    BOOST_TEST(tinymind::quantizeLayerNormEpsilon(1e-5f, 0.1f) == 66);

    int32_t m[4];
    int32_t s[4];
    tinymind::buildQSelectiveGateParams(zeros, real, 0.1f, 4, m, s, b);
    const int32_t gate[4] = {INT32_MAX, INT32_MIN, INT32_MAX, 32768};
    BOOST_TEST(std::equal(b, b + 4, gate));

    const float ones[2] = {1.0f, 1.0f};
    tinymind::QBatchNormChannelParams bn[2];
    tinymind::buildQBatchNormChannelParams(ones, real, zeros, ones, 0.0f, 0.1f, 1e-3f, 2, bn);
    BOOST_TEST(bn[0].bias_addend == INT32_MAX);
    BOOST_TEST(bn[1].bias_addend == INT32_MIN);

    // Means past the features' grid.
    const double means[2] = {1e30, -1e30};
    const double variances[2] = {1.0, 1.0};
    const double weight = 1.0;
    int8_t meansOut[2];
    uint32_t precision[2];
    int32_t bias = 0;
    tinymind::buildQDiagGaussianAnomaly(1, 2, means, variances, &weight, 1e-3f, 0, 0.25, meansOut, precision, &bias);
    BOOST_TEST(static_cast<int>(meansOut[0]) == 127);
    BOOST_TEST(static_cast<int>(meansOut[1]) == -128);
}

BOOST_AUTO_TEST_CASE(qhostvalues_anfis_rule_with_only_a_constant)
{
    // The constant shares the products' scale, which coefficients of zero, or
    // ones far smaller than it, once left too fine for an int32.
    const float coefficients[6] = {0.0f, 0.0f, 1e-9f, -2e-9f, 0.5f, -0.25f};
    const float constants[3] = {0.5f, -0.75f, 0.125f};
    int8_t weights[6];
    int32_t biases[3];
    tinymind::QAnfisRuleScale scales[3];
    tinymind::buildQAnfisConsequents(coefficients, constants, 3, 2, 0.05f, 0.001f, weights, biases, scales);
    tinymind::QAnfis<int8_t, int8_t, uint16_t, int32_t, int8_t, 2, 1, 3> anfis = {};
    anfis.weights = weights;
    anfis.biases = biases;
    anfis.rule_scales = scales;
    anfis.input_zero_point = 0;
    const int8_t x[2] = {20, 40}; // 1.0 and 2.0
    BOOST_TEST(std::abs(anfis.consequent(x, 0) - 500) <= 1);
    BOOST_TEST(std::abs(anfis.consequent(x, 1) + 750) <= 1);
    BOOST_TEST(std::abs(anfis.consequent(x, 2) - 125) <= 4); // half a step of a weight, times 2
}

namespace qhostvalues_test
{
    template<typename Q>
    void toQFormat(float x, float expected)
    {
        BOOST_TEST(tinymind::qValueToFloat<Q>(tinymind::floatToQValue<Q>(x)) == expected);
    }
}

BOOST_AUTO_TEST_CASE(qhostvalues_float_to_q_format)
{
    using qhostvalues_test::toQFormat;
    using tinymind::QValue;
    typedef QValue<16, 16, true> Q16;
    toQFormat<Q16>(1.5f, 1.5f);
    toQFormat<Q16>(-32768.0f, -32768.0f);
    BOOST_TEST(tinymind::floatToQValue<Q16>(32768.0f).getValue() == INT32_MAX);
    BOOST_TEST(tinymind::floatToQValue<Q16>(1e20f).getValue() == INT32_MAX);
    BOOST_TEST(tinymind::floatToQValue<Q16>(-40000.0f).getValue() == INT32_MIN);
    BOOST_TEST(tinymind::floatToQValue<Q16>(std::numeric_limits<float>::quiet_NaN()).getValue() == 0);
    typedef QValue<8, 8, true> Q8;
    toQFormat<Q8>(1e9f, 127.99609375f);
    toQFormat<Q8>(-1e9f, -128.0f);
    toQFormat<Q8>(-1.25f, -1.25f);
    // Raw values past int32, which came out at the end of it.
    typedef QValue<32, 32, true> Q32;
    toQFormat<Q32>(1.5f, 1.5f);
    toQFormat<Q32>(-1000.0f, -1000.0f);
    toQFormat<QValue<32, 32, false> >(0.25f, 0.25f);
    toQFormat<QValue<32, 32, false> >(-3.0f, 0.0f);
    toQFormat<QValue<16, 16, false> >(40000.0f, 40000.0f);
    toQFormat<QValue<4, 60, true> >(-3.5f, -3.5f);
    toQFormat<QValue<4, 60, true> >(100.0f, 8.0f);
}

BOOST_AUTO_TEST_CASE(qhostvalues_affine_bridges)
{
    BOOST_TEST(static_cast<int>(tinymind::affineQuantize<int8_t>(1e12f, 0.01f, 0, -128, 127)) == 127);
    BOOST_TEST(static_cast<int>(tinymind::affineQuantize<int8_t>(-1e12f, 0.01f, 0, -128, 127)) == -128);
    BOOST_TEST(static_cast<int>(tinymind::affineQuantize<int8_t>(1e12f, 0.01f, 5, -128, 127)) == 127);
    BOOST_TEST(static_cast<int>(tinymind::affineQuantize<int8_t>(1.0f, 0.01f, -5, -128, 127)) == 95);
    BOOST_TEST(tinymind::affineDequantize<int8_t>(5, 1.0f, INT32_MIN) == 2147483648.0f);
    BOOST_TEST(tinymind::affineDequantize<int8_t>(5, 0.5f, -3) == 4.0f);

    // An unsigned 32-bit raw value past INT32_MAX, and a zero point at the end of int32.
    typedef tinymind::QValue<16, 16, false> U16;
    const tinymind::QValueToAffineIntParams<U16> out = tinymind::buildQValueToAffineIntParams<U16>(500.0f, 0, -128, 127);
    BOOST_TEST(static_cast<int>(tinymind::qValueToAffineInt<U16, int8_t>(tinymind::floatToQValue<U16>(60000.0f), out)) == 66);
    typedef tinymind::QValue<8, 8, true> Q8;
    const tinymind::AffineToQValueIntParams<Q8> in = tinymind::buildAffineToQValueIntParams<Q8>(1.0f, INT32_MIN);
    BOOST_TEST(tinymind::qValueToFloat(tinymind::affineToQValueInt<Q8, int8_t>(5, in)) == 127.99609375f);
}

// Rounding to nearest by adding 0.5 and dropping the fraction rounds the sum as
// well: the largest value below 0.5 gave 1, and every odd float from 2^23 to
// 2^24 moved by one (#459).
template<typename FloatType>
static std::size_t qhostvaluesRoundedWrongly(const FloatType value)
{
    const int32_t expected = static_cast<int32_t>(std::lround(value));
    const bool right = (tinymind::detail::roundBelowTwoToThe30(value) == expected) &&
                       (tinymind::detail::roundBelowTwoToThe30(-value) == -expected) &&
                       (tinymind::detail::roundBelowTwoToThe30<FloatType>(value) == expected) && // the general form
                       (tinymind::detail::roundBelowTwoToThe30<FloatType>(-value) == -expected) &&
                       (tinymind::detail::QTrainValue<FloatType>::round(value) == expected) &&
                       (tinymind::detail::QTrainValue<FloatType>::round(-value) == -expected);

    return right ? 0u : 1u;
}

BOOST_AUTO_TEST_CASE(qhostvalues_rounding_without_a_library)
{
    std::size_t wrong = 0;
    for (uint32_t bits = 0; bits < 0x4E800000u; bits += 1009u) // up to 2^30
    {
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        wrong += qhostvaluesRoundedWrongly(value);
    }
    for (int32_t whole = 0; whole < (1 << 24); whole += 7)
    {
        const float half = static_cast<float>(whole) + 0.5f;
        const double exactHalf = static_cast<double>(whole) + 0.5;
        wrong += qhostvaluesRoundedWrongly(static_cast<float>(whole));
        wrong += qhostvaluesRoundedWrongly(half);
        wrong += qhostvaluesRoundedWrongly(std::nextafter(half, 0.0f));
        wrong += qhostvaluesRoundedWrongly(std::nextafter(half, 1e9f));
        wrong += qhostvaluesRoundedWrongly(exactHalf);
        wrong += qhostvaluesRoundedWrongly(std::nextafter(exactHalf, 0.0));
        wrong += qhostvaluesRoundedWrongly(std::nextafter(exactHalf, 1e9));
        wrong += qhostvaluesRoundedWrongly(static_cast<long double>(exactHalf));
        wrong += qhostvaluesRoundedWrongly(std::nextafter(static_cast<long double>(exactHalf), 0.0L));
    }
    BOOST_TEST(wrong == 0u);

    // Past the limit a training step stops there, and a NaN is no step.
    typedef tinymind::detail::QTrainValue<float> TrainValue;
    BOOST_TEST(TrainValue::round(1e20f) == 1073741824);
    BOOST_TEST(TrainValue::round(-1e20f) == -1073741824);
    BOOST_TEST(TrainValue::round(-std::numeric_limits<float>::infinity()) == -1073741824);
    BOOST_TEST(TrainValue::round(std::numeric_limits<float>::quiet_NaN()) == 0);
}

BOOST_AUTO_TEST_CASE(qhostvalues_bridges_round_to_nearest)
{
    typedef tinymind::QValue<16, 16, true> Q;
    const float belowHalf = std::nextafter(0.5f, 0.0f);
    const int32_t raws[4] = {8388609, -8388609, 16777215, -16777215};
    for (std::size_t i = 0; i < 4; ++i)
    {
        Q value;
        value.setValue(raws[i]);
        BOOST_TEST(tinymind::floatToQValue<Q>(tinymind::qValueToFloat(value)).getValue() == raws[i]);
        BOOST_TEST(tinymind::affineQuantize<int32_t>(static_cast<float>(raws[i]), 1.0f, 0, INT32_MIN, INT32_MAX) == raws[i]);
    }
    BOOST_TEST(static_cast<int>(tinymind::affineQuantize<int8_t>(belowHalf, 1.0f, 0, -128, 127)) == 0);
    BOOST_TEST(static_cast<int>(tinymind::affineQuantize<int8_t>(-belowHalf, 1.0f, 0, -128, 127)) == 0);
    BOOST_TEST(static_cast<int>(tinymind::affineQuantize<int8_t>(0.5f, 1.0f, 0, -128, 127)) == 1);
    BOOST_TEST(static_cast<int>(tinymind::affineQuantize<int8_t>(-0.5f, 1.0f, 0, -128, 127)) == -1);
}

BOOST_AUTO_TEST_CASE(qhostvalues_anfis_rounds_to_nearest)
{
    // The weight's scale is 127 / 127 = 1, so the bias is the constant itself.
    const float belowHalf = std::nextafter(0.5f, 0.0f);
    const float coefficients[2] = {127.0f, belowHalf};
    const float constant = 8388609.0f;
    int8_t weights[2];
    int32_t bias = 0;
    tinymind::QAnfisRuleScale scale;
    tinymind::buildQAnfisConsequents(coefficients, &constant, 1, 2, 1.0f, 1.0f, weights, &bias, &scale);
    BOOST_TEST(static_cast<int>(weights[0]) == 127);
    BOOST_TEST(static_cast<int>(weights[1]) == 0);
    BOOST_TEST(bias == 8388609);

    int32_t grades[256];
    const float justUnderHalfAStep = belowHalf / static_cast<float>(1u << tinymind::QAnfisGradeBits);
    tinymind::buildQAnfisGradeLUT(1.0f, 0, [=](float) { return justUnderHalfAStep; }, grades);
    BOOST_TEST(grades[0] == 0);
}

BOOST_AUTO_TEST_CASE(qhostvalues_diag_gaussian_refuses_no_number)
{
    // A bias made from a NaN came out as INT32_MIN, a component that calls
    // every sample normal.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    int8_t meansOut[2];
    uint32_t precision[2];
    int32_t bias = 0;
    const auto build = [&](double mean, double variance, double weight, double scale, double floor)
    {
        const double means[2] = {0.0, mean};
        const double variances[2] = {1.0, variance};
        return tinymind::buildQDiagGaussianAnomaly(1, 2, means, variances, &weight, static_cast<float>(scale), 0, floor,
                                                   meansOut, precision, &bias);
    };
    BOOST_TEST(build(0.0, 1.0, 1.0, 0.1, 0.25));
    const double bad[3] = {nan, infinity, -infinity};
    for (std::size_t i = 0; i < 3; ++i)
    {
        BOOST_TEST(!build(bad[i], 1.0, 1.0, 0.1, 0.25), "mean " << bad[i]);
        BOOST_TEST(!build(0.0, 1.0, bad[i], 0.1, 0.25), "weight " << bad[i]);
        BOOST_TEST(!build(0.0, 1.0, 1.0, bad[i], 0.25), "scale " << bad[i]);
    }
    BOOST_TEST(!build(0.0, nan, 1.0, 0.1, 0.25));
    BOOST_TEST(!build(0.0, infinity, 1.0, 0.1, 0.25));
    BOOST_TEST(build(0.0, -infinity, 1.0, 0.1, 0.25)); // the floor
    BOOST_TEST(!build(0.0, 1.0, 1.0, 0.1, nan));
    BOOST_TEST(!build(0.0, 1.0, 1.0, 0.1, infinity));
    BOOST_TEST(!build(0.0, 0.0, 1.0, 0.1, 0.0));
    BOOST_TEST(!build(0.0, 1.0, 1.0, 0.0, 0.25));
    BOOST_TEST(!build(0.0, 1.0, 1.0, -0.1, 0.25));
    BOOST_TEST(!build(0.0, 1.0, -1e-300, 0.1, 0.25));
    // A component of weight 0 never wins.
    BOOST_TEST(build(0.0, 1.0, 0.0, 0.1, 0.25));
    BOOST_TEST(bias == INT32_MAX);
}

BOOST_AUTO_TEST_CASE(qhostvalues_full_gaussian_refuses_no_number)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    double workspace[6];
    int16_t whitening[3];
    int32_t offset[2];
    uint8_t shift = 0;
    int32_t bias = 0;
    const auto build = [&](double mean0, double mean1, double variance, double covariance, double weight, double scale,
                           double regularization)
    {
        const double means[2] = {mean0, mean1};
        const double covariances[4] = {1.0, covariance, covariance, variance};
        return tinymind::buildQGaussianAnomaly(1, 2, means, covariances, &weight, static_cast<float>(scale), 0,
                                               regularization, workspace, whitening, offset, &shift, &bias);
    };
    BOOST_TEST(build(0.0, 0.0, 1.0, 0.5, 1.0, 0.1, 0.01));
    const double bad[3] = {nan, infinity, -infinity};
    for (std::size_t i = 0; i < 3; ++i)
    {
        BOOST_TEST(!build(bad[i], 0.0, 1.0, 0.5, 1.0, 0.1, 0.01), "mean 0 " << bad[i]);
        BOOST_TEST(!build(0.0, bad[i], 1.0, 0.5, 1.0, 0.1, 0.01), "mean 1 " << bad[i]);
        BOOST_TEST(!build(0.0, 0.0, bad[i], 0.5, 1.0, 0.1, 0.01), "variance " << bad[i]);
        BOOST_TEST(!build(0.0, 0.0, 1.0, bad[i], 1.0, 0.1, 0.01), "covariance " << bad[i]);
        BOOST_TEST(!build(0.0, 0.0, 1.0, 0.5, bad[i], 0.1, 0.01), "weight " << bad[i]);
        BOOST_TEST(!build(0.0, 0.0, 1.0, 0.5, 1.0, bad[i], 0.01), "scale " << bad[i]);
        BOOST_TEST(!build(0.0, 0.0, 1.0, 0.5, 1.0, 0.1, bad[i]), "regularization " << bad[i]);
    }
    BOOST_TEST(!build(0.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.01));
    BOOST_TEST(!build(0.0, 0.0, 1.0, 0.5, 1.0, -0.1, 0.01));
    BOOST_TEST(!build(0.0, 0.0, 1.0, 0.5, -1e-300, 0.1, 0.01));
    // A finite mean far off the grid is still limited, not refused.
    BOOST_TEST(build(1e30, -1e30, 1.0, 0.5, 1.0, 0.1, 0.01));
    BOOST_TEST(offset[0] == (1 << 30));
    BOOST_TEST(offset[1] == -(1 << 30));
    // A component of weight 0 never wins.
    BOOST_TEST(build(0.0, 0.0, 1.0, 0.5, 0.0, 0.1, 0.01));
    BOOST_TEST(bias == INT32_MAX);
}

BOOST_AUTO_TEST_CASE(qhostvalues_no_number_gives_zero)
{
    // A caller who ignores a builder's result gets 0 for a NaN, or the end of
    // the range nearest to it, on every machine; converting one is undefined.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float coefficients[2] = {nan, 1.0f};
    const float constant = 1.0f;
    int8_t weights[2] = {5, 5};
    int32_t bias = 0;
    tinymind::QAnfisRuleScale scale;
    tinymind::buildQAnfisConsequents(coefficients, &constant, 1, 2, 0.1f, 0.1f, weights, &bias, &scale);
    BOOST_TEST(static_cast<int>(weights[0]) == 0);
    BOOST_TEST(static_cast<int>(weights[1]) == 127);

    int8_t codes[2] = {5, 5};
    float channelScale = 0.0f;
    tinymind::quantizeInt4PerChannel(coefficients, 1, 2, codes, &channelScale);
    // A channel with a NaN has no scale, so none of its weights has a code.
    BOOST_TEST(std::isnan(channelScale));
    BOOST_TEST(static_cast<int>(codes[0]) == 0);
    BOOST_TEST(static_cast<int>(codes[1]) == 0);

    int8_t lut[tinymind::kQActivationLUTSize];
    lut[0] = 5;
    tinymind::buildQGeluLUT(nan, 0, 0.1f, 0, false, lut);
    BOOST_TEST(static_cast<int>(lut[0]) == 0);
    lut[0] = 5;
    tinymind::buildQEluLUT(nan, 0, 0.1f, 0, 1.0f, lut);
    BOOST_TEST(static_cast<int>(lut[0]) == 0);
    int16_t lut16[tinymind::kQActivationLUT16Size];
    lut16[0] = 5;
    tinymind::buildQTanhLUT16(static_cast<double>(nan), 0, 1.0 / 32768.0, lut16);
    BOOST_TEST(lut16[0] == 0);
    int32_t expLut[tinymind::kQSoftmaxExpLUTSize];
    expLut[0] = 5;
    tinymind::buildQSoftmaxExpLUT(nan, expLut);
    BOOST_TEST(expLut[0] == 0);
}
