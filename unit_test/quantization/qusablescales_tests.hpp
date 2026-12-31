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

// Every host-side builder that writes through a pointer or a reference returns
// false for a scale that is not finite and above zero, whichever scale it is,
// and for a NaN or an infinity among the values it converts. What it writes is
// defined all the same: this suite also runs under UBSan and MSan.
//
// Included from quantization_unit_test.cpp.

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

namespace usable_scales_tests
{
    typedef std::function<bool(const std::vector<double>&)> Builder;

    static float f(const double x)
    {
        return static_cast<float>(x);
    }

    // The first numScales arguments are scales; the others may be any finite number.
    static void check(const char* name, const std::size_t numScales, const std::size_t numValues, const Builder& build)
    {
        const std::vector<double> good(numScales + numValues, 0.5);
        BOOST_TEST(build(good), name << ": good arguments");

        const double inf = std::numeric_limits<double>::infinity();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double notFinite[] = {inf, -inf, nan};
        const double notPositive[] = {0.0, -0.0, -0.5, -static_cast<double>(std::numeric_limits<float>::denorm_min())};
        // The first and the last float that can be a scale.
        const double extreme[] = {std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max()};
        for (std::size_t i = 0; i < good.size(); ++i)
        {
            std::vector<double> args(good);
            for (const double x : notFinite)
            {
                args[i] = x;
                BOOST_TEST(!build(args), name << ": argument " << i << " = " << x);
            }
            for (const double x : notPositive)
            {
                args[i] = x;
                BOOST_TEST(build(args) == (i >= numScales), name << ": argument " << i << " = " << x);
            }
            for (const double x : extreme)
            {
                if (i < numScales)
                {
                    args[i] = x;
                    BOOST_TEST(build(args), name << ": argument " << i << " = " << x);
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(usable_scale_is_finite_and_positive)
{
    using tinymind::isUsableScale;
    BOOST_TEST(isUsableScale(std::numeric_limits<double>::denorm_min()));
    BOOST_TEST(isUsableScale(1.0));
    BOOST_TEST(isUsableScale(std::numeric_limits<double>::max()));
    BOOST_TEST(!isUsableScale(0.0));
    BOOST_TEST(!isUsableScale(-std::numeric_limits<double>::denorm_min()));
    BOOST_TEST(!isUsableScale(std::numeric_limits<double>::infinity()));
    BOOST_TEST(!isUsableScale(-std::numeric_limits<double>::infinity()));
    BOOST_TEST(!isUsableScale(std::numeric_limits<double>::quiet_NaN()));
    // The scale of an empty range is 1, that of a range with a NaN is a NaN.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    BOOST_TEST(isUsableScale(tinymind::computeAffineParamsAsymmetric(0.0f, 0.0f, -128, 127).scale));
    BOOST_TEST(!isUsableScale(tinymind::computeAffineParamsAsymmetric(0.0f, nan, -128, 127).scale));
}

BOOST_AUTO_TEST_CASE(activation_builders_refuse_unusable_scales)
{
    using namespace usable_scales_tests;
    typedef std::vector<double> Args;
    int8_t lut[tinymind::kQActivationLUTSize];
    int16_t lut16[tinymind::kQActivationLUT16Size];
    int32_t multiplier = 0;
    int32_t shift = 0;
    check("sigmoid", 2, 0, [&](const Args& a) { return tinymind::buildQSigmoidLUT(f(a[0]), 0, f(a[1]), 0, lut); });
    check("tanh", 2, 0, [&](const Args& a) { return tinymind::buildQTanhLUT(f(a[0]), 0, f(a[1]), 0, lut); });
    check("GELU", 2, 0, [&](const Args& a) { return tinymind::buildQGeluLUT(f(a[0]), 0, f(a[1]), 0, false, lut); });
    check("GELU, tanh", 2, 0, [&](const Args& a) { return tinymind::buildQGeluLUT(f(a[0]), 0, f(a[1]), 0, true, lut); });
    check("ELU", 2, 1, [&](const Args& a) { return tinymind::buildQEluLUT(f(a[0]), 0, f(a[1]), 0, f(a[2]), lut); });
    check("sigmoid, int16", 2, 0, [&](const Args& a) { return tinymind::buildQSigmoidLUT16(a[0], 0, a[1], lut16); });
    check("tanh, int16", 2, 0, [&](const Args& a) { return tinymind::buildQTanhLUT16(a[0], 0, a[1], lut16); });
    check("sigmoid, int16 multiplier", 1, 0, [&](const Args& a) { return tinymind::buildQSigmoidInt16Params(f(a[0]), multiplier, shift); });
    check("tanh, int16 multiplier", 1, 0, [&](const Args& a) { return tinymind::buildQTanhInt16Params(f(a[0]), multiplier, shift); });
}

BOOST_AUTO_TEST_CASE(layer_builders_refuse_unusable_scales)
{
    using namespace usable_scales_tests;
    typedef std::vector<double> Args;
    double table[256];
    check("detection half sizes", 2, 0, [&](const Args& a) { return tinymind::buildQDetectionHalfSizeTable(f(a[0]), 0, f(a[1]), table); });
    check("detection centers", 2, 0, [&](const Args& a) { return tinymind::buildQDetectionCenterTable(f(a[0]), 0, f(a[1]), table); });

    int32_t out[4];
    int32_t multiplier = 0;
    int32_t shift = 0;
    check("layer norm", 1, 0, [&](const Args& a) { return tinymind::buildQLayerNormOutputParams(f(a[0]), multiplier, shift); });
    check("layer norm beta", 1, 2, [&](const Args& a)
    {
        const float beta[2] = {f(a[1]), f(a[2])};
        return tinymind::quantizeLayerNormBeta(beta, 2, f(a[0]), out);
    });

    int32_t expLut[tinymind::kQSoftmaxExpLUTSize];
    int32_t diffMin = 0;
    check("softmax exp", 1, 0, [&](const Args& a) { return tinymind::buildQSoftmaxExpLUT(f(a[0]), expLut); });
    check("softmax", 2, 0, [&](const Args& a) { return tinymind::buildQSoftmaxFixedPointParams(a[0], a[1], multiplier, shift, diffMin); });
    check("softmax, int16", 2, 0, [&](const Args& a) { return tinymind::buildQSoftmaxInt16Params(a[0], a[1], multiplier, shift); });

    check("batch norm", 2, 3, [&](const Args& a)
    {
        const float gamma[2] = {f(a[2]), 0.5f};
        const float beta[2] = {0.5f, f(a[3])};
        const float mean[2] = {f(a[4]), 0.5f};
        const float variance[2] = {1.0f, 1.0f};
        tinymind::QBatchNormChannelParams params[2];
        return tinymind::buildQBatchNormChannelParams(gamma, beta, mean, variance, 0.0f, f(a[0]), f(a[1]), 2, params);
    });
    // A variance without a standard deviation.
    const float one = 1.0f;
    const float variances[] = {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN()};
    for (const float variance : variances)
    {
        tinymind::QBatchNormChannelParams params;
        BOOST_TEST(!tinymind::buildQBatchNormChannelParams(&one, &one, &one, &variance, 0.0f, 0.5f, 0.5f, 1, &params));
    }
}

BOOST_AUTO_TEST_CASE(recurrent_builders_refuse_unusable_scales)
{
    using namespace usable_scales_tests;
    typedef std::vector<double> Args;
    check("LSTM", 12, 0, [&](const Args& a)
    {
        tinymind::QLSTMScales s;
        s.input_scale = f(a[0]);
        s.hidden_scale = f(a[1]);
        s.cell_scale = f(a[2]);
        s.lut_input_scale = f(a[3]);
        for (std::size_t g = 0; g < 4; ++g)
        {
            s.w_input_scale[g] = f(a[4 + g]);
            s.w_recurrent_scale[g] = f(a[8 + g]);
        }
        tinymind::QLSTMParams params;
        return tinymind::buildQLSTMParams(s, params);
    });
    check("GRU", 9, 0, [&](const Args& a)
    {
        tinymind::QGRUScales s;
        s.input_scale = f(a[0]);
        s.hidden_scale = f(a[1]);
        s.lut_input_scale = f(a[2]);
        for (std::size_t g = 0; g < 3; ++g)
        {
            s.w_input_scale[g] = f(a[3 + g]);
            s.w_recurrent_scale[g] = f(a[6 + g]);
        }
        tinymind::QGRUParams params;
        return tinymind::buildQGRUParams(s, params);
    });
    check("CfC", 9, 1, [&](const Args& a)
    {
        const tinymind::QCfCScales s = {f(a[0]), f(a[1]), f(a[2]), f(a[3]), f(a[4]), f(a[5]), f(a[6]), f(a[7]), f(a[8]), a[9]};
        tinymind::QCfCParams params;
        return tinymind::buildQCfCParams(s, params);
    });

    int32_t out[4];
    check("LSTM biases", 1, 4, [&](const Args& a)
    {
        const float bias[4] = {f(a[1]), f(a[2]), f(a[3]), f(a[4])};
        return tinymind::quantizeQLSTMBiases(bias, 1, f(a[0]), out);
    });
    check("GRU biases", 1, 3, [&](const Args& a)
    {
        const float bias[3] = {f(a[1]), f(a[2]), f(a[3])};
        return tinymind::quantizeQGRUBiases(bias, 1, f(a[0]), out);
    });
    check("CfC biases", 1, 2, [&](const Args& a)
    {
        const float bias[2] = {f(a[1]), f(a[2])};
        return tinymind::quantizeQCfCBias(bias, 2, f(a[0]), out);
    });
    check("CfC time biases", 1, 3, [&](const Args& a)
    {
        const float biasA = f(a[1]);
        const float biasB = f(a[2]);
        return tinymind::quantizeQCfCTimeBias(&biasA, &biasB, 1, a[3], f(a[0]), out);
    });
}

BOOST_AUTO_TEST_CASE(state_space_and_anfis_builders_refuse_unusable_scales)
{
    using namespace usable_scales_tests;
    typedef std::vector<double> Args;
    int32_t m[4][2];
    int32_t s[4][2];
    check("state space", 3, 4, [&](const Args& a)
    {
        // The value under test is in the last channel.
        const float ca[2] = {0.5f, f(a[3])};
        const float cb[2] = {0.5f, f(a[4])};
        const float cc[2] = {0.5f, f(a[5])};
        const float cd[2] = {0.5f, f(a[6])};
        return tinymind::buildQSSMParams(ca, cb, cc, cd, f(a[0]), f(a[1]), f(a[2]), 2,
                                         m[0], s[0], m[1], s[1], m[2], s[2], m[3], s[3]);
    });
    check("selective gate", 1, 2, [&](const Args& a)
    {
        const float wg[2] = {0.5f, f(a[1])};
        const float bg[2] = {0.5f, f(a[2])};
        return tinymind::buildQSelectiveGateParams(wg, bg, f(a[0]), 2, m[0], s[0], m[1]);
    });

    uint16_t grades[256];
    check("ANFIS grades", 1, 0, [&](const Args& a)
    {
        return tinymind::buildQAnfisGradeLUT(f(a[0]), 0, [](const float x) { return std::exp(-x * x); }, grades);
    });
    check("ANFIS consequents", 2, 4, [&](const Args& a)
    {
        const float coefficients[4] = {f(a[2]), 0.5f, 0.5f, f(a[3])};
        const float constants[2] = {f(a[4]), f(a[5])};
        int8_t weights[4];
        int32_t biases[2];
        tinymind::QAnfisRuleScale scales[2];
        return tinymind::buildQAnfisConsequents(coefficients, constants, 2, 2, f(a[0]), f(a[1]), weights, biases, scales);
    });
}
