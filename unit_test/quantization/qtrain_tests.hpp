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

// qtrain.hpp's backward passes and sparse updates against PyTorch's autograd
// on the dequantized layers and pools (gen_qtrain_golden.py), in double and
// float; the
// Q16.16 path against double on exactly representable values; the
// saturation mask; the rounding; and int8 layers that learn a target through
// their biases alone and through two weight channels. Included from
// quantization_unit_test.cpp, which supplies Boost.Test, <cmath>,
// <algorithm>, <type_traits> and <vector>.

#include "portable_test_random.hpp"
#include "qtrain.hpp"
#include "qtrain_golden.hpp"

namespace qtrain_test
{
    typedef ::tinymind::QValue<16, 16, true> Q16;

    // A QValue built from a double reads it as raw LSBs, so Q16.16 values
    // go through qbridge's float conversion (exact for the values used here).
    template<typename ValueType>
    ValueType toValue(const double value)
    {
        return static_cast<ValueType>(value);
    }

    template<>
    Q16 toValue<Q16>(const double value)
    {
        return ::tinymind::floatToQValue<Q16>(static_cast<float>(value));
    }

    template<typename ValueType>
    struct Scales
    {
        std::vector<ValueType> weight;
        std::vector<ValueType> inverseWeight;
        ::tinymind::QTrainScales<ValueType> view;

        Scales(const double inputScale, const double* weightScales, const std::size_t count)
            : weight(count), inverseWeight(count)
        {
            for (std::size_t c = 0; c < count; ++c)
            {
                weight[c] = toValue<ValueType>(weightScales[c]);
                inverseWeight[c] = toValue<ValueType>(1.0 / weightScales[c]);
            }
            view.inputScale = toValue<ValueType>(inputScale);
            view.inverseInputScale = toValue<ValueType>(1.0 / inputScale);
            view.weightScales = weight.data();
            view.inverseWeightScales = inverseWeight.data();
        }
    };

    // Runs one golden case through Backward in ValueType: the input deltas
    // must match to a relative tolerance, the integer parameters to within
    // slack LSBs (0 in double, where every step is far from a tie).
    template<typename Backward, typename ValueType>
    void runGolden(const qtrain_golden::Case& golden, const double tolerance, const int slack)
    {
        Scales<ValueType> scales(golden.inputScale, golden.weightScales, golden.channelsOut);
        std::vector<ValueType> deltas(golden.outputSize);
        for (std::size_t k = 0; k < golden.outputSize; ++k)
        {
            deltas[k] = static_cast<ValueType>(golden.outputDeltas[k]);
        }
        std::vector<ValueType> inputDeltas(golden.inputSize, static_cast<ValueType>(99));
        std::vector<int8_t> weights(golden.weights, golden.weights + golden.weightCount);
        std::vector<int32_t> biases(golden.biases, golden.biases + golden.channelsOut);
        const ValueType learningRate = static_cast<ValueType>(golden.learningRate);

        Backward::inputDeltas(weights.data(), scales.view, deltas.data(), inputDeltas.data());
        Backward::updateBiases(biases.data(), scales.view, deltas.data(), learningRate);
        Backward::updateWeights(weights.data(), golden.input, golden.inputZeroPoint, scales.view, deltas.data(),
                                learningRate, golden.channels, golden.channelCount);

        std::size_t inputMismatches = 0;
        for (std::size_t k = 0; k < golden.inputSize; ++k)
        {
            const double expected = golden.expectedInputDeltas[k];
            if (std::fabs(static_cast<double>(inputDeltas[k]) - expected) > tolerance * (1.0 + std::fabs(expected)))
            {
                ++inputMismatches;
            }
        }
        BOOST_TEST(inputMismatches == 0u);

        // A second call with accumulate adds the same deltas again.
        Backward::inputDeltas(golden.weights, scales.view, deltas.data(), inputDeltas.data(), true);
        std::size_t doubledMismatches = 0;
        for (std::size_t k = 0; k < golden.inputSize; ++k)
        {
            const double expected = 2.0 * golden.expectedInputDeltas[k];
            if (std::fabs(static_cast<double>(inputDeltas[k]) - expected) > 2.0 * tolerance * (1.0 + std::fabs(expected)))
            {
                ++doubledMismatches;
            }
        }
        BOOST_TEST(doubledMismatches == 0u);

        int worstWeight = 0;
        std::size_t changed = 0;
        for (std::size_t k = 0; k < golden.weightCount; ++k)
        {
            worstWeight = std::max(worstWeight, std::abs(static_cast<int>(weights[k]) - golden.expectedWeights[k]));
            changed += (weights[k] != golden.weights[k]) ? 1u : 0u;
        }
        BOOST_TEST(worstWeight <= slack);
        BOOST_TEST(changed > 0u);

        int64_t worstBias = 0;
        for (std::size_t c = 0; c < golden.channelsOut; ++c)
        {
            const int64_t difference = static_cast<int64_t>(biases[c]) - golden.expectedBiases[c];
            worstBias = std::max(worstBias, (difference < 0) ? -difference : difference);
        }
        BOOST_TEST(worstBias <= static_cast<int64_t>(slack));
    }

}

BOOST_AUTO_TEST_CASE(qtrain_pointwise_matches_autograd)
{
    using namespace qtrain_golden;
    // Dense goes through QBackward of the layer type the importers emit for a
    // Gemm, the other two through QPointwiseBackward directly.
    typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, dense::InChannels,
                                                 dense::OutChannels> DenseLayer;
    qtrain_test::runGolden<::tinymind::QBackward<DenseLayer, double>, double>(dense::kCase, 1e-12, 0);
    qtrain_test::runGolden<::tinymind::QPointwiseBackward<double, pointwise_pixels::Pixels, pointwise_pixels::InChannels,
                                                        pointwise_pixels::OutChannels>,
                           double>(pointwise_pixels::kCase, 1e-12, 0);
    qtrain_test::runGolden<::tinymind::QPointwiseBackward<double, dense_saturate::Pixels, dense_saturate::InChannels,
                                                        dense_saturate::OutChannels>,
                           double>(dense_saturate::kCase, 1e-12, 0);
}

BOOST_AUTO_TEST_CASE(qtrain_depthwise_matches_autograd)
{
    using namespace qtrain_golden;
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, depthwise_padded::H, depthwise_padded::W,
                                       depthwise_padded::Channels, depthwise_padded::KH, depthwise_padded::KW,
                                       depthwise_padded::StrideH, depthwise_padded::StrideW, depthwise_padded::PadTop,
                                       depthwise_padded::PadBottom, depthwise_padded::PadLeft,
                                       depthwise_padded::PadRight> PaddedLayer;
    qtrain_test::runGolden<::tinymind::QBackward<PaddedLayer, double>, double>(depthwise_padded::kCase, 1e-12, 0);

    namespace s = depthwise_strided;
    qtrain_test::runGolden<::tinymind::QDepthwiseBackward<double, s::H, s::W, s::Channels, s::KH, s::KW, s::StrideH,
                                                        s::StrideW, s::PadTop, s::PadBottom, s::PadLeft, s::PadRight>,
                           double>(s::kCase, 1e-12, 0);
}

BOOST_AUTO_TEST_CASE(qtrain_conv_matches_autograd)
{
    using namespace qtrain_golden;
    namespace a = conv_padded;
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, a::H, a::W, a::InChannels, a::KH, a::KW,
                                          a::StrideH, a::StrideW, a::Filters, a::PadTop, a::PadBottom, a::PadLeft,
                                          a::PadRight> PaddedLayer;
    qtrain_test::runGolden<::tinymind::QBackward<PaddedLayer, double>, double>(a::kCase, 1e-12, 0);

    namespace b = conv_strided;
    typedef ::tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, b::H, b::W, b::InChannels, b::KH, b::KW, b::StrideH,
                                b::StrideW, b::Filters, b::PadTop, b::PadBottom, b::PadLeft, b::PadRight> StridedLayer;
    qtrain_test::runGolden<::tinymind::QBackward<StridedLayer, double>, double>(b::kCase, 1e-12, 0);
}

namespace qtrain_test
{
    // updateWeights with entries at and past the channel count appended to
    // the channel list must leave the weights as the in-range list alone
    // does, and must not write past them: the guard bytes after the weights
    // stay put. The scales are sized to the channel count, so a read past
    // them is an out-of-bounds read under ASan.
    template<typename Backward>
    void runOutOfRangeChannels(const qtrain_golden::Case& golden)
    {
        const std::size_t guard = 64;
        const int8_t sentinel = 0x5A;
        Scales<double> scales(golden.inputScale, golden.weightScales, golden.channelsOut);
        std::vector<uint16_t> inRange;
        if (golden.channels != nullptr)
        {
            inRange.assign(golden.channels, golden.channels + golden.channelCount);
        }
        else
        {
            for (std::size_t c = 0; c < golden.channelsOut; ++c)
            {
                inRange.push_back(static_cast<uint16_t>(c));
            }
        }
        std::vector<uint16_t> withExtra(inRange);
        withExtra.insert(withExtra.begin() + 1, static_cast<uint16_t>(golden.channelsOut));
        withExtra.push_back(static_cast<uint16_t>(golden.channelsOut + 7));
        withExtra.push_back(static_cast<uint16_t>(0xFFFF));

        std::vector<int8_t> expected(golden.weights, golden.weights + golden.weightCount);
        expected.resize(golden.weightCount + guard, sentinel);
        std::vector<int8_t> got(expected);
        const double learningRate = golden.learningRate;
        Backward::updateWeights(expected.data(), golden.input, golden.inputZeroPoint, scales.view,
                                golden.outputDeltas, learningRate, inRange.data(), inRange.size());
        Backward::updateWeights(got.data(), golden.input, golden.inputZeroPoint, scales.view,
                                golden.outputDeltas, learningRate, withExtra.data(), withExtra.size());
        BOOST_TEST(got == expected);
        std::size_t guardChanged = 0;
        for (std::size_t k = golden.weightCount; k < got.size(); ++k)
        {
            guardChanged += (got[k] != sentinel) ? 1u : 0u;
        }
        BOOST_TEST(guardChanged == 0u);
    }
}

BOOST_AUTO_TEST_CASE(qtrain_out_of_range_channels_are_skipped)
{
    using namespace qtrain_golden;
    qtrain_test::runOutOfRangeChannels<::tinymind::QPointwiseBackward<double, dense::Pixels, dense::InChannels,
                                                                     dense::OutChannels> >(dense::kCase);
    namespace s = depthwise_strided;
    qtrain_test::runOutOfRangeChannels<::tinymind::QDepthwiseBackward<double, s::H, s::W, s::Channels, s::KH, s::KW,
                                                                     s::StrideH, s::StrideW, s::PadTop, s::PadBottom,
                                                                     s::PadLeft, s::PadRight> >(s::kCase);
    namespace b = conv_strided;
    typedef ::tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, b::H, b::W, b::InChannels, b::KH, b::KW, b::StrideH,
                                b::StrideW, b::Filters, b::PadTop, b::PadBottom, b::PadLeft, b::PadRight> StridedLayer;
    qtrain_test::runOutOfRangeChannels<::tinymind::QBackward<StridedLayer, double> >(b::kCase);
}

namespace qtrain_test
{
    template<typename Backward>
    void runMaxPool(const qtrain_golden::PoolCase& golden)
    {
        std::vector<double> inputDeltas(golden.inputSize, 99.0);
        Backward::inputDeltas(golden.input, golden.output, golden.outputDeltas, inputDeltas.data());
        std::size_t mismatches = 0;
        for (std::size_t k = 0; k < golden.inputSize; ++k)
        {
            mismatches += (std::fabs(inputDeltas[k] - golden.expectedInputDeltas[k]) > 1e-12) ? 1u : 0u;
        }
        BOOST_TEST(mismatches == 0u);
        Backward::inputDeltas(golden.input, golden.output, golden.outputDeltas, inputDeltas.data(), true);
        for (std::size_t k = 0; k < golden.inputSize; ++k)
        {
            mismatches += (std::fabs(inputDeltas[k] - 2.0 * golden.expectedInputDeltas[k]) > 1e-12) ? 1u : 0u;
        }
        BOOST_TEST(mismatches == 0u);
    }

    template<typename Backward>
    void runAvgPool(const qtrain_golden::PoolCase& golden)
    {
        std::vector<double> inputDeltas(golden.inputSize, 99.0);
        Backward::inputDeltas(golden.outputDeltas, inputDeltas.data());
        std::size_t mismatches = 0;
        for (std::size_t k = 0; k < golden.inputSize; ++k)
        {
            mismatches += (std::fabs(inputDeltas[k] - golden.expectedInputDeltas[k]) > 1e-12) ? 1u : 0u;
        }
        BOOST_TEST(mismatches == 0u);
        Backward::inputDeltas(golden.outputDeltas, inputDeltas.data(), true);
        for (std::size_t k = 0; k < golden.inputSize; ++k)
        {
            mismatches += (std::fabs(inputDeltas[k] - 2.0 * golden.expectedInputDeltas[k]) > 1e-12) ? 1u : 0u;
        }
        BOOST_TEST(mismatches == 0u);
    }
}

BOOST_AUTO_TEST_CASE(qtrain_pools_match_autograd)
{
    // The max pools' inputs hold ties, which both route to the first
    // maximum of the window.
    using namespace qtrain_golden;
    namespace m = maxpool;
    qtrain_test::runMaxPool<::tinymind::QMaxPoolBackward<double, m::H, m::W, m::Channels, m::KH, m::KW, m::StrideH,
                                                         m::StrideW, m::PadTop, m::PadBottom, m::PadLeft,
                                                         m::PadRight> >(m::kCase);
    namespace mp = maxpool_padded;
    qtrain_test::runMaxPool<::tinymind::QMaxPoolBackward<double, mp::H, mp::W, mp::Channels, mp::KH, mp::KW,
                                                         mp::StrideH, mp::StrideW, mp::PadTop, mp::PadBottom,
                                                         mp::PadLeft, mp::PadRight> >(mp::kCase);
    namespace ap = avgpool_padded;
    qtrain_test::runAvgPool<::tinymind::QAvgPoolBackward<double, ap::H, ap::W, ap::Channels, ap::KH, ap::KW,
                                                         ap::StrideH, ap::StrideW, ap::PadTop, ap::PadBottom,
                                                         ap::PadLeft, ap::PadRight> >(ap::kCase);
    namespace g = global_avgpool;
    qtrain_test::runAvgPool<::tinymind::QAvgPoolBackward<double, g::H, g::W, g::Channels, g::KH, g::KW, g::StrideH,
                                                         g::StrideW, g::PadTop, g::PadBottom, g::PadLeft,
                                                         g::PadRight> >(g::kCase);
}

BOOST_AUTO_TEST_CASE(qtrain_float_matches_autograd)
{
    // In float the sums round differently, so a step near a tie may land one
    // LSB away.
    using namespace qtrain_golden;
    qtrain_test::runGolden<::tinymind::QPointwiseBackward<float, dense::Pixels, dense::InChannels, dense::OutChannels>,
                           float>(dense::kCase, 1e-5, 1);
    namespace s = depthwise_strided;
    qtrain_test::runGolden<::tinymind::QDepthwiseBackward<float, s::H, s::W, s::Channels, s::KH, s::KW, s::StrideH,
                                                        s::StrideW, s::PadTop, s::PadBottom, s::PadLeft, s::PadRight>,
                           float>(s::kCase, 1e-5, 1);
}

BOOST_AUTO_TEST_CASE(qtrain_backward_selects_layer)
{
    typedef ::tinymind::QDense<int8_t, int8_t, int32_t, int8_t, 7, 3> Dense;
    typedef ::tinymind::QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, 2, 3, 5, 4> Pointwise;
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 6, 6, 2, 3, 3, 2, 2, 1, 1, 1, 1> Depthwise;
    BOOST_TEST((std::is_base_of<::tinymind::QPointwiseBackward<double, 1, 7, 3>,
                                ::tinymind::QBackward<Dense, double> >::value));
    BOOST_TEST((std::is_base_of<::tinymind::QPointwiseBackward<double, 6, 5, 4>,
                                ::tinymind::QBackward<Pointwise, double> >::value));
    BOOST_TEST((std::is_base_of<::tinymind::QDepthwiseBackward<double, 6, 6, 2, 3, 3, 2, 2, 1, 1, 1, 1>,
                                ::tinymind::QBackward<Depthwise, double> >::value));
    const std::size_t oh = ::tinymind::QBackward<Depthwise, double>::OutputHeight;
    const std::size_t ow = ::tinymind::QBackward<Depthwise, double>::OutputWidth;
    const std::size_t layerOh = Depthwise::OutputHeight;
    const std::size_t layerOw = Depthwise::OutputWidth;
    BOOST_TEST(oh == layerOh);
    BOOST_TEST(ow == layerOw);
}

BOOST_AUTO_TEST_CASE(qtrain_qvalue_matches_double)
{
    // Power-of-two scales and deltas on a 1/64 grid keep every product exact
    // in Q16.16, so Q16.16 and double must agree to the bit.
    const std::size_t Pixels = 2, In = 3, Out = 2;
    typedef ::tinymind::QPointwiseBackward<qtrain_test::Q16, 2, 3, 2> QBack;
    typedef ::tinymind::QPointwiseBackward<double, 2, 3, 2> DBack;
    const int8_t weights[Out * In] = {12, -7, 100, -127, 3, 64};
    const int8_t input[Pixels * In] = {-128, 5, 77, 20, -3, 0};
    const double deltaValues[Pixels * Out] = {0.25, -0.5, 1.0 / 64.0, 0.75};
    const double weightScales[Out] = {1.0 / 128.0, 1.0 / 32.0};

    qtrain_test::Scales<qtrain_test::Q16> qScales(0.0625, weightScales, Out);
    qtrain_test::Scales<double> dScales(0.0625, weightScales, Out);
    qtrain_test::Q16 qDeltas[Pixels * Out];
    for (std::size_t k = 0; k < Pixels * Out; ++k)
    {
        qDeltas[k] = qtrain_test::toValue<qtrain_test::Q16>(deltaValues[k]);
    }

    qtrain_test::Q16 qIn[Pixels * In];
    double dIn[Pixels * In];
    QBack::inputDeltas(weights, qScales.view, qDeltas, qIn);
    DBack::inputDeltas(weights, dScales.view, deltaValues, dIn);
    for (std::size_t k = 0; k < Pixels * In; ++k)
    {
        BOOST_TEST(static_cast<double>(qIn[k].getValue()) / 65536.0 == dIn[k]);
    }

    int32_t qBiases[Out] = {1000, -1000};
    int32_t dBiases[Out] = {1000, -1000};
    int8_t qWeights[Out * In];
    int8_t dWeights[Out * In];
    std::copy(weights, weights + Out * In, qWeights);
    std::copy(weights, weights + Out * In, dWeights);
    const qtrain_test::Q16 qRate = qtrain_test::toValue<qtrain_test::Q16>(0.5);
    QBack::updateBiases(qBiases, qScales.view, qDeltas, qRate);
    DBack::updateBiases(dBiases, dScales.view, deltaValues, 0.5);
    QBack::updateWeights(qWeights, input, -1, qScales.view, qDeltas, qRate, nullptr, 0);
    DBack::updateWeights(dWeights, input, -1, dScales.view, deltaValues, 0.5, nullptr, 0);
    for (std::size_t c = 0; c < Out; ++c)
    {
        BOOST_TEST(qBiases[c] == dBiases[c]);
        BOOST_TEST(qBiases[c] != (c == 0 ? 1000 : -1000));
    }
    std::size_t changed = 0;
    for (std::size_t k = 0; k < Out * In; ++k)
    {
        BOOST_TEST(qWeights[k] == dWeights[k]);
        changed += (qWeights[k] != weights[k]) ? 1u : 0u;
    }
    BOOST_TEST(changed > 0u);
}

BOOST_AUTO_TEST_CASE(qtrain_round_half_away_from_zero)
{
    typedef ::tinymind::detail::QTrainValue<double> D;
    typedef ::tinymind::detail::QTrainValue<qtrain_test::Q16> Q;
    BOOST_TEST(D::round(2.5) == 3);
    BOOST_TEST(D::round(-2.5) == -3);
    BOOST_TEST(D::round(2.4999) == 2);
    BOOST_TEST(D::round(-0.49) == 0);
    BOOST_TEST(D::round(1.0e15) == 1073741824LL);
    BOOST_TEST(D::round(-1.0e15) == -1073741824LL);
    BOOST_TEST(D::round(1073741823.4) == 1073741823LL);
    BOOST_TEST(Q::round(qtrain_test::toValue<qtrain_test::Q16>(2.5)) == 3);
    BOOST_TEST(Q::round(qtrain_test::toValue<qtrain_test::Q16>(-2.5)) == -3);
    BOOST_TEST(Q::round(qtrain_test::toValue<qtrain_test::Q16>(-0.25)) == 0);
    BOOST_TEST(Q::round(qtrain_test::toValue<qtrain_test::Q16>(-1.75)) == -2);
    BOOST_TEST(Q::round(qtrain_test::toValue<qtrain_test::Q16>(7.0)) == 7);

    // A product beyond the format's range still rounds to the right integer:
    // a bias step in its integer units is a real step over a tiny scale.
    const qtrain_test::Q16 big = qtrain_test::toValue<qtrain_test::Q16>(300.5);
    const qtrain_test::Q16 factor = qtrain_test::toValue<qtrain_test::Q16>(400.0);
    BOOST_TEST(Q::roundProduct(big, factor) == 120200);
    BOOST_TEST(Q::roundProduct(qtrain_test::toValue<qtrain_test::Q16>(-0.75), qtrain_test::toValue<qtrain_test::Q16>(2.0)) == -2);
    BOOST_TEST(Q::roundProduct(qtrain_test::toValue<qtrain_test::Q16>(-0.25), qtrain_test::toValue<qtrain_test::Q16>(1.5)) == 0);
    BOOST_TEST(D::roundProduct(-1.25, 2.0) == -3);
    int32_t wideBias = 0;
    ::tinymind::detail::qTrainStepBias(wideBias, big, qtrain_test::toValue<qtrain_test::Q16>(2.0), factor);
    BOOST_TEST(wideBias == 240400);

    int8_t weight = 120;
    ::tinymind::detail::qTrainStepWeight(weight, 30.0, 1.0);
    BOOST_TEST(weight == 127);
    weight = -120;
    ::tinymind::detail::qTrainStepWeight(weight, -30.0, 1.0);
    BOOST_TEST(weight == -127);
    int32_t bias = INT32_MIN + 5;
    ::tinymind::detail::qTrainStepBias(bias, -100.0, 1.0, 1.0);
    BOOST_TEST(bias == INT32_MIN);
}

BOOST_AUTO_TEST_CASE(qtrain_mask_saturated_deltas)
{
    // A fused ReLU: qmin is the zero point. Channel 1 clamps to [-100, 90].
    const ::tinymind::Requantizer<int32_t, int8_t> rqs[2] = {
        {1073741824, 0, -128, -128, 127},
        {1073741824, 0, 0, -100, 90},
    };
    const int8_t output[6] = {-128, -100, 5, 90, 127, 3};
    double deltas[6] = {1, 2, 3, 4, 5, 6};
    ::tinymind::qMaskSaturatedDeltas(output, rqs, 3, 2, deltas);
    const double expected[6] = {0, 0, 3, 0, 0, 6};
    for (std::size_t k = 0; k < 6; ++k)
    {
        BOOST_TEST(deltas[k] == expected[k]);
    }

    double boundDeltas[4] = {1, 2, 3, 4};
    const int8_t reluOutput[4] = {-128, -127, 0, 127};
    ::tinymind::qMaskClampedDeltas<int8_t, double>(reluOutput, -128, 127, 4, boundDeltas);
    BOOST_TEST(boundDeltas[0] == 0.0);
    BOOST_TEST(boundDeltas[1] == 2.0);
    BOOST_TEST(boundDeltas[2] == 3.0);
    BOOST_TEST(boundDeltas[3] == 0.0);

    double tensorDeltas[4] = {1, 2, 3, 4};
    const int8_t tensorOutput[4] = {-100, -99, 89, 90};
    ::tinymind::qMaskSaturatedDeltas(tensorOutput, rqs[1], 4, tensorDeltas);
    BOOST_TEST(tensorDeltas[0] == 0.0);
    BOOST_TEST(tensorDeltas[1] == 2.0);
    BOOST_TEST(tensorDeltas[2] == 3.0);
    BOOST_TEST(tensorDeltas[3] == 0.0);
}

namespace qtrain_test
{
    // A 1x1 per-channel int8 layer (what the importers emit for a Gemm)
    // trained on squared error toward a teacher that differs from it only in
    // its biases, or only in two weight rows. Returns the mean squared error
    // of the real outputs over the samples before and after training.
    struct FitResult
    {
        double before;
        double after;
    };

    FitResult fitLayer(const bool trainWeights)
    {
        const std::size_t In = 8, Out = 3, Samples = 16;
        typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, In, Out> Layer;
        typedef ::tinymind::QBackward<Layer, double> Backward;

        const double inputScale = 0.05, outputScale = 0.04;
        const double weightScales[Out] = {0.01, 0.008, 0.012};
        const int8_t outputZeroPoint = 0;
        ::tinymind::Requantizer<int32_t, int8_t> rqs[Out];
        for (std::size_t o = 0; o < Out; ++o)
        {
            ::tinymind::quantizeMultiplier(inputScale * weightScales[o] / outputScale, rqs[o].multiplier, rqs[o].shift);
            rqs[o].zero_point = outputZeroPoint;
            rqs[o].qmin = -128;
            rqs[o].qmax = 127;
        }

        // PortableUniformInt, not std::uniform_int_distribution: the
        // standard leaves the distribution's mapping to the library, so
        // libc++ (the nightly MSan job) drew different data from the same
        // seed than libstdc++ does.
        std::mt19937 rng(7);
        const PortableUniformInt byte(-128, 127);
        const PortableUniformInt weight(-60, 60);
        int8_t weights[Out * In];
        int8_t teacherWeights[Out * In];
        for (std::size_t k = 0; k < Out * In; ++k)
        {
            weights[k] = static_cast<int8_t>(weight(rng));
            teacherWeights[k] = weights[k];
        }
        int32_t biases[Out] = {0, 0, 0};
        int32_t teacherBiases[Out] = {0, 0, 0};
        uint16_t channels[2] = {0, 2};
        if (trainWeights)
        {
            for (std::size_t i = 0; i < In; ++i)
            {
                teacherWeights[0 * In + i] = static_cast<int8_t>(weights[0 * In + i] + ((i % 2) ? 20 : -15));
                teacherWeights[2 * In + i] = static_cast<int8_t>(weights[2 * In + i] - 12);
            }
        }
        else
        {
            teacherBiases[0] = 1500;
            teacherBiases[1] = -2500;
            teacherBiases[2] = 900;
        }

        int8_t inputs[Samples * In];
        for (std::size_t k = 0; k < Samples * In; ++k)
        {
            inputs[k] = static_cast<int8_t>(byte(rng));
        }
        int8_t targets[Samples * Out];
        const Layer teacher = {teacherWeights, teacherBiases, 0, rqs};
        for (std::size_t s = 0; s < Samples; ++s)
        {
            teacher.forward(inputs + s * In, targets + s * Out);
        }

        const Layer layer = {weights, biases, 0, rqs};
        Scales<double> scales(inputScale, weightScales, Out);
        auto meanSquaredError = [&]()
        {
            double total = 0.0;
            for (std::size_t s = 0; s < Samples; ++s)
            {
                int8_t output[Out];
                layer.forward(inputs + s * In, output);
                for (std::size_t o = 0; o < Out; ++o)
                {
                    const double error = outputScale * (targets[s * Out + o] - output[o]);
                    total += error * error;
                }
            }
            return total / static_cast<double>(Samples * Out);
        };

        FitResult result;
        result.before = meanSquaredError();
        for (int epoch = 0; epoch < 40; ++epoch)
        {
            for (std::size_t s = 0; s < Samples; ++s)
            {
                int8_t output[Out];
                layer.forward(inputs + s * In, output);
                double deltas[Out];
                for (std::size_t o = 0; o < Out; ++o)
                {
                    deltas[o] = outputScale * (targets[s * Out + o] - output[o]);
                }
                ::tinymind::qMaskSaturatedDeltas(output, rqs, 1, Out, deltas);
                if (trainWeights)
                {
                    // Per-sample SGD on squared error is stable only while
                    // the learning rate times the input's squared norm (in
                    // real units) stays under 2. These inputs, uniform over
                    // int8 at scale 0.05, have a mean squared norm of about
                    // 8 * 6.4^2 / 3 = 109, so the earlier 0.02 sat just past
                    // that limit: it converged on 3 of 20 seeds and diverged
                    // on 12. At 0.01 every one of the 20 converges, the worst
                    // to 0.0085 of its starting error.
                    Backward::updateWeights(weights, inputs + s * In, 0, scales.view, deltas, 0.01, channels, 2);
                }
                else
                {
                    Backward::updateBiases(biases, scales.view, deltas, 0.05);
                }
            }
        }
        result.after = meanSquaredError();
        return result;
    }
}

// Locks in the integers the fit tests above draw. A change to
// PortableUniformInt would otherwise change their data without any test
// noticing. The values are libstdc++'s std::uniform_int_distribution
// over std::mt19937(7), which libc++ does not reproduce.
BOOST_AUTO_TEST_CASE(portable_uniform_int_matches_frozen_sequence)
{
    static const int32_t expected[8] = {-109, -70, 71, -47, -16, 122, 57, -12};
    std::mt19937 rng(7);
    const PortableUniformInt byte(-128, 127);
    for (std::size_t i = 0; i < 8; ++i)
    {
        BOOST_TEST(byte(rng) == expected[i]);
    }
}

BOOST_AUTO_TEST_CASE(qtrain_bias_only_update_fits_teacher)
{
    const qtrain_test::FitResult fit = qtrain_test::fitLayer(false);
    BOOST_TEST(fit.before > 0.1);
    BOOST_TEST(fit.after < 0.01 * fit.before);
}

BOOST_AUTO_TEST_CASE(qtrain_sparse_weight_update_fits_teacher)
{
    const qtrain_test::FitResult fit = qtrain_test::fitLayer(true);
    BOOST_TEST(fit.before > 0.1);
    BOOST_TEST(fit.after < 0.05 * fit.before);
}
