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

// On-device training (cpp/qtrain.hpp) with fixed-point deltas whose sums do
// not fit the format. A wrapped sum has the wrong sign, so the step moves the
// parameter away from the target.

#include "portable_test_random.hpp"
#include "qtrain.hpp"

BOOST_AUTO_TEST_SUITE(training_range)

typedef ::tinymind::QValue<16, 16, true> Q16_16;
typedef ::tinymind::QValue<12, 20, true> Q12_20;
typedef ::tinymind::QValue<8, 8, true> Q8_8;
typedef std::tuple<Q16_16, Q12_20, Q8_8> TrainFormats;

template<typename Q>
double lsb()
{
    return 1.0 / static_cast<double>(static_cast<int64_t>(1) << Q::NumberOfFractionalBits);
}

template<typename Q>
double largestValue()
{
    return static_cast<double>(Q::QFormatMaxValue()) * lsb<Q>();
}

template<typename Q>
Q fromReal(const double value)
{
    Q result;
    result.setValue(static_cast<typename Q::FullWidthValueType>(std::lround(value / lsb<Q>())));
    return result;
}

template<typename Q>
double toReal(const Q& value)
{
    return static_cast<double>(value.getValue()) * lsb<Q>();
}

template<typename Q>
double limited(const double value)
{
    const double smallest = static_cast<double>(Q::QFormatMinValue()) * lsb<Q>();
    return std::max(smallest, std::min(largestValue<Q>(), value));
}

// One channel, four output pixels, one weight: s_x = s_w = 1/2.
template<typename Layer, typename Q>
void sumsStopAtTheFormat()
{
    const Q weightScales[1] = {fromReal<Q>(0.5)};
    const Q inverseWeightScales[1] = {fromReal<Q>(2.0)};
    const ::tinymind::QTrainScales<Q> scales = {fromReal<Q>(0.5), fromReal<Q>(2.0), weightScales, inverseWeightScales};
    const int8_t input[4] = {127, 127, 127, 127};
    const double magnitudes[] = {0.01, 0.4 * largestValue<Q>(), 0.99 * largestValue<Q>()};

    for (const double magnitude : magnitudes)
    {
        for (int sign = -1; sign <= 1; sign += 2)
        {
            const Q delta = fromReal<Q>(sign * magnitude);
            const Q deltas[4] = {delta, delta, delta, delta};
            const double real = toReal(delta);
            // A step of a sixteenth, and one that would leave the format.
            const double rates[] = {0.0625, 8.0};

            for (const double rate : rates)
            {
                int32_t bias = 0;
                Layer::updateBiases(&bias, scales, deltas, fromReal<Q>(rate));
                const double step = limited<Q>(rate * limited<Q>(4.0 * real));
                const double expectedBias = 2.0 * limited<Q>(2.0 * step);
                BOOST_TEST(std::fabs(bias - expectedBias) <= 1.0, bias << " != " << expectedBias);

                int8_t weight = 0;
                Layer::updateWeights(&weight, input, -1, scales, deltas, fromReal<Q>(rate), nullptr, 0);
                const double weightStep = limited<Q>(rate * limited<Q>(4.0 * 128.0 * real));
                const double expectedWeight = std::max(-127.0, std::min(127.0, weightStep));
                BOOST_TEST(std::fabs(weight - expectedWeight) <= 1.0, static_cast<int>(weight) << " != " << expectedWeight);
            }

            const int8_t tap = -127;
            Q below[4];
            Layer::inputDeltas(&tap, scales, deltas, below);
            const double expected = limited<Q>(-127.0 * 0.5 * real);
            BOOST_TEST(std::fabs(toReal(below[2]) - expected) <= 127.0 * lsb<Q>(), toReal(below[2]) << " != " << expected);

            // Added to deltas of the same sign that already fill the format.
            const Q full = fromReal<Q>(limited<Q>(-sign * largestValue<Q>()));
            Q sums[4] = {full, full, full, full};
            Layer::inputDeltas(&tap, scales, deltas, sums, true);
            BOOST_TEST(sums[1].getValue() == ((sign < 0) ? Q::QFormatMaxValue() : Q::QFormatMinValue()));
        }
    }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(qtrain_sums_stop_at_the_format, Q, TrainFormats)
{
    sumsStopAtTheFormat< ::tinymind::QPointwiseBackward<Q, 4, 1, 1>, Q>();
    sumsStopAtTheFormat< ::tinymind::QDepthwiseBackward<Q, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0>, Q>();
    sumsStopAtTheFormat< ::tinymind::QConv2DBackward<Q, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>, Q>();
}

// The input deltas that a layer has to give, in LSBs: the same layer run in
// double on the raw values, where every sum below is exact, and limited to the
// format once at the end.
template<typename Q>
int64_t limitedRaw(const double raw)
{
    return static_cast<int64_t>(std::max(static_cast<double>(Q::QFormatMinValue()),
                                         std::min(static_cast<double>(Q::QFormatMaxValue()), raw)));
}

template<typename RealLayer, typename Q>
std::vector<int64_t> exactInputDeltas(const std::vector<int8_t>& weights, const std::vector<Q>& weightScales,
                                      const std::vector<Q>& deltas, const std::vector<Q>& start, const bool accumulate)
{
    const std::size_t channels = weightScales.size();
    const std::vector<double> ones(channels, 1.0);
    const ::tinymind::QTrainScales<double> scales = {1.0, 1.0, ones.data(), ones.data()};
    std::vector<double> scaled, sums;
    for (std::size_t k = 0; k < deltas.size(); ++k)
    {
        // A QValue product rounds down.
        scaled.push_back(std::floor(static_cast<double>(deltas[k].getValue()) *
                                    static_cast<double>(weightScales[k % channels].getValue()) * lsb<Q>()));
    }
    for (const Q& value : start) { sums.push_back(static_cast<double>(value.getValue())); }
    RealLayer::inputDeltas(weights.data(), scales, scaled.data(), sums.data(), accumulate);
    std::vector<int64_t> result;
    for (const double sum : sums) { result.push_back(limitedRaw<Q>(sum)); }
    return result;
}

// Every layer looks at its deltas and picks a sum in the format or in int64.
// The choice must never show: for deltas of every size, the input deltas are
// the exact ones, and the weights those of the int64 sums.
template<typename Layer, typename RealLayer, typename Q>
void choiceDoesNotShow(const std::size_t weightCount, const uint32_t seed)
{
    typedef ::tinymind::detail::QTrainWide<Q> Wide;
    typedef typename Q::FullWidthValueType Raw;
    const std::size_t outputs = Layer::OutputDeltaCount;
    const std::size_t inputs = Layer::InputDeltaCount;
    const std::size_t channels = Layer::ChannelCount;
    std::mt19937 rng(seed);
    const PortableUniformInt anyWeight(-127, 127);
    const PortableUniformInt anyInput(-128, 127);
    std::vector<int8_t> weights(weightCount);
    std::vector<int8_t> input(inputs);
    std::vector<Q> weightScales(channels), inverseWeightScales(channels), deltas(outputs), start(inputs);
    const unsigned bits = Q::NumberOfFixedBits + Q::NumberOfFractionalBits;
    std::size_t mismatches = 0;

    for (unsigned round = 0; round < 40u * bits; ++round)
    {
        // Extremes on every third round, so that sums do not cancel.
        const bool extreme = (round % 3u) == 0u;
        const unsigned shift = round % bits;
        for (int8_t& w : weights) { w = extreme ? static_cast<int8_t>(-127) : static_cast<int8_t>(anyWeight(rng)); }
        for (int8_t& x : input) { x = extreme ? static_cast<int8_t>(127) : static_cast<int8_t>(anyInput(rng)); }
        for (Q& d : deltas)
        {
            const int64_t raw = extreme ? Q::QFormatMaxValue() : static_cast<int64_t>(static_cast<Raw>(rng()));
            d.setValue(static_cast<Raw>(raw / (static_cast<int64_t>(1) << shift)));
        }
        for (Q& d : start) { d.setValue(static_cast<Raw>(static_cast<int64_t>(static_cast<Raw>(rng())) / (static_cast<int64_t>(1) << ((round / 7u) % bits)))); }
        for (std::size_t c = 0; c < channels; ++c)
        {
            weightScales[c] = fromReal<Q>((c % 2u) ? 0.75 : 0.03125);
            inverseWeightScales[c] = fromReal<Q>((c % 2u) ? 1.0 / 0.75 : 32.0);
        }
        const ::tinymind::QTrainScales<Q> scales = {fromReal<Q>(0.25), fromReal<Q>(4.0), weightScales.data(), inverseWeightScales.data()};
        const Q rate = fromReal<Q>((round % 5u) == 0u ? 1.5 : 0.0625);
        const int8_t zeroPoint = -128;

        for (int accumulate = 0; accumulate < 2; ++accumulate)
        {
            std::vector<Q> chosen(start);
            Layer::inputDeltas(weights.data(), scales, deltas.data(), chosen.data(), accumulate != 0);
            const std::vector<int64_t> exact = exactInputDeltas<RealLayer, Q>(weights, weightScales, deltas, start, accumulate != 0);
            for (std::size_t k = 0; k < inputs; ++k)
            {
                mismatches += (static_cast<int64_t>(chosen[k].getValue()) != exact[k]) ? 1u : 0u;
            }
        }

        std::vector<int8_t> chosenWeights(weights), wideWeights(weights);
        Layer::updateWeights(chosenWeights.data(), input.data(), zeroPoint, scales, deltas.data(), rate, nullptr, 0);
        for (std::size_t c = 0; c < channels; ++c)
        {
            const Q factor = Wide::scale(scales.inputScale, inverseWeightScales[c]);
            Layer::template stepChannelWith<Wide>(wideWeights.data(), input.data(), zeroPoint, factor, deltas.data(), rate, c);
        }
        mismatches += (chosenWeights != wideWeights) ? 1u : 0u;
    }
    BOOST_TEST(mismatches == 0u);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(qtrain_choice_of_sum_does_not_show, Q, TrainFormats)
{
    using namespace ::tinymind;
    choiceDoesNotShow<QPointwiseBackward<Q, 6, 3, 4>, QPointwiseBackward<double, 6, 3, 4>, Q>(12, 1u);
    choiceDoesNotShow<QDepthwiseBackward<Q, 5, 4, 3, 3, 3, 1, 1, 1, 1, 1, 1>,
                      QDepthwiseBackward<double, 5, 4, 3, 3, 3, 1, 1, 1, 1, 1, 1>, Q>(27, 2u);
    choiceDoesNotShow<QConv2DBackward<Q, 5, 4, 2, 3, 3, 1, 1, 3, 1, 1, 1, 1>,
                      QConv2DBackward<double, 5, 4, 2, 3, 3, 1, 1, 3, 1, 1, 1, 1>, Q>(54, 3u);
    // Strides, and padding on one side only.
    choiceDoesNotShow<QDepthwiseBackward<Q, 6, 7, 2, 3, 4, 2, 3, 0, 1, 1, 0>,
                      QDepthwiseBackward<double, 6, 7, 2, 3, 4, 2, 3, 0, 1, 1, 0>, Q>(24, 6u);
    choiceDoesNotShow<QConv2DBackward<Q, 6, 7, 2, 3, 4, 2, 3, 2, 0, 1, 1, 0>,
                      QConv2DBackward<double, 6, 7, 2, 3, 4, 2, 3, 2, 0, 1, 1, 0>, Q>(48, 7u);
}

// The shapes and the format qtrain_tests.hpp runs with small deltas only.
BOOST_AUTO_TEST_CASE(qtrain_choice_of_sum_does_not_show_in_small_layers)
{
    typedef ::tinymind::QValue<24, 8, true> Q24_8;
    using namespace ::tinymind;
    choiceDoesNotShow<QPointwiseBackward<Q16_16, 2, 3, 2>, QPointwiseBackward<double, 2, 3, 2>, Q16_16>(6, 4u);
    choiceDoesNotShow<QPointwiseBackward<Q24_8, 1, 1, 1>, QPointwiseBackward<double, 1, 1, 1>, Q24_8>(1, 5u);
    choiceDoesNotShow<QPointwiseBackward<Q8_8, 1, 1, 3>, QPointwiseBackward<double, 1, 1, 3>, Q8_8>(3, 11u);
}

// A sum that leaves the format on the way and comes back.
BOOST_AUTO_TEST_CASE(qtrain_sum_that_comes_back_is_exact)
{
    const Q8_8 one[3] = {fromReal<Q8_8>(1.0), fromReal<Q8_8>(1.0), fromReal<Q8_8>(1.0)};
    const ::tinymind::QTrainScales<Q8_8> scales = {one[0], one[0], one, one};
    const int8_t weights[3] = {1, 1, 1};
    const Q8_8 deltas[3] = {fromReal<Q8_8>(100.0), fromReal<Q8_8>(100.0), fromReal<Q8_8>(-100.0)};
    Q8_8 below;
    ::tinymind::QPointwiseBackward<Q8_8, 1, 1, 3>::inputDeltas(weights, scales, deltas, &below);
    BOOST_TEST(toReal(below) == 100.0);

    // The same with a scaled delta that is itself past the format.
    const Q8_8 two[3] = {fromReal<Q8_8>(2.0), fromReal<Q8_8>(2.0), fromReal<Q8_8>(1.0)};
    const ::tinymind::QTrainScales<Q8_8> larger = {one[0], one[0], two, one};
    const int8_t mixed[3] = {1, -1, 1};
    ::tinymind::QPointwiseBackward<Q8_8, 1, 1, 3>::inputDeltas(mixed, larger, deltas, &below);
    BOOST_TEST(toReal(below) == -100.0);

    // Every window of a pool takes its delta to the middle input.
    const int8_t input[5] = {0, 0, 5, 0, 0};
    const int8_t output[3] = {5, 5, 5};
    Q8_8 pooled[5];
    ::tinymind::QMaxPoolBackward<Q8_8, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>::inputDeltas(input, output, deltas, pooled);
    BOOST_TEST(toReal(pooled[2]) == 100.0);
}

// Pools with overlapping windows, against the same pool in double. For the
// average, each delta is a multiple of the window's size, so that the shares
// are whole; without padding every window has that size.
template<typename Q, std::size_t H, std::size_t W, std::size_t Channels, std::size_t KH, std::size_t KW, std::size_t SH, std::size_t SW, std::size_t Pad>
void poolSumsAreExact(const uint32_t seed)
{
    using namespace ::tinymind;
    typedef QMaxPoolBackward<Q, H, W, Channels, KH, KW, SH, SW, Pad, Pad, Pad, Pad> Max;
    typedef QMaxPoolBackward<double, H, W, Channels, KH, KW, SH, SW, Pad, Pad, Pad, Pad> RealMax;
    typedef QAvgPoolBackward<Q, H, W, Channels, KH, KW, SH, SW, 0, 0, 0, 0> Avg;
    typedef QAvgPoolBackward<double, H, W, Channels, KH, KW, SH, SW, 0, 0, 0, 0> RealAvg;
    typedef typename Q::FullWidthValueType Raw;
    std::mt19937 rng(seed);
    const PortableUniformInt anyInput(-4, 4);
    const unsigned bits = Q::NumberOfFixedBits + Q::NumberOfFractionalBits;
    std::size_t mismatches = 0;

    for (unsigned round = 0; round < 40u * bits; ++round)
    {
        const int64_t divisor = static_cast<int64_t>(1) << (round % 5u);
        std::vector<int8_t> input(Max::InputDeltaCount), output(Max::OutputDeltaCount);
        for (int8_t& x : input) { x = static_cast<int8_t>(anyInput(rng)); }
        for (std::size_t o = 0; o < output.size(); ++o)
        {
            const std::size_t c = o % Channels;
            const std::size_t ow = (o / Channels) % Max::OutputWidth;
            const std::size_t oh = o / Channels / Max::OutputWidth;
            int largest = -128;
            for (std::size_t r = oh * SH; r < oh * SH + KH; ++r)
            {
                for (std::size_t k = ow * SW; k < ow * SW + KW; ++k)
                {
                    if ((r >= Pad) && (r - Pad < H) && (k >= Pad) && (k - Pad < W))
                    {
                        largest = std::max(largest, static_cast<int>(input[((r - Pad) * W + (k - Pad)) * Channels + c]));
                    }
                }
            }
            output[o] = static_cast<int8_t>(largest);
        }

        std::vector<Q> start(Max::InputDeltaCount), deltas(Max::OutputDeltaCount), shares(Avg::OutputDeltaCount);
        std::vector<double> realDeltas, realShares;
        for (Q& d : start) { d.setValue(static_cast<Raw>(static_cast<int64_t>(static_cast<Raw>(rng())) / divisor)); }
        for (Q& d : deltas)
        {
            d.setValue(static_cast<Raw>(static_cast<int64_t>(static_cast<Raw>(rng())) / divisor));
            realDeltas.push_back(static_cast<double>(d.getValue()));
        }
        for (Q& d : shares)
        {
            const int64_t taps = static_cast<int64_t>(KH * KW);
            d.setValue(static_cast<Raw>(static_cast<int64_t>(static_cast<Raw>(rng())) / divisor / taps * taps));
            realShares.push_back(static_cast<double>(d.getValue()));
        }

        for (int accumulate = 0; accumulate < 2; ++accumulate)
        {
            std::vector<Q> max(start), average(start);
            std::vector<double> realMax, realAverage;
            for (const Q& d : start) { realMax.push_back(static_cast<double>(d.getValue())); }
            realAverage = realMax;
            Max::inputDeltas(input.data(), output.data(), deltas.data(), max.data(), accumulate != 0);
            RealMax::inputDeltas(input.data(), output.data(), realDeltas.data(), realMax.data(), accumulate != 0);
            Avg::inputDeltas(shares.data(), average.data(), accumulate != 0);
            RealAvg::inputDeltas(realShares.data(), realAverage.data(), accumulate != 0);
            for (std::size_t k = 0; k < start.size(); ++k)
            {
                mismatches += (static_cast<int64_t>(max[k].getValue()) != limitedRaw<Q>(realMax[k])) ? 1u : 0u;
                mismatches += (static_cast<int64_t>(average[k].getValue()) != limitedRaw<Q>(realAverage[k])) ? 1u : 0u;
            }
        }
    }
    BOOST_TEST(mismatches == 0u);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(qtrain_pool_sums_are_exact, Q, TrainFormats)
{
    poolSumsAreExact<Q, 5, 6, 2, 3, 3, 1, 1, 1>(8u);
    poolSumsAreExact<Q, 6, 7, 2, 3, 4, 2, 3, 1>(9u);
    poolSumsAreExact<Q, 4, 6, 2, 2, 2, 2, 2, 0>(10u);
    poolSumsAreExact<Q, 1, 3, 1, 1, 2, 1, 1, 0>(12u);
    poolSumsAreExact<Q, 1, 5, 1, 1, 3, 1, 1, 0>(13u);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(qtrain_added_deltas_stop_at_the_format, Q, TrainFormats)
{
    const Q large = fromReal<Q>(0.75 * largestValue<Q>());
    const Q small = fromReal<Q>(-0.75 * largestValue<Q>());
    const Q deltas[2] = {large, small};
    Q sums[2] = {large, small};
    ::tinymind::qAddDeltas<Q>(deltas, 2, sums);
    BOOST_TEST(sums[0].getValue() == Q::QFormatMaxValue());
    BOOST_TEST(sums[1].getValue() == Q::QFormatMinValue());
    ::tinymind::qAddDeltas<Q>(deltas + 1, 1, sums);
    BOOST_TEST(sums[0].getValue() == Q::QFormatMaxValue() + small.getValue());

    // Overlapping windows: the middle input takes both deltas.
    const int8_t input[3] = {0, 5, 0};
    const int8_t output[2] = {5, 5};
    const Q same[2] = {large, large};
    Q below[3];
    ::tinymind::QMaxPoolBackward<Q, 1, 3, 1, 1, 2, 1, 1, 0, 0, 0, 0>::inputDeltas(input, output, same, below);
    BOOST_TEST(below[0].getValue() == 0);
    BOOST_TEST(below[1].getValue() == Q::QFormatMaxValue());

    Q shares[3] = {large, large, small};
    ::tinymind::QAvgPoolBackward<Q, 1, 3, 1, 1, 2, 1, 1, 0, 0, 0, 0>::inputDeltas(same, shares, true);
    BOOST_TEST(shares[0].getValue() == Q::QFormatMaxValue());
    BOOST_TEST(shares[1].getValue() == Q::QFormatMaxValue());
    BOOST_TEST(shares[2].getValue() == small.getValue() + large.getValue() / 2);
}

BOOST_AUTO_TEST_CASE(qtrain_added_float_deltas)
{
    const float deltas[2] = {1.5f, -2.0f};
    float sums[2] = {0.25f, 0.5f};
    ::tinymind::qAddDeltas<float>(deltas, 2, sums);
    BOOST_TEST(sums[0] == 1.75f);
    BOOST_TEST(sums[1] == -1.5f);
}

BOOST_AUTO_TEST_SUITE_END()
