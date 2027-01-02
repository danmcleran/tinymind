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

// detail::ExactSum against 128-bit arithmetic, and the layers built on it: a
// weighted sum is rounded once, favors no sign and never wraps.
// Included from nn_unit_test.cpp after rounded_once_tests.hpp.

#pragma once

namespace exact_sum_tests
{
    using rounded_once_tests::Exact;
    using rounded_once_tests::nearest;
    using rounded_once_tests::raw;

    // Values at the ends of the format, around 0 and 1, and anywhere.
    template<typename Q>
    class Values
    {
    public:
        explicit Values(const unsigned seed) : mGenerator(seed),
            mLow(static_cast<long long>(Q::QFormatMinValue())), mHigh(static_cast<long long>(Q::QFormatMaxValue()))
        {
        }

        long long next()
        {
            const long long one = 1ll << Q::NumberOfFractionalBits;
            const long long corners[] = {mLow, mLow + 1, mHigh, mHigh - 1, 0, 1, one / 2, one, mLow / 2, mHigh / 2};
            const unsigned pick = static_cast<unsigned>(mGenerator() % 16u);
            if (pick < 10u)
            {
                return std::min(mHigh, std::max(mLow, corners[pick]));
            }
            if (pick < 13u)
            {
                std::uniform_int_distribution<long long> small(std::max(mLow, -one), std::min(mHigh, one));
                return small(mGenerator);
            }
            std::uniform_int_distribution<long long> any(mLow, mHigh);
            return any(mGenerator);
        }

        std::mt19937_64 mGenerator;
        long long mLow;
        long long mHigh;
    };

    template<typename Q>
    unsigned wrongSums()
    {
        typedef tinymind::detail::ExactSum<Q> Sum;
        const Exact one = static_cast<Exact>(1) << Q::NumberOfFractionalBits;
        Values<Q> values(11u);
        unsigned count = 0;
        Sum previous;
        Exact previousExact = 0;

        for (unsigned round = 0; round < 20000u; ++round)
        {
            const long long start = values.next();
            Sum sum(raw<Q>(start));
            Exact exact = static_cast<Exact>(start) * one;
            const unsigned terms = round % 40u;
            for (unsigned i = 0; i < terms; ++i)
            {
                const long long a = values.next();
                const long long b = values.next();
                sum.add(raw<Q>(a), raw<Q>(b));
                exact += static_cast<Exact>(a) * b;
            }
            const long long single = values.next();
            sum.add(raw<Q>(single));
            exact += static_cast<Exact>(single) * one;

            count += (static_cast<long long>(sum.value().getValue()) != nearest<Q>(exact, one)) ? 1u : 0u;
            count += ((sum > previous) != (exact > previousExact)) ? 1u : 0u;

            Sum both(sum);
            both.add(previous);
            count += (static_cast<long long>(both.value().getValue()) != nearest<Q>(exact + previousExact, one)) ? 1u : 0u;

            previous = sum;
            previousExact = exact;
        }

        return count;
    }

    // Weighted averages: sum(w * x) / sum(w) for weights >= 0.
    template<typename Q>
    unsigned wrongAverages()
    {
        Values<Q> values(5u);
        unsigned count = 0;

        for (unsigned round = 0; round < 20000u; ++round)
        {
            tinymind::detail::ExactSum<Q> sum;
            tinymind::detail::ValueTotal<Q> total;
            Exact exactSum = 0;
            Exact exactTotal = 0;
            for (unsigned i = 0; i <= (round % 20u); ++i)
            {
                const long long w = std::max(0ll, values.next());
                const long long x = values.next();
                sum.add(raw<Q>(w), raw<Q>(x));
                total.add(raw<Q>(w));
                exactSum += static_cast<Exact>(w) * x;
                exactTotal += w;
            }
            count += (total.isZero() != (exactTotal == 0)) ? 1u : 0u;
            count += (static_cast<long long>(total.value().getValue()) != nearest<Q>(exactTotal, 1)) ? 1u : 0u;
            if (exactTotal != 0)
            {
                count += (static_cast<long long>(sum.dividedBy(total).getValue()) != nearest<Q>(exactSum, exactTotal)) ? 1u : 0u;
            }
        }

        return count;
    }

    template<typename Q>
    unsigned wrongDifferences()
    {
        Values<Q> values(3u);
        unsigned count = 0;

        for (unsigned round = 0; round < 20000u; ++round)
        {
            const long long a = values.next();
            const long long b = values.next();
            tinymind::detail::ExactSum<Q> sum(raw<Q>(a));
            sum.subtract(raw<Q>(b));
            count += (static_cast<long long>(sum.value().getValue()) != nearest<Q>(static_cast<Exact>(a) - b, 1)) ? 1u : 0u;
            count += (static_cast<long long>(tinymind::detail::LimitedAddition<Q>::of(raw<Q>(a), raw<Q>(b)).getValue()) != nearest<Q>(static_cast<Exact>(a) + b, 1)) ? 1u : 0u;
        }

        return count;
    }

    // Fills a layer with values from anywhere in the format.
    template<typename Q, typename LayerType>
    void fill(LayerType& layer, Values<Q>& values, const size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            layer.setWeight(i, raw<Q>(values.next()));
        }
    }

    template<typename Q>
    Exact product(const Q& a, const Q& b)
    {
        return static_cast<Exact>(a.getValue()) * static_cast<Exact>(b.getValue());
    }

    template<typename Q>
    unsigned differs(const Q& result, const Exact exact)
    {
        return (static_cast<long long>(result.getValue()) != nearest<Q>(exact, static_cast<Exact>(1) << Q::NumberOfFractionalBits)) ? 1u : 0u;
    }

    template<typename Q>
    Exact single(const Q& a)
    {
        return static_cast<Exact>(a.getValue()) * (static_cast<Exact>(1) << Q::NumberOfFractionalBits);
    }

    // Outputs and gradients of the convolutions that differ from the sums over
    // their definitions.
    template<typename Q>
    unsigned wrongConvolutions()
    {
        Values<Q> values(23u);
        unsigned count = 0;

        for (unsigned round = 0; round < 50u; ++round)
        {
            {
                typedef tinymind::Conv1D<Q, 9, 3, 2, 2> Layer;
                Layer layer;
                fill<Q>(layer, values, Layer::TotalWeights);
                Q in[9];
                Q out[Layer::OutputSize];
                Q deltas[Layer::OutputSize];
                for (Q& v : in) { v = raw<Q>(values.next()); }
                for (Q& v : deltas) { v = raw<Q>(values.next()); }
                layer.forward(in, out);
                layer.computeGradients(deltas, in);
                const size_t length = Layer::OutputSize / 2;
                Exact inputs[9] = {};
                for (size_t f = 0; f < 2; ++f)
                {
                    Exact gradients[4] = {0, 0, 0, 0};
                    for (size_t p = 0; p < length; ++p)
                    {
                        Exact sum = single(layer.getWeight(f * 4 + 3));
                        for (size_t k = 0; k < 3; ++k)
                        {
                            sum += product(layer.getWeight(f * 4 + k), in[p * 2 + k]);
                            gradients[k] += product(deltas[f * length + p], in[p * 2 + k]);
                            inputs[p * 2 + k] += product(layer.getWeight(f * 4 + k), deltas[f * length + p]);
                        }
                        gradients[3] += single(deltas[f * length + p]);
                        count += differs(out[f * length + p], sum);
                    }
                    for (size_t k = 0; k < 4; ++k)
                    {
                        count += differs(layer.getGradient(f * 4 + k), gradients[k]);
                    }
                }
                Q inputDeltas[Layer::InputSize];
                layer.computeInputDeltas(deltas, inputDeltas);
                for (size_t i = 0; i < Layer::InputSize; ++i)
                {
                    count += differs(inputDeltas[i], inputs[i]);
                }
            }
            {
                // 5 x 6 x 2, kernel 2 x 3, stride 1 x 2, 2 filters
                typedef tinymind::Conv2D<Q, 5, 6, 2, 2, 3, 1, 2, 2> Layer;
                Layer layer;
                fill<Q>(layer, values, Layer::TotalWeights);
                Q in[60];
                Q out[Layer::OutputSize];
                Q deltas[Layer::OutputSize];
                for (Q& v : in) { v = raw<Q>(values.next()); }
                for (Q& v : deltas) { v = raw<Q>(values.next()); }
                layer.forward(in, out);
                layer.computeGradients(deltas, in);
                Exact gradients[Layer::TotalWeights] = {};
                Exact inputs[60] = {};
                for (size_t oh = 0; oh < 4; ++oh)
                {
                    for (size_t ow = 0; ow < 2; ++ow)
                    {
                        for (size_t f = 0; f < 2; ++f)
                        {
                            const size_t at = (oh * 2 + ow) * 2 + f;
                            Exact sum = single(layer.getWeight(f * 13 + 12));
                            gradients[f * 13 + 12] += single(deltas[at]);
                            for (size_t k = 0; k < 12; ++k)
                            {
                                const size_t from = ((oh + k / 6) * 6 + ow * 2 + (k / 2) % 3) * 2 + k % 2;
                                const Q& x = in[from];
                                inputs[from] += product(layer.getWeight(f * 13 + k), deltas[at]);
                                sum += product(layer.getWeight(f * 13 + k), x);
                                gradients[f * 13 + k] += product(deltas[at], x);
                            }
                            count += differs(out[at], sum);
                        }
                    }
                }
                for (size_t i = 0; i < Layer::TotalWeights; ++i)
                {
                    count += differs(layer.getGradient(i), gradients[i]);
                }
                Q inputDeltas[Layer::InputSize];
                layer.computeInputDeltas(deltas, inputDeltas);
                for (size_t i = 0; i < Layer::InputSize; ++i)
                {
                    count += differs(inputDeltas[i], inputs[i]);
                }
            }
            {
                typedef tinymind::DepthwiseConv2D<Q, 4, 5, 3, 2, 3, 2, 1> Layer;
                Layer layer;
                fill<Q>(layer, values, Layer::TotalWeights);
                Q in[60];
                Q out[Layer::OutputSize];
                Q deltas[Layer::OutputSize];
                for (Q& v : in) { v = raw<Q>(values.next()); }
                for (Q& v : deltas) { v = raw<Q>(values.next()); }
                layer.forward(in, out);
                layer.computeGradients(deltas, in);
                Exact gradients[Layer::TotalWeights] = {};
                Exact inputs[60] = {};
                for (size_t pixel = 0; pixel < 6; ++pixel)
                {
                    for (size_t c = 0; c < 3; ++c)
                    {
                        Exact sum = single(layer.getWeight(c * 7 + 6));
                        gradients[c * 7 + 6] += single(deltas[pixel * 3 + c]);
                        for (size_t k = 0; k < 6; ++k)
                        {
                            const size_t from = (((pixel / 3) * 2 + k / 3) * 5 + pixel % 3 + k % 3) * 3 + c;
                            const Q& x = in[from];
                            inputs[from] += product(layer.getWeight(c * 7 + k), deltas[pixel * 3 + c]);
                            sum += product(layer.getWeight(c * 7 + k), x);
                            gradients[c * 7 + k] += product(deltas[pixel * 3 + c], x);
                        }
                        count += differs(out[pixel * 3 + c], sum);
                    }
                }
                for (size_t i = 0; i < Layer::TotalWeights; ++i)
                {
                    count += differs(layer.getGradient(i), gradients[i]);
                }
                Q inputDeltas[Layer::InputSize];
                layer.computeInputDeltas(deltas, inputDeltas);
                for (size_t i = 0; i < Layer::InputSize; ++i)
                {
                    count += differs(inputDeltas[i], inputs[i]);
                }
            }
            {
                typedef tinymind::PointwiseConv2D<Q, 2, 3, 4, 3> Layer;
                Layer layer;
                fill<Q>(layer, values, Layer::TotalWeights);
                Q in[24];
                Q out[18];
                Q deltas[18];
                for (Q& v : in) { v = raw<Q>(values.next()); }
                for (Q& v : deltas) { v = raw<Q>(values.next()); }
                layer.forward(in, out);
                layer.computeGradients(deltas, in);
                Exact gradients[Layer::TotalWeights] = {};
                Exact inputs[24] = {};
                for (size_t pixel = 0; pixel < 6; ++pixel)
                {
                    for (size_t f = 0; f < 3; ++f)
                    {
                        Exact sum = single(layer.getWeight(f * 5 + 4));
                        gradients[f * 5 + 4] += single(deltas[pixel * 3 + f]);
                        for (size_t c = 0; c < 4; ++c)
                        {
                            sum += product(layer.getWeight(f * 5 + c), in[pixel * 4 + c]);
                            inputs[pixel * 4 + c] += product(layer.getWeight(f * 5 + c), deltas[pixel * 3 + f]);
                            gradients[f * 5 + c] += product(deltas[pixel * 3 + f], in[pixel * 4 + c]);
                        }
                        count += differs(out[pixel * 3 + f], sum);
                    }
                }
                for (size_t i = 0; i < Layer::TotalWeights; ++i)
                {
                    count += differs(layer.getGradient(i), gradients[i]);
                }
                Q inputDeltas[Layer::InputSize];
                layer.computeInputDeltas(deltas, inputDeltas);
                for (size_t i = 0; i < Layer::InputSize; ++i)
                {
                    count += differs(inputDeltas[i], inputs[i]);
                }
            }
        }

        return count;
    }

    // Identity activations, so that a network's output is its weighted sum.
    template<typename Q>
    struct LinearTransferFunctions : public tinymind::FixedPointTransferFunctions<
        Q, tinymind::UniformRandomWeights<Q>,
        tinymind::LinearActivationPolicy<Q>, tinymind::LinearActivationPolicy<Q>>
    {
    };
}

BOOST_AUTO_TEST_CASE(test_case_exact_sum_matches_128_bit_arithmetic)
{
    using namespace exact_sum_tests;
    using tinymind::QValue;

    BOOST_TEST((wrongSums<QValue<8, 8, true>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<8, 8, true, tinymind::RoundUpPolicy>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<8, 8, false>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<4, 4, true>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<1, 15, true>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<5, 7, true>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<16, 16, true>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<16, 16, false>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<24, 8, true>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<1, 31, true>>()) == 0u);
    BOOST_TEST((wrongSums<QValue<8, 24, true>>()) == 0u);

    BOOST_TEST((wrongAverages<QValue<8, 8, true>>()) == 0u);
    BOOST_TEST((wrongAverages<QValue<8, 8, false>>()) == 0u);
    BOOST_TEST((wrongAverages<QValue<4, 4, true>>()) == 0u);

    BOOST_TEST((wrongDifferences<QValue<8, 8, true>>()) == 0u);
    BOOST_TEST((wrongDifferences<QValue<4, 4, true>>()) == 0u);
    BOOST_TEST((wrongDifferences<QValue<16, 16, true>>()) == 0u);
}

// Two products of -2^31 * -2^31 already overflow the product's 64 bits.
BOOST_AUTO_TEST_CASE(test_case_exact_sum_many_extreme_products)
{
    using namespace exact_sum_tests;
    typedef tinymind::QValue<24, 8, true> Q24;
    const Q24 lowest = raw<Q24>(static_cast<long long>(Q24::QFormatMinValue()));
    const Q24 highest = raw<Q24>(static_cast<long long>(Q24::QFormatMaxValue()));
    tinymind::detail::ExactSum<Q24> sum(raw<Q24>(5));
    for (size_t i = 0; i < 1024u; ++i)
    {
        sum.add(lowest, lowest);
    }
    BOOST_TEST(sum.value().getValue() == Q24::QFormatMaxValue());
    BOOST_TEST((sum > tinymind::detail::ExactSum<Q24>()));

    // -2^31 * (2^31 - 1) - 2^31 takes back exactly one of them.
    for (size_t i = 0; i < 1024u; ++i)
    {
        sum.add(lowest, highest);
        sum.add(lowest, raw<Q24>(1));
    }
    BOOST_TEST(sum.value().getValue() == 5);
}

BOOST_AUTO_TEST_CASE(test_case_convolutions_sum_exactly)
{
    using namespace exact_sum_tests;
    BOOST_TEST((wrongConvolutions<tinymind::QValue<8, 8, true>>()) == 0u);
    BOOST_TEST((wrongConvolutions<tinymind::QValue<16, 16, true>>()) == 0u);
}

// A network's weighted sums: the output of a linear network with one hidden
// neuron per input is known exactly. It used to be low by half an LSB per
// product on average and to wrap past the end of the format.
BOOST_AUTO_TEST_CASE(test_case_network_sums_exactly)
{
    using namespace exact_sum_tests;
    typedef tinymind::QValue<8, 8, true> Q;
    typedef tinymind::MultilayerPerceptron<Q, 8, 1, 1, 1, LinearTransferFunctions<Q>> Network;
    static Network network;
    Values<Q> values(29u);
    unsigned wrong = 0;

    for (unsigned round = 0; round < 500u; ++round)
    {
        Q in[8];
        Exact sum = 0;
        for (size_t i = 0; i < 8; ++i)
        {
            const Q weight = raw<Q>(values.next());
            in[i] = raw<Q>(values.next());
            network.setInputLayerWeightForNeuronAndConnection(i, 0, weight);
            sum += product(weight, in[i]);
        }
        const Q bias = raw<Q>(values.next());
        network.setInputLayerBiasWeightForConnection(0, bias);
        sum += single(bias);

        const Q hiddenWeight = raw<Q>(values.next());
        const Q outputBias = raw<Q>(values.next());
        network.setHiddenLayerWeightForNeuronAndConnection(0, 0, 0, hiddenWeight);
        network.setHiddenLayerBiasNeuronWeightForConnection(0, 0, outputBias);

        network.feedForward(&in[0]);
        Q out[1];
        network.getLearnedValues(&out[0]);

        const Exact hidden = nearest<Q>(sum, 256);
        wrong += differs(out[0], hidden * static_cast<Exact>(hiddenWeight.getValue()) + single(outputBias));
    }
    BOOST_TEST(wrong == 0u);
}

// The expert and router layer, the ternary layer and self-attention, against
// the sums they are defined as.
BOOST_AUTO_TEST_CASE(test_case_other_layers_sum_exactly)
{
    using namespace exact_sum_tests;
    typedef tinymind::QValue<8, 8, true> Q;
    Values<Q> values(37u);
    unsigned wrong = 0;

    for (unsigned round = 0; round < 200u; ++round)
    {
        Q in[6];
        for (Q& v : in) { v = raw<Q>(values.next()); }

        tinymind::LinearExpert<Q, 6, 2> expert;
        fill<Q>(expert, values, 12);
        expert.setBias(0, raw<Q>(values.next()));
        expert.setBias(1, raw<Q>(values.next()));
        Q out[2];
        expert.forward(in, out);

        tinymind::TernaryDense<Q, 6, 2> ternary;
        int signs[2][6];
        for (size_t o = 0; o < 2; ++o)
        {
            for (size_t i = 0; i < 6; ++i)
            {
                signs[o][i] = static_cast<int>(values.mGenerator() % 3u) - 1;
                ternary.setLatentWeight(o, i, raw<Q>(256 * signs[o][i]));
            }
            ternary.setBias(o, expert.getBias(o));
        }
        ternary.ternarizeWeights();
        Q ternaryOut[2];
        ternary.forward(in, ternaryOut);

        for (size_t o = 0; o < 2; ++o)
        {
            Exact sum = single(expert.getBias(o));
            Exact ternarySum = sum;
            for (size_t i = 0; i < 6; ++i)
            {
                sum += product(expert.getWeight(o * 6 + i), in[i]);
                ternarySum += signs[o][i] * single(in[i]);
            }
            wrong += differs(out[o], sum);
            wrong += differs(ternaryOut[o], ternarySum);
        }

        // 2 steps of 3 values, projected to 2
        tinymind::SelfAttention1D<Q, 2, 3, 2> attention;
        fill<Q>(attention, values, 18);
        for (size_t i = 0; i < 6; ++i)
        {
            attention.setBias(i, raw<Q>(values.next()));
        }
        Q attended[4];
        attention.forward(in, attended);

        long long projected[3][2][2];
        for (size_t m = 0; m < 3; ++m)
        {
            for (size_t t = 0; t < 2; ++t)
            {
                for (size_t p = 0; p < 2; ++p)
                {
                    Exact sum = single(attention.getBias(m * 2 + p));
                    for (size_t e = 0; e < 3; ++e)
                    {
                        sum += product(in[t * 3 + e], attention.getProjectionWeight(m, e, p));
                    }
                    const long long value = nearest<Q>(sum, 256);
                    projected[m][t][p] = (m == 2) ? value : std::max(0ll, value);
                }
            }
        }
        long long keyValue[2][2];
        for (size_t a = 0; a < 2; ++a)
        {
            for (size_t b = 0; b < 2; ++b)
            {
                keyValue[a][b] = nearest<Q>(static_cast<Exact>(projected[1][0][a]) * projected[2][0][b] +
                                            static_cast<Exact>(projected[1][1][a]) * projected[2][1][b], 256);
            }
        }
        for (size_t t = 0; t < 2; ++t)
        {
            for (size_t p = 0; p < 2; ++p)
            {
                wrong += differs(attended[t * 2 + p], static_cast<Exact>(projected[0][t][0]) * keyValue[0][p] +
                                                      static_cast<Exact>(projected[0][t][1]) * keyValue[1][p]);
            }
        }
    }
    BOOST_TEST(wrong == 0u);
}

// One training step from fresh momentum: the deltas, gradients and new weights
// of a linear network with two hidden and two output neurons.
BOOST_AUTO_TEST_CASE(test_case_training_step_rounds_to_nearest)
{
    using namespace exact_sum_tests;
    typedef tinymind::QValue<8, 8, true> Q;
    typedef tinymind::FixedPointTransferFunctions<
        Q, tinymind::UniformRandomWeights<Q>,
        tinymind::LinearActivationPolicy<Q>, tinymind::LinearActivationPolicy<Q>, 2> TransferFunctions;
    typedef tinymind::MultilayerPerceptron<Q, 3, 1, 2, 2, TransferFunctions> Network;
    Values<Q> values(41u);
    unsigned wrong = 0;
    unsigned limited = 0;

    for (unsigned round = 0; round < 1000u; ++round)
    {
        // Small values half of the time; anything the format has otherwise.
        const auto draw = [&values, round]()
        {
            const long long value = values.next();
            return raw<Q>((round & 1u) ? value : (value % 512));
        };
        Network network;
        Q in[3];
        Q target[2];
        Q inputWeights[4][2];
        Q hiddenWeights[3][2];
        for (size_t h = 0; h < 2; ++h)
        {
            target[h] = draw();
            for (size_t i = 0; i < 3; ++i)
            {
                inputWeights[i][h] = draw();
                network.setInputLayerWeightForNeuronAndConnection(i, h, inputWeights[i][h]);
            }
            inputWeights[3][h] = draw();
            network.setInputLayerBiasWeightForConnection(h, inputWeights[3][h]);
            for (size_t i = 0; i < 2; ++i)
            {
                hiddenWeights[i][h] = draw();
                network.setHiddenLayerWeightForNeuronAndConnection(0, i, h, hiddenWeights[i][h]);
            }
            hiddenWeights[2][h] = draw();
            network.setHiddenLayerBiasNeuronWeightForConnection(0, h, hiddenWeights[2][h]);
        }
        for (Q& v : in) { v = draw(); }

        network.feedForward(&in[0]);
        Q out[2];
        network.getLearnedValues(&out[0]);
        network.trainNetwork(&target[0]);

        const long long rate = static_cast<long long>(network.getLearningRate().getValue());
        const auto stepped = [rate](const Q& weight, const long long gradient)
        {
            const Exact product = static_cast<Exact>(rate) * gradient;
            const Exact change = ((product < 0) ? -1 : 1) * ((((product < 0) ? -product : product) + 128) >> 8);
            return nearest<Q>(static_cast<Exact>(weight.getValue()) + change, 1);
        };

        long long hidden[2];
        long long outputDeltas[2];
        long long hiddenDeltas[2];
        for (size_t h = 0; h < 2; ++h)
        {
            Exact sum = single(inputWeights[3][h]);
            for (size_t i = 0; i < 3; ++i)
            {
                sum += product(inputWeights[i][h], in[i]);
            }
            hidden[h] = nearest<Q>(sum, 256);
            outputDeltas[h] = nearest<Q>(static_cast<Exact>(target[h].getValue()) - out[h].getValue(), 1);
        }
        for (size_t h = 0; h < 2; ++h)
        {
            hiddenDeltas[h] = nearest<Q>(static_cast<Exact>(hiddenWeights[h][0].getValue()) * outputDeltas[0] +
                                         static_cast<Exact>(hiddenWeights[h][1].getValue()) * outputDeltas[1], 256);
        }

        for (size_t o = 0; o < 2; ++o)
        {
            for (size_t h = 0; h < 2; ++h)
            {
                const long long expected = stepped(hiddenWeights[h][o], nearest<Q>(static_cast<Exact>(hidden[h]) * outputDeltas[o], 256));
                wrong += (static_cast<long long>(network.getHiddenLayerWeightForNeuronAndConnection(0, h, o).getValue()) != expected) ? 1u : 0u;
                limited += ((expected == -32768) || (expected == 32767)) ? 1u : 0u;
            }
            wrong += (static_cast<long long>(network.getHiddenLayerBiasNeuronWeightForConnection(0, o).getValue()) != stepped(hiddenWeights[2][o], outputDeltas[o])) ? 1u : 0u;
            for (size_t i = 0; i < 3; ++i)
            {
                const long long expected = stepped(inputWeights[i][o], nearest<Q>(static_cast<Exact>(in[i].getValue()) * hiddenDeltas[o], 256));
                wrong += (static_cast<long long>(network.getInputLayerWeightForNeuronAndConnection(i, o).getValue()) != expected) ? 1u : 0u;
            }
            wrong += (static_cast<long long>(network.getInputLayerBiasNeuronWeightForConnection(o).getValue()) != stepped(inputWeights[3][o], hiddenDeltas[o])) ? 1u : 0u;
        }
    }
    BOOST_TEST(wrong == 0u);
    BOOST_TEST(limited > 50u);     // the cases that used to wrap
}

// An LSTM cell with a linear candidate: c = f * c + i * candidate is rounded
// once, and so is h = o * tanh(c).
BOOST_AUTO_TEST_CASE(test_case_lstm_cell_rounds_once)
{
    using namespace exact_sum_tests;
    typedef tinymind::QValue<16, 16, true> Q;
    struct NoWeights
    {
        static Q generateRandomWeight()
        {
            return raw<Q>(0);
        }
    };
    typedef tinymind::FixedPointTransferFunctions<
        Q, NoWeights, tinymind::LinearActivationPolicy<Q>, tinymind::LinearActivationPolicy<Q>> TransferFunctions;
    typedef tinymind::LstmNeuralNetwork<Q, 1, tinymind::HiddenLayers<1>, 1, TransferFunctions> Network;
    std::mt19937 generator(43u);
    std::uniform_int_distribution<int> any(-200000, 200000);
    unsigned wrong = 0;

    for (unsigned round = 0; round < 100u; ++round)
    {
        Network network;
        Q biases[4];
        for (size_t gate = 0; gate < 4; ++gate)
        {
            biases[gate] = raw<Q>(any(generator));
            network.setInputLayerBiasWeightForConnection(gate, biases[gate]);
        }
        network.setHiddenLayerWeightForNeuronAndConnection(0, 0, 0, raw<Q>(65536));

        const Exact candidate = biases[0].getValue();
        const Exact inputGate = tinymind::SigmoidActivationPolicy<Q>::activationFunction(biases[1]).getValue();
        const Exact forgetGate = tinymind::SigmoidActivationPolicy<Q>::activationFunction(biases[2]).getValue();
        const Exact outputGate = tinymind::SigmoidActivationPolicy<Q>::activationFunction(biases[3]).getValue();
        Exact cell = 0;
        for (unsigned step = 0; step < 6u; ++step)
        {
            const Q in[1] = {raw<Q>(0)};
            Q out[1];
            network.feedForward(&in[0]);
            network.getLearnedValues(&out[0]);
            cell = nearest<Q>(forgetGate * cell + inputGate * candidate, 65536);
            const Exact squashed = tinymind::TanhActivationPolicy<Q>::activationFunction(raw<Q>(static_cast<long long>(cell))).getValue();
            wrong += differs(out[0], squashed * outputGate);
        }
    }
    BOOST_TEST(wrong == 0u);
}

// A weight that training would push past the end of the format stays there.
BOOST_AUTO_TEST_CASE(test_case_momentum_step_stays_in_the_format)
{
    using namespace exact_sum_tests;
    typedef tinymind::QValue<8, 8, true> Q;
    typedef tinymind::detail::MomentumStep<Q> Step;
    const Q one = raw<Q>(256);
    const Q large = raw<Q>(100 * 256);
    const Q none = raw<Q>(0);

    BOOST_TEST(Step::of(one, large, one, large, none, none).getValue() == 32767);     // -56 before
    BOOST_TEST(Step::of(large, large, none, none, none, none).getValue() == 32767);
    BOOST_TEST(Step::of(raw<Q>(-25600), large, none, none, none, none).getValue() == -32768);
    BOOST_TEST(Step::of(raw<Q>(128), raw<Q>(1), none, none, none, none).getValue() == 1);   // to nearest
    BOOST_TEST(Step::of(none, none, raw<Q>(255), raw<Q>(1), raw<Q>(255), raw<Q>(-1)).getValue() == 0);   // toward zero
    BOOST_TEST(Step::of(none, none, raw<Q>(300), raw<Q>(-2), none, none).getValue() == -2);
}
