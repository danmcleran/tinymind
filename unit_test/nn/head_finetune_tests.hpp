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

// Head-only fine-tuning: DenseHead (cpp/densehead.hpp) and PrototypeHead
// (cpp/prototypehead.hpp), the trainable and gradient-free classifiers that
// sit on top of a frozen model's embedding.
//
// The DenseHead cases check the forward pass and backward() against hand
// computation, the softmax loss against overflow in fixed point, that a head
// learns a separable task in double and Q16.16 under both loss policies, and
// that reloading the shipped weights undoes an adaptation exactly. The SGD
// step's rounding is pinned in sgd_step_rounding_tests.hpp with the other
// trainable layers. The PrototypeHead cases check the running mean, the
// count cap that turns it into a moving average, that a class never learned
// is never predicted, and learn(), predict() and distance() against exact
// integer arithmetic with values anywhere in the format.
//
// Included from nn_unit_test.cpp.

namespace head_finetune_tests
{
    typedef tinymind::QValue<16, 16, true> Q16;

    static Q16 q16(const double value)
    {
        return tinymind::ValueConverter<double, Q16>::convertToDestinationType(value);
    }

    static double toDouble(const Q16& value)
    {
        return static_cast<double>(value.getValue()) / 65536.0;
    }

    template<typename ValueType>
    static ValueType make(const double value);

    template<>
    Q16 make<Q16>(const double value)
    {
        return q16(value);
    }

    template<>
    double make<double>(const double value)
    {
        return value;
    }

    // Four Gaussian-free clusters in 3-D: class c sits at a fixed centre,
    // samples are the centre plus a small deterministic jitter.
    static const double centres[4][3] = {
        {0.8, 0.1, -0.3},
        {-0.6, 0.7, 0.2},
        {0.1, -0.8, 0.6},
        {-0.2, -0.1, -0.9}};

    static void sample(PortableUniformReal& jitter, const size_t c, double* x)
    {
        for (size_t i = 0; i < 3; ++i)
        {
            x[i] = centres[c][i] + jitter();
        }
    }

    // Trains a 3 -> 4 head on the clusters and returns its accuracy on fresh
    // samples.
    template<typename ValueType, typename LossPolicy>
    static double trainClusters(const double learningRate, const size_t steps)
    {
        typedef tinymind::DenseHead<ValueType, 3, 4, LossPolicy> HeadType;
        HeadType head;
        PortableUniformReal jitter(-0.15, 0.15, 3u);
        double x[3];
        ValueType input[3];
        ValueType inputDeltas[3];
        const ValueType rate = make<ValueType>(learningRate);
        for (size_t step = 0; step < steps; ++step)
        {
            const size_t c = step % 4;
            sample(jitter, c, x);
            for (size_t i = 0; i < 3; ++i)
            {
                input[i] = make<ValueType>(x[i]);
            }
            // Every other step also asks for the embedding gradient, which
            // must not change what the head learns.
            head.trainClass(&input[0], c, rate, ((step & 1u) != 0u) ? &inputDeltas[0] : nullptr);
        }

        size_t correct = 0;
        const size_t trials = 400;
        for (size_t t = 0; t < trials; ++t)
        {
            const size_t c = t % 4;
            sample(jitter, c, x);
            for (size_t i = 0; i < 3; ++i)
            {
                input[i] = make<ValueType>(x[i]);
            }
            correct += (head.predict(&input[0]) == c) ? 1u : 0u;
        }

        return static_cast<double>(correct) / static_cast<double>(trials);
    }
    // PrototypeHead against exact arithmetic on raw words, for a format of at
    // most 32 bits whose rounding policy truncates. The values lie anywhere in
    // the format, at several magnitudes, and every seventh trial uses only the
    // ends of the range, 0 and 1 LSB.
    template<typename ValueType>
    struct PrototypeRange
    {
        static constexpr size_t Inputs = 4;
        static constexpr size_t Classes = 3;
        static constexpr unsigned Bits = ValueType::NumberOfFixedBits + ValueType::NumberOfFractionalBits;

        static int64_t lowest()
        {
            return static_cast<int64_t>(ValueType::QFormatMinValue());
        }

        static int64_t highest()
        {
            return static_cast<int64_t>(ValueType::QFormatMaxValue());
        }

        static ValueType fromRaw(const int64_t raw)
        {
            ValueType value;
            value = static_cast<typename ValueType::FullWidthValueType>(raw);
            return value;
        }

        static int64_t toRaw(const ValueType& value)
        {
            return static_cast<int64_t>(value.getValue());
        }

        static int64_t draw(std::mt19937& generator, const size_t trial, const unsigned shift)
        {
            if ((trial % 7) == 0)
            {
                const int64_t ends[4] = {lowest(), highest(), 0, 1};
                return ends[generator() % 4u];
            }

            const int64_t range = highest() - lowest() + 1;
            const int64_t value = lowest() + (static_cast<int64_t>(generator()) % range);
            return value / (static_cast<int64_t>(1) << shift);
        }

        // Exact distances; one squared term is below 2^64 and is truncated to
        // the format's fractional bits, as the product of two QValues is.
        static void distances(const int64_t* const a, const int64_t* const b, uint64_t& squared, uint64_t& absolute)
        {
            squared = 0;
            absolute = 0;
            for (size_t i = 0; i < Inputs; ++i)
            {
                const uint64_t magnitude = static_cast<uint64_t>((a[i] > b[i]) ? (a[i] - b[i]) : (b[i] - a[i]));
                squared += (magnitude * magnitude) >> ValueType::NumberOfFractionalBits;
                absolute += magnitude;
            }
        }

        static size_t nearest(const uint64_t* const distance)
        {
            size_t best = 0;
            for (size_t c = 1; c < Classes; ++c)
            {
                best = (distance[c] < distance[best]) ? c : best;
            }

            return best;
        }

        static void check()
        {
            typedef tinymind::PrototypeHead<ValueType, Inputs, Classes> EuclideanHead;
            typedef tinymind::PrototypeHead<ValueType, Inputs, Classes, tinymind::ManhattanDistance<ValueType> > ManhattanHead;

            std::mt19937 generator(20261225u);
            size_t wrongClasses = 0;
            size_t wrongDistances = 0;
            size_t wrongMeans = 0;
            for (size_t trial = 0; trial < 20000; ++trial)
            {
                EuclideanHead euclidean;
                ManhattanHead manhattan;
                const unsigned shift = static_cast<unsigned>(generator() % Bits);
                const uint16_t count = static_cast<uint16_t>(1u + (generator() % (((trial % 5) == 0) ? 65535u : 6u)));
                int64_t input[Inputs];
                int64_t prototypes[Classes][Inputs];
                ValueType inputValues[Inputs];
                uint64_t squared[Classes];
                uint64_t absolute[Classes];

                for (size_t i = 0; i < Inputs; ++i)
                {
                    input[i] = draw(generator, trial, shift);
                    inputValues[i] = fromRaw(input[i]);
                }
                for (size_t c = 0; c < Classes; ++c)
                {
                    ValueType prototype[Inputs];
                    for (size_t i = 0; i < Inputs; ++i)
                    {
                        prototypes[c][i] = draw(generator, trial, shift);
                        prototype[i] = fromRaw(prototypes[c][i]);
                    }
                    euclidean.setPrototype(c, &prototype[0], count);
                    manhattan.setPrototype(c, &prototype[0], count);
                    distances(&input[0], &prototypes[c][0], squared[c], absolute[c]);

                    const uint64_t limit = static_cast<uint64_t>(highest());
                    wrongDistances += (static_cast<uint64_t>(toRaw(euclidean.distance(&inputValues[0], c))) != std::min(squared[c], limit)) ? 1u : 0u;
                    wrongDistances += (static_cast<uint64_t>(toRaw(manhattan.distance(&inputValues[0], c))) != std::min(absolute[c], limit)) ? 1u : 0u;
                }

                wrongClasses += (euclidean.predict(&inputValues[0]) != nearest(&squared[0])) ? 1u : 0u;
                wrongClasses += (manhattan.predict(&inputValues[0]) != nearest(&absolute[0])) ? 1u : 0u;

                euclidean.learn(&inputValues[0], 0);
                for (size_t i = 0; i < Inputs; ++i)
                {
                    const int64_t mean = prototypes[0][i] + ((input[i] - prototypes[0][i]) / static_cast<int64_t>(euclidean.getCount(0)));
                    wrongMeans += (toRaw(euclidean.getPrototype(0, i)) != mean) ? 1u : 0u;
                }
            }
            BOOST_TEST(wrongClasses == 0u);
            BOOST_TEST(wrongDistances == 0u);
            BOOST_TEST(wrongMeans == 0u);
        }
    };

    // DenseHead against exact integer arithmetic, with weights, inputs and
    // deltas anywhere in the format: every result is the exact one, or the
    // nearest value the format has. Up to 32-bit formats, so that every exact
    // sum fits int64_t.
    template<typename ValueType>
    struct DenseHeadRange
    {
        static const size_t Inputs = 5;
        static const size_t Outputs = 3;
        typedef tinymind::DenseHead<ValueType, Inputs, Outputs, tinymind::SquaredErrorHeadLoss<ValueType>> HeadType;
        typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;

        static int64_t lowest()
        {
            return static_cast<int64_t>(ValueType::QFormatMinValue());
        }

        static int64_t highest()
        {
            return static_cast<int64_t>(ValueType::QFormatMaxValue());
        }

        static int64_t limit(const int64_t value)
        {
            return std::min(std::max(value, lowest()), highest());
        }

        static int64_t raw(const ValueType& value)
        {
            return static_cast<int64_t>(value.getValue());
        }

        static ValueType fromRaw(const int64_t value)
        {
            ValueType result;
            result.setValue(static_cast<typename ValueType::FullWidthValueType>(value));
            return result;
        }

        // Mostly small values, now and then an end of the format.
        static ValueType draw(std::mt19937_64& generator, const unsigned shift)
        {
            const uint64_t span = static_cast<uint64_t>(highest() - lowest()) + 1u;
            const uint64_t pick = generator() % 40u;
            if (pick < 2u)
            {
                return fromRaw((pick == 0u) ? lowest() : highest());
            }
            const int64_t value = lowest() + static_cast<int64_t>(generator() % span);
            return fromRaw(value / (static_cast<int64_t>(1) << shift));
        }

        static int64_t product(const ValueType& a, const ValueType& b)
        {
            return static_cast<int64_t>(ValueType::RoundingPolicy::round(static_cast<ProductType>(raw(a) * raw(b))));
        }

        static int64_t stepped(const ValueType& weight, const ValueType& rate, const int64_t gradient)
        {
            const int64_t scaled = raw(rate) * limit(gradient);
            const int64_t half = static_cast<int64_t>(1) << (ValueType::NumberOfFractionalBits - 1);
            const int64_t change = (scaled < 0) ? -((half - scaled) >> ValueType::NumberOfFractionalBits)
                                                : ((scaled + half) >> ValueType::NumberOfFractionalBits);
            return limit(raw(weight) + change);
        }

        static void check()
        {
            std::mt19937_64 generator(1);
            const unsigned bits = ValueType::NumberOfFixedBits + ValueType::NumberOfFractionalBits;
            HeadType head;
            size_t wrong = 0;
            size_t limited = 0;

            for (unsigned trial = 0; trial < 4000u; ++trial)
            {
                const unsigned shift = trial % (bits - 1u);
                ValueType weights[Outputs][Inputs];
                ValueType biases[Outputs];
                ValueType input[Inputs];
                ValueType deltas[Outputs];
                ValueType logits[Outputs];
                ValueType inputDeltas[Inputs];
                const ValueType rate = fromRaw(static_cast<int64_t>(generator() % (static_cast<uint64_t>(1) << ValueType::NumberOfFractionalBits)));
                for (size_t o = 0; o < Outputs; ++o)
                {
                    for (size_t i = 0; i < Inputs; ++i)
                    {
                        weights[o][i] = draw(generator, shift);
                    }
                    biases[o] = draw(generator, shift);
                    deltas[o] = draw(generator, shift);
                }
                for (size_t i = 0; i < Inputs; ++i)
                {
                    input[i] = draw(generator, shift);
                }
                head.loadWeights(&weights[0][0], &biases[0]);

                size_t best = 0;
                int64_t sums[Outputs];
                head.forward(&input[0], &logits[0]);
                for (size_t o = 0; o < Outputs; ++o)
                {
                    sums[o] = raw(biases[o]);
                    for (size_t i = 0; i < Inputs; ++i)
                    {
                        sums[o] += product(weights[o][i], input[i]);
                    }
                    best = (sums[o] > sums[best]) ? o : best;
                    wrong += (raw(logits[o]) != limit(sums[o])) ? 1u : 0u;
                    limited += (sums[o] != limit(sums[o])) ? 1u : 0u;
                }
                wrong += (head.predict(&input[0]) != best) ? 1u : 0u;

                head.backward(&deltas[0], &inputDeltas[0]);
                head.update(&deltas[0], &input[0], rate);
                for (size_t i = 0; i < Inputs; ++i)
                {
                    int64_t sum = 0;
                    for (size_t o = 0; o < Outputs; ++o)
                    {
                        sum += product(weights[o][i], deltas[o]);
                        wrong += (raw(head.getWeight(o, i)) != stepped(weights[o][i], rate, product(deltas[o], input[i]))) ? 1u : 0u;
                    }
                    wrong += (raw(inputDeltas[i]) != limit(sum)) ? 1u : 0u;
                }
                for (size_t o = 0; o < Outputs; ++o)
                {
                    wrong += (raw(head.getBias(o)) != stepped(biases[o], rate, raw(deltas[o]))) ? 1u : 0u;
                }
            }
            BOOST_TEST(wrong == 0u);
            BOOST_TEST(limited > 1000u);    // the cases that used to wrap
        }
    };

    // A user's own distance policy: only the last input counts.
    template<typename ValueType>
    struct LastInputDistance
    {
        static ValueType distance(ValueType const* const a, ValueType const* const b, const size_t count)
        {
            return (a[count - 1] > b[count - 1]) ? (a[count - 1] - b[count - 1]) : (b[count - 1] - a[count - 1]);
        }
    };
}

BOOST_AUTO_TEST_SUITE(test_suite_head_finetune)

BOOST_AUTO_TEST_CASE(test_case_dense_head_forward_and_backward)
{
    typedef tinymind::DenseHead<double, 3, 2, tinymind::SquaredErrorHeadLoss<double>> HeadType;
    HeadType head;
    const double weights[6] = {0.5, -1.0, 2.0, 0.25, 0.75, -0.5};
    const double biases[2] = {0.125, -0.25};
    head.loadWeights(&weights[0], &biases[0]);

    // Output-major layout: weights[o * 3 + i].
    BOOST_TEST(head.getWeight(0, 2) == 2.0);
    BOOST_TEST(head.getWeight(1, 0) == 0.25);
    BOOST_TEST(head.getBias(1) == -0.25);
    const size_t parameters = HeadType::NumberOfParameters;
    BOOST_TEST(parameters == 8u);

    const double input[3] = {1.0, 2.0, -1.0};
    double logits[2];
    head.forward(&input[0], &logits[0]);
    BOOST_TEST(logits[0] == 0.125 + 0.5 - 2.0 - 2.0);
    BOOST_TEST(logits[1] == -0.25 + 0.25 + 1.5 + 0.5);
    BOOST_TEST(head.predict(&input[0]) == 1u);

    const double deltas[2] = {0.5, -2.0};
    double inputDeltas[3];
    head.backward(&deltas[0], &inputDeltas[0]);
    BOOST_TEST(inputDeltas[0] == 0.5 * 0.5 + 0.25 * -2.0);
    BOOST_TEST(inputDeltas[1] == -1.0 * 0.5 + 0.75 * -2.0);
    BOOST_TEST(inputDeltas[2] == 2.0 * 0.5 + -0.5 * -2.0);

    // update(): parameter += rate x delta x input.
    head.update(&deltas[0], &input[0], 0.5);
    BOOST_TEST(head.getWeight(0, 1) == -1.0 + 0.5 * 0.5 * 2.0);
    BOOST_TEST(head.getWeight(1, 2) == -0.5 + 0.5 * -2.0 * -1.0);
    BOOST_TEST(head.getBias(0) == 0.125 + 0.5 * 0.5);
    BOOST_TEST(head.getBias(1) == -0.25 + 0.5 * -2.0);
}

BOOST_AUTO_TEST_CASE(test_case_dense_head_train_returns_prediction_before_update)
{
    typedef tinymind::DenseHead<double, 1, 2, tinymind::SquaredErrorHeadLoss<double>> HeadType;
    HeadType head;
    const double weights[2] = {1.0, 0.0};
    const double biases[2] = {0.0, 0.0};
    head.loadWeights(&weights[0], &biases[0]);
    const double input[1] = {1.0};
    double inputDeltas[1];

    // Predicts 0, learns 1 with a large step: the return is the old guess,
    // the head now predicts 1, and inputDeltas used the old weights:
    // deltas (0 - 1, 1 - 0) -> 1 x -1 + 0 x 1.
    BOOST_TEST(head.trainClass(&input[0], 1, 1.0, &inputDeltas[0]) == 0u);
    BOOST_TEST(inputDeltas[0] == -1.0);
    BOOST_TEST(head.predict(&input[0]) == 1u);
}

BOOST_AUTO_TEST_CASE(test_case_softmax_head_loss)
{
    using namespace head_finetune_tests;

    // double: probabilities sum to 1, deltas to 0, and a shift of every
    // logit changes nothing.
    const double logits[3] = {1.0, 2.0, 0.5};
    const double shifted[3] = {101.0, 102.0, 100.5};
    double p[3];
    double ps[3];
    tinymind::SoftmaxCrossEntropyHeadLoss<double>::probabilities(&logits[0], &p[0], 3);
    tinymind::SoftmaxCrossEntropyHeadLoss<double>::probabilities(&shifted[0], &ps[0], 3);
    const double denominator = std::exp(1.0) + std::exp(2.0) + std::exp(0.5);
    for (size_t k = 0; k < 3; ++k)
    {
        BOOST_TEST(std::fabs(p[k] - std::exp(logits[k]) / denominator) < 1e-12);
        BOOST_TEST(std::fabs(ps[k] - p[k]) < 1e-12);
    }
    const double target[3] = {0.0, 1.0, 0.0};
    double deltas[3];
    tinymind::SoftmaxCrossEntropyHeadLoss<double>::outputDeltas(&logits[0], &target[0], &deltas[0], 3);
    BOOST_TEST(std::fabs(deltas[0] + deltas[1] + deltas[2]) < 1e-12);
    BOOST_TEST(deltas[1] > 0.0);

    // Q16.16: the same logits match double to the exp table's accuracy, and
    // logits far beyond exp's range (e^200 overflows Q16.16 many times over)
    // still give a clean one-hot instead of a wrapped sum.
    Q16 ql[3] = {q16(1.0), q16(2.0), q16(0.5)};
    Q16 qp[3];
    tinymind::SoftmaxCrossEntropyHeadLoss<Q16>::probabilities(&ql[0], &qp[0], 3);
    for (size_t k = 0; k < 3; ++k)
    {
        BOOST_TEST(std::fabs(toDouble(qp[k]) - p[k]) < 0.01);
    }
    Q16 big[3] = {q16(200.0), q16(150.0), q16(-200.0)};
    tinymind::SoftmaxCrossEntropyHeadLoss<Q16>::probabilities(&big[0], &qp[0], 3);
    BOOST_TEST(std::fabs(toDouble(qp[0]) - 1.0) < 0.001);
    BOOST_TEST(std::fabs(toDouble(qp[1])) < 0.001);
    BOOST_TEST(std::fabs(toDouble(qp[2])) < 0.001);
}

// Logits further apart than the format can express: the difference to the
// largest wraps to a value above 0, whose exp must not be used. Found by the
// proofs of the Rust port (tinymind-rattle).
BOOST_AUTO_TEST_CASE(test_case_softmax_head_loss_far_apart_logits)
{
    using namespace head_finetune_tests;
    typedef tinymind::QValue<8, 8, true> Q8;
    typedef tinymind::QValue<8, 8, true, tinymind::TruncatePolicy, tinymind::MinMaxSaturatePolicy> Q8Saturating;

    static const int pairs[][2] = {{50, -50}, {63, -64}, {64, -64}, {64, -65}, {70, -70}, {100, -60}, {127, -128}};
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i)
    {
        const int8_t high = static_cast<int8_t>(pairs[i][0]);
        const int8_t low = static_cast<int8_t>(pairs[i][1]);

        const Q8 logits[3] = {Q8(low, 0), Q8(high, 0), Q8(0, 0)};
        Q8 p[3];
        tinymind::SoftmaxCrossEntropyHeadLoss<Q8>::probabilities(&logits[0], &p[0], 3);
        BOOST_TEST(p[0].getValue() == 0);
        BOOST_TEST(p[1].getValue() == 256);
        BOOST_TEST(p[2].getValue() == 0);

        // A training step on the right class then changes nothing.
        const Q8 target[3] = {Q8(0, 0), Q8(1, 0), Q8(0, 0)};
        Q8 deltas[3];
        tinymind::SoftmaxCrossEntropyHeadLoss<Q8>::outputDeltas(&logits[0], &target[0], &deltas[0], 3);
        for (size_t k = 0; k < 3; ++k)
        {
            BOOST_TEST(deltas[k].getValue() == 0);
        }

        const Q8Saturating saturating[2] = {Q8Saturating(high, 0), Q8Saturating(low, 0)};
        Q8Saturating ps[2];
        tinymind::SoftmaxCrossEntropyHeadLoss<Q8Saturating>::probabilities(&saturating[0], &ps[0], 2);
        BOOST_TEST(ps[0].getValue() == 256);
        BOOST_TEST(ps[1].getValue() == 0);
    }

    const Q16 wide[2] = {q16(20000.0), q16(-20000.0)};
    Q16 pw[2];
    tinymind::SoftmaxCrossEntropyHeadLoss<Q16>::probabilities(&wide[0], &pw[0], 2);
    BOOST_TEST(pw[0].getValue() == 65536);
    BOOST_TEST(pw[1].getValue() == 0);
}

// The softmax sums one exp of up to 1 per class in the head's own type. At the
// limit the sum still fits; one class more does not compile in a DenseHead
// (unit_test/embedded/head_static_regressions.cpp). Found by the proofs of the
// Rust port (tinymind-rattle).
BOOST_AUTO_TEST_CASE(test_case_softmax_head_loss_class_limit)
{
    using namespace head_finetune_tests;
    typedef tinymind::QValue<8, 8, true> Q8;
    typedef tinymind::SoftmaxCrossEntropyHeadLoss<Q8> Loss8;
    typedef tinymind::SoftmaxCrossEntropyHeadLoss<Q16> Loss16;

    static_assert(Loss8::MaximumNumberOfClasses == 127, "Q8.8");
    static_assert(Loss16::MaximumNumberOfClasses == 32767, "Q16.16");
    static_assert(tinymind::SoftmaxCrossEntropyHeadLoss<tinymind::QValue<24, 8, true>>::MaximumNumberOfClasses == 8388607, "Q24.8");
    static_assert(tinymind::SoftmaxCrossEntropyHeadLoss<tinymind::QValue<8, 8, false>>::MaximumNumberOfClasses == 255, "unsigned Q8.8");
    static_assert(tinymind::SoftmaxCrossEntropyHeadLoss<double>::MaximumNumberOfClasses == ~static_cast<size_t>(0), "double");

    // Equal logits make the sum as large as it can be.
    const std::vector<Q8> logits8(Loss8::MaximumNumberOfClasses, Q8(3, 0));
    std::vector<Q8> p8(logits8.size());
    Loss8::probabilities(&logits8[0], &p8[0], p8.size());
    for (size_t k = 0; k < p8.size(); ++k)
    {
        BOOST_TEST(p8[k].getValue() == 256 / 127);
    }

    const std::vector<Q16> logits16(Loss16::MaximumNumberOfClasses, q16(3.0));
    std::vector<Q16> p16(logits16.size());
    Loss16::probabilities(&logits16[0], &p16[0], p16.size());
    size_t wrong = 0;
    for (size_t k = 0; k < p16.size(); ++k)
    {
        wrong += (p16[k].getValue() == 65536 / 32767) ? 0 : 1;
    }
    BOOST_TEST(wrong == 0u);

    // Past the limit, in a direct call, the sum stops at 127 instead of
    // wrapping to -128, which made every probability negative. No classes at
    // all is no work.
    const std::vector<Q8> logits300(300u, Q8(3, 0));
    std::vector<Q8> p300(logits300.size());
    Loss8::probabilities(&logits300[0], &p300[0], p300.size());
    size_t wrong300 = 0;
    for (size_t k = 0; k < p300.size(); ++k)
    {
        wrong300 += (p300[k].getValue() == 256 / 127) ? 0 : 1;
    }
    BOOST_TEST(wrong300 == 0u);
    Loss8::probabilities(&logits300[0], &p300[0], 0u);
    BOOST_TEST(p300[0].getValue() == 256 / 127);

    // A training step at the limit raises the right class and lowers the rest.
    static tinymind::DenseHead<Q8, 1, 127> head;
    const Q8 input[1] = {Q8(1, 0)};
    Q8 inputDeltas[1];
    head.trainClass(&input[0], 126, Q8(1, 0), &inputDeltas[0]);
    BOOST_TEST(inputDeltas[0].getValue() == 0);     // the weights were 0
    BOOST_TEST(head.predict(&input[0]) == 126u);
    BOOST_TEST(head.getBias(126).getValue() == 254);
    BOOST_TEST(head.getBias(0).getValue() == -2);

    // A head that only predicts may have more classes.
    static tinymind::DenseHead<Q8, 1, 200> wide;
    wide.setBias(199, Q8(1, 0));
    BOOST_TEST(wide.predict(&input[0]) == 199u);
}

// Logits, input deltas and weights that do not fit the format stop at its ends.
// They used to wrap: a logit of 200 in Q8.8 became -56, and the head predicted
// another class.
BOOST_AUTO_TEST_CASE(test_case_dense_head_values_beyond_the_format)
{
    typedef tinymind::QValue<8, 8, true> Q8;
    typedef tinymind::DenseHead<Q8, 2, 3, tinymind::SquaredErrorHeadLoss<Q8>> HeadType;
    HeadType head;
    const Q8 weights[6] = {Q8(10, 0), Q8(10, 0), Q8(1, 0), Q8(1, 0), Q8(11, 0), Q8(10, 0)};
    const Q8 biases[3] = {Q8(0, 0), Q8(0, 0), Q8(0, 0)};
    head.loadWeights(&weights[0], &biases[0]);

    const Q8 input[2] = {Q8(10, 0), Q8(10, 0)};
    Q8 logits[3];
    head.forward(&input[0], &logits[0]);        // 200, 20, 210
    BOOST_TEST(logits[0].getValue() == 32767);
    BOOST_TEST(logits[1].getValue() == 20 * 256);
    BOOST_TEST(logits[2].getValue() == 32767);
    BOOST_TEST(head.predict(&input[0]) == 2u);  // 210 beats 200

    const Q8 deltas[3] = {Q8(-10, 0), Q8(0, 0), Q8(-10, 0)};
    Q8 inputDeltas[2];
    head.backward(&deltas[0], &inputDeltas[0]);  // -210, -200
    BOOST_TEST(inputDeltas[0].getValue() == -32768);
    BOOST_TEST(inputDeltas[1].getValue() == -32768);

    // delta x input = -100, and the weight 10 - 100 = -90; then -190.
    head.update(&deltas[0], &input[0], Q8(1, 0));
    BOOST_TEST(head.getWeight(0, 0).getValue() == -90 * 256);
    head.update(&deltas[0], &input[0], Q8(1, 0));
    BOOST_TEST(head.getWeight(0, 0).getValue() == -32768);
    BOOST_TEST(head.getWeight(1, 0).getValue() == 256);
}

BOOST_AUTO_TEST_CASE(test_case_dense_head_whole_range)
{
    using namespace head_finetune_tests;

    DenseHeadRange<tinymind::QValue<8, 8, true>>::check();
    DenseHeadRange<tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy>>::check();
    DenseHeadRange<tinymind::QValue<8, 8, true, tinymind::TruncatePolicy, tinymind::MinMaxSaturatePolicy>>::check();
    DenseHeadRange<tinymind::QValue<4, 4, true>>::check();
    DenseHeadRange<tinymind::QValue<5, 7, true>>::check();
    DenseHeadRange<tinymind::QValue<8, 8, false>>::check();
}

// A long sum in a format with many fixed bits can leave even 64 bits, and then
// stops there. A format without a 1.0 trains towards its largest value.
BOOST_AUTO_TEST_CASE(test_case_dense_head_wide_sum_and_unit)
{
    typedef tinymind::QValue<24, 8, true> Q24;
    typedef tinymind::detail::LimitedDot<Q24, (static_cast<size_t>(1) << 10)> Dot;
    Q24 lowest;
    lowest.setValue(Q24::QFormatMinValue());
    Q24 zero;
    zero.setValue(0);

    // Each product is 2^54 raw, so 512 of them reach 2^63.
    Dot dot(zero);
    static_assert(!tinymind::detail::DotSum<Q24, (static_cast<size_t>(1) << 10)>::AlwaysFits, "the sum has to be checked");
    static_assert(tinymind::detail::DotSum<Q24, 32>::AlwaysFits, "32 products always fit");
    for (size_t i = 0; i < 1024u; ++i)
    {
        dot.add(lowest, lowest);
    }
    BOOST_TEST(dot.value().getValue() == Q24::QFormatMaxValue());
    BOOST_TEST((dot > Dot(zero)));

    typedef tinymind::QValue<1, 15, true> Q1;
    tinymind::DenseHead<Q1, 1, 2, tinymind::SquaredErrorHeadLoss<Q1>> head;
    Q1 input[1];
    Q1 rate;
    input[0].setValue(16384);
    rate.setValue(16384);
    Q1 inputDeltas[1];
    head.setWeight(1, 0, rate);
    head.trainClass(&input[0], 1, rate, &inputDeltas[0]);
    BOOST_TEST(head.predict(&input[0]) == 1u);
    // The logit was 1/4 and the target 32767/32768, so delta is 24575 raw.
    BOOST_TEST(inputDeltas[0].getValue() == 24575 / 2);
    BOOST_TEST(head.getBias(1).getValue() == (24575 + 1) / 2);
}

BOOST_AUTO_TEST_CASE(test_case_dense_head_learns_clusters)
{
    using namespace head_finetune_tests;
    BOOST_TEST((trainClusters<double, tinymind::SoftmaxCrossEntropyHeadLoss<double>>(0.1, 4000)) == 1.0);
    BOOST_TEST((trainClusters<double, tinymind::SquaredErrorHeadLoss<double>>(0.05, 4000)) == 1.0);
    BOOST_TEST((trainClusters<Q16, tinymind::SoftmaxCrossEntropyHeadLoss<Q16>>(0.1, 4000)) == 1.0);
    BOOST_TEST((trainClusters<Q16, tinymind::SquaredErrorHeadLoss<Q16>>(0.05, 4000)) == 1.0);
}

BOOST_AUTO_TEST_CASE(test_case_dense_head_adapts_and_reloads)
{
    using namespace head_finetune_tests;
    typedef tinymind::DenseHead<Q16, 3, 4> HeadType;

    // Ship a head trained on the clusters.
    HeadType head;
    PortableUniformReal jitter(-0.15, 0.15, 5u);
    double x[3];
    Q16 input[3];
    for (size_t step = 0; step < 4000; ++step)
    {
        const size_t c = step % 4;
        sample(jitter, c, x);
        for (size_t i = 0; i < 3; ++i)
        {
            input[i] = q16(x[i]);
        }
        head.trainClass(&input[0], c, q16(0.1));
    }
    Q16 shippedWeights[HeadType::NumberOfWeights];
    Q16 shippedBiases[HeadType::NumberOfBiases];
    for (size_t o = 0; o < 4; ++o)
    {
        for (size_t i = 0; i < 3; ++i)
        {
            shippedWeights[o * 3 + i] = head.getWeight(o, i);
        }
        shippedBiases[o] = head.getBias(o);
    }

    // On the device the labels of classes 0 and 1 swap (a sensor remapped):
    // the shipped head gets those wrong, a few labelled samples fix it.
    size_t wrongBefore = 0;
    for (size_t c = 0; c < 2; ++c)
    {
        sample(jitter, c, x);
        for (size_t i = 0; i < 3; ++i)
        {
            input[i] = q16(x[i]);
        }
        wrongBefore += (head.predict(&input[0]) != (1u - c)) ? 1u : 0u;
    }
    BOOST_TEST(wrongBefore == 2u);

    static const size_t relabel[4] = {1, 0, 2, 3};
    for (size_t step = 0; step < 800; ++step)
    {
        const size_t c = step % 4;
        sample(jitter, c, x);
        for (size_t i = 0; i < 3; ++i)
        {
            input[i] = q16(x[i]);
        }
        head.trainClass(&input[0], relabel[c], q16(0.1));
    }
    size_t correct = 0;
    for (size_t t = 0; t < 400; ++t)
    {
        const size_t c = t % 4;
        sample(jitter, c, x);
        for (size_t i = 0; i < 3; ++i)
        {
            input[i] = q16(x[i]);
        }
        correct += (head.predict(&input[0]) == relabel[c]) ? 1u : 0u;
    }
    BOOST_TEST(correct == 400u);

    // Reloading the shipped parameters undoes the adaptation bit for bit.
    head.loadWeights(&shippedWeights[0], &shippedBiases[0]);
    for (size_t o = 0; o < 4; ++o)
    {
        for (size_t i = 0; i < 3; ++i)
        {
            BOOST_TEST(head.getWeight(o, i) == shippedWeights[o * 3 + i]);
        }
        BOOST_TEST(head.getBias(o) == shippedBiases[o]);
    }
}

BOOST_AUTO_TEST_CASE(test_case_prototype_head_running_mean)
{
    typedef tinymind::PrototypeHead<double, 2, 3> HeadType;
    HeadType head;
    const double probe[2] = {0.0, 0.0};

    // Nothing learned: no class to predict.
    BOOST_TEST(head.predict(&probe[0]) == 3u);

    const double a[2] = {1.0, 2.0};
    const double b[2] = {3.0, -2.0};
    const double c[2] = {2.0, 0.0};
    head.learn(&a[0], 1);
    head.learn(&b[0], 1);
    head.learn(&c[0], 1);
    BOOST_TEST(head.getCount(1) == 3u);
    BOOST_TEST(std::fabs(head.getPrototype(1, 0) - 2.0) < 1e-12);
    BOOST_TEST(std::fabs(head.getPrototype(1, 1) - 0.0) < 1e-12);

    // Only class 1 is known, so even a far input maps to it.
    const double far[2] = {-50.0, 50.0};
    BOOST_TEST(head.predict(&far[0]) == 1u);

    const double d[2] = {-4.0, 4.0};
    head.learn(&d[0], 2);
    BOOST_TEST(head.predict(&far[0]) == 2u);
    BOOST_TEST(head.predict(&c[0]) == 1u);
    BOOST_TEST(head.distance(&c[0], 2) == 36.0 + 16.0);

    head.forget(2);
    BOOST_TEST(head.getCount(2) == 0u);
    BOOST_TEST(head.predict(&far[0]) == 1u);
}

BOOST_AUTO_TEST_CASE(test_case_prototype_head_count_cap)
{
    typedef tinymind::PrototypeHead<double, 1, 1> HeadType;
    HeadType head;
    head.setMaximumCount(4);
    const double zero[1] = {0.0};
    const double one[1] = {1.0};

    // Four zeros fill the cap; every later sample moves the prototype by a
    // quarter of the way, an exponential moving average.
    for (size_t i = 0; i < 4; ++i)
    {
        head.learn(&zero[0], 0);
    }
    BOOST_TEST(head.getCount(0) == 4u);
    head.learn(&one[0], 0);
    BOOST_TEST(head.getCount(0) == 4u);
    BOOST_TEST(head.getPrototype(0, 0) == 0.25);
    head.learn(&one[0], 0);
    BOOST_TEST(head.getPrototype(0, 0) == 0.25 + 0.75 * 0.25);

    // Lowering the cap clamps the counts; 0 means 1 (track the last sample).
    head.setMaximumCount(0);
    BOOST_TEST(head.getMaximumCount() == 1u);
    BOOST_TEST(head.getCount(0) == 1u);
    head.learn(&zero[0], 0);
    BOOST_TEST(head.getPrototype(0, 0) == 0.0);

    // setPrototype loads a shipped prototype with its weight.
    head.setMaximumCount(100);
    const double shipped[1] = {2.0};
    head.setPrototype(0, &shipped[0], 3);
    head.learn(&zero[0], 0);
    BOOST_TEST(head.getCount(0) == 4u);
    BOOST_TEST(head.getPrototype(0, 0) == 1.5);
}

BOOST_AUTO_TEST_CASE(test_case_prototype_head_fixed_point)
{
    using namespace head_finetune_tests;
    typedef tinymind::PrototypeHead<Q16, 3, 4> EuclideanHead;
    typedef tinymind::PrototypeHead<Q16, 3, 4, tinymind::ManhattanDistance<Q16>> ManhattanHead;
    EuclideanHead euclidean;
    ManhattanHead manhattan;
    PortableUniformReal jitter(-0.15, 0.15, 9u);
    double x[3];
    Q16 input[3];
    double sums[4][3] = {{0.0}};
    const size_t perClass = 50;
    for (size_t step = 0; step < 4 * perClass; ++step)
    {
        const size_t c = step % 4;
        sample(jitter, c, x);
        for (size_t i = 0; i < 3; ++i)
        {
            input[i] = q16(x[i]);
            sums[c][i] += toDouble(input[i]);
        }
        euclidean.learn(&input[0], c);
        manhattan.learn(&input[0], c);
    }

    // The running mean in Q16.16 stays within a few LSBs of the exact mean
    // of the same quantized samples.
    for (size_t c = 0; c < 4; ++c)
    {
        for (size_t i = 0; i < 3; ++i)
        {
            const double exact = sums[c][i] / static_cast<double>(perClass);
            BOOST_TEST(std::fabs(toDouble(euclidean.getPrototype(c, i)) - exact) < 8.0 / 65536.0);
        }
    }

    size_t correctEuclidean = 0;
    size_t correctManhattan = 0;
    for (size_t t = 0; t < 400; ++t)
    {
        const size_t c = t % 4;
        sample(jitter, c, x);
        for (size_t i = 0; i < 3; ++i)
        {
            input[i] = q16(x[i]);
        }
        correctEuclidean += (euclidean.predict(&input[0]) == c) ? 1u : 0u;
        correctManhattan += (manhattan.predict(&input[0]) == c) ? 1u : 0u;
    }
    BOOST_TEST(correctEuclidean == 400u);
    BOOST_TEST(correctManhattan == 400u);
}

// In Q8.8 a squared distance wrapped from 128 up, which one difference of 11.4
// is enough for, and a far prototype then won with a distance below 0.
BOOST_AUTO_TEST_CASE(test_case_prototype_head_far_prototype_does_not_win)
{
    typedef tinymind::QValue<8, 8, true> Q8;
    tinymind::PrototypeHead<Q8, 1, 2> head;
    const Q8 one(1, 0);
    const Q8 fourteen(14, 0);
    const Q8 two(2, 0);
    head.learn(&one, 0);
    head.learn(&fourteen, 1);
    BOOST_TEST(head.predict(&two) == 0u);
    BOOST_TEST(head.distance(&two, 0).getValue() == 256);
    BOOST_TEST(head.distance(&two, 1).getValue() == 32767); // 144 does not fit

    // Both distances are past the format's largest value: 169 and 361.
    const Q8 far(20, 0);
    head.forget(1);
    head.learn(&two, 1);
    head.forget(0);
    const Q8 seven(7, 0);
    head.learn(&seven, 0);
    BOOST_TEST(head.predict(&far) == 0u);
}

// input - prototype wrapped when the two were half the format apart, and the
// prototype moved away from the sample: 100 learned -60 and went to -108.
BOOST_AUTO_TEST_CASE(test_case_prototype_head_learns_a_far_sample)
{
    typedef tinymind::QValue<8, 8, true> Q8;
    tinymind::PrototypeHead<Q8, 1, 1> head;
    const Q8 high(100, 0);
    const Q8 low(-60, 0);
    head.learn(&high, 0);
    head.learn(&low, 0);
    BOOST_TEST(head.getPrototype(0, 0).getValue() == 20 * 256);
}

BOOST_AUTO_TEST_CASE(test_case_prototype_head_whole_range)
{
    using head_finetune_tests::PrototypeRange;
    PrototypeRange<tinymind::QValue<8, 8, true> >::check();
    PrototypeRange<tinymind::QValue<16, 16, true> >::check();
    PrototypeRange<tinymind::QValue<4, 4, true> >::check();
    PrototypeRange<tinymind::QValue<8, 16, true> >::check(); // narrower than its word
    PrototypeRange<tinymind::QValue<1, 15, true> >::check();
    PrototypeRange<tinymind::QValue<8, 8, false> >::check();
    PrototypeRange<tinymind::QValue<16, 16, false> >::check();
    PrototypeRange<tinymind::QValue<8, 8, true, tinymind::TruncatePolicy, tinymind::MinMaxSaturatePolicy> >::check();
}

// Q32.32: the difference of the input and the first prototype is most of the
// format, and its square needs 126 bits.
BOOST_AUTO_TEST_CASE(test_case_prototype_head_q32_32)
{
    typedef tinymind::QValue<32, 32, true> Q32;
    tinymind::PrototypeHead<Q32, 1, 2> head;
    const Q32 near(-1000000000, 0);
    const Q32 far(2000000000, 0);
    const Q32 input(-1900000000, 0);
    head.learn(&far, 0);
    head.learn(&near, 1);
    BOOST_TEST(head.predict(&input) == 1u);
    head.learn(&input, 0);
    BOOST_TEST((head.getPrototype(0, 0) == Q32(50000000, 0)));
}

BOOST_AUTO_TEST_CASE(test_case_prototype_head_custom_distance)
{
    typedef tinymind::QValue<8, 8, true> Q8;
    tinymind::PrototypeHead<Q8, 2, 2, head_finetune_tests::LastInputDistance<Q8> > head;
    const Q8 a[2] = {Q8(0, 0), Q8(9, 0)};
    const Q8 b[2] = {Q8(50, 0), Q8(1, 0)};
    const Q8 input[2] = {Q8(0, 0), Q8(2, 0)};
    head.learn(&a[0], 0);
    head.learn(&b[0], 1);
    BOOST_TEST(head.predict(&input[0]) == 1u);
}

BOOST_AUTO_TEST_SUITE_END()
