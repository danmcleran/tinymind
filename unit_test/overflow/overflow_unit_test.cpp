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

// Every fixed-point layer, activation, loss, optimizer and network on values
// from the whole range of its format, built with
// TINYMIND_CHECK_QVALUE_OVERFLOW: no QValue operator inside the library may
// wrap. A wrapped result has the wrong sign, and no sanitizer reports it.
// The second half compares results with double arithmetic limited to the
// format, because an intermediate that is limited where it should not be
// does not wrap either.

#define BOOST_TEST_MODULE overflow_unit_test
#include <boost/test/included/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>

#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "anfis.hpp"
#include "batchnorm.hpp"
#include "binarylayer.hpp"
#include "bspline.hpp"
#include "cfc.hpp"
#include "conv1d.hpp"
#include "conv2d.hpp"
#include "densehead.hpp"
#include "depthwiseconv2d.hpp"
#include "dropout.hpp"
#include "error.hpp"
#include "fft1d.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "gradientClipping.hpp"
#include "kan.hpp"
#include "kanTransferFunctions.hpp"
#include "learningRateSchedule.hpp"
#include "ltc.hpp"
#include "moe.hpp"
#include "neuralnet.hpp"
#include "pointwiseconv2d.hpp"
#include "pool1d.hpp"
#include "pool2d.hpp"
#include "prototypehead.hpp"
#include "qlearn.hpp"
#include "rmsprop.hpp"
#include "selfattention1d.hpp"
#include "ternarylayer.hpp"
#include "upsample1d.hpp"
#include "weightDecay.hpp"

namespace
{
    unsigned numberOfWraps = 0;
}

namespace tinymind
{
    void onQValueOverflow()
    {
        ++numberOfWraps;
    }
}

namespace
{
    typedef tinymind::QValue<4, 12, true> Q4_12;
    typedef tinymind::QValue<8, 8, true> Q8_8;
    typedef tinymind::QValue<16, 16, true> Q16_16;

    // Values at the ends of the format, near 0 and 1, and anywhere between.
    template<typename Q>
    struct Values
    {
        static std::mt19937_64& generator()
        {
            static std::mt19937_64 instance(17u);
            return instance;
        }

        static Q next()
        {
            const long long low = static_cast<long long>(Q::QFormatMinValue());
            const long long high = static_cast<long long>(Q::QFormatMaxValue());
            const long long one = 1ll << Q::NumberOfFractionalBits;
            const long long corners[] = {low, low + 1, high, high - 1, 0, 1, -1, one, -one, low / 2, high / 2};
            const unsigned pick = static_cast<unsigned>(generator()() % 20u);
            if (pick < 11u)
            {
                return raw(corners[pick]);
            }
            const long long limit = (pick < 15u) ? one : high;
            return raw(std::uniform_int_distribution<long long>(-limit, limit)(generator()));
        }

        // A rate, in [0, 1].
        static Q rate()
        {
            return raw(std::uniform_int_distribution<long long>(0, 1ll << Q::NumberOfFractionalBits)(generator()));
        }

        static Q raw(const long long value)
        {
            return Q::fromRaw(static_cast<typename Q::FullWidthValueType>(value));
        }

        // As a network's source of random weights.
        static Q generateRandomWeight()
        {
            return next();
        }

        template<size_t N>
        static void fill(Q (&values)[N])
        {
            for (Q& v : values) { v = next(); }
        }
    };

    // The number of operators that wrapped while body ran.
    template<typename Body>
    unsigned wraps(const Body& body)
    {
        numberOfWraps = 0;
        for (unsigned round = 0; round < 300u; ++round)
        {
            body();
        }
        return numberOfWraps;
    }

    template<typename Q>
    double real(const Q& value)
    {
        return static_cast<double>(value.getValue()) / static_cast<double>(1ull << Q::NumberOfFractionalBits);
    }

    template<typename Q>
    double limited(const double value)
    {
        return std::min(real(Values<Q>::raw(static_cast<long long>(Q::QFormatMaxValue()))), std::max(real(Values<Q>::raw(static_cast<long long>(Q::QFormatMinValue()))), value));
    }

    template<typename Q>
    double lsbs(const double difference)
    {
        return std::fabs(difference) * static_cast<double>(1ull << Q::NumberOfFractionalBits);
    }

    template<typename Policy, typename Q>
    void activate()
    {
        const Q x = Values<Q>::next();
        (void)Policy::activationFunction(x);
        (void)Policy::activationFunctionDerivative(x);
    }

    // For the policies whose derivative takes the output.
    template<typename Policy, typename Q>
    void activateAndDifferentiate()
    {
        (void)Policy::activationFunctionDerivative(Policy::activationFunction(Values<Q>::next()));
    }

    template<typename Q>
    unsigned wrapsInActivations()
    {
        return wraps([]()
        {
            activate<tinymind::LinearActivationPolicy<Q>, Q>();
            activate<tinymind::ReluActivationPolicy<Q>, Q>();
            activate<tinymind::CappedReluActivationPolicy<Q, 6>, Q>();
            activate<tinymind::GeluActivationPolicy<Q>, Q>();
            activate<tinymind::SiLUActivationPolicy<Q>, Q>();
            activateAndDifferentiate<tinymind::SigmoidActivationPolicy<Q>, Q>();
            activateAndDifferentiate<tinymind::TanhActivationPolicy<Q>, Q>();
            activateAndDifferentiate<tinymind::EluActivationPolicy<Q>, Q>();

            Q values[5], results[5], targets[5];
            Values<Q>::fill(values);
            Values<Q>::fill(targets);
            tinymind::SoftmaxActivationPolicy<Q>::activationFunction(values, results, 5);
            tinymind::SoftmaxActivationPolicy<Q>::activationFunctionDerivative(results, targets, values, 5);
        });
    }

    // forward(), and for a trainable layer backward() and updateWeights().
    template<typename Layer, typename Q>
    void trainLayer()
    {
        static Layer layer;
        Q input[Layer::InputSize], output[Layer::OutputSize], deltas[Layer::OutputSize], inputDeltas[Layer::InputSize];

        layer.template initializeWeights<Values<Q> >();
        Values<Q>::fill(input);
        Values<Q>::fill(deltas);
        layer.forward(input, output);
        layer.backward(deltas, input, inputDeltas);
        layer.updateWeights(Values<Q>::rate());
    }

    template<typename Layer, typename Q>
    void runLayer()
    {
        static Layer layer;
        Q input[Layer::InputSize], output[Layer::OutputSize], deltas[Layer::OutputSize], inputDeltas[Layer::InputSize];

        Values<Q>::fill(input);
        Values<Q>::fill(deltas);
        layer.forward(input, output);
        layer.backward(deltas, inputDeltas);
    }

    template<typename Layer, typename Q>
    void trainLatentLayer(void (Layer::*pack)())
    {
        static Layer layer;
        Q input[9], output[4], deltas[4], inputDeltas[9];

        for (size_t o = 0; o < 4; ++o)
        {
            for (size_t i = 0; i < 9; ++i)
            {
                layer.setLatentWeight(o, i, Values<Q>::next());
            }
            layer.setBias(o, Values<Q>::next());
        }
        (layer.*pack)();
        Values<Q>::fill(input);
        Values<Q>::fill(deltas);
        layer.forward(input, output);
        layer.backward(deltas, input, inputDeltas);
        layer.updateWeights(Values<Q>::rate());
    }

    template<typename Q>
    unsigned wrapsInLayers()
    {
        return wraps([]()
        {
            trainLayer<tinymind::Conv1D<Q, 9, 3, 2, 2>, Q>();
            trainLayer<tinymind::Conv2D<Q, 5, 6, 2, 2, 3, 1, 2, 2>, Q>();
            trainLayer<tinymind::DepthwiseConv2D<Q, 4, 5, 3, 2, 3, 2, 1>, Q>();
            trainLayer<tinymind::PointwiseConv2D<Q, 2, 3, 4, 3>, Q>();
            runLayer<tinymind::MaxPool1D<Q, 12, 3>, Q>();
            runLayer<tinymind::AvgPool1D<Q, 12, 3>, Q>();
            runLayer<tinymind::MaxPool2D<Q, 4, 4, 2, 2, 2>, Q>();
            runLayer<tinymind::AvgPool2D<Q, 4, 4, 2, 2, 2>, Q>();
            runLayer<tinymind::GlobalAvgPool2D<Q, 4, 4, 2>, Q>();
            runLayer<tinymind::UpsampleNearest1D<Q, 5, 3, 2>, Q>();
            runLayer<tinymind::UpsampleLinear1D<Q, 5, 3, 2>, Q>();
            trainLatentLayer<tinymind::BinaryDense<Q, 9, 4>, Q>(&tinymind::BinaryDense<Q, 9, 4>::binarizeWeights);
            trainLatentLayer<tinymind::TernaryDense<Q, 9, 4, 50>, Q>(&tinymind::TernaryDense<Q, 9, 4, 50>::ternarizeWeights);

            {
                static tinymind::Dropout<Q, 8, 50> dropout;
                Q input[8], output[8];
                Values<Q>::fill(input);
                dropout.forward(input, output);
                dropout.backward(output, input);
            }
            {
                typedef tinymind::SelfAttention1D<Q, 4, 3, 2> Attention;
                static Attention attention;
                Q input[Attention::InputSize], output[Attention::OutputSize], inputDeltas[Attention::InputSize];
                attention.template initializeWeights<Values<Q> >();
                Values<Q>::fill(input);
                attention.forward(input, output);
                Values<Q>::fill(output);
                attention.backward(output, inputDeltas);
                attention.updateWeights(Values<Q>::rate());
            }
            {
                static tinymind::BatchNorm1D<Q, 3, 4> norm;
                Q input[12], output[12], inputDeltas[12];
                for (size_t i = 0; i < 3; ++i)
                {
                    norm.setGamma(i, Values<Q>::next());
                    norm.setBeta(i, Values<Q>::next());
                }
                Values<Q>::fill(input);
                norm.forwardBatch(input, output, 4);
                Values<Q>::fill(output);
                norm.backwardBatch(output, inputDeltas, 4);
                norm.updateParameters(Values<Q>::rate());
                norm.setTraining(false);
                norm.forward(input, output);
                norm.setTraining(true);
            }
            {
                static tinymind::DenseHead<Q, 6, 3> head;
                Q input[6], inputDeltas[6];
                head.template initializeWeights<Values<Q> >();
                Values<Q>::fill(input);
                (void)head.trainClass(input, 1, Values<Q>::rate(), inputDeltas);
                (void)head.predict(input);
            }
            {
                static tinymind::DenseHead<Q, 6, 3, tinymind::SquaredErrorHeadLoss<Q> > head;
                Q input[6], targets[3], inputDeltas[6];
                head.template initializeWeights<Values<Q> >();
                Values<Q>::fill(input);
                Values<Q>::fill(targets);
                (void)head.train(input, targets, Values<Q>::rate(), inputDeltas);
            }
            {
                static tinymind::PrototypeHead<Q, 6, 3> head;
                Q input[6];
                Values<Q>::fill(input);
                head.learn(input, Values<Q>::generator()() % 3u);
                Values<Q>::fill(input);
                (void)head.predict(input);
                (void)head.distance(input, 0);
            }
            {
                static tinymind::MixtureOfExperts<Q, 4, 2, 3> experts;
                Q input[4], output[2];
                experts.template initializeWeights<Values<Q> >();
                Values<Q>::fill(input);
                experts.forward(input, output);
            }
        });
    }

    template<typename Q>
    unsigned wrapsInLosses()
    {
        return wraps([]()
        {
            Q targets[4], outputs[4];
            Values<Q>::fill(targets);
            Values<Q>::fill(outputs);
            (void)tinymind::MeanSquaredErrorCalculator<Q, 4>::calculateError(targets, outputs);
            (void)tinymind::CrossEntropyLossCalculator<Q, 4>::calculateError(targets, outputs);
            (void)tinymind::GradientClipByValue<Q>::clip(targets[0]);
            (void)tinymind::L2WeightDecay<Q>::applyDecay(targets[0], outputs[0]);
            static tinymind::StepDecaySchedule<Q, 1> schedule;
            (void)schedule.step(targets[0]);
        });
    }

    // One weight, as the optimizers see a layer.
    template<typename Q>
    struct OneWeight
    {
        Q getFirstMomentForNeuronAndConnection(size_t, size_t) const { return m; }
        Q getSecondMomentForNeuronAndConnection(size_t, size_t) const { return v; }
        void setFirstMomentForNeuronAndConnection(size_t, size_t, const Q& value) { m = value; }
        void setSecondMomentForNeuronAndConnection(size_t, size_t, const Q& value) { v = value; }
        Q getWeightForNeuronAndConnection(size_t, size_t) const { return w; }
        void setWeightForNeuronAndConnection(size_t, size_t, const Q& value) { w = value; }

        Q m, v, w;
    };

    template<typename Optimizer, typename Q>
    unsigned wrapsInOptimizer()
    {
        return wraps([]()
        {
            Optimizer optimizer;
            OneWeight<Q> weight;
            weight.w = Values<Q>::next();
            for (unsigned i = 0; i < 20u; ++i)
            {
                optimizer.step();
                optimizer.template updateWeights<OneWeight<Q> >(weight, 0, 0, Values<Q>::next(), Values<Q>::rate());
            }
        });
    }

    template<typename Q, typename Hidden, typename Optimizer = tinymind::NullOptimizerPolicy<Q> >
    struct Functions
    {
        typedef tinymind::FixedPointTransferFunctions<Q, Values<Q>, Hidden, tinymind::LinearActivationPolicy<Q>, 2,
                                                      tinymind::DefaultNetworkInitializer<Q>, tinymind::MeanSquaredErrorCalculator<Q, 2>,
                                                      tinymind::ZeroToleranceCalculator<Q>, tinymind::GradientClipByValue<Q>,
                                                      tinymind::L2WeightDecay<Q>, tinymind::StepDecaySchedule<Q, 10>, Optimizer> Type;
    };

    template<typename Network, typename Q>
    unsigned wrapsInNetwork()
    {
        return wraps([]()
        {
            Network network;
            network.setLearningRate(Values<Q>::rate());
            network.setMomentumRate(Values<Q>::rate());
            network.setAccelerationRate(Values<Q>::rate());
            for (unsigned i = 0; i < 4u; ++i)
            {
                Q input[3], target[2], output[2], deltas[3];
                Values<Q>::fill(input);
                Values<Q>::fill(target);
                network.feedForward(input);
                network.getLearnedValues(output);
                (void)network.calculateError(target);
                network.trainNetwork(target);
                network.getInputDeltas(deltas);
            }
        });
    }

    template<typename Q>
    unsigned wrapsInNetworks()
    {
        typedef typename Functions<Q, tinymind::TanhActivationPolicy<Q> >::Type Tanh;
        typedef typename Functions<Q, tinymind::GeluActivationPolicy<Q> >::Type Gelu;
        typedef typename Functions<Q, tinymind::ReluActivationPolicy<Q>, tinymind::AdamOptimizer<Q> >::Type Adam;

        return wrapsInNetwork<tinymind::NeuralNetwork<Q, 3, tinymind::HiddenLayers<4, 3>, 2, Tanh>, Q>() +
               wrapsInNetwork<tinymind::NeuralNetwork<Q, 3, tinymind::HiddenLayers<4>, 2, Gelu>, Q>() +
               wrapsInNetwork<tinymind::NeuralNetwork<Q, 3, tinymind::HiddenLayers<4>, 2, Adam>, Q>() +
               wrapsInNetwork<tinymind::NeuralNetwork<Q, 3, tinymind::HiddenLayers<4>, 2, Tanh, true, 2>, Q>() +
               wrapsInNetwork<tinymind::ElmanNeuralNetwork<Q, 3, 4, 2, Tanh>, Q>() +
               wrapsInNetwork<tinymind::LstmNeuralNetwork<Q, 3, tinymind::HiddenLayers<4>, 2, Tanh>, Q>() +
               wrapsInNetwork<tinymind::GruNeuralNetwork<Q, 3, tinymind::HiddenLayers<4>, 2, Tanh>, Q>();
    }

    template<typename Q, size_t GridSize, size_t SplineDegree>
    unsigned wrapsInKan()
    {
        typedef tinymind::KanTransferFunctions<Q, Values<Q>, 1> KanFunctions;
        typedef tinymind::KolmogorovArnoldNetwork<Q, 2, 1, 3, 1, KanFunctions, true, 1, GridSize, SplineDegree> Network;

        return wraps([]()
        {
            Network network;
            network.setLearningRate(Values<Q>::rate());
            for (unsigned i = 0; i < 3u; ++i)
            {
                Q input[2], target[1], output[1];
                Values<Q>::fill(input);
                Values<Q>::fill(target);
                network.feedForward(input);
                network.getLearnedValues(output);
                (void)network.calculateError(target);
                network.trainNetwork(target);
            }
        });
    }

    template<typename Q>
    unsigned wrapsInCells()
    {
        return wraps([]()
        {
            {
                typedef tinymind::ltc::LtcCell<2, 3> Cell;
                Q p[Cell::NumParams], input[2], state[3];
                Values<Q>::fill(p);
                Values<Q>::fill(input);
                Values<Q>::fill(state);
                Cell::step(p, input, state, state, 0.5, 3);
            }
            {
                typedef tinymind::cfc::CfCCell<2, 3, 4> Cell;
                Q p[Cell::NumParams], input[2], state[3];
                Values<Q>::fill(p);
                Values<Q>::fill(input);
                Values<Q>::fill(state);
                Cell::step(p, input, state, state, 0.5);
            }
        });
    }

    template<typename Q, size_t N>
    void setTwiddles(tinymind::FFT1D<Q, N>& fft)
    {
        Q c[N / 2], s[N / 2];
        for (size_t k = 0; k < N / 2; ++k)
        {
            const double angle = -2.0 * 3.14159265358979323846 * static_cast<double>(k) / static_cast<double>(N);
            c[k] = Q::fromReal(std::cos(angle));
            s[k] = Q::fromReal(std::sin(angle));
        }
        fft.setTwiddleFactors(c, s);
    }

    template<typename Q>
    unsigned wrapsInFft()
    {
        static tinymind::FFT1D<Q, 16> fft;
        setTwiddles(fft);

        return wraps([]()
        {
            Q re[16], im[16], power[16];
            Values<Q>::fill(re);
            Values<Q>::fill(im);
            fft.forward(re, im);
            tinymind::FFT1D<Q, 16>::magnitudeSquared(re, im, power);
            Values<Q>::fill(re);
            Values<Q>::fill(im);
            fft.inverse(re, im);
        });
    }
}

// The build reports a wrap at all: without this every count below would be 0
// in a build that lost the macro.
BOOST_AUTO_TEST_CASE(test_case_overflow_is_reported)
{
    typedef tinymind::QValue<5, 7, true> Q5_7;                     // narrower than its word
    typedef tinymind::QValue<8, 8, false> UQ8_8;
    typedef tinymind::QValue<8, 8, true, tinymind::TruncatePolicy, tinymind::MinMaxSaturatePolicy> Limited;

    const Q8_8 hundred = Q8_8::fromInteger(100);
    BOOST_TEST(wraps([&]() { (void)(hundred + hundred); }) == 300u);
    BOOST_TEST(wraps([&]() { (void)(Q8_8::fromInteger(-100) - hundred); }) == 300u);
    BOOST_TEST(wraps([&]() { (void)(hundred * hundred); }) == 300u);
    BOOST_TEST(wraps([&]() { (void)(hundred * 2); }) == 300u);
    BOOST_TEST(wraps([&]() { (void)(hundred / Q8_8::fromReal(0.5)); }) == 300u);
    BOOST_TEST(wraps([&]() { (void)tinymind::multiplyRoundNearest(hundred, hundred); }) == 300u);
    BOOST_TEST(wraps([&]() { Q8_8 q = Q8_8::fromInteger(127); ++q; }) == 300u);
    BOOST_TEST(wraps([&]() { (void)(Q5_7::fromInteger(10) + Q5_7::fromInteger(10)); }) == 300u);
    BOOST_TEST(wraps([&]() { (void)(UQ8_8::fromInteger(1) - UQ8_8::fromInteger(2)); }) == 300u);

    BOOST_TEST(wraps([&]() { (void)(hundred + Q8_8::fromInteger(27)); }) == 0u);
    BOOST_TEST(wraps([&]() { (void)(hundred * Q8_8::fromReal(1.25)); }) == 0u);
    BOOST_TEST(wraps([&]() { (void)(Limited::fromInteger(100) + Limited::fromInteger(100)); }) == 0u);
    BOOST_TEST(wraps([&]() { (void)(Limited::fromInteger(100) * Limited::fromInteger(100)); }) == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_activations_do_not_wrap)
{
    BOOST_TEST(wrapsInActivations<Q4_12>() == 0u);
    BOOST_TEST(wrapsInActivations<Q8_8>() == 0u);
    BOOST_TEST(wrapsInActivations<Q16_16>() == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_layers_do_not_wrap)
{
    BOOST_TEST(wrapsInLayers<Q4_12>() == 0u);
    BOOST_TEST(wrapsInLayers<Q8_8>() == 0u);
    BOOST_TEST(wrapsInLayers<Q16_16>() == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_losses_do_not_wrap)
{
    BOOST_TEST(wrapsInLosses<Q8_8>() == 0u);
    BOOST_TEST(wrapsInLosses<Q16_16>() == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_optimizers_do_not_wrap)
{
    BOOST_TEST((wrapsInOptimizer<tinymind::AdamOptimizer<Q4_12>, Q4_12>()) == 0u);
    BOOST_TEST((wrapsInOptimizer<tinymind::AdamOptimizer<Q8_8>, Q8_8>()) == 0u);
    BOOST_TEST((wrapsInOptimizer<tinymind::AdamOptimizer<Q16_16>, Q16_16>()) == 0u);
    BOOST_TEST((wrapsInOptimizer<tinymind::RmsPropOptimizer<Q8_8>, Q8_8>()) == 0u);
    BOOST_TEST((wrapsInOptimizer<tinymind::RmsPropOptimizer<Q16_16>, Q16_16>()) == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_networks_do_not_wrap)
{
    BOOST_TEST(wrapsInNetworks<Q4_12>() == 0u);
    BOOST_TEST(wrapsInNetworks<Q8_8>() == 0u);
    BOOST_TEST(wrapsInNetworks<Q16_16>() == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_kan_does_not_wrap)
{
    BOOST_TEST((wrapsInKan<Q8_8, 5, 1>()) == 0u);
    BOOST_TEST((wrapsInKan<Q8_8, 5, 3>()) == 0u);
    BOOST_TEST((wrapsInKan<Q16_16, 5, 3>()) == 0u);
    BOOST_TEST((wrapsInKan<Q16_16, 80, 3>()) == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_recurrent_cells_do_not_wrap)
{
    BOOST_TEST(wrapsInCells<Q8_8>() == 0u);
    BOOST_TEST(wrapsInCells<Q16_16>() == 0u);
}

BOOST_AUTO_TEST_CASE(test_case_fft_does_not_wrap)
{
    BOOST_TEST(wrapsInFft<Q4_12>() == 0u);
    BOOST_TEST(wrapsInFft<Q8_8>() == 0u);
    BOOST_TEST(wrapsInFft<Q16_16>() == 0u);
    BOOST_TEST((wrapsInFft<tinymind::QValue<1, 15, true> >()) == 0u);
    BOOST_TEST((wrapsInFft<tinymind::QValue<1, 31, true> >()) == 0u);
}

// Results against double arithmetic, limited to the format.

BOOST_AUTO_TEST_CASE(test_case_upsample_over_the_whole_range)
{
    for (unsigned round = 0; round < 2000u; ++round)
    {
        tinymind::UpsampleLinear1D<Q8_8, 2, 3> layer;
        Q8_8 input[2], output[6];
        Values<Q8_8>::fill(input);
        layer.forward(input, output);
        const double from = real(input[0]);
        const double to = real(input[1]);
        for (size_t k = 0; k < 3; ++k)
        {
            // k / 3 is rounded to the format.
            BOOST_TEST(std::fabs(real(output[k]) - (from + (to - from) * static_cast<double>(k) / 3.0)) <= (std::fabs(to - from) + 1.0) / 256.0);
        }
        BOOST_TEST((output[3] == input[1]));
    }
}

namespace
{
    double sigmoid(const double x)
    {
        return 1.0 / (1.0 + std::exp(-x));
    }

    // x * sigmoid(scale * x) and its derivative.
    template<typename Policy, typename Q>
    void checkSigmoidTimesX(const double scale)
    {
        for (unsigned round = 0; round < 4000u; ++round)
        {
            const Q x = Values<Q>::next();
            const double v = real(x);
            const double s = sigmoid(scale * v);
            const double tolerance = 0.03 + 0.003 * std::min(std::fabs(v), 10.0);
            BOOST_TEST(std::fabs(real(Policy::activationFunction(x)) - v * s) < tolerance);
            BOOST_TEST(std::fabs(real(Policy::activationFunctionDerivative(x)) - (s + scale * v * s * (1.0 - s))) < 0.06);
        }
    }
}

BOOST_AUTO_TEST_CASE(test_case_gelu_and_silu_over_the_whole_range)
{
    checkSigmoidTimesX<tinymind::GeluActivationPolicy<Q4_12>, Q4_12>(1.702);
    checkSigmoidTimesX<tinymind::GeluActivationPolicy<Q8_8>, Q8_8>(1.702);
    checkSigmoidTimesX<tinymind::GeluActivationPolicy<Q16_16>, Q16_16>(1.702);
    checkSigmoidTimesX<tinymind::SiLUActivationPolicy<Q8_8>, Q8_8>(1.0);
    checkSigmoidTimesX<tinymind::SiLUActivationPolicy<Q16_16>, Q16_16>(1.0);
}

BOOST_AUTO_TEST_CASE(test_case_softmax_of_logits_far_apart)
{
    const Q8_8 logits[3] = {Q8_8::fromInteger(-100), Q8_8::fromInteger(100), Q8_8::fromInteger(99)};
    Q8_8 results[3];
    tinymind::SoftmaxActivationPolicy<Q8_8>::activationFunction(logits, results, 3);
    BOOST_TEST(real(results[0]) < 0.01);
    BOOST_TEST(std::fabs(real(results[1]) - 0.731) < 0.02);
    BOOST_TEST(std::fabs(real(results[2]) - 0.269) < 0.02);
}

BOOST_AUTO_TEST_CASE(test_case_cross_entropy_over_the_whole_range)
{
    const Q8_8 targets[3] = {Q8_8::fromInteger(1), Q8_8::fromInteger(1), Q8_8::fromInteger(0)};
    const Q8_8 certain[3] = {Q8_8::fromInteger(0), Q8_8::fromInteger(0), Q8_8::fromInteger(1)};
    BOOST_TEST((tinymind::CrossEntropyLossCalculator<Q8_8, 3>::calculateError(targets, certain).getValue()) == Q8_8::QFormatMaxValue());

    const Q8_8 half[3] = {Q8_8::fromReal(0.5), Q8_8::fromReal(0.25), Q8_8::fromReal(0.25)};
    BOOST_TEST(std::fabs(real(tinymind::CrossEntropyLossCalculator<Q8_8, 3>::calculateError(targets, half)) - 2.079) < 0.02);
}

BOOST_AUTO_TEST_CASE(test_case_dropout_binary_and_ternary_stop_at_the_ends)
{
    tinymind::Dropout<Q8_8, 64, 50> dropout;
    Q8_8 input[64], output[64];
    for (Q8_8& v : input) { v = Q8_8::fromInteger(100); }
    dropout.forward(input, output);
    for (const Q8_8& v : output)
    {
        BOOST_TEST(((v.getValue() == 0) || (v.getValue() == Q8_8::QFormatMaxValue())));
    }

    // 200 inputs of weight 1: the sum only fits with its bias.
    static tinymind::BinaryDense<Q8_8, 200, 1> binary;
    Q8_8 ones[200], sum[1];
    for (size_t i = 0; i < 200; ++i)
    {
        ones[i] = Q8_8::fromInteger(1);
        binary.setLatentWeight(0, i, Q8_8::fromInteger(1));
    }
    binary.binarizeWeights();
    binary.setBias(0, Q8_8::fromInteger(-100));
    binary.forward(ones, sum);
    BOOST_TEST(real(sum[0]) == 100.0);
    binary.setBias(0, Q8_8::fromInteger(0));
    binary.forward(ones, sum);
    BOOST_TEST(sum[0].getValue() == Q8_8::QFormatMaxValue());

    // The most negative weight of the format is the largest in size.
    tinymind::TernaryDense<Q8_8, 2, 1, 50> ternary;
    ternary.setLatentWeight(0, 0, Values<Q8_8>::raw(Q8_8::QFormatMinValue()));
    ternary.setLatentWeight(0, 1, Q8_8::fromInteger(100));
    ternary.ternarizeWeights();
    BOOST_TEST(real(ternary.getTernaryWeightValue(0, 0)) == -1.0);
    BOOST_TEST(real(ternary.getTernaryWeightValue(0, 1)) == 1.0);
}

namespace
{
    // Adam moves a weight by about the learning rate, whatever the size of
    // the gradient.
    template<typename Optimizer, typename Q>
    void checkFirstSteps(const double rate, const double smallest, const double low, const double high)
    {
        for (unsigned round = 0; round < 2000u; ++round)
        {
            const Q gradient = Values<Q>::next();
            if (std::fabs(real(gradient)) >= smallest)
            {
                Optimizer optimizer;
                OneWeight<Q> weight;
                for (unsigned i = 1; i <= 3u; ++i)
                {
                    const double before = real(weight.w);
                    optimizer.step();
                    optimizer.template updateWeights<OneWeight<Q> >(weight, 0, 0, gradient, Q::fromReal(rate));
                    const double moved = (real(weight.w) - before) * ((real(gradient) < 0.0) ? -1.0 : 1.0);
                    BOOST_TEST(moved > low * rate);
                    BOOST_TEST(moved < high * rate);
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(test_case_adaptive_steps_over_the_whole_range)
{
    checkFirstSteps<tinymind::AdamOptimizer<Q8_8>, Q8_8>(0.1, 6.0, 0.7, 1.3);
    checkFirstSteps<tinymind::AdamOptimizer<Q16_16>, Q16_16>(0.01, 1.0, 0.9, 1.1);
    // RMSprop does not correct its bias: the first step is 1 / sqrt(0.1).
    checkFirstSteps<tinymind::RmsPropOptimizer<Q8_8>, Q8_8>(0.1, 6.0, 1.3, 3.6);
    checkFirstSteps<tinymind::RmsPropOptimizer<Q16_16>, Q16_16>(0.01, 1.0, 1.7, 3.3);
}

namespace
{
    template<typename Q, size_t GridSize, size_t SplineDegree>
    void checkSpline(const double size, const double tolerance)
    {
        typedef tinymind::UniformKnotVector<Q, GridSize, SplineDegree> Knots;
        typedef tinymind::UniformKnotVector<double, GridSize, SplineDegree> RealKnots;
        typedef tinymind::DeBoorEvaluator<Q, SplineDegree> Evaluator;
        typedef tinymind::DeBoorEvaluator<double, SplineDegree> RealEvaluator;
        static const size_t Count = GridSize + SplineDegree;
        Knots knots;
        RealKnots realKnots;
        knots.initialize(Q::fromInteger(-1), Q::fromInteger(1));
        for (size_t i = 0; i < Knots::NumberOfKnots; ++i)
        {
            realKnots.knots[i] = real(knots.knots[i]);
        }

        for (unsigned round = 0; round < 1000u; ++round)
        {
            Q coefficients[Count];
            double realCoefficients[Count];
            for (size_t i = 0; i < Count; ++i)
            {
                coefficients[i] = Q::fromReal(size * real(Values<Q16_16>::rate()) - 0.5 * size);
                realCoefficients[i] = real(coefficients[i]);
            }
            const Q x = Q::fromReal(1.998 * real(Values<Q16_16>::rate()) - 0.999);
            const double value = RealEvaluator::evaluateSpline(realCoefficients, realKnots.knots, Count, real(x));
            const double slope = RealEvaluator::evaluateSplineDerivative(realCoefficients, realKnots.knots, Count, real(x));
            BOOST_TEST(std::fabs(real(Evaluator::evaluateSpline(coefficients, knots.knots, Count, x)) - value) < tolerance * size);
            BOOST_TEST(std::fabs(real(Evaluator::evaluateSplineDerivative(coefficients, knots.knots, Count, x)) - limited<Q>(slope)) < 20.0 * tolerance * size);
        }
    }
}

BOOST_AUTO_TEST_CASE(test_case_splines_over_the_whole_range)
{
    checkSpline<Q8_8, 5, 1>(200.0, 0.01);
    checkSpline<Q16_16, 5, 1>(60000.0, 0.0001);
    checkSpline<Q16_16, 5, 3>(4000.0, 0.0001);
    checkSpline<Q16_16, 80, 3>(200.0, 0.01);

    // 150 does not fit: the largest value, not -106.
    tinymind::UniformKnotVector<Q8_8, 5, 1> knots;
    knots.initialize(Q8_8::fromInteger(-1), Q8_8::fromInteger(1));
    const Q8_8 coefficients[6] = {Q8_8::fromInteger(30), Q8_8::fromInteger(-30), Q8_8::fromInteger(-30), Q8_8::fromInteger(30), Q8_8::fromInteger(-30), Q8_8::fromInteger(30)};
    BOOST_TEST((tinymind::DeBoorEvaluator<Q8_8, 1>::evaluateSplineDerivative(coefficients, knots.knots, 6, Q8_8::fromReal(0.0)).getValue()) == Q8_8::QFormatMaxValue());

    // A grid wider than the format's largest value.
    tinymind::UniformKnotVector<Q8_8, 4, 1> wide;
    wide.initialize(Q8_8::fromInteger(-100), Q8_8::fromInteger(100));
    BOOST_TEST(real(wide.knots[1]) == -100.0);
    BOOST_TEST(real(wide.knots[2]) == -50.0);
    BOOST_TEST(real(wide.knots[5]) == 100.0);
}

BOOST_AUTO_TEST_CASE(test_case_recurrent_cells_over_the_whole_range)
{
    typedef tinymind::ltc::LtcCell<2, 2> Ltc;
    typedef tinymind::cfc::CfCCell<2, 2, 3> Cfc;
    for (unsigned round = 0; round < 2000u; ++round)
    {
        const double ends[2] = {0.25, 120.0};                   // time constants
        Q16_16 p[Ltc::NumParams], input[2], state[2];
        double realP[Ltc::NumParams], realInput[2], realState[2];
        for (size_t i = 0; i < Ltc::NumParams; ++i)
        {
            p[i] = Q16_16::fromReal(((i >= Ltc::OffTau) && (i < Ltc::OffA)) ? (ends[0] + ends[1] * real(Values<Q16_16>::rate())) : real(Values<Q8_8>::next()));
            realP[i] = real(p[i]);
        }
        for (size_t i = 0; i < 2; ++i)
        {
            input[i] = Q16_16::fromReal(200.0 * real(Values<Q8_8>::next()));
            state[i] = Q16_16::fromReal(real(Values<Q8_8>::next()));
            realInput[i] = real(input[i]);
            realState[i] = real(state[i]);
        }
        Ltc::step(p, input, state, state, 0.5);
        Ltc::step(realP, realInput, realState, realState, 0.5);
        BOOST_TEST(std::fabs(real(state[0]) - realState[0]) < 0.5);
        BOOST_TEST(std::fabs(real(state[1]) - realState[1]) < 0.5);

        Q16_16 q[Cfc::NumParams];
        double realQ[Cfc::NumParams];
        for (size_t i = 0; i < Cfc::NumParams; ++i)
        {
            q[i] = Q16_16::fromReal(real(Values<Q8_8>::next()));
            realQ[i] = real(q[i]);
        }
        for (size_t i = 0; i < 2; ++i) { realState[i] = real(state[i]); }
        Cfc::step(q, input, state, state, 0.5);
        Cfc::step(realQ, realInput, realState, realState, 0.5);
        BOOST_TEST(std::fabs(real(state[0]) - realState[0]) < 0.1);
        BOOST_TEST(std::fabs(real(state[1]) - realState[1]) < 0.1);
    }
}

namespace
{
    // A real signal from the whole range, against the transform in double.
    template<typename Q, size_t N>
    void checkFft(const double tolerance)
    {
        tinymind::FFT1D<Q, N> fft;
        setTwiddles(fft);
        for (unsigned round = 0; round < 200u; ++round)
        {
            Q re[N], im[N];
            double x[N];
            Values<Q>::fill(re);
            for (size_t i = 0; i < N; ++i)
            {
                im[i] = Q();
                x[i] = real(re[i]);
            }
            fft.forward(re, im);
            for (size_t k = 0; k < N; ++k)
            {
                double c = 0.0, s = 0.0;
                for (size_t i = 0; i < N; ++i)
                {
                    const double angle = -2.0 * 3.14159265358979323846 * static_cast<double>((i * k) % N) / static_cast<double>(N);
                    c += x[i] * std::cos(angle);
                    s += x[i] * std::sin(angle);
                }
                BOOST_TEST(lsbs<Q>(real(re[k]) - c / static_cast<double>(N)) <= tolerance);
                BOOST_TEST(lsbs<Q>(real(im[k]) - s / static_cast<double>(N)) <= tolerance);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(test_case_fft_over_the_whole_range)
{
    // Twiddle factors of Q8.8 are off by up to 1/512 of a value of up to 128.
    checkFft<Q8_8, 16>(20.0);
    checkFft<Q16_16, 32>(5000.0);
    checkFft<tinymind::QValue<1, 15, true>, 16>(4.0);

    const Q8_8 hundred = Q8_8::fromInteger(100);
    Q8_8 re[2] = {hundred, hundred}, im[2];
    tinymind::FFT1D<Q8_8, 2> fft;
    setTwiddles(fft);
    fft.forward(re, im);
    BOOST_TEST(real(re[0]) == 100.0);
    Q8_8 power[2];
    tinymind::FFT1D<Q8_8, 2>::magnitudeSquared(re, im, power);
    BOOST_TEST(power[0].getValue() == Q8_8::QFormatMaxValue());
}

BOOST_AUTO_TEST_CASE(test_case_step_decay_over_the_whole_range)
{
    // 0.9 every step: every rate reaches 0, the small ones too.
    tinymind::StepDecaySchedule<Q8_8, 1> falling;
    Q8_8 rate = Values<Q8_8>::raw(Q8_8::QFormatMaxValue());
    for (unsigned i = 0; i < 200u; ++i)
    {
        const Q8_8 next = falling.step(rate);
        BOOST_TEST(((next < rate) || (rate.getValue() == 0)));
        rate = next;
    }
    BOOST_TEST(rate.getValue() == 0);

    // A factor of 2 stops at the largest value.
    tinymind::StepDecaySchedule<Q8_8, 1, 2, 0> rising;
    BOOST_TEST(real(rising.step(Q8_8::fromInteger(50))) == 100.0);
    BOOST_TEST(rising.step(Q8_8::fromInteger(100)).getValue() == Q8_8::QFormatMaxValue());
}
