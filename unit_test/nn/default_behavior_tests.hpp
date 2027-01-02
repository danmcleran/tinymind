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

#pragma once

// What a program gets when it sets nothing: the random numbers of Dropout and
// ScheduledSampling, the starting rates, the ranges Xavier gives to each layer,
// and a weight of a layer, neuron or connection that does not exist. Included
// by nn_unit_test.cpp inside its test suite.

namespace default_behavior_tests
{
    // Draws from a given list, and counts.
    struct ListedNumbers
    {
        static size_t& drawn()
        {
            static size_t count = 0;

            return count;
        }

        static uint32_t below(const uint32_t count)
        {
            return static_cast<uint32_t>(drawn()++ % count);
        }
    };

    template<unsigned Percent>
    void checkDropRate()
    {
        static tinymind::Dropout<double, 1000, Percent> dropout;
        double input[1000];
        double output[1000];
        std::fill(input, input + 1000, 1.0);
        size_t dropped = 0;
        size_t wrong = 0;
        for (size_t pass = 0; pass < 100; ++pass)
        {
            dropout.forward(input, output);
            for (size_t i = 0; i < 1000; ++i)
            {
                dropped += dropout.getMask(i) ? 0u : 1u;
                wrong += (output[i] == (dropout.getMask(i) ? (100.0 / (100.0 - Percent)) : 0.0)) ? 0u : 1u;
            }
        }
        BOOST_TEST(wrong == 0u);
        // 100,000 draws: five standard deviations are at most 0.8 points.
        BOOST_TEST(std::fabs(dropped / 1000.0 - Percent) < 0.8);
    }

    template<typename Q>
    void checkRates()
    {
        typedef tinymind::DefaultNetworkInitializer<Q> Initializer;
        typedef tinymind::ValueConverter<Q, double> ToDouble;
        BOOST_TEST(ToDouble::convertToDestinationType(Initializer::initialLearningRate()) == 0.25);
        BOOST_TEST(ToDouble::convertToDestinationType(Initializer::initialMomentumRate()) == 0.5);
        BOOST_TEST(ToDouble::convertToDestinationType(Initializer::initialAccelerationRate()) == ((Q::NumberOfFractionalBits >= 4u) ? 0.0625 : 0.0));
    }

    // Gives every weight the number of the Xavier stage that it is drawn in.
    template<typename Stages>
    struct StageNumbers
    {
        static size_t& stage()
        {
            static size_t current = 0;

            return current;
        }

        static size_t& drawn()
        {
            static size_t count = 0;

            return count;
        }

        static double generateRandomWeight()
        {
            const size_t current = stage();
            if (++drawn() == Stages::stageWeightCount(current))
            {
                drawn() = 0;
                stage() = (current + 1) % Stages::Count;
            }

            return static_cast<double>(current);
        }
    };

    template<bool IsRecurrent>
    struct RecurrentStages
    {
        template<typename NN>
        static size_t wrong(const NN& nn, const size_t gates)
        {
            const size_t layers = NN::NeuralNetworkNumberOfHiddenLayers;
            size_t count = 0;
            for (size_t layer = 0; layer < layers; ++layer)
            {
                const size_t size = NN::getHiddenLayerSize(layer);
                const bool isLast = (layer + 1 == layers);
                const double expected = static_cast<double>(layers + 2 + (isLast ? 0 : (layer + 1)));
                for (size_t n = 0; n < size; ++n)
                {
                    for (size_t c = 0; c < gates * size; ++c)
                    {
                        const double weight = isLast ? nn.getRecurrentLayer().getWeightForNeuronAndConnection(n, c)
                                                     : nn.getInnerRecurrentLayerWeightForNeuronAndConnection(layer, n, c);
                        count += (weight == expected) ? 0u : 1u;
                    }
                }
            }
            // The last layer is not one of the inner ones.
            count += (nn.getInnerRecurrentLayerWeightForNeuronAndConnection(layers - 1, 0, 0) == 0.0) ? 0u : 1u;

            return count;
        }
    };

    template<>
    struct RecurrentStages<false>
    {
        template<typename NN>
        static size_t wrong(const NN&, const size_t)
        {
            return 0;
        }
    };

    template<typename Stages, size_t Gates, typename NN>
    void checkStages()
    {
        // Two networks, one after the other: the second one starts over.
        for (size_t network = 0; network < 2; ++network)
        {
            std::unique_ptr<NN> nn(new NN);
            const size_t layers = NN::NeuralNetworkNumberOfHiddenLayers;
            size_t wrong = 0;
            for (size_t c = 0; c < Gates * NN::getHiddenLayerSize(0); ++c)
            {
                for (size_t n = 0; n < NN::NumberOfInputLayerNeurons; ++n)
                {
                    wrong += (nn->getInputLayerWeightForNeuronAndConnection(n, c) == 0.0) ? 0u : 1u;
                }
                wrong += (nn->getInputLayerBiasNeuronWeightForConnection(c) == 0.0) ? 0u : 1u;
            }
            for (size_t layer = 0; layer < layers; ++layer)
            {
                const size_t next = (layer + 1 == layers) ? static_cast<size_t>(NN::NumberOfOutputLayerNeurons) : (Gates * NN::getHiddenLayerSize(layer + 1));
                for (size_t c = 0; c < next; ++c)
                {
                    for (size_t n = 0; n < NN::getHiddenLayerSize(layer); ++n)
                    {
                        wrong += (nn->getHiddenLayerWeightForNeuronAndConnection(layer, n, c) == static_cast<double>(layer + 1)) ? 0u : 1u;
                    }
                    wrong += (nn->getHiddenLayerBiasNeuronWeightForConnection(layer, c) == static_cast<double>(layer + 1)) ? 0u : 1u;
                }
            }
            wrong += RecurrentStages<NN::NeuralNetworkHasRecurrentLayer>::wrong(*nn, Gates);
            BOOST_TEST(wrong == 0u);
            BOOST_TEST(StageNumbers<Stages>::stage() == 0u);
            BOOST_TEST(StageNumbers<Stages>::drawn() == 0u);
        }
    }

    template<typename Stages>
    struct StageFunctions : public test_suite_tier1_features::RecurrentGradientCheckTransferFunctions
    {
        static double generateRandomWeight()
        {
            return StageNumbers<Stages>::generateRandomWeight();
        }
    };
}

BOOST_AUTO_TEST_CASE(test_case_random_numbers_are_uniform_and_below_the_limit)
{
    typedef tinymind::UniformRandomNumbers Numbers;
    size_t seen[7] = {0, 0, 0, 0, 0, 0, 0};
    size_t outside = 0;
    for (size_t i = 0; i < 70000; ++i)
    {
        const uint32_t number = Numbers::below(7u);
        if (number < 7u)
        {
            ++seen[number];
        }
        else
        {
            ++outside;
        }
    }
    BOOST_TEST(outside == 0u);
    for (size_t i = 0; i < 7; ++i)
    {
        // Five standard deviations are 463.
        BOOST_TEST(std::fabs(static_cast<double>(seen[i]) - 10000.0) < 463.0);
    }
    BOOST_TEST(Numbers::below(0u) == 0u);
    BOOST_TEST(Numbers::below(1u) == 0u);

    // The largest limit, past half of which a 32-bit product would wrap.
    uint32_t largest = 0u;
    for (size_t i = 0; i < 1000; ++i)
    {
        largest = std::max(largest, Numbers::below(0xFFFFFFFFu));
    }
    BOOST_TEST(largest > 0xF0000000u);

    Numbers::seed(7u);
    const uint32_t first = Numbers::below(0xFFFFFFFFu);
    const uint32_t second = Numbers::below(0xFFFFFFFFu);
    Numbers::seed(8u);
    BOOST_TEST(Numbers::below(0xFFFFFFFFu) != first);
    Numbers::seed(7u);
    BOOST_TEST(Numbers::below(0xFFFFFFFFu) == first);
    BOOST_TEST(Numbers::below(0xFFFFFFFFu) == second);
}

BOOST_AUTO_TEST_CASE(test_case_dropout_drops_the_given_share)
{
    using namespace default_behavior_tests;
    checkDropRate<1>();
    checkDropRate<20>();
    checkDropRate<50>();
    checkDropRate<99>();

    // Another source of random numbers: 0 to 99 in turn, so 30 of 100 drop.
    tinymind::Dropout<double, 200, 30, ListedNumbers> listed;
    double input[200];
    double output[200];
    std::fill(input, input + 200, 1.0);
    listed.forward(input, output);
    BOOST_TEST(ListedNumbers::drawn() == 200u);
    size_t wrong = 0;
    for (size_t i = 0; i < 200; ++i)
    {
        wrong += (listed.getMask(i) == ((i % 100) >= 30)) ? 0u : 1u;
    }
    BOOST_TEST(wrong == 0u);

    // Without training both directions copy, whatever the last mask was.
    listed.setTraining(false);
    double deltas[200];
    listed.forward(input, output);
    listed.backward(input, deltas);
    BOOST_TEST(std::equal(input, input + 200, output));
    BOOST_TEST(std::equal(input, input + 200, deltas));
    BOOST_TEST(ListedNumbers::drawn() == 200u);
}

BOOST_AUTO_TEST_CASE(test_case_scheduled_sampling_follows_the_schedule)
{
    tinymind::ScheduledSampling<double> sampler(4);
    for (size_t step = 0; step <= 4; ++step)
    {
        size_t truths = 0;
        for (size_t i = 0; i < 100000; ++i)
        {
            truths += (sampler.selectInput(1.0, 0.5) == 1.0) ? 1u : 0u;
        }
        BOOST_TEST(std::fabs(truths / 100000.0 - (4.0 - static_cast<double>(step)) / 4.0) < 0.008);
        sampler.step();
    }
}

BOOST_AUTO_TEST_CASE(test_case_default_rates_hold_in_every_format)
{
    using namespace default_behavior_tests;
    checkRates<tinymind::QValue<8, 8, true> >();
    checkRates<tinymind::QValue<6, 2, true> >();
    checkRates<tinymind::QValue<4, 12, true> >();
    checkRates<tinymind::QValue<1, 15, true> >();
    checkRates<tinymind::QValue<16, 16, true> >();
    checkRates<tinymind::QValue<24, 8, false> >();
    checkRates<tinymind::QValue<1, 31, true> >();
    checkRates<tinymind::QValue<32, 32, true> >();
    // An int was shifted here, by 32 and more: the rates came out as 0.
    checkRates<tinymind::QValue<24, 40, true> >();
    checkRates<tinymind::QValue<16, 48, true> >();
}

BOOST_AUTO_TEST_CASE(test_case_xavier_gives_each_layer_its_own_range)
{
    using namespace default_behavior_tests;
    using tinymind::HiddenLayers;
    using tinymind::detail::XavierStages;

    typedef XavierStages<4, HiddenLayers<6>, 2> Plain;
    checkStages<Plain, 1, tinymind::NeuralNetwork<double, 4, HiddenLayers<6>, 2, StageFunctions<Plain> > >();
    typedef XavierStages<4, HiddenLayers<6, 3, 5>, 2> Deep;
    checkStages<Deep, 1, tinymind::NeuralNetwork<double, 4, HiddenLayers<6, 3, 5>, 2, StageFunctions<Deep> > >();
    typedef XavierStages<4, HiddenLayers<6, 3>, 2, 1, true> Elman;
    checkStages<Elman, 1, tinymind::RecurrentNeuralNetwork<double, 4, HiddenLayers<6, 3>, 2, StageFunctions<Elman> > >();
    typedef XavierStages<4, HiddenLayers<6, 3, 5>, 2, 3, true> Gru;
    checkStages<Gru, 3, tinymind::GruNeuralNetwork<double, 4, HiddenLayers<6, 3, 5>, 2, StageFunctions<Gru> > >();
    typedef XavierStages<4, HiddenLayers<16>, 2, 4, true> Lstm;
    checkStages<Lstm, 4, tinymind::LstmNeuralNetwork<double, 4, HiddenLayers<16>, 2, StageFunctions<Lstm> > >();

    BOOST_TEST(Gru::stageFanSum(0) == 10u);
    BOOST_TEST(Gru::stageFanSum(3) == 7u);
    BOOST_TEST(Gru::stageFanSum(4) == 7u);
    BOOST_TEST(Gru::stageFanSum(5) == 10u);
    BOOST_TEST(Gru::stageFanSum(6) == 12u);
    BOOST_TEST(Gru::stageFanSum(7) == 6u);

    // The largest weight of a stage lies close to sqrt(6 / fan sum), and none
    // is above it.
    tinymind::XavierWeightInitializerForLayers<4, HiddenLayers<16>, 2, 4, true> initializer;
    for (size_t stage = 0; stage < Lstm::Count; ++stage)
    {
        const size_t draws = Lstm::stageWeightCount(stage);
        const double limit = std::sqrt(6.0 / static_cast<double>(Lstm::stageFanSum(stage)));
        double largest = 0.0;
        for (size_t i = 0; i < draws; ++i)
        {
            largest = std::max(largest, std::fabs(initializer.generateUniformWeight()));
        }
        BOOST_TEST(largest <= limit);
        BOOST_TEST(((draws < 300u) || (largest > 0.95 * limit)));
    }
}

BOOST_AUTO_TEST_CASE(test_case_a_weight_that_does_not_exist_is_zero)
{
    typedef tinymind::GruNeuralNetwork<double, 2, tinymind::HiddenLayers<3, 2>, 2, test_suite_tier1_features::RecurrentGradientCheckTransferFunctions> NN;
    std::unique_ptr<NN> nn(new NN);
    std::vector<test_suite_tier1_features::recurrent_extras::Param> params = test_suite_tier1_features::recurrent_extras::enumerateParams(*nn);
    for (size_t p = 0; p < params.size(); ++p)
    {
        params[p].set(static_cast<double>(p + 1));
    }

    const size_t far = std::numeric_limits<size_t>::max();
    // One past the last connection or neuron of each layer, and far past it.
    const size_t inputPlaces[4][2] = {{0, 9}, {2, 0}, {0, far}, {far, 0}};
    const size_t hiddenPlaces[9][3] = {{0, 0, 6}, {0, 3, 0}, {0, far, 0}, {1, 0, 2}, {1, 2, 0}, {1, 0, far}, {2, 0, 0}, {far, 0, 0}, {far, far, far}};
    const size_t recurrentPlaces[5][3] = {{0, 0, 9}, {0, 3, 0}, {0, far, far}, {1, 0, 0}, {far, 0, 0}};
    size_t wrong = 0;
    for (size_t i = 0; i < 4; ++i)
    {
        const size_t n = inputPlaces[i][0];
        const size_t c = inputPlaces[i][1];
        nn->setInputLayerWeightForNeuronAndConnection(n, c, -1.0);
        nn->setInputLayerDeltaWeightForNeuronAndConnection(n, c, -1.0);
        wrong += (nn->getInputLayerWeightForNeuronAndConnection(n, c) == 0.0) ? 0u : 1u;
    }
    nn->setInputLayerBiasWeightForConnection(9, -1.0);
    nn->setInputLayerBiasDeltaWeightForConnection(9, -1.0);
    wrong += (nn->getInputLayerBiasNeuronWeightForConnection(9) == 0.0) ? 0u : 1u;
    for (size_t i = 0; i < 9; ++i)
    {
        const size_t layer = hiddenPlaces[i][0];
        const size_t n = hiddenPlaces[i][1];
        const size_t c = hiddenPlaces[i][2];
        nn->setHiddenLayerWeightForNeuronAndConnection(layer, n, c, -1.0);
        nn->setHiddenLayerDeltaWeightForNeuronAndConnection(layer, n, c, -1.0);
        wrong += (nn->getHiddenLayerWeightForNeuronAndConnection(layer, n, c) == 0.0) ? 0u : 1u;
    }
    const size_t biasPlaces[4][2] = {{0, 6}, {1, 2}, {2, 0}, {far, far}};
    for (size_t i = 0; i < 4; ++i)
    {
        nn->setHiddenLayerBiasNeuronWeightForConnection(biasPlaces[i][0], biasPlaces[i][1], -1.0);
        nn->setHiddenLayerBiasDeltaWeightForConnection(biasPlaces[i][0], biasPlaces[i][1], -1.0);
        wrong += (nn->getHiddenLayerBiasNeuronWeightForConnection(biasPlaces[i][0], biasPlaces[i][1]) == 0.0) ? 0u : 1u;
    }
    for (size_t i = 0; i < 5; ++i)
    {
        const size_t layer = recurrentPlaces[i][0];
        const size_t n = recurrentPlaces[i][1];
        const size_t c = recurrentPlaces[i][2];
        nn->setInnerRecurrentLayerWeightForNeuronAndConnection(layer, n, c, -1.0);
        wrong += (nn->getInnerRecurrentLayerWeightForNeuronAndConnection(layer, n, c) == 0.0) ? 0u : 1u;
    }
    BOOST_TEST(wrong == 0u);

    // The changes of the last step have places of their own.
    nn->setInputLayerDeltaWeightForNeuronAndConnection(1, 8, -1.0);
    nn->setInputLayerBiasDeltaWeightForConnection(8, -1.0);
    for (size_t layer = 0; layer < 2; ++layer)
    {
        nn->setHiddenLayerDeltaWeightForNeuronAndConnection(layer, 1, 1, -1.0);
        nn->setHiddenLayerBiasDeltaWeightForConnection(layer, 1, -1.0);
    }

    // No weight that exists was touched.
    size_t changed = 0;
    for (size_t p = 0; p < params.size(); ++p)
    {
        changed += (params[p].get() == static_cast<double>(p + 1)) ? 0u : 1u;
    }
    BOOST_TEST(changed == 0u);
    BOOST_TEST(NN::getHiddenLayerSize(1) == 2u);
    BOOST_TEST(NN::getHiddenLayerSize(2) == 0u);
}
