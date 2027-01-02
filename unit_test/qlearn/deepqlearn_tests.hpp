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

// DeepQLearner (deepqlearn.hpp), and the end-of-episode flag of QLearner's
// experiences. Included from qlearn_unit_test.cpp inside test_suite_qlearn.

#pragma once

#include <cmath>

namespace deep_qlearning
{
    typedef tinymind::QValue<16, 16, true> Q16;

    typedef tinymind::FixedPointTransferFunctions<Q16,
                                                  tinymind::UniformRandomWeights<Q16>,
                                                  tinymind::TanhActivationPolicy<Q16>,
                                                  tinymind::LinearActivationPolicy<Q16>,
                                                  2> FixedFunctions;
    typedef tinymind::FloatingPointTransferFunctions<double,
                                                     tinymind::UniformRandomWeights,
                                                     tinymind::TanhActivationPolicy,
                                                     tinymind::LinearActivationPolicy,
                                                     2> DoubleFunctions;
    typedef tinymind::NeuralNetwork<Q16, 1, tinymind::HiddenLayers<8>, 2, FixedFunctions> FixedNetwork;
    typedef tinymind::NeuralNetwork<double, 1, tinymind::HiddenLayers<8>, 2, DoubleFunctions> DoubleNetwork;

    template<typename ValueType>
    struct Number
    {
        static ValueType from(const double value) { return static_cast<ValueType>(value); }
        static double toDouble(const ValueType& value) { return static_cast<double>(value); }
    };

    template<>
    struct Number<Q16>
    {
        static Q16 from(const double value)
        {
            Q16 result;
            result.setValue(static_cast<int32_t>(std::lround(value * 65536.0)));
            return result;
        }
        static double toDouble(const Q16& value) { return static_cast<double>(value.getValue()) / 65536.0; }
    };

    template<typename LearnerType>
    void setRates(LearnerType& learner, const double learningRate)
    {
        typedef Number<typename LearnerType::ValueType> Convert;

        learner.getNeuralNetwork().setLearningRate(Convert::from(learningRate));
        learner.getNeuralNetwork().setMomentumRate(Convert::from(0.0));
        learner.getNeuralNetwork().setAccelerationRate(Convert::from(0.0));
    }

    // A point on a line from -1 to 1 that moves 0.2 to the left (action 0) or
    // to the right (action 1). Each step costs the distance from the middle.
    struct Line
    {
        static double move(const double position, const size_t action)
        {
            const double moved = position + ((action == 1u) ? 0.2 : -0.2);
            return std::fmax(-1.0, std::fmin(1.0, moved));
        }

        static double reward(const double newPosition) { return -std::fabs(newPosition); }

        // The best return from a position, to a depth at which the discount
        // factor of 0.5 leaves nothing.
        static double value(const double position, const unsigned depth)
        {
            if (depth == 0u)
            {
                return 0.0;
            }
            const double left = reward(move(position, 0)) + (0.5 * value(move(position, 0), depth - 1u));
            const double right = reward(move(position, 1)) + (0.5 * value(move(position, 1), depth - 1u));
            return std::fmax(left, right);
        }
    };

    template<typename NetworkType>
    void checkLine()
    {
        typedef tinymind::DeepQLearner<NetworkType, 200, 50> LearnerType;
        typedef typename LearnerType::ValueType ValueType;
        typedef Number<ValueType> Convert;
        static LearnerType learner(Convert::from(0.5), 100u);
        PortableUniformReal start(-1.0, 1.0, 5u);
        ValueType observation[1];
        ValueType nextObservation[1];
        ValueType qValues[2];
        double position = 0.0;

        setRates(learner, 0.05);
        for (unsigned step = 0; step < 30000u; ++step)
        {
            // An episode is cut off after 10 steps, which does not end it.
            if ((step % 10u) == 0u)
            {
                position = start();
            }
            observation[0] = Convert::from(position);
            const size_t action = learner.selectAction(observation);
            position = Line::move(position, action);
            nextObservation[0] = Convert::from(position);
            BOOST_TEST_REQUIRE(learner.remember(observation, action, Convert::from(Line::reward(position)), nextObservation, false));
            BOOST_TEST_REQUIRE(learner.train());
        }

        for (int i = -18; i <= 18; i += 2)
        {
            const double x = 0.05 * i + 0.05;
            observation[0] = Convert::from(x);
            learner.getQValues(observation, qValues);
            for (size_t action = 0; action < 2u; ++action)
            {
                const double moved = Line::move(x, action);
                const double expected = Line::reward(moved) + (0.5 * Line::value(moved, 12u));
                BOOST_TEST(std::fabs(Convert::toDouble(qValues[action]) - expected) < 0.15);
            }
            if (std::fabs(x) > 0.1)
            {
                const size_t towardTheMiddle = (x < 0.0) ? 1u : 0u;
                BOOST_TEST(learner.getBestAction(observation) == towardTheMiddle);
            }
        }
    }

    // What the network learns for a single transition that leads back to where
    // it started.
    template<typename NetworkType>
    double learnedValueOfLoop(const bool terminal)
    {
        typedef tinymind::DeepQLearner<NetworkType, 4, 10> LearnerType;
        typedef typename LearnerType::ValueType ValueType;
        typedef Number<ValueType> Convert;
        LearnerType learner(Convert::from(0.5), 0u);
        const ValueType observation[1] = { Convert::from(0.5) };
        ValueType qValues[2];

        setRates(learner, 0.1);
        for (size_t action = 0; action < 2u; ++action)
        {
            BOOST_TEST(learner.remember(observation, action, Convert::from(1.0), observation, terminal));
        }
        for (unsigned step = 0; step < 2000u; ++step)
        {
            learner.train();
        }
        learner.getQValues(observation, qValues);

        return Convert::toDouble(qValues[0]);
    }
}

BOOST_AUTO_TEST_CASE(test_deep_qlearner_learns_from_observations)
{
    deep_qlearning::checkLine<deep_qlearning::FixedNetwork>();
    deep_qlearning::checkLine<deep_qlearning::DoubleNetwork>();
}

BOOST_AUTO_TEST_CASE(test_deep_qlearner_terminal_transitions_have_no_future)
{
    using namespace deep_qlearning;

    // 1 when the episode ends there, 1 / (1 - 0.5) when it goes on.
    BOOST_TEST(std::fabs(learnedValueOfLoop<FixedNetwork>(true) - 1.0) < 0.01);
    BOOST_TEST(std::fabs(learnedValueOfLoop<FixedNetwork>(false) - 2.0) < 0.02);
    BOOST_TEST(std::fabs(learnedValueOfLoop<DoubleNetwork>(true) - 1.0) < 0.01);
    BOOST_TEST(std::fabs(learnedValueOfLoop<DoubleNetwork>(false) - 2.0) < 0.02);
}

BOOST_AUTO_TEST_CASE(test_deep_qlearner_replay_memory)
{
    using namespace deep_qlearning;
    typedef tinymind::DeepQLearner<FixedNetwork, 3, 10> LearnerType;
    LearnerType learner(Number<Q16>::from(0.5), 0u);
    const Q16 observation[1] = { Number<Q16>::from(0.25) };
    Q16 qValues[2];

    setRates(learner, 0.1);

    // Nothing to train on, and no such action.
    BOOST_TEST(!learner.train());
    BOOST_TEST(!learner.remember(observation, 2u, Number<Q16>::from(1.0), observation, true));
    BOOST_TEST(learner.getNumberOfTransitions() == 0u);

    // Three new transitions push out the three old ones.
    for (unsigned i = 0; i < 6u; ++i)
    {
        BOOST_TEST(learner.remember(observation, 1u, Number<Q16>::from((i < 3u) ? 5.0 : -2.0), observation, true));
        BOOST_TEST(learner.getNumberOfTransitions() == ((i < 3u) ? (i + 1u) : 3u));
    }
    for (unsigned step = 0; step < 1000u; ++step)
    {
        BOOST_TEST_REQUIRE(learner.train());
    }
    learner.getQValues(observation, qValues);
    BOOST_TEST(std::fabs(Number<Q16>::toDouble(qValues[1]) + 2.0) < 0.01);

    learner.forgetTransitions();
    BOOST_TEST(learner.getNumberOfTransitions() == 0u);
    BOOST_TEST(!learner.train());
}

BOOST_AUTO_TEST_CASE(test_deep_qlearner_settings)
{
    using namespace deep_qlearning;
    typedef tinymind::DeepQLearner<FixedNetwork, 3, 10> LearnerType;
    LearnerType learner(Number<Q16>::from(1.5), 101u);
    const Q16 observation[1] = { Number<Q16>::from(0.25) };

    // Outside the range: ignored.
    BOOST_TEST(Number<Q16>::toDouble(learner.getDiscountFactor()) == 0.0);
    BOOST_TEST(learner.getExplorationPercent() == 0u);
    learner.setDiscountFactor(Number<Q16>::from(1.0));
    learner.setDiscountFactor(Number<Q16>::from(-0.5));
    BOOST_TEST(Number<Q16>::toDouble(learner.getDiscountFactor()) == 1.0);

    typedef tinymind::DeepQLearner<DoubleNetwork, 3, 10> DoubleLearnerType;
    DoubleLearnerType doubleLearner(0.9, 100u);
    doubleLearner.setDiscountFactor(std::nan(""));
    BOOST_TEST(doubleLearner.getDiscountFactor() == 0.9);

    // Without exploration always the best action, with 30% a random one in
    // 30% of the calls, which is the other one of the two in half of those.
    const size_t best = learner.getBestAction(observation);
    unsigned others = 0;
    for (unsigned i = 0; i < 1000u; ++i)
    {
        others += (learner.selectAction(observation) != best) ? 1u : 0u;
    }
    BOOST_TEST(others == 0u);
    learner.setExplorationPercent(30u);
    learner.seed(0u);
    learner.seed(12345u);
    for (unsigned i = 0; i < 10000u; ++i)
    {
        others += (learner.selectAction(observation) != best) ? 1u : 0u;
    }
    BOOST_TEST(others > 1300u);
    BOOST_TEST(others < 1700u);

    // The target network carries nothing that only training needs.
    BOOST_TEST(sizeof(LearnerType::TargetNetworkType) < (sizeof(FixedNetwork) / 2u));
}

BOOST_AUTO_TEST_CASE(test_qlearn_terminal_experience_has_no_future)
{
    // From room 1 to room 5, whose own Q values are not 0: they count unless
    // the experience says that the episode ended there.
    static QLearnerType learner(QValueType(1, 0), discountFactor, 0);
    typename MazeEnvironmentType::ParentType::experience_t experience;

    initializeRewardMatrix(learner);
    for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
    {
        learner.setQValue(5, action, QValueType(10, 0));
    }
    experience.state = 1;
    experience.action = 5;
    experience.reward = QValueType(1, 0);
    experience.newState = 5;
    BOOST_TEST(!experience.terminal);

    learner.updateFromExperience(experience);
    BOOST_TEST(learner.getQValue(1, 5) > QValueType(8, 0));

    experience.terminal = true;
    typename MazeEnvironmentType::ParentType::experience_t copied(experience);
    typename MazeEnvironmentType::ParentType::experience_t assigned;
    assigned = copied;
    learner.updateFromExperience(assigned);
    BOOST_TEST(learner.getQValue(1, 5) == QValueType(1, 0));
    BOOST_TEST(learner.getState() == 5);
}
