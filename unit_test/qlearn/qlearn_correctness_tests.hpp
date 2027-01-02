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

// Correctness tests for the Q-learning update itself, not only for the policy
// it ends up with. The 6-room maze is easy enough that a wrong Q table can
// still rank the actions correctly, so these compare the learned values with
// Q* from value iteration and check single updates against the textbook
// formula. Included from qlearn_unit_test.cpp inside test_suite_qlearn.

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace qlearn_correctness
{
    static const size_t GoalState = 5;

    static double toDouble(const QValueType& value)
    {
        return static_cast<double>(value.getValue()) / 65536.0;
    }

    // Q*(s, a) = r(s, a) + gamma * max over the valid actions a' of s' of
    // Q*(s', a'), with s' = a in this maze. Value iteration in double.
    template<typename LearnerType>
    static void computeOptimalQ(LearnerType& learner, const double gamma, double qStar[NUMBER_OF_STATES][NUMBER_OF_ACTIONS], bool valid[NUMBER_OF_STATES][NUMBER_OF_ACTIONS])
    {
        double reward[NUMBER_OF_STATES][NUMBER_OF_ACTIONS];

        for (size_t s = 0; s < NUMBER_OF_STATES; ++s)
        {
            for (size_t a = 0; a < NUMBER_OF_ACTIONS; ++a)
            {
                const QValueType r = learner.getEnvironment().getRewardForStateAndAction(static_cast<state_t>(s), static_cast<action_t>(a));
                valid[s][a] = (r != MazeEnvironmentType::EnvironmentInvalidActionValue);
                reward[s][a] = toDouble(r);
                qStar[s][a] = 0.0;
            }
        }

        for (unsigned iteration = 0; iteration < 5000; ++iteration)
        {
            double next[NUMBER_OF_STATES][NUMBER_OF_ACTIONS];
            for (size_t s = 0; s < NUMBER_OF_STATES; ++s)
            {
                for (size_t a = 0; a < NUMBER_OF_ACTIONS; ++a)
                {
                    next[s][a] = 0.0;
                    if (!valid[s][a])
                    {
                        continue;
                    }
                    const size_t nextState = a;
                    bool any = false;
                    double best = 0.0;
                    for (size_t nextAction = 0; nextAction < NUMBER_OF_ACTIONS; ++nextAction)
                    {
                        if (valid[nextState][nextAction] && (!any || (qStar[nextState][nextAction] > best)))
                        {
                            best = qStar[nextState][nextAction];
                            any = true;
                        }
                    }
                    next[s][a] = reward[s][a] + gamma * best;
                }
            }
            std::copy(&next[0][0], &next[0][0] + (NUMBER_OF_STATES * NUMBER_OF_ACTIONS), &qStar[0][0]);
        }
    }

    // Episodes from random start rooms (the goal included, so its own row is
    // learned too), each ended by reaching the goal or by the step cap.
    template<typename LearnerType>
    static void runEpisodes(LearnerType& learner, const unsigned episodes, std::default_random_engine& engine)
    {
        std::uniform_int_distribution<size_t> stateDistribution(0, NUMBER_OF_STATES - 1);
        typename LearnerType::experience_t experience;

        learner.getEnvironment().setGoalState(GoalState);
        for (unsigned episode = 0; episode < episodes; ++episode)
        {
            learner.startNewEpisode();
            learner.setState(static_cast<state_t>(stateDistribution(engine)));
            size_t steps = 0;
            do
            {
                const state_t state = learner.getState();
                const action_t action = learner.takeAction(state);
                experience.state = state;
                experience.action = action;
                experience.reward = learner.getEnvironment().getRewardForStateAndAction(state, action);
                experience.newState = static_cast<state_t>(action);
                learner.updateFromExperience(experience);
                ++steps;
            } while ((learner.getState() != GoalState) && (steps < MAX_STEPS_PER_EPISODE));
        }
    }

    // Largest and RMS distance of the learned Q values from Q* over every
    // valid (state, action) pair.
    template<typename LearnerType>
    static void distanceFromOptimal(LearnerType& learner, const double gamma, double& maxError, double& rmsError)
    {
        double qStar[NUMBER_OF_STATES][NUMBER_OF_ACTIONS];
        bool valid[NUMBER_OF_STATES][NUMBER_OF_ACTIONS];
        double sumSquares = 0.0;
        size_t count = 0;

        computeOptimalQ(learner, gamma, qStar, valid);
        maxError = 0.0;
        for (size_t s = 0; s < NUMBER_OF_STATES; ++s)
        {
            for (size_t a = 0; a < NUMBER_OF_ACTIONS; ++a)
            {
                if (!valid[s][a])
                {
                    continue;
                }
                const double error = toDouble(learner.getQValue(static_cast<state_t>(s), static_cast<action_t>(a))) - qStar[s][a];
                maxError = std::max(maxError, std::fabs(error));
                sumSquares += error * error;
                ++count;
            }
        }
        rmsError = std::sqrt(sumSquares / static_cast<double>(count));
    }

    // One-hot DQN: one input per room and a linear output layer, so the
    // network can represent Q* (which reaches 1 / (1 - 0.8) = 5 with a reward
    // of 1). The scalar-input DQN above cannot, which is why it is only used
    // for machinery tests.
    template<typename ValueType, typename RewardPolicyType>
    struct OneHotDQNMazeEnvironment : public DQNMazeEnvironment<state_t, action_t, ValueType, NUMBER_OF_STATES, NUMBER_OF_ACTIONS, RewardPolicyType>
    {
        typedef DQNMazeEnvironment<state_t, action_t, ValueType, NUMBER_OF_STATES, NUMBER_OF_ACTIONS, RewardPolicyType> BaseType;
        typedef typename BaseType::ParentType ParentType;

        OneHotDQNMazeEnvironment(const ValueType& learningRate, const ValueType& discountFactor, const size_t randomActionDecisionPoint) :
            BaseType(learningRate, discountFactor, randomActionDecisionPoint)
        {
        }

        static void getInputValues(const state_t state, ValueType* pInputs)
        {
            for (size_t i = 0; i < NUMBER_OF_STATES; ++i)
            {
                pInputs[i] = ValueType((i == state) ? 1 : 0, 0);
            }
        }
    };

    typedef OneHotDQNMazeEnvironment<QValueType, QTableRewardPolicyType> OneHotEnvironmentType;
    typedef tinymind::FixedPointTransferFunctions<  QValueType,
                                                    UniformRealRandomNumberGenerator<QValueType>,
                                                    tinymind::TanhActivationPolicy<QValueType>,
                                                    tinymind::LinearActivationPolicy<QValueType>,
                                                    NUMBER_OF_ACTIONS> OneHotTransferFunctionsType;
    typedef tinymind::MultilayerPerceptron< QValueType,
                                            NUMBER_OF_STATES,
                                            1,
                                            NUMBER_OF_ACTIONS + 2,
                                            NUMBER_OF_ACTIONS,
                                            OneHotTransferFunctionsType> OneHotNetworkType;
    typedef tinymind::QValueNeuralNetworkPolicy<OneHotEnvironmentType, OneHotNetworkType, 10> OneHotQValuePolicyType;
    typedef tinymind::QLearner<OneHotEnvironmentType, OneHotQValuePolicyType> OneHotDQNLearnerType;
}

BOOST_AUTO_TEST_CASE(test_qlearn_tabular_converges_to_optimal_q)
{
    // Q-learning is off-policy: with every action chosen at random, the
    // update's max over next actions still drives the table to Q*. A
    // bootstrap from the exploring policy's action instead learns the value
    // of the random policy and stays far from Q* however long it trains.
    using namespace qlearn_correctness;
    static QLearnerType learner(learningRate, discountFactor, 100);
    std::default_random_engine engine(RANDOM_SEED);
    double maxError;
    double rmsError;

    initializeRewardMatrix(learner);
    // The goal's own row is only updated in episodes that start there, and
    // its self-loop shrinks the error by just 4% per update (1 - alpha +
    // alpha * gamma = 0.96), so it needs thousands of episodes.
    runEpisodes(learner, 10000, engine);
    distanceFromOptimal(learner, toDouble(discountFactor), maxError, rmsError);

    // Q* reaches 100 / (1 - 0.8) = 500. Each Q16.16 update rounds by about
    // one LSB (1.5e-5); 0.05 is 1e-4 of the largest value and far above that
    // rounding, far below the error of any wrong bootstrap.
    BOOST_TEST_MESSAGE("tabular Q vs Q*: max " << maxError << ", RMS " << rmsError);
    BOOST_TEST(maxError < 0.05);
}

BOOST_AUTO_TEST_CASE(test_qlearn_single_update_uses_the_max_while_exploring)
{
    // With exploration on, every single update must still equal
    // (1 - alpha) * Q(s, a) + alpha * (r + gamma * max_a' Q(s', a')).
    using namespace qlearn_correctness;
    static QLearnerType learner(learningRate, discountFactor, 100);
    std::default_random_engine engine(RANDOM_SEED);
    std::uniform_int_distribution<int> valueDistribution(-200, 200);
    std::uniform_int_distribution<size_t> stateDistribution(0, NUMBER_OF_STATES - 1);
    action_t validActions[NUMBER_OF_ACTIONS];
    size_t mismatches = 0;
    const auto nearest = [](const int64_t value) { return (value < 0) ? -((-value + 32768) >> 16) : ((value + 32768) >> 16); };

    initializeRewardMatrix(learner);
    for (unsigned trial = 0; trial < 500; ++trial)
    {
        for (state_t s = 0; s < NUMBER_OF_STATES; ++s)
        {
            for (action_t a = 0; a < NUMBER_OF_ACTIONS; ++a)
            {
                learner.setQValue(s, a, QValueType(valueDistribution(engine), 0) / QValueType(4, 0));
            }
        }

        const state_t state = static_cast<state_t>(stateDistribution(engine));
        const size_t numberOfValidActions = learner.getEnvironment().getValidActionsForState(state, &validActions[0]);
        std::uniform_int_distribution<size_t> actionDistribution(0, numberOfValidActions - 1);
        const action_t action = validActions[actionDistribution(engine)];
        const state_t nextState = static_cast<state_t>(action);
        action_t nextActions[NUMBER_OF_ACTIONS];
        const size_t numberOfNextActions = learner.getEnvironment().getValidActionsForState(nextState, &nextActions[0]);
        QValueType best = learner.getQValue(nextState, nextActions[0]);
        for (size_t i = 1; i < numberOfNextActions; ++i)
        {
            best = std::max(best, learner.getQValue(nextState, nextActions[i]));
        }

        typename QLearnerType::experience_t experience;
        experience.state = state;
        experience.action = action;
        experience.reward = learner.getEnvironment().getRewardForStateAndAction(state, action);
        experience.newState = nextState;
        // In raw units: each of the two steps rounded to nearest once.
        const int64_t old = learner.getQValue(state, action).getValue();
        const int64_t target = experience.reward.getValue() + nearest(static_cast<int64_t>(discountFactor.getValue()) * best.getValue());
        const int64_t expected = nearest(((65536 - learningRate.getValue()) * old) + (learningRate.getValue() * target));

        learner.setState(state);
        learner.updateFromExperience(experience);
        if (learner.getQValue(state, action).getValue() != expected)
        {
            ++mismatches;
        }
    }

    BOOST_TEST(mismatches == 0u);
}

BOOST_AUTO_TEST_CASE(test_qlearn_update_uses_the_experience_state)
{
    // updateFromExperience updates Q(experience.state, experience.action),
    // whatever state the learner was last in, and then moves to newState.
    using namespace qlearn_correctness;
    static QLearnerType learner(learningRate, discountFactor, 0);
    const QValueType zero(0, 0);

    initializeRewardMatrix(learner);
    learner.setQValue(4, 5, QValueType(10, 0));
    learner.setState(1);

    typename QLearnerType::experience_t experience;
    experience.state = 3;
    experience.action = 4;
    experience.reward = zero;
    experience.newState = 4;
    learner.updateFromExperience(experience);

    const QValueType expected = learningRate * (discountFactor * QValueType(10, 0));
    BOOST_TEST(learner.getQValue(3, 4) == expected);
    BOOST_TEST(learner.getQValue(1, 4) == zero);
    BOOST_TEST(learner.getQValue(1, 3) == zero);
    BOOST_TEST(learner.getState() == static_cast<state_t>(4));
}

BOOST_AUTO_TEST_CASE(test_qlearn_new_state_out_of_range)
{
    // The transition ends the episode: the reward alone is learned, and the
    // learner has no state afterwards. One state less is a valid one.
    using namespace qlearn_correctness;
    const QValueType zero(0, 0);
    const state_t outOfRange[] = {NUMBER_OF_STATES, static_cast<state_t>(NUMBER_OF_STATES + 1), 255};
    const state_t noState = std::numeric_limits<state_t>::max();

    for (const state_t newState : outOfRange)
    {
        QLearnerType learner(learningRate, discountFactor, 0);
        initializeRewardMatrix(learner);
        learner.setState(1);

        typename QLearnerType::experience_t experience;
        experience.state = 3;
        experience.action = 4;
        experience.reward = QValueType(10, 0);
        experience.newState = newState;
        learner.updateFromExperience(experience);
        BOOST_TEST(learner.getState() == noState);
        BOOST_TEST(learner.getQValue(3, 4) == learningRate * QValueType(10, 0));

        experience.newState = NUMBER_OF_STATES - 1;
        learner.updateFromExperience(experience);
        BOOST_TEST(learner.getState() == static_cast<state_t>(NUMBER_OF_STATES - 1));

        // The same without learning, which only follows the state.
        learner.getEnvironment().setLearningRate(zero);
        experience.newState = newState;
        learner.updateFromExperience(experience);
        BOOST_TEST(learner.getState() == noState);
    }
}

BOOST_AUTO_TEST_CASE(test_dqn_state_or_action_out_of_range)
{
    // The network policy has one output per action and one input pattern per
    // state: an index past them has the value 0 and changes nothing.
    static DQNQLearnerType learner(learningRate, discountFactor, 0);
    static QValuePolicyType policy;
    const QValueType zero(0, 0);

    initializeRewardMatrix(learner);
    learner.setQValue(0, 1, QValueType(1, 0));

    QValueType before[NUMBER_OF_STATES][NUMBER_OF_ACTIONS];
    for (state_t state = 0; state < NUMBER_OF_STATES; ++state)
    {
        for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
        {
            before[state][action] = learner.getQValue(state, action);
        }
    }

    const unsigned bad[][2] = {{NUMBER_OF_STATES, 0}, {255, 0}, {0, NUMBER_OF_ACTIONS}, {0, 255}, {255, 255}};
    for (const unsigned (&b)[2] : bad)
    {
        const state_t state = static_cast<state_t>(b[0]);
        const action_t action = static_cast<action_t>(b[1]);
        BOOST_TEST(learner.getQValue(state, action) == zero);
        BOOST_TEST(policy.getFutureQValue(state, action) == zero);
        learner.setQValue(state, action, QValueType(100, 0));

        // takeAction gives InvalidAction (255) in a state without valid actions.
        typename DQNQLearnerType::experience_t experience;
        experience.state = state;
        experience.action = action;
        experience.reward = QValueType(100, 0);
        experience.newState = 2;
        learner.updateFromExperience(experience);
        BOOST_TEST(learner.getState() == static_cast<state_t>(2));
    }

    size_t changed = 0;
    for (state_t state = 0; state < NUMBER_OF_STATES; ++state)
    {
        for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
        {
            changed += (before[state][action] == learner.getQValue(state, action)) ? 0u : 1u;
        }
    }
    BOOST_TEST(changed == 0u);
}

BOOST_AUTO_TEST_CASE(test_qlearn_random_action_probability_is_p_percent)
{
    static QLearnerType learner(learningRate, discountFactor, 0);
    const size_t draws = 200000;
    const size_t points[] = { 1, 10, 50, 99 };

    for (size_t i = 0; i < (sizeof(points) / sizeof(points[0])); ++i)
    {
        learner.getEnvironment().setRandomActionDecisionPoint(points[i]);
        size_t randomCount = 0;
        for (size_t draw = 0; draw < draws; ++draw)
        {
            if (learner.getEnvironment().shouldChooseRandomAction())
            {
                ++randomCount;
            }
        }
        const double expected = static_cast<double>(points[i]) / 100.0;
        const double measured = static_cast<double>(randomCount) / static_cast<double>(draws);
        // Five binomial standard deviations; an off-by-one of 1/101 in the
        // probability is 4 to 40 standard deviations away.
        const double tolerance = 5.0 * std::sqrt(expected * (1.0 - expected) / static_cast<double>(draws));
        BOOST_TEST_MESSAGE("decision point " << points[i] << ": " << measured);
        BOOST_TEST(std::fabs(measured - expected) < tolerance);
    }
}

BOOST_AUTO_TEST_CASE(test_qlearn_rates_of_one_are_accepted)
{
    const QValueType one(1, 0);
    const QValueType two(2, 0);
    const QValueType zero(0, 0);
    const QValueType half = one / two;
    static QLearnerType learner(one, one, 0);

    BOOST_TEST(learner.getEnvironment().getLearningRate() == one);
    BOOST_TEST(learner.getEnvironment().getDiscountFactor() == one);

    // Out of range is ignored; the previous value stays.
    learner.getEnvironment().setLearningRate(two);
    learner.getEnvironment().setDiscountFactor(zero - half);
    BOOST_TEST(learner.getEnvironment().getLearningRate() == one);
    BOOST_TEST(learner.getEnvironment().getDiscountFactor() == one);

    learner.getEnvironment().setLearningRate(zero);
    learner.getEnvironment().setDiscountFactor(half);
    BOOST_TEST(learner.getEnvironment().getLearningRate() == zero);
    BOOST_TEST(learner.getEnvironment().getDiscountFactor() == half);
}

BOOST_AUTO_TEST_CASE(test_qlearn_two_tied_actions_are_chosen_at_random)
{
    static QLearnerType learner(learningRate, discountFactor, 0);
    size_t chosen[NUMBER_OF_ACTIONS] = { 0 };
    const state_t state = 0;

    for (action_t a = 0; a < NUMBER_OF_ACTIONS; ++a)
    {
        learner.getEnvironment().setRewardForStateAndAction(state, a, MazeEnvironmentType::EnvironmentInvalidActionValue);
    }
    learner.getEnvironment().setRewardForStateAndAction(state, 1, MazeEnvironmentType::EnvironmentNoRewardValue);
    learner.getEnvironment().setRewardForStateAndAction(state, 2, MazeEnvironmentType::EnvironmentNoRewardValue);

    for (unsigned i = 0; i < 1000; ++i)
    {
        ++chosen[learner.takeAction(state)];
    }

    BOOST_TEST(chosen[1] + chosen[2] == 1000u);
    BOOST_TEST(chosen[1] > 400u);
    BOOST_TEST(chosen[2] > 400u);
}

BOOST_AUTO_TEST_CASE(test_qlearn_dqn_target_network_starts_as_a_copy)
{
    static QValuePolicyType policy;

    for (state_t state = 0; state < NUMBER_OF_STATES; ++state)
    {
        for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
        {
            BOOST_TEST(policy.getQValue(state, action) == policy.getFutureQValue(state, action));
        }
    }
}

BOOST_AUTO_TEST_CASE(test_qlearn_dqn_trains_on_a_small_error)
{
    // A target 0.05 above the current output must still train the network
    // toward it; a tolerance on the mean error over all six outputs skipped
    // every update closer than about 0.22.
    static QValuePolicyType policy;
    const state_t state = 2;
    const action_t action = 3;
    const QValueType before = policy.getQValue(state, action);
    const QValueType target = before + (QValueType(1, 0) / QValueType(20, 0));

    policy.setQValue(state, action, target);
    const QValueType after = policy.getQValue(state, action);

    // Nearer to the target, from below or a little past it.
    BOOST_TEST(after > before);
    BOOST_TEST(after < (target + (target - before)));
}

BOOST_AUTO_TEST_CASE(test_qlearn_dqn_converges_to_optimal_q)
{
    // A one-hot DQN trained with every action random must approach Q*, not
    // freeze early or learn the random policy's values.
    using namespace qlearn_correctness;
    static OneHotDQNLearnerType learner(learningRate, discountFactor, 100);
    std::default_random_engine engine(RANDOM_SEED);
    const QValueType rewardOfOne(1, 0);
    double maxError;
    double rmsError;

    initializeRewardMatrix(learner);
    learner.getEnvironment().setRewardForStateAndAction(1, 5, rewardOfOne);
    learner.getEnvironment().setRewardForStateAndAction(4, 5, rewardOfOne);
    learner.getEnvironment().setRewardForStateAndAction(5, 5, rewardOfOne);

    runEpisodes(learner, 3000, engine);
    distanceFromOptimal(learner, toDouble(discountFactor), maxError, rmsError);

    // Q* runs from 2.05 to 5. A function approximator with a fixed learning
    // rate and target-network lag keeps some error (about 0.02 RMS here);
    // 0.1 RMS is 2% of the largest value, against about 3 RMS when training
    // stopped early or the bootstrap followed the random policy.
    BOOST_TEST_MESSAGE("DQN Q vs Q*: max " << maxError << ", RMS " << rmsError);
    BOOST_TEST(rmsError < 0.1);
}

// A corridor of states: action 0 stays, action 1 moves on, and entering the
// last state pays 1. Q* is 1, 0.9, 0.81, ... from the end.
namespace qlearn_rounding
{
    template<typename ValueType>
    struct CorridorRandomNumberPolicy
    {
        size_t getRandomActionDecisionPoint() const { return 0; }
        void setRandomActionDecisionPoint(const size_t) {}
        size_t randInt(const size_t low, const size_t) { return low; }
    };

    template<typename ValueType>
    struct Corridor : public tinymind::QLearningEnvironment<uint8_t, uint8_t, ValueType, 7, 2, CorridorRandomNumberPolicy>
    {
        typedef tinymind::QLearningEnvironment<uint8_t, uint8_t, ValueType, 7, 2, CorridorRandomNumberPolicy> ParentType;
        typedef typename ParentType::experience_t experience_t;

        Corridor(const ValueType& rate, const ValueType& discount, const size_t randomPoint) : ParentType(rate, discount, randomPoint) {}

        size_t getValidActionsForState(const uint8_t state, uint8_t* actions) const
        {
            if (state == 6)
            {
                return 0;
            }
            actions[0] = 0;
            actions[1] = 1;
            return 2;
        }

        void takeAction(experience_t&) {}
    };

    // Largest distance from Q* after many updates of every transition, with
    // the sign of the reward as given.
    template<typename ValueType>
    double largestError(const double rate, const int reward)
    {
        typedef tinymind::QLearner<Corridor<ValueType> > LearnerType;
        const double scale = static_cast<double>(1ull << ValueType::NumberOfFractionalBits);
        ValueType alpha;
        ValueType gamma;
        alpha.setValue(static_cast<typename ValueType::FullWidthValueType>(std::lround(rate * scale)));
        gamma.setValue(static_cast<typename ValueType::FullWidthValueType>(std::lround(0.9 * scale)));
        LearnerType learner(alpha, gamma, 0);
        typename LearnerType::experience_t experience;

        for (unsigned sweep = 0; sweep < 20000; ++sweep)
        {
            for (uint8_t state = 0; state < 6; ++state)
            {
                experience.state = state;
                experience.newState = static_cast<uint8_t>(state + 1);
                // Both actions move on, so that with a negative reward the
                // greedy value of the next state is negative too.
                for (uint8_t action = 0; action < 2; ++action)
                {
                    experience.action = action;
                    experience.reward = (state == 5) ? ValueType(static_cast<typename ValueType::FixedPartFieldType>(reward), 0) : ValueType(0);
                    learner.updateFromExperience(experience);
                }
            }
        }

        double worst = 0.0;
        double expected = reward;
        const double exactGamma = static_cast<double>(gamma.getValue()) / scale;
        for (int state = 5; state >= 0; --state)
        {
            const double learned = static_cast<double>(learner.getQValue(static_cast<uint8_t>(state), 1).getValue()) / scale;
            worst = std::max(worst, std::fabs(learned - expected));
            expected *= exactGamma;
        }
        return worst;
    }
}

// Each update used to round two products down. With alpha = 0.1 in Q8.8 the
// last value of this corridor settled 0.28 below Q*, and with 0.02 at 0.
BOOST_AUTO_TEST_CASE(test_qlearn_rounding_does_not_bias_values)
{
    typedef tinymind::QValue<8, 8, true> Q8;
    typedef tinymind::QValue<16, 16, true> Q16;
    using qlearn_rounding::largestError;

    // An entry stops within LSB / (2 * alpha) + LSB / 2 of its target, and
    // the targets of earlier states carry the error of later ones, discounted.
    const double carried = (1.0 - std::pow(0.9, 6.0)) / (1.0 - 0.9);
    const auto bound = [carried](const double lsb, const double rate) { return carried * lsb * (0.5 / rate + 0.5) * 1.02; };

    for (const int reward : {1, -1})
    {
        BOOST_TEST_INFO("reward " << reward);
        BOOST_TEST(largestError<Q8>(0.1, reward) <= bound(1.0 / 256.0, 26.0 / 256.0));
        BOOST_TEST_INFO("reward " << reward);
        BOOST_TEST(largestError<Q16>(0.1, reward) <= bound(1.0 / 65536.0, 0.1));
        BOOST_TEST_INFO("reward " << reward);
        BOOST_TEST(largestError<Q16>(0.01, reward) <= bound(1.0 / 65536.0, 0.01));
    }

    // The error does not depend on the sign of the values.
    BOOST_TEST(largestError<Q8>(0.1, 1) == largestError<Q8>(0.1, -1));
}

// A target outside the format stops at the format's end instead of wrapping.
BOOST_AUTO_TEST_CASE(test_qlearn_target_outside_the_format)
{
    typedef tinymind::QValue<8, 8, true> Q8;
    typedef tinymind::QLearner<qlearn_rounding::Corridor<Q8> > LearnerType;
    LearnerType learner(Q8(1, 0), Q8(0, 230), 0);
    LearnerType::experience_t experience;

    experience.state = 0;
    experience.action = 1;
    experience.newState = 1;
    experience.reward = Q8(100, 0);
    learner.setQValue(1, 0, Q8(100, 0));
    learner.setQValue(1, 1, Q8(100, 0));
    learner.updateFromExperience(experience);

    BOOST_TEST(learner.getQValue(0, 1).getValue() == Q8::QFormatMaxValue());
}
