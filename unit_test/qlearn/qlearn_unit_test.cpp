/**
* Copyright (c) 2020 Intel Corporation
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

/*
Q-Learning unit test. Learn the best path out of a simple maze.

5 == Outside the maze
________________________________________________
|                       |                       |
|                       |                       |
|           0           |          1             / 5
|                       |                       |
|____________/  ________|__/  __________________|_______________________
|                       |                       |                       |
|                       |                        /                      |
|           4           |          3            |           2           |
|                        /                      |                       |
|__/  __________________|_______________________|_______________________|
    5

The paths out of the maze:

0->4->5
0->4->3->1->5
1->5
1->3->4->5
2->3->1->5
2->3->4->5
3->1->5
3->4->5
4->5
4->3->1->5
*/

#include "compiler.h"

#define BOOST_TEST_MODULE test module name
TINYMIND_DISABLE_WARNING_PUSH
TINYMIND_DISABLE_WARNING_GCC_ONLY("-Wdangling-reference")
#include <boost/test/included/unit_test.hpp>
TINYMIND_DISABLE_WARNING_POP

#include <cstdint>
#include <iostream>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>
#include <iostream>

#include "portable_test_random.hpp"
#include "qformat.hpp"
#include "qlearn.hpp"
#include "deepqlearn.hpp"
#include "random.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "floatingPointTransferFunctions.hpp"
#include "activationFunctions.hpp"
#include "nnproperties.hpp"

#define NUMBER_OF_STATES 6
#define NUMBER_OF_ACTIONS 6
#define RANDOM_SEED 7U

// Upper bound on the steps any one episode may take. The maze has 6 states, so
// a policy that is making progress reaches the goal in far fewer; this exists
// so that a policy which is *not* making progress fails the test instead of
// looping forever.
static const size_t MAX_STEPS_PER_EPISODE = 1000;

typedef uint8_t state_t;
typedef uint8_t action_t;

template<typename ValueType>
struct UniformRealRandomNumberGenerator
{
    typedef tinymind::ValueConverter<double, ValueType> WeightConverterPolicy;

    static ValueType generateRandomWeight()
    {
        const double temp = generator()();
        const ValueType weight = WeightConverterPolicy::convertToDestinationType(temp);

        return weight;
    }

private:
    // Function-local statics, not namespace-scope ones. These are consumed by
    // the constructors of the static QLearner objects below, and dynamic
    // initialization of a static data member of a class template is *unordered*
    // with respect to other non-local variables ([basic.start.dynamic]), so a
    // namespace-scope definition may or may not have run by the time those
    // constructors call generateRandomWeight(). It genuinely differed by
    // compiler: g++ used the still-zero-initialized distribution, handing every
    // weight 0.0, while clang used a properly constructed [-1, 1). Reading an
    // object before its lifetime begins is UB either way. Function-local
    // statics are initialized on first use, so both compilers now see a real
    // distribution and identical weights.
    // Also implementation-independent: std::uniform_real_distribution's mapping
    // is not specified, so the draw sequence differed between libstdc++ and
    // libc++. See unit_test/include/portable_test_random.hpp.
    static PortableUniformReal& generator()
    {
        static PortableUniformReal instance(-1.0, 1.0, RANDOM_SEED);

        return instance;
    }
};

template<typename T>
struct MazeEnvironmentRandomNumberGeneratorPolicy
{
    // mRandomActionDecisionPoint must be initialized here: getRandomActionDecisionPoint()
    // is reachable before any setRandomActionDecisionPoint() call, and reading an
    // uninitialized member is UB that neither ASan nor UBSan diagnoses.
    MazeEnvironmentRandomNumberGeneratorPolicy() : mRandomEngine(RANDOM_SEED), mRandomActionDecisionPoint(0)
    {
    }

    size_t getRandomActionDecisionPoint() const
    {
        return this->mRandomActionDecisionPoint;
    }

    T randInt(const T min, const T max)
    {
        std::uniform_int_distribution<size_t> distribution(min, max);
        const T value = static_cast<T>(distribution(this->mRandomEngine));

        return value;
    }

    void setRandomActionDecisionPoint(const size_t randomActionDecisionPoint)
    {
        if(randomActionDecisionPoint <= 100)
        {
            this->mRandomActionDecisionPoint = randomActionDecisionPoint;
        }
    }
private:
    std::default_random_engine mRandomEngine;
    size_t mRandomActionDecisionPoint;
};

template<   typename StateType,
            typename ActionType,
            typename ValueType,
            size_t NumberOfStates,
            size_t NumberOfActions,
            typename RewardPolicyType,
            template<typename> class QLearningPolicy = tinymind::DefaultLearningPolicy
        >
struct MazeEnvironment : public tinymind::QLearningEnvironment<state_t, action_t, ValueType, NumberOfStates, NumberOfActions, MazeEnvironmentRandomNumberGeneratorPolicy, QLearningPolicy>
{
    typedef tinymind::QLearningEnvironment<state_t, action_t, ValueType, NumberOfStates, NumberOfActions, MazeEnvironmentRandomNumberGeneratorPolicy, QLearningPolicy> ParentType;
    static const size_t EnvironmentNumberOfStates = ParentType::EnvironmentNumberOfStates;
    static const size_t EnvironmentNumberOfActions = ParentType::EnvironmentNumberOfActions;
    static const size_t EnvironmentInvalidState = ParentType::EnvironmentInvalidState;
    static const size_t EnvironmentInvalidAction = ParentType::EnvironmentInvalidAction;
    static const ValueType EnvironmentNoRewardValue;
    static const ValueType EnvironmentInvalidActionValue;

    MazeEnvironment(const ValueType& learningRate, const ValueType& discountFactor, const size_t randomActionDecisionPoint) :
        ParentType(learningRate, discountFactor, randomActionDecisionPoint), mGoalState(EnvironmentInvalidState)
    {
    }

    StateType getGoalState() const
    {
        return this->mGoalState;
    }

    size_t getNextStateForStateActionPair(const action_t action) const
    {
        return action;
    }

    ValueType getRewardForStateAndAction(const StateType state, const ActionType action) const
    {
        return this->mRewardPolicy.getRewardForStateAndAction(state, action);
    }

    size_t getValidActionsForState(const state_t state, action_t* pActions) const
    {
        size_t numberOfValidActions = 0;

        for(action_t action = 0;action < NumberOfActions;++action)
        {
            if(EnvironmentInvalidActionValue != this->getRewardForStateAndAction(state, action))
            {
                *pActions = action;
                ++pActions;
                ++numberOfValidActions;
            }
        }

        return numberOfValidActions;
    }

    bool isGoalState(const StateType state) const
    {
        return (state == this->mGoalState);
    }

    void setGoalState(const StateType goalState)
    {
        if (goalState < EnvironmentNumberOfStates)
        {
            this->mGoalState = goalState;
        }
    }

    void setRewardForStateAndAction(const StateType state, const ActionType action, const ValueType& reward)
    {
        this->mRewardPolicy.setRewardForStateAndAction(state, action, reward);
    }

    void takeAction(const typename ParentType::experience_t& experience)
    {
        this->mExperience = experience;
    }

    typename ParentType::experience_t mExperience;
    StateType mGoalState;
private:
    RewardPolicyType mRewardPolicy;
};

template<typename StateType, typename ActionType, typename ValueType, size_t NumberOfStates, size_t NumberOfActions, typename RewardPolicyType, template<typename> class QLearningPolicy>
const ValueType MazeEnvironment<StateType, ActionType, ValueType, NumberOfStates, NumberOfActions, RewardPolicyType, QLearningPolicy>::EnvironmentNoRewardValue = ValueType(0);

template<typename StateType, typename ActionType, typename ValueType, size_t NumberOfStates, size_t NumberOfActions, typename RewardPolicyType,template<typename> class QLearningPolicy>
const ValueType MazeEnvironment<StateType, ActionType, ValueType, NumberOfStates, NumberOfActions, RewardPolicyType, QLearningPolicy>::EnvironmentInvalidActionValue = ValueType(-1, 0);

template<   typename StateType,
            typename ActionType,
            typename ValueType,
            size_t NumberOfStates,
            size_t NumberOfActions,
            typename RewardPolicyType,
            template<typename> class QLearningPolicy = tinymind::DefaultLearningPolicy
        >
struct DQNMazeEnvironment : public tinymind::QLearningEnvironment<state_t, action_t, ValueType, NumberOfStates, NumberOfActions, MazeEnvironmentRandomNumberGeneratorPolicy, QLearningPolicy>
{
    typedef tinymind::QLearningEnvironment<state_t, action_t, ValueType, NumberOfStates, NumberOfActions, MazeEnvironmentRandomNumberGeneratorPolicy, QLearningPolicy> ParentType;
    static const size_t EnvironmentNumberOfStates = ParentType::EnvironmentNumberOfStates;
    static const size_t EnvironmentNumberOfActions = ParentType::EnvironmentNumberOfActions;
    static const size_t EnvironmentInvalidState = ParentType::EnvironmentInvalidState;
    static const size_t EnvironmentInvalidAction = ParentType::EnvironmentInvalidAction;
    static const ValueType EnvironmentNoRewardValue;
    static const ValueType EnvironmentInvalidActionValue;

    DQNMazeEnvironment(const ValueType& learningRate, const ValueType& discountFactor, const size_t randomActionDecisionPoint) :
        ParentType(learningRate, discountFactor, randomActionDecisionPoint), mGoalState(EnvironmentInvalidState)
    {
    }

    StateType getGoalState() const
    {
        return this->mGoalState;
    }

    static void getInputValues(const StateType state, ValueType *pInputs)
    {
        static const ValueType MAX_STATE = ValueType(NUMBER_OF_STATES,0);
        ValueType input = (ValueType(state, 0) / MAX_STATE);

        *pInputs = input;
    }

    size_t getNextStateForStateActionPair(const action_t action) const
    {
        return action;
    }

    ValueType getRewardForStateAndAction(const StateType state, const ActionType action) const
    {
        return this->mRewardPolicy.getRewardForStateAndAction(state, action);
    }

    size_t getValidActionsForState(const state_t state, action_t* pActions) const
    {
        size_t numberOfValidActions = 0;

        for(action_t action = 0;action < NumberOfActions;++action)
        {
            if(EnvironmentInvalidActionValue != this->getRewardForStateAndAction(state, action))
            {
                *pActions = action;
                ++pActions;
                ++numberOfValidActions;
            }
        }

        return numberOfValidActions;
    }

    bool isGoalState(const StateType state) const
    {
        return (state == this->mGoalState);
    }

    void setGoalState(const StateType goalState)
    {
        if (goalState < EnvironmentNumberOfStates)
        {
            this->mGoalState = goalState;
        }
    }

    void setRewardForStateAndAction(const StateType state, const ActionType action, const ValueType& reward)
    {
        this->mRewardPolicy.setRewardForStateAndAction(state, action, reward);
    }

    void takeAction(const typename ParentType::experience_t& experience)
    {
        this->mExperience = experience;
    }

    typename ParentType::experience_t mExperience;
    StateType mGoalState;
private:
    RewardPolicyType mRewardPolicy;
};

template<typename StateType, typename ActionType, typename ValueType, size_t NumberOfStates, size_t NumberOfActions, typename RewardPolicyType, template<typename> class QLearningPolicy>
const ValueType DQNMazeEnvironment<StateType, ActionType, ValueType, NumberOfStates, NumberOfActions, RewardPolicyType, QLearningPolicy>::EnvironmentNoRewardValue = ValueType(0);

template<typename StateType, typename ActionType, typename ValueType, size_t NumberOfStates, size_t NumberOfActions, typename RewardPolicyType,template<typename> class QLearningPolicy>
const ValueType DQNMazeEnvironment<StateType, ActionType, ValueType, NumberOfStates, NumberOfActions, RewardPolicyType, QLearningPolicy>::EnvironmentInvalidActionValue = ValueType(-1, 0);

typedef tinymind::QValue<16,16,true> QValueType;
typedef tinymind::QTableRewardPolicy<state_t, action_t, QValueType,NUMBER_OF_STATES, NUMBER_OF_ACTIONS> QTableRewardPolicyType;
typedef MazeEnvironment<state_t, action_t, QValueType, NUMBER_OF_STATES, NUMBER_OF_ACTIONS, QTableRewardPolicyType> MazeEnvironmentType;
typedef tinymind::QLearner<MazeEnvironmentType> QLearnerType;

typedef tinymind::NullRewardPolicy<state_t, action_t, QValueType, NUMBER_OF_STATES, NUMBER_OF_ACTIONS> NullRewardPolicyType;
typedef MazeEnvironment<state_t, action_t, QValueType, NUMBER_OF_STATES, NUMBER_OF_ACTIONS, NullRewardPolicyType, tinymind::NullLearningPolicy> UntrainedMazeEnvironmentType;
typedef tinymind::QLearner<UntrainedMazeEnvironmentType> UntrainedQLearnerType;

#define NUMBER_OF_INPUT_LAYER_NEURONS 1
#define NUMBER_OF_HIDDEN_LAYERS 1
#define NUMBER_OF_HIDDEN_LAYER_NEURONS (NUMBER_OF_ACTIONS + 2)
#define NUMBER_OF_OUTPUT_LAYER_NEURONS NUMBER_OF_ACTIONS
#define NUMBER_OF_ITERATIONS_FOR_TARGET_NN_UPDATE 10

typedef DQNMazeEnvironment<state_t, action_t, QValueType, NUMBER_OF_STATES, NUMBER_OF_ACTIONS, QTableRewardPolicyType> DQNMazeEnvironmentType;
typedef tinymind::FixedPointTransferFunctions<  QValueType,
                                                UniformRealRandomNumberGenerator<QValueType>,
                                                tinymind::TanhActivationPolicy<QValueType>,
                                                tinymind::TanhActivationPolicy<QValueType>,
                                                NUMBER_OF_OUTPUT_LAYER_NEURONS> TransferFunctionsType;
typedef tinymind::MultilayerPerceptron< QValueType,
                                        NUMBER_OF_INPUT_LAYER_NEURONS,
                                        NUMBER_OF_HIDDEN_LAYERS,
                                        NUMBER_OF_HIDDEN_LAYER_NEURONS,
                                        NUMBER_OF_OUTPUT_LAYER_NEURONS,
                                        TransferFunctionsType> NeuralNetworkType;
typedef tinymind::QValueNeuralNetworkPolicy<DQNMazeEnvironmentType,
                                            NeuralNetworkType,
                                            NUMBER_OF_ITERATIONS_FOR_TARGET_NN_UPDATE> QValuePolicyType;
typedef tinymind::QLearner<DQNMazeEnvironmentType, QValuePolicyType> DQNQLearnerType;

static const QValueType learningRate = (QValueType(1,0) / QValueType(5,0));
static const QValueType discountFactor = (QValueType(8,0) / QValueType(10,0));
static QLearnerType qLearner(learningRate, discountFactor, 100);
static DQNQLearnerType dqnQLearner(learningRate, discountFactor, 100);
static const QValueType reward(100,0);
static UntrainedQLearnerType untrainedQLearner(QValueType(0,0), QValueType(0,0), 0);

template<typename QLearnerType>
static void initializeRewardMatrix(QLearnerType& qLearner)
{
    state_t state;

    state = 0;
    for(action_t action = 0;action < 4;++action)
    {
        qLearner.getEnvironment().setRewardForStateAndAction(state, action, MazeEnvironmentType::EnvironmentInvalidActionValue);
    }
    qLearner.getEnvironment().setRewardForStateAndAction(state, 4, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 5, MazeEnvironmentType::EnvironmentInvalidActionValue);

    state = 1;
    for(action_t action = 0;action < 3;++action)
    {
        qLearner.getEnvironment().setRewardForStateAndAction(state, action, MazeEnvironmentType::EnvironmentInvalidActionValue);
    }
    qLearner.getEnvironment().setRewardForStateAndAction(state, 3, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 4, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 5, reward);

    state = 2;
    for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
    {
        qLearner.getEnvironment().setRewardForStateAndAction(state, action, MazeEnvironmentType::EnvironmentInvalidActionValue);
    }
    qLearner.getEnvironment().setRewardForStateAndAction(state, 3, MazeEnvironmentType::EnvironmentNoRewardValue);

    state = 3;
    qLearner.getEnvironment().setRewardForStateAndAction(state, 0, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 1, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 2, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 3, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 4, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 5, MazeEnvironmentType::EnvironmentInvalidActionValue);

    state = 4;
    qLearner.getEnvironment().setRewardForStateAndAction(state, 0, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 1, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 2, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 3, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 4, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 5, reward);

    state = 5;
    qLearner.getEnvironment().setRewardForStateAndAction(state, 0, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 1, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 2, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 3, MazeEnvironmentType::EnvironmentInvalidActionValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 4, MazeEnvironmentType::EnvironmentNoRewardValue);
    qLearner.getEnvironment().setRewardForStateAndAction(state, 5, reward);
}

BOOST_AUTO_TEST_SUITE(test_suite_qlearn)

BOOST_AUTO_TEST_CASE(test_qlearn_init)
{
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            BOOST_TEST(static_cast<QValueType>(0) == qLearner.getQValue(state, action));
            BOOST_TEST(static_cast<QValueType>(0) == qLearner.getEnvironment().getRewardForStateAndAction(state, action));
        }
    }
}

// What was learned can be taken out of a learner and put into another one.
BOOST_AUTO_TEST_CASE(test_qlearn_learned_values_can_be_copied)
{
    static DQNQLearnerType trained(learningRate, discountFactor, 100);
    static DQNQLearnerType restored(learningRate, discountFactor, 100);
    for(unsigned i = 0;i < 25;++i)
    {
        trained.setQValue(static_cast<state_t>(i % NUMBER_OF_STATES), 2, QValueType(0, 1u << 15));
    }

    const DQNQLearnerType& source = trained;
    unsigned differentBefore = 0;
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        differentBefore += (source.getQValue(state, 2) != restored.getQValue(state, 2)) ? 1u : 0u;
    }
    BOOST_TEST(differentBefore > 0u);

    restored.getQValuePolicy().getNeuralNetwork().setWeights(source.getQValuePolicy().getNeuralNetwork());

    // The target network keeps its weights until it is told.
    unsigned wrong = 0;
    unsigned wrongFuture = 0;
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            wrong += (source.getQValue(state, action) != restored.getQValue(state, action)) ? 1u : 0u;
            wrongFuture += (source.getQValue(state, action) != restored.getQValuePolicy().getFutureQValue(state, action)) ? 1u : 0u;
        }
    }
    BOOST_TEST(wrong == 0u);
    BOOST_TEST(wrongFuture > 0u);

    restored.getQValuePolicy().updateTargetNetwork();
    wrongFuture = 0;
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            wrongFuture += (source.getQValue(state, action) != restored.getQValuePolicy().getFutureQValue(state, action)) ? 1u : 0u;
        }
    }
    BOOST_TEST(wrongFuture == 0u);

    // A table, through its own policy.
    static QLearnerType table(learningRate, discountFactor, 100);
    table.getQValuePolicy().setQValue(3, 1, QValueType(7, 0));
    const QLearnerType& constTable = table;
    BOOST_TEST((constTable.getQValuePolicy().getQValue(3, 1) == QValueType(7, 0)));
}

BOOST_AUTO_TEST_CASE(test_qlearn_setreward)
{
    initializeRewardMatrix(qLearner);

    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(0, 4));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(1, 3));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(2, 3));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(3, 1));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(3, 2));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(3, 4));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(4, 0));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(4, 3));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(5, 1));
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == qLearner.getEnvironment().getRewardForStateAndAction(5, 4));

    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(0, 0));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(0, 1));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(0, 2));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(0, 5));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(1, 0));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(1, 1));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(1, 2));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(1, 4));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(2, 0));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(2, 1));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(2, 2));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(2, 4));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(2, 5));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(3, 0));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(3, 3));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(3, 5));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(4, 1));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(4, 2));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(4, 4));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(5, 0));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(5, 2));
    BOOST_TEST(MazeEnvironmentType::EnvironmentInvalidActionValue == qLearner.getEnvironment().getRewardForStateAndAction(5, 3));

    BOOST_TEST(reward == qLearner.getEnvironment().getRewardForStateAndAction(1, 5));
    BOOST_TEST(reward == qLearner.getEnvironment().getRewardForStateAndAction(4, 5));
    BOOST_TEST(reward == qLearner.getEnvironment().getRewardForStateAndAction(5, 5));
}

BOOST_AUTO_TEST_CASE(test_qlearn_text_next_state)
{
    BOOST_TEST(static_cast<state_t>(4) == qLearner.getEnvironment().getNextStateForStateActionPair(4));
    BOOST_TEST(static_cast<state_t>(3) == qLearner.getEnvironment().getNextStateForStateActionPair(3));
    BOOST_TEST(static_cast<state_t>(5) == qLearner.getEnvironment().getNextStateForStateActionPair(5));
    BOOST_TEST(static_cast<state_t>(3) == qLearner.getEnvironment().getNextStateForStateActionPair(3));
    BOOST_TEST(static_cast<state_t>(1) == qLearner.getEnvironment().getNextStateForStateActionPair(1));
    BOOST_TEST(static_cast<state_t>(2) == qLearner.getEnvironment().getNextStateForStateActionPair(2));
    BOOST_TEST(static_cast<state_t>(4) == qLearner.getEnvironment().getNextStateForStateActionPair(4));
    BOOST_TEST(static_cast<state_t>(0) == qLearner.getEnvironment().getNextStateForStateActionPair(0));
    BOOST_TEST(static_cast<state_t>(3) == qLearner.getEnvironment().getNextStateForStateActionPair(3));
    BOOST_TEST(static_cast<state_t>(5) == qLearner.getEnvironment().getNextStateForStateActionPair(5));
    BOOST_TEST(static_cast<state_t>(1) == qLearner.getEnvironment().getNextStateForStateActionPair(1));
    BOOST_TEST(static_cast<state_t>(4) == qLearner.getEnvironment().getNextStateForStateActionPair(4));
    BOOST_TEST(static_cast<state_t>(5) == qLearner.getEnvironment().getNextStateForStateActionPair(5));
}

BOOST_AUTO_TEST_CASE(test_qlearn_change_learning_rate)
{
    static const QValueType newLearningRate = (QValueType(1,0) / QValueType(100,0));
    BOOST_TEST(learningRate != newLearningRate);
    BOOST_TEST(learningRate == qLearner.getEnvironment().getLearningRate());
    qLearner.getEnvironment().setLearningRate(newLearningRate);
    BOOST_TEST(newLearningRate == qLearner.getEnvironment().getLearningRate());
    qLearner.getEnvironment().setLearningRate(learningRate);
    BOOST_TEST(learningRate == qLearner.getEnvironment().getLearningRate());
}

BOOST_AUTO_TEST_CASE(test_qlearn_change_discount_factor)
{
    static const QValueType delta = (QValueType(1,0) / QValueType(100,0));
    static const QValueType discountFactor = qLearner.getEnvironment().getDiscountFactor();
    static const QValueType newDiscountFactor = (discountFactor + delta);

    BOOST_TEST(discountFactor != newDiscountFactor);
    qLearner.getEnvironment().setDiscountFactor(newDiscountFactor);
    BOOST_TEST(newDiscountFactor == qLearner.getEnvironment().getDiscountFactor());
    qLearner.getEnvironment().setDiscountFactor(discountFactor);
    BOOST_TEST(discountFactor == qLearner.getEnvironment().getDiscountFactor());
}

BOOST_AUTO_TEST_CASE(test_qlearn_choose_random_action)
{
    const size_t oldDecisionPoint = qLearner.getEnvironment().getRandomActionDecisionPoint();
    std::vector<bool> choices;
    std::size_t t;

    qLearner.getEnvironment().setRandomActionDecisionPoint(50);
    for(unsigned i = 0;i < 1000;++i)
    {
        choices.push_back(qLearner.getEnvironment().shouldChooseRandomAction());
    }

    t = std::count_if(choices.begin(), choices.end(), [](const bool value){return value;});

    BOOST_TEST(((t >= 400) && (t <= 600)));

    qLearner.getEnvironment().setRandomActionDecisionPoint(90);
    choices.clear();
    for(unsigned i = 0;i < 1000;++i)
    {
        choices.push_back(qLearner.getEnvironment().shouldChooseRandomAction());
    }

    t = std::count_if(choices.begin(), choices.end(), [](const bool value){return value;});

    BOOST_TEST(((t >= 800) && (t <= 1000)));

    qLearner.getEnvironment().setRandomActionDecisionPoint(0);
    choices.clear();
    for(unsigned i = 0;i < 1000;++i)
    {
        choices.push_back(qLearner.getEnvironment().shouldChooseRandomAction());
    }

    t = std::count_if(choices.begin(), choices.end(), [](const bool value){return value;});

    BOOST_TEST(0U == t);

    qLearner.getEnvironment().setRandomActionDecisionPoint(100);
    choices.clear();
    for(unsigned i = 0;i < 1000;++i)
    {
        choices.push_back(qLearner.getEnvironment().shouldChooseRandomAction());
    }

    t = std::count_if(choices.begin(), choices.end(), [](const bool value){return value;});

    BOOST_TEST(1000U == t);

    qLearner.getEnvironment().setRandomActionDecisionPoint(oldDecisionPoint);
}

BOOST_AUTO_TEST_CASE(test_qlearn_goal_state)
{
    BOOST_TEST(static_cast<state_t>(-1) == qLearner.getEnvironment().getGoalState());

    qLearner.getEnvironment().setGoalState(0);
    BOOST_TEST(static_cast<state_t>(0) == qLearner.getEnvironment().getGoalState());

    qLearner.getEnvironment().setGoalState(-1);
    BOOST_TEST(static_cast<state_t>(0) == qLearner.getEnvironment().getGoalState());

    qLearner.getEnvironment().setGoalState(QLearnerType::NumberOfStates);
    BOOST_TEST(static_cast<state_t>(0) == qLearner.getEnvironment().getGoalState());

    qLearner.getEnvironment().setGoalState(NUMBER_OF_STATES - 1);
    BOOST_TEST(static_cast<state_t>(NUMBER_OF_STATES - 1) == qLearner.getEnvironment().getGoalState());
}

BOOST_AUTO_TEST_CASE(test_qlearn_argmax_best_action)
{
    typedef tinymind::QValueTablePolicy<MazeEnvironmentType> QValuePolicyType;
    QValuePolicyType qValuePolicy;
    QValueType qValue(0, 0);
    state_t state = 1;
    action_t actions[NUMBER_OF_ACTIONS] = { 0, 1, 2, 3, 4, 5 };
    action_t bestAction;

    for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
    {
        qValuePolicy.setQValue(state, action, qValue);
        ++qValue;
    }

    bestAction = tinymind::ArgMaxPolicy<MazeEnvironmentType, QValuePolicyType>::selectBestActionForState(state, &actions[0], NUMBER_OF_ACTIONS, qValuePolicy);
    BOOST_TEST(static_cast<action_t>(5) == bestAction);

    qValue = 0;
    for (action_t action = NUMBER_OF_ACTIONS; action > 0; --action)
    {
        qValuePolicy.setQValue(state, action - 1, qValue);
        ++qValue;
    }

    bestAction = tinymind::ArgMaxPolicy<MazeEnvironmentType, QValuePolicyType>::selectBestActionForState(state, &actions[0], NUMBER_OF_ACTIONS, qValuePolicy);
    BOOST_TEST(static_cast<action_t>(0) == bestAction);

    qValuePolicy.setQValue(state, 1, QValueType(100, 0));
    bestAction = tinymind::ArgMaxPolicy<MazeEnvironmentType, QValuePolicyType>::selectBestActionForState(state, &actions[0], NUMBER_OF_ACTIONS - 2, qValuePolicy);
    BOOST_TEST(static_cast<action_t>(1) == bestAction);
}

BOOST_AUTO_TEST_CASE(test_qlearn_argmax_negative_and_tied_q_values)
{
    // With three or more valid actions the greedy choice is the largest Q value
    // even when every Q value is negative. Only a complete tie (no preference,
    // e.g. an unvisited state of a zero-initialised table) returns
    // InvalidAction, which makes the learner take a random action.
    typedef tinymind::QValueTablePolicy<MazeEnvironmentType> QValuePolicyType;
    QValuePolicyType qValuePolicy;
    const state_t state = 2;
    action_t actions[NUMBER_OF_ACTIONS] = { 0, 1, 2, 3, 4, 5 };
    action_t bestAction;

    for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
    {
        qValuePolicy.setQValue(state, action, QValueType(-10 + static_cast<int>(action == 3), 0));
    }
    bestAction = tinymind::ArgMaxPolicy<MazeEnvironmentType, QValuePolicyType>::selectBestActionForState(state, &actions[0], NUMBER_OF_ACTIONS, qValuePolicy);
    BOOST_TEST(static_cast<action_t>(3) == bestAction);

    for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
    {
        qValuePolicy.setQValue(state, action, QValueType(0, 0));
    }
    bestAction = tinymind::ArgMaxPolicy<MazeEnvironmentType, QValuePolicyType>::selectBestActionForState(state, &actions[0], NUMBER_OF_ACTIONS, qValuePolicy);
    BOOST_TEST(static_cast<action_t>(MazeEnvironmentType::EnvironmentInvalidAction) == bestAction);

    for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
    {
        qValuePolicy.setQValue(state, action, QValueType(-4, 0));
    }
    bestAction = tinymind::ArgMaxPolicy<MazeEnvironmentType, QValuePolicyType>::selectBestActionForState(state, &actions[0], NUMBER_OF_ACTIONS, qValuePolicy);
    BOOST_TEST(static_cast<action_t>(MazeEnvironmentType::EnvironmentInvalidAction) == bestAction);

    // A partial tie at the top goes to the first of the tied actions.
    qValuePolicy.setQValue(state, 4, QValueType(-1, 0));
    qValuePolicy.setQValue(state, 5, QValueType(-1, 0));
    bestAction = tinymind::ArgMaxPolicy<MazeEnvironmentType, QValuePolicyType>::selectBestActionForState(state, &actions[0], NUMBER_OF_ACTIONS, qValuePolicy);
    BOOST_TEST(static_cast<action_t>(4) == bestAction);
}

BOOST_AUTO_TEST_CASE(test_qlearn_take_action)
{
    typename MazeEnvironmentType::ParentType::experience_t experience;
    state_t state = 1;
    action_t action = 5;

    initializeRewardMatrix(qLearner);

    experience.state = state;
    experience.action = action;
    qLearner.getEnvironment().takeAction(experience);
    experience.reward = qLearner.getEnvironment().getRewardForStateAndAction(experience.state, experience.action);
    experience.newState =  static_cast<state_t>(experience.action);
    qLearner.updateFromExperience(experience);

    BOOST_TEST(static_cast<state_t>(1) == experience.state);
    BOOST_TEST(static_cast<action_t>(5) == experience.action);
    BOOST_TEST(reward == experience.reward);
    BOOST_TEST(static_cast<state_t>(5) == experience.newState);

    state = 0;
    action = 4;

    experience.state = state;
    experience.action = action;
    qLearner.getEnvironment().takeAction(experience);
    experience.reward = qLearner.getEnvironment().getRewardForStateAndAction(experience.state, experience.action);
    experience.newState =  static_cast<state_t>(experience.action);
    qLearner.updateFromExperience(experience);

    BOOST_TEST(static_cast<state_t>(0) == experience.state);
    BOOST_TEST(static_cast<action_t>(4) == experience.action);
    BOOST_TEST(MazeEnvironmentType::EnvironmentNoRewardValue == experience.reward);
    BOOST_TEST(static_cast<state_t>(4) == experience.newState);
}

BOOST_AUTO_TEST_CASE(test_qlearn_iterate)
{
    typedef typename QValueType::FullWidthValueType FullWidthValueType;
    static char const* const qTableFilePath = "qtable.txt";
    static char const* const qTableBinFilePath = "qtable.bin";
    std::default_random_engine engine(RANDOM_SEED);;
    std::uniform_int_distribution<size_t> stateDistribution(0, NUMBER_OF_STATES - 1);
    size_t decisionPoint = 100;
    std::ofstream qTableFile(qTableFilePath);
    std::ofstream qTableBinFile(qTableBinFilePath, std::ios::out | std::ios::binary);
    typename MazeEnvironmentType::ParentType::experience_t experience;
    state_t state;
    action_t action;
    FullWidthValueType value;

    for (unsigned i = 0; i < 500; ++i)
    {
        qLearner.getEnvironment().setRandomActionDecisionPoint(decisionPoint);

        qLearner.startNewEpisode();
        state = static_cast<state_t>(stateDistribution(engine));
        qLearner.setState(state);
        qLearner.getEnvironment().setGoalState(5);
        action = qLearner.takeAction(state);
        experience.state = state;
        experience.action = action;
        experience.reward = qLearner.getEnvironment().getRewardForStateAndAction(experience.state, experience.action);
        experience.newState =  static_cast<state_t>(experience.action);
        qLearner.updateFromExperience(experience);

        // Bounded: tabular Q-learning on this maze does reach the goal, so the
        // cap is a guard rather than an expected exit. Hitting it is a failure,
        // not a hang -- see the assertion after the loop.
        size_t steps = 0;
        while (qLearner.getState() != 5 && steps < MAX_STEPS_PER_EPISODE)
        {
            ++steps;
            action = qLearner.takeAction(qLearner.getState());
            experience.state = qLearner.getState();
            experience.action = action;
            experience.reward = qLearner.getEnvironment().getRewardForStateAndAction(experience.state, experience.action);
            experience.newState =  static_cast<state_t>(experience.action);
            qLearner.updateFromExperience(experience);
        }

        BOOST_TEST(steps < MAX_STEPS_PER_EPISODE);

        if (decisionPoint > 0)
        {
            decisionPoint -= 1;
        }
    }

    // store q table in text form
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        qTableFile << state << ",";
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            qTableFile << qLearner.getQValue(state, action).getValue();
            if (action != (NUMBER_OF_ACTIONS - 1))
            {
                qTableFile << ",";
            }
        }

        qTableFile << std::endl;
    }

    qTableFile.close();

    // store q table in binary form
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            value = qLearner.getQValue(state, action).getValue();
            qTableBinFile.write(reinterpret_cast<const char*>(&value), sizeof(FullWidthValueType));
        }
    }

    qTableBinFile.close();
}

BOOST_AUTO_TEST_CASE(test_dqn_qlearn_iterate)
{
    std::default_random_engine engine(RANDOM_SEED);;
    std::uniform_int_distribution<size_t> stateDistribution(0, NUMBER_OF_STATES - 1);
    size_t decisionPoint = 100;
    typename DQNMazeEnvironmentType::ParentType::experience_t experience;
    state_t state;
    action_t action;

    initializeRewardMatrix(dqnQLearner);

    dqnQLearner.getEnvironment().setGoalState(5);

    for (unsigned i = 0; i < 500; ++i)
    {
        dqnQLearner.getEnvironment().setRandomActionDecisionPoint(decisionPoint);

        dqnQLearner.startNewEpisode();
        state = static_cast<state_t>(stateDistribution(engine));
        dqnQLearner.setState(state);
        action = dqnQLearner.takeAction(state);
        experience.state = state;
        experience.action = action;
        experience.reward = dqnQLearner.getEnvironment().getRewardForStateAndAction(experience.state, experience.action);
        experience.newState =  static_cast<state_t>(experience.action);
        dqnQLearner.updateFromExperience(experience);

        // Bounded episode. This case asserts nothing about the policy -- it
        // exercises the DQN iterate/update machinery -- so an episode that does
        // not reach the goal is simply cut short rather than spinning forever.
        // The greedy policy is under no obligation to reach the goal, and with
        // an unbounded loop it does not: the loop only ever terminated because
        // the weights were accidentally all zero (see the static-initialization
        // note on UniformRealRandomNumberGenerator).
        for (size_t step = 0;
             step < MAX_STEPS_PER_EPISODE &&
                 dqnQLearner.getState() != dqnQLearner.getEnvironment().getGoalState();
             ++step)
        {
            action = dqnQLearner.takeAction(dqnQLearner.getState());
            experience.state = dqnQLearner.getState();
            experience.action = action;
            experience.reward = dqnQLearner.getEnvironment().getRewardForStateAndAction(experience.state, experience.action);
            experience.newState =  static_cast<state_t>(experience.action);
            dqnQLearner.updateFromExperience(experience);
        }

        if (decisionPoint > 0)
        {
            decisionPoint -= 1;
        }
    }
}

BOOST_AUTO_TEST_CASE(test_untrained_qlearner_reward)
{
    // Reward table should not exist
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            BOOST_TEST(static_cast<QValueType>(0) == untrainedQLearner.getEnvironment().getRewardForStateAndAction(state, action));
        }
    }
    // Attempt to set reward
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            untrainedQLearner.getEnvironment().setRewardForStateAndAction(state, action, reward);
        }
    }

    // Setting reward should have no effect
    for(state_t state = 0;state < NUMBER_OF_STATES;++state)
    {
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            BOOST_TEST(static_cast<QValueType>(0) == untrainedQLearner.getEnvironment().getRewardForStateAndAction(state, action));
        }
    }
}

//Load the Q table from the trained Q learner and use it.
BOOST_AUTO_TEST_CASE(test_untrained_qlearner_iterate)
{
    static const state_t goalState = 5;
    std::default_random_engine engine(RANDOM_SEED);;
    std::uniform_int_distribution<size_t> stateDistribution(0, NUMBER_OF_STATES - 1);
    size_t iterations = 0;
    typename UntrainedMazeEnvironmentType::ParentType::experience_t experience;
    state_t state;
    action_t action;

    for(state = 0;state < NUMBER_OF_STATES;++state)
    {
        for(action_t action = 0;action < NUMBER_OF_ACTIONS;++action)
        {
            untrainedQLearner.setQValue(state, action, qLearner.getQValue(state, action));
        }
    }

    do
    {
        untrainedQLearner.startNewEpisode();
        state = static_cast<state_t>(stateDistribution(engine));
        untrainedQLearner.setState(state);
        untrainedQLearner.getEnvironment().setGoalState(goalState);
        // Bounded: this learner is seeded with the trained Q table, so it does
        // reach the goal. The cap turns a future regression into a failure
        // rather than a hang.
        size_t steps = 0;
        do
        {
            ++steps;
            action = untrainedQLearner.takeAction(untrainedQLearner.getState());
            experience.state = state;
            experience.action = action;
            experience.newState =  static_cast<state_t>(experience.action);
            untrainedQLearner.setState(experience.newState);
        } while (untrainedQLearner.getState() != goalState && steps < MAX_STEPS_PER_EPISODE);

        BOOST_TEST(steps < MAX_STEPS_PER_EPISODE);

        ++iterations;
        BOOST_TEST(goalState == untrainedQLearner.getState());
    } while(iterations < 1000);
}

BOOST_AUTO_TEST_CASE(test_qlearn_invalid_state_action_queries)
{
    // Out-of-range state/action exercises the invalid-query guards in both
    // QTableRewardPolicy::getRewardForStateAndAction and
    // QValueTablePolicy::getQValue, which all valid-path tests skip.
    QLearnerType ql(learningRate, discountFactor, 100);

    const state_t  badState  = static_cast<state_t>(NUMBER_OF_STATES + 10);
    const action_t badAction = static_cast<action_t>(NUMBER_OF_ACTIONS + 10);

    BOOST_TEST(static_cast<QValueType>(0) ==
               ql.getEnvironment().getRewardForStateAndAction(badState, badAction));
    BOOST_TEST(static_cast<QValueType>(0) == ql.getQValue(badState, badAction));

    // numberOfValidActions == 0 hits the case-0 arm of
    // chooseRandomActionFromValidActions.
    action_t dummy[1] = {0};
    BOOST_TEST(static_cast<action_t>(MazeEnvironmentType::EnvironmentInvalidAction) ==
               ql.getEnvironment().chooseRandomActionFromValidActions(dummy, 0));
}

BOOST_AUTO_TEST_CASE(test_qlearn_argmax_exactly_two_actions)
{
    // decisionPoint 0 -> shouldChooseRandomAction() is always false, so
    // chooseAction routes through ArgMaxPolicy::selectBestActionForState.
    // A state with exactly two valid actions hits its case-2 arm; making the
    // first action's Q-value larger exercises the qValue0 > qValue1 branch.
    QLearnerType ql(learningRate, discountFactor, 0);

    const state_t state = 0;
    for (action_t a = 0; a < NUMBER_OF_ACTIONS; ++a)
    {
        ql.getEnvironment().setRewardForStateAndAction(
            state, a, MazeEnvironmentType::EnvironmentInvalidActionValue);
    }
    // Actions 1 and 2 are the only valid ones.
    ql.getEnvironment().setRewardForStateAndAction(
        state, 1, MazeEnvironmentType::EnvironmentNoRewardValue);
    ql.getEnvironment().setRewardForStateAndAction(
        state, 2, MazeEnvironmentType::EnvironmentNoRewardValue);

    ql.setQValue(state, 1, QValueType(9, 0));
    ql.setQValue(state, 2, QValueType(1, 0));

    BOOST_TEST(static_cast<action_t>(1) == ql.takeAction(state));
}

BOOST_AUTO_TEST_CASE(test_qlearn_future_value_with_no_valid_actions)
{
    // A newState with no valid actions makes chooseAction return InvalidAction,
    // exercising calculateFutureQValue's InvalidAction arm (future value 0) as
    // well as the case-0 arms of selectBestActionForState and
    // chooseRandomActionFromValidActions.
    QLearnerType ql(learningRate, discountFactor, 0);

    const state_t deadEnd = 4;
    for (action_t a = 0; a < NUMBER_OF_ACTIONS; ++a)
    {
        ql.getEnvironment().setRewardForStateAndAction(
            deadEnd, a, MazeEnvironmentType::EnvironmentInvalidActionValue);
    }

    QLearnerType::experience_t experience;
    experience.state    = 0;
    experience.action   = 1;
    experience.newState = deadEnd;
    experience.reward   = reward;

    // Should complete without dereferencing an invalid action; the future
    // value contribution collapses to zero.
    ql.updateFromExperience(experience);
    BOOST_TEST(deadEnd == ql.getState());
}

// Directly exercise QLearningEnvironment::chooseRandomActionFromValidActions on
// the NullLearningPolicy environment instantiation (otherwise reached only via
// the epsilon-greedy training path), closing its function-coverage gap.
BOOST_AUTO_TEST_CASE(test_choose_random_action_from_valid_actions_untrained)
{
    action_t validActions[3] = { 1, 3, 5 };
    const action_t chosen =
        untrainedQLearner.getEnvironment().chooseRandomActionFromValidActions(validActions, 3);
    const bool isValid = (chosen == 1) || (chosen == 3) || (chosen == 5);
    BOOST_TEST(isValid);
}

BOOST_AUTO_TEST_CASE(test_qlearn_dqn_get_q_value_reads_the_requested_state)
{
    // getQValue(state, action) must be the online network's output for that
    // state, not for whichever state the network last saw.
    static QValuePolicyType policy;

    policy.setQValue(0, 1, QValueType(1, 0));

    QValueType rows[NUMBER_OF_STATES][NUMBER_OF_ACTIONS];
    for (state_t state = 0; state < NUMBER_OF_STATES; ++state)
    {
        for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
        {
            rows[state][action] = policy.getQValue(state, action);
        }
    }

    // Reading the states in another order gives the same values.
    for (state_t state = NUMBER_OF_STATES; state > 0; --state)
    {
        for (action_t action = NUMBER_OF_ACTIONS; action > 0; --action)
        {
            BOOST_TEST(rows[state - 1][action - 1] == policy.getQValue(state - 1, action - 1));
        }
    }

    // Different states give different Q values.
    size_t differingStates = 0;
    for (state_t state = 1; state < NUMBER_OF_STATES; ++state)
    {
        for (action_t action = 0; action < NUMBER_OF_ACTIONS; ++action)
        {
            if (rows[state][action] != rows[0][action])
            {
                ++differingStates;
                break;
            }
        }
    }
    BOOST_TEST(differingStates == static_cast<size_t>(NUMBER_OF_STATES - 1));
}

#include "qlearn_correctness_tests.hpp"
#include "deepqlearn_tests.hpp"

BOOST_AUTO_TEST_SUITE_END()

