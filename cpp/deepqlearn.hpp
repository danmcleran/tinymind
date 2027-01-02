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

#include "include/tinymind_platform.hpp"

#include <cstddef>
#include <cstdint>

#include "constants.hpp"
#include "neuralnet.hpp"
#include "widearithmetic.hpp"

namespace tinymind {
    /**
     * Deep Q-learning on observations: each state is an array of values, such
     * as sensor readings, rather than a number. QLearner (qlearn.hpp) is for
     * states that can be numbered.
     *
     *   typedef DeepQLearner<NetworkType, 500, 100> LearnerType;
     *   static LearnerType learner(discountFactor, 100);   // 100% exploration
     *
     *   action = learner.selectAction(observation);
     *   // act, then read the reward and the next observation
     *   learner.remember(observation, action, reward, nextObservation, episodeEnded);
     *   learner.train();
     *
     * remember() keeps the last ReplayCapacity transitions. train() draws one
     * of them at random and trains the network's output for its action toward
     *
     *   r                                          if it ended the episode
     *   r + gamma * Q_target(s', argmax_a Q(s', a))  otherwise (Double DQN)
     *
     * Q_target is a copy of the network, refreshed after every TargetPeriod
     * training steps and stored without anything that only training needs. Give
     * terminal = true only when the episode really ended. For one that was cut
     * short, by a limit on its steps for example, pass false: the state it
     * stopped in still has a future.
     *
     * NeuralNetworkType is a trainable feed-forward network with one input per
     * value of an observation and one output per action. Q values are sums of
     * rewards, so its output activation has to be linear or otherwise reach
     * them, and a fixed-point format has to hold them: rewards of up to R make
     * values of up to R / (1 - gamma). The learning rate, the optimizer and
     * the batch size are the network's own.
     *
     * The observations are stored twice per transition, as s and as s', so the
     * replay memory takes about 2 * ReplayCapacity * inputs * sizeof(value)
     * bytes. Nothing is allocated from the heap. An object this large belongs
     * in static storage, not on the stack of a small device.
     *
     * Random numbers come from a generator in the object. Call seed() for a
     * different sequence.
     */
    template<typename NeuralNetworkType, size_t ReplayCapacity, size_t TargetPeriod>
    class DeepQLearner
    {
    public:
        typedef typename NeuralNetworkType::NeuralNetworkValueType ValueType;
        typedef typename NeuralNetworkType::InferenceOnlyType TargetNetworkType;

        static const size_t ObservationSize = NeuralNetworkType::NumberOfInputLayerNeurons;
        static const size_t NumberOfActions = NeuralNetworkType::NumberOfOutputLayerNeurons;

        /**
         * discountFactor lies in [0, 1] and explorationPercent in [0, 100]. A
         * value outside its range is ignored, which leaves 0.
         */
        DeepQLearner(const ValueType& discountFactor, const unsigned explorationPercent)
            : mDiscountFactor(Constants<ValueType>::zero()), mNumberOfTransitions(0), mNextTransition(0),
              mStepsSinceTargetUpdate(0), mRandomBits(2463534242u), mExplorationPercent(0)
        {
            this->setDiscountFactor(discountFactor);
            this->setExplorationPercent(explorationPercent);
            this->updateTargetNetwork();
        }

        // The network that is being trained, to set its learning rate, or to
        // load and store its weights. After loading weights, call
        // updateTargetNetwork().
        NeuralNetworkType& getNeuralNetwork() { return this->mNeuralNetwork; }

        void updateTargetNetwork()
        {
            this->mTargetNetwork.setWeights(this->mNeuralNetwork);
            this->mStepsSinceTargetUpdate = 0;
        }

        ValueType getDiscountFactor() const { return this->mDiscountFactor; }

        void setDiscountFactor(const ValueType& discountFactor)
        {
            // Written so that a NaN is refused as well.
            if ((discountFactor >= Constants<ValueType>::zero()) && (discountFactor <= Constants<ValueType>::one()))
            {
                this->mDiscountFactor = discountFactor;
            }
        }

        unsigned getExplorationPercent() const { return this->mExplorationPercent; }

        // How often selectAction() picks an action at random.
        void setExplorationPercent(const unsigned explorationPercent)
        {
            if (explorationPercent <= 100u)
            {
                this->mExplorationPercent = explorationPercent;
            }
        }

        void seed(const uint32_t value)
        {
            // The generator would never leave 0.
            this->mRandomBits = (value == 0u) ? 2463534242u : value;
        }

        // Q(observation, action) for every action: NumberOfActions values.
        void getQValues(ValueType const* const observation, ValueType* const qValues)
        {
            this->mNeuralNetwork.feedForward(observation);
            this->mNeuralNetwork.getLearnedValues(qValues);
        }

        // The action with the largest Q value, the first one if several tie.
        size_t getBestAction(ValueType const* const observation)
        {
            ValueType qValues[NumberOfActions];

            this->getQValues(observation, qValues);

            return largestOf(qValues);
        }

        // The best action, or a random one in explorationPercent of the calls.
        size_t selectAction(ValueType const* const observation)
        {
            if (this->randomBelow(100u) < this->mExplorationPercent)
            {
                return this->randomBelow(static_cast<uint32_t>(NumberOfActions));
            }

            return this->getBestAction(observation);
        }

        /**
         * Store a transition, in place of the oldest one when the memory is
         * full. Returns false, and stores nothing, if there is no such action.
         */
        bool remember(ValueType const* const observation, const size_t action, const ValueType& reward,
                      ValueType const* const nextObservation, const bool terminal)
        {
            if (action >= NumberOfActions)
            {
                return false;
            }

            Transition& transition = this->mTransitions[this->mNextTransition];

            for (size_t i = 0; i < ObservationSize; ++i)
            {
                transition.observation[i] = observation[i];
                transition.nextObservation[i] = nextObservation[i];
            }

            transition.reward = reward;
            transition.action = static_cast<uint16_t>(action);
            transition.terminal = terminal;

            this->mNextTransition = (this->mNextTransition + 1u) % ReplayCapacity;
            if (this->mNumberOfTransitions < ReplayCapacity)
            {
                ++this->mNumberOfTransitions;
            }

            return true;
        }

        size_t getNumberOfTransitions() const { return this->mNumberOfTransitions; }

        void forgetTransitions()
        {
            this->mNumberOfTransitions = 0;
            this->mNextTransition = 0;
        }

        /**
         * Train on one stored transition, drawn at random. Returns false if
         * none is stored. Call it as often per action as there is time for.
         */
        bool train()
        {
            if (0u == this->mNumberOfTransitions)
            {
                return false;
            }

            const Transition& transition = this->mTransitions[this->randomBelow(static_cast<uint32_t>(this->mNumberOfTransitions))];
            ValueType qValues[NumberOfActions];
            ValueType target = transition.reward;

            if (!transition.terminal)
            {
                const size_t bestAction = this->getBestAction(transition.nextObservation);

                this->mTargetNetwork.feedForward(transition.nextObservation);
                this->mTargetNetwork.getLearnedValues(qValues);
                target = detail::RoundedOnce<ValueType>::sumWithProduct(transition.reward, this->mDiscountFactor, qValues[bestAction]);
            }

            // Only the action that was taken gets an error.
            this->getQValues(transition.observation, qValues);
            qValues[transition.action] = target;
            this->mNeuralNetwork.trainNetwork(qValues);

            ++this->mStepsSinceTargetUpdate;
            if (this->mStepsSinceTargetUpdate >= TargetPeriod)
            {
                this->updateTargetNetwork();
            }

            return true;
        }

    private:
        struct Transition
        {
            ValueType observation[ObservationSize];
            ValueType nextObservation[ObservationSize];
            ValueType reward;
            uint16_t action;
            bool terminal;
        };

        static size_t largestOf(ValueType const* const values)
        {
            size_t largest = 0;

            for (size_t i = 1; i < NumberOfActions; ++i)
            {
                if (values[i] > values[largest])
                {
                    largest = i;
                }
            }

            return largest;
        }

        // Uniform over 0 to limit - 1, from the upper bits of a xorshift32.
        uint32_t randomBelow(const uint32_t limit)
        {
            this->mRandomBits ^= this->mRandomBits << 13;
            this->mRandomBits ^= this->mRandomBits >> 17;
            this->mRandomBits ^= this->mRandomBits << 5;

            return static_cast<uint32_t>((static_cast<uint64_t>(this->mRandomBits) * limit) >> 32);
        }

        NeuralNetworkType mNeuralNetwork;
        TargetNetworkType mTargetNetwork;
        Transition mTransitions[ReplayCapacity];
        ValueType mDiscountFactor;
        size_t mNumberOfTransitions;
        size_t mNextTransition;
        size_t mStepsSinceTargetUpdate;
        uint32_t mRandomBits;
        unsigned mExplorationPercent;

        static_assert(NeuralNetworkType::NeuralNetworkIsTrainable, "DeepQLearner trains its network, so the network needs IsTrainable = true.");
        static_assert(!NeuralNetworkType::NeuralNetworkHasRecurrentLayer, "DeepQLearner trains on single transitions in random order, which a recurrent network cannot learn from.");
        static_assert(NeuralNetworkType::NeuralNetworkOutputLayerConfiguration == FeedForwardOutputLayerConfiguration, "Q values are not probabilities, so the network cannot have a softmax output.");
        static_assert(ReplayCapacity > 0, "The replay memory must hold at least one transition.");
        static_assert(static_cast<uint64_t>(ReplayCapacity) <= 0xFFFFFFFFu, "The replay memory can hold at most 2^32 - 1 transitions.");
        static_assert(TargetPeriod > 0, "The target network must be updated after at least one training step.");
        static_assert(NumberOfActions > 1, "There must be at least two actions, one network output for each.");
        static_assert(NumberOfActions <= 65536u, "At most 65,536 actions.");
    };
}
