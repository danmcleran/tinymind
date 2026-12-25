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

#include "include/tinymind_platform.hpp"

#include <cstddef>
#include <cstdint>

#include "include/tinymind_rounding.hpp"
#include "include/tinymind_traits.hpp"
#include "activationFunctions.hpp"
#include "widearithmetic.hpp"

namespace tinymind {
    namespace detail
    {
        // 1.0 and 0 in ValueType. A format without a 1.0, such as Q1.15, has
        // its largest value instead.
        template<typename ValueType, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        struct HeadUnit
        {
            static ValueType one()
            {
                return ConstantRatio<ValueType>::of(1u, 1u);
            }

            static ValueType zero()
            {
                return ValueType(0, 0);
            }
        };

        template<typename ValueType>
        struct HeadUnit<ValueType, true>
        {
            static ValueType one()
            {
                return static_cast<ValueType>(1);
            }

            static ValueType zero()
            {
                return static_cast<ValueType>(0);
            }
        };
    }

    /**
     * Loss policies for DenseHead. Each turns the head's logits and a target
     * into output deltas, following the library's convention delta = -dL/dz:
     * a parameter moves by +learningRate x delta x input. A policy that works
     * only up to some number of classes says so in a static constexpr size_t
     * MaximumNumberOfClasses, and a DenseHead with more does not compile when
     * it is trained.
     */

    /**
     * Softmax over the logits with cross-entropy loss, the usual classifier
     * head. delta = t - softmax(z). The largest logit is subtracted before
     * exp, so every exp argument is <= 0 and every exp lies in (0, 1]; a
     * fixed-point format does not overflow however large the logits grow.
     * In fixed point a class more than 6 behind the largest logit, beyond
     * the exp table, gets probability 0 (its true value is under 0.0025),
     * and so does one so far behind that the difference does not fit the
     * format.
     * The exps are summed in ValueType, so in fixed point the number of
     * classes must not exceed MaximumNumberOfClasses: 127 in Q8.8, 32,767 in
     * Q16.16. DenseHead checks this at compile time. In a direct call to
     * probabilities() or outputDeltas() with more, the sum stops where it
     * would leave the format: every probability is still in [0, 1], but they
     * add up to more than 1.
     * QValue types use the exp lookup table (define TINYMIND_USE_EXP_<I>_<F>
     * and link lookupTables.cpp); float and double need TINYMIND_ENABLE_FLOAT
     * and TINYMIND_ENABLE_STD.
     */
    template<typename ValueType>
    struct SoftmaxCrossEntropyHeadLoss
    {
        static constexpr size_t MaximumNumberOfClasses = SoftmaxActivationPolicy<ValueType>::MaximumNumberOfClasses;

        /**
         * @param count Number of classes. With more than
         *              MaximumNumberOfClasses the results do not add up to 1.
         */
        static void probabilities(ValueType const* const logits, ValueType* probabilities, const size_t count)
        {
            SoftmaxActivationPolicy<ValueType>::activationFunction(logits, probabilities, count);
        }

        static void outputDeltas(ValueType const* const logits, ValueType const* const targets, ValueType* deltas, const size_t count)
        {
            probabilities(logits, deltas, count);
            for (size_t k = 0; k < count; ++k)
            {
                deltas[k] = detail::LimitedDifference<ValueType>::of(targets[k], deltas[k]);
            }
        }
    };

    /**
     * Linear output with squared-error loss L = 0.5 x sum((t - z)^2), for a
     * regression head or a classifier that regresses a one-hot target.
     * delta = t - z, limited to the range of a fixed-point format. Arithmetic
     * only: no lookup table, no <cmath>.
     */
    template<typename ValueType>
    struct SquaredErrorHeadLoss
    {
        static void outputDeltas(ValueType const* const logits, ValueType const* const targets, ValueType* deltas, const size_t count)
        {
            for (size_t k = 0; k < count; ++k)
            {
                deltas[k] = detail::LimitedDifference<ValueType>::of(targets[k], logits[k]);
            }
        }
    };

    /**
     * A trainable dense layer to put on top of a frozen model: head-only
     * fine-tuning.
     *
     * The frozen model (an int8 pipeline, a QValue network, anything) turns a
     * sample into an embedding of NumberOfInputs values; this head maps the
     * embedding to NumberOfOutputs logits and learns on the device from
     * labelled samples. Nothing is backpropagated through the frozen model,
     * so training needs no stored activations and no gradients for it: the
     * training state is this layer's weights and one embedding. The update is
     * fused into the backward pass, so the head keeps no gradient buffer
     * either; its RAM is (NumberOfInputs + 1) x NumberOfOutputs values.
     *
     * Usage:
     *   DenseHead<QValue<16, 16, true>, 32, 6> head;
     *   head.loadWeights(shippedWeights, shippedBiases);  // or start from 0
     *   backbone(sample, embedding);
     *   head.trainClass(embedding, label, learningRate);   // on device
     *   const size_t predicted = head.predict(embedding);
     *
     * To undo an adaptation, reload the shipped weights with loadWeights():
     * keep them in flash rather than spend RAM on a copy.
     *
     * The SGD step is plain gradient descent: learningRate x (delta x input)
     * rounded to nearest by multiplyRoundNearest, as every trainable layer in
     * the library does (see tinymind_rounding.hpp). There is no momentum.
     * In fixed point nothing wraps, whatever the input and the weights: a
     * logit or an input delta is summed in a wider integer and then limited
     * to the format, and so are the steps and the weights. predict() compares
     * the sums before they are limited. A limited value is still not the true
     * one, so training works best well inside the format: z-scored inputs and
     * a Q16.16 head are the working recipe. Training with the
     * softmax loss needs NumberOfOutputs <= 127 in Q8.8 and <= 32,767 in
     * Q16.16, checked at compile time; a head that only predicts has no limit.
     *
     * backward() returns dL/d(embedding) x -1 (the same delta convention), for
     * a caller that also wants to adapt something in front of the head, such
     * as the biases of the frozen model's last layer.
     *
     * @tparam ValueType       QValue or float/double
     * @tparam NumberOfInputs  Size of the embedding
     * @tparam NumberOfOutputs Number of logits (classes)
     * @tparam LossPolicy      SoftmaxCrossEntropyHeadLoss (default) or SquaredErrorHeadLoss
     */
    template<
        typename ValueType,
        size_t NumberOfInputs,
        size_t NumberOfOutputs,
        typename LossPolicy = SoftmaxCrossEntropyHeadLoss<ValueType> >
    class DenseHead
    {
    public:
        static const size_t NumberOfWeights = NumberOfInputs * NumberOfOutputs;
        static const size_t NumberOfBiases = NumberOfOutputs;
        static const size_t NumberOfParameters = NumberOfWeights + NumberOfBiases;

        DenseHead()
        {
            clear();
        }

        /**
         * Set every weight and bias to 0. A zero head predicts class 0 for
         * every input until it is trained.
         */
        void clear()
        {
            for (size_t i = 0; i < NumberOfWeights; ++i)
            {
                mWeights[i] = detail::HeadUnit<ValueType>::zero();
            }
            for (size_t o = 0; o < NumberOfOutputs; ++o)
            {
                mBiases[o] = detail::HeadUnit<ValueType>::zero();
            }
        }

        template<typename RandomNumberGeneratorPolicy>
        void initializeWeights()
        {
            for (size_t i = 0; i < NumberOfWeights; ++i)
            {
                mWeights[i] = RandomNumberGeneratorPolicy::generateRandomWeight();
            }
            for (size_t o = 0; o < NumberOfOutputs; ++o)
            {
                mBiases[o] = detail::HeadUnit<ValueType>::zero();
            }
        }

        /**
         * Load every parameter, for example the shipped head from flash.
         * @param weights NumberOfOutputs x NumberOfInputs values, output-major:
         *                weights[o * NumberOfInputs + i] connects input i to output o
         * @param biases  NumberOfOutputs values
         */
        void loadWeights(ValueType const* const weights, ValueType const* const biases)
        {
            for (size_t i = 0; i < NumberOfWeights; ++i)
            {
                mWeights[i] = weights[i];
            }
            for (size_t o = 0; o < NumberOfOutputs; ++o)
            {
                mBiases[o] = biases[o];
            }
        }

        /**
         * logits[o] = bias[o] + sum_i weight[o][i] x input[i], or the nearest
         * value the format has.
         */
        void forward(ValueType const* const input, ValueType* logits) const
        {
            evaluate(input, logits);
        }

        /**
         * Index of the largest logit (the first one on a tie). Logits too
         * large for the format still compare correctly.
         */
        size_t predict(ValueType const* const input) const
        {
            return evaluate(input, nullptr);
        }

        /**
         * Output deltas (t - y under the loss policy) for logits from forward().
         */
        void outputDeltas(ValueType const* const logits, ValueType const* const targets, ValueType* deltas) const
        {
            static_assert(NumberOfOutputs <= detail::MaximumClasses<LossPolicy>::value,
                          "DenseHead: too many outputs for this loss in this ValueType. The softmax sums one value of up to 1 per class; use a type with more fixed bits.");
            LossPolicy::outputDeltas(logits, targets, deltas, NumberOfOutputs);
        }

        /**
         * inputDeltas[i] = sum_o weight[o][i] x outputDeltas[o], with the
         * weights as they are now. Call it before update() when a caller
         * adapts what lies in front of the head.
         */
        void backward(ValueType const* const outputDeltas, ValueType* inputDeltas) const
        {
            for (size_t i = 0; i < NumberOfInputs; ++i)
            {
                detail::LimitedDot<ValueType, NumberOfOutputs> sum(detail::HeadUnit<ValueType>::zero());
                for (size_t o = 0; o < NumberOfOutputs; ++o)
                {
                    sum.add(mWeights[o * NumberOfInputs + i], outputDeltas[o]);
                }
                inputDeltas[i] = sum.value();
            }
        }

        /**
         * One SGD step: weight[o][i] += learningRate x (delta[o] x input[i]),
         * bias[o] += learningRate x delta[o], each product with the learning
         * rate rounded to nearest.
         */
        void update(ValueType const* const outputDeltas, ValueType const* const input, const ValueType& learningRate)
        {
            for (size_t o = 0; o < NumberOfOutputs; ++o)
            {
                ValueType* const row = &mWeights[o * NumberOfInputs];
                const ValueType delta = outputDeltas[o];
                for (size_t i = 0; i < NumberOfInputs; ++i)
                {
                    row[i] = detail::LimitedStep<ValueType>::weight(row[i], learningRate, delta, input[i]);
                }
                mBiases[o] = detail::LimitedStep<ValueType>::bias(mBiases[o], learningRate, delta);
            }
        }

        /**
         * Forward, loss, optional backward and update on one sample.
         * @param inputDeltas If not null, receives backward() of this sample's
         *                    deltas, computed before the update.
         * @return The prediction made before the update, for running accuracy.
         */
        size_t train(ValueType const* const input, ValueType const* const targets, const ValueType& learningRate, ValueType* inputDeltas = nullptr)
        {
            ValueType logits[NumberOfOutputs];
            ValueType deltas[NumberOfOutputs];

            const size_t predicted = evaluate(input, &logits[0]);
            outputDeltas(&logits[0], targets, &deltas[0]);
            if (inputDeltas != nullptr)
            {
                backward(&deltas[0], inputDeltas);
            }
            update(&deltas[0], input, learningRate);

            return predicted;
        }

        /**
         * train() with a one-hot target for classIndex.
         */
        size_t trainClass(ValueType const* const input, const size_t classIndex, const ValueType& learningRate, ValueType* inputDeltas = nullptr)
        {
            ValueType targets[NumberOfOutputs];
            for (size_t o = 0; o < NumberOfOutputs; ++o)
            {
                targets[o] = (o == classIndex) ? detail::HeadUnit<ValueType>::one() : detail::HeadUnit<ValueType>::zero();
            }

            return train(input, &targets[0], learningRate, inputDeltas);
        }

        ValueType getWeight(const size_t output, const size_t input) const
        {
            return mWeights[output * NumberOfInputs + input];
        }

        void setWeight(const size_t output, const size_t input, const ValueType& value)
        {
            mWeights[output * NumberOfInputs + input] = value;
        }

        ValueType getBias(const size_t output) const
        {
            return mBiases[output];
        }

        void setBias(const size_t output, const ValueType& value)
        {
            mBiases[output] = value;
        }

    private:
        typedef detail::LimitedDot<ValueType, NumberOfInputs> LogitSum;

        // The index of the largest logit, and the logits if a caller wants them.
        size_t evaluate(ValueType const* const input, ValueType* logits) const
        {
            size_t best = 0;
            LogitSum largest(detail::HeadUnit<ValueType>::zero());
            for (size_t o = 0; o < NumberOfOutputs; ++o)
            {
                const LogitSum sum = sumForOutput(input, o);
                if ((o == 0) || (sum > largest))
                {
                    largest = sum;
                    best = o;
                }
                if (logits != nullptr)
                {
                    logits[o] = sum.value();
                }
            }

            return best;
        }

        LogitSum sumForOutput(ValueType const* const input, const size_t output) const
        {
            ValueType const* const row = &mWeights[output * NumberOfInputs];
            LogitSum sum(mBiases[output]);
            for (size_t i = 0; i < NumberOfInputs; ++i)
            {
                sum.add(row[i], input[i]);
            }

            return sum;
        }

        ValueType mWeights[NumberOfWeights];
        ValueType mBiases[NumberOfBiases];

        static_assert(NumberOfInputs > 0, "A head needs at least one input.");
        static_assert(NumberOfOutputs > 0, "A head needs at least one output.");
    };
}
