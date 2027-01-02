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

#include "adam.hpp"
#include "constants.hpp"
#include "widearithmetic.hpp"

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include <cmath>
#endif

namespace tinymind {
    /**
     * RMSprop optimizer policy for use with BackPropagationParent.
     *
     * RMSprop maintains a per-parameter running average of squared gradients
     * (second moment) to normalize the learning rate. Unlike Adam, it does
     * not track the first moment (mean of gradients), making it lighter
     * weight while still providing adaptive per-parameter learning rates.
     *
     * RMSprop is often preferred over Adam for recurrent networks (LSTM, GRU)
     * where the simpler update rule can provide more stable training.
     *
     * The second moment reuses the existing mPreviousDeltaWeight storage in
     * TrainableConnection, so no additional per-connection memory is required.
     * The mDeltaWeight (first moment) storage is unused by RMSprop. Bias
     * connections are updated the same way, through updateBiasWeights().
     *
     * Each constant is an (IntegerPart, FractionalPart) pair for the
     * QValue(int, fraction) constructor; FractionalPart is a raw count of
     * LSBs in ValueType's own format. The defaults are computed for
     * ValueType's format, each rounded to it and kept inside (0, 1):
     *   decay = 0.9, epsilon = sqrt(100 * LSB), the default of AdamOptimizer
     * In Q16.16 that is decay = 58982/65536 and epsilon = 2560/65536
     * (0.039); in Q8.8, decay = 230/256 and epsilon = 160/256; in Q32.32,
     * epsilon is 1.5e-4. For floating-point, use RmsPropOptimizerFloat.
     *
     * Epsilon is not the floating-point textbook value (1e-8, which
     * RmsPropOptimizerFloat uses), because the second moment underflows in
     * fixed point: the squares of small gradients round to zero, and the
     * step lr * g / (sqrt(v) + epsilon) is then limited only by epsilon. With
     * epsilon at one LSB, a Q16.16 network with the default TruncatePolicy
     * did not learn: a 2-12-2 network stayed at a median accuracy of 52 to
     * 69 % on two tasks where this default reaches 93 to 97 % (10 seeds,
     * learning rates 0.003 to 0.03). Pass explicit constants to override, e.g.
     * RmsPropOptimizer<Q, 0, QFractionLsbs<Q, 9, 10>::value, 0, QAdamEpsilonLsbs<Q, 10>::value>.
     *
     * Update rule:
     *   v = decay * v + (1 - decay) * gradient^2
     *   weight += lr * gradient / (sqrt(v) + epsilon)
     */
    template<typename ValueType,
             int DecayInt = 0, unsigned long long DecayFrac = QFractionLsbs<ValueType, 9, 10>::value,
             int EpsilonInt = 0, unsigned long long EpsilonFrac = QAdamEpsilonLsbs<ValueType, 100>::value>
    struct RmsPropOptimizer
    {
        // Reuse the Adam dispatch path in BackPropagationParent.
        // The AdamTag code path simply delegates to the optimizer's
        // updateWeights/updateBiasWeights methods, which works for any
        // adaptive optimizer.
        static const bool IsAdam = true;

        static_assert(HoldsConstant<ValueType, DecayInt, DecayFrac>::result && HoldsConstant<ValueType, EpsilonInt, EpsilonFrac>::result,
                      "RMSprop: this Q format cannot represent the decay or epsilon, or one is negative.");

        RmsPropOptimizer() : mTimestep(0)
        {
        }

        void initialize()
        {
            mTimestep = 0;
        }

        void step()
        {
            ++mTimestep;
        }

        size_t getTimestep() const
        {
            return mTimestep;
        }

        static ValueType decay()
        {
            const ValueType value(static_cast<typename ValueType::FixedPartFieldType>(DecayInt), static_cast<typename ValueType::FractionalPartFieldType>(DecayFrac));
            return value;
        }

        static ValueType epsilon()
        {
            const ValueType value(static_cast<typename ValueType::FixedPartFieldType>(EpsilonInt), static_cast<typename ValueType::FractionalPartFieldType>(EpsilonFrac));
            return value;
        }

        template<typename LayerType, typename PreviousLayerType>
        void updateWeights(PreviousLayerType& previousLayer, const size_t neuron, const size_t conn, const ValueType& gradient, const ValueType& learningRate)
        {
            ValueType v = previousLayer.getSecondMomentForNeuronAndConnection(neuron, conn);
            const ValueType update = computeUpdate(v, gradient, learningRate);
            previousLayer.setSecondMomentForNeuronAndConnection(neuron, conn, v);

            const ValueType currentWeight = previousLayer.getWeightForNeuronAndConnection(neuron, conn);
            previousLayer.setWeightForNeuronAndConnection(neuron, conn, detail::LimitedAddition<ValueType>::of(currentWeight, update));
        }

        template<typename LayerType, typename PreviousLayerType>
        void updateBiasWeights(PreviousLayerType& previousLayer, const size_t conn, const ValueType& gradient, const ValueType& learningRate)
        {
            ValueType v = previousLayer.getBiasNeuronSecondMomentForConnection(conn);
            const ValueType update = computeUpdate(v, gradient, learningRate);
            previousLayer.setBiasNeuronSecondMomentForConnection(conn, v);

            const ValueType currentWeight = previousLayer.getBiasNeuronWeightForConnection(conn);
            previousLayer.setBiasNeuronWeightForConnection(conn, detail::LimitedAddition<ValueType>::of(currentWeight, update));
        }

    private:
        // Updates v in place and returns lr * gradient / (sqrt(v) + epsilon).
        static ValueType computeUpdate(ValueType& v, const ValueType& rawGradient, const ValueType& learningRate)
        {
            const ValueType one = Constants<ValueType>::one();
            const ValueType gradient = detail::SquareFits<ValueType>::limit(rawGradient);

            typedef detail::RoundedOnce<ValueType> Rounded;

            // Rounded as in AdamOptimizer::computeUpdate.
            v = Rounded::blend(v, Rounded::sumWithProduct(ValueType(), gradient, gradient), static_cast<ValueType>(one - decay()));

            const ValueType sqrtV = SquareRootApproximation<ValueType>::sqrt(v);
            return Rounded::productOver(learningRate, gradient, static_cast<ValueType>(sqrtV + epsilon()));
        }

        size_t mTimestep;
    };

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
    /**
     * Floating-point RMSprop optimizer with standard hyperparameters
     * (decay = 0.9, epsilon = 1e-8). Uses double-precision constants
     * directly instead of QValue constructors. Requires TINYMIND_ENABLE_STD
     * because std::sqrt is needed for the second-moment normalization.
     */
    template<typename ValueType>
    struct RmsPropOptimizerFloat
    {
        static const bool IsAdam = true;

        RmsPropOptimizerFloat() : mTimestep(0), mDecay(0.9), mEpsilon(1e-8)
        {
        }

        void initialize()
        {
            mTimestep = 0;
        }

        void step()
        {
            ++mTimestep;
        }

        size_t getTimestep() const
        {
            return mTimestep;
        }

        template<typename LayerType, typename PreviousLayerType>
        void updateWeights(PreviousLayerType& previousLayer, const size_t neuron, const size_t conn, const ValueType& gradient, const ValueType& learningRate)
        {
            ValueType v = previousLayer.getSecondMomentForNeuronAndConnection(neuron, conn);
            const ValueType update = this->computeUpdate(v, gradient, learningRate);
            previousLayer.setSecondMomentForNeuronAndConnection(neuron, conn, v);

            const ValueType currentWeight = previousLayer.getWeightForNeuronAndConnection(neuron, conn);
            previousLayer.setWeightForNeuronAndConnection(neuron, conn, detail::LimitedAddition<ValueType>::of(currentWeight, update));
        }

        template<typename LayerType, typename PreviousLayerType>
        void updateBiasWeights(PreviousLayerType& previousLayer, const size_t conn, const ValueType& gradient, const ValueType& learningRate)
        {
            ValueType v = previousLayer.getBiasNeuronSecondMomentForConnection(conn);
            const ValueType update = this->computeUpdate(v, gradient, learningRate);
            previousLayer.setBiasNeuronSecondMomentForConnection(conn, v);

            const ValueType currentWeight = previousLayer.getBiasNeuronWeightForConnection(conn);
            previousLayer.setBiasNeuronWeightForConnection(conn, detail::LimitedAddition<ValueType>::of(currentWeight, update));
        }

    private:
        ValueType computeUpdate(ValueType& v, const ValueType& gradient, const ValueType& learningRate) const
        {
            v = static_cast<ValueType>(mDecay) * v + static_cast<ValueType>(1.0 - mDecay) * gradient * gradient;

            const ValueType sqrtV = static_cast<ValueType>(std::sqrt(static_cast<double>(v)));
            return learningRate * gradient / (sqrtV + static_cast<ValueType>(mEpsilon));
        }

        size_t mTimestep;
        double mDecay;
        double mEpsilon;
    };
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

}
