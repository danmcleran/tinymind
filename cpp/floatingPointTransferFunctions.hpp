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

#include "activationFunctions.hpp"
#include "constants.hpp"
#include "zeroTolerance.hpp"

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include <cmath>

/**
 * What a float or double network needs: the constants, the activation policies
 * and the zero tolerance for both types, and FloatingPointTransferFunctions,
 * the counterpart of FixedPointTransferFunctions.
 *
 * Needs TINYMIND_ENABLE_FLOAT and TINYMIND_ENABLE_STD. Nothing in the library
 * includes this header, so a program that specializes Constants<double> or
 * TanhActivationPolicy<double> itself keeps working; such a program must not
 * include it.
 */
namespace tinymind {
    namespace detail
    {
        template<typename ValueType>
        struct FloatConstants
        {
            static ValueType one() { return static_cast<ValueType>(1); }
            static ValueType negativeOne() { return static_cast<ValueType>(-1); }
            static ValueType zero() { return static_cast<ValueType>(0); }
        };

        // The derivatives take the activation's output, as the fixed-point
        // policies do.
        template<typename ValueType>
        struct FloatTanh
        {
            static ValueType activationFunction(const ValueType& value) { return std::tanh(value); }
            static ValueType activationFunctionDerivative(const ValueType& value) { return static_cast<ValueType>(1) - (value * value); }
        };

        template<typename ValueType>
        struct FloatSigmoid
        {
            static ValueType activationFunction(const ValueType& value)
            {
                return static_cast<ValueType>(1) / (static_cast<ValueType>(1) + std::exp(-value));
            }

            static ValueType activationFunctionDerivative(const ValueType& value) { return value * (static_cast<ValueType>(1) - value); }
        };

        template<typename ValueType>
        struct FloatZeroTolerance
        {
            static bool isWithinZeroTolerance(const ValueType& value)
            {
                return (value < static_cast<ValueType>(0.0001)) && (value > static_cast<ValueType>(-0.0001));
            }
        };
    }

    template<>
    struct Constants<float> : public detail::FloatConstants<float>
    {
    };

    template<>
    struct Constants<double> : public detail::FloatConstants<double>
    {
    };

    template<>
    struct TanhActivationPolicy<float> : public detail::FloatTanh<float>
    {
    };

    template<>
    struct TanhActivationPolicy<double> : public detail::FloatTanh<double>
    {
    };

    template<>
    struct SigmoidActivationPolicy<float> : public detail::FloatSigmoid<float>
    {
    };

    template<>
    struct SigmoidActivationPolicy<double> : public detail::FloatSigmoid<double>
    {
    };

    template<>
    struct ZeroToleranceCalculator<float> : public detail::FloatZeroTolerance<float>
    {
    };

    template<>
    struct ZeroToleranceCalculator<double> : public detail::FloatZeroTolerance<double>
    {
    };

    /**
     * The transfer functions of a float or double network.
     *
     * The policies are templates over the value type: a weight generator
     * (UniformRandomWeights in random.hpp, or your own), and the activation of
     * the hidden and of the output neurons. To change a rate or add a training
     * policy, derive from this and hide the member:
     *
     *   struct MyTransferFunctions : public tinymind::FloatingPointTransferFunctions<...>
     *   {
     *       static double initialLearningRate() { return 0.01; }
     *       typedef tinymind::AdamOptimizerFloat<double> OptimizerPolicyType;
     *   };
     */
    template<
            typename ValueType,
            template<typename> class TransferFunctionRandomNumberGeneratorPolicy,
            template<typename> class TransferFunctionHiddenNeuronActivationPolicy,
            template<typename> class TransferFunctionOutputNeuronActivationPolicy,
            unsigned NumberOfOutputNeurons = 1,
            template<typename> class TransferFunctionZeroTolerancePolicy = ZeroToleranceCalculator>
    struct FloatingPointTransferFunctions
    {
        typedef ValueType TransferFunctionsValueType;
        typedef TransferFunctionRandomNumberGeneratorPolicy<ValueType>  RandomNumberGeneratorPolicy;
        typedef TransferFunctionHiddenNeuronActivationPolicy<ValueType> HiddenNeuronActivationPolicy;
        typedef TransferFunctionOutputNeuronActivationPolicy<ValueType> OutputNeuronActivationPolicy;
        typedef TransferFunctionZeroTolerancePolicy<ValueType>          ZeroToleranceCalculatorPolicy;

        static const unsigned NumberOfTransferFunctionsOutputNeurons = NumberOfOutputNeurons;

        // Mean of the squared output errors.
        static ValueType calculateError(ValueType const* const targetValues, ValueType const* const outputValues)
        {
            ValueType error(0);

            for (unsigned neuron = 0; neuron < NumberOfOutputNeurons; ++neuron)
            {
                const ValueType delta = targetValues[neuron] - outputValues[neuron];
                error += (delta * delta);
            }

            return error / static_cast<ValueType>(NumberOfOutputNeurons);
        }

        static ValueType calculateOutputGradient(const ValueType& targetValue, const ValueType& outputValue)
        {
            return (targetValue - outputValue) * OutputNeuronActivationPolicy::activationFunctionDerivative(outputValue);
        }

        static ValueType generateRandomWeight()
        {
            return RandomNumberGeneratorPolicy::generateRandomWeight();
        }

        static ValueType hiddenNeuronActivationFunction(const ValueType& value)
        {
            return HiddenNeuronActivationPolicy::activationFunction(value);
        }

        static ValueType hiddenNeuronActivationFunctionDerivative(const ValueType& value)
        {
            return HiddenNeuronActivationPolicy::activationFunctionDerivative(value);
        }

        static ValueType outputNeuronActivationFunction(const ValueType& value)
        {
            return OutputNeuronActivationPolicy::activationFunction(value);
        }

        static ValueType outputNeuronActivationFunctionDerivative(const ValueType& value)
        {
            return OutputNeuronActivationPolicy::activationFunctionDerivative(value);
        }

        static ValueType initialAccelerationRate() { return static_cast<ValueType>(0.0625); }
        static ValueType initialBiasOutputValue() { return static_cast<ValueType>(1); }
        static ValueType initialDeltaWeight() { return static_cast<ValueType>(0); }
        static ValueType initialGradientValue() { return static_cast<ValueType>(0); }
        static ValueType initialLearningRate() { return static_cast<ValueType>(0.15); }
        static ValueType initialMomentumRate() { return static_cast<ValueType>(0.5); }
        static ValueType initialOutputValue() { return static_cast<ValueType>(0); }

        static bool isWithinZeroTolerance(const ValueType& value)
        {
            return ZeroToleranceCalculatorPolicy::isWithinZeroTolerance(value);
        }

        static ValueType negate(const ValueType& value) { return -value; }
        static ValueType noOpDeltaWeight() { return static_cast<ValueType>(1); }
        static ValueType noOpWeight() { return static_cast<ValueType>(1); }
    };
}

#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
