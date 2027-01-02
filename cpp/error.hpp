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

#pragma once
#include <cstddef>
#include <cstdint>

#include "lookupTable.hpp"
#include "log.hpp"
#include "lookupFunctions.hpp"
#include "constants.hpp"
#include "widearithmetic.hpp"

namespace tinymind {
    namespace detail
    {
        template<typename ValueType, unsigned NumberOfOutputNeurons, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct MeanSquaredError
        {
            static ValueType calculate(ValueType const* const targetValues, ValueType const* const outputValues)
            {
                ValueType error(0);

                for (uint32_t neuron = 0; neuron < NumberOfOutputNeurons; neuron++)
                {
                    const ValueType delta = (targetValues[neuron] - outputValues[neuron]);
                    const ValueType deltaSquared = (delta * delta);
                    error += deltaSquared;
                }

                if (NumberOfOutputNeurons > 1)
                {
                    error /= NumberOfOutputNeurons;
                }

                return error;
            }
        };

        // In fixed point the squares are summed in a wider integer. In the
        // format itself they wrapped, so a large error could come out as 0
        // and a training loop took the network for converged.
        template<typename ValueType, unsigned NumberOfOutputNeurons>
        struct MeanSquaredError<ValueType, NumberOfOutputNeurons, true>
        {
            static ValueType calculate(ValueType const* const targetValues, ValueType const* const outputValues)
            {
                typedef WideArithmetic<ValueType> Wide;

                typename Wide::SumType sum = 0;

                for (uint32_t neuron = 0; neuron < NumberOfOutputNeurons; neuron++)
                {
                    sum = Wide::add(sum, Wide::square(Wide::magnitude(targetValues[neuron], outputValues[neuron])));
                }

                if (NumberOfOutputNeurons > 1)
                {
                    sum /= NumberOfOutputNeurons;
                }

                return Wide::narrow(sum);
            }
        };
    }

    template<typename ValueType, unsigned NumberOfOutputNeurons>
    struct MeanSquaredErrorCalculator
    {
        /**
        * Mean-squared error. In fixed point an error that does not fit the
        * format comes out as the format's largest value.
        */
        static ValueType calculateError(ValueType const* const targetValues, ValueType const* const outputValues)
        {
            return detail::MeanSquaredError<ValueType, NumberOfOutputNeurons>::calculate(targetValues, outputValues);
        }
    };

    template<typename ValueType, unsigned NumberOfOutputNeurons>
    struct CrossEntropyLossCalculator
    {
        /**
         * Cross-entropy loss. log comes from LogLookup, which is accurate over
         * the whole positive range of the format; an output of 0 or below
         * takes minus the largest value of the format as its log. A loss that
         * does not fit comes out as the format's largest value.
         */
        static ValueType calculateError(ValueType const* const targetValues, ValueType const* const outputValues)
        {
            detail::ExactSum<ValueType> sum;

            for (uint32_t neuron = 0; neuron < NumberOfOutputNeurons; neuron++)
            {
                sum.add(targetValues[neuron], LogLookup<ValueType>::log(outputValues[neuron]));
            }

            return detail::LimitedDifference<ValueType>::of(Constants<ValueType>::zero(), sum.value());
        }
    };
}
