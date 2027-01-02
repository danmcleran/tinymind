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

#include "constants.hpp"
#include "qformat.hpp"

namespace tinymind {
    namespace detail
    {
        // 2^-Exponent in a Q format, or 0 if the format has no such value.
        template<typename ValueType, unsigned Exponent>
        struct NegativePowerOfTwo
        {
            static const bool IsHeld = (ValueType::NumberOfFractionalBits >= Exponent);

            static ValueType value()
            {
                typedef typename ValueType::FullWidthValueType WordType;

                // Two shifts, since the second one is never executed with a
                // count that is out of range.
                return ValueType::fromRaw(IsHeld ? static_cast<WordType>(static_cast<WordType>(1) << (IsHeld ? (ValueType::NumberOfFractionalBits - Exponent) : 0u))
                                                 : static_cast<WordType>(0));
            }
        };
    }

    /**
     * Starting values for a network in a Q format: a learning rate of 1/4, a
     * momentum rate of 1/2 and an acceleration rate of 1/16, or of 0 in a
     * format with fewer than 4 fractional bits. For float and double, see
     * FloatingPointTransferFunctions (floatingPointTransferFunctions.hpp).
     */
    template<typename ValueType>
    struct DefaultNetworkInitializer
    {
        static_assert(IsQValue<ValueType>::value,
                      "DefaultNetworkInitializer is for Q formats. For a float or double network, use FloatingPointTransferFunctions (floatingPointTransferFunctions.hpp) instead of FixedPointTransferFunctions.");

        static ValueType initialAccelerationRate()
        {
            return detail::NegativePowerOfTwo<ValueType, 4u>::value();
        }

        static ValueType initialBiasOutputValue()
        {
            return Constants<ValueType>::one();
        }

        static ValueType initialDeltaWeight()
        {
            return Constants<ValueType>::zero();
        }

        static ValueType initialGradientValue()
        {
            return Constants<ValueType>::zero();
        }

        static ValueType initialLearningRate()
        {
            static_assert(detail::NegativePowerOfTwo<ValueType, 2u>::IsHeld, "This Q format has no 1/4, the default learning rate. Derive from DefaultNetworkInitializer and give initialLearningRate() another value.");

            return detail::NegativePowerOfTwo<ValueType, 2u>::value();
        }

        static ValueType initialMomentumRate()
        {
            static_assert(detail::NegativePowerOfTwo<ValueType, 1u>::IsHeld, "This Q format has no 1/2, the default momentum rate. Derive from DefaultNetworkInitializer and give initialMomentumRate() another value.");

            return detail::NegativePowerOfTwo<ValueType, 1u>::value();
        }

        static ValueType initialOutputValue()
        {
            return Constants<ValueType>::zero();
        }

        static ValueType noOpDeltaWeight()
        {
            return Constants<ValueType>::one();
        }

        static ValueType noOpWeight()
        {
            return Constants<ValueType>::one();
        }
    };
}
