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

namespace tinymind {
    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
             template<typename, unsigned> class QValueRoundingPolicy,
             template<typename> class QValueSaturatePolicy>
    struct QValue;

    // Whether a type holds a whole number. A QValue holds those below 2 to the
    // number of its integer bits besides the sign: not even 1 in Q1.15, where
    // the bit pattern of 1.0 is -1.0.
    template<typename ValueType, unsigned WholeNumber>
    struct HoldsWholeNumber
    {
        static const bool result = true;
    };

    template<unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
             template<typename, unsigned> class QValueRoundingPolicy,
             template<typename> class QValueSaturatePolicy, unsigned WholeNumber>
    struct HoldsWholeNumber<QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy>, WholeNumber>
    {
        static const unsigned MagnitudeBits = NumFixedBits - ((QValueIsSigned && (NumFixedBits > 0u)) ? 1u : 0u);
        static const bool result = (MagnitudeBits >= 32u) || (WholeNumber < (1ULL << (MagnitudeBits & 31u)));
    };

    // Whether a type holds WholeNumber + Fraction LSBs, the two halves that the
    // constants of a training policy are given as. 200 in Q8.8 is -56, and
    // 300 of its 256ths are 44 of them.
    template<typename ValueType, int WholeNumber, unsigned long long Fraction>
    struct HoldsConstant
    {
        static const unsigned Bits = (ValueType::NumberOfFractionalBits < 64u) ? ValueType::NumberOfFractionalBits : 63u;
        static const bool result = (WholeNumber >= 0) && HoldsWholeNumber<ValueType, static_cast<unsigned>(WholeNumber)>::result &&
                                   ((ValueType::NumberOfFractionalBits >= 64u) || ((Fraction >> Bits) == 0ULL));
    };

    template<typename ValueType>
    struct Constants
    {
        // Refused when compiled for a type that cannot hold 1. The output of a
        // bias neuron, the limit of a learning rate and the derivatives of the
        // activation functions all need it.
        static ValueType one()
        {
            static_assert(HoldsWholeNumber<ValueType, 1u>::result, "This Q format cannot represent 1: it needs an integer bit besides the sign.");

            const ValueType result(1,0);

            return result;
        }

        static ValueType negativeOne()
        {
            const ValueType result(-1, 0);

            return result;
        }

        static ValueType zero()
        {
            const ValueType result(0);

            return result;
        }
    };
}
