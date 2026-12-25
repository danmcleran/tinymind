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

#include <cstdint>

#include "include/tinymind_traits.hpp"
#include "qformat.hpp"

namespace tinymind {
    namespace detail
    {
        // Differences, squares and their sums for values anywhere in a
        // fixed-point format. Two values can be further apart than their
        // format can express (100 and -100 in Q8.8, or any smaller value
        // minus a larger one in an unsigned format), and a sum of squares
        // leaves a narrow format much sooner: in Q8.8 one difference of 11.4
        // is enough. QValue wraps by default and no sanitizer reports it.
        // Here a difference is an unsigned magnitude, which always fits the
        // word, and squares are summed in a wider integer. Where everything
        // fits the format, the results are those of QValue's own operators.
        template<typename ValueType>
        struct WideArithmetic
        {
            typedef typename ValueType::FullWidthFieldType WordType;
            typedef typename ValueType::MultiplicationResultFullWidthValueType ProductValueType;
            typedef typename UnsignedCounterpart<ProductValueType>::Type ProductType;

            // At least 64 bits, so that no sum over values of up to 32 bits
            // gets near the limit. A sum beyond it stays at the limit.
            typedef decltype(static_cast<ProductType>(0) + static_cast<uint64_t>(0)) SumType;

            // |a - b| in raw units.
            static WordType magnitude(ValueType const& a, ValueType const& b)
            {
                const WordType left = static_cast<WordType>(a.getValue());
                const WordType right = static_cast<WordType>(b.getValue());

                return static_cast<WordType>((a.getValue() > b.getValue()) ? (left - right) : (right - left));
            }

            // sum + term, or the largest sum if that does not fit.
            static SumType add(const SumType sum, const SumType term)
            {
                const SumType largest = static_cast<SumType>(~static_cast<SumType>(0));

                return (term > static_cast<SumType>(largest - sum)) ? largest : static_cast<SumType>(sum + term);
            }

            // left * right in raw units, rounded by the format's own policy.
            // The product must fit ProductType. That type is always twice as
            // wide as the word, so any two words qualify: QValue refuses
            // formats for which the compiler has no such type.
            static SumType multiply(const ProductType left, const ProductType right)
            {
                const ProductType largest = static_cast<ProductType>(~static_cast<ProductType>(0));
                const ProductType product = static_cast<ProductType>(left * right);
                if (product > (largest >> 2))
                {
                    // Too large for the policy's signed type. This far out,
                    // the rounding of the last bit does not matter.
                    return static_cast<SumType>(product >> ValueType::NumberOfFractionalBits);
                }

                return static_cast<SumType>(ValueType::RoundingPolicy::round(static_cast<ProductValueType>(product)));
            }

            static SumType square(const WordType magnitude)
            {
                return multiply(static_cast<ProductType>(magnitude), static_cast<ProductType>(magnitude));
            }

            // The sum as a ValueType, or the format's largest value.
            static ValueType narrow(const SumType sum)
            {
                const SumType largest = static_cast<SumType>(ValueType::QFormatMaxValue());

                return ValueType(static_cast<WordType>((sum > largest) ? largest : sum));
            }
        };

        // a - b, or the nearest value the format has if that does not fit.
        // For an error that training follows: wrapped, it has the wrong sign,
        // and the weights move away from the target. Types other than QValue
        // subtract as usual.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct LimitedDifference
        {
            static ValueType of(ValueType const& a, ValueType const& b)
            {
                return a - b;
            }
        };

        template<typename ValueType>
        struct LimitedDifference<ValueType, true>
        {
            static ValueType of(ValueType const& a, ValueType const& b)
            {
                typedef typename ValueType::FullWidthValueType FullWidthValueType;

                ValueType difference;
                difference.setValue(MinMaxSaturatePolicy<FullWidthValueType>::saturate(
                    a.getValue(), b.getValue(), ValueType::QFormatMinValue(), ValueType::QFormatMaxValue(), SubtractionOp));

                return difference;
            }
        };

        // numerator / denominator for constants such as a percentage over 100.
        // Neither has to fit the format, as 100 does not in Q4.12; a quotient
        // that does not fit is the format's largest value.
        template<typename ValueType, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        struct ConstantRatio
        {
            static ValueType of(const unsigned numerator, const unsigned denominator)
            {
                typedef WideArithmetic<ValueType> Wide;
                typedef typename Wide::SumType SumType;

                return Wide::narrow(static_cast<SumType>((static_cast<SumType>(numerator) << ValueType::NumberOfFractionalBits)
                                                         / static_cast<SumType>(denominator)));
            }
        };

        template<typename ValueType>
        struct ConstantRatio<ValueType, true>
        {
            static ValueType of(const unsigned numerator, const unsigned denominator)
            {
                return static_cast<ValueType>(numerator) / static_cast<ValueType>(denominator);
            }
        };
    }
}
