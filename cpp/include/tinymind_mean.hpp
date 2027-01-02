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

#include "tinymind_platform.hpp"
#include "tinymind_traits.hpp"

#include <cstddef>
#include <cstdint>

/**
 * Means of many values, for any value type.
 *
 * Summing QValues in their own format overflows long before the mean leaves
 * it: four values of 100.0 in Q8.8 sum to 400, past its 127.99 limit, and the
 * count is not a Q8.8 number either from 128 values up. MeanSum adds the raw
 * words in a wider integer and divides by the count there, so the mean is
 * exact but for the final truncation toward zero, which is what dividing two
 * QValues does. Where the old sum and count fitted the format the result is
 * the same bit for bit.
 *
 * A layer that averages must use this and not `sum += x; sum / n`. The
 * overflow wraps by QValue's own rules, so no sanitizer reports it.
 */
namespace tinymind {
    namespace detail {

        /** The integer a sum of words of WordBits bits is formed in. */
        template<typename ValueType, unsigned WordBits, bool Fits32>
        struct MeanSumType
        {
            typedef int64_t Type;
        };

        template<typename ValueType, unsigned WordBits>
        struct MeanSumType<ValueType, WordBits, true>
        {
            typedef int32_t Type;
        };

        template<typename ValueType>
        struct MeanSumType<ValueType, 64u, false>
        {
            typedef typename ValueType::DivisionResultFullWidthValueType Type;
        };

        /**
         * The sum of up to MaxCount values, and its quotient by a count.
         *
         * Integer sums hold any values: int32_t up to 32,768 words of 16
         * bits, int64_t up to 2^31 words of 32 bits, and twice the word for
         * 64-bit formats.
         */
        template<typename ValueType, size_t MaxCount, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        class MeanSum
        {
            static constexpr unsigned WordBits = static_cast<unsigned>(8u * sizeof(typename ValueType::FullWidthValueType));
            static constexpr bool Fits32 =
                (WordBits <= 16u) && (static_cast<uint64_t>(MaxCount) <= (static_cast<uint64_t>(1) << (31u - ((WordBits <= 16u) ? WordBits : 0u))));

            typedef typename MeanSumType<ValueType, WordBits, Fits32>::Type SumType;

        public:
            MeanSum() : mSum(0)
            {
            }

            void add(const ValueType& value)
            {
                mSum += static_cast<SumType>(value.getValue());
            }

            /**
             * sum / count, truncated toward zero, and limited to the format's
             * range. A mean of the values added never needs the limit; the
             * sum over a smaller count, as in an unbiased variance, can.
             */
            ValueType over(const size_t count) const
            {
                return limited(mSum / static_cast<SumType>(count));
            }

            /** sum / count, rounded to nearest and limited in the same way. */
            ValueType overNearest(const size_t count) const
            {
                const SumType half = static_cast<SumType>(count / 2u);
                const SumType shifted = (mSum < 0) ? static_cast<SumType>(mSum - half) : static_cast<SumType>(mSum + half);

                return limited(shifted / static_cast<SumType>(count));
            }

        private:
            static ValueType limited(const SumType quotient)
            {
                const SumType lowest = static_cast<SumType>(ValueType::QFormatMinValue());
                const SumType highest = static_cast<SumType>(ValueType::QFormatMaxValue());
                const SumType result = (quotient < lowest) ? lowest : ((quotient > highest) ? highest : quotient);
                return ValueType(static_cast<typename ValueType::FullWidthFieldType>(
                    static_cast<typename ValueType::FullWidthValueType>(result)));
            }

            static_assert(static_cast<uint64_t>(MaxCount) <= (static_cast<uint64_t>(1) << 31),
                          "MeanSum: too many values for the sum's integer type.");

            SumType mSum;
        };

        template<typename ValueType, size_t MaxCount>
        class MeanSum<ValueType, MaxCount, true>
        {
        public:
            MeanSum() : mSum(0)
            {
            }

            void add(const ValueType& value)
            {
                mSum += value;
            }

            ValueType over(const size_t count) const
            {
                return mSum / static_cast<ValueType>(count);
            }

            ValueType overNearest(const size_t count) const
            {
                return this->over(count);
            }

        private:
            ValueType mSum;
        };

        /** value / count: a mean's gradient for each of its count inputs. */
        template<typename ValueType>
        inline ValueType divideByCount(const ValueType& value, const size_t count)
        {
            MeanSum<ValueType, 1> sum;
            sum.add(value);
            return sum.over(count);
        }

        /** value / count, rounded to nearest. */
        template<typename ValueType>
        inline ValueType divideByCountNearest(const ValueType& value, const size_t count)
        {
            MeanSum<ValueType, 1> sum;
            sum.add(value);
            return sum.overNearest(count);
        }
    }
}
