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

        // A raw value in a wider type as a ValueType, or the nearest value the
        // format has if it does not fit. Where the format fills its word, a
        // value fits if it survives the trip through the word, which costs a
        // 32-bit processor one comparison instead of four.
        template<typename ValueType>
        struct LimitToFormat
        {
            typedef typename ValueType::FullWidthValueType WordType;
            static constexpr bool FillsWord = (ValueType::NumberOfFixedBits + ValueType::NumberOfFractionalBits) == (8u * sizeof(WordType));

            template<typename WideType>
            static WordType raw(const WideType value)
            {
                if (FillsWord && (static_cast<WideType>(static_cast<WordType>(value)) == value))
                {
                    return static_cast<WordType>(value);
                }

                const WideType smallest = static_cast<WideType>(ValueType::QFormatMinValue());
                const WideType largest = static_cast<WideType>(ValueType::QFormatMaxValue());

                return static_cast<WordType>((value < smallest) ? smallest : ((value > largest) ? largest : value));
            }

            template<typename WideType>
            static ValueType of(const WideType value)
            {
                ValueType result;
                result.setValue(raw(value));

                return result;
            }
        };

        // One SGD step for a weight or a bias. The products are rounded as the
        // library's other SGD steps are. In fixed point, delta * input and the
        // new weight stop at the ends of the format instead of wrapping, which
        // would turn a large weight into one of the opposite sign. Types other
        // than QValue compute as usual.
        template<typename ValueType>
        struct LimitedStep
        {
            // weight + rate * (delta * input)
            static ValueType weight(ValueType const& weight, ValueType const& rate, ValueType const& delta, ValueType const& input)
            {
                return weight + multiplyRoundNearest(rate, static_cast<ValueType>(delta * input));
            }

            // bias + rate * delta
            static ValueType bias(ValueType const& bias, ValueType const& rate, ValueType const& delta)
            {
                return bias + multiplyRoundNearest(rate, delta);
            }
        };

        template<unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
            template<typename, unsigned> class QValueRoundingPolicy,
            template<typename> class QValueSaturatePolicy>
        struct LimitedStep<QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> >
        {
            typedef QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> ValueType;
            typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;

            static ValueType weight(ValueType const& weight, ValueType const& rate, ValueType const& delta, ValueType const& input)
            {
                const ProductType product = static_cast<ProductType>(static_cast<ProductType>(delta.getValue()) * static_cast<ProductType>(input.getValue()));

                return step(weight, rate, LimitToFormat<ValueType>::raw(ValueType::RoundingPolicy::round(product)));
            }

            static ValueType bias(ValueType const& bias, ValueType const& rate, ValueType const& delta)
            {
                return step(bias, rate, delta.getValue());
            }

        private:
            // The product of two values of the format fits ProductType, and so
            // does the sum of the shifted product and one more value.
            static ValueType step(ValueType const& parameter, ValueType const& rate, const typename ValueType::FullWidthValueType gradient)
            {
                const ProductType product = static_cast<ProductType>(static_cast<ProductType>(rate.getValue()) * static_cast<ProductType>(gradient));
                const ProductType change = ShiftNearest<ProductType, NumFractionalBits, QValueIsSigned>::shift(product);

                return LimitToFormat<ValueType>::of(static_cast<ProductType>(static_cast<ProductType>(parameter.getValue()) + change));
            }
        };

        // Products and quotients of three values, and the average of two, each
        // rounded to nearest (ties away from zero) once, at the end, and
        // limited to the format. QValue's own operators round after each
        // step: the default TruncatePolicy then turns a small negative result
        // into a full -1 LSB and a small positive one into 0, and a product
        // of two small factors is 0 before the third is applied.
        // Types other than QValue compute as usual.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct RoundedOnce
        {
            static ValueType product(ValueType const& a, ValueType const& b, ValueType const& c)
            {
                return a * b * c;
            }

            static ValueType productOver(ValueType const& a, ValueType const& b, ValueType const& divisor)
            {
                return a * b / divisor;
            }

            static ValueType sumWithProduct(ValueType const& start, ValueType const& a, ValueType const& b)
            {
                return start + (a * b);
            }

            static ValueType blend(ValueType const& from, ValueType const& to, ValueType const& rate)
            {
                return ((static_cast<ValueType>(1) - rate) * from) + (rate * to);
            }
        };

        template<typename ValueType>
        struct RoundedOnce<ValueType, true>
        {
            typedef typename ValueType::FullWidthFieldType WordType;
            typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;
            typedef typename UnsignedCounterpart<ProductType>::Type MagnitudeType;
            static constexpr unsigned FractionalBits = ValueType::NumberOfFractionalBits;

            // a * b * c
            static ValueType product(ValueType const& a, ValueType const& b, ValueType const& c)
            {
                const MagnitudeType first = static_cast<MagnitudeType>(magnitude(a) * magnitude(b));
                const MagnitudeType factor = magnitude(c);
                const MagnitudeType whole = static_cast<MagnitudeType>(first >> FractionalBits);
                const MagnitudeType rest = static_cast<MagnitudeType>(first & static_cast<MagnitudeType>(one() - 1u));
                const bool negative = isNegative(a) != (isNegative(b) != isNegative(c));

                // a * b is split at the binary point, because the product of
                // three words does not fit. Each part times c does, unless
                // the result is far outside the format.
                if ((factor > one()) && (whole > static_cast<MagnitudeType>(largestProduct() / factor)))
                {
                    return withSign(largestProduct(), negative);
                }

                const MagnitudeType sum = static_cast<MagnitudeType>(static_cast<MagnitudeType>(whole * factor) + static_cast<MagnitudeType>(static_cast<MagnitudeType>(rest * factor) >> FractionalBits));

                return withSign(static_cast<MagnitudeType>(static_cast<MagnitudeType>(sum + half()) >> FractionalBits), negative);
            }

            // a * b / divisor, where a divisor of 0 or less gives the end of
            // the format that a very small positive divisor would.
            static ValueType productOver(ValueType const& a, ValueType const& b, ValueType const& divisor)
            {
                const MagnitudeType numerator = static_cast<MagnitudeType>(magnitude(a) * magnitude(b));
                const MagnitudeType denominator = magnitude(divisor);
                const bool negative = isNegative(a) != isNegative(b);

                if (numerator == static_cast<MagnitudeType>(0))
                {
                    return ValueType();
                }
                if (isNegative(divisor) || (denominator == static_cast<MagnitudeType>(0)))
                {
                    return withSign(largestProduct(), negative);
                }

                return withSign(static_cast<MagnitudeType>(static_cast<MagnitudeType>(numerator + static_cast<MagnitudeType>(denominator >> 1)) / denominator), negative);
            }

            // start + a * b
            static ValueType sumWithProduct(ValueType const& start, ValueType const& a, ValueType const& b)
            {
                const ProductType change = ShiftNearest<ProductType, FractionalBits, ValueType::IsSigned>::shift(
                    static_cast<ProductType>(static_cast<ProductType>(a.getValue()) * static_cast<ProductType>(b.getValue())));

                return LimitToFormat<ValueType>::of(static_cast<ProductType>(static_cast<ProductType>(start.getValue()) + change));
            }

            // from + rate * (to - from) for a rate from 0 to 1; a rate outside
            // that range counts as its nearer end. Written as an average, so
            // the difference, which may not fit the format, is never formed.
            static ValueType blend(ValueType const& from, ValueType const& to, ValueType const& rate)
            {
                const ProductType scale = static_cast<ProductType>(one());
                const ProductType raw = static_cast<ProductType>(rate.getValue());
                const ProductType weight = isNegative(rate) ? static_cast<ProductType>(0) : ((raw > scale) ? scale : raw);
                const ProductType sum = static_cast<ProductType>(static_cast<ProductType>(static_cast<ProductType>(scale - weight) * static_cast<ProductType>(from.getValue())) +
                                                                 static_cast<ProductType>(weight * static_cast<ProductType>(to.getValue())));

                return LimitToFormat<ValueType>::of(ShiftNearest<ProductType, FractionalBits, ValueType::IsSigned>::shift(sum));
            }

        private:
            static MagnitudeType one()
            {
                return static_cast<MagnitudeType>(static_cast<MagnitudeType>(1) << FractionalBits);
            }

            static MagnitudeType half()
            {
                return static_cast<MagnitudeType>(one() >> 1);
            }

            // Far above every format's range, with room for the sums above.
            static MagnitudeType largestProduct()
            {
                return static_cast<MagnitudeType>(static_cast<MagnitudeType>(~static_cast<MagnitudeType>(0)) >> 2);
            }

            static bool isNegative(ValueType const& value)
            {
                return value.getValue() < static_cast<typename ValueType::FullWidthValueType>(0);
            }

            static MagnitudeType magnitude(ValueType const& value)
            {
                const WordType word = static_cast<WordType>(value.getValue());

                return static_cast<MagnitudeType>(isNegative(value) ? static_cast<WordType>(static_cast<WordType>(0) - word) : word);
            }

            static ValueType withSign(const MagnitudeType size, const bool negative)
            {
                const MagnitudeType limit = static_cast<MagnitudeType>(negative ? (static_cast<MagnitudeType>(static_cast<WordType>(static_cast<WordType>(0) - static_cast<WordType>(ValueType::QFormatMinValue()))))
                                                                                : static_cast<MagnitudeType>(static_cast<WordType>(ValueType::QFormatMaxValue())));
                const WordType word = static_cast<WordType>((size > limit) ? limit : size);

                return ValueType(negative ? static_cast<WordType>(static_cast<WordType>(0) - word) : word);
            }
        };

        // start + a[0] * b[0] + a[1] * b[1] + ... for up to Count products,
        // each rounded as ValueType's operator* rounds it. In fixed point the
        // sum is exact in a wider integer, and value() limits it to the format
        // at the end, so neither a product nor a partial sum has to fit. Types
        // other than QValue add up in their own type.
        template<typename ValueType, size_t Count, bool IsFixedPoint = IsQValue<ValueType>::value>
        class LimitedDot
        {
        public:
            explicit LimitedDot(ValueType const& start) : mSum(start)
            {
            }

            void add(ValueType const& a, ValueType const& b)
            {
                mSum += a * b;
            }

            void add(ValueType const& a)
            {
                mSum += a;
            }

            ValueType value() const
            {
                return mSum;
            }

            bool isZero() const
            {
                return mSum == static_cast<ValueType>(0);
            }

            ValueType dividedBy(LimitedDot const& divisor) const
            {
                return mSum / divisor.mSum;
            }

            bool operator>(LimitedDot const& other) const
            {
                return mSum > other.mSum;
            }

        private:
            ValueType mSum;
        };

        // sum + term where the number of terms guarantees that it fits.
        template<typename SumType, bool AlwaysFits>
        struct DotAccumulator
        {
            static SumType add(const SumType sum, const SumType term)
            {
                return static_cast<SumType>(sum + term);
            }
        };

        // Formats with many fixed bits and long sums: a sum that would leave
        // SumType stays at its end.
        template<typename SumType>
        struct DotAccumulator<SumType, false>
        {
            static constexpr bool IsSigned = static_cast<SumType>(-1) < static_cast<SumType>(1);

            static constexpr SumType largest()
            {
                typedef typename UnsignedCounterpart<SumType>::Type UnsignedType;

                return static_cast<SumType>(static_cast<UnsignedType>(~static_cast<UnsignedType>(0)) >> (IsSigned ? 1 : 0));
            }

            static SumType add(const SumType sum, const SumType term)
            {
                const SumType smallest = IsSigned ? static_cast<SumType>(-largest() - 1) : static_cast<SumType>(0);

                return MinMaxSaturatePolicy<SumType>::saturate(sum, term, smallest, largest(), AdditionOp);
            }
        };

        // TrueType if Condition holds, else FalseType.
        template<bool Condition, typename TrueType, typename FalseType>
        struct SumTypeSelector
        {
            typedef TrueType Type;
        };

        template<typename TrueType, typename FalseType>
        struct SumTypeSelector<false, TrueType, FalseType>
        {
            typedef FalseType Type;
        };

        // The type a sum of Count products of ValueType is formed in, signed or
        // unsigned as ValueType is: the product's own type, of at least 32
        // bits, if every sum fits there, and else one of at least 64 bits.
        template<typename ValueType, size_t Count>
        struct DotSum
        {
            typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;
            static constexpr bool IsSigned = static_cast<ProductType>(-1) < static_cast<ProductType>(1);
            typedef typename SumTypeSelector<IsSigned, int32_t, uint32_t>::Type NarrowUnit;
            typedef typename SumTypeSelector<IsSigned, int64_t, uint64_t>::Type WideUnit;
            typedef decltype(static_cast<ProductType>(0) + static_cast<NarrowUnit>(0)) NarrowType;
            typedef decltype(static_cast<ProductType>(0) + static_cast<WideUnit>(0)) WideType;

            // A rounded product is below 2^ProductBits. The start of the sum
            // counts as one more term.
            static constexpr unsigned FormatBits = ValueType::NumberOfFixedBits + ValueType::NumberOfFractionalBits;
            static constexpr unsigned ProductBits = (2u * FormatBits) - ValueType::NumberOfFractionalBits - (IsSigned ? 1u : 0u);

            template<typename T>
            struct Holds
            {
                static constexpr unsigned HeadroomBits = static_cast<unsigned>(8u * sizeof(T)) - (IsSigned ? 1u : 0u) - ProductBits;
                static constexpr bool value = (HeadroomBits >= 64u) || (static_cast<uint64_t>(Count) < (static_cast<uint64_t>(1) << (HeadroomBits % 64u)));
            };

            static constexpr bool NarrowFits = Holds<NarrowType>::value;
            typedef typename SumTypeSelector<NarrowFits, NarrowType, WideType>::Type Type;
            static constexpr bool AlwaysFits = Holds<Type>::value;
        };

        template<typename ValueType, size_t Count>
        class LimitedDot<ValueType, Count, true>
        {
        public:
            explicit LimitedDot(ValueType const& start) : mSum(static_cast<SumType>(start.getValue()))
            {
            }

            void add(ValueType const& a, ValueType const& b)
            {
                const ProductType product = static_cast<ProductType>(static_cast<ProductType>(a.getValue()) * static_cast<ProductType>(b.getValue()));
                mSum = DotAccumulator<SumType, AlwaysFits>::add(mSum, static_cast<SumType>(ValueType::RoundingPolicy::round(product)));
            }

            // A single value counts as one of the Count products.
            void add(ValueType const& a)
            {
                mSum = DotAccumulator<SumType, AlwaysFits>::add(mSum, static_cast<SumType>(a.getValue()));
            }

            ValueType value() const
            {
                return LimitToFormat<ValueType>::of(mSum);
            }

            bool isZero() const
            {
                return mSum == static_cast<SumType>(0);
            }

            // This sum over another one that is not zero, truncated as
            // ValueType's operator/ is and limited to the format. Neither sum
            // has to fit the format. Sums so large that the scaled dividend
            // would not fit SumType are both halved until it does.
            ValueType dividedBy(LimitedDot const& divisor) const
            {
                const SumType scale = static_cast<SumType>(static_cast<SumType>(1) << ValueType::NumberOfFractionalBits);
                const SumType largest = static_cast<SumType>(DotAccumulator<SumType, false>::largest() / scale);
                SumType dividend = mSum;
                SumType total = divisor.mSum;

                while ((dividend > largest) || (IsSigned && (dividend < static_cast<SumType>(static_cast<SumType>(0) - largest))))
                {
                    dividend = static_cast<SumType>(dividend / 2);
                    total = static_cast<SumType>(total / 2);
                }

                if (total == static_cast<SumType>(0))
                {
                    total = static_cast<SumType>(1);
                }

                return LimitToFormat<ValueType>::of(static_cast<SumType>(static_cast<SumType>(dividend * scale) / total));
            }

            bool operator>(LimitedDot const& other) const
            {
                return mSum > other.mSum;
            }

        private:
            typedef typename DotSum<ValueType, Count>::ProductType ProductType;
            typedef typename DotSum<ValueType, Count>::Type SumType;
            static constexpr bool AlwaysFits = DotSum<ValueType, Count>::AlwaysFits;
            static constexpr bool IsSigned = DotSum<ValueType, Count>::IsSigned;

            SumType mSum;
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
