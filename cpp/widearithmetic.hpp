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

        // a + b for two values of ValueType, or the nearest value the format
        // has if that does not fit.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct LimitedAddition
        {
            static ValueType of(ValueType const& a, ValueType const& b)
            {
                return a + b;
            }
        };

        template<typename ValueType>
        struct LimitedAddition<ValueType, true>
        {
            static ValueType of(ValueType const& a, ValueType const& b)
            {
                typedef typename ValueType::MultiplicationResultFullWidthValueType WideType;

                return LimitToFormat<ValueType>::of(static_cast<WideType>(static_cast<WideType>(a.getValue()) + static_cast<WideType>(b.getValue())));
            }
        };

        // a * b rounded to nearest, or the nearest value the format has if it
        // does not fit.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct LimitedProduct
        {
            static ValueType of(ValueType const& a, ValueType const& b)
            {
                return a * b;
            }
        };

        template<typename ValueType>
        struct LimitedProduct<ValueType, true>
        {
            static ValueType of(ValueType const& a, ValueType const& b)
            {
                typedef typename ValueType::MultiplicationResultFullWidthValueType WideType;

                return LimitToFormat<ValueType>::of(ShiftNearest<WideType, ValueType::NumberOfFractionalBits, ValueType::IsSigned>::shift(
                    static_cast<WideType>(static_cast<WideType>(a.getValue()) * static_cast<WideType>(b.getValue()))));
            }
        };

        // a / b truncated toward zero, or the nearest value the format has if it
        // does not fit. Division by 0 gives the end of the format on a's side,
        // and 0 / 0 gives 0.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct LimitedQuotient
        {
            static ValueType of(ValueType const& a, ValueType const& b)
            {
                return a / b;
            }
        };

        template<typename ValueType>
        struct LimitedQuotient<ValueType, true>
        {
            static ValueType of(ValueType const& a, ValueType const& b)
            {
                typedef typename ValueType::DivisionResultFullWidthValueType WideType;

                const WideType numerator = static_cast<WideType>(static_cast<WideType>(a.getValue()) *
                                                                 static_cast<WideType>(static_cast<WideType>(1) << ValueType::NumberOfFractionalBits));
                ValueType quotient;
                quotient.setValue(static_cast<typename ValueType::FullWidthValueType>(MinMaxSaturatePolicy<WideType>::saturate(
                    numerator, static_cast<WideType>(b.getValue()), static_cast<WideType>(ValueType::QFormatMinValue()),
                    static_cast<WideType>(ValueType::QFormatMaxValue()), DivisionOp)));

                return quotient;
            }
        };

        // A gradient, or the largest value whose square fits the format if the
        // gradient is further from 0. Adam and RMSprop divide a gradient by
        // the root of its mean square, so the size of a large one cancels out;
        // but only as long as the format holds the square.
        template<typename ValueType>
        struct SquareFits
        {
            static ValueType limit(ValueType const& gradient)
            {
                typedef typename ValueType::FullWidthValueType WordType;
                const WordType largest = root();

                if (gradient.getValue() > largest)
                {
                    return ValueType::fromRaw(largest);
                }
                if (ValueType::IsSigned && (gradient.getValue() < static_cast<WordType>(static_cast<WordType>(0) - largest)))
                {
                    return ValueType::fromRaw(static_cast<WordType>(static_cast<WordType>(0) - largest));
                }

                return gradient;
            }

        private:
            // The largest raw value whose square, rounded, is in the format.
            static constexpr typename ValueType::FullWidthValueType compute()
            {
                typedef typename UnsignedCounterpart<typename ValueType::MultiplicationResultFullWidthValueType>::Type WideType;
                const unsigned bits = ValueType::NumberOfFixedBits + ValueType::NumberOfFractionalBits - (ValueType::IsSigned ? 1u : 0u);
                const WideType end = static_cast<WideType>(static_cast<WideType>(static_cast<WideType>(static_cast<WideType>(1) << bits) - 1u) << ValueType::NumberOfFractionalBits);
                WideType result = 0;
                for (unsigned bit = bits; bit > 0u; --bit)
                {
                    const WideType next = static_cast<WideType>(result | static_cast<WideType>(static_cast<WideType>(1) << (bit - 1u)));
                    if (static_cast<WideType>(next * next) <= end)
                    {
                        result = next;
                    }
                }

                return static_cast<typename ValueType::FullWidthValueType>(result);
            }

            static typename ValueType::FullWidthValueType root()
            {
                constexpr typename ValueType::FullWidthValueType value = compute();

                return value;
            }
        };

        // a + n for a whole number n, which need not fit the format itself, or
        // the nearest value the format has.
        template<typename ValueType>
        struct LimitedIntegerAddition
        {
            static ValueType of(ValueType const& a, const int n)
            {
                return a + static_cast<ValueType>(n);
            }
        };

        template<unsigned NumFixedBits, unsigned NumFractionalBits, bool QValueIsSigned,
            template<typename, unsigned> class QValueRoundingPolicy,
            template<typename> class QValueSaturatePolicy>
        struct LimitedIntegerAddition<QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> >
        {
            typedef QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, QValueSaturatePolicy> ValueType;

            static ValueType of(ValueType const& a, const int n)
            {
                typedef QValue<NumFixedBits, NumFractionalBits, QValueIsSigned, QValueRoundingPolicy, MinMaxSaturatePolicy> LimitedType;
                LimitedType sum = LimitedType::fromRaw(a.getValue());

                sum.addInteger(n);

                return ValueType::fromRaw(sum.getValue());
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
                return step(weight, rate, LimitedProduct<ValueType>::of(delta, input).getValue());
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

        // A sum of single values, such as the weights that a weighted average is
        // divided by. In fixed point it is exact, in an integer of at least 64
        // bits; value() is the nearest value the format has.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        class ValueTotal
        {
        public:
            ValueTotal() : mSum(static_cast<ValueType>(0))
            {
            }

            explicit ValueTotal(ValueType const& start) : mSum(start)
            {
            }

            void add(ValueType const& a)
            {
                mSum = mSum + a;
            }

            ValueType value() const
            {
                return mSum;
            }

            ValueType raw() const
            {
                return mSum;
            }

            bool isZero() const
            {
                return mSum == static_cast<ValueType>(0);
            }

        private:
            ValueType mSum;
        };

        template<typename ValueType>
        class ValueTotal<ValueType, true>
        {
        public:
            typedef decltype(static_cast<typename ValueType::MultiplicationResultFullWidthValueType>(0) +
                             static_cast<typename SumTypeSelector<ValueType::IsSigned, int64_t, uint64_t>::Type>(0)) SumType;

            ValueTotal() : mSum(0)
            {
            }

            explicit ValueTotal(ValueType const& start) : mSum(static_cast<SumType>(start.getValue()))
            {
            }

            void add(ValueType const& a)
            {
                mSum = static_cast<SumType>(mSum + static_cast<SumType>(a.getValue()));
            }

            ValueType value() const
            {
                return LimitToFormat<ValueType>::of(mSum);
            }

            SumType raw() const
            {
                return mSum;
            }

            bool isZero() const
            {
                return mSum == static_cast<SumType>(0);
            }

        private:
            SumType mSum;
        };

        // rate * gradient + momentum * current + acceleration * previous, the
        // change of a weight trained with momentum, limited to the format. The
        // gradient step is rounded to nearest; the other two toward zero, so
        // that they die out.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct MomentumStep
        {
            static ValueType of(ValueType const& rate, ValueType const& gradient, ValueType const& momentum, ValueType const& current, ValueType const& acceleration, ValueType const& previous)
            {
                return rate * gradient + momentum * current + acceleration * previous;
            }
        };

        template<typename ValueType>
        struct MomentumStep<ValueType, true>
        {
            // Out of line: a network calls it for every weight of every layer.
            static TINYMIND_NOINLINE ValueType of(ValueType const& rate, ValueType const& gradient, ValueType const& momentum, ValueType const& current, ValueType const& acceleration, ValueType const& previous)
            {
                return LimitToFormat<ValueType>::of(static_cast<WideType>(
                    term<ShiftNearest<WideType, FractionalBits, ValueType::IsSigned> >(rate, gradient) +
                    term<ShiftTowardZero<WideType, FractionalBits, ValueType::IsSigned> >(momentum, current) +
                    term<ShiftTowardZero<WideType, FractionalBits, ValueType::IsSigned> >(acceleration, previous)));
            }

        private:
            typedef typename ValueType::MultiplicationResultFullWidthValueType WideType;
            static constexpr unsigned FractionalBits = ValueType::NumberOfFractionalBits;

            // Three products shifted by two bits or more always fit the
            // product's type. In a format with fewer fractional bits each is
            // limited first.
            template<typename ShiftPolicy>
            static WideType term(ValueType const& a, ValueType const& b)
            {
                const WideType shifted = ShiftPolicy::shift(static_cast<WideType>(static_cast<WideType>(a.getValue()) * static_cast<WideType>(b.getValue())));

                return (FractionalBits >= 2u) ? shifted : static_cast<WideType>(LimitToFormat<ValueType>::raw(shifted));
            }
        };

        // The exact sum of full-width products: one 64-bit integer for formats
        // of up to 16 bits, where it holds 2^32 products of any size.
        template<typename ValueType, bool ProductFitsIn32Bits>
        class FullProductSum
        {
        public:
            typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;
            typedef typename SumTypeSelector<ValueType::IsSigned, int64_t, uint64_t>::Type WideType;

            FullProductSum() : mSum(0)
            {
            }

            void add(const ProductType product)
            {
                mSum = static_cast<WideType>(mSum + static_cast<WideType>(product));
            }

            void add(FullProductSum const& other)
            {
                mSum = static_cast<WideType>(mSum + other.mSum);
            }

            ValueType value() const
            {
                return rounded(mSum);
            }

            bool isLargerThan(FullProductSum const& other) const
            {
                return mSum > other.mSum;
            }

            // The sum as one integer; nothing has to be halved for that.
            WideType halvedWith(WideType& divisor) const
            {
                (void)divisor;

                return mSum;
            }

        private:
            // Out of line, and by value, so that the sum stays in registers:
            // inlined into every layer it more than doubled a network's code.
            static TINYMIND_NOINLINE ValueType rounded(const WideType sum)
            {
                return LimitToFormat<ValueType>::of(ShiftNearest<WideType, ValueType::NumberOfFractionalBits, ValueType::IsSigned>::shift(sum));
            }

            WideType mSum;
        };

        // Formats of more than 16 bits: two products at the end of the format
        // already overflow the product's own type, so its halves are added up
        // separately, which costs one more addition with carry per product
        // and holds 2^32 of them.
        template<typename ValueType>
        class FullProductSum<ValueType, false>
        {
        public:
            typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;
            typedef ProductType WideType;
            typedef typename UnsignedCounterpart<ProductType>::Type LowType;
            static constexpr unsigned HalfBits = static_cast<unsigned>(4u * sizeof(ProductType));
            static constexpr unsigned FractionalBits = ValueType::NumberOfFractionalBits;

            FullProductSum() : mHigh(0), mLow(0)
            {
            }

            void add(const ProductType product)
            {
                mLow = static_cast<LowType>(mLow + lowHalf(static_cast<LowType>(product)));
                mHigh = static_cast<ProductType>(mHigh + static_cast<ProductType>(product >> HalfBits));
            }

            void add(FullProductSum const& other)
            {
                mLow = static_cast<LowType>(mLow + other.mLow);
                mHigh = static_cast<ProductType>(mHigh + other.mHigh);
            }

            ValueType value() const
            {
                return rounded(high(), lowHalf(mLow));
            }

            bool isLargerThan(FullProductSum const& other) const
            {
                return (high() > other.high()) || ((high() == other.high()) && (lowHalf(mLow) > lowHalf(other.mLow)));
            }

            // The sum as one integer. One that does not fit is halved until it
            // does, and the divisor with it.
            WideType halvedWith(WideType& divisor) const
            {
                ProductType top = high();
                LowType low = lowHalf(mLow);
                const ProductType end = static_cast<ProductType>(static_cast<ProductType>(1) << (HalfBits - 1u));

                while ((top >= end) || (ValueType::IsSigned && (top < static_cast<ProductType>(static_cast<ProductType>(0) - end))))
                {
                    low = static_cast<LowType>((low >> 1) | (static_cast<LowType>(static_cast<LowType>(top) & 1u) << (HalfBits - 1u)));
                    top = static_cast<ProductType>(top >> 1);
                    divisor = static_cast<WideType>(divisor / 2);
                }

                return static_cast<WideType>(static_cast<WideType>(top * static_cast<ProductType>(static_cast<ProductType>(1) << HalfBits)) + static_cast<WideType>(low));
            }

        private:
            // Out of line as above.
            static TINYMIND_NOINLINE ValueType rounded(const ProductType high, const LowType remainder)
            {
                const LowType one = static_cast<LowType>(static_cast<LowType>(1) << FractionalBits);
                const LowType half = static_cast<LowType>(one >> 1);
                const bool negative = high < static_cast<ProductType>(0);
                // Ties away from zero.
                const LowType low = static_cast<LowType>(remainder + static_cast<LowType>(half - ((negative && (half != static_cast<LowType>(0))) ? 1u : 0u)));
                const ProductType top = static_cast<ProductType>(high + static_cast<ProductType>(low >> HalfBits));
                const ProductType limit = static_cast<ProductType>(one);

                // Outside the format already, and too large for the shift.
                if (top >= limit)
                {
                    return ValueType(static_cast<typename ValueType::FullWidthFieldType>(ValueType::QFormatMaxValue()));
                }
                if (ValueType::IsSigned && (top < static_cast<ProductType>(static_cast<ProductType>(0) - limit)))
                {
                    return ValueType(static_cast<typename ValueType::FullWidthFieldType>(ValueType::QFormatMinValue()));
                }

                return LimitToFormat<ValueType>::of(static_cast<ProductType>(
                    static_cast<ProductType>(top * static_cast<ProductType>(static_cast<ProductType>(1) << (HalfBits - FractionalBits))) +
                    static_cast<ProductType>(lowHalf(low) >> FractionalBits)));
            }

            static LowType lowHalf(const LowType value)
            {
                return static_cast<LowType>(value & static_cast<LowType>(static_cast<LowType>(static_cast<LowType>(1) << HalfBits) - 1u));
            }

            ProductType high() const
            {
                return static_cast<ProductType>(mHigh + static_cast<ProductType>(mLow >> HalfBits));
            }

            ProductType mHigh;
            LowType mLow;
        };

        // start + a[0] * b[0] + a[1] * b[1] + ..., the arithmetic of every
        // weighted sum in the fixed-point layers. The sum is exact: no product
        // is rounded and no partial sum can overflow, for up to 2^32 terms of
        // any size. value() rounds it to nearest (ties away from zero) once and
        // takes the nearest value the format has if it does not fit.
        // ValueType's own operators would round every product, down with the
        // default TruncatePolicy, so a sum of N of them came out N / 2 LSBs
        // too low on average, and would wrap.
        // Types other than QValue add up in their own type.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        class ExactSum
        {
        public:
            ExactSum() : mSum(static_cast<ValueType>(0))
            {
            }

            explicit ExactSum(ValueType const& start) : mSum(start)
            {
            }

            void add(ValueType const& a, ValueType const& b)
            {
                mSum = mSum + (a * b);
            }

            void add(ValueType const& a)
            {
                mSum = mSum + a;
            }

            void subtract(ValueType const& a)
            {
                mSum = mSum - a;
            }

            void add(ExactSum const& other)
            {
                mSum = mSum + other.mSum;
            }

            ValueType value() const
            {
                return mSum;
            }

            ValueType dividedBy(ValueTotal<ValueType> const& total) const
            {
                return mSum / total.raw();
            }

            bool operator>(ExactSum const& other) const
            {
                return mSum > other.mSum;
            }

        private:
            ValueType mSum;
        };

        template<typename ValueType>
        class ExactSum<ValueType, true>
        {
        public:
            ExactSum()
            {
            }

            explicit ExactSum(ValueType const& start)
            {
                this->add(start);
            }

            void add(ValueType const& a, ValueType const& b)
            {
                mSum.add(static_cast<ProductType>(static_cast<ProductType>(a.getValue()) * static_cast<ProductType>(b.getValue())));
            }

            void add(ValueType const& a)
            {
                mSum.add(static_cast<ProductType>(static_cast<ProductType>(a.getValue()) * one()));
            }

            void subtract(ValueType const& a)
            {
                static_assert(ValueType::IsSigned, "Only a signed format can subtract from a sum.");
                mSum.add(static_cast<ProductType>(static_cast<ProductType>(a.getValue()) * static_cast<ProductType>(static_cast<ProductType>(0) - one())));
            }

            void add(ExactSum const& other)
            {
                mSum.add(other.mSum);
            }

            ValueType value() const
            {
                return mSum.value();
            }

            // This sum over a total that is not zero, rounded to nearest and
            // limited to the format.
            ValueType dividedBy(ValueTotal<ValueType> const& total) const
            {
                typedef typename SumType::WideType WideType;
                typedef typename UnsignedCounterpart<WideType>::Type MagnitudeType;
                WideType divisor = static_cast<WideType>(total.raw());
                const WideType dividend = mSum.halvedWith(divisor);
                const bool negative = (dividend < static_cast<WideType>(0)) != (divisor < static_cast<WideType>(0));
                const MagnitudeType size = magnitude<MagnitudeType>(dividend);
                MagnitudeType by = magnitude<MagnitudeType>(divisor);

                if (by == static_cast<MagnitudeType>(0))
                {
                    by = static_cast<MagnitudeType>(1);
                }

                MagnitudeType quotient = static_cast<MagnitudeType>(size / by);
                const MagnitudeType rest = static_cast<MagnitudeType>(size % by);
                if (rest >= static_cast<MagnitudeType>(by - rest))
                {
                    ++quotient;
                }

                // A quarter of the type's range is beyond every format's.
                const MagnitudeType largest = static_cast<MagnitudeType>(static_cast<MagnitudeType>(~static_cast<MagnitudeType>(0)) >> 2);
                const WideType limited = static_cast<WideType>((quotient > largest) ? largest : quotient);

                return LimitToFormat<ValueType>::of(negative ? static_cast<WideType>(static_cast<WideType>(0) - limited) : limited);
            }

            bool operator>(ExactSum const& other) const
            {
                return mSum.isLargerThan(other.mSum);
            }

        private:
            typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;
            typedef FullProductSum<ValueType, (sizeof(ProductType) <= 4u)> SumType;

            static ProductType one()
            {
                return static_cast<ProductType>(static_cast<ProductType>(1) << ValueType::NumberOfFractionalBits);
            }

            template<typename MagnitudeType, typename WideType>
            static MagnitudeType magnitude(const WideType value)
            {
                const MagnitudeType word = static_cast<MagnitudeType>(value);

                return (value < static_cast<WideType>(0)) ? static_cast<MagnitudeType>(static_cast<MagnitudeType>(0) - word) : word;
            }

            SumType mSum;
        };

        // (1 - t) * from + t * to, rounded to nearest once. For t in [0, 1] the
        // result lies between the two and always fits, which to - from need
        // not. Another t extrapolates, as far as the ends of the format.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct Interpolation
        {
            static ValueType of(ValueType const& from, ValueType const& to, ValueType const& t)
            {
                return ((static_cast<ValueType>(1) - t) * from) + (t * to);
            }
        };

        template<typename ValueType>
        struct Interpolation<ValueType, true>
        {
            static ValueType of(ValueType const& from, ValueType const& to, ValueType const& t)
            {
                typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;
                typedef ShiftNearest<ProductType, ValueType::NumberOfFractionalBits, ValueType::IsSigned> Nearest;

                const ProductType one = static_cast<ProductType>(static_cast<ProductType>(1) << ValueType::NumberOfFractionalBits);
                const ProductType weight = static_cast<ProductType>(t.getValue());

                if ((weight < static_cast<ProductType>(0)) || (weight > one))
                {
                    ExactSum<ValueType> sum;
                    if (ValueType::IsSigned)
                    {
                        sum.add(LimitToFormat<ValueType>::of(static_cast<ProductType>(one - weight)), from);
                    }
                    sum.add(t, to);

                    return sum.value();
                }

                ValueType result;
                result.setValue(static_cast<typename ValueType::FullWidthValueType>(Nearest::shift(static_cast<ProductType>(
                    static_cast<ProductType>(static_cast<ProductType>(one - weight) * static_cast<ProductType>(from.getValue())) +
                    static_cast<ProductType>(weight * static_cast<ProductType>(to.getValue()))))));

                return result;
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
