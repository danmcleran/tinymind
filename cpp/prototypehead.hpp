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

#include "include/tinymind_traits.hpp"
#include "qformat.hpp"

namespace tinymind {
    namespace detail
    {
        // 0 in ValueType: QValue(0, 0) for fixed point, a cast for float.
        template<typename ValueType, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        struct PrototypeZero
        {
            static ValueType value()
            {
                return ValueType(0, 0);
            }
        };

        template<typename ValueType>
        struct PrototypeZero<ValueType, true>
        {
            static ValueType value()
            {
                return static_cast<ValueType>(0);
            }
        };

        // The head's arithmetic in fixed point. Two values can be further
        // apart than their format can express (100 and -100 in Q8.8, or any
        // smaller value minus a larger one in an unsigned format), and a sum
        // of squares leaves a narrow format much sooner: in Q8.8 one
        // difference of 11.4 is enough. QValue wraps by default, so a far
        // prototype came out with a distance below 0 and won. Differences are
        // therefore taken as unsigned magnitudes, which always fit the word,
        // and distances are summed in a wider integer. Where everything fits
        // the format, the results are those of QValue's own operators.
        template<typename ValueType, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        struct PrototypeArithmetic
        {
            typedef typename ValueType::FullWidthFieldType WordType;
            typedef typename ValueType::MultiplicationResultFullWidthValueType ProductValueType;
            typedef typename UnsignedCounterpart<ProductValueType>::Type ProductType;

            // At least 64 bits, so that no embedding of a format of up to 32
            // bits gets near the limit. A sum beyond it stays at the limit.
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

            // magnitude^2 in raw units, rounded by the format's own policy. The
            // product type is always twice as wide as the word: QValue refuses
            // formats for which the compiler has no such type.
            static SumType square(const WordType magnitude)
            {
                const ProductType largest = static_cast<ProductType>(~static_cast<ProductType>(0));
                const ProductType factor = static_cast<ProductType>(magnitude);
                const ProductType product = static_cast<ProductType>(factor * factor);
                if (product > (largest >> 2))
                {
                    // Too large for the policy's signed type. This far out,
                    // the rounding of the last bit does not matter.
                    return static_cast<SumType>(product >> ValueType::NumberOfFractionalBits);
                }

                return static_cast<SumType>(ValueType::RoundingPolicy::round(static_cast<ProductValueType>(product)));
            }

            static SumType squaredDistance(ValueType const* const a, ValueType const* const b, const size_t count)
            {
                SumType sum = 0;
                for (size_t i = 0; i < count; ++i)
                {
                    sum = add(sum, square(magnitude(a[i], b[i])));
                }

                return sum;
            }

            static SumType absoluteDistance(ValueType const* const a, ValueType const* const b, const size_t count)
            {
                SumType sum = 0;
                for (size_t i = 0; i < count; ++i)
                {
                    sum = add(sum, static_cast<SumType>(magnitude(a[i], b[i])));
                }

                return sum;
            }

            // The sum as a ValueType, or the format's largest value.
            static ValueType narrow(const SumType sum)
            {
                const SumType largest = static_cast<SumType>(ValueType::QFormatMaxValue());

                return ValueType(static_cast<WordType>((sum > largest) ? largest : sum));
            }

            // from + (to - from) / count, the quotient truncated toward zero.
            // The result lies between the two, so it always fits.
            static ValueType moveToward(ValueType const& from, ValueType const& to, const uint16_t count)
            {
                typedef decltype(static_cast<WordType>(0) + static_cast<uint32_t>(0)) QuotientType;

                const WordType step = static_cast<WordType>(static_cast<QuotientType>(magnitude(to, from)) / static_cast<QuotientType>(count));
                const WordType start = static_cast<WordType>(from.getValue());

                return ValueType(static_cast<WordType>((to.getValue() > from.getValue()) ? (start + step) : (start - step)));
            }
        };

        template<typename ValueType>
        struct PrototypeArithmetic<ValueType, true>
        {
            typedef ValueType SumType;

            static SumType squaredDistance(ValueType const* const a, ValueType const* const b, const size_t count)
            {
                ValueType sum = static_cast<ValueType>(0);
                for (size_t i = 0; i < count; ++i)
                {
                    const ValueType difference = a[i] - b[i];
                    sum += difference * difference;
                }

                return sum;
            }

            static SumType absoluteDistance(ValueType const* const a, ValueType const* const b, const size_t count)
            {
                const ValueType zero = static_cast<ValueType>(0);
                ValueType sum = zero;
                for (size_t i = 0; i < count; ++i)
                {
                    const ValueType difference = a[i] - b[i];
                    sum += (difference < zero) ? (zero - difference) : difference;
                }

                return sum;
            }

            static ValueType narrow(const SumType sum)
            {
                return sum;
            }

            static ValueType moveToward(ValueType const& from, ValueType const& to, const uint16_t count)
            {
                return from + ((to - from) / static_cast<int>(count));
            }
        };
    }

    /**
     * Distance policies for PrototypeHead. distance() returns a ValueType: a
     * distance that does not fit the format comes out as its largest value.
     * PrototypeHead::predict() compares the two policies below in a wider
     * integer, so it finds the nearest prototype either way. Any other policy
     * needs only a static distance() with this signature; predict() compares
     * what it returns, and keeping that inside the format is up to the policy.
     */

    /**
     * sum_i (a[i] - b[i])^2. The usual nearest-class-mean distance.
     */
    template<typename ValueType>
    struct SquaredEuclideanDistance
    {
        static ValueType distance(ValueType const* const a, ValueType const* const b, const size_t count)
        {
            typedef detail::PrototypeArithmetic<ValueType> Arithmetic;

            return Arithmetic::narrow(Arithmetic::squaredDistance(a, b, count));
        }
    };

    /**
     * sum_i |a[i] - b[i]|. No multiplies, so it is cheaper on a core without
     * a fast multiplier.
     */
    template<typename ValueType>
    struct ManhattanDistance
    {
        static ValueType distance(ValueType const* const a, ValueType const* const b, const size_t count)
        {
            typedef detail::PrototypeArithmetic<ValueType> Arithmetic;

            return Arithmetic::narrow(Arithmetic::absoluteDistance(a, b, count));
        }
    };

    namespace detail
    {
        // The distance predict() compares: what the policy returns, or for
        // the two policies above the sum before it is narrowed to ValueType.
        template<typename DistancePolicy, typename ValueType>
        struct PrototypeComparison
        {
            typedef ValueType Type;

            static Type distance(ValueType const* const a, ValueType const* const b, const size_t count)
            {
                return DistancePolicy::distance(a, b, count);
            }
        };

        template<typename ValueType>
        struct PrototypeComparison<SquaredEuclideanDistance<ValueType>, ValueType>
        {
            typedef typename PrototypeArithmetic<ValueType>::SumType Type;

            static Type distance(ValueType const* const a, ValueType const* const b, const size_t count)
            {
                return PrototypeArithmetic<ValueType>::squaredDistance(a, b, count);
            }
        };

        template<typename ValueType>
        struct PrototypeComparison<ManhattanDistance<ValueType>, ValueType>
        {
            typedef typename PrototypeArithmetic<ValueType>::SumType Type;

            static Type distance(ValueType const* const a, ValueType const* const b, const size_t count)
            {
                return PrototypeArithmetic<ValueType>::absoluteDistance(a, b, count);
            }
        };
    }

    /**
     * A nearest-class-mean (prototype) classifier to put on top of a frozen
     * model: head-only adaptation without gradients.
     *
     * The frozen model turns a sample into an embedding of NumberOfInputs
     * values. The head keeps one prototype per class, the running mean of
     * the embeddings it was shown for that class, and predicts the class
     * whose prototype is nearest. Learning is one pass with no learning rate
     * and no epochs; a class can be added on the device at any time; a class
     * never shown is never predicted. RAM: NumberOfClasses x NumberOfInputs
     * values plus one count per class.
     *
     * Each learn() moves the prototype by (input - prototype) / count. Once a
     * class's count reaches the cap set by setMaximumCount(), the count stops
     * growing and the prototype becomes an exponential moving average with
     * weight 1 / cap, so it keeps tracking a slowly drifting input instead of
     * freezing on old samples. The default cap is effectively unlimited.
     *
     * Usage:
     *   PrototypeHead<QValue<16, 16, true>, 32, 6> head;
     *   backbone(sample, embedding);
     *   head.learn(embedding, label);                   // on device
     *   const size_t predicted = head.predict(embedding);
     *
     * @tparam ValueType       QValue or float/double
     * @tparam NumberOfInputs  Size of the embedding
     * @tparam NumberOfClasses Number of classes
     * @tparam DistancePolicy  SquaredEuclideanDistance (default) or ManhattanDistance
     */
    template<
        typename ValueType,
        size_t NumberOfInputs,
        size_t NumberOfClasses,
        typename DistancePolicy = SquaredEuclideanDistance<ValueType> >
    class PrototypeHead
    {
    public:
        PrototypeHead() : mMaximumCount(UINT16_MAX)
        {
            clear();
        }

        /**
         * Forget every class.
         */
        void clear()
        {
            for (size_t c = 0; c < NumberOfClasses; ++c)
            {
                forget(c);
            }
        }

        /**
         * Forget one class: it is not predicted again until it is learned.
         */
        void forget(const size_t classIndex)
        {
            for (size_t i = 0; i < NumberOfInputs; ++i)
            {
                mPrototypes[classIndex * NumberOfInputs + i] = detail::PrototypeZero<ValueType>::value();
            }
            mCounts[classIndex] = 0;
        }

        /**
         * Fold one labelled embedding into its class's prototype.
         */
        void learn(ValueType const* const input, const size_t classIndex)
        {
            ValueType* const prototype = &mPrototypes[classIndex * NumberOfInputs];
            if (mCounts[classIndex] < mMaximumCount)
            {
                ++mCounts[classIndex];
            }
            const uint16_t count = mCounts[classIndex];
            for (size_t i = 0; i < NumberOfInputs; ++i)
            {
                prototype[i] = detail::PrototypeArithmetic<ValueType>::moveToward(prototype[i], input[i], count);
            }
        }

        /**
         * The class whose prototype is nearest (the first one on a tie), or
         * NumberOfClasses when no class has been learned.
         */
        size_t predict(ValueType const* const input) const
        {
            typedef detail::PrototypeComparison<DistancePolicy, ValueType> Comparison;

            size_t best = NumberOfClasses;
            typename Comparison::Type bestDistance = typename Comparison::Type();
            for (size_t c = 0; c < NumberOfClasses; ++c)
            {
                if (mCounts[c] == 0)
                {
                    continue;
                }
                const typename Comparison::Type d = Comparison::distance(input, &mPrototypes[c * NumberOfInputs], NumberOfInputs);
                if ((best == NumberOfClasses) || (d < bestDistance))
                {
                    best = c;
                    bestDistance = d;
                }
            }

            return best;
        }

        /**
         * The distance to one class's prototype, limited to the largest value
         * of the format.
         */
        ValueType distance(ValueType const* const input, const size_t classIndex) const
        {
            return DistancePolicy::distance(input, &mPrototypes[classIndex * NumberOfInputs], NumberOfInputs);
        }

        /**
         * Cap on a class's count (at least 1); see the class comment.
         */
        void setMaximumCount(const uint16_t maximumCount)
        {
            mMaximumCount = (maximumCount == 0) ? static_cast<uint16_t>(1) : maximumCount;
            for (size_t c = 0; c < NumberOfClasses; ++c)
            {
                if (mCounts[c] > mMaximumCount)
                {
                    mCounts[c] = mMaximumCount;
                }
            }
        }

        uint16_t getMaximumCount() const
        {
            return mMaximumCount;
        }

        uint16_t getCount(const size_t classIndex) const
        {
            return mCounts[classIndex];
        }

        ValueType getPrototype(const size_t classIndex, const size_t input) const
        {
            return mPrototypes[classIndex * NumberOfInputs + input];
        }

        /**
         * Load one class's prototype, for example a shipped one, with the
         * weight it carries against later samples (count 0 forgets it).
         */
        void setPrototype(const size_t classIndex, ValueType const* const prototype, const uint16_t count)
        {
            for (size_t i = 0; i < NumberOfInputs; ++i)
            {
                mPrototypes[classIndex * NumberOfInputs + i] = prototype[i];
            }
            mCounts[classIndex] = (count > mMaximumCount) ? mMaximumCount : count;
        }

    private:
        ValueType mPrototypes[NumberOfClasses * NumberOfInputs];
        uint16_t mCounts[NumberOfClasses];
        uint16_t mMaximumCount;

        static_assert(NumberOfInputs > 0, "A head needs at least one input.");
        static_assert(NumberOfClasses > 0, "A head needs at least one class.");
    };
}
