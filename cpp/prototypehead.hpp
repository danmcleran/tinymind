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

#include "include/tinymind_mean.hpp"
#include "include/tinymind_traits.hpp"
#include "widearithmetic.hpp"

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

        // The head's arithmetic in fixed point. A far prototype must not come
        // out with a wrapped distance below 0 and win, so differences and sums
        // are those of WideArithmetic (widearithmetic.hpp).
        template<typename ValueType, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        struct PrototypeArithmetic : public WideArithmetic<ValueType>
        {
            typedef WideArithmetic<ValueType> Wide;
            typedef typename Wide::WordType WordType;
            typedef typename Wide::SumType SumType;

            using Wide::magnitude;
            using Wide::add;
            using Wide::square;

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

            // One step of the running mean (runningMeanStep()): from +
            // (to - from) / count, with the remainder kept in rest. The mean
            // of values of the format always fits it.
            static ValueType moveToward(ValueType const& from, ValueType const& to, const uint16_t count, int16_t& rest)
            {
                typedef decltype(static_cast<WordType>(0) + static_cast<uint32_t>(0)) QuotientType;

                const QuotientType distance = static_cast<QuotientType>(magnitude(to, from));
                const WordType step = static_cast<WordType>(distance / static_cast<QuotientType>(count));
                const int32_t remainder = static_cast<int32_t>(distance % static_cast<QuotientType>(count));
                const bool up = to.getValue() > from.getValue();
                const int32_t carry = runningMeanStep<int32_t>(up ? remainder : -remainder, count, rest);
                const WordType start = static_cast<WordType>(from.getValue());
                const WordType moved = static_cast<WordType>(up ? (start + step) : (start - step));

                return ValueType(static_cast<WordType>(moved + static_cast<WordType>(carry)));
            }
        };

        struct NoRemainder
        {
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

            static ValueType moveToward(ValueType const& from, ValueType const& to, const uint16_t count, NoRemainder)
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

        // The running means' remainders (runningMeanStep()). Floating point
        // has none.
        template<size_t Count, bool IsFloat>
        class PrototypeRemainders
        {
        public:
            int16_t& operator[](const size_t index)
            {
                return mRemainders[index];
            }

            void clear(const size_t index)
            {
                mRemainders[index] = 0;
            }

            void rescale(const size_t index, const uint16_t from, const uint16_t to)
            {
                mRemainders[index] = static_cast<int16_t>((static_cast<int32_t>(mRemainders[index]) * static_cast<int32_t>(to)) / static_cast<int32_t>(from));
            }

        private:
            int16_t mRemainders[Count];
        };

        template<size_t Count>
        class PrototypeRemainders<Count, true>
        {
        public:
            NoRemainder operator[](const size_t)
            {
                return NoRemainder();
            }

            void clear(const size_t)
            {
            }

            void rescale(const size_t, const uint16_t, const uint16_t)
            {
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
     * values plus one count per class, and for a QValue two more bytes per
     * value.
     *
     * Each learn() moves the prototype by (input - prototype) / count. In
     * fixed point that is less than one unit of the format after some
     * samples (in Q8.8 after n samples, for an input closer than n / 256), so
     * the head keeps the remainder of each division, which is what the two
     * bytes are for. The prototype is then the exact mean, rounded to
     * nearest, for any count. Once a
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
    class PrototypeHead : private detail::PrototypeRemainders<NumberOfClasses * NumberOfInputs, tinymind::is_floating_point<ValueType>::value>
    {
        typedef detail::PrototypeRemainders<NumberOfClasses * NumberOfInputs, tinymind::is_floating_point<ValueType>::value> Remainders;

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
                Remainders::clear(classIndex * NumberOfInputs + i);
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
                prototype[i] = detail::PrototypeArithmetic<ValueType>::moveToward(prototype[i], input[i], count, Remainders::operator[](classIndex * NumberOfInputs + i));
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
                    for (size_t i = 0; i < NumberOfInputs; ++i)
                    {
                        Remainders::rescale(c * NumberOfInputs + i, mCounts[c], mMaximumCount);
                    }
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
                Remainders::clear(classIndex * NumberOfInputs + i);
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
