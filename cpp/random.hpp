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

#include "constants.hpp"

namespace tinymind {
    namespace detail
    {
        // xorshift32 (Marsaglia, 2003). The high bits are the better ones.
        struct XorShift32
        {
            static uint32_t next(uint32_t& state)
            {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;

                return state;
            }

            static uint32_t stateFromSeed(const uint32_t value)
            {
                // Spread nearby seeds apart (the finalizer of MurmurHash3).
                uint32_t bits = value + 0x9E3779B9u;
                bits ^= bits >> 16;
                bits *= 0x85EBCA6Bu;
                bits ^= bits >> 13;
                bits *= 0xC2B2AE35u;
                bits ^= bits >> 16;

                // The generator would never leave 0.
                return (bits == 0u) ? 1u : bits;
            }
        };
    }

    template<typename ValueType>
    struct NullRandomNumberPolicy
    {
        static ValueType generateRandomWeight()
        {
            return 0;
        }

        size_t getRandomActionDecisionPoint() const
        {
            return 0;
        }

        static ValueType randInt(ValueType const& min, ValueType const& max)
        {
            (void)min; // suppress unused parameter warning
            (void)max; // suppress unused parameter warning
            return 0;
        }

        void setRandomActionDecisionPoint(const size_t randomActionDecisionPoint)
        {
            (void)randomActionDecisionPoint; // suppress unused parameter warning
        }
    };

    namespace detail
    {
        // rawWeight is uniform over [-32768, 32767] and stands for
        // [-0.5, 0.5) in steps of 2^-16.
        template<typename ValueType>
        struct WeightFromBits
        {
            static ValueType convert(const int32_t rawWeight)
            {
                return static_cast<ValueType>(rawWeight) / static_cast<ValueType>(65536);
            }
        };

        template<unsigned NumFixedBits, unsigned NumFractionalBits,
                 template<typename, unsigned> class QValueRoundingPolicy,
                 template<typename> class QValueSaturatePolicy>
        struct WeightFromBits<QValue<NumFixedBits, NumFractionalBits, true, QValueRoundingPolicy, QValueSaturatePolicy> >
        {
            typedef QValue<NumFixedBits, NumFractionalBits, true, QValueRoundingPolicy, QValueSaturatePolicy> ValueType;

            static ValueType convert(const int32_t rawWeight)
            {
                static const unsigned Up = (NumFractionalBits > 16u) ? (NumFractionalBits - 16u) : 0u;
                static const unsigned Down = (NumFractionalBits < 16u) ? (16u - NumFractionalBits) : 0u;
                // Toward zero, so both signs are equally likely in a coarse format.
                const int64_t scaled = (static_cast<int64_t>(rawWeight) * (static_cast<int64_t>(1) << Up)) / (static_cast<int64_t>(1) << Down);
                ValueType result;
                result.setValue(static_cast<typename ValueType::FullWidthValueType>(scaled));

                return result;
            }
        };
    }

    /**
     * Starting weights drawn uniformly from [-0.5, 0.5), for the weight
     * generator parameter of a network's transfer functions or of a layer's
     * initializeWeights(). Works for float, double and any signed Q format,
     * without <random> or rand().
     *
     * Every program run draws the same weights. Call seed() before building
     * the network for other ones, for example from a hardware random number
     * generator or an unconnected ADC pin. The state is one word per value
     * type, shared by everything that draws from it, and is not protected
     * against use from several threads at once.
     */
    template<typename ValueType>
    struct UniformRandomWeights
    {
        static ValueType generateRandomWeight()
        {
            const uint32_t bits = detail::XorShift32::next(state());

            return detail::WeightFromBits<ValueType>::convert(static_cast<int32_t>(bits >> 16) - 32768);
        }

        static void seed(const uint32_t value)
        {
            state() = detail::XorShift32::stateFromSeed(value);
        }

    private:
        static uint32_t& state()
        {
            static uint32_t bits = 2463534242u;

            return bits;
        }
    };

    /**
     * Random whole numbers for Dropout and ScheduledSampling, without
     * <random> or rand(). To use another source, such as a hardware random
     * number generator, pass a type with the same below() as their last
     * template argument.
     *
     * Every program run draws the same numbers. Call seed() for other ones.
     * The state is one word, shared by everything that draws from it, and is
     * not protected against use from several threads at once.
     */
    struct UniformRandomNumbers
    {
        // A number from 0 to count - 1; 0 if count is 0.
        static uint32_t below(const uint32_t count)
        {
            return static_cast<uint32_t>((static_cast<uint64_t>(detail::XorShift32::next(state())) * count) >> 32);
        }

        static void seed(const uint32_t value)
        {
            state() = detail::XorShift32::stateFromSeed(value);
        }

    private:
        static uint32_t& state()
        {
            static uint32_t bits = 88675123u;

            return bits;
        }
    };
}
