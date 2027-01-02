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
#include "constants.hpp"
#include "widearithmetic.hpp"

#include <cstddef>
#include <cstdint>

namespace tinymind {

    namespace detail {
        template<size_t N>
        struct Log2
        {
            static const size_t value = 1 + Log2<N / 2>::value;
        };

        template<>
        struct Log2<1>
        {
            static const size_t value = 0;
        };

        /**
         * Smallest unsigned type that holds every index 0..N-1: uint8_t up
         * to N = 256, uint16_t up to N = 65536, size_t beyond. The table
         * lives in flash, and a size_t entry would cost 4 bytes per index
         * on a 32-bit MCU (1 KB at N = 256) where 1 is enough.
         */
        template<size_t N, bool FitsUint8 = (N <= 256u),
                 bool FitsUint16 = (N <= 65536u)>
        struct BitReversalIndex
        {
            typedef size_t type;
        };

        template<size_t N>
        struct BitReversalIndex<N, true, true>
        {
            typedef uint8_t type;
        };

        template<size_t N>
        struct BitReversalIndex<N, false, true>
        {
            typedef uint16_t type;
        };

        template<size_t N, size_t NumStages>
        struct BitReversalTable
        {
            typedef typename BitReversalIndex<N>::type IndexType;

            IndexType indices[N];

            constexpr BitReversalTable() : indices{}
            {
                for (size_t i = 0; i < N; ++i)
                {
                    size_t x = i;
                    size_t result = 0;
                    for (size_t b = 0; b < NumStages; ++b)
                    {
                        result = (result << 1) | (x & 1);
                        x >>= 1;
                    }
                    indices[i] = static_cast<IndexType>(result);
                }
            }
        };

        // The arithmetic of a butterfly: the rotated lower input
        // a * wa + b * wb or a * wa - b * wb, and its sum with and difference
        // from the upper one, halved if Scale.
        template<typename ValueType, bool IsFixedPoint = IsQValue<ValueType>::value>
        struct Butterfly
        {
            typedef ValueType RotatedType;

            static RotatedType sum(const ValueType& wa, const ValueType& a, const ValueType& wb, const ValueType& b)
            {
                return wa * a + wb * b;
            }

            static RotatedType difference(const ValueType& wa, const ValueType& a, const ValueType& wb, const ValueType& b)
            {
                return wa * a - wb * b;
            }

            template<bool Scale>
            static ValueType plus(const ValueType& top, const RotatedType rotated)
            {
                return Scale ? ((top + rotated) / 2) : (top + rotated);
            }

            template<bool Scale>
            static ValueType minus(const ValueType& top, const RotatedType rotated)
            {
                return Scale ? ((top - rotated) / 2) : (top - rotated);
            }

            static ValueType twiddle(const ValueType& factor)
            {
                return factor;
            }
        };

        // In fixed point a rotated value can be 1.4 times the format's largest,
        // and its sum with the upper input more than twice, so both stay in the
        // product's type until the result is rounded and, if it does not fit,
        // limited. twiddle() keeps the factors in [-1, 1]; two products then
        // fit that type.
        template<typename ValueType>
        struct Butterfly<ValueType, true>
        {
            static_assert(ValueType::IsSigned, "FFT1D requires a signed Q format.");

            typedef typename ValueType::MultiplicationResultFullWidthValueType RotatedType;

            static RotatedType sum(const ValueType& wa, const ValueType& a, const ValueType& wb, const ValueType& b)
            {
                return round(static_cast<RotatedType>(product(wa, a) + product(wb, b)));
            }

            static RotatedType difference(const ValueType& wa, const ValueType& a, const ValueType& wb, const ValueType& b)
            {
                return round(static_cast<RotatedType>(product(wa, a) - product(wb, b)));
            }

            template<bool Scale>
            static ValueType plus(const ValueType& top, const RotatedType rotated)
            {
                return finish<Scale>(static_cast<RotatedType>(static_cast<RotatedType>(top.getValue()) + rotated));
            }

            template<bool Scale>
            static ValueType minus(const ValueType& top, const RotatedType rotated)
            {
                return finish<Scale>(static_cast<RotatedType>(static_cast<RotatedType>(top.getValue()) - rotated));
            }

            static ValueType twiddle(const ValueType& factor)
            {
                typedef typename ValueType::FullWidthValueType WordType;
                const WordType largest = (ValueType::NumberOfFixedBits > 1u) ? static_cast<WordType>(static_cast<WordType>(1) << (ValueType::NumberOfFractionalBits & FractionMask))
                                                                             : ValueType::QFormatMaxValue();
                const WordType smallest = static_cast<WordType>(static_cast<WordType>(0) - largest);

                return ValueType::fromRaw((factor.getValue() > largest) ? largest : ((factor.getValue() < smallest) ? smallest : factor.getValue()));
            }

        private:
            static constexpr unsigned FractionMask = (ValueType::NumberOfFixedBits > 1u) ? ~0u : 0u;

            static RotatedType product(const ValueType& a, const ValueType& b)
            {
                return static_cast<RotatedType>(static_cast<RotatedType>(a.getValue()) * static_cast<RotatedType>(b.getValue()));
            }

            static RotatedType round(const RotatedType value)
            {
                return ShiftNearest<RotatedType, ValueType::NumberOfFractionalBits, true>::shift(value);
            }

            template<bool Scale>
            static ValueType finish(const RotatedType value)
            {
                return LimitToFormat<ValueType>::of(Scale ? static_cast<RotatedType>(value / 2) : value);
            }
        };

        /**
         * One radix-2 DIT stage of FFT1D over n points with butterfly span
         * halfSize; the twiddle for pair p is entry p * twiddleStride of the
         * tables. Scale halves every output (forward); without it the sums
         * are kept whole (inverse).
         *
         * Kept out of line and written so that only three values (the end
         * of the data and the two table bases) live across the inner loop,
         * as QFFT1D's stage is (see qfft_detail::butterflyStage). With the
         * stage loop, the group loop and the scale test in one function,
         * GCC 13 left FFT1D<Q8.8> on a Cortex-M4 with a cost per butterfly
         * that varied by about 25% with N. benchmarks/fft_onboard
         * (IMG=fft1d) measures it.
         */
        template<typename ValueType, bool Scale>
        TINYMIND_NOINLINE void fftButterflyStage(ValueType* re, ValueType* im, size_t n,
                                                 size_t halfSize,
                                                 const ValueType* cosTable,
                                                 const ValueType* sinTable,
                                                 size_t twiddleStride)
        {
            typedef Butterfly<ValueType> Arithmetic;

            ValueType* const reEnd = re + n;
            while (re != reEnd)
            {
                const ValueType* wc = cosTable;
                const ValueType* ws = sinTable;
                ValueType* const groupEnd = re + halfSize;

                for (; re != groupEnd; ++re, ++im, wc += twiddleStride, ws += twiddleStride)
                {
                    const ValueType wCos = *wc;
                    const ValueType wSin = *ws;

                    const typename Arithmetic::RotatedType tReal = Arithmetic::difference(wCos, re[halfSize], wSin, im[halfSize]);
                    const typename Arithmetic::RotatedType tImag = Arithmetic::sum(wCos, im[halfSize], wSin, re[halfSize]);

                    const ValueType topReal = *re;
                    const ValueType topImag = *im;

                    *re = Arithmetic::template plus<Scale>(topReal, tReal);
                    *im = Arithmetic::template plus<Scale>(topImag, tImag);
                    re[halfSize] = Arithmetic::template minus<Scale>(topReal, tReal);
                    im[halfSize] = Arithmetic::template minus<Scale>(topImag, tImag);
                }

                // re and im stopped at the bottom half; skip it.
                re += halfSize;
                im += halfSize;
            }
        }
    }

    /**
     * Radix-2 decimation-in-time FFT for power-of-two lengths.
     *
     * Designed for embedded signal processing (vibration, audio, IMU).
     * All dimensions are compile-time template parameters with zero
     * dynamic allocation. Uses scaled butterfly stages (shift-right
     * by 1 each stage) to prevent overflow in fixed-point arithmetic.
     *
     * For Q-format types, twiddle factors (sin/cos) must be provided
     * via setTwiddleFactors() since there are no built-in trig
     * functions for fixed-point. For float/double, twiddle factors
     * can be computed at runtime with standard math functions.
     *
     * Output feeds into any tinymind network as input:
     *   FFT1D<Q8_8, 128> fft;
     *   NeuralNetwork<Q8_8, 64, ...> mlp;  // N/2 magnitude bins
     *
     *   fft.forward(real, imag);
     *   fft.magnitudeSquared(real, imag, magSq);
     *   mlp.feedForward(magSq);
     *
     * @tparam ValueType  Numeric type (QValue or float/double)
     * @tparam N          FFT length (must be power of two, >= 2)
     */
    template<typename ValueType, size_t N>
    class FFT1D
    {
    public:
        static const size_t Length = N;
        static const size_t HalfLength = N / 2;
        static const size_t NumStages = detail::Log2<N>::value;

        FFT1D()
        {
            for (size_t i = 0; i < HalfLength; ++i)
            {
                mTwiddleCos[i] = ValueType(0);
                mTwiddleSin[i] = ValueType(0);
            }
        }

        /**
         * Set the twiddle factors (cosine and sine of -2*pi*k/N).
         *
         * For float/double, compute with std::cos/std::sin.
         * For Q-format, pre-compute externally and load here; a factor outside
         * [-1, 1] is taken as the nearer end.
         *
         * @param cosTable  Array of N/2 cosine values: cos(-2*pi*k/N) for k=0..N/2-1
         * @param sinTable  Array of N/2 sine values:   sin(-2*pi*k/N) for k=0..N/2-1
         */
        void setTwiddleFactors(const ValueType* cosTable, const ValueType* sinTable)
        {
            for (size_t k = 0; k < HalfLength; ++k)
            {
                mTwiddleCos[k] = detail::Butterfly<ValueType>::twiddle(cosTable[k]);
                mTwiddleSin[k] = detail::Butterfly<ValueType>::twiddle(sinTable[k]);
            }
        }

        /**
         * Get a twiddle cosine factor.
         */
        ValueType getTwiddleCos(const size_t index) const { return mTwiddleCos[index]; }

        /**
         * Get a twiddle sine factor.
         */
        ValueType getTwiddleSin(const size_t index) const { return mTwiddleSin[index]; }

        /**
         * Forward FFT: time domain -> frequency domain (in-place).
         *
         * Uses scaled butterfly: each stage right-shifts results by 1
         * to prevent fixed-point overflow. Total scaling is 1/N.
         *
         * @param real  Array of N real parts (input/output)
         * @param imag  Array of N imaginary parts (input/output, init to 0 for real signals)
         */
        void forward(ValueType* real, ValueType* imag) const
        {
            forwardImpl<true>(real, imag);
        }

        /**
         * Inverse FFT: frequency domain -> time domain (in-place).
         *
         * Uses the conjugate trick: IFFT(X) = conj(DFT(conj(X))).
         * The unscaled DFT is used internally so that forward (which
         * scales by 1/N) and inverse are true inverses of each other.
         */
        void inverse(ValueType* real, ValueType* imag) const
        {
            // Conjugate
            for (size_t i = 0; i < N; ++i)
            {
                imag[i] = detail::LimitedDifference<ValueType>::of(ValueType(0), imag[i]);
            }

            // Unscaled DFT so that forward's 1/N and inverse cancel
            forwardImpl<false>(real, imag);

            // Conjugate output
            for (size_t i = 0; i < N; ++i)
            {
                imag[i] = detail::LimitedDifference<ValueType>::of(ValueType(0), imag[i]);
            }
        }

        /**
         * Compute magnitude squared of each frequency bin.
         * Avoids sqrt which is expensive/unavailable in fixed-point. In fixed
         * point a square that does not fit is the format's largest value.
         *
         * @param real      Input real parts (N elements)
         * @param imag      Input imaginary parts (N elements)
         * @param magSq     Output magnitude squared (N elements)
         */
        static void magnitudeSquared(const ValueType* real, const ValueType* imag,
                                     ValueType* magSq)
        {
            for (size_t i = 0; i < N; ++i)
            {
                detail::ExactSum<ValueType> sum;
                sum.add(real[i], real[i]);
                sum.add(imag[i], imag[i]);
                magSq[i] = sum.value();
            }
        }

    private:
        ValueType mTwiddleCos[HalfLength];
        ValueType mTwiddleSin[HalfLength];

        static constexpr detail::BitReversalTable<N, NumStages> sBitRevTable{};

        /**
         * Core FFT implementation.
         * @tparam Scale  If true, divide by 2 each stage (forward FFT).
         *                If false, no scaling (used by inverse FFT).
         *
         * A template argument rather than a run-time flag, so a program
         * that only calls forward() compiles no unscaled stage.
         */
        template<bool Scale>
        void forwardImpl(ValueType* real, ValueType* imag) const
        {
            bitReversalPermute(real, imag);

            for (size_t halfSize = 1; halfSize < N; halfSize <<= 1)
            {
                detail::fftButterflyStage<ValueType, Scale>(real, imag, N, halfSize,
                                                            mTwiddleCos, mTwiddleSin,
                                                            HalfLength / halfSize);
            }
        }

        static void bitReversalPermute(ValueType* real, ValueType* imag)
        {
            for (size_t i = 0; i < N; ++i)
            {
                const size_t j = sBitRevTable.indices[i];
                if (i < j)
                {
                    ValueType tmp = real[i];
                    real[i] = real[j];
                    real[j] = tmp;

                    tmp = imag[i];
                    imag[i] = imag[j];
                    imag[j] = tmp;
                }
            }
        }

        static_assert((N & (N - 1)) == 0, "FFT length must be a power of two.");
        static_assert(N >= 2, "FFT length must be at least 2.");
    };

#if TINYMIND_CPLUSPLUS < 201703L
    // sBitRevTable is read at run time, so before C++17 (which makes a static
    // constexpr member implicitly inline) it needs this definition.
    template<typename ValueType, size_t N>
    constexpr detail::BitReversalTable<N, FFT1D<ValueType, N>::NumStages> FFT1D<ValueType, N>::sBitRevTable;
#endif
}
