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
#include "qaffine.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Quantized LayerNorm (1D, last-axis).
 *
 * For a rank-2 tensor [Rows][Features], each row is normalized
 * independently along the Features axis:
 *
 *   mean_real     = scale_in * (mean_q - zp_in)
 *   variance_real = scale_in^2 * var_q
 *   normalized    = (x_real - mean_real) / sqrt(variance_real + eps)
 *                 = (q_in - mean_q) / sqrt(var_q + eps / scale_in^2)
 *   y_real        = gamma[i] * normalized + beta[i]
 *
 * scale_in and zp_in cancel, so the layer needs no input parameters at run
 * time, apart from eps, which the host translates to the domain of var_q.
 *
 * With N features, N * q_in - sum and N * sum of squares - sum^2 are whole
 * numbers, and
 *
 *   normalized = (N * q_in - sum) / sqrt(N * sum_sq - sum^2 + N^2 * eps_q)
 *
 * so neither the mean nor the variance is rounded: a row whose values differ
 * by a single step is normalized as well as any other. A normalized value is
 * at most sqrt(N - 1) in magnitude, far more than 8 when one of many features
 * stands out, and is kept with 24 fractional bits. The output is rounded to
 * nearest once, ties away from zero, and then limited.
 *
 * Storage convention:
 *
 *   gamma           int16[Features]  per-feature scale: 14 fractional bits, or
 *                                    14 - e with the gamma exponent e that
 *                                    quantizeLayerNormGamma() chooses
 *   beta            int32[Features]  per-feature offset in output scale
 *                                    (round(beta_real / scale_out))
 *   epsilon_q16     int64            eps / scale_in^2 with 16 fractional bits
 *   output_multiplier, output_shift
 *                   Q0.31            2^e / (2^28 * scale_out), decomposed by
 *                                    buildQLayerNormOutputParams()
 *
 * Runtime path is pure integer, with an integer square root and one division
 * per row (no <cmath>); freestanding-safe.
 */

namespace tinymind {

    /**
     * Integer square root: floor(sqrt(x)). Newton's iteration from a power of
     * two that is not below the root, so a few steps are enough.
     */
    inline uint64_t qIntegerSqrt64(uint64_t x)
    {
        if (x < 2u) return x;
        uint64_t z = 1u;
        for (uint64_t rest = x - 1u; rest > 0u; rest >>= 2)
        {
            z <<= 1;
        }
        uint64_t y;
        do
        {
            y = z;
            z = (y + x / y) >> 1;
        } while (z < y);
        return y;
    }

    namespace detail {

        /**
         * 1 / sqrt(x) for a row of a layer normalization, as
         * mantissa * 2^(exponent - 55), where x = whole + fraction / 2^16.
         */
        struct RowInverseRoot
        {
            uint32_t mantissa;  // in [2^23, 2^24], or 0 for x = 0
            uint32_t exponent;  // at most 39

            static RowInverseRoot of(uint64_t whole, const uint32_t fraction)
            {
                RowInverseRoot result;
                result.mantissa = 0;
                result.exponent = 0;
                if ((whole | fraction) == 0u)
                {
                    return result;
                }

                // Shift x left until bit 62 or 63 is set, by an even number of
                // places. The fraction's bits follow the whole number's.
                uint32_t shift = 0;
                uint32_t rest = fraction << 16;
                while ((whole >> 62) == 0u)
                {
                    whole = (whole << 2) | (rest >> 30);
                    rest <<= 2;
                    shift += 2u;
                }

                const uint64_t root = qIntegerSqrt64(whole); // in [2^31, 2^32)
                result.mantissa = static_cast<uint32_t>(((static_cast<uint64_t>(1) << 55) + (root >> 1)) / root);
                result.exponent = shift / 2u;
                return result;
            }
        };

        /**
         * x * multiplier * 2^-(shift + 41), rounded to nearest, ties away from
         * zero, and limited to int32_t, for |x| < 2^48. The product loses less
         * than 2^-(shift + 25) before it is rounded, which is nothing for an
         * output scale that 8 or 16 bits can use (a shift above 0). A
         * multiplier of 0 or less gives 0.
         */
        inline int32_t scaleNormalized(const int64_t x, const int32_t multiplier, const int32_t shift)
        {
            if (multiplier <= 0)
            {
                return 0;
            }
            const uint64_t magnitude = (x < 0) ? (0u - static_cast<uint64_t>(x)) : static_cast<uint64_t>(x);
            const uint64_t high = static_cast<uint64_t>(static_cast<uint32_t>(multiplier) >> 16);
            const uint64_t low = static_cast<uint64_t>(static_cast<uint32_t>(multiplier) & 0xFFFFu);
            // magnitude * multiplier / 2^16, below 2^63.
            const uint64_t product = (magnitude * high) + ((magnitude * low) >> 16);
            const uint64_t largest = (x < 0) ? (static_cast<uint64_t>(1) << 31) : ((static_cast<uint64_t>(1) << 31) - 1u);
            uint64_t rounded;
            if (shift <= -25)
            {
                // A whole number already, and too large for int32_t unless
                // few places are left to go.
                const uint32_t left = static_cast<uint32_t>(-25 - static_cast<int64_t>(shift));
                rounded = (product == 0u) ? 0u
                        : (((left > 31u) || (product > (largest >> left))) ? largest : (product << left));
            }
            else if (shift > 38)
            {
                rounded = 0u; // product < 2^63, so the value is below a half
            }
            else
            {
                const uint32_t right = static_cast<uint32_t>(25 + shift);
                rounded = ((product >> (right - 1u)) + 1u) >> 1;
            }
            const int64_t limited = static_cast<int64_t>((rounded > largest) ? largest : rounded);
            return static_cast<int32_t>((x < 0) ? -limited : limited);
        }

        /** The type of a row's sum: int32_t for 8-bit inputs, whose sum needs 25 bits. */
        template<bool IsByte>
        struct RowSumType
        {
            typedef int32_t Sum;
            typedef uint32_t Squares;
        };

        template<>
        struct RowSumType<false>
        {
            typedef int64_t Sum;
            typedef uint64_t Squares;
        };
    }

    template<
        typename InStorage_,
        typename OutStorage_,
        std::size_t Rows_,
        std::size_t Features_>
    struct QLayerNorm1D
    {
        typedef InStorage_  InputType;
        typedef OutStorage_ OutputType;

        static constexpr std::size_t Rows     = Rows_;
        static constexpr std::size_t Features = Features_;
        static constexpr std::size_t Size     = Rows_ * Features_;

        static_assert(Rows_ > 0, "Rows must be > 0.");
        static_assert(Features_ > 0, "Features must be > 0.");
        static_assert(Features_ <= 65536u, "QLayerNorm1D: a row has at most 65536 features.");
        static_assert(sizeof(InStorage_) <= 2u, "QLayerNorm1D: the input has to be of 8 or 16 bits.");

        const int16_t* gamma;       // [Features], 14 fractional bits
        const int32_t* beta;        // [Features], output-scale integer
        int64_t        epsilon_q16; // eps / scale_in^2, 16 fractional bits
        int32_t        output_multiplier; // Q0.31
        int32_t        output_shift;
        OutputType     output_zero_point;
        OutputType     qmin;
        OutputType     qmax;

        /** output may be input. */
        void forward(const InputType* input, OutputType* output) const
        {
            typedef typename detail::RowSumType<sizeof(InStorage_) == 1u>::Sum SumType;
            typedef typename detail::RowSumType<sizeof(InStorage_) == 1u>::Squares SquaresType;

            const int16_t* const scales  = gamma;
            const int32_t* const offsets = beta;
            const int32_t multiplier = output_multiplier;
            const int32_t shift  = output_shift;
            const int32_t zp_out = static_cast<int32_t>(output_zero_point);
            const int32_t lo     = static_cast<int32_t>(qmin);
            const int32_t hi     = static_cast<int32_t>(qmax);
            const uint64_t count = static_cast<uint64_t>(Features_);

            // N^2 * epsilon: a whole number and 16 fractional bits. Epsilon
            // is limited to 2^30, the largest variance of 16-bit values.
            const int64_t largestEpsilon = (static_cast<int64_t>(1) << 46) - 1;
            const uint64_t epsilon = static_cast<uint64_t>(
                (epsilon_q16 < 0) ? 0 : ((epsilon_q16 > largestEpsilon) ? largestEpsilon : epsilon_q16));
            const uint64_t epsilonLow = (epsilon & 0xFFFFu) * (count * count);
            const uint64_t epsilonWhole = ((epsilon >> 16) * (count * count)) + (epsilonLow >> 16);
            const uint32_t epsilonFraction = static_cast<uint32_t>(epsilonLow & 0xFFFFu);

            for (std::size_t r = 0; r < Rows_; ++r)
            {
                const InputType* row_in  = input  + r * Features_;
                OutputType*      row_out = output + r * Features_;

                SumType sum = 0;
                SquaresType squares = 0;
                for (std::size_t i = 0; i < Features_; ++i)
                {
                    const int32_t x = static_cast<int32_t>(row_in[i]);
                    sum += x;
                    squares += static_cast<SquaresType>(static_cast<SumType>(x) * static_cast<SumType>(x));
                }

                // N^2 * variance. It is at most 2^62; modulo 2^64 the
                // subtraction gives it although the products may not fit.
                const uint64_t sum64 = static_cast<uint64_t>(static_cast<int64_t>(sum));
                const uint64_t spread = (count * static_cast<uint64_t>(squares)) - (sum64 * sum64);
                const detail::RowInverseRoot inverse = detail::RowInverseRoot::of(spread + epsilonWhole, epsilonFraction);

                for (std::size_t i = 0; i < Features_; ++i)
                {
                    // N * (x - mean), and its normalized value with 24
                    // fractional bits. |normalized| < 2^8, so the product
                    // below stays under 2^63.
                    const SumType deviation = static_cast<SumType>(static_cast<SumType>(Features_) * static_cast<SumType>(row_in[i])) - sum;
                    const uint64_t magnitude = static_cast<uint64_t>((deviation < 0) ? -static_cast<int64_t>(deviation) : static_cast<int64_t>(deviation));
                    const uint64_t product = magnitude * inverse.mantissa;
                    const uint64_t normalized = (inverse.exponent >= 31u)
                        ? (product << (inverse.exponent - 31u))
                        : (((product >> (30u - inverse.exponent)) + 1u) >> 1);
                    const int64_t weighted = ((deviation < 0) ? -static_cast<int64_t>(normalized) : static_cast<int64_t>(normalized)) *
                                             static_cast<int64_t>(scales[i]);

                    int32_t value = detail::limitedSum<int32_t>(
                        detail::scaleNormalized(weighted, multiplier, shift), offsets[i], zp_out);
                    if (value < lo) value = lo;
                    if (value > hi) value = hi;
                    row_out[i] = static_cast<OutputType>(value);
                }
            }
        }
    };

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

    /**
     * Host-side: quantize a float gamma vector to int16 with 14 - exponent
     * fractional bits, where exponent is the smallest that lets every value
     * fit. Pass the exponent on to buildQLayerNormOutputParams().
     *
     * Returns false for a value that is not finite.
     */
    inline bool quantizeLayerNormGamma(const float* gamma_real,
                                       std::size_t n,
                                       int16_t* gamma_int_out,
                                       int32_t& exponent);

    /**
     * Host-side: the same with 14 fractional bits, for values from -2 up to
     * just below 2. Returns false if one is outside that range.
     */
    inline bool quantizeLayerNormGamma(const float* gamma_real,
                                       std::size_t n,
                                       int16_t* gamma_int_out);

    /**
     * Host-side: quantize a float beta vector to int32 in the output scale.
     *
     * beta_int[i] = round(beta_real[i] / output_scale).
     *
     * Returns false for a scale that isUsableScale() refuses, or a beta that is
     * not finite.
     */
    inline bool quantizeLayerNormBeta(const float* beta_real,
                                      std::size_t n,
                                      float output_scale,
                                      int32_t* beta_int_out);

    /**
     * Host-side: build (output_multiplier, output_shift) for QLayerNorm1D.
     *
     * The ratio is 2^gamma_exponent / (2^28 * output_scale). gamma_exponent is
     * the one from quantizeLayerNormGamma(), or 0 if that was called without.
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQLayerNormOutputParams(float output_scale,
                                            int32_t gamma_exponent,
                                            int32_t& output_multiplier,
                                            int32_t& output_shift);

    inline bool buildQLayerNormOutputParams(float output_scale,
                                            int32_t& output_multiplier,
                                            int32_t& output_shift);

    /**
     * Host-side: epsilon / input_scale^2 with 16 fractional bits, for
     * epsilon_q16. Limited to 1/65536 at the small end, and to 2^30, the
     * largest variance of 16-bit values, at the other.
     */
    inline int64_t quantizeLayerNormEpsilon(float epsilon,
                                            float input_scale);

#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

} // namespace tinymind

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include <cmath>

namespace tinymind {

    namespace detail {
        inline bool quantizeLayerNormGammaAt(const float* gamma_real, std::size_t n, int16_t* gamma_int_out, int32_t exponent)
        {
            bool fits = true;
            for (std::size_t i = 0; i < n; ++i)
            {
                const double scaled = std::ldexp(static_cast<double>(gamma_real[i]), 14 - exponent);
                gamma_int_out[i] = static_cast<int16_t>(roundToRange(scaled, -32768, 32767));
                // A NaN fails both comparisons.
                fits = fits && (scaled > -32768.5) && (scaled < 32767.5);
            }
            return fits;
        }
    }

    inline bool quantizeLayerNormGamma(const float* gamma_real,
                                       std::size_t n,
                                       int16_t* gamma_int_out,
                                       int32_t& exponent)
    {
        float largest = 0.0f;
        bool finite = true;
        for (std::size_t i = 0; i < n; ++i)
        {
            const float magnitude = std::fabs(gamma_real[i]);
            finite = finite && std::isfinite(magnitude);
            largest = (magnitude > largest) ? magnitude : largest;
        }

        // largest < 2^exponent, so 14 - (exponent - 1) fractional bits fit,
        // unless the value rounds up to 32768.
        exponent = 0;
        if (finite && (largest > 0.0f))
        {
            int power;
            (void)std::frexp(largest, &power);
            exponent = static_cast<int32_t>(power) - 1;
            if (!detail::quantizeLayerNormGammaAt(gamma_real, n, gamma_int_out, exponent))
            {
                ++exponent;
            }
        }
        return detail::quantizeLayerNormGammaAt(gamma_real, n, gamma_int_out, exponent) && finite;
    }

    inline bool quantizeLayerNormGamma(const float* gamma_real,
                                       std::size_t n,
                                       int16_t* gamma_int_out)
    {
        return detail::quantizeLayerNormGammaAt(gamma_real, n, gamma_int_out, 0);
    }

    inline bool quantizeLayerNormBeta(const float* beta_real,
                                      std::size_t n,
                                      float output_scale,
                                      int32_t* beta_int_out)
    {
        bool usable = isUsableScale(output_scale);
        for (std::size_t i = 0; i < n; ++i)
        {
            usable = usable && std::isfinite(beta_real[i]);
            beta_int_out[i] = detail::roundToInt32(
                static_cast<double>(beta_real[i]) /
                static_cast<double>(output_scale));
        }
        return usable;
    }

    inline bool buildQLayerNormOutputParams(float output_scale,
                                            int32_t gamma_exponent,
                                            int32_t& output_multiplier,
                                            int32_t& output_shift)
    {
        const double ratio = std::ldexp(1.0, gamma_exponent - 28) /
            static_cast<double>(output_scale);
        quantizeMultiplier(ratio, output_multiplier, output_shift);
        return isUsableScale(output_scale);
    }

    inline bool buildQLayerNormOutputParams(float output_scale,
                                            int32_t& output_multiplier,
                                            int32_t& output_shift)
    {
        return buildQLayerNormOutputParams(output_scale, 0, output_multiplier, output_shift);
    }

    inline int64_t quantizeLayerNormEpsilon(float epsilon,
                                            float input_scale)
    {
        const double largest = static_cast<double>(static_cast<int64_t>(1) << 46);
        const double steps = static_cast<double>(epsilon) /
            (static_cast<double>(input_scale) * static_cast<double>(input_scale)) * 65536.0;
        // A NaN fails the first comparison.
        if (!(steps >= 1.0)) return 1;
        if (steps >= largest) return (static_cast<int64_t>(1) << 46) - 1;
        return static_cast<int64_t>(std::floor(steps + 0.5));
    }

} // namespace tinymind
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
