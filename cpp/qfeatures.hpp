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
#include "include/tinymind_isqrt.hpp"
#include "qmel.hpp"

#include <cstddef>
#include <cstdint>

/*
 * TINYMIND_FEATURES_NARROW_PRODUCTS picks how QTimeStats forms its sums of
 * cubes and fourth powers. 1: from 32-bit products only, splitting each
 * square into two 15-bit halves, with no more than two 64-bit sums per loop.
 * 0: from 32 x 32 -> 64-bit products, two loops. The sums, and every output, are the same
 * either way. It defaults on for Thumb-1 (ARMv6-M: Cortex-M0, M0+, M1),
 * which has no 64-bit multiply: there a 64-bit product is a library call and
 * a loop with more than one 64-bit sum spills its eight low registers.
 */
#ifndef TINYMIND_FEATURES_NARROW_PRODUCTS
#if defined(__ARM_ARCH_ISA_THUMB) && (__ARM_ARCH_ISA_THUMB == 1)
#define TINYMIND_FEATURES_NARROW_PRODUCTS 1
#else
#define TINYMIND_FEATURES_NARROW_PRODUCTS 0
#endif
#endif

/*
 * Integer feature extraction for vibration, IMU and other sensor windows:
 * the statistics a classifier or anomaly model is usually fed instead of raw
 * samples. Pure integer at runtime; freestanding-safe.
 *
 * QTimeStats<N> summarizes one window of N int16 samples:
 *
 *   mean, rms, stddev  the mean, the root mean square, and the standard
 *                      deviation (the RMS of the signal less its mean)
 *   peak               the largest |x - mean|
 *   peak_to_peak       max(x) - min(x)
 *   crest              peak / stddev
 *   skewness           the third standardized moment, as scipy.stats.skew
 *                      with its default bias=True
 *   kurtosis           excess kurtosis (the fourth standardized moment less
 *                      3), as scipy.stats.kurtosis with its defaults
 *                      (fisher=True, bias=True)
 *   zero_crossings     how often x - mean changes sign between neighbouring
 *                      samples (a sample equal to the mean counts as
 *                      positive)
 *
 * The level features (mean to peak_to_peak) are in sample units and the
 * ratios (crest, skewness, kurtosis) are plain numbers, all in Q(FracBits).
 * Mean, rms, stddev, peak, peak_to_peak and crest are exact up to the final
 * rounding (to nearest, halves up). Skewness and kurtosis come from exact
 * integer central moments (a 128-bit sum of fourth powers) and differ from
 * the exact value by the final rounding and a relative error near 2^-29
 * from the 31-bit ratio arithmetic. A window whose samples are all equal has
 * stddev, crest, skewness and kurtosis 0 (scipy returns NaN for the last
 * two).
 *
 * stddev also shows a stuck sensor, whose windows every layer computes on
 * without complaint. It is then near 0, but seldom exactly 0, because the
 * converter still adds a little noise. So compare it with a minimum: measure
 * a healthy sensor at rest, and set the minimum below its stddev and above
 * the noise of the converter alone. If the two are about the same, this
 * check cannot tell a stuck sensor from one at rest.
 *
 * QBandEnergies<N, NumBands> takes one frame through a window and QRFFT1D,
 * then reports, in Q(LogFracBits) natural-log units like
 * QLogMelSpectrogram:
 *
 *   band log energies  ln( sum of |X[k]|^2 over each band's bins )
 *   broadband          the same over the summary range [first_bin, last_bin]
 *   centroid           sum k |X[k]|^2 / sum |X[k]|^2 over the summary range,
 *                      in bins with 8 fractional bits (Hz = bin * rate / N)
 *   peak_bin           the bin of the summary range with the most power (the
 *                      lowest such bin on a tie)
 *
 * with X = DFT((x / 32768) (w / 32768)): samples read as int16 / 32768
 * (full scale 1.0) and the window w in Q1.15, so |X[k]|^2 is the power
 * spectrum numpy computes as abs(rfft(x / 32768 * w / 32768))**2. The bands are rectangular, each a run of
 * FFT bins (band_start, band_length), so they may be linear, log-spaced,
 * placed around a machine's running speed, or any other layout; mel bands
 * are QLogMelSpectrogram's. The frame is block-scaled to full range before
 * the int16 FFT, as in QLogMelSpectrogram, so a quiet frame keeps its
 * resolution. A band with no power, and any band below log_floor, reads
 * log_floor.
 *
 * Tables are built on the host: buildQHannWindow (qmel.hpp),
 * buildQFFTTwiddles (qcalibration.hpp), and the band tables from bin edges
 * (buildQBandsFromEdges), from frequencies (buildQBandEdgesFromHz) or
 * log-spaced (buildQLogSpacedBandEdges). apps/features/tinymind_features.py
 * computes every feature here bit for bit in Python, for training on the
 * host.
 */

namespace tinymind {

    /**
     * QTimeStats' outputs; see the file comment. Every field but
     * zero_crossings is in the Q(FracBits) of the QTimeStats that wrote it.
     */
    struct QTimeStatsResult
    {
        int32_t mean;
        int32_t rms;
        int32_t stddev;
        int32_t peak;
        int32_t peak_to_peak;
        int32_t crest;
        int32_t skewness;
        int32_t kurtosis;
        uint32_t zero_crossings;
    };

    namespace qfeatures_detail {

        using ::tinymind::detail::isqrt32;

        /**
         * floor(sqrt(x)): the root of the high word, then the low word's
         * bits two at a time. The root stays below 2^32 and the remainder
         * at most twice the root, so only the remainder and the trial
         * value need 64 bits. A 64-bit digit-by-digit loop took twice as
         * long on the Cortex-M0+ (1,342 cycles against 658) and a third
         * longer on the Cortex-M4.
         */
        TINYMIND_NOINLINE inline uint64_t isqrt64(uint64_t x)
        {
            const uint32_t high = static_cast<uint32_t>(x >> 32);
            uint32_t low = static_cast<uint32_t>(x);
            uint32_t remainder = 0;
            if (high == 0u)
            {
                return isqrt32(low, remainder);
            }
            uint32_t root = isqrt32(high, remainder);
            uint64_t rest = remainder;
            // Kept rolled: GCC -O3 unrolls the 16 steps into 1 KB of Thumb-1
            // code, 800 bytes more for 1% of QTimeStats' time on the
            // Cortex-M0+.
#pragma GCC unroll 1
            for (int32_t step = 0; step < 16; ++step)
            {
                rest = (rest << 2) | (low >> 30);
                low <<= 2;
                const uint64_t trial = (static_cast<uint64_t>(root) << 2) | 1u;
                root <<= 1;
                if (rest >= trial)
                {
                    rest -= trial;
                    root |= 1u;
                }
            }
            return root;
        }

        /**
         * sqrt(v) rounded to nearest (halves up) from quarter = floor(4 v):
         * r = floor(sqrt(v)) = isqrt(floor(v)), and sqrt(v) >= r + 1/2
         * exactly when 4 v >= 4 r^2 + 4 r + 1, which, the right side being
         * an integer, holds exactly when floor(4 v) does.
         */
        inline uint64_t roundSqrtFromQuarter(uint64_t quarter)
        {
            const uint64_t r = isqrt64(quarter >> 2);
            return (quarter >= 4u * r * r + 4u * r + 1u) ? r + 1u : r;
        }

        /**
         * floor(num * 2^frac / den) for den > 0 and den < 2^63, by long
         * division; the caller guarantees the result fits 64 bits.
         */
        TINYMIND_NOINLINE inline uint64_t divFrac(uint64_t num, uint64_t den, int32_t frac)
        {
            uint64_t q = num / den;
            uint64_t r = num % den;
            for (int32_t i = 0; i < frac; ++i)
            {
                r <<= 1;
                q <<= 1;
                if (r >= den)
                {
                    r -= den;
                    q |= 1u;
                }
            }
            return q;
        }

        /**
         * round(num / den) for den > 0, halves rounded up (toward +inf).
         */
        inline int64_t roundDivSigned(int64_t num, int64_t den)
        {
            const int64_t a = 2 * num + den;
            const int64_t b = 2 * den;
            int64_t q = a / b;
            if ((a % b != 0) && (a < 0))
            {
                --q;
            }
            return q;
        }

        /**
         * A non-negative value m * 2^e with m below 2^31: wide enough that
         * the product of two fits 64 bits, for the moment ratios whose
         * numerators and denominators outgrow 64 bits.
         */
        struct Scaled31
        {
            uint64_t m;
            int32_t e;
        };

        /**
         * x truncated to its top 31 bits.
         */
        inline Scaled31 scaled31(uint64_t x)
        {
            const int32_t bits = 64 - qmel_detail::countLeadingZeros64(x);
            const int32_t shift = (bits > 31) ? bits - 31 : 0;
            Scaled31 s;
            s.m = x >> shift;
            s.e = shift;
            return s;
        }

        TINYMIND_NOINLINE inline Scaled31 multiply(const Scaled31& a, const Scaled31& b)
        {
            Scaled31 s = scaled31(a.m * b.m);
            s.e += a.e + b.e;
            return s;
        }

        /**
         * floor(a / b * 2^frac) for b nonzero.
         */
        TINYMIND_NOINLINE inline uint64_t ratioFrac(const Scaled31& a, const Scaled31& b, int32_t frac)
        {
            const int32_t k = a.e - b.e + frac;
            if (k >= 0)
            {
                return divFrac(a.m, b.m, k);
            }
            return (k <= -64) ? 0u : ((a.m / b.m) >> (-k));
        }

        /**
         * An unsigned 128-bit value, for the exact central moments. Portable
         * (32-bit Arm compilers have no __int128) and used a handful of
         * times per window.
         */
        struct U128
        {
            uint64_t hi;
            uint64_t lo;
        };

        TINYMIND_NOINLINE inline U128 multiply64(uint64_t a, uint64_t b)
        {
            const uint64_t mask = 0xFFFFFFFFull;
            const uint64_t a0 = a & mask;
            const uint64_t a1 = a >> 32;
            const uint64_t b0 = b & mask;
            const uint64_t b1 = b >> 32;
            const uint64_t p00 = a0 * b0;
            const uint64_t p01 = a0 * b1;
            const uint64_t p10 = a1 * b0;
            const uint64_t mid = (p00 >> 32) + (p01 & mask) + (p10 & mask);
            U128 r;
            r.lo = (p00 & mask) | (mid << 32);
            r.hi = a1 * b1 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
            return r;
        }

        inline U128 add128(const U128& a, const U128& b)
        {
            U128 r;
            r.lo = a.lo + b.lo;
            r.hi = a.hi + b.hi + ((r.lo < a.lo) ? 1u : 0u);
            return r;
        }

        inline U128 add128(const U128& a, uint64_t b)
        {
            U128 r;
            r.lo = a.lo + b;
            r.hi = a.hi + ((r.lo < b) ? 1u : 0u);
            return r;
        }

        /**
         * a * b for a product below 2^128.
         */
        inline U128 multiply128(const U128& a, uint64_t b)
        {
            U128 r = multiply64(a.lo, b);
            r.hi += a.hi * b;
            return r;
        }

        inline bool less128(const U128& a, const U128& b)
        {
            return (a.hi < b.hi) || ((a.hi == b.hi) && (a.lo < b.lo));
        }

        /**
         * a - b for a >= b.
         */
        inline U128 subtract128(const U128& a, const U128& b)
        {
            U128 r;
            r.lo = a.lo - b.lo;
            r.hi = a.hi - b.hi - ((a.lo < b.lo) ? 1u : 0u);
            return r;
        }

        /**
         * A signed sum of 128-bit terms, kept as the total of the positive
         * terms and the total of the negative ones.
         */
        struct SignedSum128
        {
            U128 positive;
            U128 negative;

            SignedSum128()
            {
                positive.hi = 0;
                positive.lo = 0;
                negative.hi = 0;
                negative.lo = 0;
            }

            void add(const U128& magnitude, bool isNegative)
            {
                if (isNegative)
                {
                    negative = add128(negative, magnitude);
                }
                else
                {
                    positive = add128(positive, magnitude);
                }
            }

            bool isNegative() const
            {
                return less128(positive, negative);
            }

            U128 magnitude() const
            {
                return isNegative() ? subtract128(negative, positive) : subtract128(positive, negative);
            }
        };

        /**
         * x truncated to its top 31 bits.
         */
        TINYMIND_NOINLINE inline Scaled31 scaled31(const U128& x)
        {
            if (x.hi == 0u)
            {
                return scaled31(x.lo);
            }
            const int32_t shift = 33 + (64 - qmel_detail::countLeadingZeros64(x.hi));
            Scaled31 s;
            s.m = (shift >= 64) ? (x.hi >> (shift - 64)) : ((x.hi << (64 - shift)) | (x.lo >> shift));
            s.e = shift;
            return s;
        }

        inline uint64_t magnitude64(int64_t v)
        {
            return (v < 0) ? (static_cast<uint64_t>(0) - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
        }

        /**
         * a * b modulo 2^128. As unsigned 64-bit values a and b read a +
         * 2^64 [a < 0] and b + 2^64 [b < 0], so their product is a b plus
         * 2^64 (a [b < 0] + b [a < 0]) modulo 2^128.
         */
        inline U128 multiplySigned(int64_t a, int64_t b)
        {
            const uint64_t ua = static_cast<uint64_t>(a);
            const uint64_t ub = static_cast<uint64_t>(b);
            U128 r = multiply64(ua, ub);
            r.hi -= ((b < 0) ? ua : 0u) + ((a < 0) ? ub : 0u);
            return r;
        }

        /**
         * QTimeStats' outputs from pass 1's sums: everything but skewness,
         * kurtosis and zero_crossings. Returns true, having set those too,
         * when every sample is equal. Out of line and shared by every
         * QTimeStats: it runs once per window.
         */
        TINYMIND_NOINLINE inline bool timeStatsLevels(uint32_t count, int32_t frac, int32_t sum, int64_t sumSquares,
                                                      int32_t lowest, int32_t highest, QTimeStatsResult& out)
        {
            // N (x - mean) = N x - sum is exact and at most 2^30 in
            // magnitude; maxDeviation is its largest magnitude. N^2 times
            // the variance is N sumSquares - sum^2, exactly.
            const int32_t n = static_cast<int32_t>(count);
            const int32_t maxDeviation = ((n * highest - sum) > (sum - n * lowest)) ? (n * highest - sum)
                                                                                    : (sum - n * lowest);
            const uint64_t centredSquares = static_cast<uint64_t>(static_cast<int64_t>(count) * sumSquares
                                                                  - static_cast<int64_t>(sum) * static_cast<int64_t>(sum));
            const uint64_t count64 = static_cast<uint64_t>(count);
            const int32_t quarterFrac = 2 * frac + 2;
            const int64_t one = static_cast<int64_t>(1) << frac;

            out.mean = static_cast<int32_t>(roundDivSigned(static_cast<int64_t>(sum) * one, static_cast<int64_t>(count)));
            out.rms = static_cast<int32_t>(roundSqrtFromQuarter(
                divFrac(static_cast<uint64_t>(sumSquares), count64, quarterFrac)));
            out.stddev = static_cast<int32_t>(roundSqrtFromQuarter(divFrac(centredSquares, count64 * count64, quarterFrac)));
            out.peak = static_cast<int32_t>(roundDivSigned(static_cast<int64_t>(maxDeviation) * one,
                                                           static_cast<int64_t>(count)));
            out.peak_to_peak = (highest - lowest) * static_cast<int32_t>(one);

            // centredSquares is 0 exactly when every sample is equal; the
            // test on it also shows the divisions below never see 0.
            if ((highest == lowest) || (centredSquares == 0u))
            {
                out.crest = 0;
                out.skewness = 0;
                out.kurtosis = 0;
                out.zero_crossings = 0;
                return true;
            }

            // crest^2 = maxDeviation^2 / (N^2 variance).
            const uint64_t maxSquared = static_cast<uint64_t>(maxDeviation) * static_cast<uint64_t>(maxDeviation);
            out.crest = static_cast<int32_t>(roundSqrtFromQuarter(divFrac(maxSquared, centredSquares, quarterFrac)));
            return false;
        }

        /**
         * QTimeStats' skewness and kurtosis from the power sums t1..t4 of
         * c = x - p, p the mean rounded to an integer. Out of line and
         * shared like timeStatsLevels.
         *
         * The central moments of c, exactly (|t1| <= N / 2, as c's mean is
         * within half a unit of 0):
         *   a2 = N^2 m2 = N t2 - t1^2
         *   a3 = N^3 m3 = N^2 t3 - 3 N t2 t1 + 2 t1^3
         *   a4 = N^4 m4 = N^3 t4 - 4 N^2 t3 t1 + 6 N t2 t1^2 - 3 t1^4
         * so that kurtosis + 3 = a4 / a2^2 and skewness^2 = a3^2 / a2^3.
         * With |c| < 2^16 and N <= 2^14 every term is below 2^121.
         */
        TINYMIND_NOINLINE inline void timeStatsShape(uint32_t count, int32_t frac, int32_t t1, uint64_t t2, int64_t t3,
                                                     const U128& t4, QTimeStatsResult& out)
        {
            const uint64_t n = static_cast<uint64_t>(count);
            const uint64_t t1Magnitude = magnitude64(t1);
            const bool t1Negative = (t1 < 0);
            const bool t3Negative = (t3 < 0);
            const uint64_t t3Magnitude = magnitude64(t3);
            const uint64_t a2 = n * t2 - t1Magnitude * t1Magnitude;

            SignedSum128 a3;
            a3.add(multiply64(n * n, t3Magnitude), t3Negative);
            a3.add(multiply64(3u * n * t1Magnitude, t2), !t1Negative);
            a3.add(multiply64(2u * t1Magnitude * t1Magnitude, t1Magnitude), t1Negative);

            SignedSum128 a4;
            a4.add(multiply128(t4, n * n * n), false);
            a4.add(multiply64(4u * n * n * t1Magnitude, t3Magnitude), t3Negative == t1Negative);
            a4.add(multiply64(6u * n * t1Magnitude * t1Magnitude, t2), false);
            a4.add(multiply64(3u * t1Magnitude * t1Magnitude, t1Magnitude * t1Magnitude), true);

            const Scaled31 s2 = scaled31(a2);
            const Scaled31 s2Squared = multiply(s2, s2);

            // Kurtosis, rounded half up from frac + 1 fractional bits.
            const uint64_t pearson = ratioFrac(scaled31(a4.magnitude()), s2Squared, frac + 1);
            out.kurtosis = static_cast<int32_t>((pearson + 1u) >> 1) - 3 * (static_cast<int32_t>(1) << frac);

            // Skewness: the square root of a3^2 / a2^3, with a3's sign.
            const Scaled31 s3 = scaled31(a3.magnitude());
            const uint64_t skewQuarter = ratioFrac(multiply(s3, s3), multiply(s2Squared, s2), 2 * frac + 2);
            const int32_t skewMagnitude = static_cast<int32_t>(roundSqrtFromQuarter(skewQuarter));
            out.skewness = a3.isNegative() ? -skewMagnitude : skewMagnitude;
        }

        /**
         * The power sums t1..t4 timeStatsShape takes.
         */
        struct CentredSums
        {
            int32_t t1;
            uint64_t t2;
            int64_t t3;
            U128 t4;
        };

        /**
         * timeStatsShape's t1..t4 from the power sums of the samples
         * themselves, S1..S4 (S3 and S4 exact, S4 in 128 bits). With p the
         * mean rounded to an integer, the sums of c = x - p follow by the
         * binomial theorem:
         *   t1 = S1 - N p
         *   t2 = S2 - 2 p S1 + N p^2
         *   t3 = S3 - 3 p S2 + 3 p^2 S1 - N p^3
         *   t4 = S4 - 4 p S3 + 6 p^2 S2 - 4 p^3 S1 + N p^4
         * Each is computed modulo 2^64 (t2, t3) or 2^128 (t4), and each true
         * value fits (|t3| < 2^62, t4 < 2^78), so the wrapped arithmetic
         * gives it exactly. Out of line and shared like timeStatsLevels.
         */
        TINYMIND_NOINLINE inline void timeStatsCentre(uint32_t count, int32_t sum, int64_t sumSquares, int64_t sumCubes,
                                                      const U128& sumFourths, CentredSums& out)
        {
            const int64_t n = static_cast<int64_t>(count);
            const int64_t p = roundDivSigned(static_cast<int64_t>(sum), n);
            const int64_t p2 = p * p;
            const uint64_t un = static_cast<uint64_t>(n);
            const uint64_t up = static_cast<uint64_t>(p);
            const uint64_t s1 = static_cast<uint64_t>(static_cast<int64_t>(sum));
            const uint64_t s2 = static_cast<uint64_t>(sumSquares);

            out.t1 = sum - static_cast<int32_t>(n * p);
            out.t2 = s2 - 2u * up * s1 + un * up * up;
            out.t3 = static_cast<int64_t>(static_cast<uint64_t>(sumCubes) - 3u * up * s2 + 3u * up * up * s1
                                          - un * up * up * up);
            U128 t4 = add128(sumFourths, multiplySigned(-4 * p, sumCubes));
            t4 = add128(t4, multiplySigned(6 * p2, sumSquares));
            t4 = add128(t4, multiplySigned(-4 * p2 * p, static_cast<int64_t>(sum)));
            out.t4 = add128(t4, multiplySigned(n, p2 * p2));
        }

        /**
         * How often x - mean changes sign: n x - sum >= 0 exactly when
         * x >= ceil(sum / n).
         */
        template<std::size_t N>
        uint32_t zeroCrossings(const int16_t* x, int32_t sum)
        {
            const int32_t n = static_cast<int32_t>(N);
            const int32_t threshold = (sum >= 0) ? (sum + n - 1) / n : -((-sum) / n);
            uint32_t crossings = 0;
            uint32_t previous = (static_cast<int32_t>(x[0]) >= threshold) ? 1u : 0u;
            for (std::size_t i = 1; i < N; ++i)
            {
                const uint32_t current = (static_cast<int32_t>(x[i]) >= threshold) ? 1u : 0u;
                crossings += current ^ previous;
                previous = current;
            }
            return crossings;
        }

        /**
         * The sum of x^3. Narrow: x^3 = (x h) 2^15 + x l with x^2 = h 2^15 +
         * l, h <= 2^15 and l < 2^15, so |x h| and |x l| are at most 2^30
         * and two of either fit an int32.
         */
        template<std::size_t N, bool Narrow>
        int64_t sumCubes(const int16_t* x)
        {
            if (!Narrow)
            {
                int64_t sum = 0;
                for (std::size_t i = 0; i < N; ++i)
                {
                    const int32_t v = static_cast<int32_t>(x[i]);
                    sum += static_cast<int64_t>(v) * static_cast<int64_t>(v * v);
                }
                return sum;
            }
            int64_t high = 0;
            int64_t low = 0;
            std::size_t i = 0;
            for (; i + 2 <= N; i += 2)
            {
                const int32_t v0 = static_cast<int32_t>(x[i]);
                const int32_t v1 = static_cast<int32_t>(x[i + 1]);
                const uint32_t q0 = static_cast<uint32_t>(v0 * v0);
                const uint32_t q1 = static_cast<uint32_t>(v1 * v1);
                high += v0 * static_cast<int32_t>(q0 >> 15) + v1 * static_cast<int32_t>(q1 >> 15);
                low += v0 * static_cast<int32_t>(q0 & 0x7FFFu) + v1 * static_cast<int32_t>(q1 & 0x7FFFu);
            }
            if (i < N)
            {
                const int32_t v0 = static_cast<int32_t>(x[i]);
                const uint32_t q0 = static_cast<uint32_t>(v0 * v0);
                const int32_t high0 = v0 * static_cast<int32_t>(q0 >> 15);
                const int32_t low0 = v0 * static_cast<int32_t>(q0 & 0x7FFFu);
                high += high0;
                low += low0;
            }
            return high * 32768 + low;
        }

        /**
         * One of the three narrow sums that make up the sum of x^4: with
         * x^2 = h 2^15 + l as in sumCubes, Term 0 sums h^2, 1 sums h l and
         * 2 sums l^2. Each product is at most 2^30, so two fit a uint32. A
         * loop per sum keeps one 64-bit sum in registers on Thumb-1.
         */
        template<std::size_t N, int Term>
        uint64_t sumFourthsPart(const int16_t* x)
        {
            uint64_t sum = 0;
            std::size_t i = 0;
            for (; i + 2 <= N; i += 2)
            {
                const int32_t v0 = static_cast<int32_t>(x[i]);
                const int32_t v1 = static_cast<int32_t>(x[i + 1]);
                const uint32_t q0 = static_cast<uint32_t>(v0 * v0);
                const uint32_t q1 = static_cast<uint32_t>(v1 * v1);
                const uint32_t h0 = q0 >> 15;
                const uint32_t l0 = q0 & 0x7FFFu;
                const uint32_t h1 = q1 >> 15;
                const uint32_t l1 = q1 & 0x7FFFu;
                sum += (Term == 0) ? h0 * h0 + h1 * h1 : ((Term == 1) ? h0 * l0 + h1 * l1 : l0 * l0 + l1 * l1);
            }
            if (i < N)
            {
                const int32_t v0 = static_cast<int32_t>(x[i]);
                const uint32_t q0 = static_cast<uint32_t>(v0 * v0);
                const uint32_t h0 = q0 >> 15;
                const uint32_t l0 = q0 & 0x7FFFu;
                sum += (Term == 0) ? h0 * h0 : ((Term == 1) ? h0 * l0 : l0 * l0);
            }
            return sum;
        }

        /**
         * The sum of x^4, below 2^74. Wide: x^4 <= 2^60, so eight fit a
         * uint64 before each block is added to the 128-bit total. Narrow:
         * h^2 2^30 + h l 2^16 + l^2 from sumFourthsPart.
         */
        template<std::size_t N, bool Narrow>
        U128 sumFourths(const int16_t* x)
        {
            U128 total;
            total.hi = 0;
            total.lo = 0;
            if (!Narrow)
            {
                std::size_t i = 0;
                while (i < N)
                {
                    const std::size_t end = (N - i > 8u) ? i + 8u : N;
                    uint64_t block = 0;
                    for (; i < end; ++i)
                    {
                        const int32_t v = static_cast<int32_t>(x[i]);
                        const uint64_t q = static_cast<uint32_t>(v * v);
                        block += q * q;
                    }
                    total = add128(total, block);
                }
                return total;
            }
            const uint64_t hh = sumFourthsPart<N, 0>(x);
            const uint64_t hl = sumFourthsPart<N, 1>(x);
            const uint64_t ll = sumFourthsPart<N, 2>(x);
            total.hi = hh >> 34;
            total.lo = hh << 30;
            U128 middle;
            middle.hi = hl >> 48;
            middle.lo = hl << 16;
            return add128(add128(total, middle), ll);
        }

    } // namespace qfeatures_detail

    /**
     * Time-domain statistics of one window of N int16 samples (see the file
     * comment). One pass over the window for the sum, the sum of squares,
     * the minimum and the maximum, then one for the zero crossings and one for
     * the sum of cubes, and one (or, with TINYMIND_FEATURES_NARROW_PRODUCTS,
     * three) for the sum of fourth powers; skewness and kurtosis come from
     * those sums, exactly.
     *
     * N        : window length, 2 to 16384 (any length, not only powers of two)
     * FracBits : fractional bits of the outputs, 0 to 14 (default 8)
     */
    template<std::size_t N, int FracBits = 8>
    struct QTimeStats
    {
        static constexpr std::size_t WindowLength = N;
        static constexpr int Frac = FracBits;

        static_assert(N >= 2 && N <= 16384, "Window length must be 2 to 16384.");
        static_assert(FracBits >= 0 && FracBits <= 14, "FracBits must be in 0..14.");

        void forward(const int16_t* x, QTimeStatsResult& out) const
        {
            // Pass 1. |sum| <= 2^14 * 2^15, so it stays in 32 bits.
            int32_t sum = 0;
            int64_t sumSquares = 0;
            int32_t lowest = static_cast<int32_t>(x[0]);
            int32_t highest = lowest;
            for (std::size_t i = 0; i < N; ++i)
            {
                const int32_t v = static_cast<int32_t>(x[i]);
                sum += v;
                sumSquares += static_cast<int64_t>(v * v);
                lowest = (v < lowest) ? v : lowest;
                highest = (v > highest) ? v : highest;
            }

            if (qfeatures_detail::timeStatsLevels(static_cast<uint32_t>(N), FracBits, sum, sumSquares, lowest, highest,
                                                  out))
            {
                return;
            }

            const bool narrow = (TINYMIND_FEATURES_NARROW_PRODUCTS != 0);
            out.zero_crossings = qfeatures_detail::zeroCrossings<N>(x, sum);
            qfeatures_detail::CentredSums centred;
            qfeatures_detail::timeStatsCentre(static_cast<uint32_t>(N), sum, sumSquares,
                                              qfeatures_detail::sumCubes<N, narrow>(x),
                                              qfeatures_detail::sumFourths<N, narrow>(x), centred);
            qfeatures_detail::timeStatsShape(static_cast<uint32_t>(N), FracBits, centred.t1, centred.t2, centred.t3,
                                             centred.t4, out);
        }
    };

    /**
     * Caller-owned scratch for QBandEnergies<N, ...>::forward: the
     * block-scaled frame and the FFT's bins, the same layout as
     * QLogMelSpectrogram's.
     */
    template<std::size_t N>
    using QSpectrumWorkspace = QMelWorkspace<N>;

    /**
     * QBandEnergies' summary of the power spectrum over [first_bin,
     * last_bin]; see the file comment.
     */
    struct QSpectralSummary
    {
        int16_t broadband;
        uint16_t peak_bin;
        uint32_t centroid;
    };

    /**
     * Log energies in rectangular bands of one frame's power spectrum, and a
     * summary of the spectrum (see the file comment).
     *
     * N           : frame and FFT length, a power of two (at least 4)
     * NumBands    : bands
     * LogFracBits : fractional bits of the int16 log outputs (default 8)
     *
     * Fields (tables host-built, typically constexpr arrays in flash):
     *   window       N Q1.15 values (buildQHannWindow, or all 32767 for none)
     *   twiddle_cos / twiddle_sin  N / 2 Q1.15 values each (buildQFFTTwiddles(N))
     *   band_start / band_length   NumBands entries: each band's first FFT
     *                bin and how many bins it covers
     *   first_bin / last_bin       the summary range, inclusive
     *                Bins past the last one, N / 2, count as 0 in both.
     *   log_floor    the smallest log output, in Q(LogFracBits)
     */
    template<std::size_t N, std::size_t NumBands, int LogFracBits = 8>
    struct QBandEnergies
    {
        static constexpr std::size_t FrameLength = N;
        static constexpr std::size_t NumBins = N / 2 + 1;
        static constexpr std::size_t Bands = NumBands;
        static constexpr int FracBits = LogFracBits;

        static_assert((N & (N - 1)) == 0 && N >= 4 && N <= 16384, "Frame length must be a power of two, 4 to 16384.");
        static_assert(NumBands > 0, "At least one band.");
        static_assert(LogFracBits >= 0 && LogFracBits <= 14, "LogFracBits must be in 0..14.");

        const int16_t* window;
        const int16_t* twiddle_cos;
        const int16_t* twiddle_sin;
        const uint16_t* band_start;
        const uint16_t* band_length;
        uint16_t first_bin;
        uint16_t last_bin;
        int16_t log_floor;

        /**
         * frame: N int16 samples. log_energy: NumBands outputs.
         */
        void forward(const int16_t* frame, int16_t* log_energy, QSpectralSummary& summary,
                     QSpectrumWorkspace<N>& workspace) const
        {
            const int16_t* const w = window;
            const int32_t floorValue = static_cast<int32_t>(log_floor);

            // Pass 1: the largest |x w|, which sets the block scale. The
            // product is below 2^30 in magnitude, so it is exact in 32 bits.
            uint32_t maxAbs = 0;
            for (std::size_t i = 0; i < N; ++i)
            {
                const int32_t z = static_cast<int32_t>(frame[i]) * static_cast<int32_t>(w[i]);
                const uint32_t magnitude = static_cast<uint32_t>((z < 0) ? -z : z);
                maxAbs = (magnitude > maxAbs) ? magnitude : maxAbs;
            }

            summary.peak_bin = first_bin;
            summary.centroid = 0;
            if (maxAbs == 0u)
            {
                for (std::size_t m = 0; m < NumBands; ++m)
                {
                    log_energy[m] = static_cast<int16_t>(floorValue);
                }
                summary.broadband = static_cast<int16_t>(floorValue);
                return;
            }

            // Pass 2: u = x w 2^-shift, the largest |u| in [2^14, 2^15).
            const int32_t shift = (31 - qmel_detail::countLeadingZeros32(maxAbs)) - 14;
            for (std::size_t i = 0; i < N; ++i)
            {
                const int32_t z = static_cast<int32_t>(frame[i]) * static_cast<int32_t>(w[i]);
                workspace.frame[i] = static_cast<int16_t>((shift >= 0) ? (z >> shift) : (z * (1 << -shift)));
            }

            QRFFT1D<N> fft;
            fft.twiddle_cos = twiddle_cos;
            fft.twiddle_sin = twiddle_sin;
            fft.forward(workspace.frame, workspace.real, workspace.imag);

            // In float terms u = (x / 32768) (w / 32768) 2^(30 - shift) and
            // the FFT divides by N, so a bin's power is |X|^2 2^(60 - 2 shift) / N^2
            // and log2 |X|^2 = log2(P) - 60 + 2 shift + 2 log2(N).
            const int64_t offsetQ30 = static_cast<int64_t>(
                2 * static_cast<int32_t>(qfft_detail::Log2<N>::value) - 60 + 2 * shift) * (static_cast<int64_t>(1) << 30);

            for (std::size_t m = 0; m < NumBands; ++m)
            {
                const std::size_t start = band_start[m];
                const std::size_t length = qmel_detail::binsPresent(start, band_length[m], NumBins);
                uint64_t energy = 0;
                for (std::size_t j = 0; j < length; ++j)
                {
                    energy += binPower(workspace, start + j);
                }
                log_energy[m] = logEnergy(energy, offsetQ30, floorValue);
            }

            uint64_t total = 0;
            uint64_t moment = 0;
            uint32_t peakPower = 0;
            uint16_t peakBin = first_bin;
            const std::size_t last = (last_bin < NumBins) ? last_bin : (NumBins - 1u);
            for (std::size_t k = first_bin; k <= last; ++k)
            {
                const uint32_t power = binPower(workspace, k);
                total += power;
                moment += static_cast<uint64_t>(power) * static_cast<uint64_t>(k);
                if (power > peakPower)
                {
                    peakPower = power;
                    peakBin = static_cast<uint16_t>(k);
                }
            }
            summary.broadband = logEnergy(total, offsetQ30, floorValue);
            summary.peak_bin = peakBin;
            if (total != 0u)
            {
                summary.centroid = static_cast<uint32_t>((qfeatures_detail::divFrac(moment, total, 9) + 1u) >> 1);
            }
        }

    private:
        static uint32_t binPower(const QSpectrumWorkspace<N>& workspace, std::size_t k)
        {
            const int32_t re = static_cast<int32_t>(workspace.real[k]);
            const int32_t im = static_cast<int32_t>(workspace.imag[k]);
            return static_cast<uint32_t>(re * re) + static_cast<uint32_t>(im * im);
        }

        static int16_t logEnergy(uint64_t energy, int64_t offsetQ30, int32_t floorValue)
        {
            int32_t out = floorValue;
            if (energy != 0u)
            {
                const int32_t value = qmel_detail::naturalLogFromLog2Q30<LogFracBits>(
                    qmel_detail::log2Q30(energy) + offsetQ30);
                out = (value < floorValue) ? floorValue : value;
                out = (out > 32767) ? 32767 : out;
            }
            return static_cast<int16_t>(out);
        }
    };

    /**
     * QBandEnergies' band tables from num_bands + 1 increasing bin edges:
     * band m covers bins edges[m] to edges[m + 1] - 1. Integer only, so it
     * also builds tables on the device.
     */
    inline void buildQBandsFromEdges(const uint16_t* edges, std::size_t num_bands,
                                     uint16_t* band_start, uint16_t* band_length)
    {
        for (std::size_t m = 0; m < num_bands; ++m)
        {
            band_start[m] = edges[m];
            band_length[m] = static_cast<uint16_t>((edges[m + 1] > edges[m]) ? (edges[m + 1] - edges[m]) : 0);
        }
    }

} // namespace tinymind

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include <cmath>

namespace tinymind {

    /**
     * Bin edges for bands with edges at the frequencies edges_hz[0 ..
     * count - 1], for an n_fft-point FFT at sample_rate: a band from f_lo
     * to f_hi covers the bins whose frequency k * sample_rate / n_fft lies
     * in [f_lo, f_hi), so edge e becomes ceil(e * n_fft / sample_rate),
     * limited to n_fft / 2 + 1 (and to 65,535); an edge below 0 becomes 0,
     * and an infinite one the limit. Pass count = num_bands + 1 and give the
     * result to buildQBandsFromEdges. Returns false, and sets every edge to
     * 0, which makes every band empty, if sample_rate is not finite and
     * above 0, or if an edge is a NaN or lower than the one before it.
     */
    inline bool buildQBandEdgesFromHz(std::size_t n_fft, double sample_rate, const double* edges_hz,
                                      std::size_t count, uint16_t* edges)
    {
        const std::size_t bins = n_fft / 2 + 1;
        const double limit = (bins < 65535u) ? static_cast<double>(bins) : 65535.0;
        bool usable = (sample_rate > 0.0) && std::isfinite(sample_rate);
        for (std::size_t i = 0; i < count; ++i)
        {
            usable = usable && !std::isnan(edges_hz[i]) && ((i == 0u) || (edges_hz[i] >= edges_hz[i - 1u]));
        }
        for (std::size_t i = 0; i < count; ++i)
        {
            if (!usable)
            {
                edges[i] = 0;
                continue;
            }
            double bin = std::ceil(edges_hz[i] * static_cast<double>(n_fft) / sample_rate);
            bin = (bin > 0.0) ? bin : 0.0; // a NaN too
            bin = (bin > limit) ? limit : bin;
            edges[i] = static_cast<uint16_t>(bin);
        }
        return usable;
    }

    /**
     * num_bands + 1 bin edges spaced geometrically from first_bin (at least
     * 1) to end_bin (one past the last bin), each band at least one bin
     * wide: edge j is round(first_bin * (end_bin / first_bin)^(j / num_bands)),
     * pushed up past the edge before it, and then, from the top down,
     * pulled below the edge after it. Returns false, and writes nothing, if
     * there is no such table: for 0 bands, a first_bin of 0, more bands than
     * bins, or an end_bin above 65,535.
     */
    inline bool buildQLogSpacedBandEdges(std::size_t first_bin, std::size_t end_bin, std::size_t num_bands,
                                         uint16_t* edges)
    {
        if ((num_bands == 0u) || (first_bin == 0u) || (end_bin > 65535u) || (end_bin < first_bin) ||
            (end_bin - first_bin < num_bands))
        {
            return false;
        }
        const double low = static_cast<double>(first_bin);
        const double ratio = static_cast<double>(end_bin) / low;
        edges[0] = static_cast<uint16_t>(first_bin);
        for (std::size_t j = 1; j < num_bands; ++j)
        {
            const double e = std::floor(low * std::pow(ratio, static_cast<double>(j) / static_cast<double>(num_bands)) + 0.5);
            const std::size_t edge = static_cast<std::size_t>(e);
            const std::size_t minimum = static_cast<std::size_t>(edges[j - 1]) + 1u;
            const std::size_t pushed = (edge < minimum) ? minimum : edge;
            // The second loop lowers an edge past end_bin; it only has to fit.
            edges[j] = static_cast<uint16_t>((pushed > end_bin) ? end_bin : pushed);
        }
        edges[num_bands] = static_cast<uint16_t>(end_bin);
        for (std::size_t j = num_bands - 1; j > 0; --j)
        {
            const uint16_t maximum = static_cast<uint16_t>(edges[j + 1] - 1u);
            edges[j] = (edges[j] > maximum) ? maximum : edges[j];
        }
        return true;
    }

} // namespace tinymind
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
