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

/*
 * Phase 14 SIMD backend: x86 AVX2.
 *
 * Gate: TINYMIND_ENABLE_SIMD_AVX2.
 *
 * Uses widen-to-int16 + _mm256_madd_epi16 for the int8 inner product:
 *
 *   load 16 int8 from each operand
 *   widen to int16 via _mm256_cvtepi8_epi16
 *   _mm256_madd_epi16 computes 8 int32 lanes, each the sum of two int32
 *     products of int16 inputs (no saturation risk)
 *   accumulate into a running int32 sum
 *
 * Avoids _mm256_maddubs_epi16 deliberately: PMADDUBSW saturates at
 * int16 on the pair-sum step, which is reachable with our int8 input
 * range and would break bit-exactness vs the scalar reference. The
 * cvtepi8_epi16 + madd_epi16 chain costs one extra cycle per iter but
 * is exact.
 *
 * Result is bit-exact with the scalar reference: every int32 product
 * is exact, every accumulation step preserves int32 precision.
 */

#include "../tinymind_platform.hpp"

#if TINYMIND_ENABLE_SIMD_AVX2

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace tinymind { namespace simd { namespace avx2 {

    inline int32_t horizSum256(__m256i v)
    {
        const __m128i lo = _mm256_castsi256_si128(v);
        const __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        return _mm_cvtsi128_si32(s);
    }

    inline int32_t int8DotWithZeroPoint(const int8_t* x, const int8_t* w,
                                        std::size_t n, int8_t zp)
    {
        __m256i acc_wx = _mm256_setzero_si256();
        __m256i acc_w  = _mm256_setzero_si256();
        const __m256i ones16 = _mm256_set1_epi16(1);

        std::size_t i = 0;
        for (; i + 16 <= n; i += 16)
        {
            const __m128i x8 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(x + i));
            const __m128i w8 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(w + i));
            const __m256i x16 = _mm256_cvtepi8_epi16(x8);
            const __m256i w16 = _mm256_cvtepi8_epi16(w8);

            // _mm256_madd_epi16 returns 8 int32 lanes; each lane is
            // (a0*b0 + a1*b1) with full int32 precision.
            const __m256i wx32 = _mm256_madd_epi16(x16, w16);
            acc_wx = _mm256_add_epi32(acc_wx, wx32);

            // Sum of weights, in int32 lanes.
            const __m256i w32 = _mm256_madd_epi16(w16, ones16);
            acc_w = _mm256_add_epi32(acc_w, w32);
        }

        int32_t wx_sum = horizSum256(acc_wx);
        int32_t w_sum  = horizSum256(acc_w);

        for (; i < n; ++i)
        {
            wx_sum += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
            w_sum  += static_cast<int32_t>(w[i]);
        }

        return wx_sum - static_cast<int32_t>(zp) * w_sum;
    }

    /**
     * FastRequantizer::apply (qaffine.hpp) for eight int32 accumulators, one
     * per filter, followed by each filter's clamp: the same int8 in every
     * lane as the scalar form. init() takes the decoded fields of each
     * lane's FastRequantizer (multiplier, nudgeHigh, highShift) and the
     * clamp bounds; a lane that is not used takes zeros and its result is
     * not stored.
     *
     * The scalar form adds a 64-bit nudge whose high word is
     * nudgeHigh - neg and whose low word is (neg << 31) | 2^30, neg being
     * the accumulator's sign bit. Modulo 2^64 that is
     * nudgeHigh * 2^32 + 2^30 - neg * 2^31, so each lane adds a constant
     * and, when its accumulator is negative, -2^31. The sign is taken from
     * the accumulator, not the product, so a zero multiplier is exact too.
     *
     * RoundOnce is SingleRounding's form, whose nudge is nudgeHigh * 2^32.
     */
    template<bool RoundOnce = false>
    struct FastRequantizer8
    {
        __m256i multiplier;
        __m256i multiplierOdd;
        __m256i baseEven;
        __m256i baseOdd;
        __m256i shift;
        __m128i qmin;
        __m128i qmax;

        void init(const int32_t* multipliers, const uint32_t* nudgeHigh, const int32_t* highShift,
                  const int8_t* qmins, const int8_t* qmaxs)
        {
            int64_t base[8];
            for (std::size_t i = 0; i < 8; ++i)
            {
                base[i] = static_cast<int64_t>((static_cast<uint64_t>(nudgeHigh[i]) << 32) |
                                               static_cast<uint64_t>(RoundOnce ? 0u : 0x40000000u));
            }
            multiplier = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(multipliers));
            multiplierOdd = _mm256_srli_epi64(multiplier, 32);
            baseEven = _mm256_setr_epi64x(base[0], base[2], base[4], base[6]);
            baseOdd = _mm256_setr_epi64x(base[1], base[3], base[5], base[7]);
            shift = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(highShift));
            qmin = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qmins));
            qmax = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qmaxs));
        }

        // The eight results in the low 64 bits.
        __m128i apply(__m256i acc) const
        {
            const __m256i minusHalf = _mm256_set1_epi64x(-(static_cast<int64_t>(1) << 31));
            const __m256i sign = _mm256_srai_epi32(acc, 31);
            const __m256i signEven = _mm256_shuffle_epi32(sign, _MM_SHUFFLE(2, 2, 0, 0));
            const __m256i signOdd = _mm256_shuffle_epi32(sign, _MM_SHUFFLE(3, 3, 1, 1));
            __m256i even = _mm256_mul_epi32(acc, multiplier);
            __m256i odd = _mm256_mul_epi32(_mm256_srli_epi64(acc, 32), multiplierOdd);
            if (RoundOnce)
            {
                even = _mm256_add_epi64(even, baseEven);
                odd = _mm256_add_epi64(odd, baseOdd);
            }
            else
            {
                even = _mm256_add_epi64(_mm256_add_epi64(even, baseEven), _mm256_and_si256(signEven, minusHalf));
                odd = _mm256_add_epi64(_mm256_add_epi64(odd, baseOdd), _mm256_and_si256(signOdd, minusHalf));
            }
            // The high word of each 64-bit sum, back in its own lane.
            __m256i r = _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA);
            r = _mm256_srav_epi32(r, shift);
            // The saturating packs, to int16 and then to int8, clamp to [-128, 127]; each
            // 128-bit half then holds its four results in its low 32 bits.
            r = _mm256_packs_epi32(r, r);
            r = _mm256_packs_epi16(r, r);
            r = _mm256_permutevar8x32_epi32(r, _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4));
            const __m128i q = _mm256_castsi256_si128(r);
            return _mm_min_epi8(_mm_max_epi8(q, qmin), qmax);
        }
    };

    /**
     * Word c of pairs = x[c] and x[c + 1] as the low and high int16 halves,
     * for c < n; the last word's high half is 0, so x is read only below n.
     * A window's taps two at a time are then one 32-bit broadcast.
     */
    inline void int8Pairs(const int8_t* x, std::size_t n, int32_t* pairs)
    {
        std::size_t c = 0;
        for (; c + 17 <= n; c += 16)
        {
            const __m256i a = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + c)));
            const __m256i b = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + c + 1)));
            const __m256i lo = _mm256_unpacklo_epi16(a, b);
            const __m256i hi = _mm256_unpackhi_epi16(a, b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(pairs + c), _mm256_permute2x128_si256(lo, hi, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(pairs + c + 8), _mm256_permute2x128_si256(lo, hi, 0x31));
        }
        for (; c < n; ++c)
        {
            const uint32_t low = static_cast<uint16_t>(static_cast<int16_t>(x[c]));
            const uint32_t high = (c + 1 < n) ? static_cast<uint16_t>(static_cast<int16_t>(x[c + 1])) : 0u;
            pairs[c] = static_cast<int32_t>(low | (high << 16));
        }
    }

    /**
     * One output row of up to eight filters of an int8 convolution with one
     * input channel. pairs holds KH input rows RowStride words apart (see
     * int8Pairs); weights holds, for each kernel row and each pair of its
     * taps, a vector whose lane f is filter f's two weights as int16 halves
     * (a missing second tap weighs 0); bias holds each filter's bias with
     * the zero point folded in. Output ow of filter f goes to
     * out[ow * outStride + f], for the first lanes filters.
     */
    template<std::size_t KH, std::size_t KW, std::size_t StrideW, std::size_t RowStride, std::size_t OutputWidth,
             bool RoundOnce>
    inline void singleChannelConvRow8(const int32_t* pairs, const __m256i* weights, __m256i bias,
                                      const FastRequantizer8<RoundOnce>& rq, int8_t* out, std::size_t outStride,
                                      std::size_t lanes)
    {
        constexpr std::size_t Pairs = (KW + 1) / 2;
        for (std::size_t ow = 0; ow < OutputWidth; ++ow)
        {
            __m256i acc = bias;
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                const int32_t* const p = pairs + kh * RowStride + ow * StrideW;
                for (std::size_t j = 0; j < Pairs; ++j)
                {
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_set1_epi32(p[2 * j]),
                                                                  weights[kh * Pairs + j]));
                }
            }
            const __m128i q = rq.apply(acc);
            int8_t* const dst = out + ow * outStride;
            if (lanes == 8)
            {
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), q);
            }
            else
            {
                int8_t tmp[16];
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp), q);
                std::memcpy(dst, tmp, lanes);
            }
        }
    }

} } } // namespace tinymind::simd::avx2

#endif // TINYMIND_ENABLE_SIMD_AVX2
