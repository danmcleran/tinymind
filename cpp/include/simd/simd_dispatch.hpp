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
 * Phase 14 SIMD dispatch.
 *
 * Exposes the public int8 dot-product primitive used by the quantized
 * layer family:
 *
 *   int32_t tinymind::simd::int8DotWithZeroPoint(
 *       const int8_t* x, const int8_t* w, std::size_t n, int8_t zp)
 *
 *   returns sum_i w[i] * (x[i] - zp).
 *
 * If no TINYMIND_ENABLE_SIMD_* gate is set, the body is the scalar
 * reference; output is byte-identical to the pre-Phase-14 layer code.
 * If a gate is set, the dispatch picks the most capable enabled
 * backend at compile time. Every enabled gate's specialization is
 * bit-exact with the scalar reference (integer-only paths preserve
 * full int32 precision through accumulation).
 *
 * Backend precedence, highest to lowest:
 *   AVX512_VNNI > AVX512F > AVX_VNNI > AVX2 >
 *   SVE > NEON_DOTPROD > NEON > HELIUM_MVE_I > ARM_DSP > RVV > scalar
 *
 * RVV is a RISC-V extension, so no other gate can be on beside it; its
 * place in the order is nominal.
 *
 * SVE sits above the NEON backends because enabling it is the explicit
 * request for it: the SVE gate requires the NEON gate (every SVE core has
 * Advanced SIMD), so with NEON first SVE could never be selected. Its
 * vector-length-agnostic loop matches NEON's width on 128-bit
 * implementations and widens with the hardware on 256-bit and wider ones.
 *
 * ARM_DSP sits below Helium because every Helium core also has the DSP
 * extension and MVE's 16-lane VMLADAVA beats SMLAD's two lanes; a build
 * that enables both gets Helium.
 *
 * SVE2 has no int8-specific instruction beyond SVE's SDOT; the gate is
 * a forward-compatibility marker for future SVE2-only primitives, so
 * SVE2 paths defer to the SVE backend.
 */

#include "../tinymind_platform.hpp"

#include <cstddef>
#include <cstdint>

#include "simd_neon.hpp"
#include "simd_neon_dotprod.hpp"
#include "simd_neon_fp16.hpp"
#include "simd_sve.hpp"
#include "simd_sve2.hpp"
#include "simd_helium_mve_i.hpp"
#include "simd_helium_mve_f.hpp"
#include "simd_rvv.hpp"
#include "simd_arm_dsp.hpp"
#include "simd_avx2.hpp"
#include "simd_avx_vnni.hpp"
#include "simd_avx512f.hpp"
#include "simd_avx512_vnni.hpp"

namespace tinymind { namespace simd {

    /**
     * Scalar reference implementation. This is the source of truth that
     * every SIMD backend's output must match bit-for-bit. Layer code
     * defers to int8DotWithZeroPoint below rather than calling this
     * directly so the dispatch can pick a faster backend.
     */
    inline int32_t int8DotWithZeroPointScalar(const int8_t* x,
                                              const int8_t* w,
                                              std::size_t n,
                                              int8_t zp)
    {
        int32_t acc = 0;
        // Layers call this with compile-time lengths. Without the hint, GCC
        // -O2 keeps the loop rolled inside the layer's output loop, where it
        // pays loop overhead per element; unrolled it matches -O3. Skipped
        // under -Os/-Oz, where Clang would otherwise honor it.
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 16
#endif
        for (std::size_t i = 0; i < n; ++i)
        {
            acc += static_cast<int32_t>(w[i]) *
                   (static_cast<int32_t>(x[i]) -
                    static_cast<int32_t>(zp));
        }
        return acc;
    }

    /**
     * Shortest length an x86 vector backend is used for. Their narrowest
     * block is 16 elements; below that they do no vector work at all yet
     * still pay for horizontal reductions, and finish in a rolled scalar
     * loop. Shorter lengths -- the 8- and 9-tap dot products of small conv
     * layers -- go to the unrolled scalar reference instead, which is the
     * same integer sum and so returns the same value.
     */
#if TINYMIND_ENABLE_SIMD_AVX512_VNNI || TINYMIND_ENABLE_SIMD_AVX512F || \
    TINYMIND_ENABLE_SIMD_AVX_VNNI || TINYMIND_ENABLE_SIMD_AVX2
#define TINYMIND_SIMD_X86_VECTOR_DOT 1
    constexpr std::size_t kInt8DotVectorMinLength = 16;
#endif

    inline int32_t int8DotWithZeroPoint(const int8_t* x, const int8_t* w,
                                        std::size_t n, int8_t zp)
    {
#if defined(TINYMIND_SIMD_X86_VECTOR_DOT)
        if (n < kInt8DotVectorMinLength)
        {
            return int8DotWithZeroPointScalar(x, w, n, zp);
        }
#endif
#if TINYMIND_ENABLE_SIMD_AVX512_VNNI
        return avx512_vnni::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_AVX512F
        return avx512f::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_AVX_VNNI
        return avx_vnni::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_AVX2
        return avx2::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_SVE
        return sve::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_NEON_DOTPROD
        return neon_dotprod::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_NEON
        return neon::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_HELIUM_MVE_I
        return helium_mve_i::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_ARM_DSP
        return arm_dsp::int8DotWithZeroPoint(x, w, n, zp);
#elif TINYMIND_ENABLE_SIMD_RVV
        return rvv::int8DotWithZeroPoint(x, w, n, zp);
#else
        return int8DotWithZeroPointScalar(x, w, n, zp);
#endif
    }

    /**
     * Type-generic dot product with zero-point subtraction. Scalar
     * template body is the source of truth and the path most callers
     * land on; the int8 / int8 / int32 specialization below routes to
     * int8DotWithZeroPoint (which dispatches to the active SIMD
     * backend if any TINYMIND_ENABLE_SIMD_* gate is set, scalar
     * otherwise). Output is byte-identical across the template and the
     * specialization when all gates are off.
     */
    template<typename Input, typename Weight, typename Accum>
    inline Accum dotProductWithZeroPoint(const Input* x, const Weight* w,
                                         std::size_t n, Input zp)
    {
        Accum acc = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const Accum xv = static_cast<Accum>(x[i]) -
                             static_cast<Accum>(zp);
            const Accum wv = static_cast<Accum>(w[i]);
            acc += wv * xv;
        }
        return acc;
    }

    template<>
    inline int32_t dotProductWithZeroPoint<int8_t, int8_t, int32_t>(
        const int8_t* x, const int8_t* w, std::size_t n, int8_t zp)
    {
        return int8DotWithZeroPoint(x, w, n, zp);
    }

    /**
     * int16 activations against int8 weights into an int64 accumulator (the
     * 16x8 layers), scalar. Each block of 256 terms is summed in int32 and
     * then widened: |x - zp| <= 65535 and |w| <= 128, so a block stays below
     * 256 * 65535 * 128 < 2^31. The sum is the generic template's exactly,
     * without a 64-bit multiply per term (a libgcc call on Cortex-M0+).
     */
    inline int64_t int16x8DotWithZeroPointScalar(const int16_t* x, const int8_t* w, std::size_t n, int16_t zp)
    {
        const int32_t z = static_cast<int32_t>(zp);
        int64_t acc = 0;
        std::size_t i = 0;
        while (i < n)
        {
            const std::size_t end = (n - i > 256u) ? (i + 256u) : n;
            int32_t block = 0;
            for (; i < end; ++i)
            {
                block += (static_cast<int32_t>(x[i]) - z) * static_cast<int32_t>(w[i]);
            }
            acc += static_cast<int64_t>(block);
        }
        return acc;
    }

    /**
     * The 16x8 dot product: the Arm DSP backend's SMLAD kernel when the zero
     * point is 0 (TFLite's 16x8 scheme always has it; with another one an
     * int16 x - zp can leave int16), the scalar loop otherwise.
     */
    inline int64_t int16x8DotWithZeroPoint(const int16_t* x, const int8_t* w, std::size_t n, int16_t zp)
    {
#if TINYMIND_ENABLE_SIMD_ARM_DSP && !TINYMIND_ENABLE_SIMD_HELIUM_MVE_I && \
    !defined(TINYMIND_SIMD_X86_VECTOR_DOT) && !TINYMIND_ENABLE_SIMD_NEON && \
    !TINYMIND_ENABLE_SIMD_NEON_DOTPROD && !TINYMIND_ENABLE_SIMD_SVE
        if (zp == 0)
        {
            return arm_dsp::int16x8Dot(x, w, n);
        }
#endif
        return int16x8DotWithZeroPointScalar(x, w, n, zp);
    }

    template<>
    inline int64_t dotProductWithZeroPoint<int16_t, int8_t, int64_t>(
        const int16_t* x, const int8_t* w, std::size_t n, int16_t zp)
    {
        return int16x8DotWithZeroPoint(x, w, n, zp);
    }

#if TINYMIND_ENABLE_SIMD_ARM_DSP && !TINYMIND_ENABLE_SIMD_HELIUM_MVE_I && \
    !defined(TINYMIND_SIMD_X86_VECTOR_DOT) && !TINYMIND_ENABLE_SIMD_NEON && \
    !TINYMIND_ENABLE_SIMD_NEON_DOTPROD && !TINYMIND_ENABLE_SIMD_SVE
    /**
     * int8 inputs against packed int4 weights starting at a byte boundary
     * (qint4.hpp's layout): sum_i w[i] * (x[i] - zp). Only the Arm DSP
     * backend has a kernel for it; QDenseInt4 checks
     * TINYMIND_SIMD_INT4_DOT and keeps its scalar loop everywhere else, so
     * those builds compile to the same code as before.
     */
#define TINYMIND_SIMD_INT4_DOT 1
    inline int32_t int4DotWithZeroPoint(const int8_t* x, const uint8_t* packed, std::size_t n, int8_t zp)
    {
        return arm_dsp::int4DotWithZeroPoint(x, packed, n, zp);
    }

    /**
     * One input against two packed int4 rows (both at a byte boundary):
     * acc[0] += w0 . (x - zp), acc[1] += w1 . (x - zp), with the input
     * widened once for both.
     */
    inline void int4Dot1x2WithZeroPoint(const int8_t* x, const uint8_t* w0, const uint8_t* w1, std::size_t n,
                                        int8_t zp, int32_t* acc)
    {
        arm_dsp::int4Dot1x2WithZeroPoint(x, w0, w1, n, zp, acc);
    }
#endif

    /**
     * Two inputs against two weight rows (two output pixels times two
     * filters of a convolution), accumulated into acc:
     *   acc[0] += w0 . (x0 - zp)    acc[1] += w1 . (x0 - zp)
     *   acc[2] += w0 . (x1 - zp)    acc[3] += w1 . (x1 - zp)
     * The Arm DSP backend computes the four in one blocked loop, so each
     * load feeds two SMLADs. A build with no SIMD backend does the same in
     * portable code, four accumulators in one loop, so each byte loaded
     * feeds two multiplies: GCC compiled the four separate dot products
     * it made before as four loops, and the digits model's 3x3x8
     * convolution ran 381,281 cycles on the Cortex-M4 against 157,938
     * fused. The vector backends keep their four calls, which keeps their
     * results and their speed exactly as they were, and so does Thumb-1:
     * on the Cortex-M0+ at -O3 the fused loop made the digits model with
     * run-time weights 12.7% slower (817,860 cycles against 921,797) and
     * the palettized one 11.1%, against 0.4% gained on the constexpr one.
     * Same integer sums every way.
     *
     * TINYMIND_SIMD_SCALAR_ONLY is defined when no SIMD backend is
     * compiled in, and only then.
     */
#if !(TINYMIND_ENABLE_SIMD_AVX512_VNNI || TINYMIND_ENABLE_SIMD_AVX512F || TINYMIND_ENABLE_SIMD_AVX_VNNI || \
      TINYMIND_ENABLE_SIMD_AVX2 || TINYMIND_ENABLE_SIMD_SVE || TINYMIND_ENABLE_SIMD_NEON_DOTPROD || \
      TINYMIND_ENABLE_SIMD_NEON || TINYMIND_ENABLE_SIMD_HELIUM_MVE_I || TINYMIND_ENABLE_SIMD_ARM_DSP || \
      TINYMIND_ENABLE_SIMD_RVV)
#define TINYMIND_SIMD_SCALAR_ONLY 1
#endif

    inline void int8Dot2x2WithZeroPoint(const int8_t* x0, const int8_t* x1,
                                        const int8_t* w0, const int8_t* w1,
                                        std::size_t n, int8_t zp, int32_t* acc)
    {
#if TINYMIND_ENABLE_SIMD_ARM_DSP && !TINYMIND_ENABLE_SIMD_HELIUM_MVE_I && \
    !defined(TINYMIND_SIMD_X86_VECTOR_DOT) && !TINYMIND_ENABLE_SIMD_NEON && \
    !TINYMIND_ENABLE_SIMD_NEON_DOTPROD && !TINYMIND_ENABLE_SIMD_SVE
        arm_dsp::int8Dot2x2WithZeroPoint(x0, x1, w0, w1, n, zp, acc);
#elif defined(TINYMIND_SIMD_SCALAR_ONLY) && !(defined(__ARM_ARCH_ISA_THUMB) && (__ARM_ARCH_ISA_THUMB == 1))
        int32_t a0 = 0;
        int32_t a1 = 0;
        int32_t a2 = 0;
        int32_t a3 = 0;
        const int32_t z = static_cast<int32_t>(zp);
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
        for (std::size_t i = 0; i < n; ++i)
        {
            const int32_t xa = static_cast<int32_t>(x0[i]) - z;
            const int32_t xb = static_cast<int32_t>(x1[i]) - z;
            const int32_t wa = static_cast<int32_t>(w0[i]);
            const int32_t wb = static_cast<int32_t>(w1[i]);
            a0 += wa * xa;
            a1 += wb * xa;
            a2 += wa * xb;
            a3 += wb * xb;
        }
        acc[0] += a0;
        acc[1] += a1;
        acc[2] += a2;
        acc[3] += a3;
#else
        acc[0] += int8DotWithZeroPoint(x0, w0, n, zp);
        acc[1] += int8DotWithZeroPoint(x0, w1, n, zp);
        acc[2] += int8DotWithZeroPoint(x1, w0, n, zp);
        acc[3] += int8DotWithZeroPoint(x1, w1, n, zp);
#endif
    }

    template<typename Input, typename Weight, typename Accum>
    inline void dotProduct2x2WithZeroPoint(const Input* x0, const Input* x1,
                                           const Weight* w0, const Weight* w1,
                                           std::size_t n, Input zp, Accum* acc)
    {
        acc[0] += dotProductWithZeroPoint<Input, Weight, Accum>(x0, w0, n, zp);
        acc[1] += dotProductWithZeroPoint<Input, Weight, Accum>(x0, w1, n, zp);
        acc[2] += dotProductWithZeroPoint<Input, Weight, Accum>(x1, w0, n, zp);
        acc[3] += dotProductWithZeroPoint<Input, Weight, Accum>(x1, w1, n, zp);
    }

    template<>
    inline void dotProduct2x2WithZeroPoint<int8_t, int8_t, int32_t>(
        const int8_t* x0, const int8_t* x1, const int8_t* w0, const int8_t* w1,
        std::size_t n, int8_t zp, int32_t* acc)
    {
        int8Dot2x2WithZeroPoint(x0, x1, w0, w1, n, zp, acc);
    }

    /**
     * A convolution's 2x2 block (two output pixels PixelStep apart, two
     * filters WindowLength apart) over KH kernel rows of RowLength, each
     * row read from rows[kh] + offset. The Arm DSP backend runs it as one
     * out-of-line kernel (see arm_dsp::int8ConvRows2x2WithZeroPoint);
     * everything else is KH dotProduct2x2WithZeroPoint calls.
     */
    template<typename Input, typename Weight, typename Accum,
             std::size_t KH, std::size_t RowLength, std::size_t PixelStep, std::size_t WindowLength>
    struct ConvRows2x2
    {
        static void apply(const Input* const* rows, std::size_t offset, const Weight* w0, Input zp, Accum* acc)
        {
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                const Input* const x = rows[kh] + offset;
                const Weight* const w = w0 + kh * RowLength;
                dotProduct2x2WithZeroPoint<Input, Weight, Accum>(
                    x, x + PixelStep, w, w + WindowLength, RowLength, zp, acc);
            }
        }
    };

#if defined(TINYMIND_SIMD_SCALAR_ONLY)
    /**
     * The 16x8 form of the same block, for builds with no SIMD backend:
     * four int32 sums in one loop over each kernel row, in blocks of at
     * most 256 terms widened to int64 as int16x8DotWithZeroPointScalar
     * does, so the sums are its own. Written here rather than as a
     * dotProduct2x2WithZeroPoint specialization: Clang did not inline that
     * one, ran it with a run-time length, and the digits model's 16x8
     * convolution went from 188,937 to 331,808 cycles on the Cortex-M4.
     */
    template<std::size_t KH, std::size_t RowLength, std::size_t PixelStep, std::size_t WindowLength>
    struct ConvRows2x2<int16_t, int8_t, int64_t, KH, RowLength, PixelStep, WindowLength>
    {
        static void apply(const int16_t* const* rows, std::size_t offset, const int8_t* w0, int16_t zp,
                          int64_t* acc)
        {
            const int32_t z = static_cast<int32_t>(zp);
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                const int16_t* const x0 = rows[kh] + offset;
                const int16_t* const x1 = x0 + PixelStep;
                const int8_t* const wa = w0 + kh * RowLength;
                const int8_t* const wb = wa + WindowLength;
                for (std::size_t i = 0; i < RowLength; i += 256u)
                {
                    const std::size_t end = (RowLength - i > 256u) ? (i + 256u) : RowLength;
                    int32_t a0 = 0;
                    int32_t a1 = 0;
                    int32_t a2 = 0;
                    int32_t a3 = 0;
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                    for (std::size_t j = i; j < end; ++j)
                    {
                        const int32_t xa = static_cast<int32_t>(x0[j]) - z;
                        const int32_t xb = static_cast<int32_t>(x1[j]) - z;
                        const int32_t va = static_cast<int32_t>(wa[j]);
                        const int32_t vb = static_cast<int32_t>(wb[j]);
                        a0 += xa * va;
                        a1 += xa * vb;
                        a2 += xb * va;
                        a3 += xb * vb;
                    }
                    acc[0] += static_cast<int64_t>(a0);
                    acc[1] += static_cast<int64_t>(a1);
                    acc[2] += static_cast<int64_t>(a2);
                    acc[3] += static_cast<int64_t>(a3);
                }
            }
        }
    };
#endif

#if TINYMIND_ENABLE_SIMD_ARM_DSP && !TINYMIND_ENABLE_SIMD_HELIUM_MVE_I && \
    !defined(TINYMIND_SIMD_X86_VECTOR_DOT) && !TINYMIND_ENABLE_SIMD_NEON && \
    !TINYMIND_ENABLE_SIMD_NEON_DOTPROD && !TINYMIND_ENABLE_SIMD_SVE
    /**
     * True when ConvRows2x2 is a blocked kernel rather than four dot
     * products. Layers whose existing one-output loop is already tuned
     * (pointwise, with its weights in a local) switch to the 2x2 form only
     * then: as four separate dot products it is slower than that loop.
     */
    constexpr bool kBlockedConvRows2x2 = true;

    template<std::size_t KH, std::size_t RowLength, std::size_t PixelStep, std::size_t WindowLength>
    struct ConvRows2x2<int8_t, int8_t, int32_t, KH, RowLength, PixelStep, WindowLength>
    {
        static void apply(const int8_t* const* rows, std::size_t offset, const int8_t* w0, int8_t zp,
                          int32_t* acc)
        {
            arm_dsp::int8ConvRows2x2WithZeroPoint<KH, RowLength, PixelStep, WindowLength>(
                rows, offset, w0, zp, acc);
        }
    };

    /**
     * One input against four weight rows RowStride apart (a dense layer's or
     * a single-pixel pointwise layer's next four outputs), accumulated into
     * acc[0..3]. Only the Arm DSP backend has a kernel for it
     * (arm_dsp::int8DotRows4WithZeroPoint, which widens each input word once
     * for the four rows); QDense and QPointwiseConv2D* use it only when
     * TINYMIND_SIMD_INT8_DOT_ROWS4 is defined and kBlocked is true for their
     * types, so every other build compiles to the same code as before.
     */
#define TINYMIND_SIMD_INT8_DOT_ROWS4 1
    template<typename Input, typename Weight, typename Accum, std::size_t N, std::size_t RowStride>
    struct DotRows4
    {
        static constexpr bool kBlocked = false;
    };

    template<std::size_t N, std::size_t RowStride>
    struct DotRows4<int8_t, int8_t, int32_t, N, RowStride>
    {
        // Below 32 inputs the call and the four-row setup cost more than the
        // widening saves: on the F411 at -O2 a 16-input dense layer took 16%
        // longer through this kernel.
        static constexpr bool kBlocked = N >= 32;

        static void apply(const int8_t* x, const int8_t* w, int8_t zp, int32_t* acc)
        {
            arm_dsp::int8DotRows4WithZeroPoint<N, RowStride>(x, w, zp, acc);
        }
    };
#elif defined(TINYMIND_SIMD_SCALAR_ONLY) && !(defined(__ARM_ARCH_ISA_THUMB) && (__ARM_ARCH_ISA_THUMB == 1))
    // The portable 2x2 loop of int8Dot2x2WithZeroPoint is blocked too, so
    // wide pointwise layers take it: on the Cortex-M7 it took the MLPerf
    // Tiny DS-CNN from 9,484,303 cycles to 6,468,050. Thumb-1, with eight
    // low registers for four accumulators and four pointers, keeps the
    // one-filter loop; it is not measured there.
    constexpr bool kBlockedConvRows2x2 = true;

    /**
     * Rows of at least this many inputs make a pointwise layer's 2x2 block
     * (one kernel row) an out-of-line call under GCC; shorter ones stay
     * inline (see ConvRows2x2 below). Clang keeps every block inline: it
     * spills the out-of-line loop's four sums to the stack, and the
     * streaming wake word model took 35% longer on the Cortex-M4.
     */
#if defined(__clang__)
    constexpr std::size_t kConvRows2x2OutOfLineMin = static_cast<std::size_t>(-1);
#else
    constexpr std::size_t kConvRows2x2OutOfLineMin = 128;
#endif

    /**
     * The pointwise form of the 2x2 block, for builds with no SIMD backend:
     * one kernel row of RowLength inputs, two pixels PixelStep apart against
     * two filters WindowLength apart, summed by int8Dot2x2WithZeroPoint as
     * the generic ConvRows2x2 does. From kConvRows2x2OutOfLineMin inputs it
     * runs out of line. Inlined into the pointwise pixel loop, whose two
     * prepared requantizers hold registers across it, GCC kept the loop's
     * pointers on the stack and reloaded them for every pair of products;
     * out of line, the loop is four loads, two subtractions and four
     * multiply-accumulates per four products, and on the Cortex-M7 the
     * person detection model's 128- and 256-channel pointwise layers took
     * 1.92 to 2.07 cycles per product before and 1.62 to 1.74 after.
     * Shorter rows pay more for the call than they save (the MLPerf Tiny
     * DS-CNN's 64-channel pointwise layers took 6% longer), and convolution
     * windows (KH > 1) keep the generic form, which the 2x2 loop of #386 was
     * measured in: out of line, ResNet-8 took 5.6% longer on the Cortex-M4.
     */
    template<std::size_t KH, std::size_t RowLength, std::size_t PixelStep, std::size_t WindowLength>
    struct ConvRows2x2<int8_t, int8_t, int32_t, KH, RowLength, PixelStep, WindowLength>
    {
        static void apply(const int8_t* const* rows, std::size_t offset, const int8_t* w0, int8_t zp,
                          int32_t* acc)
        {
            if ((KH == 1) && (RowLength >= kConvRows2x2OutOfLineMin))
            {
                applyOutOfLine(rows[0] + offset, w0, zp, acc);
                return;
            }
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                const int8_t* const x = rows[kh] + offset;
                const int8_t* const w = w0 + kh * RowLength;
                int8Dot2x2WithZeroPoint(x, x + PixelStep, w, w + WindowLength, RowLength, zp, acc);
            }
        }

    private:
        __attribute__((noinline)) static void applyOutOfLine(const int8_t* x, const int8_t* w, int8_t zp,
                                                             int32_t* acc)
        {
            const int32_t z = static_cast<int32_t>(zp);
            int32_t a0 = acc[0];
            int32_t a1 = acc[1];
            int32_t a2 = acc[2];
            int32_t a3 = acc[3];
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
            for (std::size_t i = 0; i < RowLength; ++i)
            {
                const int32_t xa = static_cast<int32_t>(x[i]) - z;
                const int32_t xb = static_cast<int32_t>(x[i + PixelStep]) - z;
                const int32_t wa = static_cast<int32_t>(w[i]);
                const int32_t wb = static_cast<int32_t>(w[i + WindowLength]);
                a0 += wa * xa;
                a1 += wb * xa;
                a2 += wa * xb;
                a3 += wb * xb;
            }
            acc[0] = a0;
            acc[1] = a1;
            acc[2] = a2;
            acc[3] = a3;
        }
    };

    /**
     * The one-input, four-row form of the dense dot product (see the Arm DSP
     * DotRows4 above) for builds with no SIMD backend, from 16 inputs: each
     * input is read and has the zero point subtracted once for four weight
     * rows. A dense layer (or a single-pixel pointwise layer) then reads
     * five bytes per four products instead of eight, and takes one
     * subtraction instead of four: the framework comparison's MLP went from
     * 10,700 cycles to 7,483 on the Cortex-M7 and from 21,002 to 13,464 on
     * the Cortex-M4. Unrolled two times instead of eight, the MLP took 11%
     * fewer cycles on the Cortex-M7 but 11% more on the Cortex-M4. Thumb-1
     * keeps the one-row loop.
     */
#define TINYMIND_SIMD_INT8_DOT_ROWS4 1
    template<typename Input, typename Weight, typename Accum, std::size_t N, std::size_t RowStride>
    struct DotRows4
    {
        static constexpr bool kBlocked = false;
    };

    template<std::size_t N, std::size_t RowStride>
    struct DotRows4<int8_t, int8_t, int32_t, N, RowStride>
    {
        // Measured on the Cortex-M7 from 16 and from 32 inputs: 7,487 and
        // 7,568 cycles for the MLP, whose last layer has 16.
        static constexpr bool kBlocked = N >= 16;

        static void apply(const int8_t* x, const int8_t* w, int8_t zp, int32_t* acc)
        {
            const int32_t z = static_cast<int32_t>(zp);
            int32_t a0 = acc[0];
            int32_t a1 = acc[1];
            int32_t a2 = acc[2];
            int32_t a3 = acc[3];
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
            for (std::size_t i = 0; i < N; ++i)
            {
                const int32_t xi = static_cast<int32_t>(x[i]) - z;
                a0 += static_cast<int32_t>(w[i]) * xi;
                a1 += static_cast<int32_t>(w[RowStride + i]) * xi;
                a2 += static_cast<int32_t>(w[2 * RowStride + i]) * xi;
                a3 += static_cast<int32_t>(w[3 * RowStride + i]) * xi;
            }
            acc[0] = a0;
            acc[1] = a1;
            acc[2] = a2;
            acc[3] = a3;
        }
    };
#else
    constexpr bool kBlockedConvRows2x2 = false;
#endif

    /**
     * True when an int8 convolution with one input channel (a stem over a
     * grey image or a spectrogram) runs filter by filter over blocks of four
     * neighbouring outputs (convForwardSingleChannel in qconv2d.hpp) instead
     * of gathering every window into a patch. Each input byte is then loaded
     * once per kernel row for the whole block, and the filter's weights stay
     * in registers across it. Not on Thumb-1, where it made the KWS-shaped
     * model's 3x3 stem 8% slower on the Cortex-M0+ (eight low registers).
     * With the AVX2 backend (every x86 build that has it) the layer runs
     * eight filters per vector instead (convForwardSingleChannelAvx2). The
     * other vector backends keep their patch dot products.
     */
#if (defined(TINYMIND_SIMD_SCALAR_ONLY) || TINYMIND_ENABLE_SIMD_AVX2 || \
     (TINYMIND_ENABLE_SIMD_ARM_DSP && !TINYMIND_ENABLE_SIMD_HELIUM_MVE_I && \
      !defined(TINYMIND_SIMD_X86_VECTOR_DOT) && !TINYMIND_ENABLE_SIMD_NEON && \
      !TINYMIND_ENABLE_SIMD_NEON_DOTPROD && !TINYMIND_ENABLE_SIMD_SVE)) && \
    !(defined(__ARM_ARCH_ISA_THUMB) && (__ARM_ARCH_ISA_THUMB == 1))
    constexpr bool kSingleChannelConvBlocks = true;
#else
    constexpr bool kSingleChannelConvBlocks = false;
#endif

    /**
     * TINYMIND_FILTER_SUMS_PLAIN is defined where the compiler can turn a
     * plain int16 dot product into vector instructions; filterSums then uses
     * one, and filterSumsScalar4 otherwise. On x86-64 a 43-tap filter took
     * about half the time through the plain loop, on the Cortex-M0+, M4 and
     * M7 it took about twice as long.
     */
#if defined(__SSE2__) || defined(_M_X64) || defined(__ARM_NEON) || defined(__ARM_FEATURE_MVE) || \
    defined(__riscv_vector)
#define TINYMIND_FILTER_SUMS_PLAIN 1
#endif

    /**
     * filterSums (below) for a core with no vector unit. Neighbouring windows
     * share all but one of their samples, so four of them are summed
     * together: each tap loads one weight and one new sample for its four
     * products, and the samples move along x0..x3 by name, not by copying.
     */
    inline void filterSumsScalar4(const int16_t* x, const int16_t* w, std::size_t taps, std::size_t blocks,
                                  int32_t start, int32_t* sums)
    {
        for (; blocks != 0; --blocks)
        {
            const int16_t* xp = x + 3;
            const int16_t* wp = w;
            int32_t a0 = start;
            int32_t a1 = start;
            int32_t a2 = start;
            int32_t a3 = start;
            int32_t x0 = x[0];
            int32_t x1 = x[1];
            int32_t x2 = x[2];
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 1
#endif
            for (std::size_t quads = taps >> 2; quads != 0; --quads)
            {
                int32_t wv = wp[0];
                const int32_t x3 = xp[0];
                a0 += wv * x0;
                a1 += wv * x1;
                a2 += wv * x2;
                a3 += wv * x3;
                wv = wp[1];
                x0 = xp[1];
                a0 += wv * x1;
                a1 += wv * x2;
                a2 += wv * x3;
                a3 += wv * x0;
                wv = wp[2];
                x1 = xp[2];
                a0 += wv * x2;
                a1 += wv * x3;
                a2 += wv * x0;
                a3 += wv * x1;
                wv = wp[3];
                x2 = xp[3];
                a0 += wv * x3;
                a1 += wv * x0;
                a2 += wv * x1;
                a3 += wv * x2;
                xp += 4;
                wp += 4;
            }
            if ((taps & 2u) != 0)
            {
                int32_t wv = wp[0];
                const int32_t x3 = xp[0];
                a0 += wv * x0;
                a1 += wv * x1;
                a2 += wv * x2;
                a3 += wv * x3;
                wv = wp[1];
                a0 += wv * x1;
                a1 += wv * x2;
                a2 += wv * x3;
                a3 += wv * static_cast<int32_t>(xp[1]);
            }
            sums[0] = a0;
            sums[1] = a1;
            sums[2] = a2;
            sums[3] = a3;
            sums += 4;
            x += 4;
        }
    }

    /**
     * A one-dimensional filter over int16 samples:
     * sums[j] = start + sum_k w[k] * x[j + k] for j in [0, 4 * blocks), for
     * an even number of taps. The caller keeps the sums inside int32.
     * QDepthwiseConv2D's line path fills x and w.
     */
    inline void filterSums(const int16_t* x, const int16_t* w, std::size_t taps, std::size_t blocks,
                           int32_t start, int32_t* sums)
    {
#if TINYMIND_ENABLE_SIMD_ARM_DSP && !TINYMIND_ENABLE_SIMD_HELIUM_MVE_I && \
    !TINYMIND_ENABLE_SIMD_NEON && !TINYMIND_ENABLE_SIMD_NEON_DOTPROD && !TINYMIND_ENABLE_SIMD_SVE
        arm_dsp::int16FilterSums(x, w, taps, blocks, start, sums);
#elif defined(TINYMIND_FILTER_SUMS_PLAIN)
        for (std::size_t j = 0; j < 4 * blocks; ++j)
        {
            int32_t sum = start;
            for (std::size_t k = 0; k < taps; ++k)
            {
                sum += static_cast<int32_t>(w[k]) * static_cast<int32_t>(x[j + k]);
            }
            sums[j] = sum;
        }
#else
        filterSumsScalar4(x, w, taps, blocks, start, sums);
#endif
    }

    /**
     * Compile-time advertising of which backend the dispatch resolved
     * to. Useful for benchmark reports and the perf_matrix example.
     */
    inline const char* activeBackendName()
    {
#if TINYMIND_ENABLE_SIMD_AVX512_VNNI
        return "avx512_vnni";
#elif TINYMIND_ENABLE_SIMD_AVX512F
        return "avx512f";
#elif TINYMIND_ENABLE_SIMD_AVX_VNNI
        return "avx_vnni";
#elif TINYMIND_ENABLE_SIMD_AVX2
        return "avx2";
#elif TINYMIND_ENABLE_SIMD_SVE
        return "sve";
#elif TINYMIND_ENABLE_SIMD_NEON_DOTPROD
        return "neon_dotprod";
#elif TINYMIND_ENABLE_SIMD_NEON
        return "neon";
#elif TINYMIND_ENABLE_SIMD_HELIUM_MVE_I
        return "helium_mve_i";
#elif TINYMIND_ENABLE_SIMD_ARM_DSP
        return "arm_dsp";
#elif TINYMIND_ENABLE_SIMD_RVV
        return "rvv";
#else
        return "scalar";
#endif
    }

} } // namespace tinymind::simd
