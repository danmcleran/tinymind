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

#if TINYMIND_ARM_SAT
#include <arm_acle.h>
#endif

/*
 * Affine (per-tensor) integer quantization primitives.
 *
 * Distinct from the QValue Q-format pipeline. QValue is a compile-time
 * fixed/fractional bit split with no runtime metadata; this file adds the
 * TFLite/CMSIS-NN style affine model:
 *
 *     real = scale * (q - zero_point)
 *
 * The inference path is pure integer: an int32 accumulator from a quantized
 * layer is rescaled to the destination storage type via a precomputed
 * (multiplier, shift, zero_point) triple that captures the ratio of input
 * scales to output scale. No floating point is required at runtime; the
 * float scale field on QAffineTensor is host-side calibration metadata only,
 * and is compiled out unless TINYMIND_ENABLE_FLOAT=1.
 *
 * Coexists with everything else in tinymind: nothing here touches QValue,
 * the NeuralNet template, or any existing layer. Quantized layers added in
 * later phases will use Requantizer between accumulation and storage.
 */

namespace tinymind {

    /**
     * Saturating rounding doubling high multiply.
     *
     * Computes (a * b + 2^30) / 2^31 with INT32_MIN x INT32_MIN saturated
     * to INT32_MAX. This is the canonical Q0.31 fixed-point multiply used
     * by gemmlowp and TFLite reference kernels: given a Q0.31 multiplier
     * and an int32 input, it returns the high 32 bits of the doubled
     * product, with rounding to nearest.
     *
     * gemmlowp writes this with a sign-dependent nudge (2^30 for a
     * non-negative product, 1 - 2^30 for a negative one) followed by a
     * division that truncates toward zero. For a negative product,
     * truncation is a floor after adding 2^31 - 1, and the two offsets sum
     * to 2^30 -- so both signs reduce to floor((a * b + 2^30) / 2^31), one
     * add and one arithmetic shift with no branch on the sign. Same result
     * bit for bit (unit_test/quantization locks it against the gemmlowp
     * form, ties included); on Cortex-M4 it drops the negative-product
     * path that cost a branch and a second 64-bit add per requantize.
     * |a * b| <= 2^62, so the add cannot overflow int64, and the result
     * fits int32 except for INT32_MIN * INT32_MIN, which saturates.
     */
    inline int32_t saturatingRoundingDoublingHighMul(int32_t a, int32_t b)
    {
        const bool overflow = (a == static_cast<int32_t>(0x80000000)) &&
                              (b == static_cast<int32_t>(0x80000000));
        const int64_t ab = static_cast<int64_t>(a) * static_cast<int64_t>(b);
        const int32_t high = static_cast<int32_t>(
            (ab + (static_cast<int64_t>(1) << 30)) >> 31);
        return overflow ? static_cast<int32_t>(0x7FFFFFFF) : high;
    }

    /**
     * How a rescale by a (multiplier, shift) pair rounds when it shifts right.
     *
     * DoubleRounding  gemmlowp's two steps, rounding after the multiply and
     *                 again after the shift. TensorFlow Lite Micro did this
     *                 until December 2026, and still does when it is built
     *                 with TFLITE_SINGLE_ROUNDING=0.
     * SingleRounding  floor(x * multiplier / 2^(31 + shift) + 1/2), TensorFlow
     *                 Lite Micro's default since then.
     *
     * The two differ by at most 1. Without a right shift they are the same,
     * and the 64-bit rescale of the 16x8 layers has one rounding in both.
     *
     * DefaultRounding is what every layer uses: DoubleRounding, unless the
     * build sets TINYMIND_SINGLE_ROUNDING to 1. Source files that disagree do
     * not link (see below).
     */
    struct DoubleRounding
    {
    };

    struct SingleRounding
    {
    };

#if TINYMIND_SINGLE_ROUNDING
    typedef SingleRounding DefaultRounding;
#else
    typedef DoubleRounding DefaultRounding;
#endif

    // Two settings change what the layers compute or how large a type is, so a
    // program whose source files disagree about one of them would mix the two
    // kinds of a function or read the wrong member. Each file therefore defines
    // one symbol per setting, with the setting as its value. Linkers accept any
    // number of absolute definitions with the same value and report a multiple
    // definition when the values differ. The symbols take no memory.
    //
    // Clang's link-time optimizer refuses a symbol that the assembly code of
    // two files defines, whatever its value, unless the code is in a function.
    // That function is never called, and --gc-sections drops it. Link-time
    // optimization hides a difference from the linker with either compiler.
    // CBMC, which proves this header, reads one file at a time.
#if defined(__ELF__) && defined(__GNUC__) && !defined(__CPROVER__)
#define TINYMIND_DEFINE_SETTING(Setting, Value) \
    ".globl " Setting "_differs_between_source_files\n" \
    ".hidden " Setting "_differs_between_source_files\n" \
    ".set " Setting "_differs_between_source_files, " Value "\n"
#if TINYMIND_SINGLE_ROUNDING
#define TINYMIND_DEFINE_ROUNDING TINYMIND_DEFINE_SETTING("TINYMIND_SINGLE_ROUNDING", "1")
#else
#define TINYMIND_DEFINE_ROUNDING TINYMIND_DEFINE_SETTING("TINYMIND_SINGLE_ROUNDING", "0")
#endif
#if TINYMIND_ENABLE_FLOAT
#define TINYMIND_DEFINE_FLOAT TINYMIND_DEFINE_SETTING("TINYMIND_ENABLE_FLOAT", "1")
#else
#define TINYMIND_DEFINE_FLOAT TINYMIND_DEFINE_SETTING("TINYMIND_ENABLE_FLOAT", "0")
#endif
#if defined(__clang__)
    namespace detail
    {
        __attribute__((used)) inline void defineSettings()
        {
            __asm__(TINYMIND_DEFINE_ROUNDING TINYMIND_DEFINE_FLOAT);
        }
    }
#else
    __asm__(TINYMIND_DEFINE_ROUNDING TINYMIND_DEFINE_FLOAT);
#endif
#undef TINYMIND_DEFINE_FLOAT
#undef TINYMIND_DEFINE_ROUNDING
#undef TINYMIND_DEFINE_SETTING
#elif defined(_MSC_VER)
#if TINYMIND_SINGLE_ROUNDING
#pragma detect_mismatch("TINYMIND_SINGLE_ROUNDING", "1")
#else
#pragma detect_mismatch("TINYMIND_SINGLE_ROUNDING", "0")
#endif
#if TINYMIND_ENABLE_FLOAT
#pragma detect_mismatch("TINYMIND_ENABLE_FLOAT", "1")
#else
#pragma detect_mismatch("TINYMIND_ENABLE_FLOAT", "0")
#endif
#endif

    namespace detail
    {
        // Whether a kind rounds once. No other type is a rounding kind. (A trait
        // and not a member of the kinds, because CBMC 5.95, which proves this
        // header, cannot name a member of a template parameter.)
        template<typename Rounding>
        struct RoundsOnce;

        template<>
        struct RoundsOnce<DoubleRounding>
        {
            static constexpr bool value = false;
        };

        template<>
        struct RoundsOnce<SingleRounding>
        {
            static constexpr bool value = true;
        };

        // roundingDivideByPOT() for an exponent of at most 31.
        inline int32_t roundingDivideByPOTInRange(int32_t x, int32_t exponent)
        {
            if (exponent <= 0)
            {
                return x;
            }

            // Build the mask through unsigned so exponent == 31 is
            // well-defined: the signed `(1 << 31) - 1` overflowed (1 << 31 is
            // INT32_MIN, then - 1 wraps).
            const int32_t mask = static_cast<int32_t>(
                (static_cast<uint32_t>(1) << exponent) - 1u);
            const int32_t remainder = x & mask;
            const int32_t threshold = (mask >> 1) + ((x < 0) ? 1 : 0);
            return (x >> exponent) + ((remainder > threshold) ? 1 : 0);
        }

        // roundingHighMulDivideByPOT() for multiplier >= 0 and
        // 2 <= exponent <= 31, which the requantizers test themselves.
        inline int32_t roundingHighMulDivideByPOTInRange(int32_t x, int32_t multiplier, int32_t exponent)
        {
            // nudge = 2^(30+e) + 2^30 - [x < 0] * 2^31, assembled from 32-bit
            // halves (high 2^(e-2) - neg, low 2^30 | neg << 31) so the low word
            // is a constant and the sign costs a shift and a subtract. The sum
            // is formed modulo 2^64; its true value fits int64.
            const uint32_t negative = static_cast<uint32_t>(x) >> 31;
            const uint32_t nudgeHigh = (static_cast<uint32_t>(1) << (exponent - 2)) - negative;
            const uint32_t nudgeLow = (negative << 31) | static_cast<uint32_t>(0x40000000u);
            const uint64_t nudge = (static_cast<uint64_t>(nudgeHigh) << 32) | nudgeLow;
            const uint64_t v = nudge + static_cast<uint64_t>(
                static_cast<int64_t>(x) * static_cast<int64_t>(multiplier));
            return static_cast<int32_t>(static_cast<uint32_t>(v >> 32)) >> (exponent - 1);
        }

        // floor((x * multiplier + 2^(30 + exponent)) / 2^(31 + exponent)) for
        // 1 <= exponent <= 31 and a multiplier of either sign: SingleRounding.
        // The product is at most 2^62 and the rounding term at most 2^61, so
        // the sum fits int64. The term is assembled from 32-bit halves, because
        // a variable 64-bit shift is a library call on Cortex-M0+.
        inline int32_t multiplyRoundOnceInRange(int32_t x, int32_t multiplier, int32_t exponent)
        {
            const uint32_t half = static_cast<uint32_t>(1) << (exponent - 1);
            const uint64_t nudge = (static_cast<uint64_t>(half >> 1) << 32) | (half << 31);
            const uint64_t v = nudge + static_cast<uint64_t>(
                static_cast<int64_t>(x) * static_cast<int64_t>(multiplier));
            return static_cast<int32_t>(static_cast<uint32_t>(v >> 32)) >> (exponent - 1);
        }
    }

    /**
     * Rounding divide by power of two.
     *
     * Equivalent to `round(x / 2^exponent)` with banker's-rounding semantics
     * matching gemmlowp: ties round away from zero except where the bias
     * adjustment for negative numbers offsets the threshold by one. An
     * exponent below 0 counts as 0, and one above 31 as 31.
     */
    inline int32_t roundingDivideByPOT(int32_t x, int32_t exponent)
    {
        if (exponent >= 31)
        {
            // x / 2^31 is in [-1, 1), so it rounds to -1, 0 or 1.
            const int32_t half = static_cast<int32_t>(1) << 30;
            return (x >= half) ? 1 : ((x <= -half) ? -1 : 0);
        }
        return detail::roundingDivideByPOTInRange(x, exponent);
    }

    /**
     * roundingDivideByPOT(saturatingRoundingDoublingHighMul(x, multiplier),
     * exponent), in one 64-bit rounding for multiplier >= 0 and
     * 2 <= exponent <= 31 (every requantizer TFLite emits for a scale
     * ratio below 0.25) and in those two steps otherwise.
     *
     * The two-step form rounds twice: h = floor((x*m + 2^30) / 2^31), then
     * r = floor((h + 2^(e-1) - [h < 0]) / 2^e), which is gemmlowp's
     * remainder/threshold test written as one floor. Nested floors of
     * divisions by positive integers compose, so
     *
     *   r = floor((x*m + 2^30 + 2^(30+e) - [h < 0] * 2^31) / 2^(31+e))
     *
     * with no intermediate rounding lost. [h < 0] may be replaced by
     * [x < 0]: with m >= 0 they differ only when -2^30 <= x*m < 0, where
     * h == 0 and both choices give r == 0. The shift by 31+e >= 33 is the
     * high word shifted by e-1, so on Cortex-M4 this is an SMLAL and an
     * ASR in place of the mask, threshold and compare of the two-step form.
     * Both steps' results are unchanged bit for bit; the saturating corner
     * of the high multiply needs a negative multiplier, which is excluded.
     */
    inline int32_t roundingHighMulDivideByPOT(int32_t x, int32_t multiplier, int32_t exponent)
    {
        return (multiplier >= 0 && exponent >= 2 && exponent <= 31)
            ? detail::roundingHighMulDivideByPOTInRange(x, multiplier, exponent)
            : roundingDivideByPOT(saturatingRoundingDoublingHighMul(x, multiplier), exponent);
    }

    namespace detail
    {
        // multiplyByQuantizedMultiplier() for a shift in [-32, 31].
        // DoubleRounding for a right shift; without one, both kinds.
        inline int32_t multiplyInRange(int32_t x, int32_t multiplier, int32_t shift)
        {
            const int32_t left_shift  = (shift < 0) ? -shift : 0;
            const int32_t right_shift = (shift > 0) ?  shift : 0;

            // Left-shift, saturating to the int32 rails before the Q0.31
            // multiply. The plain `x * (1 << left_shift)` was signed-overflow
            // UB: `1 << left_shift` itself overflows at left_shift >= 31, and the
            // int32 product overflows for a large accumulator at moderate
            // left_shift. Saturation leaves in-contract (small left_shift)
            // inputs unchanged and only replaces the UB of out-of-contract ones.
            //
            // The range test is done in int32 rather than by shifting in int64:
            // the result is the same, but Cortex-M0+ has no 32x32->64 multiply,
            // so the int64 form costs a libgcc __aeabi_lmul plus 64-bit compares
            // on every left-shifting call.
            int32_t shifted = x;
            if (left_shift > 30)
            {
                // Any non-zero x saturates; 2^31 itself is not representable.
                shifted = (x > 0) ? INT32_MAX : ((x < 0) ? INT32_MIN : 0);
            }
            else if (left_shift > 0)
            {
                // x * 2^left_shift fits int32 exactly when x lies in
                // [-2^(31 - left_shift), 2^(31 - left_shift) - 1].
                const int32_t limit = INT32_MAX >> left_shift;
                if (x > limit)
                {
                    shifted = INT32_MAX;
                }
                else if (x < -limit - 1)
                {
                    shifted = INT32_MIN;
                }
                else
                {
                    shifted = x * (static_cast<int32_t>(1) << left_shift);
                }
            }

            const int32_t mul = saturatingRoundingDoublingHighMul(shifted, multiplier);
            return roundingDivideByPOTInRange(mul, right_shift);
        }

        // SingleRounding for a shift in [-32, 31]. Without a right shift the
        // two kinds agree while x * 2^left fits int32: floor((x * m + 2^(30 -
        // left)) / 2^(31 - left)) is the high multiply of x * 2^left.
        inline int32_t multiplyOnceInRange(int32_t x, int32_t multiplier, int32_t shift)
        {
            return (shift > 0) ? multiplyRoundOnceInRange(x, multiplier, shift)
                               : multiplyInRange(x, multiplier, shift);
        }
    }

    /**
     * Combine saturatingRoundingDoublingHighMul with roundingDivideByPOT,
     * and handle the left-shift case (shift < 0) up front. This is the
     * gemmlowp / TFLite "MultiplyByQuantizedMultiplier" primitive: takes
     * an int32 accumulator and an integer (multiplier, shift) pair and
     * returns the rescaled int32 without zero-point bias or saturation.
     *
     * Phase 10 callers (QAdd's reference loop, QConcat) use this
     * directly when they need the int32 intermediate before the final
     * Requantizer; the existing Requantizer.apply continues to call the
     * primitives separately for back-compat.
     *
     * Any shift is allowed: a ratio below 2^-32 rounds every x to 0, and
     * every left shift from 31 up gives the same result.
     *
     * It rounds as DefaultRounding does; multiplyByQuantizedMultiplier<
     * SingleRounding>() and <DoubleRounding>() name the kind. With a left
     * shift, a value past int32 stops at its ends, where TFLite Micro leaves
     * the result undefined. (The default is a function of its own, not a
     * default template argument: as a template it compiled to different code
     * in some models.)
     */
    inline int32_t multiplyByQuantizedMultiplier(int32_t x, int32_t multiplier,
                                                 int32_t shift)
    {
        return (shift > 31) ? 0
            : (detail::RoundsOnce<DefaultRounding>::value
                ? detail::multiplyOnceInRange(x, multiplier, (shift < -31) ? -31 : shift)
                : detail::multiplyInRange(x, multiplier, (shift < -31) ? -31 : shift));
    }

    template<typename Rounding>
    inline int32_t multiplyByQuantizedMultiplier(int32_t x, int32_t multiplier,
                                                 int32_t shift)
    {
        return (shift > 31) ? 0
            : (detail::RoundsOnce<Rounding>::value
                ? detail::multiplyOnceInRange(x, multiplier, (shift < -31) ? -31 : shift)
                : detail::multiplyInRange(x, multiplier, (shift < -31) ? -31 : shift));
    }

    /**
     * Per-tensor affine quantization metadata.
     *
     * StorageType is the runtime representation (e.g. int8_t). The scale
     * field is host-only calibration data and is gated on
     * TINYMIND_ENABLE_FLOAT so that freestanding inference builds carry
     * only the integer zero_point.
     */
    template<typename StorageType_>
    struct QAffineTensor
    {
        typedef StorageType_ StorageType;

#if TINYMIND_ENABLE_FLOAT
        float scale;
#endif // TINYMIND_ENABLE_FLOAT
        StorageType zero_point;
    };

    /**
     * Integer requantizer: int32 accumulator -> destination storage.
     *
     * The (multiplier, shift) pair encodes the ratio of effective scales
     * (input_scale * weight_scale / output_scale) as a Q0.31 multiplier
     * combined with a shift. A negative shift left-shifts the accumulator
     * before the multiply (capturing scale ratios > 1.0); a positive shift
     * right-shifts the result of the multiply with rounding.
     *
     * The qmin/qmax fields drive saturation to the destination domain
     * (e.g. -128/127 for symmetric int8, 0/255 for uint8).
     *
     * apply() is defined for every value of every field. quantizeMultiplier()
     * returns a shift in [-31, 31]; past 31 to the right every accumulator
     * scales to 0, and past 31 to the left it saturates as it does at 31.
     * The weight layers test the shift once per forward() and then use the
     * private form without the test (detail::RequantizerInRange), which only
     * they can reach. unit_test/formal/requantizer proves apply() free of
     * undefined behaviour and equal to gemmlowp's two-step definition,
     * computed exactly, for every shift in [-31, 31].
     *
     * Rounding (DoubleRounding or SingleRounding) is how a right shift rounds.
     * The proof covers both kinds. The layers hold requantizers of the
     * default kind.
     */
/*
 * Dense kernels (QDense, and QPointwiseConv2D / QPointwiseConv2DPerChannel on
 * a single pixel) call a requantizer once per output, right after a dot
 * product. Requantizer::apply carries a saturating path for scale ratios of
 * 0.25 and up that imported models rarely take, but its code sits in the
 * output loop either way. On Thumb-1 (ARMv6-M: Cortex-M0, M0+, M1), whose
 * instructions mostly reach only eight registers, GCC at -O2 then keeps
 * values for that path live across the loop and spills the dot product
 * beside it: the L031 MLP bench ran 36% slower after the path grew in #230.
 *
 * With TINYMIND_SPLIT_REQUANTIZER_FORMS set, those kernels check
 * Requantizer::oneRounding() once per layer and, when every requantizer
 * passes, run a second copy of the loop that calls applyOneRounding()
 * instead, which has no saturating path; the result is identical. It
 * defaults on for GCC on Thumb-1 only, where it was measured: the L031 MLP
 * went from 48,619 to 33,010 cycles at -O2. Clang on the same core ran it
 * 7-18% slower with the split than without, and on the Cortex-M4 GCC ran it
 * faster per layer but up to 10% slower over a whole inlined model, so every
 * other compiler and target keeps the single loop. The split also costs a
 * second copy of the loop in flash.
 */
#ifndef TINYMIND_SPLIT_REQUANTIZER_FORMS
#if defined(__GNUC__) && !defined(__clang__) && \
    defined(__ARM_ARCH_ISA_THUMB) && (__ARM_ARCH_ISA_THUMB == 1)
#define TINYMIND_SPLIT_REQUANTIZER_FORMS 1
#else
#define TINYMIND_SPLIT_REQUANTIZER_FORMS 0
#endif
#endif

    namespace detail
    {
        struct RequantizerInRange;
    }

    template<typename SrcAccum_, typename DstStorage_, typename Rounding_ = DefaultRounding>
    struct Requantizer
    {
        typedef SrcAccum_ SrcAccumType;
        typedef DstStorage_ DstStorageType;
        typedef Rounding_ RoundingType;

        int32_t multiplier;
        int32_t shift;
        DstStorageType zero_point;
        DstStorageType qmin;
        DstStorageType qmax;

        /**
         * True when apply() takes the one-rounding path: multiplier >= 0 and
         * 2 <= shift <= 31 (a scale ratio below 0.25).
         */
        bool oneRounding() const
        {
            return (shift <= 31) && ((multiplier | ((shift >> 1) - 1)) >= 0);
        }

        DstStorageType apply(SrcAccumType acc) const
        {
            if (oneRounding())
            {
                return applyOneRounding(acc);
            }
            // The default kind calls the function that the layers call too, so
            // that a build for size keeps one copy.
            return addZeroPointAndClamp(limitToRail(
                (detail::RoundsOnce<Rounding_>::value == detail::RoundsOnce<DefaultRounding>::value)
                ? multiplyByQuantizedMultiplier(static_cast<int32_t>(acc), multiplier, shift)
                : multiplyByQuantizedMultiplier<Rounding_>(static_cast<int32_t>(acc), multiplier, shift)));
        }

    private:
        friend struct detail::RequantizerInRange;

        // apply() for a requantizer with oneRounding() true: the same result,
        // without the saturating path's code. See
        // TINYMIND_SPLIT_REQUANTIZER_FORMS for the kernels that use it.
        DstStorageType applyOneRounding(SrcAccumType acc) const
        {
            return addZeroPointAndClamp(detail::RoundsOnce<Rounding_>::value
                ? detail::multiplyRoundOnceInRange(static_cast<int32_t>(acc), multiplier, shift)
                : detail::roundingHighMulDivideByPOTInRange(static_cast<int32_t>(acc), multiplier, shift));
        }

        // apply() for a shift in [-32, 31].
        DstStorageType applyInRange(SrcAccumType acc) const
        {
            int32_t scaled;
            // multiplier >= 0 and shift >= 2 in one sign test, so the
            // optimizer can hoist a single loop-invariant branch.
            if ((multiplier | (shift - 2)) >= 0)
            {
                // The common case (scale ratio below 0.25): one 64-bit
                // addition and shift that match the form below bit for bit.
                scaled = detail::RoundsOnce<Rounding_>::value
                    ? detail::multiplyRoundOnceInRange(static_cast<int32_t>(acc), multiplier, shift)
                    : detail::roundingHighMulDivideByPOTInRange(static_cast<int32_t>(acc), multiplier, shift);
            }
            else
            {
                // The saturating form: an int32 `acc * (1 << left_shift)`
                // overflows (UB) for a large accumulator under a scale ratio
                // above 1, where the result can only saturate anyway. In
                // contract the two forms agree bit for bit.
                scaled = limitToRail(detail::RoundsOnce<Rounding_>::value
                    ? detail::multiplyOnceInRange(static_cast<int32_t>(acc), multiplier, shift)
                    : detail::multiplyInRange(static_cast<int32_t>(acc), multiplier, shift));
            }

            return addZeroPointAndClamp(scaled);
        }

        // The saturating path can return values near the int32 rails, where
        // adding the zero point would overflow, so clamp first. Storage
        // narrower than int32 has |zero_point|, |qmin| and |qmax| below 2^16,
        // so clamping to +-2^30 keeps the sum in int32 and still lands
        // outside [qmin, qmax] whenever it bites: the final clamp gives the
        // same result. Constant bounds matter on Cortex-M0+: bounds built
        // from qmin, qmax and zero_point stay live across the caller's output
        // loop and cost it registers (+12% on the L031 MLP bench) even when
        // this branch never runs. 32-bit storage adds the zero point in int64
        // instead.
        int32_t limitToRail(int32_t scaled) const
        {
            const int32_t rail = static_cast<int32_t>(1) << 30;
            return (sizeof(DstStorageType) >= sizeof(int32_t)) ? scaled
                : ((scaled > rail) ? rail : ((scaled < -rail) ? -rail : scaled));
        }

        DstStorageType addZeroPointAndClamp(int32_t scaled) const
        {
            if (sizeof(DstStorageType) >= sizeof(int32_t))
            {
                // A 32-bit zero point can take scaled + zero_point past the
                // int32 range on either path (the one-rounding path returns
                // up to about 2^29 in magnitude), so add and clamp in int64.
                int64_t wide = static_cast<int64_t>(scaled) + static_cast<int64_t>(zero_point);
                if (wide < static_cast<int64_t>(qmin))
                {
                    wide = static_cast<int64_t>(qmin);
                }
                if (wide > static_cast<int64_t>(qmax))
                {
                    wide = static_cast<int64_t>(qmax);
                }
                return static_cast<DstStorageType>(wide);
            }

            int32_t with_zp = scaled + static_cast<int32_t>(zero_point);

            if (with_zp < static_cast<int32_t>(qmin))
            {
                with_zp = static_cast<int32_t>(qmin);
            }
            if (with_zp > static_cast<int32_t>(qmax))
            {
                with_zp = static_cast<int32_t>(qmax);
            }

            return static_cast<DstStorageType>(with_zp);
        }
    };

    /**
     * Requantizer for a 64-bit accumulator: the int16-activation, int8-weight
     * ("16x8") layers of TFLite and TFLite Micro, whose biases and
     * accumulators are int64. apply() computes exactly what TFLite's int64
     * MultiplyByQuantizedMultiplier computes (identical in its single- and
     * double-rounding builds), followed by the zero point and the clamp:
     *
     *   m16    = multiplier < 0x7FFF0000 ? (multiplier + 2^15) >> 16 : 0x7FFF
     *   scaled = (acc * m16 + 2^(14 + shift)) >> (15 + shift)
     *
     * The Q0.31 multiplier is reduced to Q0.15 so that acc * m16 fits int64
     * for any |acc| < 2^47, and there is one rounding. shift has this
     * library's sign (positive shifts right; TFLite's shift is -shift).
     *
     * Contract, TFLite's: multiplier >= 0, -7 <= shift <= 31 and
     * |acc| < 2^47 (a 16x8 dot product of n terms needs n < 2^24), and the
     * scaled value fits int32 (TFLite checks that it does). Outside it the
     * result is defined but not meaningful: acc is clamped to
     * [-2^47, 2^47 - 1] and shift to [-14, 47], which keeps every shift and
     * product inside int64 and leaves every in-contract result unchanged, and
     * a scaled value beyond int32 saturates to the int32 rails before the
     * zero point is added.
     *
     * The 64-bit sum is split into 32-bit halves for the rounding term and
     * the final shift: a variable 64-bit shift is a libgcc call on
     * Cortex-M0+ and a long sequence on Cortex-M4.
     */
    template<typename DstStorage_, typename Rounding_>
    struct Requantizer<int64_t, DstStorage_, Rounding_>
    {
        typedef int64_t SrcAccumType;
        typedef DstStorage_ DstStorageType;
        typedef Rounding_ RoundingType;

        int32_t multiplier;
        int32_t shift;
        DstStorageType zero_point;
        DstStorageType qmin;
        DstStorageType qmax;

        /**
         * Always true: the 64-bit form has one rounding and no saturating
         * path, so kernels that split their output loop on oneRounding()
         * (see TINYMIND_SPLIT_REQUANTIZER_FORMS) always take the first one.
         */
        bool oneRounding() const
        {
            return true;
        }

        DstStorageType apply(SrcAccumType acc) const
        {
            const int64_t accLimit = static_cast<int64_t>(1) << 47;
            const int64_t x = (acc < -accLimit) ? -accLimit : ((acc > accLimit - 1) ? accLimit - 1 : acc);
            const int32_t s = (shift < -14) ? -14 : ((shift > 47) ? 47 : shift);
            const int32_t reduced = (multiplier < 0x7FFF0000)
                ? static_cast<int32_t>((static_cast<int64_t>(multiplier) + (static_cast<int64_t>(1) << 15)) >> 16)
                : static_cast<int32_t>(0x7FFF);
            const int32_t totalShift = 15 + s; // 1 .. 62

            // v = x * reduced + 2^(totalShift - 1), formed modulo 2^64 (its
            // true value fits int64), with the rounding term built from halves.
            const uint32_t roundLow = (totalShift <= 32) ? (static_cast<uint32_t>(1) << (totalShift - 1)) : 0u;
            const uint32_t roundHigh = (totalShift > 32) ? (static_cast<uint32_t>(1) << (totalShift - 33)) : 0u;
            const uint64_t v = static_cast<uint64_t>(x * static_cast<int64_t>(reduced)) +
                               ((static_cast<uint64_t>(roundHigh) << 32) | roundLow);
            const uint32_t lo = static_cast<uint32_t>(v);
            const int32_t hi = static_cast<int32_t>(static_cast<uint32_t>(v >> 32));

            // floor(v / 2^totalShift). From 32 up it is the high half shifted.
            // Below 32 it fits int32 exactly when floor(hi / 2^(totalShift - 1))
            // is 0 or -1, and is then the high half's low bits above the low
            // half's high bits; otherwise it saturates.
            int32_t scaled;
            if (totalShift >= 32)
            {
                scaled = hi >> (totalShift - 32);
            }
            else
            {
                const int32_t top = hi >> (totalShift - 1);
                if ((top == 0) || (top == -1))
                {
                    scaled = static_cast<int32_t>((static_cast<uint32_t>(hi) << (32 - totalShift)) |
                                                  (lo >> totalShift));
                }
                else
                {
                    scaled = (hi < 0) ? INT32_MIN : INT32_MAX;
                }
            }

            if (sizeof(DstStorageType) < sizeof(int32_t))
            {
                // |zero_point|, |qmin| and |qmax| are below 2^16, so clamping
                // to +-2^30 first keeps the sum in int32 and changes no result.
                const int32_t rail = static_cast<int32_t>(1) << 30;
                scaled = (scaled > rail) ? rail : ((scaled < -rail) ? -rail : scaled);
                int32_t narrow = scaled + static_cast<int32_t>(zero_point);
                narrow = (narrow < static_cast<int32_t>(qmin)) ? static_cast<int32_t>(qmin) : narrow;
                narrow = (narrow > static_cast<int32_t>(qmax)) ? static_cast<int32_t>(qmax) : narrow;
                return static_cast<DstStorageType>(narrow);
            }
            int64_t wide = static_cast<int64_t>(scaled) + static_cast<int64_t>(zero_point);
            if (wide < static_cast<int64_t>(qmin))
            {
                wide = static_cast<int64_t>(qmin);
            }
            if (wide > static_cast<int64_t>(qmax))
            {
                wide = static_cast<int64_t>(qmax);
            }
            return static_cast<DstStorageType>(wide);
        }
    };

    namespace detail {

        /**
         * The calls of a requantizer in kernels that have tested its shift
         * beforehand (needsExactForward() in qexactsum.hpp). Testing it for
         * every output instead cost a small dense model up to 8%
         * (NUCLEO-F411RE and NUCLEO-L031K6).
         */
        struct RequantizerInRange
        {
            // For a shift in [-32, 31].
            template<typename SrcAccum_, typename DstStorage_, typename Rounding_>
            static DstStorage_ apply(const Requantizer<SrcAccum_, DstStorage_, Rounding_>& rq, SrcAccum_ acc)
            {
                return rq.applyInRange(acc);
            }

            // For oneRounding() true.
            template<typename SrcAccum_, typename DstStorage_, typename Rounding_>
            static DstStorage_ applyOneRounding(const Requantizer<SrcAccum_, DstStorage_, Rounding_>& rq, SrcAccum_ acc)
            {
                return rq.applyOneRounding(acc);
            }

            // The 64-bit form limits its shift itself, and has one path.
            template<typename DstStorage_, typename Rounding_>
            static DstStorage_ apply(const Requantizer<int64_t, DstStorage_, Rounding_>& rq, int64_t acc)
            {
                return rq.apply(acc);
            }

            template<typename DstStorage_, typename Rounding_>
            static DstStorage_ applyOneRounding(const Requantizer<int64_t, DstStorage_, Rounding_>& rq, int64_t acc)
            {
                return rq.apply(acc);
            }
        };

        /**
         * Full representable range of a requantizer's destination storage.
         * Types without a specialization report known == false.
         */
        template<typename T>
        struct StorageRange
        {
            static constexpr bool known = false;
            static constexpr int32_t min = 0;
            static constexpr int32_t max = 0;
        };

        template<>
        struct StorageRange<int8_t>
        {
            static constexpr bool known = true;
            static constexpr int32_t min = -128;
            static constexpr int32_t max = 127;

            static int32_t saturate(int32_t v)
            {
#if TINYMIND_ARM_SAT
                // GCC 13 lowers the compare form to two compare-and-move
                // pairs; the ACLE intrinsic is one SSAT.
                return __ssat(v, 8);
#else
                return (v < min) ? min : ((v > max) ? max : v);
#endif
            }
        };

        template<>
        struct StorageRange<int16_t>
        {
            static constexpr bool known = true;
            static constexpr int32_t min = -32768;
            static constexpr int32_t max = 32767;

            static int32_t saturate(int32_t v)
            {
#if TINYMIND_ARM_SAT
                return __ssat(v, 16);
#else
                return (v < min) ? min : ((v > max) ? max : v);
#endif
            }
        };

        template<>
        struct StorageRange<uint8_t>
        {
            static constexpr bool known = true;
            static constexpr int32_t min = 0;
            static constexpr int32_t max = 255;

            static int32_t saturate(int32_t v)
            {
#if TINYMIND_ARM_SAT
                return static_cast<int32_t>(__usat(v, 8));
#else
                return (v < min) ? min : ((v > max) ? max : v);
#endif
            }
        };

        template<typename T, bool Known = StorageRange<T>::known>
        struct StorageLimit
        {
            static T apply(int32_t v)
            {
                return static_cast<T>(StorageRange<T>::saturate(v));
            }
        };

        // Any other integer type; one of 32 bits or more holds what an int32 can be.
        template<typename T>
        struct StorageLimit<T, false>
        {
            static T apply(int32_t v)
            {
                const bool isSigned = static_cast<T>(-1) < static_cast<T>(0);
                const unsigned bits = (sizeof(T) < 4u) ? static_cast<unsigned>(8u * sizeof(T) - (isSigned ? 1u : 0u)) : 31u;
                const int64_t largest = (static_cast<int64_t>(1) << bits) - 1;
                const int64_t smallest = isSigned ? (-largest - 1) : 0;
                return static_cast<T>((v < smallest) ? smallest : ((v > largest) ? largest : v));
            }
        };

        /** v, or the nearest value that T holds: for limits and zero points that are passed as int32. */
        template<typename T>
        inline T limitedToStorage(int32_t v)
        {
            return StorageLimit<T>::apply(v);
        }

    } // namespace detail

    /**
     * Weight storage tag for packed int4 weights (qint4.hpp's layout: two
     * per byte, element k in the low nibble of byte k / 2 when k is even).
     * A layer given it as its weight storage type reads its weights from a
     * const uint8_t* (see detail::WeightArray).
     */
    struct Int4Weights
    {
    };

    namespace detail {

        template<>
        struct StorageRange<Int4Weights>
        {
            static constexpr bool known = true;
            static constexpr int32_t min = -8;
            static constexpr int32_t max = 7;
        };

        /**
         * How many products of two magnitudes a signed Accum can add up when
         * every one is at its largest. For static_asserts, as WeightedSum and
         * ValueProductSum; a sum with a bias starts from the bias, which the
         * caller chooses and this does not count.
         */
        template<typename Accum, uint64_t MaxA, uint64_t MaxB>
        struct ProductSum
        {
            static constexpr uint64_t maxSum = (static_cast<uint64_t>(1) << (8u * sizeof(Accum) - 1u)) - 1u;
            static constexpr uint64_t maxCount = (maxSum / MaxA) / MaxB;
        };

        /**
         * The largest magnitude of a Storage as a value minus its zero point
         * (255 for int8_t, whatever the zero point), and as a weight, which has
         * no zero point (128 for int8_t).
         */
        template<typename Storage>
        struct StorageMagnitude
        {
            static constexpr uint64_t difference = ((static_cast<uint64_t>(1) << (8u * sizeof(Storage) - 1u)) * 2u) - 1u;
            static constexpr uint64_t weight = (static_cast<Storage>(-1) < static_cast<Storage>(1))
                ? (static_cast<uint64_t>(1) << (8u * sizeof(Storage) - 1u)) : difference;
        };

        /** Sums of weight * (value - zero point). */
        template<typename Accum, typename Weight, typename Value>
        struct WeightedSum : ProductSum<Accum, StorageMagnitude<Weight>::weight, StorageMagnitude<Value>::difference>
        {
        };

        /** Sums of (value - zero point) * (value - zero point). */
        template<typename Accum, typename ValueA, typename ValueB>
        struct ValueProductSum : ProductSum<Accum, StorageMagnitude<ValueA>::difference, StorageMagnitude<ValueB>::difference>
        {
        };

        /**
         * How a layer holds and reads its weights: a pointer to WeightStorage
         * elements, indexed directly, except for Int4Weights, where it is a
         * pointer to packed bytes and element i is a nibble.
         */
        template<typename WeightStorage>
        struct WeightArray
        {
            typedef const WeightStorage* pointer;
            typedef WeightStorage value_type;

            // For qexactsum.hpp: the largest |weight|, how it reads the
            // weights, and the value tables of palettized ones.
            typedef WeightStorage ExactTag;
            static constexpr uint64_t largestMagnitude = StorageMagnitude<WeightStorage>::weight;
            static constexpr std::size_t tableBits = 0;
            static constexpr std::size_t elementsPerTable = 0;
            static constexpr std::size_t tableStride = 0;

            static WeightStorage at(pointer weights, std::size_t i)
            {
                return weights[i];
            }
        };

        template<>
        struct WeightArray<Int4Weights>
        {
            typedef const uint8_t* pointer;
            typedef int8_t value_type;

            typedef Int4Weights ExactTag;
            static constexpr uint64_t largestMagnitude = 8;
            static constexpr std::size_t tableBits = 0;
            static constexpr std::size_t elementsPerTable = 0;
            static constexpr std::size_t tableStride = 0;

            static int8_t at(pointer weights, std::size_t i)
            {
                const uint32_t nibble = (static_cast<uint32_t>(weights[i / 2]) >> ((i & 1u) * 4u)) & 15u;
                return static_cast<int8_t>(static_cast<int32_t>(nibble ^ 8u) - 8);
            }
        };

        /**
         * A Requantizer decoded once for a kernel's inner loop, for the
         * common case: multiplier >= 0, shift >= 2, and qmin/qmax spanning
         * the whole storage range (no fused activation clamp). Kernels
         * instantiate their output loop once with this and once with the
         * Requantizer itself, and pick per filter with init(), so the
         * choice never depends on the optimizer unswitching a branch.
         *
         * Two things leave the loop compared to Requantizer::apply. The
         * zero point is folded into the rounding nudge's high word:
         * floor((h + zp * 2^(e-1)) / 2^(e-1)) == floor(h / 2^(e-1)) + zp
         * exactly. And the clamp is against constants, one SSAT/USAT on
         * Arm, so the loop holds three requantizer values instead of six.
         * init() refuses a zero point large enough for the folded high
         * word to leave int32 (|zp| * 2^(e-1) > 2^29).
         *
         * With SingleRounding the nudge has no low word and no sign term, so
         * the high word of the product is all that is needed (SMMUL on
         * Cortex-M4).
         */
        template<typename DstStorage_, typename Rounding_ = DefaultRounding>
        struct FastRequantizer
        {
            typedef DstStorage_ DstStorageType;
            typedef StorageRange<DstStorageType> Range;

            int32_t multiplier;
            uint32_t nudgeHigh;
            int32_t highShift;

            template<typename SrcAccum_>
            bool init(const Requantizer<SrcAccum_, DstStorageType, Rounding_>& rq)
            {
                // The fast form takes an int32 accumulator; a 64-bit one
                // (Requantizer<int64_t, ...>) rounds differently.
                if ((sizeof(SrcAccum_) != sizeof(int32_t)) ||
                    !Range::known || (rq.multiplier < 0) || (rq.shift < 2) || (rq.shift > 31) ||
                    (static_cast<int32_t>(rq.qmin) != Range::min) ||
                    (static_cast<int32_t>(rq.qmax) != Range::max))
                {
                    return false;
                }
                const int64_t zpTerm = static_cast<int64_t>(rq.zero_point) *
                                       (static_cast<int64_t>(1) << (rq.shift - 1));
                const int64_t limit = static_cast<int64_t>(1) << 29;
                if ((zpTerm > limit) || (zpTerm < -limit))
                {
                    return false;
                }
                multiplier = rq.multiplier;
                nudgeHigh = static_cast<uint32_t>((static_cast<int64_t>(1) << (rq.shift - 2)) + zpTerm);
                highShift = rq.shift - 1;
                return true;
            }

            /**
             * init() with the interface the kernels share with
             * FastRequantizer64: a window of taps products of Input - zp by
             * Weight, starting from bias. The int32 form needs no bound on
             * the accumulator, so it ignores everything but rq.
             */
            template<typename Weight_, typename SrcAccum_, typename Input_>
            bool initWindow(const Requantizer<SrcAccum_, DstStorageType, Rounding_>& rq, SrcAccum_, std::size_t, Input_)
            {
                return init(rq);
            }

            // Same derivation as roundingHighMulDivideByPOT, with the zero
            // point already in nudgeHigh.
            DstStorageType apply(int32_t acc) const
            {
                if (detail::RoundsOnce<Rounding_>::value)
                {
                    return static_cast<DstStorageType>(Range::saturate(applyOnce(acc)));
                }
                const uint32_t negative = static_cast<uint32_t>(acc) >> 31;
                const uint32_t high = nudgeHigh - negative;
                const uint32_t low = (negative << 31) | static_cast<uint32_t>(0x40000000u);
                const uint64_t nudge = (static_cast<uint64_t>(high) << 32) | low;
                const uint64_t v = nudge + static_cast<uint64_t>(
                    static_cast<int64_t>(acc) * static_cast<int64_t>(multiplier));
                const int32_t r = static_cast<int32_t>(static_cast<uint32_t>(v >> 32)) >> highShift;
                return static_cast<DstStorageType>(Range::saturate(r));
            }

            // apply() before the saturation to the storage range: the scaled
            // value plus the zero point, for a caller that clamps to a range
            // inside the storage's itself (QAdd's wide form, see qadd.hpp).
            // A copy of apply()'s arithmetic rather than a call from it:
            // routing apply() through it changed the int8 kernels' code at
            // -O2 on the Cortex-M4.
            int32_t applyUnsaturated(int32_t acc) const
            {
                if (detail::RoundsOnce<Rounding_>::value)
                {
                    return applyOnce(acc);
                }
                const uint32_t negative = static_cast<uint32_t>(acc) >> 31;
                const uint32_t high = nudgeHigh - negative;
                const uint32_t low = (negative << 31) | static_cast<uint32_t>(0x40000000u);
                const uint64_t nudge = (static_cast<uint64_t>(high) << 32) | low;
                const uint64_t v = nudge + static_cast<uint64_t>(
                    static_cast<int64_t>(acc) * static_cast<int64_t>(multiplier));
                return static_cast<int32_t>(static_cast<uint32_t>(v >> 32)) >> highShift;
            }

        private:
            // SingleRounding, before the saturation. Added modulo 2^32: the
            // sum's true value fits int32, |high| being at most 2^30 and
            // init() keeping nudgeHigh to 2^29 + 2^29 in magnitude.
            int32_t applyOnce(int32_t acc) const
            {
                const int64_t product = static_cast<int64_t>(acc) * static_cast<int64_t>(multiplier);
                const uint32_t high = static_cast<uint32_t>(static_cast<uint64_t>(product) >> 32);
                return static_cast<int32_t>(high + nudgeHigh) >> highShift;
            }
        };

        /**
         * The largest |acc - bias| a window of taps products of (Input - zp)
         * by Weight can reach, or 0 when either storage range is unknown
         * (initWindow then refuses).
         */
        template<typename Input_, typename Weight_>
        inline uint64_t windowProductBound(std::size_t taps, Input_ zp)
        {
            typedef StorageRange<Input_> In;
            typedef StorageRange<Weight_> W;
            if (!In::known || !W::known)
            {
                return 0;
            }
            // Copied to locals: a static constexpr member bound to a
            // reference needs an out-of-class definition under C++14.
            const int64_t inMin = In::min;
            const int64_t inMax = In::max;
            const int64_t wMin = W::min;
            const int64_t wMax = W::max;
            const int64_t z = static_cast<int64_t>(zp);
            const int64_t below = z - inMin;
            const int64_t above = inMax - z;
            const uint64_t x = static_cast<uint64_t>((below > above) ? below : above);
            const uint64_t w = static_cast<uint64_t>((-wMin > wMax) ? -wMin : wMax);
            return static_cast<uint64_t>(taps) * x * w;
        }

        /**
         * A Requantizer<int64_t, Dst> (the 16x8 layers) decoded once for a
         * kernel's inner loop, for an accumulator that provably fits int32.
         * apply() then returns exactly what Requantizer<int64_t>::apply
         * returns, with one 32 x 32 -> 64 multiply-accumulate (SMLAL on
         * Cortex-M4) in place of the 64-bit decode, clamp and shifts.
         *
         * With m16 the Q0.15 multiplier and t = 15 + shift, the requantizer
         * computes floor((acc * m16 + 2^(t-1)) / 2^t) + zero_point. For
         * 16 <= t <= 32 (1 <= shift <= 17), scaling numerator and
         * denominator by 2^(32-t) gives
         *   floor((acc * M + 2^31 + zero_point * 2^32) / 2^32),
         *   M = m16 * 2^(32-t) < 2^31,
         * the high word of one multiply-accumulate. For |acc| < 2^31 the
         * scaled value stays below 2^30 in magnitude, so the requantizer's
         * own saturation never acts and the results agree exactly; then
         * the clamp to [qmin, qmax].
         *
         * initWindow() checks the bound: |bias| plus the window's largest
         * |sum of products| (windowProductBound) must stay below 2^31, so
         * every accumulator of that window fits int32. A 16x8 window of up
         * to 511 taps does with a small bias.
         *
         * Cortex-M0+ has no 64-bit multiply instruction (a libgcc call), so
         * there apply() takes applySplit(): acc split into 16-bit halves,
         * each multiplied by the 15-bit m16 in 32 bits. Same result.
         */
        template<typename DstStorage_>
        struct FastRequantizer64
        {
            typedef DstStorage_ DstStorageType;

            // Zeroed, so that no field is ever indeterminate. A kernel reads
            // them only after initWindow() returned true, which sets every
            // one, but g++ 15 at -O2 and above cannot see that once the kernel
            // is inlined and reports them as maybe used uninitialized.
            int32_t scaledMultiplier = 0; // M = m16 * 2^(32 - t)
            int32_t reducedMultiplier = 0; // m16
            int32_t splitShift = 0; // t - 16, 0 .. 16
            uint32_t roundTerm = 0; // 2^(t - 1)
            int32_t zero_point = 0;
            int32_t qmin = 0;
            int32_t qmax = 0;

            template<typename Weight_, typename Input_>
            bool initWindow(const Requantizer<int64_t, DstStorageType>& rq, int64_t bias, std::size_t taps,
                            Input_ zp)
            {
                if ((rq.multiplier < 0) || (rq.shift < 1) || (rq.shift > 17))
                {
                    return false;
                }
                const uint64_t window = windowProductBound<Input_, Weight_>(taps, zp);
                const uint64_t limit = static_cast<uint64_t>(1) << 31;
                const uint64_t magnitude = (bias < 0) ? (static_cast<uint64_t>(0) - static_cast<uint64_t>(bias))
                                                      : static_cast<uint64_t>(bias);
                if ((window == 0) || (window >= limit) || (magnitude >= limit - window))
                {
                    return false;
                }
                const int32_t m16 = (rq.multiplier < 0x7FFF0000)
                    ? static_cast<int32_t>((static_cast<int64_t>(rq.multiplier) + (static_cast<int64_t>(1) << 15)) >> 16)
                    : static_cast<int32_t>(0x7FFF);
                const int32_t t = 15 + rq.shift;
                scaledMultiplier = m16 << (32 - t);
                reducedMultiplier = m16;
                splitShift = t - 16;
                roundTerm = static_cast<uint32_t>(1) << (t - 1);
                zero_point = static_cast<int32_t>(rq.zero_point);
                qmin = static_cast<int32_t>(rq.qmin);
                qmax = static_cast<int32_t>(rq.qmax);
                return true;
            }

            // The accumulator's low word is all of it (see initWindow), so a
            // kernel's 64-bit bias + window sum reduces to a 32-bit one.
            DstStorageType apply(int64_t acc) const
            {
#if defined(__ARM_ARCH_6M__) || defined(__ARM_ARCH_8M_BASE__)
                return applySplit(static_cast<int32_t>(acc));
#else
                return applyWide(static_cast<int32_t>(acc));
#endif
            }

            DstStorageType applyWide(int32_t acc) const
            {
                const uint64_t nudge = (static_cast<uint64_t>(static_cast<uint32_t>(zero_point)) << 32) |
                                       static_cast<uint64_t>(0x80000000u);
                const uint64_t v = static_cast<uint64_t>(static_cast<int64_t>(acc) *
                                                         static_cast<int64_t>(scaledMultiplier)) + nudge;
                return clamp(static_cast<int32_t>(static_cast<uint32_t>(v >> 32)));
            }

            // acc = high * 2^16 + low (low unsigned): low * m16 + 2^(t-1)
            // stays below 2^32 and high * m16 below 2^30 in magnitude, and
            // floor((high * m16 * 2^16 + L) / 2^t)
            //   == (high * m16 + floor(L / 2^16)) >> (t - 16).
            DstStorageType applySplit(int32_t acc) const
            {
                const int32_t high = acc >> 16;
                const uint32_t low = static_cast<uint32_t>(acc) & 0xFFFFu;
                const uint32_t lowTerm = low * static_cast<uint32_t>(reducedMultiplier) + roundTerm;
                const int32_t scaled = (high * reducedMultiplier + static_cast<int32_t>(lowTerm >> 16)) >> splitShift;
                return clamp(scaled + zero_point);
            }

        private:
            DstStorageType clamp(int32_t v) const
            {
                v = (v < qmin) ? qmin : v;
                v = (v > qmax) ? qmax : v;
                return static_cast<DstStorageType>(v);
            }
        };

        /**
         * The fast requantizer a kernel's output loop uses for an
         * accumulator type: FastRequantizer for int32, FastRequantizer64 for
         * the 16x8 layers' int64.
         */
        template<typename Accum_, typename Dst_>
        struct FastRequantizerFor
        {
            typedef FastRequantizer<Dst_> type;
        };

        // Zeroed, for the reason given at FastRequantizer64: g++ 13 reports
        // the fields of the plain one as maybe used uninitialized in a 16x8
        // depthwise layer with int32 biases. The int8 layers keep the plain
        // one, whose generated code this would change.
        struct FastRequantizerInt16 : public FastRequantizer<int16_t>
        {
            FastRequantizerInt16() : FastRequantizer<int16_t>()
            {
            }
        };

        template<>
        struct FastRequantizerFor<int32_t, int16_t>
        {
            typedef FastRequantizerInt16 type;
        };

        template<typename Dst_>
        struct FastRequantizerFor<int64_t, Dst_>
        {
            typedef FastRequantizer64<Dst_> type;
        };

        /**
         * The type a layer sums its weighted inputs and its bias in. It is
         * the accumulator, except for int16 inputs with an int32 accumulator
         * (a 16x8 model with int32 biases): 512 full-scale products pass
         * int32, so those are summed exactly in int64 and limitSum() then
         * gives the requantizer the nearest int32 value. TensorFlow Lite
         * Micro sums them in int32, which wraps; the results are the same
         * wherever its sum fits.
         */
        template<typename Input_, typename Accum_>
        struct LayerSum
        {
            typedef Accum_ type;
        };

        template<>
        struct LayerSum<int16_t, int32_t>
        {
            typedef int64_t type;
        };

        /** sum, or the end of Accum_ nearest to it. */
        template<typename Accum_>
        struct SumLimit
        {
            static Accum_ of(Accum_ sum)
            {
                return sum;
            }
        };

        template<>
        struct SumLimit<int32_t>
        {
            static int32_t of(int32_t sum)
            {
                return sum;
            }

            static int32_t of(int64_t sum)
            {
                const int64_t largest = 0x7FFFFFFF;
                const int64_t smallest = -largest - 1;
                return static_cast<int32_t>((sum > largest) ? largest : ((sum < smallest) ? smallest : sum));
            }
        };

        /**
         * a + b + c limited to T, a signed type of at most 32 bits. Rescaled
         * terms and biases can each lie anywhere in int32, so their sum is
         * formed in 64 bits: added in int32 it could overflow and change sign
         * before the clamp that follows.
         */
        template<typename T>
        inline T limitedSum(int32_t a, int32_t b, int32_t c = 0)
        {
            static_assert(sizeof(T) <= 4 && static_cast<T>(-1) < static_cast<T>(0), "limitedSum: T must be signed, 32 bits at most.");
            if (sizeof(T) == 4)
            {
                // Two additions modulo 2^32: one overflowed if its result's
                // sign differs from the sign of both its terms.
                const uint32_t ab = static_cast<uint32_t>(a) + static_cast<uint32_t>(b);
                const uint32_t abc = ab + static_cast<uint32_t>(c);
                const uint32_t overflow = ((ab ^ static_cast<uint32_t>(a)) & (ab ^ static_cast<uint32_t>(b)))
                                        | ((abc ^ ab) & (abc ^ static_cast<uint32_t>(c)));
                if ((overflow >> 31) == 0u)
                {
                    return static_cast<T>(static_cast<int32_t>(abc));
                }
            }
            const int64_t largest = static_cast<int64_t>((static_cast<uint64_t>(1) << (8u * sizeof(T) - 1u)) - 1u);
            const int64_t sum = static_cast<int64_t>(a) + b + c;
            return static_cast<T>((sum > largest) ? largest : ((sum < -largest - 1) ? -largest - 1 : sum));
        }

        /** zp, or the nearest int8 value: for int8 layers that hold a zero point in an int32 field. */
        inline int32_t int8ZeroPoint(int32_t zp)
        {
            return (zp < -128) ? -128 : ((zp > 127) ? 127 : zp);
        }

        // Windows and weight rows up to this many bytes are copied into a
        // local by FilterWeights.
        constexpr std::size_t kLocalWeightsMaxBytes = 64;

        /**
         * One filter's weights as a kernel's output loop reads them. A row of
         * up to kLocalWeightsMaxBytes is copied into a local: every output
         * store is an int8 write that may alias the caller's int8 weight
         * array, so the optimizer must otherwise reload the weights after
         * each store, and a local it can keep in registers. Longer rows are
         * read in place.
         */
        template<typename WeightType, std::size_t N,
                 bool Copy = (N * sizeof(WeightType) <= kLocalWeightsMaxBytes)>
        struct FilterWeights
        {
            WeightType w[N];

            explicit FilterWeights(const WeightType* source)
            {
                for (std::size_t i = 0; i < N; ++i)
                {
                    w[i] = source[i];
                }
            }

            const WeightType* data() const
            {
                return w;
            }
        };

        template<typename WeightType, std::size_t N>
        struct FilterWeights<WeightType, N, false>
        {
            const WeightType* p;

            explicit FilterWeights(const WeightType* source) : p(source)
            {
            }

            const WeightType* data() const
            {
                return p;
            }
        };

    } // namespace detail

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
    /**
     * Decompose a positive real-valued scale ratio into the Q0.31
     * (multiplier, shift) pair consumed by Requantizer. Host-only: relies
     * on std::frexp from <cmath>.
     *
     * Output convention:
     *   shift < 0: accumulator is left-shifted before multiply (ratio > 1)
     *   shift > 0: result is right-shifted after multiply (ratio < 1)
     *   shift == 0: multiplier alone scales the accumulator
     * The shift always lies in [-31, 31]; a ratio too small to move any
     * int32 accumulator off zero comes back as multiplier 0, as does a NaN,
     * and an infinite one as the largest multiplier.
     *
     * Caller passes ratio = (input_scale * weight_scale) / output_scale
     * computed during calibration; the result is stable across runs.
     */
    inline void quantizeMultiplier(double ratio, int32_t& multiplier, int32_t& shift);

    /**
     * Whether scale can be the step of a quantization grid: finite and above
     * zero. With any other scale (0, a negative number, an infinity, a NaN) a
     * layer's output says nothing about its input.
     *
     * The host-side functions that write tables or parameters through a
     * pointer or a reference return false for a scale that this refuses.
     * What they write then is defined, so that a caller who ignores the
     * result does not read uninitialized memory, but it is of no use. The
     * functions that return their result by value, such as
     * buildRequantizer(), cannot report it: test their scales with this.
     */
    inline bool isUsableScale(double scale);
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

} // namespace tinymind

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include <cmath>

namespace tinymind {

    namespace detail {
        /**
         * x rounded to the nearest integer, ties away from zero as std::lround
         * does, and limited to [lowest, highest]; 0, limited the same way, for
         * a NaN. The host-side builders divide by calibrated scales, so x can
         * be far past any integer type, where std::lround and a cast are not
         * defined.
         */
        inline int32_t roundToRange(double x, int32_t lowest, int32_t highest)
        {
            const double r = (x == x) ? std::round(x) : 0.0;
            if (r <= static_cast<double>(lowest))
            {
                return lowest;
            }
            return (r >= static_cast<double>(highest)) ? highest : static_cast<int32_t>(r);
        }

        inline int32_t roundToInt32(double x)
        {
            return roundToRange(x, INT32_MIN, INT32_MAX);
        }
    }

    inline bool isUsableScale(double scale)
    {
        return (scale > 0.0) && std::isfinite(scale);
    }

    inline void quantizeMultiplier(double ratio, int32_t& multiplier, int32_t& shift)
    {
        if (ratio == 0.0 || ratio != ratio)
        {
            multiplier = 0;
            shift = 0;
            return;
        }
        if (std::isinf(ratio))
        {
            multiplier = (ratio > 0.0) ? INT32_MAX : -INT32_MAX;
            shift = -31;
            return;
        }

        int exponent = 0;
        const double mantissa = std::frexp(ratio, &exponent);
        // mantissa is in [0.5, 1.0); scale to Q0.31 by multiplying by 2^31.
        int64_t q = static_cast<int64_t>(::llround(mantissa * static_cast<double>(static_cast<int64_t>(1) << 31)));

        // frexp returns mantissa in [0.5, 1.0), and we round to a fixed
        // 31-bit value, which can yield 2^31 (== mantissa rounded up to 1.0).
        // Renormalize that single edge case.
        if (q == (static_cast<int64_t>(1) << 31))
        {
            q >>= 1;
            ++exponent;
        }

        multiplier = static_cast<int32_t>(q);
        shift = -exponent;

        // Keep the pair inside Requantizer's contract, -31 <= shift <= 31,
        // without changing any result. A ratio below 2^-31 (shift >= 32)
        // scales every int32 accumulator to under 1/2 in magnitude, which
        // rounds to 0: multiplier 0 says the same thing. A left shift of 31
        // or more saturates every non-zero accumulator, as -31 does.
        if (shift > 31)
        {
            multiplier = 0;
            shift = 0;
        }
        else if (shift < -31)
        {
            shift = -31;
        }
    }

} // namespace tinymind
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
