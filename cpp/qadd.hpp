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
 * Quantized elementwise ADD (TFLite ADD semantics).
 *
 * Adds two int8 affine tensors with potentially different scales and
 * zero_points and produces an int8 affine output. Required for skip
 * connections in ResNet, MobileNet-V2/V3, EfficientNet, U-Net.
 *
 * Math (matches TFLite reference kernel and CMSIS-NN):
 *
 *   twice_max  = 2 * max(scale_A, scale_B)
 *   real_a     = scale_A / twice_max
 *   real_b     = scale_B / twice_max
 *   real_out   = twice_max / ((1 << left_shift) * scale_Y)
 *
 *   shifted_a  = (qA - zp_A) << left_shift
 *   shifted_b  = (qB - zp_B) << left_shift
 *   scaled_a   = MultiplyByQuantizedMultiplier(shifted_a, mult_a, shift_a)
 *   scaled_b   = MultiplyByQuantizedMultiplier(shifted_b, mult_b, shift_b)
 *   sum        = scaled_a + scaled_b
 *   out        = MultiplyByQuantizedMultiplier(sum, mult_out, shift_out)
 *                + zp_Y, saturated to [qmin, qmax]
 *
 * left_shift is normally 20 (TFLite default); it is captured by the
 * (mult_a, shift_a) and (mult_out, shift_out) decompositions so calibration
 * code does the heavy lifting and the runtime only does integer math.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    namespace detail {

        /**
         * One QAdd input's rescaling, decoded once per forward() for the
         * common case, as a single 64-bit rounding:
         *
         *   multiplyByQuantizedMultiplier((q - zp) << left_shift, m, e)
         *
         * for multiplier m >= 0 and 0 <= e <= 31, provided that
         * |q - zp| << (left_shift + 1) stays within 2^30 for every q in the
         * storage range (TFLite's left_shift of 20 leaves eight bits spare
         * for int8). The reference rounds twice: h = floor((x*m + 2^30) /
         * 2^31), then roundingDivideByPOT(h, e). With x2 = 2x, both roundings
         * compose into one floor (the derivation is roundingHighMulDivideByPOT's
         * in qaffine.hpp, with [h < 0] replaced by [x < 0], valid for m >= 0):
         *
         *   e == 0:  floor((x2*m + 2^31) / 2^32)
         *   e >= 1:  floor((x2*m + 2^31 + 2^32 * (2^(e-1) - [x < 0])) / 2^(32+e))
         *
         * The doubling puts the shift at 32 or more for every e, so the
         * result is the high word of an SMLAL shifted right by e, and e == 0
         * needs no case of its own. |x2*m| <= 2^61 and the high word is at
         * most about 2^30, so nothing overflows; the saturating corner of the
         * reference's high multiply needs x == INT32_MIN, which the bound on
         * x excludes. The result equals the reference bit for bit:
         * unit_test/formal/requantizer proves apply() equal to it for every
         * input and parameter in this domain (the addin jobs), and
         * unit_test/quantization compares QAdd with it over every input pair.
         *
         * SingleRounding has no sign term, and the low word of its nudge is
         * 2^31 for e == 0 only:
         *
         *   e == 0:  floor((x2*m + 2^31) / 2^32)
         *   e >= 1:  floor((x2*m + 2^32 * 2^(e-1)) / 2^(32+e))
         */
        template<typename Storage_, typename Rounding_ = DefaultRounding>
        struct FastAddInput
        {
            int32_t zero_point;
            int32_t leftScale2;
            int32_t multiplier;
            uint32_t nudgeHigh;
            uint32_t negativeStep;
            int32_t shift;

            bool init(Storage_ zp, int32_t left_shift, int32_t mult, int32_t sh)
            {
                typedef StorageRange<Storage_> Range;
                if (!Range::known || (mult < 0) || (sh < 0) || (sh > 31) ||
                    (left_shift < 0) || (left_shift > 29))
                {
                    return false;
                }
                const int32_t z = static_cast<int32_t>(zp);
                const int32_t below = z - Range::min;
                const int32_t above = Range::max - z;
                const int32_t span = (below > above) ? below : above;
                if (span > (static_cast<int32_t>(1) << (29 - left_shift)))
                {
                    return false;
                }
                zero_point = z;
                leftScale2 = static_cast<int32_t>(1) << (left_shift + 1);
                multiplier = mult;
                nudgeHigh = (sh > 0) ? (static_cast<uint32_t>(1) << (sh - 1)) : 0u;
                negativeStep = (sh > 0) ? 1u : 0u;
                shift = sh;
                return true;
            }

            int32_t apply(int32_t q) const
            {
                const int32_t x2 = (q - zero_point) * leftScale2;
                if (detail::RoundsOnce<Rounding_>::value)
                {
                    // negativeStep is 0 for e == 0 and 1 otherwise.
                    const uint64_t half = (static_cast<uint64_t>(nudgeHigh) << 32) | ((negativeStep ^ 1u) << 31);
                    const uint64_t sum = half + static_cast<uint64_t>(
                        static_cast<int64_t>(x2) * static_cast<int64_t>(multiplier));
                    return static_cast<int32_t>(static_cast<uint32_t>(sum >> 32)) >> shift;
                }
                const uint32_t negative = (static_cast<uint32_t>(x2) >> 31) & negativeStep;
                const uint64_t nudge =
                    (static_cast<uint64_t>(nudgeHigh - negative) << 32) |
                    static_cast<uint32_t>(0x80000000u);
                const uint64_t v = nudge + static_cast<uint64_t>(
                    static_cast<int64_t>(x2) * static_cast<int64_t>(multiplier));
                return static_cast<int32_t>(static_cast<uint32_t>(v >> 32)) >> shift;
            }
        };

        /**
         * FastAddInput over the widest domain its arithmetic allows, for
         * storage wider than 8 bits (see QAddWideForm). FastAddInput keeps a
         * bit spare, |q - zp| << (left_shift + 1) <= 2^30; here 2x = (q - zp)
         * << (left_shift + 1) only has to fit int32 for every q in the storage
         * range. That admits int16 at TFLite's int16 left shift of 15 with a
         * zero point of 0, where 2x runs from -2^31 to 2^31 - 2^16. apply() is
         * FastAddInput's, unchanged: with |2x| <= 2^31 and 0 <= m < 2^31,
         * |2x * m| < 2^62, the nudge is at most 2^62 + 2^31 in magnitude, and
         * the sum stays inside int64 for every shift up to 31; the high word
         * shifted by e is the reference's result, by FastAddInput's
         * derivation, which needs no headroom beyond that. unit_test/quantization
         * compares it with the reference for every int16 input over a sweep
         * of multipliers, shifts, left shifts and zero points. (The CBMC proof
         * in unit_test/formal/requantizer covers FastAddInput for int8
         * storage, in FastAddInput's own domain.)
         */
        template<typename Storage_, typename Rounding_ = DefaultRounding>
        struct FastAddInputWide : FastAddInput<Storage_, Rounding_>
        {
            // Zeroed, so that no field is ever indeterminate. A caller reads
            // them only after init() returned true, which sets every one, but
            // g++ 15 at -O2 and above cannot see that once the caller is
            // inlined and reports them as maybe used uninitialized.
            // The int8 path uses FastAddInput itself, which is left as it is:
            // zeroing its fields there stopped QAdd::forward from being inlined.
            FastAddInputWide()
            {
                this->zero_point = 0;
                this->leftScale2 = 0;
                this->multiplier = 0;
                this->nudgeHigh = 0u;
                this->negativeStep = 0u;
                this->shift = 0;
            }

            bool init(Storage_ zp, int32_t left_shift, int32_t mult, int32_t sh)
            {
                typedef StorageRange<Storage_> Range;
                if (!Range::known || (mult < 0) || (sh < 0) || (sh > 31) ||
                    (left_shift < 0) || (left_shift > 29))
                {
                    return false;
                }
                const int64_t z = static_cast<int64_t>(zp);
                const int64_t scale = static_cast<int64_t>(1) << (left_shift + 1);
                const int64_t lowest = (static_cast<int64_t>(Range::min) - z) * scale;
                const int64_t highest = (static_cast<int64_t>(Range::max) - z) * scale;
                if ((lowest < static_cast<int64_t>(INT32_MIN)) || (highest > static_cast<int64_t>(INT32_MAX)))
                {
                    return false;
                }
                this->zero_point = static_cast<int32_t>(z);
                this->leftScale2 = static_cast<int32_t>(scale);
                this->multiplier = mult;
                this->nudgeHigh = (sh > 0) ? (static_cast<uint32_t>(1) << (sh - 1)) : 0u;
                this->negativeStep = (sh > 0) ? 1u : 0u;
                this->shift = sh;
                return true;
            }
        };

        /**
         * One input of the reference loops: difference * 2^left_shift,
         * rescaled. The shifted value stops at the ends of int32, which only
         * a left shift outside TFLite's range reaches (20 for int8, 15 for
         * int16); one below 0 counts as 0 and one above 31 as 31.
         */
        inline int32_t qaddScaleInput(int32_t difference, int32_t left_shift, int32_t multiplier, int32_t shift)
        {
            const int32_t bits = (left_shift < 0) ? 0 : ((left_shift > 31) ? 31 : left_shift);
            const int64_t shifted = static_cast<int64_t>(difference) * (static_cast<int64_t>(1) << bits);
            const int64_t largest = static_cast<int64_t>(INT32_MAX);
            const int64_t smallest = static_cast<int64_t>(INT32_MIN);
            return multiplyByQuantizedMultiplier(
                static_cast<int32_t>((shifted > largest) ? largest : ((shifted < smallest) ? smallest : shifted)),
                multiplier, shift);
        }

        /**
         * QAdd's reference loop: the TFLite arithmetic, for any parameters.
         * Kept out of line so that QAdd::forward stays small enough to be
         * inlined into its caller (see there), and templated on the storage
         * types only, with a run-time length, so that every QAdd of the same
         * storage types shares one copy instead of one per length.
         */
        template<typename InA, typename InB, typename Out>
        TINYMIND_NOINLINE void qaddReference(const InA* a, const InB* b, Out* out, std::size_t n,
                                             InA zeroPointA, InB zeroPointB, int32_t left_shift,
                                             int32_t multA, int32_t shiftA,
                                             int32_t multB, int32_t shiftB,
                                             const Requantizer<int32_t, Out>& requantizer)
        {
            // Copy the requantizer into a local: every output store is an
            // int8_t write, which may alias it, so its fields would otherwise
            // be reloaded once per element.
            const int32_t zpA = static_cast<int32_t>(zeroPointA);
            const int32_t zpB = static_cast<int32_t>(zeroPointB);
            const Requantizer<int32_t, Out> rq = requantizer;

            for (std::size_t i = 0; i < n; ++i)
            {
                const int32_t scaled_a = qaddScaleInput(static_cast<int32_t>(a[i]) - zpA, left_shift, multA, shiftA);
                const int32_t scaled_b = qaddScaleInput(static_cast<int32_t>(b[i]) - zpB, left_shift, multB, shiftB);
                out[i] = rq.apply(limitedSum<int32_t>(scaled_a, scaled_b));
            }
        }

        /**
         * FastAddInputWide for a zero point of 0 and a shift of at least 1,
         * with the terms those fix taken out of the loop: 2x = q <<
         * (left_shift + 1), and the high word of 2x * m + 2^31 + 2^32 *
         * (2^(e-1) - [2x < 0]) shifted right by e. Same result as
         * FastAddInputWide for those parameters. Used by QAdd's wide loop for
         * TFLite's int16 ADD (see qaddHalfAndScaled).
         */
        template<typename Storage_, typename Rounding_ = DefaultRounding>
        struct FastAddInputZeroPoint0
        {
            // Zeroed, so that no field is ever indeterminate. A caller reads
            // them only after init() returned true, which sets every one, but
            // g++ 15 at -O2 and above cannot see that once the caller is
            // inlined and reports them as maybe used uninitialized.
            int32_t leftShift2 = 0;
            int32_t multiplier = 0;
            uint32_t nudgeHigh = 0;
            int32_t shift = 0;

            bool init(Storage_ zp, int32_t left_shift, int32_t mult, int32_t sh)
            {
                FastAddInputWide<Storage_> wide;
                if ((zp != 0) || (sh < 1) || !wide.init(zp, left_shift, mult, sh))
                {
                    return false;
                }
                leftShift2 = left_shift + 1;
                multiplier = mult;
                nudgeHigh = static_cast<uint32_t>(1) << (sh - 1);
                shift = sh;
                return true;
            }

            int32_t apply(int32_t q) const
            {
                const int32_t x2 = static_cast<int32_t>(static_cast<uint32_t>(q) << leftShift2);
                if (detail::RoundsOnce<Rounding_>::value)
                {
                    const uint64_t product = static_cast<uint64_t>(
                        static_cast<int64_t>(x2) * static_cast<int64_t>(multiplier));
                    return static_cast<int32_t>(static_cast<uint32_t>(product >> 32) + nudgeHigh) >> shift;
                }
                const uint64_t nudge =
                    (static_cast<uint64_t>(nudgeHigh - (static_cast<uint32_t>(x2) >> 31)) << 32) |
                    static_cast<uint32_t>(0x80000000u);
                const uint64_t v = nudge + static_cast<uint64_t>(
                    static_cast<int64_t>(x2) * static_cast<int64_t>(multiplier));
                return static_cast<int32_t>(static_cast<uint32_t>(v >> 32)) >> shift;
            }
        };

        /**
         * An input rescaled by exactly 1/2 (multiplier 2^30, shift 0) with a
         * zero point of 0 and left_shift >= 1: the reference's (q <<
         * left_shift) * 2^30 / 2^31 has nothing to round, so the rescale is
         * q << (left_shift - 1). In TFLite's int16 ADD the input with the
         * larger scale always has it, its ratio being scale / (2 * larger
         * scale).
         */
        template<typename Storage_>
        struct FastAddInputHalf
        {
            // Zeroed: see FastAddInputZeroPoint0.
            int32_t leftShift = 0;

            bool init(Storage_ zp, int32_t left_shift, int32_t mult, int32_t sh)
            {
                FastAddInputWide<Storage_> wide;
                if ((zp != 0) || (mult != (static_cast<int32_t>(1) << 30)) || (sh != 0) || (left_shift < 1) ||
                    !wide.init(zp, left_shift, mult, sh))
                {
                    return false;
                }
                leftShift = left_shift - 1;
                return true;
            }

            int32_t apply(int32_t q) const
            {
                return static_cast<int32_t>(static_cast<uint32_t>(q) << leftShift);
            }
        };

        /**
         * QAdd's wide loop for TFLite's int16 ADD: one input exactly halved
         * (FastAddInputHalf), the other through FastAddInputZeroPoint0, and
         * the output in the FastRequantizer form before saturation, clamped
         * once to [qmin, qmax]. The result is the reference loop's;
         * this one holds fewer values, which keeps more of them in registers
         * on Cortex-M4. Out of line, so that it has the registers to itself.
         */
        template<typename T, typename Out>
        TINYMIND_NOINLINE void qaddHalfAndScaled(const T* scaled, const T* half, Out* out, std::size_t n,
                                                 const FastAddInputZeroPoint0<T>& scaledInput,
                                                 const FastAddInputHalf<T>& halfInput,
                                                 const FastRequantizer<Out>& fastOut, int32_t qmin, int32_t qmax)
        {
            const FastAddInputZeroPoint0<T> s = scaledInput;
            const FastAddInputHalf<T> h = halfInput;
            const FastRequantizer<Out> rq = fastOut;
            for (std::size_t i = 0; i < n; ++i)
            {
                const int32_t sum = s.apply(static_cast<int32_t>(scaled[i])) + h.apply(static_cast<int32_t>(half[i]));
                int32_t r = rq.applyUnsaturated(sum);
                r = (r < qmin) ? qmin : r;
                r = (r > qmax) ? qmax : r;
                out[i] = static_cast<Out>(r);
            }
        }

        // Inputs of different storage types: no such loop (the inputs could
        // not swap places).
        template<typename InA, typename InB, typename Out>
        inline bool qaddExactHalf(const InA*, const InB*, Out*, std::size_t, InA, InB, int32_t,
                                  int32_t, int32_t, int32_t, int32_t,
                                  const FastRequantizer<Out>&, int32_t, int32_t)
        {
            return false;
        }

        // Addition commutes, so either input may be the halved one.
        template<typename T, typename Out>
        inline bool qaddExactHalf(const T* a, const T* b, Out* out, std::size_t n, T zeroPointA, T zeroPointB,
                                  int32_t left_shift, int32_t multA, int32_t shiftA, int32_t multB, int32_t shiftB,
                                  const FastRequantizer<Out>& fastOut, int32_t qmin, int32_t qmax)
        {
            FastAddInputZeroPoint0<T> scaled;
            FastAddInputHalf<T> half;
            if (half.init(zeroPointB, left_shift, multB, shiftB) &&
                scaled.init(zeroPointA, left_shift, multA, shiftA))
            {
                qaddHalfAndScaled(a, b, out, n, scaled, half, fastOut, qmin, qmax);
                return true;
            }
            if (half.init(zeroPointA, left_shift, multA, shiftA) &&
                scaled.init(zeroPointB, left_shift, multB, shiftB))
            {
                qaddHalfAndScaled(b, a, out, n, scaled, half, fastOut, qmin, qmax);
                return true;
            }
            return false;
        }

        /**
         * QAdd's loop for storage wider than 8 bits (Wide true). TFLite's
         * int16 ADD (zero points 0, one input exactly halved) runs
         * qaddHalfAndScaled, with the output in FastRequantizer's form over
         * the storage's whole range and then clamped to [qmin, qmax], so
         * that a fused activation keeps the fast form; the two clamps give
         * the reference's one, since qmin and qmax lie inside the storage
         * range. Other parameters in FastAddInputWide's domain rescale both
         * inputs with it and requantize with Requantizer::apply. Returns
         * false, having written nothing, when the inputs do not fit. The int8
         * instantiation is an inline `return false`, so it adds no code to
         * the int8 kernels; the wide one is kept out of line for the reason
         * qaddReference is.
         */
        template<bool Wide>
        struct QAddWideForm
        {
            template<typename InA, typename InB, typename Out>
            static bool run(const InA*, const InB*, Out*, std::size_t, InA, InB, int32_t,
                            int32_t, int32_t, int32_t, int32_t, const Requantizer<int32_t, Out>&)
            {
                return false;
            }
        };

        template<>
        struct QAddWideForm<true>
        {
            template<typename InA, typename InB, typename Out>
            TINYMIND_NOINLINE static bool run(const InA* a, const InB* b, Out* out, std::size_t n,
                                              InA zeroPointA, InB zeroPointB, int32_t left_shift,
                                              int32_t multA, int32_t shiftA, int32_t multB, int32_t shiftB,
                                              const Requantizer<int32_t, Out>& requantizer)
            {
                FastAddInputWide<InA> fastA;
                FastAddInputWide<InB> fastB;
                if (!fastA.init(zeroPointA, left_shift, multA, shiftA) ||
                    !fastB.init(zeroPointB, left_shift, multB, shiftB))
                {
                    return false;
                }
                // A local copy: an output store may alias the requantizer.
                const Requantizer<int32_t, Out> rq = requantizer;
                typedef StorageRange<Out> Range;
                Requantizer<int32_t, Out> whole = rq;
                whole.qmin = static_cast<Out>(Range::min);
                whole.qmax = static_cast<Out>(Range::max);
                FastRequantizer<Out> fastOut;
                if (fastOut.init(whole) &&
                    qaddExactHalf(a, b, out, n, zeroPointA, zeroPointB, left_shift, multA, shiftA, multB, shiftB,
                                  fastOut, static_cast<int32_t>(rq.qmin), static_cast<int32_t>(rq.qmax)))
                {
                    return true;
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    const int32_t sum = fastA.apply(static_cast<int32_t>(a[i])) +
                                        fastB.apply(static_cast<int32_t>(b[i]));
                    out[i] = rq.apply(sum);
                }
                return true;
            }
        };

    } // namespace detail

    template<
        typename InAStorage_,
        typename InBStorage_,
        typename OutStorage_,
        std::size_t N_>
    struct QAdd
    {
        typedef InAStorage_ InAType;
        typedef InBStorage_ InBType;
        typedef OutStorage_ OutType;

        static constexpr std::size_t Size = N_;

        InAType input_a_zero_point;
        InBType input_b_zero_point;
        int32_t left_shift;
        int32_t input_a_multiplier;
        int32_t input_a_shift;
        int32_t input_b_multiplier;
        int32_t input_b_shift;
        Requantizer<int32_t, OutType> output_requantizer;

        void forward(const InAType* a, const InBType* b, OutType* out) const
        {
            // Decode both input rescalings and the output requantizer once.
            // When all three fit the fast forms, which covers TFLite ADD
            // without a fused activation, one loop does the work. Anything
            // else takes the reference loop, kept out of line: with it
            // inlined here, forward() grows past what the compiler inlines
            // into its caller, and a const layer object (as the importers
            // emit) no longer has its parameters folded into the loop as
            // constants -- 41% slower on the F411 than with them folded.
            detail::FastAddInput<InAType> fastA;
            detail::FastAddInput<InBType> fastB;
            detail::FastRequantizer<OutType> fastOut;
            if (fastA.init(input_a_zero_point, left_shift, input_a_multiplier, input_a_shift) &&
                fastB.init(input_b_zero_point, left_shift, input_b_multiplier, input_b_shift) &&
                fastOut.init(output_requantizer))
            {
                for (std::size_t i = 0; i < N_; ++i)
                {
                    const int32_t sum = fastA.apply(static_cast<int32_t>(a[i])) +
                                        fastB.apply(static_cast<int32_t>(b[i]));
                    out[i] = fastOut.apply(sum);
                }
                return;
            }
            // int16 at TFLite's left shift of 15: FastAddInput's arithmetic over
            // its widest domain (FastAddInputWide).
            if (detail::QAddWideForm<(sizeof(InAType) > 1) || (sizeof(InBType) > 1)>::run(
                    a, b, out, N_, input_a_zero_point, input_b_zero_point, left_shift,
                    input_a_multiplier, input_a_shift, input_b_multiplier, input_b_shift, output_requantizer))
            {
                return;
            }
            detail::qaddReference(a, b, out, N_, input_a_zero_point, input_b_zero_point, left_shift,
                                  input_a_multiplier, input_a_shift,
                                  input_b_multiplier, input_b_shift, output_requantizer);
        }
    };

    /**
     * QAdd with operand B broadcast: a holds N values, b holds NB, N is a
     * multiple of NB, and a[i] meets b[i % NB]. NB = 1 is a scalar (an add of
     * a constant); NB = C over an NHWC map is a per-channel vector. The same
     * parameters and arithmetic as QAdd per element, so TFLite Micro's
     * broadcasting int8 ADD, bit for bit: the fast forms when all three
     * rescalings allow them, else QAdd's reference loop, one block of NB at
     * a time.
     */
    template<
        typename InAStorage_,
        typename InBStorage_,
        typename OutStorage_,
        std::size_t N_,
        std::size_t NB_>
    struct QAddBroadcast
    {
        typedef InAStorage_ InAType;
        typedef InBStorage_ InBType;
        typedef OutStorage_ OutType;

        static constexpr std::size_t Size = N_;
        static constexpr std::size_t BroadcastSize = NB_;

        static_assert(NB_ > 0 && N_ % NB_ == 0, "B's size must divide A's.");

        InAType input_a_zero_point;
        InBType input_b_zero_point;
        int32_t left_shift;
        int32_t input_a_multiplier;
        int32_t input_a_shift;
        int32_t input_b_multiplier;
        int32_t input_b_shift;
        Requantizer<int32_t, OutType> output_requantizer;

        void forward(const InAType* a, const InBType* b, OutType* out) const
        {
            detail::FastAddInput<InAType> fastA;
            detail::FastAddInput<InBType> fastB;
            detail::FastRequantizer<OutType> fastOut;
            if (fastA.init(input_a_zero_point, left_shift, input_a_multiplier, input_a_shift) &&
                fastB.init(input_b_zero_point, left_shift, input_b_multiplier, input_b_shift) &&
                fastOut.init(output_requantizer))
            {
                for (std::size_t base = 0; base < N_; base += NB_)
                {
                    for (std::size_t c = 0; c < NB_; ++c)
                    {
                        const int32_t sum = fastA.apply(static_cast<int32_t>(a[base + c])) +
                                            fastB.apply(static_cast<int32_t>(b[c]));
                        out[base + c] = fastOut.apply(sum);
                    }
                }
                return;
            }
            for (std::size_t base = 0; base < N_; base += NB_)
            {
                detail::qaddReference(a + base, b, out + base, NB_, input_a_zero_point, input_b_zero_point,
                                      left_shift, input_a_multiplier, input_a_shift,
                                      input_b_multiplier, input_b_shift, output_requantizer);
            }
        }
    };

    namespace detail {

        /**
         * QSub's reference loop: TFLite's SUB arithmetic for any parameters,
         * which is ADD's with the two rescaled inputs subtracted. reversed
         * subtracts a's term from b's (b - a), for a SUB whose broadcast
         * operand is the minuend. Out of line for qaddReference's reason.
         */
        template<typename InA, typename InB, typename Out>
        TINYMIND_NOINLINE void qsubReference(const InA* a, const InB* b, Out* out, std::size_t n, bool reversed,
                                             InA zeroPointA, InB zeroPointB, int32_t left_shift,
                                             int32_t multA, int32_t shiftA,
                                             int32_t multB, int32_t shiftB,
                                             const Requantizer<int32_t, Out>& requantizer)
        {
            const int32_t zpA = static_cast<int32_t>(zeroPointA);
            const int32_t zpB = static_cast<int32_t>(zeroPointB);
            const Requantizer<int32_t, Out> rq = requantizer;

            for (std::size_t i = 0; i < n; ++i)
            {
                const int32_t scaled_a = qaddScaleInput(static_cast<int32_t>(a[i]) - zpA, left_shift, multA, shiftA);
                const int32_t scaled_b = qaddScaleInput(static_cast<int32_t>(b[i]) - zpB, left_shift, multB, shiftB);
                const int32_t minuend = reversed ? scaled_b : scaled_a;
                const int32_t subtrahend = reversed ? scaled_a : scaled_b;
                // minuend - subtrahend: -x is ~x + 1, and ~x always fits.
                out[i] = rq.apply(limitedSum<int32_t>(minuend, ~subtrahend, 1));
            }
        }

    } // namespace detail

    /**
     * Quantized element-wise SUB (TFLite SUB semantics): out = a - b, with
     * QAdd's parameters and rescaling (TFLite Micro prepares SUB exactly as
     * ADD) and the two rescaled inputs subtracted instead of added. Negating
     * an input or a multiplier and adding would not do: the reference's high
     * multiply rounds a tie away from zero only for a positive product, so
     * rescale(-x) is not always -rescale(x). FastAddInput's form is exact
     * per input, so the fast loop subtracts its two results.
     */
    template<
        typename InAStorage_,
        typename InBStorage_,
        typename OutStorage_,
        std::size_t N_>
    struct QSub
    {
        typedef InAStorage_ InAType;
        typedef InBStorage_ InBType;
        typedef OutStorage_ OutType;

        static constexpr std::size_t Size = N_;

        InAType input_a_zero_point;
        InBType input_b_zero_point;
        int32_t left_shift;
        int32_t input_a_multiplier;
        int32_t input_a_shift;
        int32_t input_b_multiplier;
        int32_t input_b_shift;
        Requantizer<int32_t, OutType> output_requantizer;

        void forward(const InAType* a, const InBType* b, OutType* out) const
        {
            detail::FastAddInput<InAType> fastA;
            detail::FastAddInput<InBType> fastB;
            detail::FastRequantizer<OutType> fastOut;
            if (fastA.init(input_a_zero_point, left_shift, input_a_multiplier, input_a_shift) &&
                fastB.init(input_b_zero_point, left_shift, input_b_multiplier, input_b_shift) &&
                fastOut.init(output_requantizer))
            {
                for (std::size_t i = 0; i < N_; ++i)
                {
                    const int32_t difference = fastA.apply(static_cast<int32_t>(a[i])) -
                                               fastB.apply(static_cast<int32_t>(b[i]));
                    out[i] = fastOut.apply(difference);
                }
                return;
            }
            detail::qsubReference(a, b, out, N_, false, input_a_zero_point, input_b_zero_point, left_shift,
                                  input_a_multiplier, input_a_shift,
                                  input_b_multiplier, input_b_shift, output_requantizer);
        }
    };

    /**
     * QSub with operand B broadcast, as QAddBroadcast: a holds N values, b
     * holds NB, and a[i] meets b[i % NB]. Subtraction does not commute, so
     * Reversed_ says which operand is the minuend: false computes a - b,
     * true b - a (a SUB whose first operand is the broadcast one, which the
     * caller passes as b with its own parameters).
     */
    template<
        typename InAStorage_,
        typename InBStorage_,
        typename OutStorage_,
        std::size_t N_,
        std::size_t NB_,
        bool Reversed_ = false>
    struct QSubBroadcast
    {
        typedef InAStorage_ InAType;
        typedef InBStorage_ InBType;
        typedef OutStorage_ OutType;

        static constexpr std::size_t Size = N_;
        static constexpr std::size_t BroadcastSize = NB_;
        static constexpr bool Reversed = Reversed_;

        static_assert(NB_ > 0 && N_ % NB_ == 0, "B's size must divide A's.");

        InAType input_a_zero_point;
        InBType input_b_zero_point;
        int32_t left_shift;
        int32_t input_a_multiplier;
        int32_t input_a_shift;
        int32_t input_b_multiplier;
        int32_t input_b_shift;
        Requantizer<int32_t, OutType> output_requantizer;

        void forward(const InAType* a, const InBType* b, OutType* out) const
        {
            detail::FastAddInput<InAType> fastA;
            detail::FastAddInput<InBType> fastB;
            detail::FastRequantizer<OutType> fastOut;
            if (fastA.init(input_a_zero_point, left_shift, input_a_multiplier, input_a_shift) &&
                fastB.init(input_b_zero_point, left_shift, input_b_multiplier, input_b_shift) &&
                fastOut.init(output_requantizer))
            {
                for (std::size_t base = 0; base < N_; base += NB_)
                {
                    for (std::size_t c = 0; c < NB_; ++c)
                    {
                        const int32_t sa = fastA.apply(static_cast<int32_t>(a[base + c]));
                        const int32_t sb = fastB.apply(static_cast<int32_t>(b[c]));
                        out[base + c] = fastOut.apply(Reversed_ ? (sb - sa) : (sa - sb));
                    }
                }
                return;
            }
            for (std::size_t base = 0; base < N_; base += NB_)
            {
                detail::qsubReference(a + base, b, out + base, NB_, Reversed_, input_a_zero_point,
                                      input_b_zero_point, left_shift, input_a_multiplier, input_a_shift,
                                      input_b_multiplier, input_b_shift, output_requantizer);
            }
        }
    };

} // namespace tinymind
