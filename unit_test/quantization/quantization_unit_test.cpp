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

// Phase 1 quantization unit tests.
//
// Exercises the integer requantization primitives in cpp/qaffine.hpp:
//
//   * SaturatingRoundingDoublingHighMul edge cases (INT32_MIN x INT32_MIN
//     saturates, sign of nudge follows sign of product).
//   * RoundingDivideByPOT (no-op for shift<=0, rounding semantics for >0).
//   * quantizeMultiplier round-trips for ratios <1, ==1, >1, and 0.0.
//   * Requantizer.apply for identity, halving, doubling, zero-point bias,
//     and saturation at the destination storage bounds.
//   * QAffineTensor float scale field present under
//     TINYMIND_ENABLE_FLOAT=1.

#include <cstdint>
#include <climits>
#include <cstring>
#include <type_traits>
#include <utility>
#include <cmath>
#include <limits>
#include <tuple>
#include <memory>
#include <vector>
#include <algorithm>
#include <random>
#include <array>
#include <deque>

#include "qaffine.hpp"
#include "qcalibration.hpp"
#include "qactivations.hpp"
#include "qdense.hpp"
#include "qmoe.hpp"
#include "qconv2d.hpp"
#include "qpool2d.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"
#include "qtrain.hpp"
#include "qbridge.hpp"
#include "qadd.hpp"
#include "qmul.hpp"
#include "qconcat.hpp"
#include "qpad.hpp"
#include "qminmax.hpp"
#include "qprelu.hpp"
#include "qresize.hpp"
#include "qlayout.hpp"
#include "qbatchmatmul.hpp"
#include "qlstmsequence.hpp"
#include "qsvdf.hpp"
#include "qtta.hpp"
#include "qdetection.hpp"
#include "qoverlap.hpp"
#include "qbanded.hpp"
#include "qrowband.hpp"
#include "qbatchnorm.hpp"
#include "qlayernorm.hpp"
#include "qsoftmax.hpp"
#include "qsoftmax_fixedpoint.hpp"
#include "qlstm.hpp"
#include "qgru.hpp"
#include "qcfc.hpp"
#include "qfft1d.hpp"
#include "qmel.hpp"
#include "qfeatures.hpp"
#include "qanomaly.hpp"
#include "quncertainty.hpp"
#include "qmicrofrontend.hpp"
#include "qfomo.hpp"
#include "qint4.hpp"
#include "qpalette.hpp"
#include "qweightblob.hpp"
#include "qconvgeneral.hpp"
#include "qconvtranspose2d.hpp"
#include "qattention1d.hpp"
#include "qattention_softmax.hpp"
#include "qcausalattention1d.hpp"
#include "qcausalattention_softmax.hpp"
#include "qcrossattention.hpp"
#include "qkvcache.hpp"
#include "qssm.hpp"
#include "qtree.hpp"
#include "qmha.hpp"
#include "qembedding.hpp"
#include "qpositional.hpp"
#include "qformat.hpp"
#include "qanfis.hpp"
#include "anfis.hpp"
#include "include/tinymind_fp16.hpp"
#include "include/simd/simd_dispatch.hpp"
#include "compiler.h"

#define BOOST_TEST_MODULE quantization_unit_test
TINYMIND_DISABLE_WARNING_PUSH
TINYMIND_DISABLE_WARNING_GCC_ONLY("-Wdangling-reference")
#include <boost/test/included/unit_test.hpp>
TINYMIND_DISABLE_WARNING_POP

using tinymind::saturatingRoundingDoublingHighMul;
using tinymind::roundingDivideByPOT;
using tinymind::Requantizer;
using tinymind::QAffineTensor;
using tinymind::qrelu;
using tinymind::qreluBuffer;
using tinymind::qrelu6;
using tinymind::qrelu6Buffer;
using tinymind::clampForRelu;
using tinymind::clampForRelu6;
using tinymind::QDense;
using tinymind::QMixtureOfExperts;
using tinymind::QTopKMixtureOfExperts;
using tinymind::QConv2D;
using tinymind::QMaxPool2D;
using tinymind::QAvgPool2D;
using tinymind::QGlobalAvgPool2D;
using tinymind::QDepthwiseConv2D;
using tinymind::QPointwiseConv2D;
using tinymind::QConv2DPerChannel;
using tinymind::QPointwiseConv2DPerChannel;
using tinymind::QAdd;
using tinymind::QMul;
using tinymind::QConcat2_2D;
using tinymind::QPad2D;
using tinymind::QBatchNorm1D;
using tinymind::QBatchNorm2D;
using tinymind::QBatchNormChannelParams;
using tinymind::QLayerNorm1D;
using tinymind::QSoftmax1D;
using tinymind::qIntegerSqrt64;
using tinymind::qInvSqrtQ30;
#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
using tinymind::quantizeMultiplier;
using tinymind::AffineParams;
using tinymind::RangeObserver;
using tinymind::computeAffineParamsAsymmetric;
using tinymind::computeAffineParamsSymmetric;
using tinymind::quantize;
using tinymind::dequantize;
using tinymind::quantizeBuffer;
using tinymind::dequantizeBuffer;
using tinymind::computePerChannelSymmetricScales;
using tinymind::buildRequantizer;
using tinymind::computeQuantizedSix;
using tinymind::computeQuantizedThreshold;
using tinymind::buildQSigmoidLUT;
using tinymind::buildQTanhLUT;
using tinymind::buildRescaler;
using tinymind::buildQAddParams;
using tinymind::QAddParams;
using tinymind::buildQMulRequantizer;
using tinymind::foldBatchNorm;
using tinymind::buildQBatchNormChannelParams;
using tinymind::buildQSoftmaxExpLUT;
using tinymind::quantizeLayerNormGamma;
using tinymind::quantizeLayerNormBeta;
using tinymind::buildQLayerNormOutputParams;
using tinymind::quantizeLayerNormEpsilon;
using tinymind::kQSoftmaxExpLUTSize;
using tinymind::QLSTMScales;
using tinymind::QLSTMParams;
using tinymind::buildQLSTMParams;
using tinymind::quantizeQLSTMBiases;
using tinymind::QGRUScales;
using tinymind::QGRUParams;
using tinymind::buildQGRUParams;
using tinymind::quantizeQGRUBiases;
using tinymind::QCfCScales;
using tinymind::QCfCParams;
using tinymind::buildQCfCParams;
using tinymind::quantizeQCfCBias;
using tinymind::quantizeQCfCTimeBias;
using tinymind::buildQFFTTwiddles;
using tinymind::qAttentionInvSqrt;
using tinymind::PercentileObserver;
using tinymind::KLDivergenceObserver;
using tinymind::crossLayerEqualizeDense;
using tinymind::crossLayerEqualizeConv2D;
#endif
using tinymind::kQActivationLUTSize;
using tinymind::qActivationLUTIndex;
using tinymind::qApplyLUT;
using tinymind::qApplyLUTBuffer;

namespace {

constexpr int32_t kQ31One = static_cast<int32_t>(0x7FFFFFFF); // ~ 1.0 in Q0.31

// Construct a Requantizer for symmetric int8 output (qmin=-128, qmax=127)
// from a Q0.31 multiplier and a shift, with zero_point = 0.
Requantizer<int32_t, int8_t> makeI8Requant(int32_t multiplier, int32_t shift, int8_t zp = 0)
{
    Requantizer<int32_t, int8_t> r;
    r.multiplier = multiplier;
    r.shift = shift;
    r.zero_point = zp;
    r.qmin = static_cast<int8_t>(-128);
    r.qmax = static_cast<int8_t>(127);
    return r;
}

} // namespace

BOOST_AUTO_TEST_SUITE(quantization)

BOOST_AUTO_TEST_CASE(saturating_high_mul_basic)
{
    // Q31 1.0 (kQ31One ~= 2^31 - 1) multiplied by any int32 returns
    // approximately the input (off by ~1 ULP because kQ31One is just
    // under 1.0 and rounding favors nearest).
    BOOST_TEST(saturatingRoundingDoublingHighMul(0, kQ31One) == 0);
    BOOST_TEST(saturatingRoundingDoublingHighMul(1000, kQ31One) == 1000);
    BOOST_TEST(saturatingRoundingDoublingHighMul(-1000, kQ31One) == -1000);

    // Q31 0.5 == 1<<30. Multiplying doubles and shifts: result is input/2.
    const int32_t half = static_cast<int32_t>(1) << 30;
    BOOST_TEST(saturatingRoundingDoublingHighMul(1000, half) == 500);
    BOOST_TEST(saturatingRoundingDoublingHighMul(-1000, half) == -500);
}

BOOST_AUTO_TEST_CASE(quantize_multiplier_renormalizes_rounded_up_mantissa)
{
    using tinymind::quantizeMultiplier;

    // A ratio whose frexp mantissa rounds up to exactly 2^31 trips the
    // renormalize edge case: the multiplier is halved and the shift bumped.
    int32_t mult = 0, shift = 0;
    quantizeMultiplier(1.0 - 1e-10, mult, shift);
    BOOST_TEST(mult == (static_cast<int32_t>(1) << 30));
    BOOST_TEST(shift == -1);

    // Sanity: the zero-ratio fast path is unaffected.
    quantizeMultiplier(0.0, mult, shift);
    BOOST_TEST(mult == 0);
    BOOST_TEST(shift == 0);
}

BOOST_AUTO_TEST_CASE(saturating_high_mul_int_min_squared_saturates)
{
    // The one overflow case in gemmlowp: INT32_MIN * INT32_MIN would yield
    // 2^62, doubled to 2^63 which doesn't fit in int32; saturate to MAX.
    const int32_t imin = static_cast<int32_t>(0x80000000);
    BOOST_TEST(saturatingRoundingDoublingHighMul(imin, imin) == static_cast<int32_t>(0x7FFFFFFF));
}

BOOST_AUTO_TEST_CASE(saturating_high_mul_matches_gemmlowp_form)
{
    // saturatingRoundingDoublingHighMul is written as one add and an
    // arithmetic shift. This is gemmlowp's original: a sign-dependent nudge
    // and a division that truncates toward zero. Every requantized int8
    // byte (and every integration golden) depends on the two agreeing, so
    // lock them together on the inputs where a rounding slip would show:
    // products sitting exactly on a half (k * 2^31 +/- 2^30, and one either
    // side), the int32 extremes, and a random sweep.
    const auto gemmlowp = [](int32_t a, int32_t b) -> int32_t
    {
        const int32_t imin = static_cast<int32_t>(0x80000000);
        if ((a == imin) && (b == imin))
        {
            return static_cast<int32_t>(0x7FFFFFFF);
        }
        const int64_t ab = static_cast<int64_t>(a) * static_cast<int64_t>(b);
        const int32_t nudge = (ab >= 0) ? (1 << 30) : (1 - (1 << 30));
        return static_cast<int32_t>((ab + nudge) / (static_cast<int64_t>(1) << 31));
    };

    std::size_t mismatches = 0;
    std::size_t cases = 0;
    const auto check = [&](int32_t a, int32_t b)
    {
        ++cases;
        if (saturatingRoundingDoublingHighMul(a, b) != gemmlowp(a, b))
        {
            ++mismatches;
        }
    };

    static const int32_t kEdges[] =
    {
        INT32_MIN, INT32_MIN + 1, -(1 << 30) - 1, -(1 << 30), -(1 << 30) + 1,
        -3, -2, -1, 0, 1, 2, 3,
        (1 << 30) - 1, 1 << 30, (1 << 30) + 1, INT32_MAX - 1, INT32_MAX
    };
    for (const int32_t a : kEdges)
    {
        for (const int32_t b : kEdges)
        {
            check(a, b);
        }
    }

    // Ties: b = 2 makes the product 2a, so a = k * 2^30 +/- 2^29 lands the
    // product on k * 2^31 +/- 2^30 -- exactly half a unit in the result.
    static const int32_t kOffsets[] =
    {
        -(1 << 29) - 1, -(1 << 29), -(1 << 29) + 1,
        (1 << 29) - 1, 1 << 29, (1 << 29) + 1
    };
    for (int32_t k = -1; k <= 1; ++k)
    {
        for (const int32_t off : kOffsets)
        {
            check(k * (1 << 30) + off, 2);
            check(2, k * (1 << 30) + off);
        }
    }
    // b = 1 << 30 makes the product a * 2^30: odd a is a tie, for every a.
    for (int32_t a = -5000; a <= 5000; ++a)
    {
        check(a, 1 << 30);
        check(a, -(1 << 30));
    }

    uint32_t s = 0x9E3779B9u;
    for (int i = 0; i < 1000000; ++i)
    {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const int32_t a = static_cast<int32_t>(s);
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const int32_t b = static_cast<int32_t>(s);
        check(a, b);
        check(a >> (i & 31), b);
    }

    BOOST_TEST(cases > 2000000u);
    BOOST_TEST(mismatches == 0u);
}

BOOST_AUTO_TEST_CASE(fused_requantize_matches_two_step_rounding)
{
    // Requantizer::apply takes roundingHighMulDivideByPOT (one 64-bit
    // rounding) whenever multiplier >= 0 and shift >= 2. It must equal
    // gemmlowp's two roundings -- the high multiply with its sign-dependent
    // nudge, then the remainder/threshold divide -- bit for bit, ties
    // included, or every requantized byte and integration golden moves.
    const auto twoStep = [](int32_t x, int32_t m, int32_t e) -> int32_t
    {
        const int32_t imin = static_cast<int32_t>(0x80000000);
        int32_t h;
        if ((x == imin) && (m == imin))
        {
            h = static_cast<int32_t>(0x7FFFFFFF);
        }
        else
        {
            const int64_t ab = static_cast<int64_t>(x) * static_cast<int64_t>(m);
            const int32_t nudge = (ab >= 0) ? (1 << 30) : (1 - (1 << 30));
            h = static_cast<int32_t>((ab + nudge) / (static_cast<int64_t>(1) << 31));
        }
        if (e <= 0)
        {
            return h;
        }
        const int32_t mask = static_cast<int32_t>((static_cast<uint32_t>(1) << e) - 1u);
        const int32_t threshold = (mask >> 1) + ((h < 0) ? 1 : 0);
        return (h >> e) + (((h & mask) > threshold) ? 1 : 0);
    };

    std::size_t mismatches = 0;
    std::size_t cases = 0;
    const auto check = [&](int32_t x, int32_t m, int32_t e)
    {
        ++cases;
        if (tinymind::roundingHighMulDivideByPOT(x, m, e) != twoStep(x, m, e))
        {
            ++mismatches;
        }
    };

    static const int32_t kX[] =
    {
        INT32_MIN, INT32_MIN + 1, -(1 << 30) - 1, -(1 << 30), -(1 << 30) + 1,
        -65536, -3, -2, -1, 0, 1, 2, 3, 65535,
        (1 << 30) - 1, 1 << 30, INT32_MAX - 1, INT32_MAX
    };
    static const int32_t kM[] =
    {
        0, 1, 2, 3, 1 << 29, 1 << 30, (1 << 30) + 1, INT32_MAX - 1, INT32_MAX
    };
    for (int32_t e = 2; e <= 31; ++e)
    {
        for (const int32_t x : kX)
        {
            for (const int32_t m : kM)
            {
                check(x, m, e);
            }
        }
        // m = 2^30 halves x exactly, so both roundings hit ties: odd x is a
        // tie in the high multiply, and small e puts the divide on halves.
        for (int32_t x = -3000; x <= 3000; ++x)
        {
            check(x, 1 << 30, e);
            check(x, 1 << 29, e);
        }
    }

    uint32_t s = 0x2545F491u;
    for (int i = 0; i < 1000000; ++i)
    {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const int32_t x = static_cast<int32_t>(s);
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const int32_t m = static_cast<int32_t>(s & 0x7FFFFFFFu);
        const int32_t e = 2 + static_cast<int32_t>(s % 30u);
        check(x, m, e);
        check(x >> (i & 31), m >> ((i >> 5) & 31), e);
    }

    // Whole apply() over every shift and both multiplier signs: the fast
    // path and the general path must agree with the two-step reference.
    for (int i = 0; i < 200000; ++i)
    {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        Requantizer<int32_t, int8_t, tinymind::DoubleRounding> rq;
        rq.multiplier = static_cast<int32_t>(s);
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        rq.shift = static_cast<int32_t>(s % 40u) - 8;
        rq.zero_point = static_cast<int8_t>(s >> 8);
        int8_t lo = static_cast<int8_t>(s >> 16);
        int8_t hi = static_cast<int8_t>(s >> 24);
        if (lo > hi)
        {
            const int8_t t = lo;
            lo = hi;
            hi = t;
        }
        rq.qmin = lo;
        rq.qmax = hi;
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        int32_t acc = static_cast<int32_t>(s) >> (i & 15);
        if (rq.shift < 0)
        {
            acc >>= (1 - rq.shift);   // keep the left shift in int32 range
        }
        const int32_t ls = (rq.shift < 0) ? -rq.shift : 0;
        int32_t v = twoStep(acc * (static_cast<int32_t>(1) << ls), rq.multiplier,
                            (rq.shift > 0) ? rq.shift : 0) + rq.zero_point;
        v = (v < lo) ? lo : ((v > hi) ? hi : v);
        ++cases;
        if (static_cast<int32_t>(rq.apply(acc)) != v)
        {
            ++mismatches;
        }
    }

    BOOST_TEST(cases > 2000000u);
    BOOST_TEST(mismatches == 0u);
}

namespace fast_requantizer_test {

    // FastRequantizer must accept exactly the requantizers it can serve
    // and, for those, return what Requantizer::apply returns.
    template<typename Dst>
    void check(std::size_t& cases, std::size_t& accepted, std::size_t& mismatches)
    {
        typedef tinymind::detail::StorageRange<Dst> Range;
        uint32_t s = 0x6C8E9CF5u;
        const auto next = [&s]() -> uint32_t
        {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            return s;
        };
        for (int i = 0; i < 300000; ++i)
        {
            Requantizer<int32_t, Dst> rq;
            const uint32_t r = next();
            rq.multiplier = (r & 1u) ? static_cast<int32_t>(next() & 0x7FFFFFFFu)
                                     : static_cast<int32_t>(next());
            rq.shift = static_cast<int32_t>(next() % 36u) - 4;
            rq.zero_point = static_cast<Dst>(next());
            rq.qmin = static_cast<Dst>(Range::min);
            rq.qmax = static_cast<Dst>(Range::max);
            if ((r & 6u) == 6u)
            {
                rq.qmax = static_cast<Dst>(Range::max - 1);   // a fused activation clamp
            }
            else if ((r & 6u) == 4u)
            {
                rq.qmin = static_cast<Dst>(Range::min + 1);
            }

            tinymind::detail::FastRequantizer<Dst> fast;
            const bool canUse = (rq.multiplier >= 0) && (rq.shift >= 2) && (rq.shift <= 31) &&
                                (static_cast<int32_t>(rq.qmin) == Range::min) &&
                                (static_cast<int32_t>(rq.qmax) == Range::max);
            const bool init = fast.init(rq);
            ++cases;
            if (init && !canUse)
            {
                ++mismatches;   // accepted a requantizer it cannot serve
            }
            if (!init)
            {
                continue;
            }
            ++accepted;
            for (int k = 0; k < 8; ++k)
            {
                int32_t acc = static_cast<int32_t>(next());
                acc >>= (next() % 32u);
                if (k == 0)
                {
                    acc = INT32_MIN;
                }
                else if (k == 1)
                {
                    acc = INT32_MAX;
                }
                ++cases;
                if (fast.apply(acc) != rq.apply(acc))
                {
                    ++mismatches;
                }
            }
        }
    }

} // namespace fast_requantizer_test

BOOST_AUTO_TEST_CASE(fast_requantizer_matches_requantizer)
{
    std::size_t cases = 0;
    std::size_t accepted = 0;
    std::size_t mismatches = 0;
    fast_requantizer_test::check<int8_t>(cases, accepted, mismatches);
    fast_requantizer_test::check<uint8_t>(cases, accepted, mismatches);

    // A zero point too large to fold at a wide shift is refused, even with
    // everything else in range; the same zero point at a narrow shift is not.
    Requantizer<int32_t, int8_t> rq;
    rq.multiplier = 1 << 30;
    rq.zero_point = 100;
    rq.qmin = -128;
    rq.qmax = 127;
    tinymind::detail::FastRequantizer<int8_t> fast;
    rq.shift = 24;
    BOOST_TEST(!fast.init(rq));
    rq.shift = 8;
    BOOST_TEST(fast.init(rq));

    BOOST_TEST(accepted > 50000u);
    BOOST_TEST(mismatches == 0u);
}

BOOST_AUTO_TEST_CASE(rounding_divide_by_pot_noop_for_zero_or_negative)
{
    BOOST_TEST(roundingDivideByPOT(1234, 0) == 1234);
    BOOST_TEST(roundingDivideByPOT(-1234, 0) == -1234);
    BOOST_TEST(roundingDivideByPOT(1234, -3) == 1234);
}

BOOST_AUTO_TEST_CASE(rounding_divide_by_pot_rounds_to_nearest)
{
    // Divide by 8 with rounding. Threshold is mask>>1 = 3, so remainders
    // > 3 round up.
    BOOST_TEST(roundingDivideByPOT(8, 3) == 1);    // exactly 1
    BOOST_TEST(roundingDivideByPOT(11, 3) == 1);   // 11/8=1 rem 3, no round
    BOOST_TEST(roundingDivideByPOT(12, 3) == 2);   // 12/8=1 rem 4, round up
    BOOST_TEST(roundingDivideByPOT(15, 3) == 2);   // 15/8=1 rem 7, round up
    BOOST_TEST(roundingDivideByPOT(-8, 3) == -1);
    // -12/8 = -1.5; gemmlowp rounds negative halves toward -inf -> -2.
    BOOST_TEST(roundingDivideByPOT(-12, 3) == -2);
    BOOST_TEST(roundingDivideByPOT(-11, 3) == -1); // -1.375 -> -1
    BOOST_TEST(roundingDivideByPOT(-13, 3) == -2); // -1.625 -> -2
}

BOOST_AUTO_TEST_CASE(requantizer_identity)
{
    // multiplier == kQ31One, shift == 0: rescale by ~1.0. Output equals
    // input clamped to int8 range.
    auto r = makeI8Requant(kQ31One, 0, 0);
    BOOST_TEST(static_cast<int>(r.apply(0)) == 0);
    BOOST_TEST(static_cast<int>(r.apply(50)) == 50);
    BOOST_TEST(static_cast<int>(r.apply(-50)) == -50);
}

BOOST_AUTO_TEST_CASE(requantizer_halve)
{
    // multiplier == kQ31One, shift == 1: divide-by-two with rounding.
    auto r = makeI8Requant(kQ31One, 1, 0);
    BOOST_TEST(static_cast<int>(r.apply(100)) == 50);
    BOOST_TEST(static_cast<int>(r.apply(-100)) == -50);
    BOOST_TEST(static_cast<int>(r.apply(0)) == 0);
}

BOOST_AUTO_TEST_CASE(requantizer_double_via_left_shift)
{
    // multiplier == kQ31One, shift == -1: left-shift accumulator before
    // multiply, doubling the effective scale.
    auto r = makeI8Requant(kQ31One, -1, 0);
    BOOST_TEST(static_cast<int>(r.apply(30)) == 60);
    BOOST_TEST(static_cast<int>(r.apply(-30)) == -60);
}

BOOST_AUTO_TEST_CASE(requantizer_saturates_at_qmin_qmax)
{
    auto r = makeI8Requant(kQ31One, 0, 0);
    BOOST_TEST(static_cast<int>(r.apply(1000)) == 127);    // saturate high
    BOOST_TEST(static_cast<int>(r.apply(-1000)) == -128);  // saturate low
}

BOOST_AUTO_TEST_CASE(requantizer_applies_zero_point)
{
    // zero_point=10 shifts every output up by 10 before saturation.
    auto r = makeI8Requant(kQ31One, 0, 10);
    BOOST_TEST(static_cast<int>(r.apply(0)) == 10);
    BOOST_TEST(static_cast<int>(r.apply(50)) == 60);
    BOOST_TEST(static_cast<int>(r.apply(-50)) == -40);

    // Saturation still respects qmin/qmax post-zero-point add.
    BOOST_TEST(static_cast<int>(r.apply(200)) == 127);
    BOOST_TEST(static_cast<int>(r.apply(-200)) == -128);
}

namespace requantizer_rails_test {

    // The saturating path (shift < 2 or a negative multiplier) can produce a
    // rescaled value at the int32 rails. For storage narrower than int32,
    // apply() clamps it to +-2^30 before adding the zero point rather than
    // to the exact [qmin - zp, qmax - zp] window; the result must equal the
    // exact one: the rescaled value plus the zero point, clamped, in int64.
    template<typename Dst, int32_t Min, int32_t Max>
    void check(std::size_t& cases, std::size_t& mismatches)
    {
        const int32_t accs[] = {INT32_MIN, INT32_MIN + 1, -(1 << 30) - 1, -(1 << 30), -(1 << 30) + 1,
                                -70000, -1, 0, 1, 70000, (1 << 30) - 1, 1 << 30, (1 << 30) + 1,
                                INT32_MAX - 1, INT32_MAX};
        const int32_t multipliers[] = {0, 1, 1 << 30, kQ31One, -1, INT32_MIN};
        const int32_t zeroPoints[] = {Min, Min + 1, 0, Max - 1, Max};
        const int32_t mid = Min + (Max - Min) / 2;
        const int32_t bounds[][2] = {{Min, Max}, {mid, Max}, {Min, mid}, {mid, mid}};
        for (int32_t shift = -31; shift <= 1; ++shift)
        {
            for (const int32_t multiplier : multipliers)
            {
                for (const int32_t zp : zeroPoints)
                {
                    for (const auto& b : bounds)
                    {
                        Requantizer<int32_t, Dst> rq;
                        rq.multiplier = multiplier;
                        rq.shift = shift;
                        rq.zero_point = static_cast<Dst>(zp);
                        rq.qmin = static_cast<Dst>(b[0]);
                        rq.qmax = static_cast<Dst>(b[1]);
                        for (const int32_t acc : accs)
                        {
                            const int64_t sum = static_cast<int64_t>(
                                tinymind::multiplyByQuantizedMultiplier(acc, multiplier, shift)) + zp;
                            const int64_t expected = (sum < b[0]) ? b[0] : ((sum > b[1]) ? b[1] : sum);
                            ++cases;
                            if (static_cast<int64_t>(rq.apply(acc)) != expected)
                            {
                                ++mismatches;
                            }
                        }
                    }
                }
            }
        }
    }

} // namespace requantizer_rails_test

BOOST_AUTO_TEST_CASE(requantizer_saturating_path_at_int32_rails)
{
    std::size_t cases = 0;
    std::size_t mismatches = 0;
    requantizer_rails_test::check<int8_t, INT8_MIN, INT8_MAX>(cases, mismatches);
    requantizer_rails_test::check<uint8_t, 0, UINT8_MAX>(cases, mismatches);
    requantizer_rails_test::check<int16_t, INT16_MIN, INT16_MAX>(cases, mismatches);
    requantizer_rails_test::check<uint16_t, 0, UINT16_MAX>(cases, mismatches);
    BOOST_TEST(cases > 50000u);
    BOOST_TEST(mismatches == 0u);
}

// Any shift is defined: past 31 to the right every accumulator scales to 0,
// and past 31 to the left every one but 0 saturates.
BOOST_AUTO_TEST_CASE(requantizer_takes_any_shift)
{
    const int32_t multipliers[] = {0, 1, 1 << 30, INT32_MAX, -1, INT32_MIN};
    const int32_t accumulators[] = {0, 1, -1, 12345, -12345, INT32_MAX, INT32_MIN};
    const int32_t large[] = {32, 33, 34, 63, 64, 65, 1000, INT32_MAX - 1, INT32_MAX};
    std::size_t mismatches = 0;

    for (const int32_t multiplier : multipliers)
    {
        for (const int32_t shift : large)
        {
            const Requantizer<int32_t, int8_t> right = {multiplier, shift, 3, -128, 127};
            const Requantizer<int32_t, int32_t> rightWide = {multiplier, shift, -7, INT32_MIN, INT32_MAX};
            const Requantizer<int32_t, int8_t> left = {multiplier, -shift, 3, -128, 127};
            const Requantizer<int32_t, int8_t> reference = {multiplier, -31, 3, -128, 127};
            BOOST_TEST(!right.oneRounding());
            BOOST_TEST(!left.oneRounding());
            for (const int32_t acc : accumulators)
            {
                mismatches += (right.apply(acc) != 3) ? 1u : 0u;
                mismatches += (rightWide.apply(acc) != -7) ? 1u : 0u;
                mismatches += (left.apply(acc) != reference.apply(acc)) ? 1u : 0u;
            }
        }
        const Requantizer<int32_t, int8_t> lowest = {multiplier, INT32_MIN, 3, -128, 127};
        const Requantizer<int32_t, int8_t> reference = {multiplier, -31, 3, -128, 127};
        BOOST_TEST(!lowest.oneRounding());
        for (const int32_t acc : accumulators)
        {
            mismatches += (lowest.apply(acc) != reference.apply(acc)) ? 1u : 0u;
        }
    }
    BOOST_TEST(mismatches == 0u);
}

// 32-bit storage with a zero point near the int32 rails, on both requantizer
// paths. The one-rounding path used to add the zero point in int32, which
// overflowed (undefined behaviour) once scaled + zero_point left int32; it is
// now added and clamped in int64. Found by unit_test/formal/requantizer.
BOOST_AUTO_TEST_CASE(requantizer_int32_storage_zero_point_near_rails)
{
    struct Case
    {
        int32_t multiplier;
        int32_t shift;
        int32_t zero_point;
        int32_t acc;
    };
    const Case cases[] =
    {
        {1 << 30, 2, INT32_MAX - 5, 2000000000},   // one-rounding path, high
        {1 << 30, 2, INT32_MIN + 5, -2000000000},  // one-rounding path, low
        {1 << 30, 2, INT32_MAX - 5, -2000000000},  // in range: zp - 2.5e8
        {1 << 30, -3, INT32_MAX - 5, 1000},        // saturating path, high
        {1 << 30, -3, INT32_MIN + 5, -1000},       // saturating path, low
    };
    for (const Case& c : cases)
    {
        Requantizer<int32_t, int32_t> r;
        r.multiplier = c.multiplier;
        r.shift = c.shift;
        r.zero_point = c.zero_point;
        r.qmin = INT32_MIN;
        r.qmax = INT32_MAX;
        // Exact: acc * 2^-shift * multiplier / 2^31 + zp. Every case's scale
        // is a power of two and every accumulator divides evenly, so no
        // rounding is involved.
        const int64_t scaled = (c.shift >= 0)
            ? (static_cast<int64_t>(c.acc) * c.multiplier) / (static_cast<int64_t>(1) << (31 + c.shift))
            : (static_cast<int64_t>(c.acc) * c.multiplier * (static_cast<int64_t>(1) << -c.shift)) /
                  (static_cast<int64_t>(1) << 31);
        int64_t want = scaled + c.zero_point;
        want = (want < INT32_MIN) ? INT32_MIN : ((want > INT32_MAX) ? INT32_MAX : want);
        BOOST_TEST(static_cast<int64_t>(r.apply(c.acc)) == want);
    }
}

BOOST_AUTO_TEST_CASE(qaffine_tensor_holds_zero_point)
{
    QAffineTensor<int8_t> t{};
#if TINYMIND_ENABLE_FLOAT
    t.scale = 0.0625f;
    BOOST_TEST(t.scale == 0.0625f);
#endif
    t.zero_point = static_cast<int8_t>(-3);
    BOOST_TEST(static_cast<int>(t.zero_point) == -3);
}

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
BOOST_AUTO_TEST_CASE(quantize_multiplier_unity)
{
    int32_t m = 0;
    int32_t s = 0;
    quantizeMultiplier(1.0, m, s);
    // 1.0 -> mantissa 0.5, exponent 1; mantissa*2^31 == 2^30; renormalized
    // by the q == 2^31 branch isn't taken (q == 2^30 here). shift = -1
    // means left-shift by 1, then Q31-mul-by-0.5 yields the original.
    BOOST_TEST(m == (static_cast<int32_t>(1) << 30));
    BOOST_TEST(s == -1);

    Requantizer<int32_t, int8_t> r;
    r.multiplier = m;
    r.shift = s;
    r.zero_point = 0;
    r.qmin = -128;
    r.qmax = 127;
    BOOST_TEST(static_cast<int>(r.apply(42)) == 42);
}

BOOST_AUTO_TEST_CASE(quantize_multiplier_half)
{
    int32_t m = 0;
    int32_t s = 0;
    quantizeMultiplier(0.5, m, s);
    // 0.5 -> mantissa 0.5, exponent 0; q == 2^30, shift == 0.
    BOOST_TEST(m == (static_cast<int32_t>(1) << 30));
    BOOST_TEST(s == 0);

    Requantizer<int32_t, int8_t> r;
    r.multiplier = m;
    r.shift = s;
    r.zero_point = 0;
    r.qmin = -128;
    r.qmax = 127;
    BOOST_TEST(static_cast<int>(r.apply(100)) == 50);
}

BOOST_AUTO_TEST_CASE(quantize_multiplier_zero)
{
    int32_t m = 1234;
    int32_t s = 5;
    quantizeMultiplier(0.0, m, s);
    BOOST_TEST(m == 0);
    BOOST_TEST(s == 0);
}

BOOST_AUTO_TEST_CASE(quantize_multiplier_round_trip_small)
{
    // Pick an effective scale ratio < 1 (typical of conv outputs feeding
    // requantization). Verify Requantizer reproduces the float scaling
    // within 1 ULP of the int8 range for a small accumulator.
    const double ratio = 0.125; // exact, no rounding error
    int32_t m = 0;
    int32_t s = 0;
    quantizeMultiplier(ratio, m, s);

    Requantizer<int32_t, int8_t> r;
    r.multiplier = m;
    r.shift = s;
    r.zero_point = 0;
    r.qmin = -128;
    r.qmax = 127;

    BOOST_TEST(static_cast<int>(r.apply(80)) == 10);   // 80 * 0.125
    BOOST_TEST(static_cast<int>(r.apply(800)) == 100); // 800 * 0.125
    BOOST_TEST(static_cast<int>(r.apply(-80)) == -10);
}

// quantizeMultiplier keeps the shift inside Requantizer's contract,
// -31 <= shift <= 31, without changing any result. A ratio below 2^-32 used
// to come back with a shift of 32 or more, and apply() then shifted a 32-bit
// value by that much (undefined behaviour). Such a ratio scales every int32
// accumulator to under 1/2, so the result is the zero point; a ratio of 2^31
// or more saturates every non-zero accumulator, as a shift of -31 does.
BOOST_AUTO_TEST_CASE(quantize_multiplier_stays_in_shift_contract)
{
    const double tiny[] = {1e-12, 1.5 / 8589934592.0 /* 1.5 * 2^-33 */, 1.0 / 17179869184.0 /* 2^-34 */};
    for (const double ratio : tiny)
    {
        int32_t m = 1;
        int32_t s = 1;
        quantizeMultiplier(ratio, m, s);
        BOOST_TEST(m == 0);
        BOOST_TEST(s == 0);

        Requantizer<int32_t, int8_t> r;
        r.multiplier = m;
        r.shift = s;
        r.zero_point = 3;
        r.qmin = -128;
        r.qmax = 127;
        BOOST_TEST(static_cast<int>(r.apply(INT32_MAX)) == 3);
        BOOST_TEST(static_cast<int>(r.apply(INT32_MIN)) == 3);
    }

    // 2^-32 is the smallest ratio that still fits: shift 31.
    int32_t m = 0;
    int32_t s = 0;
    quantizeMultiplier(1.0 / 4294967296.0, m, s);
    BOOST_TEST(s == 31);
    BOOST_TEST(m == (static_cast<int32_t>(1) << 30));

    const double huge[] = {2147483648.0 /* 2^31 */, 1e12};
    for (const double ratio : huge)
    {
        quantizeMultiplier(ratio, m, s);
        BOOST_TEST(s == -31);

        Requantizer<int32_t, int8_t> r;
        r.multiplier = m;
        r.shift = s;
        r.zero_point = 0;
        r.qmin = -128;
        r.qmax = 127;
        BOOST_TEST(static_cast<int>(r.apply(1)) == 127);
        BOOST_TEST(static_cast<int>(r.apply(-1)) == -128);
        BOOST_TEST(static_cast<int>(r.apply(0)) == 0);
    }
}

// ---------------------------------------------------------------------------
// Phase 2: calibration helpers (qcalibration.hpp).
// ---------------------------------------------------------------------------

BOOST_AUTO_TEST_CASE(range_observer_tracks_min_max)
{
    RangeObserver obs;
    BOOST_TEST(!obs.has_data);

    obs.observe(0.5f);
    BOOST_TEST(obs.has_data);
    BOOST_TEST(obs.min_value == 0.5f);
    BOOST_TEST(obs.max_value == 0.5f);

    const float buf[] = {-2.0f, 3.5f, 1.0f, -2.5f, 0.0f};
    obs.observe(buf, 5);
    BOOST_TEST(obs.min_value == -2.5f);
    BOOST_TEST(obs.max_value == 3.5f);

    obs.reset();
    BOOST_TEST(!obs.has_data);
    BOOST_TEST(obs.min_value == 0.0f);
}

BOOST_AUTO_TEST_CASE(asymmetric_params_symmetric_input)
{
    // Symmetric input range [-1, 1] over destination [-128, 127]:
    //   scale = 2 / 255, zero_point ~ -1/(2/255) - 128 ~ -0.5, lround -> 0.
    AffineParams p = computeAffineParamsAsymmetric(-1.0f, 1.0f, -128, 127);
    BOOST_TEST(std::abs(p.scale - (2.0f / 255.0f)) < 1e-7f);
    // zp = qmin - fmin/scale = -128 - (-1.0)/(2/255) = -128 + 127.5 = -0.5
    // lround(-0.5) is implementation-defined ties; clamp keeps it in range.
    BOOST_TEST((p.zero_point == 0 || p.zero_point == -1));
}

BOOST_AUTO_TEST_CASE(asymmetric_params_relu_range)
{
    // Post-ReLU activation: range [0, 6], extended by the calibrator to
    // ensure 0 is representable. fmin already 0, fmax=6.
    //   scale = 6/255, zero_point = qmin - 0/scale = -128.
    AffineParams p = computeAffineParamsAsymmetric(0.0f, 6.0f, -128, 127);
    BOOST_TEST(std::abs(p.scale - (6.0f / 255.0f)) < 1e-7f);
    BOOST_TEST(p.zero_point == -128);
}

BOOST_AUTO_TEST_CASE(asymmetric_params_extends_strictly_positive_range)
{
    // Range [2, 4] would skip 0; calibrator must extend fmin down to 0.
    AffineParams p = computeAffineParamsAsymmetric(2.0f, 4.0f, -128, 127);
    BOOST_TEST(std::abs(p.scale - (4.0f / 255.0f)) < 1e-7f);
    BOOST_TEST(p.zero_point == -128);
}

BOOST_AUTO_TEST_CASE(asymmetric_params_zero_range_safe)
{
    AffineParams p = computeAffineParamsAsymmetric(0.0f, 0.0f, -128, 127);
    BOOST_TEST(p.scale == 1.0f);
    BOOST_TEST(p.zero_point == -128);
}

BOOST_AUTO_TEST_CASE(symmetric_params_basic)
{
    // Weights with fmin=-2, fmax=1: absmax=2, qmax_signed=127.
    // scale = 2/127, zero_point = 0.
    AffineParams p = computeAffineParamsSymmetric(-2.0f, 1.0f, 127);
    BOOST_TEST(std::abs(p.scale - (2.0f / 127.0f)) < 1e-7f);
    BOOST_TEST(p.zero_point == 0);
}

BOOST_AUTO_TEST_CASE(symmetric_params_zero_range_safe)
{
    AffineParams p = computeAffineParamsSymmetric(0.0f, 0.0f, 127);
    BOOST_TEST(p.scale == 1.0f);
    BOOST_TEST(p.zero_point == 0);
}

BOOST_AUTO_TEST_CASE(quantize_dequantize_round_trip_within_half_lsb)
{
    // For any value in the calibrated range, |x - dequant(quant(x))| should
    // be at most 0.5 * scale (rounding to nearest grid point).
    const float fmin = -3.0f;
    const float fmax = 3.0f;
    AffineParams p = computeAffineParamsAsymmetric(fmin, fmax, -128, 127);

    const float samples[] = {-3.0f, -1.5f, -0.7f, 0.0f, 0.8f, 1.5f, 3.0f};
    for (float x : samples)
    {
        int8_t q = quantize<int8_t>(x, p.scale, p.zero_point, -128, 127);
        float r = dequantize<int8_t>(q, p.scale, p.zero_point);
        BOOST_TEST(std::abs(r - x) <= 0.5f * p.scale + 1e-6f);
    }
}

BOOST_AUTO_TEST_CASE(quantize_saturates_outside_range)
{
    AffineParams p = computeAffineParamsAsymmetric(-1.0f, 1.0f, -128, 127);
    int8_t hi = quantize<int8_t>(10.0f, p.scale, p.zero_point, -128, 127);
    int8_t lo = quantize<int8_t>(-10.0f, p.scale, p.zero_point, -128, 127);
    BOOST_TEST(static_cast<int>(hi) == 127);
    BOOST_TEST(static_cast<int>(lo) == -128);
}

BOOST_AUTO_TEST_CASE(quantize_buffer_round_trips)
{
    AffineParams p = computeAffineParamsSymmetric(-1.0f, 1.0f, 127);
    const float src[] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
    int8_t qs[5] = {0};
    float roundtrip[5] = {0};
    quantizeBuffer<int8_t>(src, qs, 5, p.scale, p.zero_point, -127, 127);
    dequantizeBuffer<int8_t>(qs, roundtrip, 5, p.scale, p.zero_point);

    for (std::size_t i = 0; i < 5; ++i)
    {
        BOOST_TEST(std::abs(roundtrip[i] - src[i]) <= 0.5f * p.scale + 1e-6f);
    }
}

BOOST_AUTO_TEST_CASE(per_channel_symmetric_scales)
{
    // 3 channels, 4 weights each, with distinct absmaxes 0.5, 1.0, 4.0.
    const float weights[] = {
        0.1f, -0.5f, 0.3f, 0.0f,    // channel 0: absmax 0.5
        -1.0f, 0.5f, 0.0f, 0.9f,    // channel 1: absmax 1.0
        -4.0f, 2.0f, -3.5f, 1.0f,   // channel 2: absmax 4.0
    };
    float scales[3] = {0.0f, 0.0f, 0.0f};
    computePerChannelSymmetricScales(weights, 3, 4, 127, scales);

    BOOST_TEST(std::abs(scales[0] - (0.5f / 127.0f)) < 1e-7f);
    BOOST_TEST(std::abs(scales[1] - (1.0f / 127.0f)) < 1e-7f);
    BOOST_TEST(std::abs(scales[2] - (4.0f / 127.0f)) < 1e-7f);
}

BOOST_AUTO_TEST_CASE(per_channel_zero_channel_falls_back_to_unit)
{
    const float weights[] = {0.0f, 0.0f, 0.0f, 0.0f};
    float scales[1] = {0.0f};
    computePerChannelSymmetricScales(weights, 1, 4, 127, scales);
    BOOST_TEST(scales[0] == 1.0f);
}

BOOST_AUTO_TEST_CASE(build_requantizer_matches_manual_decomposition)
{
    // effective_scale = (in * w) / out = (0.25 * 0.5) / 0.25 = 0.5.
    auto r = buildRequantizer<int8_t>(0.25f, 0.5f, 0.25f,
                                      /*output_zp=*/0, -128, 127);
    BOOST_TEST(static_cast<int>(r.apply(100)) == 50);
    BOOST_TEST(static_cast<int>(r.apply(-100)) == -50);

    // Sanity: zero_point passes through.
    auto r2 = buildRequantizer<int8_t>(0.25f, 0.5f, 0.25f,
                                       /*output_zp=*/-10, -128, 127);
    BOOST_TEST(static_cast<int>(r2.apply(100)) == 40);
}
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

// ---------------------------------------------------------------------------
// Phase 3: quantized activations + dense layer. The pure-integer helpers
// (qrelu, qrelu6, clampForRelu*) compile in any configuration; the layer
// tests below them rely on calibration helpers and so are gated again.
// ---------------------------------------------------------------------------

BOOST_AUTO_TEST_CASE(qrelu_clamps_at_zero_point)
{
    // Symmetric int8: zero_point = 0. Negative inputs -> 0, non-negative
    // pass through.
    BOOST_TEST(static_cast<int>(qrelu<int8_t>(-50, 0)) == 0);
    BOOST_TEST(static_cast<int>(qrelu<int8_t>(0, 0)) == 0);
    BOOST_TEST(static_cast<int>(qrelu<int8_t>(50, 0)) == 50);

    // Non-zero zero_point (asymmetric): clamp at zp.
    BOOST_TEST(static_cast<int>(qrelu<int8_t>(-10, -20)) == -10); // > -20
    BOOST_TEST(static_cast<int>(qrelu<int8_t>(-30, -20)) == -20); // < -20
}

BOOST_AUTO_TEST_CASE(qrelu_buffer_in_place)
{
    int8_t buf[5] = {-50, -1, 0, 1, 50};
    qreluBuffer<int8_t>(buf, 5, 0);
    BOOST_TEST(static_cast<int>(buf[0]) == 0);
    BOOST_TEST(static_cast<int>(buf[1]) == 0);
    BOOST_TEST(static_cast<int>(buf[2]) == 0);
    BOOST_TEST(static_cast<int>(buf[3]) == 1);
    BOOST_TEST(static_cast<int>(buf[4]) == 50);
}

BOOST_AUTO_TEST_CASE(qrelu6_clamps_at_both_ends)
{
    // zero_point = -128, q_six = 30 (arbitrary upper clamp).
    BOOST_TEST(static_cast<int>(qrelu6<int8_t>(-128, -128, 30)) == -128);
    BOOST_TEST(static_cast<int>(qrelu6<int8_t>(0, -128, 30)) == 0);
    BOOST_TEST(static_cast<int>(qrelu6<int8_t>(30, -128, 30)) == 30);
    BOOST_TEST(static_cast<int>(qrelu6<int8_t>(50, -128, 30)) == 30);  // saturate high
    BOOST_TEST(static_cast<int>(qrelu6<int8_t>(-127, -128, 30)) == -127); // pass through
    BOOST_TEST(static_cast<int>(qrelu6<int8_t>(-129 + 1, -128, 30)) == -128); // saturate low
}

BOOST_AUTO_TEST_CASE(qrelu6_buffer)
{
    int8_t buf[4] = {-50, 0, 25, 100};
    qrelu6Buffer<int8_t>(buf, 4, 0, 30);
    BOOST_TEST(static_cast<int>(buf[0]) == 0);
    BOOST_TEST(static_cast<int>(buf[1]) == 0);
    BOOST_TEST(static_cast<int>(buf[2]) == 25);
    BOOST_TEST(static_cast<int>(buf[3]) == 30);
}

BOOST_AUTO_TEST_CASE(clamp_for_relu_raises_qmin_only_when_below_zp)
{
    int8_t qmin = -128;
    clampForRelu<int8_t>(0, qmin, 127);
    BOOST_TEST(static_cast<int>(qmin) == 0);

    qmin = 10; // already above zp
    clampForRelu<int8_t>(0, qmin, 127);
    BOOST_TEST(static_cast<int>(qmin) == 10);
}

BOOST_AUTO_TEST_CASE(clamp_for_relu6_lowers_qmax_only_when_above_q_six)
{
    int8_t qmin = -128;
    int8_t qmax = 127;
    clampForRelu6<int8_t>(0, 30, qmin, qmax);
    BOOST_TEST(static_cast<int>(qmin) == 0);
    BOOST_TEST(static_cast<int>(qmax) == 30);

    // q_six above current qmax: qmax should not move up.
    qmin = -128;
    qmax = 20;
    clampForRelu6<int8_t>(0, 30, qmin, qmax);
    BOOST_TEST(static_cast<int>(qmin) == 0);
    BOOST_TEST(static_cast<int>(qmax) == 20);
}

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
BOOST_AUTO_TEST_CASE(quantized_six_threshold_round_trip)
{
    // Output scale 6/255, zero_point = -128. Quantized 6.0 should land at
    // qmax (127).
    const float scale = 6.0f / 255.0f;
    const int32_t zp = -128;
    const int32_t q_six = computeQuantizedSix(scale, zp);
    BOOST_TEST(q_six == 127);

    // Threshold 3.0 lands roughly halfway: qmin + 127 ish.
    const int32_t q_three = computeQuantizedThreshold(3.0f, scale, zp);
    BOOST_TEST(q_three >= -1);
    BOOST_TEST(q_three <= 1);
}

BOOST_AUTO_TEST_CASE(qdense_basic_single_output)
{
    // 2 inputs -> 1 output, weights [1, 1]. Treat all scales as 1.0 so
    // requant ratio is 1.0 and the integer accumulator passes through.
    const int8_t weights[] = {1, 1};
    const int32_t bias[] = {0};

    QDense<int8_t, int8_t, int32_t, int8_t, 2, 1> layer;
    layer.weights = weights;
    layer.biases = bias;
    layer.input_zero_point = 0;
    layer.requantizer = buildRequantizer<int8_t>(
        /*in*/1.0f, /*w*/1.0f, /*out*/1.0f,
        /*out_zp*/0, -128, 127);

    const int8_t input[] = {3, 5};
    int8_t out[1] = {0};
    layer.forward(input, out);
    BOOST_TEST(static_cast<int>(out[0]) == 8);
}

BOOST_AUTO_TEST_CASE(qdense_multi_output)
{
    // 2 inputs -> 2 outputs.
    // weights row-major: [[2, 1],
    //                     [-1, 3]]
    // input = [1, 2]; expect [2*1 + 1*2, -1*1 + 3*2] = [4, 5].
    const int8_t weights[] = {2, 1, -1, 3};
    const int32_t bias[] = {0, 0};

    QDense<int8_t, int8_t, int32_t, int8_t, 2, 2> layer;
    layer.weights = weights;
    layer.biases = bias;
    layer.input_zero_point = 0;
    layer.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    const int8_t input[] = {1, 2};
    int8_t out[2] = {0, 0};
    layer.forward(input, out);
    BOOST_TEST(static_cast<int>(out[0]) == 4);
    BOOST_TEST(static_cast<int>(out[1]) == 5);
}

BOOST_AUTO_TEST_CASE(qdense_applies_bias)
{
    const int8_t weights[] = {1, 1};
    const int32_t bias[] = {10};

    QDense<int8_t, int8_t, int32_t, int8_t, 2, 1> layer;
    layer.weights = weights;
    layer.biases = bias;
    layer.input_zero_point = 0;
    layer.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    const int8_t input[] = {3, 5};
    int8_t out[1] = {0};
    layer.forward(input, out);
    BOOST_TEST(static_cast<int>(out[0]) == 18); // 3+5+10
}

BOOST_AUTO_TEST_CASE(qdense_null_bias_starts_at_zero)
{
    const int8_t weights[] = {2};
    QDense<int8_t, int8_t, int32_t, int8_t, 1, 1> layer;
    layer.weights = weights;
    layer.biases = nullptr;
    layer.input_zero_point = 0;
    layer.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    const int8_t input[] = {7};
    int8_t out[1] = {0};
    layer.forward(input, out);
    BOOST_TEST(static_cast<int>(out[0]) == 14);
}

BOOST_AUTO_TEST_CASE(qdense_subtracts_input_zero_point)
{
    // input_zero_point = 5. Weights [1, 1]. Effective input = (q - 5).
    // q=[10, 20] -> effective [5, 15] -> sum 20.
    const int8_t weights[] = {1, 1};
    const int32_t bias[] = {0};

    QDense<int8_t, int8_t, int32_t, int8_t, 2, 1> layer;
    layer.weights = weights;
    layer.biases = bias;
    layer.input_zero_point = 5;
    layer.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    const int8_t input[] = {10, 20};
    int8_t out[1] = {0};
    layer.forward(input, out);
    BOOST_TEST(static_cast<int>(out[0]) == 20);
}

BOOST_AUTO_TEST_CASE(qdense_with_fused_relu)
{
    // ReLU fused via raised qmin: -128 -> 0. Negative accumulators clamp.
    const int8_t weights[] = {1, -1};
    const int32_t bias[] = {0};

    QDense<int8_t, int8_t, int32_t, int8_t, 2, 1> layer;
    layer.weights = weights;
    layer.biases = bias;
    layer.input_zero_point = 0;
    layer.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);
    int8_t qmin = layer.requantizer.qmin;
    clampForRelu<int8_t>(layer.requantizer.zero_point, qmin, layer.requantizer.qmax);
    layer.requantizer.qmin = qmin;

    // input [5, 10] -> 5 - 10 = -5 -> ReLU -> 0
    const int8_t neg_input[] = {5, 10};
    int8_t out[1] = {0};
    layer.forward(neg_input, out);
    BOOST_TEST(static_cast<int>(out[0]) == 0);

    // input [10, 5] -> 10 - 5 = 5 -> pass through
    const int8_t pos_input[] = {10, 5};
    layer.forward(pos_input, out);
    BOOST_TEST(static_cast<int>(out[0]) == 5);
}

BOOST_AUTO_TEST_CASE(qdense_end_to_end_against_float_reference)
{
    // 3 inputs -> 2 outputs. Build a small float reference, calibrate,
    // quantize weights/inputs, run QDense, dequantize, compare.
    using tinymind::AffineParams;
    using tinymind::computeAffineParamsAsymmetric;
    using tinymind::computeAffineParamsSymmetric;
    using tinymind::quantize;
    using tinymind::dequantize;
    using tinymind::quantizeBuffer;

    const float w_floats[6] = {
         0.5f, -0.25f,  0.75f,   // output 0
        -0.5f,  0.25f, -0.75f,   // output 1
    };
    const float b_floats[2] = {0.1f, -0.1f};
    const float a_floats[3] = {1.0f, -2.0f, 0.5f};

    // Float reference.
    float ref[2] = {0.0f, 0.0f};
    for (int o = 0; o < 2; ++o)
    {
        ref[o] = b_floats[o];
        for (int i = 0; i < 3; ++i)
        {
            ref[o] += w_floats[o * 3 + i] * a_floats[i];
        }
    }

    // Calibrate.
    AffineParams wp = computeAffineParamsSymmetric(-0.75f, 0.75f, 127);
    AffineParams ap = computeAffineParamsAsymmetric(-2.0f, 1.0f, -128, 127);
    AffineParams op = computeAffineParamsAsymmetric(-2.0f, 2.0f, -128, 127);

    // Quantize.
    int8_t wq[6];
    int8_t aq[3];
    int32_t bq[2];
    quantizeBuffer<int8_t>(w_floats, wq, 6, wp.scale, 0, -127, 127);
    quantizeBuffer<int8_t>(a_floats, aq, 3, ap.scale, ap.zero_point, -128, 127);
    // Bias scale = input_scale * weight_scale, no zero_point.
    const float bias_scale = ap.scale * wp.scale;
    for (int o = 0; o < 2; ++o)
    {
        bq[o] = static_cast<int32_t>(std::lround(b_floats[o] / bias_scale));
    }

    QDense<int8_t, int8_t, int32_t, int8_t, 3, 2> layer;
    layer.weights = wq;
    layer.biases = bq;
    layer.input_zero_point = static_cast<int8_t>(ap.zero_point);
    layer.requantizer = buildRequantizer<int8_t>(ap.scale, wp.scale, op.scale,
                                                 op.zero_point, -128, 127);

    int8_t out_q[2];
    layer.forward(aq, out_q);

    float out_f[2];
    out_f[0] = dequantize<int8_t>(out_q[0], op.scale, op.zero_point);
    out_f[1] = dequantize<int8_t>(out_q[1], op.scale, op.zero_point);

    // Allow a few output LSBs of tolerance: weight + activation + bias
    // each contribute their own quantization error.
    BOOST_TEST(std::abs(out_f[0] - ref[0]) <= 4.0f * op.scale);
    BOOST_TEST(std::abs(out_f[1] - ref[1]) <= 4.0f * op.scale);
}
// ---------------------------------------------------------------------------
// Quantized Mixture-of-Experts (top-1 routing).
// ---------------------------------------------------------------------------

namespace
{
    // Configure a QDense expert with identity-pass scales (ratio 1.0) so the
    // int8 output equals the integer accumulator. Caller owns the buffers.
    template<std::size_t In, std::size_t Out>
    void configureExpert(QDense<int8_t, int8_t, int32_t, int8_t, In, Out>& e,
                         const int8_t* weights, const int32_t* biases)
    {
        e.weights = weights;
        e.biases = biases;
        e.input_zero_point = 0;
        e.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);
    }
}

BOOST_AUTO_TEST_CASE(qmoe_static_shape)
{
    typedef QMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 4, 2, 3> MoE;
    static_assert(MoE::InputLength == 4, "Wrong input length");
    static_assert(MoE::OutputLength == 2, "Wrong output length");
    static_assert(MoE::NumberOfExperts == 3, "Wrong expert count");
    static_assert(MoE::Expert::InputLength == 4, "Wrong expert input length");
    static_assert(MoE::Expert::OutputLength == 2, "Wrong expert output length");
    BOOST_TEST(true);
}

BOOST_AUTO_TEST_CASE(qmoe_routes_to_argmax_expert_golden)
{
    // 2 inputs -> 1 output, 3 experts. Router logits chosen so expert 1 wins.
    // Expert weights/biases produce a known int8 byte for the golden check.
    typedef QMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 2, 1, 3> MoE;

    // Router rows (row-major [expert][input]). input = {2, 3}, zp = 0:
    //   logit0 = 0*2 + 0*3   = 0
    //   logit1 = 2*2 + 1*3   = 7
    //   logit2 = 1*2 + 0*3   = 2
    const int8_t router_w[6] = {
        0, 0,   // expert 0
        2, 1,   // expert 1
        1, 0,   // expert 2
    };

    // Per-expert weights (each 2 inputs -> 1 output) and biases.
    const int8_t e0_w[2] = {1, 1};  const int32_t e0_b[1] = {0};
    const int8_t e1_w[2] = {3, 0};  const int32_t e1_b[1] = {10};
    const int8_t e2_w[2] = {0, 0};  const int32_t e2_b[1] = {0};

    MoE moe;
    moe.router_weights = router_w;
    moe.router_biases = nullptr;
    moe.input_zero_point = 0;
    configureExpert(moe.experts[0], e0_w, e0_b);
    configureExpert(moe.experts[1], e1_w, e1_b);
    configureExpert(moe.experts[2], e2_w, e2_b);

    const int8_t input[2] = {2, 3};
    int8_t out[1] = {0};
    const std::size_t selected = moe.forward(input, out);

    // argmax(logits {0,7,2}) = expert 1.
    BOOST_TEST(selected == 1u);
    // expert 1 output = 10 + (3*2 + 0*3) = 16  (golden byte)
    BOOST_TEST(static_cast<int>(out[0]) == 16);

    // route() reports the raw int32 logits and the same winner.
    int32_t logits[3] = {0, 0, 0};
    const std::size_t r = moe.route(input, logits);
    BOOST_TEST(r == 1u);
    BOOST_TEST(logits[0] == 0);
    BOOST_TEST(logits[1] == 7);
    BOOST_TEST(logits[2] == 2);
}

BOOST_AUTO_TEST_CASE(qmoe_selection_changes_with_input)
{
    // Two experts; router favors expert 0 on input[0], expert 1 on input[1].
    typedef QMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 2, 1, 2> MoE;

    const int8_t router_w[4] = {
        1, 0,   // expert 0 tracks input[0]
        0, 1,   // expert 1 tracks input[1]
    };
    const int8_t e0_w[2] = {0, 0};  const int32_t e0_b[1] = {-5};
    const int8_t e1_w[2] = {0, 0};  const int32_t e1_b[1] = {5};

    MoE moe;
    moe.router_weights = router_w;
    moe.router_biases = nullptr;
    moe.input_zero_point = 0;
    configureExpert(moe.experts[0], e0_w, e0_b);
    configureExpert(moe.experts[1], e1_w, e1_b);

    int8_t out[1] = {0};

    const int8_t inA[2] = {9, 1};
    BOOST_TEST(moe.forward(inA, out) == 0u);
    BOOST_TEST(static_cast<int>(out[0]) == -5);

    const int8_t inB[2] = {1, 9};
    BOOST_TEST(moe.forward(inB, out) == 1u);
    BOOST_TEST(static_cast<int>(out[0]) == 5);
}

BOOST_AUTO_TEST_CASE(qmoe_argmax_ties_lowest_index)
{
    // All router weights zero with no bias -> all logits 0 (tie) -> expert 0.
    typedef QMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 1, 1, 3> MoE;

    const int8_t router_w[3] = {0, 0, 0};
    const int8_t e0_w[1] = {0};  const int32_t e0_b[1] = {7};
    const int8_t e1_w[1] = {0};  const int32_t e1_b[1] = {8};
    const int8_t e2_w[1] = {0};  const int32_t e2_b[1] = {9};

    MoE moe;
    moe.router_weights = router_w;
    moe.router_biases = nullptr;
    moe.input_zero_point = 0;
    configureExpert(moe.experts[0], e0_w, e0_b);
    configureExpert(moe.experts[1], e1_w, e1_b);
    configureExpert(moe.experts[2], e2_w, e2_b);

    const int8_t input[1] = {5};
    int8_t out[1] = {0};
    BOOST_TEST(moe.forward(input, out) == 0u);
    BOOST_TEST(static_cast<int>(out[0]) == 7);
}

BOOST_AUTO_TEST_CASE(qmoe_router_bias_and_input_zero_point)
{
    // Router uses a bias and an asymmetric input zero point.
    typedef QMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 2, 1, 2> MoE;

    const int8_t router_w[4] = {
        1, 0,
        0, 1,
    };
    // bias tips expert 1 ahead unless input strongly favors expert 0.
    const int32_t router_b[2] = {0, 4};

    const int8_t e0_w[2] = {0, 0};  const int32_t e0_b[1] = {1};
    const int8_t e1_w[2] = {0, 0};  const int32_t e1_b[1] = {2};

    MoE moe;
    moe.router_weights = router_w;
    moe.router_biases = router_b;
    moe.input_zero_point = 5;   // effective input = q - 5
    configureExpert(moe.experts[0], e0_w, e0_b);
    configureExpert(moe.experts[1], e1_w, e1_b);

    // input q = {10, 6} -> effective {5, 1}
    //   logit0 = 0 + 1*5 = 5
    //   logit1 = 4 + 1*1 = 5  -> tie -> expert 0
    const int8_t inTie[2] = {10, 6};
    int8_t out[1] = {0};
    BOOST_TEST(moe.forward(inTie, out) == 0u);
    BOOST_TEST(static_cast<int>(out[0]) == 1);

    // input q = {6, 10} -> effective {1, 5}
    //   logit0 = 1 ; logit1 = 4 + 5 = 9 -> expert 1
    const int8_t inE1[2] = {6, 10};
    BOOST_TEST(moe.forward(inE1, out) == 1u);
    BOOST_TEST(static_cast<int>(out[0]) == 2);
}

// ---------------------------------------------------------------------------
// Quantized top-k / dense Mixture-of-Experts (softmax-gated blend).
// ---------------------------------------------------------------------------

namespace
{
    // Identity-pass requantizer (ratio 1.0, zp 0) reused for router + experts.
    tinymind::Requantizer<int32_t, int8_t> identityRequant()
    {
        return buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);
    }
}

BOOST_AUTO_TEST_CASE(qtopk_static_shape)
{
    typedef QTopKMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 4, 2, 3, 2> MoE;
    static_assert(MoE::InputLength == 4, "Wrong input length");
    static_assert(MoE::OutputLength == 2, "Wrong output length");
    static_assert(MoE::NumberOfExperts == 3, "Wrong expert count");
    static_assert(MoE::TopK == 2, "Wrong K");
    BOOST_TEST(true);
}

BOOST_AUTO_TEST_CASE(qtopk_k1_matches_top1)
{
    // K=1: the gate is 1.0, so the blended output must equal the single
    // argmax expert -- byte-identical to QMixtureOfExperts.
    const int8_t router_w[6] = {
        0, 0,   // expert 0
        2, 1,   // expert 1 (wins for input {2,3})
        1, 0,   // expert 2
    };
    const int8_t e0_w[2] = {1, 1};  const int32_t e0_b[1] = {0};
    const int8_t e1_w[2] = {3, 0};  const int32_t e1_b[1] = {10};
    const int8_t e2_w[2] = {0, 0};  const int32_t e2_b[1] = {0};

    int32_t lut[256];
    tinymind::buildQSoftmaxExpLUT(1.0f, lut);

    QTopKMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 2, 1, 3, 1> moe;
    moe.router_weights = router_w;
    moe.router_biases = nullptr;
    moe.input_zero_point = 0;
    moe.router_requantizer = identityRequant();
    moe.exp_lut = lut;
    moe.output_zero_point = 0;
    moe.output_qmin = -128;
    moe.output_qmax = 127;
    configureExpert(moe.experts[0], e0_w, e0_b);
    configureExpert(moe.experts[1], e1_w, e1_b);
    configureExpert(moe.experts[2], e2_w, e2_b);

    const int8_t input[2] = {2, 3};
    int8_t out[1] = {0};
    const std::size_t top = moe.forward(input, out);

    BOOST_TEST(top == 1u);
    BOOST_TEST(static_cast<int>(out[0]) == 16); // 10 + 3*2 ; same as QMoE top-1
}

BOOST_AUTO_TEST_CASE(qtopk_dense_tied_average_golden)
{
    // Dense MoE (K==NumExperts) with tied router logits -> equal gates ->
    // the blend is the average of the two expert outputs.
    const int8_t router_w[4] = {0, 0, 0, 0};        // logits {0,0} tie
    const int8_t e0_w[2] = {0, 0};  const int32_t e0_b[1] = {10};
    const int8_t e1_w[2] = {0, 0};  const int32_t e1_b[1] = {40};

    int32_t lut[256];
    tinymind::buildQSoftmaxExpLUT(1.0f, lut);

    QTopKMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 2, 1, 2, 2> moe;
    moe.router_weights = router_w;
    moe.router_biases = nullptr;
    moe.input_zero_point = 0;
    moe.router_requantizer = identityRequant();
    moe.exp_lut = lut;
    moe.output_zero_point = 0;
    moe.output_qmin = -128;
    moe.output_qmax = 127;
    configureExpert(moe.experts[0], e0_w, e0_b);
    configureExpert(moe.experts[1], e1_w, e1_b);

    const int8_t input[2] = {5, 7};
    int8_t out[1] = {0};
    moe.forward(input, out);

    // gates 0.5/0.5 over outputs {10,40} -> 25 (golden byte).
    BOOST_TEST(static_cast<int>(out[0]) == 25);
}

BOOST_AUTO_TEST_CASE(qtopk_top2_of_3_excludes_lowest)
{
    // Top-2 of 3: the two highest-logit experts blend; the lowest is dropped.
    const int8_t router_w[3] = {0, 2, 1};   // logits {0,2,1} for input {1}
    const int8_t e0_w[1] = {0};  const int32_t e0_b[1] = {120}; // would saturate if used
    const int8_t e1_w[1] = {0};  const int32_t e1_b[1] = {10};
    const int8_t e2_w[1] = {0};  const int32_t e2_b[1] = {20};

    int32_t lut[256];
    tinymind::buildQSoftmaxExpLUT(1.0f, lut);

    QTopKMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 1, 1, 3, 2> moe;
    moe.router_weights = router_w;
    moe.router_biases = nullptr;
    moe.input_zero_point = 0;
    moe.router_requantizer = identityRequant();
    moe.exp_lut = lut;
    moe.output_zero_point = 0;
    moe.output_qmin = -128;
    moe.output_qmax = 127;
    configureExpert(moe.experts[0], e0_w, e0_b);
    configureExpert(moe.experts[1], e1_w, e1_b);
    configureExpert(moe.experts[2], e2_w, e2_b);

    const int8_t input[1] = {1};
    int8_t out[1] = {0};
    const std::size_t top = moe.forward(input, out);

    // expert 1 (logit 2) is the top; expert 2 (logit 1) blends in; expert 0
    // (logit 0, value 120) is excluded -> output stays a convex blend of
    // {10, 20}, weighted toward 10.
    BOOST_TEST(top == 1u);
    BOOST_TEST(static_cast<int>(out[0]) >= 10);
    BOOST_TEST(static_cast<int>(out[0]) <= 20);
    BOOST_TEST(static_cast<int>(out[0]) < 15); // expert 1 (10) dominates the softmax
}

// ---------------------------------------------------------------------------
// Phase 4: quantized 2D conv + pool layers.
// ---------------------------------------------------------------------------

BOOST_AUTO_TEST_CASE(qmaxpool2d_2x2_stride2)
{
    // 4x4 single-channel input. Pool 2x2 stride 2 -> 2x2 output.
    // Input grid (row-major NHWC, C=1):
    //   1  2  3  4
    //   5  6  7  8
    //   9 10 11 12
    //  13 14 15 16
    // Max of each 2x2 quadrant: {6, 8, 14, 16}.
    const int8_t in[16] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16
    };
    int8_t out[4] = {0};

    QMaxPool2D<int8_t, 4, 4, 1, 2, 2> pool;
    pool.forward(in, out);

    BOOST_TEST(static_cast<int>(out[0]) == 6);
    BOOST_TEST(static_cast<int>(out[1]) == 8);
    BOOST_TEST(static_cast<int>(out[2]) == 14);
    BOOST_TEST(static_cast<int>(out[3]) == 16);
}

BOOST_AUTO_TEST_CASE(qmaxpool2d_multi_channel)
{
    // 2x2 input, 2 channels, 2x2 pool -> 1x1 output, 2 channels.
    // NHWC layout: pixels are interleaved.
    const int8_t in[8] = {
        1, 100,    2, 50,
        3, 25,     4, 75
    };
    int8_t out[2] = {0, 0};

    QMaxPool2D<int8_t, 2, 2, 2, 2, 2> pool;
    pool.forward(in, out);

    BOOST_TEST(static_cast<int>(out[0]) == 4);    // channel 0 max
    BOOST_TEST(static_cast<int>(out[1]) == 100);  // channel 1 max
}

BOOST_AUTO_TEST_CASE(qavgpool2d_2x2_stride2)
{
    const int8_t in[16] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16
    };
    int8_t out[4] = {0};

    QAvgPool2D<int8_t, int32_t, 4, 4, 1, 2, 2> pool;
    pool.qmin = -128;
    pool.qmax = 127;
    pool.forward(in, out);

    // Window means: (1+2+5+6)/4 = 3.5 -> 4 (round-half-away),
    //               (3+4+7+8)/4 = 5.5 -> 6,
    //               (9+10+13+14)/4 = 11.5 -> 12,
    //               (11+12+15+16)/4 = 13.5 -> 14.
    BOOST_TEST(static_cast<int>(out[0]) == 4);
    BOOST_TEST(static_cast<int>(out[1]) == 6);
    BOOST_TEST(static_cast<int>(out[2]) == 12);
    BOOST_TEST(static_cast<int>(out[3]) == 14);
}

BOOST_AUTO_TEST_CASE(qavgpool2d_negative_values_round_half_away)
{
    // Window mean of {-1, -2, -2, -3} = -2.0 (exact). Mean of
    // {-1, -2, -2, -2} = -1.75 -> rounds to -2.
    const int8_t in[8] = {
        -1, -2, -2, -3,    // first window (row, col, c flattened)
        -2, -2, -2, -2,    // padding row to keep H >= PoolH; not used
    };
    int8_t out[1] = {0};

    QAvgPool2D<int8_t, int32_t, 2, 4, 1, 2, 4> pool;
    pool.qmin = -128;
    pool.qmax = 127;
    pool.forward(in, out);

    // Whole 2x4 window covers in[0..3] then in[4..7].
    // Sum = -1 -2 -2 -3 -2 -2 -2 -2 = -16. Avg = -16/8 = -2 exact.
    BOOST_TEST(static_cast<int>(out[0]) == -2);
}

BOOST_AUTO_TEST_CASE(qglobalavgpool2d)
{
    // 2x2 input, 2 channels: NHWC = [c0=1, c1=10, c0=3, c1=20,
    //                                c0=5, c1=30, c0=7, c1=40].
    // Channel 0 mean = (1+3+5+7)/4 = 4.0
    // Channel 1 mean = (10+20+30+40)/4 = 25.0
    const int8_t in[8] = {1, 10, 3, 20, 5, 30, 7, 40};
    int8_t out[2] = {0};

    QGlobalAvgPool2D<int8_t, int32_t, 2, 2, 2> gap;
    gap.qmin = -128;
    gap.qmax = 127;
    gap.forward(in, out);

    BOOST_TEST(static_cast<int>(out[0]) == 4);
    BOOST_TEST(static_cast<int>(out[1]) == 25);
}

BOOST_AUTO_TEST_CASE(qavgpool2d_clamps_to_qmax)
{
    // All values at int8 max -> avg = 127, well within range. Then
    // sanity: tighter qmax forces clamp.
    int8_t in[4] = {127, 127, 127, 127};
    int8_t out[1] = {0};

    QAvgPool2D<int8_t, int32_t, 2, 2, 1, 2, 2> pool;
    pool.qmin = -128;
    pool.qmax = 50;  // artificially tight for test
    pool.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 50);
}

BOOST_AUTO_TEST_CASE(qconv2d_identity_kernel)
{
    // 3x3 input, 3x3 kernel = 1x1 output. Single in/out channel.
    // Kernel is all zeros except center weight = 1; bias 0; identity
    // ratio (in*w/out) = 1.0, zero zp.
    const int8_t in[9] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
    };
    const int8_t weights[9] = {
        0, 0, 0,
        0, 1, 0,
        0, 0, 0,
    };
    const int32_t bias[1] = {0};
    int8_t out[1] = {0};

    QConv2D<int8_t, int8_t, int32_t, int8_t, 3, 3, 1, 3, 3, 1, 1, 1> conv;
    conv.weights = weights;
    conv.biases = bias;
    conv.input_zero_point = 0;
    conv.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    conv.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 5); // center value
}

BOOST_AUTO_TEST_CASE(qconv2d_two_filters)
{
    // 3x3 input, 3x3 kernel, 2 filters -> 1x1x2 output.
    // Filter 0: identity (center=1). Filter 1: -identity.
    const int8_t in[9] = {
        1, 2, 3,
        4, 10, 6,
        7, 8, 9,
    };
    const int8_t weights[18] = {
        // filter 0 (KH*KW*Cin = 9 weights)
        0, 0, 0, 0, 1, 0, 0, 0, 0,
        // filter 1
        0, 0, 0, 0, -1, 0, 0, 0, 0,
    };
    const int32_t bias[2] = {0, 0};
    int8_t out[2] = {0};

    QConv2D<int8_t, int8_t, int32_t, int8_t, 3, 3, 1, 3, 3, 1, 1, 2> conv;
    conv.weights = weights;
    conv.biases = bias;
    conv.input_zero_point = 0;
    conv.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    conv.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 10);   // center
    BOOST_TEST(static_cast<int>(out[1]) == -10);  // negated center
}

BOOST_AUTO_TEST_CASE(qconv2d_with_bias_and_input_zp)
{
    // 2x2 input, 2x2 kernel, 1 filter -> 1x1 out.
    // input_zero_point = 5; effective input = q - 5.
    // Weights all 1 -> effective sum = (q1-5) + (q2-5) + (q3-5) + (q4-5).
    const int8_t in[4] = {10, 10, 10, 10};   // effective 5 + 5 + 5 + 5 = 20
    const int8_t weights[4] = {1, 1, 1, 1};
    const int32_t bias[1] = {3};
    int8_t out[1] = {0};

    QConv2D<int8_t, int8_t, int32_t, int8_t, 2, 2, 1, 2, 2, 1, 1, 1> conv;
    conv.weights = weights;
    conv.biases = bias;
    conv.input_zero_point = 5;
    conv.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    conv.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 23); // 20 + 3
}

BOOST_AUTO_TEST_CASE(qconv2d_stride_two_2x4_input)
{
    // 2x4 input, 1x2 kernel, stride W=2 -> 2x2 output (height H=2 with
    // KH=1 stride=1 -> 2; width (4-2)/2+1 = 2).
    // Wait — with KH=1 we'd need H>=1; let's use H=2, KH=2, strideH=1
    // -> OH = (2-2)/1 + 1 = 1. Actually pick KH=1 strideH=1 H=2 -> OH=2.
    // Use KH=1, KW=2, strideH=1, strideW=2, H=2, W=4 -> OH=2, OW=2.
    const int8_t in[8] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
    };
    const int8_t weights[2] = {1, 1}; // KH*KW*Cin = 2
    const int32_t bias[1] = {0};
    int8_t out[4] = {0};

    QConv2D<int8_t, int8_t, int32_t, int8_t, 2, 4, 1, 1, 2, 1, 2, 1> conv;
    conv.weights = weights;
    conv.biases = bias;
    conv.input_zero_point = 0;
    conv.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    conv.forward(in, out);
    // (1+2), (3+4), (5+6), (7+8) -> 3, 7, 11, 15.
    BOOST_TEST(static_cast<int>(out[0]) == 3);
    BOOST_TEST(static_cast<int>(out[1]) == 7);
    BOOST_TEST(static_cast<int>(out[2]) == 11);
    BOOST_TEST(static_cast<int>(out[3]) == 15);
}

BOOST_AUTO_TEST_CASE(qconv2d_end_to_end_against_float_reference)
{
    // 4x4 input single channel, 3x3 kernel, 1 filter, stride 1.
    // Output is 2x2. Compare quantized output (dequantized) to float.
    using tinymind::AffineParams;

    const float a_floats[16] = {
        0.1f, 0.2f, 0.3f, 0.4f,
        0.5f, 0.6f, 0.7f, 0.8f,
        0.9f, 1.0f, 0.5f, -0.5f,
        -0.1f, -0.2f, -0.3f, -0.4f,
    };
    const float w_floats[9] = {
        0.1f, 0.2f, 0.1f,
        0.0f, 0.5f, 0.0f,
        -0.1f, -0.2f, -0.1f,
    };
    const float b_floats[1] = {0.05f};

    // Float reference.
    float ref[4] = {0};
    for (int oh = 0; oh < 2; ++oh)
    {
        for (int ow = 0; ow < 2; ++ow)
        {
            float acc = b_floats[0];
            for (int kh = 0; kh < 3; ++kh)
            {
                for (int kw = 0; kw < 3; ++kw)
                {
                    acc += w_floats[kh * 3 + kw] *
                           a_floats[(oh + kh) * 4 + (ow + kw)];
                }
            }
            ref[oh * 2 + ow] = acc;
        }
    }

    AffineParams ap = computeAffineParamsAsymmetric(-0.5f, 1.0f, -128, 127);
    AffineParams wp = computeAffineParamsSymmetric(-0.5f, 0.5f, 127);
    AffineParams op = computeAffineParamsAsymmetric(-1.5f, 1.5f, -128, 127);

    int8_t aq[16];
    int8_t wq[9];
    int32_t bq[1];
    quantizeBuffer<int8_t>(a_floats, aq, 16, ap.scale, ap.zero_point, -128, 127);
    quantizeBuffer<int8_t>(w_floats, wq, 9, wp.scale, 0, -127, 127);
    const float bias_scale = ap.scale * wp.scale;
    bq[0] = static_cast<int32_t>(std::lround(b_floats[0] / bias_scale));

    QConv2D<int8_t, int8_t, int32_t, int8_t, 4, 4, 1, 3, 3, 1, 1, 1> conv;
    conv.weights = wq;
    conv.biases = bq;
    conv.input_zero_point = static_cast<int8_t>(ap.zero_point);
    conv.requantizer = buildRequantizer<int8_t>(ap.scale, wp.scale, op.scale,
                                                op.zero_point, -128, 127);

    int8_t out_q[4];
    conv.forward(aq, out_q);

    for (int i = 0; i < 4; ++i)
    {
        const float out_f = dequantize<int8_t>(out_q[i], op.scale, op.zero_point);
        // Tolerance: weight + activation + bias quantization combined.
        BOOST_TEST(std::abs(out_f - ref[i]) <= 5.0f * op.scale);
    }
}

// ---------------------------------------------------------------------------
// Phase 5: per-channel depthwise + per-tensor pointwise conv.
// ---------------------------------------------------------------------------

BOOST_AUTO_TEST_CASE(qdepthwiseconv2d_two_channels_distinct_scales)
{
    // 3x3 input, 2 channels, 3x3 kernel, 1 filter per channel -> 1x1x2 out.
    // Channel 0: identity center weight = 1, ratio 1.0.
    // Channel 1: identity center weight = 1, but per-channel ratio 0.5
    // (effectively halves the output) — exercises the per-channel
    // Requantizer array.
    //
    // NHWC: input[h, w, c] interleaved.
    // Channel 0 grid: 1 2 3 / 4 50 6 / 7 8 9. Center = 50.
    // Channel 1 grid: 10 20 30 / 40 100 60 / 70 80 90. Center = 100.
    const int8_t in[18] = {
        1, 10,  2, 20,  3, 30,
        4, 40, 50,100,  6, 60,
        7, 70,  8, 80,  9, 90,
    };
    const int8_t weights[18] = {
        // channel 0 KH*KW = 9
        0, 0, 0, 0, 1, 0, 0, 0, 0,
        // channel 1
        0, 0, 0, 0, 1, 0, 0, 0, 0,
    };
    const int32_t bias[2] = {0, 0};

    Requantizer<int32_t, int8_t> rs[2];
    rs[0] = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);
    rs[1] = buildRequantizer<int8_t>(1.0f, 1.0f, 2.0f, 0, -128, 127);

    QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 3, 3, 2, 3, 3, 1, 1> dw;
    dw.weights = weights;
    dw.biases = bias;
    dw.input_zero_point = 0;
    dw.requantizers = rs;

    int8_t out[2] = {0};
    dw.forward(in, out);

    BOOST_TEST(static_cast<int>(out[0]) == 50);  // channel 0: passes through
    BOOST_TEST(static_cast<int>(out[1]) == 50);  // channel 1: 100 * 0.5 = 50
}

BOOST_AUTO_TEST_CASE(qdepthwiseconv2d_with_input_zero_point)
{
    // 2x2 input, 1 channel, 2x2 kernel -> 1x1 out.
    // input_zp = 5; effective input = q - 5.
    // weights all 1, bias 0. q=[10,10,10,10] -> effective sum = 5+5+5+5 = 20.
    const int8_t in[4] = {10, 10, 10, 10};
    const int8_t weights[4] = {1, 1, 1, 1};
    const int32_t bias[1] = {0};

    Requantizer<int32_t, int8_t> rs[1];
    rs[0] = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 2, 2, 1, 2, 2, 1, 1> dw;
    dw.weights = weights;
    dw.biases = bias;
    dw.input_zero_point = 5;
    dw.requantizers = rs;

    int8_t out[1] = {0};
    dw.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 20);
}

BOOST_AUTO_TEST_CASE(qdepthwiseconv2d_null_bias_starts_at_zero)
{
    // Single 1x1 input/kernel, single channel — degenerate but exercises
    // the nullptr-bias path in depthwise.
    const int8_t in[1] = {7};
    const int8_t weights[1] = {2};

    Requantizer<int32_t, int8_t> rs[1];
    rs[0] = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 1, 1, 1, 1, 1, 1, 1> dw;
    dw.weights = weights;
    dw.biases = nullptr;
    dw.input_zero_point = 0;
    dw.requantizers = rs;

    int8_t out[1] = {0};
    dw.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 14);
}

BOOST_AUTO_TEST_CASE(qdepthwiseconv2d_per_channel_calibrated_against_float)
{
    // 3x3 input, 2 channels (very different ranges), 2x2 depthwise kernel.
    // Per-channel symmetric weight scale; per-channel Requantizer.
    using tinymind::AffineParams;

    // Distinct activation/weight ranges per channel.
    // Channel 0 activations small ~[-0.5, 0.5], weights small.
    // Channel 1 activations big ~[-4, 4], weights bigger.
    const float a_floats_c0[9] = {
         0.1f,  0.2f,  0.3f,
         0.4f,  0.5f, -0.5f,
        -0.4f, -0.3f, -0.2f,
    };
    const float a_floats_c1[9] = {
        -3.0f, -2.0f, -1.0f,
         0.0f,  1.0f,  2.0f,
         3.0f,  4.0f, -4.0f,
    };

    const float w_floats_c0[4] = { 0.1f, 0.2f, -0.1f, 0.05f };
    const float w_floats_c1[4] = { 1.5f, -1.0f, 0.5f, -0.5f };

    const float b_floats[2] = { 0.01f, -0.5f };

    // Float reference (NHWC interleaving for input).
    float ref[8] = {0};
    for (int oh = 0; oh < 2; ++oh)
    {
        for (int ow = 0; ow < 2; ++ow)
        {
            for (int c = 0; c < 2; ++c)
            {
                float acc = b_floats[c];
                for (int kh = 0; kh < 2; ++kh)
                {
                    for (int kw = 0; kw < 2; ++kw)
                    {
                        const int ih = oh + kh;
                        const int iw = ow + kw;
                        const float a = (c == 0)
                            ? a_floats_c0[ih * 3 + iw]
                            : a_floats_c1[ih * 3 + iw];
                        const float w = (c == 0)
                            ? w_floats_c0[kh * 2 + kw]
                            : w_floats_c1[kh * 2 + kw];
                        acc += w * a;
                    }
                }
                ref[(oh * 2 + ow) * 2 + c] = acc;
            }
        }
    }

    // Calibrate. Activation is per-tensor across both channels (TFLite
    // typically uses per-tensor activations even when weights are
    // per-channel). Pick a range that covers both channels.
    AffineParams ap = computeAffineParamsAsymmetric(-4.0f, 4.0f, -128, 127);
    AffineParams op = computeAffineParamsAsymmetric(-10.0f, 10.0f, -128, 127);

    // Per-channel symmetric weight params.
    AffineParams wp[2];
    wp[0] = computeAffineParamsSymmetric(-0.1f, 0.2f, 127);
    wp[1] = computeAffineParamsSymmetric(-1.0f, 1.5f, 127);

    // Build interleaved input (NHWC, 2 channels).
    int8_t aq[18];
    for (int i = 0; i < 9; ++i)
    {
        aq[i * 2 + 0] = quantize<int8_t>(a_floats_c0[i],
                                         ap.scale, ap.zero_point, -128, 127);
        aq[i * 2 + 1] = quantize<int8_t>(a_floats_c1[i],
                                         ap.scale, ap.zero_point, -128, 127);
    }

    // Quantize per-channel weights into a single channel-major buffer of
    // shape [Channels][KH*KW].
    int8_t wq[8];
    for (int i = 0; i < 4; ++i)
    {
        wq[0 * 4 + i] = quantize<int8_t>(w_floats_c0[i], wp[0].scale, 0, -127, 127);
        wq[1 * 4 + i] = quantize<int8_t>(w_floats_c1[i], wp[1].scale, 0, -127, 127);
    }

    // Per-channel int32 bias with scale = ap.scale * wp[c].scale.
    int32_t bq[2];
    for (int c = 0; c < 2; ++c)
    {
        const float bias_scale = ap.scale * wp[c].scale;
        bq[c] = static_cast<int32_t>(std::lround(b_floats[c] / bias_scale));
    }

    Requantizer<int32_t, int8_t> rs[2];
    for (int c = 0; c < 2; ++c)
    {
        rs[c] = buildRequantizer<int8_t>(ap.scale, wp[c].scale, op.scale,
                                         op.zero_point, -128, 127);
    }

    QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 3, 3, 2, 2, 2, 1, 1> dw;
    dw.weights = wq;
    dw.biases = bq;
    dw.input_zero_point = static_cast<int8_t>(ap.zero_point);
    dw.requantizers = rs;

    int8_t out_q[8];
    dw.forward(aq, out_q);

    for (int i = 0; i < 8; ++i)
    {
        const float out_f = dequantize<int8_t>(out_q[i], op.scale, op.zero_point);
        BOOST_TEST(std::abs(out_f - ref[i]) <= 6.0f * op.scale);
    }
}

BOOST_AUTO_TEST_CASE(qpointwiseconv2d_basic_reduction)
{
    // 1x1 spatial, 3 input channels, 2 output channels.
    // weights row-major [NumFilters][InChannels] = [[1, 1, 1], [-1, 0, 1]].
    // input = [4, 5, 6]. Expected: [15, 2].
    const int8_t in[3] = {4, 5, 6};
    const int8_t weights[6] = {
         1,  1, 1,
        -1,  0, 1,
    };
    const int32_t bias[2] = {0, 0};

    QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, 1, 1, 3, 2> pw;
    pw.weights = weights;
    pw.biases = bias;
    pw.input_zero_point = 0;
    pw.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    int8_t out[2] = {0};
    pw.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 15);
    BOOST_TEST(static_cast<int>(out[1]) == 2);
}

BOOST_AUTO_TEST_CASE(qpointwiseconv2d_2x2_spatial)
{
    // 2x2 spatial, 2 input channels, 1 output channel.
    // weights = [1, 1] (single filter).
    // Each output pixel = c0 + c1 at that location.
    const int8_t in[8] = {
        1, 2,    3, 4,
        5, 6,    7, 8,
    };
    const int8_t weights[2] = {1, 1};
    const int32_t bias[1] = {10};

    QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, 2, 2, 2, 1> pw;
    pw.weights = weights;
    pw.biases = bias;
    pw.input_zero_point = 0;
    pw.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    int8_t out[4] = {0};
    pw.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 13);  // 1+2+10
    BOOST_TEST(static_cast<int>(out[1]) == 17);  // 3+4+10
    BOOST_TEST(static_cast<int>(out[2]) == 21);  // 5+6+10
    BOOST_TEST(static_cast<int>(out[3]) == 25);  // 7+8+10
}

BOOST_AUTO_TEST_CASE(qpointwiseconv2d_input_zp_subtracts)
{
    // 1x1 spatial, 2 in channels, 1 filter; weights [1, 1]; input_zp = 3.
    // input = [10, 10] -> effective [7, 7] -> sum 14.
    const int8_t in[2] = {10, 10};
    const int8_t weights[2] = {1, 1};
    const int32_t bias[1] = {0};

    QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, 1, 1, 2, 1> pw;
    pw.weights = weights;
    pw.biases = bias;
    pw.input_zero_point = 3;
    pw.requantizer = buildRequantizer<int8_t>(1.0f, 1.0f, 1.0f, 0, -128, 127);

    int8_t out[1] = {0};
    pw.forward(in, out);
    BOOST_TEST(static_cast<int>(out[0]) == 14);
}

BOOST_AUTO_TEST_CASE(end_to_end_quantized_dot_product)
{
    // Verify the full calibration path: float weights + activations get
    // quantized, an int32 dot product is requantized back to int8, then
    // dequantized to a float that's close to the float reference.
    const float w_floats[] = {0.5f, -0.25f, 0.75f, 1.0f};
    const float a_floats[] = {1.0f, 2.0f, -1.0f, 0.5f};
    float ref = 0.0f;
    for (int i = 0; i < 4; ++i) ref += w_floats[i] * a_floats[i];
    // ref = 0.5 - 0.5 - 0.75 + 0.5 = -0.25

    AffineParams wp = computeAffineParamsSymmetric(-0.25f, 1.0f, 127);
    AffineParams ap = computeAffineParamsAsymmetric(-1.0f, 2.0f, -128, 127);
    AffineParams op = computeAffineParamsAsymmetric(-2.0f, 2.0f, -128, 127);

    int8_t wq[4];
    int8_t aq[4];
    quantizeBuffer<int8_t>(w_floats, wq, 4, wp.scale, 0, -127, 127);
    quantizeBuffer<int8_t>(a_floats, aq, 4, ap.scale, ap.zero_point, -128, 127);

    int32_t acc = 0;
    for (int i = 0; i < 4; ++i)
    {
        acc += static_cast<int32_t>(wq[i]) *
               (static_cast<int32_t>(aq[i]) - ap.zero_point);
    }

    auto r = buildRequantizer<int8_t>(ap.scale, wp.scale, op.scale,
                                      op.zero_point, -128, 127);
    int8_t out_q = r.apply(acc);
    float out = dequantize<int8_t>(out_q, op.scale, op.zero_point);

    // 1 LSB of output scale is op.scale; allow a couple LSBs of tolerance
    // since input/weight quantization each contribute their own rounding.
    BOOST_TEST(std::abs(out - ref) <= 3.0f * op.scale);
}
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

BOOST_AUTO_TEST_CASE(qactivation_lut_index_endpoints)
{
    // -128 maps to index 0, 0 maps to index 128, 127 maps to index 255.
    BOOST_TEST(qActivationLUTIndex(static_cast<int8_t>(-128)) == 0u);
    BOOST_TEST(qActivationLUTIndex(static_cast<int8_t>(0)) == 128u);
    BOOST_TEST(qActivationLUTIndex(static_cast<int8_t>(127)) == 255u);
}

BOOST_AUTO_TEST_CASE(qactivation_lut_apply_pointwise_and_buffer)
{
    int8_t lut[kQActivationLUTSize];
    for (std::size_t i = 0; i < kQActivationLUTSize; ++i)
    {
        lut[i] = static_cast<int8_t>(static_cast<int32_t>(i) - 128);
    }

    // Identity LUT: output equals input across the full int8 range.
    for (int32_t v = -128; v <= 127; ++v)
    {
        BOOST_TEST(qApplyLUT(static_cast<int8_t>(v), lut) == static_cast<int8_t>(v));
    }

    int8_t buf[5] = {-128, -1, 0, 1, 127};
    qApplyLUTBuffer(buf, 5, lut);
    BOOST_TEST(buf[0] == static_cast<int8_t>(-128));
    BOOST_TEST(buf[1] == static_cast<int8_t>(-1));
    BOOST_TEST(buf[2] == static_cast<int8_t>(0));
    BOOST_TEST(buf[3] == static_cast<int8_t>(1));
    BOOST_TEST(buf[4] == static_cast<int8_t>(127));
}

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

BOOST_AUTO_TEST_CASE(qsigmoid_lut_matches_float_reference)
{
    // Calibrate the input tensor over [-8, 8] (saturating sigmoid range).
    AffineParams ip = computeAffineParamsAsymmetric(-8.0f, 8.0f, -128, 127);
    // Sigmoid output lives in (0, 1); use the canonical 1/256 grid with
    // zero_point = -128 so the full int8 range covers the function.
    const float out_scale = 1.0f / 256.0f;
    const int32_t out_zp = -128;

    int8_t lut[kQActivationLUTSize];
    buildQSigmoidLUT(ip.scale, ip.zero_point, out_scale, out_zp, lut);

    // The LUT must be monotonic non-decreasing in the input value.
    for (std::size_t i = 1; i < kQActivationLUTSize; ++i)
    {
        BOOST_TEST(static_cast<int32_t>(lut[i]) >= static_cast<int32_t>(lut[i - 1]));
    }

    // Saturation extremes: very negative input -> ~0, very positive -> ~1.
    {
        const int8_t q_neg = quantize<int8_t>(-7.5f, ip.scale, ip.zero_point, -128, 127);
        const int8_t y_neg = qApplyLUT(q_neg, lut);
        const float yf = dequantize<int8_t>(y_neg, out_scale, out_zp);
        BOOST_TEST(yf < 0.01f);
    }
    {
        const int8_t q_pos = quantize<int8_t>(7.5f, ip.scale, ip.zero_point, -128, 127);
        const int8_t y_pos = qApplyLUT(q_pos, lut);
        const float yf = dequantize<int8_t>(y_pos, out_scale, out_zp);
        BOOST_TEST(yf > 0.99f);
    }

    // Sample several points and compare to the float reference. The error
    // budget is the input grid step times sigmoid'(x)<=1/4 plus one output
    // LSB; allow a couple of LSBs for rounding.
    const float test_xs[] = {-4.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 4.0f};
    for (float x : test_xs)
    {
        const int8_t qx = quantize<int8_t>(x, ip.scale, ip.zero_point, -128, 127);
        const float y_q = dequantize<int8_t>(qApplyLUT(qx, lut), out_scale, out_zp);
        const float y_ref = 1.0f / (1.0f + std::exp(-x));
        BOOST_TEST(std::abs(y_q - y_ref) < 0.05f);
    }
}

BOOST_AUTO_TEST_CASE(qtanh_lut_matches_float_reference)
{
    AffineParams ip = computeAffineParamsAsymmetric(-4.0f, 4.0f, -128, 127);
    // tanh output lives in (-1, 1); 1/128 with zp=0 covers the symmetric range.
    const float out_scale = 1.0f / 128.0f;
    const int32_t out_zp = 0;

    int8_t lut[kQActivationLUTSize];
    buildQTanhLUT(ip.scale, ip.zero_point, out_scale, out_zp, lut);

    for (std::size_t i = 1; i < kQActivationLUTSize; ++i)
    {
        BOOST_TEST(static_cast<int32_t>(lut[i]) >= static_cast<int32_t>(lut[i - 1]));
    }

    // Odd symmetry around the input zero_point: tanh(0) = 0.
    {
        const int8_t qx = quantize<int8_t>(0.0f, ip.scale, ip.zero_point, -128, 127);
        const float y_q = dequantize<int8_t>(qApplyLUT(qx, lut), out_scale, out_zp);
        BOOST_TEST(std::abs(y_q) < 0.02f);
    }

    const float test_xs[] = {-3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 3.0f};
    for (float x : test_xs)
    {
        const int8_t qx = quantize<int8_t>(x, ip.scale, ip.zero_point, -128, 127);
        const float y_q = dequantize<int8_t>(qApplyLUT(qx, lut), out_scale, out_zp);
        const float y_ref = std::tanh(x);
        BOOST_TEST(std::abs(y_q - y_ref) < 0.05f);
    }
}

// Phase 15 -- calibration upgrades.
BOOST_AUTO_TEST_CASE(percentile_observer_clips_outliers)
{
    PercentileObserver obs;
    // Bulk sample mass in [-1, 1] plus a handful of >> 1 outliers. Naive
    // min/max would set absmax to the outlier value; percentile clipping
    // at 1.0 / 99.0 should land near 1.0.
    for (int i = -1000; i <= 1000; ++i)
    {
        obs.observe(static_cast<float>(i) / 1000.0f);
    }
    const float kOutliers[] = {50.0f, -50.0f, 75.0f, -75.0f};
    obs.observe(kOutliers, sizeof(kOutliers) / sizeof(kOutliers[0]));

    float fmin = 0.0f;
    float fmax = 0.0f;
    obs.rangeAtPercentile(1.0f, 99.0f, fmin, fmax);
    BOOST_TEST(std::abs(fmin - (-0.98f)) < 0.01f);
    BOOST_TEST(std::abs(fmax -   0.98f) < 0.01f);

    // 0.0 / 100.0 returns the true min/max including outliers.
    PercentileObserver obs_full;
    for (int i = -1000; i <= 1000; ++i)
    {
        obs_full.observe(static_cast<float>(i) / 1000.0f);
    }
    obs_full.observe(kOutliers, sizeof(kOutliers) / sizeof(kOutliers[0]));
    float fmin_full = 0.0f;
    float fmax_full = 0.0f;
    obs_full.rangeAtPercentile(0.0f, 100.0f, fmin_full, fmax_full);
    BOOST_TEST(fmin_full <= -50.0f);
    BOOST_TEST(fmax_full >=  50.0f);
}

BOOST_AUTO_TEST_CASE(percentile_observer_empty_returns_zero_range)
{
    PercentileObserver obs;
    float fmin = -42.0f;
    float fmax =  42.0f;
    obs.rangeAtPercentile(0.0f, 100.0f, fmin, fmax);
    BOOST_TEST(fmin == 0.0f);
    BOOST_TEST(fmax == 0.0f);
    BOOST_TEST(obs.has_data == false);
}

BOOST_AUTO_TEST_CASE(kl_divergence_observer_finds_clip_threshold)
{
    // Build a Gaussian-ish distribution with heavy tail outliers. KL
    // calibration should pick a threshold well below the absmax.
    KLDivergenceObserver obs;
    std::vector<float> data;
    data.reserve(20000 + 50);
    for (int i = 0; i < 20000; ++i)
    {
        const float u = static_cast<float>((i % 1024) - 512) / 512.0f;
        data.push_back(u * 0.7f);
    }
    for (int i = 0; i < 50; ++i)
    {
        data.push_back((i & 1) ? 8.0f : -8.0f);
    }
    obs.observeAbsRange(data.data(), data.size());
    obs.observeHistogram(data.data(), data.size());
    const float threshold = obs.computeThreshold();
    BOOST_TEST(obs.absmax >= 7.5f);
    BOOST_TEST(threshold > 0.0f);
    BOOST_TEST(threshold <= obs.absmax);
    // Clip threshold should be substantially below the outlier absmax.
    BOOST_TEST(threshold < obs.absmax * 0.5f);
}

BOOST_AUTO_TEST_CASE(kl_divergence_observer_does_not_pin_to_smallest_candidate)
{
    // Laplace(b=1) built from its quantile function, so the data is
    // deterministic without an RNG. Two sweep defects guard this case:
    //   * building the int8 view from the tail-folded reference makes it
    //     identical to the reference at the smallest candidate
    //     (absmax / 16, about 0.62 here), scoring that candidate at exactly
    //     zero divergence -- it clips over half the samples;
    //   * skipping bins where the reference has mass and the int8 view has
    //     none drops probability mass and produces negative "divergences",
    //     so the sweep returns an arbitrary threshold (on this data the
    //     defective sweep clipped 246 of 20000 samples).
    // A correct sweep lands near the tail and clips only a few samples.
    constexpr int kN = 20000;
    std::vector<float> data;
    data.reserve(kN);
    for (int i = 0; i < kN; ++i)
    {
        const double u = (static_cast<double>(i) + 0.5) / static_cast<double>(kN) - 0.5;
        const double mag = -std::log(1.0 - 2.0 * std::abs(u));
        data.push_back(static_cast<float>((u < 0.0) ? -mag : mag));
    }
    KLDivergenceObserver obs;
    obs.observeAbsRange(data.data(), data.size());
    obs.observeHistogram(data.data(), data.size());
    const float threshold = obs.computeThreshold();

    const float smallestCandidate = obs.absmax *
        (static_cast<float>(KLDivergenceObserver::kTargetBins) /
         static_cast<float>(KLDivergenceObserver::kNumBins));
    BOOST_TEST(threshold > 4.0f * smallestCandidate);
    BOOST_TEST(threshold <= obs.absmax);

    std::size_t clipped = 0;
    for (const float x : data)
    {
        if (std::abs(x) > threshold) ++clipped;
    }
    BOOST_TEST(clipped < static_cast<std::size_t>(kN / 1000));
}

// A NaN among the calibration data once vanished: every comparison with it is
// false, so the range looked valid. It now reaches the range and the scale.
BOOST_AUTO_TEST_CASE(calibration_ranges_keep_a_nan)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (std::size_t position = 0; position < 3; ++position)
    {
        float xs[3] = {-1.0f, 2.0f, 0.5f};
        xs[position] = nan;

        RangeObserver range;
        range.observe(xs, 3);
        BOOST_TEST(range.has_data);
        BOOST_TEST(std::isnan(range.min_value));
        BOOST_TEST(std::isnan(range.max_value));
        BOOST_TEST(std::isnan(computeAffineParamsAsymmetric(range.min_value, range.max_value, -128, 127).scale));
        BOOST_TEST(std::isnan(computeAffineParamsSymmetric(range.min_value, range.max_value, 127).scale));
        range.reset();
        range.observe(1.0f);
        BOOST_TEST(range.max_value == 1.0f);

        PercentileObserver percentile;
        percentile.observe(xs, 3);
        float low = 0.0f;
        float high = 0.0f;
        percentile.rangeAtPercentile(0.0f, 100.0f, low, high);
        BOOST_TEST(std::isnan(low));
        BOOST_TEST(std::isnan(high));

        KLDivergenceObserver divergence;
        divergence.observeAbsRange(xs, 3);
        divergence.observeHistogram(xs, 3);
        BOOST_TEST(std::isnan(divergence.computeThreshold()));

        // The other channel is not affected.
        float weights[6] = {-1.0f, 2.0f, 0.5f, -1.27f, 0.5f, 0.0f};
        weights[position] = nan;
        float scales[2] = {0.0f, 0.0f};
        computePerChannelSymmetricScales(weights, 2, 3, 127, scales);
        BOOST_TEST(std::isnan(scales[0]));
        BOOST_TEST(scales[1] == 1.27f / 127.0f);
    }

    // One bound is enough.
    BOOST_TEST(std::isnan(computeAffineParamsSymmetric(nan, 1.0f, 127).scale));
    BOOST_TEST(std::isnan(computeAffineParamsSymmetric(-1.0f, nan, 127).scale));
    BOOST_TEST(std::isnan(computeAffineParamsAsymmetric(nan, 1.0f, -128, 127).scale));
    BOOST_TEST(std::isnan(computeAffineParamsAsymmetric(-1.0f, nan, -128, 127).scale));

    // A NaN that only the second pass sees.
    KLDivergenceObserver late;
    late.observeAbsRange(1.0f);
    late.observeHistogram(0.5f);
    late.observeHistogram(nan);
    BOOST_TEST(std::isnan(late.computeThreshold()));

    // Infinity over infinity is a NaN as well, which was then cast to an index.
    KLDivergenceObserver infinite;
    infinite.observeAbsRange(-inf);
    infinite.observeHistogram(-inf);
    BOOST_TEST(infinite.computeThreshold() == inf);
}

BOOST_AUTO_TEST_CASE(calibration_refuses_a_reversed_range)
{
    using tinymind::isUsableScale;
    const float bad[][2] = {{5.0f, -5.0f}, {5.0f, 3.0f}, {-1.0f, -5.0f}};
    for (const float (&b)[2] : bad)
    {
        BOOST_TEST(!isUsableScale(computeAffineParamsAsymmetric(b[0], b[1], -128, 127).scale));
        BOOST_TEST(isUsableScale(computeAffineParamsAsymmetric(b[1], b[0], -128, 127).scale));
        // Only the magnitudes count here.
        BOOST_TEST(computeAffineParamsSymmetric(b[0], b[1], 127).scale == computeAffineParamsSymmetric(b[1], b[0], 127).scale);
    }
    // One value is a range.
    BOOST_TEST(computeAffineParamsAsymmetric(2.55f, 2.55f, 0, 255).scale == 2.55f / 255.0f);
    // An end of 0 is no claim about the other: a ReLU of negative values is 0.
    const AffineParams relu = computeAffineParamsAsymmetric(0.0f, -3.0f, -128, 127);
    BOOST_TEST(relu.scale == 1.0f);
    BOOST_TEST(relu.zero_point == -128);
    BOOST_TEST(computeAffineParamsAsymmetric(3.0f, 0.0f, -128, 127).scale == 1.0f);

    // The integer range: reversed, a single value, and all of int32.
    BOOST_TEST(!isUsableScale(computeAffineParamsAsymmetric(-1.0f, 1.0f, 127, -128).scale));
    BOOST_TEST(!isUsableScale(computeAffineParamsAsymmetric(0.0f, 0.0f, 1, 0).scale));
    BOOST_TEST(computeAffineParamsAsymmetric(-1.0f, 1.0f, 0, 0).scale == 1.0f);
    const AffineParams wide = computeAffineParamsAsymmetric(-1.0f, 1.0f, INT32_MIN, INT32_MAX);
    BOOST_TEST(wide.scale == 2.0f / 4294967296.0f);
    BOOST_TEST(wide.zero_point == 0);

    BOOST_TEST(!isUsableScale(computeAffineParamsSymmetric(-1.0f, 1.0f, -1).scale));
    BOOST_TEST(computeAffineParamsSymmetric(-1.0f, 1.0f, 0).scale == 1.0f);
    const float weights[2] = {1.0f, 0.0f};
    float scales[2] = {1.0f, 1.0f};
    computePerChannelSymmetricScales(weights, 2, 1, -1, scales);
    BOOST_TEST(!isUsableScale(scales[0]));
    BOOST_TEST(!isUsableScale(scales[1]));

    // A NaN is kept on an integer range of a single value too.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    BOOST_TEST(std::isnan(computeAffineParamsAsymmetric(nan, 1.0f, 0, 0).scale));
    BOOST_TEST(std::isnan(computeAffineParamsAsymmetric(-1.0f, nan, 0, 0).scale));
    BOOST_TEST(std::isnan(computeAffineParamsSymmetric(nan, 1.0f, 0).scale));
    BOOST_TEST(std::isnan(computeAffineParamsSymmetric(-1.0f, nan, 0).scale));
    const float oneNan[2] = {1.0f, nan};
    computePerChannelSymmetricScales(oneNan, 2, 1, 0, scales);
    BOOST_TEST(scales[0] == 1.0f);
    BOOST_TEST(std::isnan(scales[1]));
}

// The smallest range whose scale is not 0, and the one below it.
BOOST_AUTO_TEST_CASE(calibration_scale_of_a_tiny_range)
{
    const float step = std::numeric_limits<float>::denorm_min();
    // The quotient is rounded to a whole number of steps.
    const float inside = 128.0f * step;
    const float outside = 63.0f * step;
    BOOST_TEST(computeAffineParamsAsymmetric(0.0f, inside, -128, 127).scale == step);
    BOOST_TEST(computeAffineParamsAsymmetric(0.0f, outside, -128, 127).scale == 1.0f);
    BOOST_TEST(computeAffineParamsAsymmetric(0.0f, outside, -128, 127).zero_point == -128);
    BOOST_TEST(computeAffineParamsSymmetric(-inside, 0.0f, 127).scale == step);
    BOOST_TEST(computeAffineParamsSymmetric(-outside, 0.0f, 127).scale == 1.0f);

    const float weights[2] = {inside, -outside};
    float scales[2] = {0.0f, 0.0f};
    computePerChannelSymmetricScales(weights, 2, 1, 127, scales);
    BOOST_TEST(scales[0] == step);
    BOOST_TEST(scales[1] == 1.0f);

    // Divided by 7, 4 steps round to 1 and 3 steps to 0.
    const float int4Weights[2] = {4.0f * step, 3.0f * step};
    int8_t codes[2] = {5, 5};
    tinymind::quantizeInt4PerChannel(int4Weights, 2, 1, codes, scales);
    BOOST_TEST(scales[0] == step);
    BOOST_TEST(static_cast<int>(codes[0]) == 4);
    BOOST_TEST(scales[1] == 1.0f);
    BOOST_TEST(static_cast<int>(codes[1]) == 0);
}

BOOST_AUTO_TEST_CASE(kl_divergence_observer_limits_samples_past_the_range)
{
    // So far past the last bin that the cast to an index was undefined.
    KLDivergenceObserver obs;
    obs.observeAbsRange(1.0e-30f);
    obs.observeHistogram(std::nextafter(1.0e-30f, 0.0f));
    obs.observeHistogram(1.0e-30f);
    obs.observeHistogram(-std::numeric_limits<float>::max());
    obs.observeHistogram(std::numeric_limits<float>::infinity());
    BOOST_TEST(obs.histogram[KLDivergenceObserver::kNumBins - 1] == 4u);
}

BOOST_AUTO_TEST_CASE(percentile_observer_limits_the_percentiles)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float xs[] = {3.0f, 1.0f, 2.0f};
    // At the limits, past them, and a NaN.
    const float lower[] = {0.0f, -1.0f, -std::numeric_limits<float>::max(), nan};
    const float upper[] = {100.0f, 101.0f, std::numeric_limits<float>::max(), nan};
    for (std::size_t i = 0; i < 4; ++i)
    {
        PercentileObserver obs;
        obs.observe(xs, 3);
        float low = 0.0f;
        float high = 0.0f;
        obs.rangeAtPercentile(lower[i], upper[i], low, high);
        BOOST_TEST(low == 1.0f);
        BOOST_TEST(high == 3.0f);
    }
}

BOOST_AUTO_TEST_CASE(kl_divergence_observer_empty_returns_zero)
{
    KLDivergenceObserver obs;
    BOOST_TEST(obs.computeThreshold() == 0.0f);
    BOOST_TEST(obs.has_data == false);
}

BOOST_AUTO_TEST_CASE(cross_layer_equalize_dense_preserves_relu_output)
{
    // Two-layer ReLU MLP. CLE rescales W1/b1/W2 by per-channel s[c];
    // because ReLU is positively homogeneous, model output must be
    // bitwise unchanged in the float domain (up to numerical noise).
    constexpr std::size_t In = 4;
    constexpr std::size_t Mid = 6;
    constexpr std::size_t Out = 3;
    float w1[Mid * In];
    float b1[Mid];
    float w2[Out * Mid];
    // Engineered imbalance: channel 0 of mid has tiny upstream weights
    // but huge downstream weights; channel 1 is the opposite.
    for (std::size_t c = 0; c < Mid; ++c)
    {
        const float scale_up   = (c == 0) ? 0.01f : (c == 1) ? 10.0f : 1.0f;
        const float scale_down = (c == 0) ? 10.0f : (c == 1) ? 0.01f : 1.0f;
        for (std::size_t i = 0; i < In; ++i)
        {
            w1[c * In + i] = scale_up * (0.5f + 0.1f * static_cast<float>(i + c));
        }
        b1[c] = scale_up * 0.25f;
        for (std::size_t o = 0; o < Out; ++o)
        {
            w2[o * Mid + c] = scale_down *
                              (0.3f + 0.07f * static_cast<float>(o + c));
        }
    }

    const float x[In] = {0.7f, -0.2f, 0.5f, 0.1f};

    auto forward = [&](const float* W1, const float* B1, const float* W2,
                       float* y) {
        float h[Mid];
        for (std::size_t c = 0; c < Mid; ++c)
        {
            float acc = B1[c];
            for (std::size_t i = 0; i < In; ++i)
            {
                acc += W1[c * In + i] * x[i];
            }
            h[c] = (acc > 0.0f) ? acc : 0.0f;
        }
        for (std::size_t o = 0; o < Out; ++o)
        {
            float acc = 0.0f;
            for (std::size_t c = 0; c < Mid; ++c)
            {
                acc += W2[o * Mid + c] * h[c];
            }
            y[o] = acc;
        }
    };

    float y_before[Out];
    forward(w1, b1, w2, y_before);

    // Record per-channel ranges before / after to confirm equalization.
    float r1_before[Mid];
    float r2_before[Mid];
    for (std::size_t c = 0; c < Mid; ++c)
    {
        float r1 = 0.0f;
        for (std::size_t i = 0; i < In; ++i)
        {
            const float a = std::abs(w1[c * In + i]);
            if (a > r1) r1 = a;
        }
        float r2 = 0.0f;
        for (std::size_t o = 0; o < Out; ++o)
        {
            const float a = std::abs(w2[o * Mid + c]);
            if (a > r2) r2 = a;
        }
        r1_before[c] = r1;
        r2_before[c] = r2;
    }

    crossLayerEqualizeDense(w1, b1, w2, In, Mid, Out);

    float y_after[Out];
    forward(w1, b1, w2, y_after);
    for (std::size_t o = 0; o < Out; ++o)
    {
        BOOST_TEST(std::abs(y_after[o] - y_before[o]) < 1.0e-4f);
    }

    // Channels 0 and 1 had ratios 0.01/10 and 10/0.01 = 1e6; after CLE
    // the per-channel r1/r2 ratio should be close to 1.
    for (std::size_t c = 0; c < 2; ++c)
    {
        float r1 = 0.0f;
        float r2 = 0.0f;
        for (std::size_t i = 0; i < In; ++i)
        {
            const float a = std::abs(w1[c * In + i]);
            if (a > r1) r1 = a;
        }
        for (std::size_t o = 0; o < Out; ++o)
        {
            const float a = std::abs(w2[o * Mid + c]);
            if (a > r2) r2 = a;
        }
        const float ratio_after = r1 / r2;
        const float ratio_before = r1_before[c] / r2_before[c];
        BOOST_TEST(std::abs(ratio_after - 1.0f) < 0.05f);
        // Original imbalance must have been at least 50x in either
        // direction; CLE pulls it back to near 1.0.
        const float log_before = std::log(ratio_before);
        BOOST_TEST(std::abs(log_before) > 4.0f);
    }
}

BOOST_AUTO_TEST_CASE(cross_layer_equalize_dense_skips_zero_channels)
{
    // Channel 0 of W1 is identically zero. CLE must leave that channel
    // alone (no division by zero, output still preserved).
    constexpr std::size_t In = 2;
    constexpr std::size_t Mid = 3;
    constexpr std::size_t Out = 2;
    float w1[Mid * In] = {
        0.0f, 0.0f,
        1.0f, 0.5f,
        -0.3f, 0.7f,
    };
    float b1[Mid] = {0.1f, 0.2f, -0.05f};
    float w2[Out * Mid] = {
        0.4f,  0.8f, -0.6f,
        -0.2f, 0.9f,  0.1f,
    };

    const float x[In] = {0.5f, -0.25f};
    auto forward = [&](const float* W1, const float* B1, const float* W2,
                       float* y) {
        float h[Mid];
        for (std::size_t c = 0; c < Mid; ++c)
        {
            float acc = B1[c];
            for (std::size_t i = 0; i < In; ++i) acc += W1[c * In + i] * x[i];
            h[c] = (acc > 0.0f) ? acc : 0.0f;
        }
        for (std::size_t o = 0; o < Out; ++o)
        {
            float acc = 0.0f;
            for (std::size_t c = 0; c < Mid; ++c)
                acc += W2[o * Mid + c] * h[c];
            y[o] = acc;
        }
    };

    float y_before[Out];
    forward(w1, b1, w2, y_before);
    crossLayerEqualizeDense(w1, b1, w2, In, Mid, Out);
    float y_after[Out];
    forward(w1, b1, w2, y_after);
    for (std::size_t o = 0; o < Out; ++o)
    {
        BOOST_TEST(std::abs(y_after[o] - y_before[o]) < 1.0e-5f);
    }
    BOOST_TEST(w1[0] == 0.0f);
    BOOST_TEST(w1[1] == 0.0f);
    BOOST_TEST(b1[0] == 0.1f);
}

BOOST_AUTO_TEST_CASE(cross_layer_equalize_conv2d_preserves_relu_output)
{
    // Conv -> ReLU -> Conv. CLE on per-output-filter channel of the first
    // conv, matching input channel of the second. Output unchanged.
    constexpr std::size_t F1 = 3;   // filters of conv1
    constexpr std::size_t Kh1 = 2;
    constexpr std::size_t Kw1 = 2;
    constexpr std::size_t IC1 = 1;  // input channels to conv1
    constexpr std::size_t WPF1 = Kh1 * Kw1 * IC1;
    constexpr std::size_t F2 = 2;
    constexpr std::size_t Kh2 = 1;
    constexpr std::size_t Kw2 = 1;
    constexpr std::size_t WPF2 = Kh2 * Kw2 * F1;
    // Input image 3x3x1
    constexpr std::size_t H = 3;
    constexpr std::size_t W = 3;
    float w1[F1 * WPF1];
    float b1[F1];
    float w2[F2 * WPF2];

    for (std::size_t f = 0; f < F1; ++f)
    {
        const float s_up = (f == 0) ? 0.01f : (f == 1) ? 5.0f : 1.0f;
        for (std::size_t k = 0; k < WPF1; ++k)
        {
            w1[f * WPF1 + k] = s_up * (0.2f + 0.05f * static_cast<float>(k));
        }
        b1[f] = s_up * 0.1f;
    }
    for (std::size_t f = 0; f < F2; ++f)
    {
        for (std::size_t c = 0; c < F1; ++c)
        {
            const float s_dn = (c == 0) ? 5.0f : (c == 1) ? 0.01f : 1.0f;
            w2[f * WPF2 + c] = s_dn * (0.3f + 0.1f * static_cast<float>(f + c));
        }
    }

    float input[H * W * IC1];
    for (std::size_t i = 0; i < H * W; ++i)
    {
        input[i] = static_cast<float>(i) * 0.1f - 0.4f;
    }

    auto conv_forward = [&](const float* W1, const float* B1,
                            const float* W2_, float* y) {
        // conv1: 3x3 input, 2x2 VALID -> 2x2 output, F1 channels.
        // y2 shape: 2 x 2 x F2.
        float mid[(H - 1) * (W - 1) * F1];
        for (std::size_t oh = 0; oh < H - 1; ++oh)
        {
            for (std::size_t ow = 0; ow < W - 1; ++ow)
            {
                for (std::size_t f = 0; f < F1; ++f)
                {
                    float acc = B1[f];
                    for (std::size_t kh = 0; kh < Kh1; ++kh)
                    {
                        for (std::size_t kw = 0; kw < Kw1; ++kw)
                        {
                            const std::size_t in_idx =
                                (oh + kh) * W + (ow + kw);
                            const std::size_t w_idx =
                                f * WPF1 + (kh * Kw1 + kw) * IC1;
                            acc += W1[w_idx] * input[in_idx];
                        }
                    }
                    mid[(oh * (W - 1) + ow) * F1 + f] = (acc > 0.0f) ? acc : 0.0f;
                }
            }
        }
        // conv2: 1x1 over 2x2 mid -> 2x2 x F2.
        for (std::size_t oh = 0; oh < H - 1; ++oh)
        {
            for (std::size_t ow = 0; ow < W - 1; ++ow)
            {
                for (std::size_t f = 0; f < F2; ++f)
                {
                    float acc = 0.0f;
                    for (std::size_t c = 0; c < F1; ++c)
                    {
                        acc += W2_[f * WPF2 + c] *
                               mid[(oh * (W - 1) + ow) * F1 + c];
                    }
                    y[(oh * (W - 1) + ow) * F2 + f] = acc;
                }
            }
        }
    };

    float y_before[(H - 1) * (W - 1) * F2];
    conv_forward(w1, b1, w2, y_before);

    crossLayerEqualizeConv2D(w1, b1, w2, F1, WPF1, F2, Kh2, Kw2);

    float y_after[(H - 1) * (W - 1) * F2];
    conv_forward(w1, b1, w2, y_after);
    for (std::size_t i = 0; i < (H - 1) * (W - 1) * F2; ++i)
    {
        BOOST_TEST(std::abs(y_after[i] - y_before[i]) < 1.0e-4f);
    }
}

#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

// ---------------------------------------------------------------------------
// Phase 9: type bridges + fp16/bf16 storage tier.
//
// Bridge tests use the Q8.8 fixed-point type as the canonical Q-format
// representative. Round-trip tolerance reflects the unavoidable single
// rounding step at the boundary (Q8.8 has ~3.9e-3 resolution; int8
// affine over a 1.0 range has ~7.8e-3 resolution).
// ---------------------------------------------------------------------------

#if TINYMIND_ENABLE_FLOAT

using tinymind::affineDequantize;
using tinymind::affineQuantize;
using tinymind::qValueToFloat;
using tinymind::floatToQValue;
using tinymind::qValueToAffine;
using tinymind::affineToQValue;
using tinymind::qValueToFloatBuffer;
using tinymind::floatToQValueBuffer;
using tinymind::qValueToAffineBuffer;
using tinymind::affineToQValueBuffer;

typedef tinymind::QValue<8, 8, true> Q88Bridge;

BOOST_AUTO_TEST_CASE(qbridge_affine_dequant_quant_roundtrip)
{
    // scale 0.05, zero_point -10 -> covers about [-5.9, 6.85] in float
    const float scale = 0.05f;
    const int32_t zp = -10;

    const float xs[] = {-5.0f, -1.25f, 0.0f, 0.25f, 3.5f, 6.0f};
    for (float x : xs)
    {
        const int8_t q = affineQuantize<int8_t>(x, scale, zp, -128, 127);
        const float r = affineDequantize<int8_t>(q, scale, zp);
        BOOST_TEST(std::abs(r - x) < scale);  // within one quant step
    }
}

BOOST_AUTO_TEST_CASE(qbridge_qvalue_float_roundtrip)
{
    // Q8.8: ~3.9e-3 resolution, range about [-128, 127.996].
    const float xs[] = {-100.0f, -1.5f, -0.125f, 0.0f, 0.125f, 1.5f, 100.0f};
    for (float x : xs)
    {
        const Q88Bridge qv = floatToQValue<Q88Bridge>(x);
        const float r = qValueToFloat<Q88Bridge>(qv);
        // 1 LSB tolerance.
        const float lsb = 1.0f / static_cast<float>(1 << Q88Bridge::NumberOfFractionalBits);
        BOOST_TEST(std::abs(r - x) <= lsb);
    }
}

BOOST_AUTO_TEST_CASE(qbridge_qvalue_to_affine_roundtrip)
{
    // Pipeline: float -> QValue -> int8 affine -> float (decode).
    const float scale = 0.04f;
    const int32_t zp = 5;
    const float xs[] = {-3.0f, -0.75f, 0.0f, 0.5f, 2.5f};
    for (float x : xs)
    {
        const Q88Bridge qv = floatToQValue<Q88Bridge>(x);
        const int8_t q = qValueToAffine<Q88Bridge, int8_t>(qv, scale, zp, -128, 127);
        const float r = affineDequantize<int8_t>(q, scale, zp);
        // Two rounding steps: Q-format LSB plus affine LSB.
        const float qlsb = 1.0f / static_cast<float>(1 << Q88Bridge::NumberOfFractionalBits);
        BOOST_TEST(std::abs(r - x) < scale + qlsb);
    }
}

BOOST_AUTO_TEST_CASE(qbridge_affine_to_qvalue_roundtrip)
{
    // Pipeline: float -> int8 affine -> QValue -> float.
    const float scale = 0.04f;
    const int32_t zp = 5;
    const float xs[] = {-3.0f, -0.75f, 0.0f, 0.5f, 2.5f};
    for (float x : xs)
    {
        const int8_t q = affineQuantize<int8_t>(x, scale, zp, -128, 127);
        const Q88Bridge qv = affineToQValue<Q88Bridge, int8_t>(q, scale, zp);
        const float r = qValueToFloat<Q88Bridge>(qv);
        const float qlsb = 1.0f / static_cast<float>(1 << Q88Bridge::NumberOfFractionalBits);
        BOOST_TEST(std::abs(r - x) < scale + qlsb);
    }
}

BOOST_AUTO_TEST_CASE(qbridge_affine_quantize_saturates)
{
    const float scale = 0.5f;
    const int32_t zp = 0;

    BOOST_TEST(affineQuantize<int8_t>(1000.0f, scale, zp, -128, 127) == 127);
    BOOST_TEST(affineQuantize<int8_t>(-1000.0f, scale, zp, -128, 127) == -128);
    BOOST_TEST(affineQuantize<int8_t>(0.0f, scale, zp, -128, 127) == 0);
}

BOOST_AUTO_TEST_CASE(qbridge_buffer_round_trip)
{
    const float scale = 0.02f;
    const int32_t zp = -3;
    const float src[] = {-2.0f, -0.5f, 0.0f, 0.25f, 1.75f};
    constexpr std::size_t n = sizeof(src) / sizeof(float);

    Q88Bridge qbuf[n];
    int8_t i8buf[n];
    Q88Bridge round_qbuf[n];
    float round_fbuf[n];

    floatToQValueBuffer<Q88Bridge>(src, qbuf, n);
    qValueToAffineBuffer<Q88Bridge, int8_t>(qbuf, i8buf, n, scale, zp, -128, 127);
    affineToQValueBuffer<Q88Bridge, int8_t>(i8buf, round_qbuf, n, scale, zp);
    qValueToFloatBuffer<Q88Bridge>(round_qbuf, round_fbuf, n);

    const float qlsb = 1.0f / static_cast<float>(1 << Q88Bridge::NumberOfFractionalBits);
    for (std::size_t i = 0; i < n; ++i)
    {
        BOOST_TEST(std::abs(round_fbuf[i] - src[i]) < scale + qlsb);
    }
}

// Phase 17: pure-integer Q <-> int8 bridge. Same round-trip semantics as
// the float-mediated bridge above, but uses the (multiplier, shift) Q0.31
// primitive instead of an internal float. Built host-side, consumed by the
// deployable freestanding shape (FLOAT=0 STD=0 QUANT=1).

using tinymind::AffineToQValueIntParams;
using tinymind::QValueToAffineIntParams;
using tinymind::affineToQValueInt;
using tinymind::qValueToAffineInt;
using tinymind::buildAffineToQValueIntParams;
using tinymind::buildQValueToAffineIntParams;
using tinymind::affineToQValueIntBuffer;
using tinymind::qValueToAffineIntBuffer;

BOOST_AUTO_TEST_CASE(qbridge_int_affine_to_qvalue_matches_float_bridge)
{
    const float scale = 0.04f;
    const int32_t zp = 5;
    const AffineToQValueIntParams<Q88Bridge> params =
        buildAffineToQValueIntParams<Q88Bridge>(scale, zp);

    for (int32_t qi = -64; qi <= 64; qi += 8)
    {
        const int8_t q = static_cast<int8_t>(qi);
        const Q88Bridge fbridge = affineToQValue<Q88Bridge, int8_t>(q, scale, zp);
        const Q88Bridge ibridge = affineToQValueInt<Q88Bridge, int8_t>(q, params);
        // Integer bridge uses gemmlowp Q0.31 rounding; float bridge uses
        // round-half-away-from-zero on a float. Allow 1 LSB drift.
        const int64_t diff = static_cast<int64_t>(ibridge.getValue())
                           - static_cast<int64_t>(fbridge.getValue());
        BOOST_TEST((diff >= -1 && diff <= 1));
    }
}

BOOST_AUTO_TEST_CASE(qbridge_int_qvalue_to_affine_matches_float_bridge)
{
    const float scale = 0.04f;
    const int32_t zp = 5;
    const QValueToAffineIntParams<Q88Bridge> params =
        buildQValueToAffineIntParams<Q88Bridge>(scale, zp, -128, 127);

    const float xs[] = {-3.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 3.0f};
    for (float x : xs)
    {
        const Q88Bridge qv = floatToQValue<Q88Bridge>(x);
        const int8_t fbridge = qValueToAffine<Q88Bridge, int8_t>(qv, scale, zp,
                                                                 -128, 127);
        const int8_t ibridge = qValueToAffineInt<Q88Bridge, int8_t>(qv, params);
        const int32_t diff = static_cast<int32_t>(ibridge)
                           - static_cast<int32_t>(fbridge);
        BOOST_TEST((diff >= -1 && diff <= 1));
    }
}

BOOST_AUTO_TEST_CASE(qbridge_int_round_trip_within_tolerance)
{
    // float -> QValue -> int8 (integer bridge) -> QValue (integer bridge) ->
    // float must close back within one affine LSB plus one QValue LSB.
    const float scale = 0.04f;
    const int32_t zp = -3;
    const QValueToAffineIntParams<Q88Bridge> q2a =
        buildQValueToAffineIntParams<Q88Bridge>(scale, zp, -128, 127);
    const AffineToQValueIntParams<Q88Bridge> a2q =
        buildAffineToQValueIntParams<Q88Bridge>(scale, zp);

    const float xs[] = {-2.5f, -0.5f, 0.0f, 0.5f, 2.5f};
    for (float x : xs)
    {
        const Q88Bridge qv_in  = floatToQValue<Q88Bridge>(x);
        const int8_t   q       = qValueToAffineInt<Q88Bridge, int8_t>(qv_in, q2a);
        const Q88Bridge qv_out = affineToQValueInt<Q88Bridge, int8_t>(q, a2q);
        const float    r       = qValueToFloat<Q88Bridge>(qv_out);
        const float    qlsb    = 1.0f /
            static_cast<float>(1 << Q88Bridge::NumberOfFractionalBits);
        BOOST_TEST(std::abs(r - x) < scale + qlsb);
    }
}

BOOST_AUTO_TEST_CASE(qbridge_int_qvalue_to_affine_saturates)
{
    // scale tight enough that any reasonable QValue saturates int8 range.
    const float scale = 0.001f;
    const int32_t zp = 0;
    const QValueToAffineIntParams<Q88Bridge> p =
        buildQValueToAffineIntParams<Q88Bridge>(scale, zp, -128, 127);

    const Q88Bridge big = floatToQValue<Q88Bridge>(100.0f);
    const Q88Bridge sm  = floatToQValue<Q88Bridge>(-100.0f);
    BOOST_TEST((qValueToAffineInt<Q88Bridge, int8_t>(big, p) == 127));
    BOOST_TEST((qValueToAffineInt<Q88Bridge, int8_t>(sm,  p) == -128));
}

BOOST_AUTO_TEST_CASE(qbridge_int_buffer_round_trip)
{
    const float scale = 0.02f;
    const int32_t zp = -3;
    const QValueToAffineIntParams<Q88Bridge> q2a =
        buildQValueToAffineIntParams<Q88Bridge>(scale, zp, -128, 127);
    const AffineToQValueIntParams<Q88Bridge> a2q =
        buildAffineToQValueIntParams<Q88Bridge>(scale, zp);

    const float src[] = {-2.0f, -0.5f, 0.0f, 0.25f, 1.75f};
    constexpr std::size_t n = sizeof(src) / sizeof(float);

    Q88Bridge qbuf[n];
    int8_t i8buf[n];
    Q88Bridge round_qbuf[n];
    float round_fbuf[n];

    floatToQValueBuffer<Q88Bridge>(src, qbuf, n);
    qValueToAffineIntBuffer<Q88Bridge, int8_t>(qbuf, i8buf, n, q2a);
    affineToQValueIntBuffer<Q88Bridge, int8_t>(i8buf, round_qbuf, n, a2q);
    qValueToFloatBuffer<Q88Bridge>(round_qbuf, round_fbuf, n);

    const float qlsb = 1.0f / static_cast<float>(1 << Q88Bridge::NumberOfFractionalBits);
    for (std::size_t i = 0; i < n; ++i)
    {
        BOOST_TEST(std::abs(round_fbuf[i] - src[i]) < scale + qlsb);
    }
}

#if TINYMIND_ENABLE_FP16

using tinymind::fp16_t;
using tinymind::bf16_t;
using tinymind::floatToFp16;
using tinymind::fp16ToFloat;
using tinymind::floatToBf16;
using tinymind::bf16ToFloat;
using tinymind::fp16ToAffineI8;
using tinymind::affineI8ToFp16;
using tinymind::bf16ToAffineI8;
using tinymind::affineI8ToBf16;

BOOST_AUTO_TEST_CASE(fp16_round_trip_normals)
{
    const float xs[] = {0.0f, 1.0f, -1.0f, 0.5f, -0.5f,
                        1.234f, -42.0f, 1024.0f, -7.5f};
    for (float x : xs)
    {
        const fp16_t h = floatToFp16(x);
        const float r = fp16ToFloat(h);
        // fp16 normal: 11-bit mantissa precision -> relative error <= 2^-10.
        const float tol = 1e-3f * (1.0f + std::abs(x));
        BOOST_TEST(std::abs(r - x) < tol);
    }
}

BOOST_AUTO_TEST_CASE(fp16_zero_inf_nan)
{
    BOOST_TEST(fp16ToFloat(floatToFp16(0.0f)) == 0.0f);
    BOOST_TEST(fp16ToFloat(floatToFp16(-0.0f)) == 0.0f);

    const fp16_t pinf = floatToFp16(1.0e30f);  // overflow
    BOOST_TEST(std::isinf(fp16ToFloat(pinf)));
    BOOST_TEST(fp16ToFloat(pinf) > 0.0f);

    const fp16_t ninf = floatToFp16(-1.0e30f);
    BOOST_TEST(std::isinf(fp16ToFloat(ninf)));
    BOOST_TEST(fp16ToFloat(ninf) < 0.0f);
}

BOOST_AUTO_TEST_CASE(bf16_round_trip)
{
    const float xs[] = {0.0f, 1.0f, -1.0f, 1024.0f, -42.0f, 1.234f, 1e-20f};
    for (float x : xs)
    {
        const bf16_t b = floatToBf16(x);
        const float r = bf16ToFloat(b);
        // bf16: 8-bit mantissa precision -> relative error <= 2^-7.
        const float tol = 8e-3f * (1.0f + std::abs(x));
        BOOST_TEST(std::abs(r - x) < tol);
    }
}

BOOST_AUTO_TEST_CASE(bf16_preserves_fp32_exponent_range)
{
    // bf16 shares fp32's exponent field, so very large and very small
    // values that fp16 would overflow / underflow stay representable.
    const float big = 1.0e30f;
    const float small = 1.0e-30f;
    BOOST_TEST(std::isfinite(bf16ToFloat(floatToBf16(big))));
    BOOST_TEST(bf16ToFloat(floatToBf16(small)) > 0.0f);
}

BOOST_AUTO_TEST_CASE(bridge_fp16_to_int8_affine_round_trip)
{
    const float scale = 0.05f;
    const int32_t zp = 0;
    const float xs[] = {-5.0f, -1.0f, 0.0f, 1.0f, 5.0f};
    for (float x : xs)
    {
        const fp16_t h = floatToFp16(x);
        const int8_t q = fp16ToAffineI8(h, scale, zp, -128, 127);
        const fp16_t back = affineI8ToFp16(q, scale, zp);
        const float r = fp16ToFloat(back);
        BOOST_TEST(std::abs(r - x) < scale + 1e-2f);
    }
}

BOOST_AUTO_TEST_CASE(bridge_bf16_to_int8_affine_round_trip)
{
    const float scale = 0.05f;
    const int32_t zp = 0;
    const float xs[] = {-5.0f, -1.0f, 0.0f, 1.0f, 5.0f};
    for (float x : xs)
    {
        const bf16_t b = floatToBf16(x);
        const int8_t q = bf16ToAffineI8(b, scale, zp, -128, 127);
        const bf16_t back = affineI8ToBf16(q, scale, zp);
        const float r = bf16ToFloat(back);
        BOOST_TEST(std::abs(r - x) < scale + 5e-2f);
    }
}

BOOST_AUTO_TEST_CASE(fp16_subnormals_round_trip)
{
    // Smallest fp16 normal is 2^-14 (~6.10e-5). Values below that land in
    // the subnormal range down to 2^-24 (~5.96e-8): exercises floatToFp16's
    // subnormal branch (implicit-1 shift + round) and fp16ToFloat's
    // renormalize loop.
    const float xs[] = {6.0e-5f, 3.0e-5f, 1.0e-5f, 5.0e-6f, 1.0e-6f,
                        1.0e-7f, -3.0e-5f, -1.0e-6f};
    for (float x : xs)
    {
        const fp16_t h = floatToFp16(x);
        const float r = fp16ToFloat(h);
        // Subnormal step is 2^-24; allow one step of absolute error.
        BOOST_TEST(std::abs(r - x) <= 6.0e-8f + 1e-9f);
        BOOST_TEST((r > 0.0f) == (x > 0.0f));
    }
}

BOOST_AUTO_TEST_CASE(fp16_underflow_to_zero)
{
    // Magnitude below half the smallest subnormal (2^-25) rounds to a
    // signed zero: exercises the new_exp < -10 early return.
    BOOST_TEST(fp16ToFloat(floatToFp16(1.0e-10f)) == 0.0f);
    BOOST_TEST(fp16ToFloat(floatToFp16(-1.0e-10f)) == 0.0f);
}

BOOST_AUTO_TEST_CASE(fp16_nan_input_preserved)
{
    // exp_f == 0xFF with non-zero mantissa: NaN in, NaN out (sets the
    // fp16 quiet-NaN mantissa bit, decoded back through the exp==0x1F path).
    BOOST_TEST(std::isnan(fp16ToFloat(floatToFp16(NAN))));
}

BOOST_AUTO_TEST_CASE(fp16_true_infinity_input)
{
    // exp_f == 0xFF with zero mantissa (genuine Inf input, distinct from
    // the finite-overflow path the existing test covers).
    const fp16_t pinf = floatToFp16(INFINITY);
    const fp16_t ninf = floatToFp16(-INFINITY);
    BOOST_TEST(std::isinf(fp16ToFloat(pinf)));
    BOOST_TEST(fp16ToFloat(pinf) > 0.0f);
    BOOST_TEST(std::isinf(fp16ToFloat(ninf)));
    BOOST_TEST(fp16ToFloat(ninf) < 0.0f);
}

BOOST_AUTO_TEST_CASE(fp16_rounding_carries_into_exponent)
{
    // 65535.0 sits just above the largest finite fp16 (65504): rounding the
    // mantissa carries past 0x3FF, bumps the exponent to 0x1F, and snaps to
    // Inf -- exercises the mantissa-overflow / exponent-bump branch.
    BOOST_TEST(std::isinf(fp16ToFloat(floatToFp16(65535.0f))));

    // A dense normal-range sweep also walks the ties-to-even carry path that
    // bumps the mantissa without overflowing the exponent.
    for (int i = 1; i < 4000; ++i)
    {
        const float x = static_cast<float>(i) * 0.017f;
        const float r = fp16ToFloat(floatToFp16(x));
        BOOST_TEST(std::abs(r - x) < 1e-2f * (1.0f + std::abs(x)));
    }
}

BOOST_AUTO_TEST_CASE(bf16_nan_and_inf_preserved)
{
    // exp_field == 0xFF, mantissa != 0: NaN preservation branch.
    BOOST_TEST(std::isnan(bf16ToFloat(floatToBf16(NAN))));
    // Genuine Inf flows through the round-to-nearest path unchanged.
    BOOST_TEST(std::isinf(bf16ToFloat(floatToBf16(INFINITY))));
    BOOST_TEST(bf16ToFloat(floatToBf16(INFINITY)) > 0.0f);
    BOOST_TEST(bf16ToFloat(floatToBf16(-INFINITY)) < 0.0f);
}

BOOST_AUTO_TEST_CASE(fp16_bf16_buffer_round_trip)
{
    const float src[] = {0.0f, 1.0f, -2.5f, 42.0f, -0.125f, 1024.0f};
    const std::size_t n = sizeof(src) / sizeof(src[0]);

    fp16_t hbuf[n];
    float hback[n];
    tinymind::floatToFp16Buffer(src, hbuf, n);
    tinymind::fp16ToFloatBuffer(hbuf, hback, n);

    bf16_t bbuf[n];
    float bback[n];
    tinymind::floatToBf16Buffer(src, bbuf, n);
    tinymind::bf16ToFloatBuffer(bbuf, bback, n);

    for (std::size_t i = 0; i < n; ++i)
    {
        const float tol = 1.0f + std::abs(src[i]);
        BOOST_TEST(std::abs(hback[i] - src[i]) < 1e-2f * tol);
        BOOST_TEST(std::abs(bback[i] - src[i]) < 1e-1f * tol);
    }
}

#endif // TINYMIND_ENABLE_FP16

#endif // TINYMIND_ENABLE_FLOAT

// ---------------------------------------------------------------------------
// Requantizer::applyOneRounding and the split dense loops.
//
// With TINYMIND_SPLIT_REQUANTIZER_FORMS (on in this suite's Makefile, and by
// default on Thumb-1), QDense and the single-pixel pointwise layers run a
// copy of their output loop that calls applyOneRounding() when every
// requantizer allows it, and the general loop otherwise. Both must give
// apply()'s result exactly.
// ---------------------------------------------------------------------------

#if !TINYMIND_SPLIT_REQUANTIZER_FORMS
#error "the quantization suite builds with TINYMIND_SPLIT_REQUANTIZER_FORMS=1 (see its Makefile)"
#endif

namespace
{
    struct SplitFormRng
    {
        uint32_t state;

        uint32_t next()
        {
            state = state * 1664525u + 1013904223u;
            return state;
        }

        int32_t range(int32_t lo, int32_t hi)
        {
            const int64_t span = static_cast<int64_t>(hi) - static_cast<int64_t>(lo) + 1;
            if (span > static_cast<int64_t>(UINT32_MAX))
            {
                return static_cast<int32_t>(next());
            }
            return static_cast<int32_t>(static_cast<int64_t>(lo) +
                static_cast<int64_t>(next() % static_cast<uint32_t>(span)));
        }
    };

    template<typename T>
    void applyOneRoundingMatchesApply(uint32_t seed)
    {
        SplitFormRng rng = {seed};
        const int32_t lo = static_cast<int32_t>(std::numeric_limits<T>::min());
        const int32_t hi = static_cast<int32_t>(std::numeric_limits<T>::max());
        static const int32_t edges[] = {INT32_MIN, INT32_MIN + 1, -1, 0, 1, INT32_MAX - 1, INT32_MAX};
        std::size_t mismatches = 0;
        for (int set = 0; set < 400; ++set)
        {
            Requantizer<int32_t, T> rq;
            rq.multiplier = static_cast<int32_t>(rng.next() >> 1);
            rq.shift = rng.range(2, 31);
            rq.zero_point = static_cast<T>(rng.range(lo, hi));
            const int32_t a = rng.range(lo, hi);
            const int32_t b = rng.range(lo, hi);
            rq.qmin = static_cast<T>((a < b) ? a : b);
            rq.qmax = static_cast<T>((a < b) ? b : a);
            BOOST_TEST(rq.oneRounding());
            for (int k = 0; k < 64; ++k)
            {
                const int32_t acc = (k < 7) ? edges[k] : static_cast<int32_t>(rng.next());
                if (tinymind::detail::RequantizerInRange::applyOneRounding(rq, acc) != rq.apply(acc))
                {
                    ++mismatches;
                }
            }
        }
        BOOST_TEST(mismatches == 0u);

        // The forms apply() sends down its saturating path.
        Requantizer<int32_t, T> rq;
        rq.multiplier = 1 << 30;
        rq.shift = 1;
        BOOST_TEST(!rq.oneRounding());
        rq.shift = -3;
        BOOST_TEST(!rq.oneRounding());
        rq.shift = 7;
        rq.multiplier = -5;
        BOOST_TEST(!rq.oneRounding());
    }
}

BOOST_AUTO_TEST_CASE(requantizer_apply_one_rounding_matches_apply)
{
    applyOneRoundingMatchesApply<int8_t>(11u);
    applyOneRoundingMatchesApply<uint8_t>(12u);
    applyOneRoundingMatchesApply<int16_t>(13u);
    applyOneRoundingMatchesApply<int32_t>(14u);
    applyOneRoundingMatchesApply<uint16_t>(15u);
}

namespace
{
    constexpr std::size_t kSplitIn = 16;
    constexpr std::size_t kSplitOut = 8;

    struct SplitDenseCase
    {
        int8_t weights[kSplitOut * kSplitIn];
        int32_t biases[kSplitOut];
        int8_t input[kSplitIn];
        int8_t zeroPoint;

        explicit SplitDenseCase(uint32_t seed)
        {
            SplitFormRng rng = {seed};
            for (std::size_t i = 0; i < kSplitOut * kSplitIn; ++i)
            {
                weights[i] = static_cast<int8_t>(rng.range(-127, 127));
            }
            for (std::size_t f = 0; f < kSplitOut; ++f)
            {
                biases[f] = rng.range(-5000, 5000);
            }
            for (std::size_t i = 0; i < kSplitIn; ++i)
            {
                input[i] = static_cast<int8_t>(rng.range(-128, 127));
            }
            zeroPoint = static_cast<int8_t>(rng.range(-20, 20));
        }

        // The dot product and requantizer written out, per filter.
        int8_t reference(std::size_t f, const Requantizer<int32_t, int8_t>& rq) const
        {
            int32_t acc = biases[f];
            for (std::size_t i = 0; i < kSplitIn; ++i)
            {
                acc += static_cast<int32_t>(weights[f * kSplitIn + i]) *
                       (static_cast<int32_t>(input[i]) - static_cast<int32_t>(zeroPoint));
            }
            return rq.apply(acc);
        }
    };

    Requantizer<int32_t, int8_t> splitRequantizer(int32_t multiplier, int32_t shift)
    {
        Requantizer<int32_t, int8_t> rq;
        rq.multiplier = multiplier;
        rq.shift = shift;
        rq.zero_point = 3;
        rq.qmin = -128;
        rq.qmax = 127;
        return rq;
    }
}

BOOST_AUTO_TEST_CASE(dense_layers_split_requantizer_forms_match_reference)
{
    // A one-rounding requantizer (the split loop) and two that apply() sends
    // down its saturating path (the general loop).
    const Requantizer<int32_t, int8_t> forms[] = {
        splitRequantizer(1518500250, 9),
        splitRequantizer(1518500250, 1),
        splitRequantizer(1073741824, -2),
    };
    const SplitDenseCase c(77u);
    for (std::size_t k = 0; k < 3; ++k)
    {
        QDense<int8_t, int8_t, int32_t, int8_t, kSplitIn, kSplitOut> dense;
        dense.weights = c.weights;
        dense.biases = c.biases;
        dense.input_zero_point = c.zeroPoint;
        dense.requantizer = forms[k];
        int8_t out[kSplitOut];
        dense.forward(c.input, out);

        QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, 1, 1, kSplitIn, kSplitOut> pointwise;
        pointwise.weights = c.weights;
        pointwise.biases = c.biases;
        pointwise.input_zero_point = c.zeroPoint;
        pointwise.requantizer = forms[k];
        int8_t outPointwise[kSplitOut];
        pointwise.forward(c.input, outPointwise);

        for (std::size_t f = 0; f < kSplitOut; ++f)
        {
            const int8_t want = c.reference(f, forms[k]);
            BOOST_TEST(static_cast<int>(out[f]) == static_cast<int>(want));
            BOOST_TEST(static_cast<int>(outPointwise[f]) == static_cast<int>(want));
        }
    }

    // Per channel: every filter one-rounding (the split loop), then one
    // filter that is not, which sends the whole layer to the general loop.
    Requantizer<int32_t, int8_t> rqs[kSplitOut];
    for (std::size_t f = 0; f < kSplitOut; ++f)
    {
        rqs[f] = splitRequantizer(1100000000 + static_cast<int32_t>(f) * 100000000, 8 + static_cast<int32_t>(f % 3));
    }
    for (int mixed = 0; mixed < 2; ++mixed)
    {
        if (mixed != 0)
        {
            rqs[5] = splitRequantizer(1518500250, 1);
        }
        QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, kSplitIn, kSplitOut> perChannel;
        perChannel.weights = c.weights;
        perChannel.biases = c.biases;
        perChannel.input_zero_point = c.zeroPoint;
        perChannel.requantizers = rqs;
        int8_t out[kSplitOut];
        perChannel.forward(c.input, out);
        for (std::size_t f = 0; f < kSplitOut; ++f)
        {
            BOOST_TEST(static_cast<int>(out[f]) == static_cast<int>(c.reference(f, rqs[f])));
        }
    }
}

// ---------------------------------------------------------------------------
// QAdd fast path: bit-exact against the reference arithmetic.
//
// QAdd::forward takes a one-rounding form of each input's rescaling, and the
// FastRequantizer for the output, whenever the parameters allow it. This
// compares every (a, b) pair of the storage type against the TFLite reference
// written out with multiplyByQuantizedMultiplier and Requantizer::apply, over
// random parameter sets that fall on both sides of the fast forms' domain.
// ---------------------------------------------------------------------------

namespace
{
    struct QAddCaseRng
    {
        uint32_t state;

        uint32_t next()
        {
            state = state * 1664525u + 1013904223u;
            return state;
        }

        int32_t range(int32_t lo, int32_t hi)
        {
            return lo + static_cast<int32_t>(next() % static_cast<uint32_t>(hi - lo + 1));
        }
    };

    template<typename T>
    int32_t qaddReference(const QAdd<T, T, T, 1>& p, int32_t a, int32_t b)
    {
        const int32_t shifted_a = (a - static_cast<int32_t>(p.input_a_zero_point)) *
                                  (static_cast<int32_t>(1) << p.left_shift);
        const int32_t shifted_b = (b - static_cast<int32_t>(p.input_b_zero_point)) *
                                  (static_cast<int32_t>(1) << p.left_shift);
        const int32_t sum =
            tinymind::multiplyByQuantizedMultiplier(shifted_a, p.input_a_multiplier, p.input_a_shift) +
            tinymind::multiplyByQuantizedMultiplier(shifted_b, p.input_b_multiplier, p.input_b_shift);
        return static_cast<int32_t>(p.output_requantizer.apply(sum));
    }

    int32_t qaddRandomMultiplier(QAddCaseRng& rng)
    {
        static const int32_t edges[] = {0, 1, 1 << 30, 0x7FFFFFFF, 0x40000001, -1};
        const uint32_t pick = rng.next() % 8u;
        if (pick < 6u)
        {
            return edges[pick];
        }
        return static_cast<int32_t>(rng.next() >> 1);
    }

    // Returns the number of parameter sets whose inputs took the fast form.
    template<typename T>
    int qaddFastPathMatchesReference(uint32_t seed, int sets)
    {
        constexpr std::size_t Values = 256;
        constexpr std::size_t Pairs = Values * Values;
        typedef tinymind::detail::StorageRange<T> Range;
        static T a[Pairs];
        static T b[Pairs];
        static T y[Pairs];
        for (std::size_t i = 0; i < Pairs; ++i)
        {
            a[i] = static_cast<T>(Range::min + static_cast<int32_t>(i / Values));
            b[i] = static_cast<T>(Range::min + static_cast<int32_t>(i % Values));
        }

        // 22 is the largest left shift at which the reference itself cannot
        // overflow int32 (255 << 22 < 2^30, so the sum stays below 2^31).
        static const int32_t leftShifts[] = {0, 1, 7, 15, 20, 21, 22};
        static const int32_t gridShifts[] = {0, 1, 2, 30, 31};
        static const int32_t gridMultipliers[] = {1 << 30, 3 << 29, 0x40000001, 0x7FFFFFFF};
        const int GridSets = 7 * 5 * 4;
        QAddCaseRng rng = {seed};
        int fast = 0;
        for (int set = 0; set < sets; ++set)
        {
            QAdd<T, T, T, Pairs> add;
            add.input_a_zero_point = static_cast<T>(rng.range(Range::min, Range::max));
            add.input_b_zero_point = static_cast<T>(rng.range(Range::min, Range::max));
            add.left_shift = leftShifts[rng.next() % 7u];
            add.input_a_multiplier = qaddRandomMultiplier(rng);
            add.input_b_multiplier = qaddRandomMultiplier(rng);
            // Mostly in [0, 31]; sometimes negative, which the fast form refuses.
            add.input_a_shift = rng.range(-2, 31);
            add.input_b_shift = (set % 4 == 0) ? 0 : rng.range(-2, 31);
            if (set < GridSets)
            {
                // A deterministic grid first: rounding ties (the product's
                // low bits exactly half an output step) need multipliers
                // with few low set bits, which random ones rarely give.
                add.left_shift = leftShifts[set % 7];
                add.input_a_shift = gridShifts[(set / 7) % 5];
                add.input_a_multiplier = gridMultipliers[(set / 35) % 4];
            }
            add.output_requantizer.multiplier = qaddRandomMultiplier(rng);
            add.output_requantizer.shift = rng.range(-4, 31);
            add.output_requantizer.zero_point = static_cast<T>(rng.range(Range::min, Range::max));
            const bool narrow = (rng.next() % 4u) == 0u;
            add.output_requantizer.qmin = static_cast<T>(narrow ? Range::min + 10 : Range::min);
            add.output_requantizer.qmax = static_cast<T>(narrow ? Range::max - 10 : Range::max);

            tinymind::detail::FastAddInput<T> fa;
            tinymind::detail::FastAddInput<T> fb;
            if (fa.init(add.input_a_zero_point, add.left_shift, add.input_a_multiplier, add.input_a_shift) &&
                fb.init(add.input_b_zero_point, add.left_shift, add.input_b_multiplier, add.input_b_shift))
            {
                ++fast;
            }

            QAdd<T, T, T, 1> one;
            one.input_a_zero_point = add.input_a_zero_point;
            one.input_b_zero_point = add.input_b_zero_point;
            one.left_shift = add.left_shift;
            one.input_a_multiplier = add.input_a_multiplier;
            one.input_a_shift = add.input_a_shift;
            one.input_b_multiplier = add.input_b_multiplier;
            one.input_b_shift = add.input_b_shift;
            one.output_requantizer = add.output_requantizer;

            add.forward(a, b, y);
            std::size_t mismatches = 0;
            for (std::size_t i = 0; i < Pairs; ++i)
            {
                if (static_cast<int32_t>(y[i]) != qaddReference(one, a[i], b[i]))
                {
                    ++mismatches;
                }
            }
            BOOST_TEST(mismatches == 0u, "set " << set << " seed " << seed);
        }
        return fast;
    }
}

BOOST_AUTO_TEST_CASE(qadd_fast_path_bit_exact_int8)
{
    const int sets = 280;
    const int fast = qaddFastPathMatchesReference<int8_t>(0x51ED2701u, sets);
    // Both sides of the fast forms' domain must be exercised.
    BOOST_TEST(fast > sets / 4);
    BOOST_TEST(fast < sets);
}

BOOST_AUTO_TEST_CASE(qadd_fast_path_domain_boundary)
{
    // The fast form needs |q - zp| << (left_shift + 1) <= 2^30 for every q.
    tinymind::detail::FastAddInput<int8_t> s8;
    BOOST_TEST(s8.init(0, 22, 1 << 30, 1));      // span 128 == 2^(29 - 22)
    BOOST_TEST(!s8.init(1, 22, 1 << 30, 1));     // span 129
    BOOST_TEST(s8.init(-128, 21, 1 << 30, 1));   // span 255 <= 256
    BOOST_TEST(!s8.init(-128, 22, 1 << 30, 1));
    tinymind::detail::FastAddInput<uint8_t> u8;
    BOOST_TEST(u8.init(0, 21, 1 << 30, 1));      // span 255 <= 256
    BOOST_TEST(!u8.init(0, 22, 1 << 30, 1));
    BOOST_TEST(u8.init(128, 22, 1 << 30, 1));    // span 128
    // Multiplier and shift limits.
    BOOST_TEST(!s8.init(0, 20, -1, 1));
    BOOST_TEST(!s8.init(0, 20, 1 << 30, -1));
    BOOST_TEST(!s8.init(0, 20, 1 << 30, 32));
    BOOST_TEST(s8.init(0, 20, 0x7FFFFFFF, 31));
    BOOST_TEST(s8.init(0, 20, 0, 0));
}

BOOST_AUTO_TEST_CASE(qadd_fast_path_bit_exact_uint8)
{
    const int sets = 200;
    const int fast = qaddFastPathMatchesReference<uint8_t>(0x0BADC0DEu, sets);
    BOOST_TEST(fast > sets / 4);
    BOOST_TEST(fast < sets);
}

// ---------------------------------------------------------------------------
// Phase 10: composition ops (QAdd, QMul, QConcat2_2D, QPad2D) + per-channel
// QConv2D / QPointwiseConv2D.
//
// Parity against a float reference: quantize inputs, run the int8 op, then
// dequantize the output and compare against the same op done in float.
// Tolerances reflect the destination quant step plus one bit of slack.
// ---------------------------------------------------------------------------

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

BOOST_AUTO_TEST_CASE(qadd_parity_with_float_reference)
{
    const float scale_a = 0.05f;
    const int32_t zp_a = -5;
    const float scale_b = 0.07f;
    const int32_t zp_b = 10;
    const float scale_y = 0.10f;
    const int32_t zp_y = 0;

    const float a_vals[] = {-1.5f, 0.0f, 1.0f, 2.5f, -2.0f};
    const float b_vals[] = {0.5f, -0.25f, 1.5f, -1.0f, 2.0f};
    constexpr std::size_t N = sizeof(a_vals) / sizeof(float);

    int8_t qa[N], qb[N], qy[N];
    quantizeBuffer<int8_t>(a_vals, qa, N, scale_a, zp_a, -128, 127);
    quantizeBuffer<int8_t>(b_vals, qb, N, scale_b, zp_b, -128, 127);

    QAddParams p = buildQAddParams(scale_a, scale_b, scale_y);
    QAdd<int8_t, int8_t, int8_t, N> add;
    add.input_a_zero_point = static_cast<int8_t>(zp_a);
    add.input_b_zero_point = static_cast<int8_t>(zp_b);
    add.left_shift = p.left_shift;
    add.input_a_multiplier = p.input_a_multiplier;
    add.input_a_shift = p.input_a_shift;
    add.input_b_multiplier = p.input_b_multiplier;
    add.input_b_shift = p.input_b_shift;
    add.output_requantizer.multiplier = p.output_multiplier;
    add.output_requantizer.shift = p.output_shift;
    add.output_requantizer.zero_point = static_cast<int8_t>(zp_y);
    add.output_requantizer.qmin = -128;
    add.output_requantizer.qmax = 127;

    add.forward(qa, qb, qy);

    for (std::size_t i = 0; i < N; ++i)
    {
        const float deq = dequantize<int8_t>(qy[i], scale_y, zp_y);
        const float ref = a_vals[i] + b_vals[i];
        BOOST_TEST(std::abs(deq - ref) < scale_y + 1e-3f);
    }
}

BOOST_AUTO_TEST_CASE(qadd_saturation)
{
    // Inputs designed to drive the output above qmax.
    const float scale = 0.5f;
    QAddParams p = buildQAddParams(scale, scale, scale);

    QAdd<int8_t, int8_t, int8_t, 1> add;
    add.input_a_zero_point = 0;
    add.input_b_zero_point = 0;
    add.left_shift = p.left_shift;
    add.input_a_multiplier = p.input_a_multiplier;
    add.input_a_shift = p.input_a_shift;
    add.input_b_multiplier = p.input_b_multiplier;
    add.input_b_shift = p.input_b_shift;
    add.output_requantizer.multiplier = p.output_multiplier;
    add.output_requantizer.shift = p.output_shift;
    add.output_requantizer.zero_point = 0;
    add.output_requantizer.qmin = -128;
    add.output_requantizer.qmax = 127;

    int8_t a = 100, b = 100, y = 0;
    add.forward(&a, &b, &y);
    BOOST_TEST(y == 127);

    int8_t na = -100, nb = -100, ny = 0;
    add.forward(&na, &nb, &ny);
    BOOST_TEST(ny == -128);
}

BOOST_AUTO_TEST_CASE(qmul_parity_with_float_reference)
{
    const float scale_a = 0.04f;
    const int32_t zp_a = 0;
    const float scale_b = 0.06f;
    const int32_t zp_b = -3;
    // scale_y picked so the worst-case product magnitude (max|a|*max|b| = 3.0)
    // stays within int8 range without saturation.
    const float scale_y = 0.05f;
    const int32_t zp_y = 5;

    const float a_vals[] = {0.5f, -0.75f, 1.0f, -1.5f, 0.25f};
    const float b_vals[] = {1.0f, 0.5f, -0.5f, -2.0f, 0.75f};
    constexpr std::size_t N = sizeof(a_vals) / sizeof(float);

    int8_t qa[N], qb[N], qy[N];
    quantizeBuffer<int8_t>(a_vals, qa, N, scale_a, zp_a, -128, 127);
    quantizeBuffer<int8_t>(b_vals, qb, N, scale_b, zp_b, -128, 127);

    QMul<int8_t, int8_t, int8_t, N> mul;
    mul.input_a_zero_point = static_cast<int8_t>(zp_a);
    mul.input_b_zero_point = static_cast<int8_t>(zp_b);
    mul.requantizer = buildQMulRequantizer<int8_t>(scale_a, scale_b, scale_y,
                                                   zp_y, -128, 127);
    mul.forward(qa, qb, qy);

    for (std::size_t i = 0; i < N; ++i)
    {
        const float deq = dequantize<int8_t>(qy[i], scale_y, zp_y);
        const float ref = a_vals[i] * b_vals[i];
        // Multiplication compounds the LSB error of both inputs; tolerance
        // is two output-quant steps plus a small float slack.
        BOOST_TEST(std::abs(deq - ref) < 2.0f * scale_y + 1e-2f);
    }
}

BOOST_AUTO_TEST_CASE(qconcat_2d_parity_with_float_reference)
{
    constexpr std::size_t H = 2;
    constexpr std::size_t W = 2;
    constexpr std::size_t CA = 2;
    constexpr std::size_t CB = 3;
    constexpr std::size_t N_A = H * W * CA;
    constexpr std::size_t N_B = H * W * CB;
    constexpr std::size_t N_OUT = H * W * (CA + CB);

    const float scale_a = 0.03f;
    const int32_t zp_a = -10;
    const float scale_b = 0.05f;
    const int32_t zp_b = 5;
    const float scale_y = 0.05f;
    const int32_t zp_y = 0;

    float a_f[N_A], b_f[N_B];
    for (std::size_t i = 0; i < N_A; ++i) a_f[i] = -1.0f + 0.25f * static_cast<float>(i);
    for (std::size_t i = 0; i < N_B; ++i) b_f[i] = 0.5f - 0.2f * static_cast<float>(i);

    int8_t qa[N_A], qb[N_B], qy[N_OUT];
    quantizeBuffer<int8_t>(a_f, qa, N_A, scale_a, zp_a, -128, 127);
    quantizeBuffer<int8_t>(b_f, qb, N_B, scale_b, zp_b, -128, 127);

    QConcat2_2D<int8_t, int8_t, int8_t, H, W, CA, CB> concat;
    concat.input_a_zero_point = static_cast<int8_t>(zp_a);
    concat.input_b_zero_point = static_cast<int8_t>(zp_b);
    concat.requantizer_a = buildRescaler<int8_t>(scale_a, scale_y, zp_y, -128, 127);
    concat.requantizer_b = buildRescaler<int8_t>(scale_b, scale_y, zp_y, -128, 127);
    concat.forward(qa, qb, qy);

    for (std::size_t h = 0; h < H; ++h)
    {
        for (std::size_t w = 0; w < W; ++w)
        {
            const std::size_t out_off = (h * W + w) * (CA + CB);
            const std::size_t a_off = (h * W + w) * CA;
            const std::size_t b_off = (h * W + w) * CB;
            for (std::size_t c = 0; c < CA; ++c)
            {
                const float deq = dequantize<int8_t>(qy[out_off + c], scale_y, zp_y);
                BOOST_TEST(std::abs(deq - a_f[a_off + c]) < scale_y + 1e-2f);
            }
            for (std::size_t c = 0; c < CB; ++c)
            {
                const float deq = dequantize<int8_t>(qy[out_off + CA + c], scale_y, zp_y);
                BOOST_TEST(std::abs(deq - b_f[b_off + c]) < scale_y + 1e-2f);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(qpad_2d_inserts_zero_point_border)
{
    constexpr std::size_t H_IN = 2;
    constexpr std::size_t W_IN = 2;
    constexpr std::size_t C = 2;
    constexpr std::size_t PT = 1, PB = 1, PL = 1, PR = 1;

    QPad2D<int8_t, H_IN, W_IN, C, PT, PB, PL, PR> pad;
    pad.pad_value = static_cast<int8_t>(-7);

    int8_t in[H_IN * W_IN * C];
    for (std::size_t i = 0; i < H_IN * W_IN * C; ++i) in[i] = static_cast<int8_t>(i + 1);

    int8_t out[decltype(pad)::OutputSize];
    pad.forward(in, out);

    // Top row, bottom row, left col, right col -> pad value.
    const std::size_t OH = pad.OutputHeight;
    const std::size_t OW = pad.OutputWidth;
    for (std::size_t oh = 0; oh < OH; ++oh)
    {
        for (std::size_t ow = 0; ow < OW; ++ow)
        {
            const bool inside = (oh >= PT) && (oh < PT + H_IN) &&
                                (ow >= PL) && (ow < PL + W_IN);
            for (std::size_t c = 0; c < C; ++c)
            {
                const int8_t v = out[(oh * OW + ow) * C + c];
                if (inside)
                {
                    const std::size_t ih = oh - PT;
                    const std::size_t iw = ow - PL;
                    BOOST_TEST(v == in[(ih * W_IN + iw) * C + c]);
                }
                else
                {
                    BOOST_TEST(v == static_cast<int8_t>(-7));
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(qconv2d_per_channel_parity_with_per_tensor)
{
    // Single-channel-scale calibration: per-channel should agree with
    // per-tensor when all weight scales are identical.
    constexpr std::size_t H = 4, W = 4, IC = 1, KH = 3, KW = 3, NF = 2;

    const float in_scale = 0.05f;
    const int32_t in_zp = -3;
    const float w_scale = 0.02f;
    const float out_scale = 0.10f;
    const int32_t out_zp = 0;

    int8_t input[H * W * IC];
    for (std::size_t i = 0; i < H * W * IC; ++i)
        input[i] = static_cast<int8_t>((i % 13) - 6);

    int8_t weights[NF * KH * KW * IC];
    for (std::size_t i = 0; i < NF * KH * KW * IC; ++i)
        weights[i] = static_cast<int8_t>((i % 7) - 3);

    int32_t biases[NF] = {0, 0};

    QConv2D<int8_t, int8_t, int32_t, int8_t, H, W, IC, KH, KW, 1, 1, NF> per_tensor;
    per_tensor.weights = weights;
    per_tensor.biases = biases;
    per_tensor.input_zero_point = static_cast<int8_t>(in_zp);
    per_tensor.requantizer = buildRequantizer<int8_t>(in_scale, w_scale, out_scale,
                                                      out_zp, -128, 127);

    QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, IC, KH, KW, 1, 1, NF>
        per_channel;
    Requantizer<int32_t, int8_t> rq[NF];
    for (std::size_t f = 0; f < NF; ++f)
    {
        rq[f] = buildRequantizer<int8_t>(in_scale, w_scale, out_scale,
                                         out_zp, -128, 127);
    }
    per_channel.weights = weights;
    per_channel.biases = biases;
    per_channel.input_zero_point = static_cast<int8_t>(in_zp);
    per_channel.requantizers = rq;

    int8_t out_pt[per_tensor.OutputSize];
    int8_t out_pc[per_channel.OutputSize];
    per_tensor.forward(input, out_pt);
    per_channel.forward(input, out_pc);

    for (std::size_t i = 0; i < per_tensor.OutputSize; ++i)
    {
        BOOST_TEST(out_pt[i] == out_pc[i]);
    }
}

BOOST_AUTO_TEST_CASE(qpointwise_per_channel_parity_with_per_tensor)
{
    constexpr std::size_t H = 3, W = 3, IC = 2, NF = 3;

    const float in_scale = 0.04f;
    const int32_t in_zp = 2;
    const float w_scale = 0.03f;
    const float out_scale = 0.08f;
    const int32_t out_zp = -1;

    int8_t input[H * W * IC];
    for (std::size_t i = 0; i < H * W * IC; ++i)
        input[i] = static_cast<int8_t>((i % 11) - 5);

    int8_t weights[NF * IC];
    for (std::size_t i = 0; i < NF * IC; ++i)
        weights[i] = static_cast<int8_t>((i % 5) - 2);

    int32_t biases[NF] = {0, 0, 0};

    QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, IC, NF> per_tensor;
    per_tensor.weights = weights;
    per_tensor.biases = biases;
    per_tensor.input_zero_point = static_cast<int8_t>(in_zp);
    per_tensor.requantizer = buildRequantizer<int8_t>(in_scale, w_scale, out_scale,
                                                      out_zp, -128, 127);

    QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, IC, NF>
        per_channel;
    Requantizer<int32_t, int8_t> rq[NF];
    for (std::size_t f = 0; f < NF; ++f)
    {
        rq[f] = buildRequantizer<int8_t>(in_scale, w_scale, out_scale,
                                         out_zp, -128, 127);
    }
    per_channel.weights = weights;
    per_channel.biases = biases;
    per_channel.input_zero_point = static_cast<int8_t>(in_zp);
    per_channel.requantizers = rq;

    int8_t out_pt[per_tensor.OutputSize];
    int8_t out_pc[per_channel.OutputSize];
    per_tensor.forward(input, out_pt);
    per_channel.forward(input, out_pc);

    for (std::size_t i = 0; i < per_tensor.OutputSize; ++i)
    {
        BOOST_TEST(out_pt[i] == out_pc[i]);
    }
}

BOOST_AUTO_TEST_CASE(qconv2d_per_channel_differs_when_scales_differ)
{
    // Force the two filters onto very different scales. Per-channel
    // result should diverge from the per-tensor approximation that
    // averages them.
    constexpr std::size_t H = 4, W = 4, IC = 1, KH = 3, KW = 3, NF = 2;

    const float in_scale = 0.05f;
    const int32_t in_zp = 0;
    const float w_scale_f0 = 0.01f;
    const float w_scale_f1 = 0.5f;
    const float out_scale = 0.20f;
    const int32_t out_zp = 0;

    int8_t input[H * W * IC];
    for (std::size_t i = 0; i < H * W * IC; ++i) input[i] = static_cast<int8_t>(50);

    int8_t weights[NF * KH * KW * IC];
    for (std::size_t i = 0; i < NF * KH * KW * IC; ++i)
        weights[i] = static_cast<int8_t>(10);
    int32_t biases[NF] = {0, 0};

    QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, IC, KH, KW, 1, 1, NF>
        per_channel;
    Requantizer<int32_t, int8_t> rq[NF];
    rq[0] = buildRequantizer<int8_t>(in_scale, w_scale_f0, out_scale,
                                     out_zp, -128, 127);
    rq[1] = buildRequantizer<int8_t>(in_scale, w_scale_f1, out_scale,
                                     out_zp, -128, 127);
    per_channel.weights = weights;
    per_channel.biases = biases;
    per_channel.input_zero_point = static_cast<int8_t>(in_zp);
    per_channel.requantizers = rq;

    int8_t out_pc[per_channel.OutputSize];
    per_channel.forward(input, out_pc);

    // Filter 0 (tiny weight scale) should be near zero in int8 land;
    // filter 1 (big weight scale) should saturate or land far from
    // zero. At minimum the two filters must produce different output.
    bool saw_different = false;
    for (std::size_t oh = 0; oh < per_channel.OutputHeight; ++oh)
    {
        for (std::size_t ow = 0; ow < per_channel.OutputWidth; ++ow)
        {
            const std::size_t off = (oh * per_channel.OutputWidth + ow) * NF;
            if (out_pc[off + 0] != out_pc[off + 1]) saw_different = true;
        }
    }
    BOOST_TEST(saw_different);
}

BOOST_AUTO_TEST_CASE(qadd_resnet_residual_shape_smoke)
{
    // Tiny ResNet-block-like fixture: conv -> add -> relu. Verifies
    // the pieces wire together; full per-channel parity is covered
    // above, so this is a smoke test for the data path.
    constexpr std::size_t H = 2, W = 2, C = 2, N = H * W * C;

    const float scale = 0.1f;
    const int32_t zp = 0;

    int8_t branch_x[N], branch_residual[N], sum[N];
    for (std::size_t i = 0; i < N; ++i)
    {
        branch_x[i]        = static_cast<int8_t>(i + 1);
        branch_residual[i] = static_cast<int8_t>(-static_cast<int>(i));
    }

    QAdd<int8_t, int8_t, int8_t, N> add;
    QAddParams p = buildQAddParams(scale, scale, scale);
    add.input_a_zero_point = static_cast<int8_t>(zp);
    add.input_b_zero_point = static_cast<int8_t>(zp);
    add.left_shift = p.left_shift;
    add.input_a_multiplier = p.input_a_multiplier;
    add.input_a_shift = p.input_a_shift;
    add.input_b_multiplier = p.input_b_multiplier;
    add.input_b_shift = p.input_b_shift;
    add.output_requantizer.multiplier = p.output_multiplier;
    add.output_requantizer.shift = p.output_shift;
    add.output_requantizer.zero_point = static_cast<int8_t>(zp);
    add.output_requantizer.qmin = -128;
    add.output_requantizer.qmax = 127;

    add.forward(branch_x, branch_residual, sum);
    qreluBuffer<int8_t>(sum, N, static_cast<int8_t>(zp));

    // All outputs must be >= zero_point after ReLU.
    for (std::size_t i = 0; i < N; ++i)
    {
        BOOST_TEST(sum[i] >= static_cast<int8_t>(zp));
    }
}

#endif // outer TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD (Phase 10 tests)

BOOST_AUTO_TEST_CASE(qinteger_sqrt_basic)
{
    BOOST_TEST(qIntegerSqrt64(0u) == 0u);
    BOOST_TEST(qIntegerSqrt64(1u) == 1u);
    BOOST_TEST(qIntegerSqrt64(4u) == 2u);
    BOOST_TEST(qIntegerSqrt64(16u) == 4u);
    BOOST_TEST(qIntegerSqrt64(100u) == 10u);
    // Non-square inputs floor.
    BOOST_TEST(qIntegerSqrt64(99u) == 9u);
    BOOST_TEST(qIntegerSqrt64(101u) == 10u);
    BOOST_TEST(qIntegerSqrt64(65025u) == 255u);
}

BOOST_AUTO_TEST_CASE(qinv_sqrt_q30_matches_float)
{
    // Spot-check qInvSqrtQ30 against the float reference 1/sqrt(x). The
    // representation is Q1.30 (so the int value = real / 2^30).
    const uint32_t inputs[] = {1u, 4u, 16u, 100u, 10000u, 65025u};
    for (uint32_t x : inputs)
    {
        const uint32_t q = qInvSqrtQ30(x);
        const double real = static_cast<double>(q) /
                            static_cast<double>(1u << 30);
        const double ref = 1.0 / std::sqrt(static_cast<double>(x));
        // 14 bits of sqrt precision through the Newton iteration, so
        // 0.1% relative error is comfortable for everything except x=1
        // where Q1.30 saturates.
        const double rel = std::fabs(real - ref) / ref;
        BOOST_TEST(rel < 0.01,
                   "x=" << x << " q=" << q << " real=" << real
                        << " ref=" << ref);
    }
}

BOOST_AUTO_TEST_CASE(qsoftmax_lut_index_basic)
{
    BOOST_TEST(tinymind::qSoftmaxLUTIndex(0, 0) == 255u);
    BOOST_TEST(tinymind::qSoftmaxLUTIndex(-128, 127) == 0u);
    BOOST_TEST(tinymind::qSoftmaxLUTIndex(127, 127) == 255u);
    // Defensive clamp: positive diff treated as zero.
    BOOST_TEST(tinymind::qSoftmaxLUTIndex(50, 10) == 255u);
}

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

BOOST_AUTO_TEST_CASE(fold_batch_norm_identity_bn_preserves_weights)
{
    // BN with gamma=1, beta=0, mean=0, variance=1, eps=0 is an identity.
    constexpr std::size_t NF = 2;
    constexpr std::size_t KH = 2, KW = 2, IC = 1;
    constexpr std::size_t WPF = KH * KW * IC;

    float weights[NF * WPF] = {
        0.1f, -0.2f, 0.3f, 0.4f,
        0.5f, -0.6f, 0.7f, -0.8f
    };
    float biases[NF] = {0.05f, -0.05f};
    float gamma[NF] = {1.0f, 1.0f};
    float beta[NF]  = {0.0f, 0.0f};
    float mean[NF]  = {0.0f, 0.0f};
    float var[NF]   = {1.0f, 1.0f};

    float fused_w[NF * WPF] = {0};
    float fused_b[NF] = {0};
    foldBatchNorm(weights, biases, gamma, beta, mean, var,
                  0.0f, NF, WPF, fused_w, fused_b);

    for (std::size_t i = 0; i < NF * WPF; ++i)
    {
        BOOST_TEST(std::fabs(fused_w[i] - weights[i]) < 1e-6f);
    }
    for (std::size_t f = 0; f < NF; ++f)
    {
        BOOST_TEST(std::fabs(fused_b[f] - biases[f]) < 1e-6f);
    }
}

BOOST_AUTO_TEST_CASE(fold_batch_norm_parity_vs_unfused_reference)
{
    // Build a non-trivial Conv2D + BN and verify that running fused
    // conv equals running separate conv -> BN within float tolerance.
    constexpr std::size_t NF = 2;
    constexpr std::size_t KH = 2, KW = 2, IC = 1;
    constexpr std::size_t WPF = KH * KW * IC;

    float weights[NF * WPF] = {
        0.5f, 0.25f, -0.125f, 0.75f,
        -0.5f, 1.0f, 0.5f, -0.25f
    };
    float biases[NF] = {0.1f, -0.2f};
    float gamma[NF] = {2.0f, 0.5f};
    float beta[NF]  = {0.1f, -0.1f};
    float mean[NF]  = {0.4f, -0.3f};
    float var[NF]   = {0.81f, 0.49f};
    const float eps = 1e-3f;

    float fused_w[NF * WPF] = {0};
    float fused_b[NF] = {0};
    foldBatchNorm(weights, biases, gamma, beta, mean, var,
                  eps, NF, WPF, fused_w, fused_b);

    // Input "image": a flat patch of size WPF (so the conv output is
    // a scalar per filter).
    float patch[WPF] = {0.3f, -0.1f, 0.7f, 0.2f};
    for (std::size_t f = 0; f < NF; ++f)
    {
        // Unfused path: conv -> BN.
        float conv_out = biases[f];
        for (std::size_t k = 0; k < WPF; ++k)
        {
            conv_out += weights[f * WPF + k] * patch[k];
        }
        const float bn_out = gamma[f] * (conv_out - mean[f]) /
            std::sqrt(var[f] + eps) + beta[f];

        // Fused path.
        float fused_out = fused_b[f];
        for (std::size_t k = 0; k < WPF; ++k)
        {
            fused_out += fused_w[f * WPF + k] * patch[k];
        }

        BOOST_TEST(std::fabs(fused_out - bn_out) < 1e-5f);
    }
}

BOOST_AUTO_TEST_CASE(qbatchnorm2d_parity_vs_float_reference)
{
    // Drive a small NHWC tensor through QBatchNorm2D and compare against
    // the float BN forward formula. Tolerance: max abs error <= 2 on the
    // int8 grid (TFLite reference accepts <= 1 ulp; allow 2 for the int
    // Q1.14 + mult-shift staircase).
    constexpr std::size_t H = 3, W = 3, C = 2;
    constexpr std::size_t N = H * W * C;

    const float input_scale = 0.1f;
    const int32_t input_zp = -10;
    const float output_scale = 0.2f;
    const int32_t output_zp = 5;

    float gamma[C] = {1.4f, 0.6f};
    float beta[C]  = {0.2f, -0.3f};
    float mean[C]  = {0.0f, 0.5f};
    float var[C]   = {0.25f, 0.81f};
    const float eps = 1e-3f;

    QBatchNormChannelParams params[C];
    buildQBatchNormChannelParams(gamma, beta, mean, var, eps,
                                 input_scale, output_scale, C, params);

    int8_t input[N];
    for (std::size_t i = 0; i < N; ++i)
    {
        const int32_t v = static_cast<int32_t>(i) - 12;
        input[i] = static_cast<int8_t>(v);
    }

    QBatchNorm2D<int8_t, int8_t, H, W, C> bn;
    bn.params = params;
    bn.input_zero_point = static_cast<int8_t>(input_zp);
    bn.output_zero_point = static_cast<int8_t>(output_zp);
    bn.qmin = -128;
    bn.qmax = 127;

    int8_t output[N];
    bn.forward(input, output);

    int max_err = 0;
    for (std::size_t h = 0; h < H; ++h)
    {
        for (std::size_t w = 0; w < W; ++w)
        {
            for (std::size_t c = 0; c < C; ++c)
            {
                const std::size_t off = (h * W + w) * C + c;
                const float x_real = input_scale *
                    static_cast<float>(static_cast<int32_t>(input[off]) -
                                       input_zp);
                const float sigma_eff = gamma[c] /
                    std::sqrt(var[c] + eps);
                const float y_real = sigma_eff * (x_real - mean[c]) + beta[c];
                const long expect = std::lround(
                    static_cast<double>(y_real) /
                    static_cast<double>(output_scale)) + output_zp;
                long expect_clamped = expect;
                if (expect_clamped < -128) expect_clamped = -128;
                if (expect_clamped >  127) expect_clamped =  127;
                const int diff = std::abs(static_cast<int>(output[off]) -
                                          static_cast<int>(expect_clamped));
                if (diff > max_err) max_err = diff;
            }
        }
    }
    BOOST_TEST(max_err <= 2);
}

BOOST_AUTO_TEST_CASE(qlayernorm_constant_row_emits_zero_plus_beta)
{
    // A constant row has zero variance; LayerNorm should emit beta (in
    // output domain) plus output_zero_point everywhere. eps_q==1 keeps
    // the inv-sqrt finite; the centered terms are exactly zero so the
    // gamma scaling drops out.
    constexpr std::size_t R = 1, F = 4;

    const float output_scale = 0.05f;
    int16_t gamma_int[F];
    float gamma_f[F] = {1.0f, 1.0f, 1.0f, 1.0f};
    quantizeLayerNormGamma(gamma_f, F, gamma_int);

    int32_t beta_int[F];
    float beta_f[F] = {0.1f, -0.05f, 0.2f, 0.0f};
    quantizeLayerNormBeta(beta_f, F, output_scale, beta_int);

    int32_t out_mult = 0;
    int32_t out_shift = 0;
    buildQLayerNormOutputParams(output_scale, out_mult, out_shift);

    QLayerNorm1D<int8_t, int8_t, R, F> ln;
    ln.gamma = gamma_int;
    ln.beta = beta_int;
    ln.epsilon_q = 1;
    ln.output_multiplier = out_mult;
    ln.output_shift = out_shift;
    ln.output_zero_point = 0;
    ln.qmin = -128;
    ln.qmax = 127;

    int8_t input[F]  = {7, 7, 7, 7};
    int8_t output[F] = {0, 0, 0, 0};
    ln.forward(input, output);

    for (std::size_t i = 0; i < F; ++i)
    {
        BOOST_TEST(static_cast<int>(output[i]) == static_cast<int>(beta_int[i]));
    }
}

BOOST_AUTO_TEST_CASE(qlayernorm_parity_vs_float_reference)
{
    // Drive a single-row LayerNorm and check that the int8 output is
    // within a few ulps of the rounded float reference. eps quantized
    // to var_q domain is small (rounds to 1 here); both gamma and beta
    // are non-trivial.
    constexpr std::size_t R = 1, F = 8;

    const float input_scale = 0.1f;
    const float output_scale = 0.05f;
    const int32_t output_zp = 0;

    float gamma_f[F] = {1.0f, 1.0f, 1.0f, 1.0f,
                        1.0f, 1.0f, 1.0f, 1.0f};
    float beta_f[F]  = {0.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 0.0f, 0.0f};

    int16_t gamma_int[F];
    int32_t beta_int[F];
    quantizeLayerNormGamma(gamma_f, F, gamma_int);
    quantizeLayerNormBeta(beta_f, F, output_scale, beta_int);

    int32_t out_mult = 0;
    int32_t out_shift = 0;
    buildQLayerNormOutputParams(output_scale, out_mult, out_shift);
    const int32_t eps_q = quantizeLayerNormEpsilon(1e-5f, input_scale);

    QLayerNorm1D<int8_t, int8_t, R, F> ln;
    ln.gamma = gamma_int;
    ln.beta = beta_int;
    ln.epsilon_q = eps_q;
    ln.output_multiplier = out_mult;
    ln.output_shift = out_shift;
    ln.output_zero_point = static_cast<int8_t>(output_zp);
    ln.qmin = -128;
    ln.qmax = 127;

    int8_t input[F]  = {-30, -10, 0, 10, 20, 30, 40, 50};
    int8_t output[F] = {0};
    ln.forward(input, output);

    // Float reference: mean, var, normalize, gamma, beta, requantize.
    float reals[F];
    for (std::size_t i = 0; i < F; ++i)
    {
        reals[i] = input_scale * static_cast<float>(input[i]);
    }
    float sum = 0;
    for (std::size_t i = 0; i < F; ++i) sum += reals[i];
    const float m = sum / static_cast<float>(F);
    float ss = 0;
    for (std::size_t i = 0; i < F; ++i)
    {
        const float d = reals[i] - m;
        ss += d * d;
    }
    const float vr = ss / static_cast<float>(F);
    const float invs = 1.0f / std::sqrt(vr + 1e-5f);

    int max_err = 0;
    for (std::size_t i = 0; i < F; ++i)
    {
        const float y_real = gamma_f[i] * (reals[i] - m) * invs + beta_f[i];
        long expect = std::lround(
            static_cast<double>(y_real) /
            static_cast<double>(output_scale)) + output_zp;
        if (expect < -128) expect = -128;
        if (expect >  127) expect =  127;
        const int diff = std::abs(static_cast<int>(output[i]) -
                                  static_cast<int>(expect));
        if (diff > max_err) max_err = diff;
    }
    // Phase 11 tolerance is "max abs error <= 1 on int8 grid" in spirit;
    // the integer rsqrt + per-element rescale stack can drift one ulp
    // further on small-magnitude features, so allow 3.
    BOOST_TEST(max_err <= 3);
}

BOOST_AUTO_TEST_CASE(qsoftmax_parity_vs_float_reference)
{
    // Build a calibrated exp LUT and compare integer softmax to the
    // float reference on a small row. Output uses the TFLite convention
    // (scale = 1/256, zero_point = -128).
    constexpr std::size_t R = 1, F = 6;
    const float input_scale = 0.1f;

    int32_t exp_lut[kQSoftmaxExpLUTSize];
    buildQSoftmaxExpLUT(input_scale, exp_lut);

    QSoftmax1D<int8_t, int8_t, R, F> sm;
    sm.exp_lut = exp_lut;
    sm.output_zero_point = -128;
    sm.qmin = -128;
    sm.qmax = 127;

    int8_t input[F]  = {-30, -10, 0, 5, 20, 40};
    int8_t output[F] = {0};
    sm.forward(input, output);

    // Float reference.
    double max_real = input_scale * static_cast<double>(input[0]);
    for (std::size_t i = 1; i < F; ++i)
    {
        const double v = input_scale * static_cast<double>(input[i]);
        if (v > max_real) max_real = v;
    }
    double sum = 0;
    double exps[F];
    for (std::size_t i = 0; i < F; ++i)
    {
        const double v = input_scale * static_cast<double>(input[i]);
        exps[i] = std::exp(v - max_real);
        sum += exps[i];
    }

    int max_err = 0;
    double prob_sum = 0;
    for (std::size_t i = 0; i < F; ++i)
    {
        const double prob = exps[i] / sum;
        prob_sum += prob;
        long expect = std::lround(prob * 256.0) - 128;
        if (expect < -128) expect = -128;
        if (expect >  127) expect =  127;
        const int diff = std::abs(static_cast<int>(output[i]) -
                                  static_cast<int>(expect));
        if (diff > max_err) max_err = diff;
    }
    BOOST_TEST(max_err <= 2);
    BOOST_TEST(std::fabs(prob_sum - 1.0) < 1e-9);
}

BOOST_AUTO_TEST_CASE(qsoftmax_dominant_class_saturates_high)
{
    // One element dwarfs the rest -> its probability rounds to 1.0;
    // q_out = 256 - 128 = 128, saturated to 127.
    constexpr std::size_t R = 1, F = 4;
    const float input_scale = 0.5f;

    int32_t exp_lut[kQSoftmaxExpLUTSize];
    buildQSoftmaxExpLUT(input_scale, exp_lut);

    QSoftmax1D<int8_t, int8_t, R, F> sm;
    sm.exp_lut = exp_lut;
    sm.output_zero_point = -128;
    sm.qmin = -128;
    sm.qmax = 127;

    int8_t input[F]  = {-127, -127, -127, 127};
    int8_t output[F] = {0};
    sm.forward(input, output);

    BOOST_TEST(static_cast<int>(output[3]) == 127);
    for (std::size_t i = 0; i < 3; ++i)
    {
        BOOST_TEST(static_cast<int>(output[i]) == -128);
    }
}

BOOST_AUTO_TEST_CASE(qsoftmax_zero_lut_emits_clamped_zero_point)
{
    // An all-zero exp LUT (degenerate / mis-calibrated input_scale) makes the
    // row sum 0; the forward must take the divide-by-zero guard and emit the
    // clamped output zero_point rather than dividing.
    constexpr std::size_t R = 1, F = 4;

    int32_t exp_lut[kQSoftmaxExpLUTSize] = {0};

    QSoftmax1D<int8_t, int8_t, R, F> sm;
    sm.exp_lut = exp_lut;
    sm.output_zero_point = -128;
    sm.qmin = -128;
    sm.qmax = 127;

    int8_t input[F]  = {10, -20, 30, 0};
    int8_t output[F] = {1, 1, 1, 1};
    sm.forward(input, output);

    for (std::size_t i = 0; i < F; ++i)
    {
        BOOST_TEST(static_cast<int>(output[i]) == -128);
    }
}

// QSoftmaxFixedPoint1D: golden rows from the TFLite Micro reference int8
// softmax (tflite::micro::reference_ops::Softmax, the same kernel CMSIS-NN's
// arm_softmax_s8 reproduces) with the parameters TFLite Micro computes
// (PreprocessSoftmaxScaling, CalculateInputRadius). Rows: random, near-equal,
// one dominant class, random. The last case's multiplier is capped
// (input scale 40), which leaves diff_min at 0.
namespace
{
    struct QSoftmaxFixedPointGolden
    {
        double input_scale;
        double beta;
        int32_t multiplier;
        int32_t left_shift;
        int32_t diff_min;
        int8_t input[48];
        int8_t output[48];
    };

    const QSoftmaxFixedPointGolden kQSoftmaxFixedPointGoldens[] =
    {
        {
            0.10000000000000001, 1, 1717986918, 23, -248,
            {
                -109, -70, 71, -47, -16, 122, 57, -12, 122, -50, 9, -61, 90, 91, 92, 90, 91, 92, 90, 91, 92,
                90, 91, 92, -128, -128, -128, -128, -128, 127, -128, -128, -128, -128, -128, -128, 110, -61,
                -122, 64, 25, -63, 115, 89, -70, -84, 12, 74
            },
            {
                -128, -128, -127, -128, -128, 0, -128, -128, 0, -128, -128, -128, -109, -107, -105, -109, -107,
                -105, -109, -107, -105, -109, -107, -105, -128, -128, -128, -128, -128, 127, -128, -128, -128,
                -128, -128, -128, -37, -128, -128, -127, -128, -128, 22, -117, -128, -128, -128, -126
            },
        },
        {
            0.0625, 1, 1073741824, 23, -248,
            {
                104, 112, -94, -14, 5, -30, 64, -37, 43, -79, -9, -103, 90, 91, 92, 90, 91, 92, 90, 91, 92, 90,
                91, 92, -128, -128, -128, -128, -128, 127, -128, -128, -128, -128, -128, -128, 40, -56, -34,
                107, -11, -18, 56, -21, -23, 124, 104, 75
            },
            {
                -35, 25, -128, -128, -128, -128, -120, -128, -126, -128, -128, -128, -108, -107, -105, -108,
                -107, -105, -108, -107, -105, -108, -107, -105, -128, -128, -128, -128, -128, 127, -128, -128,
                -128, -128, -128, -128, -127, -128, -128, -76, -128, -128, -126, -128, -128, 23, -85, -121
            },
        },
        {
            0.5, 1, 1073741824, 26, -31,
            {
                -82, -41, 61, -52, -20, 1, -19, 31, 34, 40, 5, -62, 90, 91, 92, 90, 91, 92, 90, 91, 92, 90, 91,
                92, -128, -128, -128, -128, -128, 127, -128, -128, -128, -128, -128, -128, 119, -92, 113, -14,
                89, 40, -8, 41, 87, 86, -95, 8
            },
            {
                -128, -128, 127, -128, -128, -128, -128, -128, -128, -128, -128, -128, -116, -108, -96, -116,
                -108, -96, -116, -108, -96, -116, -108, -96, -128, -128, -128, -128, -128, 127, -128, -128,
                -128, -128, -128, -128, 116, -128, -116, -128, -128, -128, -128, -128, -128, -128, -128, -128
            },
        },
        {
            0.00390625, 1, 1073741824, 19, -3968,
            {
                -49, -118, -10, -104, 61, 76, -4, -25, -93, 46, -41, 0, 90, 91, 92, 90, 91, 92, 90, 91, 92, 90,
                91, 92, -128, -128, -128, -128, -128, 127, -128, -128, -128, -128, -128, -128, 76, -60, 112,
                -68, -118, -33, 96, -30, -58, -69, -7, -84
            },
            {
                -109, -114, -106, -113, -99, -98, -106, -108, -112, -101, -109, -105, -107, -107, -107, -107,
                -107, -107, -107, -107, -107, -107, -107, -107, -109, -109, -109, -109, -109, -77, -109, -109,
                -109, -109, -109, -109, -98, -110, -94, -111, -114, -109, -96, -108, -110, -111, -106, -112
            },
        },
        {
            0.050000000000000003, 2.5, 1073741824, 24, -124,
            {
                75, -26, 55, 87, -91, 73, 40, 36, -111, -2, -37, -7, 90, 91, 92, 90, 91, 92, 90, 91, 92, 90,
                91, 92, -128, -128, -128, -128, -128, 127, -128, -128, -128, -128, -128, -128, 84, 22, 113,
                -81, -96, 79, -70, 20, 40, -14, -95, 76
            },
            {
                -88, -128, -125, 52, -128, -97, -127, -128, -128, -128, -128, -128, -109, -107, -104, -109,
                -107, -104, -109, -107, -104, -109, -107, -104, -128, -128, -128, -128, -128, 127, -128, -128,
                -128, -128, -128, -128, -122, -128, 116, -128, -128, -125, -128, -128, -128, -128, -128, -126
            },
        },
        {
            40, 1, 2147483647, 31, 0,
            {
                -71, 11, 19, -21, -85, -124, 72, 47, 91, -4, -120, -72, 90, 91, 92, 90, 91, 92, 90, 91, 92, 90,
                91, 92, -128, -128, -128, -128, -128, 127, -128, -128, -128, -128, -128, -128, 42, -28, 78,
                113, 12, -41, -86, 52, -119, -10, -56, -29
            },
            {
                -128, -128, -128, -128, -128, -128, -128, -128, 127, -128, -128, -128, -128, -128, -64, -128,
                -128, -64, -128, -128, -64, -128, -128, -64, -128, -128, -128, -128, -128, 127, -128, -128,
                -128, -128, -128, -128, -128, -128, -128, 127, -128, -128, -128, -128, -128, -128, -128, -128
            },
        },
    };
} // namespace

BOOST_AUTO_TEST_CASE(qsoftmax_fixedpoint_params_match_tflite_micro)
{
    for (const QSoftmaxFixedPointGolden& g : kQSoftmaxFixedPointGoldens)
    {
        int32_t multiplier = 0;
        int32_t leftShift = 0;
        int32_t diffMin = 0;
        tinymind::buildQSoftmaxFixedPointParams(g.input_scale, g.beta, multiplier, leftShift, diffMin);
        // The goldens come from a double-rounding build. A single-rounding one
        // caps the multiplier at 2^30 - 1 instead of 2^31 - 1, which one of
        // them reaches.
        const bool capped = tinymind::detail::RoundsOnce<tinymind::DefaultRounding>::value && (g.left_shift > 30);
        BOOST_TEST(multiplier == (capped ? INT32_MAX - 1 : g.multiplier));
        BOOST_TEST(leftShift == (capped ? 30 : g.left_shift));
        BOOST_TEST(diffMin == (capped ? -1 : g.diff_min));
    }
}

BOOST_AUTO_TEST_CASE(qsoftmax_fixedpoint_bit_exact_with_tflite_micro)
{
    for (const QSoftmaxFixedPointGolden& g : kQSoftmaxFixedPointGoldens)
    {
        const tinymind::QSoftmaxFixedPoint1D<4, 12> softmax = {g.multiplier, g.left_shift, g.diff_min};
        int8_t output[48] = {0};
        softmax.forward(g.input, output);
        for (std::size_t i = 0; i < 48; ++i)
        {
            BOOST_TEST(static_cast<int>(output[i]) == static_cast<int>(g.output[i]));
        }
    }
}

BOOST_AUTO_TEST_CASE(qsoftmax_fixedpoint_sweep_matches_tflite_micro)
{
    // 4096 rows of 12 per golden case from a fixed LCG, every fourth row in a
    // narrow band so logits tie or sit one step apart. The expected FNV-1a
    // hashes of the outputs come from the TFLite Micro reference kernel run
    // over the same rows. The goldens above are too few to catch a defect
    // that changes 1 row in 200 (two Newton steps instead of three); this is not.
    const uint32_t expected[6] =
    {
        0x1723FB42u, 0x89B83D62u, 0x5B984723u, 0xF5D0854Cu, 0x5FFB453Au, 0xAFE86A52u,
    };
    constexpr std::size_t N = 12;
    for (std::size_t c = 0; c < 6; ++c)
    {
        const QSoftmaxFixedPointGolden& g = kQSoftmaxFixedPointGoldens[c];
        const tinymind::QSoftmaxFixedPoint1D<1, N> softmax = {g.multiplier, g.left_shift, g.diff_min};
        uint32_t state = 0x1234u + static_cast<uint32_t>(c);
        uint32_t hash = 0x811C9DC5u;
        for (std::size_t r = 0; r < 4096; ++r)
        {
            int8_t input[N];
            int8_t output[N];
            for (std::size_t i = 0; i < N; ++i)
            {
                state = state * 1664525u + 1013904223u;
                const uint32_t v = state >> 24;
                input[i] = (r % 4 == 3) ? static_cast<int8_t>(96 + static_cast<int>(v & 7u))
                                        : static_cast<int8_t>(static_cast<int>(v) - 128);
            }
            softmax.forward(input, output);
            for (std::size_t i = 0; i < N; ++i)
            {
                hash ^= static_cast<uint8_t>(output[i]);
                hash *= 0x01000193u;
            }
        }
        BOOST_TEST(hash == expected[c]);
    }
}

// Folded padding (the PadTop..PadRight parameters of QConv2D,
// QConv2DPerChannel and QDepthwiseConv2D) against QPad2D followed by the
// unpadded layer: the two must agree bit for bit. Shapes cover the patch and
// row paths, strides, uneven padding, odd widths and odd filter counts, and
// per-filter requantizers that alternate between the fast and the full form.
namespace
{
    uint32_t gPadTestRng = 0x9E3779B9u;

    int8_t padTestByte()
    {
        gPadTestRng = gPadTestRng * 1664525u + 1013904223u;
        return static_cast<int8_t>(gPadTestRng >> 24);
    }

    template<std::size_t F>
    void padTestRequantizers(tinymind::Requantizer<int32_t, int8_t>* rqs)
    {
        for (std::size_t f = 0; f < F; ++f)
        {
            rqs[f].multiplier = (1 << 30) + static_cast<int32_t>(f) * 7919;
            rqs[f].shift = 9;
            rqs[f].zero_point = static_cast<int8_t>(static_cast<int>(f) - 2);
            rqs[f].qmin = (f % 3 == 2) ? static_cast<int8_t>(-100) : static_cast<int8_t>(-128);
            rqs[f].qmax = 127;
        }
    }

    // Requantizers that all have the fast form (FastRequantizer::init
    // accepts each once its clamp spans the int8 range), with multipliers
    // from 0 to INT32_MAX, shifts from 2 to 31, the largest zero points
    // that fold, and some fused-activation clamps. With fallback, the
    // first has a shift of 1 instead, which has no fast form.
    template<std::size_t F>
    void variedFastRequantizers(tinymind::Requantizer<int32_t, int8_t>* rqs, bool fallback)
    {
        const int32_t multipliers[] = {0x7FFFFFFF, 1 << 30, 0, 1, 1234567891, 0x40000001, 987654321, 1 << 29};
        for (std::size_t f = 0; f < F; ++f)
        {
            rqs[f].multiplier = multipliers[f % 8] ^ static_cast<int32_t>((f / 8) * 977);
            rqs[f].shift = 2 + static_cast<int32_t>((f * 7) % 30);
            rqs[f].zero_point = (rqs[f].shift <= 23) ? static_cast<int8_t>(static_cast<int>((f * 83) % 256) - 128)
                                                     : static_cast<int8_t>(0);
            rqs[f].qmin = (f % 4 == 1) ? static_cast<int8_t>(-20) : static_cast<int8_t>(-128);
            rqs[f].qmax = (f % 4 == 3) ? static_cast<int8_t>(90) : static_cast<int8_t>(127);
        }
        if (fallback)
        {
            rqs[0].shift = 1;
        }
    }

    template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW,
             std::size_t SH, std::size_t SW, std::size_t F,
             std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    void checkPaddedConv()
    {
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F,
                                            PT, PB, PL, PR> Folded;
        typedef tinymind::QPad2D<int8_t, H, W, C, PT, PB, PL, PR> Pad;
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H + PT + PB, W + PL + PR, C,
                                            KH, KW, SH, SW, F> Valid;
        typedef tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F,
                                  PT, PB, PL, PR> FoldedPerTensor;
        typedef tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, H + PT + PB, W + PL + PR, C,
                                  KH, KW, SH, SW, F> ValidPerTensor;
        static_assert(Folded::OutputSize == Valid::OutputSize, "shape");

        std::vector<int8_t> input(Folded::InputSize);
        std::vector<int8_t> weights(Folded::TotalWeights);
        std::vector<int32_t> biases(F);
        tinymind::Requantizer<int32_t, int8_t> rqs[F];
        for (int8_t& v : input) { v = padTestByte(); }
        for (int8_t& v : weights) { v = padTestByte(); }
        for (std::size_t f = 0; f < F; ++f) { biases[f] = static_cast<int32_t>(f) * 997 - 1500; }
        padTestRequantizers<F>(rqs);
        const int8_t zp = -9;

        std::vector<int8_t> padded(Pad::OutputSize);
        std::vector<int8_t> want(Folded::OutputSize);
        std::vector<int8_t> got(Folded::OutputSize);
        const Pad pad = {zp};
        pad.forward(input.data(), padded.data());

        const Valid valid = {weights.data(), biases.data(), zp, rqs};
        valid.forward(padded.data(), want.data());
        const Folded folded = {weights.data(), biases.data(), zp, rqs};
        folded.forward(input.data(), got.data());
        BOOST_TEST(got == want, boost::test_tools::per_element());

        const ValidPerTensor validT = {weights.data(), biases.data(), zp, rqs[0]};
        validT.forward(padded.data(), want.data());
        const FoldedPerTensor foldedT = {weights.data(), biases.data(), zp, rqs[0]};
        foldedT.forward(input.data(), got.data());
        BOOST_TEST(got == want, boost::test_tools::per_element());
    }

    template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW,
             std::size_t SH, std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    void checkPaddedDepthwise()
    {
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW,
                                           PT, PB, PL, PR> Folded;
        typedef tinymind::QPad2D<int8_t, H, W, C, PT, PB, PL, PR> Pad;
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, H + PT + PB, W + PL + PR, C,
                                           KH, KW, SH, SW> Valid;
        static_assert(Folded::OutputSize == Valid::OutputSize, "shape");

        std::vector<int8_t> input(Folded::InputSize);
        std::vector<int8_t> weights(Folded::TotalWeights);
        std::vector<int32_t> biases(C);
        tinymind::Requantizer<int32_t, int8_t> rqs[C];
        for (int8_t& v : input) { v = padTestByte(); }
        for (int8_t& v : weights) { v = padTestByte(); }
        for (std::size_t c = 0; c < C; ++c) { biases[c] = 700 - static_cast<int32_t>(c) * 333; }
        padTestRequantizers<C>(rqs);
        const int8_t zp = 17;

        std::vector<int8_t> padded(Pad::OutputSize);
        std::vector<int8_t> want(Folded::OutputSize);
        std::vector<int8_t> got(Folded::OutputSize);
        const Pad pad = {zp};
        pad.forward(input.data(), padded.data());
        const Valid valid = {weights.data(), biases.data(), zp, rqs};
        valid.forward(padded.data(), want.data());
        const Folded folded = {weights.data(), biases.data(), zp, rqs};
        folded.forward(input.data(), got.data());
        BOOST_TEST(got == want, boost::test_tools::per_element());
    }
} // namespace

// Convolutions with one input channel, which run filter by filter over blocks
// of four outputs (convForwardSingleChannel), against a reference computed
// tap by tap: bias + sum w * (x - zp), padding contributing nothing, then
// Requantizer::apply. Shapes cover output widths that leave no, one, two and
// three outputs after the last block, stride 2 and 3, padding on every side,
// kernel rows that lie wholly in the padding, the MLPerf KWS stem's 10x4
// kernel, a 1x1 kernel, and an unpadded stride-2 layer; zero points span the int8 range. The
// per-filter requantizers alternate between the fast and the full form, or all
// have the fast form over a wide spread of multipliers, shifts and clamps, or
// all but one do.
namespace
{
    template<std::size_t H, std::size_t W, std::size_t KH, std::size_t KW,
             std::size_t SH, std::size_t SW, std::size_t F,
             std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    void checkSingleChannelConv(int8_t zp, int requantizers)
    {
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, 1, KH, KW, SH, SW, F,
                                            PT, PB, PL, PR> PerChannel;
        typedef tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, H, W, 1, KH, KW, SH, SW, F,
                                  PT, PB, PL, PR> PerTensor;
        constexpr std::size_t OH = PerChannel::OutputHeight;
        constexpr std::size_t OW = PerChannel::OutputWidth;

        std::vector<int8_t> input(H * W);
        std::vector<int8_t> weights(F * KH * KW);
        std::vector<int32_t> biases(F);
        tinymind::Requantizer<int32_t, int8_t> rqs[F];
        for (int8_t& v : input) { v = padTestByte(); }
        for (int8_t& v : weights) { v = padTestByte(); }
        for (std::size_t f = 0; f < F; ++f) { biases[f] = static_cast<int32_t>(f) * 1201 - 2900; }
        if (requantizers == 0)
        {
            padTestRequantizers<F>(rqs);
        }
        else
        {
            variedFastRequantizers<F>(rqs, requantizers == 2);
        }

        for (int perTensor = 0; perTensor < 2; ++perTensor)
        {
            std::vector<int8_t> want(OH * OW * F);
            for (std::size_t oh = 0; oh < OH; ++oh)
            {
                for (std::size_t ow = 0; ow < OW; ++ow)
                {
                    for (std::size_t f = 0; f < F; ++f)
                    {
                        int32_t acc = biases[f];
                        for (std::size_t kh = 0; kh < KH; ++kh)
                        {
                            for (std::size_t kw = 0; kw < KW; ++kw)
                            {
                                const std::size_t r = oh * SH + kh;
                                const std::size_t c = ow * SW + kw;
                                if ((r < PT) || (r >= PT + H) || (c < PL) || (c >= PL + W))
                                {
                                    continue;
                                }
                                const int32_t x = input[(r - PT) * W + (c - PL)];
                                acc += static_cast<int32_t>(weights[(f * KH + kh) * KW + kw]) * (x - zp);
                            }
                        }
                        want[(oh * OW + ow) * F + f] = rqs[perTensor ? 0 : f].apply(acc);
                    }
                }
            }
            std::vector<int8_t> got(OH * OW * F);
            if (perTensor)
            {
                const PerTensor layer = {weights.data(), biases.data(), zp, rqs[0]};
                layer.forward(input.data(), got.data());
            }
            else
            {
                const PerChannel layer = {weights.data(), biases.data(), zp, rqs};
                layer.forward(input.data(), got.data());
            }
            BOOST_TEST(got == want, boost::test_tools::per_element());
        }
    }

    template<std::size_t H, std::size_t W, std::size_t KH, std::size_t KW,
             std::size_t SH, std::size_t SW, std::size_t F,
             std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    void checkSingleChannelConvZeroPoints()
    {
        const int8_t zeroPoints[] = {-128, -9, 0, 127};
        for (int requantizers = 0; requantizers < 3; ++requantizers)
        {
            for (int8_t zp : zeroPoints)
            {
                checkSingleChannelConv<H, W, KH, KW, SH, SW, F, PT, PB, PL, PR>(zp, requantizers);
            }
        }
    }
} // namespace

BOOST_AUTO_TEST_CASE(qconv2d_single_channel_matches_reference)
{
    checkSingleChannelConvZeroPoints<20, 20, 3, 3, 1, 1, 8, 0, 0, 0, 0>();   // the KWS-shaped stem: 18 wide
    checkSingleChannelConvZeroPoints<9, 11, 3, 3, 2, 2, 5, 0, 1, 0, 1>();    // person_detect's stem shape: 6 wide
    checkSingleChannelConvZeroPoints<12, 10, 10, 4, 2, 2, 7, 4, 5, 1, 1>();  // the MLPerf KWS stem: 5 wide
    checkSingleChannelConvZeroPoints<7, 9, 5, 2, 2, 1, 6, 2, 2, 1, 0>();     // 9 wide, uneven padding
    checkSingleChannelConvZeroPoints<5, 5, 3, 3, 1, 1, 3, 3, 3, 3, 3>();     // kernel rows wholly in the padding
    checkSingleChannelConvZeroPoints<6, 8, 2, 3, 3, 3, 1, 1, 1, 1, 1>();     // 3 wide, stride 3: no whole block
    checkSingleChannelConvZeroPoints<3, 8, 1, 1, 1, 1, 4, 0, 0, 0, 0>();     // 1x1 kernel, 8 wide
    checkSingleChannelConvZeroPoints<11, 13, 3, 3, 2, 2, 5, 0, 0, 0, 0>();   // unpadded, stride 2: 6 wide
    // Filter counts around the AVX2 path's eight lanes per vector, and
    // kernels whose rows hold an odd number of taps, one tap, or sixteen.
    checkSingleChannelConvZeroPoints<20, 20, 3, 3, 1, 1, 16, 0, 0, 0, 0>();  // two whole groups of eight
    checkSingleChannelConvZeroPoints<10, 9, 3, 3, 2, 2, 11, 1, 1, 1, 1>();   // a whole group and three filters
    checkSingleChannelConvZeroPoints<8, 12, 3, 5, 1, 1, 9, 1, 1, 2, 2>();    // five taps a row
    checkSingleChannelConvZeroPoints<6, 7, 4, 1, 1, 1, 8, 0, 2, 0, 0>();     // one tap a row
    checkSingleChannelConvZeroPoints<4, 40, 1, 16, 1, 2, 9, 0, 0, 3, 3>();   // sixteen taps in one row
}

BOOST_AUTO_TEST_CASE(qconv2d_folded_padding_matches_qpad2d)
{
    checkPaddedConv<7, 7, 16, 3, 3, 1, 1, 5, 1, 1, 1, 1>();   // row path, SAME
    checkPaddedConv<8, 9, 16, 3, 3, 2, 2, 4, 0, 1, 0, 1>();   // row path, stride 2, SAME
    checkPaddedConv<6, 5, 32, 3, 3, 1, 1, 3, 2, 0, 0, 2>();   // row path, uneven
    checkPaddedConv<9, 6, 1, 5, 2, 2, 1, 6, 2, 2, 1, 0>();    // patch path
    checkPaddedConv<10, 4, 1, 10, 4, 2, 2, 7, 4, 5, 1, 1>();  // the MLPerf KWS stem: band wider than the input
    checkPaddedConv<5, 5, 3, 3, 3, 1, 1, 2, 3, 3, 3, 3>();    // pad wider than the kernel reach
    checkPaddedConv<11, 11, 16, 2, 3, 3, 2, 2, 1, 1, 1, 1>(); // stride above the kernel height
}

BOOST_AUTO_TEST_CASE(qdepthwise_folded_padding_matches_qpad2d)
{
    checkPaddedDepthwise<25, 5, 8, 3, 3, 1, 1, 1, 1, 1, 1>();  // the MLPerf KWS block shape
    checkPaddedDepthwise<8, 9, 6, 3, 3, 2, 2, 0, 1, 0, 1>();
    checkPaddedDepthwise<6, 7, 5, 5, 3, 1, 2, 2, 2, 0, 2>();
    checkPaddedDepthwise<11, 7, 4, 2, 2, 3, 2, 1, 1, 1, 0>();  // stride above the kernel height
    // Strided layers read the input directly, with every window that
    // reaches into the padding summed tap by tap.
    checkPaddedDepthwise<7, 6, 8, 5, 5, 2, 2, 2, 2, 2, 2>();   // pad on every side, 5x5
    checkPaddedDepthwise<2, 2, 3, 3, 3, 2, 2, 1, 1, 1, 1>();   // one output, all of it border
    checkPaddedDepthwise<1, 3, 2, 3, 3, 2, 2, 1, 1, 1, 1>();   // one input row: no interior row
    checkPaddedDepthwise<4, 5, 2, 3, 3, 2, 2, 3, 3, 3, 3>();   // pad wider than the kernel reach
    checkPaddedDepthwise<9, 10, 4, 2, 2, 3, 3, 1, 1, 1, 1>();  // stride above the kernel
    checkPaddedDepthwise<12, 12, 16, 3, 3, 2, 2, 0, 1, 0, 1>(); // TFLite SAME at stride 2
}

namespace
{
    template<std::size_t H, std::size_t W, std::size_t C, std::size_t F>
    void checkPointwiseAgainstReference(const int8_t zp)
    {
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, F> PerChannel;
        std::vector<int8_t> input(H * W * C);
        std::vector<int8_t> weights(F * C);
        std::vector<int32_t> biases(F);
        tinymind::Requantizer<int32_t, int8_t> rqs[F];
        for (int8_t& v : input) { v = padTestByte(); }
        for (int8_t& v : weights) { v = padTestByte(); }
        for (std::size_t f = 0; f < F; ++f) { biases[f] = 300 - static_cast<int32_t>(f) * 211; }
        padTestRequantizers<F>(rqs);
        for (tinymind::Requantizer<int32_t, int8_t>& rq : rqs)
        {
            rq.shift += 3; // C up to 256 products: keep the outputs off the clamps
        }

        std::vector<int8_t> got(H * W * F);
        const PerChannel layer = {weights.data(), biases.data(), zp, rqs};
        layer.forward(input.data(), got.data());
        for (std::size_t p = 0; p < H * W; ++p)
        {
            for (std::size_t f = 0; f < F; ++f)
            {
                int32_t acc = biases[f];
                for (std::size_t c = 0; c < C; ++c)
                {
                    acc += static_cast<int32_t>(weights[f * C + c]) *
                           (static_cast<int32_t>(input[p * C + c]) - static_cast<int32_t>(zp));
                }
                BOOST_TEST(static_cast<int>(got[p * F + f]) == static_cast<int>(rqs[f].apply(acc)));
            }
        }
    }

    template<std::size_t N, std::size_t F>
    void checkDenseAgainstReference(const int8_t zp)
    {
        typedef tinymind::QDense<int8_t, int8_t, int32_t, int8_t, N, F> Dense;
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, N, F> OnePixel;
        std::vector<int8_t> input(N);
        std::vector<int8_t> weights(F * N);
        std::vector<int32_t> biases(F);
        tinymind::Requantizer<int32_t, int8_t> rqs[F];
        for (int8_t& v : input) { v = padTestByte(); }
        for (int8_t& v : weights) { v = padTestByte(); }
        for (std::size_t f = 0; f < F; ++f) { biases[f] = static_cast<int32_t>(f) * 173 - 400; }
        padTestRequantizers<F>(rqs);

        // QDense takes one requantizer; a one-pixel per-channel pointwise
        // layer runs the same four-row loop with one per output.
        std::vector<int8_t> got(F);
        std::vector<int8_t> gotPerChannel(F);
        Dense dense;
        dense.weights = weights.data();
        dense.biases = biases.data();
        dense.input_zero_point = zp;
        dense.requantizer = rqs[1];
        dense.forward(input.data(), got.data());
        const OnePixel onePixel = {weights.data(), biases.data(), zp, rqs};
        onePixel.forward(input.data(), gotPerChannel.data());
        for (std::size_t f = 0; f < F; ++f)
        {
            int32_t acc = biases[f];
            for (std::size_t i = 0; i < N; ++i)
            {
                acc += static_cast<int32_t>(weights[f * N + i]) *
                       (static_cast<int32_t>(input[i]) - static_cast<int32_t>(zp));
            }
            BOOST_TEST(static_cast<int>(got[f]) == static_cast<int>(rqs[1].apply(acc)));
            BOOST_TEST(static_cast<int>(gotPerChannel[f]) == static_cast<int>(rqs[f].apply(acc)));
        }
    }
} // namespace

BOOST_AUTO_TEST_CASE(qpointwise_short_and_long_rows_match_reference)
{
    // Up to 16 channels, builds with no SIMD backend fold the zero point
    // into the bias; from 128 they sum each 2x2 block out of line. Odd
    // pixel and filter counts take the single-output edges of both.
    static const int8_t kZeroPoints[] = {-128, -7, 0, 127};
    for (const int8_t zp : kZeroPoints)
    {
        checkPointwiseAgainstReference<3, 3, 8, 5>(zp);
        checkPointwiseAgainstReference<2, 3, 16, 3>(zp);
        checkPointwiseAgainstReference<3, 3, 128, 5>(zp);
        checkPointwiseAgainstReference<1, 3, 136, 4>(zp);
        checkPointwiseAgainstReference<2, 2, 256, 3>(zp);
    }
}

BOOST_AUTO_TEST_CASE(qdense_four_row_blocks_match_reference)
{
    // From 16 inputs and 4 outputs the dense loop sums four rows per input
    // read (the portable DotRows4 in builds with no SIMD backend); a count
    // of outputs that is not a multiple of four leaves single rows after.
    static const int8_t kZeroPoints[] = {-128, -7, 0, 127};
    for (const int8_t zp : kZeroPoints)
    {
        checkDenseAgainstReference<16, 4>(zp);
        checkDenseAgainstReference<17, 7>(zp);
        checkDenseAgainstReference<40, 9>(zp);
        checkDenseAgainstReference<15, 8>(zp); // below the blocked length
    }
}

BOOST_AUTO_TEST_CASE(qpointwise_wide_blocked_matches_reference)
{
    // Wide enough (>= 32 input channels) for the filter-pair, pixel-pair
    // path; odd pixel and filter counts take its single-output edges.
    constexpr std::size_t H = 3, W = 3, C = 40, F = 5;
    typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, F> PerChannel;
    typedef tinymind::QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, F> PerTensor;
    std::vector<int8_t> input(H * W * C);
    std::vector<int8_t> weights(F * C);
    std::vector<int32_t> biases(F);
    tinymind::Requantizer<int32_t, int8_t> rqs[F];
    for (int8_t& v : input) { v = padTestByte(); }
    for (int8_t& v : weights) { v = padTestByte(); }
    for (std::size_t f = 0; f < F; ++f) { biases[f] = 300 - static_cast<int32_t>(f) * 211; }
    padTestRequantizers<F>(rqs);

    std::vector<int8_t> got(H * W * F);
    const PerChannel perChannel = {weights.data(), biases.data(), 21, rqs};
    perChannel.forward(input.data(), got.data());
    const PerTensor perTensor = {weights.data(), biases.data(), 21, rqs[2]};
    std::vector<int8_t> gotT(H * W * F);
    perTensor.forward(input.data(), gotT.data());
    for (std::size_t p = 0; p < H * W; ++p)
    {
        for (std::size_t f = 0; f < F; ++f)
        {
            int32_t acc = biases[f];
            for (std::size_t c = 0; c < C; ++c)
            {
                acc += static_cast<int32_t>(weights[f * C + c]) * (static_cast<int32_t>(input[p * C + c]) - 21);
            }
            BOOST_TEST(static_cast<int>(got[p * F + f]) == static_cast<int>(rqs[f].apply(acc)));
            BOOST_TEST(static_cast<int>(gotT[p * F + f]) == static_cast<int>(rqs[2].apply(acc)));
        }
    }
}

BOOST_AUTO_TEST_CASE(qsoftmax_fixedpoint_equal_inputs_split_evenly)
{
    // Four equal logits: exactly 1/4 each, 64/256 on the int8 grid.
    int32_t multiplier = 0;
    int32_t leftShift = 0;
    int32_t diffMin = 0;
    tinymind::buildQSoftmaxFixedPointParams(0.1, 1.0, multiplier, leftShift, diffMin);
    const tinymind::QSoftmaxFixedPoint1D<1, 4> softmax = {multiplier, leftShift, diffMin};
    const int8_t input[4] = {17, 17, 17, 17};
    int8_t output[4] = {0};
    softmax.forward(input, output);
    for (std::size_t i = 0; i < 4; ++i)
    {
        BOOST_TEST(static_cast<int>(output[i]) == 64 - 128);
    }
}


namespace {

// ----- Phase 12 recurrent quantization test helpers ----------------------

constexpr std::size_t kLstmInputs  = 3;
constexpr std::size_t kLstmHidden  = 4;

inline float sigmoidf(float x)  { return 1.0f / (1.0f + std::exp(-x)); }
inline float tanhf_(float x)    { return std::tanh(x); }

void floatLstmReference(const float* x,
                        float* h_state,
                        float* c_state,
                        const float* w_in,
                        const float* w_rec,
                        const float* bias)
{
    const std::size_t I = kLstmInputs;
    const std::size_t H = kLstmHidden;
    float pre[4 * H];
    for (std::size_t g = 0; g < 4; ++g)
    {
        for (std::size_t hi = 0; hi < H; ++hi)
        {
            float acc = bias[g * H + hi];
            for (std::size_t j = 0; j < I; ++j)
            {
                acc += w_in[g * H * I + hi * I + j] * x[j];
            }
            for (std::size_t k = 0; k < H; ++k)
            {
                acc += w_rec[g * H * H + hi * H + k] * h_state[k];
            }
            pre[g * H + hi] = acc;
        }
    }
    for (std::size_t hi = 0; hi < H; ++hi)
    {
        const float i_t = sigmoidf(pre[0 * H + hi]);
        const float f_t = sigmoidf(pre[1 * H + hi]);
        const float g_t = tanhf_  (pre[2 * H + hi]);
        const float o_t = sigmoidf(pre[3 * H + hi]);
        const float c_new = f_t * c_state[hi] + i_t * g_t;
        c_state[hi] = c_new;
        h_state[hi] = o_t * tanhf_(c_new);
    }
}

float absmax(const float* p, std::size_t n)
{
    float m = 0.0f;
    for (std::size_t i = 0; i < n; ++i)
    {
        const float a = std::fabs(p[i]);
        if (a > m) m = a;
    }
    return m;
}

void quantizeSymmetricWeights(const float* src, int8_t* dst, std::size_t n,
                              float scale)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        const long q = std::lround(
            static_cast<double>(src[i]) / static_cast<double>(scale));
        long c = q;
        if (c < -127) c = -127;
        if (c >  127) c =  127;
        dst[i] = static_cast<int8_t>(c);
    }
}

// Deterministic small-magnitude weight/bias filler. Values stay inside the
// linear region of sigmoid/tanh so the LUT calibration error stays bounded.
void fillLstmWeights(float* w_in, float* w_rec, float* bias)
{
    for (std::size_t g = 0; g < 4; ++g)
    {
        for (std::size_t hi = 0; hi < kLstmHidden; ++hi)
        {
            for (std::size_t j = 0; j < kLstmInputs; ++j)
            {
                const std::size_t idx = g * kLstmHidden * kLstmInputs +
                                        hi * kLstmInputs + j;
                const int32_t mod = static_cast<int32_t>(idx % 7);
                w_in[idx] = 0.10f * static_cast<float>(mod - 3);
            }
            for (std::size_t k = 0; k < kLstmHidden; ++k)
            {
                const std::size_t idx = g * kLstmHidden * kLstmHidden +
                                        hi * kLstmHidden + k;
                const int32_t mod = static_cast<int32_t>(idx % 5);
                w_rec[idx] = 0.08f * static_cast<float>(mod - 2);
            }
            const std::size_t bidx = g * kLstmHidden + hi;
            const int32_t mod = static_cast<int32_t>(bidx % 3);
            bias[bidx] = 0.05f * static_cast<float>(mod - 1);
        }
    }
}

} // namespace

BOOST_AUTO_TEST_CASE(qlstm_single_step_parity_with_float_reference)
{
    constexpr std::size_t I = kLstmInputs;
    constexpr std::size_t H = kLstmHidden;

    float w_in [4 * H * I];
    float w_rec[4 * H * H];
    float bias [4 * H];
    fillLstmWeights(w_in, w_rec, bias);

    // Run float reference for the comparison ground truth.
    float x_ref[I]    = { 0.5f, -0.3f, 0.7f };
    float h_ref[H]    = { 0.0f, 0.0f, 0.0f, 0.0f };
    float c_ref[H]    = { 0.0f, 0.0f, 0.0f, 0.0f };
    floatLstmReference(x_ref, h_ref, c_ref, w_in, w_rec, bias);

    // Calibrate. Wide LUT input range to cover the linear+saturation regions
    // of sigmoid/tanh; per-gate symmetric weight scales.
    const float x_scale   = 1.0f / 127.0f;
    const float h_scale   = 1.0f / 127.0f;
    const float c_scale   = 4.0f / 127.0f;
    const float lut_scale = 8.0f / 127.0f;

    QLSTMScales sc;
    sc.input_scale     = x_scale;
    sc.hidden_scale    = h_scale;
    sc.cell_scale      = c_scale;
    sc.lut_input_scale = lut_scale;
    for (std::size_t g = 0; g < 4; ++g)
    {
        sc.w_input_scale[g] =
            absmax(w_in  + g * H * I, H * I) / 127.0f;
        sc.w_recurrent_scale[g] =
            absmax(w_rec + g * H * H, H * H) / 127.0f;
    }

    QLSTMParams p;
    buildQLSTMParams(sc, p);

    int32_t biases_q[4 * H];
    quantizeQLSTMBiases(bias, H, lut_scale, biases_q);

    int8_t w_in_q [4 * H * I];
    int8_t w_rec_q[4 * H * H];
    for (std::size_t g = 0; g < 4; ++g)
    {
        quantizeSymmetricWeights(w_in  + g * H * I,
                                 w_in_q + g * H * I, H * I,
                                 sc.w_input_scale[g]);
        quantizeSymmetricWeights(w_rec + g * H * H,
                                 w_rec_q + g * H * H, H * H,
                                 sc.w_recurrent_scale[g]);
    }

    int8_t sigmoid_lut[256], tanh_lut[256], tanh_cell_lut[256];
    buildQSigmoidLUT(lut_scale, 0, 1.0f / 256.0f, -128, sigmoid_lut);
    buildQTanhLUT   (lut_scale, 0, 1.0f / 128.0f,    0, tanh_lut);
    buildQTanhLUT   (lut_scale, 0, 1.0f / 128.0f,    0, tanh_cell_lut);

    tinymind::QLSTMCell<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, I, H>
        cell;
    cell.w_input     = w_in_q;
    cell.w_recurrent = w_rec_q;
    cell.biases      = biases_q;
    cell.input_zero_point  = 0;
    cell.hidden_zero_point = 0;
    cell.cell_zero_point   = 0;
    for (std::size_t g = 0; g < 4; ++g)
    {
        cell.input_to_lut_multiplier   [g] = p.input_to_lut_multiplier[g];
        cell.input_to_lut_shift        [g] = p.input_to_lut_shift     [g];
        cell.recurrent_to_lut_multiplier[g] = p.recurrent_to_lut_multiplier[g];
        cell.recurrent_to_lut_shift    [g] = p.recurrent_to_lut_shift     [g];
    }
    cell.sigmoid_lut             = sigmoid_lut;
    cell.tanh_lut                = tanh_lut;
    cell.tanh_cell_lut           = tanh_cell_lut;
    cell.f_times_c_multiplier    = p.f_times_c_multiplier;
    cell.f_times_c_shift         = p.f_times_c_shift;
    cell.i_times_g_multiplier    = p.i_times_g_multiplier;
    cell.i_times_g_shift         = p.i_times_g_shift;
    cell.cell_qmin               = -127;
    cell.cell_qmax               =  127;
    cell.cell_to_tanh_multiplier = p.cell_to_tanh_multiplier;
    cell.cell_to_tanh_shift      = p.cell_to_tanh_shift;
    cell.output_requantizer.multiplier = p.output_multiplier;
    cell.output_requantizer.shift      = p.output_shift;
    cell.output_requantizer.zero_point = 0;
    cell.output_requantizer.qmin       = -128;
    cell.output_requantizer.qmax       =  127;

    int8_t x_q[I];
    quantizeBuffer<int8_t>(x_ref, x_q, I, x_scale, 0, -128, 127);
    int8_t h_q[H] = {0, 0, 0, 0};
    int8_t c_q[H] = {0, 0, 0, 0};
    cell.forward(x_q, h_q, c_q);

    float max_h_err = 0.0f;
    float max_c_err = 0.0f;
    for (std::size_t hi = 0; hi < H; ++hi)
    {
        const float h_back = dequantize<int8_t>(h_q[hi], h_scale, 0);
        const float c_back = dequantize<int8_t>(c_q[hi], c_scale, 0);
        const float e_h = std::fabs(h_back - h_ref[hi]);
        const float e_c = std::fabs(c_back - c_ref[hi]);
        if (e_h > max_h_err) max_h_err = e_h;
        if (e_c > max_c_err) max_c_err = e_c;
    }

    // Tolerances reflect compounded LUT + per-gate requantization error
    // for an int8 single-step cell. Empirically a few percent of full
    // hidden / cell dynamic range is the noise floor.
    BOOST_TEST(max_h_err < 0.05f);
    BOOST_TEST(max_c_err < 0.15f);
}

BOOST_AUTO_TEST_CASE(qlstm_int16_cell_long_sequence_stays_bounded)
{
    // Drive the int16 cell-state variant for many timesteps and confirm
    // it does not saturate. The int8 variant would clip the cell state
    // when the magnitude approaches the cell quantization grid; the int16
    // variant has 256x more headroom for the carry-state accumulator.
    constexpr std::size_t I = kLstmInputs;
    constexpr std::size_t H = kLstmHidden;
    constexpr std::size_t T = 256;

    float w_in [4 * H * I];
    float w_rec[4 * H * H];
    float bias [4 * H];
    fillLstmWeights(w_in, w_rec, bias);

    const float x_scale   = 1.0f / 127.0f;
    const float h_scale   = 1.0f / 127.0f;
    const float c_scale   = 4.0f / 32767.0f;
    const float lut_scale = 8.0f / 127.0f;

    QLSTMScales sc;
    sc.input_scale     = x_scale;
    sc.hidden_scale    = h_scale;
    sc.cell_scale      = c_scale;
    sc.lut_input_scale = lut_scale;
    for (std::size_t g = 0; g < 4; ++g)
    {
        sc.w_input_scale[g] =
            absmax(w_in  + g * H * I, H * I) / 127.0f;
        sc.w_recurrent_scale[g] =
            absmax(w_rec + g * H * H, H * H) / 127.0f;
    }

    QLSTMParams p;
    buildQLSTMParams(sc, p);

    int32_t biases_q[4 * H];
    quantizeQLSTMBiases(bias, H, lut_scale, biases_q);

    int8_t w_in_q [4 * H * I];
    int8_t w_rec_q[4 * H * H];
    for (std::size_t g = 0; g < 4; ++g)
    {
        quantizeSymmetricWeights(w_in  + g * H * I,
                                 w_in_q + g * H * I, H * I,
                                 sc.w_input_scale[g]);
        quantizeSymmetricWeights(w_rec + g * H * H,
                                 w_rec_q + g * H * H, H * H,
                                 sc.w_recurrent_scale[g]);
    }

    int8_t sigmoid_lut[256], tanh_lut[256], tanh_cell_lut[256];
    buildQSigmoidLUT(lut_scale, 0, 1.0f / 256.0f, -128, sigmoid_lut);
    buildQTanhLUT   (lut_scale, 0, 1.0f / 128.0f,    0, tanh_lut);
    buildQTanhLUT   (lut_scale, 0, 1.0f / 128.0f,    0, tanh_cell_lut);

    tinymind::QLSTMCell<int8_t, int8_t, int32_t, int8_t, int8_t, int16_t, I, H>
        cell;
    cell.w_input     = w_in_q;
    cell.w_recurrent = w_rec_q;
    cell.biases      = biases_q;
    cell.input_zero_point  = 0;
    cell.hidden_zero_point = 0;
    cell.cell_zero_point   = 0;
    for (std::size_t g = 0; g < 4; ++g)
    {
        cell.input_to_lut_multiplier   [g] = p.input_to_lut_multiplier[g];
        cell.input_to_lut_shift        [g] = p.input_to_lut_shift     [g];
        cell.recurrent_to_lut_multiplier[g] = p.recurrent_to_lut_multiplier[g];
        cell.recurrent_to_lut_shift    [g] = p.recurrent_to_lut_shift     [g];
    }
    cell.sigmoid_lut             = sigmoid_lut;
    cell.tanh_lut                = tanh_lut;
    cell.tanh_cell_lut           = tanh_cell_lut;
    cell.f_times_c_multiplier    = p.f_times_c_multiplier;
    cell.f_times_c_shift         = p.f_times_c_shift;
    cell.i_times_g_multiplier    = p.i_times_g_multiplier;
    cell.i_times_g_shift         = p.i_times_g_shift;
    cell.cell_qmin               = -32767;
    cell.cell_qmax               =  32767;
    cell.cell_to_tanh_multiplier = p.cell_to_tanh_multiplier;
    cell.cell_to_tanh_shift      = p.cell_to_tanh_shift;
    cell.output_requantizer.multiplier = p.output_multiplier;
    cell.output_requantizer.shift      = p.output_shift;
    cell.output_requantizer.zero_point = 0;
    cell.output_requantizer.qmin       = -128;
    cell.output_requantizer.qmax       =  127;

    int8_t  x_q[I];
    int8_t  h_q[H] = {0, 0, 0, 0};
    int16_t c_q[H] = {0, 0, 0, 0};
    float   h_ref_state[H] = {0, 0, 0, 0};
    float   c_ref_state[H] = {0, 0, 0, 0};
    float max_c_err = 0.0f;

    for (std::size_t t = 0; t < T; ++t)
    {
        const int32_t m3  = static_cast<int32_t>(t % 3);
        const int32_t m5  = static_cast<int32_t>(t % 5);
        const int32_t m23 = static_cast<int32_t>((t / 2) % 3);
        const float x_ref[I] = {
            0.5f  * static_cast<float>(m3  - 1),
            -0.4f * static_cast<float>(m5  - 2),
            0.6f  * static_cast<float>(m23 - 1)
        };
        quantizeBuffer<int8_t>(x_ref, x_q, I, x_scale, 0, -128, 127);

        floatLstmReference(x_ref, h_ref_state, c_ref_state,
                           w_in, w_rec, bias);
        cell.forward(x_q, h_q, c_q);

        for (std::size_t hi = 0; hi < H; ++hi)
        {
            const float c_back = dequantize<int16_t>(c_q[hi], c_scale, 0);
            const float e_c = std::fabs(c_back - c_ref_state[hi]);
            if (e_c > max_c_err) max_c_err = e_c;
        }
    }

    // int16 cell keeps the carry-state drift small over 256 steps; loose
    // bound to absorb LUT quantization error compounded across time.
    BOOST_TEST(max_c_err < 0.5f);
    // Nothing pinned to the cell saturation rail.
    for (std::size_t hi = 0; hi < H; ++hi)
    {
        BOOST_TEST(c_q[hi] >  -32000);
        BOOST_TEST(c_q[hi] <   32000);
    }
}

namespace {

constexpr std::size_t kGruInputs = 3;
constexpr std::size_t kGruHidden = 4;

void floatGruReference(const float* x,
                       float* h_state,
                       const float* w_in,
                       const float* w_rec,
                       const float* bias)
{
    const std::size_t I = kGruInputs;
    const std::size_t H = kGruHidden;
    auto sig = [](float v){ return 1.0f / (1.0f + std::exp(-v)); };
    auto tnh = [](float v){ return std::tanh(v); };

    float r[H], z[H];
    float rh[H];
    float n[H];

    for (std::size_t gate = 0; gate < 2; ++gate)
    {
        const std::size_t g = gate; // r=0, z=1
        for (std::size_t hi = 0; hi < H; ++hi)
        {
            float acc = bias[g * H + hi];
            for (std::size_t j = 0; j < I; ++j)
                acc += w_in[g * H * I + hi * I + j] * x[j];
            for (std::size_t k = 0; k < H; ++k)
                acc += w_rec[g * H * H + hi * H + k] * h_state[k];
            const float s = sig(acc);
            if (gate == 0) r[hi] = s;
            else           z[hi] = s;
        }
    }

    for (std::size_t k = 0; k < H; ++k)
    {
        rh[k] = r[k] * h_state[k];
    }

    for (std::size_t hi = 0; hi < H; ++hi)
    {
        float acc = bias[2 * H + hi];
        for (std::size_t j = 0; j < I; ++j)
            acc += w_in[2 * H * I + hi * I + j] * x[j];
        for (std::size_t k = 0; k < H; ++k)
            acc += w_rec[2 * H * H + hi * H + k] * rh[k];
        n[hi] = tnh(acc);
    }

    for (std::size_t hi = 0; hi < H; ++hi)
    {
        h_state[hi] = (1.0f - z[hi]) * n[hi] + z[hi] * h_state[hi];
    }
}

void fillGruWeights(float* w_in, float* w_rec, float* bias)
{
    for (std::size_t g = 0; g < 3; ++g)
    {
        for (std::size_t hi = 0; hi < kGruHidden; ++hi)
        {
            for (std::size_t j = 0; j < kGruInputs; ++j)
            {
                const std::size_t idx = g * kGruHidden * kGruInputs +
                                        hi * kGruInputs + j;
                const int32_t mod = static_cast<int32_t>(idx % 7);
                w_in[idx] = 0.09f * static_cast<float>(mod - 3);
            }
            for (std::size_t k = 0; k < kGruHidden; ++k)
            {
                const std::size_t idx = g * kGruHidden * kGruHidden +
                                        hi * kGruHidden + k;
                const int32_t mod = static_cast<int32_t>(idx % 5);
                w_rec[idx] = 0.07f * static_cast<float>(mod - 2);
            }
            const std::size_t bidx = g * kGruHidden + hi;
            const int32_t mod = static_cast<int32_t>(bidx % 3);
            bias[bidx] = 0.04f * static_cast<float>(mod - 1);
        }
    }
}

} // namespace

BOOST_AUTO_TEST_CASE(qgru_single_step_parity_with_float_reference)
{
    constexpr std::size_t I = kGruInputs;
    constexpr std::size_t H = kGruHidden;

    float w_in [3 * H * I];
    float w_rec[3 * H * H];
    float bias [3 * H];
    fillGruWeights(w_in, w_rec, bias);

    float x_ref[I] = { 0.4f, -0.2f, 0.6f };
    float h_ref[H] = { 0.0f, 0.0f, 0.0f, 0.0f };
    floatGruReference(x_ref, h_ref, w_in, w_rec, bias);

    const float x_scale   = 1.0f / 127.0f;
    const float h_scale   = 1.0f / 127.0f;
    const float lut_scale = 8.0f / 127.0f;

    QGRUScales sc;
    sc.input_scale     = x_scale;
    sc.hidden_scale    = h_scale;
    sc.lut_input_scale = lut_scale;
    for (std::size_t g = 0; g < 3; ++g)
    {
        sc.w_input_scale[g] =
            absmax(w_in  + g * H * I, H * I) / 127.0f;
        sc.w_recurrent_scale[g] =
            absmax(w_rec + g * H * H, H * H) / 127.0f;
    }

    QGRUParams p;
    buildQGRUParams(sc, p);

    int32_t biases_q[3 * H];
    quantizeQGRUBiases(bias, H, lut_scale, biases_q);

    int8_t w_in_q [3 * H * I];
    int8_t w_rec_q[3 * H * H];
    for (std::size_t g = 0; g < 3; ++g)
    {
        quantizeSymmetricWeights(w_in  + g * H * I,
                                 w_in_q + g * H * I, H * I,
                                 sc.w_input_scale[g]);
        quantizeSymmetricWeights(w_rec + g * H * H,
                                 w_rec_q + g * H * H, H * H,
                                 sc.w_recurrent_scale[g]);
    }

    int8_t sigmoid_lut[256], tanh_lut[256];
    buildQSigmoidLUT(lut_scale, 0, 1.0f / 256.0f, -128, sigmoid_lut);
    buildQTanhLUT   (lut_scale, 0, 1.0f / 128.0f,    0, tanh_lut);

    tinymind::QGRUCell<int8_t, int8_t, int32_t, int8_t, int8_t, I, H> cell;
    cell.w_input     = w_in_q;
    cell.w_recurrent = w_rec_q;
    cell.biases      = biases_q;
    cell.input_zero_point  = 0;
    cell.hidden_zero_point = 0;
    for (std::size_t g = 0; g < 3; ++g)
    {
        cell.input_to_lut_multiplier   [g] = p.input_to_lut_multiplier[g];
        cell.input_to_lut_shift        [g] = p.input_to_lut_shift     [g];
        cell.recurrent_to_lut_multiplier[g] = p.recurrent_to_lut_multiplier[g];
        cell.recurrent_to_lut_shift    [g] = p.recurrent_to_lut_shift     [g];
    }
    cell.sigmoid_lut                    = sigmoid_lut;
    cell.tanh_lut                       = tanh_lut;
    cell.r_times_h_multiplier           = p.r_times_h_multiplier;
    cell.r_times_h_shift                = p.r_times_h_shift;
    cell.one_minus_z_times_n_multiplier = p.one_minus_z_times_n_multiplier;
    cell.one_minus_z_times_n_shift      = p.one_minus_z_times_n_shift;
    cell.z_times_h_multiplier           = p.z_times_h_multiplier;
    cell.z_times_h_shift                = p.z_times_h_shift;
    cell.output_qmin                    = -127;
    cell.output_qmax                    =  127;

    int8_t x_q[I];
    quantizeBuffer<int8_t>(x_ref, x_q, I, x_scale, 0, -128, 127);
    int8_t h_q[H] = {0, 0, 0, 0};
    cell.forward(x_q, h_q);

    float max_h_err = 0.0f;
    for (std::size_t hi = 0; hi < H; ++hi)
    {
        const float h_back = dequantize<int8_t>(h_q[hi], h_scale, 0);
        const float e = std::fabs(h_back - h_ref[hi]);
        if (e > max_h_err) max_h_err = e;
    }
    BOOST_TEST(max_h_err < 0.05f);
}

// ----------------------------------------------------------------------------
// QCfC (closed-form continuous-time) single-step parity vs a float reference.
// ----------------------------------------------------------------------------
namespace {

constexpr std::size_t kCfcInputs   = 2;
constexpr std::size_t kCfcHidden   = 3;
constexpr std::size_t kCfcBackbone = 4;

void fillCfcWeights(float* w_bin, float* w_bh,
                    float* w_ff1, float* w_ff2, float* w_ta, float* w_tb,
                    float* b_bb, float* b_ff1, float* b_ff2,
                    float* b_a, float* b_b)
{
    // Deterministic small weights so tanh stays in its near-linear range and
    // the int8 grid resolves the activations cleanly.
    unsigned s = 24601u;
    auto nxt = [&s]() {
        s = s * 1103515245u + 12345u;
        return 0.30f * ((static_cast<float>((s >> 16) & 0x7fff) / 32767.0f) - 0.5f);
    };
    for (std::size_t i = 0; i < kCfcBackbone * kCfcInputs; ++i) w_bin[i] = nxt();
    for (std::size_t i = 0; i < kCfcBackbone * kCfcHidden; ++i) w_bh[i]  = nxt();
    for (std::size_t i = 0; i < kCfcHidden * kCfcBackbone; ++i) { w_ff1[i]=nxt(); w_ff2[i]=nxt(); w_ta[i]=nxt(); w_tb[i]=nxt(); }
    for (std::size_t i = 0; i < kCfcBackbone; ++i) b_bb[i] = nxt();
    for (std::size_t i = 0; i < kCfcHidden; ++i) { b_ff1[i]=nxt(); b_ff2[i]=nxt(); b_a[i]=nxt(); b_b[i]=nxt(); }
}

void floatCfcReference(const float* x, float* h_state, float ts,
                       const float* w_bin, const float* w_bh,
                       const float* w_ff1, const float* w_ff2,
                       const float* w_ta, const float* w_tb,
                       const float* b_bb, const float* b_ff1, const float* b_ff2,
                       const float* b_a, const float* b_b)
{
    const std::size_t I = kCfcInputs, H = kCfcHidden, BB = kCfcBackbone;
    auto sig = [](float v){ return 1.0f / (1.0f + std::exp(-v)); };

    float x1[BB];
    for (std::size_t u = 0; u < BB; ++u)
    {
        float z = b_bb[u];
        for (std::size_t j = 0; j < I; ++j) z += w_bin[u * I + j] * x[j];
        for (std::size_t k = 0; k < H; ++k) z += w_bh[u * H + k] * h_state[k];
        x1[u] = std::tanh(z);
    }
    float out[H];
    for (std::size_t i = 0; i < H; ++i)
    {
        float a1 = b_ff1[i], a2 = b_ff2[i], aA = b_a[i], aB = b_b[i];
        for (std::size_t u = 0; u < BB; ++u)
        {
            a1 += w_ff1[i * BB + u] * x1[u];
            a2 += w_ff2[i * BB + u] * x1[u];
            aA += w_ta [i * BB + u] * x1[u];
            aB += w_tb [i * BB + u] * x1[u];
        }
        const float ff1 = std::tanh(a1);
        const float ff2 = std::tanh(a2);
        const float t   = sig(aA * ts + aB);
        out[i] = (1.0f - t) * ff1 + t * ff2;
    }
    for (std::size_t i = 0; i < H; ++i) h_state[i] = out[i];
}

} // namespace


// ---------------------------------------------------------------------------
// Quantized ANFIS (cpp/qanfis.hpp)
// ---------------------------------------------------------------------------

namespace {

constexpr std::size_t kQAnfisInputs = 2;
constexpr std::size_t kQAnfisMfs    = 2;
constexpr std::size_t kQAnfisRules  = 4;

// Bell {a, c} per (input, membership function).
const double kQAnfisPremise[kQAnfisInputs * kQAnfisMfs * 2] = {
    0.5, 0.0,  0.5, 1.0,
    0.5, 0.0,  0.5, 1.0
};
const uint8_t kQAnfisRuleTable[kQAnfisRules * kQAnfisInputs] = {
    0, 0,  0, 1,  1, 0,  1, 1
};
const double kQAnfisConsequent[kQAnfisRules * (kQAnfisInputs + 1)] = {
     1.0,  0.5, 0.1,
    -0.5,  1.0, 0.2,
     0.7, -0.3, 0.0,
     0.2,  0.2, 0.5
};

typedef tinymind::GeneralizedBellMembershipFunction<double, 1> QAnfisMf;
typedef tinymind::Anfis<double, kQAnfisInputs, kQAnfisMfs, kQAnfisRules,
                        QAnfisMf, true, 1> QAnfisReference;
typedef tinymind::QAnfis<int8_t, int8_t, uint16_t, int32_t, int8_t,
                         kQAnfisInputs, kQAnfisMfs, kQAnfisRules> QAnfisType;

struct QAnfisFixture
{
    static constexpr float   kInScale   = 2.0f / 255.0f;
    static constexpr int32_t kInZp      = -128;
    static constexpr float   kOutScale  = 4.0f / 255.0f;
    static constexpr int32_t kOutZp     = -128;

    std::vector<uint16_t>                  lut;
    std::vector<int8_t>                    weights;
    std::vector<int32_t>                   biases;
    std::vector<tinymind::QAnfisRuleScale> scales;
    QAnfisType                             layer;

    QAnfisFixture()
        : lut(QAnfisType::GradeLutSize),
          weights(QAnfisType::WeightsSize),
          biases(kQAnfisRules),
          scales(kQAnfisRules),
          layer()
    {
        const float consequentScale = 4.0f / static_cast<float>(1 << 20);

        for (std::size_t i = 0; i < kQAnfisInputs; ++i)
        {
            for (std::size_t j = 0; j < kQAnfisMfs; ++j)
            {
                const double* p = &kQAnfisPremise[((i * kQAnfisMfs) + j) * 2];
                tinymind::buildQAnfisGradeLUT<uint16_t>(
                    kInScale, kInZp,
                    [p](float x) { const double xv = x; return QAnfisMf::evaluate(p, xv); },
                    &lut[((i * kQAnfisMfs) + j) * 256]);
            }
        }

        float coefficients[kQAnfisRules * kQAnfisInputs];
        float constants[kQAnfisRules];
        for (std::size_t r = 0; r < kQAnfisRules; ++r)
        {
            for (std::size_t i = 0; i < kQAnfisInputs; ++i)
            {
                coefficients[(r * kQAnfisInputs) + i] =
                    static_cast<float>(kQAnfisConsequent[(r * (kQAnfisInputs + 1)) + i]);
            }
            constants[r] = static_cast<float>(
                kQAnfisConsequent[(r * (kQAnfisInputs + 1)) + kQAnfisInputs]);
        }

        tinymind::buildQAnfisConsequents<int8_t>(
            coefficients, constants, kQAnfisRules, kQAnfisInputs,
            kInScale, consequentScale,
            weights.data(), biases.data(), scales.data());

        layer.grade_lut   = lut.data();
        layer.rule_table  = kQAnfisRuleTable;
        layer.weights     = weights.data();
        layer.biases      = biases.data();
        layer.rule_scales = scales.data();
        layer.output_requantizer =
            tinymind::buildQAnfisOutputRequantizer<int8_t>(consequentScale, kOutScale, kOutZp);
        layer.input_zero_point = static_cast<int8_t>(kInZp);
    }

    int8_t quantizeInput(double x) const
    {
        long v = std::lround(x / static_cast<double>(kInScale)) + kInZp;
        if (v < -128) { v = -128; }
        if (v >  127) { v =  127; }
        return static_cast<int8_t>(v);
    }

    double dequantizeOutput(int8_t q) const
    {
        return static_cast<double>(kOutScale) *
               (static_cast<double>(q) - static_cast<double>(kOutZp));
    }
};

} // namespace

BOOST_AUTO_TEST_CASE(qanfis_parity_with_float_reference)
{
    // The int8 ANFIS must track the float layer to within the output quantum:
    // an int8 output physically cannot represent the answer more finely.
    QAnfisFixture fx;
    QAnfisReference reference(kQAnfisPremise, kQAnfisRuleTable, kQAnfisConsequent);

    double maxGap = 0.0;
    std::size_t compared = 0;

    for (int a = 0; a <= 20; ++a)
    {
        for (int b = 0; b <= 20; ++b)
        {
            const double x[kQAnfisInputs] = {a * 0.1, b * 0.1};
            double expected[1];
            reference.forward(x, expected);

            if (reference.getTotalFiringStrength() <= 0.0)
            {
                continue;
            }

            int8_t xq[kQAnfisInputs];
            for (std::size_t i = 0; i < kQAnfisInputs; ++i)
            {
                xq[i] = fx.quantizeInput(x[i]);
            }

            const double actual = fx.dequantizeOutput(fx.layer.forward(xq));
            const double gap = std::fabs(actual - expected[0]);
            if (gap > maxGap) { maxGap = gap; }
            ++compared;
        }
    }

    BOOST_TEST(compared > 400u);
    BOOST_TEST(maxGap < 2.0 * static_cast<double>(QAnfisFixture::kOutScale));
}

BOOST_AUTO_TEST_CASE(qanfis_grade_lut_is_monotone_about_the_peak)
{
    // A bell peaks at its center: grades must rise to the peak and fall after.
    // This pins the LUT builder's indexing convention -- an off-by-one in the
    // zero-point handling would shift or mirror the curve.
    std::vector<uint16_t> lut(256);
    const double params[2] = {0.5, 1.0};   // width 0.5, centered at 1.0
    tinymind::buildQAnfisGradeLUT<uint16_t>(
        2.0f / 255.0f, -128,
        [&params](float x) { const double xv = x; return QAnfisMf::evaluate(params, xv); },
        lut.data());

    std::size_t peak = 0;
    for (std::size_t i = 1; i < 256; ++i)
    {
        if (lut[i] > lut[peak]) { peak = i; }
    }

    // Center 1.0 on a [0, 2] input grid lands mid-table.
    BOOST_TEST(peak > 100u);
    BOOST_TEST(peak < 156u);
    BOOST_TEST(lut[peak] > 60000u);          // mu ~ 1 at the center

    for (std::size_t i = 1; i <= peak; ++i)
    {
        BOOST_TEST(lut[i] >= lut[i - 1]);
    }
    for (std::size_t i = peak + 1; i < 256; ++i)
    {
        BOOST_TEST(lut[i] <= lut[i - 1]);
    }
}

BOOST_AUTO_TEST_CASE(qanfis_no_rule_fires_returns_zero_point)
{
    // Outside every membership function's support nothing fires. The layer
    // must emit the output zero point rather than divide by zero.
    QAnfisFixture fx;

    // Far outside the [0, 2] grid the bells were built over.
    int8_t xq[kQAnfisInputs] = {127, 127};

    std::vector<uint16_t> deadLut(QAnfisType::GradeLutSize, 0u);
    QAnfisType dead = fx.layer;
    dead.grade_lut = deadLut.data();

    BOOST_TEST(dead.forward(xq) == dead.output_requantizer.zero_point);
}

BOOST_AUTO_TEST_CASE(qanfis_dont_care_antecedent_contributes_unity)
{
    // A don't-care antecedent must drop its input from the product entirely,
    // matching cpp/anfis.hpp. Compare a rule table whose second antecedent is
    // don't-care against one whose second membership function is identically 1.
    QAnfisFixture fx;

    const uint8_t dontCareRules[kQAnfisRules * kQAnfisInputs] = {
        0, tinymind::QAnfisDontCare,
        0, tinymind::QAnfisDontCare,
        1, tinymind::QAnfisDontCare,
        1, tinymind::QAnfisDontCare
    };

    QAnfisType layer = fx.layer;
    layer.rule_table = dontCareRules;

    const int8_t xq[kQAnfisInputs] = {0, 0};

    // Rule 0's strength must equal input 0's grade alone.
    const std::size_t idx =
        (0 * kQAnfisMfs + 0) * 256u + tinymind::qAnfisGradeIndex(0);
    BOOST_TEST(layer.firingStrength(xq, 0) ==
               static_cast<uint32_t>(fx.lut[idx]));
}

BOOST_AUTO_TEST_CASE(qanfis_firing_strength_bails_on_a_zero_grade)
{
    // The product t-norm must short-circuit: one zero grade zeroes the rule.
    QAnfisFixture fx;

    std::vector<uint16_t> lut = fx.lut;
    // Force input 1's membership function 0 to zero everywhere.
    for (std::size_t k = 0; k < 256; ++k)
    {
        lut[((1 * kQAnfisMfs) + 0) * 256 + k] = 0u;
    }

    QAnfisType layer = fx.layer;
    layer.grade_lut = lut.data();

    const int8_t xq[kQAnfisInputs] = {0, 0};
    // Rule 0 is {mf0, mf0}, so it reads the zeroed table and must die.
    BOOST_TEST(layer.firingStrength(xq, 0) == 0u);
}

BOOST_AUTO_TEST_CASE(qcfc_single_step_parity_with_float_reference)
{
    constexpr std::size_t I = kCfcInputs, H = kCfcHidden, BB = kCfcBackbone;
    const float ts = 1.5f;

    float w_bin[BB * I], w_bh[BB * H];
    float w_ff1[H * BB], w_ff2[H * BB], w_ta[H * BB], w_tb[H * BB];
    float b_bb[BB], b_ff1[H], b_ff2[H], b_a[H], b_b[H];
    fillCfcWeights(w_bin, w_bh, w_ff1, w_ff2, w_ta, w_tb, b_bb, b_ff1, b_ff2, b_a, b_b);

    float x_ref[I] = { 0.5f, -0.3f };
    float h_ref[H] = { 0.0f, 0.0f, 0.0f };
    floatCfcReference(x_ref, h_ref, ts, w_bin, w_bh, w_ff1, w_ff2, w_ta, w_tb,
                      b_bb, b_ff1, b_ff2, b_a, b_b);

    const float x_scale = 1.0f / 127.0f, h_scale = 1.0f / 127.0f;
    const float lut_scale = 8.0f / 127.0f;

    QCfCScales sc;
    sc.input_scale  = x_scale;
    sc.hidden_scale = h_scale;
    sc.lut_input_scale = lut_scale;
    sc.w_backbone_input_scale  = absmax(w_bin, BB * I) / 127.0f;
    sc.w_backbone_hidden_scale = absmax(w_bh,  BB * H) / 127.0f;
    sc.w_ff1_scale    = absmax(w_ff1, H * BB) / 127.0f;
    sc.w_ff2_scale    = absmax(w_ff2, H * BB) / 127.0f;
    sc.w_time_a_scale = absmax(w_ta,  H * BB) / 127.0f;
    sc.w_time_b_scale = absmax(w_tb,  H * BB) / 127.0f;
    sc.ts = static_cast<double>(ts);

    QCfCParams p;
    buildQCfCParams(sc, p);

    int32_t b_bb_q[BB], b_ff1_q[H], b_ff2_q[H], b_time_q[H];
    quantizeQCfCBias(b_bb,  BB, lut_scale, b_bb_q);
    quantizeQCfCBias(b_ff1, H,  lut_scale, b_ff1_q);
    quantizeQCfCBias(b_ff2, H,  lut_scale, b_ff2_q);
    quantizeQCfCTimeBias(b_a, b_b, H, sc.ts, lut_scale, b_time_q);

    int8_t w_bin_q[BB * I], w_bh_q[BB * H];
    int8_t w_ff1_q[H * BB], w_ff2_q[H * BB], w_ta_q[H * BB], w_tb_q[H * BB];
    quantizeSymmetricWeights(w_bin, w_bin_q, BB * I, sc.w_backbone_input_scale);
    quantizeSymmetricWeights(w_bh,  w_bh_q,  BB * H, sc.w_backbone_hidden_scale);
    quantizeSymmetricWeights(w_ff1, w_ff1_q, H * BB, sc.w_ff1_scale);
    quantizeSymmetricWeights(w_ff2, w_ff2_q, H * BB, sc.w_ff2_scale);
    quantizeSymmetricWeights(w_ta,  w_ta_q,  H * BB, sc.w_time_a_scale);
    quantizeSymmetricWeights(w_tb,  w_tb_q,  H * BB, sc.w_time_b_scale);

    int8_t sigmoid_lut[256], tanh_lut[256];
    buildQSigmoidLUT(lut_scale, 0, 1.0f / 256.0f, -128, sigmoid_lut);
    buildQTanhLUT   (lut_scale, 0, 1.0f / 128.0f,    0, tanh_lut);

    tinymind::QCfCCell<int8_t, int8_t, int32_t, int8_t, I, H, BB> cell;
    cell.w_backbone_input  = w_bin_q;
    cell.w_backbone_hidden = w_bh_q;
    cell.b_backbone        = b_bb_q;
    cell.w_ff1 = w_ff1_q; cell.w_ff2 = w_ff2_q;
    cell.w_time_a = w_ta_q; cell.w_time_b = w_tb_q;
    cell.b_ff1 = b_ff1_q; cell.b_ff2 = b_ff2_q; cell.b_time = b_time_q;
    cell.input_zero_point = 0; cell.hidden_zero_point = 0;
    cell.backbone_input_multiplier  = p.backbone_input_multiplier;
    cell.backbone_input_shift       = p.backbone_input_shift;
    cell.backbone_hidden_multiplier = p.backbone_hidden_multiplier;
    cell.backbone_hidden_shift      = p.backbone_hidden_shift;
    cell.ff1_multiplier = p.ff1_multiplier; cell.ff1_shift = p.ff1_shift;
    cell.ff2_multiplier = p.ff2_multiplier; cell.ff2_shift = p.ff2_shift;
    cell.time_a_multiplier = p.time_a_multiplier; cell.time_a_shift = p.time_a_shift;
    cell.time_b_multiplier = p.time_b_multiplier; cell.time_b_shift = p.time_b_shift;
    cell.sigmoid_lut = sigmoid_lut; cell.tanh_lut = tanh_lut;
    cell.one_minus_t_times_ff1_multiplier = p.one_minus_t_times_ff1_multiplier;
    cell.one_minus_t_times_ff1_shift      = p.one_minus_t_times_ff1_shift;
    cell.t_times_ff2_multiplier = p.t_times_ff2_multiplier;
    cell.t_times_ff2_shift      = p.t_times_ff2_shift;
    cell.output_qmin = -127; cell.output_qmax = 127;

    int8_t x_q[I];
    quantizeBuffer<int8_t>(x_ref, x_q, I, x_scale, 0, -128, 127);
    int8_t h_q[H] = {0, 0, 0};
    cell.forward(x_q, h_q);

    float max_h_err = 0.0f;
    for (std::size_t hi = 0; hi < H; ++hi)
    {
        const float h_back = dequantize<int8_t>(h_q[hi], h_scale, 0);
        const float e = std::fabs(h_back - h_ref[hi]);
        if (e > max_h_err) max_h_err = e;
    }
    BOOST_TEST(max_h_err < 0.06f);
}

namespace {

// Fully-wired QCfCCell over caller-owned buffers, built from float weights.
// Shared by the clamp-saturation and multi-step tests.
struct QCfCHarness
{
    static const std::size_t I = kCfcInputs, H = kCfcHidden, BB = kCfcBackbone;
    float w_bin[BB * I], w_bh[BB * H];
    float w_ff1[H * BB], w_ff2[H * BB], w_ta[H * BB], w_tb[H * BB];
    float b_bb[BB], b_ff1[H], b_ff2[H], b_a[H], b_b[H];
    int8_t w_bin_q[BB * I], w_bh_q[BB * H];
    int8_t w_ff1_q[H * BB], w_ff2_q[H * BB], w_ta_q[H * BB], w_tb_q[H * BB];
    int32_t b_bb_q[BB], b_ff1_q[H], b_ff2_q[H], b_time_q[H];
    int8_t sigmoid_lut[256], tanh_lut[256];
    float x_scale, h_scale;
    tinymind::QCfCCell<int8_t, int8_t, int32_t, int8_t, kCfcInputs, kCfcHidden, kCfcBackbone> cell;

    void build(double ts)
    {
        fillCfcWeights(w_bin, w_bh, w_ff1, w_ff2, w_ta, w_tb, b_bb, b_ff1, b_ff2, b_a, b_b);
        x_scale = 1.0f / 127.0f; h_scale = 1.0f / 127.0f;
        const float lut_scale = 8.0f / 127.0f;

        QCfCScales sc;
        sc.input_scale = x_scale; sc.hidden_scale = h_scale; sc.lut_input_scale = lut_scale;
        sc.w_backbone_input_scale  = absmax(w_bin, BB * I) / 127.0f;
        sc.w_backbone_hidden_scale = absmax(w_bh,  BB * H) / 127.0f;
        sc.w_ff1_scale = absmax(w_ff1, H * BB) / 127.0f;
        sc.w_ff2_scale = absmax(w_ff2, H * BB) / 127.0f;
        sc.w_time_a_scale = absmax(w_ta, H * BB) / 127.0f;
        sc.w_time_b_scale = absmax(w_tb, H * BB) / 127.0f;
        sc.ts = ts;

        QCfCParams pp; buildQCfCParams(sc, pp);
        quantizeQCfCBias(b_bb,  BB, lut_scale, b_bb_q);
        quantizeQCfCBias(b_ff1, H,  lut_scale, b_ff1_q);
        quantizeQCfCBias(b_ff2, H,  lut_scale, b_ff2_q);
        quantizeQCfCTimeBias(b_a, b_b, H, sc.ts, lut_scale, b_time_q);
        quantizeSymmetricWeights(w_bin, w_bin_q, BB * I, sc.w_backbone_input_scale);
        quantizeSymmetricWeights(w_bh,  w_bh_q,  BB * H, sc.w_backbone_hidden_scale);
        quantizeSymmetricWeights(w_ff1, w_ff1_q, H * BB, sc.w_ff1_scale);
        quantizeSymmetricWeights(w_ff2, w_ff2_q, H * BB, sc.w_ff2_scale);
        quantizeSymmetricWeights(w_ta,  w_ta_q,  H * BB, sc.w_time_a_scale);
        quantizeSymmetricWeights(w_tb,  w_tb_q,  H * BB, sc.w_time_b_scale);
        buildQSigmoidLUT(lut_scale, 0, 1.0f / 256.0f, -128, sigmoid_lut);
        buildQTanhLUT   (lut_scale, 0, 1.0f / 128.0f,    0, tanh_lut);

        cell.w_backbone_input = w_bin_q; cell.w_backbone_hidden = w_bh_q; cell.b_backbone = b_bb_q;
        cell.w_ff1 = w_ff1_q; cell.w_ff2 = w_ff2_q; cell.w_time_a = w_ta_q; cell.w_time_b = w_tb_q;
        cell.b_ff1 = b_ff1_q; cell.b_ff2 = b_ff2_q; cell.b_time = b_time_q;
        cell.input_zero_point = 0; cell.hidden_zero_point = 0;
        cell.backbone_input_multiplier = pp.backbone_input_multiplier;
        cell.backbone_input_shift      = pp.backbone_input_shift;
        cell.backbone_hidden_multiplier = pp.backbone_hidden_multiplier;
        cell.backbone_hidden_shift      = pp.backbone_hidden_shift;
        cell.ff1_multiplier = pp.ff1_multiplier; cell.ff1_shift = pp.ff1_shift;
        cell.ff2_multiplier = pp.ff2_multiplier; cell.ff2_shift = pp.ff2_shift;
        cell.time_a_multiplier = pp.time_a_multiplier; cell.time_a_shift = pp.time_a_shift;
        cell.time_b_multiplier = pp.time_b_multiplier; cell.time_b_shift = pp.time_b_shift;
        cell.sigmoid_lut = sigmoid_lut; cell.tanh_lut = tanh_lut;
        cell.one_minus_t_times_ff1_multiplier = pp.one_minus_t_times_ff1_multiplier;
        cell.one_minus_t_times_ff1_shift      = pp.one_minus_t_times_ff1_shift;
        cell.t_times_ff2_multiplier = pp.t_times_ff2_multiplier;
        cell.t_times_ff2_shift      = pp.t_times_ff2_shift;
        cell.output_qmin = -127; cell.output_qmax = 127;
    }
};

} // namespace

// Output clamp: a narrow [qmin, qmax] window saturates the interpolation
// result -- exercises the QCfCCell h_new clamp branches.
BOOST_AUTO_TEST_CASE(qcfc_output_clamp_saturates)
{
    QCfCHarness hz; hz.build(1.5);

    float x_ref[QCfCHarness::I] = { 0.9f, -0.9f };
    int8_t x_q[QCfCHarness::I];
    quantizeBuffer<int8_t>(x_ref, x_q, QCfCHarness::I, hz.x_scale, 0, -128, 127);

    // Unclamped reference.
    hz.cell.output_qmin = -127; hz.cell.output_qmax = 127;
    int8_t wide[QCfCHarness::H] = {0, 0, 0};
    hz.cell.forward(x_q, wide);

    int wmin = wide[0], wmax = wide[0];
    for (std::size_t i = 1; i < QCfCHarness::H; ++i)
    { if (wide[i] < wmin) wmin = wide[i]; if (wide[i] > wmax) wmax = wide[i]; }
    BOOST_TEST(wmax > wmin);   // spread required so a narrow window actually clamps

    const int8_t lo = static_cast<int8_t>(wmin + 1);
    const int8_t hi = static_cast<int8_t>(wmax - 1);
    hz.cell.output_qmin = lo; hz.cell.output_qmax = hi;
    int8_t narrow[QCfCHarness::H] = {0, 0, 0};
    hz.cell.forward(x_q, narrow);

    int changed = 0;
    for (std::size_t i = 0; i < QCfCHarness::H; ++i)
    {
        int expect = wide[i];
        if (expect < lo) expect = lo;
        if (expect > hi) expect = hi;
        BOOST_TEST(static_cast<int>(narrow[i]) == expect);
        if (narrow[i] != wide[i]) ++changed;
    }
    BOOST_TEST(changed >= 1);   // the clamp actually fired
}

// Multi-step stability: 64 recurrent steps stay int8-bounded and track a float
// CfC reference (drift bound), the QCfC analogue of the QLSTM long-sequence test.
BOOST_AUTO_TEST_CASE(qcfc_multistep_tracks_float_reference)
{
    QCfCHarness hz; hz.build(1.5);

    float x_ref[QCfCHarness::I] = { 0.5f, -0.3f };
    int8_t x_q[QCfCHarness::I];
    quantizeBuffer<int8_t>(x_ref, x_q, QCfCHarness::I, hz.x_scale, 0, -128, 127);

    float  h_f[QCfCHarness::H] = {0, 0, 0};
    int8_t h_q[QCfCHarness::H] = {0, 0, 0};
    float max_err = 0.0f;
    for (int t = 0; t < 64; ++t)
    {
        floatCfcReference(x_ref, h_f, 1.5f, hz.w_bin, hz.w_bh, hz.w_ff1, hz.w_ff2,
                          hz.w_ta, hz.w_tb, hz.b_bb, hz.b_ff1, hz.b_ff2, hz.b_a, hz.b_b);
        hz.cell.forward(x_q, h_q);
        for (std::size_t i = 0; i < QCfCHarness::H; ++i)
        {
            BOOST_TEST(h_q[i] >= -127);     // bounded, no int8 overflow
            BOOST_TEST(h_q[i] <= 127);
            const float hb = dequantize<int8_t>(h_q[i], hz.h_scale, 0);
            max_err = std::fmax(max_err, std::fabs(hb - h_f[i]));
        }
    }
    BOOST_TEST(max_err < 0.1f);    // int8 recurrent drift over 64 steps
}

// QAvgPool/QGlobalAvgPool round helper: the divide-by-zero guard returns 0
// (degenerate empty window) rather than dividing.
BOOST_AUTO_TEST_CASE(qpool_rounded_divide_zero_denominator)
{
    BOOST_TEST(tinymind::detail::roundedDivide(7, 0) == 0);
    BOOST_TEST(tinymind::detail::roundedDivide(-7, 0) == 0);
    BOOST_TEST(tinymind::detail::roundedDivide(5, 2) == 3);    // half away from zero
    BOOST_TEST(tinymind::detail::roundedDivide(-5, 2) == -3);
}

// QLayerNorm1D variance saturation: with wide (int32) input storage the per-row
// sum of squared deviations / N can exceed INT32_MAX, exercising the int64->
// int32 clamp on var_q (unreachable with the int8 deployable config).
BOOST_AUTO_TEST_CASE(qlayernorm_variance_saturates_int32)
{
    typedef tinymind::QLayerNorm1D<int32_t, int8_t, 1, 4> LN;
    int16_t gamma[4] = { 16384, 16384, 16384, 16384 };   // Q1.14 == 1.0
    int32_t beta[4]  = { 0, 0, 0, 0 };

    LN ln;
    ln.gamma = gamma; ln.beta = beta;
    ln.epsilon_q = 1;
    ln.output_multiplier = static_cast<int32_t>(1) << 30;
    ln.output_shift = 0;
    ln.output_zero_point = 0; ln.qmin = -128; ln.qmax = 127;

    // Mean 0, huge deviations: ssum/N = 1e12 > INT32_MAX -> var_q clamps.
    int32_t in[4]  = { 1000000, -1000000, 1000000, -1000000 };
    int8_t  out[4] = { 0, 0, 0, 0 };
    ln.forward(in, out);
    for (int i = 0; i < 4; ++i)
    {
        BOOST_TEST(out[i] >= -128);
        BOOST_TEST(out[i] <= 127);
    }
}

// ============================================================================
// Phase 13 -- QFFT1D, QAttention1D (linear), QAttentionSoftmax1D, QMHA.
// ============================================================================

namespace {

// Naive float DFT (no FFT) used as the bit-exact ground truth for the
// quantized FFT magnitude-spectrum parity test. O(N^2) but N is small here.
template<std::size_t N>
void naiveFloatDFT(const float* in_real, const float* in_imag,
                   float* out_real, float* out_imag)
{
    const double two_pi = 6.283185307179586476925286766559;
    for (std::size_t k = 0; k < N; ++k)
    {
        double sum_r = 0.0;
        double sum_i = 0.0;
        for (std::size_t n = 0; n < N; ++n)
        {
            const double phase = -two_pi * static_cast<double>(k) *
                                  static_cast<double>(n) /
                                  static_cast<double>(N);
            const double c = std::cos(phase);
            const double s = std::sin(phase);
            sum_r += static_cast<double>(in_real[n]) * c -
                     static_cast<double>(in_imag[n]) * s;
            sum_i += static_cast<double>(in_real[n]) * s +
                     static_cast<double>(in_imag[n]) * c;
        }
        out_real[k] = static_cast<float>(sum_r);
        out_imag[k] = static_cast<float>(sum_i);
    }
}

constexpr std::size_t kQFFTLen = 16;

// Float linear-attention (ReLU kernel) reference matching QAttention1D math.
template<std::size_t S, std::size_t E, std::size_t P>
void floatLinearAttentionReference(const float* x, const float* w,
                                   const float* b, float* y)
{
    float q[S * P], k[S * P], v[S * P], kv[P * P];

    const float* w_q = w;
    const float* w_k = w + E * P;
    const float* w_v = w + 2 * E * P;
    const float* b_q = b;
    const float* b_k = b + P;
    const float* b_v = b + 2 * P;

    for (std::size_t t = 0; t < S; ++t)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            float aq = b_q[p];
            float ak = b_k[p];
            float av = b_v[p];
            for (std::size_t e = 0; e < E; ++e)
            {
                aq += w_q[e * P + p] * x[t * E + e];
                ak += w_k[e * P + p] * x[t * E + e];
                av += w_v[e * P + p] * x[t * E + e];
            }
            q[t * P + p] = (aq < 0.0f) ? 0.0f : aq;
            k[t * P + p] = (ak < 0.0f) ? 0.0f : ak;
            v[t * P + p] = av;
        }
    }
    for (std::size_t i = 0; i < P; ++i)
    {
        for (std::size_t j = 0; j < P; ++j)
        {
            float a = 0.0f;
            for (std::size_t t = 0; t < S; ++t)
            {
                a += k[t * P + i] * v[t * P + j];
            }
            kv[i * P + j] = a;
        }
    }
    for (std::size_t t = 0; t < S; ++t)
    {
        for (std::size_t j = 0; j < P; ++j)
        {
            float a = 0.0f;
            for (std::size_t i = 0; i < P; ++i)
            {
                a += q[t * P + i] * kv[i * P + j];
            }
            y[t * P + j] = a;
        }
    }
}

// Float softmax-attention reference (with 1/sqrt(P) scaling). Matches the
// QAttentionSoftmax1D math exactly.
template<std::size_t S, std::size_t E, std::size_t P>
void floatSoftmaxAttentionReference(const float* x, const float* w,
                                    const float* b, float* y)
{
    float q[S * P], k[S * P], v[S * P], scores[S * S], attn[S * S];

    const float* w_q = w;
    const float* w_k = w + E * P;
    const float* w_v = w + 2 * E * P;
    const float* b_q = b;
    const float* b_k = b + P;
    const float* b_v = b + 2 * P;

    for (std::size_t t = 0; t < S; ++t)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            float aq = b_q[p];
            float ak = b_k[p];
            float av = b_v[p];
            for (std::size_t e = 0; e < E; ++e)
            {
                aq += w_q[e * P + p] * x[t * E + e];
                ak += w_k[e * P + p] * x[t * E + e];
                av += w_v[e * P + p] * x[t * E + e];
            }
            q[t * P + p] = aq;
            k[t * P + p] = ak;
            v[t * P + p] = av;
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(P));
    for (std::size_t i = 0; i < S; ++i)
    {
        for (std::size_t j = 0; j < S; ++j)
        {
            float a = 0.0f;
            for (std::size_t p = 0; p < P; ++p)
            {
                a += q[i * P + p] * k[j * P + p];
            }
            scores[i * S + j] = a * inv_sqrt;
        }
    }
    for (std::size_t i = 0; i < S; ++i)
    {
        float m = scores[i * S + 0];
        for (std::size_t j = 1; j < S; ++j)
        {
            if (scores[i * S + j] > m) m = scores[i * S + j];
        }
        float sum = 0.0f;
        for (std::size_t j = 0; j < S; ++j)
        {
            attn[i * S + j] = std::exp(scores[i * S + j] - m);
            sum += attn[i * S + j];
        }
        for (std::size_t j = 0; j < S; ++j)
        {
            attn[i * S + j] /= sum;
        }
    }
    for (std::size_t t = 0; t < S; ++t)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            float a = 0.0f;
            for (std::size_t s = 0; s < S; ++s)
            {
                a += attn[t * S + s] * v[s * P + p];
            }
            y[t * P + p] = a;
        }
    }
}

// Per-tensor symmetric quantization of a float buffer to int8.
void quantizeSymToI8(const float* src, std::size_t n,
                     float scale, int8_t* dst)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        long q = std::lround(static_cast<double>(src[i]) /
                             static_cast<double>(scale));
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        dst[i] = static_cast<int8_t>(q);
    }
}

float absmaxBuf(const float* buf, std::size_t n)
{
    float m = 0.0f;
    for (std::size_t i = 0; i < n; ++i)
    {
        const float a = (buf[i] < 0.0f) ? -buf[i] : buf[i];
        if (a > m) m = a;
    }
    return m;
}

} // namespace

BOOST_AUTO_TEST_CASE(qfft_twiddle_table_unit_circle)
{
    // The Q1.15 twiddle factors should satisfy cos^2 + sin^2 ~= 1 at every
    // index. Tolerance accounts for the 1 LSB rounding at int16.
    int16_t cos_t[kQFFTLen / 2];
    int16_t sin_t[kQFFTLen / 2];
    buildQFFTTwiddles(kQFFTLen, cos_t, sin_t);

    BOOST_TEST(cos_t[0] == 32767);  // cos(0)
    BOOST_TEST(sin_t[0] == 0);      // sin(0)
    // sin(-pi/2) * 32768 = -32768 survives the clamp: the twiddle table can
    // hold the Q1.15 corner, so q15Mul must handle a == b == -32768.
    BOOST_TEST(sin_t[kQFFTLen / 4] == -32768);

    for (std::size_t k = 0; k < kQFFTLen / 2; ++k)
    {
        const double c = static_cast<double>(cos_t[k]) / 32768.0;
        const double s = static_cast<double>(sin_t[k]) / 32768.0;
        const double mag = c * c + s * s;
        BOOST_TEST(std::fabs(mag - 1.0) < 1e-3);
    }
}

BOOST_AUTO_TEST_CASE(qfft_q15_mul_minus_one_squared_does_not_overflow)
{
    // (-1) * (-1) in Q1.15 is +32768 after the shift: one past int16, still
    // an int32, which is why q15Mul returns int32 and the butterfly
    // saturates its sums.
    BOOST_TEST(tinymind::qfft_detail::q15Mul(-32768, -32768) == 32768);
    BOOST_TEST(tinymind::qfft_detail::q15Mul(-32768, 32767) == -32767);

    // A full-scale negative DC input runs through every twiddle, including
    // the -32768 sine, and lands exactly in bin 0 (forward scales by 1/N).
    // The other bins are 0 up to the floor of the per-stage halving, which
    // can leave -1.
    int16_t cos_t[kQFFTLen / 2];
    int16_t sin_t[kQFFTLen / 2];
    buildQFFTTwiddles(kQFFTLen, cos_t, sin_t);
    tinymind::QFFT1D<kQFFTLen> fft;
    fft.twiddle_cos = cos_t;
    fft.twiddle_sin = sin_t;
    int16_t re[kQFFTLen];
    int16_t im[kQFFTLen];
    for (std::size_t i = 0; i < kQFFTLen; ++i)
    {
        re[i] = -32768;
        im[i] = -32768;
    }
    fft.forward(re, im);
    BOOST_TEST(re[0] == -32768);
    BOOST_TEST(im[0] == -32768);
    for (std::size_t k = 1; k < kQFFTLen; ++k)
    {
        BOOST_TEST((re[k] == 0 || re[k] == -1));
        BOOST_TEST((im[k] == 0 || im[k] == -1));
    }
}

BOOST_AUTO_TEST_CASE(qfft_bit_reversal_table_uses_the_narrowest_index)
{
    // The permutation table is flash: one byte per entry up to N = 256,
    // two up to 65536, never a 4- or 8-byte size_t for those lengths.
    typedef tinymind::qfft_detail::BitReversalTable<16, 4> T16;
    typedef tinymind::qfft_detail::BitReversalTable<256, 8> T256;
    typedef tinymind::qfft_detail::BitReversalTable<512, 9> T512;
    static_assert(sizeof(T16::IndexType) == 1, "N = 16 fits uint8_t");
    static_assert(sizeof(T256::IndexType) == 1, "N = 256 fits uint8_t");
    static_assert(sizeof(T512::IndexType) == 2, "N = 512 needs uint16_t");
    static_assert(sizeof(T256) == 256, "N = 256 table is 256 bytes");

    const T256 table;
    BOOST_TEST(static_cast<unsigned>(table.indices[1]) == 128u);
    BOOST_TEST(static_cast<unsigned>(table.indices[255]) == 255u);
    const T512 wide;
    BOOST_TEST(static_cast<unsigned>(wide.indices[1]) == 256u);
    BOOST_TEST(static_cast<unsigned>(wide.indices[2]) == 128u);
}

BOOST_AUTO_TEST_CASE(qfft_magnitude_spectrum_matches_float_reference)
{
    constexpr std::size_t N = kQFFTLen;

    // Sinusoidal input at bin 3. Real-valued (imag = 0). Amplitude 0.7 so
    // it never saturates the working int16 grid after the input scale.
    float in_real[N];
    float in_imag[N];
    const double two_pi = 6.283185307179586476925286766559;
    for (std::size_t n = 0; n < N; ++n)
    {
        in_real[n] = 0.7f * static_cast<float>(
            std::cos(two_pi * 3.0 * static_cast<double>(n) /
                     static_cast<double>(N)));
        in_imag[n] = 0.0f;
    }

    // Float DFT reference. The QFFT path scales by 1/N internally so the
    // reference uses the same convention before comparing magnitudes.
    float ref_real[N], ref_imag[N];
    naiveFloatDFT<N>(in_real, in_imag, ref_real, ref_imag);
    float ref_mag[N];
    for (std::size_t k = 0; k < N; ++k)
    {
        const float r = ref_real[k] / static_cast<float>(N);
        const float i = ref_imag[k] / static_cast<float>(N);
        ref_mag[k] = std::sqrt(r * r + i * i);
    }

    // Quantize the input to the working int16 grid. Pick the input scale so
    // the largest sample lands near +/- 30000 (well inside int16 range).
    const float work_scale = 1.0f / 30000.0f;
    int16_t work_real[N];
    int16_t work_imag[N];
    for (std::size_t n = 0; n < N; ++n)
    {
        long q = std::lround(static_cast<double>(in_real[n]) /
                             static_cast<double>(work_scale));
        if (q >  32767) q =  32767;
        if (q < -32768) q = -32768;
        work_real[n] = static_cast<int16_t>(q);
        work_imag[n] = 0;
    }

    int16_t cos_t[N / 2];
    int16_t sin_t[N / 2];
    buildQFFTTwiddles(N, cos_t, sin_t);

    tinymind::QFFT1D<N> qfft;
    qfft.twiddle_cos = cos_t;
    qfft.twiddle_sin = sin_t;
    qfft.forward(work_real, work_imag);

    // QFFT output is in (work_scale)^2 after squaring; magnitude scale is
    // work_scale. The Float DFT magnitudes were already divided by N to
    // match the scaled-butterfly convention; QFFT output is already 1/N
    // scaled, so we compare the dequantized magnitude directly.
    float qfft_mag[N];
    for (std::size_t k = 0; k < N; ++k)
    {
        const float r = static_cast<float>(work_real[k]) * work_scale;
        const float i = static_cast<float>(work_imag[k]) * work_scale;
        qfft_mag[k] = std::sqrt(r * r + i * i);
    }

    // Peak should be at bin 3 (and its conjugate bin N - 3 = 13). All other
    // bins should be small. Tolerance reflects compounded butterfly /
    // saturation noise across 4 stages at int16.
    BOOST_TEST(qfft_mag[3]  > 0.25f);
    BOOST_TEST(qfft_mag[13] > 0.25f);
    for (std::size_t k = 0; k < N; ++k)
    {
        if (k == 3 || k == 13) continue;
        BOOST_TEST(qfft_mag[k] < 0.05f);
    }

    // Bin-by-bin magnitude agreement with the float reference within a
    // generous tolerance (the scaled int16 FFT loses precision relative to
    // the float DFT especially in the noise floor).
    float max_err = 0.0f;
    for (std::size_t k = 0; k < N; ++k)
    {
        const float e = std::fabs(qfft_mag[k] - ref_mag[k]);
        if (e > max_err) max_err = e;
    }
    BOOST_TEST(max_err < 0.05f);
}

// An imaginary output that saturates keeps its sign. imag[0] is the sum of
// the bins, 40000 or -40000 here; the first came out as -32768.
BOOST_AUTO_TEST_CASE(qfft_inverse_saturates_on_the_right_side)
{
    constexpr std::size_t N = 8;
    int16_t cos_t[N / 2];
    int16_t sin_t[N / 2];
    buildQFFTTwiddles(N, cos_t, sin_t);
    tinymind::QFFT1D<N> qfft;
    qfft.twiddle_cos = cos_t;
    qfft.twiddle_sin = sin_t;

    for (int sign = -1; sign <= 1; sign += 2)
    {
        const int16_t v = static_cast<int16_t>(sign * 8000);
        int16_t real[N] = {0, 0, 0, 0, 0, 0, 0, 0};
        int16_t imag[N] = {v, v, v, 0, 0, 0, v, v};
        qfft.inverse(real, imag);
        BOOST_TEST(imag[0] == sign * 32767);
        BOOST_TEST(real[0] == 0);
    }

    // -32768 as an input: its negation does not fit int16 either.
    int16_t real[N] = {0, 0, 0, 0, 0, 0, 0, 0};
    int16_t imag[N] = {INT16_MIN, 0, 0, 0, 0, 0, 0, 0};
    qfft.inverse(real, imag);
    for (std::size_t i = 0; i < N; ++i)
    {
        BOOST_TEST(imag[i] == -32767);
    }
}

BOOST_AUTO_TEST_CASE(qfft_forward_inverse_round_trip_is_close_to_identity)
{
    constexpr std::size_t N = kQFFTLen;
    int16_t real[N];
    int16_t imag[N];
    for (std::size_t n = 0; n < N; ++n)
    {
        // Mid-amplitude triangular pattern.
        real[n] = static_cast<int16_t>(1000 * static_cast<int32_t>(
                    static_cast<int32_t>(n) - static_cast<int32_t>(N / 2)));
        imag[n] = 0;
    }
    int16_t saved_real[N];
    for (std::size_t n = 0; n < N; ++n) saved_real[n] = real[n];

    int16_t cos_t[N / 2];
    int16_t sin_t[N / 2];
    buildQFFTTwiddles(N, cos_t, sin_t);

    tinymind::QFFT1D<N> qfft;
    qfft.twiddle_cos = cos_t;
    qfft.twiddle_sin = sin_t;
    qfft.forward(real, imag);
    qfft.inverse(real, imag);

    // Each butterfly stage rounds, so a tight identity is not achievable in
    // int16 -- check that the inverse recovers the input shape up to a few
    // hundred LSBs of noise.
    int32_t max_err = 0;
    for (std::size_t n = 0; n < N; ++n)
    {
        const int32_t e = static_cast<int32_t>(real[n]) -
                          static_cast<int32_t>(saved_real[n]);
        const int32_t a = (e < 0) ? -e : e;
        if (a > max_err) max_err = a;
    }
    BOOST_TEST(max_err < 500);
}

namespace
{

// A deterministic 64-bit LCG for the real-FFT tests, uniform in [-1, 1).
struct RfftLcg
{
    uint64_t state;
    explicit RfftLcg(uint64_t seed) : state(seed) {}
    double next()
    {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (2.0 / 9007199254740992.0) - 1.0;
    }
};

// Signals the real FFT must handle: noise at several amplitudes, a tone
// between bins, and patterns that sit on the int16 rails (the inputs that
// would saturate a packed complex FFT without the first-stage headroom).
template<std::size_t N>
void fillRfftSignal(std::size_t kind, RfftLcg& rng, int16_t* x)
{
    const double two_pi = 6.283185307179586476925286766559;
    for (std::size_t n = 0; n < N; ++n)
    {
        const double u = rng.next();
        int32_t v = 0;
        switch (kind % 7)
        {
            case 0:  v = static_cast<int32_t>(std::lround(u * 327.67)); break;
            case 1:  v = static_cast<int32_t>(std::lround(u * 32767.0)); break;
            case 2:  v = (u < 0.0) ? -32768 : 32767; break;
            case 3:  v = (u < -0.33) ? -32768 : ((u < 0.33) ? 0 : 32767); break;
            case 4:  v = static_cast<int32_t>(std::lround(
                         32767.0 * std::sin(two_pi * 3.37 * static_cast<double>(n) /
                                            static_cast<double>(N)))); break;
            case 5:  v = ((n / 2) & 1u) ? -32768 : 32767; break;
            default: v = (n & 1u) ? -32768 : 32767; break;
        }
        x[n] = static_cast<int16_t>(v);
    }
}

// Exact DFT of a real signal, divided by N, bins 0..N/2.
template<std::size_t N>
void exactRealDft(const int16_t* x, double* re, double* im)
{
    const double two_pi = 6.283185307179586476925286766559;
    for (std::size_t k = 0; k <= N / 2; ++k)
    {
        double a = 0.0;
        double b = 0.0;
        for (std::size_t n = 0; n < N; ++n)
        {
            const double ph = -two_pi * static_cast<double>((k * n) % N) /
                              static_cast<double>(N);
            a += static_cast<double>(x[n]) * std::cos(ph);
            b += static_cast<double>(x[n]) * std::sin(ph);
        }
        re[k] = a / static_cast<double>(N);
        im[k] = b / static_cast<double>(N);
    }
}

// Every bin within 2 * log2(N) + 1 LSB of the exact DFT / N and within
// log2(N) LSB of QFFT1D<N> on the same input with a zeroed imaginary part.
template<std::size_t N>
void checkRfft(std::size_t trials)
{
    typedef tinymind::QRFFT1D<N> Rfft;
    const std::size_t numBins = Rfft::NumBins;
    BOOST_TEST(numBins == N / 2 + 1);

    int16_t cos_t[N / 2];
    int16_t sin_t[N / 2];
    buildQFFTTwiddles(N, cos_t, sin_t);
    Rfft rfft;
    rfft.twiddle_cos = cos_t;
    rfft.twiddle_sin = sin_t;
    tinymind::QFFT1D<N> cfft;
    cfft.twiddle_cos = cos_t;
    cfft.twiddle_sin = sin_t;

    double stages = 0.0;
    for (std::size_t m = N; m > 1; m >>= 1)
    {
        stages += 1.0;
    }
    const double dftBound = 2.0 * stages + 1.0;
    const int32_t qfftBound = static_cast<int32_t>(stages);

    RfftLcg rng(1);
    double worstDft = 0.0;
    int32_t worstQfft = 0;
    for (std::size_t t = 0; t < trials; ++t)
    {
        int16_t x[N];
        int16_t xCopy[N];
        fillRfftSignal<N>(t, rng, x);
        for (std::size_t n = 0; n < N; ++n)
        {
            xCopy[n] = x[n];
        }

        int16_t re[N / 2 + 1];
        int16_t im[N / 2 + 1];
        rfft.forward(x, re, im);

        bool inputUnchanged = true;
        for (std::size_t n = 0; n < N; ++n)
        {
            inputUnchanged = inputUnchanged && (x[n] == xCopy[n]);
        }
        BOOST_TEST(inputUnchanged);
        BOOST_TEST(im[0] == 0);
        BOOST_TEST(im[N / 2] == 0);

        double wantRe[N / 2 + 1];
        double wantIm[N / 2 + 1];
        exactRealDft<N>(x, wantRe, wantIm);

        int16_t cRe[N];
        int16_t cIm[N];
        for (std::size_t n = 0; n < N; ++n)
        {
            cRe[n] = x[n];
            cIm[n] = 0;
        }
        cfft.forward(cRe, cIm);

        for (std::size_t k = 0; k < numBins; ++k)
        {
            const double eRe = std::fabs(static_cast<double>(re[k]) - wantRe[k]);
            const double eIm = std::fabs(static_cast<double>(im[k]) - wantIm[k]);
            worstDft = std::max(worstDft, std::max(eRe, eIm));
            const int32_t dRe = std::abs(static_cast<int32_t>(re[k]) - static_cast<int32_t>(cRe[k]));
            const int32_t dIm = std::abs(static_cast<int32_t>(im[k]) - static_cast<int32_t>(cIm[k]));
            worstQfft = std::max(worstQfft, std::max(dRe, dIm));
        }
    }
    BOOST_TEST(worstDft <= dftBound);
    BOOST_TEST(worstQfft <= qfftBound);
}

} // namespace

namespace qfft_exact_test
{
    inline int16_t clamp16(int32_t v)
    {
        return static_cast<int16_t>((v < -32768) ? -32768 : ((v > 32767) ? 32767 : v));
    }

    // QFFT1D::forward's arithmetic written out plainly, with every sum
    // saturated: bit reversal, then radix-2 stages of (top +- t) >> 1.
    template<std::size_t N>
    void referenceForward(int16_t* re, int16_t* im, const int16_t* cosT, const int16_t* sinT)
    {
        std::size_t bits = 0;
        while ((static_cast<std::size_t>(1) << bits) < N)
        {
            ++bits;
        }
        for (std::size_t i = 0; i < N; ++i)
        {
            std::size_t r = 0;
            std::size_t x = i;
            for (std::size_t b = 0; b < bits; ++b)
            {
                r = (r << 1) | (x & 1u);
                x >>= 1;
            }
            if (i < r)
            {
                std::swap(re[i], re[r]);
                std::swap(im[i], im[r]);
            }
        }
        for (std::size_t half = 1; half < N; half <<= 1)
        {
            const std::size_t stride = (N / 2) / half;
            for (std::size_t g = 0; g < N; g += 2 * half)
            {
                for (std::size_t p = 0; p < half; ++p)
                {
                    const int32_t c = cosT[p * stride];
                    const int32_t s = sinT[p * stride];
                    const std::size_t top = g + p;
                    const std::size_t bot = top + half;
                    const int32_t br = re[bot];
                    const int32_t bi = im[bot];
                    const int32_t tReal = ((c * br) >> 15) - ((s * bi) >> 15);
                    const int32_t tImag = ((c * bi) >> 15) + ((s * br) >> 15);
                    const int32_t tr = re[top];
                    const int32_t ti = im[top];
                    re[top] = clamp16((tr + tReal) >> 1);
                    im[top] = clamp16((ti + tImag) >> 1);
                    re[bot] = clamp16((tr - tReal) >> 1);
                    im[bot] = clamp16((ti - tImag) >> 1);
                }
            }
        }
    }

    // Unit-circle and full-range random twiddles, and inputs from small to
    // the rails, so butterflies both inside and past int16 occur.
    template<std::size_t N>
    void check(unsigned seed)
    {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> full(-32768, 32767);
        std::uniform_int_distribution<int> small(-300, 300);
        int16_t cosT[N / 2];
        int16_t sinT[N / 2];
        int16_t re[N];
        int16_t im[N];
        int16_t refRe[N];
        int16_t refIm[N];
        tinymind::QFFT1D<N> fft;
        fft.twiddle_cos = cosT;
        fft.twiddle_sin = sinT;
        std::size_t mismatches = 0;
        for (int trial = 0; trial < 24; ++trial)
        {
            if ((trial % 2) == 0)
            {
                buildQFFTTwiddles(N, cosT, sinT);
            }
            else
            {
                for (std::size_t k = 0; k < N / 2; ++k)
                {
                    cosT[k] = static_cast<int16_t>(full(rng));
                    sinT[k] = static_cast<int16_t>(full(rng));
                }
            }
            for (std::size_t i = 0; i < N; ++i)
            {
                switch ((trial / 2) % 3)
                {
                case 0:
                    re[i] = static_cast<int16_t>(full(rng));
                    im[i] = static_cast<int16_t>(full(rng));
                    break;
                case 1:
                    re[i] = static_cast<int16_t>(small(rng));
                    im[i] = static_cast<int16_t>(small(rng));
                    break;
                default:
                    re[i] = static_cast<int16_t>(((rng() & 1u) != 0u) ? 32767 : -32768);
                    im[i] = static_cast<int16_t>(((rng() & 1u) != 0u) ? 32767 : -32768);
                    break;
                }
                refRe[i] = re[i];
                refIm[i] = im[i];
            }
            fft.forward(re, im);
            referenceForward<N>(refRe, refIm, cosT, sinT);
            for (std::size_t i = 0; i < N; ++i)
            {
                mismatches += ((re[i] != refRe[i]) || (im[i] != refIm[i])) ? 1u : 0u;
            }
        }
        BOOST_TEST(mismatches == 0u, "N " << N << ": " << mismatches << " bins differ");
    }
}

BOOST_AUTO_TEST_CASE(qfft_forward_is_exact_against_a_saturating_reference)
{
    qfft_exact_test::check<2>(1u);
    qfft_exact_test::check<4>(2u);
    qfft_exact_test::check<8>(3u);
    qfft_exact_test::check<16>(4u);
    qfft_exact_test::check<32>(5u);
    qfft_exact_test::check<64>(6u);
    qfft_exact_test::check<128>(7u);
    qfft_exact_test::check<256>(8u);
    qfft_exact_test::check<512>(9u);
    qfft_exact_test::check<1024>(10u);
}

BOOST_AUTO_TEST_CASE(qrfft_two_point_is_sum_and_difference)
{
    // N = 2 has no inner stage: X[0] = (x0 + x1) / 2, X[1] = (x0 - x1) / 2,
    // both real, floored as every QFFT1D shift is.
    int16_t cos_t[1];
    int16_t sin_t[1];
    buildQFFTTwiddles(2, cos_t, sin_t);
    tinymind::QRFFT1D<2> rfft;
    rfft.twiddle_cos = cos_t;
    rfft.twiddle_sin = sin_t;

    const int16_t cases[4][2] = { { 1000, 3 }, { -32768, -32768 }, { 32767, -32768 }, { -7, 4 } };
    for (std::size_t c = 0; c < 4; ++c)
    {
        int16_t re[2];
        int16_t im[2];
        rfft.forward(cases[c], re, im);
        const int32_t a = cases[c][0];
        const int32_t b = cases[c][1];
        BOOST_TEST(re[0] == ((a + b) >> 1));
        BOOST_TEST(re[1] == ((a - b) >> 1));
        BOOST_TEST(im[0] == 0);
        BOOST_TEST(im[1] == 0);
    }
}

BOOST_AUTO_TEST_CASE(qrfft_matches_the_dft_and_qfft_on_real_input)
{
    checkRfft<4>(70);
    checkRfft<8>(70);
    checkRfft<16>(70);
    checkRfft<64>(35);
    checkRfft<256>(14);
}

BOOST_AUTO_TEST_CASE(qrfft_full_scale_dc_and_impulse_land_in_the_right_bins)
{
    constexpr std::size_t N = 64;
    int16_t cos_t[N / 2];
    int16_t sin_t[N / 2];
    buildQFFTTwiddles(N, cos_t, sin_t);
    tinymind::QRFFT1D<N> rfft;
    rfft.twiddle_cos = cos_t;
    rfft.twiddle_sin = sin_t;

    // Full-scale negative DC: everything in bin 0, the rest within the floor
    // of the shifts.
    int16_t x[N];
    for (std::size_t n = 0; n < N; ++n)
    {
        x[n] = -32768;
    }
    int16_t re[N / 2 + 1];
    int16_t im[N / 2 + 1];
    rfft.forward(x, re, im);
    BOOST_TEST(re[0] == -32768);
    for (std::size_t k = 1; k <= N / 2; ++k)
    {
        BOOST_TEST(std::abs(static_cast<int32_t>(re[k])) <= 1);
        BOOST_TEST(std::abs(static_cast<int32_t>(im[k])) <= 1);
    }

    // Full-scale alternating signal: everything in the Nyquist bin (exact
    // value 32767.5), the rest near 0, all within the 2 * log2(N) + 1 = 13
    // LSB bound of checkRfft.
    for (std::size_t n = 0; n < N; ++n)
    {
        x[n] = (n & 1u) ? static_cast<int16_t>(-32768) : static_cast<int16_t>(32767);
    }
    rfft.forward(x, re, im);
    BOOST_TEST(re[N / 2] >= 32767 - 13);
    BOOST_TEST(im[N / 2] == 0);
    for (std::size_t k = 0; k < N / 2; ++k)
    {
        BOOST_TEST(std::abs(static_cast<int32_t>(re[k])) <= 13);
        BOOST_TEST(std::abs(static_cast<int32_t>(im[k])) <= 13);
    }

    // Impulse: a flat spectrum of 32767 / N.
    for (std::size_t n = 0; n < N; ++n)
    {
        x[n] = 0;
    }
    x[0] = 32767;
    rfft.forward(x, re, im);
    for (std::size_t k = 0; k <= N / 2; ++k)
    {
        BOOST_TEST(std::abs(static_cast<int32_t>(re[k]) - 511) <= 1);
        BOOST_TEST(std::abs(static_cast<int32_t>(im[k])) <= 1);
    }
}

BOOST_AUTO_TEST_CASE(qrfft_magnitude_squared_covers_every_bin_and_saturates)
{
    constexpr std::size_t N = 8;
    typedef tinymind::QRFFT1D<N> Rfft;
    int16_t re[Rfft::NumBins] = { 3, -4, 0, -32768, 1 };
    int16_t im[Rfft::NumBins] = { 4, 3, 0, -32768, 0 };
    int32_t mag[Rfft::NumBins];
    Rfft::magnitudeSquared(re, im, mag);
    BOOST_TEST(mag[0] == 25);
    BOOST_TEST(mag[1] == 25);
    BOOST_TEST(mag[2] == 0);
    BOOST_TEST(mag[3] == INT32_MAX);
    BOOST_TEST(mag[4] == 1);
}

BOOST_AUTO_TEST_CASE(qattention_linear_parity_with_float_reference)
{
    constexpr std::size_t S = 4;
    constexpr std::size_t E = 6;
    constexpr std::size_t P = 4;

    // Reproducible non-trivial inputs and weights.
    float x[S * E];
    for (std::size_t i = 0; i < S * E; ++i)
    {
        x[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3);
    }
    float w[3 * E * P];
    for (std::size_t i = 0; i < 3 * E * P; ++i)
    {
        w[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 11) - 5);
    }
    float b[3 * P];
    for (std::size_t i = 0; i < 3 * P; ++i)
    {
        b[i] = 0.02f * static_cast<float>((static_cast<int>(i) % 3) - 1);
    }

    float y_ref[S * P];
    floatLinearAttentionReference<S, E, P>(x, w, b, y_ref);

    // Calibrate. Use symmetric weights, asymmetric activations (zero_point = 0
    // is the symmetric special case used throughout the Q* tests).
    const float x_scale = absmaxBuf(x, S * E) / 127.0f;
    const float wq_scale = absmaxBuf(w,             E * P) / 127.0f;
    const float wk_scale = absmaxBuf(w + E * P,     E * P) / 127.0f;
    const float wv_scale = absmaxBuf(w + 2 * E * P, E * P) / 127.0f;

    // Run the float reference once more, capturing per-tensor ranges of Q,
    // K, V, KV so we can calibrate output scales for each.
    float q_buf[S * P], k_buf[S * P], v_buf[S * P], kv_buf[P * P];
    {
        const float* wq = w;
        const float* wk = w + E * P;
        const float* wv = w + 2 * E * P;
        const float* bq = b;
        const float* bk = b + P;
        const float* bv = b + 2 * P;
        for (std::size_t t = 0; t < S; ++t)
        {
            for (std::size_t p = 0; p < P; ++p)
            {
                float aq = bq[p], ak = bk[p], av = bv[p];
                for (std::size_t e = 0; e < E; ++e)
                {
                    aq += wq[e * P + p] * x[t * E + e];
                    ak += wk[e * P + p] * x[t * E + e];
                    av += wv[e * P + p] * x[t * E + e];
                }
                q_buf[t * P + p] = (aq < 0.0f) ? 0.0f : aq;
                k_buf[t * P + p] = (ak < 0.0f) ? 0.0f : ak;
                v_buf[t * P + p] = av;
            }
        }
        for (std::size_t i = 0; i < P; ++i)
        {
            for (std::size_t j = 0; j < P; ++j)
            {
                float a = 0.0f;
                for (std::size_t t = 0; t < S; ++t)
                {
                    a += k_buf[t * P + i] * v_buf[t * P + j];
                }
                kv_buf[i * P + j] = a;
            }
        }
    }

    const float q_scale  = absmaxBuf(q_buf,  S * P) / 127.0f;
    const float k_scale  = absmaxBuf(k_buf,  S * P) / 127.0f;
    const float v_scale  = absmaxBuf(v_buf,  S * P) / 127.0f;
    const float kv_scale = absmaxBuf(kv_buf, P * P) / 127.0f;
    const float y_scale  = absmaxBuf(y_ref,  S * P) / 127.0f;

    // Quantize tensors.
    int8_t x_q[S * E];
    int8_t w_q[3 * E * P];
    int32_t b_q[3 * P];
    quantizeBuffer<int8_t>(x, x_q, S * E, x_scale, 0, -128, 127);
    quantizeSymToI8(w,             E * P, wq_scale, w_q);
    quantizeSymToI8(w + E * P,     E * P, wk_scale, w_q + E * P);
    quantizeSymToI8(w + 2 * E * P, E * P, wv_scale, w_q + 2 * E * P);

    // Per-projection bias is int32 in (input_scale * weight_scale) units.
    for (std::size_t p = 0; p < P; ++p)
    {
        b_q[p] = static_cast<int32_t>(std::lround(
            static_cast<double>(b[p]) /
            (static_cast<double>(x_scale) * static_cast<double>(wq_scale))));
        b_q[P + p] = static_cast<int32_t>(std::lround(
            static_cast<double>(b[P + p]) /
            (static_cast<double>(x_scale) * static_cast<double>(wk_scale))));
        b_q[2 * P + p] = static_cast<int32_t>(std::lround(
            static_cast<double>(b[2 * P + p]) /
            (static_cast<double>(x_scale) * static_cast<double>(wv_scale))));
    }

    tinymind::QAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t,
                           S, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.input_zero_point = 0;
    attn.q_zero_point     = 0;
    attn.k_zero_point     = 0;
    attn.v_zero_point     = 0;
    attn.kv_zero_point    = 0;

    attn.q_requantizer = buildRequantizer<int8_t>(x_scale, wq_scale, q_scale,
                                                  0, 0, 127);    // ReLU folded: qmin = zp
    attn.k_requantizer = buildRequantizer<int8_t>(x_scale, wk_scale, k_scale,
                                                  0, 0, 127);
    attn.v_requantizer = buildRequantizer<int8_t>(x_scale, wv_scale, v_scale,
                                                  0, -128, 127);
    attn.kv_requantizer = buildRequantizer<int8_t>(k_scale, v_scale, kv_scale,
                                                   0, -128, 127);
    attn.output_requantizer = buildRequantizer<int8_t>(q_scale, kv_scale,
                                                       y_scale, 0, -128, 127);

    int8_t q_sc[S * P], k_sc[S * P], v_sc[S * P], kv_sc[P * P];
    int8_t y_q[S * P];
    attn.forward(x_q, q_sc, k_sc, v_sc, kv_sc, y_q);

    const float y_ref_max = absmaxBuf(y_ref, S * P);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < S * P; ++i)
    {
        const float y_back = dequantize<int8_t>(y_q[i], y_scale, 0);
        const float e = std::fabs(y_back - y_ref[i]);
        if (e > max_err) max_err = e;
    }

    // The end-to-end MAC stack (three projection requantizers + KV
    // requantizer + output requantizer) compounds at int8. A few percent of
    // the output dynamic range is the empirical noise floor.
    BOOST_TEST(max_err < 0.08f * y_ref_max);
}

BOOST_AUTO_TEST_CASE(qattention_softmax_parity_with_float_reference)
{
    constexpr std::size_t S = 4;
    constexpr std::size_t E = 6;
    constexpr std::size_t P = 4;

    float x[S * E];
    for (std::size_t i = 0; i < S * E; ++i)
    {
        x[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 5) - 2);
    }
    float w[3 * E * P];
    for (std::size_t i = 0; i < 3 * E * P; ++i)
    {
        w[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 9) - 4);
    }
    float b[3 * P];
    for (std::size_t i = 0; i < 3 * P; ++i)
    {
        b[i] = 0.0f;
    }

    float y_ref[S * P];
    floatSoftmaxAttentionReference<S, E, P>(x, w, b, y_ref);

    // Run the projections once more for output-tensor range observation.
    float q_buf[S * P], k_buf[S * P], v_buf[S * P], scores_buf[S * S];
    {
        const float* wq = w;
        const float* wk = w + E * P;
        const float* wv = w + 2 * E * P;
        for (std::size_t t = 0; t < S; ++t)
        {
            for (std::size_t p = 0; p < P; ++p)
            {
                float aq = 0.0f, ak = 0.0f, av = 0.0f;
                for (std::size_t e = 0; e < E; ++e)
                {
                    aq += wq[e * P + p] * x[t * E + e];
                    ak += wk[e * P + p] * x[t * E + e];
                    av += wv[e * P + p] * x[t * E + e];
                }
                q_buf[t * P + p] = aq;
                k_buf[t * P + p] = ak;
                v_buf[t * P + p] = av;
            }
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(P));
        for (std::size_t i = 0; i < S; ++i)
        {
            for (std::size_t j = 0; j < S; ++j)
            {
                float a = 0.0f;
                for (std::size_t p = 0; p < P; ++p)
                {
                    a += q_buf[i * P + p] * k_buf[j * P + p];
                }
                scores_buf[i * S + j] = a * inv;
            }
        }
    }

    const float x_scale  = absmaxBuf(x, S * E) / 127.0f;
    const float wq_scale = absmaxBuf(w,             E * P) / 127.0f;
    const float wk_scale = absmaxBuf(w + E * P,     E * P) / 127.0f;
    const float wv_scale = absmaxBuf(w + 2 * E * P, E * P) / 127.0f;
    const float q_scale  = absmaxBuf(q_buf, S * P) / 127.0f;
    const float k_scale  = absmaxBuf(k_buf, S * P) / 127.0f;
    const float v_scale  = absmaxBuf(v_buf, S * P) / 127.0f;
    const float score_scale = absmaxBuf(scores_buf, S * S) / 127.0f;
    const float attn_scale  = 1.0f / 256.0f;    // TFLite softmax convention
    const float y_scale  = absmaxBuf(y_ref, S * P) / 127.0f;

    int8_t x_q[S * E];
    int8_t w_q[3 * E * P];
    int32_t b_q[3 * P] = {0};
    quantizeBuffer<int8_t>(x, x_q, S * E, x_scale, 0, -128, 127);
    quantizeSymToI8(w,             E * P, wq_scale, w_q);
    quantizeSymToI8(w + E * P,     E * P, wk_scale, w_q + E * P);
    quantizeSymToI8(w + 2 * E * P, E * P, wv_scale, w_q + 2 * E * P);

    int32_t exp_lut[256];
    buildQSoftmaxExpLUT(score_scale, exp_lut);

    tinymind::QAttentionSoftmax1D<int8_t, int8_t, int32_t,
                                  int8_t, int8_t, int8_t, int8_t,
                                  S, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.input_zero_point = 0;
    attn.q_zero_point     = 0;
    attn.k_zero_point     = 0;
    attn.v_zero_point     = 0;
    attn.attn_zero_point  = -128;

    attn.q_requantizer = buildRequantizer<int8_t>(x_scale, wq_scale, q_scale,
                                                  0, -128, 127);
    attn.k_requantizer = buildRequantizer<int8_t>(x_scale, wk_scale, k_scale,
                                                  0, -128, 127);
    attn.v_requantizer = buildRequantizer<int8_t>(x_scale, wv_scale, v_scale,
                                                  0, -128, 127);
    // Score requantizer folds the 1 / sqrt(P) attention factor.
    {
        Requantizer<int32_t, int8_t> r;
        const double ratio =
            (static_cast<double>(q_scale) * static_cast<double>(k_scale)) /
            static_cast<double>(score_scale) *
            qAttentionInvSqrt(P);
        int32_t mult = 0, shft = 0;
        quantizeMultiplier(ratio, mult, shft);
        r.multiplier = mult;
        r.shift = shft;
        r.zero_point = 0;
        r.qmin = -128;
        r.qmax = 127;
        attn.score_requantizer = r;
    }
    attn.softmax_exp_lut = exp_lut;
    attn.attn_qmin = -128;
    attn.attn_qmax = 127;

    attn.output_requantizer = buildRequantizer<int8_t>(attn_scale, v_scale,
                                                       y_scale, 0, -128, 127);

    int8_t q_sc[S * P], k_sc[S * P], v_sc[S * P];
    int8_t score_sc[S * S], attn_sc[S * S];
    int8_t y_q[S * P];
    attn.forward(x_q, q_sc, k_sc, v_sc, score_sc, attn_sc, y_q);

    const float y_ref_max = absmaxBuf(y_ref, S * P);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < S * P; ++i)
    {
        const float y_back = dequantize<int8_t>(y_q[i], y_scale, 0);
        const float e = std::fabs(y_back - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    // Softmax attention compounds more stages than linear attention; the
    // empirical noise floor is ~15% of dynamic range for these tiny shapes.
    BOOST_TEST(max_err < 0.15f * y_ref_max);
}

BOOST_AUTO_TEST_CASE(qattention_softmax_zero_lut_clamps_attention_row)
{
    // Zero weights -> zero scores -> an all-zero softmax exp LUT makes every
    // score-row sum 0. The forward must take the divide-by-zero guard and
    // fill each attention row with the clamped attn_zero_point.
    constexpr std::size_t S = 2, E = 2, P = 2;

    int8_t w_q[3 * E * P] = {0};
    int32_t b_q[3 * P]    = {0};
    int32_t exp_lut[256]  = {0};

    tinymind::QAttentionSoftmax1D<int8_t, int8_t, int32_t,
                                  int8_t, int8_t, int8_t, int8_t,
                                  S, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.input_zero_point = 0;
    attn.q_zero_point = 0;
    attn.k_zero_point = 0;
    attn.v_zero_point = 0;
    attn.attn_zero_point = -128;
    attn.q_requantizer = makeI8Requant(kQ31One, 0, 0);
    attn.k_requantizer = makeI8Requant(kQ31One, 0, 0);
    attn.v_requantizer = makeI8Requant(kQ31One, 0, 0);
    attn.score_requantizer = makeI8Requant(kQ31One, 0, 0);
    attn.softmax_exp_lut = exp_lut;
    attn.attn_qmin = -128;
    attn.attn_qmax = 127;
    attn.output_requantizer = makeI8Requant(kQ31One, 0, 0);

    int8_t x_q[S * E] = {5, -5, 10, -10};
    int8_t q_sc[S * P], k_sc[S * P], v_sc[S * P];
    int8_t score_sc[S * S], attn_sc[S * S] = {1, 1, 1, 1};
    int8_t y_q[S * P];
    attn.forward(x_q, q_sc, k_sc, v_sc, score_sc, attn_sc, y_q);

    for (std::size_t i = 0; i < S * S; ++i)
    {
        BOOST_TEST(static_cast<int>(attn_sc[i]) == -128);
    }
}

BOOST_AUTO_TEST_CASE(qmha_stacks_two_identical_heads)
{
    // Two identical heads should each emit the same per-head output as
    // their underlying single-head layer; the wrapper stacks them along
    // the projection axis. Verifies the stack layout, not the math.
    constexpr std::size_t S = 3;
    constexpr std::size_t E = 4;
    constexpr std::size_t P = 2;
    constexpr std::size_t H = 2;

    typedef tinymind::QAttention1D<int8_t, int8_t, int32_t, int8_t,
                                   int8_t, int8_t, S, E, P> HeadT;

    int8_t w_q[3 * E * P] = {0};
    int32_t b_q[3 * P]    = {0};
    // Identity-ish weight pattern; not testing math, only the stack.
    for (std::size_t e = 0; e < E; ++e)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            w_q[e * P + p]             = static_cast<int8_t>((e + p) & 0x7F);
            w_q[E * P + e * P + p]     = static_cast<int8_t>((e * p) & 0x7F);
            w_q[2 * E * P + e * P + p] = static_cast<int8_t>((e + 1) & 0x7F);
        }
    }

    auto r = makeI8Requant(kQ31One, 16, 0);

    HeadT head;
    head.weights = w_q;
    head.biases  = b_q;
    head.input_zero_point = 0;
    head.q_zero_point     = 0;
    head.k_zero_point     = 0;
    head.v_zero_point     = 0;
    head.kv_zero_point    = 0;
    head.q_requantizer = r;  head.q_requantizer.qmin = 0;
    head.k_requantizer = r;  head.k_requantizer.qmin = 0;
    head.v_requantizer = r;
    head.kv_requantizer = r;
    head.output_requantizer = r;

    int8_t x_q[S * E];
    for (std::size_t i = 0; i < S * E; ++i) x_q[i] = static_cast<int8_t>(i + 1);

    int8_t single_q[HeadT::QScratchSize];
    int8_t single_k[HeadT::KScratchSize];
    int8_t single_v[HeadT::VScratchSize];
    int8_t single_kv[HeadT::KVScratchSize];
    int8_t single_out[HeadT::OutputSize];
    head.forward(x_q, single_q, single_k, single_v, single_kv, single_out);

    tinymind::QMultiHeadLinearAttention1D<
        int8_t, int8_t, int32_t, int8_t, int8_t, int8_t,
        S, E, P, H> mha;
    mha.heads[0] = head;
    mha.heads[1] = head;

    int8_t mha_q[HeadT::QScratchSize];
    int8_t mha_k[HeadT::KScratchSize];
    int8_t mha_v[HeadT::VScratchSize];
    int8_t mha_kv[HeadT::KVScratchSize];
    int8_t mha_head_out[S * P];
    int8_t mha_out[S * P * H];
    mha.forward(x_q, mha_q, mha_k, mha_v, mha_kv, mha_head_out, mha_out);

    // Both head slices in the stacked output should match the single-head
    // output byte-for-byte.
    for (std::size_t t = 0; t < S; ++t)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            for (std::size_t h = 0; h < H; ++h)
            {
                const int8_t got = mha_out[t * (P * H) + h * P + p];
                const int8_t exp = single_out[t * P + p];
                BOOST_TEST(static_cast<int>(got) == static_cast<int>(exp));
            }
        }
    }
}

#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

// ---------------------------------------------------------------------------
// Phase 14: SIMD dispatch bit-exactness.
//
// Whichever TINYMIND_ENABLE_SIMD_* gate is on at build time, the dispatched
// int8 dot product must match the scalar reference bit-for-bit across
// pathological inputs: aligned vector lengths, mid-vector tails, sign-mix
// of weights and inputs, edge-of-int8-range values, and zero_point != 0.
// The same invariant carries up into QDense and QConv2D since both call
// into the dispatch helper for the inner reduction.
// ---------------------------------------------------------------------------

namespace simd_test {

    inline int32_t scalarDot(const int8_t* x, const int8_t* w,
                             std::size_t n, int8_t zp)
    {
        return tinymind::simd::int8DotWithZeroPointScalar(x, w, n, zp);
    }

    inline int32_t dispatchedDot(const int8_t* x, const int8_t* w,
                                 std::size_t n, int8_t zp)
    {
        return tinymind::simd::int8DotWithZeroPoint(x, w, n, zp);
    }

    // Deterministic fill — same seed every run keeps the bit-exactness
    // check reproducible across builds.
    inline void fillSawtooth(int8_t* p, std::size_t n, int seed)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            const int v = static_cast<int>((i * 7 + seed * 13) & 0xFF) - 128;
            p[i] = static_cast<int8_t>(v);
        }
    }

}

BOOST_AUTO_TEST_CASE(simd_int8_dot_bit_exact_across_lengths)
{
    // Lengths span: short scalar-tail-only, vector-aligned, vector + 1,
    // long contiguous, and odd primes that hit every tail residue.
    const std::size_t lengths[] = { 0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33,
                                    63, 64, 65, 127, 128, 129, 257, 1024 };
    int8_t x[1024];
    int8_t w[1024];

    for (std::size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); ++li)
    {
        const std::size_t n = lengths[li];
        simd_test::fillSawtooth(x, n, 11);
        simd_test::fillSawtooth(w, n, 47);

        // Sweep zero_point over the full asymmetric int8 range so the
        // bias-correction term (zp * sum_w) is exercised at every bit.
        for (int zp = -128; zp <= 127; zp += 31)
        {
            const int32_t a = simd_test::scalarDot(x, w, n,
                                                   static_cast<int8_t>(zp));
            const int32_t b = simd_test::dispatchedDot(x, w, n,
                                                       static_cast<int8_t>(zp));
            BOOST_TEST(a == b);
        }
    }
}

BOOST_AUTO_TEST_CASE(simd_int8_dot_extreme_values_bit_exact)
{
    // INT8_MIN x INT8_MIN, INT8_MAX x INT8_MAX, mixed signs — saturate-
    // sensitive backends (PMADDUBSW chain on AVX2 without the cvtepi8
    // widening) would fail this; the chosen implementation does not.
    int8_t x[128];
    int8_t w[128];
    for (std::size_t i = 0; i < 128; ++i)
    {
        x[i] = (i & 1) ? static_cast<int8_t>(127)
                       : static_cast<int8_t>(-128);
        w[i] = (i & 2) ? static_cast<int8_t>(127)
                       : static_cast<int8_t>(-128);
    }
    for (int zp : { -128, -1, 0, 1, 127 })
    {
        const int32_t a = simd_test::scalarDot(x, w, 128,
                                               static_cast<int8_t>(zp));
        const int32_t b = simd_test::dispatchedDot(x, w, 128,
                                                   static_cast<int8_t>(zp));
        BOOST_TEST(a == b);
    }
}

BOOST_AUTO_TEST_CASE(simd_qdense_bit_exact_vs_scalar_reference)
{
    // QDense calls into the dispatch helper for every output row. Build a
    // reference by re-doing the math with the scalar primitive and compare
    // the int8 output element-by-element.
    constexpr std::size_t In  = 200;
    constexpr std::size_t Out = 7;
    QDense<int8_t, int8_t, int32_t, int8_t, In, Out> dense;

    int8_t w[In * Out];
    int32_t b[Out];
    int8_t x[In];
    int8_t y[Out];

    simd_test::fillSawtooth(x, In, 3);
    for (std::size_t o = 0; o < Out; ++o)
    {
        simd_test::fillSawtooth(w + o * In, In, static_cast<int>(o) * 5 + 1);
        b[o] = static_cast<int32_t>(o) * 64 - 96;
    }

    Requantizer<int32_t, int8_t> r;
    r.multiplier = static_cast<int32_t>(1) << 30;
    r.shift = 6;
    r.zero_point = -2;
    r.qmin = -128;
    r.qmax = 127;

    dense.weights = w;
    dense.biases = b;
    dense.input_zero_point = static_cast<int8_t>(11);
    dense.requantizer = r;
    dense.forward(x, y);

    for (std::size_t o = 0; o < Out; ++o)
    {
        int32_t acc = b[o] +
            simd_test::scalarDot(x, w + o * In, In,
                                 static_cast<int8_t>(11));
        const int8_t expected = r.apply(acc);
        BOOST_TEST(static_cast<int>(y[o]) == static_cast<int>(expected));
    }
}

BOOST_AUTO_TEST_CASE(simd_qconv2d_bit_exact_vs_scalar_reference)
{
    // Small but realistic conv shape: 6x6 input, 3x3 kernel, stride 1,
    // 4 in-channels, 5 filters. InChannels=4 exercises the SIMD tail
    // (most backends operate on >=8 or >=16 lanes); the kernel loop
    // amortizes many short-tail invocations.
    constexpr std::size_t H = 6, W = 6, IC = 4, KH = 3, KW = 3, F = 5;
    QConv2D<int8_t, int8_t, int32_t, int8_t, H, W, IC, KH, KW, 1, 1, F>
        conv;

    constexpr std::size_t TotalW = F * KH * KW * IC;
    constexpr std::size_t OutH = (H - KH) + 1;
    constexpr std::size_t OutW = (W - KW) + 1;

    int8_t w[TotalW];
    int32_t b[F];
    int8_t x[H * W * IC];
    int8_t y[OutH * OutW * F];

    simd_test::fillSawtooth(x, H * W * IC, 9);
    simd_test::fillSawtooth(w, TotalW, 21);
    for (std::size_t f = 0; f < F; ++f)
    {
        b[f] = static_cast<int32_t>(f) * 17 - 30;
    }

    Requantizer<int32_t, int8_t> r;
    r.multiplier = static_cast<int32_t>(1) << 29;
    r.shift = 5;
    r.zero_point = 3;
    r.qmin = -128;
    r.qmax = 127;

    conv.weights = w;
    conv.biases = b;
    conv.input_zero_point = static_cast<int8_t>(-7);
    conv.requantizer = r;
    conv.forward(x, y);

    // Scalar reference: recompute everything via simd_test::scalarDot and
    // compare element-by-element.
    for (std::size_t oh = 0; oh < OutH; ++oh)
    {
        for (std::size_t ow = 0; ow < OutW; ++ow)
        {
            for (std::size_t f = 0; f < F; ++f)
            {
                int32_t acc = b[f];
                for (std::size_t kh = 0; kh < KH; ++kh)
                {
                    for (std::size_t kw = 0; kw < KW; ++kw)
                    {
                        const std::size_t in_off =
                            ((oh + kh) * W + (ow + kw)) * IC;
                        const std::size_t w_off =
                            (f * KH * KW + kh * KW + kw) * IC;
                        acc += simd_test::scalarDot(x + in_off, w + w_off,
                                                    IC,
                                                    static_cast<int8_t>(-7));
                    }
                }
                const int8_t expected = r.apply(acc);
                const std::size_t out_idx = (oh * OutW + ow) * F + f;
                BOOST_TEST(static_cast<int>(y[out_idx]) ==
                           static_cast<int>(expected));
            }
        }
    }
}

namespace qconv_window_test {

    // Runs QConv2D and QConv2DPerChannel of one shape on sawtooth data and
    // checks every output against a direct per-pixel, per-tap reference.
    // ExpectPatch pins which window strategy the shape takes: kernel
    // windows of up to detail::kConvPatchMaxBytes are gathered into a
    // contiguous patch, larger ones run one dot product per kernel row.
    template<std::size_t H, std::size_t W, std::size_t IC, std::size_t KH, std::size_t KW,
             std::size_t SH, std::size_t SW, std::size_t F, bool ExpectPatch>
    void checkShape()
    {
        typedef QConv2D<int8_t, int8_t, int32_t, int8_t, H, W, IC, KH, KW, SH, SW, F> TensorConv;
        typedef QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, IC, KH, KW, SH, SW, F>
            ChannelConv;
        static_assert(TensorConv::UsePatch == ExpectPatch, "unexpected window strategy");
        static_assert(ChannelConv::UsePatch == ExpectPatch, "unexpected window strategy");

        constexpr std::size_t OutH = TensorConv::OutputHeight;
        constexpr std::size_t OutW = TensorConv::OutputWidth;
        constexpr int8_t zp = static_cast<int8_t>(-5);

        static int8_t x[H * W * IC];
        static int8_t w[TensorConv::TotalWeights];
        // Guard bytes after each output catch writes past the last pixel.
        constexpr std::size_t Guard = 64;
        constexpr int8_t GuardByte = static_cast<int8_t>(0x5A);
        static int8_t yTensor[TensorConv::OutputSize + Guard];
        static int8_t yChannel[ChannelConv::OutputSize + Guard];
        for (std::size_t i = 0; i < Guard; ++i)
        {
            yTensor[TensorConv::OutputSize + i] = GuardByte;
            yChannel[ChannelConv::OutputSize + i] = GuardByte;
        }
        int32_t b[F];
        Requantizer<int32_t, int8_t> rq[F];

        simd_test::fillSawtooth(x, H * W * IC, 13);
        simd_test::fillSawtooth(w, TensorConv::TotalWeights, 29);
        // Filters cycle through requantizers that take the patch path's
        // FastRequantizer form (full-range clamp, shift >= 2) and ones it
        // must refuse: a fused activation clamp, shift 1, and a zero point
        // too large to fold into the rounding nudge at a wide shift.
        for (std::size_t f = 0; f < F; ++f)
        {
            b[f] = static_cast<int32_t>(f) * 23 - 41;
            rq[f].multiplier = (static_cast<int32_t>(1) << 29) + static_cast<int32_t>(f) * 1000003;
            rq[f].shift = 6 + static_cast<int32_t>(f % 3);
            rq[f].zero_point = static_cast<int8_t>(f) - 2;
            rq[f].qmin = -128;
            rq[f].qmax = 127;
            switch (f % 4)
            {
                case 1: rq[f].qmin = rq[f].zero_point; rq[f].qmax = 90; break;
                case 2: rq[f].shift = 1; break;
                case 3: rq[f].zero_point = 100; rq[f].shift = 24; rq[f].multiplier = INT32_MAX; break;
                default: break;
            }
        }

        // The per-tensor layer runs once with a fast-form requantizer and
        // once with one that is not.
        for (std::size_t tr = 0; tr < 2; ++tr)
        {
            const Requantizer<int32_t, int8_t> tensorRq = rq[tr % F];
            TensorConv tensorConv;
            tensorConv.weights = w;
            tensorConv.biases = b;
            tensorConv.input_zero_point = zp;
            tensorConv.requantizer = tensorRq;
            tensorConv.forward(x, yTensor);
            bool ok = true;
            for (std::size_t oh = 0; oh < OutH; ++oh)
            {
                for (std::size_t ow = 0; ow < OutW; ++ow)
                {
                    for (std::size_t f = 0; f < F; ++f)
                    {
                        int32_t acc = b[f];
                        for (std::size_t kh = 0; kh < KH; ++kh)
                        {
                            for (std::size_t kw = 0; kw < KW; ++kw)
                            {
                                const std::size_t inOff = ((oh * SH + kh) * W + (ow * SW + kw)) * IC;
                                const std::size_t wOff = ((f * KH + kh) * KW + kw) * IC;
                                acc += simd_test::scalarDot(x + inOff, w + wOff, IC, zp);
                            }
                        }
                        ok = ok && (yTensor[(oh * OutW + ow) * F + f] == tensorRq.apply(acc));
                    }
                }
            }
            BOOST_TEST(ok);
        }

        ChannelConv channelConv;
        channelConv.weights = w;
        channelConv.biases = b;
        channelConv.input_zero_point = zp;
        channelConv.requantizers = rq;
        channelConv.forward(x, yChannel);

        for (std::size_t oh = 0; oh < OutH; ++oh)
        {
            for (std::size_t ow = 0; ow < OutW; ++ow)
            {
                for (std::size_t f = 0; f < F; ++f)
                {
                    int32_t acc = b[f];
                    for (std::size_t kh = 0; kh < KH; ++kh)
                    {
                        for (std::size_t kw = 0; kw < KW; ++kw)
                        {
                            const std::size_t inOff = ((oh * SH + kh) * W + (ow * SW + kw)) * IC;
                            const std::size_t wOff = ((f * KH + kh) * KW + kw) * IC;
                            acc += simd_test::scalarDot(x + inOff, w + wOff, IC, zp);
                        }
                    }
                    const std::size_t outIdx = (oh * OutW + ow) * F + f;
                    BOOST_TEST(static_cast<int>(yChannel[outIdx]) ==
                               static_cast<int>(rq[f].apply(acc)));
                }
            }
        }

        for (std::size_t i = 0; i < Guard; ++i)
        {
            BOOST_TEST(static_cast<int>(yTensor[TensorConv::OutputSize + i]) ==
                       static_cast<int>(GuardByte));
            BOOST_TEST(static_cast<int>(yChannel[ChannelConv::OutputSize + i]) ==
                       static_cast<int>(GuardByte));
        }
    }

} // namespace qconv_window_test

BOOST_AUTO_TEST_CASE(qconv2d_window_strategies_match_per_tap_reference)
{
    // Patch path: single-channel 3x3 (the KWS stem), strided, non-square.
    qconv_window_test::checkShape<10, 10, 1, 3, 3, 1, 1, 8, true>();
    qconv_window_test::checkShape<9, 11, 3, 3, 3, 2, 2, 4, true>();
    qconv_window_test::checkShape<6, 8, 2, 1, 5, 1, 1, 3, true>();
    // Patch tiles: a 64-byte window fills a 4-pixel tile, so OW = 7 ends
    // in a partial tile; a 27-byte window tiles 9 pixels, so OW = 19 ends
    // in a single-pixel tile, here with stride 2 rows.
    qconv_window_test::checkShape<10, 10, 4, 4, 4, 1, 1, 3, true>();
    qconv_window_test::checkShape<41, 21, 3, 3, 3, 2, 1, 5, true>();
    // Exactly kConvPatchMaxBytes (4x4x4 = 64) still gathers; 65 does not.
    qconv_window_test::checkShape<7, 7, 4, 4, 4, 1, 1, 3, true>();
    qconv_window_test::checkShape<6, 16, 1, 5, 13, 1, 1, 2, false>();
    // Per-row path: wide channel counts, with and without stride.
    qconv_window_test::checkShape<7, 7, 8, 3, 3, 1, 1, 6, false>();
    qconv_window_test::checkShape<9, 9, 16, 3, 3, 2, 2, 5, false>();
}

namespace dwpw_reference_test {

    inline Requantizer<int32_t, int8_t> makeRq(std::size_t i)
    {
        Requantizer<int32_t, int8_t> rq;
        rq.multiplier = (static_cast<int32_t>(1) << 29) + static_cast<int32_t>(i) * 999983;
        rq.shift = 5 + static_cast<int32_t>(i % 4);
        rq.zero_point = static_cast<int8_t>(static_cast<int>(i % 5) - 2);
        rq.qmin = -128;
        rq.qmax = 127;
        // Cycle through requantizers that take the kernels' FastRequantizer
        // form and ones it must refuse: a fused activation clamp, shift 1,
        // and a zero point too large to fold at a wide shift.
        switch (i % 4)
        {
            case 1: rq.qmin = rq.zero_point; rq.qmax = 90; break;
            case 2: rq.shift = 1; break;
            case 3: rq.zero_point = 100; rq.shift = 24; rq.multiplier = INT32_MAX; break;
            default: break;
        }
        return rq;
    }

    // QDepthwiseConv2D against a direct per-pixel, per-tap reference.
    template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW,
             std::size_t SH, std::size_t SW>
    void checkDepthwise(int8_t zp, bool withBias)
    {
        typedef QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW> Layer;

        static int8_t x[Layer::InputSize];
        static int8_t w[Layer::TotalWeights];
        static int8_t y[Layer::OutputSize];
        int32_t b[C];
        Requantizer<int32_t, int8_t> rq[C];

        simd_test::fillSawtooth(x, Layer::InputSize, 11);
        simd_test::fillSawtooth(w, Layer::TotalWeights, 37);
        for (std::size_t c = 0; c < C; ++c)
        {
            b[c] = static_cast<int32_t>(c) * 31 - 57;
            rq[c] = makeRq(c);
        }

        Layer layer;
        layer.weights = w;
        layer.biases = withBias ? b : nullptr;
        layer.input_zero_point = zp;
        layer.requantizers = rq;
        layer.forward(x, y);

        for (std::size_t oh = 0; oh < Layer::OutputHeight; ++oh)
        {
            for (std::size_t ow = 0; ow < Layer::OutputWidth; ++ow)
            {
                for (std::size_t c = 0; c < C; ++c)
                {
                    int32_t acc = withBias ? b[c] : 0;
                    for (std::size_t kh = 0; kh < KH; ++kh)
                    {
                        for (std::size_t kw = 0; kw < KW; ++kw)
                        {
                            const std::size_t in = ((oh * SH + kh) * W + (ow * SW + kw)) * C + c;
                            acc += static_cast<int32_t>(w[(c * KH + kh) * KW + kw]) *
                                   (static_cast<int32_t>(x[in]) - static_cast<int32_t>(zp));
                        }
                    }
                    const std::size_t out = (oh * Layer::OutputWidth + ow) * C + c;
                    BOOST_TEST(static_cast<int>(y[out]) == static_cast<int>(rq[c].apply(acc)));
                }
            }
        }
    }

    // QPointwiseConv2D and QPointwiseConv2DPerChannel against a direct reference.
    template<std::size_t H, std::size_t W, std::size_t Cin, std::size_t F>
    void checkPointwise(int8_t zp, bool withBias)
    {
        typedef QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, Cin, F> TensorLayer;
        typedef QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, Cin, F> ChannelLayer;

        static int8_t x[H * W * Cin];
        static int8_t w[F * Cin];
        static int8_t yTensor[H * W * F];
        static int8_t yChannel[H * W * F];
        int32_t b[F];
        Requantizer<int32_t, int8_t> rq[F];

        simd_test::fillSawtooth(x, H * W * Cin, 17);
        simd_test::fillSawtooth(w, F * Cin, 23);
        for (std::size_t f = 0; f < F; ++f)
        {
            b[f] = static_cast<int32_t>(f) * 19 - 44;
            rq[f] = makeRq(f);
        }

        // The per-tensor layer runs once with a fast-form requantizer and
        // once with one that is not; the second run is checked here.
        TensorLayer tensorLayer;
        tensorLayer.weights = w;
        tensorLayer.biases = withBias ? b : nullptr;
        tensorLayer.input_zero_point = zp;
        tensorLayer.requantizer = rq[F > 1 ? 1 : 0];
        tensorLayer.forward(x, yTensor);
        bool generalOk = true;
        for (std::size_t p = 0; p < H * W; ++p)
        {
            for (std::size_t f = 0; f < F; ++f)
            {
                int32_t acc = withBias ? b[f] : 0;
                for (std::size_t i = 0; i < Cin; ++i)
                {
                    acc += static_cast<int32_t>(w[f * Cin + i]) *
                           (static_cast<int32_t>(x[p * Cin + i]) - static_cast<int32_t>(zp));
                }
                generalOk = generalOk && (yTensor[p * F + f] == rq[F > 1 ? 1 : 0].apply(acc));
            }
        }
        BOOST_TEST(generalOk);
        tensorLayer.requantizer = rq[0];
        tensorLayer.forward(x, yTensor);

        ChannelLayer channelLayer;
        channelLayer.weights = w;
        channelLayer.biases = withBias ? b : nullptr;
        channelLayer.input_zero_point = zp;
        channelLayer.requantizers = rq;
        channelLayer.forward(x, yChannel);

        for (std::size_t p = 0; p < H * W; ++p)
        {
            for (std::size_t f = 0; f < F; ++f)
            {
                int32_t acc = withBias ? b[f] : 0;
                for (std::size_t i = 0; i < Cin; ++i)
                {
                    acc += static_cast<int32_t>(w[f * Cin + i]) *
                           (static_cast<int32_t>(x[p * Cin + i]) - static_cast<int32_t>(zp));
                }
                BOOST_TEST(static_cast<int>(yTensor[p * F + f]) ==
                           static_cast<int>(rq[0].apply(acc)));
                BOOST_TEST(static_cast<int>(yChannel[p * F + f]) ==
                           static_cast<int>(rq[f].apply(acc)));
            }
        }
    }

} // namespace dwpw_reference_test

BOOST_AUTO_TEST_CASE(qdepthwise_and_pointwise_match_direct_reference)
{
    using namespace dwpw_reference_test;
    static const int8_t kZeroPoints[] = {-128, -7, 0, 127};
    for (const int8_t zp : kZeroPoints)
    {
        for (int bias = 0; bias < 2; ++bias)
        {
            const bool withBias = (bias == 1);
            checkDepthwise<9, 9, 8, 3, 3, 1, 1>(zp, withBias);
            checkDepthwise<11, 10, 3, 5, 5, 2, 2>(zp, withBias);
            checkDepthwise<4, 6, 1, 1, 3, 1, 2>(zp, withBias);
            checkDepthwise<10, 1, 16, 10, 1, 1, 1>(zp, withBias); // one output pixel per channel
            checkDepthwise<3, 3, 8, 3, 3, 1, 1>(zp, withBias);    // one output pixel, 2D window
            checkPointwise<7, 7, 8, 16>(zp, withBias);   // multi-pixel, filter-outer
            checkPointwise<3, 5, 3, 4>(zp, withBias);    // Cin not a multiple of 4
            checkPointwise<1, 1, 64, 32>(zp, withBias);  // single pixel (dense) path
            checkPointwise<2, 3, 80, 5>(zp, withBias);   // weight row past the local copy
        }
    }
}

namespace pool_reference_test {

    inline int8_t sample(std::size_t i)
    {
        return static_cast<int8_t>(static_cast<int>((i * 2654435761u) >> 24) - 128);
    }

    inline int32_t roundHalfAway(int32_t sum, int32_t area)
    {
        return (sum >= 0) ? (sum + area / 2) / area : -((-sum + area / 2) / area);
    }

    // QMaxPool2D and QAvgPool2D against a direct per-window reference. The
    // shapes exceed the layers' loop-unroll hints so the remainder paths run.
    template<std::size_t H, std::size_t W, std::size_t C, std::size_t PH, std::size_t PW,
             std::size_t SH, std::size_t SW>
    void checkPools()
    {
        typedef QMaxPool2D<int8_t, H, W, C, PH, PW, SH, SW> MaxLayer;
        typedef QAvgPool2D<int8_t, int32_t, H, W, C, PH, PW, SH, SW> AvgLayer;

        static int8_t x[MaxLayer::InputSize];
        static int8_t yMax[MaxLayer::OutputSize];
        static int8_t yAvg[AvgLayer::OutputSize];
        for (std::size_t i = 0; i < MaxLayer::InputSize; ++i)
        {
            x[i] = sample(i + 17 * C);
        }

        MaxLayer maxPool;
        maxPool.forward(x, yMax);
        AvgLayer avgPool;
        avgPool.qmin = -100;
        avgPool.qmax = 90;
        avgPool.forward(x, yAvg);

        bool ok = true;
        for (std::size_t oh = 0; oh < MaxLayer::OutputHeight; ++oh)
        {
            for (std::size_t ow = 0; ow < MaxLayer::OutputWidth; ++ow)
            {
                for (std::size_t c = 0; c < C; ++c)
                {
                    int maxVal = -129;
                    int32_t sum = 0;
                    for (std::size_t kh = 0; kh < PH; ++kh)
                    {
                        for (std::size_t kw = 0; kw < PW; ++kw)
                        {
                            const int v = x[((oh * SH + kh) * W + (ow * SW + kw)) * C + c];
                            maxVal = (v > maxVal) ? v : maxVal;
                            sum += v;
                        }
                    }
                    int32_t avg = roundHalfAway(sum, static_cast<int32_t>(PH * PW));
                    avg = (avg < -100) ? -100 : ((avg > 90) ? 90 : avg);
                    const std::size_t o = (oh * MaxLayer::OutputWidth + ow) * C + c;
                    ok = ok && (static_cast<int>(yMax[o]) == maxVal);
                    ok = ok && (static_cast<int32_t>(yAvg[o]) == avg);
                }
            }
        }
        BOOST_TEST(ok);
    }

    template<std::size_t H, std::size_t W, std::size_t C>
    void checkGlobalAvg()
    {
        typedef QGlobalAvgPool2D<int8_t, int32_t, H, W, C> Layer;

        static int8_t x[Layer::InputSize];
        int8_t y[C];
        for (std::size_t i = 0; i < Layer::InputSize; ++i)
        {
            x[i] = sample(i + 5 * H);
        }

        Layer gap;
        gap.qmin = -128;
        gap.qmax = 127;
        gap.forward(x, y);

        bool ok = true;
        for (std::size_t c = 0; c < C; ++c)
        {
            int32_t sum = 0;
            for (std::size_t p = 0; p < H * W; ++p)
            {
                sum += x[p * C + c];
            }
            ok = ok && (static_cast<int32_t>(y[c]) == roundHalfAway(sum, static_cast<int32_t>(H * W)));
        }
        BOOST_TEST(ok);
    }

} // namespace pool_reference_test

BOOST_AUTO_TEST_CASE(qpool2d_match_direct_reference)
{
    using namespace pool_reference_test;
    checkPools<18, 18, 8, 2, 2, 2, 2>();    // the KWS max-pool shape
    checkPools<13, 9, 11, 5, 3, 2, 1>();    // pool and channels past the unroll hints
    checkPools<7, 7, 3, 7, 7, 1, 1>();      // one window covering the whole input
    checkGlobalAvg<7, 7, 16>();             // the KWS global-average shape
    checkGlobalAvg<11, 10, 5>();            // rows and columns past the unroll hint
    checkGlobalAvg<1, 1, 9>();
}

BOOST_AUTO_TEST_CASE(simd_active_backend_name_reports_a_known_value)
{
    // The dispatch reports which backend it resolved to. The exact value
    // depends on the build's TINYMIND_ENABLE_SIMD_* flags, but it must be
    // one of the documented names.
    const char* const name = tinymind::simd::activeBackendName();
    BOOST_TEST(name != nullptr);
    static const char* const kKnown[] = {
        "scalar", "avx2", "avx_vnni", "avx512f", "avx512_vnni",
        "neon", "neon_dotprod", "sve", "helium_mve_i", "arm_dsp", "rvv"
    };
    bool found = false;
    for (size_t i = 0; i < sizeof(kKnown) / sizeof(kKnown[0]); ++i)
    {
        // string compare without pulling in <cstring> stylistically; the
        // test fixture already includes <cstring> transitively via Boost.
        const char* a = name;
        const char* b = kKnown[i];
        while (*a && (*a == *b)) { ++a; ++b; }
        if (*a == *b) { found = true; break; }
    }
    BOOST_TEST(found);
}

// ---------------------------------------------------------------------------
// QEmbedding -- token gather (transformer input layer).
// ---------------------------------------------------------------------------

BOOST_AUTO_TEST_CASE(qembedding_gather_selects_correct_rows)
{
    constexpr std::size_t V = 4, E = 3, S = 3;
    const int8_t table[V * E] =
    {
         10,  11,  12,   // id 0
         -5,  -6,  -7,   // id 1
         20,  21,  22,   // id 2
          1,   2,   3,   // id 3
    };

    tinymind::QEmbedding<int8_t, int8_t, V, E> emb;
    emb.table = table;
    emb.requantizer = nullptr;

    const int32_t tokens[S] = {2, 0, 3};
    int8_t out[S * E];
    emb.forward(tokens, S, out);

    for (std::size_t t = 0; t < S; ++t)
    {
        const std::size_t id = static_cast<std::size_t>(tokens[t]);
        for (std::size_t e = 0; e < E; ++e)
        {
            BOOST_TEST(static_cast<int>(out[t * E + e]) ==
                       static_cast<int>(table[id * E + e]));
        }
    }
}

BOOST_AUTO_TEST_CASE(qembedding_requantizer_rescales_gathered_codes)
{
    constexpr std::size_t V = 2, E = 4, S = 2;
    const int8_t table[V * E] =
    {
         10, -6, 0, 20,
        -12,  5, 1, -3,
    };

    // ratio = (input_scale * weight_scale) / output_scale = (2 * 1) / 1 = 2:
    // a power-of-two multiplier doubles each code exactly (no rounding noise).
    auto r = buildRequantizer<int8_t>(2.0f, 1.0f, 1.0f, 0, -128, 127);

    tinymind::QEmbedding<int8_t, int8_t, V, E> emb;
    emb.table = table;
    emb.requantizer = &r;

    const int32_t tokens[S] = {1, 0};
    int8_t out[S * E];
    emb.forward(tokens, S, out);

    for (std::size_t t = 0; t < S; ++t)
    {
        const std::size_t id = static_cast<std::size_t>(tokens[t]);
        for (std::size_t e = 0; e < E; ++e)
        {
            BOOST_TEST(static_cast<int>(out[t * E + e]) ==
                       2 * static_cast<int>(table[id * E + e]));
        }
    }
}

// ---------------------------------------------------------------------------
// QPositionalEncoding1D -- fused positional add + sinusoidal table generator.
// ---------------------------------------------------------------------------

BOOST_AUTO_TEST_CASE(qpositional_add_matches_float_reference)
{
    constexpr std::size_t S = 2, E = 3, N = S * E;

    const float in_f[N]  = {-0.4f, 0.9f, 0.1f, -1.0f, 0.5f, 0.7f};
    const float tab_f[N] = { 0.2f, -0.3f, 0.6f, 0.4f, -0.8f, 0.1f};

    const float scale_in = 0.01f;  const int32_t zp_in = -3;
    const float scale_tab = 0.008f; const int32_t zp_tab = 5;
    const float scale_out = 0.015f; const int32_t zp_out = -2;

    int8_t qin[N], qtab[N], out[N];
    quantizeBuffer<int8_t>(in_f, qin, N, scale_in, zp_in, -128, 127);
    quantizeBuffer<int8_t>(tab_f, qtab, N, scale_tab, zp_tab, -128, 127);

    tinymind::QPositionalEncoding1D<int8_t, int8_t, int8_t, S, E> pos;
    pos.table = qtab;
    const QAddParams p = buildQAddParams(scale_in, scale_tab, scale_out);
    pos.adder.input_a_zero_point = static_cast<int8_t>(zp_in);
    pos.adder.input_b_zero_point = static_cast<int8_t>(zp_tab);
    pos.adder.left_shift = p.left_shift;
    pos.adder.input_a_multiplier = p.input_a_multiplier;
    pos.adder.input_a_shift = p.input_a_shift;
    pos.adder.input_b_multiplier = p.input_b_multiplier;
    pos.adder.input_b_shift = p.input_b_shift;
    pos.adder.output_requantizer.multiplier = p.output_multiplier;
    pos.adder.output_requantizer.shift = p.output_shift;
    pos.adder.output_requantizer.zero_point = static_cast<int8_t>(zp_out);
    pos.adder.output_requantizer.qmin = -128;
    pos.adder.output_requantizer.qmax = 127;

    pos.forward(qin, out);

    for (std::size_t i = 0; i < N; ++i)
    {
        const float deq = dequantize<int8_t>(out[i], scale_out, zp_out);
        const float ref = in_f[i] + tab_f[i];
        BOOST_TEST(std::abs(deq - ref) < scale_out + 1e-3f);
    }
}

BOOST_AUTO_TEST_CASE(qpositional_sinusoidal_table_matches_formula)
{
    constexpr std::size_t S = 4, D = 4;
    float t[S * D];
    tinymind::sinusoidalPositionalTable(S, D, t);

    // pos 0: even index sin(0) = 0, odd index cos(0) = 1.
    BOOST_TEST(std::fabs(t[0] - 0.0f) < 1e-6f);
    BOOST_TEST(std::fabs(t[1] - 1.0f) < 1e-6f);
    BOOST_TEST(std::fabs(t[2] - 0.0f) < 1e-6f);
    BOOST_TEST(std::fabs(t[3] - 1.0f) < 1e-6f);

    // pos 1: pair 0 -> denom 1 -> angle 1; pair 1 -> denom 10000^0.5=100 ->
    // angle 0.01.
    BOOST_TEST(std::fabs(t[1 * D + 0] - std::sin(1.0f)) < 1e-5f);
    BOOST_TEST(std::fabs(t[1 * D + 1] - std::cos(1.0f)) < 1e-5f);
    BOOST_TEST(std::fabs(t[1 * D + 2] - std::sin(0.01f)) < 1e-5f);
    BOOST_TEST(std::fabs(t[1 * D + 3] - std::cos(0.01f)) < 1e-5f);
}

// ---------------------------------------------------------------------------
// Decoder attention float references (causal self + cross). Placed in an
// anonymous namespace so they stay file-local like the bidirectional refs.
// ---------------------------------------------------------------------------
namespace {

// Causal linear (ReLU-kernel) attention: y[t] = q'[t] . (sum_{s<=t} k'[s]^T v[s]).
template<std::size_t S, std::size_t E, std::size_t P>
void floatCausalLinearAttentionReference(const float* x, const float* w,
                                         const float* b, float* y)
{
    float q[S * P], k[S * P], v[S * P];
    const float* w_q = w;
    const float* w_k = w + E * P;
    const float* w_v = w + 2 * E * P;
    const float* b_q = b;
    const float* b_k = b + P;
    const float* b_v = b + 2 * P;

    for (std::size_t t = 0; t < S; ++t)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            float aq = b_q[p], ak = b_k[p], av = b_v[p];
            for (std::size_t e = 0; e < E; ++e)
            {
                aq += w_q[e * P + p] * x[t * E + e];
                ak += w_k[e * P + p] * x[t * E + e];
                av += w_v[e * P + p] * x[t * E + e];
            }
            q[t * P + p] = (aq < 0.0f) ? 0.0f : aq;
            k[t * P + p] = (ak < 0.0f) ? 0.0f : ak;
            v[t * P + p] = av;
        }
    }

    float kv[P * P];
    for (std::size_t i = 0; i < P * P; ++i) kv[i] = 0.0f;
    for (std::size_t t = 0; t < S; ++t)
    {
        for (std::size_t i = 0; i < P; ++i)
        {
            for (std::size_t j = 0; j < P; ++j)
            {
                kv[i * P + j] += k[t * P + i] * v[t * P + j];
            }
        }
        for (std::size_t j = 0; j < P; ++j)
        {
            float a = 0.0f;
            for (std::size_t i = 0; i < P; ++i)
            {
                a += q[t * P + i] * kv[i * P + j];
            }
            y[t * P + j] = a;
        }
    }
}

// Causal softmax attention: query t attends to keys/values j <= t.
template<std::size_t S, std::size_t E, std::size_t P>
void floatCausalSoftmaxAttentionReference(const float* x, const float* w,
                                          const float* b, float* y)
{
    float q[S * P], k[S * P], v[S * P];
    const float* w_q = w;
    const float* w_k = w + E * P;
    const float* w_v = w + 2 * E * P;
    const float* b_q = b;
    const float* b_k = b + P;
    const float* b_v = b + 2 * P;

    for (std::size_t t = 0; t < S; ++t)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            float aq = b_q[p], ak = b_k[p], av = b_v[p];
            for (std::size_t e = 0; e < E; ++e)
            {
                aq += w_q[e * P + p] * x[t * E + e];
                ak += w_k[e * P + p] * x[t * E + e];
                av += w_v[e * P + p] * x[t * E + e];
            }
            q[t * P + p] = aq;
            k[t * P + p] = ak;
            v[t * P + p] = av;
        }
    }

    const float inv = 1.0f / std::sqrt(static_cast<float>(P));
    for (std::size_t t = 0; t < S; ++t)
    {
        float sc[S];
        float m = -1.0e30f;
        for (std::size_t j = 0; j <= t; ++j)
        {
            float a = 0.0f;
            for (std::size_t p = 0; p < P; ++p)
            {
                a += q[t * P + p] * k[j * P + p];
            }
            sc[j] = a * inv;
            if (sc[j] > m) m = sc[j];
        }
        float sum = 0.0f;
        for (std::size_t j = 0; j <= t; ++j)
        {
            sc[j] = std::exp(sc[j] - m);
            sum += sc[j];
        }
        for (std::size_t p = 0; p < P; ++p)
        {
            float a = 0.0f;
            for (std::size_t j = 0; j <= t; ++j)
            {
                a += (sc[j] / sum) * v[j * P + p];
            }
            y[t * P + p] = a;
        }
    }
}

// Linear cross-attention: Q' from decoder, K'/V from encoder memory.
template<std::size_t SDec, std::size_t SEnc, std::size_t E, std::size_t P>
void floatCrossLinearReference(const float* dec, const float* mem,
                               const float* w, const float* b, float* y)
{
    const float* w_q = w;
    const float* w_k = w + E * P;
    const float* w_v = w + 2 * E * P;
    const float* b_q = b;
    const float* b_k = b + P;
    const float* b_v = b + 2 * P;

    float k[SEnc * P], v[SEnc * P];
    for (std::size_t s = 0; s < SEnc; ++s)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            float ak = b_k[p], av = b_v[p];
            for (std::size_t e = 0; e < E; ++e)
            {
                ak += w_k[e * P + p] * mem[s * E + e];
                av += w_v[e * P + p] * mem[s * E + e];
            }
            k[s * P + p] = (ak < 0.0f) ? 0.0f : ak;
            v[s * P + p] = av;
        }
    }
    float kv[P * P];
    for (std::size_t i = 0; i < P * P; ++i) kv[i] = 0.0f;
    for (std::size_t i = 0; i < P; ++i)
    {
        for (std::size_t j = 0; j < P; ++j)
        {
            for (std::size_t s = 0; s < SEnc; ++s)
            {
                kv[i * P + j] += k[s * P + i] * v[s * P + j];
            }
        }
    }
    for (std::size_t t = 0; t < SDec; ++t)
    {
        float q[P];
        for (std::size_t p = 0; p < P; ++p)
        {
            float aq = b_q[p];
            for (std::size_t e = 0; e < E; ++e)
            {
                aq += w_q[e * P + p] * dec[t * E + e];
            }
            q[p] = (aq < 0.0f) ? 0.0f : aq;
        }
        for (std::size_t j = 0; j < P; ++j)
        {
            float a = 0.0f;
            for (std::size_t i = 0; i < P; ++i)
            {
                a += q[i] * kv[i * P + j];
            }
            y[t * P + j] = a;
        }
    }
}

// Softmax cross-attention: Q from decoder, K/V from encoder, no mask.
template<std::size_t SDec, std::size_t SEnc, std::size_t E, std::size_t P>
void floatCrossSoftmaxReference(const float* dec, const float* mem,
                                const float* w, const float* b, float* y)
{
    const float* w_q = w;
    const float* w_k = w + E * P;
    const float* w_v = w + 2 * E * P;
    const float* b_q = b;
    const float* b_k = b + P;
    const float* b_v = b + 2 * P;

    float k[SEnc * P], v[SEnc * P];
    for (std::size_t s = 0; s < SEnc; ++s)
    {
        for (std::size_t p = 0; p < P; ++p)
        {
            float ak = b_k[p], av = b_v[p];
            for (std::size_t e = 0; e < E; ++e)
            {
                ak += w_k[e * P + p] * mem[s * E + e];
                av += w_v[e * P + p] * mem[s * E + e];
            }
            k[s * P + p] = ak;
            v[s * P + p] = av;
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(P));
    for (std::size_t t = 0; t < SDec; ++t)
    {
        float q[P];
        for (std::size_t p = 0; p < P; ++p)
        {
            float aq = b_q[p];
            for (std::size_t e = 0; e < E; ++e)
            {
                aq += w_q[e * P + p] * dec[t * E + e];
            }
            q[p] = aq;
        }
        float sc[SEnc];
        float m = -1.0e30f;
        for (std::size_t j = 0; j < SEnc; ++j)
        {
            float a = 0.0f;
            for (std::size_t p = 0; p < P; ++p)
            {
                a += q[p] * k[j * P + p];
            }
            sc[j] = a * inv;
            if (sc[j] > m) m = sc[j];
        }
        float sum = 0.0f;
        for (std::size_t j = 0; j < SEnc; ++j)
        {
            sc[j] = std::exp(sc[j] - m);
            sum += sc[j];
        }
        for (std::size_t p = 0; p < P; ++p)
        {
            float a = 0.0f;
            for (std::size_t j = 0; j < SEnc; ++j)
            {
                a += (sc[j] / sum) * v[j * P + p];
            }
            y[t * P + p] = a;
        }
    }
}

} // namespace

BOOST_AUTO_TEST_CASE(qcausal_linear_parity_with_float_reference)
{
    constexpr std::size_t S = 5, E = 6, P = 4;

    float x[S * E];
    for (std::size_t i = 0; i < S * E; ++i)
        x[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3);
    float w[3 * E * P];
    for (std::size_t i = 0; i < 3 * E * P; ++i)
        w[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 11) - 5);
    float b[3 * P];
    for (std::size_t i = 0; i < 3 * P; ++i)
        b[i] = 0.02f * static_cast<float>((static_cast<int>(i) % 3) - 1);

    float y_ref[S * P];
    floatCausalLinearAttentionReference<S, E, P>(x, w, b, y_ref);

    // Re-project to observe per-tensor ranges. The cumulative KV peaks at the
    // last position (== the full-sequence sum), so the bidirectional KV range
    // is a safe calibration upper bound for every prefix.
    float q_buf[S * P], k_buf[S * P], v_buf[S * P], kv_buf[P * P];
    {
        const float* wq = w; const float* wk = w + E * P; const float* wv = w + 2 * E * P;
        const float* bq = b; const float* bk = b + P;     const float* bv = b + 2 * P;
        for (std::size_t t = 0; t < S; ++t)
            for (std::size_t p = 0; p < P; ++p)
            {
                float aq = bq[p], ak = bk[p], av = bv[p];
                for (std::size_t e = 0; e < E; ++e)
                {
                    aq += wq[e * P + p] * x[t * E + e];
                    ak += wk[e * P + p] * x[t * E + e];
                    av += wv[e * P + p] * x[t * E + e];
                }
                q_buf[t * P + p] = (aq < 0.0f) ? 0.0f : aq;
                k_buf[t * P + p] = (ak < 0.0f) ? 0.0f : ak;
                v_buf[t * P + p] = av;
            }
        for (std::size_t i = 0; i < P; ++i)
            for (std::size_t j = 0; j < P; ++j)
            {
                float a = 0.0f;
                for (std::size_t t = 0; t < S; ++t) a += k_buf[t * P + i] * v_buf[t * P + j];
                kv_buf[i * P + j] = a;
            }
    }

    const float x_scale  = absmaxBuf(x, S * E) / 127.0f;
    const float wq_scale = absmaxBuf(w,             E * P) / 127.0f;
    const float wk_scale = absmaxBuf(w + E * P,     E * P) / 127.0f;
    const float wv_scale = absmaxBuf(w + 2 * E * P, E * P) / 127.0f;
    const float q_scale  = absmaxBuf(q_buf,  S * P) / 127.0f;
    const float k_scale  = absmaxBuf(k_buf,  S * P) / 127.0f;
    const float v_scale  = absmaxBuf(v_buf,  S * P) / 127.0f;
    const float kv_scale = absmaxBuf(kv_buf, P * P) / 127.0f;
    const float y_scale  = absmaxBuf(y_ref,  S * P) / 127.0f;

    int8_t x_q[S * E];
    int8_t w_q[3 * E * P];
    int32_t b_q[3 * P];
    quantizeBuffer<int8_t>(x, x_q, S * E, x_scale, 0, -128, 127);
    quantizeSymToI8(w,             E * P, wq_scale, w_q);
    quantizeSymToI8(w + E * P,     E * P, wk_scale, w_q + E * P);
    quantizeSymToI8(w + 2 * E * P, E * P, wv_scale, w_q + 2 * E * P);
    for (std::size_t p = 0; p < P; ++p)
    {
        b_q[p] = static_cast<int32_t>(std::lround(static_cast<double>(b[p]) /
            (static_cast<double>(x_scale) * static_cast<double>(wq_scale))));
        b_q[P + p] = static_cast<int32_t>(std::lround(static_cast<double>(b[P + p]) /
            (static_cast<double>(x_scale) * static_cast<double>(wk_scale))));
        b_q[2 * P + p] = static_cast<int32_t>(std::lround(static_cast<double>(b[2 * P + p]) /
            (static_cast<double>(x_scale) * static_cast<double>(wv_scale))));
    }

    tinymind::QCausalAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t,
                                 S, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.input_zero_point = 0;
    attn.q_zero_point = 0; attn.k_zero_point = 0; attn.v_zero_point = 0;
    attn.kv_zero_point = 0;
    attn.q_requantizer = buildRequantizer<int8_t>(x_scale, wq_scale, q_scale, 0, 0, 127);
    attn.k_requantizer = buildRequantizer<int8_t>(x_scale, wk_scale, k_scale, 0, 0, 127);
    attn.v_requantizer = buildRequantizer<int8_t>(x_scale, wv_scale, v_scale, 0, -128, 127);
    attn.kv_requantizer = buildRequantizer<int8_t>(k_scale, v_scale, kv_scale, 0, -128, 127);
    attn.output_requantizer = buildRequantizer<int8_t>(q_scale, kv_scale, y_scale, 0, -128, 127);

    decltype(attn)::KVState state;
    int8_t q_sc[S * P], k_sc[S * P], v_sc[S * P], kv_sc[P * P], y_q[S * P];
    attn.forward(x_q, state, q_sc, k_sc, v_sc, kv_sc, y_q);

    const float y_ref_max = absmaxBuf(y_ref, S * P);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < S * P; ++i)
    {
        const float y_back = dequantize<int8_t>(y_q[i], y_scale, 0);
        const float e = std::fabs(y_back - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    BOOST_TEST(max_err < 0.10f * y_ref_max);
}

BOOST_AUTO_TEST_CASE(qcausal_linear_step_equals_forward)
{
    // Incremental decode must reproduce the full-sequence pass byte-for-byte.
    constexpr std::size_t S = 6, E = 4, P = 3;

    int8_t x_q[S * E];
    for (std::size_t i = 0; i < S * E; ++i)
        x_q[i] = static_cast<int8_t>((static_cast<int>(i) * 7 % 31) - 15);
    int8_t w_q[3 * E * P];
    for (std::size_t i = 0; i < 3 * E * P; ++i)
        w_q[i] = static_cast<int8_t>((static_cast<int>(i) * 5 % 17) - 8);
    int32_t b_q[3 * P] = {0};

    tinymind::QCausalAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t,
                                 S, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.input_zero_point = 0;
    attn.q_zero_point = 0; attn.k_zero_point = 0; attn.v_zero_point = 0;
    attn.kv_zero_point = 0;
    attn.q_requantizer = makeI8Requant(kQ31One, 6, 0);
    attn.k_requantizer = makeI8Requant(kQ31One, 6, 0);
    attn.v_requantizer = makeI8Requant(kQ31One, 6, 0);
    attn.kv_requantizer = makeI8Requant(kQ31One, 6, 0);
    attn.output_requantizer = makeI8Requant(kQ31One, 6, 0);

    decltype(attn)::KVState fwd_state;
    int8_t q_sc[S * P], k_sc[S * P], v_sc[S * P], kv_sc[P * P], y_fwd[S * P];
    attn.forward(x_q, fwd_state, q_sc, k_sc, v_sc, kv_sc, y_fwd);

    decltype(attn)::KVState step_state;
    step_state.reset();
    int8_t y_step[S * P];
    int8_t q_r[P], k_r[P], v_r[P], kv_r[P * P];
    for (std::size_t t = 0; t < S; ++t)
    {
        attn.step(x_q + t * E, step_state, q_r, k_r, v_r, kv_r, y_step + t * P);
    }

    for (std::size_t i = 0; i < S * P; ++i)
    {
        BOOST_TEST(static_cast<int>(y_step[i]) == static_cast<int>(y_fwd[i]));
    }
}

BOOST_AUTO_TEST_CASE(qcausal_linear_sum_saturates_on_a_long_sequence)
{
    // Nothing bounds a decoded sequence, so K^T V grows until reset(). With
    // the projections at their ends it passes int32 after 33,025 tokens,
    // where it used to wrap and flip the output from 126 to -127. Each case
    // runs past that and is checked against the sum clamped in 64 bits.
    typedef tinymind::QCausalAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, 1, 1, 1> Attention;
    const int8_t weights[3] = {1, 1, 1};
    for (int direction = -1; direction <= 1; direction += 2)
    {
        Attention attn;
        attn.weights = weights;
        attn.biases = nullptr;
        attn.input_zero_point = 0;
        attn.q_zero_point = 0;
        attn.k_zero_point = -128;
        attn.v_zero_point = static_cast<int8_t>((direction > 0) ? -128 : 127);
        attn.kv_zero_point = 0;
        // Q' is always 1, K' always 127; V sits at the end away from its
        // zero point, so every token adds 255 * 255 or takes it away.
        attn.q_requantizer = makeI8Requant(kQ31One, 0, 0);
        attn.q_requantizer.qmin = 1;
        attn.q_requantizer.qmax = 1;
        attn.k_requantizer = makeI8Requant(kQ31One, 0, 0);
        attn.k_requantizer.qmin = 127;
        attn.v_requantizer = makeI8Requant(kQ31One, 0, 0);
        attn.v_requantizer.qmin = static_cast<int8_t>((direction > 0) ? 127 : -128);
        attn.v_requantizer.qmax = attn.v_requantizer.qmin;
        attn.kv_requantizer = makeI8Requant(kQ31One, 24, 0);
        attn.output_requantizer = makeI8Requant(kQ31One, 0, 0);

        Attention::KVState state;
        state.reset();
        const int8_t x = 0;
        int8_t q, k, v, kv, y = 0;
        int64_t expected = 0;
        bool sumsMatch = true;
        bool signKept = true;
        for (int step = 0; step < 40000; ++step)
        {
            attn.step(&x, state, &q, &k, &v, &kv, &y);
            expected += static_cast<int64_t>(direction) * 255 * 255;
            expected = (expected > INT32_MAX) ? INT32_MAX : ((expected < INT32_MIN) ? INT32_MIN : expected);
            sumsMatch = sumsMatch && (state.kv[0] == static_cast<int32_t>(expected));
            signKept = signKept && ((y * direction) >= 0);
        }
        BOOST_TEST(sumsMatch);
        BOOST_TEST(signKept);
        BOOST_TEST(state.kv[0] == ((direction > 0) ? INT32_MAX : INT32_MIN));
        BOOST_TEST(static_cast<int>(y) == ((direction > 0) ? 127 : -128));

        // The sum still moves back from the end it was held at.
        state.add(0, -direction);
        BOOST_TEST(state.kv[0] == ((direction > 0) ? INT32_MAX - 1 : INT32_MIN + 1));
    }

    // The same rule in 64 bits, and at the very ends of the type.
    tinymind::QLinearKVState<int64_t, 1> wide;
    wide.reset();
    wide.add(0, INT64_MAX);
    wide.add(0, 1);
    BOOST_TEST(wide.kv[0] == INT64_MAX);
    wide.reset();
    wide.add(0, INT64_MIN);
    wide.add(0, -1);
    BOOST_TEST(wide.kv[0] == INT64_MIN);
}

BOOST_AUTO_TEST_CASE(qattention_int16_projections_sum_in_64_bits)
{
    // Three tokens of large int16 projections: K^T V is 3 * 32258^2, past
    // INT32_MAX. An int32_t AccumType wrapped it to a negative number, and is
    // refused at compile time now (qattention_static_regressions).
    typedef tinymind::QAttention1D<int8_t, int8_t, int64_t, int16_t, int16_t, int16_t, 3, 16, 1> Attention;
    int8_t weights[Attention::TotalWeights];
    std::fill(weights, weights + Attention::TotalWeights, static_cast<int8_t>(127));
    int8_t input[Attention::InputSize];
    std::fill(input, input + Attention::InputSize, static_cast<int8_t>(127));

    typedef tinymind::Requantizer<int64_t, int16_t> ToInt16;
    const ToInt16 projection = {1 << 30, 2, 0, -32768, 32767};   // 1 / 8
    const ToInt16 toKV       = {1 << 30, 17, 0, -32768, 32767};  // 2^-18
    const ToInt16 toOutput   = {1 << 30, 14, 0, -32768, 32767};  // 2^-15
    const Attention attn = {weights, nullptr, 0, 0, 0, 0, 0, projection, projection, projection, toKV, toOutput};

    int16_t q[3], k[3], v[3], kv[1], output[3];
    attn.forward(input, q, k, v, kv, output);
    for (int t = 0; t < 3; ++t)
    {
        BOOST_TEST(q[t] == 32258);   // 16 * 127 * 127 / 8
        BOOST_TEST(k[t] == 32258);
        BOOST_TEST(v[t] == 32258);
        BOOST_TEST(output[t] == 11723);
    }
    BOOST_TEST(kv[0] == 11908);      // 3 * 32258^2 / 2^18
}

BOOST_AUTO_TEST_CASE(qattention_softmax_largest_sums)
{
    const tinymind::Requantizer<int32_t, int8_t> high = {INT32_MAX, 0, 0, 127, 127};
    std::vector<int32_t> lut(256, 0);
    lut[255] = 1 << 30;

    // The most projection values an int32_t holds, all at their extreme: one
    // more turned the score from 127 into -128 (#426), and is refused at
    // compile time now.
    {
        typedef tinymind::QAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, int8_t, 1, 1, 33025> Layer;
        const tinymind::Requantizer<int32_t, int8_t> scaled = {INT32_MAX, 24, 0, -128, 127};
        const std::vector<int8_t> weights(Layer::TotalWeights, 0);
        const Layer layer = {weights.data(), nullptr, 0, -128, -128, -128, -128, high, high, high, scaled, lut.data(), -128, 127, scaled};
        const int8_t input[1] = {0};
        std::vector<int8_t> q(33025), k(33025), v(33025), output(33025);
        int8_t score[1], attention[1];
        layer.forward(input, q.data(), k.data(), v.data(), score, attention, output.data());
        BOOST_TEST(static_cast<int>(score[0]) == 127);
    }

    // The largest sum of a row of attention weights: 512 equal scores have
    // shares of half a step each, which all round up to 1.
    {
        typedef tinymind::QAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, int8_t, 512, 1, 1> Layer;
        const tinymind::Requantizer<int32_t, int8_t> scaled = {1 << 30, 9, 0, -128, 127};  // 1 / 1024
        const int8_t weights[3] = {0, 0, 0};
        const Layer layer = {weights, nullptr, 0, -128, -128, -128, -128, high, high, high, scaled, lut.data(), -128, 127, scaled};
        const std::vector<int8_t> input(512, 0);
        std::vector<int8_t> q(512), k(512), v(512), score(512 * 512), attention(512 * 512), output(512);
        layer.forward(input.data(), q.data(), k.data(), v.data(), score.data(), attention.data(), output.data());
        BOOST_TEST((std::count(attention.begin(), attention.end(), static_cast<int8_t>(-127)) == 512 * 512));
        BOOST_TEST((std::count(output.begin(), output.end(), static_cast<int8_t>(127)) == 512));  // 512 * 255 / 1024
    }
}

BOOST_AUTO_TEST_CASE(qcausal_softmax_parity_with_float_reference)
{
    constexpr std::size_t S = 5, E = 6, P = 4;

    float x[S * E];
    for (std::size_t i = 0; i < S * E; ++i)
        x[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 5) - 2);
    float w[3 * E * P];
    for (std::size_t i = 0; i < 3 * E * P; ++i)
        w[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 9) - 4);
    float b[3 * P] = {0};

    float y_ref[S * P];
    floatCausalSoftmaxAttentionReference<S, E, P>(x, w, b, y_ref);

    float q_buf[S * P], k_buf[S * P], v_buf[S * P], scores_buf[S * S];
    {
        const float* wq = w; const float* wk = w + E * P; const float* wv = w + 2 * E * P;
        for (std::size_t t = 0; t < S; ++t)
            for (std::size_t p = 0; p < P; ++p)
            {
                float aq = 0.0f, ak = 0.0f, av = 0.0f;
                for (std::size_t e = 0; e < E; ++e)
                {
                    aq += wq[e * P + p] * x[t * E + e];
                    ak += wk[e * P + p] * x[t * E + e];
                    av += wv[e * P + p] * x[t * E + e];
                }
                q_buf[t * P + p] = aq; k_buf[t * P + p] = ak; v_buf[t * P + p] = av;
            }
        const float inv = 1.0f / std::sqrt(static_cast<float>(P));
        for (std::size_t i = 0; i < S; ++i)
            for (std::size_t j = 0; j < S; ++j)
            {
                float a = 0.0f;
                for (std::size_t p = 0; p < P; ++p) a += q_buf[i * P + p] * k_buf[j * P + p];
                scores_buf[i * S + j] = a * inv;
            }
    }

    const float x_scale  = absmaxBuf(x, S * E) / 127.0f;
    const float wq_scale = absmaxBuf(w,             E * P) / 127.0f;
    const float wk_scale = absmaxBuf(w + E * P,     E * P) / 127.0f;
    const float wv_scale = absmaxBuf(w + 2 * E * P, E * P) / 127.0f;
    const float q_scale  = absmaxBuf(q_buf, S * P) / 127.0f;
    const float k_scale  = absmaxBuf(k_buf, S * P) / 127.0f;
    const float v_scale  = absmaxBuf(v_buf, S * P) / 127.0f;
    const float score_scale = absmaxBuf(scores_buf, S * S) / 127.0f;
    const float attn_scale  = 1.0f / 256.0f;
    const float y_scale  = absmaxBuf(y_ref, S * P) / 127.0f;

    int8_t x_q[S * E];
    int8_t w_q[3 * E * P];
    int32_t b_q[3 * P] = {0};
    quantizeBuffer<int8_t>(x, x_q, S * E, x_scale, 0, -128, 127);
    quantizeSymToI8(w,             E * P, wq_scale, w_q);
    quantizeSymToI8(w + E * P,     E * P, wk_scale, w_q + E * P);
    quantizeSymToI8(w + 2 * E * P, E * P, wv_scale, w_q + 2 * E * P);

    int32_t exp_lut[256];
    buildQSoftmaxExpLUT(score_scale, exp_lut);

    tinymind::QCausalAttentionSoftmax1D<int8_t, int8_t, int32_t,
                                        int8_t, int8_t, int8_t, int8_t,
                                        S, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.input_zero_point = 0;
    attn.q_zero_point = 0; attn.k_zero_point = 0; attn.v_zero_point = 0;
    attn.attn_zero_point = -128;
    attn.q_requantizer = buildRequantizer<int8_t>(x_scale, wq_scale, q_scale, 0, -128, 127);
    attn.k_requantizer = buildRequantizer<int8_t>(x_scale, wk_scale, k_scale, 0, -128, 127);
    attn.v_requantizer = buildRequantizer<int8_t>(x_scale, wv_scale, v_scale, 0, -128, 127);
    {
        Requantizer<int32_t, int8_t> r;
        const double ratio = (static_cast<double>(q_scale) * static_cast<double>(k_scale)) /
            static_cast<double>(score_scale) * qAttentionInvSqrt(P);
        int32_t mult = 0, shft = 0;
        quantizeMultiplier(ratio, mult, shft);
        r.multiplier = mult; r.shift = shft; r.zero_point = 0; r.qmin = -128; r.qmax = 127;
        attn.score_requantizer = r;
    }
    attn.softmax_exp_lut = exp_lut;
    attn.attn_qmin = -128; attn.attn_qmax = 127;
    attn.output_requantizer = buildRequantizer<int8_t>(attn_scale, v_scale, y_scale, 0, -128, 127);

    decltype(attn)::KVCache cache;
    int8_t q_sc[S * P], k_sc[S * P], v_sc[S * P];
    int8_t score_sc[S], attn_sc[S], y_q[S * P];
    attn.forward(x_q, cache, q_sc, k_sc, v_sc, score_sc, attn_sc, y_q);

    const float y_ref_max = absmaxBuf(y_ref, S * P);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < S * P; ++i)
    {
        const float y_back = dequantize<int8_t>(y_q[i], y_scale, 0);
        const float e = std::fabs(y_back - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    BOOST_TEST(max_err < 0.16f * y_ref_max);
}

BOOST_AUTO_TEST_CASE(qcausal_softmax_step_equals_forward)
{
    constexpr std::size_t S = 6, E = 4, P = 3;

    int8_t x_q[S * E];
    for (std::size_t i = 0; i < S * E; ++i)
        x_q[i] = static_cast<int8_t>((static_cast<int>(i) * 7 % 31) - 15);
    int8_t w_q[3 * E * P];
    for (std::size_t i = 0; i < 3 * E * P; ++i)
        w_q[i] = static_cast<int8_t>((static_cast<int>(i) * 5 % 17) - 8);
    int32_t b_q[3 * P] = {0};
    int32_t exp_lut[256];
    buildQSoftmaxExpLUT(0.5f, exp_lut);

    tinymind::QCausalAttentionSoftmax1D<int8_t, int8_t, int32_t,
                                        int8_t, int8_t, int8_t, int8_t,
                                        S, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.input_zero_point = 0;
    attn.q_zero_point = 0; attn.k_zero_point = 0; attn.v_zero_point = 0;
    attn.attn_zero_point = -128;
    attn.q_requantizer = makeI8Requant(kQ31One, 6, 0);
    attn.k_requantizer = makeI8Requant(kQ31One, 6, 0);
    attn.v_requantizer = makeI8Requant(kQ31One, 6, 0);
    attn.score_requantizer = makeI8Requant(kQ31One, 6, 0);
    attn.softmax_exp_lut = exp_lut;
    attn.attn_qmin = -128; attn.attn_qmax = 127;
    attn.output_requantizer = makeI8Requant(kQ31One, 6, 0);

    decltype(attn)::KVCache fwd_cache;
    int8_t q_sc[S * P], k_sc[S * P], v_sc[S * P];
    int8_t score_sc[S], attn_sc[S], y_fwd[S * P];
    attn.forward(x_q, fwd_cache, q_sc, k_sc, v_sc, score_sc, attn_sc, y_fwd);

    decltype(attn)::KVCache step_cache;
    step_cache.reset();
    int8_t y_step[S * P];
    int8_t q_r[P], k_r[P], v_r[P], sc_r[S], at_r[S];
    for (std::size_t t = 0; t < S; ++t)
    {
        attn.step(x_q + t * E, step_cache, q_r, k_r, v_r, sc_r, at_r, y_step + t * P);
    }

    for (std::size_t i = 0; i < S * P; ++i)
    {
        BOOST_TEST(static_cast<int>(y_step[i]) == static_cast<int>(y_fwd[i]));
    }
}

BOOST_AUTO_TEST_CASE(qcross_linear_parity_with_float_reference)
{
    constexpr std::size_t SDec = 4, SEnc = 5, E = 6, P = 4;

    float dec[SDec * E], mem[SEnc * E];
    for (std::size_t i = 0; i < SDec * E; ++i)
        dec[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3);
    for (std::size_t i = 0; i < SEnc * E; ++i)
        mem[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 5) - 2);
    float w[3 * E * P];
    for (std::size_t i = 0; i < 3 * E * P; ++i)
        w[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 11) - 5);
    float b[3 * P];
    for (std::size_t i = 0; i < 3 * P; ++i)
        b[i] = 0.02f * static_cast<float>((static_cast<int>(i) % 3) - 1);

    float y_ref[SDec * P];
    floatCrossLinearReference<SDec, SEnc, E, P>(dec, mem, w, b, y_ref);

    float q_buf[SDec * P], k_buf[SEnc * P], v_buf[SEnc * P], kv_buf[P * P];
    {
        const float* wq = w; const float* wk = w + E * P; const float* wv = w + 2 * E * P;
        const float* bq = b; const float* bk = b + P;     const float* bv = b + 2 * P;
        for (std::size_t s = 0; s < SEnc; ++s)
            for (std::size_t p = 0; p < P; ++p)
            {
                float ak = bk[p], av = bv[p];
                for (std::size_t e = 0; e < E; ++e)
                {
                    ak += wk[e * P + p] * mem[s * E + e];
                    av += wv[e * P + p] * mem[s * E + e];
                }
                k_buf[s * P + p] = (ak < 0.0f) ? 0.0f : ak;
                v_buf[s * P + p] = av;
            }
        for (std::size_t t = 0; t < SDec; ++t)
            for (std::size_t p = 0; p < P; ++p)
            {
                float aq = bq[p];
                for (std::size_t e = 0; e < E; ++e) aq += wq[e * P + p] * dec[t * E + e];
                q_buf[t * P + p] = (aq < 0.0f) ? 0.0f : aq;
            }
        for (std::size_t i = 0; i < P; ++i)
            for (std::size_t j = 0; j < P; ++j)
            {
                float a = 0.0f;
                for (std::size_t s = 0; s < SEnc; ++s) a += k_buf[s * P + i] * v_buf[s * P + j];
                kv_buf[i * P + j] = a;
            }
    }

    const float d_scale  = absmaxBuf(dec, SDec * E) / 127.0f;
    const float m_scale  = absmaxBuf(mem, SEnc * E) / 127.0f;
    // Single input scale shared by Q (decoder) and K/V (encoder) projections.
    const float in_scale = (d_scale > m_scale) ? d_scale : m_scale;
    const float wq_scale = absmaxBuf(w,             E * P) / 127.0f;
    const float wk_scale = absmaxBuf(w + E * P,     E * P) / 127.0f;
    const float wv_scale = absmaxBuf(w + 2 * E * P, E * P) / 127.0f;
    const float q_scale  = absmaxBuf(q_buf,  SDec * P) / 127.0f;
    const float k_scale  = absmaxBuf(k_buf,  SEnc * P) / 127.0f;
    const float v_scale  = absmaxBuf(v_buf,  SEnc * P) / 127.0f;
    const float kv_scale = absmaxBuf(kv_buf, P * P) / 127.0f;
    const float y_scale  = absmaxBuf(y_ref,  SDec * P) / 127.0f;

    int8_t dec_q[SDec * E], mem_q[SEnc * E];
    int8_t w_q[3 * E * P];
    int32_t b_q[3 * P];
    quantizeBuffer<int8_t>(dec, dec_q, SDec * E, in_scale, 0, -128, 127);
    quantizeBuffer<int8_t>(mem, mem_q, SEnc * E, in_scale, 0, -128, 127);
    quantizeSymToI8(w,             E * P, wq_scale, w_q);
    quantizeSymToI8(w + E * P,     E * P, wk_scale, w_q + E * P);
    quantizeSymToI8(w + 2 * E * P, E * P, wv_scale, w_q + 2 * E * P);
    for (std::size_t p = 0; p < P; ++p)
    {
        b_q[p] = static_cast<int32_t>(std::lround(static_cast<double>(b[p]) /
            (static_cast<double>(in_scale) * static_cast<double>(wq_scale))));
        b_q[P + p] = static_cast<int32_t>(std::lround(static_cast<double>(b[P + p]) /
            (static_cast<double>(in_scale) * static_cast<double>(wk_scale))));
        b_q[2 * P + p] = static_cast<int32_t>(std::lround(static_cast<double>(b[2 * P + p]) /
            (static_cast<double>(in_scale) * static_cast<double>(wv_scale))));
    }

    tinymind::QCrossAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t,
                                SDec, SEnc, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.q_input_zero_point = 0; attn.kv_input_zero_point = 0;
    attn.q_zero_point = 0; attn.k_zero_point = 0; attn.v_zero_point = 0;
    attn.kv_zero_point = 0;
    attn.q_requantizer = buildRequantizer<int8_t>(in_scale, wq_scale, q_scale, 0, 0, 127);
    attn.k_requantizer = buildRequantizer<int8_t>(in_scale, wk_scale, k_scale, 0, 0, 127);
    attn.v_requantizer = buildRequantizer<int8_t>(in_scale, wv_scale, v_scale, 0, -128, 127);
    attn.kv_requantizer = buildRequantizer<int8_t>(k_scale, v_scale, kv_scale, 0, -128, 127);
    attn.output_requantizer = buildRequantizer<int8_t>(q_scale, kv_scale, y_scale, 0, -128, 127);

    int8_t k_sc[SEnc * P], v_sc[SEnc * P], kv_sc[P * P], q_sc[SDec * P], y_q[SDec * P];
    attn.forward(dec_q, mem_q, k_sc, v_sc, kv_sc, q_sc, y_q);

    const float y_ref_max = absmaxBuf(y_ref, SDec * P);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < SDec * P; ++i)
    {
        const float y_back = dequantize<int8_t>(y_q[i], y_scale, 0);
        const float e = std::fabs(y_back - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    BOOST_TEST(max_err < 0.12f * y_ref_max);
}

BOOST_AUTO_TEST_CASE(qcross_softmax_parity_with_float_reference)
{
    constexpr std::size_t SDec = 4, SEnc = 5, E = 6, P = 4;

    float dec[SDec * E], mem[SEnc * E];
    for (std::size_t i = 0; i < SDec * E; ++i)
        dec[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3);
    for (std::size_t i = 0; i < SEnc * E; ++i)
        mem[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 5) - 2);
    float w[3 * E * P];
    for (std::size_t i = 0; i < 3 * E * P; ++i)
        w[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 9) - 4);
    // Non-zero biases keep the softmax-weighted value average off zero; with
    // these symmetric inputs a bias-free projection would cancel to ~0 and the
    // relative-error tolerance would be meaningless.
    float b[3 * P];
    for (std::size_t i = 0; i < 3 * P; ++i)
        b[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 3) + 1);

    float y_ref[SDec * P];
    floatCrossSoftmaxReference<SDec, SEnc, E, P>(dec, mem, w, b, y_ref);

    float q_buf[SDec * P], k_buf[SEnc * P], v_buf[SEnc * P], scores_buf[SDec * SEnc];
    {
        const float* wq = w; const float* wk = w + E * P; const float* wv = w + 2 * E * P;
        const float* bq = b; const float* bk = b + P;     const float* bv = b + 2 * P;
        for (std::size_t s = 0; s < SEnc; ++s)
            for (std::size_t p = 0; p < P; ++p)
            {
                float ak = bk[p], av = bv[p];
                for (std::size_t e = 0; e < E; ++e)
                {
                    ak += wk[e * P + p] * mem[s * E + e];
                    av += wv[e * P + p] * mem[s * E + e];
                }
                k_buf[s * P + p] = ak; v_buf[s * P + p] = av;
            }
        for (std::size_t t = 0; t < SDec; ++t)
            for (std::size_t p = 0; p < P; ++p)
            {
                float aq = bq[p];
                for (std::size_t e = 0; e < E; ++e) aq += wq[e * P + p] * dec[t * E + e];
                q_buf[t * P + p] = aq;
            }
        const float inv = 1.0f / std::sqrt(static_cast<float>(P));
        for (std::size_t t = 0; t < SDec; ++t)
            for (std::size_t j = 0; j < SEnc; ++j)
            {
                float a = 0.0f;
                for (std::size_t p = 0; p < P; ++p) a += q_buf[t * P + p] * k_buf[j * P + p];
                scores_buf[t * SEnc + j] = a * inv;
            }
    }

    const float d_scale  = absmaxBuf(dec, SDec * E) / 127.0f;
    const float m_scale  = absmaxBuf(mem, SEnc * E) / 127.0f;
    const float in_scale = (d_scale > m_scale) ? d_scale : m_scale;
    const float wq_scale = absmaxBuf(w,             E * P) / 127.0f;
    const float wk_scale = absmaxBuf(w + E * P,     E * P) / 127.0f;
    const float wv_scale = absmaxBuf(w + 2 * E * P, E * P) / 127.0f;
    const float q_scale  = absmaxBuf(q_buf, SDec * P) / 127.0f;
    const float k_scale  = absmaxBuf(k_buf, SEnc * P) / 127.0f;
    const float v_scale  = absmaxBuf(v_buf, SEnc * P) / 127.0f;
    const float score_scale = absmaxBuf(scores_buf, SDec * SEnc) / 127.0f;
    const float attn_scale  = 1.0f / 256.0f;
    const float y_scale  = absmaxBuf(y_ref, SDec * P) / 127.0f;

    int8_t dec_q[SDec * E], mem_q[SEnc * E];
    int8_t w_q[3 * E * P];
    int32_t b_q[3 * P];
    quantizeBuffer<int8_t>(dec, dec_q, SDec * E, in_scale, 0, -128, 127);
    quantizeBuffer<int8_t>(mem, mem_q, SEnc * E, in_scale, 0, -128, 127);
    quantizeSymToI8(w,             E * P, wq_scale, w_q);
    quantizeSymToI8(w + E * P,     E * P, wk_scale, w_q + E * P);
    quantizeSymToI8(w + 2 * E * P, E * P, wv_scale, w_q + 2 * E * P);
    for (std::size_t p = 0; p < P; ++p)
    {
        b_q[p] = static_cast<int32_t>(std::lround(static_cast<double>(b[p]) /
            (static_cast<double>(in_scale) * static_cast<double>(wq_scale))));
        b_q[P + p] = static_cast<int32_t>(std::lround(static_cast<double>(b[P + p]) /
            (static_cast<double>(in_scale) * static_cast<double>(wk_scale))));
        b_q[2 * P + p] = static_cast<int32_t>(std::lround(static_cast<double>(b[2 * P + p]) /
            (static_cast<double>(in_scale) * static_cast<double>(wv_scale))));
    }

    int32_t exp_lut[256];
    buildQSoftmaxExpLUT(score_scale, exp_lut);

    tinymind::QCrossAttentionSoftmax1D<int8_t, int8_t, int32_t,
                                       int8_t, int8_t, int8_t, int8_t,
                                       SDec, SEnc, E, P> attn;
    attn.weights = w_q;
    attn.biases  = b_q;
    attn.q_input_zero_point = 0; attn.kv_input_zero_point = 0;
    attn.q_zero_point = 0; attn.k_zero_point = 0; attn.v_zero_point = 0;
    attn.attn_zero_point = -128;
    attn.q_requantizer = buildRequantizer<int8_t>(in_scale, wq_scale, q_scale, 0, -128, 127);
    attn.k_requantizer = buildRequantizer<int8_t>(in_scale, wk_scale, k_scale, 0, -128, 127);
    attn.v_requantizer = buildRequantizer<int8_t>(in_scale, wv_scale, v_scale, 0, -128, 127);
    {
        Requantizer<int32_t, int8_t> r;
        const double ratio = (static_cast<double>(q_scale) * static_cast<double>(k_scale)) /
            static_cast<double>(score_scale) * qAttentionInvSqrt(P);
        int32_t mult = 0, shft = 0;
        quantizeMultiplier(ratio, mult, shft);
        r.multiplier = mult; r.shift = shft; r.zero_point = 0; r.qmin = -128; r.qmax = 127;
        attn.score_requantizer = r;
    }
    attn.softmax_exp_lut = exp_lut;
    attn.attn_qmin = -128; attn.attn_qmax = 127;
    attn.output_requantizer = buildRequantizer<int8_t>(attn_scale, v_scale, y_scale, 0, -128, 127);

    decltype(attn)::KVCache cache;
    int8_t q_sc[SDec * P], score_sc[SEnc], attn_sc[SEnc], y_q[SDec * P];
    attn.forward(dec_q, mem_q, cache, q_sc, score_sc, attn_sc, y_q);

    const float y_ref_max = absmaxBuf(y_ref, SDec * P);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < SDec * P; ++i)
    {
        const float y_back = dequantize<int8_t>(y_q[i], y_scale, 0);
        const float e = std::fabs(y_back - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    BOOST_TEST(max_err < 0.16f * y_ref_max);
}

// ---------------------------------------------------------------------------
// Diagonal state-space (qssm.hpp) float references + tests.
// ---------------------------------------------------------------------------
namespace {

template<std::size_t T, std::size_t C>
void floatSSMReference(const float* x, const float* a, const float* b,
                       const float* c, const float* d, float* y)
{
    float s[C];
    for (std::size_t ch = 0; ch < C; ++ch) s[ch] = 0.0f;
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t ch = 0; ch < C; ++ch)
        {
            s[ch] = a[ch] * s[ch] + b[ch] * x[t * C + ch];
            y[t * C + ch] = c[ch] * s[ch] + d[ch] * x[t * C + ch];
        }
}

template<std::size_t T, std::size_t C>
void floatSelectiveSSMReference(const float* x, const float* a, const float* b,
                                const float* c, const float* d,
                                const float* wg, const float* bg, float* y)
{
    float s[C];
    for (std::size_t ch = 0; ch < C; ++ch) s[ch] = 0.0f;
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t ch = 0; ch < C; ++ch)
        {
            float g = wg[ch] * x[t * C + ch] + bg[ch];
            if (g < 0.0f) g = 0.0f;
            if (g > 1.0f) g = 1.0f;
            s[ch] = a[ch] * s[ch] + g * b[ch] * x[t * C + ch];
            y[t * C + ch] = c[ch] * s[ch] + d[ch] * x[t * C + ch];
        }
}

} // namespace

BOOST_AUTO_TEST_CASE(qssm_lti_parity_with_float_reference)
{
    constexpr std::size_t T = 12, C = 4;

    float x[T * C];
    for (std::size_t i = 0; i < T * C; ++i)
        x[i] = 0.4f * std::sin(0.7f * static_cast<float>(i) + 0.3f);
    // |a| < 1 for stability.
    float a[C] = {0.80f, -0.55f, 0.62f, 0.40f};
    float b[C] = {0.5f, 0.7f, -0.4f, 0.6f};
    float c[C] = {0.9f, 0.6f, 0.8f, -0.7f};
    float d[C] = {0.2f, -0.1f, 0.15f, 0.05f};

    float y_ref[T * C];
    floatSSMReference<T, C>(x, a, b, c, d, y_ref);

    // Observe the state range for calibration.
    float s_absmax = 0.0f;
    {
        float s[C] = {0, 0, 0, 0};
        for (std::size_t t = 0; t < T; ++t)
            for (std::size_t ch = 0; ch < C; ++ch)
            {
                s[ch] = a[ch] * s[ch] + b[ch] * x[t * C + ch];
                const float av = std::fabs(s[ch]);
                if (av > s_absmax) s_absmax = av;
            }
    }

    const auto px = computeAffineParamsAsymmetric(
        absmaxBuf(x, T * C) * -1.0f, absmaxBuf(x, T * C), -128, 127);
    const auto py = computeAffineParamsAsymmetric(
        absmaxBuf(y_ref, T * C) * -1.0f, absmaxBuf(y_ref, T * C), -128, 127);
    const float s_scale = (s_absmax > 0.0f) ? s_absmax / 32767.0f : 1.0f;

    int8_t x_q[T * C];
    quantizeBuffer<int8_t>(x, x_q, T * C, px.scale, px.zero_point, -128, 127);

    int32_t am[C], ash[C], bm[C], bsh[C], cm[C], csh[C], dm[C], dsh[C];
    tinymind::buildQSSMParams(a, b, c, d, px.scale, s_scale, py.scale, C,
                    am, ash, bm, bsh, cm, csh, dm, dsh);

    tinymind::QStateSpace1D<int8_t, int32_t, int8_t, T, C> ssm;
    ssm.input_zero_point = static_cast<int8_t>(px.zero_point);
    ssm.output_zero_point = static_cast<int8_t>(py.zero_point);
    ssm.qmin = -128; ssm.qmax = 127;
    ssm.a_multiplier = am; ssm.a_shift = ash;
    ssm.b_multiplier = bm; ssm.b_shift = bsh;
    ssm.c_multiplier = cm; ssm.c_shift = csh;
    ssm.d_multiplier = dm; ssm.d_shift = dsh;

    decltype(ssm)::State state;
    int8_t y_q[T * C];
    ssm.forward(x_q, state, y_q);

    const float y_ref_max = absmaxBuf(y_ref, T * C);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < T * C; ++i)
    {
        const float yb = dequantize<int8_t>(y_q[i], py.scale, py.zero_point);
        const float e = std::fabs(yb - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    BOOST_TEST(max_err < 0.10f * y_ref_max);
}

BOOST_AUTO_TEST_CASE(qssm_selective_parity_with_float_reference)
{
    constexpr std::size_t T = 12, C = 4;

    float x[T * C];
    for (std::size_t i = 0; i < T * C; ++i)
        x[i] = 0.5f * std::sin(0.9f * static_cast<float>(i) + 0.1f);
    float a[C] = {0.75f, -0.50f, 0.60f, 0.35f};
    float b[C] = {0.6f, 0.8f, -0.5f, 0.7f};
    float c[C] = {0.9f, 0.7f, 0.8f, -0.6f};
    float d[C] = {0.0f, 0.0f, 0.0f, 0.0f};
    float wg[C] = {1.2f, 0.8f, -1.0f, 0.6f};
    float bg[C] = {0.3f, 0.1f, 0.5f, 0.2f};

    float y_ref[T * C];
    floatSelectiveSSMReference<T, C>(x, a, b, c, d, wg, bg, y_ref);

    float s_absmax = 0.0f;
    {
        float s[C] = {0, 0, 0, 0};
        for (std::size_t t = 0; t < T; ++t)
            for (std::size_t ch = 0; ch < C; ++ch)
            {
                float g = wg[ch] * x[t * C + ch] + bg[ch];
                if (g < 0.0f) g = 0.0f;
                if (g > 1.0f) g = 1.0f;
                s[ch] = a[ch] * s[ch] + g * b[ch] * x[t * C + ch];
                const float av = std::fabs(s[ch]);
                if (av > s_absmax) s_absmax = av;
            }
    }

    const auto px = computeAffineParamsAsymmetric(
        absmaxBuf(x, T * C) * -1.0f, absmaxBuf(x, T * C), -128, 127);
    const auto py = computeAffineParamsAsymmetric(
        absmaxBuf(y_ref, T * C) * -1.0f, absmaxBuf(y_ref, T * C), -128, 127);
    const float s_scale = (s_absmax > 0.0f) ? s_absmax / 32767.0f : 1.0f;

    int8_t x_q[T * C];
    quantizeBuffer<int8_t>(x, x_q, T * C, px.scale, px.zero_point, -128, 127);

    int32_t am[C], ash[C], bm[C], bsh[C], cm[C], csh[C];
    int32_t gm[C], gsh[C], gb[C];
    tinymind::buildQSSMParams(a, b, c, nullptr, px.scale, s_scale, py.scale, C,
                    am, ash, bm, bsh, cm, csh, nullptr, nullptr);
    tinymind::buildQSelectiveGateParams(wg, bg, px.scale, C, gm, gsh, gb);

    tinymind::QSelectiveStateSpace1D<int8_t, int32_t, int8_t, T, C> ssm;
    ssm.input_zero_point = static_cast<int8_t>(px.zero_point);
    ssm.output_zero_point = static_cast<int8_t>(py.zero_point);
    ssm.qmin = -128; ssm.qmax = 127;
    ssm.a_multiplier = am; ssm.a_shift = ash;
    ssm.b_multiplier = bm; ssm.b_shift = bsh;
    ssm.c_multiplier = cm; ssm.c_shift = csh;
    ssm.d_multiplier = nullptr; ssm.d_shift = nullptr;
    ssm.gate_multiplier = gm; ssm.gate_shift = gsh; ssm.gate_bias = gb;

    decltype(ssm)::State state;
    int8_t y_q[T * C];
    ssm.forward(x_q, state, y_q);

    const float y_ref_max = absmaxBuf(y_ref, T * C);
    float max_err = 0.0f;
    for (std::size_t i = 0; i < T * C; ++i)
    {
        const float yb = dequantize<int8_t>(y_q[i], py.scale, py.zero_point);
        const float e = std::fabs(yb - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    BOOST_TEST(max_err < 0.12f * y_ref_max);
}

BOOST_AUTO_TEST_CASE(qssm_lti_step_equals_forward)
{
    constexpr std::size_t T = 10, C = 3;
    int8_t x_q[T * C];
    for (std::size_t i = 0; i < T * C; ++i)
        x_q[i] = static_cast<int8_t>((static_cast<int>(i) * 7 % 41) - 20);

    int32_t am[C], ash[C], bm[C], bsh[C], cm[C], csh[C];
    float a[C] = {0.7f, -0.5f, 0.6f}, b[C] = {0.5f, 0.6f, -0.4f}, c[C] = {0.8f, 0.7f, 0.9f};
    tinymind::buildQSSMParams(a, b, c, nullptr, 0.01f, 0.001f, 0.02f, C,
                    am, ash, bm, bsh, cm, csh, nullptr, nullptr);

    tinymind::QStateSpace1D<int8_t, int32_t, int8_t, T, C> ssm;
    ssm.input_zero_point = 0; ssm.output_zero_point = 0; ssm.qmin = -128; ssm.qmax = 127;
    ssm.a_multiplier = am; ssm.a_shift = ash; ssm.b_multiplier = bm; ssm.b_shift = bsh;
    ssm.c_multiplier = cm; ssm.c_shift = csh; ssm.d_multiplier = nullptr; ssm.d_shift = nullptr;

    decltype(ssm)::State fwd_state;
    int8_t y_fwd[T * C];
    ssm.forward(x_q, fwd_state, y_fwd);

    decltype(ssm)::State step_state; step_state.reset();
    int8_t y_step[T * C];
    for (std::size_t t = 0; t < T; ++t)
        ssm.step(x_q + t * C, step_state, y_step + t * C);

    for (std::size_t i = 0; i < T * C; ++i)
        BOOST_TEST(static_cast<int>(y_step[i]) == static_cast<int>(y_fwd[i]));
}

BOOST_AUTO_TEST_CASE(qssm_selective_step_equals_forward)
{
    constexpr std::size_t T = 10, C = 3;
    int8_t x_q[T * C];
    for (std::size_t i = 0; i < T * C; ++i)
        x_q[i] = static_cast<int8_t>((static_cast<int>(i) * 5 % 37) - 18);

    int32_t am[C], ash[C], bm[C], bsh[C], cm[C], csh[C], gm[C], gsh[C], gb[C];
    float a[C] = {0.7f, -0.5f, 0.6f}, b[C] = {0.5f, 0.6f, -0.4f}, c[C] = {0.8f, 0.7f, 0.9f};
    float wg[C] = {1.0f, -0.8f, 0.6f}, bg[C] = {0.2f, 0.4f, 0.1f};
    tinymind::buildQSSMParams(a, b, c, nullptr, 0.01f, 0.001f, 0.02f, C,
                    am, ash, bm, bsh, cm, csh, nullptr, nullptr);
    tinymind::buildQSelectiveGateParams(wg, bg, 0.01f, C, gm, gsh, gb);

    tinymind::QSelectiveStateSpace1D<int8_t, int32_t, int8_t, T, C> ssm;
    ssm.input_zero_point = 0; ssm.output_zero_point = 0; ssm.qmin = -128; ssm.qmax = 127;
    ssm.a_multiplier = am; ssm.a_shift = ash; ssm.b_multiplier = bm; ssm.b_shift = bsh;
    ssm.c_multiplier = cm; ssm.c_shift = csh; ssm.d_multiplier = nullptr; ssm.d_shift = nullptr;
    ssm.gate_multiplier = gm; ssm.gate_shift = gsh; ssm.gate_bias = gb;

    decltype(ssm)::State fwd_state;
    int8_t y_fwd[T * C];
    ssm.forward(x_q, fwd_state, y_fwd);

    decltype(ssm)::State step_state; step_state.reset();
    int8_t y_step[T * C];
    for (std::size_t t = 0; t < T; ++t)
        ssm.step(x_q + t * C, step_state, y_step + t * C);

    for (std::size_t i = 0; i < T * C; ++i)
        BOOST_TEST(static_cast<int>(y_step[i]) == static_cast<int>(y_fwd[i]));
}

BOOST_AUTO_TEST_CASE(qtree_walk_selects_expected_leaf)
{
    // Depth-2 binary tree over 2 features. Internal node: branch left if
    // x[feature] <= threshold. Leaves carry distinct values.
    //   node0: f0 <= 0 ? node1 : node2
    //   node1: f1 <= 0 ? leaf3(10) : leaf4(20)
    //   node2: f1 <= 0 ? leaf5(30) : leaf6(40)
    typedef tinymind::QTreeNode<int8_t> Node;
    const Node nodes[7] = {
        { 0,  0,  1,  2,  0 },
        { 1,  0,  3,  4,  0 },
        { 1,  0,  5,  6,  0 },
        { -1, 0, -1, -1, 10 },
        { -1, 0, -1, -1, 20 },
        { -1, 0, -1, -1, 30 },
        { -1, 0, -1, -1, 40 },
    };
    tinymind::QDecisionTree<int8_t, int8_t, 7, 2> tree;
    tree.nodes = nodes;

    const int8_t x_mm[2] = {-5, -5};
    const int8_t x_mp[2] = {-5,  5};
    const int8_t x_pm[2] = { 5, -5};
    const int8_t x_pp[2] = { 5,  5};
    BOOST_TEST(tree.predict(x_mm) == 10);
    BOOST_TEST(tree.predict(x_mp) == 20);
    BOOST_TEST(tree.predict(x_pm) == 30);
    BOOST_TEST(tree.predict(x_pp) == 40);
}

BOOST_AUTO_TEST_CASE(qgbdt_accumulates_class_logits)
{
    // Three stumps over a shared node pool, two classes.
    //   tree0 (root 0, class 0): f0 <= 0 ? +5 : -5
    //   tree1 (root 3, class 1): f1 <= 0 ? +8 : -8
    //   tree2 (root 6, class 0): f0 <= 0 ? +3 : -3
    typedef tinymind::QTreeNode<int8_t> Node;
    const Node pool[9] = {
        { 0,  0,  1,  2,  0 }, { -1, 0, -1, -1,  5 }, { -1, 0, -1, -1, -5 },
        { 1,  0,  4,  5,  0 }, { -1, 0, -1, -1,  8 }, { -1, 0, -1, -1, -8 },
        { 0,  0,  7,  8,  0 }, { -1, 0, -1, -1,  3 }, { -1, 0, -1, -1, -3 },
    };
    const int16_t roots[3]   = {0, 3, 6};
    const int16_t classes[3] = {0, 1, 0};

    tinymind::QGBDT<int8_t, int8_t, 3, 2, 9, 2> gbdt;
    gbdt.nodes = pool;
    gbdt.tree_root = roots;
    gbdt.tree_class = classes;
    gbdt.base_score = nullptr;

    int32_t logits[2];

    const int8_t x_mm[2] = {-1, -1};  // +5/+3 -> c0=8 ; +8 -> c1=8
    gbdt.forward(x_mm, logits);
    BOOST_TEST(logits[0] == 8);
    BOOST_TEST(logits[1] == 8);
    BOOST_TEST(gbdt.predict(x_mm) == 0u);  // tie resolves to first

    const int8_t x_pm[2] = {5, -1};   // -5/-3 -> c0=-8 ; +8 -> c1=8
    gbdt.forward(x_pm, logits);
    BOOST_TEST(logits[0] == -8);
    BOOST_TEST(logits[1] == 8);
    BOOST_TEST(gbdt.predict(x_pm) == 1u);

    // base_score seeds the logits.
    const int32_t base[2] = {100, 0};
    gbdt.base_score = base;
    gbdt.forward(x_pm, logits);
    BOOST_TEST(logits[0] == 92);
    BOOST_TEST(logits[1] == 8);
    BOOST_TEST(gbdt.predict(x_pm) == 0u);
}

BOOST_AUTO_TEST_CASE(qtree_quantized_matches_float_tree)
{
    // A float decision tree quantized onto a shared int8 feature grid must
    // reproduce the float tree's leaf for every input away from a split
    // boundary (the affine map is monotone, so x_q <= t_q == x_real <= t_real).
    constexpr std::size_t NF = 4;
    struct FNode { int f; float thr; int left; int right; int leaf; };
    const FNode ftree[7] = {
        { 2,  0.10f, 1, 2, 0 },
        { 0, -0.20f, 3, 4, 0 },
        { 3,  0.30f, 5, 6, 0 },
        { -1, 0.0f, -1, -1, 0 },
        { -1, 0.0f, -1, -1, 1 },
        { -1, 0.0f, -1, -1, 2 },
        { -1, 0.0f, -1, -1, 3 },
    };
    auto floatWalk = [&](const float* x) -> int
    {
        int n = 0;
        while (ftree[n].f >= 0)
            n = (x[ftree[n].f] <= ftree[n].thr) ? ftree[n].left : ftree[n].right;
        return ftree[n].leaf;
    };

    // Shared feature grid covering [-1, 1].
    const auto pg = computeAffineParamsAsymmetric(-1.0f, 1.0f, -128, 127);

    typedef tinymind::QTreeNode<int8_t> Node;
    Node qnodes[7];
    for (std::size_t i = 0; i < 7; ++i)
    {
        qnodes[i].feature = static_cast<int16_t>(ftree[i].f);
        qnodes[i].left    = static_cast<int16_t>(ftree[i].left);
        qnodes[i].right   = static_cast<int16_t>(ftree[i].right);
        qnodes[i].leaf_value = ftree[i].leaf;
        qnodes[i].threshold = (ftree[i].f < 0) ? 0
            : quantize<int8_t>(ftree[i].thr, pg.scale, pg.zero_point, -128, 127);
    }
    tinymind::QDecisionTree<int8_t, int8_t, 7, NF> qtree;
    qtree.nodes = qnodes;

    int agree = 0, total = 0;
    for (int i = 0; i < 200; ++i)
    {
        float x[NF];
        for (std::size_t f = 0; f < NF; ++f)
            x[f] = 0.9f * std::sin(0.37f * static_cast<float>(i) + 1.7f * static_cast<float>(f));
        int8_t xq[NF];
        for (std::size_t f = 0; f < NF; ++f)
            xq[f] = quantize<int8_t>(x[f], pg.scale, pg.zero_point, -128, 127);
        ++total;
        if (static_cast<int>(qtree.predict(xq)) == floatWalk(x)) ++agree;
    }
    // Quantization can only disagree for a sample whose feature value lands
    // within one int8 grid step of a threshold (here ~0.008); the monotone
    // map preserves every other split exactly. Allow a couple of such
    // boundary flips across the 200-sample sweep.
    BOOST_TEST(agree >= total - 2);
}

// Compile-time pools for QStaticDecisionTree / QStaticGBDT. A static data
// member needs a namespace-scope class, so they live here, not in the tests.
//
// Depth-3, 4-feature tree with leaves at two depths:
//   n0: f2 <= 10 ? n1 : n2
//   n1: f0 <= -20 ? n3 : leaf(1)
//   n2: f3 <= 60 ? n5 : n6
//   n3: f1 <= 0 ? leaf(2) : leaf(3)
//   n5: f0 <= 90 ? leaf(4) : leaf(5)
//   n6: leaf(6)
struct QStaticTreeTestPool
{
    static constexpr tinymind::QTreeNode<int8_t> nodes[11] =
    {
        {  2,  10,  1,  2, 0 },
        {  0, -20,  3,  4, 0 },
        {  3,  60,  5,  6, 0 },
        {  1,   0,  7,  8, 0 },
        { -1,   0, -1, -1, 1 },
        {  0,  90,  9, 10, 0 },
        { -1,   0, -1, -1, 6 },
        { -1,   0, -1, -1, 2 },
        { -1,   0, -1, -1, 3 },
        { -1,   0, -1, -1, 4 },
        { -1,   0, -1, -1, 5 },
    };
};

// Three stumps over a shared pool, two classes, seeded logits.
struct QStaticGbdtTestPool
{
    static constexpr tinymind::QTreeNode<int8_t> nodes[9] =
    {
        { 0,  0, 1, 2, 0 }, { -1, 0, -1, -1,  5 }, { -1, 0, -1, -1, -5 },
        { 1,  0, 4, 5, 0 }, { -1, 0, -1, -1,  8 }, { -1, 0, -1, -1, -8 },
        { 0, 50, 7, 8, 0 }, { -1, 0, -1, -1,  3 }, { -1, 0, -1, -1, -3 },
    };
    static constexpr int16_t tree_root[3]  = { 0, 3, 6 };
    static constexpr int16_t tree_class[3] = { 0, 1, 0 };
    static constexpr int32_t base_score[2] = { 100, -7 };
};

#if TINYMIND_CPLUSPLUS < 201703L
// C++14: the run-time QDecisionTree / QGBDT references and QTreeWalkEval read
// the pools at run time, so they need definitions.
constexpr tinymind::QTreeNode<int8_t> QStaticTreeTestPool::nodes[];
constexpr tinymind::QTreeNode<int8_t> QStaticGbdtTestPool::nodes[];
constexpr int16_t QStaticGbdtTestPool::tree_root[];
constexpr int16_t QStaticGbdtTestPool::tree_class[];
constexpr int32_t QStaticGbdtTestPool::base_score[];
#endif

BOOST_AUTO_TEST_CASE(qstatic_tree_policies_match_runtime_walk)
{
    // Both evaluation policies must return the run-time walk's leaf for every
    // input, over int8 features and over uint8 features (whose 128..255 range
    // lies above every threshold).
    typedef tinymind::QStaticDecisionTree<int8_t, QStaticTreeTestPool, 4, tinymind::QTreeInlineEval> InlineTree;
    typedef tinymind::QStaticDecisionTree<int8_t, QStaticTreeTestPool, 4, tinymind::QTreeWalkEval>   WalkTree;
    typedef tinymind::QStaticDecisionTree<uint8_t, QStaticTreeTestPool, 4, tinymind::QTreeInlineEval> InlineTreeU8;
    typedef tinymind::QStaticDecisionTree<int8_t, QStaticTreeTestPool, 4, tinymind::QTreeCompactEval> CompactTree;
    typedef tinymind::QStaticDecisionTree<uint8_t, QStaticTreeTestPool, 4, tinymind::QTreeCompactEval> CompactTreeU8;
    BOOST_TEST(InlineTree::NumNodes == 11u);

    tinymind::QDecisionTree<int8_t, int8_t, 11, 4> runtimeTree;
    runtimeTree.nodes = QStaticTreeTestPool::nodes;

    uint32_t lcg = 12345u;
    int leafSeen[7] = {0};
    for (int i = 0; i < 20000; ++i)
    {
        int8_t x[4];
        uint8_t xu[4];
        for (std::size_t f = 0; f < 4; ++f)
        {
            lcg = lcg * 1664525u + 1013904223u;
            xu[f] = static_cast<uint8_t>(lcg >> 24);
            x[f] = static_cast<int8_t>(xu[f]);
        }
        const int32_t leaf = runtimeTree.predict(x);
        BOOST_REQUIRE(InlineTree::predict(x) == leaf);
        BOOST_REQUIRE(WalkTree::predict(x) == leaf);
        BOOST_REQUIRE(CompactTree::predict(x) == leaf);
        ++leafSeen[leaf];

        // Reference for the uint8 view: walk with the values widened to int32.
        int n = 0;
        while (QStaticTreeTestPool::nodes[n].feature >= 0)
        {
            const tinymind::QTreeNode<int8_t>& node = QStaticTreeTestPool::nodes[n];
            n = (static_cast<int32_t>(xu[node.feature]) <= node.threshold) ? node.left : node.right;
        }
        BOOST_REQUIRE(InlineTreeU8::predict(xu) == QStaticTreeTestPool::nodes[n].leaf_value);
        BOOST_REQUIRE(CompactTreeU8::predict(xu) == QStaticTreeTestPool::nodes[n].leaf_value);
    }
    // The sweep must reach every leaf, or the agreement proves less than it says.
    for (int leaf = 1; leaf <= 6; ++leaf)
    {
        BOOST_TEST(leafSeen[leaf] > 0);
    }
}

BOOST_AUTO_TEST_CASE(qtree_compact_layout)
{
    // The packed form of QStaticTreeTestPool: decision nodes only, in
    // pre-order, 4 bytes each (uint8 feature and references, int8
    // threshold), and the six distinct leaves once each, in int8.
    typedef tinymind::detail::QCompactTree<QStaticTreeTestPool, 0> Packed;
    const std::size_t numInternal = Packed::NumInternal;
    const std::size_t numLeaves = Packed::NumLeaves;
    BOOST_TEST(numInternal == 5u);
    BOOST_TEST(numLeaves == 6u);
    BOOST_TEST(sizeof(Packed::Node) == 4u);
    BOOST_TEST(sizeof(Packed::RefType) == 1u);
    BOOST_TEST(sizeof(Packed::LeafType) == 1u);
    const uint8_t leafTag = Packed::LeafTag;
    BOOST_TEST(leafTag == 0x80u);

    // Pre-order: a decision child always has a larger index than its parent,
    // which is what lets the walk run without a cycle guard.
    for (std::size_t i = 0; i < numInternal; ++i)
    {
        const Packed::Node& node = Packed::table.nodes[i];
        if (node.left < leafTag)
        {
            BOOST_TEST(node.left > i);
        }
        if (node.right < leafTag)
        {
            BOOST_TEST(node.right > i);
        }
    }
    // The left decision child of a decision node is the next node.
    BOOST_TEST(Packed::table.nodes[0].left == 1u);
}

BOOST_AUTO_TEST_CASE(qstatic_gbdt_policies_match_qgbdt)
{
    typedef tinymind::QStaticGBDT<int8_t, QStaticGbdtTestPool, 2, 2, tinymind::QTreeInlineEval> InlineGbdt;
    typedef tinymind::QStaticGBDT<int8_t, QStaticGbdtTestPool, 2, 2, tinymind::QTreeWalkEval>   WalkGbdt;
    typedef tinymind::QStaticGBDT<int8_t, QStaticGbdtTestPool, 2, 2, tinymind::QTreeCompactEval> CompactGbdt;
    BOOST_TEST(InlineGbdt::NumTrees == 3u);

    tinymind::QGBDT<int8_t, int8_t, 3, 2, 9, 2> runtimeGbdt;
    runtimeGbdt.nodes      = QStaticGbdtTestPool::nodes;
    runtimeGbdt.tree_root  = QStaticGbdtTestPool::tree_root;
    runtimeGbdt.tree_class = QStaticGbdtTestPool::tree_class;
    runtimeGbdt.base_score = QStaticGbdtTestPool::base_score;

    for (int a = -128; a <= 127; ++a)
    {
        for (int b = -128; b <= 127; ++b)
        {
            const int8_t x[2] = { static_cast<int8_t>(a), static_cast<int8_t>(b) };
            int32_t ref[2];
            int32_t inl[2];
            int32_t walk[2];
            int32_t compact[2];
            runtimeGbdt.forward(x, ref);
            InlineGbdt::forward(x, inl);
            WalkGbdt::forward(x, walk);
            CompactGbdt::forward(x, compact);
            BOOST_REQUIRE(inl[0] == ref[0]);
            BOOST_REQUIRE(inl[1] == ref[1]);
            BOOST_REQUIRE(walk[0] == ref[0]);
            BOOST_REQUIRE(walk[1] == ref[1]);
            BOOST_REQUIRE(compact[0] == ref[0]);
            BOOST_REQUIRE(compact[1] == ref[1]);
            BOOST_REQUIRE(InlineGbdt::predict(x) == runtimeGbdt.predict(x));
            BOOST_REQUIRE(WalkGbdt::predict(x) == runtimeGbdt.predict(x));
            BOOST_REQUIRE(CompactGbdt::predict(x) == runtimeGbdt.predict(x));
        }
    }

    // Spot values: base {100, -7}; x = {-1, -1} -> c0 = 100 + 5 + 3, c1 = -7 + 8.
    const int8_t x_mm[2] = {-1, -1};
    int32_t logits[2];
    InlineGbdt::forward(x_mm, logits);
    BOOST_TEST(logits[0] == 108);
    BOOST_TEST(logits[1] == 1);
}

#include "qmel_tests.hpp"
#include "qfeatures_tests.hpp"
#include "qanomaly_tests.hpp"
#include "qreconstruction_tests.hpp"
#include "qint4_tests.hpp"
#include "qpalette_tests.hpp"
#include "qweightblob_tests.hpp"
#include "qpool_padded_tests.hpp"
#include "qpool_wide_sum_tests.hpp"
#include "qbroadcast_concat_tests.hpp"
#include "qelementwise_tests.hpp"
#include "qresize_tests.hpp"
#include "qsinglerounding_tests.hpp"
#include "qlayout_tests.hpp"
#include "qlstmsequence_tests.hpp"
#include "qsvdf_tests.hpp"
#include "qconvgeneral_tests.hpp"
#include "qconvtranspose_tests.hpp"
#include "qint16x8_tests.hpp"
#include "qsum16x8_tests.hpp"
#include "qexactsum_tests.hpp"
#include "qbiassum_tests.hpp"
#include "qhostvalues_tests.hpp"
#include "qusablescales_tests.hpp"
#include "qstatedlimits_tests.hpp"
#include "qsoftmax16_tests.hpp"
#include "qint16_micro_tests.hpp"
#include "qgelu_tests.hpp"
#include "qelu_tests.hpp"
#include "qdetection_tests.hpp"
#include "qtrain_tests.hpp"
#include "qtrain_range_tests.hpp"
#include "qtta_tests.hpp"
#include "qoverlap_tests.hpp"
#include "qbanded_tests.hpp"
#include "qdepthwise_line_tests.hpp"
#include "qrowband_tests.hpp"
#include "quncertainty_tests.hpp"
#include "qmicrofrontend_tests.hpp"
#include "qfomo_tests.hpp"
#include "qcrossattention_tests.hpp"

BOOST_AUTO_TEST_SUITE_END()
