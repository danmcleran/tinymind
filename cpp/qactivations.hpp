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

/*
 * Quantized activation functions.
 *
 * In the affine quantization model the float zero is represented by the
 * tensor's zero_point, so ReLU's clamp-at-zero becomes a clamp-at-zero_point
 * in the integer domain. Saturation cliffs (ReLU6) become a clamp at the
 * quantized representation of the cliff value.
 *
 * Two ways to apply these are supported:
 *
 *   1. Standalone helpers (qrelu, qrelu6) on a buffer that has already been
 *      requantized to the destination storage type. These are the simplest
 *      drop-in replacements for the float activation functions.
 *
 *   2. Fused-clamp helpers (clampForRelu, clampForRelu6) which return
 *      (qmin, qmax) pairs that the upstream Requantizer can use directly.
 *      Folding the activation into the requantizer is what TFLite/CMSIS-NN
 *      do for runtime efficiency: no second pass over the buffer.
 *
 * Sigmoid/tanh are also supported via 256-entry int8 lookup tables. The
 * LUT is keyed by the unsigned reinterpretation of the int8 input
 * (input + 128), so the runtime apply is a single load with no compare or
 * arithmetic. Host-only builders (buildQSigmoidLUT / buildQTanhLUT) walk
 * every int8 input value, dequantize to float, apply the float reference,
 * and requantize into the destination tensor's grid; the resulting int8
 * table is embedded as a constant for the deployable build. buildQGeluLUT
 * fills one for GELU (exact or the tanh approximation) as TensorFlow
 * Lite's int8 GELU kernel does, so imported GELU layers match it, and
 * buildQEluLUT one for ELU with TFLite Micro's results.
 *
 * int16 activations use TFLite's 513-entry interpolated table instead of
 * one entry per input: qApplyLUT16 indexes it with the top 9 bits of the
 * input and interpolates linearly with the low 7, exactly as TFLite's
 * LUTLookup does. buildQLUT16 (host-only) fills one for any function, as
 * TFLite's LUTPopulate<int16_t> does but with its samples on the lookup's
 * knots; buildQSigmoidLUT16 and buildQTanhLUT16 are the two this library's
 * importers use. qSigmoidInt16 and qTanhInt16 are TFLite Micro's own int16
 * LOGISTIC and TANH instead (a 256-entry sigmoid table interpolated on a
 * rescaled input), which the TFLite importer uses so that a 16x8 model
 * matches TFLite Micro bit for bit.
 */

namespace tinymind {

    /**
     * Pointwise quantized ReLU.
     *
     * Clamps x at zero_point. Storage may be signed (int8) or unsigned
     * (uint8); the comparison is performed in the same type. Pure integer,
     * freestanding-safe.
     */
    template<typename Storage>
    inline Storage qrelu(Storage x, Storage zero_point)
    {
        return (x < zero_point) ? zero_point : x;
    }

    template<typename Storage>
    inline void qreluBuffer(Storage* buf, std::size_t n, Storage zero_point)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            if (buf[i] < zero_point)
            {
                buf[i] = zero_point;
            }
        }
    }

    /**
     * Pointwise quantized ReLU6 (TF Lite Mobile-style activation).
     *
     * q_six is the quantized representation of the float value 6.0 in the
     * destination tensor's affine grid. Caller computes it with
     * computeQuantizedSix() during calibration and embeds it as a constant
     * alongside the layer.
     */
    template<typename Storage>
    inline Storage qrelu6(Storage x, Storage zero_point, Storage q_six)
    {
        if (x < zero_point) return zero_point;
        if (x > q_six) return q_six;
        return x;
    }

    template<typename Storage>
    inline void qrelu6Buffer(Storage* buf, std::size_t n,
                             Storage zero_point, Storage q_six)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            Storage v = buf[i];
            if (v < zero_point) v = zero_point;
            else if (v > q_six) v = q_six;
            buf[i] = v;
        }
    }

    /**
     * Size of the int8 sigmoid/tanh lookup table.
     *
     * One entry per int8 input value; index is the uint8 reinterpretation
     * of the int8 (i.e. input + 128). Storing the table as int8 keeps it
     * 256 bytes regardless of the activation.
     */
    static constexpr std::size_t kQActivationLUTSize = 256;

    /**
     * Convert an int8 input to the uint8 LUT index.
     *
     * The cast pattern is the canonical "shift-by-128" trick: int8 -128 maps
     * to index 0, int8 0 maps to index 128, int8 127 maps to index 255.
     */
    inline std::size_t qActivationLUTIndex(int8_t x)
    {
        return static_cast<std::size_t>(static_cast<uint8_t>(static_cast<int32_t>(x) + 128));
    }

    /**
     * Apply a 256-entry int8 LUT pointwise.
     *
     * The LUT is caller-owned and produced by buildQSigmoidLUT /
     * buildQTanhLUT (or any equivalent host-side table). Pure integer at
     * runtime, freestanding-safe.
     */
    inline int8_t qApplyLUT(int8_t x, const int8_t* lut)
    {
        return lut[qActivationLUTIndex(x)];
    }

    inline void qApplyLUTBuffer(int8_t* buf, std::size_t n, const int8_t* lut)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            buf[i] = lut[qActivationLUTIndex(buf[i])];
        }
    }

    /**
     * Size of an int16 lookup table: 512 base values and one more for the
     * slope of the last interval.
     */
    static constexpr std::size_t kQActivationLUT16Size = 513;

    namespace detail {

        // Two's complement wrap to int16, as TFLite's int16 arithmetic does,
        // without an implementation-defined narrowing conversion.
        inline int32_t wrapToInt16(int32_t v)
        {
            return static_cast<int32_t>((static_cast<uint32_t>(v) + 32768u) & 0xFFFFu) - 32768;
        }

    } // namespace detail

    /**
     * Look up an int16 input in a 513-entry table: the top 9 bits of the
     * input pick an interval, the low 7 interpolate along it, rounding
     * half up. Bit-exact with TFLite's LUTLookup(int16_t, const int16_t*),
     * including its int16 wrap of a slope wider than 32767 (a table that
     * steep is not one buildQLUT16 makes for a monotone function).
     */
    inline int16_t qApplyLUT16(int16_t x, const int16_t* lut)
    {
        const uint32_t biased = static_cast<uint32_t>(static_cast<int32_t>(x) + 32768);
        const std::size_t index = static_cast<std::size_t>(biased >> 7);
        const int32_t offset = static_cast<int32_t>(biased & 0x7Fu);
        const int32_t base = static_cast<int32_t>(lut[index]);
        const int32_t slope = detail::wrapToInt16(static_cast<int32_t>(lut[index + 1]) - base);
        const int32_t delta = (slope * offset + 64) >> 7;
        return static_cast<int16_t>(detail::wrapToInt16(base + delta));
    }

    /**
     * Size of the sigmoid table behind qSigmoidInt16 / qTanhInt16.
     */
    static constexpr std::size_t kQSigmoidInt16TableSize = 256;

    namespace detail {

        /*
         * 65536 * sigmoid(i / 24) for i = 0..254, each less half the linear
         * interpolation's error at its interval's midpoint, and 65535 (the
         * function's limit, saturated) at i = 255. These are TFLite Micro's
         * values for its int16 LOGISTIC and TANH; buildQSigmoidInt16Table
         * regenerates them and the quantization unit test checks every entry.
         */
        constexpr uint16_t kQSigmoidInt16Table[kQSigmoidInt16TableSize] = {
            32768, 33451, 34133, 34813, 35493, 36169, 36843, 37513, 38180, 38841, 39498, 40149,
            40794, 41432, 42064, 42688, 43304, 43912, 44511, 45102, 45683, 46255, 46817, 47369,
            47911, 48443, 48964, 49475, 49975, 50464, 50942, 51409, 51865, 52311, 52745, 53169,
            53581, 53983, 54374, 54755, 55125, 55485, 55834, 56174, 56503, 56823, 57133, 57433,
            57724, 58007, 58280, 58544, 58800, 59048, 59288, 59519, 59743, 59959, 60168, 60370,
            60565, 60753, 60935, 61110, 61279, 61441, 61599, 61750, 61896, 62036, 62172, 62302,
            62428, 62549, 62666, 62778, 62886, 62990, 63090, 63186, 63279, 63368, 63454, 63536,
            63615, 63691, 63765, 63835, 63903, 63968, 64030, 64090, 64148, 64204, 64257, 64308,
            64357, 64405, 64450, 64494, 64536, 64576, 64614, 64652, 64687, 64721, 64754, 64786,
            64816, 64845, 64873, 64900, 64926, 64950, 64974, 64997, 65019, 65039, 65060, 65079,
            65097, 65115, 65132, 65149, 65164, 65179, 65194, 65208, 65221, 65234, 65246, 65258,
            65269, 65280, 65291, 65301, 65310, 65319, 65328, 65337, 65345, 65352, 65360, 65367,
            65374, 65381, 65387, 65393, 65399, 65404, 65410, 65415, 65420, 65425, 65429, 65433,
            65438, 65442, 65445, 65449, 65453, 65456, 65459, 65462, 65465, 65468, 65471, 65474,
            65476, 65479, 65481, 65483, 65485, 65488, 65489, 65491, 65493, 65495, 65497, 65498,
            65500, 65501, 65503, 65504, 65505, 65507, 65508, 65509, 65510, 65511, 65512, 65513,
            65514, 65515, 65516, 65517, 65517, 65518, 65519, 65520, 65520, 65521, 65522, 65522,
            65523, 65523, 65524, 65524, 65525, 65525, 65526, 65526, 65526, 65527, 65527, 65528,
            65528, 65528, 65529, 65529, 65529, 65529, 65530, 65530, 65530, 65530, 65531, 65531,
            65531, 65531, 65531, 65532, 65532, 65532, 65532, 65532, 65532, 65533, 65533, 65533,
            65533, 65533, 65533, 65533, 65533, 65534, 65534, 65534, 65534, 65534, 65534, 65534,
            65534, 65534, 65534, 65535
        };

        // sigmoidInt16Input() for any multiplier, in 64 bits: exact, with the
        // shift limited to 0..31 and the result to +-INT32_MAX, both of which
        // are far past the end of the table.
        TINYMIND_NOINLINE inline int32_t sigmoidInt16InputWide(int16_t x, int32_t multiplier, int32_t shift)
        {
            const int32_t s = (shift < 0) ? 0 : ((shift > 31) ? 31 : shift);
            const int64_t round = (s > 0) ? (static_cast<int64_t>(1) << (s - 1)) : 0;
            const int64_t v = static_cast<int64_t>(x) * multiplier + round;
            const int64_t scaled = (v >= 0) ? (v >> s) : -((-v - 1) >> s) - 1;
            const int64_t limit = INT32_MAX;
            return static_cast<int32_t>((scaled < -limit) ? -limit : ((scaled > limit) ? limit : scaled));
        }

        // x * multiplier, rounded half up and shifted right by shift, as
        // TFLite Micro rescales an int16 LOGISTIC / TANH input. The product of
        // an int16 and a multiplier below 2^15 fits int32, with the rounding
        // term of a shift up to 31. The shift of a negative value is a floor,
        // written without relying on an arithmetic right shift of a signed
        // integer.
        inline int32_t sigmoidInt16Input(int16_t x, int32_t multiplier, int32_t shift)
        {
            if (static_cast<uint32_t>(multiplier) > 32767u || static_cast<uint32_t>(shift) > 31u)
            {
                return sigmoidInt16InputWide(x, multiplier, shift);
            }
            const int32_t round = (shift > 0) ? (static_cast<int32_t>(1) << (shift - 1)) : 0;
            const int32_t v = static_cast<int32_t>(x) * multiplier + round;
            return (v >= 0) ? (v >> shift) : -((-v - 1) >> shift) - 1;
        }

    } // namespace detail

    /**
     * int16 sigmoid, bit-exact with TFLite Micro's int16 LOGISTIC
     * (reference_integer_ops::Logistic): input zero point 0, output scale
     * 2^-15 and zero point 0. The input is rescaled by (multiplier, shift)
     * so that 2^9 steps are 1/24 (TFLite Micro's 3 * 4096 scaling), its
     * magnitude interpolated in kQSigmoidInt16Table with the low 9 bits,
     * and the sign folded back in. multiplier and shift come from
     * buildQSigmoidInt16Params; a power-of-two input scale takes the exact
     * form TFLite Micro takes for it. Any multiplier works, also one whose
     * product with x overflows TFLite Micro's int32 (an input scale above
     * about 5.3); a shift outside 0..31 counts as the nearer end.
     */
    inline int16_t qSigmoidInt16(int16_t x, int32_t multiplier, int32_t shift)
    {
        const int32_t in = detail::sigmoidInt16Input(x, multiplier, shift);
        const uint32_t magnitude = (in >= 0) ? static_cast<uint32_t>(in) : static_cast<uint32_t>(-in);
        const uint32_t index = magnitude >> 9;
        uint32_t result = static_cast<uint32_t>(0x7FFF) << 10;
        if (index < 255u)
        {
            const uint32_t a = detail::kQSigmoidInt16Table[index];
            const uint32_t b = detail::kQSigmoidInt16Table[index + 1u];
            result = (a << 9) + (magnitude & 0x1FFu) * (b - a);
        }
        result = (in >= 0) ? (result + (1u << 9)) : ((1u << 25) - result + (1u << 9) - 1u);
        return static_cast<int16_t>(result >> 10);
    }

    /**
     * int16 tanh, bit-exact with TFLite Micro's int16 TANH
     * (reference_integer_ops::Tanh), from the same table as qSigmoidInt16
     * through tanh(x) = 2 sigmoid(2x) - 1: input zero point 0, output scale
     * 2^-15 and zero point 0, (multiplier, shift) from buildQTanhInt16Params,
     * with qSigmoidInt16's range.
     */
    inline int16_t qTanhInt16(int16_t x, int32_t multiplier, int32_t shift)
    {
        const int32_t in = detail::sigmoidInt16Input(x, multiplier, shift);
        const uint32_t magnitude = (in >= 0) ? static_cast<uint32_t>(in) : static_cast<uint32_t>(-in);
        const uint32_t index = magnitude >> 8;
        int32_t result = static_cast<int32_t>(static_cast<uint32_t>(0xFFFF) << 8);
        if (index < 255u)
        {
            const uint32_t a = detail::kQSigmoidInt16Table[index];
            const uint32_t b = detail::kQSigmoidInt16Table[index + 1u];
            result = static_cast<int32_t>((a << 8) + (magnitude & 0xFFu) * (b - a));
        }
        // result is at most 0xFFFF << 8, so both forms stay inside int32.
        result = (in >= 0) ? (result - (1 << 23) + (1 << 7)) : (-result + (1 << 23) + (1 << 7) - 1);
        // A floor shift by 8: the negative branch can go below zero.
        const int32_t shifted = (result >= 0) ? (result >> 8) : -((-result - 1) >> 8) - 1;
        return static_cast<int16_t>(shifted);
    }

    /**
     * Fused-clamp helper for ReLU.
     *
     * The Requantizer that produces this layer's output already does a
     * saturation pass; folding the activation in just means raising qmin
     * to zero_point (so anything below the float zero is clamped during
     * requantization, not on a separate pass). qmax is left untouched.
     */
    template<typename Storage>
    inline void clampForRelu(Storage zero_point,
                             Storage& qmin_inout, Storage qmax)
    {
        (void)qmax; // qmax does not change for plain ReLU
        if (qmin_inout < zero_point)
        {
            qmin_inout = zero_point;
        }
    }

    /**
     * Fused-clamp helper for ReLU6.
     *
     * Raises qmin to zero_point and lowers qmax to q_six, so the
     * Requantizer's existing saturation step covers the activation.
     */
    template<typename Storage>
    inline void clampForRelu6(Storage zero_point, Storage q_six,
                              Storage& qmin_inout, Storage& qmax_inout)
    {
        if (qmin_inout < zero_point)
        {
            qmin_inout = zero_point;
        }
        if (qmax_inout > q_six)
        {
            qmax_inout = q_six;
        }
    }

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
    /**
     * General threshold quantizer: returns round(threshold / scale) +
     * zero_point. Forward-declared so computeQuantizedSix below can call
     * it; the body is provided in the trailing block where <cmath> is in
     * scope.
     */
    inline int32_t computeQuantizedThreshold(float threshold,
                                             float output_scale,
                                             int32_t zero_point);

    /**
     * Compute the quantized representation of 6.0 in a target tensor's
     * affine grid for use as the q_six argument to qrelu6 / clampForRelu6.
     *
     * Host-only because the calibration step needs the float scale; the
     * resulting int32 is embedded as a constant for the deployable build.
     */
    inline int32_t computeQuantizedSix(float output_scale, int32_t zero_point)
    {
        return computeQuantizedThreshold(6.0f, output_scale, zero_point);
    }
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD

} // namespace tinymind

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include "qaffine.hpp"

#include <cmath>

namespace tinymind {

    inline int32_t computeQuantizedThreshold(float threshold,
                                             float output_scale,
                                             int32_t zero_point)
    {
        return detail::roundToInt32(std::round(static_cast<double>(threshold) /
                                               static_cast<double>(output_scale)) +
                                    static_cast<double>(zero_point));
    }

    /**
     * Saturating round-to-nearest float -> int8 used by the LUT builders.
     *
     * Centralized so the sigmoid and tanh tables share identical rounding
     * semantics with std::lround (ties away from zero, matching TFLite).
     */
    inline int8_t qSaturateRoundToInt8(float v)
    {
        return static_cast<int8_t>(detail::roundToRange(static_cast<double>(v), -128, 127));
    }

    /**
     * Build a 256-entry int8 lookup table for sigmoid.
     *
     * For every int8 input value, dequantize to float using the input
     * tensor's (scale, zero_point), apply 1 / (1 + exp(-x)), then
     * requantize to the output tensor's grid. The output of sigmoid is in
     * (0, 1), so callers typically calibrate the output tensor with
     * output_scale = 1/256 and output_zero_point = -128 to use the full
     * int8 range; any other pair works as long as it covers (0, 1).
     *
     * lut_out must point to a buffer of kQActivationLUTSize int8 entries.
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQSigmoidLUT(float input_scale, int32_t input_zero_point,
                                 float output_scale, int32_t output_zero_point,
                                 int8_t* lut_out)
    {
        for (std::size_t idx = 0; idx < kQActivationLUTSize; ++idx)
        {
            // idx is the uint8 reinterpretation of the int8 input; recover
            // the signed input by subtracting 128 before dequantizing.
            const int32_t x_i8 = static_cast<int32_t>(idx) - 128;
            const float x_f = input_scale *
                              static_cast<float>(x_i8 - input_zero_point);
            const float y_f = 1.0f / (1.0f + std::exp(-x_f));
            const float y_q = static_cast<float>(output_zero_point) +
                              y_f / output_scale;
            lut_out[idx] = qSaturateRoundToInt8(y_q);
        }
        return isUsableScale(input_scale) && isUsableScale(output_scale);
    }

    /**
     * Build a 256-entry int8 lookup table for tanh.
     *
     * Output range is (-1, 1); a symmetric output calibration with
     * output_scale = 1/128 and output_zero_point = 0 yields the full int8
     * range. Otherwise mirrors buildQSigmoidLUT.
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQTanhLUT(float input_scale, int32_t input_zero_point,
                              float output_scale, int32_t output_zero_point,
                              int8_t* lut_out)
    {
        for (std::size_t idx = 0; idx < kQActivationLUTSize; ++idx)
        {
            const int32_t x_i8 = static_cast<int32_t>(idx) - 128;
            const float x_f = input_scale *
                              static_cast<float>(x_i8 - input_zero_point);
            const float y_f = std::tanh(x_f);
            const float y_q = static_cast<float>(output_zero_point) +
                              y_f / output_scale;
            lut_out[idx] = qSaturateRoundToInt8(y_q);
        }
        return isUsableScale(input_scale) && isUsableScale(output_scale);
    }

    namespace detail {
        /**
         * GELU, x * Phi(x) = x / 2 * (1 + erf(x / sqrt(2))), in float, as
         * TensorFlow Lite's GELU kernel computes it. erf is taken in double
         * and rounded to float, which gives glibc's erff on every input the
         * importer tests reach and does not depend on the target's float erf.
         */
        inline float geluErfTransform(float x)
        {
            const float e = static_cast<float>(std::erf(static_cast<double>(x * 0.70710678118654752f)));
            return 0.5f * x * (1.0f + e);
        }

        /**
         * GELU's tanh approximation, x / 2 * (1 + tanh(sqrt(2 / pi) * (x +
         * 0.044715 x^3))), in float, as TensorFlow Lite's GELU kernel computes
         * it with approximate set. The cubic term is stored before it is
         * added: fused into one multiply-add (FMA contraction), x + c x^3
         * rounds once instead of twice and some table entries move by one.
         */
        inline float geluTanhTransform(float x)
        {
            volatile float cubic = 0.044715f * x * x * x;
            const float inner = 0.797884560802865355f * (x + cubic);
            const float t = static_cast<float>(std::tanh(static_cast<double>(inner)));
            return 0.5f * x * (1.0f + t);
        }
    } // namespace detail

    /**
     * Build a 256-entry int8 lookup table for GELU (exact, with erf, or
     * with approximate set the tanh approximation), entry for entry the
     * table TensorFlow Lite's int8 GELU kernel builds: each int8 input is
     * dequantized in float, the function evaluated in float, and the result
     * multiplied by 1 / output_scale and rounded half away from zero onto
     * the output grid. The output range is about [-0.17, max input], so the
     * output grid is calibrated rather than fixed.
     *
     * lut_out must point to a buffer of kQActivationLUTSize int8 entries,
     * indexed as qApplyLUT indexes it (the int8 input plus 128).
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQGeluLUT(float input_scale, int32_t input_zero_point,
                              float output_scale, int32_t output_zero_point,
                              bool approximate, int8_t* lut_out)
    {
        const float inverse_scale = 1.0f / output_scale;
        for (std::size_t idx = 0; idx < kQActivationLUTSize; ++idx)
        {
            const int32_t x_i8 = static_cast<int32_t>(idx) - 128;
            const float x_f = input_scale *
                              static_cast<float>(x_i8 - input_zero_point);
            const float y_f = approximate ? detail::geluTanhTransform(x_f)
                                          : detail::geluErfTransform(x_f);
            const float q = std::round(y_f * inverse_scale) +
                            static_cast<float>(output_zero_point);
            lut_out[idx] = qSaturateRoundToInt8(q);
        }
        return isUsableScale(input_scale) && isUsableScale(output_scale);
    }

    /**
     * Build a 256-entry int8 lookup table for ELU, x above zero and
     * alpha * (exp(x) - 1) below. TFLiteConverter keeps ELU in float, between
     * a DEQUANTIZE and a QUANTIZE, and with alpha 1 (the only one TensorFlow
     * Lite's operator has) the table holds what TFLite Micro computes for the
     * three: each int8 input is dequantized in float, the function evaluated
     * in float (expm1 is taken in double and rounded to float), and the
     * result divided by output_scale and rounded half away from zero onto the
     * output grid. The output range is [-alpha, max input], so the output
     * grid is calibrated rather than fixed.
     *
     * lut_out must point to a buffer of kQActivationLUTSize int8 entries,
     * indexed as qApplyLUT indexes it (the int8 input plus 128).
     *
     * Returns false for a scale that isUsableScale() refuses, or an alpha that is
     * not finite.
     */
    inline bool buildQEluLUT(float input_scale, int32_t input_zero_point,
                             float output_scale, int32_t output_zero_point,
                             float alpha, int8_t* lut_out)
    {
        for (std::size_t idx = 0; idx < kQActivationLUTSize; ++idx)
        {
            const int32_t x_i8 = static_cast<int32_t>(idx) - 128;
            const float x_f = input_scale *
                              static_cast<float>(x_i8 - input_zero_point);
            float y_f = x_f;
            if (x_f < 0.0f)
            {
                y_f = alpha * static_cast<float>(std::expm1(static_cast<double>(x_f)));
            }
            const float q = std::round(y_f / output_scale) +
                            static_cast<float>(output_zero_point);
            lut_out[idx] = qSaturateRoundToInt8(q);
        }
        return isUsableScale(input_scale) && isUsableScale(output_scale) && std::isfinite(alpha);
    }

    /**
     * Fill a 513-entry int16 table for qApplyLUT16 with transform(x), from
     * the input grid (input_scale, input_zero_point) to the symmetric int16
     * output grid of output_scale (zero point 0, as TFLite requires of int16
     * tensors). lut_out must hold kQActivationLUT16Size entries.
     *
     * Entry i is the function at input -32768 + 128 i, the knot qApplyLUT16
     * interpolates from, less half the linear interpolation's error at the
     * interval's midpoint, as TFLite's LUTPopulateInt16 does, so the error
     * is shared between the knots and the midpoint. Unlike TFLite's, the
     * samples sit exactly on the knots: TFLite spaces them 65535 / 512
     * inputs apart and scales by 65536 / 65535 / output_scale, which skews
     * its table by up to half an input step (tanh(0) reads -3 steps on a
     * 6 / 32768 input grid). The last entry, at input 32768, only sets the
     * slope of the last interval.
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQLUT16(double input_scale, int32_t input_zero_point, double output_scale,
                            double (*transform)(double), int16_t* lut_out)
    {
        const int steps = 512;
        const double inv = 1.0 / output_scale;
        for (int i = 0; i <= steps; ++i)
        {
            const double x = input_scale * static_cast<double>(-32768 + 128 * i - input_zero_point);
            const double sample = std::round(transform(x) * inv);
            double v = sample;
            if (i < steps)
            {
                const double x_next = input_scale * static_cast<double>(-32768 + 128 * (i + 1) - input_zero_point);
                const double mid_interp = std::round((transform(x_next) * inv + sample) / 2);
                const double mid = std::round(transform((x + x_next) / 2) * inv);
                v = sample - std::round((mid_interp - mid) / 2);
            }
            lut_out[i] = static_cast<int16_t>(detail::roundToRange(v, -32768, 32767));
        }
        return isUsableScale(input_scale) && isUsableScale(output_scale);
    }

    namespace detail {

        inline double logisticTransform(double x)
        {
            return 1.0 / (1.0 + std::exp(-x));
        }

        inline double tanhTransform(double x)
        {
            return std::tanh(x);
        }

    } // namespace detail

    /**
     * 513-entry int16 sigmoid table for qApplyLUT16 (see buildQLUT16);
     * output_scale = 2^-15 covers (0, 1).
     */
    inline bool buildQSigmoidLUT16(double input_scale, int32_t input_zero_point, double output_scale,
                                   int16_t* lut_out)
    {
        return buildQLUT16(input_scale, input_zero_point, output_scale, detail::logisticTransform, lut_out);
    }

    /**
     * 513-entry int16 tanh table for qApplyLUT16; output_scale = 2^-15
     * covers (-1, 1).
     */
    inline bool buildQTanhLUT16(double input_scale, int32_t input_zero_point, double output_scale,
                                int16_t* lut_out)
    {
        return buildQLUT16(input_scale, input_zero_point, output_scale, detail::tanhTransform, lut_out);
    }

    /**
     * Regenerate kQSigmoidInt16Table: entry i (i < 255) is 65536 *
     * sigmoid(i / 24) less half the linear interpolation's error at the
     * midpoint of [i, i + 1], rounded half up; entry 255 is 65535.
     * table_out must hold kQSigmoidInt16TableSize entries.
     */
    inline void buildQSigmoidInt16Table(uint16_t* table_out)
    {
        const double step = 1.0 / 24.0;
        for (std::size_t i = 0; i + 1 < kQSigmoidInt16TableSize; ++i)
        {
            const double x = static_cast<double>(i) * step;
            const double at = 65536.0 * detail::logisticTransform(x);
            const double next = 65536.0 * detail::logisticTransform(x + step);
            const double mid = 65536.0 * detail::logisticTransform(x + step / 2.0);
            const double v = std::floor(at - ((at + next) / 2.0 - mid) / 2.0 + 0.5);
            table_out[i] = static_cast<uint16_t>((v > 65535.0) ? 65535.0 : v);
        }
        table_out[kQSigmoidInt16TableSize - 1] = 65535u;
    }

    namespace detail {

        // TFLite's CheckedLog2: log2(x) rounded, and whether x is within
        // 1e-3 of that power of two in the log domain (in float, as there).
        inline bool checkedLog2(float x, int32_t& log2_rounded)
        {
            const float x_log2 = std::log(x) * (1.0f / std::log(2.0f));
            const float rounded = std::round(x_log2);
            // The log of 0, an infinity or a negative number is no int32.
            log2_rounded = roundToRange(static_cast<double>(rounded), -1000, 1000);
            return std::fabs(x_log2 - rounded) < 1e-3f;
        }

        // TFLite Micro's int16 LOGISTIC / TANH preparation: a power-of-two
        // input scale whose shift lands in [0, max_pot_shift] keeps the exact
        // multiplier 3 << shift; any other scale gets the multiplier that
        // takes it to 1 / (3 * 4096), doubled until it exceeds 32767 / 2 and
        // limited to int32 (0 for a NaN).
        inline void sigmoidInt16Params(float input_scale, int32_t max_pot_shift, int32_t& multiplier,
                                       int32_t& shift)
        {
            int32_t log2_rounded = 0;
            const bool pot = checkedLog2(input_scale, log2_rounded);
            const int32_t pot_shift = (15 - 3) + log2_rounded;
            if (pot && pot_shift >= 0 && pot_shift <= max_pot_shift)
            {
                multiplier = static_cast<int32_t>(3) << pot_shift;
                shift = 0;
                return;
            }
            double m = static_cast<double>(input_scale) * 4096.0 * 3.0;
            shift = 0;
            while (m <= 32767.0 / 2.0 && shift <= 30)
            {
                ++shift;
                m *= 2.0;
            }
            multiplier = roundToInt32(std::trunc(m));
        }

    } // namespace detail

    /**
     * qSigmoidInt16's (multiplier, shift) for an int16 input of scale
     * input_scale (zero point 0), as TFLite Micro prepares its int16
     * LOGISTIC. Pass the tensor's float32 scale.
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQSigmoidInt16Params(float input_scale, int32_t& multiplier, int32_t& shift)
    {
        detail::sigmoidInt16Params(input_scale, 0, multiplier, shift);
        return isUsableScale(input_scale);
    }

    /**
     * qTanhInt16's (multiplier, shift) for an int16 input of scale
     * input_scale (zero point 0), as TFLite Micro prepares its int16 TANH.
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQTanhInt16Params(float input_scale, int32_t& multiplier, int32_t& shift)
    {
        detail::sigmoidInt16Params(input_scale, 1, multiplier, shift);
        return isUsableScale(input_scale);
    }

} // namespace tinymind
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
