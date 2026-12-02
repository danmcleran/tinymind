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

#include "include/tinymind_rounding.hpp"
#include "include/tinymind_traits.hpp"
#include "qaffine.hpp"
#include "qconv2d.hpp"
#include "qdense.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"
#include "qpool2d.hpp"

/*
 * On-device training of a frozen int8 network: backward passes and sparse
 * updates for the int8 layers.
 *
 * The layers keep their deployed form: int8 weights with one scale per output
 * channel (s_w[c]), int32 biases in units of s_x * s_w[c], and int8
 * activations. A training step runs the network forward as usual, keeping the
 * int8 activations of the layers it will backpropagate through, then walks
 * back from the loss with deltas held in a ValueType (float, double, or a
 * QValue). Following the library's convention a delta is -dL/dz for a real
 * value z, and a parameter moves by +learningRate x delta x input.
 *
 * Every quantity is the real-valued one: the layer is treated as its
 * dequantized self, W = s_w * W_q and b = s_x * s_w * b_q, so a delta here is
 * the delta float training would see. A step is taken in real units and then
 * written back in the parameter's own integer units:
 *
 *   b_q[c]    += round(learningRate * sum delta[c] / (s_x * s_w[c]))
 *   W_q[c][i] += round(learningRate * sum delta[c] * x[i] / s_w[c])
 *
 * with x[i] = s_x * (x_q[i] - x_zero_point). Measured in the integer
 * parameter's units this is the step of Quantization-Aware Scaling (Lin et
 * al., "On-Device Training Under 256KB Memory", 2022, Eq. 4): the gradient of
 * W_q scaled by s_w^-2, and of b_q by (s_w * s_x)^-2, which is what makes SGD
 * on the integer graph behave like SGD in float.
 *
 * Which parameters train is the caller's choice, the "sparse update" of that
 * paper: biases alone (no stored input activation is needed for them), the
 * weights of selected layers, or the weights of selected output channels.
 * A weight step is rounded to nearest, so a step under half a weight LSB
 * leaves the weight unchanged; weights saturate to [-127, 127] and biases to
 * the int32 range.
 *
 * A requantized output is a clamp of the accumulator, and a fused ReLU or
 * ReLU6 is the same clamp at the zero point or at the six. The backward pass
 * treats the clamp as the identity except where it bit: a delta whose output
 * sits on its requantizer's qmin or qmax is zeroed (qMaskSaturatedDeltas),
 * which is ReLU's derivative for a fused ReLU and the straight-through
 * estimator with a saturation mask otherwise.
 *
 * Order within a layer: compute the input deltas before updating the weights
 * (they use the old weights), then update the biases and weights.
 *
 * Every inputDeltas() overwrites its input's deltas, or with accumulate set
 * adds to them: a tensor that feeds several layers (a residual block's
 * input) takes the sum of their deltas.
 *
 * The layers covered are QDense, QPointwiseConv2D and
 * QPointwiseConv2DPerChannel (QPointwiseBackward: dense is one pixel),
 * QConv2D and QConv2DPerChannel (QConv2DBackward), and QDepthwiseConv2D with
 * int8 weights (QDepthwiseBackward); QBackward<Layer, ValueType> picks the
 * right one from a layer type. The pools have no parameters and only pass
 * deltas down: QMaxPoolBackward (to the window's first input equal to the
 * max) and QAvgPoolBackward (shared equally among the window's input taps,
 * which covers QGlobalAvgPool2D as a pool over the whole plane). Activations and weights
 * are int8, accumulators int32. Arrays are NHWC (pixel-major, channel
 * fastest), as in the forward layers. No heap, no <cmath>.
 */

namespace tinymind {

    /**
     * The real scales one layer's backward pass needs, built on the host from
     * the model's float scales. For a per-tensor layer every weight scale is
     * the same. The reciprocals are stored so the target never divides.
     */
    template<typename ValueType>
    struct QTrainScales
    {
        ValueType inputScale;                  // s_x
        ValueType inverseInputScale;           // 1 / s_x
        const ValueType* weightScales;         // s_w[c], one per output channel
        const ValueType* inverseWeightScales;  // 1 / s_w[c]
    };

    namespace detail
    {
        template<typename ValueType, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        struct QTrainValue
        {
            static ValueType zero()
            {
                return ValueType(0, 0);
            }

            // Nearest integer, half away from zero, from the raw value.
            static int64_t round(const ValueType& value)
            {
                const unsigned fractionalBits = ValueType::NumberOfFractionalBits;
                const int64_t raw = static_cast<int64_t>(value.getValue());
                if (fractionalBits == 0)
                {
                    return raw;
                }

                const unsigned halfShift = (fractionalBits > 0) ? (fractionalBits - 1) : 0;
                const int64_t half = static_cast<int64_t>(1) << halfShift;
                return (raw >= 0) ? ((raw + half) >> fractionalBits) : -((half - raw) >> fractionalBits);
            }

            // Nearest integer to a x b, half away from zero, from the raw
            // words' 64-bit product: a step in a parameter's integer units can
            // exceed the format's range (a bias's units are a tiny real
            // scale, s_x * s_w), so the product is never stored as a QValue.
            static int64_t roundProduct(const ValueType& a, const ValueType& b)
            {
                static_assert(sizeof(typename ValueType::FullWidthValueType) <= 4,
                              "QTrainValue::roundProduct needs a QValue of at most 32 bits.");
                const unsigned shift = 2 * ValueType::NumberOfFractionalBits;
                const int64_t product = static_cast<int64_t>(a.getValue()) * static_cast<int64_t>(b.getValue());
                if (shift == 0)
                {
                    return product;
                }

                const unsigned halfShift = (shift > 0) ? (shift - 1) : 0;
                const int64_t half = static_cast<int64_t>(1) << halfShift;
                return (product >= 0) ? ((product + half) >> shift) : -((half - product) >> shift);
            }
        };

        template<typename ValueType>
        struct QTrainValue<ValueType, true>
        {
            static ValueType zero()
            {
                return static_cast<ValueType>(0);
            }

            // Nearest integer, half away from zero. Values beyond +-2^30 are
            // clamped there first (every caller saturates to int32 or int8
            // anyway), so the conversion is to int32: one instruction with a
            // single-precision FPU, where a conversion to int64 is a library
            // call per weight.
            static int64_t round(const ValueType& value)
            {
                const ValueType limit = static_cast<ValueType>(1073741824.0);
                if (value >= limit)
                {
                    return static_cast<int64_t>(1073741824);
                }
                if (value <= -limit)
                {
                    return -static_cast<int64_t>(1073741824);
                }

                const ValueType half = static_cast<ValueType>(0.5);
                return (value >= zero()) ? static_cast<int64_t>(static_cast<int32_t>(value + half))
                                         : -static_cast<int64_t>(static_cast<int32_t>(half - value));
            }

            static int64_t roundProduct(const ValueType& a, const ValueType& b)
            {
                return round(a * b);
            }
        };

        inline int32_t qTrainSaturateBias(const int64_t value)
        {
            if (value > static_cast<int64_t>(INT32_MAX))
            {
                return INT32_MAX;
            }
            if (value < static_cast<int64_t>(INT32_MIN))
            {
                return INT32_MIN;
            }
            return static_cast<int32_t>(value);
        }

        // Symmetric int8 weights: [-127, 127], never -128.
        inline int8_t qTrainSaturateWeight(const int64_t value)
        {
            if (value > 127)
            {
                return 127;
            }
            if (value < -127)
            {
                return -127;
            }
            return static_cast<int8_t>(value);
        }

        // bias += round(step / (s_x * s_w)), the step in real units.
        template<typename ValueType>
        inline void qTrainStepBias(int32_t& bias, const ValueType& step, const ValueType& inverseInputScale,
                                   const ValueType& inverseWeightScale)
        {
            const ValueType perInput = step * inverseInputScale;
            bias = qTrainSaturateBias(static_cast<int64_t>(bias) +
                                      QTrainValue<ValueType>::roundProduct(perInput, inverseWeightScale));
        }

        // weight += round(step * s_x / s_w), the step in real units per unit
        // of (x_q - x_zero_point).
        template<typename ValueType>
        inline void qTrainStepWeight(int8_t& weight, const ValueType& step, const ValueType& inputOverWeightScale)
        {
            weight = qTrainSaturateWeight(static_cast<int64_t>(weight) +
                                          QTrainValue<ValueType>::roundProduct(step, inputOverWeightScale));
        }
    }

    /**
     * Zero each delta whose int8 output sits on its channel's clamp: the
     * output is [pixels][channels], one requantizer per channel.
     */
    template<typename AccumType, typename OutputType, typename ValueType>
    void qMaskSaturatedDeltas(const OutputType* output, const Requantizer<AccumType, OutputType>* requantizers,
                              const std::size_t pixels, const std::size_t channels, ValueType* deltas)
    {
        for (std::size_t p = 0; p < pixels; ++p)
        {
            for (std::size_t c = 0; c < channels; ++c)
            {
                const OutputType value = output[p * channels + c];
                if ((value == requantizers[c].qmin) || (value == requantizers[c].qmax))
                {
                    deltas[p * channels + c] = detail::QTrainValue<ValueType>::zero();
                }
            }
        }
    }

    /**
     * The same for a per-tensor layer: one requantizer for every output.
     */
    template<typename AccumType, typename OutputType, typename ValueType>
    void qMaskSaturatedDeltas(const OutputType* output, const Requantizer<AccumType, OutputType>& requantizer,
                              const std::size_t count, ValueType* deltas)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            if ((output[k] == requantizer.qmin) || (output[k] == requantizer.qmax))
            {
                deltas[k] = detail::QTrainValue<ValueType>::zero();
            }
        }
    }

    /**
     * The same with the clamp given as bounds: an output equal to qmin or
     * qmax takes no delta. A fused activation's clamp is the same for every
     * channel of a layer, and a standalone ReLU's is (zero point, 127).
     */
    template<typename OutputType, typename ValueType>
    void qMaskClampedDeltas(const OutputType* output, const OutputType qmin, const OutputType qmax,
                            const std::size_t count, ValueType* deltas)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            if ((output[k] == qmin) || (output[k] == qmax))
            {
                deltas[k] = detail::QTrainValue<ValueType>::zero();
            }
        }
    }

    /**
     * A 1x1 layer over Pixels pixels: out[p][o] = sum_i W[o][i] * in[p][i] + b[o].
     * Dense is Pixels = 1. weights is [OutChannels][InChannels].
     */
    template<typename ValueType, std::size_t Pixels, std::size_t InChannels, std::size_t OutChannels>
    struct QPointwiseBackward
    {
        static_assert(Pixels > 0 && InChannels > 0 && OutChannels > 0, "Layer dimensions must be > 0.");

        /**
         * inputDeltas[p][i] = sum_o outputDeltas[p][o] * s_w[o] * W_q[o][i].
         * outputDeltas is [Pixels][OutChannels], already masked; inputDeltas
         * is [Pixels][InChannels] and is overwritten.
         */
        static void inputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate = false)
        {
            const ValueType zero = detail::QTrainValue<ValueType>::zero();
            for (std::size_t p = 0; p < Pixels; ++p)
            {
                ValueType* const in = inputDeltas + p * InChannels;
                for (std::size_t i = 0; (i < InChannels) && !accumulate; ++i)
                {
                    in[i] = zero;
                }

                const ValueType* const out = outputDeltas + p * OutChannels;
                for (std::size_t o = 0; o < OutChannels; ++o)
                {
                    if (out[o] == zero)
                    {
                        continue;
                    }

                    const ValueType scaled = out[o] * scales.weightScales[o];
                    const int8_t* const row = weights + o * InChannels;
                    for (std::size_t i = 0; i < InChannels; ++i)
                    {
                        in[i] += scaled * static_cast<int>(row[i]);
                    }
                }
            }
        }

        /**
         * One SGD step on every bias: the gradient of b[o] is the sum of its
         * deltas over the pixels.
         */
        static void updateBiases(int32_t* biases, const QTrainScales<ValueType>& scales,
                                 const ValueType* outputDeltas, const ValueType& learningRate)
        {
            for (std::size_t o = 0; o < OutChannels; ++o)
            {
                ValueType sum = detail::QTrainValue<ValueType>::zero();
                for (std::size_t p = 0; p < Pixels; ++p)
                {
                    sum += outputDeltas[p * OutChannels + o];
                }

                const ValueType step = multiplyRoundNearest(learningRate, sum);
                detail::qTrainStepBias(biases[o], step, scales.inverseInputScale, scales.inverseWeightScales[o]);
            }
        }

        /**
         * One SGD step on the weights of the listed output channels, or of
         * every channel when channels is nullptr (channelCount is then
         * ignored). An entry at or past OutChannels names no channel and is
         * skipped. input is the layer's int8 input from the forward pass,
         * [Pixels][InChannels].
         */
        static void updateWeights(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint,
                                  const QTrainScales<ValueType>& scales, const ValueType* outputDeltas,
                                  const ValueType& learningRate, const uint16_t* channels, const std::size_t channelCount)
        {
            const ValueType zero = detail::QTrainValue<ValueType>::zero();
            const std::size_t count = (channels != nullptr) ? channelCount : OutChannels;
            for (std::size_t k = 0; k < count; ++k)
            {
                const std::size_t o = (channels != nullptr) ? static_cast<std::size_t>(channels[k]) : k;
                if (o >= OutChannels)
                {
                    continue;
                }
                const ValueType factor = scales.inputScale * scales.inverseWeightScales[o];
                int8_t* const row = weights + o * InChannels;
                for (std::size_t i = 0; i < InChannels; ++i)
                {
                    ValueType sum = zero;
                    for (std::size_t p = 0; p < Pixels; ++p)
                    {
                        const ValueType delta = outputDeltas[p * OutChannels + o];
                        const int x = static_cast<int>(input[p * InChannels + i]) - static_cast<int>(inputZeroPoint);
                        sum += delta * x;
                    }

                    const ValueType step = multiplyRoundNearest(learningRate, sum);
                    detail::qTrainStepWeight(row[i], step, factor);
                }
            }
        }
    };

    /**
     * A depthwise layer (one filter per channel, multiplier 1) with the
     * forward layer's geometry. weights is [Channels][KH * KW].
     */
    template<typename ValueType, std::size_t H, std::size_t W, std::size_t Channels, std::size_t KH, std::size_t KW,
             std::size_t StrideH, std::size_t StrideW, std::size_t PadTop, std::size_t PadBottom,
             std::size_t PadLeft, std::size_t PadRight>
    struct QDepthwiseBackward
    {
        static_assert(StrideH > 0 && StrideW > 0, "Strides must be > 0.");
        static_assert(H + PadTop + PadBottom >= KH && W + PadLeft + PadRight >= KW, "Kernel larger than padded input.");

        static constexpr std::size_t OutputHeight = (H + PadTop + PadBottom - KH) / StrideH + 1;
        static constexpr std::size_t OutputWidth = (W + PadLeft + PadRight - KW) / StrideW + 1;

        /**
         * inputDeltas[ih][iw][c] = sum over the outputs whose window covers
         * it of outputDeltas[oh][ow][c] * s_w[c] * W_q[c][kh][kw]. A padded
         * tap has no input and takes no delta. inputDeltas is overwritten.
         */
        static void inputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate = false)
        {
            const ValueType zero = detail::QTrainValue<ValueType>::zero();
            for (std::size_t k = 0; (k < H * W * Channels) && !accumulate; ++k)
            {
                inputDeltas[k] = zero;
            }

            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    for (std::size_t c = 0; c < Channels; ++c)
                    {
                        const ValueType delta = outputDeltas[(oh * OutputWidth + ow) * Channels + c];
                        if (delta == zero)
                        {
                            continue;
                        }

                        const ValueType scaled = delta * scales.weightScales[c];
                        const int8_t* const taps = weights + c * KH * KW;
                        for (std::size_t kh = 0; kh < KH; ++kh)
                        {
                            const std::size_t row = oh * StrideH + kh;
                            if ((row < PadTop) || (row - PadTop >= H))
                            {
                                continue;
                            }

                            for (std::size_t kw = 0; kw < KW; ++kw)
                            {
                                const std::size_t column = ow * StrideW + kw;
                                if ((column < PadLeft) || (column - PadLeft >= W))
                                {
                                    continue;
                                }

                                inputDeltas[((row - PadTop) * W + (column - PadLeft)) * Channels + c] +=
                                    scaled * static_cast<int>(taps[kh * KW + kw]);
                            }
                        }
                    }
                }
            }
        }

        /**
         * One SGD step on every bias: the gradient of b[c] is the sum of the
         * channel's deltas over the output plane.
         */
        static void updateBiases(int32_t* biases, const QTrainScales<ValueType>& scales,
                                 const ValueType* outputDeltas, const ValueType& learningRate)
        {
            for (std::size_t c = 0; c < Channels; ++c)
            {
                ValueType sum = detail::QTrainValue<ValueType>::zero();
                for (std::size_t p = 0; p < OutputHeight * OutputWidth; ++p)
                {
                    sum += outputDeltas[p * Channels + c];
                }

                const ValueType step = multiplyRoundNearest(learningRate, sum);
                detail::qTrainStepBias(biases[c], step, scales.inverseInputScale, scales.inverseWeightScales[c]);
            }
        }

        /**
         * One SGD step on the taps of the listed channels, or of every channel
         * when channels is nullptr. An entry at or past Channels names no
         * channel and is skipped. input is the layer's int8 input from the
         * forward pass, [H][W][Channels]; a padded tap sees x = 0.
         */
        static void updateWeights(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint,
                                  const QTrainScales<ValueType>& scales, const ValueType* outputDeltas,
                                  const ValueType& learningRate, const uint16_t* channels, const std::size_t channelCount)
        {
            const ValueType zero = detail::QTrainValue<ValueType>::zero();
            const std::size_t count = (channels != nullptr) ? channelCount : Channels;
            for (std::size_t k = 0; k < count; ++k)
            {
                const std::size_t c = (channels != nullptr) ? static_cast<std::size_t>(channels[k]) : k;
                if (c >= Channels)
                {
                    continue;
                }
                const ValueType factor = scales.inputScale * scales.inverseWeightScales[c];
                int8_t* const taps = weights + c * KH * KW;
                for (std::size_t kh = 0; kh < KH; ++kh)
                {
                    for (std::size_t kw = 0; kw < KW; ++kw)
                    {
                        ValueType sum = zero;
                        for (std::size_t oh = 0; oh < OutputHeight; ++oh)
                        {
                            const std::size_t row = oh * StrideH + kh;
                            if ((row < PadTop) || (row - PadTop >= H))
                            {
                                continue;
                            }

                            for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                            {
                                const std::size_t column = ow * StrideW + kw;
                                if ((column < PadLeft) || (column - PadLeft >= W))
                                {
                                    continue;
                                }

                                const ValueType delta = outputDeltas[(oh * OutputWidth + ow) * Channels + c];
                                const int x = static_cast<int>(input[((row - PadTop) * W + (column - PadLeft)) * Channels + c])
                                    - static_cast<int>(inputZeroPoint);
                                sum += delta * x;
                            }
                        }

                        const ValueType step = multiplyRoundNearest(learningRate, sum);
                        detail::qTrainStepWeight(taps[kh * KW + kw], step, factor);
                    }
                }
            }
        }
    };

    /**
     * A convolution with the forward layer's geometry. weights is OHWI,
     * [Filters][KH][KW][InChannels]; the input is [H][W][InChannels] and the
     * output [OutputHeight][OutputWidth][Filters].
     */
    template<typename ValueType, std::size_t H, std::size_t W, std::size_t InChannels, std::size_t KH,
             std::size_t KW, std::size_t StrideH, std::size_t StrideW, std::size_t Filters, std::size_t PadTop,
             std::size_t PadBottom, std::size_t PadLeft, std::size_t PadRight>
    struct QConv2DBackward
    {
        static_assert(StrideH > 0 && StrideW > 0, "Strides must be > 0.");
        static_assert(H + PadTop + PadBottom >= KH && W + PadLeft + PadRight >= KW, "Kernel larger than padded input.");

        static constexpr std::size_t OutputHeight = (H + PadTop + PadBottom - KH) / StrideH + 1;
        static constexpr std::size_t OutputWidth = (W + PadLeft + PadRight - KW) / StrideW + 1;

        /**
         * inputDeltas[ih][iw][i] = sum over the outputs whose window covers
         * it and every filter f of outputDeltas[oh][ow][f] * s_w[f] *
         * W_q[f][kh][kw][i]. inputDeltas is overwritten.
         */
        static void inputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate = false)
        {
            const ValueType zero = detail::QTrainValue<ValueType>::zero();
            for (std::size_t k = 0; (k < H * W * InChannels) && !accumulate; ++k)
            {
                inputDeltas[k] = zero;
            }

            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    for (std::size_t f = 0; f < Filters; ++f)
                    {
                        const ValueType delta = outputDeltas[(oh * OutputWidth + ow) * Filters + f];
                        if (delta == zero)
                        {
                            continue;
                        }

                        const ValueType scaled = delta * scales.weightScales[f];
                        for (std::size_t kh = 0; kh < KH; ++kh)
                        {
                            const std::size_t row = oh * StrideH + kh;
                            if ((row < PadTop) || (row - PadTop >= H))
                            {
                                continue;
                            }

                            for (std::size_t kw = 0; kw < KW; ++kw)
                            {
                                const std::size_t column = ow * StrideW + kw;
                                if ((column < PadLeft) || (column - PadLeft >= W))
                                {
                                    continue;
                                }

                                const int8_t* const taps = weights + ((f * KH + kh) * KW + kw) * InChannels;
                                ValueType* const in = inputDeltas + ((row - PadTop) * W + (column - PadLeft)) * InChannels;
                                for (std::size_t i = 0; i < InChannels; ++i)
                                {
                                    in[i] += scaled * static_cast<int>(taps[i]);
                                }
                            }
                        }
                    }
                }
            }
        }

        /**
         * One SGD step on every bias: the gradient of b[f] is the sum of the
         * filter's deltas over the output plane.
         */
        static void updateBiases(int32_t* biases, const QTrainScales<ValueType>& scales,
                                 const ValueType* outputDeltas, const ValueType& learningRate)
        {
            for (std::size_t f = 0; f < Filters; ++f)
            {
                ValueType sum = detail::QTrainValue<ValueType>::zero();
                for (std::size_t p = 0; p < OutputHeight * OutputWidth; ++p)
                {
                    sum += outputDeltas[p * Filters + f];
                }

                const ValueType step = multiplyRoundNearest(learningRate, sum);
                detail::qTrainStepBias(biases[f], step, scales.inverseInputScale, scales.inverseWeightScales[f]);
            }
        }

        /**
         * One SGD step on the weights of the listed filters, or of every
         * filter when channels is nullptr. An entry at or past Filters names
         * no filter and is skipped. input is the layer's int8 input from the
         * forward pass; a padded tap sees x = 0.
         */
        static void updateWeights(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint,
                                  const QTrainScales<ValueType>& scales, const ValueType* outputDeltas,
                                  const ValueType& learningRate, const uint16_t* channels, const std::size_t channelCount)
        {
            const ValueType zero = detail::QTrainValue<ValueType>::zero();
            const std::size_t count = (channels != nullptr) ? channelCount : Filters;
            for (std::size_t k = 0; k < count; ++k)
            {
                const std::size_t f = (channels != nullptr) ? static_cast<std::size_t>(channels[k]) : k;
                if (f >= Filters)
                {
                    continue;
                }
                const ValueType factor = scales.inputScale * scales.inverseWeightScales[f];
                for (std::size_t kh = 0; kh < KH; ++kh)
                {
                    for (std::size_t kw = 0; kw < KW; ++kw)
                    {
                        int8_t* const taps = weights + ((f * KH + kh) * KW + kw) * InChannels;
                        for (std::size_t i = 0; i < InChannels; ++i)
                        {
                            ValueType sum = zero;
                            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
                            {
                                const std::size_t row = oh * StrideH + kh;
                                if ((row < PadTop) || (row - PadTop >= H))
                                {
                                    continue;
                                }

                                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                                {
                                    const std::size_t column = ow * StrideW + kw;
                                    if ((column < PadLeft) || (column - PadLeft >= W))
                                    {
                                        continue;
                                    }

                                    const ValueType delta = outputDeltas[(oh * OutputWidth + ow) * Filters + f];
                                    const int x = static_cast<int>(
                                        input[((row - PadTop) * W + (column - PadLeft)) * InChannels + i])
                                        - static_cast<int>(inputZeroPoint);
                                    sum += delta * x;
                                }
                            }

                            const ValueType step = multiplyRoundNearest(learningRate, sum);
                            detail::qTrainStepWeight(taps[i], step, factor);
                        }
                    }
                }
            }
        }
    };

    /**
     * Max pooling passes each output's delta to the first input of its
     * window (row by row) whose value equals the output, the input the
     * max came from. The pool keeps its input's grid, so the delta is
     * unchanged. input and output are the forward pass's int8 tensors.
     */
    template<typename ValueType, std::size_t H, std::size_t W, std::size_t Channels, std::size_t KH, std::size_t KW,
             std::size_t StrideH, std::size_t StrideW, std::size_t PadTop, std::size_t PadBottom,
             std::size_t PadLeft, std::size_t PadRight>
    struct QMaxPoolBackward
    {
        static constexpr std::size_t OutputHeight = (H + PadTop + PadBottom - KH) / StrideH + 1;
        static constexpr std::size_t OutputWidth = (W + PadLeft + PadRight - KW) / StrideW + 1;

        static void inputDeltas(const int8_t* input, const int8_t* output, const ValueType* outputDeltas,
                                ValueType* inputDeltas, const bool accumulate = false)
        {
            for (std::size_t k = 0; (k < H * W * Channels) && !accumulate; ++k)
            {
                inputDeltas[k] = detail::QTrainValue<ValueType>::zero();
            }

            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                std::size_t ih0 = 0;
                std::size_t ih1 = 0;
                detail::poolWindow(oh, StrideH, PadTop, KH, H, ih0, ih1);
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    std::size_t iw0 = 0;
                    std::size_t iw1 = 0;
                    detail::poolWindow(ow, StrideW, PadLeft, KW, W, iw0, iw1);
                    for (std::size_t c = 0; c < Channels; ++c)
                    {
                        const std::size_t o = (oh * OutputWidth + ow) * Channels + c;
                        bool found = false;
                        for (std::size_t ih = ih0; (ih < ih1) && !found; ++ih)
                        {
                            for (std::size_t iw = iw0; (iw < iw1) && !found; ++iw)
                            {
                                const std::size_t i = (ih * W + iw) * Channels + c;
                                if (input[i] == output[o])
                                {
                                    inputDeltas[i] += outputDeltas[o];
                                    found = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    /**
     * Average pooling shares each output's delta equally among its window's
     * input taps (padded taps are no taps, as in QAvgPool2D). The pool keeps
     * its input's grid, and so does an average with its own output grid in
     * real terms, so the delta is divided by the tap count and nothing else.
     */
    template<typename ValueType, std::size_t H, std::size_t W, std::size_t Channels, std::size_t KH, std::size_t KW,
             std::size_t StrideH, std::size_t StrideW, std::size_t PadTop, std::size_t PadBottom,
             std::size_t PadLeft, std::size_t PadRight>
    struct QAvgPoolBackward
    {
        static constexpr std::size_t OutputHeight = (H + PadTop + PadBottom - KH) / StrideH + 1;
        static constexpr std::size_t OutputWidth = (W + PadLeft + PadRight - KW) / StrideW + 1;

        static void inputDeltas(const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate = false)
        {
            for (std::size_t k = 0; (k < H * W * Channels) && !accumulate; ++k)
            {
                inputDeltas[k] = detail::QTrainValue<ValueType>::zero();
            }

            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                std::size_t ih0 = 0;
                std::size_t ih1 = 0;
                detail::poolWindow(oh, StrideH, PadTop, KH, H, ih0, ih1);
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    std::size_t iw0 = 0;
                    std::size_t iw1 = 0;
                    detail::poolWindow(ow, StrideW, PadLeft, KW, W, iw0, iw1);
                    const int taps = static_cast<int>((ih1 - ih0) * (iw1 - iw0));
                    for (std::size_t c = 0; c < Channels; ++c)
                    {
                        const ValueType share = outputDeltas[(oh * OutputWidth + ow) * Channels + c] / taps;
                        for (std::size_t ih = ih0; ih < ih1; ++ih)
                        {
                            for (std::size_t iw = iw0; iw < iw1; ++iw)
                            {
                                inputDeltas[(ih * W + iw) * Channels + c] += share;
                            }
                        }
                    }
                }
            }
        }
    };

    /**
     * The backward pass for a forward layer type: QBackward<Layer, ValueType>
     * is the QPointwiseBackward or QDepthwiseBackward with its geometry.
     */
    template<typename Layer, typename ValueType>
    struct QBackward;

    template<typename OutputType, std::size_t NumInputs, std::size_t NumOutputs, typename ValueType>
    struct QBackward<QDense<int8_t, int8_t, int32_t, OutputType, NumInputs, NumOutputs>, ValueType>
        : QPointwiseBackward<ValueType, 1, NumInputs, NumOutputs>
    {
    };

    template<typename OutputType, std::size_t H, std::size_t W, std::size_t InChannels, std::size_t NumFilters,
             typename ValueType>
    struct QBackward<QPointwiseConv2D<int8_t, int8_t, int32_t, OutputType, H, W, InChannels, NumFilters>, ValueType>
        : QPointwiseBackward<ValueType, H * W, InChannels, NumFilters>
    {
    };

    template<typename OutputType, std::size_t H, std::size_t W, std::size_t InChannels, std::size_t NumFilters,
             typename ValueType>
    struct QBackward<QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, OutputType, H, W, InChannels, NumFilters>,
                     ValueType>
        : QPointwiseBackward<ValueType, H * W, InChannels, NumFilters>
    {
    };

    template<typename OutputType, std::size_t H, std::size_t W, std::size_t InChannels, std::size_t KH,
             std::size_t KW, std::size_t StrideH, std::size_t StrideW, std::size_t Filters, std::size_t PadTop,
             std::size_t PadBottom, std::size_t PadLeft, std::size_t PadRight, typename ValueType>
    struct QBackward<QConv2D<int8_t, int8_t, int32_t, OutputType, H, W, InChannels, KH, KW, StrideH, StrideW, Filters,
                             PadTop, PadBottom, PadLeft, PadRight>,
                     ValueType>
        : QConv2DBackward<ValueType, H, W, InChannels, KH, KW, StrideH, StrideW, Filters, PadTop, PadBottom, PadLeft,
                          PadRight>
    {
    };

    template<typename OutputType, std::size_t H, std::size_t W, std::size_t InChannels, std::size_t KH,
             std::size_t KW, std::size_t StrideH, std::size_t StrideW, std::size_t Filters, std::size_t PadTop,
             std::size_t PadBottom, std::size_t PadLeft, std::size_t PadRight, typename ValueType>
    struct QBackward<QConv2DPerChannel<int8_t, int8_t, int32_t, OutputType, H, W, InChannels, KH, KW, StrideH, StrideW,
                                       Filters, PadTop, PadBottom, PadLeft, PadRight>,
                     ValueType>
        : QConv2DBackward<ValueType, H, W, InChannels, KH, KW, StrideH, StrideW, Filters, PadTop, PadBottom, PadLeft,
                          PadRight>
    {
    };

    template<typename OutputType, std::size_t H, std::size_t W, std::size_t Channels, std::size_t KH, std::size_t KW,
             std::size_t StrideH, std::size_t StrideW, std::size_t PadTop, std::size_t PadBottom,
             std::size_t PadLeft, std::size_t PadRight, typename ValueType>
    struct QBackward<QDepthwiseConv2D<int8_t, int8_t, int32_t, OutputType, H, W, Channels, KH, KW, StrideH, StrideW,
                                      PadTop, PadBottom, PadLeft, PadRight>,
                     ValueType>
        : QDepthwiseBackward<ValueType, H, W, Channels, KH, KW, StrideH, StrideW, PadTop, PadBottom, PadLeft, PadRight>
    {
    };

} // namespace tinymind
