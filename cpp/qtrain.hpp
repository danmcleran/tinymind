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
#include "widearithmetic.hpp"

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
 * In fixed point no sum or step wraps: a wrapped one has the wrong sign and
 * moves the weights away from the target. Sums of deltas are formed exactly,
 * and what does not fit ValueType (an input's delta, a sum, a step) is the
 * nearest value it holds. Each layer looks at the size of its deltas once
 * per call, or per output channel for the weights, and adds up in ValueType
 * where they are small enough for that to be exact.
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

        // The output, in one dimension, whose window reads the input at
        // position (its index plus the leading padding) with this tap. Returns
        // false when there is none.
        inline bool qTrainOutputOf(const std::size_t position, const std::size_t tap, const std::size_t stride,
                                   const std::size_t outputs, std::size_t& output)
        {
            if ((position < tap) || (((position - tap) % stride) != 0))
            {
                return false;
            }

            output = (position - tap) / stride;
            return output < outputs;
        }

        // How the backward passes add up deltas. Direct sums in ValueType, as
        // float types always do and a QValue may when nothing can leave its
        // format; Wide sums a QValue's raw values in int64 and limits the
        // result to the format, once: a sum that leaves the format on the way
        // and comes back is exact. Wide runs rarely, so it is kept small.
        template<typename ValueType>
        struct QTrainDirect
        {
            static ValueType scale(const ValueType& delta, const ValueType& weightScale)
            {
                return delta * weightScale;
            }

            static void addTap(ValueType& sum, const ValueType& scaled, const int weight)
            {
                sum += scaled * weight;
            }

            static ValueType step(const ValueType& learningRate, const ValueType& sum)
            {
                return multiplyRoundNearest(learningRate, sum);
            }

            class Sum
            {
            public:
                Sum() : mSum(QTrainValue<ValueType>::zero())
                {
                }

                void add(const ValueType& delta, const int x)
                {
                    mSum += delta * x;
                }

                ValueType value() const
                {
                    return mSum;
                }

            private:
                ValueType mSum;
            };
        };

        template<typename ValueType>
        struct QTrainWide
        {
            static ValueType limited(const int64_t raw)
            {
                return LimitToFormat<ValueType>::of(raw);
            }

            static TINYMIND_NOINLINE ValueType scale(const ValueType& delta, const ValueType& weightScale)
            {
                const int64_t product = static_cast<int64_t>(delta.getValue()) * static_cast<int64_t>(weightScale.getValue());

                return limited(static_cast<int64_t>(ValueType::RoundingPolicy::round(
                    static_cast<typename ValueType::MultiplicationResultFullWidthValueType>(product))));
            }

            // delta * weightScale * weight in LSBs. The scaled delta is rounded
            // as in the format but may leave it: it is limited only so far
            // that Terms such products always fit int64.
            template<std::size_t Terms>
            static TINYMIND_NOINLINE int64_t tap(const ValueType& delta, const ValueType& weightScale, const int weight)
            {
                constexpr int64_t most = static_cast<int64_t>((static_cast<uint64_t>(1) << 62) / 128u / Terms);
                static_assert(most > 0, "An input feeds too many weights: its delta is a sum over them in int64.");
                const int64_t product = static_cast<int64_t>(delta.getValue()) * static_cast<int64_t>(weightScale.getValue());
                const int64_t scaled = static_cast<int64_t>(ValueType::RoundingPolicy::round(
                    static_cast<typename ValueType::MultiplicationResultFullWidthValueType>(product)));

                return ((scaled > most) ? most : ((scaled < -most) ? -most : scaled)) * weight;
            }

            // learningRate * sum, rounded to nearest.
            static TINYMIND_NOINLINE ValueType step(const ValueType& learningRate, const ValueType& sum)
            {
                typedef typename ValueType::MultiplicationResultFullWidthValueType ProductType;
                const ProductType product = static_cast<ProductType>(static_cast<ProductType>(learningRate.getValue()) *
                                                                     static_cast<ProductType>(sum.getValue()));

                return limited(static_cast<int64_t>(
                    ShiftNearest<ProductType, ValueType::NumberOfFractionalBits, true>::shift(product)));
            }

            // Holds 2^24 products of a 32-bit delta and an input: QTrainSumFits.
            class Sum
            {
            public:
                Sum() : mSum(0)
                {
                }

                void add(const ValueType& delta)
                {
                    mSum += static_cast<int64_t>(delta.getValue());
                }

                TINYMIND_NOINLINE void add(const ValueType& delta, const int x)
                {
                    mSum += static_cast<int64_t>(delta.getValue()) * x;
                }

                ValueType value() const
                {
                    return limited(mSum);
                }

            private:
                int64_t mSum;
            };
        };

        // What a layer's input deltas are formed from, besides its output deltas.
        template<typename ValueType>
        struct WeightedSource
        {
            WeightedSource(const int8_t* layerWeights, const QTrainScales<ValueType>& layerScales)
                : weights(layerWeights), weightScales(layerScales.weightScales)
            {
            }

            const int8_t* weights;
            const ValueType* weightScales;
        };

        struct MaxPoolSource
        {
            MaxPoolSource(const int8_t* poolInput, const int8_t* poolOutput) : input(poolInput), output(poolOutput)
            {
            }

            const int8_t* input;
            const int8_t* output;
        };

        struct AvgPoolSource
        {
        };

        // What a pool's backward pass needs of its geometry: the forward
        // pool's rules, and a window whose tap count is an int. An input then
        // takes deltas from fewer than 2^31 windows, which int64 can add.
        template<std::size_t H, std::size_t W, std::size_t Channels, std::size_t KH, std::size_t KW,
                 std::size_t StrideH, std::size_t StrideW, std::size_t PadTop, std::size_t PadBottom,
                 std::size_t PadLeft, std::size_t PadRight>
        struct PoolBackwardGeometry
        {
            static_assert(H > 0 && W > 0 && Channels > 0, "Pool backward: dimensions must be > 0.");
            static_assert(KH > 0 && KW > 0 && StrideH > 0 && StrideW > 0, "Pool backward: window and strides must be > 0.");
            static_assert(H + PadTop + PadBottom >= KH && W + PadLeft + PadRight >= KW,
                          "Pool backward: window larger than padded input.");
            static_assert(PadTop < KH && PadBottom < KH && PadLeft < KW && PadRight < KW,
                          "Pool backward: padding must be smaller than the window.");
            static_assert(KH <= static_cast<std::size_t>(INT32_MAX) / ((KW > 0) ? KW : 1),
                          "Pool backward: the window has more than 2^31 - 1 taps.");

            static constexpr std::size_t OutputHeight = (H + PadTop + PadBottom - KH) / StrideH + 1;
            static constexpr std::size_t OutputWidth = (W + PadLeft + PadRight - KW) / StrideW + 1;
        };

        // The parts of a backward pass that differ between float types and
        // QValues. Layer is the backward struct; its addInputDeltas() and
        // stepChannelWith() hold the loops, and its inputDeltaSum() is the
        // whole sum for one input delta.
        template<typename ValueType, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        struct QTrainArithmetic
        {
            static_assert(static_cast<typename ValueType::FullWidthValueType>(-1) < static_cast<typename ValueType::FullWidthValueType>(1),
                          "Deltas have both signs: training needs a signed QValue.");
            static_assert(sizeof(typename ValueType::FullWidthValueType) <= 4, "Training needs a QValue of at most 32 bits.");

            typedef QTrainDirect<ValueType> Direct;
            typedef QTrainWide<ValueType> Wide;

            template<std::size_t Count>
            struct SumFits
            {
                static constexpr bool value = (static_cast<uint64_t>(Count) <= (static_cast<uint64_t>(1) << 24));
            };

            // The largest magnitude among count values, stride apart, in LSBs.
            static uint32_t largest(const ValueType* values, const std::size_t count, const std::size_t stride)
            {
                uint32_t result = 0;
                for (std::size_t k = 0; k < count; ++k)
                {
                    const int32_t raw = static_cast<int32_t>(values[k * stride].getValue());
                    const uint32_t magnitude = (raw < 0) ? (0u - static_cast<uint32_t>(raw)) : static_cast<uint32_t>(raw);
                    result = (magnitude > result) ? magnitude : result;
                }

                return result;
            }

            // Whether Terms products of a value of at most magnitude LSBs and
            // an integer of at most Factor stay within 1 / Share of the format.
            template<uint32_t Factor, std::size_t Terms, uint32_t Share>
            static bool fits(const uint64_t magnitude)
            {
                constexpr uint64_t largestRaw =
                    (static_cast<uint64_t>(1) << (ValueType::NumberOfFixedBits + ValueType::NumberOfFractionalBits - 1u)) - 1u;
                constexpr uint64_t most = largestRaw / Share / Factor / Terms;

                return magnitude <= most;
            }

            template<typename Layer>
            static void inputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                    const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate)
            {
                const uint64_t delta = largest(outputDeltas, Layer::OutputDeltaCount, 1);
                const uint64_t scale = largest(scales.weightScales, Layer::ChannelCount, 1);
                // One more than the product, for either way of rounding it.
                const uint64_t scaled = ((delta * scale) >> ValueType::NumberOfFractionalBits) + 1u;
                // Deltas that are added to may take one half of the format.
                const bool direct = accumulate
                    ? (fits<128u, Layer::TapsPerInput, 2u>(scaled) && fits<1u, 1u, 2u>(largest(inputDeltas, Layer::InputDeltaCount, 1)))
                    : fits<128u, Layer::TapsPerInput, 1u>(scaled);

                if (direct)
                {
                    Layer::addInputDeltas(weights, scales, outputDeltas, inputDeltas, accumulate);
                }
                else
                {
                    wideInputDeltas<Layer>(WeightedSource<ValueType>(weights, scales), outputDeltas, inputDeltas, accumulate);
                }
            }

            // A pool's input deltas.
            template<typename Layer, typename Source>
            static void poolInputDeltas(const Source& source, const ValueType* outputDeltas, ValueType* inputDeltas,
                                        const bool accumulate)
            {
                addPoolDeltas<Layer>(source, outputDeltas, inputDeltas, accumulate, WindowsOverlap<(Layer::WindowsPerInput > 1u)>());
            }

            template<typename Layer>
            static void stepChannel(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint, const ValueType& factor,
                                    const ValueType* outputDeltas, const ValueType& learningRate, const std::size_t channel)
            {
                // A learning rate of at most 1 makes no step larger than its sum.
                const bool small = largest(&learningRate, 1, 1) <= (static_cast<uint32_t>(1) << ValueType::NumberOfFractionalBits);

                if (small && fits<255u, Layer::OutputPixels, 1u>(largest(outputDeltas + channel, Layer::OutputPixels, Layer::ChannelCount)))
                {
                    Layer::template stepChannelWith<Direct>(weights, input, inputZeroPoint, factor, outputDeltas, learningRate, channel);
                }
                else
                {
                    wideStepChannel<Layer>(weights, input, inputZeroPoint, factor, outputDeltas, learningRate, channel);
                }
            }

            static ValueType sumOfDeltas(const ValueType* deltas, const std::size_t count, const std::size_t stride)
            {
                typename Wide::Sum sum;
                for (std::size_t k = 0; k < count; ++k)
                {
                    sum.add(deltas[k * stride]);
                }

                return sum.value();
            }

            static void addDelta(ValueType& sum, const ValueType& delta)
            {
                sum = Wide::limited(static_cast<int64_t>(sum.getValue()) + static_cast<int64_t>(delta.getValue()));
            }

            static ValueType product(const ValueType& a, const ValueType& b)
            {
                return Wide::scale(a, b);
            }

            static ValueType step(const ValueType& learningRate, const ValueType& sum)
            {
                return Wide::step(learningRate, sum);
            }

        private:
            template<bool Overlap>
            struct WindowsOverlap
            {
            };

            // One window per input makes one addition, which addDelta() limits.
            template<typename Layer, typename Source>
            static void addPoolDeltas(const Source& source, const ValueType* outputDeltas, ValueType* inputDeltas,
                                      const bool accumulate, WindowsOverlap<false>)
            {
                Layer::addInputDeltas(source, outputDeltas, inputDeltas, accumulate);
            }

            template<typename Layer, typename Source>
            static void addPoolDeltas(const Source& source, const ValueType* outputDeltas, ValueType* inputDeltas,
                                      const bool accumulate, WindowsOverlap<true>)
            {
                const uint64_t delta = largest(outputDeltas, Layer::OutputDeltaCount, 1);
                const bool direct = accumulate
                    ? (fits<1u, Layer::WindowsPerInput, 2u>(delta) && fits<1u, 1u, 2u>(largest(inputDeltas, Layer::InputDeltaCount, 1)))
                    : fits<1u, Layer::WindowsPerInput, 1u>(delta);

                if (direct)
                {
                    Layer::addInputDeltas(source, outputDeltas, inputDeltas, accumulate);
                }
                else
                {
                    wideInputDeltas<Layer>(source, outputDeltas, inputDeltas, accumulate);
                }
            }

            template<typename Layer, typename Source>
            static TINYMIND_NOINLINE void wideInputDeltas(const Source& source, const ValueType* outputDeltas,
                                                          ValueType* inputDeltas, const bool accumulate)
            {
                for (std::size_t k = 0; k < Layer::InputDeltaCount; ++k)
                {
                    const int64_t start = accumulate ? static_cast<int64_t>(inputDeltas[k].getValue()) : 0;
                    inputDeltas[k] = Wide::limited(start + Layer::inputDeltaSum(source, outputDeltas, k));
                }
            }

            template<typename Layer>
            static TINYMIND_NOINLINE void wideStepChannel(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint,
                                                          const ValueType& factor, const ValueType* outputDeltas,
                                                          const ValueType& learningRate, const std::size_t channel)
            {
                Layer::template stepChannelWith<Wide>(weights, input, inputZeroPoint, factor, outputDeltas, learningRate, channel);
            }
        };

        template<typename ValueType>
        struct QTrainArithmetic<ValueType, true>
        {
            typedef QTrainDirect<ValueType> Direct;

            template<std::size_t Count>
            struct SumFits
            {
                static constexpr bool value = true;
            };

            template<typename Layer>
            static void inputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                    const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate)
            {
                Layer::addInputDeltas(weights, scales, outputDeltas, inputDeltas, accumulate);
            }

            template<typename Layer, typename Source>
            static void poolInputDeltas(const Source& source, const ValueType* outputDeltas, ValueType* inputDeltas,
                                        const bool accumulate)
            {
                Layer::addInputDeltas(source, outputDeltas, inputDeltas, accumulate);
            }

            template<typename Layer>
            static void stepChannel(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint, const ValueType& factor,
                                    const ValueType* outputDeltas, const ValueType& learningRate, const std::size_t channel)
            {
                Layer::template stepChannelWith<Direct>(weights, input, inputZeroPoint, factor, outputDeltas, learningRate, channel);
            }

            static ValueType sumOfDeltas(const ValueType* deltas, const std::size_t count, const std::size_t stride)
            {
                ValueType sum = static_cast<ValueType>(0);
                for (std::size_t k = 0; k < count; ++k)
                {
                    sum += deltas[k * stride];
                }

                return sum;
            }

            static void addDelta(ValueType& sum, const ValueType& delta)
            {
                sum += delta;
            }

            static ValueType product(const ValueType& a, const ValueType& b)
            {
                return a * b;
            }

            static ValueType step(const ValueType& learningRate, const ValueType& sum)
            {
                return multiplyRoundNearest(learningRate, sum);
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
            const ValueType perInput = QTrainArithmetic<ValueType>::product(step, inverseInputScale);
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
     * sum[k] += deltas[k]: the deltas of a tensor that feeds several layers.
     * In fixed point a sum that does not fit is the nearest value that does.
     */
    template<typename ValueType>
    void qAddDeltas(const ValueType* deltas, const std::size_t count, ValueType* sum)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            detail::QTrainArithmetic<ValueType>::addDelta(sum[k], deltas[k]);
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

        typedef detail::QTrainArithmetic<ValueType> Arithmetic;
        static constexpr std::size_t ChannelCount = OutChannels;
        static constexpr std::size_t OutputPixels = Pixels;
        static constexpr std::size_t OutputDeltaCount = OutputPixels * ChannelCount;
        static constexpr std::size_t InputDeltaCount = Pixels * InChannels;
        static constexpr std::size_t TapsPerInput = OutChannels;  // the most weights an input feeds

        static_assert(Arithmetic::template SumFits<OutputPixels>::value,
                      "The output plane is too large: a weight's gradient is a sum over it in int64.");

        /**
         * inputDeltas[p][i] = sum_o outputDeltas[p][o] * s_w[o] * W_q[o][i].
         * outputDeltas is [Pixels][OutChannels], already masked; inputDeltas
         * is [Pixels][InChannels] and is overwritten.
         */
        static void inputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate = false)
        {
            Arithmetic::template inputDeltas<QPointwiseBackward>(weights, scales, outputDeltas, inputDeltas, accumulate);
        }

        // inputDeltas() when every sum fits ValueType.
        static void addInputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                   const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate)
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

                    const ValueType scaled = Arithmetic::Direct::scale(out[o], scales.weightScales[o]);
                    const int8_t* const row = weights + o * InChannels;
                    for (std::size_t i = 0; i < InChannels; ++i)
                    {
                        Arithmetic::Direct::addTap(in[i], scaled, static_cast<int>(row[i]));
                    }
                }
            }
        }

        // Input delta k, exact, in LSBs of a QValue.
        static int64_t inputDeltaSum(const detail::WeightedSource<ValueType>& source, const ValueType* outputDeltas,
                                     const std::size_t k)
        {
            const ValueType* const out = outputDeltas + (k / InChannels) * OutChannels;
            const int8_t* const column = source.weights + (k % InChannels);
            int64_t sum = 0;
            for (std::size_t o = 0; o < OutChannels; ++o)
            {
                sum += Arithmetic::Wide::template tap<TapsPerInput>(out[o], source.weightScales[o],
                                                                    static_cast<int>(column[o * InChannels]));
            }

            return sum;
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
                const ValueType sum = Arithmetic::sumOfDeltas(outputDeltas + o, OutputPixels, ChannelCount);
                const ValueType step = Arithmetic::step(learningRate, sum);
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
            const std::size_t count = (channels != nullptr) ? channelCount : OutChannels;
            for (std::size_t k = 0; k < count; ++k)
            {
                const std::size_t o = (channels != nullptr) ? static_cast<std::size_t>(channels[k]) : k;
                if (o >= OutChannels)
                {
                    continue;
                }
                const ValueType factor = Arithmetic::product(scales.inputScale, scales.inverseWeightScales[o]);
                Arithmetic::template stepChannel<QPointwiseBackward>(weights, input, inputZeroPoint, factor, outputDeltas, learningRate, o);
            }
        }

        // The step on one output channel's weights, with the arithmetic
        // updateWeights() chose.
        template<typename Sums>
        static void stepChannelWith(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint, const ValueType& factor,
                                    const ValueType* outputDeltas, const ValueType& learningRate, const std::size_t o)
        {
            int8_t* const row = weights + o * InChannels;
            for (std::size_t i = 0; i < InChannels; ++i)
            {
                typename Sums::Sum sum;
                for (std::size_t p = 0; p < Pixels; ++p)
                {
                    const ValueType delta = outputDeltas[p * OutChannels + o];
                    const int x = static_cast<int>(input[p * InChannels + i]) - static_cast<int>(inputZeroPoint);
                    sum.add(delta, x);
                }

                const ValueType step = Sums::step(learningRate, sum.value());
                detail::qTrainStepWeight(row[i], step, factor);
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

        typedef detail::QTrainArithmetic<ValueType> Arithmetic;
        static constexpr std::size_t ChannelCount = Channels;
        static constexpr std::size_t OutputPixels = OutputHeight * OutputWidth;
        static constexpr std::size_t OutputDeltaCount = OutputPixels * ChannelCount;
        static constexpr std::size_t InputDeltaCount = H * W * Channels;
        static constexpr std::size_t TapsPerInput = KH * KW;  // the most weights an input feeds

        static_assert(Arithmetic::template SumFits<OutputPixels>::value,
                      "The output plane is too large: a weight's gradient is a sum over it in int64.");

        /**
         * inputDeltas[ih][iw][c] = sum over the outputs whose window covers
         * it of outputDeltas[oh][ow][c] * s_w[c] * W_q[c][kh][kw]. A padded
         * tap has no input and takes no delta. inputDeltas is overwritten.
         */
        static void inputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate = false)
        {
            Arithmetic::template inputDeltas<QDepthwiseBackward>(weights, scales, outputDeltas, inputDeltas, accumulate);
        }

        // inputDeltas() when every sum fits ValueType.
        static void addInputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                   const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate)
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

                        const ValueType scaled = Arithmetic::Direct::scale(delta, scales.weightScales[c]);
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

                                Arithmetic::Direct::addTap(inputDeltas[((row - PadTop) * W + (column - PadLeft)) * Channels + c],
                                             scaled, static_cast<int>(taps[kh * KW + kw]));
                            }
                        }
                    }
                }
            }
        }

        // Input delta k, exact, in LSBs of a QValue.
        static int64_t inputDeltaSum(const detail::WeightedSource<ValueType>& source, const ValueType* outputDeltas,
                                     const std::size_t k)
        {
            const std::size_t channel = k % Channels;
            const std::size_t column = (k / Channels) % W + PadLeft;
            const std::size_t row = k / Channels / W + PadTop;
            int64_t sum = 0;
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                std::size_t oh = 0;
                if (!detail::qTrainOutputOf(row, kh, StrideH, OutputHeight, oh))
                {
                    continue;
                }

                for (std::size_t kw = 0; kw < KW; ++kw)
                {
                    std::size_t ow = 0;
                    if (!detail::qTrainOutputOf(column, kw, StrideW, OutputWidth, ow))
                    {
                        continue;
                    }

                    sum += Arithmetic::Wide::template tap<TapsPerInput>(
                        outputDeltas[(oh * OutputWidth + ow) * Channels + channel], source.weightScales[channel],
                        static_cast<int>(source.weights[(channel * KH + kh) * KW + kw]));
                }
            }

            return sum;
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
                const ValueType sum = Arithmetic::sumOfDeltas(outputDeltas + c, OutputPixels, ChannelCount);
                const ValueType step = Arithmetic::step(learningRate, sum);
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
            const std::size_t count = (channels != nullptr) ? channelCount : Channels;
            for (std::size_t k = 0; k < count; ++k)
            {
                const std::size_t c = (channels != nullptr) ? static_cast<std::size_t>(channels[k]) : k;
                if (c >= Channels)
                {
                    continue;
                }
                const ValueType factor = Arithmetic::product(scales.inputScale, scales.inverseWeightScales[c]);
                Arithmetic::template stepChannel<QDepthwiseBackward>(weights, input, inputZeroPoint, factor, outputDeltas, learningRate, c);
            }
        }

        // The step on one output channel's weights, with the arithmetic
        // updateWeights() chose.
        template<typename Sums>
        static void stepChannelWith(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint, const ValueType& factor,
                                    const ValueType* outputDeltas, const ValueType& learningRate, const std::size_t c)
        {
            int8_t* const taps = weights + c * KH * KW;
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                for (std::size_t kw = 0; kw < KW; ++kw)
                {
                    typename Sums::Sum sum;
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
                            sum.add(delta, x);
                        }
                    }

                    const ValueType step = Sums::step(learningRate, sum.value());
                    detail::qTrainStepWeight(taps[kh * KW + kw], step, factor);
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

        typedef detail::QTrainArithmetic<ValueType> Arithmetic;
        static constexpr std::size_t ChannelCount = Filters;
        static constexpr std::size_t OutputPixels = OutputHeight * OutputWidth;
        static constexpr std::size_t OutputDeltaCount = OutputPixels * ChannelCount;
        static constexpr std::size_t InputDeltaCount = H * W * InChannels;
        static constexpr std::size_t TapsPerInput = Filters * KH * KW;  // the most weights an input feeds

        static_assert(Arithmetic::template SumFits<OutputPixels>::value,
                      "The output plane is too large: a weight's gradient is a sum over it in int64.");

        /**
         * inputDeltas[ih][iw][i] = sum over the outputs whose window covers
         * it and every filter f of outputDeltas[oh][ow][f] * s_w[f] *
         * W_q[f][kh][kw][i]. inputDeltas is overwritten.
         */
        static void inputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate = false)
        {
            Arithmetic::template inputDeltas<QConv2DBackward>(weights, scales, outputDeltas, inputDeltas, accumulate);
        }

        // inputDeltas() when every sum fits ValueType.
        static void addInputDeltas(const int8_t* weights, const QTrainScales<ValueType>& scales,
                                   const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate)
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

                        const ValueType scaled = Arithmetic::Direct::scale(delta, scales.weightScales[f]);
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
                                    Arithmetic::Direct::addTap(in[i], scaled, static_cast<int>(taps[i]));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Input delta k, exact, in LSBs of a QValue.
        static int64_t inputDeltaSum(const detail::WeightedSource<ValueType>& source, const ValueType* outputDeltas,
                                     const std::size_t k)
        {
            const std::size_t channel = k % InChannels;
            const std::size_t column = (k / InChannels) % W + PadLeft;
            const std::size_t row = k / InChannels / W + PadTop;
            int64_t sum = 0;
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                std::size_t oh = 0;
                if (!detail::qTrainOutputOf(row, kh, StrideH, OutputHeight, oh))
                {
                    continue;
                }

                for (std::size_t kw = 0; kw < KW; ++kw)
                {
                    std::size_t ow = 0;
                    if (!detail::qTrainOutputOf(column, kw, StrideW, OutputWidth, ow))
                    {
                        continue;
                    }

                    for (std::size_t f = 0; f < Filters; ++f)
                    {
                        sum += Arithmetic::Wide::template tap<TapsPerInput>(
                            outputDeltas[(oh * OutputWidth + ow) * Filters + f], source.weightScales[f],
                            static_cast<int>(source.weights[((f * KH + kh) * KW + kw) * InChannels + channel]));
                    }
                }
            }

            return sum;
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
                const ValueType sum = Arithmetic::sumOfDeltas(outputDeltas + f, OutputPixels, ChannelCount);
                const ValueType step = Arithmetic::step(learningRate, sum);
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
            const std::size_t count = (channels != nullptr) ? channelCount : Filters;
            for (std::size_t k = 0; k < count; ++k)
            {
                const std::size_t f = (channels != nullptr) ? static_cast<std::size_t>(channels[k]) : k;
                if (f >= Filters)
                {
                    continue;
                }
                const ValueType factor = Arithmetic::product(scales.inputScale, scales.inverseWeightScales[f]);
                Arithmetic::template stepChannel<QConv2DBackward>(weights, input, inputZeroPoint, factor, outputDeltas, learningRate, f);
            }
        }

        // The step on one output channel's weights, with the arithmetic
        // updateWeights() chose.
        template<typename Sums>
        static void stepChannelWith(int8_t* weights, const int8_t* input, const int8_t inputZeroPoint, const ValueType& factor,
                                    const ValueType* outputDeltas, const ValueType& learningRate, const std::size_t f)
        {
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                for (std::size_t kw = 0; kw < KW; ++kw)
                {
                    int8_t* const taps = weights + ((f * KH + kh) * KW + kw) * InChannels;
                    for (std::size_t i = 0; i < InChannels; ++i)
                    {
                        typename Sums::Sum sum;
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
                                sum.add(delta, x);
                            }
                        }

                        const ValueType step = Sums::step(learningRate, sum.value());
                        detail::qTrainStepWeight(taps[i], step, factor);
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
        typedef detail::PoolBackwardGeometry<H, W, Channels, KH, KW, StrideH, StrideW, PadTop, PadBottom, PadLeft, PadRight> Geometry;
        static_assert(sizeof(Geometry) > 0, "Needs the complete type, so its checks run whenever this type is used.");
        static constexpr std::size_t OutputHeight = Geometry::OutputHeight;
        static constexpr std::size_t OutputWidth = Geometry::OutputWidth;
        static constexpr std::size_t OutputDeltaCount = OutputHeight * OutputWidth * Channels;
        static constexpr std::size_t InputDeltaCount = H * W * Channels;
        // The most windows that read one input.
        static constexpr std::size_t WindowsPerInput = ((KH + StrideH - 1) / StrideH) * ((KW + StrideW - 1) / StrideW);

        static void inputDeltas(const int8_t* input, const int8_t* output, const ValueType* outputDeltas,
                                ValueType* inputDeltas, const bool accumulate = false)
        {
            detail::QTrainArithmetic<ValueType>::template poolInputDeltas<QMaxPoolBackward>(
                detail::MaxPoolSource(input, output), outputDeltas, inputDeltas, accumulate);
        }

        // inputDeltas() when every sum fits ValueType.
        static void addInputDeltas(const detail::MaxPoolSource& source, const ValueType* outputDeltas,
                                   ValueType* inputDeltas, const bool accumulate)
        {
            const int8_t* const input = source.input;
            const int8_t* const output = source.output;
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
                                    detail::QTrainArithmetic<ValueType>::addDelta(inputDeltas[i], outputDeltas[o]);
                                    found = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Input delta k, exact, in LSBs of a QValue.
        static int64_t inputDeltaSum(const detail::MaxPoolSource& source, const ValueType* outputDeltas, const std::size_t k)
        {
            const std::size_t channel = k % Channels;
            const std::size_t column = (k / Channels) % W;
            const std::size_t row = k / Channels / W;
            int64_t sum = 0;
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                std::size_t oh = 0;
                if (!detail::qTrainOutputOf(row + PadTop, kh, StrideH, OutputHeight, oh))
                {
                    continue;
                }

                std::size_t ih0 = 0;
                std::size_t ih1 = 0;
                detail::poolWindow(oh, StrideH, PadTop, KH, H, ih0, ih1);
                for (std::size_t kw = 0; kw < KW; ++kw)
                {
                    std::size_t ow = 0;
                    if (!detail::qTrainOutputOf(column + PadLeft, kw, StrideW, OutputWidth, ow))
                    {
                        continue;
                    }

                    std::size_t iw0 = 0;
                    std::size_t iw1 = 0;
                    detail::poolWindow(ow, StrideW, PadLeft, KW, W, iw0, iw1);
                    const std::size_t o = (oh * OutputWidth + ow) * Channels + channel;
                    // The first input of the window that equals the output.
                    std::size_t taken = InputDeltaCount;
                    for (std::size_t ih = ih0; (ih < ih1) && (taken == InputDeltaCount); ++ih)
                    {
                        for (std::size_t iw = iw0; (iw < iw1) && (taken == InputDeltaCount); ++iw)
                        {
                            const std::size_t i = (ih * W + iw) * Channels + channel;
                            taken = (source.input[i] == source.output[o]) ? i : taken;
                        }
                    }

                    sum += (taken == k) ? static_cast<int64_t>(outputDeltas[o].getValue()) : 0;
                }
            }

            return sum;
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
        typedef detail::PoolBackwardGeometry<H, W, Channels, KH, KW, StrideH, StrideW, PadTop, PadBottom, PadLeft, PadRight> Geometry;
        static_assert(sizeof(Geometry) > 0, "Needs the complete type, so its checks run whenever this type is used.");
        static constexpr std::size_t OutputHeight = Geometry::OutputHeight;
        static constexpr std::size_t OutputWidth = Geometry::OutputWidth;
        static constexpr std::size_t OutputDeltaCount = OutputHeight * OutputWidth * Channels;
        static constexpr std::size_t InputDeltaCount = H * W * Channels;
        // The most windows that read one input.
        static constexpr std::size_t WindowsPerInput = ((KH + StrideH - 1) / StrideH) * ((KW + StrideW - 1) / StrideW);

        static void inputDeltas(const ValueType* outputDeltas, ValueType* inputDeltas, const bool accumulate = false)
        {
            detail::QTrainArithmetic<ValueType>::template poolInputDeltas<QAvgPoolBackward>(
                detail::AvgPoolSource(), outputDeltas, inputDeltas, accumulate);
        }

        // inputDeltas() when every sum fits ValueType.
        static void addInputDeltas(const detail::AvgPoolSource&, const ValueType* outputDeltas,
                                   ValueType* inputDeltas, const bool accumulate)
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
                                detail::QTrainArithmetic<ValueType>::addDelta(inputDeltas[(ih * W + iw) * Channels + c], share);
                            }
                        }
                    }
                }
            }
        }

        // Input delta k, exact, in LSBs of a QValue.
        static int64_t inputDeltaSum(const detail::AvgPoolSource&, const ValueType* outputDeltas, const std::size_t k)
        {
            const std::size_t channel = k % Channels;
            const std::size_t column = (k / Channels) % W;
            const std::size_t row = k / Channels / W;
            int64_t sum = 0;
            for (std::size_t kh = 0; kh < KH; ++kh)
            {
                std::size_t oh = 0;
                if (!detail::qTrainOutputOf(row + PadTop, kh, StrideH, OutputHeight, oh))
                {
                    continue;
                }

                std::size_t ih0 = 0;
                std::size_t ih1 = 0;
                detail::poolWindow(oh, StrideH, PadTop, KH, H, ih0, ih1);
                for (std::size_t kw = 0; kw < KW; ++kw)
                {
                    std::size_t ow = 0;
                    if (!detail::qTrainOutputOf(column + PadLeft, kw, StrideW, OutputWidth, ow))
                    {
                        continue;
                    }

                    std::size_t iw0 = 0;
                    std::size_t iw1 = 0;
                    detail::poolWindow(ow, StrideW, PadLeft, KW, W, iw0, iw1);
                    const std::size_t o = (oh * OutputWidth + ow) * Channels + channel;
                    const ValueType share = outputDeltas[o] / static_cast<int>((ih1 - ih0) * (iw1 - iw0));
                    sum += static_cast<int64_t>(share.getValue());
                }
            }

            return sum;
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
