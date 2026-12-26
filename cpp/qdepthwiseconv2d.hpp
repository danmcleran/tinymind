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
#include "include/simd/simd_dispatch.hpp"
#include "qaffine.hpp"
#include "qexactsum.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Per-channel quantized depthwise 2D convolution (NHWC). VALID by default;
 * PadTop/PadBottom/PadLeft/PadRight pad the input with its zero point (SAME
 * padding, as TFLite does) without a separate QPad2D pass.
 *
 * Depthwise conv applies one KH*KW filter per channel and does NOT mix
 * channels. TFLite's int8 spec mandates per-channel weight scales here
 * because the dynamic range varies dramatically between channels in
 * trained MobileNet-style filters; collapsing to a single per-tensor
 * scale destroys accuracy.
 *
 * Per-channel means each channel carries its own (multiplier, shift,
 * output_zero_point, qmin, qmax) - exactly the Requantizer type from
 * qaffine.hpp - so the caller provides an array of Channels Requantizers
 * sized to the destination storage type. Calibration code in
 * qcalibration.hpp can build this array from per-channel weight scales
 * via buildRequantizer(input_scale, weight_scale[c], output_scale, ...).
 *
 * Tensor layout:
 *
 *   input    NHWC                  [H][W][Channels]
 *   weights  [Channels][KH][KW]    one filter per channel (with
 *                                   WeightStorage Int4Weights, the same
 *                                   tensor packed two per byte)
 *   biases   [Channels]            int32 with effective scale
 *                                   input_scale * weight_scale[c]
 *   output   NHWC                  [OutputHeight][OutputWidth][Channels]
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    namespace detail {

        template<bool Padded>
        struct DepthwisePadTag
        {
        };

        template<bool OneOutput>
        struct DepthwiseOneOutputTag
        {
        };

        template<bool Strided>
        struct DepthwiseStridedTag
        {
        };

        /*
         * Stack budget for the band of padded rows a padded depthwise layer
         * keeps for one channel (KH rows of W + PadLeft + PadRight elements).
         * Shared with qconv2d.hpp, whose bands span every input channel.
         */
#ifndef TINYMIND_CONV_PAD_BAND_MAX_BYTES
#define TINYMIND_CONV_PAD_BAND_MAX_BYTES 4096
#endif

        /**
         * The type a depthwise window is summed in. Normally the accumulator,
         * starting from the bias. For int16 inputs and int8 weights (16x8)
         * with an int64 accumulator, a window of up to 256 taps cannot leave
         * int32 (|x| <= 32768 and |w| <= 128, since the zero point is folded
         * into the bias, so each term is at most 2^22), so it is summed in
         * int32 and widened once: a 64-bit multiply per tap is a libgcc call
         * on Cortex-M0+ and twice the work on Cortex-M4. start() is the
         * window's initial value and finish() the accumulator it yields; for
         * the plain case they are the identity, so that code is unchanged.
         */
        template<typename Input, typename Weight, typename Accum, std::size_t Taps,
                 bool Narrow = (Taps <= 256)>
        struct DepthwiseWindow
        {
            typedef Accum type;
            static Accum start(Accum bias)
            {
                return bias;
            }
            static Accum finish(Accum, Accum window)
            {
                return window;
            }
        };

        template<bool>
        struct DepthwiseColumns4Tag
        {
        };

        // The four-channel Arm DSP form of the one-output depthwise path:
        // int8 inputs, weights and outputs with int32 sums, under the Arm DSP
        // backend.
        template<typename Input, typename Weight, typename Accum, typename Output>
        struct DepthwiseColumns4
        {
            static constexpr bool value = false;
        };

#if defined(TINYMIND_SIMD_INT8_DOT_ROWS4) && !defined(TINYMIND_SIMD_SCALAR_ONLY)
        template<>
        struct DepthwiseColumns4<int8_t, int8_t, int32_t, int8_t>
        {
            static constexpr bool value = true;
        };
#endif

        template<std::size_t Taps>
        struct DepthwiseWindow<int16_t, int8_t, int64_t, Taps, true>
        {
            typedef int32_t type;
            static int32_t start(int64_t)
            {
                return 0;
            }
            static int64_t finish(int64_t bias, int32_t window)
            {
                return bias + static_cast<int64_t>(window);
            }
        };

        template<bool Narrow>
        struct DepthwiseWideWindow
        {
            typedef int64_t type;
        };

        template<>
        struct DepthwiseWideWindow<true>
        {
            typedef int32_t type;
        };

        // int16 inputs with an int32 accumulator (16x8 with int32 biases): the
        // same int32 windows, or int64 ones past 256 taps, added to the bias
        // in int64 and then limited to int32 (see LayerSum in qaffine.hpp).
        template<typename Weight, std::size_t Taps, bool Narrow>
        struct DepthwiseWindow<int16_t, Weight, int32_t, Taps, Narrow>
        {
            typedef typename DepthwiseWideWindow<Narrow>::type type;
            static type start(int64_t)
            {
                return 0;
            }
            static int32_t finish(int64_t bias, type window)
            {
                return SumLimit<int32_t>::of(bias + static_cast<int64_t>(window));
            }
        };

        template<bool>
        struct DepthwiseLineTag
        {
        };

        /**
         * Whether a one-dimensional kernel, such as a filter along time, goes
         * through QDepthwiseConv2D's line path, from cycle counts on the
         * Cortex-M0+, M4 and M7 with 24 outputs per line. Padded and down
         * the rows it does at any length, since the row band looks up the
         * row of every tap: 40 to 55% of the cycles at 3 taps, 13 to 20% at
         * 43. The other paths are as fast for short kernels, up to about 12
         * taps down the rows and 8 along them, and for a few outputs. The
         * line path holds up to 2 * (Taps + 32) bytes of samples, so a
         * kernel too long for TINYMIND_CONV_PAD_BAND_MAX_BYTES keeps the
         * other paths.
         */
        template<std::size_t Taps, std::size_t Outputs, bool DownRows, bool Padded>
        struct DepthwiseUsesLines
        {
            static constexpr bool value =
                (2 * (Taps + 32) <= TINYMIND_CONV_PAD_BAND_MAX_BYTES) &&
                ((DownRows && Padded) ? (Outputs > 1)
                                      : ((Taps >= (DownRows ? 16 : 10)) && (Outputs >= 8)));
        };

        // Types the line path handles: int8 or int16 inputs, weights that
        // decode to int8, and windows summed in int32.
        template<typename Input, typename Weight, typename WindowSum>
        struct DepthwiseLineTypes
        {
            static constexpr bool value = false;
        };

        template<>
        struct DepthwiseLineTypes<int8_t, int8_t, int32_t>
        {
            static constexpr bool value = true;
        };

        template<>
        struct DepthwiseLineTypes<int16_t, int8_t, int32_t>
        {
            static constexpr bool value = true;
        };

    } // namespace detail

    template<
        typename InputStorage_,
        typename WeightStorage_,
        typename AccumType_,
        typename OutputStorage_,
        std::size_t H_,
        std::size_t W_,
        std::size_t Channels_,
        std::size_t KH_,
        std::size_t KW_,
        std::size_t StrideH_ = 1,
        std::size_t StrideW_ = 1,
        std::size_t PadTop_ = 0,
        std::size_t PadBottom_ = 0,
        std::size_t PadLeft_ = 0,
        std::size_t PadRight_ = 0>
    struct QDepthwiseConv2D
    {
        typedef InputStorage_ InputType;
        typedef WeightStorage_ WeightType;
        typedef AccumType_ AccumulatorType;
        typedef typename detail::LayerSum<InputStorage_, AccumType_>::type SumType;
        typedef OutputStorage_ OutputType;

        static constexpr std::size_t InputHeight  = H_;
        static constexpr std::size_t InputWidth   = W_;
        static constexpr std::size_t Channels     = Channels_;
        static constexpr std::size_t KernelHeight = KH_;
        static constexpr std::size_t KernelWidth  = KW_;
        static constexpr std::size_t StrideH      = StrideH_;
        static constexpr std::size_t StrideW      = StrideW_;
        static constexpr std::size_t PadTop       = PadTop_;
        static constexpr std::size_t PadBottom    = PadBottom_;
        static constexpr std::size_t PadLeft      = PadLeft_;
        static constexpr std::size_t PadRight     = PadRight_;

        static constexpr std::size_t OutputHeight = (H_ + PadTop_ + PadBottom_ - KH_) / StrideH_ + 1;
        static constexpr std::size_t OutputWidth  = (W_ + PadLeft_ + PadRight_ - KW_) / StrideW_ + 1;
        static constexpr std::size_t OutputSize   = OutputHeight * OutputWidth * Channels_;
        static constexpr std::size_t InputSize    = H_ * W_ * Channels_;
        static constexpr std::size_t WeightsPerChannel = KH_ * KW_;
        static constexpr std::size_t TotalWeights      = Channels_ * WeightsPerChannel;

        typedef detail::DepthwiseWindow<InputStorage_, WeightStorage_, AccumType_, KH_ * KW_> Window;
        typedef typename Window::type WindowType;
        // How the weights are held: int8 elements, or packed nibbles for
        // Int4Weights (QDepthwiseConv2DInt4 in qint4.hpp).
        typedef detail::WeightArray<WeightStorage_> WeightAccess;

        static_assert(H_ + PadTop_ + PadBottom_ >= KH_, "Padded input height must be >= kernel height.");
        static_assert(W_ + PadLeft_ + PadRight_ >= KW_, "Padded input width must be >= kernel width.");
        static_assert(StrideH_ > 0, "Vertical stride must be > 0.");
        static_assert(StrideW_ > 0, "Horizontal stride must be > 0.");
        static_assert(Channels_ > 0, "Channels must be > 0.");

        typename WeightAccess::pointer weights; // const WeightType*, or packed bytes for Int4Weights
        const AccumulatorType* biases;
        InputType input_zero_point;
        const Requantizer<AccumulatorType, OutputType>* requantizers; // [Channels]

        void forward(const InputType* input, OutputType* output) const
        {
            const AccumulatorType* const layerBiases = biases;
            if (detail::needsExactForward<detail::BiasRoom<InputType, WeightStorage_, AccumulatorType, WeightsPerChannel>, true>(
                    layerBiases, requantizers, Channels_))
            {
                typedef detail::WeightArray<WeightStorage_> Weights;
                static const detail::SumShape shape = {H_, W_, Channels_, KH_, KW_, StrideH_, StrideW_, 1, 1, PadTop_, PadLeft_,
                                                       OutputHeight, OutputWidth, Channels_, Channels_, true, false,
                                                       Weights::tableBits, Weights::elementsPerTable, Weights::tableStride};
                detail::exactForward<typename Weights::ExactTag, InputType, AccumulatorType, OutputType>(
                    shape, input, output, weights, layerBiases, input_zero_point, requantizers);
                return;
            }

            forwardShape(input, output, detail::DepthwiseLineTag<AlongHeight || AlongWidth>());
        }

    private:
        // Padded, at stride 1: each channel keeps a ring of KH padded rows of
        // its own plane, built once per row with the zero point in the border
        // (whose contribution w * (x - zp) is zero, as TFLite pads), and the
        // same tap loop runs over it. Strided layers read the input directly
        // (see forwardPadded). The zero point is folded into the bias, as
        // below, which the padding values satisfy: a border tap adds
        // w * zp, which the folded bias cancels exactly as for an interior x.
        static constexpr bool Padded = (PadTop_ | PadBottom_ | PadLeft_ | PadRight_) != 0;
        // On one output, subtracting the zero point from each input costs
        // less than a second pass over the weights to fold it into the bias.
        // Not for the int16 window, whose bound assumes the raw inputs.
        static constexpr bool FoldZeroPoint = sizeof(WindowType) == sizeof(SumType);

        // A one-dimensional kernel at stride 1 runs down the rows (KW == 1) or
        // along them (KH == 1), see DepthwiseUsesLines.
        static constexpr bool LineTypes = (StrideH_ == 1) && (StrideW_ == 1) &&
            detail::DepthwiseLineTypes<InputStorage_, typename WeightAccess::value_type, WindowType>::value;
        static constexpr bool AlongHeight = LineTypes && (KW_ == 1) && ((PadLeft_ | PadRight_) == 0) &&
                                            detail::DepthwiseUsesLines<KH_, OutputHeight, true, Padded>::value;
        static constexpr bool AlongWidth = LineTypes && (KH_ == 1) && ((PadTop_ | PadBottom_) == 0) &&
                                           detail::DepthwiseUsesLines<KW_, OutputWidth, false, Padded>::value;

        void forwardShape(const InputType* input, OutputType* output, detail::DepthwiseLineTag<false>) const
        {
            forwardImpl(input, output, detail::DepthwisePadTag<Padded>(),
                        detail::DepthwiseOneOutputTag<!Padded && (OutputHeight * OutputWidth == 1)>());
        }

        // Filters along one dimension. Each line of a channel's plane is
        // copied, a block at a time, into consecutive int16 values with the
        // zero point where the padding is, and simd::filterSums sums the
        // windows over it, four at once. The other paths look up every
        // tap's sample in a plane with the channels interleaved: the
        // 43-sample filter of examples/tflite_eegnet_int8 took 17.7 cycles a
        // tap that way on the Cortex-M4 and takes 2.5 this way. The same
        // int32 sums and the same requantizer, so bit-exact with them.
        void forwardShape(const InputType* input, OutputType* output, detail::DepthwiseLineTag<true>) const
        {
            constexpr std::size_t Taps = AlongHeight ? KH_ : KW_;
            constexpr std::size_t Samples = AlongHeight ? H_ : W_;
            constexpr std::size_t PadBefore = AlongHeight ? PadTop_ : PadLeft_;
            constexpr std::size_t Outputs = AlongHeight ? OutputHeight : OutputWidth;
            constexpr std::size_t Lines = AlongHeight ? W_ : H_;
            constexpr std::size_t Step = (AlongHeight ? W_ : 1) * Channels_;
            constexpr std::size_t LineStep = (AlongHeight ? 1 : W_) * Channels_;
            constexpr std::size_t OutputLineStep = (AlongHeight ? 1 : OutputWidth) * Channels_;
            // The kernel takes the taps in pairs, the last with a zero weight
            // when their number is odd, and the outputs in fours: the sums
            // past the last output are dropped.
            constexpr std::size_t EvenTaps = Taps + Taps % 2;
            constexpr std::size_t BlockMax = (Taps > 16) ? 32 : 16;
            constexpr std::size_t Block = (Outputs < BlockMax) ? (Outputs + 3) / 4 * 4 : BlockMax;
            constexpr std::size_t Kept = EvenTaps - 1;

            const typename WeightAccess::pointer layerWeights = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType inputZeroPoint = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            alignas(4) int16_t taps[EvenTaps];
            alignas(4) int16_t line[Kept + Block];
            int32_t sums[Block];
            taps[EvenTaps - 1] = 0;

            for (std::size_t c = 0; c < Channels_; ++c)
            {
                SumType weightSum = static_cast<SumType>(0);
                for (std::size_t k = 0; k < Taps; ++k)
                {
                    taps[k] = static_cast<int16_t>(WeightAccess::at(layerWeights, c * WeightsPerChannel + k));
                    weightSum += static_cast<SumType>(taps[k]);
                }
                const SumType bias = ((layerBiases != nullptr)
                    ? layerBiases[c]
                    : static_cast<SumType>(0)) -
                    static_cast<SumType>(inputZeroPoint) * weightSum;
                const Requantizer<AccumulatorType, OutputType> rq = rqs[c];
                typename detail::FastRequantizerFor<AccumulatorType, OutputType>::type fast = {};
                const bool useFast = fast.template initWindow<WeightType>(
                    rq, detail::SumLimit<AccumulatorType>::of(bias), WeightsPerChannel, static_cast<InputType>(0));

                for (std::size_t l = 0; l < Lines; ++l)
                {
                    const InputType* const in = input + l * LineStep + c;
                    OutputType* const out = output + l * OutputLineStep + c;
                    // line[i] is sample first + i of the padded line.
                    fillLine(line, in, 0, Kept, Samples, PadBefore, Step, inputZeroPoint);
                    for (std::size_t first = 0; first < Outputs; first += Block)
                    {
                        if (first != 0)
                        {
                            for (std::size_t i = 0; i < Kept; ++i)
                            {
                                line[i] = line[Block + i];
                            }
                        }
                        fillLine(line + Kept, in, first + Kept, Block, Samples, PadBefore, Step, inputZeroPoint);
                        const std::size_t count = (Outputs - first < Block) ? Outputs - first : Block;
                        simd::filterSums(line, taps, EvenTaps, (count + 3) / 4, Window::start(bias), sums);
                        if (useFast)
                        {
                            for (std::size_t i = 0; i < count; ++i)
                            {
                                out[(first + i) * Step] = fast.apply(Window::finish(bias, sums[i]));
                            }
                        }
                        else
                        {
                            for (std::size_t i = 0; i < count; ++i)
                            {
                                out[(first + i) * Step] = detail::RequantizerInRange::apply(rq, Window::finish(bias, sums[i]));
                            }
                        }
                    }
                }
            }
        }

        // Samples [from, from + count) of a padded line, widened to int16.
        static void fillLine(int16_t* dst, const InputType* in, std::size_t from, std::size_t count,
                             std::size_t samples, std::size_t padBefore, std::size_t step, InputType zeroPoint)
        {
            std::size_t i = 0;
            for (; (i < count) && (from + i < padBefore); ++i)
            {
                dst[i] = static_cast<int16_t>(zeroPoint);
            }
            if ((i < count) && (from + i < padBefore + samples))
            {
                const std::size_t left = padBefore + samples - from;
                const std::size_t end = (left < count) ? left : count;
                for (; i < end; ++i)
                {
                    dst[i] = static_cast<int16_t>(in[(from + i - padBefore) * step]);
                }
            }
            for (; i < count; ++i)
            {
                dst[i] = static_cast<int16_t>(zeroPoint);
            }
        }

        void forwardImpl(const InputType* input, OutputType* output, detail::DepthwisePadTag<true>,
                         detail::DepthwiseOneOutputTag<false>) const
        {
            forwardPadded(input, output, detail::DepthwiseStridedTag<(StrideH_ * StrideW_ > 1)>());
        }

        // Strided: read each window from the input itself, with the zero
        // point in place of the taps that fall in the padding (whose
        // contribution w * (x - zp) is zero, as TFLite pads). The row band
        // below copies every input row once per channel, which at stride 1 is
        // about one copy per output but at stride 2 about four: on the
        // Cortex-M7 the person detection model's four stride-2 depthwise
        // layers took 469,493, 262,054, 146,952 and 81,484 cycles through the
        // band and 341,914, 195,643, 106,702 and 66,759 this way. At stride 1
        // the band stays faster: most windows of a small plane touch its
        // border, and those go tap by tap here.
        void forwardPadded(const InputType* input, OutputType* output, detail::DepthwiseStridedTag<true>) const
        {
            const typename WeightAccess::pointer layerWeights = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType inputZeroPoint = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            // The output rows [RowLo, RowHi) and columns [ColLo, ColHi) whose
            // windows lie wholly inside the input.
            constexpr std::size_t RowHiAll = (PadTop_ + H_ >= KH_) ? (PadTop_ + H_ - KH_) / StrideH_ + 1 : 0;
            constexpr std::size_t RowHi = (RowHiAll < OutputHeight) ? RowHiAll : OutputHeight;
            constexpr std::size_t RowLoAll = (PadTop_ + StrideH_ - 1) / StrideH_;
            constexpr std::size_t RowLo = (RowLoAll < RowHi) ? RowLoAll : RowHi;
            constexpr std::size_t ColHiAll = (PadLeft_ + W_ >= KW_) ? (PadLeft_ + W_ - KW_) / StrideW_ + 1 : 0;
            constexpr std::size_t ColHi = (ColHiAll < OutputWidth) ? ColHiAll : OutputWidth;
            constexpr std::size_t ColLoAll = (PadLeft_ + StrideW_ - 1) / StrideW_;
            constexpr std::size_t ColLo = (ColLoAll < ColHi) ? ColLoAll : ColHi;

            for (std::size_t c = 0; c < Channels_; ++c)
            {
                WindowType taps[WeightsPerChannel];
                SumType weightSum = static_cast<SumType>(0);
                for (std::size_t k = 0; k < WeightsPerChannel; ++k)
                {
                    taps[k] = static_cast<WindowType>(WeightAccess::at(layerWeights, c * WeightsPerChannel + k));
                    weightSum += static_cast<SumType>(taps[k]);
                }
                const SumType bias = ((layerBiases != nullptr)
                    ? layerBiases[c]
                    : static_cast<SumType>(0)) -
                    static_cast<SumType>(inputZeroPoint) * weightSum;
                const Requantizer<AccumulatorType, OutputType> rq = rqs[c];
                typename detail::FastRequantizerFor<AccumulatorType, OutputType>::type fast;
                const bool useFast = fast.template initWindow<WeightType>(
                    rq, detail::SumLimit<AccumulatorType>::of(bias), WeightsPerChannel, static_cast<InputType>(0));

                for (std::size_t oh = 0; oh < OutputHeight; ++oh)
                {
                    OutputType* const rowOut = output + oh * OutputWidth * Channels_ + c;
                    const bool rowInside = (oh >= RowLo) && (oh < RowHi);
                    for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                    {
                        WindowType acc = Window::start(bias);
                        if (rowInside && (ow >= ColLo) && (ow < ColHi))
                        {
                            const InputType* const window = input +
                                ((oh * StrideH_ - PadTop_) * W_ + (ow * StrideW_ - PadLeft_)) * Channels_ + c;
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                            for (std::size_t kh = 0; kh < KH_; ++kh)
                            {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                                for (std::size_t kw = 0; kw < KW_; ++kw)
                                {
                                    acc += taps[kh * KW_ + kw] *
                                           static_cast<WindowType>(window[(kh * W_ + kw) * Channels_]);
                                }
                            }
                        }
                        else
                        {
                            acc = borderWindow(input, c, oh, ow, taps, acc, inputZeroPoint);
                        }
                        const AccumulatorType sum = Window::finish(bias, acc);
                        rowOut[ow * Channels_] = useFast ? fast.apply(sum) : detail::RequantizerInRange::apply(rq, sum);
                    }
                }
            }
        }

        // A window that reaches into the padding, tap by tap.
        WindowType borderWindow(const InputType* input, std::size_t c, std::size_t oh, std::size_t ow,
                                const WindowType* taps, WindowType acc, InputType zeroPoint) const
        {
            for (std::size_t kh = 0; kh < KH_; ++kh)
            {
                const std::size_t ih = oh * StrideH_ + kh;
                const bool rowInside = (ih >= PadTop_) && (ih < PadTop_ + H_);
                for (std::size_t kw = 0; kw < KW_; ++kw)
                {
                    const std::size_t iw = ow * StrideW_ + kw;
                    const bool inside = rowInside && (iw >= PadLeft_) && (iw < PadLeft_ + W_);
                    const InputType x = inside
                        ? input[((ih - PadTop_) * W_ + (iw - PadLeft_)) * Channels_ + c]
                        : zeroPoint;
                    acc += taps[kh * KW_ + kw] * static_cast<WindowType>(x);
                }
            }
            return acc;
        }

        void forwardPadded(const InputType* input, OutputType* output, detail::DepthwiseStridedTag<false>) const
        {
            constexpr std::size_t PaddedWidth = W_ + PadLeft_ + PadRight_;
            static_assert(KH_ * PaddedWidth * sizeof(InputType) <= TINYMIND_CONV_PAD_BAND_MAX_BYTES,
                          "The padded-row band of this depthwise layer exceeds TINYMIND_CONV_PAD_BAND_MAX_BYTES: "
                          "raise the limit, or pad with QPad2D and use an unpadded layer.");

            const typename WeightAccess::pointer layerWeights = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType inputZeroPoint = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            InputType band[KH_ * PaddedWidth];
            for (std::size_t c = 0; c < Channels_; ++c)
            {
                WindowType taps[WeightsPerChannel];
                SumType weightSum = static_cast<SumType>(0);
                for (std::size_t k = 0; k < WeightsPerChannel; ++k)
                {
                    taps[k] = static_cast<WindowType>(WeightAccess::at(layerWeights, c * WeightsPerChannel + k));
                    weightSum += static_cast<SumType>(taps[k]);
                }
                const SumType bias = ((layerBiases != nullptr)
                    ? layerBiases[c]
                    : static_cast<SumType>(0)) -
                    static_cast<SumType>(inputZeroPoint) * weightSum;
                const Requantizer<AccumulatorType, OutputType> rq = rqs[c];
                // The zero point is in the bias, so the window's products are
                // of x by w, and their bound is that of a zero point of 0.
                typename detail::FastRequantizerFor<AccumulatorType, OutputType>::type fast;
                const bool useFast = fast.template initWindow<WeightType>(
                    rq, detail::SumLimit<AccumulatorType>::of(bias), WeightsPerChannel, static_cast<InputType>(0));

                std::size_t next = 0; // the next padded row to build
                for (std::size_t oh = 0; oh < OutputHeight; ++oh)
                {
                    const std::size_t top = oh * StrideH_;
                    if (next < top)
                    {
                        next = top;
                    }
                    for (; next < top + KH_; ++next)
                    {
                        InputType* const dst = band + (next % KH_) * PaddedWidth;
                        if ((next < PadTop_) || (next >= PadTop_ + H_))
                        {
                            for (std::size_t i = 0; i < PaddedWidth; ++i)
                            {
                                dst[i] = inputZeroPoint;
                            }
                            continue;
                        }
                        const InputType* const src = input + (next - PadTop_) * W_ * Channels_ + c;
                        for (std::size_t i = 0; i < PadLeft_; ++i)
                        {
                            dst[i] = inputZeroPoint;
                        }
                        for (std::size_t w = 0; w < W_; ++w)
                        {
                            dst[PadLeft_ + w] = src[w * Channels_];
                        }
                        for (std::size_t i = 0; i < PadRight_; ++i)
                        {
                            dst[PadLeft_ + W_ + i] = inputZeroPoint;
                        }
                    }

                    const InputType* rows[KH_];
                    for (std::size_t kh = 0; kh < KH_; ++kh)
                    {
                        rows[kh] = band + ((top + kh) % KH_) * PaddedWidth;
                    }
                    OutputType* const rowOut = output + oh * OutputWidth * Channels_ + c;
                    for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                    {
                        WindowType acc = Window::start(bias);
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                        for (std::size_t kh = 0; kh < KH_; ++kh)
                        {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                            for (std::size_t kw = 0; kw < KW_; ++kw)
                            {
                                acc += taps[kh * KW_ + kw] *
                                       static_cast<WindowType>(rows[kh][ow * StrideW_ + kw]);
                            }
                        }
                        const AccumulatorType sum = Window::finish(bias, acc);
                        rowOut[ow * Channels_] = useFast ? fast.apply(sum) : detail::RequantizerInRange::apply(rq, sum);
                    }
                }
            }
        }

        void forwardImpl(const InputType* input, OutputType* output, detail::DepthwisePadTag<false>,
                         detail::DepthwiseOneOutputTag<false>) const
        {
            // Snapshot the fields into locals. Every output store is an int8_t write,
            // which may alias *this, so member reads inside the loops would be
            // reloaded -- and the requantizer's shift re-decoded -- once per output.
            const typename WeightAccess::pointer layerWeights = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType inputZeroPoint = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            // Channel-outer: one channel's kernel taps and requantizer stay in
            // locals while it sweeps every output pixel. The input zero point
            // is folded into the bias once per channel, since
            //   sum(w * (x - zp)) == sum(w * x) - zp * sum(w),
            // so the tap loop is a plain multiply-accumulate. Integer-exact,
            // so bit-exact with the per-pixel, per-tap form.
            for (std::size_t c = 0; c < Channels_; ++c)
            {
                WindowType taps[WeightsPerChannel];
                SumType weightSum = static_cast<SumType>(0);
                for (std::size_t k = 0; k < WeightsPerChannel; ++k)
                {
                    taps[k] = static_cast<WindowType>(WeightAccess::at(layerWeights, c * WeightsPerChannel + k));
                    weightSum += static_cast<SumType>(taps[k]);
                }

                const SumType bias = ((layerBiases != nullptr)
                    ? layerBiases[c]
                    : static_cast<SumType>(0)) -
                    static_cast<SumType>(inputZeroPoint) * weightSum;
                const Requantizer<AccumulatorType, OutputType> rq = rqs[c];

                // The pixel loop is written out twice, once with the
                // requantizer's FastRequantizer form and once with the
                // Requantizer itself, chosen per channel.
                typename detail::FastRequantizerFor<AccumulatorType, OutputType>::type fast;
                if (fast.template initWindow<WeightType>(
                        rq, detail::SumLimit<AccumulatorType>::of(bias), WeightsPerChannel, static_cast<InputType>(0)))
                {
                    for (std::size_t oh = 0; oh < OutputHeight; ++oh)
                    {
                        for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                        {
                            const InputType* const window =
                                input + ((oh * StrideH_) * W_ + ow * StrideW_) * Channels_ + c;

                            WindowType acc = Window::start(bias);
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 16
#endif
                            // Up to 16 kernel rows unrolled in full. At 8, GCC
                            // kept a 10-row kernel's loop rolled in some -O3
                            // builds of the MLPerf Tiny streaming wake word
                            // model, and that layer took 227k cycles on the
                            // F411 instead of 123k.
                            for (std::size_t kh = 0; kh < KH_; ++kh)
                            {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                                for (std::size_t kw = 0; kw < KW_; ++kw)
                                {
                                    acc += taps[kh * KW_ + kw] *
                                           static_cast<WindowType>(
                                               window[(kh * W_ + kw) * Channels_]);
                                }
                            }

                            output[(oh * OutputWidth + ow) * Channels_ + c] = fast.apply(Window::finish(bias, acc));
                        }
                    }
                }
                else
                {
                    for (std::size_t oh = 0; oh < OutputHeight; ++oh)
                    {
                        for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                        {
                            const InputType* const window =
                                input + ((oh * StrideH_) * W_ + ow * StrideW_) * Channels_ + c;

                            WindowType acc = Window::start(bias);
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 16
#endif
                            for (std::size_t kh = 0; kh < KH_; ++kh)
                            {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                                for (std::size_t kw = 0; kw < KW_; ++kw)
                                {
                                    acc += taps[kh * KW_ + kw] *
                                           static_cast<WindowType>(
                                               window[(kh * W_ + kw) * Channels_]);
                                }
                            }

                            output[(oh * OutputWidth + ow) * Channels_ + c] = detail::RequantizerInRange::apply(rq, Window::finish(bias, acc));
                        }
                    }
                }
            }
        }

        std::size_t oneOutputColumns4(const InputType*, OutputType*, typename WeightAccess::pointer,
                                      const AccumulatorType*, InputType,
                                      const Requantizer<AccumulatorType, OutputType>*,
                                      detail::DepthwiseColumns4Tag<false>) const
        {
            return 0;
        }

#if defined(TINYMIND_SIMD_INT8_DOT_ROWS4) && !defined(TINYMIND_SIMD_SCALAR_ONLY)
        // Four channels at a time on the Arm DSP extension: one word load
        // brings a tap's input for all four, SXTAB16 widens it with the zero
        // point subtracted (channels c, c+2 and c+1, c+3), and SMLABB/SMLATB
        // multiply each lane by its channel's weight. The same int32 sums as
        // the scalar loop, so bit-exact with it. The tap loop stays rolled:
        // unrolled, GCC hoists the taps' loads ahead of the multiplies and
        // spills them, and the 15-tap layer of the MLPerf Tiny streaming
        // wake word model took 15.8k cycles on the F411 at -O3 against 13.9k
        // rolled.
        std::size_t oneOutputColumns4(const int8_t* input, int8_t* output, const int8_t* layerWeights,
                                      const int32_t* layerBiases, int8_t inputZeroPoint,
                                      const Requantizer<int32_t, int8_t>* rqs,
                                      detail::DepthwiseColumns4Tag<true>) const
        {
            const uint32_t nzp16 = static_cast<uint16_t>(static_cast<int16_t>(-static_cast<int16_t>(inputZeroPoint)));
            const int16x2_t negZpPair = static_cast<int16x2_t>(nzp16 | (nzp16 << 16));
            constexpr std::size_t Blocked = Channels_ - Channels_ % 4;
            for (std::size_t c = 0; c < Blocked; c += 4)
            {
                int32_t a0 = (layerBiases != nullptr) ? layerBiases[c] : 0;
                int32_t a1 = (layerBiases != nullptr) ? layerBiases[c + 1] : 0;
                int32_t a2 = (layerBiases != nullptr) ? layerBiases[c + 2] : 0;
                int32_t a3 = (layerBiases != nullptr) ? layerBiases[c + 3] : 0;
                const int8_t* const w = layerWeights + c * WeightsPerChannel;
                const int8_t* const x = input + c;
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 1
#endif
                for (std::size_t kh = 0; kh < KH_; ++kh)
                {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 1
#endif
                    for (std::size_t kw = 0; kw < KW_; ++kw)
                    {
                        const std::size_t t = kh * KW_ + kw;
                        const int8x4_t xv = simd::arm_dsp::load4(x + (kh * W_ + kw) * Channels_);
                        const int16x2_t xe = __sxtab16(negZpPair, xv);
                        const int16x2_t xo = simd::arm_dsp::sxtab16Ror8(negZpPair, xv);
                        a0 = __smlabb(xe, static_cast<int32_t>(w[t]), a0);
                        a1 = __smlabb(xo, static_cast<int32_t>(w[WeightsPerChannel + t]), a1);
                        a2 = __smlatb(xe, static_cast<int32_t>(w[2 * WeightsPerChannel + t]), a2);
                        a3 = __smlatb(xo, static_cast<int32_t>(w[3 * WeightsPerChannel + t]), a3);
                    }
                }
                // One requantizer call in a rolled loop rather than four
                // inlined: on the F411 at -O3, the four inlined copies in
                // each layer made the streaming wake word model's step()
                // 1.8% faster but 3.8 KB larger.
                const int32_t acc[4] = {a0, a1, a2, a3};
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 1
#endif
                for (std::size_t k = 0; k < 4; ++k)
                {
                    output[c + k] = detail::RequantizerInRange::apply(rqs[c + k], acc[k]);
                }
            }
            return Blocked;
        }
#endif

        // Unpadded with one output pixel per channel (a window as large as the
        // input, as in a streaming model's step()).
        void forwardImpl(const InputType* input, OutputType* output, detail::DepthwisePadTag<false>,
                         detail::DepthwiseOneOutputTag<true>) const
        {
            const typename WeightAccess::pointer layerWeights = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType inputZeroPoint = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            // One output pixel per channel (a window as large as the
            // input, as in a streaming model's step()): copying the taps
            // and preparing the FastRequantizer cost more per channel
            // than they save on a single output, so each channel is one
            // window sum and one Requantizer::apply, with the zero point
            // folded into the bias as in the general loop. The same sums and the same
            // requantizer, so bit-exact with the general loop.
            std::size_t c = oneOutputColumns4(input, output, layerWeights, layerBiases, inputZeroPoint, rqs,
                detail::DepthwiseColumns4Tag<detail::DepthwiseColumns4<InputType, WeightStorage_,
                                                                       AccumulatorType, OutputType>::value>());
            for (; c < Channels_; ++c)
            {
                SumType weightSum = static_cast<SumType>(0);
                if (!FoldZeroPoint)
                {
                    for (std::size_t k = 0; k < WeightsPerChannel; ++k)
                    {
                        weightSum += static_cast<SumType>(
                            WeightAccess::at(layerWeights, c * WeightsPerChannel + k));
                    }
                }
                const SumType bias = ((layerBiases != nullptr)
                    ? layerBiases[c]
                    : static_cast<SumType>(0)) -
                    static_cast<SumType>(inputZeroPoint) * weightSum;
                const WindowType zp = FoldZeroPoint ? static_cast<WindowType>(inputZeroPoint)
                                                    : static_cast<WindowType>(0);

                WindowType acc = Window::start(bias);
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 16
#endif
                for (std::size_t kh = 0; kh < KH_; ++kh)
                {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                    for (std::size_t kw = 0; kw < KW_; ++kw)
                    {
                        acc += static_cast<WindowType>(
                                   WeightAccess::at(layerWeights, c * WeightsPerChannel + kh * KW_ + kw)) *
                               (static_cast<WindowType>(input[(kh * W_ + kw) * Channels_ + c]) - zp);
                    }
                }
                output[c] = detail::RequantizerInRange::apply(rqs[c], Window::finish(bias, acc));
            }
        }
    };

} // namespace tinymind
