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
 * A general int8 2D convolution: dilation and groups, the cases the fast
 * convolution layers (qconv2d.hpp, qdepthwiseconv2d.hpp) leave out.
 *
 *   QConv2DGeneral<In, Accum, Out, H, W, C, KH, KW, StrideH, StrideW,
 *                  NumFilters, PadTop, PadBottom, PadLeft, PadRight,
 *                  DilationH, DilationW, Groups>
 *
 * NHWC input, OHWI weights [NumFilters][KH][KW][C / Groups], one
 * Requantizer per filter, zero point padding. Filter f belongs to group
 * f / (NumFilters / Groups) and reads that group's C / Groups input channels.
 * Groups = 1 with dilation is a dilated convolution; Groups = C with
 * NumFilters = M * C is a depthwise convolution with depth multiplier M
 * (output channel c * M + m from input channel c); anything between is a
 * grouped convolution. Its results are TFLite Micro's reference int8
 * CONV_2D (which takes groups and dilation natively), bit for bit: a tap in
 * the padding contributes nothing, as the zero point would, and each output
 * is requantizer.apply(bias + sum of (x - zp) * w).
 *
 * Each output sums one dot product of C / Groups contiguous channels per
 * kernel tap (simd::dotProductWithZeroPoint), so it has none of the fast
 * layers' blocking: use it for what they cannot run.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    template<
        typename InputStorage_,
        typename AccumType_,
        typename OutputStorage_,
        std::size_t H_,
        std::size_t W_,
        std::size_t InChannels_,
        std::size_t KH_,
        std::size_t KW_,
        std::size_t StrideH_,
        std::size_t StrideW_,
        std::size_t NumFilters_,
        std::size_t PadTop_,
        std::size_t PadBottom_,
        std::size_t PadLeft_,
        std::size_t PadRight_,
        std::size_t DilationH_ = 1,
        std::size_t DilationW_ = 1,
        std::size_t Groups_ = 1>
    struct QConv2DGeneral
    {
        typedef InputStorage_ InputType;
        typedef int8_t WeightType;
        typedef AccumType_ AccumulatorType;
        typedef typename detail::LayerSum<InputStorage_, AccumType_>::type SumType;
        typedef OutputStorage_ OutputType;

        static constexpr std::size_t GroupChannels = InChannels_ / Groups_;
        static constexpr std::size_t FiltersPerGroup = NumFilters_ / Groups_;
        static constexpr std::size_t ExtentH = DilationH_ * (KH_ - 1) + 1;
        static constexpr std::size_t ExtentW = DilationW_ * (KW_ - 1) + 1;
        static constexpr std::size_t OutputHeight = (H_ + PadTop_ + PadBottom_ - ExtentH) / StrideH_ + 1;
        static constexpr std::size_t OutputWidth  = (W_ + PadLeft_ + PadRight_ - ExtentW) / StrideW_ + 1;
        static constexpr std::size_t OutputSize   = OutputHeight * OutputWidth * NumFilters_;
        static constexpr std::size_t InputSize    = H_ * W_ * InChannels_;
        static constexpr std::size_t WeightsPerFilter = KH_ * KW_ * GroupChannels;
        static constexpr std::size_t TotalWeights = NumFilters_ * WeightsPerFilter;

        static_assert(Groups_ > 0 && InChannels_ % Groups_ == 0 && NumFilters_ % Groups_ == 0,
                      "Groups must divide the input channels and the filters.");
        static_assert(StrideH_ > 0 && StrideW_ > 0 && DilationH_ > 0 && DilationW_ > 0,
                      "Strides and dilations must be > 0.");
        static_assert(H_ + PadTop_ + PadBottom_ >= ExtentH && W_ + PadLeft_ + PadRight_ >= ExtentW,
                      "The dilated kernel must fit the padded input.");

        const WeightType* weights;
        const AccumulatorType* biases;
        InputType input_zero_point;
        const Requantizer<AccumulatorType, OutputType>* requantizers; // [NumFilters]

        void forward(const InputType* input, OutputType* output) const
        {
            // Locals, as in QConv2DPerChannel: an int8 store may alias *this.
            const WeightType* const layerWeights = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType zp = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            if (detail::needsExactForward<detail::BiasRoom<InputType, WeightType, AccumulatorType, WeightsPerFilter>, true>(
                    layerBiases, rqs, NumFilters_))
            {
                typedef detail::WeightArray<WeightType> Weights;
                static const detail::SumShape shape = {H_, W_, InChannels_, KH_, KW_, StrideH_, StrideW_, DilationH_, DilationW_, PadTop_, PadLeft_,
                                                       OutputHeight, OutputWidth, NumFilters_, Groups_, true, false,
                                                       Weights::tableBits, Weights::elementsPerTable, Weights::tableStride};
                detail::exactForward<typename Weights::ExactTag, InputType, AccumulatorType, OutputType>(
                    shape, input, output, layerWeights, layerBiases, zp, rqs);
                return;
            }

            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    OutputType* const out = output + (oh * OutputWidth + ow) * NumFilters_;
                    for (std::size_t f = 0; f < NumFilters_; ++f)
                    {
                        const std::size_t channel0 = (f / FiltersPerGroup) * GroupChannels;
                        const WeightType* const filter = layerWeights + f * WeightsPerFilter;
                        SumType acc = (layerBiases != nullptr) ? layerBiases[f] : static_cast<SumType>(0);
                        for (std::size_t kh = 0; kh < KH_; ++kh)
                        {
                            // Padded coordinates: an input row exists from PadTop on.
                            const std::size_t py = oh * StrideH_ + kh * DilationH_;
                            if (py < PadTop_ || py >= PadTop_ + H_)
                            {
                                continue;
                            }
                            const std::size_t iy = py - PadTop_;
                            for (std::size_t kw = 0; kw < KW_; ++kw)
                            {
                                const std::size_t px = ow * StrideW_ + kw * DilationW_;
                                if (px < PadLeft_ || px >= PadLeft_ + W_)
                                {
                                    continue;
                                }
                                const std::size_t ix = px - PadLeft_;
                                acc += simd::dotProductWithZeroPoint<InputType, WeightType, SumType>(
                                    input + (iy * W_ + ix) * InChannels_ + channel0,
                                    filter + (kh * KW_ + kw) * GroupChannels, GroupChannels, zp);
                            }
                        }
                        out[f] = detail::RequantizerInRange::apply(rqs[f], detail::SumLimit<AccumulatorType>::of(acc));
                    }
                }
            }
        }
    };

} // namespace tinymind
