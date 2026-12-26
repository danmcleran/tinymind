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
 * Transposed (fractionally strided) int8 2D convolution, the upsampling layer
 * of decoders and segmentation heads.
 *
 *   QConvTranspose2D<In, Accum, Out, H, W, C, KH, KW, StrideH, StrideW,
 *                    NumFilters, PadTop, PadLeft, OutputHeight, OutputWidth>
 *
 * NHWC input [H][W][C], OHWI weights [NumFilters][KH][KW][C] (TFLite's
 * TRANSPOSE_CONV layout), one Requantizer per filter, output
 * [OutputHeight][OutputWidth][NumFilters]. Input pixel (iy, ix) reaches
 * output pixel (iy * StrideH - PadTop + ky, ix * StrideW - PadLeft + kx)
 * through tap (ky, kx); taps that land outside the output are dropped, and
 * the output size is a parameter, as in TFLite (its output_shape operand) and
 * ONNX (pads, output_padding).
 *
 * TFLite Micro scatters every input pixel into an int32 scratch buffer of the
 * whole output; this layer gathers instead: each output sums, over the taps
 * whose source falls on an input pixel, one dot product of the C input
 * channels. The sums are the same int32 sums, so the results are TFLite
 * Micro's reference int8 TRANSPOSE_CONV bit for bit, with no scratch buffer.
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
        std::size_t PadLeft_,
        std::size_t OutputHeight_,
        std::size_t OutputWidth_>
    struct QConvTranspose2D
    {
        typedef InputStorage_ InputType;
        typedef int8_t WeightType;
        typedef AccumType_ AccumulatorType;
        typedef typename detail::LayerSum<InputStorage_, AccumType_>::type SumType;
        typedef OutputStorage_ OutputType;

        static constexpr std::size_t OutputHeight = OutputHeight_;
        static constexpr std::size_t OutputWidth  = OutputWidth_;
        static constexpr std::size_t OutputSize   = OutputHeight_ * OutputWidth_ * NumFilters_;
        static constexpr std::size_t InputSize    = H_ * W_ * InChannels_;
        static constexpr std::size_t WeightsPerFilter = KH_ * KW_ * InChannels_;
        static constexpr std::size_t TotalWeights = NumFilters_ * WeightsPerFilter;

        static_assert(StrideH_ > 0 && StrideW_ > 0, "Strides must be > 0.");
        static_assert(H_ > 0 && W_ > 0 && InChannels_ > 0 && NumFilters_ > 0, "Every dimension must be > 0.");
        static_assert(OutputHeight_ > 0 && OutputWidth_ > 0, "The output must have pixels.");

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
                static const detail::SumShape shape = {H_, W_, InChannels_, KH_, KW_, StrideH_, StrideW_, 1, 1, PadTop_, PadLeft_,
                                                       OutputHeight_, OutputWidth_, NumFilters_, 1, true, true,
                                                       Weights::tableBits, Weights::elementsPerTable, Weights::tableStride};
                detail::exactForward<typename Weights::ExactTag, InputType, AccumulatorType, OutputType>(
                    shape, input, output, layerWeights, layerBiases, zp, rqs);
                return;
            }

            for (std::size_t oy = 0; oy < OutputHeight_; ++oy)
            {
                for (std::size_t ox = 0; ox < OutputWidth_; ++ox)
                {
                    OutputType* const out = output + (oy * OutputWidth_ + ox) * NumFilters_;
                    for (std::size_t f = 0; f < NumFilters_; ++f)
                    {
                        SumType acc = (layerBiases != nullptr) ? layerBiases[f] : static_cast<SumType>(0);
                        for (std::size_t ky = 0; ky < KH_; ++ky)
                        {
                            // Source row: (oy + PadTop - ky) / StrideH, when it divides.
                            const std::size_t ty = oy + PadTop_;
                            if (ty < ky || (ty - ky) % StrideH_ != 0 || (ty - ky) / StrideH_ >= H_)
                            {
                                continue;
                            }
                            const std::size_t iy = (ty - ky) / StrideH_;
                            for (std::size_t kx = 0; kx < KW_; ++kx)
                            {
                                const std::size_t tx = ox + PadLeft_;
                                if (tx < kx || (tx - kx) % StrideW_ != 0 || (tx - kx) / StrideW_ >= W_)
                                {
                                    continue;
                                }
                                const std::size_t ix = (tx - kx) / StrideW_;
                                acc += simd::dotProductWithZeroPoint<InputType, WeightType, SumType>(
                                    input + (iy * W_ + ix) * InChannels_,
                                    layerWeights + ((f * KH_ + ky) * KW_ + kx) * InChannels_, InChannels_, zp);
                            }
                        }
                        out[f] = detail::RequantizerInRange::apply(rqs[f], detail::SumLimit<AccumulatorType>::of(acc));
                    }
                }
            }
        }
    };

} // namespace tinymind
