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
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"
#include "qoverlap.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Depthwise and pointwise layers that work through bands of output rows.
 *
 * QDepthwiseConv2D sweeps one channel over every output pixel before the
 * next channel, and the pointwise layers sweep one or two filters over every
 * pixel before the next ones, so both read their whole input again and
 * again until they finish, and their output can share no bytes with it.
 * QBanded<Layer, BandRows> runs the same layer one band of BandRows output
 * rows at a time: each band is the same kernel, instantiated over the input
 * rows that band reads (with the layer's top padding on the first band and
 * its bottom padding on the last), so the band finishes before the next one
 * starts. The outputs are the same, bit for bit, and the layer's output may
 * then overlap its input like a convolution's (QOverlap, qoverlap.hpp).
 *
 * The price is speed and flash. Every band repeats the per-channel or
 * per-filter set-up (the depthwise taps and folded bias, the fast
 * requantizers), and a depthwise layer whose first or last bands differ in
 * shape from the rest carries a copy of its kernel for each of them. The
 * code generator uses these forms only when asked (overlap="all").
 *
 * The struct holds the layer as its first member, so a constexpr
 * QBanded<Layer, B> is initialized with the same braces as the Layer.
 */

namespace tinymind
{
    template<typename Layer, std::size_t BandRows_>
    struct QBanded;

    namespace detail
    {
        template<bool>
        struct BandTag
        {
        };

        // The geometry of band b of a layer with BandRows output rows per
        // band, in input rows without padding. A band reads input rows
        // [start(b), start(b) + rows(b)), with padTop(b) and padBottom(b)
        // rows of padding around them, and writes output rows
        // [b * BandRows, min(OH, (b + 1) * BandRows)).
        template<std::size_t H_, std::size_t OH_, std::size_t KH_, std::size_t SH_, std::size_t PT_,
                 std::size_t BandRows_>
        struct RowBands
        {
            static constexpr std::size_t Count = (OH_ + BandRows_ - 1) / BandRows_;

            static constexpr std::size_t lastOutput(std::size_t b)
            {
                return (((b + 1) * BandRows_ < OH_) ? (b + 1) * BandRows_ : OH_) - 1;
            }

            // One past the last input row the band reads, counting padding
            // rows past the bottom (so it may exceed H_).
            static constexpr std::size_t end(std::size_t b)
            {
                return lastOutput(b) * SH_ + KH_ - PT_;
            }

            static constexpr std::size_t start(std::size_t b)
            {
                return (b * BandRows_ * SH_ > PT_) ? b * BandRows_ * SH_ - PT_ : 0;
            }

            static constexpr std::size_t padTop(std::size_t b)
            {
                return (b * BandRows_ * SH_ < PT_) ? PT_ - b * BandRows_ * SH_ : 0;
            }

            static constexpr std::size_t padBottom(std::size_t b)
            {
                return (end(b) > H_) ? end(b) - H_ : 0;
            }

            static constexpr std::size_t rows(std::size_t b)
            {
                return ((end(b) < H_) ? end(b) : H_) - start(b);
            }

            // A band of the common shape: full, unpadded top and bottom.
            static constexpr bool uniform(std::size_t b)
            {
                return (padTop(b) == 0) && (padBottom(b) == 0) && ((b + 1) * BandRows_ <= OH_);
            }

            // The uniform bands are [FirstUniform, EndUniform); outside
            // them, each band gets a kernel of its own shape.
            static constexpr std::size_t firstUniform()
            {
                std::size_t b = 0;
                while ((b < Count) && !uniform(b))
                {
                    ++b;
                }
                return b;
            }

            static constexpr std::size_t endUniform()
            {
                std::size_t b = firstUniform();
                while ((b < Count) && uniform(b))
                {
                    ++b;
                }
                return b;
            }

            static constexpr std::size_t UniformRows = (BandRows_ - 1) * SH_ + KH_;
        };

        template<typename Layer, typename Bands, std::size_t B, std::size_t End>
        struct DepthwiseBandRun;

        // Band B of a depthwise layer, as an unbanded layer of its own shape.
        template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_,
                 std::size_t C_, std::size_t KH_, std::size_t KW_, std::size_t SH_, std::size_t SW_,
                 std::size_t PT_, std::size_t PB_, std::size_t PL_, std::size_t PR_, typename Bands,
                 std::size_t B, std::size_t End>
        struct DepthwiseBandRun<QDepthwiseConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_>,
                                Bands, B, End>
        {
            typedef QDepthwiseConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_> Layer;
            typedef QDepthwiseConv2D<I, Wt, A, O, Bands::rows(B), W_, C_, KH_, KW_, SH_, SW_, Bands::padTop(B),
                                     Bands::padBottom(B), PL_, PR_> Band;

            static void run(const Layer& layer, const I* input, O* output, std::size_t bandRows)
            {
                const Band band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizers};
                band.forward(input + Bands::start(B) * W_ * C_, output + B * bandRows * Layer::OutputWidth * C_);
                next(layer, input, output, bandRows, BandTag<(B + 1 < End)>());
            }

        private:
            static void next(const Layer& layer, const I* input, O* output, std::size_t bandRows, BandTag<true>)
            {
                DepthwiseBandRun<Layer, Bands, B + 1, End>::run(layer, input, output, bandRows);
            }

            static void next(const Layer&, const I*, O*, std::size_t, BandTag<false>)
            {
            }
        };

        // Bands [B, End) of a depthwise layer, nothing when the range is empty.
        template<typename Layer, typename Bands, std::size_t B, std::size_t End>
        inline void runDepthwiseBands(const Layer& layer, const typename Layer::InputType* input,
                                      typename Layer::OutputType* output, std::size_t bandRows, BandTag<true>)
        {
            DepthwiseBandRun<Layer, Bands, B, End>::run(layer, input, output, bandRows);
        }

        template<typename Layer, typename Bands, std::size_t B, std::size_t End>
        inline void runDepthwiseBands(const Layer&, const typename Layer::InputType*,
                                      typename Layer::OutputType*, std::size_t, BandTag<false>)
        {
        }
    } // namespace detail

    /** A depthwise layer run one band of BandRows_ output rows at a time. */
    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t KH_, std::size_t KW_, std::size_t SH_, std::size_t SW_, std::size_t PT_, std::size_t PB_,
             std::size_t PL_, std::size_t PR_, std::size_t BandRows_>
    struct QBanded<QDepthwiseConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_>, BandRows_>
    {
        typedef QDepthwiseConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_> Layer;
        typedef typename Layer::InputType InputType;
        typedef typename Layer::OutputType OutputType;

        static constexpr std::size_t BandRows     = BandRows_;
        static constexpr std::size_t InputHeight  = Layer::InputHeight;
        static constexpr std::size_t OutputHeight = Layer::OutputHeight;
        static constexpr std::size_t OutputWidth  = Layer::OutputWidth;
        static constexpr std::size_t InputSize    = Layer::InputSize;
        static constexpr std::size_t OutputSize   = Layer::OutputSize;

        static_assert(BandRows_ > 0 && BandRows_ < Layer::OutputHeight,
                      "A band must hold at least one output row and fewer than the layer's.");

        typedef detail::RowBands<H_, Layer::OutputHeight, KH_, SH_, PT_, BandRows_> Bands;

        Layer layer;

        void forward(const InputType* input, OutputType* output) const
        {
            constexpr std::size_t First = Bands::firstUniform();
            constexpr std::size_t End = Bands::endUniform();
            constexpr std::size_t Count = Bands::Count;

            detail::runDepthwiseBands<Layer, Bands, 0, First>(layer, input, output, BandRows_,
                                                              detail::BandTag<(First > 0)>());
            runUniform(input, output, detail::BandTag<(End > First)>());
            detail::runDepthwiseBands<Layer, Bands, End, Count>(layer, input, output, BandRows_,
                                                                detail::BandTag<(Count > End)>());
        }

    private:
        void runUniform(const InputType* input, OutputType* output, detail::BandTag<true>) const
        {
            typedef QDepthwiseConv2D<I, Wt, A, O, Bands::UniformRows, W_, C_, KH_, KW_, SH_, SW_, 0, 0, PL_, PR_>
                Band;
            const Band band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizers};
            constexpr std::size_t First = Bands::firstUniform();
            constexpr std::size_t End = Bands::endUniform();
            for (std::size_t b = First; b < End; ++b)
            {
                band.forward(input + Bands::start(b) * W_ * C_, output + b * BandRows_ * OutputWidth * C_);
            }
        }

        void runUniform(const InputType*, OutputType*, detail::BandTag<false>) const
        {
        }
    };

    /** A per-tensor pointwise layer run one band of BandRows_ rows at a time. */
    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t F_, std::size_t BandRows_>
    struct QBanded<QPointwiseConv2D<I, Wt, A, O, H_, W_, C_, F_>, BandRows_>
    {
        typedef QPointwiseConv2D<I, Wt, A, O, H_, W_, C_, F_> Layer;
        typedef typename Layer::InputType InputType;
        typedef typename Layer::OutputType OutputType;

        static constexpr std::size_t BandRows     = BandRows_;
        static constexpr std::size_t InputHeight  = Layer::InputHeight;
        static constexpr std::size_t OutputHeight = Layer::OutputHeight;
        static constexpr std::size_t OutputWidth  = Layer::OutputWidth;
        static constexpr std::size_t InputSize    = Layer::InputSize;
        static constexpr std::size_t OutputSize   = Layer::OutputSize;

        static_assert(BandRows_ > 0 && BandRows_ < H_,
                      "A band must hold at least one row and fewer than the layer's.");

        Layer layer;

        void forward(const InputType* input, OutputType* output) const
        {
            typedef QPointwiseConv2D<I, Wt, A, O, BandRows_, W_, C_, F_> Band;
            const Band band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizer};
            constexpr std::size_t Full = H_ / BandRows_;
            for (std::size_t b = 0; b < Full; ++b)
            {
                band.forward(input + b * BandRows_ * W_ * C_, output + b * BandRows_ * W_ * F_);
            }
            tail(input + Full * BandRows_ * W_ * C_, output + Full * BandRows_ * W_ * F_,
                 detail::BandTag<(H_ % BandRows_ != 0)>());
        }

    private:
        void tail(const InputType* input, OutputType* output, detail::BandTag<true>) const
        {
            typedef QPointwiseConv2D<I, Wt, A, O, H_ % BandRows_, W_, C_, F_> Band;
            const Band band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizer};
            band.forward(input, output);
        }

        void tail(const InputType*, OutputType*, detail::BandTag<false>) const
        {
        }
    };

    /** A per-channel pointwise layer run one band of BandRows_ rows at a time. */
    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t F_, std::size_t BandRows_>
    struct QBanded<QPointwiseConv2DPerChannel<I, Wt, A, O, H_, W_, C_, F_>, BandRows_>
    {
        typedef QPointwiseConv2DPerChannel<I, Wt, A, O, H_, W_, C_, F_> Layer;
        typedef typename Layer::InputType InputType;
        typedef typename Layer::OutputType OutputType;

        static constexpr std::size_t BandRows     = BandRows_;
        static constexpr std::size_t InputHeight  = Layer::InputHeight;
        static constexpr std::size_t OutputHeight = Layer::OutputHeight;
        static constexpr std::size_t OutputWidth  = Layer::OutputWidth;
        static constexpr std::size_t InputSize    = Layer::InputSize;
        static constexpr std::size_t OutputSize   = Layer::OutputSize;

        static_assert(BandRows_ > 0 && BandRows_ < H_,
                      "A band must hold at least one row and fewer than the layer's.");

        Layer layer;

        void forward(const InputType* input, OutputType* output) const
        {
            typedef QPointwiseConv2DPerChannel<I, Wt, A, O, BandRows_, W_, C_, F_> Band;
            const Band band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizers};
            constexpr std::size_t Full = H_ / BandRows_;
            for (std::size_t b = 0; b < Full; ++b)
            {
                band.forward(input + b * BandRows_ * W_ * C_, output + b * BandRows_ * W_ * F_);
            }
            tail(input + Full * BandRows_ * W_ * C_, output + Full * BandRows_ * W_ * F_,
                 detail::BandTag<(H_ % BandRows_ != 0)>());
        }

    private:
        void tail(const InputType* input, OutputType* output, detail::BandTag<true>) const
        {
            typedef QPointwiseConv2DPerChannel<I, Wt, A, O, H_ % BandRows_, W_, C_, F_> Band;
            const Band band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizers};
            band.forward(input, output);
        }

        void tail(const InputType*, OutputType*, detail::BandTag<false>) const
        {
        }
    };

    // A banded layer finishes each band before starting the next, and band r
    // reads no input row before the first one it needs.
    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t KH_, std::size_t KW_, std::size_t SH_, std::size_t SW_, std::size_t PT_, std::size_t PB_,
             std::size_t PL_, std::size_t PR_, std::size_t BandRows_>
    struct QOverlap<QBanded<QDepthwiseConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_>,
                            BandRows_> >
    {
        typedef QDepthwiseConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_> Layer;

        static constexpr bool supported()
        {
            return true;
        }

        static constexpr std::size_t displacement()
        {
            return detail::overlapDisplacement(H_, Layer::OutputHeight, SH_, PT_, W_ * C_ * sizeof(I),
                                               Layer::OutputWidth * C_ * sizeof(O), BandRows_);
        }
    };

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t F_, std::size_t BandRows_>
    struct QOverlap<QBanded<QPointwiseConv2D<I, Wt, A, O, H_, W_, C_, F_>, BandRows_> >
    {
        static constexpr bool supported()
        {
            return true;
        }

        static constexpr std::size_t displacement()
        {
            return detail::overlapDisplacement(H_, H_, 1, 0, W_ * C_ * sizeof(I), W_ * F_ * sizeof(O), BandRows_);
        }
    };

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t F_, std::size_t BandRows_>
    struct QOverlap<QBanded<QPointwiseConv2DPerChannel<I, Wt, A, O, H_, W_, C_, F_>, BandRows_> >
    {
        static constexpr bool supported()
        {
            return true;
        }

        static constexpr std::size_t displacement()
        {
            return detail::overlapDisplacement(H_, H_, 1, 0, W_ * C_ * sizeof(I), W_ * F_ * sizeof(O), BandRows_);
        }
    };

} // namespace tinymind
