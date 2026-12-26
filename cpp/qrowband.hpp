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
#include "qbanded.hpp"
#include "qconv2d.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"
#include "qpool2d.hpp"

#include <cstddef>
#include <cstdint>

/*
 * One band of output rows of a convolution or pooling layer, computed from
 * only the input rows that band reads.
 *
 * A layer over an NHWC tensor computes its output rows from a window of
 * input rows: output row r reads input rows r * StrideH - PadTop to
 * r * StrideH - PadTop + KernelHeight - 1. QRowBandRun<Layer, BandRows> runs
 * band b, output rows [b * BandRows, min(OutputHeight, (b + 1) * BandRows)),
 * given a pointer to the first input row it reads, so the rest of the input
 * need not exist: a caller that keeps only a few rows of each tensor (a
 * row-streamed stage of a model, where each layer's output rows are
 * produced as the next layer needs them) runs a model whose activations
 * never exist in full.
 *
 * Each band is the same kernel instantiated over the band's input rows, with
 * the layer's top padding on the first band and its bottom padding on the
 * last (the geometry of qbanded.hpp's RowBands), so its outputs are the
 * layer's, bit for bit. Bands of the common shape share one instantiation;
 * a first or last band of a different shape has its own.
 *
 * Supported: QConv2D, QConv2DPerChannel, QDepthwiseConv2D, QPointwiseConv2D,
 * QPointwiseConv2DPerChannel, QMaxPool2D and QAvgPool2D (an average pool's
 * border windows divide by their own tap count in a band as in the layer).
 *
 *   typedef QRowBandRun<Layer, 1> Rows;
 *   Rows::Bands::Count        bands, Rows::Bands::start(b) and ::rows(b) the
 *                             input rows band b reads (without padding)
 *   Rows::run(layer, b, in, out)
 *                             in: input row Bands::start(b); out: output row
 *                             b * BandRows
 *   Rows::windowRows()        the most input rows a band reads
 *
 * QRowWindow<T, RowSize, Capacity> keeps the last Capacity rows of a tensor
 * in a caller's buffer, for a stage that streams it: push() makes room for
 * the next row, row(r) finds row r.
 */

namespace tinymind
{
    /**
     * Layer's geometry along its rows and its band type: Band<Rows, PadTop,
     * PadBottom>::Type is the layer over Rows input rows with that padding,
     * and make() builds it over the layer's parameters.
     */
    template<typename Layer>
    struct QRowBandTraits;

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t KH_, std::size_t KW_, std::size_t SH_, std::size_t SW_, std::size_t F_, std::size_t PT_,
             std::size_t PB_, std::size_t PL_, std::size_t PR_>
    struct QRowBandTraits<QConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_> >
    {
        typedef QConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_> Layer;
        typedef I InputType;
        typedef O OutputType;
        static constexpr std::size_t InputHeight = H_;
        static constexpr std::size_t OutputHeight = Layer::OutputHeight;
        static constexpr std::size_t KernelHeight = KH_;
        static constexpr std::size_t StrideH = SH_;
        static constexpr std::size_t PadTop = PT_;
        static constexpr std::size_t InputRowSize = W_ * C_;
        static constexpr std::size_t OutputRowSize = Layer::OutputWidth * F_;

        template<std::size_t Rows, std::size_t T, std::size_t B>
        struct Band
        {
            typedef QConv2D<I, Wt, A, O, Rows, W_, C_, KH_, KW_, SH_, SW_, F_, T, B, PL_, PR_> Type;

            static Type make(const Layer& layer)
            {
                const Type band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizer};
                return band;
            }
        };
    };

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t KH_, std::size_t KW_, std::size_t SH_, std::size_t SW_, std::size_t F_, std::size_t PT_,
             std::size_t PB_, std::size_t PL_, std::size_t PR_>
    struct QRowBandTraits<QConv2DPerChannel<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_> >
    {
        typedef QConv2DPerChannel<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_> Layer;
        typedef I InputType;
        typedef O OutputType;
        static constexpr std::size_t InputHeight = H_;
        static constexpr std::size_t OutputHeight = Layer::OutputHeight;
        static constexpr std::size_t KernelHeight = KH_;
        static constexpr std::size_t StrideH = SH_;
        static constexpr std::size_t PadTop = PT_;
        static constexpr std::size_t InputRowSize = W_ * C_;
        static constexpr std::size_t OutputRowSize = Layer::OutputWidth * F_;

        template<std::size_t Rows, std::size_t T, std::size_t B>
        struct Band
        {
            typedef QConv2DPerChannel<I, Wt, A, O, Rows, W_, C_, KH_, KW_, SH_, SW_, F_, T, B, PL_, PR_> Type;

            static Type make(const Layer& layer)
            {
                const Type band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizers};
                return band;
            }
        };
    };

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t KH_, std::size_t KW_, std::size_t SH_, std::size_t SW_, std::size_t PT_, std::size_t PB_,
             std::size_t PL_, std::size_t PR_>
    struct QRowBandTraits<QDepthwiseConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_> >
    {
        typedef QDepthwiseConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_> Layer;
        typedef I InputType;
        typedef O OutputType;
        static constexpr std::size_t InputHeight = H_;
        static constexpr std::size_t OutputHeight = Layer::OutputHeight;
        static constexpr std::size_t KernelHeight = KH_;
        static constexpr std::size_t StrideH = SH_;
        static constexpr std::size_t PadTop = PT_;
        static constexpr std::size_t InputRowSize = W_ * C_;
        static constexpr std::size_t OutputRowSize = Layer::OutputWidth * C_;

        template<std::size_t Rows, std::size_t T, std::size_t B>
        struct Band
        {
            typedef QDepthwiseConv2D<I, Wt, A, O, Rows, W_, C_, KH_, KW_, SH_, SW_, T, B, PL_, PR_> Type;

            static Type make(const Layer& layer)
            {
                const Type band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizers};
                return band;
            }
        };
    };

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t F_>
    struct QRowBandTraits<QPointwiseConv2D<I, Wt, A, O, H_, W_, C_, F_> >
    {
        typedef QPointwiseConv2D<I, Wt, A, O, H_, W_, C_, F_> Layer;
        typedef I InputType;
        typedef O OutputType;
        static constexpr std::size_t InputHeight = H_;
        static constexpr std::size_t OutputHeight = H_;
        static constexpr std::size_t KernelHeight = 1;
        static constexpr std::size_t StrideH = 1;
        static constexpr std::size_t PadTop = 0;
        static constexpr std::size_t InputRowSize = W_ * C_;
        static constexpr std::size_t OutputRowSize = W_ * F_;

        template<std::size_t Rows, std::size_t T, std::size_t B>
        struct Band
        {
            static_assert(T == 0 && B == 0, "A pointwise layer has no row padding.");
            typedef QPointwiseConv2D<I, Wt, A, O, Rows, W_, C_, F_> Type;

            static Type make(const Layer& layer)
            {
                const Type band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizer};
                return band;
            }
        };
    };

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t F_>
    struct QRowBandTraits<QPointwiseConv2DPerChannel<I, Wt, A, O, H_, W_, C_, F_> >
    {
        typedef QPointwiseConv2DPerChannel<I, Wt, A, O, H_, W_, C_, F_> Layer;
        typedef I InputType;
        typedef O OutputType;
        static constexpr std::size_t InputHeight = H_;
        static constexpr std::size_t OutputHeight = H_;
        static constexpr std::size_t KernelHeight = 1;
        static constexpr std::size_t StrideH = 1;
        static constexpr std::size_t PadTop = 0;
        static constexpr std::size_t InputRowSize = W_ * C_;
        static constexpr std::size_t OutputRowSize = W_ * F_;

        template<std::size_t Rows, std::size_t T, std::size_t B>
        struct Band
        {
            static_assert(T == 0 && B == 0, "A pointwise layer has no row padding.");
            typedef QPointwiseConv2DPerChannel<I, Wt, A, O, Rows, W_, C_, F_> Type;

            static Type make(const Layer& layer)
            {
                const Type band = {layer.weights, layer.biases, layer.input_zero_point, layer.requantizers};
                return band;
            }
        };
    };

    template<typename S, std::size_t H_, std::size_t W_, std::size_t C_, std::size_t PH_, std::size_t PW_,
             std::size_t SH_, std::size_t SW_, std::size_t PT_, std::size_t PB_, std::size_t PL_, std::size_t PR_>
    struct QRowBandTraits<QMaxPool2D<S, H_, W_, C_, PH_, PW_, SH_, SW_, PT_, PB_, PL_, PR_> >
    {
        typedef QMaxPool2D<S, H_, W_, C_, PH_, PW_, SH_, SW_, PT_, PB_, PL_, PR_> Layer;
        typedef S InputType;
        typedef S OutputType;
        static constexpr std::size_t InputHeight = H_;
        static constexpr std::size_t OutputHeight = Layer::OutputHeight;
        static constexpr std::size_t KernelHeight = PH_;
        static constexpr std::size_t StrideH = SH_;
        static constexpr std::size_t PadTop = PT_;
        static constexpr std::size_t InputRowSize = W_ * C_;
        static constexpr std::size_t OutputRowSize = Layer::OutputWidth * C_;

        template<std::size_t Rows, std::size_t T, std::size_t B>
        struct Band
        {
            typedef QMaxPool2D<S, Rows, W_, C_, PH_, PW_, SH_, SW_, T, B, PL_, PR_> Type;

            // A max pool has no parameters.
            static Type make(const Layer&)
            {
                return Type();
            }
        };
    };

    template<typename S, typename A, std::size_t H_, std::size_t W_, std::size_t C_, std::size_t PH_,
             std::size_t PW_, std::size_t SH_, std::size_t SW_, std::size_t PT_, std::size_t PB_, std::size_t PL_,
             std::size_t PR_>
    struct QRowBandTraits<QAvgPool2D<S, A, H_, W_, C_, PH_, PW_, SH_, SW_, PT_, PB_, PL_, PR_> >
    {
        typedef QAvgPool2D<S, A, H_, W_, C_, PH_, PW_, SH_, SW_, PT_, PB_, PL_, PR_> Layer;
        typedef S InputType;
        typedef S OutputType;
        static constexpr std::size_t InputHeight = H_;
        static constexpr std::size_t OutputHeight = Layer::OutputHeight;
        static constexpr std::size_t KernelHeight = PH_;
        static constexpr std::size_t StrideH = SH_;
        static constexpr std::size_t PadTop = PT_;
        static constexpr std::size_t InputRowSize = W_ * C_;
        static constexpr std::size_t OutputRowSize = Layer::OutputWidth * C_;

        template<std::size_t Rows, std::size_t T, std::size_t B>
        struct Band
        {
            typedef QAvgPool2D<S, A, Rows, W_, C_, PH_, PW_, SH_, SW_, T, B, PL_, PR_> Type;

            static Type make(const Layer& layer)
            {
                const Type band = {layer.qmin, layer.qmax};
                return band;
            }
        };
    };

    namespace detail
    {
        // The bands as segments: each band before the uniform ones and each
        // after them is a segment of its own, and the uniform bands
        // [First, End) are one segment. RowBandStep<..., B> handles the
        // segment that starts at band B and passes any later band on, so
        // every instantiation is reached by some band and none is a dead
        // fallback.
        template<typename Layer, typename Bands, std::size_t B>
        struct RowBandStep
        {
            typedef QRowBandTraits<Layer> Traits;
            typedef typename Traits::InputType InputType;
            typedef typename Traits::OutputType OutputType;

            static constexpr std::size_t First = Bands::firstUniform();
            static constexpr std::size_t End = Bands::endUniform();
            static constexpr bool Uniform = (B == First) && (End > First);
            static constexpr std::size_t Next = Uniform ? End : B + 1;
            static constexpr bool Last = Next >= Bands::Count;

            static void run(const Layer& layer, std::size_t b, const InputType* input, OutputType* output)
            {
                dispatch(layer, b, input, output, BandTag<Last>());
            }

        private:
            static void dispatch(const Layer& layer, std::size_t, const InputType* input, OutputType* output,
                                 BandTag<true>)
            {
                band(layer, input, output, BandTag<Uniform>());
            }

            static void dispatch(const Layer& layer, std::size_t b, const InputType* input, OutputType* output,
                                 BandTag<false>)
            {
                if (b < Next)
                {
                    band(layer, input, output, BandTag<Uniform>());
                    return;
                }
                RowBandStep<Layer, Bands, Next>::run(layer, b, input, output);
            }

            // A uniform band: full rows, no padding.
            static void band(const Layer& layer, const InputType* input, OutputType* output, BandTag<true>)
            {
                typedef typename Traits::template Band<Bands::UniformRows, 0, 0> Band;
                Band::make(layer).forward(input, output);
            }

            // Band B, of its own shape.
            static void band(const Layer& layer, const InputType* input, OutputType* output, BandTag<false>)
            {
                typedef typename Traits::template Band<Bands::rows(B), Bands::padTop(B), Bands::padBottom(B)> Band;
                Band::make(layer).forward(input, output);
            }
        };
    } // namespace detail

    /** Runs band b of BandRows_ output rows of Layer, at run time. */
    template<typename Layer, std::size_t BandRows_>
    struct QRowBandRun
    {
        typedef QRowBandTraits<Layer> Traits;
        typedef typename Traits::InputType InputType;
        typedef typename Traits::OutputType OutputType;

        static_assert(BandRows_ > 0, "A band holds at least one output row.");

        static constexpr std::size_t BandRows = BandRows_;
        static constexpr std::size_t InputRowSize = Traits::InputRowSize;
        static constexpr std::size_t OutputRowSize = Traits::OutputRowSize;

        typedef detail::RowBands<Traits::InputHeight, Traits::OutputHeight, Traits::KernelHeight, Traits::StrideH,
                                 Traits::PadTop, BandRows_> Bands;

        /**
         * Band b, 0 <= b < Bands::Count. input points at input row
         * Bands::start(b) and holds Bands::rows(b) rows; output receives the
         * band's output rows, from output row b * BandRows.
         */
        static void run(const Layer& layer, std::size_t b, const InputType* input, OutputType* output)
        {
            detail::RowBandStep<Layer, Bands, 0>::run(layer, b, input, output);
        }

        /** One past the last input row band b reads. */
        static constexpr std::size_t inputEnd(std::size_t b)
        {
            return Bands::start(b) + Bands::rows(b);
        }

        /** The most input rows any band reads: a window of its input this tall suffices. */
        static constexpr std::size_t windowRows()
        {
            return maxRows(0, 0);
        }

    private:
        static constexpr std::size_t maxRows(std::size_t b, std::size_t most)
        {
            return (b == Bands::Count) ? most
                                       : maxRows(b + 1, (Bands::rows(b) > most) ? Bands::rows(b) : most);
        }
    };

    /**
     * A window of a tensor's rows in caller memory: rows [first, first + held)
     * of the tensor, at most Capacity of them, in order from data. A stage
     * that produces each row of the tensor just before a reader's band needs
     * it, and reads bands in order, never needs a row the window has dropped
     * if Capacity is the reader's QRowBandRun::windowRows(). Initialize it as
     * {buffer}, which starts empty at row 0; the buffer holds RowSize *
     * Capacity values.
     */
    template<typename T, std::size_t RowSize, std::size_t Capacity>
    struct QRowWindow
    {
        static_assert(Capacity > 0, "A window holds at least one row.");

        static constexpr std::size_t Size = RowSize * Capacity;

        T* data = nullptr;
        std::size_t first = 0;
        std::size_t held = 0;

        /** Room for row first + held, dropping the oldest row if the window is full. */
        T* push()
        {
            if (held == Capacity)
            {
                for (std::size_t i = 0; i < RowSize * (Capacity - 1); ++i)
                {
                    data[i] = data[i + RowSize];
                }
                ++first;
                --held;
            }
            return data + RowSize * held++;
        }

        /** Row r of the tensor, first <= r < first + held. */
        const T* row(std::size_t r) const
        {
            return data + RowSize * (r - first);
        }
    };

} // namespace tinymind
