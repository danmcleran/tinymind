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
#include "qconv2d.hpp"
#include "qpool2d.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Overlapping a layer's output with its input.
 *
 * A layer whose input dies with it may write its output over that input, as
 * long as no output byte lands on input bytes the layer still has to read.
 * The layers specialized below share an order that makes this safe: they
 * write their output rows in increasing order, and while they write output
 * row r they read no input row before r * StrideH - PadTop. So if the output
 * starts D bytes below the input, with
 *
 *     D >= max over r of ((r + 1) * OutputRowBytes - lo(r) * InputRowBytes),
 *     lo(r) = min(H, max(0, r * StrideH - PadTop)),
 *
 * each output row lands on input rows that are already dead (or below the
 * input altogether), and the pair needs max(D + InputBytes, OutputBytes)
 * bytes instead of InputBytes + OutputBytes. A placement with the output
 * more than D bytes below the input is safe too; one with the output above
 * the input's start is not, unless the two do not overlap at all.
 *
 * The OpenMP build (TINYMIND_ENABLE_OPENMP) keeps the order too: it splits
 * the filters of one output row across threads, and every thread finishes
 * that row before the next one starts.
 *
 * QOverlap<Layer>::supported() says whether a layer keeps that order, and
 * displacement() gives the smallest D in bytes. The code generator
 * (apps/import_onnx/tinymind_model_codegen.py, plan_memory) plans with the
 * same formula, and a generated model static_asserts both for every layer it
 * overlaps, so a kernel whose order changes must drop its specialization
 * here, and every model that relied on it then stops compiling instead of
 * running on clobbered input.
 *
 * Kernels that are not specialized, because they read the whole input more
 * than once: QDepthwiseConv2D (channel-outer), QPointwiseConv2D and its
 * per-channel form (filter-outer over all pixels), QGlobalAvgPool2D, and the
 * int4, palettized and general convolutions. qbanded.hpp wraps the depthwise
 * and pointwise layers so that they work through bands of rows, and
 * specializes QOverlap for the wrapped forms.
 */

namespace tinymind
{
    namespace detail
    {
        /**
         * The smallest D of the rule above, in bytes. bandRows > 1 is for a
         * layer that finishes bands of that many output rows in order but may
         * write anywhere in a band while it reads that band's input rows
         * (QBanded in qbanded.hpp): every byte of band r must then land below
         * the first input row band r reads.
         */
        constexpr std::size_t overlapDisplacement(std::size_t inputHeight, std::size_t outputHeight,
                                                  std::size_t strideH, std::size_t padTop,
                                                  std::size_t inputRowBytes, std::size_t outputRowBytes,
                                                  std::size_t bandRows = 1)
        {
            std::size_t worst = 0;
            for (std::size_t r = 0; r * bandRows < outputHeight; ++r)
            {
                const std::size_t start = r * bandRows * strideH;
                std::size_t lo = (start > padTop) ? (start - padTop) : 0;
                lo = (lo < inputHeight) ? lo : inputHeight;
                const std::size_t rowsDone = ((r + 1) * bandRows < outputHeight) ? (r + 1) * bandRows : outputHeight;
                const std::size_t written = rowsDone * outputRowBytes;
                const std::size_t dead = lo * inputRowBytes;
                const std::size_t need = (written > dead) ? (written - dead) : 0;
                worst = (need > worst) ? need : worst;
            }
            return worst;
        }

        /** The rule for a row-ordered layer given its geometry and element sizes. */
        template<typename Layer, std::size_t H_, std::size_t W_, std::size_t InChannels_, std::size_t StrideH_,
                 std::size_t PadTop_, std::size_t OutChannels_, std::size_t InputBytes_, std::size_t OutputBytes_>
        struct RowOrderedOverlap
        {
            static constexpr bool supported()
            {
                return true;
            }

            static constexpr std::size_t displacement()
            {
                return overlapDisplacement(H_, Layer::OutputHeight, StrideH_, PadTop_, W_ * InChannels_ * InputBytes_,
                                           Layer::OutputWidth * OutChannels_ * OutputBytes_);
            }
        };
    } // namespace detail

    /** A layer that may not overlap its input: see the comment above. */
    template<typename Layer>
    struct QOverlap
    {
        static constexpr bool supported()
        {
            return false;
        }

        static constexpr std::size_t displacement()
        {
            return 0;
        }
    };

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t KH_, std::size_t KW_, std::size_t SH_, std::size_t SW_, std::size_t F_, std::size_t PT_,
             std::size_t PB_, std::size_t PL_, std::size_t PR_>
    struct QOverlap<QConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_> >
        : detail::RowOrderedOverlap<QConv2D<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_>,
                                    H_, W_, C_, SH_, PT_, F_, sizeof(I), sizeof(O)>
    {
    };

    template<typename I, typename Wt, typename A, typename O, std::size_t H_, std::size_t W_, std::size_t C_,
             std::size_t KH_, std::size_t KW_, std::size_t SH_, std::size_t SW_, std::size_t F_, std::size_t PT_,
             std::size_t PB_, std::size_t PL_, std::size_t PR_>
    struct QOverlap<QConv2DPerChannel<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_> >
        : detail::RowOrderedOverlap<
              QConv2DPerChannel<I, Wt, A, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_>,
              H_, W_, C_, SH_, PT_, F_, sizeof(I), sizeof(O)>
    {
    };

    template<typename S, std::size_t H_, std::size_t W_, std::size_t C_, std::size_t PH_, std::size_t PW_,
             std::size_t SH_, std::size_t SW_, std::size_t PT_, std::size_t PB_, std::size_t PL_, std::size_t PR_>
    struct QOverlap<QMaxPool2D<S, H_, W_, C_, PH_, PW_, SH_, SW_, PT_, PB_, PL_, PR_> >
        : detail::RowOrderedOverlap<QMaxPool2D<S, H_, W_, C_, PH_, PW_, SH_, SW_, PT_, PB_, PL_, PR_>,
                                    H_, W_, C_, SH_, PT_, C_, sizeof(S), sizeof(S)>
    {
    };

    template<typename S, typename A, std::size_t H_, std::size_t W_, std::size_t C_, std::size_t PH_,
             std::size_t PW_, std::size_t SH_, std::size_t SW_, std::size_t PT_, std::size_t PB_, std::size_t PL_,
             std::size_t PR_>
    struct QOverlap<QAvgPool2D<S, A, H_, W_, C_, PH_, PW_, SH_, SW_, PT_, PB_, PL_, PR_> >
        : detail::RowOrderedOverlap<QAvgPool2D<S, A, H_, W_, C_, PH_, PW_, SH_, SW_, PT_, PB_, PL_, PR_>,
                                    H_, W_, C_, SH_, PT_, C_, sizeof(S), sizeof(S)>
    {
    };

} // namespace tinymind
