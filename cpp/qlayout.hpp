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

/*
 * Data movement without arithmetic: one output of TFLite's SPLIT / SPLIT_V
 * (QSlice) and TFLite's TRANSPOSE (QTranspose). Neither rescales; TFLite
 * copies the stored values, so input and output share a grid.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    /**
     * One slice along an axis: the input viewed as [Outer][AxisIn][Inner],
     * the output [Outer][Length][Inner] taken from Offset along the axis.
     * Any contiguous slice along one axis of an N-D tensor has this form:
     * Outer is the product of the dimensions before the axis, Inner the
     * product of those after it. A SPLIT into k pieces is k of these over the
     * same input.
     */
    template<
        typename Storage_,
        std::size_t Outer_,
        std::size_t AxisIn_,
        std::size_t Inner_,
        std::size_t Offset_,
        std::size_t Length_>
    struct QSlice
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t InputSize  = Outer_ * AxisIn_ * Inner_;
        static constexpr std::size_t OutputSize = Outer_ * Length_ * Inner_;

        static_assert(Outer_ > 0 && Inner_ > 0 && Length_ > 0, "QSlice: every dimension must be positive");
        static_assert(Offset_ + Length_ <= AxisIn_, "QSlice: the slice must lie inside the axis");

        void forward(const Storage_* in, Storage_* out) const
        {
            for (std::size_t o = 0; o < Outer_; ++o)
            {
                const Storage_* src = in + (o * AxisIn_ + Offset_) * Inner_;
                for (std::size_t i = 0; i < Length_ * Inner_; ++i)
                {
                    out[i] = src[i];
                }
                out += Length_ * Inner_;
            }
        }
    };

    /**
     * A 4-D transpose: output dimension k is input dimension Pk, so
     * out[i0][i1][i2][i3] = in[...] with input index i_k at position Pk. A
     * tensor of lower rank is padded with leading 1s and its permutation with
     * the identity on them. P0..P3 must be a permutation of 0..3.
     */
    template<
        typename Storage_,
        std::size_t D0_, std::size_t D1_, std::size_t D2_, std::size_t D3_,
        std::size_t P0_, std::size_t P1_, std::size_t P2_, std::size_t P3_>
    struct QTranspose
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t Size = D0_ * D1_ * D2_ * D3_;
        static constexpr std::size_t InputSize = Size;
        static constexpr std::size_t OutputSize = Size;

        static_assert(P0_ < 4 && P1_ < 4 && P2_ < 4 && P3_ < 4
                      && P0_ != P1_ && P0_ != P2_ && P0_ != P3_ && P1_ != P2_ && P1_ != P3_ && P2_ != P3_,
                      "QTranspose: P0..P3 must be a permutation of 0..3");

        void forward(const Storage_* in, Storage_* out) const
        {
            // The input's strides, and the output's dimensions and the input
            // stride each one steps.
            const std::size_t dims[4] = {D0_, D1_, D2_, D3_};
            const std::size_t strides[4] = {D1_ * D2_ * D3_, D2_ * D3_, D3_, 1};
            const std::size_t n0 = dims[P0_], n1 = dims[P1_], n2 = dims[P2_], n3 = dims[P3_];
            const std::size_t s0 = strides[P0_], s1 = strides[P1_], s2 = strides[P2_], s3 = strides[P3_];
            for (std::size_t i0 = 0; i0 < n0; ++i0)
            {
                for (std::size_t i1 = 0; i1 < n1; ++i1)
                {
                    for (std::size_t i2 = 0; i2 < n2; ++i2)
                    {
                        const Storage_* src = in + i0 * s0 + i1 * s1 + i2 * s2;
                        for (std::size_t i3 = 0; i3 < n3; ++i3)
                        {
                            *out++ = src[i3 * s3];
                        }
                    }
                }
            }
        }
    };

} // namespace tinymind
