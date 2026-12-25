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
 * Quantized MAXIMUM / MINIMUM, REDUCE_MAX and ARG_MAX (TFLite semantics).
 *
 * None of these rescales: TFLite requires MAXIMUM, MINIMUM and REDUCE_MAX's
 * inputs and output to share one grid, so the result is the raw maximum or
 * minimum of the stored values, which is the maximum or minimum of the real
 * values. ARG_MAX writes indices, not values; on equal values the lowest
 * index wins, as in TFLite.
 *
 * Shapes are given as an outer / axis / inner decomposition of a row-major
 * (NHWC) tensor, so one template covers a reduction over any contiguous run
 * of axes: over H and W of an [H][W][C] map (a global max pool) Outer is 1,
 * Reduce is H * W and Inner is C; over the channels Outer is H * W, Reduce is
 * C and Inner is 1.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    /**
     * Element-wise maximum (Maximum_ true) or minimum (false) of a, which
     * holds N values, and b, which holds NB: a[i] meets b[i % NB], so NB = N
     * is element-wise, NB = 1 a scalar and NB = C a per-channel vector over
     * an NHWC map. The operation commutes, so the broadcast operand is
     * always b. out may be a.
     */
    template<
        typename Storage_,
        std::size_t N_,
        std::size_t NB_,
        bool Maximum_>
    struct QMinMaxBroadcast
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t Size = N_;
        static constexpr std::size_t BroadcastSize = NB_;
        static constexpr bool IsMaximum = Maximum_;

        static_assert(NB_ > 0 && N_ % NB_ == 0, "B's size must divide A's.");

        void forward(const StorageType* a, const StorageType* b, StorageType* out) const
        {
            for (std::size_t base = 0; base < N_; base += NB_)
            {
                for (std::size_t c = 0; c < NB_; ++c)
                {
                    const StorageType x = a[base + c];
                    const StorageType y = b[c];
                    out[base + c] = Maximum_ ? ((x > y) ? x : y) : ((x < y) ? x : y);
                }
            }
        }
    };

    /**
     * The maximum over the middle axis of an [Outer][Reduce][Inner] tensor:
     * out[o * Inner + i] is the largest of in[(o * Reduce + r) * Inner + i].
     */
    template<
        typename Storage_,
        std::size_t Outer_,
        std::size_t Reduce_,
        std::size_t Inner_>
    struct QReduceMax
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t Outer = Outer_;
        static constexpr std::size_t Reduce = Reduce_;
        static constexpr std::size_t Inner = Inner_;
        static constexpr std::size_t InputSize = Outer_ * Reduce_ * Inner_;
        static constexpr std::size_t OutputSize = Outer_ * Inner_;

        static_assert(Outer_ > 0 && Reduce_ > 0 && Inner_ > 0, "Every extent must be positive.");

        void forward(const StorageType* in, StorageType* out) const
        {
            for (std::size_t o = 0; o < Outer_; ++o)
            {
                const StorageType* const block = in + o * Reduce_ * Inner_;
                for (std::size_t i = 0; i < Inner_; ++i)
                {
                    StorageType best = block[i];
                    for (std::size_t r = 1; r < Reduce_; ++r)
                    {
                        const StorageType v = block[r * Inner_ + i];
                        best = (v > best) ? v : best;
                    }
                    out[o * Inner_ + i] = best;
                }
            }
        }
    };

    /**
     * The index of the maximum along the middle axis of an
     * [Outer][Axis][Inner] tensor, the lowest index among equal maxima (a
     * later value must be strictly larger to win). Indices are written as
     * OutStorage_, which must hold Axis - 1 (checked at compile time).
     */
    template<
        typename InStorage_,
        typename OutStorage_,
        std::size_t Outer_,
        std::size_t Axis_,
        std::size_t Inner_>
    struct QArgMax
    {
        typedef InStorage_ InputType;
        typedef OutStorage_ OutputType;

        static constexpr std::size_t Outer = Outer_;
        static constexpr std::size_t Axis = Axis_;
        static constexpr std::size_t Inner = Inner_;
        static constexpr std::size_t InputSize = Outer_ * Axis_ * Inner_;
        static constexpr std::size_t OutputSize = Outer_ * Inner_;

        static_assert(Outer_ > 0 && Axis_ > 0 && Inner_ > 0, "Every extent must be positive.");

        // Bits for a value: one fewer in a signed type.
        static constexpr std::size_t IndexBits =
            8u * sizeof(OutStorage_) - ((static_cast<OutStorage_>(-1) < static_cast<OutStorage_>(1)) ? 1u : 0u);
        static_assert(IndexBits >= 8u * sizeof(std::size_t)
                      || ((Axis_ - 1) >> (IndexBits % (8u * sizeof(std::size_t)))) == 0,
                      "QArgMax: OutStorage cannot hold every index of the axis; use a wider type.");

        void forward(const InputType* in, OutputType* out) const
        {
            for (std::size_t o = 0; o < Outer_; ++o)
            {
                const InputType* const block = in + o * Axis_ * Inner_;
                for (std::size_t i = 0; i < Inner_; ++i)
                {
                    InputType best = block[i];
                    std::size_t index = 0;
                    for (std::size_t r = 1; r < Axis_; ++r)
                    {
                        const InputType v = block[r * Inner_ + i];
                        if (v > best)
                        {
                            best = v;
                            index = r;
                        }
                    }
                    out[o * Inner_ + i] = static_cast<OutputType>(index);
                }
            }
        }
    };

} // namespace tinymind
