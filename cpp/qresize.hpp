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
#include "qaffine.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Quantized 2D resizing (NHWC), TFLite's RESIZE_NEAREST_NEIGHBOR and
 * RESIZE_BILINEAR on integer storage.
 *
 *   input    NHWC   [H_IN][W_IN][C]
 *   output   NHWC   [H_OUT][W_OUT][C]
 *
 * Neither rescales: the output is on the input's grid, as TFLite's
 * converter writes these operators.
 *
 * QResizeNearest2D copies, for output pixel (y, x), input pixel
 * (rows[y], columns[x]): the layer holds the two index tables, so any
 * nearest-neighbor mapping can be expressed. TFLite computes its mapping in
 * float32 (GetNearestNeighbor: floor((x + offset) * scale), or rounded with
 * align_corners), and float32 rounds the scale below an exact quotient often
 * enough (input 2, output 82: TFLite maps output 41 to input 0, the exact
 * quotient to 1) that the tables are computed on the host:
 * apps/import_tflite writes TFLite's own indices into the generated model.
 *
 * QResizeBilinear2D is TFLite's integer bilinear kernel
 * (reference_ops::ResizeBilinearInteger): coordinates in Q10, four taps
 * weighted by their Q10 distances, and the Q20 sum rounded half away from
 * zero. Every term fits in int32 (|value| <= 128 for 8-bit storage, the
 * weights of each axis sum to 1024 and none exceeds 1536 in magnitude), so
 * it accumulates in int32 where TFLite uses int64; the result is the same.
 * AlignCorners and HalfPixelCenters cannot both be set, as in TFLite.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    namespace detail {

        // TFLite's ComputeInterpolationValuesInteger.
        struct BilinearTaps
        {
            int32_t low;
            int32_t high;
            int32_t weightHigh;   // Q10 distance from the lower tap
        };

        inline BilinearTaps bilinearTaps(const int32_t value,
                                         const int32_t scale10,
                                         const bool halfPixelCenters,
                                         const int32_t inputSize)
        {
            const int32_t scaled = halfPixelCenters
                ? value * scale10 + scale10 / 2 - (1 << 9)
                : value * scale10;
            int32_t low = scaled / (1 << 10);
            if (low < 0)
            {
                low = 0;
            }
            int32_t high = (scaled + (1 << 10) - 1) / (1 << 10);
            if (high > inputSize - 1)
            {
                high = inputSize - 1;
            }
            BilinearTaps taps;
            taps.weightHigh = scaled - (1 << 10) * low;
            // TFLite does not clamp the lower tap, and for a few sizes
            // (an output far larger than the input without AlignCorners)
            // reads past the input. Both taps are then the last pixel, whose
            // weights still sum to 1024, so the clamp keeps every read in
            // bounds and changes no result that TFLite computes in bounds.
            taps.low = (low > inputSize - 1) ? inputSize - 1 : low;
            taps.high = high;
            return taps;
        }

        // A bilinear sum in Q20 to the nearest integer. TFLite Micro's
        // double-rounding build takes ties away from zero, and its
        // single-rounding build takes them up.
        template<typename Rounding>
        inline int32_t roundBilinearSum(const int32_t sum)
        {
            const int32_t half = static_cast<int32_t>(1) << 19;
            if (detail::RoundsOnce<Rounding>::value)
            {
                return (sum + half) >> 20;
            }
            return (sum + ((sum > 0) ? half : -half)) / (1 << 20);
        }

    } // namespace detail

    template<
        typename Storage_,
        std::size_t H_IN_,
        std::size_t W_IN_,
        std::size_t C_,
        std::size_t H_OUT_,
        std::size_t W_OUT_>
    struct QResizeNearest2D
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t InputHeight  = H_IN_;
        static constexpr std::size_t InputWidth   = W_IN_;
        static constexpr std::size_t Channels     = C_;
        static constexpr std::size_t OutputHeight = H_OUT_;
        static constexpr std::size_t OutputWidth  = W_OUT_;
        static constexpr std::size_t InputSize    = H_IN_ * W_IN_ * C_;
        static constexpr std::size_t OutputSize   = H_OUT_ * W_OUT_ * C_;

        static_assert(H_IN_ > 0 && W_IN_ > 0 && C_ > 0 && H_OUT_ > 0 && W_OUT_ > 0,
                      "QResizeNearest2D: every dimension must be positive");
        static_assert(H_IN_ <= 65536u && W_IN_ <= 65536u,
                      "QResizeNearest2D: the index tables hold uint16_t");

        // rows[y] < InputHeight for every y < OutputHeight, and
        // columns[x] < InputWidth for every x < OutputWidth.
        const uint16_t* rows;
        const uint16_t* columns;

        void forward(const Storage_* in, Storage_* out) const
        {
            for (std::size_t y = 0; y < H_OUT_; ++y)
            {
                const Storage_* row = in + static_cast<std::size_t>(rows[y]) * (W_IN_ * C_);
                for (std::size_t x = 0; x < W_OUT_; ++x)
                {
                    const Storage_* pixel = row + static_cast<std::size_t>(columns[x]) * C_;
                    for (std::size_t c = 0; c < C_; ++c)
                    {
                        out[c] = pixel[c];
                    }
                    out += C_;
                }
            }
        }
    };

    template<
        typename Storage_,
        std::size_t H_IN_,
        std::size_t W_IN_,
        std::size_t C_,
        std::size_t H_OUT_,
        std::size_t W_OUT_,
        bool AlignCorners_ = false,
        bool HalfPixelCenters_ = false>
    struct QResizeBilinear2D
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t InputHeight  = H_IN_;
        static constexpr std::size_t InputWidth   = W_IN_;
        static constexpr std::size_t Channels     = C_;
        static constexpr std::size_t OutputHeight = H_OUT_;
        static constexpr std::size_t OutputWidth  = W_OUT_;
        static constexpr std::size_t InputSize    = H_IN_ * W_IN_ * C_;
        static constexpr std::size_t OutputSize   = H_OUT_ * W_OUT_ * C_;

        static_assert(H_IN_ > 0 && W_IN_ > 0 && C_ > 0 && H_OUT_ > 0 && W_OUT_ > 0,
                      "QResizeBilinear2D: every dimension must be positive");
        static_assert(!(AlignCorners_ && HalfPixelCenters_),
                      "QResizeBilinear2D: AlignCorners and HalfPixelCenters cannot both be set");
        static_assert(sizeof(Storage_) <= 1,
                      "QResizeBilinear2D: the int32 accumulation is proved for 8-bit storage only");

        // TFLite's Q10 scales, rounded to nearest.
        static constexpr int32_t HeightScale10 = (AlignCorners_ && H_OUT_ > 1)
            ? static_cast<int32_t>(((1u << 10) * (H_IN_ - 1) + (H_OUT_ - 1) / 2) / (H_OUT_ - 1))
            : static_cast<int32_t>(((1u << 10) * H_IN_ + H_OUT_ / 2) / H_OUT_);
        static constexpr int32_t WidthScale10 = (AlignCorners_ && W_OUT_ > 1)
            ? static_cast<int32_t>(((1u << 10) * (W_IN_ - 1) + (W_OUT_ - 1) / 2) / (W_OUT_ - 1))
            : static_cast<int32_t>(((1u << 10) * W_IN_ + W_OUT_ / 2) / W_OUT_);

        void forward(const Storage_* in, Storage_* out) const
        {
            const int32_t heightScale = HeightScale10;
            const int32_t widthScale = WidthScale10;
            for (std::size_t y = 0; y < H_OUT_; ++y)
            {
                const detail::BilinearTaps ty = detail::bilinearTaps(static_cast<int32_t>(y), heightScale,
                                                                     HalfPixelCenters_,
                                                                     static_cast<int32_t>(H_IN_));
                const Storage_* row0 = in + static_cast<std::size_t>(ty.low) * (W_IN_ * C_);
                const Storage_* row1 = in + static_cast<std::size_t>(ty.high) * (W_IN_ * C_);
                const int32_t wy1 = ty.weightHigh;
                const int32_t wy0 = (1 << 10) - wy1;
                for (std::size_t x = 0; x < W_OUT_; ++x)
                {
                    const detail::BilinearTaps tx = detail::bilinearTaps(static_cast<int32_t>(x), widthScale,
                                                                         HalfPixelCenters_,
                                                                         static_cast<int32_t>(W_IN_));
                    const int32_t wx1 = tx.weightHigh;
                    const int32_t wx0 = (1 << 10) - wx1;
                    const int32_t w00 = wy0 * wx0;
                    const int32_t w10 = wy1 * wx0;
                    const int32_t w01 = wy0 * wx1;
                    const int32_t w11 = wy1 * wx1;
                    const Storage_* p00 = row0 + static_cast<std::size_t>(tx.low) * C_;
                    const Storage_* p01 = row0 + static_cast<std::size_t>(tx.high) * C_;
                    const Storage_* p10 = row1 + static_cast<std::size_t>(tx.low) * C_;
                    const Storage_* p11 = row1 + static_cast<std::size_t>(tx.high) * C_;
                    for (std::size_t c = 0; c < C_; ++c)
                    {
                        const int32_t sum = static_cast<int32_t>(p00[c]) * w00
                                          + static_cast<int32_t>(p10[c]) * w10
                                          + static_cast<int32_t>(p01[c]) * w01
                                          + static_cast<int32_t>(p11[c]) * w11;
                        out[c] = static_cast<Storage_>(detail::roundBilinearSum<DefaultRounding>(sum));
                    }
                    out += C_;
                }
            }
        }
    };

} // namespace tinymind
