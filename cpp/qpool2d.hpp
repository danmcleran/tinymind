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
 * Quantized 2D pooling layers (NHWC).
 *
 * Affine quantization is exactly linear, so as long as the input and
 * output use the same (scale, zero_point) the integer pooling math
 * matches the float reference up to rounding:
 *
 *   real = scale * (q - zp)
 *   max(real)  -> max(q)            (monotonic; trivial)
 *   mean(real) -> round(mean(q))    (zp constant cancels around the mean)
 *
 * QMaxPool2D therefore needs no requantizer at all; QAvgPool2D and
 * QGlobalAvgPool2D round the integer sum to the nearest grid point and
 * clamp to the destination storage range. Callers that need a different
 * output scale should follow with a Requantizer step.
 *
 * QMaxPool2D and QAvgPool2D take optional padding (PadTop, PadBottom,
 * PadLeft, PadRight, default 0), as TFLite's SAME pooling and ONNX's padded
 * pools have it: a padded tap is no tap. The max is over the window's
 * input taps, and the average divides their sum by their count, rounding
 * half away from zero (TFLite Micro's AVERAGE_POOL_2D, and ONNX's
 * count_include_pad = 0). Each padding must be below the pool's extent, so
 * every window holds an input tap. An unpadded layer runs the loop it ran
 * before padding existed.
 */

namespace tinymind {

    namespace detail {

        /**
         * Symmetric round-half-away-from-zero integer divide. Implemented
         * locally so the pooling layers stay header-only and freestanding.
         */
        inline int32_t roundedDivide(int32_t numerator, int32_t denominator)
        {
            if (denominator == 0)
            {
                return 0;
            }
            const int32_t half = denominator / 2;
            return (numerator >= 0)
                ? (numerator + half) / denominator
                : (numerator - half) / denominator;
        }

        template<bool Padded>
        struct PoolPadTag
        {
        };

        /**
         * The window rows [first, last) of a padded pool: output position o
         * at stride s with p rows of leading padding over an input of n
         * rows and a kernel of k, clipped to the input.
         */
        inline void poolWindow(std::size_t o, std::size_t s, std::size_t p, std::size_t k, std::size_t n,
                               std::size_t& first, std::size_t& last)
        {
            const std::size_t start = o * s;                 // in padded coordinates
            first = (start < p) ? 0u : start - p;
            const std::size_t end = start + k;               // exclusive, padded
            last = (end <= p) ? 0u : ((end - p < n) ? end - p : n);
        }

    } // namespace detail

    /**
     * Max pooling. Storage is typically int8_t; the comparison preserves
     * the affine ordering so input and output share the same (scale, zp).
     */
    template<
        typename Storage_,
        std::size_t H_,
        std::size_t W_,
        std::size_t Channels_,
        std::size_t PoolH_,
        std::size_t PoolW_,
        std::size_t StrideH_ = PoolH_,
        std::size_t StrideW_ = PoolW_,
        std::size_t PadTop_ = 0,
        std::size_t PadBottom_ = 0,
        std::size_t PadLeft_ = 0,
        std::size_t PadRight_ = 0>
    struct QMaxPool2D
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t OutputHeight = (H_ + PadTop_ + PadBottom_ - PoolH_) / StrideH_ + 1;
        static constexpr std::size_t OutputWidth  = (W_ + PadLeft_ + PadRight_ - PoolW_) / StrideW_ + 1;
        static constexpr std::size_t OutputSize   = OutputHeight * OutputWidth * Channels_;
        static constexpr std::size_t InputSize    = H_ * W_ * Channels_;
        static constexpr bool Padded = (PadTop_ | PadBottom_ | PadLeft_ | PadRight_) != 0;

        static_assert(H_ + PadTop_ + PadBottom_ >= PoolH_, "Padded input height must be >= pool height.");
        static_assert(W_ + PadLeft_ + PadRight_ >= PoolW_, "Padded input width must be >= pool width.");
        static_assert(StrideH_ > 0 && StrideW_ > 0, "Strides must be > 0.");
        static_assert(PoolH_ > 0 && PoolW_ > 0, "Pool dims must be > 0.");
        static_assert(Channels_ > 0, "Channels must be > 0.");
        static_assert(PadTop_ < PoolH_ && PadBottom_ < PoolH_ && PadLeft_ < PoolW_ && PadRight_ < PoolW_,
                      "Each padding must be below the pool's extent, so every window holds an input tap.");

        void forward(const StorageType* input, StorageType* output) const
        {
            forwardImpl(input, output, detail::PoolPadTag<Padded>());
        }

    private:
        void forwardImpl(const StorageType* input, StorageType* output, detail::PoolPadTag<true>) const
        {
            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                std::size_t ih0 = 0;
                std::size_t ih1 = 0;
                detail::poolWindow(oh, StrideH_, PadTop_, PoolH_, H_, ih0, ih1);
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    std::size_t iw0 = 0;
                    std::size_t iw1 = 0;
                    detail::poolWindow(ow, StrideW_, PadLeft_, PoolW_, W_, iw0, iw1);
                    StorageType* const out = output + (oh * OutputWidth + ow) * Channels_;
                    for (std::size_t c = 0; c < Channels_; ++c)
                    {
                        StorageType maxVal = input[(ih0 * W_ + iw0) * Channels_ + c];
                        for (std::size_t ih = ih0; ih < ih1; ++ih)
                        {
                            for (std::size_t iw = iw0; iw < iw1; ++iw)
                            {
                                const StorageType v = input[(ih * W_ + iw) * Channels_ + c];
                                maxVal = (v > maxVal) ? v : maxVal;
                            }
                        }
                        out[c] = maxVal;
                    }
                }
            }
        }

        void forwardImpl(const StorageType* input, StorageType* output, detail::PoolPadTag<false>) const
        {
            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                const std::size_t ihStart = oh * StrideH_;
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    const std::size_t iwStart = ow * StrideW_;
                    const std::size_t outPixelOffset =
                        (oh * OutputWidth + ow) * Channels_;

#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                    for (std::size_t c = 0; c < Channels_; ++c)
                    {
                        const std::size_t firstInIdx =
                            (ihStart * W_ + iwStart) * Channels_ + c;
                        StorageType maxVal = input[firstInIdx];

#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 4
#endif
                        for (std::size_t kh = 0; kh < PoolH_; ++kh)
                        {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 4
#endif
                            for (std::size_t kw = 0; kw < PoolW_; ++kw)
                            {
                                const std::size_t inIdx =
                                    ((ihStart + kh) * W_ + (iwStart + kw)) *
                                    Channels_ + c;
                                if (input[inIdx] > maxVal)
                                {
                                    maxVal = input[inIdx];
                                }
                            }
                        }

                        output[outPixelOffset + c] = maxVal;
                    }
                }
            }
        }
    };

    /**
     * Average pooling with rounded integer divide. Storage is typically
     * int8_t with int32_t accumulator. AccumType must hold at least
     * PoolH * PoolW * (qmax - qmin) without overflow.
     */
    template<
        typename Storage_,
        typename AccumType_,
        std::size_t H_,
        std::size_t W_,
        std::size_t Channels_,
        std::size_t PoolH_,
        std::size_t PoolW_,
        std::size_t StrideH_ = PoolH_,
        std::size_t StrideW_ = PoolW_,
        std::size_t PadTop_ = 0,
        std::size_t PadBottom_ = 0,
        std::size_t PadLeft_ = 0,
        std::size_t PadRight_ = 0>
    struct QAvgPool2D
    {
        typedef Storage_ StorageType;
        typedef AccumType_ AccumulatorType;

        static constexpr std::size_t OutputHeight = (H_ + PadTop_ + PadBottom_ - PoolH_) / StrideH_ + 1;
        static constexpr std::size_t OutputWidth  = (W_ + PadLeft_ + PadRight_ - PoolW_) / StrideW_ + 1;
        static constexpr std::size_t OutputSize   = OutputHeight * OutputWidth * Channels_;
        static constexpr std::size_t InputSize    = H_ * W_ * Channels_;
        static constexpr std::size_t WindowArea   = PoolH_ * PoolW_;
        static constexpr bool Padded = (PadTop_ | PadBottom_ | PadLeft_ | PadRight_) != 0;

        static_assert(H_ + PadTop_ + PadBottom_ >= PoolH_, "Padded input height must be >= pool height.");
        static_assert(W_ + PadLeft_ + PadRight_ >= PoolW_, "Padded input width must be >= pool width.");
        static_assert(StrideH_ > 0 && StrideW_ > 0, "Strides must be > 0.");
        static_assert(PoolH_ > 0 && PoolW_ > 0, "Pool dims must be > 0.");
        static_assert(Channels_ > 0, "Channels must be > 0.");
        static_assert(PadTop_ < PoolH_ && PadBottom_ < PoolH_ && PadLeft_ < PoolW_ && PadRight_ < PoolW_,
                      "Each padding must be below the pool's extent, so every window holds an input tap.");

        StorageType qmin;
        StorageType qmax;

        void forward(const StorageType* input, StorageType* output) const
        {
            forwardImpl(input, output, detail::PoolPadTag<Padded>());
        }

    private:
        void forwardImpl(const StorageType* input, StorageType* output, detail::PoolPadTag<true>) const
        {
            const int32_t lo = static_cast<int32_t>(qmin);
            const int32_t hi = static_cast<int32_t>(qmax);
            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                std::size_t ih0 = 0;
                std::size_t ih1 = 0;
                detail::poolWindow(oh, StrideH_, PadTop_, PoolH_, H_, ih0, ih1);
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    std::size_t iw0 = 0;
                    std::size_t iw1 = 0;
                    detail::poolWindow(ow, StrideW_, PadLeft_, PoolW_, W_, iw0, iw1);
                    const int32_t count = static_cast<int32_t>((ih1 - ih0) * (iw1 - iw0));
                    StorageType* const out = output + (oh * OutputWidth + ow) * Channels_;
                    for (std::size_t c = 0; c < Channels_; ++c)
                    {
                        AccumulatorType sum = static_cast<AccumulatorType>(0);
                        for (std::size_t ih = ih0; ih < ih1; ++ih)
                        {
                            for (std::size_t iw = iw0; iw < iw1; ++iw)
                            {
                                sum += static_cast<AccumulatorType>(input[(ih * W_ + iw) * Channels_ + c]);
                            }
                        }
                        int32_t avg = detail::roundedDivide(static_cast<int32_t>(sum), count);
                        avg = (avg < lo) ? lo : ((avg > hi) ? hi : avg);
                        out[c] = static_cast<StorageType>(avg);
                    }
                }
            }
        }

        void forwardImpl(const StorageType* input, StorageType* output, detail::PoolPadTag<false>) const
        {
            for (std::size_t oh = 0; oh < OutputHeight; ++oh)
            {
                const std::size_t ihStart = oh * StrideH_;
                for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    const std::size_t iwStart = ow * StrideW_;
                    const std::size_t outPixelOffset =
                        (oh * OutputWidth + ow) * Channels_;

#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                    for (std::size_t c = 0; c < Channels_; ++c)
                    {
                        AccumulatorType sum = static_cast<AccumulatorType>(0);
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 4
#endif
                        for (std::size_t kh = 0; kh < PoolH_; ++kh)
                        {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 4
#endif
                            for (std::size_t kw = 0; kw < PoolW_; ++kw)
                            {
                                const std::size_t inIdx =
                                    ((ihStart + kh) * W_ + (iwStart + kw)) *
                                    Channels_ + c;
                                sum += static_cast<AccumulatorType>(input[inIdx]);
                            }
                        }

                        int32_t avg = detail::roundedDivide(
                            static_cast<int32_t>(sum),
                            static_cast<int32_t>(WindowArea));

                        if (avg < static_cast<int32_t>(qmin)) avg = static_cast<int32_t>(qmin);
                        if (avg > static_cast<int32_t>(qmax)) avg = static_cast<int32_t>(qmax);
                        output[outPixelOffset + c] = static_cast<StorageType>(avg);
                    }
                }
            }
        }
    };

    /**
     * Global average pooling: collapse the H and W axes into a single
     * value per channel. Output is a Channels-length vector that can feed
     * a QDense head, replacing the large flatten-to-dense matrix that
     * dominates flash on small CNN models.
     */
    template<
        typename Storage_,
        typename AccumType_,
        std::size_t H_,
        std::size_t W_,
        std::size_t Channels_>
    struct QGlobalAvgPool2D
    {
        typedef Storage_ StorageType;
        typedef AccumType_ AccumulatorType;

        static constexpr std::size_t OutputSize = Channels_;
        static constexpr std::size_t InputSize  = H_ * W_ * Channels_;
        static constexpr std::size_t WindowArea = H_ * W_;

        static_assert(H_ > 0 && W_ > 0 && Channels_ > 0, "All dims must be > 0.");

        StorageType qmin;
        StorageType qmax;

        void forward(const StorageType* input, StorageType* output) const
        {
            for (std::size_t c = 0; c < Channels_; ++c)
            {
                AccumulatorType sum = static_cast<AccumulatorType>(0);
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                for (std::size_t h = 0; h < H_; ++h)
                {
#if !defined(__OPTIMIZE_SIZE__)
#pragma GCC unroll 8
#endif
                    for (std::size_t w = 0; w < W_; ++w)
                    {
                        sum += static_cast<AccumulatorType>(
                            input[(h * W_ + w) * Channels_ + c]);
                    }
                }

                int32_t avg = detail::roundedDivide(
                    static_cast<int32_t>(sum),
                    static_cast<int32_t>(WindowArea));

                if (avg < static_cast<int32_t>(qmin)) avg = static_cast<int32_t>(qmin);
                if (avg > static_cast<int32_t>(qmax)) avg = static_cast<int32_t>(qmax);
                output[c] = static_cast<StorageType>(avg);
            }
        }
    };

} // namespace tinymind
