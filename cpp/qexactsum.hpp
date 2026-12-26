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
 * The weight layers' path for sums that their accumulator may not hold.
 *
 * A weight layer sums bias + weight * (input - zero point) in
 * LayerSum<Input, Accum>::type. For int8 layers that is int32_t, which holds
 * 65,793 products of the largest magnitude, and fewer once the bias takes
 * its share. The number of products is known at compile time and the biases
 * are not: they can come from a weight blob or from on-device training. So
 * every forward() calls needsExactForward() first. It is false when every bias
 * leaves room for the layer's largest possible sum of products and every
 * requantizer's shift is one that its fast form handles. The layer's own
 * kernel then runs, whose sums and shifts cannot overflow. Otherwise
 * exactForward() computes the layer with a 64-bit sum, slowly, and limits
 * each sum to the accumulator. A layer with more products than its
 * accumulator holds always takes that path.
 *
 * One exactForward() serves every shape, so that it costs its code size once
 * per set of storage types. It finishes the output pixels in order and reads
 * only the current pixel's window, so a layer whose output may overlap its
 * input (qoverlap.hpp, qbanded.hpp) may still do so.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {
    namespace detail {

        /** The geometry of a weight layer: NHWC input, [filters][kh][kw][channels / groups] weights. */
        struct SumShape
        {
            std::size_t height;
            std::size_t width;
            std::size_t channels;
            std::size_t kernelHeight;
            std::size_t kernelWidth;
            std::size_t strideH;
            std::size_t strideW;
            std::size_t dilationH;
            std::size_t dilationW;
            std::size_t padTop;
            std::size_t padLeft;
            std::size_t outputHeight;
            std::size_t outputWidth;
            std::size_t filters;
            std::size_t groups;
            bool requantizerPerFilter;
            bool transposed;
            // Palettized weights only (see WeightArray).
            std::size_t tableBits;
            std::size_t elementsPerTable;
            std::size_t tableStride;
        };

        /** Element i of a layer's weights. WeightArray<Storage>::ExactTag selects how it is read. */
        template<typename ExactTag>
        struct ExactWeight
        {
            static int32_t at(typename WeightArray<ExactTag>::pointer weights, const SumShape&, std::size_t i)
            {
                return static_cast<int32_t>(WeightArray<ExactTag>::at(weights, i));
            }
        };

        /**
         * How large a bias may be next to Count_ products of a WeightStorage_
         * weight and an Input_ value less its zero point.
         */
        template<typename Input_, typename WeightStorage_, typename Accum_, std::size_t Count_>
        struct BiasRoom
        {
            typedef typename LayerSum<Input_, Accum_>::type SumType;

            static constexpr uint64_t largestSum =
                (static_cast<uint64_t>(1) << (8u * sizeof(SumType) - 1u)) - 1u;
            static constexpr uint64_t largestAccum =
                (static_cast<uint64_t>(1) << (8u * sizeof(Accum_) - 1u)) - 1u;
            static constexpr uint64_t largestProduct =
                WeightArray<WeightStorage_>::largestMagnitude * StorageMagnitude<Input_>::difference;

            // The products alone can overflow, whatever the bias.
            static constexpr bool none = Count_ > largestSum / largestProduct;
            static constexpr uint64_t room = none ? 0u : largestSum - Count_ * largestProduct;
            // Every bias fits.
            static constexpr bool all = !none && (room >= largestAccum) && (sizeof(SumType) > sizeof(Accum_));

            /** The largest 2^k - 1 that is at most x. */
            static constexpr uint64_t ones(uint64_t x)
            {
                uint64_t m = largestSum;
                while (m > x)
                {
                    m >>= 1;
                }
                return m;
            }

            // Biases from -limit - 1 to limit fit.
            static constexpr Accum_ limit = static_cast<Accum_>(ones((room < largestAccum) ? room : largestAccum));
        };

        /** The type that holds the sum of a layer's products without its bias: int64_t past what Accum_ holds. */
        template<bool Wide, typename Sum>
        struct WideOr
        {
            typedef Sum type;
        };

        template<typename Sum>
        struct WideOr<true, Sum>
        {
            typedef int64_t type;
        };

        template<typename Input_, typename WeightStorage_, typename Accum_, std::size_t Count_>
        struct ProductSumType
            : WideOr<BiasRoom<Input_, WeightStorage_, Accum_, Count_>::none, typename LayerSum<Input_, Accum_>::type>
        {
        };

        /**
         * Whether every bias lies in [-limit - 1, limit], for a limit of the
         * form 2^k - 1. The biases' magnitudes are ORed, which needs no
         * branch per bias and is exact for such a limit.
         */
        template<typename Accum>
        TINYMIND_NOINLINE bool biasesFit(const Accum* biases, std::size_t count, Accum limit)
        {
            Accum bits = 0;
            for (std::size_t i = 0; i < count; ++i)
            {
                const Accum b = biases[i];
                bits |= (b < 0) ? static_cast<Accum>(~b) : b;
            }
            return bits <= limit;
        }

        /**
         * Whether every shift lies in [-32, 31], where RequantizerInRange is
         * defined: a shift plus 32 has a bit above the sixth exactly when it
         * does not.
         */
        template<typename Accum, typename Output>
        TINYMIND_NOINLINE bool shiftsFit(const Requantizer<Accum, Output>* requantizers, std::size_t count)
        {
            uint32_t shifts = 0;
            for (std::size_t i = 0; i < count; ++i)
            {
                shifts |= static_cast<uint32_t>(requantizers[i].shift) + 32u;
            }
            return shifts <= 63u;
        }

        /** biasesFit() and shiftsFit() in one loop. */
        template<typename Accum, typename Output>
        TINYMIND_NOINLINE bool biasesAndShiftsFit(const Accum* biases, const Requantizer<Accum, Output>* requantizers,
                                                  std::size_t count, Accum limit)
        {
            Accum bits = 0;
            uint32_t shifts = 0;
            for (std::size_t i = 0; i < count; ++i)
            {
                const Accum b = biases[i];
                bits |= (b < 0) ? static_cast<Accum>(~b) : b;
                shifts |= static_cast<uint32_t>(requantizers[i].shift) + 32u;
            }
            return (bits <= limit) && (shifts <= 63u);
        }

        /**
         * Whether a layer has to take exactForward(): see the top of this
         * file. PerFilter says whether it has a requantizer for each of its
         * count filters or one for all.
         */
        template<typename Room, bool PerFilter, typename Accum, typename Output>
        inline bool needsExactForward(const Accum* biases, const Requantizer<Accum, Output>* requantizers,
                                      std::size_t count)
        {
            if (Room::none)
            {
                return true;
            }
            if (!Room::all && (biases != nullptr))
            {
                return PerFilter ? !biasesAndShiftsFit<Accum, Output>(biases, requantizers, count, +Room::limit)
                                 : (((static_cast<uint32_t>(requantizers->shift) + 32u) > 63u) ||
                                    !biasesFit<Accum>(biases, count, +Room::limit));
            }
            return PerFilter ? !shiftsFit<Accum, Output>(requantizers, count)
                             : ((static_cast<uint32_t>(requantizers->shift) + 32u) > 63u);
        }

        // The 64-bit requantizer limits its shift itself.
        template<typename Room, bool PerFilter, typename Output>
        inline bool needsExactForward(const int64_t* biases, const Requantizer<int64_t, Output>*, std::size_t count)
        {
            return Room::none ||
                   (!Room::all && (biases != nullptr) && !biasesFit<int64_t>(biases, count, +Room::limit));
        }

        /** sum + bias, limited to Accum. |sum| < 2^62. */
        template<typename Accum>
        inline Accum addBias(int64_t sum, Accum bias)
        {
            const int64_t rail = static_cast<int64_t>(1) << 62;
            const int64_t b = static_cast<int64_t>(bias);
            if (b >= rail)
            {
                // The result is above 0: count down from the largest value.
                const int64_t space = INT64_MAX - b;
                return SumLimit<Accum>::of((sum > space) ? INT64_MAX : sum + b);
            }
            if (b < -rail)
            {
                const int64_t space = INT64_MIN - b;
                return SumLimit<Accum>::of((sum < space) ? INT64_MIN : sum + b);
            }
            return SumLimit<Accum>::of(sum + b);
        }

        /** sum + biases[i], limited to Accum; biases may be nullptr. */
        template<typename Accum>
        inline Accum biasedSum(int64_t sum, const Accum* biases, std::size_t i)
        {
            return (biases != nullptr) ? addBias<Accum>(sum, biases[i]) : SumLimit<Accum>::of(sum);
        }

        /**
         * The input row (or column) that tap k of output o reads, or size when
         * there is none: a tap in the padding, or, transposed, one that falls
         * between input rows.
         */
        TINYMIND_COLD inline std::size_t exactSource(std::size_t o, std::size_t k, std::size_t stride, std::size_t dilation,
                                       std::size_t pad, std::size_t size, bool transposed)
        {
            const std::size_t from = transposed ? o + pad : o * stride + k * dilation;
            const std::size_t less = transposed ? k : pad;
            if (from < less)
            {
                return size;
            }
            std::size_t source = from - less;
            if (transposed)
            {
                if (source % stride != 0)
                {
                    return size;
                }
                source /= stride;
            }
            return (source < size) ? source : size;
        }

        /** Any weight layer, with exact sums: see the top of this file. */
        template<typename ExactTag, typename Input, typename Accum, typename Output>
        TINYMIND_NOINLINE TINYMIND_COLD void exactForward(const SumShape& shape, const Input* input, Output* output,
                                                          typename WeightArray<ExactTag>::pointer weights,
                                                          const Accum* biases, Input zeroPoint, const Requantizer<Accum, Output>* requantizers)
        {
            const std::size_t groupChannels = shape.channels / shape.groups;
            const std::size_t filtersPerGroup = shape.filters / shape.groups;
            for (std::size_t oh = 0; oh < shape.outputHeight; ++oh)
            {
                for (std::size_t ow = 0; ow < shape.outputWidth; ++ow)
                {
                    std::size_t w = 0;
                    for (std::size_t f = 0; f < shape.filters; ++f)
                    {
                        const std::size_t channel0 = (f / filtersPerGroup) * groupChannels;
                        int64_t sum = 0;
                        for (std::size_t kh = 0; kh < shape.kernelHeight; ++kh)
                        {
                            const std::size_t iy = exactSource(oh, kh, shape.strideH, shape.dilationH, shape.padTop,
                                                               shape.height, shape.transposed);
                            for (std::size_t kw = 0; kw < shape.kernelWidth; ++kw, w += groupChannels)
                            {
                                const std::size_t ix = exactSource(ow, kw, shape.strideW, shape.dilationW,
                                                                   shape.padLeft, shape.width, shape.transposed);
                                if (iy == shape.height || ix == shape.width)
                                {
                                    continue;
                                }
                                const Input* const x = input + (iy * shape.width + ix) * shape.channels + channel0;
                                for (std::size_t c = 0; c < groupChannels; ++c)
                                {
                                    sum += static_cast<int64_t>(ExactWeight<ExactTag>::at(weights, shape, w + c)) *
                                           (static_cast<int32_t>(x[c]) - static_cast<int32_t>(zeroPoint));
                                }
                            }
                        }
                        const Accum bias = (biases != nullptr) ? biases[f] : static_cast<Accum>(0);
                        *output++ = requantizers[shape.requantizerPerFilter ? f : 0].apply(addBias<Accum>(sum, bias));
                    }
                }
            }
        }

    } // namespace detail
} // namespace tinymind
