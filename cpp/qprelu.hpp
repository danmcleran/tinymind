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
 * Quantized PReLU (TFLite PRELU semantics): a leaky ReLU whose negative
 * slope alpha is a learned int8 tensor, usually one value per channel.
 *
 *   x       = q_in - zp_in
 *   x >= 0:  out = MultiplyByQuantizedMultiplier(x, m1, s1) + zp_out
 *   x <  0:  out = MultiplyByQuantizedMultiplier(x * (q_alpha - zp_alpha),
 *                                                m2, s2) + zp_out
 *
 * with m1 / s1 encoding scale_in / scale_out and m2 / s2 encoding
 * scale_in * scale_alpha / scale_out, saturated to the output storage, which
 * is TFLite Micro's reference kernel bit for bit. The two branches are two
 * Requantizers carrying the output zero point and the storage range.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    /**
     * PReLU over N values with an alpha of NB values: in[i] meets
     * alpha[i % NB], so NB = C is one slope per channel of an NHWC map, NB = N
     * one per element and NB = 1 one for the whole tensor. out may be in.
     */
    template<
        typename Storage_,
        typename AlphaStorage_,
        std::size_t N_,
        std::size_t NB_>
    struct QPRelu
    {
        typedef Storage_ StorageType;
        typedef AlphaStorage_ AlphaType;

        static constexpr std::size_t Size = N_;
        static constexpr std::size_t BroadcastSize = NB_;

        static_assert(NB_ > 0 && N_ % NB_ == 0, "alpha's size must divide the input's.");

        StorageType input_zero_point;
        AlphaType alpha_zero_point;
        Requantizer<int32_t, StorageType> positive;
        Requantizer<int32_t, StorageType> negative;

        void forward(const StorageType* in, const AlphaType* alpha, StorageType* out) const
        {
            const int32_t zp = static_cast<int32_t>(input_zero_point);
            const int32_t zpAlpha = static_cast<int32_t>(alpha_zero_point);
            const Requantizer<int32_t, StorageType> pos = positive;
            const Requantizer<int32_t, StorageType> neg = negative;
            for (std::size_t base = 0; base < N_; base += NB_)
            {
                for (std::size_t c = 0; c < NB_; ++c)
                {
                    const int32_t x = static_cast<int32_t>(in[base + c]) - zp;
                    out[base + c] = (x >= 0) ? pos.apply(x)
                                             : neg.apply(x * (static_cast<int32_t>(alpha[c]) - zpAlpha));
                }
            }
        }
    };

} // namespace tinymind
