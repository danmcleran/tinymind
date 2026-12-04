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
 * Quantized batched matrix multiply of two activations, TFLite's int8
 * BATCH_MATMUL (the Q x K^T and weights x V products of an attention layer):
 *
 *   out[b][i][j] = requantize(sum_k (lhs[b][i][k] - zp_lhs) * (rhs[b][k][j] - zp_rhs))
 *
 * with one Requantizer for scale_lhs * scale_rhs / scale_out, the output
 * zero point and the storage range, which is TFLite Micro's reference kernel
 * bit for bit: its sum is exact, and it requantizes with the same
 * MultiplyByQuantizedMultiplier.
 *
 * AdjX: lhs is stored transposed, [b][k][i]. AdjY: rhs is stored
 * transposed, [b][j][k]. Batches: each operand holds either Batches
 * matrices or one, which every batch reads (TFLite's broadcast of a batch
 * dimension of 1).
 *
 * The sum is int32: (255 * 255) * K stays below 2^31 for K up to 33,025.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    template<
        typename Storage_,
        std::size_t Batches_,
        std::size_t M_,
        std::size_t K_,
        std::size_t N_,
        bool AdjX_ = false,
        bool AdjY_ = false,
        bool LhsBroadcast_ = false,
        bool RhsBroadcast_ = false>
    struct QBatchMatMul
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t LhsSize = (LhsBroadcast_ ? 1 : Batches_) * M_ * K_;
        static constexpr std::size_t RhsSize = (RhsBroadcast_ ? 1 : Batches_) * K_ * N_;
        static constexpr std::size_t OutputSize = Batches_ * M_ * N_;

        static_assert(Batches_ > 0 && M_ > 0 && K_ > 0 && N_ > 0, "QBatchMatMul: every dimension must be positive");
        static_assert(sizeof(Storage_) == 1, "QBatchMatMul: the int32 sum is proved for 8-bit storage only");
        static_assert(K_ <= 33025u, "QBatchMatMul: the int32 sum could overflow");

        StorageType lhs_zero_point;
        StorageType rhs_zero_point;
        Requantizer<int32_t, StorageType> output_requantizer;

        void forward(const StorageType* lhs, const StorageType* rhs, StorageType* out) const
        {
            const int32_t zpL = static_cast<int32_t>(lhs_zero_point);
            const int32_t zpR = static_cast<int32_t>(rhs_zero_point);
            const Requantizer<int32_t, StorageType> rq = output_requantizer;
            // Element (i, k) of lhs and (k, j) of rhs, as strides.
            const std::size_t li = AdjX_ ? 1 : K_;
            const std::size_t lk = AdjX_ ? M_ : 1;
            const std::size_t rk = AdjY_ ? 1 : N_;
            const std::size_t rj = AdjY_ ? K_ : 1;
            for (std::size_t b = 0; b < Batches_; ++b)
            {
                const StorageType* l = lhs + (LhsBroadcast_ ? 0 : b * M_ * K_);
                const StorageType* r = rhs + (RhsBroadcast_ ? 0 : b * K_ * N_);
                for (std::size_t i = 0; i < M_; ++i)
                {
                    for (std::size_t j = 0; j < N_; ++j)
                    {
                        int32_t acc = 0;
                        for (std::size_t k = 0; k < K_; ++k)
                        {
                            acc += (static_cast<int32_t>(l[i * li + k * lk]) - zpL)
                                 * (static_cast<int32_t>(r[k * rk + j * rj]) - zpR);
                        }
                        *out++ = rq.apply(acc);
                    }
                }
            }
        }
    };

} // namespace tinymind
