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
 * Quantized SVDF (singular value decomposition filter), TFLite's int8 SVDF
 * op: a rank-R factorization of a fully connected layer over the last
 * MemorySize input frames, as in the keyword-spotting models TFLite Micro
 * benchmarks. Each call consumes one input frame and keeps a history of
 * MemorySize values per filter in a caller-owned state, as TFLite Micro
 * keeps its variable activation-state tensor between Invoke() calls. It is
 * TFLite Micro's integer reference kernel bit for bit wherever that kernel's
 * int32 sums and stored history values fit their types. Where one does not,
 * TFLite Micro's wraps, and this one takes the nearest value that fits.
 *
 * With NumFilters = NumUnits * Rank, one call does:
 *
 *   1. Shift every filter's history one place towards the oldest end.
 *   2. For each filter f, the newest history entry becomes
 *        clampS(state_zp + clampS(MBQM(sum_j Wf[f][j] * (x[j] - x_zp),
 *                                      feature_multiplier, feature_shift)))
 *      where clampS clamps to the state type's range. TFLite Micro leaves out
 *      the outer clamp: with an int8 state it stores -50 - 128 as 78, which
 *      then stays in the history for MemorySize frames. An int16 state's zero
 *      point is 0, whatever state_zero_point says.
 *   3. For each filter f, t[f] = sum_m Wt[f][m] * (state[f][m] - state_zp).
 *   4. For each unit u,
 *        y[u] = clamp8(MBQM(bias[u] + sum_r t[u * Rank + r],
 *                           output_multiplier, output_shift) + y_zp).
 *
 * TFLite Micro applies no fused activation in its int8 kernel, so neither
 * does this one. MBQM is multiplyByQuantizedMultiplier (shift > 0 shifts
 * right).
 *
 * Layout: feature_weights[f][j] (int8), time_weights[f][m] (the state's
 * type, oldest entry first), biases[u] (int32), state[f][m] (oldest first).
 * reset() writes TFLite Micro's initial state: the zero point for an int8
 * state, 0 for an int16 state.
 *
 * The sum in step 4, bias included, is formed exactly and then limited to
 * int32 once. TFLite Micro sums in int32, which three full-scale entries of
 * an int16 history pass; its output is then wrong, and differs from this
 * one's. The code generator warns about a model whose weights allow it. A
 * larger time weight or state scale at conversion keeps the sum in range.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    namespace qsvdf_detail {

        // The type a sum of products is formed in: int32 where every one fits.
        template<bool FitsInt32>
        struct SumType
        {
            typedef int64_t type;
        };

        template<>
        struct SumType<true>
        {
            typedef int32_t type;
        };

        // Products of at most 128 * 255, an int8 weight times a value minus
        // its zero point, that an int32 sum holds.
        constexpr std::size_t kMaxInt8Products = 0x7FFFFFFFu / (128u * 255u);

        // The sums' bounds rest on int8 zero points, which QSVDF holds in
        // int32 fields: one outside int8 counts as the nearest int8 value.
        inline int32_t int8ZeroPoint(int32_t zp)
        {
            return (zp < -128) ? -128 : ((zp > 127) ? 127 : zp);
        }

    } // namespace qsvdf_detail

    template<
        typename Storage_,
        typename StateStorage_,
        std::size_t NumInputs_,
        std::size_t NumUnits_,
        std::size_t Rank_,
        std::size_t MemorySize_>
    struct QSVDF
    {
        static_assert(sizeof(Storage_) == 1 && static_cast<Storage_>(-1) < 0,
                      "QSVDF: int8 input and output only");
        static_assert((sizeof(StateStorage_) == 1 || sizeof(StateStorage_) == 2) && static_cast<StateStorage_>(-1) < 0,
                      "QSVDF: the state is int8 or int16");
        static_assert(NumInputs_ > 0 && NumUnits_ > 0 && Rank_ > 0 && MemorySize_ > 0,
                      "QSVDF: dimensions must be positive");

        typedef Storage_ StorageType;
        typedef StateStorage_ StateType;
        static constexpr std::size_t InputSize = NumInputs_;
        static constexpr std::size_t OutputSize = NumUnits_;
        static constexpr std::size_t NumFilters = NumUnits_ * Rank_;
        static constexpr std::size_t StateSize = NumFilters * MemorySize_;

        typedef typename qsvdf_detail::SumType<(NumInputs_ <= qsvdf_detail::kMaxInt8Products)>::type FeatureSumType;
        typedef typename qsvdf_detail::SumType<(sizeof(StateStorage_) == 1) &&
            (Rank_ * MemorySize_ <= qsvdf_detail::kMaxInt8Products)>::type HistorySumType;

        const int8_t* feature_weights;        // [NumFilters][NumInputs]
        const StateStorage_* time_weights;    // [NumFilters][MemorySize]
        const int32_t* biases;                // [NumUnits]
        int32_t input_zero_point;
        int32_t state_zero_point;
        int32_t output_zero_point;
        int32_t feature_multiplier;
        int32_t feature_shift;
        int32_t output_multiplier;
        int32_t output_shift;

        void reset(StateStorage_* state) const
        {
            const StateStorage_ initial = static_cast<StateStorage_>((sizeof(StateStorage_) == 1) ? qsvdf_detail::int8ZeroPoint(state_zero_point) : 0);
            for (std::size_t k = 0; k < StateSize; ++k)
            {
                state[k] = initial;
            }
        }

        void forward(const Storage_* x, StateStorage_* state, Storage_* out) const
        {
            const int32_t state_min = (sizeof(StateStorage_) == 1) ? -128 : -32768;
            const int32_t state_max = (sizeof(StateStorage_) == 1) ? 127 : 32767;
            const int32_t state_zp = (sizeof(StateStorage_) == 1) ? qsvdf_detail::int8ZeroPoint(state_zero_point) : 0;
            const int32_t input_zp = qsvdf_detail::int8ZeroPoint(input_zero_point);
            const int32_t output_zp = qsvdf_detail::int8ZeroPoint(output_zero_point);

            for (std::size_t k = 0; k + 1 < StateSize; ++k)
            {
                state[k] = state[k + 1];
            }

            for (std::size_t f = 0; f < NumFilters; ++f)
            {
                const int8_t* w = feature_weights + f * NumInputs_;
                FeatureSumType acc = 0;
                for (std::size_t j = 0; j < NumInputs_; ++j)
                {
                    acc += static_cast<int32_t>(w[j]) * (static_cast<int32_t>(x[j]) - input_zp);
                }
                int32_t v = multiplyByQuantizedMultiplier(detail::SumLimit<int32_t>::of(acc), feature_multiplier, feature_shift);
                v = (v < state_min) ? state_min : ((v > state_max) ? state_max : v);
                v += state_zp;
                v = (v < state_min) ? state_min : ((v > state_max) ? state_max : v);
                state[f * MemorySize_ + MemorySize_ - 1] = static_cast<StateStorage_>(v);
            }

            for (std::size_t u = 0; u < NumUnits_; ++u)
            {
                const std::size_t first = u * Rank_ * MemorySize_;
                HistorySumType sum = 0;
                for (std::size_t k = first; k < first + Rank_ * MemorySize_; ++k)
                {
                    sum += static_cast<int32_t>(time_weights[k]) * (static_cast<int32_t>(state[k]) - state_zp);
                }
                const int32_t acc = detail::SumLimit<int32_t>::of(static_cast<int64_t>(biases[u]) + sum);
                const int32_t y = multiplyByQuantizedMultiplier(acc, output_multiplier, output_shift);
                const int32_t lowest = -128 - output_zp;
                const int32_t highest = 127 - output_zp;
                out[u] = static_cast<Storage_>(((y < lowest) ? lowest : ((y > highest) ? highest : y)) + output_zp);
            }
        }
    };

#if TINYMIND_CPLUSPLUS < 201703L
    template<typename S, typename T, std::size_t I, std::size_t U, std::size_t R, std::size_t M>
    constexpr std::size_t QSVDF<S, T, I, U, R, M>::InputSize;
    template<typename S, typename T, std::size_t I, std::size_t U, std::size_t R, std::size_t M>
    constexpr std::size_t QSVDF<S, T, I, U, R, M>::OutputSize;
    template<typename S, typename T, std::size_t I, std::size_t U, std::size_t R, std::size_t M>
    constexpr std::size_t QSVDF<S, T, I, U, R, M>::NumFilters;
    template<typename S, typename T, std::size_t I, std::size_t U, std::size_t R, std::size_t M>
    constexpr std::size_t QSVDF<S, T, I, U, R, M>::StateSize;
#endif

} // namespace tinymind
