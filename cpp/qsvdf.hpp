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
 * TFLite Micro's integer reference kernel bit for bit.
 *
 * With NumFilters = NumUnits * Rank, one call does:
 *
 *   1. Shift every filter's history one place towards the oldest end.
 *   2. For each filter f, the newest history entry becomes
 *        state_zp + clampS(MBQM(sum_j Wf[f][j] * (x[j] - x_zp),
 *                               feature_multiplier, feature_shift))
 *      where clampS clamps to the state type's range. With an int8 state the
 *      sum is stored as int8 and wraps when it leaves [-128, 127], as TFLite
 *      Micro's kernel does; with an int16 state the zero point is 0.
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
 * Steps 3 and 4 sum in 32 bits, as TFLite Micro does. With an int16 state
 * three full-scale entries of history pass that, and the sum then wraps: the
 * output is TFLite Micro's, but not the exact one. The code generator warns
 * about a model whose weights allow it. A larger time weight or state scale
 * at conversion keeps the sum in range.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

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
            const StateStorage_ initial = static_cast<StateStorage_>((sizeof(StateStorage_) == 1) ? state_zero_point : 0);
            for (std::size_t k = 0; k < StateSize; ++k)
            {
                state[k] = initial;
            }
        }

        void forward(const Storage_* x, StateStorage_* state, Storage_* out) const
        {
            const int32_t state_min = (sizeof(StateStorage_) == 1) ? -128 : -32768;
            const int32_t state_max = (sizeof(StateStorage_) == 1) ? 127 : 32767;

            for (std::size_t k = 0; k + 1 < StateSize; ++k)
            {
                state[k] = state[k + 1];
            }

            for (std::size_t f = 0; f < NumFilters; ++f)
            {
                const int8_t* w = feature_weights + f * NumInputs_;
                int32_t acc = 0;
                for (std::size_t j = 0; j < NumInputs_; ++j)
                {
                    acc += static_cast<int32_t>(w[j]) * (static_cast<int32_t>(x[j]) - input_zero_point);
                }
                int32_t v = multiplyByQuantizedMultiplier(acc, feature_multiplier, feature_shift);
                v = (v < state_min) ? state_min : ((v > state_max) ? state_max : v);
                state[f * MemorySize_ + MemorySize_ - 1] = static_cast<StateStorage_>(state_zero_point + v);
            }

            for (std::size_t u = 0; u < NumUnits_; ++u)
            {
                // Unsigned, so that a sum past int32 wraps as TFLite Micro's
                // does instead of being undefined.
                const std::size_t first = u * Rank_ * MemorySize_;
                uint32_t acc = static_cast<uint32_t>(biases[u]);
                for (std::size_t k = first; k < first + Rank_ * MemorySize_; ++k)
                {
                    acc += static_cast<uint32_t>(static_cast<int32_t>(time_weights[k]) *
                                                 (static_cast<int32_t>(state[k]) - state_zero_point));
                }
                const int32_t y = multiplyByQuantizedMultiplier(static_cast<int32_t>(acc), output_multiplier, output_shift);
                const int32_t lowest = -128 - output_zero_point;
                const int32_t highest = 127 - output_zero_point;
                out[u] = static_cast<Storage_>(((y < lowest) ? lowest : ((y > highest) ? highest : y)) + output_zero_point);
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
