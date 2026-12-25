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
#include "qactivations.hpp"
#include "qexactsum.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Quantized LSTM over a whole sequence, TFLite's int8
 * UNIDIRECTIONAL_SEQUENCE_LSTM (what TFLiteConverter writes for a Keras
 * LSTM layer): int8 input, hidden state and output, int8 weights, int32
 * biases, and int16 gates and cell state. It is TFLite Micro's integer
 * kernel bit for bit, not the int8-LUT arithmetic of QLSTMCell.
 *
 * One time step, for each gate G in {i, f, g, o} and hidden unit h:
 *
 *   in_G[h]  = clamp16(MBQM(bias_G[h] + sum_j Wx_G[h][j] * (x[j] - x_zp),
 *                           input_multiplier[G], input_shift[G]))
 *   rec_G[h] = clamp16(MBQM(sum_k Wh_G[h][k] * (h_prev[k] - h_zp),
 *                           recurrent_multiplier[G], recurrent_shift[G]))
 *   pre_G[h] = clamp16(in_G[h] + rec_G[h])            (Q3.12)
 *
 *   i, f, o  = qSigmoidInt16(pre, 3, 0)               (Q0.15)
 *   g        = qTanhInt16(pre, 3, 0)                  (Q0.15)
 *
 *   c[h] = clamp16(clamp16(MBQM(f * c[h], forget_cell_*))
 *                + clamp16(MBQM(i * g, input_cell_*)))
 *          clipped to [-cell_clip, cell_clip] when cell_clip > 0
 *   h[h] = clamp8(h_zp + MBQM(o * qTanhInt16(c[h], cell_tanh_*), output_*))
 *
 * MBQM is multiplyByQuantizedMultiplier (shift > 0 shifts right). The
 * products of two int16 values stay below 2^30, and the sums are int32.
 * The cell state's scale is a power of two, 2^p; TFLite Micro rescales it
 * into tanh's Q3.12 input with cell_tanh_multiplier = 3 << (12 + p) and
 * shift 0 when 12 + p >= 0, else multiplier 3 and shift -(12 + p).
 *
 * forward() runs TimeSteps steps from the state TFLite Micro starts from
 * (h = h_zp, c = 0) and writes every step's hidden state, [T][H], as the
 * TFLite op does (a Keras LSTM without return_sequences reads the last
 * row). step() advances caller-owned state by one time step, for a model
 * that streams.
 *
 * Weights are gate-major in the order {i, f, g, o}:
 * input_weights[G][h][j], recurrent_weights[G][h][k], biases[G][h].
 * Scratch is 4 * NumHidden int16 values on the stack.
 *
 * Pure integer at runtime; freestanding-safe.
 */

namespace tinymind {

    template<
        typename Storage_,
        std::size_t NumInputs_,
        std::size_t NumHidden_,
        std::size_t TimeSteps_>
    struct QLSTMSequence
    {
        typedef Storage_ StorageType;

        static constexpr std::size_t NumInputs  = NumInputs_;
        static constexpr std::size_t NumHidden  = NumHidden_;
        static constexpr std::size_t TimeSteps  = TimeSteps_;
        static constexpr std::size_t NumGates   = 4;
        static constexpr std::size_t InputSize  = TimeSteps_ * NumInputs_;
        static constexpr std::size_t OutputSize = TimeSteps_ * NumHidden_;

        static_assert(sizeof(Storage_) == 1 && static_cast<Storage_>(-1) < 0,
                      "QLSTMSequence: int8 activations only");
        static_assert(NumInputs_ > 0 && NumHidden_ > 0 && TimeSteps_ > 0,
                      "QLSTMSequence: dimensions must be positive");
        static_assert(NumInputs_ <= detail::WeightedSum<int32_t, int8_t, int8_t>::maxCount &&
                      NumHidden_ <= detail::WeightedSum<int32_t, int8_t, int8_t>::maxCount,
                      "QLSTMSequence: an int32 sum cannot hold this many products");

        const int8_t*  input_weights;       // [4][NumHidden][NumInputs]
        const int8_t*  recurrent_weights;   // [4][NumHidden][NumHidden]
        const int32_t* biases;              // [4][NumHidden]

        int32_t input_zero_point;
        int32_t hidden_zero_point;

        int32_t input_multiplier[4];
        int32_t input_shift[4];
        int32_t recurrent_multiplier[4];
        int32_t recurrent_shift[4];

        int32_t forget_cell_multiplier;
        int32_t forget_cell_shift;
        int32_t input_cell_multiplier;
        int32_t input_cell_shift;
        int32_t cell_tanh_multiplier;
        int32_t cell_tanh_shift;
        int32_t output_multiplier;
        int32_t output_shift;
        int32_t cell_clip;                  // 0: no clipping

        static int32_t clamp16(const int32_t v)
        {
            return (v < -32768) ? -32768 : ((v > 32767) ? 32767 : v);
        }

        void reset(Storage_* hidden, int16_t* cell) const
        {
            for (std::size_t h = 0; h < NumHidden_; ++h)
            {
                hidden[h] = static_cast<Storage_>(detail::int8ZeroPoint(hidden_zero_point));
                cell[h] = 0;
            }
        }

        void step(const Storage_* x, Storage_* hidden, int16_t* cell) const
        {
            int16_t gates[NumGates * NumHidden_];
            // The sums' bounds rest on int8 zero points.
            const int32_t input_zp = detail::int8ZeroPoint(input_zero_point);
            const int32_t hidden_zp = detail::int8ZeroPoint(hidden_zero_point);

            for (std::size_t g = 0; g < NumGates; ++g)
            {
                const int8_t* wx = input_weights + g * NumHidden_ * NumInputs_;
                const int8_t* wh = recurrent_weights + g * NumHidden_ * NumHidden_;
                for (std::size_t h = 0; h < NumHidden_; ++h)
                {
                    int32_t acc_x = 0;
                    for (std::size_t j = 0; j < NumInputs_; ++j)
                    {
                        acc_x += static_cast<int32_t>(wx[h * NumInputs_ + j])
                               * (static_cast<int32_t>(x[j]) - input_zp);
                    }
                    acc_x = detail::addBias<int32_t>(acc_x, biases[g * NumHidden_ + h]);
                    int32_t acc_h = 0;
                    for (std::size_t k = 0; k < NumHidden_; ++k)
                    {
                        acc_h += static_cast<int32_t>(wh[h * NumHidden_ + k])
                               * (static_cast<int32_t>(hidden[k]) - hidden_zp);
                    }
                    const int32_t pre = clamp16(
                        clamp16(multiplyByQuantizedMultiplier(acc_x, input_multiplier[g], input_shift[g]))
                        + clamp16(multiplyByQuantizedMultiplier(acc_h, recurrent_multiplier[g], recurrent_shift[g])));
                    gates[g * NumHidden_ + h] = (g == 2)
                        ? qTanhInt16(static_cast<int16_t>(pre), 3, 0)
                        : qSigmoidInt16(static_cast<int16_t>(pre), 3, 0);
                }
            }

            for (std::size_t h = 0; h < NumHidden_; ++h)
            {
                const int32_t i_gate = gates[h];
                const int32_t f_gate = gates[NumHidden_ + h];
                const int32_t g_gate = gates[2 * NumHidden_ + h];
                const int32_t o_gate = gates[3 * NumHidden_ + h];

                const int32_t kept = clamp16(multiplyByQuantizedMultiplier(
                    f_gate * static_cast<int32_t>(cell[h]), forget_cell_multiplier, forget_cell_shift));
                const int32_t added = clamp16(multiplyByQuantizedMultiplier(
                    i_gate * g_gate, input_cell_multiplier, input_cell_shift));
                int32_t c = clamp16(kept + added);
                if (cell_clip > 0)
                {
                    c = (c > cell_clip) ? cell_clip : ((c < -cell_clip) ? -cell_clip : c);
                }
                cell[h] = static_cast<int16_t>(c);

                const int32_t t = qTanhInt16(static_cast<int16_t>(c), cell_tanh_multiplier, cell_tanh_shift);
                int32_t out = detail::limitedSum<int32_t>(
                    multiplyByQuantizedMultiplier(o_gate * t, output_multiplier, output_shift), hidden_zp);
                out = (out < -128) ? -128 : ((out > 127) ? 127 : out);
                hidden[h] = static_cast<Storage_>(out);
            }
        }

        void forward(const Storage_* x, Storage_* out) const
        {
            Storage_ hidden[NumHidden_];
            int16_t cell[NumHidden_];
            reset(hidden, cell);
            for (std::size_t t = 0; t < TimeSteps_; ++t)
            {
                step(x + t * NumInputs_, hidden, cell);
                for (std::size_t h = 0; h < NumHidden_; ++h)
                {
                    out[t * NumHidden_ + h] = hidden[h];
                }
            }
        }
    };

} // namespace tinymind
