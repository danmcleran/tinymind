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
 * Quantized token embedding lookup (gather).
 *
 * The first layer of a transformer: maps a sequence of integer token ids
 * into a sequence of int8 embedding vectors by gathering rows from a
 * caller-owned weight table. This is the int8 counterpart of PyTorch's
 * nn.Embedding / a tf.gather over a [VocabSize, EmbeddingDim] matrix.
 *
 * Type contract:
 *
 *   WeightStorage = int8_t   embedding table, asymmetric-affine quantized
 *                            (table_zero_point baked into the optional
 *                            requantizer; symmetric tables use zp = 0)
 *   OutputStorage = int8_t   activation grid handed to the next layer
 *
 * Layout:
 *
 *   table   row-major [VocabSize * EmbeddingDim]
 *   tokens  length seq_len, each in [0, VocabSize)
 *   output  row-major [seq_len * EmbeddingDim]
 *
 * Two operating modes:
 *
 *   requantizer == nullptr : pure gather/copy. Use when the embedding table
 *                            already lives on the OUTPUT activation grid
 *                            (the common case -- the embedding defines the
 *                            grid the rest of the network calibrates to).
 *
 *   requantizer != nullptr : each gathered code is rescaled from the table
 *                            grid onto the output grid. Use when the table
 *                            and the downstream activations were calibrated
 *                            with different (scale, zero_point).
 *
 * A token id outside [0, VocabSize) names no row of the table. Its output row
 * is filled with the code for 0 (the requantizer's zero point, or 0 without a
 * requantizer) and forward() returns false; the other tokens are looked up as
 * usual.
 *
 * Pure integer at runtime; no float, no <cmath>, no stdlib. Safe to compile
 * in the freestanding (FLOAT=0, STD=0) configuration.
 */

namespace tinymind {

    template<
        typename WeightStorage_,
        typename OutputStorage_,
        std::size_t VocabSize_,
        std::size_t EmbeddingDim_>
    struct QEmbedding
    {
        typedef WeightStorage_ WeightType;
        typedef OutputStorage_ OutputType;

        static constexpr std::size_t VocabSize = VocabSize_;
        static constexpr std::size_t EmbeddingDim = EmbeddingDim_;

        const WeightType* table;
        const Requantizer<int32_t, OutputType>* requantizer;

        /** Returns true if every token id was in [0, VocabSize). */
        bool forward(const int32_t* tokens, std::size_t seq_len,
                     OutputType* output) const
        {
            // Snapshot the fields into locals. Every output store is an int8_t write,
            // which may alias *this and the requantizer, so member reads inside the
            // loops would be reloaded once per element.
            const WeightType* const embeddingTable = table;
            const Requantizer<int32_t, OutputType>* const rqPtr = requantizer;
            const Requantizer<int32_t, OutputType> rq = (rqPtr != nullptr)
                ? *rqPtr
                : Requantizer<int32_t, OutputType>();

            const OutputType zero = (rqPtr != nullptr) ? rq.zero_point : static_cast<OutputType>(0);
            bool known = true;

            for (std::size_t t = 0; t < seq_len; ++t)
            {
                // A negative id is a large unsigned one.
                const uint32_t id = static_cast<uint32_t>(tokens[t]);
                OutputType* out_row = output + t * EmbeddingDim_;

                if (id >= VocabSize_)
                {
                    known = false;
                    for (std::size_t e = 0; e < EmbeddingDim_; ++e)
                    {
                        out_row[e] = zero;
                    }
                    continue;
                }

                const WeightType* row = embeddingTable + static_cast<std::size_t>(id) * EmbeddingDim_;

                if (rqPtr != nullptr)
                {
                    for (std::size_t e = 0; e < EmbeddingDim_; ++e)
                    {
                        out_row[e] = rq.apply(
                            static_cast<int32_t>(row[e]));
                    }
                }
                else
                {
                    for (std::size_t e = 0; e < EmbeddingDim_; ++e)
                    {
                        out_row[e] = static_cast<OutputType>(row[e]);
                    }
                }
            }

            return known;
        }

        static_assert(VocabSize_ > 0 && EmbeddingDim_ > 0, "QEmbedding: the table must have rows and columns.");
        static_assert(VocabSize_ <= 0x7FFFFFFFu, "QEmbedding: a token id is an int32_t.");
    };

} // namespace tinymind
