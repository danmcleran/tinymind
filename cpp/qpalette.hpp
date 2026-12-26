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
#include "include/simd/simd_dispatch.hpp"
#include "qaffine.hpp"
#include "qconv2d.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Palettized (lookup-table compressed) int8 weights.
 *
 * Each weight is stored as a Bits-wide index (1 to 7 bits) into a small
 * table of int8 values: one table for the whole tensor, or one per output
 * channel. The values in the tables are ordinary int8 weight codes on the
 * layer's own (per-channel) scales, so a palettized layer computes exactly
 * what the int8 layer computes with the decoded weights: the biases and
 * requantizers do not change. A model whose weights have been clustered to
 * at most 2^Bits distinct values per channel loses nothing; one that has
 * not is clustered first by the host tooling (palettize_int8() in
 * apps/import_onnx/tinymind_model_codegen.py).
 *
 * The layout is TFLite Micro's LUT compression (its DECODE operator):
 *
 *   indices  the tensor's element indices in order, packed as one
 *            big-endian bit stream: element k occupies bits k * Bits to
 *            k * Bits + Bits - 1, counting from the most significant bit of
 *            byte 0. palettePackedBytes(n, Bits) bytes; trailing bits are 0.
 *   values   the value tables, TableStride int8 entries each, one after the
 *            other: table c serves the elements of output channel c (the
 *            tensor's leading axis in tinymind's layouts), or the single
 *            table serves every element. TableStride defaults to 2^Bits;
 *            a smaller stride (TFLite Micro writes the number of distinct
 *            values) needs every index below it.
 *
 * An index at or above TableStride reads outside its table: the tables and
 * indices are trusted data, like an int8 layer's weights.
 *
 * The layers decode a few rows (or a filter) at a time onto the stack and
 * run the int8 kernels over the copy, so they keep the int8 layers' speed
 * apart from the decoding, and the decoded weights never occupy more than
 * TINYMIND_PALETTE_DECODE_MAX_BYTES of stack:
 *
 *   QDensePalettized       a dense layer, one Requantizer per output. One
 *                          row is decoded per pass (four with the Arm DSP
 *                          backend's four-row kernel, when they fit), and a
 *                          row longer than the limit is decoded and summed
 *                          in pieces.
 *   QConv2DPalettized      a per-channel 2D convolution, NHWC, OHWI weights,
 *                          QConv2DPerChannel's parameters and results. A
 *                          tensor that fits the limit is decoded whole and
 *                          the int8 layer (the pointwise kernels for an
 *                          unpadded stride-1 1x1 kernel) runs over it; a
 *                          larger one is decoded one filter at a time, each
 *                          filter swept across the output, more slowly.
 *   QDepthwiseConv2DPalettized
 *                          QDepthwiseConv2D with a PaletteWeights storage
 *                          tag: each channel's taps are decoded before that
 *                          channel's pixels are swept, as for int4.
 *
 * Pure integer at runtime; freestanding-safe.
 */

/**
 * Largest number of decoded weight bytes a palettized layer holds on the
 * stack at once.
 */
#ifndef TINYMIND_PALETTE_DECODE_MAX_BYTES
#define TINYMIND_PALETTE_DECODE_MAX_BYTES 1024
#endif

namespace tinymind {

    /**
     * Where a palettized tensor lives: its packed indices and its value
     * tables.
     */
    struct PaletteTensor
    {
        const uint8_t* indices;
        const int8_t* values;
    };

    /**
     * Weight storage tag for palettized weights. ElementsPerTable is the
     * number of consecutive elements each table serves (the weights of one
     * output channel), or 0 for one table over the whole tensor.
     */
    template<std::size_t Bits_, std::size_t ElementsPerTable_ = 0,
             std::size_t TableStride_ = (static_cast<std::size_t>(1) << Bits_)>
    struct PaletteWeights
    {
        static constexpr std::size_t Bits = Bits_;
        static constexpr std::size_t ElementsPerTable = ElementsPerTable_;
        static constexpr std::size_t TableStride = TableStride_;

        static_assert(Bits_ >= 1 && Bits_ <= 7, "Palette indices are 1 to 7 bits wide.");
        static_assert(TableStride_ >= 1 && TableStride_ <= (static_cast<std::size_t>(1) << Bits_),
                      "A value table holds 1 to 2^Bits entries.");
    };

    /**
     * Bytes needed for n palette indices of the given width.
     */
    constexpr std::size_t palettePackedBytes(std::size_t n, std::size_t bits)
    {
        return (n * bits + 7u) / 8u;
    }

    /**
     * Index k of a packed palette index stream.
     */
    inline uint32_t paletteIndex(const uint8_t* packed, std::size_t bits, std::size_t k)
    {
        const std::size_t bit = k * bits;
        const std::size_t byte = bit / 8u;
        const uint32_t offset = static_cast<uint32_t>(bit % 8u);
        uint32_t window = static_cast<uint32_t>(packed[byte]) << 8;
        if (offset + bits > 8u)
        {
            window |= static_cast<uint32_t>(packed[byte + 1]);
        }
        return (window >> (16u - offset - static_cast<uint32_t>(bits))) & ((1u << bits) - 1u);
    }

    /**
     * Pack n indices (each below 2^bits) into palettePackedBytes(n, bits)
     * bytes, big-endian bit order, trailing bits 0.
     */
    inline void packPaletteIndices(const uint8_t* indices, std::size_t n, std::size_t bits, uint8_t* packed)
    {
        const std::size_t bytes = palettePackedBytes(n, bits);
        for (std::size_t b = 0; b < bytes; ++b)
        {
            packed[b] = 0;
        }
        for (std::size_t k = 0; k < n; ++k)
        {
            const uint32_t value = static_cast<uint32_t>(indices[k]) & ((1u << bits) - 1u);
            for (std::size_t j = 0; j < bits; ++j)
            {
                if (((value >> (bits - 1u - j)) & 1u) != 0u)
                {
                    const std::size_t bit = k * bits + j;
                    packed[bit / 8u] = static_cast<uint8_t>(packed[bit / 8u] | (0x80u >> (bit % 8u)));
                }
            }
        }
    }

    namespace palette_detail {

        /**
         * Sequential reader of a big-endian stream of Bits-wide indices. It
         * loads a byte only when the next index needs one, so it never reads
         * past the byte that holds the last index it returns.
         */
        template<std::size_t Bits>
        struct BitReader
        {
            const uint8_t* p;
            uint32_t acc;
            uint32_t have;

            BitReader(const uint8_t* packed, std::size_t firstIndex) : p(packed + (firstIndex * Bits) / 8u), acc(0), have(0)
            {
                const uint32_t skip = static_cast<uint32_t>((firstIndex * Bits) % 8u);
                if (skip != 0u)
                {
                    acc = static_cast<uint32_t>(*p++) & (0xFFu >> skip);
                    have = 8u - skip;
                }
            }

            uint32_t next()
            {
                if (have < Bits)
                {
                    acc = (acc << 8) | static_cast<uint32_t>(*p++);
                    have += 8u;
                }
                have -= static_cast<uint32_t>(Bits);
                const uint32_t index = acc >> have;
                acc &= (1u << have) - 1u;
                return index;
            }
        };

        /**
         * Eight indices from the Bits bytes at b (a byte boundary is an index
         * boundary every eight indices), each looked up in table. The shift
         * and the bytes each index needs are constants of J, so every
         * instantiation is straight-line code.
         */
        template<std::size_t Bits, std::size_t J>
        struct Group
        {
            static void apply(const uint8_t* b, const int8_t* table, int8_t* out)
            {
                constexpr std::size_t Bit = J * Bits;
                constexpr std::size_t Byte = Bit / 8u;
                constexpr uint32_t Offset = static_cast<uint32_t>(Bit % 8u);
                constexpr bool Spans = Offset + Bits > 8u;
                uint32_t window = static_cast<uint32_t>(b[Byte]) << 8;
                if (Spans)
                {
                    window |= static_cast<uint32_t>(b[Spans ? Byte + 1u : Byte]);
                }
                out[J] = table[(window >> (16u - Offset - Bits)) & ((1u << Bits) - 1u)];
                Group<Bits, J + 1u>::apply(b, table, out);
            }
        };

        template<std::size_t Bits>
        struct Group<Bits, 8u>
        {
            static void apply(const uint8_t*, const int8_t*, int8_t*)
            {
            }
        };

        // g++ 15 at -O3 reports the tail loop below as writing past a
        // caller's n-byte buffer (-Wstringop-overflow) once decodeRun is
        // inlined; every write is bounded by i < n or i + 8 <= n. A rewrite
        // that hides the bound from the warning changes the Cortex-M code
        // of this loop, so the warning is turned off here instead (GCC 7
        // and later; older GCC does not know the option).
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 7)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
        /**
         * Decode n consecutive elements from one table: one index at a time
         * up to a byte boundary, then eight at a time, then the rest.
         */
        template<std::size_t Bits>
        inline void decodeRun(BitReader<Bits>& reader, const int8_t* table, std::size_t n, int8_t* out)
        {
            std::size_t i = 0;
            for (; i < n && reader.have != 0u; ++i)
            {
                out[i] = table[reader.next()];
            }
            for (; i + 8u <= n; i += 8u)
            {
                Group<Bits, 0u>::apply(reader.p, table, out + i);
                reader.p += Bits;
            }
            for (; i < n; ++i)
            {
                out[i] = table[reader.next()];
            }
        }
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 7)
#pragma GCC diagnostic pop
#endif

        template<bool Flag>
        struct PaletteTag
        {
        };

    } // namespace palette_detail

    /**
     * Decode elements first .. first + n - 1 of a palettized tensor of
     * Bits-wide indices into n int8 values. elementsPerTable consecutive
     * elements share a table (0: one table for the whole tensor) and the
     * tables are tableStride entries apart. The table geometry is a run-time
     * argument so that a model holds one decoder per index width, not one
     * per layer shape.
     */
    template<std::size_t Bits>
    inline void decodePaletteRange(const PaletteTensor& tensor, std::size_t first, std::size_t n,
                                   std::size_t elementsPerTable, std::size_t tableStride, int8_t* out)
    {
        palette_detail::BitReader<Bits> reader(tensor.indices, first);
        if (elementsPerTable == 0u)
        {
            palette_detail::decodeRun<Bits>(reader, tensor.values, n, out);
            return;
        }
        const int8_t* table = tensor.values + (first / elementsPerTable) * tableStride;
        std::size_t left = elementsPerTable - first % elementsPerTable;
        while (n > 0u)
        {
            const std::size_t run = (left < n) ? left : n;
            palette_detail::decodeRun<Bits>(reader, table, run, out);
            out += run;
            n -= run;
            table += tableStride;
            left = elementsPerTable;
        }
    }

    /**
     * decodePaletteRange for a PaletteWeights storage tag.
     */
    template<typename Storage>
    inline void decodePalette(const PaletteTensor& tensor, std::size_t first, std::size_t n, int8_t* out)
    {
        decodePaletteRange<Storage::Bits>(tensor, first, n, Storage::ElementsPerTable, Storage::TableStride, out);
    }

    namespace detail {

        template<std::size_t Bits, std::size_t ElementsPerTable, std::size_t TableStride>
        struct StorageRange<PaletteWeights<Bits, ElementsPerTable, TableStride> >
        {
            static constexpr bool known = true;
            static constexpr int32_t min = -128;
            static constexpr int32_t max = 127;
        };

        /**
         * Random access to a palettized tensor, for the layers that read
         * their weights through detail::WeightArray (QDepthwiseConv2D).
         */
        // One reader for every kind of palette: qexactsum.hpp passes the bits
        // and table layout at run time.
        template<>
        struct WeightArray<PaletteTensor>
        {
            typedef PaletteTensor pointer;
        };

        template<>
        struct ExactWeight<PaletteTensor>
        {
            static int32_t at(const PaletteTensor& weights, const SumShape& shape, std::size_t i)
            {
                const std::size_t table = (shape.elementsPerTable == 0u) ? 0u
                    : (i / shape.elementsPerTable) * shape.tableStride;
                return weights.values[table + paletteIndex(weights.indices, shape.tableBits, i)];
            }
        };

        template<std::size_t Bits, std::size_t ElementsPerTable, std::size_t TableStride>
        struct WeightArray<PaletteWeights<Bits, ElementsPerTable, TableStride> >
        {
            typedef PaletteTensor pointer;
            typedef int8_t value_type;

            typedef PaletteTensor ExactTag;
            static constexpr uint64_t largestMagnitude = 128;
            static constexpr std::size_t tableBits = Bits;
            static constexpr std::size_t elementsPerTable = ElementsPerTable;
            static constexpr std::size_t tableStride = TableStride;

            static int8_t at(const pointer& weights, std::size_t i)
            {
                constexpr std::size_t Per = (ElementsPerTable == 0u) ? 1u : ElementsPerTable;
                const std::size_t table = (ElementsPerTable == 0u) ? 0u : (i / Per) * TableStride;
                return weights.values[table + paletteIndex(weights.indices, Bits, i)];
            }
        };

    } // namespace detail

    /**
     * Dense layer over palettized weights:
     *
     *   out[o] = requantizers[o].apply(bias[o] + sum_i (x[i] - zp) * w[o][i])
     *
     * weights      : the [NumOutputs][NumInputs] matrix as a PaletteTensor;
     *                with PerChannelTables each row has its own table
     * biases       : NumOutputs values, or nullptr
     * requantizers : NumOutputs Requantizers (the same one repeated for a
     *                per-tensor layer)
     *
     * Bit-exact with QPointwiseConv2DPerChannel<..., 1, 1, NumInputs,
     * NumOutputs> (and so with QDense for a per-tensor requantizer) over the
     * decoded weights.
     */
    template<typename InputStorage_, typename AccumType_, typename OutputStorage_,
             std::size_t NumInputs_, std::size_t NumOutputs_, std::size_t Bits_,
             bool PerChannelTables_ = true,
             std::size_t TableStride_ = (static_cast<std::size_t>(1) << Bits_)>
    struct QDensePalettized
    {
        typedef InputStorage_ InputType;
        typedef AccumType_ AccumulatorType;
        typedef typename detail::LayerSum<InputStorage_, AccumType_>::type SumType;
        typedef OutputStorage_ OutputType;
        typedef PaletteWeights<Bits_, PerChannelTables_ ? NumInputs_ : 0u, TableStride_> WeightStorage;

        static constexpr std::size_t InputLength = NumInputs_;
        static constexpr std::size_t OutputLength = NumOutputs_;
        static constexpr std::size_t PackedWeightBytes = palettePackedBytes(NumInputs_ * NumOutputs_, Bits_);
        static constexpr std::size_t ValueTableBytes = (PerChannelTables_ ? NumOutputs_ : 1u) * TableStride_;

        // Rows decoded per pass: four when the four-row int8 kernel (the Arm
        // DSP backend's) would run on them and they fit the limit, else one,
        // which keeps a single int8 block layer in the image; a row that
        // does not fit is decoded in pieces (Chunked).
        static constexpr bool Chunked = NumInputs_ > TINYMIND_PALETTE_DECODE_MAX_BYTES;
#if defined(TINYMIND_SIMD_INT8_DOT_ROWS4)
        static constexpr bool FourRowKernel =
            detail::UseRows4<InputStorage_, int8_t, AccumType_, NumInputs_, NumOutputs_>::value;
#else
        static constexpr bool FourRowKernel = false;
#endif
        static constexpr std::size_t RowBlock =
            (FourRowKernel && 4u * NumInputs_ <= TINYMIND_PALETTE_DECODE_MAX_BYTES) ? 4u : 1u;
        static constexpr std::size_t FullBlocks = NumOutputs_ / RowBlock;
        static constexpr std::size_t TailRows = NumOutputs_ % RowBlock;

        static_assert(NumInputs_ > 0 && NumOutputs_ > 0, "At least one input and one output.");

        PaletteTensor weights;
        const AccumulatorType* biases;
        InputType input_zero_point;
        const Requantizer<AccumulatorType, OutputType>* requantizers;

        void forward(const InputType* input, OutputType* output) const
        {
            forwardImpl(input, output, palette_detail::PaletteTag<Chunked>());
        }

    private:
        typedef QPointwiseConv2DPerChannel<InputType, int8_t, AccumulatorType, OutputType, 1, 1, NumInputs_, RowBlock>
            BlockLayer;
        typedef QPointwiseConv2DPerChannel<InputType, int8_t, AccumulatorType, OutputType, 1, 1, NumInputs_,
                                           (TailRows == 0u) ? 1u : TailRows>
            TailLayer;

        void forwardImpl(const InputType* input, OutputType* output, palette_detail::PaletteTag<false>) const
        {
            const PaletteTensor packed = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType zp = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            int8_t rows[RowBlock * NumInputs_];
            for (std::size_t b = 0; b < FullBlocks; ++b)
            {
                const std::size_t o = b * RowBlock;
                decodePalette<WeightStorage>(packed, o * NumInputs_, RowBlock * NumInputs_, rows);
                const BlockLayer block = {rows, (layerBiases != nullptr) ? layerBiases + o : nullptr, zp, rqs + o};
                block.forward(input, output + o);
            }
            tail(input, output, packed, layerBiases, zp, rqs, rows, palette_detail::PaletteTag<(TailRows != 0u)>());
        }

        static void tail(const InputType*, OutputType*, const PaletteTensor&, const AccumulatorType*, InputType,
                         const Requantizer<AccumulatorType, OutputType>*, int8_t*, palette_detail::PaletteTag<false>)
        {
        }

        static void tail(const InputType* input, OutputType* output, const PaletteTensor& packed,
                         const AccumulatorType* layerBiases, InputType zp,
                         const Requantizer<AccumulatorType, OutputType>* rqs, int8_t* rows,
                         palette_detail::PaletteTag<true>)
        {
            const std::size_t o = FullBlocks * RowBlock;
            decodePalette<WeightStorage>(packed, o * NumInputs_, TailRows * NumInputs_, rows);
            const TailLayer block = {rows, (layerBiases != nullptr) ? layerBiases + o : nullptr, zp, rqs + o};
            block.forward(input, output + o);
        }

        void forwardImpl(const InputType* input, OutputType* output, palette_detail::PaletteTag<true>) const
        {
            constexpr std::size_t Piece = TINYMIND_PALETTE_DECODE_MAX_BYTES;
            const PaletteTensor packed = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType zp = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            if (detail::needsExactForward<detail::BiasRoom<InputType, WeightStorage, AccumulatorType, NumInputs_>, true>(
                    layerBiases, rqs, NumOutputs_))
            {
                typedef detail::WeightArray<WeightStorage> Weights;
                static const detail::SumShape shape = {1, 1, NumInputs_, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, NumOutputs_, 1, true, false,
                                                       Weights::tableBits, Weights::elementsPerTable, Weights::tableStride};
                detail::exactForward<typename Weights::ExactTag, InputType, AccumulatorType, OutputType>(
                    shape, input, output, packed, layerBiases, zp, rqs);
                return;
            }

            int8_t piece[Piece];
            for (std::size_t o = 0; o < NumOutputs_; ++o)
            {
                SumType acc = (layerBiases != nullptr) ? layerBiases[o] : static_cast<SumType>(0);
                for (std::size_t i = 0; i < NumInputs_; i += Piece)
                {
                    const std::size_t n = (NumInputs_ - i < Piece) ? NumInputs_ - i : Piece;
                    decodePalette<WeightStorage>(packed, o * NumInputs_ + i, n, piece);
                    acc += simd::dotProductWithZeroPoint<InputType, int8_t, SumType>(input + i, piece, n, zp);
                }
                output[o] = detail::RequantizerInRange::apply(rqs[o], detail::SumLimit<AccumulatorType>::of(acc));
            }
        }
    };

    namespace palette_detail {

        template<bool Pointwise, typename In, typename Accum, typename Out,
                 std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW,
                 std::size_t SH, std::size_t SW, std::size_t F,
                 std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
        struct Int8ConvLayer
        {
            typedef QConv2DPerChannel<In, int8_t, Accum, Out, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR> type;
        };

        template<typename In, typename Accum, typename Out,
                 std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW,
                 std::size_t SH, std::size_t SW, std::size_t F,
                 std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
        struct Int8ConvLayer<true, In, Accum, Out, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR>
        {
            typedef QPointwiseConv2DPerChannel<In, int8_t, Accum, Out, H, W, C, F> type;
        };

    } // namespace palette_detail

    /**
     * 2D convolution over palettized weights, per-channel (one Requantizer
     * per filter), NHWC, with QConv2DPerChannel's shape parameters and zero
     * point padding, and its results over the decoded weights.
     *
     * weights      : the OHWI tensor [NumFilters][KH][KW][InChannels] as a
     *                PaletteTensor; with PerChannelTables each filter has
     *                its own table
     * biases       : NumFilters values, or nullptr
     * requantizers : NumFilters Requantizers
     *
     * A tensor of up to TINYMIND_PALETTE_DECODE_MAX_BYTES weights is decoded
     * whole and the int8 layer runs over it (DecodesWhole). A larger one is
     * decoded a filter at a time, which needs one filter to fit the limit.
     */
    template<
        typename InputStorage_,
        typename AccumType_,
        typename OutputStorage_,
        std::size_t H_,
        std::size_t W_,
        std::size_t InChannels_,
        std::size_t KH_,
        std::size_t KW_,
        std::size_t StrideH_,
        std::size_t StrideW_,
        std::size_t NumFilters_,
        std::size_t PadTop_,
        std::size_t PadBottom_,
        std::size_t PadLeft_,
        std::size_t PadRight_,
        std::size_t Bits_,
        bool PerChannelTables_ = true,
        std::size_t TableStride_ = (static_cast<std::size_t>(1) << Bits_)>
    struct QConv2DPalettized
    {
        typedef InputStorage_ InputType;
        typedef AccumType_ AccumulatorType;
        typedef typename detail::LayerSum<InputStorage_, AccumType_>::type SumType;
        typedef OutputStorage_ OutputType;

        static constexpr std::size_t OutputHeight = (H_ + PadTop_ + PadBottom_ - KH_) / StrideH_ + 1;
        static constexpr std::size_t OutputWidth  = (W_ + PadLeft_ + PadRight_ - KW_) / StrideW_ + 1;
        static constexpr std::size_t OutputSize   = OutputHeight * OutputWidth * NumFilters_;
        static constexpr std::size_t InputSize    = H_ * W_ * InChannels_;
        static constexpr std::size_t RowLength    = KW_ * InChannels_;
        static constexpr std::size_t WeightsPerFilter = KH_ * RowLength;
        static constexpr std::size_t TotalWeights = NumFilters_ * WeightsPerFilter;
        static constexpr std::size_t PackedWeightBytes = palettePackedBytes(TotalWeights, Bits_);
        static constexpr std::size_t ValueTableBytes = (PerChannelTables_ ? NumFilters_ : 1u) * TableStride_;
        static constexpr bool DecodesWhole = TotalWeights <= TINYMIND_PALETTE_DECODE_MAX_BYTES;
        static constexpr bool Pointwise = KH_ == 1 && KW_ == 1 && StrideH_ == 1 && StrideW_ == 1 &&
                                          (PadTop_ | PadBottom_ | PadLeft_ | PadRight_) == 0;

        typedef PaletteWeights<Bits_, PerChannelTables_ ? WeightsPerFilter : 0u, TableStride_> WeightStorage;
        typedef typename palette_detail::Int8ConvLayer<Pointwise, InputStorage_, AccumType_, OutputStorage_,
                                                       H_, W_, InChannels_, KH_, KW_, StrideH_, StrideW_, NumFilters_,
                                                       PadTop_, PadBottom_, PadLeft_, PadRight_>::type DecodedLayer;

        static_assert(H_ + PadTop_ + PadBottom_ >= KH_, "Padded input height must be >= kernel height.");
        static_assert(W_ + PadLeft_ + PadRight_ >= KW_, "Padded input width must be >= kernel width.");
        static_assert(StrideH_ > 0 && StrideW_ > 0, "Strides must be > 0.");
        static_assert(InChannels_ > 0 && NumFilters_ > 0, "At least one input channel and one filter.");
        static_assert(DecodesWhole || WeightsPerFilter <= TINYMIND_PALETTE_DECODE_MAX_BYTES,
                      "One filter of this palettized convolution exceeds TINYMIND_PALETTE_DECODE_MAX_BYTES: "
                      "raise the limit.");

        PaletteTensor weights;
        const AccumulatorType* biases;
        InputType input_zero_point;
        const Requantizer<AccumulatorType, OutputType>* requantizers; // [NumFilters]

        void forward(const InputType* input, OutputType* output) const
        {
            forwardImpl(input, output, palette_detail::PaletteTag<DecodesWhole>());
        }

    private:
        void forwardImpl(const InputType* input, OutputType* output, palette_detail::PaletteTag<true>) const
        {
            int8_t decoded[TotalWeights];
            decodePalette<WeightStorage>(weights, 0, TotalWeights, decoded);
            const DecodedLayer layer = {decoded, biases, input_zero_point, requantizers};
            layer.forward(input, output);
        }

        void forwardImpl(const InputType* input, OutputType* output, palette_detail::PaletteTag<false>) const
        {
            // Locals, as in QConv2DPerChannel: an int8 store may alias *this.
            const PaletteTensor packed = weights;
            const AccumulatorType* const layerBiases = biases;
            const InputType inputZeroPoint = input_zero_point;
            const Requantizer<AccumulatorType, OutputType>* const rqs = requantizers;

            if (detail::needsExactForward<detail::BiasRoom<InputType, WeightStorage, AccumulatorType, WeightsPerFilter>, true>(
                    layerBiases, rqs, NumFilters_))
            {
                typedef detail::WeightArray<WeightStorage> Weights;
                static const detail::SumShape shape = {H_, W_, InChannels_, KH_, KW_, StrideH_, StrideW_, 1, 1, PadTop_, PadLeft_,
                                                       OutputHeight, OutputWidth, NumFilters_, 1, true, false,
                                                       Weights::tableBits, Weights::elementsPerTable, Weights::tableStride};
                detail::exactForward<typename Weights::ExactTag, InputType, AccumulatorType, OutputType>(
                    shape, input, output, packed, layerBiases, inputZeroPoint, rqs);
                return;
            }

            const InputType* rows[KH_];
            int8_t filter[WeightsPerFilter];
            for (std::size_t f = 0; f < NumFilters_; ++f)
            {
                // A padded source builds its rows as a ring over one pass
                // down the output, so each filter starts a new one.
                typename detail::ConvRowSource<InputType, H_, W_, InChannels_, KH_, StrideH_,
                                               PadTop_, PadBottom_, PadLeft_, PadRight_>::type source(input, inputZeroPoint);
                decodePalette<WeightStorage>(packed, f * WeightsPerFilter, WeightsPerFilter, filter);
                const SumType bias = (layerBiases != nullptr) ? layerBiases[f] : static_cast<SumType>(0);
                const Requantizer<AccumulatorType, OutputType> rq = rqs[f];
                for (std::size_t oh = 0; oh < OutputHeight; ++oh)
                {
                    source.rows(oh, rows);
                    for (std::size_t ow = 0; ow < OutputWidth; ++ow)
                    {
                        const std::size_t offset = ow * StrideW_ * InChannels_;
                        SumType acc = bias;
                        for (std::size_t kh = 0; kh < KH_; ++kh)
                        {
                            acc += simd::dotProductWithZeroPoint<InputType, int8_t, SumType>(
                                rows[kh] + offset, filter + kh * RowLength, RowLength, inputZeroPoint);
                        }
                        output[(oh * OutputWidth + ow) * NumFilters_ + f] = detail::RequantizerInRange::apply(rq, detail::SumLimit<AccumulatorType>::of(acc));
                    }
                }
            }
        }
    };

    /**
     * Depthwise 2D convolution over palettized weights: QDepthwiseConv2D
     * with a PaletteWeights storage tag over the [Channels][KH][KW] tensor,
     * one table per channel with PerChannelTables. Its weights member is a
     * PaletteTensor.
     */
    template<typename InputStorage_, typename AccumType_, typename OutputStorage_,
             std::size_t H_, std::size_t W_, std::size_t Channels_, std::size_t KH_, std::size_t KW_,
             std::size_t StrideH_, std::size_t StrideW_,
             std::size_t PadTop_, std::size_t PadBottom_, std::size_t PadLeft_, std::size_t PadRight_,
             std::size_t Bits_, bool PerChannelTables_ = true,
             std::size_t TableStride_ = (static_cast<std::size_t>(1) << Bits_)>
    using QDepthwiseConv2DPalettized =
        QDepthwiseConv2D<InputStorage_, PaletteWeights<Bits_, PerChannelTables_ ? KH_ * KW_ : 0u, TableStride_>,
                         AccumType_, OutputStorage_, H_, W_, Channels_, KH_, KW_, StrideH_, StrideW_,
                         PadTop_, PadBottom_, PadLeft_, PadRight_>;

} // namespace tinymind
