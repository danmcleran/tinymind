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

// Tests for cpp/qpalette.hpp. Included by quantization_unit_test.cpp inside
// its test suite, after <algorithm>, <random> and <vector>.

namespace qpalette_test
{
    // Index k of a big-endian stream, one bit at a time from the top of byte 0.
    inline uint32_t referenceIndex(const std::vector<uint8_t>& packed, std::size_t bits, std::size_t k)
    {
        uint32_t index = 0;
        for (std::size_t j = 0; j < bits; ++j)
        {
            const std::size_t bit = k * bits + j;
            index = (index << 1) | ((static_cast<uint32_t>(packed[bit / 8]) >> (7 - bit % 8)) & 1u);
        }
        return index;
    }

    // A random palettized tensor of `channels` runs of `per` elements, one
    // table per run (perChannel) or one in all, and its int8 decoding.
    struct Tensor
    {
        std::vector<uint8_t> indices;
        std::vector<uint8_t> packed;
        std::vector<int8_t> values;
        std::vector<int8_t> decoded;

        tinymind::PaletteTensor view() const
        {
            const tinymind::PaletteTensor t = {packed.data(), values.data()};
            return t;
        }
    };

    inline Tensor makeTensor(std::mt19937& rng, std::size_t channels, std::size_t per, std::size_t bits,
                             std::size_t stride, bool perChannel)
    {
        std::uniform_int_distribution<int> index(0, static_cast<int>(stride) - 1);
        std::uniform_int_distribution<int> value(-128, 127);
        Tensor t;
        const std::size_t n = channels * per;
        t.indices.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            t.indices[i] = static_cast<uint8_t>(index(rng));
        }
        t.packed.assign(tinymind::palettePackedBytes(n, bits), 0xA5);
        tinymind::packPaletteIndices(t.indices.data(), n, bits, t.packed.data());
        t.values.resize((perChannel ? channels : 1) * stride);
        for (std::size_t i = 0; i < t.values.size(); ++i)
        {
            t.values[i] = static_cast<int8_t>(value(rng));
        }
        // The extremes appear in every tensor.
        t.values[0] = -128;
        t.values[t.values.size() - 1] = 127;
        t.decoded.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const std::size_t table = perChannel ? (i / per) * stride : 0;
            t.decoded[i] = t.values[table + t.indices[i]];
        }
        return t;
    }

    inline std::vector<tinymind::Requantizer<int32_t, int8_t> > makeRequantizers(std::mt19937& rng, std::size_t n)
    {
        std::uniform_int_distribution<int32_t> shift(6, 14);
        std::uniform_int_distribution<int32_t> mult(1 << 29, (1 << 30) + (1 << 29));
        std::uniform_int_distribution<int> zp(-30, 30);
        std::vector<tinymind::Requantizer<int32_t, int8_t> > rqs(n);
        for (std::size_t o = 0; o < n; ++o)
        {
            rqs[o].multiplier = mult(rng);
            rqs[o].shift = shift(rng);
            rqs[o].zero_point = static_cast<int8_t>(zp(rng));
            rqs[o].qmin = -128;
            rqs[o].qmax = 127;
        }
        return rqs;
    }

    inline std::vector<int32_t> makeBiases(std::mt19937& rng, std::size_t n)
    {
        std::uniform_int_distribution<int32_t> bias(-40000, 40000);
        std::vector<int32_t> biases(n);
        for (std::size_t o = 0; o < n; ++o)
        {
            biases[o] = bias(rng);
        }
        return biases;
    }

    inline std::vector<int8_t> makeInput(std::mt19937& rng, std::size_t n)
    {
        std::uniform_int_distribution<int> value(-128, 127);
        std::vector<int8_t> x(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            x[i] = static_cast<int8_t>(value(rng));
        }
        return x;
    }

    // decodePalette over every (first, count) range of a tensor of Channels
    // runs of Per elements, against the reference decoding, with nothing
    // written past the range.
    template<std::size_t Bits, std::size_t Channels, std::size_t Per, bool PerChannel, std::size_t Stride>
    void checkDecode(std::mt19937& rng)
    {
        const Tensor t = makeTensor(rng, Channels, Per, Bits, Stride, PerChannel);
        const std::size_t n = Channels * Per;
        for (std::size_t k = 0; k < n; ++k)
        {
            BOOST_TEST(referenceIndex(t.packed, Bits, k) == t.indices[k]);
            BOOST_TEST(tinymind::paletteIndex(t.packed.data(), Bits, k) == t.indices[k]);
        }
        // Trailing bits are zero.
        if ((n * Bits) % 8 != 0)
        {
            BOOST_TEST((t.packed.back() & (0xFFu >> ((n * Bits) % 8))) == 0u);
        }
        typedef tinymind::PaletteWeights<Bits, PerChannel ? Per : 0, Stride> Storage;
        for (std::size_t first = 0; first <= n; ++first)
        {
            for (std::size_t count = 0; first + count <= n; ++count)
            {
                std::vector<int8_t> out(count + 1, 0x55);
                tinymind::decodePalette<Storage>(t.view(), first, count, out.data());
                bool same = true;
                for (std::size_t i = 0; i < count; ++i)
                {
                    same = same && (out[i] == t.decoded[first + i]);
                }
                BOOST_TEST(same, "Bits " << Bits << " first " << first << " count " << count);
                BOOST_TEST(out[count] == 0x55);
            }
        }
        // Random access, as QDepthwiseConv2D reads its taps.
        typedef tinymind::detail::WeightArray<Storage> Access;
        for (std::size_t i = 0; i < n; ++i)
        {
            BOOST_TEST(Access::at(t.view(), i) == t.decoded[i]);
        }
    }

    template<std::size_t Bits, std::size_t In, std::size_t Out, bool PerChannel>
    void checkDense(std::mt19937& rng)
    {
        constexpr std::size_t Stride = static_cast<std::size_t>(1) << Bits;
        const Tensor t = makeTensor(rng, Out, In, Bits, Stride, PerChannel);
        const std::vector<int32_t> biases = makeBiases(rng, Out);
        const std::vector<tinymind::Requantizer<int32_t, int8_t> > rqs = makeRequantizers(rng, Out);
        typedef tinymind::QDensePalettized<int8_t, int32_t, int8_t, In, Out, Bits, PerChannel> Layer;
        const std::size_t packedBytes = Layer::PackedWeightBytes;
        BOOST_TEST(packedBytes == t.packed.size());
        for (int withBias = 0; withBias < 2; ++withBias)
        {
            const int8_t zp = static_cast<int8_t>(-128 + 85 * withBias);
            const Layer layer = {t.view(), withBias ? biases.data() : nullptr, zp, rqs.data()};
            const tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, In, Out> reference = {
                t.decoded.data(), withBias ? biases.data() : nullptr, zp, rqs.data()};
            for (int trial = 0; trial < 8; ++trial)
            {
                const std::vector<int8_t> x = makeInput(rng, In);
                std::vector<int8_t> got(Out + 1, 0x55);
                std::vector<int8_t> want(Out);
                layer.forward(x.data(), got.data());
                reference.forward(x.data(), want.data());
                bool same = true;
                for (std::size_t o = 0; o < Out; ++o)
                {
                    same = same && (got[o] == want[o]);
                }
                BOOST_TEST(same, "Bits " << Bits << " In " << In << " Out " << Out);
                BOOST_TEST(got[Out] == 0x55);
            }
        }
    }

    template<std::size_t Bits, std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW,
             std::size_t SH, std::size_t SW, std::size_t F,
             std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR, bool PerChannel>
    void checkConv(std::mt19937& rng, bool expectWhole)
    {
        constexpr std::size_t Stride = static_cast<std::size_t>(1) << Bits;
        typedef tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F,
                                            PT, PB, PL, PR, Bits, PerChannel> Layer;
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F,
                                            PT, PB, PL, PR> Reference;
        const bool whole = Layer::DecodesWhole;
        BOOST_TEST(whole == expectWhole);
        const Tensor t = makeTensor(rng, F, KH * KW * C, Bits, Stride, PerChannel);
        const std::vector<int32_t> biases = makeBiases(rng, F);
        const std::vector<tinymind::Requantizer<int32_t, int8_t> > rqs = makeRequantizers(rng, F);
        const std::size_t outSize = Layer::OutputSize;
        for (int withBias = 0; withBias < 2; ++withBias)
        {
            const int8_t zp = static_cast<int8_t>(withBias ? 13 : -128);
            const Layer layer = {t.view(), withBias ? biases.data() : nullptr, zp, rqs.data()};
            Reference reference;
            reference.weights = t.decoded.data();
            reference.biases = withBias ? biases.data() : nullptr;
            reference.input_zero_point = zp;
            reference.requantizers = rqs.data();
            for (int trial = 0; trial < 3; ++trial)
            {
                const std::vector<int8_t> x = makeInput(rng, H * W * C);
                std::vector<int8_t> got(outSize + 1, 0x55);
                std::vector<int8_t> want(outSize);
                layer.forward(x.data(), got.data());
                reference.forward(x.data(), want.data());
                bool same = true;
                for (std::size_t o = 0; o < outSize; ++o)
                {
                    same = same && (got[o] == want[o]);
                }
                BOOST_TEST(same, "conv Bits " << Bits << " " << H << "x" << W << "x" << C << " k " << KH << "x" << KW
                                              << " F " << F);
                BOOST_TEST(got[outSize] == 0x55);
            }
        }
    }

    template<std::size_t Bits, std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW,
             std::size_t SH, std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR,
             bool PerChannel>
    void checkDepthwise(std::mt19937& rng)
    {
        constexpr std::size_t Stride = static_cast<std::size_t>(1) << Bits;
        typedef tinymind::QDepthwiseConv2DPalettized<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW,
                                                     PT, PB, PL, PR, Bits, PerChannel> Layer;
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW,
                                           PT, PB, PL, PR> Reference;
        const Tensor t = makeTensor(rng, C, KH * KW, Bits, Stride, PerChannel);
        const std::vector<int32_t> biases = makeBiases(rng, C);
        const std::vector<tinymind::Requantizer<int32_t, int8_t> > rqs = makeRequantizers(rng, C);
        const std::size_t outSize = Layer::OutputSize;
        for (int withBias = 0; withBias < 2; ++withBias)
        {
            const int8_t zp = static_cast<int8_t>(withBias ? -7 : -128);
            const Layer layer = {t.view(), withBias ? biases.data() : nullptr, zp, rqs.data()};
            const Reference reference = {t.decoded.data(), withBias ? biases.data() : nullptr, zp, rqs.data()};
            for (int trial = 0; trial < 3; ++trial)
            {
                const std::vector<int8_t> x = makeInput(rng, H * W * C);
                std::vector<int8_t> got(outSize + 1, 0x55);
                std::vector<int8_t> want(outSize);
                layer.forward(x.data(), got.data());
                reference.forward(x.data(), want.data());
                bool same = true;
                for (std::size_t o = 0; o < outSize; ++o)
                {
                    same = same && (got[o] == want[o]);
                }
                BOOST_TEST(same, "depthwise Bits " << Bits << " " << H << "x" << W << "x" << C);
                BOOST_TEST(got[outSize] == 0x55);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(qpalette_index_packing)
{
    // TFLite Micro's bit order: element 0 in the most significant bits.
    const uint8_t pair[2] = {1, 2};
    uint8_t byte = 0;
    tinymind::packPaletteIndices(pair, 2, 4, &byte);
    BOOST_TEST(byte == 0x12);
    // Eight 3-bit indices 1..7, 0: 001 010 011 100 101 110 111 000.
    const uint8_t eight[8] = {1, 2, 3, 4, 5, 6, 7, 0};
    uint8_t three[3] = {0, 0, 0};
    tinymind::packPaletteIndices(eight, 8, 3, three);
    BOOST_TEST(three[0] == 0x29);
    BOOST_TEST(three[1] == 0xCB);
    BOOST_TEST(three[2] == 0xB8);
    for (std::size_t k = 0; k < 8; ++k)
    {
        BOOST_TEST(tinymind::paletteIndex(three, 3, k) == eight[k]);
    }
    BOOST_TEST(tinymind::palettePackedBytes(8, 3) == 3u);
    BOOST_TEST(tinymind::palettePackedBytes(9, 3) == 4u);
    BOOST_TEST(tinymind::palettePackedBytes(0, 5) == 0u);
}

BOOST_AUTO_TEST_CASE(qpalette_decode_matches_reference)
{
    std::mt19937 rng(41);
    // Every width, one table and one per run, run lengths that do and do not
    // end on a byte boundary, and a table shorter than 2^Bits.
    qpalette_test::checkDecode<1, 5, 7, true, 2>(rng);
    qpalette_test::checkDecode<1, 3, 16, false, 2>(rng);
    qpalette_test::checkDecode<2, 4, 9, true, 4>(rng);
    qpalette_test::checkDecode<2, 6, 4, false, 3>(rng);
    qpalette_test::checkDecode<3, 5, 11, true, 8>(rng);
    qpalette_test::checkDecode<3, 2, 24, false, 5>(rng);
    qpalette_test::checkDecode<4, 6, 5, true, 16>(rng);
    qpalette_test::checkDecode<4, 3, 8, false, 16>(rng);
    qpalette_test::checkDecode<4, 4, 6, true, 11>(rng);
    qpalette_test::checkDecode<5, 3, 13, true, 32>(rng);
    qpalette_test::checkDecode<6, 4, 7, false, 64>(rng);
    qpalette_test::checkDecode<7, 3, 9, true, 128>(rng);
}

BOOST_AUTO_TEST_CASE(qpalette_dense_matches_int8_kernel)
{
    std::mt19937 rng(42);
    qpalette_test::checkDense<4, 1, 3, true>(rng);      // fewer than four rows
    qpalette_test::checkDense<4, 7, 4, true>(rng);      // one block, rows start mid-byte
    qpalette_test::checkDense<2, 16, 10, false>(rng);   // two blocks and a tail of two
    qpalette_test::checkDense<3, 33, 9, true>(rng);
    qpalette_test::checkDense<4, 256, 10, true>(rng);
    qpalette_test::checkDense<5, 300, 5, true>(rng);    // four rows do not fit: one at a time
    qpalette_test::checkDense<4, 1100, 3, true>(rng);   // a row does not fit: decoded in pieces
    qpalette_test::checkDense<7, 64, 8, false>(rng);
    qpalette_test::checkDense<1, 40, 6, true>(rng);
}

BOOST_AUTO_TEST_CASE(qpalette_conv_matches_int8_kernel)
{
    std::mt19937 rng(43);
    // Decoded whole: plain, padded and strided, and a 1x1 kernel (the
    // pointwise kernels).
    qpalette_test::checkConv<4, 8, 8, 1, 3, 3, 1, 1, 8, 1, 1, 1, 1, true>(rng, true);
    qpalette_test::checkConv<3, 7, 6, 3, 3, 2, 2, 1, 5, 0, 1, 1, 0, false>(rng, true);
    qpalette_test::checkConv<4, 4, 4, 8, 1, 1, 1, 1, 16, 0, 0, 0, 0, true>(rng, true);
    // A filter at a time: 16 filters of 3x3x16 (2304 weights), padded and
    // unpadded, and a strided 1x1 kernel over a large tensor.
    qpalette_test::checkConv<4, 6, 6, 16, 3, 3, 1, 1, 16, 1, 1, 1, 1, true>(rng, false);
    qpalette_test::checkConv<2, 5, 7, 16, 3, 3, 2, 1, 16, 0, 0, 0, 0, false>(rng, false);
    qpalette_test::checkConv<5, 3, 3, 64, 1, 1, 1, 1, 20, 0, 0, 0, 0, true>(rng, false);
}

BOOST_AUTO_TEST_CASE(qpalette_depthwise_matches_int8_kernel)
{
    std::mt19937 rng(44);
    qpalette_test::checkDepthwise<4, 4, 4, 8, 3, 3, 1, 1, 1, 1, 1, 1, true>(rng);   // padded
    qpalette_test::checkDepthwise<3, 6, 5, 4, 3, 3, 1, 1, 0, 0, 0, 0, false>(rng);  // unpadded
    qpalette_test::checkDepthwise<2, 10, 1, 6, 10, 1, 1, 1, 0, 0, 0, 0, true>(rng); // one output per channel
}
