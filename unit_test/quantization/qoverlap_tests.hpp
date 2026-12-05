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

// Tests for cpp/qoverlap.hpp. Included by quantization_unit_test.cpp inside
// its test suite, so they also run under every SIMD backend the suite is
// built with: each layer runs with its output QOverlap<Layer>::displacement()
// bytes below its input, inside one buffer, and must give the outputs it gives
// into a separate buffer.

namespace qoverlap_test
{
    typedef ::tinymind::Requantizer<int32_t, int8_t> RQ;

    // Convolutions on both kernel paths (patch: at most 64 weights per
    // filter; rows: more), padded and unpadded, strided, and with more output
    // than input bytes; pools padded and unpadded.
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 12, 10, 4, 3, 3, 1, 1, 4, 1, 1, 1, 1> PatchConv;
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 12, 10, 16, 3, 3, 1, 1, 16, 1, 1, 1, 1> RowsConv;
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 16, 16, 16, 3, 3, 2, 2, 32, 0, 1, 0, 1> StridedConv;
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 16, 16, 16, 1, 1, 2, 2, 32> StridedOneByOne;
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 9, 7, 2, 5, 5, 1, 1, 8, 2, 2, 2, 2> WideningConv;
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 11, 9, 3, 3, 3, 1, 1, 5> ValidConv;
    typedef ::tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, 10, 8, 6, 3, 3, 1, 1, 6, 1, 1, 1, 1> PerTensorConv;
    // Unpadded, on the rows path, so it reads its input in place.
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 10, 8, 8, 3, 3, 1, 1, 12> DirectConv;
    typedef ::tinymind::QMaxPool2D<int8_t, 12, 12, 8, 2, 2> MaxPool;
    typedef ::tinymind::QMaxPool2D<int8_t, 9, 9, 4, 3, 3, 1, 1, 1, 1, 1, 1> PaddedMaxPool;
    typedef ::tinymind::QMaxPool2D<int16_t, 10, 10, 4, 3, 3, 2, 2, 1, 1, 1, 1> WideMaxPool;
    typedef ::tinymind::QAvgPool2D<int8_t, int32_t, 11, 11, 6, 3, 3, 2, 2, 1, 1, 1, 1> AvgPool;

    template<bool PerChannel>
    struct PerChannelTag
    {
    };

    template<typename T>
    void fillRandom(std::vector<T>& v, std::mt19937& rng)
    {
        std::uniform_int_distribution<int> d(-128, 127);
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            v[i] = static_cast<T>(d(rng) * ((sizeof(T) > 1) ? 97 : 1));
        }
    }

    // Weights, biases and requantizers for a convolution.
    template<typename Layer>
    struct ConvFixture
    {
        std::vector<int8_t> weights;
        std::vector<int32_t> biases;
        std::vector<RQ> requantizers;

        explicit ConvFixture(uint32_t seed)
            : weights(Layer::TotalWeights), biases(Layer::NumFilters), requantizers(Layer::NumFilters)
        {
            std::mt19937 rng(seed);
            fillRandom(weights, rng);
            std::uniform_int_distribution<int> b(-2000, 2000);
            for (std::size_t f = 0; f < Layer::NumFilters; ++f)
            {
                biases[f] = b(rng);
                int32_t multiplier = 0;
                int32_t shift = 0;
                ::tinymind::quantizeMultiplier(0.002 * (1.0 + 0.1 * static_cast<double>(f)), multiplier, shift);
                requantizers[f].multiplier = multiplier;
                requantizers[f].shift = shift;
                requantizers[f].zero_point = -3;
                requantizers[f].qmin = -128;
                requantizers[f].qmax = 127;
            }
        }

        // A per-channel layer takes every requantizer, a per-tensor one the first.
        template<typename L>
        void bind(L& layer, PerChannelTag<true>) const
        {
            layer.weights = weights.data();
            layer.biases = biases.data();
            layer.input_zero_point = 7;
            layer.requantizers = requantizers.data();
        }

        template<typename L>
        void bind(L& layer, PerChannelTag<false>) const
        {
            layer.weights = weights.data();
            layer.biases = biases.data();
            layer.input_zero_point = 7;
            layer.requantizer = requantizers[0];
        }
    };

    // Runs layer once into its own buffer and once with its output gap bytes
    // below its input in one buffer; true when the outputs agree.
    template<typename Layer, typename In, typename Out>
    bool overlappedMatches(const Layer& layer, std::size_t gap, uint32_t seed)
    {
        const std::size_t inBytes = Layer::InputSize * sizeof(In);
        const std::size_t outBytes = Layer::OutputSize * sizeof(Out);
        std::vector<In> input(Layer::InputSize);
        std::mt19937 rng(seed);
        fillRandom(input, rng);

        std::vector<Out> expected(Layer::OutputSize);
        layer.forward(input.data(), expected.data());

        const std::size_t span = (gap + inBytes > outBytes) ? (gap + inBytes) : outBytes;
        std::vector<int64_t> arena((span + sizeof(int64_t) - 1) / sizeof(int64_t) + 1, 0);
        unsigned char* const base = reinterpret_cast<unsigned char*>(arena.data());
        std::memcpy(base + gap, input.data(), inBytes);
        layer.forward(reinterpret_cast<const In*>(base + gap), reinterpret_cast<Out*>(base));
        return std::memcmp(base, expected.data(), outBytes) == 0;
    }

    template<typename Layer, bool PerChannel>
    void checkConv(uint32_t seed)
    {
        static_assert(::tinymind::QOverlap<Layer>::supported(), "row-ordered convolution");
        const std::size_t gap = ::tinymind::QOverlap<Layer>::displacement();
        ConvFixture<Layer> fixture(seed);
        Layer layer;
        fixture.bind(layer, PerChannelTag<PerChannel>());
        BOOST_TEST((overlappedMatches<Layer, int8_t, int8_t>(layer, gap, seed + 1u)));
    }

    // A max pool has no parameters; an average pool clamps to [qmin, qmax].
    template<typename Layer>
    void setRange(Layer&)
    {
    }

    inline void setRange(AvgPool& layer)
    {
        layer.qmin = -128;
        layer.qmax = 127;
    }

    template<typename Layer, typename Storage>
    void checkPool(uint32_t seed)
    {
        static_assert(::tinymind::QOverlap<Layer>::supported(), "row-ordered pool");
        const std::size_t gap = ::tinymind::QOverlap<Layer>::displacement();
        Layer layer = Layer();
        setRange(layer);
        BOOST_TEST((overlappedMatches<Layer, Storage, Storage>(layer, gap, seed)));
    }
} // namespace qoverlap_test

BOOST_AUTO_TEST_CASE(test_qoverlap_displacements)
{
    // The 32x32x16 3x3 convolution of the MLPerf Tiny ResNet-8 (stride 1,
    // padding 1): while it writes output row r it may still read input row
    // r - 1, so its output must start two rows (2 x 512 bytes) below.
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 32, 32, 16, 3, 3, 1, 1, 16, 1, 1, 1, 1> Res;
    const std::size_t res = ::tinymind::QOverlap<Res>::displacement();
    BOOST_TEST(res == 1024u);
    // Its 1x1 stride-2 shortcut reads input row 2r for output row r, which
    // leaves one output row of slack.
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 32, 32, 16, 1, 1, 2, 2, 32> Shortcut;
    const std::size_t shortcut = ::tinymind::QOverlap<Shortcut>::displacement();
    BOOST_TEST(shortcut == 512u);
    // An unpadded convolution reads from input row r onwards; with output
    // rows (7 x 5 bytes) wider than input rows (9 x 3), the last row decides.
    const std::size_t valid = ::tinymind::QOverlap<qoverlap_test::ValidConv>::displacement();
    BOOST_TEST(valid == 9u * 35u - 8u * 27u);

    // The kernels that reread their whole input may not overlap it.
    static_assert(!::tinymind::QOverlap<
                      ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 10, 10, 4, 3, 3> >::supported(),
                  "depthwise is channel-outer");
    static_assert(!::tinymind::QOverlap<
                      ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 6, 6, 5, 4> >::supported(),
                  "pointwise is filter-outer");
    static_assert(!::tinymind::QOverlap<::tinymind::QGlobalAvgPool2D<int8_t, int32_t, 4, 4, 8> >::supported(),
                  "global pooling reads every row for every channel");
}

BOOST_AUTO_TEST_CASE(test_qoverlap_layers_match_separate_buffers)
{
    using namespace qoverlap_test;
    checkConv<PatchConv, true>(11u);
    checkConv<RowsConv, true>(12u);
    checkConv<StridedConv, true>(13u);
    checkConv<StridedOneByOne, true>(14u);
    checkConv<WideningConv, true>(15u);
    checkConv<ValidConv, true>(16u);
    checkConv<PerTensorConv, false>(17u);
    checkConv<DirectConv, true>(22u);
    checkPool<MaxPool, int8_t>(18u);
    checkPool<PaddedMaxPool, int8_t>(19u);
    checkPool<WideMaxPool, int16_t>(20u);
    checkPool<AvgPool, int8_t>(21u);
}

BOOST_AUTO_TEST_CASE(test_qoverlap_detects_a_short_displacement)
{
    // The harness can see clobbered input: with its output starting at its
    // input, a convolution that reads its input in place overwrites the
    // columns its next output pixel reads. (The padded and patch paths copy
    // a band of rows or a row of patches first, so they would survive this
    // particular placement; the rule does not count on those copies.)
    using namespace qoverlap_test;
    ConvFixture<DirectConv> fixture(31u);
    DirectConv layer;
    fixture.bind(layer, qoverlap_test::PerChannelTag<true>());
    const std::size_t gap = ::tinymind::QOverlap<DirectConv>::displacement();
    BOOST_TEST(gap == 8u * 72u - 7u * 64u);
#if !TINYMIND_ENABLE_OPENMP
    // In the OpenMP build the filters of one output row run on several
    // threads, so this deliberate clobbering is also a data race, which the
    // TSan job reports. The placement at the displacement below races with
    // nothing: each row's threads join before the next row starts.
    BOOST_TEST(!(overlappedMatches<DirectConv, int8_t, int8_t>(layer, 0u, 32u)));
#endif
    BOOST_TEST((overlappedMatches<DirectConv, int8_t, int8_t>(layer, gap, 32u)));
}
