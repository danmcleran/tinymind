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

// Tests for cpp/qbanded.hpp, included by quantization_unit_test.cpp after
// qoverlap_tests.hpp (whose fixtures they reuse): a banded layer gives its
// layer's outputs bit for bit, also with its output overlapping its input at
// QOverlap's displacement.

namespace qbanded_test
{
    using qoverlap_test::RQ;
    using qoverlap_test::fillRandom;

    // Depthwise: padded 3x3 (the MLPerf Tiny keyword-spotting DS-CNN's
    // shape), stride 2 with TFLite's uneven SAME split, a 5x5 kernel whose
    // bottom padding (2) exceeds its stride, and an unpadded one.
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 25, 5, 16, 3, 3, 1, 1, 1, 1, 1, 1> KwsDw;
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 12, 10, 8, 3, 3, 2, 2, 0, 1, 0, 1> StridedDw;
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 11, 7, 4, 5, 5, 1, 1, 2, 2, 2, 2> WideDw;
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 9, 6, 8, 3, 3> ValidDw;
    // A filter along time, whose bands run through the line path.
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 60, 1, 6, 17, 1, 1, 1, 8, 8, 0, 0> TimeDw;
    // Pointwise, per channel and per tensor, narrowing and widening.
    typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 25, 5, 16, 16> KwsPw;
    typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 7, 6, 8, 24> WidePw;
    typedef ::tinymind::QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, 9, 4, 12, 5> PerTensorPw;

    template<typename Layer>
    struct Params
    {
        std::vector<int8_t> weights;
        std::vector<int32_t> biases;
        std::vector<RQ> requantizers;

        Params(std::size_t totalWeights, std::size_t channels, uint32_t seed)
            : weights(totalWeights), biases(channels), requantizers(channels)
        {
            std::mt19937 rng(seed);
            fillRandom(weights, rng);
            std::uniform_int_distribution<int> b(-3000, 3000);
            for (std::size_t c = 0; c < channels; ++c)
            {
                biases[c] = b(rng);
                int32_t multiplier = 0;
                int32_t shift = 0;
                ::tinymind::quantizeMultiplier(0.004 * (1.0 + 0.05 * static_cast<double>(c)), multiplier, shift);
                requantizers[c].multiplier = multiplier;
                requantizers[c].shift = shift;
                requantizers[c].zero_point = 5;
                requantizers[c].qmin = -128;
                requantizers[c].qmax = 127;
            }
        }
    };

    // Every layer takes one requantizer per channel but the per-tensor
    // pointwise one, which takes the first.
    template<typename Layer, typename P>
    void bind(Layer& layer, const P& p)
    {
        layer.weights = p.weights.data();
        layer.biases = p.biases.data();
        layer.input_zero_point = -6;
        layer.requantizers = p.requantizers.data();
    }

    template<typename I, typename Wt, typename A, typename O, std::size_t H, std::size_t W, std::size_t C,
             std::size_t F, typename P>
    void bind(::tinymind::QPointwiseConv2D<I, Wt, A, O, H, W, C, F>& layer, const P& p)
    {
        layer.weights = p.weights.data();
        layer.biases = p.biases.data();
        layer.input_zero_point = -6;
        layer.requantizer = p.requantizers[0];
    }

    // Runs Banded against its layer, into separate buffers and with the
    // output gap bytes below the input in one buffer; returns how many output
    // bytes differ from the layer's (separate, overlapped).
    template<typename Layer, std::size_t BandRows>
    std::pair<std::size_t, std::size_t> compare(std::size_t gap, uint32_t seed)
    {
        typedef ::tinymind::QBanded<Layer, BandRows> Banded;
        const Params<Layer> params(Layer::TotalWeights,
                                   Layer::OutputSize / (Layer::OutputHeight * Layer::OutputWidth), seed);
        Layer layer = Layer();
        bind(layer, params);
        const Banded banded = {layer};

        std::vector<int8_t> input(Layer::InputSize);
        std::mt19937 rng(seed + 7u);
        fillRandom(input, rng);
        std::vector<int8_t> want(Layer::OutputSize);
        layer.forward(input.data(), want.data());

        std::vector<int8_t> got(Banded::OutputSize);
        banded.forward(input.data(), got.data());
        std::size_t separate = 0;
        for (std::size_t i = 0; i < want.size(); ++i)
        {
            separate += (got[i] != want[i]) ? 1u : 0u;
        }

        const std::size_t span = (gap + Layer::InputSize > Layer::OutputSize) ? gap + Layer::InputSize
                                                                               : Layer::OutputSize;
        std::vector<int8_t> arena(span + 8, 0);
        std::memcpy(arena.data() + gap, input.data(), Layer::InputSize);
        banded.forward(arena.data() + gap, arena.data());
        std::size_t overlapped = 0;
        for (std::size_t i = 0; i < want.size(); ++i)
        {
            overlapped += (arena[i] != want[i]) ? 1u : 0u;
        }
        return std::make_pair(separate, overlapped);
    }

    template<typename Layer, std::size_t BandRows>
    void check(uint32_t seed)
    {
        typedef ::tinymind::QBanded<Layer, BandRows> Banded;
        static_assert(::tinymind::QOverlap<Banded>::supported(), "banded layers overlap");
        static_assert(!::tinymind::QOverlap<Layer>::supported(), "the layer itself does not");
        const std::size_t gap = ::tinymind::QOverlap<Banded>::displacement();
        const std::pair<std::size_t, std::size_t> diff = compare<Layer, BandRows>(gap, seed);
        BOOST_TEST(diff.first == 0u);
        BOOST_TEST(diff.second == 0u);
    }
} // namespace qbanded_test

BOOST_AUTO_TEST_CASE(test_qbanded_matches_its_layer)
{
    using namespace qbanded_test;
    check<KwsDw, 1>(41u);
    check<KwsDw, 2>(42u);
    check<KwsDw, 7>(43u);
    check<KwsDw, 24>(44u);
    check<StridedDw, 1>(45u);
    check<StridedDw, 4>(46u);
    check<WideDw, 1>(47u);
    check<WideDw, 3>(48u);
    check<WideDw, 10>(49u);
    check<TimeDw, 1>(71u);
    check<TimeDw, 9>(72u);
    check<ValidDw, 1>(50u);
    check<ValidDw, 4>(51u);
    check<KwsPw, 1>(52u);
    check<KwsPw, 4>(53u);
    check<WidePw, 1>(54u);
    check<WidePw, 2>(55u);
    check<PerTensorPw, 1>(56u);
    check<PerTensorPw, 4>(57u);
}

BOOST_AUTO_TEST_CASE(test_qbanded_displacements)
{
    using namespace qbanded_test;
    // The keyword-spotting depthwise layer (25 x 5 x 64, 3x3, padding 1) in
    // one-row bands: band r reads from input row r - 1, so its output must
    // start two rows (2 x 320 bytes) below; the pointwise layer after it,
    // one row.
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 25, 5, 64, 3, 3, 1, 1, 1, 1, 1, 1> Dw;
    typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 25, 5, 64, 64> Pw;
    const std::size_t dw = ::tinymind::QOverlap< ::tinymind::QBanded<Dw, 1> >::displacement();
    const std::size_t pw = ::tinymind::QOverlap< ::tinymind::QBanded<Pw, 1> >::displacement();
    BOOST_TEST(dw == 640u);
    BOOST_TEST(pw == 320u);
    // Taller bands need more: a band of five rows writes five output rows
    // while it still reads its five input rows.
    const std::size_t pw5 = ::tinymind::QOverlap< ::tinymind::QBanded<Pw, 5> >::displacement();
    BOOST_TEST(pw5 == 1600u);
    // A widening pointwise layer is bound by its last band.
    const std::size_t wide = ::tinymind::QOverlap< ::tinymind::QBanded<WidePw, 1> >::displacement();
    BOOST_TEST(wide == 7u * 6u * 24u - 6u * 6u * 8u);
}

BOOST_AUTO_TEST_CASE(test_qbanded_detects_a_short_displacement)
{
    // A banded layer whose output starts too high writes over input that its
    // band still reads, and the harness sees it. The pointwise layer is one
    // row short. The depthwise one is a row and a byte short: a whole row
    // short, each output byte would land on its own channel of a row that
    // channel has already read and no later band reads, which is safe (the
    // rule is conservative there), and the extra byte puts each output on the
    // next channel's input, not yet read.
    using namespace qbanded_test;
    const std::size_t dw = ::tinymind::QOverlap< ::tinymind::QBanded<KwsDw, 1> >::displacement();
    const std::size_t pw = ::tinymind::QOverlap< ::tinymind::QBanded<KwsPw, 1> >::displacement();
    const std::pair<std::size_t, std::size_t> shortDw = compare<KwsDw, 1>(dw - 5u * 16u - 1u, 61u);
    const std::pair<std::size_t, std::size_t> shortPw = compare<KwsPw, 1>(pw - 5u * 16u, 62u);
    BOOST_TEST(shortDw.first == 0u);
    BOOST_TEST(shortDw.second > 0u);
    BOOST_TEST(shortPw.first == 0u);
    BOOST_TEST(shortPw.second > 0u);
}
