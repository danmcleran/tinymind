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

// Tests for cpp/qrowband.hpp, included by quantization_unit_test.cpp after
// qbanded_tests.hpp (whose fixtures they reuse): every band of a layer,
// computed from a buffer that holds only the input rows the band reads,
// gives the layer's output rows bit for bit; and a chain of layers run one
// output row at a time through windows of a few rows gives the chain's
// output.

namespace qrowband_test
{
    using qbanded_test::Params;
    using qoverlap_test::fillRandom;

    // Convolutions: TFLite SAME with stride 2 (one row of padding after),
    // padded 3x3, a 5x5 whose bottom padding exceeds its stride, and VALID.
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 16, 9, 3, 3, 3, 2, 2, 6, 0, 1, 0, 1>
        StemConv;
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 11, 7, 4, 3, 3, 1, 1, 5, 1, 1, 1, 1>
        PaddedConv;
    typedef ::tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, 13, 6, 2, 5, 5, 1, 1, 3, 2, 2, 2, 2> WideConv;
    typedef ::tinymind::QConv2D<int8_t, int8_t, int32_t, int8_t, 10, 5, 3, 3, 2, 3, 1, 4> StridedValidConv;
    // Pools: SAME max pool with stride 2 over odd rows, an average pool whose
    // border windows divide by their own tap count, and a plain 2x2.
    typedef ::tinymind::QMaxPool2D<int8_t, 9, 11, 3, 3, 3, 2, 2, 1, 1, 1, 1> SameMaxPool;
    typedef ::tinymind::QAvgPool2D<int8_t, int32_t, 8, 6, 4, 3, 3, 1, 1, 1, 1, 1, 1> SameAvgPool;
    typedef ::tinymind::QMaxPool2D<int8_t, 10, 6, 5, 2, 2> PlainMaxPool;

    template<typename I, typename Wt, typename A, typename O, std::size_t H, std::size_t W, std::size_t C,
             std::size_t KH, std::size_t KW, std::size_t SH, std::size_t SW, std::size_t F, std::size_t PT,
             std::size_t PB, std::size_t PL, std::size_t PR, typename P>
    void bindLayer(::tinymind::QConv2D<I, Wt, A, O, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR>& layer, const P& p)
    {
        layer.weights = p.weights.data();
        layer.biases = p.biases.data();
        layer.input_zero_point = -6;
        layer.requantizer = p.requantizers[0];
    }

    template<typename Layer, typename P>
    void bindLayer(Layer& layer, const P& p)
    {
        qbanded_test::bind(layer, p);
    }

    // A layer with weights, bound to parameters from seed.
    template<typename Layer>
    struct Fixture
    {
        Params<Layer> params;
        Layer layer;

        explicit Fixture(uint32_t seed)
            : params(Layer::TotalWeights, Layer::OutputSize / (Layer::OutputHeight * Layer::OutputWidth), seed),
              layer()
        {
            bindLayer(layer, params);
        }
    };

    template<typename S, std::size_t H, std::size_t W, std::size_t C, std::size_t PH, std::size_t PW,
             std::size_t SH, std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    struct Fixture< ::tinymind::QMaxPool2D<S, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR> >
    {
        ::tinymind::QMaxPool2D<S, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR> layer;

        explicit Fixture(uint32_t) : layer()
        {
        }
    };

    template<typename S, typename A, std::size_t H, std::size_t W, std::size_t C, std::size_t PH, std::size_t PW,
             std::size_t SH, std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    struct Fixture< ::tinymind::QAvgPool2D<S, A, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR> >
    {
        ::tinymind::QAvgPool2D<S, A, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR> layer;

        explicit Fixture(uint32_t)
        {
            layer.qmin = -100;
            layer.qmax = 90;
        }
    };

    // Runs every band of BandRows rows, each from a buffer that holds just
    // the rows it reads, and returns how many output values differ from the
    // layer's.
    template<typename Layer, std::size_t BandRows>
    std::size_t compare(uint32_t seed)
    {
        typedef ::tinymind::QRowBandRun<Layer, BandRows> Run;
        typedef typename Run::Bands Bands;
        typedef ::tinymind::QRowBandTraits<Layer> Traits;
        const Fixture<Layer> fixture(seed);

        std::vector<int8_t> input(Traits::InputHeight * Run::InputRowSize);
        std::mt19937 rng(seed + 11u);
        fillRandom(input, rng);
        std::vector<int8_t> want(Traits::OutputHeight * Run::OutputRowSize);
        fixture.layer.forward(input.data(), want.data());

        std::vector<int8_t> got(want.size(), 0);
        for (std::size_t b = 0; b < Bands::Count; ++b)
        {
            const std::vector<int8_t> rows(input.begin() + static_cast<std::ptrdiff_t>(Bands::start(b) * Run::InputRowSize),
                                           input.begin() + static_cast<std::ptrdiff_t>((Bands::start(b) + Bands::rows(b)) *
                                                                                        Run::InputRowSize));
            Run::run(fixture.layer, b, rows.data(), got.data() + b * BandRows * Run::OutputRowSize);
        }
        std::size_t differ = 0;
        for (std::size_t i = 0; i < want.size(); ++i)
        {
            differ += (got[i] != want[i]) ? 1u : 0u;
        }
        return differ;
    }

} // namespace qrowband_test

BOOST_AUTO_TEST_CASE(test_qrowband_every_band_matches_its_layer)
{
    using namespace qrowband_test;
    BOOST_TEST((compare<StemConv, 1>(61u)) == 0u);
    BOOST_TEST((compare<StemConv, 3>(62u)) == 0u);
    BOOST_TEST((compare<PaddedConv, 1>(63u)) == 0u);
    BOOST_TEST((compare<PaddedConv, 2>(64u)) == 0u);
    BOOST_TEST((compare<WideConv, 1>(65u)) == 0u);
    BOOST_TEST((compare<WideConv, 4>(66u)) == 0u);
    BOOST_TEST((compare<StridedValidConv, 1>(67u)) == 0u);
    BOOST_TEST((compare<StridedValidConv, 2>(68u)) == 0u);
    BOOST_TEST((compare<qbanded_test::KwsDw, 1>(69u)) == 0u);
    BOOST_TEST((compare<qbanded_test::StridedDw, 1>(70u)) == 0u);
    BOOST_TEST((compare<qbanded_test::WideDw, 2>(71u)) == 0u);
    BOOST_TEST((compare<qbanded_test::ValidDw, 3>(72u)) == 0u);
    BOOST_TEST((compare<qbanded_test::KwsPw, 1>(73u)) == 0u);
    BOOST_TEST((compare<qbanded_test::PerTensorPw, 2>(74u)) == 0u);
    BOOST_TEST((compare<SameMaxPool, 1>(75u)) == 0u);
    BOOST_TEST((compare<SameMaxPool, 2>(76u)) == 0u);
    BOOST_TEST((compare<SameAvgPool, 1>(77u)) == 0u);
    BOOST_TEST((compare<SameAvgPool, 3>(78u)) == 0u);
    BOOST_TEST((compare<PlainMaxPool, 1>(79u)) == 0u);
    // A band as tall as the layer is the layer.
    BOOST_TEST((compare<PaddedConv, 11>(80u)) == 0u);
}

BOOST_AUTO_TEST_CASE(test_qrowband_streamed_chain_matches_the_chain)
{
    using namespace qrowband_test;
    // A MobileNet-style stem: a stride-2 SAME convolution, a padded 3x3
    // depthwise layer, a pointwise layer and a SAME max pool, run one output
    // row of each layer at a time. Each intermediate tensor lives in a window
    // of as many rows as its reader's kernel; only the input and the last
    // output exist in full.
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 20, 10, 1, 3, 3, 2, 2, 8, 0, 1, 0, 1>
        L0;
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 10, 5, 8, 3, 3, 1, 1, 1, 1, 1, 1> L1;
    typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 10, 5, 8, 12> L2;
    typedef ::tinymind::QMaxPool2D<int8_t, 10, 5, 12, 3, 3, 2, 2, 1, 1, 1, 1> L3;
    typedef ::tinymind::QRowBandRun<L0, 1> R0;
    typedef ::tinymind::QRowBandRun<L1, 1> R1;
    typedef ::tinymind::QRowBandRun<L2, 1> R2;
    typedef ::tinymind::QRowBandRun<L3, 1> R3;
    const Fixture<L0> f0(81u);
    const Fixture<L1> f1(82u);
    const Fixture<L2> f2(83u);
    const Fixture<L3> f3(84u);

    std::vector<int8_t> input(20 * 10);
    std::mt19937 rng(85u);
    fillRandom(input, rng);
    std::vector<int8_t> a(L0::OutputSize);
    std::vector<int8_t> b(L1::OutputSize);
    std::vector<int8_t> c(L2::OutputSize);
    std::vector<int8_t> want(L3::OutputSize);
    f0.layer.forward(input.data(), a.data());
    f1.layer.forward(a.data(), b.data());
    f2.layer.forward(b.data(), c.data());
    f3.layer.forward(c.data(), want.data());

    // Windows: L1 reads 3 rows of L0's output, L2 one of L1's, L3 3 of L2's.
    const std::size_t rows1 = R1::windowRows();
    const std::size_t rows2 = R2::windowRows();
    const std::size_t rows3 = R3::windowRows();
    BOOST_TEST(rows1 == 3u);
    BOOST_TEST(rows2 == 1u);
    BOOST_TEST(rows3 == 3u);
    int8_t buffer0[R0::OutputRowSize * 3];
    int8_t buffer1[R1::OutputRowSize * 1];
    int8_t buffer2[R2::OutputRowSize * 3];
    ::tinymind::QRowWindow<int8_t, R0::OutputRowSize, 3> w0 = {buffer0, 0, 0};
    ::tinymind::QRowWindow<int8_t, R1::OutputRowSize, 1> w1 = {buffer1, 0, 0};
    ::tinymind::QRowWindow<int8_t, R2::OutputRowSize, 3> w2 = {buffer2, 0, 0};
    std::vector<int8_t> got(L3::OutputSize, 0);
    std::size_t done[4] = {0, 0, 0, 0};
    // Pull: run the deepest layer whose next band's input rows exist; each
    // layer runs only when the next one needs its row, so a window of
    // windowRows() rows never drops a row still to be read.
    while (done[3] < R3::Bands::Count)
    {
        if (done[2] >= R3::inputEnd(done[3]))
        {
            R3::run(f3.layer, done[3], w2.row(R3::Bands::start(done[3])), got.data() + done[3] * R3::OutputRowSize);
            ++done[3];
        }
        else if (done[1] >= R2::inputEnd(done[2]))
        {
            R2::run(f2.layer, done[2], w1.row(R2::Bands::start(done[2])), w2.push());
            ++done[2];
        }
        else if (done[0] >= R1::inputEnd(done[1]))
        {
            R1::run(f1.layer, done[1], w0.row(R1::Bands::start(done[1])), w1.push());
            ++done[1];
        }
        else
        {
            R0::run(f0.layer, done[0], input.data() + R0::Bands::start(done[0]) * R0::InputRowSize, w0.push());
            ++done[0];
        }
    }
    std::size_t differ = 0;
    for (std::size_t i = 0; i < want.size(); ++i)
    {
        differ += (got[i] != want[i]) ? 1u : 0u;
    }
    BOOST_TEST(differ == 0u);
    // The windows hold 3 + 1 + 3 rows against the 30 rows of the three
    // intermediate tensors.
    BOOST_TEST(sizeof(buffer0) + sizeof(buffer1) + sizeof(buffer2) ==
               3 * R0::OutputRowSize + R1::OutputRowSize + 3 * R2::OutputRowSize);
}
