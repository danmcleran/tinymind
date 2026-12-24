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

// Tests for the line path of cpp/qdepthwiseconv2d.hpp (one-dimensional
// kernels at stride 1, such as a filter along time), included by
// quantization_unit_test.cpp. The expected outputs come from a reference
// computed tap by tap: bias + sum w * (x - zp), padding contributing nothing,
// then Requantizer::apply.

namespace qdepthwise_line_test
{
    // One layer shape: kernel length, its line's length and padding, and the
    // lines beside it. Down the rows, or along them.
    template<typename Input, typename Accum, typename Output, bool DownRows, std::size_t Samples,
             std::size_t Lines, std::size_t C, std::size_t Taps, std::size_t Before, std::size_t After>
    struct Shape
    {
        typedef ::tinymind::QDepthwiseConv2D<Input, int8_t, Accum, Output, DownRows ? Samples : Lines,
                                             DownRows ? Lines : Samples, C, DownRows ? Taps : 1,
                                             DownRows ? 1 : Taps, 1, 1, DownRows ? Before : 0,
                                             DownRows ? After : 0, DownRows ? 0 : Before, DownRows ? 0 : After>
            Layer;
        static constexpr std::size_t Outputs = Samples + Before + After - Taps + 1;

        static std::size_t at(std::size_t line, std::size_t position, std::size_t c)
        {
            return (DownRows ? position * Lines + line : line * Samples + position) * C + c;
        }
        static std::size_t outAt(std::size_t line, std::size_t position, std::size_t c)
        {
            return (DownRows ? position * Lines + line : line * Outputs + position) * C + c;
        }

        static void check(const std::vector<Input>& input, const std::vector<int8_t>& weights,
                          const Accum* biases, Input zp, const ::tinymind::Requantizer<Accum, Output>* rqs)
        {
            const std::size_t outputSize = Layer::OutputSize;
            std::vector<Output> want(outputSize);
            for (std::size_t l = 0; l < Lines; ++l)
            {
                for (std::size_t o = 0; o < Outputs; ++o)
                {
                    for (std::size_t c = 0; c < C; ++c)
                    {
                        Accum acc = (biases != nullptr) ? biases[c] : 0;
                        for (std::size_t k = 0; k < Taps; ++k)
                        {
                            if ((o + k >= Before) && (o + k < Before + Samples))
                            {
                                acc += static_cast<Accum>(weights[c * Taps + k]) *
                                       (static_cast<Accum>(input[at(l, o + k - Before, c)]) - static_cast<Accum>(zp));
                            }
                        }
                        want[outAt(l, o, c)] = rqs[c].apply(acc);
                    }
                }
            }
            // One element of slack on either side: a write outside the
            // output must not go unnoticed.
            std::vector<Output> got(outputSize + 2, static_cast<Output>(77));
            const Layer layer = {weights.data(), biases, zp, rqs};
            layer.forward(input.data(), got.data() + 1);
            BOOST_TEST(static_cast<int>(got.front()) == 77);
            BOOST_TEST(static_cast<int>(got.back()) == 77);
            BOOST_TEST(std::vector<Output>(got.begin() + 1, got.end() - 1) == want, boost::test_tools::per_element());
        }
    };

    template<bool DownRows, std::size_t Samples, std::size_t Lines, std::size_t C, std::size_t Taps,
             std::size_t Before, std::size_t After>
    void checkInt8()
    {
        typedef Shape<int8_t, int32_t, int8_t, DownRows, Samples, Lines, C, Taps, Before, After> S;
        std::vector<int8_t> input(Samples * Lines * C);
        std::vector<int8_t> weights(C * Taps);
        std::vector<int32_t> biases(C);
        ::tinymind::Requantizer<int32_t, int8_t> rqs[C];
        for (int8_t& v : input) { v = padTestByte(); }
        for (int8_t& v : weights) { v = padTestByte(); }
        for (std::size_t c = 0; c < C; ++c) { biases[c] = 1900 - static_cast<int32_t>(c) * 777; }
        const int8_t zeroPoints[] = {-128, -9, 0, 127};
        for (int kind = 0; kind < 3; ++kind)
        {
            if (kind == 0)
            {
                padTestRequantizers<C>(rqs);
            }
            else
            {
                variedFastRequantizers<C>(rqs, kind == 2);
            }
            for (int8_t zp : zeroPoints)
            {
                S::check(input, weights, (kind == 1) ? nullptr : biases.data(), zp, rqs);
            }
        }
    }

    template<bool DownRows, std::size_t Samples, std::size_t Lines, std::size_t C, std::size_t Taps,
             std::size_t Before, std::size_t After>
    void checkInt16()
    {
        typedef Shape<int16_t, int64_t, int16_t, DownRows, Samples, Lines, C, Taps, Before, After> S;
        std::vector<int16_t> input(Samples * Lines * C);
        std::vector<int8_t> weights(C * Taps);
        std::vector<int64_t> biases(C);
        ::tinymind::Requantizer<int64_t, int16_t> rqs[C];
        for (std::size_t c = 0; c < C; ++c)
        {
            biases[c] = static_cast<int64_t>(c) * 100003 - 250000;
            rqs[c].multiplier = 0x4000 + static_cast<int32_t>(c) * 331;
            rqs[c].shift = 7 + static_cast<int32_t>(c % 3);
            rqs[c].zero_point = 0;
            rqs[c].qmin = (c % 3 == 1) ? static_cast<int16_t>(-9000) : static_cast<int16_t>(-32768);
            rqs[c].qmax = 32767;
        }
        for (int extreme = 0; extreme < 2; ++extreme)
        {
            for (int16_t& v : input)
            {
                v = extreme ? static_cast<int16_t>(-32768)
                            : static_cast<int16_t>(padTestByte() * 256 + static_cast<uint8_t>(padTestByte()));
            }
            for (int8_t& v : weights) { v = extreme ? static_cast<int8_t>(-128) : padTestByte(); }
            S::check(input, weights, biases.data(), 0, rqs);
        }
    }
} // namespace qdepthwise_line_test

BOOST_AUTO_TEST_CASE(qdepthwise_lines_match_reference)
{
    using namespace qdepthwise_line_test;
    checkInt8<true, 107, 1, 16, 43, 21, 21>();  // the EEGNet example's filter along time: 107 outputs
    checkInt8<true, 35, 1, 16, 16, 7, 8>();     // and its second one: 35 outputs
    checkInt8<true, 50, 3, 5, 43, 0, 0>();      // unpadded, three columns, eight outputs
    checkInt8<true, 24, 2, 3, 3, 1, 1>();       // short and padded
    checkInt8<true, 17, 1, 3, 2, 1, 0>();       // two taps; 17 outputs, one past a block
    checkInt8<true, 6, 2, 3, 1, 1, 1>();        // one tap
    checkInt8<true, 34, 1, 9, 18, 9, 8>();      // 34 outputs, two past a block of 32
    checkInt8<true, 33, 1, 2, 17, 8, 8>();      // odd taps, one past a block of 32
    checkInt8<true, 3, 2, 4, 8, 4, 4>();        // windows longer than the input
    checkInt8<true, 2, 1, 2, 5, 7, 6>();        // windows wholly in the padding
    checkInt8<true, 1, 1, 3, 3, 1, 2>();        // one sample, two outputs
    checkInt8<true, 80, 1, 2, 16, 0, 0>();      // unpadded: 65 outputs
    checkInt8<false, 107, 2, 4, 43, 21, 21>();  // along the rows, as Keras lays out (electrodes, samples)
    checkInt8<false, 40, 3, 5, 10, 0, 0>();     // unpadded
    checkInt8<false, 20, 2, 6, 11, 5, 3>();     // uneven padding, odd taps
    checkInt8<false, 6, 1, 3, 12, 9, 9>();      // padding wider than half the input
}

// Layers next to the line path's limits, which the other paths run.
BOOST_AUTO_TEST_CASE(qdepthwise_lines_boundaries_match_reference)
{
    using namespace qdepthwise_line_test;
    checkInt8<true, 30, 1, 3, 15, 0, 0>();
    checkInt8<true, 22, 1, 3, 16, 0, 0>();
    checkInt8<true, 23, 1, 3, 16, 0, 0>();
    checkInt8<true, 5, 2, 3, 7, 1, 1>();
    checkInt8<false, 30, 2, 3, 9, 4, 4>();
    checkInt8<false, 16, 2, 3, 10, 0, 0>();
    checkInt8<false, 17, 2, 3, 10, 0, 0>();

    typedef ::tinymind::detail::DepthwiseUsesLines<43, 107, true, true> Eeg;
    typedef ::tinymind::detail::DepthwiseUsesLines<1, 2, true, true> Shortest;
    typedef ::tinymind::detail::DepthwiseUsesLines<16, 8, true, false> Unpadded;
    typedef ::tinymind::detail::DepthwiseUsesLines<15, 8, true, false> UnpaddedShort;
    typedef ::tinymind::detail::DepthwiseUsesLines<16, 7, true, false> UnpaddedFew;
    typedef ::tinymind::detail::DepthwiseUsesLines<10, 8, false, true> Along;
    typedef ::tinymind::detail::DepthwiseUsesLines<9, 8, false, true> AlongShort;
    typedef ::tinymind::detail::DepthwiseUsesLines<TINYMIND_CONV_PAD_BAND_MAX_BYTES / 2 - 32, 8, true, true> Longest;
    typedef ::tinymind::detail::DepthwiseUsesLines<TINYMIND_CONV_PAD_BAND_MAX_BYTES / 2 - 31, 8, true, true> TooLong;
    static_assert(Eeg::value && Shortest::value && Unpadded::value && Along::value && Longest::value,
                  "through the line path");
    static_assert(!UnpaddedShort::value && !UnpaddedFew::value && !AlongShort::value && !TooLong::value,
                  "through the other paths");
}

// 16x8: int16 inputs summed in int32 for up to 256 taps, also with every
// product at its largest, (-32768) * (-128), where the 256 terms reach 2^30.
// Longer kernels are summed in int64, by the other paths: 520 such terms do
// not fit int32.
BOOST_AUTO_TEST_CASE(qdepthwise_lines_int16_match_reference)
{
    using namespace qdepthwise_line_test;
    checkInt16<true, 60, 1, 5, 43, 21, 21>();
    checkInt16<true, 41, 2, 3, 6, 2, 3>();
    checkInt16<false, 40, 2, 4, 11, 5, 5>();
    checkInt16<true, 270, 1, 2, 256, 0, 0>();
    checkInt16<true, 270, 1, 2, 257, 0, 0>();
    checkInt16<true, 530, 1, 1, 520, 0, 0>();
}

// Int4 and palettized weights decode through WeightArray in the same loop.
BOOST_AUTO_TEST_CASE(qdepthwise_lines_int4_match_int8)
{
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 50, 1, 5, 21, 1, 1, 1, 10, 10, 0, 0> Int8;
    typedef ::tinymind::QDepthwiseConv2DInt4<int8_t, int32_t, int8_t, 50, 1, 5, 21, 1, 1, 1, 10, 10, 0, 0> Int4;
    const std::size_t total = Int8::TotalWeights;
    const std::size_t outputSize = Int8::OutputSize;
    std::vector<int8_t> input(250);
    std::vector<int8_t> weights(total);
    std::vector<uint8_t> packed(::tinymind::int4PackedBytes(total));
    for (int8_t& v : input) { v = padTestByte(); }
    for (int8_t& v : weights) { v = static_cast<int8_t>((static_cast<uint8_t>(padTestByte()) & 15) - 8); }
    ::tinymind::packInt4(weights.data(), total, packed.data());
    const int32_t biases[5] = {40, -900, 0, 1200, -31};
    ::tinymind::Requantizer<int32_t, int8_t> rqs[5];
    padTestRequantizers<5>(rqs);
    std::vector<int8_t> want(outputSize);
    std::vector<int8_t> got(outputSize);
    const Int8 int8Layer = {weights.data(), biases, -5, rqs};
    const Int4 int4Layer = {packed.data(), biases, -5, rqs};
    int8Layer.forward(input.data(), want.data());
    int4Layer.forward(input.data(), got.data());
    BOOST_TEST(got == want, boost::test_tools::per_element());
}

// The kernel itself, and its form for cores without a vector unit, which a
// host build does not select.
BOOST_AUTO_TEST_CASE(filter_sums_match_reference)
{
    for (std::size_t taps = 2; taps <= 44; taps += 2)
    {
        for (std::size_t blocks = 0; blocks <= 3; ++blocks)
        {
            std::vector<int16_t> x(taps + 4 * blocks);
            std::vector<int16_t> w(taps);
            for (int16_t& v : x) { v = static_cast<int16_t>(padTestByte() * 256 + 91); }
            for (int16_t& v : w) { v = padTestByte(); }
            const int32_t start = -12345;
            std::vector<int32_t> want(4 * blocks + 1, 7);
            for (std::size_t j = 0; j < 4 * blocks; ++j)
            {
                want[j] = start;
                for (std::size_t k = 0; k < taps; ++k)
                {
                    want[j] += static_cast<int32_t>(w[k]) * static_cast<int32_t>(x[j + k]);
                }
            }
            std::vector<int32_t> got(4 * blocks + 1, 7);
            ::tinymind::simd::filterSums(x.data(), w.data(), taps, blocks, start, got.data());
            BOOST_TEST(got == want, boost::test_tools::per_element());
            std::vector<int32_t> scalar(4 * blocks + 1, 7);
            ::tinymind::simd::filterSumsScalar4(x.data(), w.data(), taps, blocks, start, scalar.data());
            BOOST_TEST(scalar == want, boost::test_tools::per_element());
        }
    }
}
