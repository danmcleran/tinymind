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

// Tests for QSlice and QTranspose (cpp/qlayout.hpp) and QBatchMatMul
// (cpp/qbatchmatmul.hpp). Included by quantization_unit_test.cpp inside its
// test suite, after <random> and <vector>.

namespace qlayout_test
{
    template<std::size_t P0, std::size_t P1, std::size_t P2, std::size_t P3>
    void checkTranspose()
    {
        // Dimensions 2, 3, 4, 5: every permutation changes the layout.
        typedef tinymind::QTranspose<int8_t, 2, 3, 4, 5, P0, P1, P2, P3> Layer;
        const std::size_t dims[4] = {2, 3, 4, 5};
        const std::size_t perm[4] = {P0, P1, P2, P3};
        int8_t in[120];
        for (int i = 0; i < 120; ++i)
        {
            in[i] = static_cast<int8_t>(i - 60);
        }
        int8_t out[120];
        const Layer layer = {};
        layer.forward(in, out);
        // Walk the output in order; idx[perm[k]] is output index k.
        std::size_t o = 0;
        std::size_t idx[4];
        for (std::size_t a = 0; a < dims[perm[0]]; ++a)
        {
            for (std::size_t b = 0; b < dims[perm[1]]; ++b)
            {
                for (std::size_t c = 0; c < dims[perm[2]]; ++c)
                {
                    for (std::size_t d = 0; d < dims[perm[3]]; ++d)
                    {
                        idx[perm[0]] = a;
                        idx[perm[1]] = b;
                        idx[perm[2]] = c;
                        idx[perm[3]] = d;
                        const std::size_t i = ((idx[0] * 3 + idx[1]) * 4 + idx[2]) * 5 + idx[3];
                        BOOST_TEST(out[o] == in[i]);
                        ++o;
                    }
                }
            }
        }
        const std::size_t size = Layer::OutputSize;
        BOOST_TEST(size == 120u);
    }

    // TFLite's BATCH_MATMUL for one batch, written out: an exact sum, then
    // MultiplyByQuantizedMultiplier, the zero point and the clamp.
    template<bool AdjX, bool AdjY, bool LhsB, bool RhsB>
    void checkBatchMatMul(std::mt19937& rng, int8_t zpL, int8_t zpR, int32_t multiplier, int32_t shift)
    {
        const std::size_t B = 3, M = 4, K = 5, N = 6;
        typedef tinymind::QBatchMatMul<int8_t, B, M, K, N, AdjX, AdjY, LhsB, RhsB> Layer;
        std::uniform_int_distribution<int> dist(-128, 127);
        std::vector<int8_t> lhs(Layer::LhsSize), rhs(Layer::RhsSize), out(Layer::OutputSize);
        for (int round = 0; round < 4; ++round)
        {
            for (auto& v : lhs)
            {
                v = static_cast<int8_t>(round == 0 ? -128 : dist(rng));
            }
            for (auto& v : rhs)
            {
                v = static_cast<int8_t>(round == 0 ? 127 : dist(rng));
            }
            const Layer layer = {zpL, zpR, {multiplier, shift, 3, -128, 127}};
            layer.forward(lhs.data(), rhs.data(), out.data());
            for (std::size_t b = 0; b < B; ++b)
            {
                for (std::size_t i = 0; i < M; ++i)
                {
                    for (std::size_t j = 0; j < N; ++j)
                    {
                        int64_t acc = 0;
                        for (std::size_t k = 0; k < K; ++k)
                        {
                            const std::size_t lb = LhsB ? 0 : b * M * K;
                            const std::size_t rb = RhsB ? 0 : b * K * N;
                            const int8_t l = lhs[lb + (AdjX ? k * M + i : i * K + k)];
                            const int8_t r = rhs[rb + (AdjY ? j * K + k : k * N + j)];
                            acc += (static_cast<int64_t>(l) - zpL) * (static_cast<int64_t>(r) - zpR);
                        }
                        int32_t v = tinymind::multiplyByQuantizedMultiplier(static_cast<int32_t>(acc), multiplier,
                                                                            shift) + 3;
                        v = std::max<int32_t>(-128, std::min<int32_t>(127, v));
                        BOOST_TEST(out[(b * M + i) * N + j] == v);
                    }
                }
            }
        }
    }
} // namespace qlayout_test

BOOST_AUTO_TEST_CASE(qslice_every_offset)
{
    // [2][5][3] sliced along the middle axis.
    int8_t in[30];
    for (int i = 0; i < 30; ++i)
    {
        in[i] = static_cast<int8_t>(3 * i - 45);
    }
    const tinymind::QSlice<int8_t, 2, 5, 3, 0, 2> first = {};
    const tinymind::QSlice<int8_t, 2, 5, 3, 2, 3> second = {};
    int8_t a[12], b[18];
    first.forward(in, a);
    second.forward(in, b);
    for (std::size_t o = 0; o < 2; ++o)
    {
        for (std::size_t k = 0; k < 2 * 3; ++k)
        {
            BOOST_TEST(a[o * 6 + k] == in[o * 15 + k]);
        }
        for (std::size_t k = 0; k < 3 * 3; ++k)
        {
            BOOST_TEST(b[o * 9 + k] == in[o * 15 + 6 + k]);
        }
    }
}

BOOST_AUTO_TEST_CASE(qtranspose_every_permutation)
{
    using namespace qlayout_test;
    checkTranspose<0, 1, 2, 3>(); checkTranspose<0, 1, 3, 2>(); checkTranspose<0, 2, 1, 3>();
    checkTranspose<0, 2, 3, 1>(); checkTranspose<0, 3, 1, 2>(); checkTranspose<0, 3, 2, 1>();
    checkTranspose<1, 0, 2, 3>(); checkTranspose<1, 0, 3, 2>(); checkTranspose<1, 2, 0, 3>();
    checkTranspose<1, 2, 3, 0>(); checkTranspose<1, 3, 0, 2>(); checkTranspose<1, 3, 2, 0>();
    checkTranspose<2, 0, 1, 3>(); checkTranspose<2, 0, 3, 1>(); checkTranspose<2, 1, 0, 3>();
    checkTranspose<2, 1, 3, 0>(); checkTranspose<2, 3, 0, 1>(); checkTranspose<2, 3, 1, 0>();
    checkTranspose<3, 0, 1, 2>(); checkTranspose<3, 0, 2, 1>(); checkTranspose<3, 1, 0, 2>();
    checkTranspose<3, 1, 2, 0>(); checkTranspose<3, 2, 0, 1>(); checkTranspose<3, 2, 1, 0>();
}

BOOST_AUTO_TEST_CASE(qbatch_matmul_matches_tflite)
{
    using namespace qlayout_test;
    std::mt19937 rng(43);
    // A multiplier below one half with a right shift, and one that shifts
    // left, with zero points at both extremes.
    checkBatchMatMul<false, false, false, false>(rng, -128, 127, 1518500250, 9);
    checkBatchMatMul<true, false, false, false>(rng, 5, -3, 1073741824, -1);
    checkBatchMatMul<false, true, false, false>(rng, 0, 0, 1518500250, 9);
    checkBatchMatMul<true, true, false, true>(rng, -7, 12, 1932735283, 11);
    checkBatchMatMul<false, false, true, false>(rng, 127, -128, 1073741824, 10);
}
