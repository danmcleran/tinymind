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

/*
 * QCrossAttentionSoftmax1D with the caller's scratch arrays in the same
 * function as the call. When GCC 15 inlines forward() there at -O3, it can
 * report a loop over the encoder rows as writing past those arrays
 * (-Wstringop-overflow). check-gcc-opt builds this file with -Werror; these
 * are sizes that it reported.
 */

namespace {

template<std::size_t Dec, std::size_t Enc, std::size_t E, std::size_t P>
void crossSoftmaxPartialCache(const Requantizer<int32_t, int8_t>& rq)
{
    typedef ::tinymind::QCrossAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, int8_t,
                                               Dec, Enc, E, P> Layer;
    int8_t weights[Layer::TotalWeights];
    int32_t biases[Layer::TotalBiases];
    int32_t lut[256];
    int8_t dec[Dec * E];
    int8_t memory[Enc * E];
    for (std::size_t i = 0; i < Layer::TotalWeights; ++i)
    {
        weights[i] = static_cast<int8_t>(static_cast<int>((i * 37u + 11u) % 255u) - 127);
    }
    for (std::size_t i = 0; i < Layer::TotalBiases; ++i)
    {
        biases[i] = static_cast<int32_t>((i * 91u) % 401u) - 200;
    }
    for (std::size_t i = 0; i < 256; ++i)
    {
        lut[i] = static_cast<int32_t>(i * i * 64u);
    }
    for (std::size_t i = 0; i < Dec * E; ++i)
    {
        dec[i] = static_cast<int8_t>(static_cast<int>((i * 53u + 7u) % 255u) - 127);
    }
    for (std::size_t i = 0; i < Enc * E; ++i)
    {
        memory[i] = static_cast<int8_t>(static_cast<int>((i * 29u + 3u) % 255u) - 127);
    }

    Layer layer;
    layer.weights = weights;
    layer.biases = biases;
    layer.q_input_zero_point = 3;
    layer.kv_input_zero_point = -5;
    layer.q_zero_point = 0;
    layer.k_zero_point = 0;
    layer.v_zero_point = 0;
    layer.attn_zero_point = -128;
    layer.q_requantizer = rq;
    layer.k_requantizer = rq;
    layer.v_requantizer = rq;
    layer.score_requantizer = rq;
    layer.output_requantizer = rq;
    layer.softmax_exp_lut = lut;
    layer.attn_qmin = -128;
    layer.attn_qmax = 127;

    typename Layer::KVCache cache{};
    int8_t q[Dec * P] = {}, score[Enc] = {}, attn[Enc] = {}, out[Dec * P] = {};
    layer.forward(dec, memory, cache, q, score, attn, out);
    BOOST_TEST(cache.length == Enc);

    // forward() is prefill() and one query() per decoder row.
    for (std::size_t t = 0; t < Dec; ++t)
    {
        int8_t q1[P] = {}, score1[Enc] = {}, attn1[Enc] = {}, out1[P] = {};
        layer.query(dec + t * E, cache, q1, score1, attn1, out1);
        BOOST_TEST(std::memcmp(out1, out + t * P, P) == 0);
    }

    // A cache with fewer rows: the scratch past them is not written, and the
    // scores of the rows it holds are those of the full cache.
    for (std::size_t rows = 1; rows < Enc; ++rows)
    {
        typename Layer::KVCache partial{};
        for (std::size_t r = 0; r < rows; ++r)
        {
            partial.append(cache.k + r * P, cache.v + r * P);
        }
        int8_t q1[P] = {}, score1[Enc], attn1[Enc], out1[P] = {};
        std::memset(score1, 0x55, sizeof(score1));
        std::memset(attn1, 0x55, sizeof(attn1));
        layer.query(dec + (Dec - 1) * E, partial, q1, score1, attn1, out1);
        BOOST_TEST(std::memcmp(score1, score, rows) == 0);
        for (std::size_t r = rows; r < Enc; ++r)
        {
            BOOST_TEST(score1[r] == 0x55);
            BOOST_TEST(attn1[r] == 0x55);
        }
    }
}

} // namespace

BOOST_AUTO_TEST_CASE(qcross_softmax_reads_only_the_cached_rows)
{
    // Read through volatile, so that the compiler sees no constant shift.
    static const volatile float outputScales[] = {0.5f, 0.02f, 0.001f};
    for (std::size_t i = 0; i < 3; ++i)
    {
        const Requantizer<int32_t, int8_t> rq =
            buildRequantizer<int8_t>(0.05f, 0.05f, outputScales[i], 0, -128, 127);
        crossSoftmaxPartialCache<3, 8, 2, 8>(rq);
        crossSoftmaxPartialCache<2, 5, 4, 8>(rq);
        crossSoftmaxPartialCache<1, 1, 4, 2>(rq);
    }
}
