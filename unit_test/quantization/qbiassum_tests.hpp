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

// Tests for the biases and rescaled terms of the layers outside the
// convolution family: recurrent cells, attention, mixture of experts,
// neuro-fuzzy, state space, normalization and test-time adaptation. A bias at
// the end of int32 next to products of the same sign must give what a merely
// huge one gives, a saturated output, and not the opposite end. Included by
// quantization_unit_test.cpp inside its test suite.

namespace qbiassum_test
{
    // Weights, inputs, and what a layer's products and biases are made of:
    // sign +1 makes every product positive, -1 negative.
    template<std::size_t N>
    struct Fill
    {
        int8_t v[N];

        explicit Fill(int value)
        {
            for (std::size_t i = 0; i < N; ++i)
            {
                v[i] = static_cast<int8_t>(value);
            }
        }
    };

    // The four biases of one sign: two past any output's range that leave the
    // sum inside int32, and two at the end of int32.
    int32_t biasOf(int sign, bool extreme)
    {
        return extreme ? ((sign > 0) ? INT32_MAX : INT32_MIN) : sign * 1000000000;
    }

    template<std::size_t N>
    void fillBiases(int32_t (&b)[N], int sign, bool extreme)
    {
        for (std::size_t i = 0; i < N; ++i)
        {
            b[i] = biasOf(sign, extreme) - ((extreme && i % 2 != 0) ? sign * 1000 : 0);
        }
    }

    // LUTs whose entry is the index as an int8, so that a gate's sign shows.
    void identityLut(int8_t (&lut)[256])
    {
        for (int i = 0; i < 256; ++i)
        {
            lut[i] = static_cast<int8_t>(i - 128);
        }
    }

    // Scales by 2^-11.
    const tinymind::Requantizer<int32_t, int8_t> kRequantizer = {1 << 30, 10, 0, -128, 127};
}

BOOST_AUTO_TEST_CASE(qbiassum_limited_sum)
{
    using tinymind::detail::limitedSum;
    BOOST_TEST(limitedSum<int32_t>(INT32_MAX, 0) == INT32_MAX);
    BOOST_TEST(limitedSum<int32_t>(INT32_MAX, 1) == INT32_MAX);
    BOOST_TEST(limitedSum<int32_t>(INT32_MAX, 1, -2) == INT32_MAX - 1);
    BOOST_TEST(limitedSum<int32_t>(INT32_MIN, -1) == INT32_MIN);
    BOOST_TEST(limitedSum<int32_t>(INT32_MIN, INT32_MIN, INT32_MIN) == INT32_MIN);
    BOOST_TEST(limitedSum<int32_t>(INT32_MAX, INT32_MAX, INT32_MAX) == INT32_MAX);
    BOOST_TEST(limitedSum<int16_t>(32767, 1) == 32767);
    BOOST_TEST(limitedSum<int16_t>(-32768, -1) == -32768);
    BOOST_TEST(limitedSum<int16_t>(-32768, 1) == -32767);
    const int32_t b[2] = {INT32_MAX, INT32_MIN};
    const int32_t* none = nullptr;
    BOOST_TEST(tinymind::detail::biasedSum<int32_t>(1, b, 0) == INT32_MAX);
    BOOST_TEST(tinymind::detail::biasedSum<int32_t>(-1, b, 1) == INT32_MIN);
    BOOST_TEST(tinymind::detail::biasedSum<int32_t>(-1, none, 1) == -1);
}

BOOST_AUTO_TEST_CASE(qbiassum_recurrent_cells)
{
    using namespace qbiassum_test;
    int8_t identity[256];
    identityLut(identity);
    const Fill<3> x(127);
    for (int sign = -1; sign <= 1; sign += 2)
    {
        const Fill<64> w(sign * 127);
        int8_t h[2][3][2];
        int8_t c[2][2];
        for (int extreme = 0; extreme < 2; ++extreme)
        {
            int32_t b[8];
            fillBiases(b, sign, extreme != 0);

            tinymind::QLSTMCell<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, 3, 2> lstm = {};
            lstm.w_input = w.v;
            lstm.w_recurrent = w.v;
            lstm.biases = b;
            lstm.input_zero_point = -128;
            for (std::size_t g = 0; g < 4; ++g)
            {
                lstm.input_to_lut_multiplier[g] = 1 << 30;
                lstm.recurrent_to_lut_multiplier[g] = 1 << 30;
            }
            lstm.sigmoid_lut = identity;
            lstm.tanh_lut = identity;
            lstm.tanh_cell_lut = identity;
            // Left shifts that take each product to the end of int32.
            lstm.f_times_c_multiplier = extreme ? INT32_MAX : 1 << 30;
            lstm.f_times_c_shift = extreme ? -30 : 0;
            lstm.i_times_g_multiplier = extreme ? INT32_MAX : 1 << 30;
            lstm.i_times_g_shift = extreme ? -30 : 0;
            lstm.cell_zero_point = static_cast<int8_t>(sign * 5);
            lstm.cell_qmin = -128;
            lstm.cell_qmax = 127;
            lstm.cell_to_tanh_multiplier = 1 << 30;
            lstm.output_requantizer = kRequantizer;
            lstm.output_requantizer.shift = 5;
            for (std::size_t i = 0; i < 2; ++i)
            {
                h[extreme][0][i] = static_cast<int8_t>(sign * 3);
                h[extreme][1][i] = static_cast<int8_t>(sign * 3);
                h[extreme][2][i] = static_cast<int8_t>(sign * 3);
                c[extreme][i] = static_cast<int8_t>(sign * 100);
            }
            lstm.forward(x.v, h[extreme][0], c[extreme]);

            tinymind::QGRUCell<int8_t, int8_t, int32_t, int8_t, int8_t, 3, 2> gru = {};
            gru.w_input = w.v;
            gru.w_recurrent = w.v;
            gru.biases = b;
            gru.input_zero_point = -128;
            gru.hidden_zero_point = static_cast<int8_t>(sign * 2);
            for (std::size_t g = 0; g < 3; ++g)
            {
                gru.input_to_lut_multiplier[g] = 1 << 30;
                gru.recurrent_to_lut_multiplier[g] = 1 << 30;
            }
            gru.sigmoid_lut = identity;
            gru.tanh_lut = identity;
            gru.r_times_h_multiplier = extreme ? INT32_MAX : 1 << 30;
            gru.r_times_h_shift = extreme ? -30 : 0;
            gru.one_minus_z_times_n_multiplier = extreme ? INT32_MAX : 1 << 30;
            gru.one_minus_z_times_n_shift = extreme ? -30 : 0;
            gru.z_times_h_multiplier = extreme ? INT32_MAX : 1 << 30;
            gru.z_times_h_shift = extreme ? -30 : 0;
            gru.output_qmin = -128;
            gru.output_qmax = 127;
            gru.forward(x.v, h[extreme][1]);

            tinymind::QCfCCell<int8_t, int8_t, int32_t, int8_t, 3, 2, 4> cfc = {};
            cfc.w_backbone_input = w.v;
            cfc.w_backbone_hidden = w.v;
            cfc.b_backbone = b;
            const Fill<64> positive(127);
            // The trunk has the sign of the biases, so the heads' products do too.
            cfc.w_ff1 = positive.v;
            cfc.w_ff2 = positive.v;
            cfc.w_time_a = positive.v;
            cfc.w_time_b = positive.v;
            cfc.b_ff1 = b;
            cfc.b_ff2 = b;
            cfc.b_time = b;
            cfc.input_zero_point = -128;
            cfc.backbone_input_multiplier = 1 << 30;
            cfc.backbone_hidden_multiplier = 1 << 30;
            cfc.ff1_multiplier = 1 << 30;
            cfc.ff2_multiplier = 1 << 30;
            cfc.time_a_multiplier = 1 << 30;
            cfc.time_b_multiplier = 1 << 30;
            cfc.sigmoid_lut = identity;
            cfc.tanh_lut = identity;
            cfc.one_minus_t_times_ff1_multiplier = extreme ? INT32_MAX : 1 << 30;
            cfc.one_minus_t_times_ff1_shift = extreme ? -30 : 0;
            cfc.t_times_ff2_multiplier = extreme ? INT32_MAX : 1 << 30;
            cfc.t_times_ff2_shift = extreme ? -30 : 0;
            cfc.hidden_zero_point = static_cast<int8_t>(sign * 2);
            cfc.output_qmin = -128;
            cfc.output_qmax = 127;
            cfc.forward(x.v, h[extreme][2]);
        }
        for (std::size_t i = 0; i < 2; ++i)
        {
            for (std::size_t cell = 0; cell < 3; ++cell)
            {
                BOOST_TEST(static_cast<int>(h[1][cell][i]) == static_cast<int>(h[0][cell][i]), "cell " << cell);
            }
            BOOST_TEST(static_cast<int>(c[1][i]) == static_cast<int>(c[0][i]));
        }
        BOOST_TEST(static_cast<int>(h[1][2][0]) == ((sign > 0) ? 127 : -128));
    }
}

BOOST_AUTO_TEST_CASE(qbiassum_lstm_sequence)
{
    using namespace qlstmsequence_test;
    int32_t biases[16];
    for (int sign = -1; sign <= 1; sign += 2)
    {
        int8_t out[2][24];
        for (int extreme = 0; extreme < 2; ++extreme)
        {
            for (std::size_t i = 0; i < 16; ++i)
            {
                biases[i] = qbiassum_test::biasOf(sign, extreme != 0);
            }
            Layer layer = makeLayer(0);
            layer.biases = biases;
            layer.forward(kX, out[extreme]);
        }
        BOOST_TEST(std::equal(out[0], out[0] + 24, out[1]));
    }

    // Zero points outside int8 act as the nearest int8 value.
    const int32_t outside[4] = {INT32_MIN, -129, 128, INT32_MAX};
    for (std::size_t k = 0; k < 8; ++k)
    {
        const int32_t nearest = (k % 4 < 2) ? -128 : 127;
        Layer a = makeLayer(0);
        Layer b = makeLayer(0);
        (k < 4 ? a.input_zero_point : a.hidden_zero_point) = outside[k % 4];
        (k < 4 ? b.input_zero_point : b.hidden_zero_point) = nearest;
        int8_t outA[24];
        int8_t outB[24];
        a.forward(kX, outA);
        b.forward(kX, outB);
        BOOST_TEST(std::equal(outA, outA + 24, outB));
    }

    // An output rescale that takes o * tanh(c) to the end of int32.
    Layer layer = makeLayer(0);
    layer.output_multiplier = INT32_MAX;
    layer.output_shift = -30;
    int8_t out[24];
    layer.forward(kX, out);
    for (std::size_t i = 0; i < 24; ++i)
    {
        BOOST_TEST((out[i] == 127 || out[i] == -128 || out[i] == -3));
    }
}

BOOST_AUTO_TEST_CASE(qbiassum_attention_projections)
{
    using namespace qbiassum_test;
    typedef int8_t I8;
    const Fill<4> x(127);
    int32_t expLut[256];
    std::fill(expLut, expLut + 256, 1000);
    for (int sign = -1; sign <= 1; sign += 2)
    {
        const Fill<32> w(sign * 127);
        int32_t b[6];
        fillBiases(b, sign, true);
        const int rail = (sign > 0) ? 127 : -128;
        const auto check = [&](const int8_t* q, const int8_t* k, const int8_t* v)
        {
            for (std::size_t p = 0; p < 2; ++p)
            {
                BOOST_TEST(static_cast<int>(q[p]) == rail);
                BOOST_TEST(static_cast<int>(k[p]) == rail);
                BOOST_TEST(static_cast<int>(v[p]) == rail);
            }
        };
        const auto prepare = [&](auto& layer)
        {
            layer.weights = w.v;
            layer.biases = b;
            layer.q_requantizer = kRequantizer;
            layer.k_requantizer = kRequantizer;
            layer.v_requantizer = kRequantizer;
            layer.output_requantizer = kRequantizer;
        };
        int8_t q[2], k[2], v[2], m[4], out[2];

        tinymind::QAttention1D<I8, I8, int32_t, I8, I8, I8, 1, 4, 2> linear = {};
        prepare(linear);
        linear.input_zero_point = -128;
        linear.kv_requantizer = kRequantizer;
        linear.forward(x.v, q, k, v, m, out);
        check(q, k, v);

        tinymind::QCausalAttention1D<I8, I8, int32_t, I8, I8, I8, 1, 4, 2> causal = {};
        prepare(causal);
        causal.input_zero_point = -128;
        causal.project(x.v, q, k, v);
        check(q, k, v);

        tinymind::QCrossAttention1D<I8, I8, int32_t, I8, I8, I8, 1, 1, 4, 2> cross = {};
        prepare(cross);
        cross.q_input_zero_point = -128;
        cross.kv_input_zero_point = -128;
        cross.projectQ(x.v, q);
        cross.projectKV(x.v, k, v);
        check(q, k, v);

        int8_t score[1], attn[1];
        tinymind::QAttentionSoftmax1D<I8, I8, int32_t, I8, I8, I8, I8, 1, 4, 2> softmax = {};
        prepare(softmax);
        softmax.input_zero_point = -128;
        softmax.score_requantizer = kRequantizer;
        softmax.softmax_exp_lut = expLut;
        softmax.attn_qmin = -128;
        softmax.attn_qmax = 127;
        softmax.forward(x.v, q, k, v, score, attn, out);
        check(q, k, v);

        tinymind::QCausalAttentionSoftmax1D<I8, I8, int32_t, I8, I8, I8, I8, 1, 4, 2> causalSoftmax = {};
        prepare(causalSoftmax);
        causalSoftmax.input_zero_point = -128;
        causalSoftmax.project(x.v, q, k, v);
        check(q, k, v);

        tinymind::QCrossAttentionSoftmax1D<I8, I8, int32_t, I8, I8, I8, I8, 1, 1, 4, 2> crossSoftmax = {};
        prepare(crossSoftmax);
        crossSoftmax.q_input_zero_point = -128;
        crossSoftmax.kv_input_zero_point = -128;
        crossSoftmax.projectQ(x.v, q);
        crossSoftmax.projectKV(x.v, k, v);
        check(q, k, v);
    }
}

BOOST_AUTO_TEST_CASE(qbiassum_mixture_of_experts_router)
{
    using namespace qbiassum_test;
    // Expert 1 has the largest logit, past int32; wrapped, it had the lowest.
    const Fill<4> x(127);
    const Fill<8> w(127);
    const int32_t routerBiases[2] = {0, INT32_MAX};
    tinymind::QMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 4, 2, 2> moe = {};
    moe.router_weights = w.v;
    moe.router_biases = routerBiases;
    moe.input_zero_point = -128;
    int32_t logits[2];
    BOOST_TEST(moe.route(x.v, logits) == 1u);
    BOOST_TEST(logits[0] == 4 * 127 * 255);
    BOOST_TEST(logits[1] == INT32_MAX);

    // Experts that output -100 and 100: top 1 of 2 must be the second.
    int32_t expLut[256];
    std::fill(expLut, expLut + 256, 1000);
    const int32_t low[2] = {-100 * 2048, -100 * 2048};
    const int32_t high[2] = {100 * 2048, 100 * 2048};
    const Fill<8> zeros(0);
    tinymind::QTopKMixtureOfExperts<int8_t, int8_t, int32_t, int8_t, 4, 2, 2, 1> top = {};
    top.router_weights = w.v;
    top.router_biases = routerBiases;
    top.input_zero_point = -128;
    top.router_requantizer = kRequantizer;
    top.exp_lut = expLut;
    top.experts[0] = {zeros.v, low, 0, kRequantizer};
    top.experts[1] = {zeros.v, high, 0, kRequantizer};
    top.output_qmin = -128;
    top.output_qmax = 127;
    int8_t out[2];
    top.forward(x.v, out);
    BOOST_TEST(static_cast<int>(out[0]) == 100);
}

BOOST_AUTO_TEST_CASE(qbiassum_anfis_consequent)
{
    using namespace qbiassum_test;
    const Fill<2> x(127);
    for (int sign = -1; sign <= 1; sign += 2)
    {
        const Fill<2> w(sign * 127);
        const int32_t bias = biasOf(sign, true);
        const tinymind::QAnfisRuleScale scale = {INT32_MAX, 0};
        tinymind::QAnfis<int8_t, int8_t, uint16_t, int32_t, int8_t, 2, 1, 1> anfis = {};
        anfis.weights = w.v;
        anfis.biases = &bias;
        anfis.rule_scales = &scale;
        anfis.input_zero_point = -128;
        const int32_t y = anfis.consequent(x.v, 0);
        BOOST_TEST(((sign > 0) ? y > 2000000000 : y < -2000000000));
    }
}

BOOST_AUTO_TEST_CASE(qbiassum_state_space)
{
    // Terms and gate biases at the ends of int32, with left shifts of 30.
    const int32_t big[1] = {INT32_MAX};
    const int32_t left[1] = {-30};
    const int32_t half[1] = {1 << 30};
    const int32_t none[1] = {0};
    for (int sign = -1; sign <= 1; sign += 2)
    {
        const int8_t x = static_cast<int8_t>(sign * 100);
        const int rail = (sign > 0) ? 127 : -128;
        int8_t y = 0;
        const int8_t zp = static_cast<int8_t>(sign * 10);
        tinymind::QStateSpace1D<int8_t, int32_t, int8_t, 1, 1> plain =
            {0, zp, -128, 127, big, none, big, left, big, none, big, left};
        tinymind::QSSMState<int32_t, 1> state;
        state.s[0] = (sign > 0) ? INT32_MAX : INT32_MIN;
        plain.step(&x, state, &y);
        BOOST_TEST(static_cast<int>(y) == rail);
        BOOST_TEST(((sign > 0) ? state.s[0] > 2000000000 : state.s[0] < -2000000000));

        const int32_t gateBias[1] = {INT32_MAX};
        const int32_t* const gateShift = (sign > 0) ? left : none;
        tinymind::QSelectiveStateSpace1D<int8_t, int32_t, int8_t, 1, 1> gated =
            {0, zp, -128, 127, big, none, big, left, big, none, big, left, half, gateShift, gateBias};
        state.s[0] = (sign > 0) ? INT32_MAX : INT32_MIN;
        gated.step(&x, state, &y);
        BOOST_TEST(static_cast<int>(y) == rail);
        BOOST_TEST(((sign > 0) ? state.s[0] > 2000000000 : state.s[0] < -2000000000));
    }

    // An int16 state holds the nearest value.
    const int8_t x = 100;
    int8_t y = 0;
    tinymind::QStateSpace1D<int8_t, int16_t, int8_t, 1, 1> narrow =
        {0, 0, -128, 127, half, none, big, left, half, none, nullptr, nullptr};
    tinymind::QSSMState<int16_t, 1> state;
    state.reset();
    narrow.step(&x, state, &y);
    BOOST_TEST(state.s[0] == 32767);
}

BOOST_AUTO_TEST_CASE(qbiassum_normalization_and_bridge)
{
    for (int sign = -1; sign <= 1; sign += 2)
    {
        const int rail = (sign > 0) ? 127 : -128;
        const int32_t end = (sign > 0) ? INT32_MAX : INT32_MIN;
        const int8_t zp = static_cast<int8_t>(sign * 10);
        const int8_t x[4] = {static_cast<int8_t>(sign * 100), static_cast<int8_t>(sign * 100),
                             static_cast<int8_t>(-sign * 100), static_cast<int8_t>(-sign * 100)};
        tinymind::QBatchNormChannelParams params;
        params.multiplier = 1 << 30;
        params.shift = 0;
        params.bias_addend = end;
        int8_t y[4];
        const tinymind::QBatchNorm2D<int8_t, int8_t, 1, 1, 1> bn2 = {&params, 0, zp, -128, 127};
        bn2.forward(x, y);
        BOOST_TEST(static_cast<int>(y[0]) == rail);
        const tinymind::QBatchNorm1D<int8_t, int8_t, 1, 1> bn1 = {&params, 0, zp, -128, 127};
        bn1.forward(x, y);
        BOOST_TEST(static_cast<int>(y[0]) == rail);

        const int16_t gamma[4] = {1 << 14, 1 << 14, 1 << 14, 1 << 14};
        const int32_t beta[4] = {end, end, end, end};
        tinymind::QLayerNorm1D<int8_t, int8_t, 1, 4> ln = {};
        ln.output_zero_point = zp;
        ln.qmin = -128;
        ln.qmax = 127;
        ln.output_multiplier = 1 << 30;
        ln.output_shift = 0;
        ln.gamma = gamma;
        ln.beta = beta;
        ln.forward(x, y);
        // The first two values are rescaled with the sign of beta.
        BOOST_TEST(static_cast<int>(y[0]) == rail);
        BOOST_TEST(static_cast<int>(y[1]) == rail);

        typedef tinymind::QValue<8, 8, true> Q;
        tinymind::QValueToAffineIntParams<Q> bridge;
        bridge.multiplier = INT32_MAX;
        bridge.shift = -30;
        bridge.zero_point = sign * 10;
        bridge.qmin = -128;
        bridge.qmax = 127;
        const Q one(static_cast<Q::FixedPartFieldType>(sign), 0);
        BOOST_TEST(static_cast<int>(tinymind::qValueToAffineInt<Q, int8_t>(one, bridge)) == rail);
    }
}

BOOST_AUTO_TEST_CASE(qbiassum_adaptation_statistics)
{
    // The statistics see the sums that the layer requantizes.
    using namespace qbiassum_test;
    typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 2, 1, 3, 1> Pointwise;
    typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 2, 1, 3, 1, 1, 1, 1, 1> Conv;
    typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 2, 1, 1, 1, 1> Depthwise;
    const Fill<6> x(127);
    const Fill<3> w(127);
    const int32_t bias = INT32_MAX;
    const Pointwise pointwise = {w.v, &bias, -128, &kRequantizer};
    const Conv conv = {w.v, &bias, -128, &kRequantizer};
    const Depthwise depthwise = {w.v, &bias, -128, &kRequantizer};
    BOOST_TEST(tinymind::detail::TTALayer<Pointwise>::accumulate(pointwise, x.v, 1, 0, bias) == INT32_MAX);
    BOOST_TEST(tinymind::detail::TTALayer<Conv>::accumulate(conv, x.v, 1, 0, bias) == INT32_MAX);
    BOOST_TEST(tinymind::detail::TTALayer<Depthwise>::accumulate(depthwise, x.v, 1, 0, bias) == INT32_MAX);
    BOOST_TEST(tinymind::detail::TTALayer<Pointwise>::accumulate(pointwise, x.v, 1, 0, 7) == 3 * 127 * 255 + 7);
}
