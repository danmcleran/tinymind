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


// Tests for QSVDF (cpp/qsvdf.hpp). Included by quantization_unit_test.cpp
// inside its test suite. The weights, frames and expected outputs come from
// TensorFlow Lite Micro's interpreter run on a one-SVDF model built by the
// TFLite importer's tests (apps/import_tflite, svdf_net with seeds 3 and 5),
// carrying its state from one Invoke() to the next; the importer's own tests
// compare whole generated models against TFLM over longer streams.

namespace qsvdf_test
{
    static const int8_t kWf8[] = {
        79, -106, -82, -67, -81, 77, 94, 21, -117, -103, -43, -17, 31, -5, -60, -87, 49, 60, -119, -99, -12, -28, 99, 4,
        -20, -18, 42, 22, -83, 61};
    static const int8_t kWt8[] = {
        65, 116, 73, -55, -46, 38, 38, 50, 94, -53, 112, -127, -108, 121, 113, -51, -92, -47, -117, 100, 41, 22, -65, -7};
    static const int32_t kB8[] = {
        -1239, 1093, -103};
    static const int8_t kX8[] = {
        13, -48, -109, -71, 56, -82, 10, 92, 6, 91, -46, -102, -104, -54, 23, 41, 28, 51, 78, -16, -90, -5, 9, 61,
        -128, -16, -124, 117, 95, -49, -51, -100, 71, -64, -41, -114, 73, 108, -127, 38};
    static const int8_t kOut8[] = {
        -25, -14, -25, -32, -26, -13, -8, -19, -27, 10, -17, -11, -2, -33, -18, -23, -14, -11, -29, -17, -25, -16, -22, -31};
    static const int8_t kWf16[] = {
        44, 78, -122, 79, -8, 4, 33, -55, 122, -114, -57, -30, 18, -23, -94, -116, -127, -115, -90, 127, -79, 39, 64, -68,
        -56, -17, -60, 121, -82, 101};
    static const int16_t kWt16[] = {
        19509, 22559, -25183, -7051, 8390, -457, 10870, 11579, 10677, -28783, 30087, 3643,
        26444, -14978, -9075, 24880, -20519, -28559, -8264, 11743, -24756, 24254, -10417, -17870};
    static const int32_t kB16[] = {
        177, 1581, 1535};
    static const int8_t kX16[] = {
        -57, 35, 125, 125, 52, -104, 36, 1, -6, -27, -61, -76, 46, 98, -91, 10, 16, 28, -66, -55, -31, 14, 91, 59,
        -74, -78, -70, -61, 74, -45, -64, 3, 71, -12, -127, -2, -29, 25, 103, 73};
    static const int8_t kOut16[] = {
        -5, -111, -48, 24, 12, -8, 19, 51, 26, 23, -119, -128, 10, -94, -94, 40, 103, -18, -33, -76, -45, 72, -84, -128};

    // Five inputs, three units of rank 2 (six filters), a memory of four
    // frames, eight frames. The int8 state's zero point is -50, so a
    // feature value below -78 does not fit the state: TFLite Micro stores it
    // wrapped, this layer stores -128, and 4 of the 24 outputs differ.
    typedef tinymind::QSVDF<int8_t, int8_t, 5, 3, 2, 4> Layer8;
    typedef tinymind::QSVDF<int8_t, int16_t, 5, 3, 2, 4> Layer16;

    inline Layer8 makeLayer8()
    {
        const Layer8 layer = {kWf8, kWt8, kB8, -3, -50, -20, 1832519535, 8, 1319413894, 9};
        return layer;
    }

    inline Layer16 makeLayer16()
    {
        const Layer16 layer = {kWf16, kWt16, kB16, -3, 0, -20, 1073741918, 0, 1801439800, 21};
        return layer;
    }

    // The layer written plainly, with its history and sums in int64: a stored
    // value or a sum that does not fit takes the nearest one that does. With
    // Wraps it is TFLite Micro's kernel, whose casts wrap instead.
    template<typename L, bool Wraps>
    struct Reference
    {
        static constexpr std::size_t PerUnit = L::StateSize / L::OutputSize;
        static constexpr std::size_t Memory = L::StateSize / L::NumFilters;

        const L& layer;
        std::vector<int64_t> history;
        std::vector<bool> fitted; // by history entry
        std::vector<int64_t> sums; // the last step's, exact

        explicit Reference(const L& l)
            : layer(l), history(L::StateSize, sizeof(typename L::StateType) == 1 ? l.state_zero_point : 0),
              fitted(L::StateSize, true), sums(L::OutputSize)
        {
        }

        static int64_t limit(int64_t v, int64_t lowest, int64_t highest)
        {
            return std::min(highest, std::max(lowest, v));
        }

        void step(const int8_t* x, int8_t* out)
        {
            const bool narrow = sizeof(typename L::StateType) == 1;
            const int64_t lowest = narrow ? -128 : -32768;
            const int64_t highest = -lowest - 1;
            const int64_t zp = narrow ? layer.state_zero_point : 0;
            for (std::size_t f = 0; f < static_cast<std::size_t>(L::NumFilters); ++f)
            {
                int64_t sum = 0;
                for (std::size_t j = 0; j < static_cast<std::size_t>(L::InputSize); ++j)
                {
                    sum += static_cast<int64_t>(layer.feature_weights[f * L::InputSize + j]) * (x[j] - layer.input_zero_point);
                }
                const int64_t entry = zp + limit(tinymind::multiplyByQuantizedMultiplier(static_cast<int32_t>(sum),
                    layer.feature_multiplier, layer.feature_shift), lowest, highest);
                const std::size_t first = f * Memory;
                history.erase(history.begin() + static_cast<long>(first));
                fitted.erase(fitted.begin() + static_cast<long>(first));
                history.insert(history.begin() + static_cast<long>(first + Memory - 1),
                               Wraps ? static_cast<typename L::StateType>(entry) : limit(entry, lowest, highest));
                fitted.insert(fitted.begin() + static_cast<long>(first + Memory - 1), entry >= lowest && entry <= highest);
            }
            for (std::size_t u = 0; u < static_cast<std::size_t>(L::OutputSize); ++u)
            {
                int64_t sum = layer.biases[u];
                for (std::size_t k = u * PerUnit; k < (u + 1) * PerUnit; ++k)
                {
                    sum += static_cast<int64_t>(layer.time_weights[k]) * (history[k] - zp);
                }
                sums[u] = sum;
                const int32_t acc = Wraps ? static_cast<int32_t>(static_cast<uint32_t>(sum))
                                          : static_cast<int32_t>(limit(sum, INT32_MIN, INT32_MAX));
                out[u] = static_cast<int8_t>(limit(static_cast<int64_t>(tinymind::multiplyByQuantizedMultiplier(
                    acc, layer.output_multiplier, layer.output_shift)) + layer.output_zero_point, -128, 127));
            }
        }

        // Whether unit u's output depends on nothing that did not fit.
        bool fits(std::size_t u) const
        {
            bool all = (sums[u] >= INT32_MIN) && (sums[u] <= INT32_MAX);
            for (std::size_t k = u * PerUnit; k < (u + 1) * PerUnit; ++k)
            {
                all = all && fitted[k];
            }
            return all;
        }
    };

    // expected holds TFLite Micro's outputs. Returns how many of the layer's
    // differ from them, which only outputs that depend on a value that did
    // not fit may do.
    template<typename L>
    int checkStream(const L& layer, const int8_t* frames, const int8_t* expected)
    {
        typename L::StateType state[L::StateSize];
        int8_t out[3];
        int8_t exact[3];
        int8_t wrapped[3];
        int differ = 0;
        Reference<L, false> reference(layer);
        Reference<L, true> tflite(layer);
        layer.reset(state);
        for (std::size_t t = 0; t < 8; ++t)
        {
            layer.forward(frames + t * 5, state, out);
            reference.step(frames + t * 5, exact);
            tflite.step(frames + t * 5, wrapped);
            for (std::size_t u = 0; u < 3; ++u)
            {
                BOOST_TEST(static_cast<int>(wrapped[u]) == static_cast<int>(expected[t * 3 + u]));
                BOOST_TEST(static_cast<int>(out[u]) == static_cast<int>(exact[u]));
                if (reference.fits(u))
                {
                    BOOST_TEST(static_cast<int>(out[u]) == static_cast<int>(expected[t * 3 + u]));
                }
                differ += (out[u] != expected[t * 3 + u]) ? 1 : 0;
            }
        }
        // reset() restarts the stream: the first frame gives the first output again.
        layer.reset(state);
        layer.forward(frames, state, out);
        Reference<L, false> restarted(layer);
        restarted.step(frames, exact);
        for (std::size_t u = 0; u < 3; ++u)
        {
            BOOST_TEST(static_cast<int>(out[u]) == static_cast<int>(exact[u]));
        }
        return differ;
    }
}

BOOST_AUTO_TEST_CASE(qsvdf_int8_state_matches_tflite_where_it_fits)
{
    BOOST_TEST(qsvdf_test::checkStream(qsvdf_test::makeLayer8(), qsvdf_test::kX8, qsvdf_test::kOut8) == 4);
}

BOOST_AUTO_TEST_CASE(qsvdf_int16_state_matches_tflite)
{
    BOOST_TEST(qsvdf_test::checkStream(qsvdf_test::makeLayer16(), qsvdf_test::kX16, qsvdf_test::kOut16) == 0);
}

BOOST_AUTO_TEST_CASE(qsvdf_reset_writes_tflite_initial_state)
{
    const qsvdf_test::Layer8 layer8 = qsvdf_test::makeLayer8();
    int8_t state8[qsvdf_test::Layer8::StateSize];
    layer8.reset(state8);
    const qsvdf_test::Layer16 layer16 = qsvdf_test::makeLayer16();
    int16_t state16[qsvdf_test::Layer16::StateSize];
    layer16.reset(state16);
    const std::size_t n = qsvdf_test::Layer8::StateSize;
    BOOST_TEST(n == 24u);
    for (std::size_t k = 0; k < n; ++k)
    {
        BOOST_TEST(static_cast<int>(state8[k]) == -50);
        BOOST_TEST(static_cast<int>(state16[k]) == 0);
    }
}

BOOST_AUTO_TEST_CASE(qsvdf_int16_state_full_scale_history)
{
    // An int16 state times int16 time weights passes int32 on the third
    // full-scale entry. The output is that of the exact sum limited to
    // int32, where TFLite Micro's sum wraps.
    typedef tinymind::QSVDF<int8_t, int16_t, 1, 2, 3, 40> Layer;
    static int16_t time_weights[Layer::StateSize];
    static int16_t state[Layer::StateSize];
    const int8_t feature_weights[Layer::NumFilters] = {127, 127, 127, 127, 127, 127};
    const int32_t biases[2] = {INT32_MAX, INT32_MIN};
    for (std::size_t k = 0; k < Layer::StateSize; ++k)
    {
        // The first unit's sum grows upwards, the second's downwards.
        time_weights[k] = static_cast<int16_t>((k < Layer::StateSize / 2) ? 32767 : -32768);
    }

    const int32_t multiplier = 1801439851;
    for (int32_t right = 25; right <= 31; right += 2)
    {
        const Layer layer = {feature_weights, time_weights, biases, 0, 0, 5, 1 << 30, -7, multiplier, right};
        layer.reset(state);
        bool sawLimit = false;
        for (int frame = 0; frame < 45; ++frame)
        {
            // Every entry is stored at the top of int16, so the exact sums
            // are known from the number of frames seen.
            const int8_t x = 127;
            int8_t out[2];
            layer.forward(&x, state, out);
            BOOST_TEST(state[Layer::StateSize - 1] == 32767);
            for (std::size_t u = 0; u < 2; ++u)
            {
                int64_t sum = biases[u];
                for (std::size_t k = u * 120; k < (u + 1) * 120; ++k)
                {
                    sum += static_cast<int64_t>(time_weights[k]) * state[k];
                }
                const int32_t limited = static_cast<int32_t>(
                    std::min<int64_t>(INT32_MAX, std::max<int64_t>(INT32_MIN, sum)));
                sawLimit = sawLimit || (static_cast<int64_t>(limited) != sum);
                const int32_t y = tinymind::multiplyByQuantizedMultiplier(limited, multiplier, right) + 5;
                BOOST_TEST(static_cast<int>(out[u]) == ((y < -128) ? -128 : ((y > 127) ? 127 : y)));
            }
        }
        BOOST_TEST(sawLimit);
    }
}

BOOST_AUTO_TEST_CASE(qsvdf_output_rescale_saturates)
{
    // A left-shifting output scale takes the sum to the int32 rails; adding
    // the output zero point there must not overflow. Two frames, whose sum
    // still fits int32.
    typedef tinymind::QSVDF<int8_t, int16_t, 1, 1, 1, 4> Layer;
    const int8_t feature_weight = 127;
    for (int sign = -1; sign <= 1; sign += 2)
    {
        const int16_t w = static_cast<int16_t>(sign * 32767);
        const int16_t time_weights[4] = {w, w, w, w};
        const int32_t bias = 0;
        const Layer layer = {&feature_weight, time_weights, &bias, 0, 0, static_cast<int32_t>(sign * 100), 1 << 30, -7, INT32_MAX, -4};
        int16_t state[4];
        layer.reset(state);
        const int8_t x = 127;
        int8_t out = 0;
        for (int frame = 0; frame < 2; ++frame)
        {
            layer.forward(&x, state, &out);
            BOOST_TEST(static_cast<int>(out) == ((sign > 0) ? 127 : -128));
        }
    }
}

BOOST_AUTO_TEST_CASE(qsvdf_int8_state_stores_the_nearest_value)
{
    // Entries at both ends of the clamped range plus a zero point at either
    // end of int8, and one entry that fits.
    typedef tinymind::QSVDF<int8_t, int8_t, 1, 1, 1, 2> Layer;
    const int8_t feature_weight = 127;
    const int8_t time_weights[2] = {1, 1};
    const int32_t bias = 0;
    const int32_t zero_points[4] = {-128, -50, 50, 127};
    for (std::size_t z = 0; z < 4; ++z)
    {
        const int32_t zp = zero_points[z];
        // About 2x before the clamp, so both ends of int8 are reached.
        const Layer layer = {&feature_weight, time_weights, &bias, 0, zp, 0, 1 << 30, 5, 1 << 30, 0};
        for (int x = -128; x <= 127; ++x)
        {
            int8_t state[2];
            int8_t out = 0;
            const int8_t in = static_cast<int8_t>(x);
            layer.reset(state);
            layer.forward(&in, state, &out);
            const int v = std::min(127, std::max(-128, static_cast<int>(
                tinymind::multiplyByQuantizedMultiplier(127 * x, 1 << 30, 5))));
            BOOST_TEST(static_cast<int>(state[1]) == std::min(127, std::max(-128, v + static_cast<int>(zp))));
        }
    }
}

BOOST_AUTO_TEST_CASE(qsvdf_random_streams_match_the_reference)
{
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> int8(-128, 127);
    std::uniform_int_distribution<int> int16(-32768, 32767);
    std::size_t fit = 0;
    std::size_t limited = 0;
    for (int model = 0; model < 200; ++model)
    {
        int8_t wf[30];
        int8_t wt8[24];
        int16_t wt16[24];
        int32_t b[3];
        for (std::size_t i = 0; i < 30; ++i) { wf[i] = static_cast<int8_t>(int8(rng)); }
        for (std::size_t i = 0; i < 24; ++i)
        {
            wt8[i] = static_cast<int8_t>(int8(rng));
            wt16[i] = static_cast<int16_t>(int16(rng));
        }
        for (std::size_t i = 0; i < 3; ++i)
        {
            b[i] = (model % 4 == 0) ? static_cast<int32_t>(rng()) : int16(rng);
        }
        const qsvdf_test::Layer8 layer8 = {wf, wt8, b, int8(rng), int8(rng), int8(rng), 1832519535, 8, 1319413894, 9};
        const qsvdf_test::Layer16 layer16 = {wf, wt16, b, int8(rng), 0, int8(rng), 1073741918, 0, 1801439800, 24};
        qsvdf_test::Reference<qsvdf_test::Layer8, false> ref8(layer8);
        qsvdf_test::Reference<qsvdf_test::Layer16, false> ref16(layer16);
        int8_t state8[qsvdf_test::Layer8::StateSize];
        int16_t state16[qsvdf_test::Layer16::StateSize];
        layer8.reset(state8);
        layer16.reset(state16);
        for (int t = 0; t < 20; ++t)
        {
            int8_t x[5];
            int8_t got8[3];
            int8_t got16[3];
            int8_t want8[3];
            int8_t want16[3];
            for (std::size_t i = 0; i < 5; ++i) { x[i] = static_cast<int8_t>(int8(rng)); }
            layer8.forward(x, state8, got8);
            layer16.forward(x, state16, got16);
            ref8.step(x, want8);
            ref16.step(x, want16);
            for (std::size_t u = 0; u < 3; ++u)
            {
                BOOST_TEST(static_cast<int>(got8[u]) == static_cast<int>(want8[u]));
                BOOST_TEST(static_cast<int>(got16[u]) == static_cast<int>(want16[u]));
                fit += (ref8.fits(u) ? 1u : 0u) + (ref16.fits(u) ? 1u : 0u);
                limited += (ref8.fits(u) ? 0u : 1u) + (ref16.fits(u) ? 0u : 1u);
            }
        }
    }
    BOOST_TEST(fit > 1000u);
    BOOST_TEST(limited > 1000u);
}

BOOST_AUTO_TEST_CASE(qsvdf_zero_points_outside_int8_take_the_nearest)
{
    const int8_t wf[4] = {127, -128, -77, 101};
    const int8_t wt[4] = {127, -128, 5, 90};
    const int32_t bias = 12345;
    typedef tinymind::QSVDF<int8_t, int8_t, 2, 1, 2, 2> Layer;
    const int32_t outside[4] = {INT32_MIN, -129, 128, INT32_MAX};
    for (std::size_t field = 0; field < 3; ++field)
    {
        for (std::size_t k = 0; k < 4; ++k)
        {
            int32_t given[3] = {-3, -50, -20};
            int32_t nearest[3] = {-3, -50, -20};
            given[field] = outside[k];
            nearest[field] = (k < 2) ? -128 : 127;
            const Layer a = {wf, wt, &bias, given[0], given[1], given[2], 1832519535, 7, 1319413894, 8};
            const Layer b = {wf, wt, &bias, nearest[0], nearest[1], nearest[2], 1832519535, 7, 1319413894, 8};
            int8_t stateA[Layer::StateSize];
            int8_t stateB[Layer::StateSize];
            a.reset(stateA);
            b.reset(stateB);
            for (int t = 0; t < 6; ++t)
            {
                const int8_t x[2] = {static_cast<int8_t>(40 * t - 100), static_cast<int8_t>(90 - 30 * t)};
                int8_t yA = 0;
                int8_t yB = 0;
                BOOST_TEST(std::equal(stateA, stateA + 4, stateB));
                a.forward(x, stateA, &yA);
                b.forward(x, stateB, &yB);
                BOOST_TEST(static_cast<int>(yA) == static_cast<int>(yB));
            }
        }
    }
}
