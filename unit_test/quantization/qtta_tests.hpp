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

// Tests for the test-time adaptation in cpp/qtta.hpp. Included by
// quantization_unit_test.cpp inside its test suite.
//
// The recovery tests rely on an exact property: with input zero point 0 and
// no padding, an input shifted as x' = g * x + o gives every channel's
// accumulator acc' - bias = g * (acc - bias) + o * sum(w), a per-channel
// affine map. FORGE's recalibration undoes such a map, so adapted outputs on
// shifted frames must reproduce the clean outputs to within the rounding of
// the adapted parameters.

namespace qtta_test
{
    typedef ::tinymind::Requantizer<int32_t, int8_t> RQ;

    // A valid 3x3 conv, 10x10x3 -> 8x8x6, and a padded, strided one.
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 10, 10, 3, 3, 3, 1, 1, 6> Conv;
    typedef ::tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 9, 7, 3, 3, 3, 2, 2, 5, 1, 1, 2, 0> PaddedConv;
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 10, 10, 4, 3, 3> Depthwise;
    typedef ::tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 7, 6, 4, 3, 3, 2, 1, 1, 1, 0, 1> PaddedDepthwise;
    typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 6, 6, 5, 4> Pointwise;

    template<typename Layer>
    struct Fixture
    {
        std::vector<int8_t> weights;
        std::vector<int32_t> biases;
        std::vector<RQ> requantizers;
        Layer layer;

        Fixture(std::size_t weightCount, std::size_t channels, double ratio, bool relu, int8_t zeroPoint,
                uint32_t seed)
            : weights(weightCount), biases(channels), requantizers(channels), layer()
        {
            std::mt19937 rng(seed);
            std::uniform_int_distribution<int> w(-127, 127);
            std::uniform_int_distribution<int> b(-3000, 3000);
            for (std::size_t i = 0; i < weightCount; ++i)
            {
                weights[i] = static_cast<int8_t>(w(rng));
            }
            for (std::size_t c = 0; c < channels; ++c)
            {
                biases[c] = b(rng);
                // Vary the scale per channel, as per-channel weight scales do.
                const double r = ratio * (0.75 + 0.1 * static_cast<double>(c));
                int32_t multiplier = 0;
                int32_t shift = 0;
                ::tinymind::quantizeMultiplier(r, multiplier, shift);
                requantizers[c].multiplier = multiplier;
                requantizers[c].shift = shift;
                requantizers[c].zero_point = -5;
                requantizers[c].qmin = relu ? -5 : -128;
                requantizers[c].qmax = 127;
            }
            layer.weights = weights.data();
            layer.biases = biases.data();
            layer.input_zero_point = zeroPoint;
            layer.requantizers = requantizers.data();
        }
    };

    inline std::vector<int8_t> randomFrame(std::size_t size, int lo, int hi, std::mt19937& rng)
    {
        std::uniform_int_distribution<int> d(lo, hi);
        std::vector<int8_t> f(size);
        for (std::size_t i = 0; i < size; ++i)
        {
            f[i] = static_cast<int8_t>(d(rng));
        }
        return f;
    }

    inline std::vector<int8_t> shifted(const std::vector<int8_t>& f, int gain, int offset)
    {
        std::vector<int8_t> s(f.size());
        for (std::size_t i = 0; i < f.size(); ++i)
        {
            s[i] = static_cast<int8_t>(gain * static_cast<int>(f[i]) + offset);
        }
        return s;
    }

    // Reference accumulators, written independently of qtta.hpp: every
    // output pixel's accumulator for one channel, in pixel order.
    inline std::vector<int64_t> convAccumulators(const PaddedConv& L, const int8_t* x, std::size_t ch)
    {
        std::vector<int64_t> out;
        for (int oh = 0; oh < static_cast<int>(PaddedConv::OutputHeight); ++oh)
        {
            for (int ow = 0; ow < static_cast<int>(PaddedConv::OutputWidth); ++ow)
            {
                int64_t acc = L.biases[ch];
                for (int kh = 0; kh < 3; ++kh)
                {
                    for (int kw = 0; kw < 3; ++kw)
                    {
                        const int ih = oh * 2 + kh - 1;
                        const int iw = ow * 2 + kw - 2;
                        if (ih < 0 || ih >= 9 || iw < 0 || iw >= 7)
                        {
                            continue;
                        }
                        for (int c = 0; c < 3; ++c)
                        {
                            acc += (x[(ih * 7 + iw) * 3 + c] - L.input_zero_point) *
                                   L.weights[((ch * 3 + kh) * 3 + kw) * 3 + c];
                        }
                    }
                }
                out.push_back(acc);
            }
        }
        return out;
    }

    inline std::vector<int64_t> depthwiseAccumulators(const PaddedDepthwise& L, const int8_t* x, std::size_t ch)
    {
        std::vector<int64_t> out;
        for (int oh = 0; oh < static_cast<int>(PaddedDepthwise::OutputHeight); ++oh)
        {
            for (int ow = 0; ow < static_cast<int>(PaddedDepthwise::OutputWidth); ++ow)
            {
                int64_t acc = L.biases[ch];
                for (int kh = 0; kh < 3; ++kh)
                {
                    for (int kw = 0; kw < 3; ++kw)
                    {
                        const int ih = oh * 2 + kh - 1;
                        const int iw = ow + kw - 0;
                        if (ih < 0 || ih >= 7 || iw < 0 || iw >= 6)
                        {
                            continue;
                        }
                        acc += (x[(ih * 6 + iw) * 4 + ch] - L.input_zero_point) * L.weights[(ch * 3 + kh) * 3 + kw];
                    }
                }
                out.push_back(acc);
            }
        }
        return out;
    }

    inline std::vector<int64_t> pointwiseAccumulators(const Pointwise& L, const int8_t* x, std::size_t ch)
    {
        std::vector<int64_t> out;
        for (int p = 0; p < 36; ++p)
        {
            int64_t acc = L.biases[ch];
            for (int c = 0; c < 5; ++c)
            {
                acc += (x[p * 5 + c] - L.input_zero_point) * L.weights[ch * 5 + c];
            }
            out.push_back(acc);
        }
        return out;
    }

    // Mean and variance of every step-th entry: what one observed frame adds.
    inline void sampledStatistics(const std::vector<int64_t>& acc, std::size_t step, double& mean, double& var)
    {
        double s = 0.0;
        double n = 0.0;
        for (std::size_t i = 0; i < acc.size(); i += step)
        {
            s += static_cast<double>(acc[i]);
            n += 1.0;
        }
        mean = s / n;
        double q = 0.0;
        for (std::size_t i = 0; i < acc.size(); i += step)
        {
            const double d = static_cast<double>(acc[i]) - mean;
            q += d * d;
        }
        var = q / n;
    }

    template<typename Calibrator, typename Layer, typename AccFn>
    void checkCalibratorStatistics(const Layer& layer, const std::vector<std::vector<int8_t> >& frames, AccFn accumulators,
                                   std::size_t step)
    {
        Calibrator calib;
        calib.reset();
        std::vector<double> meanSum(Calibrator::Channels, 0.0);
        std::vector<double> varSum(Calibrator::Channels, 0.0);
        for (std::size_t f = 0; f < frames.size(); ++f)
        {
            calib.observe(layer, frames[f].data());
            for (std::size_t c = 0; c < Calibrator::Channels; ++c)
            {
                double m = 0.0;
                double v = 0.0;
                sampledStatistics(accumulators(layer, frames[f].data(), c), step, m, v);
                meanSum[c] += m;
                varSum[c] += v;
            }
        }
        BOOST_TEST(calib.frames == frames.size());
        const double n = static_cast<double>(frames.size());
        for (std::size_t c = 0; c < Calibrator::Channels; ++c)
        {
            const double mean_q16 = meanSum[c] / n * 65536.0;
            const double var_q8 = varSum[c] / n * 256.0;
            // The running average keeps its remainders: only the rounding of
            // each frame's own statistics is left.
            BOOST_TEST(std::fabs(static_cast<double>(calib.targets.mean_q16[c]) - mean_q16) <= 1.01);
            BOOST_TEST(std::fabs(static_cast<double>(calib.targets.var_q8[c]) - var_q8) <= 1.0 + 1e-6 * var_q8);
            BOOST_TEST(calib.targets.var_q8[c] > 0);
        }
    }

    inline std::size_t countDifferences(const std::vector<int8_t>& a, const std::vector<int8_t>& b, int& maxDiff)
    {
        std::size_t n = 0;
        maxDiff = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
            n += (d != 0) ? 1u : 0u;
            maxDiff = std::max(maxDiff, d);
        }
        return n;
    }

    inline double meanAbsDifference(const std::vector<int8_t>& a, const std::vector<int8_t>& b)
    {
        double s = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            s += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        }
        return s / static_cast<double>(a.size());
    }

    // Calibrates on one clean frame, adapts with momentum 1 (shift 0) on the
    // same frame under x' = g * x + o, and checks that adapted outputs on
    // fresh shifted frames reproduce their clean outputs.
    template<typename Layer, std::size_t Step>
    void checkExactRecovery(Fixture<Layer>& fx, int gain, int offset, uint32_t seed)
    {
        std::mt19937 rng(seed);
        const std::vector<int8_t> calibFrame = randomFrame(Layer::InputSize, -40, 40, rng);

        ::tinymind::QTTACalibrator<Layer, Step> calib;
        calib.reset();
        calib.observe(fx.layer, calibFrame.data());

        ::tinymind::QTTAAdapter<Layer, Step> tta;
        tta.attach(fx.layer, calib.targets, 0);
        BOOST_TEST(fx.layer.requantizers == static_cast<const RQ*>(tta.requantizers));
        BOOST_TEST(fx.layer.biases == static_cast<const int32_t*>(tta.biases));

        const std::vector<int8_t> calibShifted = shifted(calibFrame, gain, offset);
        tta.observe(fx.layer, calibShifted.data());
        tta.update();

        // The adapted gain is 1/g.
        for (std::size_t c = 0; c < tta.Channels; ++c)
        {
            const double a = static_cast<double>(tta.scaleQ16(c)) / 65536.0;
            BOOST_TEST(std::fabs(a * gain - 1.0) < 1e-3);
        }

        std::size_t total = 0;
        std::size_t differ = 0;
        int worst = 0;
        double unadaptedError = 0.0;
        for (int f = 0; f < 8; ++f)
        {
            const std::vector<int8_t> clean = randomFrame(Layer::InputSize, -40, 40, rng);
            const std::vector<int8_t> drift = shifted(clean, gain, offset);

            // Clean outputs on the source parameters.
            tta.reset();
            std::vector<int8_t> want(Layer::OutputSize);
            fx.layer.forward(clean.data(), want.data());
            std::vector<int8_t> unadapted(Layer::OutputSize);
            fx.layer.forward(drift.data(), unadapted.data());
            unadaptedError += meanAbsDifference(unadapted, want);

            // Adapted outputs on the shifted frame.
            tta.observe(fx.layer, calibShifted.data());
            tta.update();
            std::vector<int8_t> got(Layer::OutputSize);
            fx.layer.forward(drift.data(), got.data());

            int maxDiff = 0;
            differ += countDifferences(got, want, maxDiff);
            worst = std::max(worst, maxDiff);
            total += got.size();
        }
        BOOST_TEST(worst <= 1);
        BOOST_TEST(static_cast<double>(differ) <= 0.05 * static_cast<double>(total));
        // Without adaptation the shift is far from harmless.
        BOOST_TEST(unadaptedError / 8.0 > 5.0);
    }
}

BOOST_AUTO_TEST_CASE(qtta_calibrator_statistics_match_reference)
{
    using namespace qtta_test;
    std::mt19937 rng(11);
    {
        Fixture<PaddedConv> fx(PaddedConv::TotalWeights, 5, 0.003, false, 3, 1);
        std::vector<std::vector<int8_t> > frames;
        for (int f = 0; f < 5; ++f)
        {
            frames.push_back(randomFrame(PaddedConv::InputSize, -128, 127, rng));
        }
        checkCalibratorStatistics<::tinymind::QTTACalibrator<PaddedConv, 1> >(fx.layer, frames, convAccumulators, 1);
        checkCalibratorStatistics<::tinymind::QTTACalibrator<PaddedConv, 3> >(fx.layer, frames, convAccumulators, 3);
    }
    {
        Fixture<PaddedDepthwise> fx(PaddedDepthwise::TotalWeights, 4, 0.01, false, -7, 2);
        std::vector<std::vector<int8_t> > frames;
        for (int f = 0; f < 5; ++f)
        {
            frames.push_back(randomFrame(PaddedDepthwise::InputSize, -128, 127, rng));
        }
        checkCalibratorStatistics<::tinymind::QTTACalibrator<PaddedDepthwise, 1> >(fx.layer, frames,
                                                                                 depthwiseAccumulators, 1);
        checkCalibratorStatistics<::tinymind::QTTACalibrator<PaddedDepthwise, 2> >(fx.layer, frames,
                                                                                 depthwiseAccumulators, 2);
    }
    {
        Fixture<Pointwise> fx(Pointwise::TotalWeights, 4, 0.01, false, 9, 3);
        std::vector<std::vector<int8_t> > frames;
        for (int f = 0; f < 5; ++f)
        {
            frames.push_back(randomFrame(Pointwise::InputSize, -128, 127, rng));
        }
        checkCalibratorStatistics<::tinymind::QTTACalibrator<Pointwise, 1> >(fx.layer, frames, pointwiseAccumulators, 1);
        checkCalibratorStatistics<::tinymind::QTTACalibrator<Pointwise, 5> >(fx.layer, frames, pointwiseAccumulators, 5);
    }
}

BOOST_AUTO_TEST_CASE(qtta_recovers_affine_input_shift)
{
    using namespace qtta_test;
    {
        Fixture<Conv> fx(Conv::TotalWeights, 6, 0.004, false, 0, 4);
        checkExactRecovery<Conv, 1>(fx, 2, 10, 21);
    }
    {
        // A fused ReLU clamps the outputs but not the accumulators the
        // statistics are taken on.
        Fixture<Conv> fx(Conv::TotalWeights, 6, 0.004, true, 0, 5);
        checkExactRecovery<Conv, 2>(fx, 2, -10, 22);
    }
    {
        Fixture<Depthwise> fx(Depthwise::TotalWeights, 4, 0.02, false, 0, 6);
        checkExactRecovery<Depthwise, 1>(fx, 3, 7, 23);
    }
    {
        Fixture<Pointwise> fx(Pointwise::TotalWeights, 4, 0.02, true, 0, 7);
        checkExactRecovery<Pointwise, 1>(fx, 2, 12, 24);
    }
}

BOOST_AUTO_TEST_CASE(qtta_stream_adaptation_reduces_error)
{
    // A realistic stream: targets from 64 clean frames, then a gain and
    // offset drift adapted with momentum 2^-4, one frame per update.
    using namespace qtta_test;
    Fixture<Conv> fx(Conv::TotalWeights, 6, 0.004, true, 0, 8);
    std::mt19937 rng(31);

    ::tinymind::QTTACalibrator<Conv, 2> calib;
    calib.reset();
    for (int f = 0; f < 64; ++f)
    {
        const std::vector<int8_t> clean = randomFrame(Conv::InputSize, -40, 40, rng);
        calib.observe(fx.layer, clean.data());
    }

    ::tinymind::QTTAAdapter<Conv, 2> tta;
    tta.attach(fx.layer, calib.targets, 4);

    double before = 0.0;
    double after = 0.0;
    for (int f = 0; f < 200; ++f)
    {
        const std::vector<int8_t> clean = randomFrame(Conv::InputSize, -40, 40, rng);
        const std::vector<int8_t> drift = shifted(clean, 2, 15);

        std::vector<int8_t> want(Conv::OutputSize);
        std::vector<int8_t> got(Conv::OutputSize);
        const RQ* adapted = fx.layer.requantizers;
        const int32_t* adaptedBiases = fx.layer.biases;
        fx.layer.requantizers = tta.source_requantizers;
        fx.layer.biases = tta.source_biases;
        fx.layer.forward(clean.data(), want.data());
        fx.layer.requantizers = adapted;
        fx.layer.biases = adaptedBiases;

        tta.observe(fx.layer, drift.data());
        tta.update();
        fx.layer.forward(drift.data(), got.data());
        if (f == 0)
        {
            before = meanAbsDifference(got, want);
        }
        if (f >= 150)
        {
            after += meanAbsDifference(got, want) / 50.0;
        }
    }
    BOOST_TEST(before > 5.0);
    BOOST_TEST(after < 1.0);
}

BOOST_AUTO_TEST_CASE(qtta_clean_stream_keeps_source_outputs)
{
    using namespace qtta_test;
    Fixture<Conv> fx(Conv::TotalWeights, 6, 0.004, false, 0, 9);
    std::mt19937 rng(41);
    std::vector<std::vector<int8_t> > frames;
    for (int f = 0; f < 64; ++f)
    {
        frames.push_back(randomFrame(Conv::InputSize, -40, 40, rng));
    }

    ::tinymind::QTTACalibrator<Conv, 1> calib;
    calib.reset();
    for (std::size_t f = 0; f < frames.size(); ++f)
    {
        calib.observe(fx.layer, frames[f].data());
    }

    std::vector<std::vector<int8_t> > source(frames.size(), std::vector<int8_t>(Conv::OutputSize));
    for (std::size_t f = 0; f < frames.size(); ++f)
    {
        fx.layer.forward(frames[f].data(), source[f].data());
    }

    ::tinymind::QTTAAdapter<Conv, 1> tta;
    tta.attach(fx.layer, calib.targets, 7);
    std::size_t differ = 0;
    std::size_t total = 0;
    int worst = 0;
    for (std::size_t f = 0; f < frames.size(); ++f)
    {
        tta.observe(fx.layer, frames[f].data());
        tta.update();
        std::vector<int8_t> got(Conv::OutputSize);
        fx.layer.forward(frames[f].data(), got.data());
        int maxDiff = 0;
        differ += countDifferences(got, source[f], maxDiff);
        worst = std::max(worst, maxDiff);
        total += got.size();
    }
    // The running statistics wander around the targets by the sampling
    // noise of one frame averaged over about 2^7 frames, so a clean stream
    // moves some outputs by one step and none by more.
    BOOST_TEST(worst <= 1);
    BOOST_TEST(static_cast<double>(differ) <= 0.15 * static_cast<double>(total));
}

BOOST_AUTO_TEST_CASE(qtta_update_matches_double_formula)
{
    // Random statistics written straight into the adapter: the adapted
    // multiplier, shift and bias must match the real-valued formulas.
    using namespace qtta_test;
    Fixture<Pointwise> fx(Pointwise::TotalWeights, 4, 0.01, false, 0, 10);
    std::mt19937 rng(51);
    std::uniform_real_distribution<double> logScale(-2.5, 2.0);
    std::uniform_real_distribution<double> mean(-2.0e5, 2.0e5);
    std::uniform_real_distribution<double> var(1.0e2, 1.0e9);

    ::tinymind::QTTATargets<4> targets;
    ::tinymind::QTTAAdapter<Pointwise, 1> tta;
    for (int trial = 0; trial < 500; ++trial)
    {
        for (std::size_t c = 0; c < 4; ++c)
        {
            targets.mean_q16[c] = static_cast<int64_t>(mean(rng) * 65536.0);
            targets.var_q8[c] = static_cast<int64_t>(var(rng) * 256.0);
        }
        fx.layer.requantizers = fx.requantizers.data();
        fx.layer.biases = fx.biases.data();
        tta.attach(fx.layer, targets, 3);
        for (std::size_t c = 0; c < 4; ++c)
        {
            // A running variance the target times 4^u, u in [-2.5, 2], so
            // both clamps are reached.
            const double u = logScale(rng);
            tta.var_q8[c] = static_cast<int64_t>(static_cast<double>(targets.var_q8[c]) * std::pow(4.0, u));
            tta.mean_q16[c] = static_cast<int64_t>(mean(rng) * 65536.0);
        }
        tta.update();
        for (std::size_t c = 0; c < 4; ++c)
        {
            const double tv = static_cast<double>(targets.var_q8[c]);
            const double rv = static_cast<double>(tta.var_q8[c]);
            const double a = std::min(8.0, std::max(1.0 / 16.0, std::sqrt(tv / rv)));
            const double scaleQ16 = static_cast<double>(tta.scaleQ16(c));
            BOOST_TEST(std::fabs(scaleQ16 / 65536.0 - a) <= 2.0e-5 * a + 1.0 / 65536.0);

            const RQ& s = fx.requantizers[c];
            const RQ& d = tta.requantizers[c];
            const double sourceRatio = static_cast<double>(s.multiplier) * std::pow(2.0, -31 - s.shift);
            const double adaptedRatio = static_cast<double>(d.multiplier) * std::pow(2.0, -31 - d.shift);
            BOOST_TEST(d.multiplier >= (1 << 30));
            BOOST_TEST(std::fabs(adaptedRatio / (sourceRatio * scaleQ16 / 65536.0) - 1.0) < 1.0e-8);
            BOOST_TEST(d.zero_point == s.zero_point);
            BOOST_TEST(d.qmin == s.qmin);
            BOOST_TEST(d.qmax == s.qmax);

            const double bias = static_cast<double>(fx.biases[c]) +
                                static_cast<double>(targets.mean_q16[c]) / scaleQ16 -
                                static_cast<double>(tta.mean_q16[c]) / 65536.0;
            BOOST_TEST(std::fabs(static_cast<double>(tta.biases[c]) - bias) <= 0.5 + 1.0e-6);
        }
    }
}

BOOST_AUTO_TEST_CASE(qtta_clamps_dead_channels_and_reset)
{
    using namespace qtta_test;
    Fixture<Pointwise> fx(Pointwise::TotalWeights, 4, 0.01, false, 0, 12);
    // Channel 2 is dead: all of its weights are zero.
    for (std::size_t i = 0; i < 5; ++i)
    {
        fx.weights[2 * 5 + i] = 0;
    }
    std::mt19937 rng(61);
    ::tinymind::QTTACalibrator<Pointwise, 1> calib;
    calib.reset();
    for (int f = 0; f < 4; ++f)
    {
        const std::vector<int8_t> clean = randomFrame(Pointwise::InputSize, -60, 60, rng);
        calib.observe(fx.layer, clean.data());
    }
    BOOST_TEST(calib.targets.var_q8[2] == 0);
    BOOST_TEST(calib.targets.mean_q16[2] == static_cast<int64_t>(fx.biases[2]) * 65536);

    ::tinymind::QTTAAdapter<Pointwise, 1> tta;
    tta.attach(fx.layer, calib.targets, 0);

    // A constant input collapses every live channel's variance: a = 8.
    std::vector<int8_t> flat(Pointwise::InputSize, 17);
    tta.observe(fx.layer, flat.data());
    tta.update();
    const uint64_t maxScale = tta.MaxScaleQ16;
    BOOST_TEST(tta.scaleQ16(0) == maxScale);
    BOOST_TEST(tta.scaleQ16(2) == 0u);
    BOOST_TEST(tta.requantizers[2].multiplier == fx.requantizers[2].multiplier);
    BOOST_TEST(tta.requantizers[2].shift == fx.requantizers[2].shift);
    BOOST_TEST(tta.biases[2] == fx.biases[2]);
    BOOST_TEST(tta.requantizers[0].shift == fx.requantizers[0].shift - 3);

    // A huge spread: a = 1/16.
    const std::vector<int8_t> wide = randomFrame(Pointwise::InputSize, -128, 127, rng);
    tta.reset();
    for (std::size_t c = 0; c < 4; ++c)
    {
        tta.var_q8[c] = calib.targets.var_q8[c] * 1000;
    }
    tta.update();
    const uint64_t minScale = tta.MinScaleQ16;
    BOOST_TEST(tta.scaleQ16(0) == minScale);
    BOOST_TEST(tta.requantizers[0].shift == fx.requantizers[0].shift + 4);
    (void)wide;

    // reset() puts the source parameters and the targets back.
    tta.reset();
    for (std::size_t c = 0; c < 4; ++c)
    {
        BOOST_TEST(tta.requantizers[c].multiplier == fx.requantizers[c].multiplier);
        BOOST_TEST(tta.requantizers[c].shift == fx.requantizers[c].shift);
        BOOST_TEST(tta.biases[c] == fx.biases[c]);
        BOOST_TEST(tta.mean_q16[c] == calib.targets.mean_q16[c]);
        BOOST_TEST(tta.var_q8[c] == calib.targets.var_q8[c]);
    }

    // A layer without biases adapts from zero.
    fx.layer.requantizers = fx.requantizers.data();
    fx.layer.biases = nullptr;
    ::tinymind::QTTACalibrator<Pointwise, 1> calibNoBias;
    calibNoBias.reset();
    const std::vector<int8_t> clean = randomFrame(Pointwise::InputSize, -60, 60, rng);
    calibNoBias.observe(fx.layer, clean.data());
    ::tinymind::QTTAAdapter<Pointwise, 1> ttaNoBias;
    ttaNoBias.attach(fx.layer, calibNoBias.targets, 0);
    BOOST_TEST(ttaNoBias.source_biases == static_cast<const int32_t*>(nullptr));
    ttaNoBias.observe(fx.layer, clean.data());
    ttaNoBias.update();
    for (std::size_t c = 0; c < 4; ++c)
    {
        BOOST_TEST(std::abs(ttaNoBias.biases[c]) <= 1);
    }
}

namespace qtta_test
{
    // One channel, two output pixels, Inputs products each: frames of this
    // layer reach any accumulator an int8 layer can.
    template<std::size_t Inputs>
    struct TwoPixels
    {
        typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 2, Inputs, 1> Layer;
        std::vector<int8_t> weights;
        std::vector<int8_t> frame;
        int32_t bias;
        RQ requantizer;
        Layer layer;

        TwoPixels(int8_t first, int8_t second, int8_t zeroPoint)
            : weights(Inputs, 127), frame(2 * Inputs, first), bias(0), requantizer(), layer()
        {
            std::fill(frame.begin() + Inputs, frame.end(), second);
            requantizer.multiplier = 1 << 30;
            requantizer.shift = 10;
            requantizer.qmin = -128;
            requantizer.qmax = 127;
            layer.weights = weights.data();
            layer.biases = &bias;
            layer.input_zero_point = zeroPoint;
            layer.requantizers = &requantizer;
        }

        // Calibrates on frames copies of the frame.
        int64_t variance(int frames) const
        {
            ::tinymind::QTTACalibrator<Layer, 1> calib;
            calib.reset();
            for (int f = 0; f < frames; ++f)
            {
                calib.observe(layer, frame.data());
            }
            return calib.targets.var_q8[0];
        }
    };

    // The variance in Q8 of two values: a quarter of their squared distance.
    inline int64_t varianceOfTwo(int64_t a, int64_t b)
    {
        return (a - b) * (a - b) * 64;
    }

    // ttaMeanAndVariance of the deviations against the same in long double,
    // taken around their own mean.
    inline void checkMeanAndVariance(const std::vector<int64_t>& deviations)
    {
        int64_t sum = 0;
        uint64_t squares = 0;
        uint32_t carries = 0;
        for (const int64_t d : deviations)
        {
            const uint64_t m = static_cast<uint64_t>(d < 0 ? -d : d);
            sum += d;
            squares += m * m;
            carries += (squares < m * m) ? 1u : 0u;
        }
        const long double n = static_cast<long double>(deviations.size());
        const long double mean = static_cast<long double>(sum) / n;
        long double wantedSquares = 0.0L;
        for (const int64_t d : deviations)
        {
            const long double e = static_cast<long double>(d) - mean;
            wantedSquares += e * e;
        }
        const long double want = wantedSquares / n * 256.0L;

        int64_t mean_q16 = 0;
        int64_t var_q8 = -1;
        ::tinymind::detail::ttaMeanAndVariance(sum, squares, carries, static_cast<uint32_t>(deviations.size()),
                                                 mean_q16, var_q8);
        BOOST_TEST(std::fabs(static_cast<double>(static_cast<long double>(mean_q16) - mean * 65536.0L)) <= 0.51);
        if (want >= 9223372036854775807.0L)
        {
            BOOST_TEST(var_q8 == INT64_MAX);
        }
        else
        {
            const long double error = static_cast<long double>(var_q8) - want;
            BOOST_TEST(std::fabs(static_cast<double>(error)) <= 1.1 + 1e-15 * static_cast<double>(want));
        }
    }
}

BOOST_AUTO_TEST_CASE(qtta_variance_of_a_mean_far_from_the_center)
{
    using namespace qtta_test;
    // The first frame's center is the bias, here far from the mean. The
    // variance was 0 from a distance of 2^20 on.
    const TwoPixels<40> small(127, 60, -128);
    BOOST_TEST(small.variance(1) == 7414075494400);
    BOOST_TEST(small.variance(1) == varianceOfTwo(1295400, 955040));
    BOOST_TEST(small.variance(10) == 7414075494400);

    // Here the mean square is above 2^55 as well, and the variance is not.
    const TwoPixels<6200> large(127, 117, -128);
    BOOST_TEST(large.variance(1) == 3967992064000000);
    BOOST_TEST(large.variance(1) == varianceOfTwo(200787000, 192913000));

    // Equal pixels have none.
    const TwoPixels<6200> flat(127, 127, -128);
    BOOST_TEST(flat.variance(1) == 0);
}

BOOST_AUTO_TEST_CASE(qtta_variance_that_does_not_fit_is_the_largest)
{
    using namespace qtta_test;
    // Accumulators of +-209677000. This was INT64_MIN.
    const TwoPixels<13000> fx(127, -127, 0);
    BOOST_TEST(fx.variance(1) == INT64_MAX);
    BOOST_TEST(fx.variance(3) == INT64_MAX);
}

BOOST_AUTO_TEST_CASE(qtta_adapter_statistics_over_the_whole_int32_range)
{
    using namespace qtta_test;
    typedef TwoPixels<40>::Layer Layer;
    TwoPixels<40> fx(127, 60, -128);

    // The target and the accumulators at opposite ends of int32, so that the
    // deviations are the largest there are. A target outside int32 counts as
    // its nearer end, in the statistics and in the update.
    const int64_t targetMeans[] = { INT32_MAX, INT64_MAX / 65536 };
    fx.bias = INT32_MIN;
    for (const int64_t targetMean : targetMeans)
    {
        ::tinymind::QTTATargets<1> targets;
        targets.mean_q16[0] = targetMean * 65536;
        targets.var_q8[0] = 1000;
        ::tinymind::QTTAAdapter<Layer, 1> tta;
        tta.init(fx.layer, targets, 0);
        tta.observe(fx.layer, fx.frame.data());
        BOOST_TEST(tta.var_q8[0] == 7414075494400);
        BOOST_TEST(tta.mean_q16[0] == (static_cast<int64_t>(INT32_MIN) + 1125220) * 65536);
        tta.update();
        BOOST_TEST(tta.biases[0] == INT32_MAX);
        tta.reset();
        BOOST_TEST(tta.mean_q16[0] == static_cast<int64_t>(INT32_MAX) * 65536);
    }

    // No channel has a negative variance: such a target is a dead channel's.
    ::tinymind::QTTATargets<1> negative;
    negative.mean_q16[0] = INT64_MIN;
    negative.var_q8[0] = INT64_MIN;
    ::tinymind::QTTAAdapter<Layer, 1> tta;
    tta.init(fx.layer, negative, 0);
    BOOST_TEST(tta.mean_q16[0] == static_cast<int64_t>(INT32_MIN) * 65536);
    BOOST_TEST(tta.var_q8[0] == 0);
    tta.observe(fx.layer, fx.frame.data());
    tta.update();
    BOOST_TEST(tta.var_q8[0] == 7414075494400);
    BOOST_TEST(tta.biases[0] == fx.bias);
}

BOOST_AUTO_TEST_CASE(qtta_squares_of_a_frame_beyond_64_bits)
{
    using namespace qtta_test;
    // Every other one of 1024 pixels has inputs of 127, the rest of -128. The
    // accumulators lie s from their mean, and s^2, the variance, just fits in
    // Q8. Their squares add up to almost 2^65, around the mean as well. A sum
    // that loses its carry gives another variance here, while in a frame of a
    // small variance the carry cancels.
    const std::size_t pixels = 1024;
    const std::size_t inputs = 11700;
    const int64_t s = 11700 * 255 * 127 / 2;
    typedef ::tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, pixels, inputs, 1> Layer;
    const std::vector<int8_t> weights(inputs, 127);
    std::vector<int8_t> frame(pixels * inputs, 127);
    for (std::size_t p = 1; p < pixels; p += 2)
    {
        std::fill_n(frame.data() + p * inputs, inputs, static_cast<int8_t>(-128));
    }
    Layer layer = Layer();
    layer.weights = weights.data();
    ::tinymind::QTTACalibrator<Layer, 1> calib;
    calib.reset();
    calib.observe(layer, frame.data());
    BOOST_TEST(calib.targets.var_q8[0] == s * s * 256);
}

BOOST_AUTO_TEST_CASE(qtta_mean_and_variance_match_reference)
{
    using namespace qtta_test;
    const int64_t most = 4294967295LL;
    checkMeanAndVariance(std::vector<int64_t>(1, most));
    checkMeanAndVariance(std::vector<int64_t>(2, -most));
    // Half of the values at each end: the largest variance.
    std::vector<int64_t> ends(1000, most);
    std::fill(ends.begin() + 500, ends.end(), static_cast<int64_t>(0));
    checkMeanAndVariance(ends);

    // Either side of the largest variance that fits: +-s, s^2 = 2^55.
    checkMeanAndVariance(std::vector<int64_t>{ 189812531, -189812531 });
    checkMeanAndVariance(std::vector<int64_t>{ 189812532, -189812532 });

    // Spreads and distances of every size.
    std::mt19937_64 rng(451);
    for (int distanceBits = 0; distanceBits <= 32; distanceBits += 2)
    {
        for (int spreadBits = 0; spreadBits <= 32; spreadBits += 2)
        {
            for (std::size_t n = 2; n <= 700; n = n * 3 + 1)
            {
                const int64_t distance = (static_cast<int64_t>(1) << distanceBits) - 1;
                const uint64_t spread = static_cast<uint64_t>(1) << spreadBits;
                const bool negative = (rng() & 1u) != 0u;
                std::vector<int64_t> d(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const int64_t v = distance - static_cast<int64_t>(rng() % spread);
                    d[i] = negative ? -v : v;
                }
                checkMeanAndVariance(d);
            }
        }
    }
}

// The adapter's moving averages and runningMeanStep(), which the calibrator
// uses, against the same averages in double. Steps below half a unit add up
// instead of being dropped, at the smallest momentum too.
BOOST_AUTO_TEST_CASE(qtta_moving_averages_lose_no_step)
{
    std::mt19937_64 rng(30u);
    const uint32_t shifts[6] = { 0u, 1u, 7u, 9u, 16u, 30u };
    for (std::size_t s = 0; s < 6; ++s)
    {
        const uint32_t k = shifts[s];
        const int64_t targets[4] = { 1, 100, -40000, (static_cast<int64_t>(1) << 47) };
        for (std::size_t t = 0; t < 4; ++t)
        {
            int64_t average = 0;
            int32_t rest = 0;
            long double reference = 0.0L;
            double worst = 0.0;
            for (int i = 0; i < 200000; ++i)
            {
                const int64_t x = targets[t] + static_cast<int64_t>(rng() % 3u) - 1;
                average += tinymind::detail::ttaMovingStep(x - average, k, rest);
                reference += (static_cast<long double>(x) - reference) / static_cast<long double>(static_cast<int64_t>(1) << k);
                worst = std::max(worst, std::fabs(static_cast<double>(static_cast<long double>(average) - reference)));
            }
            BOOST_TEST(worst <= 1.01);
        }
    }

    // At the ends of the type, and with a count past 31 bits.
    const int64_t most = std::numeric_limits<int64_t>::max();
    int32_t rest = 0;
    BOOST_TEST(tinymind::detail::ttaMovingStep(most, 0u, rest) == most);
    BOOST_TEST(tinymind::detail::ttaMovingStep(-most, 0u, rest) == -most);
    BOOST_TEST(tinymind::detail::runningMeanStep(most, 1u, rest) == most);
    BOOST_TEST(rest == 0);
    const uint32_t frames = 4294967295u;
    int64_t sum = 0;
    int64_t mean = 0;
    for (int i = 0; i < 1000; ++i)
    {
        const int64_t d = static_cast<int64_t>(rng() % 8589934591u) - 4294967295;
        mean += tinymind::detail::runningMeanStep(d, frames, rest);
        sum += d;
        BOOST_REQUIRE(mean * static_cast<int64_t>(frames) + rest == sum);
    }
}
