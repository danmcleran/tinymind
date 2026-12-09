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

// Tests for cpp/qmicrofrontend.hpp, TFLite Micro's audio front end in
// integer arithmetic. Each primitive is checked against its definition here;
// that the whole chain equals TFLite Micro's bit for bit is checked by
// apps/import_tflite/test_import_frontend.py against TFLM's own runtime.
// Included by quantization_unit_test.cpp inside its test suite, after
// <algorithm>, <cmath>, <random> and <vector>.

namespace qmicrofrontend_test
{
    const double kPi = 3.14159265358979323846;

    // A three-channel front end over a 16-point FFT (radix 4 then radix 2):
    // bins 1..8 kept, each channel entry two bins wide, a flat gain table.
    struct TinyFrontend
    {
        int16_t window[12];
        int16_t twiddles[16];
        int16_t superTwiddles[8];
        int16_t weights[8];
        int16_t unweights[8];
        int16_t frequencyStarts[4];
        int16_t weightStarts[4];
        int16_t widths[4];
        int16_t gainTable[125];
        ::tinymind::QMicroFrontendConfig config;

        TinyFrontend()
        {
            for (std::size_t i = 0; i < 12; ++i)
            {
                window[i] = static_cast<int16_t>(std::lround(4096.0 * (0.5 - 0.5 * std::cos(2.0 * kPi * (i + 0.5) / 12.0))));
            }
            ::tinymind::buildQSignalRfftTwiddles(16, twiddles, superTwiddles);
            for (std::size_t c = 0; c < 4; ++c)
            {
                frequencyStarts[c] = static_cast<int16_t>(1 + 2 * c);
                weightStarts[c] = static_cast<int16_t>(2 * c);
                widths[c] = 2;
                weights[2 * c] = 1365;
                weights[2 * c + 1] = 2731;
                unweights[2 * c] = 4096 - 1365;
                unweights[2 * c + 1] = 4096 - 2731;
            }
            for (std::size_t i = 0; i < 125; ++i)
            {
                gainTable[i] = 0;
            }
            gainTable[0] = gainTable[1] = gainTable[2] = 2048;
            for (std::size_t interval = 2; interval <= 32; ++interval)
            {
                gainTable[4 * interval - 6] = 2048;
            }
            config.window = window;
            config.windowShift = 12;
            config.twiddles = twiddles;
            config.superTwiddles = superTwiddles;
            config.energyStart = 1;
            config.energyEnd = 9;
            config.filterBank.numChannels = 3;
            config.filterBank.weights = weights;
            config.filterBank.unweights = unweights;
            config.filterBank.frequencyStarts = frequencyStarts;
            config.filterBank.weightStarts = weightStarts;
            config.filterBank.widths = widths;
            config.noiseReduction.smoothing = 409;
            config.noiseReduction.oneMinusSmoothing = 15975;
            config.noiseReduction.alternateSmoothing = 983;
            config.noiseReduction.alternateOneMinusSmoothing = 15401;
            config.noiseReduction.minSignalRemaining = 819;
            config.noiseReduction.smoothingBits = 10;
            config.noiseReduction.spectralSubtractionBits = 14;
            config.noiseReduction.clamping = false;
            config.pcanGainTable = gainTable;
            config.pcanSnrShift = 6;
            config.logCorrectionBits = 3;
            config.logOutputScale = 64;
            config.output.mul = 256;
            config.output.add = 333;
            config.output.div = 666;
            config.output.offset = -128;
            config.output.low = -128;
            config.output.high = 127;
        }
    };

    template<std::size_t N>
    double worstFftError(unsigned seed)
    {
        int16_t tw[N];
        int16_t sup[N / 2];
        int16_t in[N];
        int16_t out[N + 2];
        typename ::tinymind::QSignalRfft16<N>::ScratchType scratch[::tinymind::QSignalRfft16<N>::ScratchSize];
        ::tinymind::buildQSignalRfftTwiddles(N, tw, sup);
        ::tinymind::QSignalRfft16<N> fft;
        fft.twiddles = tw;
        fft.superTwiddles = sup;
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> sample(-16384, 16383);
        double worst = 0.0;
        for (int trial = 0; trial < 20; ++trial)
        {
            for (std::size_t i = 0; i < N; ++i)
            {
                in[i] = static_cast<int16_t>(sample(rng));
            }
            fft.apply(in, out, scratch);
            for (std::size_t k = 0; k <= N / 2; ++k)
            {
                double re = 0.0;
                double im = 0.0;
                for (std::size_t n = 0; n < N; ++n)
                {
                    const double a = -2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(N);
                    re += in[n] * std::cos(a);
                    im += in[n] * std::sin(a);
                }
                worst = std::max(worst, std::fabs(re / N - out[2 * k]));
                worst = std::max(worst, std::fabs(im / N - out[2 * k + 1]));
            }
        }
        return worst;
    }
}

BOOST_AUTO_TEST_CASE(qmicrofrontend_log_table_and_log32)
{
    // TFLite Micro's log table is round(65536 * (log2(1 + i / 128) - i / 128)).
    for (std::size_t i = 0; i <= 128; ++i)
    {
        const double v = 65536.0 * (std::log2(1.0 + i / 128.0) - i / 128.0);
        BOOST_TEST(::tinymind::qmicrofrontend_detail::logTable[i] == static_cast<uint16_t>(std::lround(v)));
    }
    BOOST_TEST(::tinymind::qmicrofrontend_detail::logTable[129] == 0u);
    // Log32 approximates ln(x) * scale (TFLM computes the scaling in 32 bits,
    // so a scale of 2048 still fits for every x), over every octave.
    std::mt19937 rng(7);
    double worst = 0.0;
    for (uint32_t octave = 1; octave < 32; ++octave)
    {
        for (int t = 0; t < 200; ++t)
        {
            const uint32_t x = (1u << octave) + static_cast<uint32_t>(rng() % (1u << octave));
            const double exact = std::log(static_cast<double>(x));
            worst = std::max(worst, std::fabs(exact - ::tinymind::qSignalLog32(x, 2048u) / 2048.0));
        }
    }
    BOOST_TEST(worst < 0.003);  // measured 0.0025: the 129-segment interpolation, then 1 / 2048 rounding
    BOOST_TEST(::tinymind::qSignalLog32(2u, 2048u) == static_cast<uint32_t>(std::lround(std::log(2.0) * 2048.0)));
}

BOOST_AUTO_TEST_CASE(qmicrofrontend_square_roots_round_to_nearest)
{
    std::mt19937_64 rng(11);
    for (int t = 0; t < 20000; ++t)
    {
        const uint64_t big = rng() >> (rng() % 64u);
        const uint32_t small = static_cast<uint32_t>(big);
        const uint64_t r = static_cast<uint64_t>(std::floor(std::sqrt(static_cast<long double>(small))));
        const uint64_t rounded = (static_cast<uint64_t>(small) > r * r + r) ? r + 1u : r;
        BOOST_TEST(::tinymind::qSignalSqrt32(small) == static_cast<uint16_t>(rounded > 0xFFFFu ? 0xFFFFu : rounded));
        if ((big >> 32u) != 0u)
        {
            long double s = std::sqrt(static_cast<long double>(big));
            uint64_t q = static_cast<uint64_t>(std::floor(s));
            while (q * q > big)
            {
                --q;
            }
            while ((q + 1u) * (q + 1u) <= big)
            {
                ++q;
            }
            const uint64_t near = (big - q * q > q) ? q + 1u : q;
            BOOST_TEST(::tinymind::qSignalSqrt64(big) == static_cast<uint32_t>(near > 0xFFFFFFFFu ? 0xFFFFFFFFu : near));
        }
    }
    BOOST_TEST(::tinymind::qSignalSqrt32(0u) == 0u);
    BOOST_TEST(::tinymind::qSignalSqrt64(0u) == 0u);
    // Below 2^32 Sqrt64 is Sqrt32, which saturates at 0xFFFF near 2^32.
    BOOST_TEST(::tinymind::qSignalSqrt64(0xFFFFFFFFull) == 0xFFFFu);
}

BOOST_AUTO_TEST_CASE(qmicrofrontend_fft_is_the_dft_over_n)
{
    // 16 points: radix 4 then radix 2; 256: three radix-4 stages and a
    // radix-2 one. kissfft's rounding stays within a few LSB of DFT / N.
    BOOST_TEST(qmicrofrontend_test::worstFftError<16>(1) < 4.0);
    BOOST_TEST(qmicrofrontend_test::worstFftError<256>(2) < 4.0);
    int16_t tw[16];
    int16_t sup[8];
    ::tinymind::buildQSignalRfftTwiddles(16, tw, sup);
    BOOST_TEST(tw[0] == 32767);
    BOOST_TEST(tw[1] == 0);
    BOOST_TEST(tw[4] == 0);
    BOOST_TEST(tw[5] == -32767);
    BOOST_TEST(sup[0] == static_cast<int16_t>(std::floor(0.5 + 32767.0 * std::cos(-qmicrofrontend_test::kPi * (1.0 / 8.0 + 0.5)))));
}

BOOST_AUTO_TEST_CASE(qmicrofrontend_window_scale_and_energy)
{
    const int16_t in[4] = {32767, -32768, 1000, -3};
    const int16_t w[4] = {8192, 8192, 4096, 4096};
    int16_t out[4];
    ::tinymind::qSignalWindow(in, w, 4, 12, out);  // gains of 2 saturate
    BOOST_TEST(out[0] == 32767);
    BOOST_TEST(out[1] == -32768);
    BOOST_TEST(out[2] == 1000);
    BOOST_TEST(out[3] == -3);

    const int16_t quiet[3] = {100, -200, 50};
    int16_t scaled[3];
    BOOST_TEST(::tinymind::qSignalFftAutoScale(quiet, 3, scaled) == 7);  // 200 has 8 bits: shift to bit 14
    BOOST_TEST(scaled[1] == -200 * 128);
    // TFLM's search stores |-32768| back into an int16, where it wraps to
    // -32768, so the next sample (here 5) becomes the largest: shift 12.
    const int16_t trap[3] = {-32768, 5, 1};
    BOOST_TEST(::tinymind::qSignalFftAutoScale(trap, 3, scaled) == 12);
    const int16_t zeros[2] = {0, 0};
    BOOST_TEST(::tinymind::qSignalFftAutoScale(zeros, 2, scaled) == 0);

    const int16_t spectrum[6] = {3, 4, -32768, -32768, 7, 0};
    uint32_t energy[3] = {99u, 99u, 99u};
    ::tinymind::qSignalEnergy(spectrum, 1, 3, energy);
    BOOST_TEST(energy[0] == 99u);  // outside the range: untouched
    BOOST_TEST(energy[1] == 2147483648u);
    BOOST_TEST(energy[2] == 49u);
}

BOOST_AUTO_TEST_CASE(qmicrofrontend_noise_reduction_pcan_and_log)
{
    ::tinymind::QSignalNoiseReductionParams p;
    p.smoothing = 409;
    p.oneMinusSmoothing = 15975;
    p.alternateSmoothing = 983;
    p.alternateOneMinusSmoothing = 15401;
    p.minSignalRemaining = 819;
    p.smoothingBits = 10;
    p.spectralSubtractionBits = 14;
    p.clamping = false;
    const uint32_t in[2] = {1000u, 1000u};
    uint32_t out[2];
    uint32_t noise[2] = {0u, 0u};
    ::tinymind::qSignalSpectralSubtraction(p, 2, in, out, noise);
    // noise = (1000 * 1024 * smoothing) >> 14; even and odd channels differ.
    BOOST_TEST(noise[0] == (1000u * 1024u * 409u) >> 14u);
    BOOST_TEST(noise[1] == (1000u * 1024u * 983u) >> 14u);
    BOOST_TEST(out[0] == (1000u * 1024u - noise[0]) >> 10u);
    // A noise estimate above the signal leaves the floor, and with clamping
    // the estimate itself is pulled down to the signal.
    uint32_t high[2] = {5000000u, 5000000u};
    ::tinymind::qSignalSpectralSubtraction(p, 2, in, out, high);
    BOOST_TEST(out[0] == (1000u * 819u) >> 14u);
    BOOST_TEST(high[0] > 1000u * 1024u);
    p.clamping = true;
    high[0] = 5000000u;
    ::tinymind::qSignalSpectralSubtraction(p, 1, in, out, high);
    BOOST_TEST(high[0] == 1000u * 1024u);

    int16_t lut[125] = {};
    lut[0] = 11;
    lut[1] = 22;
    lut[2] = 33;
    BOOST_TEST(::tinymind::qSignalPcanGain(1u, lut) == 22);
    lut[4 * 5 - 6] = 1000;                                  // interval 5: x in [16, 32)
    BOOST_TEST(::tinymind::qSignalPcanGain(20u, lut) == 1000);
    lut[4 * 5 - 6 + 1] = 64;                                // linear term: + 64 * frac / 1024
    BOOST_TEST(::tinymind::qSignalPcanGain(24u, lut) == 1000 + 32);
    BOOST_TEST(::tinymind::qSignalPcanShrink(4096u) == (4096u * 4096u) >> 20u);   // below 2: x^2 / 4
    BOOST_TEST(::tinymind::qSignalPcanShrink(3u << 12u) == (3u << 6u) - 64u);      // above: x - 1
    uint32_t channels[1] = {4096u};
    const uint32_t flat[1] = {0u};
    ::tinymind::qSignalPcan(lut, 6, flat, channels, 1);
    BOOST_TEST(channels[0] == ::tinymind::qSignalPcanShrink((4096u * 11u) >> 6u));

    const uint32_t raw[3] = {0u, 1000u, 0xFFFFFFFFu};
    int16_t logs[3];
    ::tinymind::qSignalFilterBankLog(raw, 3, 64u, 3, logs);
    BOOST_TEST(logs[0] == 0);
    BOOST_TEST(logs[1] == static_cast<int16_t>(::tinymind::qSignalLog32(8000u, 64u)));
    BOOST_TEST(logs[2] == static_cast<int16_t>(::tinymind::qSignalLog32(0xFFFFFFF8u, 64u)));  // the shift wraps

    ::tinymind::QSignalInt8Output o = {256, 333, 666, -128, -128, 127};
    BOOST_TEST(o.apply(0) == -128);
    BOOST_TEST(o.apply(300) == -13);   // (76800 + 333) / 666 = 115, - 128
    BOOST_TEST(o.apply(666) == 127);   // 128 clamps
    BOOST_TEST(o.apply(32767) == 127);
}

BOOST_AUTO_TEST_CASE(qmicrofrontend_pipeline_state_and_reset)
{
    static qmicrofrontend_test::TinyFrontend tiny;
    static ::tinymind::QMicroFrontend<12, 16, 3> fe;
    fe.init(tiny.config);
    int16_t loud[12];
    int16_t silent[12] = {};
    for (std::size_t i = 0; i < 12; ++i)
    {
        loud[i] = static_cast<int16_t>(12000.0 * std::sin(2.0 * qmicrofrontend_test::kPi * 3.0 * i / 16.0));
    }
    int16_t first[3];
    int16_t again[3];
    fe.processLog(loud, first);
    BOOST_TEST(fe.noise()[0] + fe.noise()[1] + fe.noise()[2] > 0u);
    // The noise estimate now holds the loud frame, so the same frame gives
    // different features; after reset() it gives the first ones again.
    fe.processLog(loud, again);
    BOOST_TEST((first[0] != again[0] || first[1] != again[1] || first[2] != again[2]));
    fe.reset();
    BOOST_TEST(fe.noise()[0] == 0u);
    fe.processLog(loud, again);
    BOOST_TEST(std::equal(first, first + 3, again));
    BOOST_TEST(first[1] > 0);
    // process() is processLog() through the int8 mapping.
    fe.reset();
    int8_t features[3];
    fe.process(loud, features);
    for (std::size_t i = 0; i < 3; ++i)
    {
        BOOST_TEST(features[i] == tiny.config.output.apply(first[i]));
    }
    fe.reset();
    fe.process(silent, features);
    BOOST_TEST(features[0] == -128);
}
