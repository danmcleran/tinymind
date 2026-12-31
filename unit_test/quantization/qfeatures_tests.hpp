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

// Tests for cpp/qfeatures.hpp: the integer time-domain statistics and band
// energies, against double-precision references of the same definitions.
// Included by quantization_unit_test.cpp inside its test suite, after
// <algorithm>, <cmath>, <random> and <vector>.

namespace qfeatures_test
{
    const double kPi = 3.14159265358979323846;

    // The statistics QTimeStats reports, in double (long double for the
    // moments), from their definitions.
    struct Reference
    {
        double mean;
        double rms;
        double stddev;
        double peak;
        double peakToPeak;
        double crest;
        double skewness;
        double kurtosis;
        uint32_t zeroCrossings;
    };

    Reference reference(const int16_t* x, std::size_t n)
    {
        long long sum = 0;
        int lowest = x[0];
        int highest = x[0];
        for (std::size_t i = 0; i < n; ++i)
        {
            sum += x[i];
            lowest = std::min<int>(lowest, x[i]);
            highest = std::max<int>(highest, x[i]);
        }
        const long double mean = static_cast<long double>(sum) / n;
        long double s2 = 0.0L;
        long double c2 = 0.0L;
        long double c3 = 0.0L;
        long double c4 = 0.0L;
        long double peak = 0.0L;
        uint32_t crossings = 0;
        bool previous = (static_cast<long long>(n) * x[0] - sum) >= 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const long double d = x[i] - mean;
            s2 += static_cast<long double>(x[i]) * x[i];
            c2 += d * d;
            c3 += d * d * d;
            c4 += d * d * d * d;
            peak = std::max(peak, std::fabs(d));
            const bool nonNegative = (static_cast<long long>(n) * x[i] - sum) >= 0;
            crossings += (nonNegative != previous) ? 1u : 0u;
            previous = nonNegative;
        }
        Reference r;
        r.mean = static_cast<double>(mean);
        r.rms = static_cast<double>(std::sqrt(s2 / n));
        r.stddev = static_cast<double>(std::sqrt(c2 / n));
        r.peak = static_cast<double>(peak);
        r.peakToPeak = highest - lowest;
        r.zeroCrossings = crossings;
        if (c2 == 0.0L)
        {
            r.crest = 0.0;
            r.skewness = 0.0;
            r.kurtosis = 0.0;
        }
        else
        {
            const long double m2 = c2 / n;
            r.crest = static_cast<double>(peak / std::sqrt(m2));
            r.skewness = static_cast<double>((c3 / n) / (m2 * std::sqrt(m2)));
            r.kurtosis = static_cast<double>((c4 / n) / (m2 * m2) - 3.0L);
        }
        return r;
    }

    // A window of kind 0 (Gaussian noise), 1 (sine), 2 (sparse impulses on
    // noise, high kurtosis), 3 (one-sided bursts, skewed), 4 (uniform
    // noise), at a random level, with a random DC offset.
    void makeWindow(std::mt19937& rng, int kind, int16_t* x, std::size_t n)
    {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::normal_distribution<double> gauss(0.0, 1.0);
        std::vector<double> v(n);
        const double f = 0.5 + uniform(rng) * 20.0;
        const double phase = uniform(rng) * 2.0 * kPi;
        double peak = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            double s;
            switch (kind)
            {
            case 0:
                s = gauss(rng);
                break;
            case 1:
                s = std::sin(2.0 * kPi * f * i / n + phase);
                break;
            case 2:
                s = 0.1 * gauss(rng) + ((uniform(rng) < 0.02) ? 3.0 * gauss(rng) : 0.0);
                break;
            case 3:
                s = 0.1 * gauss(rng) + ((uniform(rng) < 0.1) ? std::fabs(2.0 * gauss(rng)) : 0.0);
                break;
            default:
                s = uniform(rng) - 0.5;
                break;
            }
            v[i] = s;
            peak = std::max(peak, std::fabs(s));
        }
        const double level = std::pow(10.0, -60.0 * uniform(rng) / 20.0);
        const double offset = (uniform(rng) - 0.5) * 2.0 * 32767.0 * (1.0 - level) * 0.9;
        for (std::size_t i = 0; i < n; ++i)
        {
            const long q = std::lround(offset + v[i] / peak * 32767.0 * level);
            x[i] = static_cast<int16_t>(std::max<long>(-32768, std::min<long>(32767, q)));
        }
    }

    // The largest errors seen, in LSB of the output. Skewness and kurtosis
    // also carry the ratio arithmetic's relative error (near 2^-29), which
    // is allowed for at 1e-6 of the value.
    struct Worst
    {
        double level;     // mean, rms, stddev, peak, peak-to-peak, crest
        double skewness;
        double kurtosis;
        Worst() : level(0.0), skewness(0.0), kurtosis(0.0) {}
    };

    template<std::size_t N, int F>
    void check(const int16_t* x, Worst& worst)
    {
        const tinymind::QTimeStats<N, F> stats = {};
        tinymind::QTimeStatsResult got;
        stats.forward(x, got);
        const Reference r = reference(x, N);
        const double one = static_cast<double>(1 << F);
        const double levels[6][2] = {
            {got.mean / one, r.mean}, {got.rms / one, r.rms}, {got.stddev / one, r.stddev},
            {got.peak / one, r.peak}, {got.peak_to_peak / one, r.peakToPeak}, {got.crest / one, r.crest}};
        for (int i = 0; i < 6; ++i)
        {
            worst.level = std::max(worst.level, std::fabs(levels[i][0] - levels[i][1]) * one);
        }
        worst.skewness = std::max(worst.skewness,
                                  std::fabs(got.skewness - r.skewness * one) - 1e-6 * std::fabs(r.skewness) * one);
        worst.kurtosis = std::max(worst.kurtosis,
                                  std::fabs(got.kurtosis - r.kurtosis * one) - 1e-6 * (r.kurtosis + 3.0) * one);
        BOOST_TEST(got.zero_crossings == r.zeroCrossings);
    }

    template<std::size_t N, int F>
    Worst measure(int trials, unsigned seed)
    {
        std::mt19937 rng(seed);
        std::vector<int16_t> x(N);
        Worst worst;
        for (int t = 0; t < trials; ++t)
        {
            makeWindow(rng, t % 5, x.data(), N);
            check<N, F>(x.data(), worst);
        }
        return worst;
    }

    // The power spectrum of the windowed frame, samples and window read as
    // int16 / 32768.
    template<std::size_t N>
    std::vector<double> powerSpectrum(const int16_t* x, const int16_t* w)
    {
        std::vector<double> power(N / 2 + 1);
        for (std::size_t k = 0; k <= N / 2; ++k)
        {
            double re = 0.0;
            double im = 0.0;
            for (std::size_t n = 0; n < N; ++n)
            {
                const double y = (x[n] / 32768.0) * (w[n] / 32768.0);
                re += y * std::cos(2.0 * kPi * k * n / N);
                im -= y * std::sin(2.0 * kPi * k * n / N);
            }
            power[k] = re * re + im * im;
        }
        return power;
    }

    // A frame of kind 0 (tone), 1 (white noise), 2 (low-passed noise), 3
    // (two tones plus noise), at levelDb dBFS.
    template<std::size_t N>
    void makeFrame(std::mt19937& rng, int kind, double levelDb, int16_t* x)
    {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::normal_distribution<double> gauss(0.0, 1.0);
        const double k0 = 2.0 + uniform(rng) * (N / 2 - 4);
        const double k1 = 2.0 + uniform(rng) * (N / 2 - 4);
        std::vector<double> v(N);
        double lowpass = 0.0;
        double peak = 0.0;
        for (std::size_t n = 0; n < N; ++n)
        {
            double s;
            if (kind == 0)
            {
                s = std::sin(2.0 * kPi * k0 * n / N);
            }
            else if (kind == 1)
            {
                s = gauss(rng);
            }
            else if (kind == 2)
            {
                lowpass = 0.9 * lowpass + 0.1 * gauss(rng);
                s = lowpass;
            }
            else
            {
                s = std::sin(2.0 * kPi * k0 * n / N) + 0.3 * std::sin(2.0 * kPi * k1 * n / N) + 0.05 * gauss(rng);
            }
            v[n] = s;
            peak = std::max(peak, std::fabs(s));
        }
        const double amplitude = std::pow(10.0, levelDb / 20.0) * 32767.0 / peak;
        for (std::size_t n = 0; n < N; ++n)
        {
            x[n] = static_cast<int16_t>(std::lround(v[n] * amplitude));
        }
    }

    // A QBandEnergies with a Hann window, log-spaced bands over bins 1 to
    // N / 2 - 1, and that range as the summary range.
    template<std::size_t N, std::size_t B>
    struct Bands
    {
        int16_t window[N];
        int16_t twiddleCos[N / 2];
        int16_t twiddleSin[N / 2];
        uint16_t edges[B + 1];
        uint16_t bandStart[B];
        uint16_t bandLength[B];
        tinymind::QBandEnergies<N, B> bands;

        Bands() : bands()
        {
            tinymind::buildQHannWindow(N, window);
            buildQFFTTwiddles(N, twiddleCos, twiddleSin);
            tinymind::buildQLogSpacedBandEdges(1, N / 2, B, edges);
            tinymind::buildQBandsFromEdges(edges, B, bandStart, bandLength);
            bands.window = window;
            bands.twiddle_cos = twiddleCos;
            bands.twiddle_sin = twiddleSin;
            bands.band_start = bandStart;
            bands.band_length = bandLength;
            bands.first_bin = 1;
            bands.last_bin = static_cast<uint16_t>(N / 2 - 1);
            bands.log_floor = -32768;
        }
    };
}

BOOST_AUTO_TEST_CASE(qfeatures_time_stats_match_double_reference)
{
    using namespace qfeatures_test;
    const Worst w256 = measure<256, 8>(2000, 11);
    const Worst w200 = measure<200, 8>(2000, 12);
    const Worst w4096 = measure<4096, 8>(200, 13);
    const Worst w2 = measure<2, 8>(500, 14);
    const Worst w64q14 = measure<64, 14>(2000, 15);
    const Worst worsts[5] = {w256, w200, w4096, w2, w64q14};
    for (int i = 0; i < 5; ++i)
    {
        // Every feature is exact up to its final rounding (half an LSB),
        // the double reference's own error, and for skewness and kurtosis
        // the ratio arithmetic's.
        BOOST_TEST(worsts[i].level <= 0.5001);
        BOOST_TEST(worsts[i].skewness <= 0.51);
        BOOST_TEST(worsts[i].kurtosis <= 0.51);
    }
}

BOOST_AUTO_TEST_CASE(qfeatures_time_stats_edge_cases)
{
    using namespace qfeatures_test;
    tinymind::QTimeStatsResult got;

    // All samples equal: no spread, so every ratio is 0.
    int16_t flat[16];
    std::fill(flat, flat + 16, static_cast<int16_t>(-1234));
    const tinymind::QTimeStats<16> flatStats = {};
    flatStats.forward(flat, got);
    BOOST_TEST(got.mean == -1234 * 256);
    BOOST_TEST(got.rms == 1234 * 256);
    BOOST_TEST(got.stddev == 0);
    BOOST_TEST(got.peak == 0);
    BOOST_TEST(got.peak_to_peak == 0);
    BOOST_TEST(got.crest == 0);
    BOOST_TEST(got.skewness == 0);
    BOOST_TEST(got.kurtosis == 0);
    BOOST_TEST(got.zero_crossings == 0u);

    // The same length with one sample changed: the moments now run.
    flat[5] = 1234;
    Worst flatWorst;
    check<16, 8>(flat, flatWorst);
    BOOST_TEST(flatWorst.level <= 0.5001);
    BOOST_TEST(flatWorst.skewness <= 0.51);
    BOOST_TEST(flatWorst.kurtosis <= 0.51);

    // The int16 rails at the longest window: every intermediate at its
    // largest. Alternating -32768 / 32767 has skewness 0 and kurtosis -2.
    std::vector<int16_t> rails(16384);
    for (std::size_t i = 0; i < rails.size(); ++i)
    {
        rails[i] = static_cast<int16_t>((i % 2 == 0) ? -32768 : 32767);
    }
    const tinymind::QTimeStats<16384, 14> railStats = {};
    railStats.forward(rails.data(), got);
    BOOST_TEST(got.mean == -8192);
    BOOST_TEST(got.peak_to_peak == 65535 * 16384);
    BOOST_TEST(got.skewness == 0);
    BOOST_TEST(got.kurtosis == -2 * 16384);
    BOOST_TEST(got.crest == 16384);
    BOOST_TEST(got.zero_crossings == 16383u);
    Worst worst;
    check<16384, 14>(rails.data(), worst);
    BOOST_TEST(worst.level <= 0.5001);

    // One impulse: close to the largest kurtosis a window can have, the
    // case that stresses the fourth-moment sum the most.
    std::vector<int16_t> impulse(1024, 0);
    impulse[100] = 32767;
    Worst impulseWorst;
    check<1024, 8>(impulse.data(), impulseWorst);
    BOOST_TEST(impulseWorst.kurtosis <= 0.51);
    BOOST_TEST(impulseWorst.skewness <= 0.51);

    // FracBits 0: integer outputs.
    static const int16_t small[4] = {1, 2, 3, 10};
    const tinymind::QTimeStats<4, 0> smallStats = {};
    smallStats.forward(small, got);
    BOOST_TEST(got.mean == 4);       // 4.0
    BOOST_TEST(got.peak_to_peak == 9);
    BOOST_TEST(got.peak == 6);       // |10 - 4|
    BOOST_TEST(got.zero_crossings == 1u);
}

namespace qfeatures_test
{
    // The narrow (32-bit products) and wide (64-bit products) sums of cubes
    // and fourth powers over one window, which must agree exactly.
    template<std::size_t N>
    bool productFormsAgree(const int16_t* x)
    {
        namespace d = tinymind::qfeatures_detail;
        const int64_t cubesNarrow = d::sumCubes<N, true>(x);
        const int64_t cubesWide = d::sumCubes<N, false>(x);
        const d::U128 fourthsNarrow = d::sumFourths<N, true>(x);
        const d::U128 fourthsWide = d::sumFourths<N, false>(x);
        return (cubesNarrow == cubesWide) && (fourthsNarrow.hi == fourthsWide.hi) && (fourthsNarrow.lo == fourthsWide.lo);
    }

    template<std::size_t N>
    int countProductFormMismatches(std::mt19937& rng, int trials)
    {
        std::vector<int16_t> x(N);
        int mismatches = 0;
        for (int t = 0; t < trials; ++t)
        {
            makeWindow(rng, t % 5, x.data(), N);
            mismatches += productFormsAgree<N>(x.data()) ? 0 : 1;
        }
        return mismatches;
    }

    // floor(sqrt(x)) is r exactly when r^2 <= x < (r + 1)^2.
    bool isFloorSqrt(uint64_t x, uint64_t r)
    {
        namespace d = tinymind::qfeatures_detail;
        d::U128 value;
        value.hi = 0;
        value.lo = x;
        const d::U128 below = d::multiply64(r, r);
        const d::U128 above = d::multiply64(r + 1u, r + 1u);
        return !d::less128(value, below) && d::less128(value, above);
    }
}

BOOST_AUTO_TEST_CASE(qfeatures_time_stats_product_forms_agree)
{
    using namespace qfeatures_test;
    // The rails: every square, cube and fourth power at its largest, and
    // -32768, whose square 2^30 is the one that fills the 15-bit split.
    std::vector<int16_t> rails(16384);
    for (std::size_t i = 0; i < rails.size(); ++i)
    {
        rails[i] = static_cast<int16_t>((i % 3 == 0) ? 32767 : -32768);
    }
    BOOST_TEST(productFormsAgree<16384>(rails.data()));
    std::fill(rails.begin(), rails.end(), static_cast<int16_t>(-32768));
    BOOST_TEST(productFormsAgree<16384>(rails.data()));
    BOOST_TEST(productFormsAgree<16383>(rails.data()));

    // Random windows, even and odd lengths (the narrow loops take samples
    // in pairs).
    std::mt19937 rng(21);
    BOOST_TEST(countProductFormMismatches<256>(rng, 500) == 0);
    BOOST_TEST(countProductFormMismatches<255>(rng, 500) == 0);
    BOOST_TEST(countProductFormMismatches<3>(rng, 2000) == 0);
    BOOST_TEST(countProductFormMismatches<2>(rng, 2000) == 0);
}

BOOST_AUTO_TEST_CASE(qfeatures_isqrt64_is_exact)
{
    using namespace qfeatures_test;
    namespace d = tinymind::qfeatures_detail;
    const uint64_t edges[] = {0u, 1u, 2u, 3u, 4u, 0xFFFFFFFFull, 0x100000000ull, 0x100000001ull,
                              0xFFFFFFFE00000001ull, 0xFFFFFFFE00000000ull, 0xFFFFFFFFFFFFFFFFull};
    for (std::size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); ++i)
    {
        BOOST_TEST(isFloorSqrt(edges[i], d::isqrt64(edges[i])));
    }
    // Squares and their neighbours across every bit length, and random
    // values of every bit length.
    std::mt19937_64 rng(22);
    int failures = 0;
    for (int bits = 1; bits <= 32; ++bits)
    {
        for (int k = 0; k < 200; ++k)
        {
            const uint64_t root = (rng() >> (64 - bits)) | (static_cast<uint64_t>(1) << (bits - 1));
            const uint64_t square = root * root;
            failures += isFloorSqrt(square, d::isqrt64(square)) ? 0 : 1;
            failures += isFloorSqrt(square - 1u, d::isqrt64(square - 1u)) ? 0 : 1;
            failures += isFloorSqrt(square + 1u, d::isqrt64(square + 1u)) ? 0 : 1;
        }
    }
    for (int bits = 1; bits <= 64; ++bits)
    {
        for (int k = 0; k < 200; ++k)
        {
            const uint64_t x = rng() >> (64 - bits);
            failures += isFloorSqrt(x, d::isqrt64(x)) ? 0 : 1;
        }
    }
    BOOST_TEST(failures == 0);
}

BOOST_AUTO_TEST_CASE(qfeatures_band_energies_match_double_reference)
{
    using namespace qfeatures_test;
    const std::size_t N = 256;
    const std::size_t B = 16;
    static Bands<N, B> f;
    std::mt19937 rng(21);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    tinymind::QSpectrumWorkspace<N> ws;
    int16_t x[N];
    int16_t out[B];
    double worstLoud = 0.0;           // bands within 10 dB of the loudest band
    std::vector<double> nextErrors;   // bands 10 to 20 dB below it
    double worstBroadband = 0.0;
    double worstCentroid = 0.0;
    int peakMismatches = 0;
    for (int trial = 0; trial < 400; ++trial)
    {
        makeFrame<N>(rng, trial % 4, -60.0 * uniform(rng), x);
        tinymind::QSpectralSummary summary;
        f.bands.forward(x, out, summary, ws);
        const std::vector<double> power = powerSpectrum<N>(x, f.window);
        double loudest = -1e300;
        std::vector<double> ref(B);
        for (std::size_t m = 0; m < B; ++m)
        {
            double e = 0.0;
            for (std::size_t j = 0; j < f.bandLength[m]; ++j)
            {
                e += power[f.bandStart[m] + j];
            }
            ref[m] = std::log(e);
            loudest = std::max(loudest, ref[m]);
        }
        for (std::size_t m = 0; m < B; ++m)
        {
            const double belowDb = (loudest - ref[m]) * 10.0 / std::log(10.0);
            const double error = std::fabs(out[m] / 256.0 - ref[m]);
            if (belowDb < 10.0)
            {
                worstLoud = std::max(worstLoud, error);
            }
            else if (belowDb < 20.0)
            {
                nextErrors.push_back(error);
            }
        }
        double total = 0.0;
        double moment = 0.0;
        std::size_t peakBin = 1;
        for (std::size_t k = 1; k <= N / 2 - 1; ++k)
        {
            total += power[k];
            moment += k * power[k];
            peakBin = (power[k] > power[peakBin]) ? k : peakBin;
        }
        worstBroadband = std::max(worstBroadband, std::fabs(summary.broadband / 256.0 - std::log(total)));
        worstCentroid = std::max(worstCentroid, std::fabs(summary.centroid / 256.0 - moment / total));
        // Bins within 1% of each other may swap under the int16 FFT's rounding.
        if (summary.peak_bin != peakBin && power[summary.peak_bin] < 0.99 * power[peakBin])
        {
            ++peakMismatches;
        }
    }
    // The same bounds as QLogMelSpectrogram's (qmel_tests.hpp): the int16
    // FFT's rounding grows relative to a band's energy as the band gets
    // quieter than the frame's loudest.
    std::sort(nextErrors.begin(), nextErrors.end());
    BOOST_TEST(nextErrors.size() > 100u);
    BOOST_TEST(worstLoud < 0.05);
    BOOST_TEST(nextErrors[static_cast<std::size_t>(0.99 * (nextErrors.size() - 1))] < 0.06);
    BOOST_TEST(worstBroadband < 0.02);
    BOOST_TEST(worstCentroid < 0.5);
    BOOST_TEST(peakMismatches == 0);
}

BOOST_AUTO_TEST_CASE(qfeatures_band_energies_silent_frame_and_tone)
{
    using namespace qfeatures_test;
    const std::size_t N = 64;
    const std::size_t B = 4;
    Bands<N, B> f;
    f.bands.log_floor = -2000;
    tinymind::QSpectrumWorkspace<N> ws;
    int16_t x[N] = {0};
    int16_t out[B];
    tinymind::QSpectralSummary summary;
    f.bands.forward(x, out, summary, ws);
    for (std::size_t m = 0; m < B; ++m)
    {
        BOOST_TEST(out[m] == -2000);
    }
    BOOST_TEST(summary.broadband == -2000);
    BOOST_TEST(summary.centroid == 0u);
    BOOST_TEST(summary.peak_bin == 1u);

    // A full-scale tone on bin 10: the peak bin and the centroid land on it,
    // and the band holding it carries nearly all the energy.
    for (std::size_t n = 0; n < N; ++n)
    {
        x[n] = static_cast<int16_t>(std::lround(32000.0 * std::cos(2.0 * kPi * 10.0 * n / N)));
    }
    f.bands.forward(x, out, summary, ws);
    BOOST_TEST(summary.peak_bin == 10u);
    BOOST_TEST(std::fabs(summary.centroid / 256.0 - 10.0) < 0.05);
    std::size_t band = 0;
    while (!(f.bandStart[band] <= 10 && 10 < f.bandStart[band] + f.bandLength[band]))
    {
        ++band;
    }
    BOOST_TEST(std::fabs(out[band] - summary.broadband) <= 2);
    // Hann-windowed tone of amplitude A: power A^2 N^2 / 16 at the bin and
    // A^2 N^2 / 64 at each neighbour, so ln(A^2 N^2 (1/16 + 2/64)).
    const double a = 32000.0 / 32768.0 * 32767.0 / 32768.0;
    BOOST_TEST(std::fabs(summary.broadband / 256.0 - std::log(a * a * N * N * (1.0 / 16 + 2.0 / 64))) < 0.01);
}

BOOST_AUTO_TEST_CASE(qfeatures_band_table_builders)
{
    // Log-spaced edges over bins 1..127, 16 bands: every band at least one
    // bin wide, strictly increasing, ending at 128.
    uint16_t edges[17];
    tinymind::buildQLogSpacedBandEdges(1, 128, 16, edges);
    static const uint16_t expected[17] = {1, 2, 3, 4, 5, 6, 7, 8, 11, 15, 21, 28, 38, 52, 70, 95, 128};
    for (std::size_t i = 0; i < 17; ++i)
    {
        BOOST_TEST(edges[i] == expected[i]);
    }

    uint16_t start[16];
    uint16_t length[16];
    tinymind::buildQBandsFromEdges(edges, 16, start, length);
    BOOST_TEST(start[0] == 1u);
    BOOST_TEST(length[0] == 1u);
    BOOST_TEST(start[15] == 95u);
    BOOST_TEST(length[15] == 33u);

    // Edges in Hz at 3,200 samples per second, 256-point FFT (12.5 Hz per
    // bin): a bin belongs to the band whose [low, high) holds its frequency.
    static const double hz[5] = {0.0, 25.0, 30.0, 1000.0, 5000.0};
    uint16_t hzEdges[5];
    tinymind::buildQBandEdgesFromHz(256, 3200.0, hz, 5, hzEdges);
    BOOST_TEST(hzEdges[0] == 0u);
    BOOST_TEST(hzEdges[1] == 2u);   // 25 Hz is bin 2 exactly
    BOOST_TEST(hzEdges[2] == 3u);   // 30 Hz: bin 2.4, so bins from 3
    BOOST_TEST(hzEdges[3] == 80u);
    BOOST_TEST(hzEdges[4] == 129u); // past Nyquist: limited to N / 2 + 1
}

BOOST_AUTO_TEST_CASE(qfeatures_impossible_band_tables_are_refused)
{
    const std::size_t bad[6][3] = {{1, 33, 0}, {0, 33, 4}, {3, 5, 4}, {5, 3, 1}, {1, 65536, 4}, {3, 6, 4}};
    for (const std::size_t (&b)[3] : bad)
    {
        std::vector<uint16_t> edges(5, 777u);
        BOOST_TEST(!tinymind::buildQLogSpacedBandEdges(b[0], b[1], b[2], edges.data()));
        for (const uint16_t e : edges)
        {
            BOOST_TEST(e == 777u);
        }
    }

    // As many bands as bins, and the largest table: one bin each.
    const std::size_t good[4][3] = {{3, 7, 4}, {1, 2, 1}, {1, 65535, 65534}, {60000, 65535, 5535}};
    for (const std::size_t (&g)[3] : good)
    {
        std::vector<uint16_t> edges(g[2] + 1u, 0u);
        BOOST_TEST(tinymind::buildQLogSpacedBandEdges(g[0], g[1], g[2], edges.data()));
        std::size_t wrong = 0;
        for (std::size_t j = 0; j <= g[2]; ++j)
        {
            wrong += (edges[j] == g[0] + j) ? 0u : 1u;
        }
        BOOST_TEST(wrong == 0u);
    }
    // Fewer bands, up to the last edge that fits.
    std::vector<uint16_t> wide(40001u, 0u);
    BOOST_TEST(tinymind::buildQLogSpacedBandEdges(20000, 65535, 40000, wide.data()));
    std::size_t disordered = 0;
    for (std::size_t j = 0; j < 40000u; ++j)
    {
        disordered += (wide[j] < wide[j + 1u]) ? 0u : 1u;
    }
    BOOST_TEST(disordered == 0u);
    BOOST_TEST(wide[0] == 20000u);
    BOOST_TEST(wide[40000] == 65535u);

    // Edges past both ends, and more bins than an edge can name. Two equal
    // edges are an empty band, not a decreasing one.
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double hz[5] = {-infinity, -1.0, 100.0, 100.0, infinity};
    uint16_t edges[5];
    BOOST_TEST(tinymind::buildQBandEdgesFromHz(64, 6400.0, hz, 5, edges));
    const uint16_t expected[5] = {0, 0, 1, 1, 33};
    BOOST_TEST(edges == expected, boost::test_tools::per_element());
    BOOST_TEST(tinymind::buildQBandEdgesFromHz(262144, 1.0, hz, 5, edges));
    BOOST_TEST(edges[2] == 65535u);
    BOOST_TEST(tinymind::buildQBandEdgesFromHz(64, std::numeric_limits<double>::denorm_min(), hz, 5, edges));
    BOOST_TEST(edges[2] == 33u);

    const auto refused = [&edges](const double sampleRate, const double* const f)
    {
        std::fill(edges, edges + 5, static_cast<uint16_t>(7));
        const bool built = tinymind::buildQBandEdgesFromHz(64, sampleRate, f, 5, edges);
        return !built && (std::count(edges, edges + 5, static_cast<uint16_t>(0)) == 5);
    };
    const double badRates[] = {0.0, -0.0, -6400.0, infinity, -infinity, nan};
    for (const double rate : badRates)
    {
        BOOST_TEST(refused(rate, hz), "sample rate " << rate);
    }
    for (std::size_t i = 0; i < 5; ++i)
    {
        double f[5] = {0.0, 100.0, 200.0, 300.0, 400.0};
        f[i] = nan;
        BOOST_TEST(refused(6400.0, f), "edge " << i);
        if (i > 0)
        {
            f[i] = 100.0 * static_cast<double>(i - 1) - 1e-9;
            BOOST_TEST(refused(6400.0, f), "edge " << i);
        }
    }
}

BOOST_AUTO_TEST_CASE(qfeatures_bands_stop_at_the_last_bin)
{
    const std::size_t N = 64;
    const std::size_t NumBands = 4;
    std::vector<int16_t> window(N, 32767);
    std::vector<int16_t> cosTable(N / 2);
    std::vector<int16_t> sinTable(N / 2);
    std::vector<int16_t> frame(N);
    tinymind::buildQFFTTwiddles(N, cosTable.data(), sinTable.data());
    std::mt19937 rng(12);
    for (std::size_t n = 0; n < N; ++n)
    {
        frame[n] = static_cast<int16_t>(static_cast<int32_t>(rng() % 65536u) - 32768);
    }
    const uint16_t startWide[NumBands] = {30, 33, 65535, 32};
    const uint16_t lengthWide[NumBands] = {200, 4, 65535, 1};
    const uint16_t startExact[NumBands] = {30, 0, 0, 32};
    const uint16_t lengthExact[NumBands] = {3, 0, 0, 1};
    typedef tinymind::QBandEnergies<N, NumBands> Bands;
    std::unique_ptr<tinymind::QSpectrumWorkspace<N> > workspace(new tinymind::QSpectrumWorkspace<N>);
    const uint16_t pastLast[3] = {33, 1000, 65535};
    for (const uint16_t last : pastLast)
    {
        const Bands wide = {window.data(), cosTable.data(), sinTable.data(), startWide, lengthWide, 1, last, -30000};
        const Bands exact = {window.data(), cosTable.data(), sinTable.data(), startExact, lengthExact, 1, 32, -30000};
        int16_t fromWide[NumBands];
        int16_t fromExact[NumBands];
        tinymind::QSpectralSummary summaryWide;
        tinymind::QSpectralSummary summaryExact;
        wide.forward(frame.data(), fromWide, summaryWide, *workspace);
        exact.forward(frame.data(), fromExact, summaryExact, *workspace);
        for (std::size_t m = 0; m < NumBands; ++m)
        {
            BOOST_TEST(fromWide[m] == fromExact[m], "band " << m);
        }
        BOOST_TEST(fromWide[1] == -30000);
        BOOST_TEST(summaryWide.broadband == summaryExact.broadband);
        BOOST_TEST(summaryWide.centroid == summaryExact.centroid);
        BOOST_TEST(summaryWide.peak_bin == summaryExact.peak_bin);

        // A summary range past the last bin is empty.
        const Bands none = {window.data(), cosTable.data(), sinTable.data(), startExact, lengthExact, 33, last, -30000};
        none.forward(frame.data(), fromExact, summaryExact, *workspace);
        BOOST_TEST(summaryExact.broadband == -30000);
        BOOST_TEST(summaryExact.centroid == 0u);
        BOOST_TEST(summaryExact.peak_bin == 33u);
    }
}
