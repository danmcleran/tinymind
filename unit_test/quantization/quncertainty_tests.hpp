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

// Tests for the uncertainty gate in cpp/quncertainty.hpp. Included by
// quantization_unit_test.cpp inside its test suite.

namespace quncertainty_test
{
    // The scores, from their definition.
    template<typename T>
    uint32_t referenceMargin(const std::vector<T>& v, int32_t scoreMax, std::size_t& predicted)
    {
        std::vector<int32_t> sorted(v.begin(), v.end());
        std::sort(sorted.begin(), sorted.end());
        predicted = static_cast<std::size_t>(std::max_element(v.begin(), v.end()) - v.begin());
        if (v.size() < 2)
        {
            return 0;
        }
        return static_cast<uint32_t>(scoreMax - (sorted[sorted.size() - 1] - sorted[sorted.size() - 2]));
    }

    // The k-th smallest score, k = ceil((n + 1) * (1 - alpha)), in exact
    // integer arithmetic; Bins when k > n.
    uint32_t referenceConformal(std::vector<uint32_t> scores, uint32_t alphaQ16, uint32_t bins)
    {
        std::sort(scores.begin(), scores.end());
        const uint64_t n = scores.size();
        const uint64_t keep = 65536u - alphaQ16;
        const uint64_t k = ((n + 1u) * keep + 65535u) / 65536u;
        if (k == 0u)
        {
            return 0u;
        }
        if (k > n)
        {
            return bins;
        }
        return std::min<uint32_t>(scores[static_cast<std::size_t>(k - 1u)], bins - 1u);
    }
}

BOOST_AUTO_TEST_CASE(quncertainty_margin_scores_match_their_definition)
{
    std::mt19937 rng(11u);
    for (int trial = 0; trial < 4000; ++trial)
    {
        const std::size_t n = static_cast<std::size_t>(trial % 12);
        // Few distinct values, so ties at the top are common.
        std::uniform_int_distribution<int> narrow(-3, 3);
        std::uniform_int_distribution<int> wide8(-128, 127);
        std::uniform_int_distribution<int> wide16(-32768, 32767);
        std::vector<int8_t> a(n);
        std::vector<int16_t> b(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            a[i] = static_cast<int8_t>((trial & 1) ? narrow(rng) : wide8(rng));
            b[i] = static_cast<int16_t>((trial & 1) ? narrow(rng) : wide16(rng));
        }
        std::size_t want = 0;
        std::size_t got = 99;
        if (n > 0)
        {
            BOOST_TEST(::tinymind::qMarginUncertainty(a.data(), n, &got) == quncertainty_test::referenceMargin(a, 255, want));
            BOOST_TEST(got == want);
            BOOST_TEST(::tinymind::qMarginUncertainty(b.data(), n, &got) == quncertainty_test::referenceMargin(b, 65535, want));
            BOOST_TEST(got == want);
            const int32_t top8 = *std::max_element(a.begin(), a.end());
            const int32_t top16 = *std::max_element(b.begin(), b.end());
            BOOST_TEST(static_cast<int32_t>(::tinymind::qMaxProbUncertainty(a.data(), n, &got)) == 127 - top8);
            BOOST_TEST(got == static_cast<std::size_t>(std::max_element(a.begin(), a.end()) - a.begin()));
            BOOST_TEST(static_cast<int32_t>(::tinymind::qMaxProbUncertainty(b.data(), n)) == 32767 - top16);
        }
        else
        {
            BOOST_TEST(::tinymind::qMarginUncertainty(a.data(), n, &got) == 0u);
            BOOST_TEST(got == 0u);
            BOOST_TEST(::tinymind::qMaxProbUncertainty(b.data(), n) == 0u);
        }
    }

    // The ends of the range.
    const int8_t certain[3] = {127, -128, -128};
    const int8_t tie[3] = {5, 5, -1};
    BOOST_TEST(::tinymind::qMarginUncertainty(certain, 3) == 0u);
    BOOST_TEST(::tinymind::qMarginUncertainty(tie, 3) == 255u);
    BOOST_TEST(::tinymind::qMaxProbUncertainty(certain, 3) == 0u);
    std::size_t first = 9;
    ::tinymind::qMarginUncertainty(tie, 3, &first);
    BOOST_TEST(first == 0u);
}

BOOST_AUTO_TEST_CASE(quncertainty_conformal_threshold_matches_its_definition)
{
    std::mt19937 rng(12u);
    const uint32_t alphas[] = {0u, 1u, 655u, 3277u, 6554u, 13107u, 32768u, 65535u, 65536u};
    for (int trial = 0; trial < 300; ++trial)
    {
        const std::size_t n = static_cast<std::size_t>(trial % 37);
        std::uniform_int_distribution<uint32_t> score(0u, (trial % 3 == 0) ? 300u : 40u);
        std::vector<uint32_t> scores(n);
        ::tinymind::QScoreHistogram<256> h;
        ::tinymind::QScoreHistogram<16, uint8_t> small;
        std::vector<uint32_t> clipped(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            scores[i] = score(rng);
            h.add(scores[i]);
            small.add(scores[i]);
            clipped[i] = std::min<uint32_t>(scores[i], 15u);
        }
        BOOST_TEST(h.total == n);
        for (const uint32_t alpha : alphas)
        {
            BOOST_TEST(h.conformalThreshold(alpha) == quncertainty_test::referenceConformal(scores, alpha, 256u));
            BOOST_TEST(small.conformalThreshold(alpha) == quncertainty_test::referenceConformal(clipped, alpha, 16u));
        }
    }

    // A full bin drops further scores, and the total stays in step.
    ::tinymind::QScoreHistogram<4, uint8_t> full;
    for (int i = 0; i < 300; ++i)
    {
        full.add(2u);
    }
    full.add(0u);
    BOOST_TEST(full.counts[2] == 255u);
    BOOST_TEST(full.total == 256u);
    full.reset();
    BOOST_TEST(full.total == 0u);
    BOOST_TEST(full.conformalThreshold(6554u) == 4u);
}

BOOST_AUTO_TEST_CASE(quncertainty_conformal_threshold_bounds_clean_abstention)
{
    // Split conformal: over many draws of calibration and test sets from one
    // distribution, the mean fraction of test scores above the threshold is
    // at most alpha. Scores with many ties exercise the integer histogram.
    std::mt19937 rng(13u);
    std::binomial_distribution<uint32_t> score(60u, 0.3);
    const uint32_t alphas[] = {3277u, 6554u, 16384u};
    for (const uint32_t alpha : alphas)
    {
        double meanRate = 0.0;
        const int draws = 400;
        for (int d = 0; d < draws; ++d)
        {
            ::tinymind::QScoreHistogram<256> h;
            for (int i = 0; i < 199; ++i)
            {
                h.add(score(rng));
            }
            const uint32_t threshold = h.conformalThreshold(alpha);
            int above = 0;
            for (int i = 0; i < 500; ++i)
            {
                above += (score(rng) > threshold) ? 1 : 0;
            }
            meanRate += above / 500.0;
        }
        meanRate /= draws;
        BOOST_TEST(meanRate <= alpha / 65536.0 + 0.003);
        // With ties the rate falls below alpha, but not to nothing.
        BOOST_TEST(meanRate >= alpha / 65536.0 * 0.4);
    }
}

BOOST_AUTO_TEST_CASE(quncertainty_streaming_quantile_tracks_the_exceedance)
{
    // Uniform scores in [0, 199]: the 10% exceedance point is about 180.
    std::mt19937 rng(14u);
    std::uniform_int_distribution<uint32_t> before(0u, 199u);
    ::tinymind::QStreamingQuantile q;
    BOOST_TEST(q.init(100u, 6554u, 256u, 255u));
    for (int i = 0; i < 20000; ++i)
    {
        q.update(before(rng));
    }
    BOOST_TEST(q.threshold() >= 172u);
    BOOST_TEST(q.threshold() <= 188u);
    int above = 0;
    for (int i = 0; i < 20000; ++i)
    {
        const uint32_t s = before(rng);
        above += (s > q.threshold()) ? 1 : 0;
        q.update(s);
    }
    BOOST_TEST(std::fabs(above / 20000.0 - 0.1) < 0.02);

    // The scores shift down by 100: the estimate follows to about 80.
    std::uniform_int_distribution<uint32_t> after(0u, 99u);
    for (int i = 0; i < 20000; ++i)
    {
        q.update(after(rng));
    }
    BOOST_TEST(q.threshold() >= 82u);
    BOOST_TEST(q.threshold() <= 95u);

    // Small rates and small steps. The step down was rounded to 1 / 256 of a
    // score, which gave 0 for the first two: the threshold rose in a noisy
    // spell and never came back.
    const uint32_t rates[4] = { 655u, 66u, 328u, 3277u };
    const uint32_t steps[4] = { 16u, 256u, 256u, 16u };
    for (std::size_t r = 0; r < 4; ++r)
    {
        ::tinymind::QStreamingQuantile slow;
        BOOST_TEST(slow.init(98u, rates[r], steps[r], 255u));
        BOOST_TEST(slow.down > 0);
        std::normal_distribution<double> calm(50.0, 15.0);
        std::normal_distribution<double> noisy(150.0, 30.0);
        const auto frames = [&](std::normal_distribution<double>& draw, const int n)
        {
            int exceeded = 0;
            for (int i = 0; i < n; ++i)
            {
                const double v = draw(rng);
                const uint32_t s = (v < 0.0) ? 0u : ((v > 255.0) ? 255u : static_cast<uint32_t>(v));
                exceeded += (s > slow.threshold()) ? 1 : 0;
                slow.update(s);
            }
            return static_cast<double>(exceeded) / n;
        };
        frames(noisy, 5000);
        frames(calm, 1500000);
        const double wanted = rates[r] / 65536.0;
        const double rate = frames(calm, 1000000);
        BOOST_TEST(rate > 0.9 * wanted);
        BOOST_TEST(rate < 1.15 * wanted);
    }

    // It stays in [0, maxScore].
    ::tinymind::QStreamingQuantile edge;
    BOOST_TEST(edge.init(255u, 0u, 65536u, 255u));
    edge.update(255u);
    edge.update(1000u);
    BOOST_TEST(edge.threshold() == 255u);
    BOOST_TEST(edge.init(0u, 65536u, 65536u, 255u));
    edge.update(0u);
    BOOST_TEST(edge.threshold() == 0u);

    // Arguments outside their ranges are refused and change nothing.
    ::tinymind::QStreamingQuantile bad;
    BOOST_TEST(bad.init(7u, 6554u, 256u, 255u));
    BOOST_TEST(!bad.init(256u, 6554u, 256u, 255u));
    BOOST_TEST(!bad.init(7u, 65537u, 256u, 255u));
    BOOST_TEST(!bad.init(7u, 6554u, 0u, 255u));
    BOOST_TEST(!bad.init(7u, 6554u, 65537u, 255u));
    BOOST_TEST(!bad.init(7u, 6554u, 256u, 65536u));
    BOOST_TEST(bad.threshold() == 7u);
}

BOOST_AUTO_TEST_CASE(quncertainty_gate_abstains_above_its_threshold_and_averages_the_rate)
{
    ::tinymind::QAbstentionGate g;
    BOOST_TEST(g.init(100u, 4u));
    BOOST_TEST(!g.abstain(100u));
    BOOST_TEST(g.abstain(101u));

    // A long run of one decision takes the average all the way.
    for (int i = 0; i < 400; ++i)
    {
        g.abstain(200u);
    }
    BOOST_TEST(g.rateQ16 == 65536u);
    for (int i = 0; i < 400; ++i)
    {
        g.abstain(0u);
    }
    BOOST_TEST(g.rateQ16 == 0u);

    // A Bernoulli stream: the average settles near the abstention rate and
    // follows the exact moving average to within its rounding.
    std::mt19937 rng(15u);
    std::uniform_int_distribution<uint32_t> score(0u, 255u);
    ::tinymind::QAbstentionGate slow;
    BOOST_TEST(slow.init(229u, 6u));
    double exact = 0.0;
    double worst = 0.0;
    for (int i = 0; i < 5000; ++i)
    {
        const bool out = slow.abstain(score(rng));
        exact += ((out ? 1.0 : 0.0) - exact) / 64.0;
        worst = std::max(worst, std::fabs(slow.rateQ16 / 65536.0 - exact));
    }
    BOOST_TEST(worst < 64.0 / 65536.0);

    BOOST_TEST(!slow.init(5u, 17u));
    BOOST_TEST(!slow.init(5u, 6u, 65537u));
    BOOST_TEST(slow.threshold == 229u);
    BOOST_TEST(slow.init(5u, 0u, 65536u));
    BOOST_TEST(!slow.abstain(5u));
    BOOST_TEST(slow.rateQ16 == 0u);
}

namespace quncertainty_test
{
    // Jensen-Shannon divergence in bits, in double, of two stored softmax
    // outputs read as in qJensenShannonQ16.
    template<typename T>
    double referenceJensenShannon(const std::vector<T>& p, const std::vector<T>& q, int32_t zeroPoint)
    {
        const std::size_t n = p.size();
        std::vector<double> a(n), b(n);
        double sa = 0.0, sb = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            a[i] = std::max(0, static_cast<int32_t>(p[i]) - zeroPoint);
            b[i] = std::max(0, static_cast<int32_t>(q[i]) - zeroPoint);
            sa += a[i];
            sb += b[i];
        }
        if ((sa == 0.0) || (sb == 0.0))
        {
            return 0.0;
        }
        double jsd = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const double x = a[i] / sa;
            const double y = b[i] / sb;
            const double m = 0.5 * (x + y);
            if (x > 0.0)
            {
                jsd += 0.5 * x * std::log2(x / m);
            }
            if (y > 0.0)
            {
                jsd += 0.5 * y * std::log2(y / m);
            }
        }
        return jsd;
    }

    template<typename T>
    double referenceCosineDrift(const std::vector<T>& a, const std::vector<T>& b, int32_t zeroPoint)
    {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            const double x = static_cast<double>(a[i]) - zeroPoint;
            const double y = static_cast<double>(b[i]) - zeroPoint;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        if ((na == 0.0) || (nb == 0.0))
        {
            return (na == nb) ? 0.0 : 0.5;
        }
        return 0.5 * (1.0 - dot / std::sqrt(na * nb));
    }

    // A random softmax-like output: a few classes hold most of the mass.
    template<typename T>
    std::vector<T> randomDistribution(std::mt19937& rng, std::size_t n, int32_t zeroPoint, int32_t span)
    {
        std::vector<double> w(n);
        std::exponential_distribution<double> e(1.0);
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            w[i] = std::pow(e(rng), 3.0);
            sum += w[i];
        }
        std::vector<T> out(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const int32_t v = static_cast<int32_t>(std::lround(w[i] / sum * span)) + zeroPoint;
            out[i] = static_cast<T>(std::min<int32_t>(v, span - 1 + zeroPoint));
        }
        return out;
    }

    // The tracker's features from their definition: a full history in a
    // deque, lags 1, 2 and 4 weighted 4, 2 and 1 over the lags present.
    template<std::size_t Classes, std::size_t Features, typename T>
    struct ReferenceTracker
    {
        struct Frame
        {
            std::vector<T> p;
            std::vector<T> f;
            std::size_t predicted;
        };
        std::deque<Frame> history;
        int32_t pz;
        int32_t fz;

        std::array<uint32_t, 4> observe(const std::vector<T>& p, const std::vector<T>& f, int64_t confidence = -1)
        {
            const std::size_t predicted = static_cast<std::size_t>(std::max_element(p.begin(), p.end()) - p.begin());
            int64_t total = 0;
            for (std::size_t i = 0; i < Classes; ++i)
            {
                total += std::max<int32_t>(0, static_cast<int32_t>(p[i]) - pz);
            }
            const int64_t best = std::max<int32_t>(0, static_cast<int32_t>(p[predicted]) - pz);
            std::array<uint32_t, 4> s;
            s[3] = (total == 0) ? 65536u : static_cast<uint32_t>(((total - best) * 65536 + total / 2) / total);
            if (confidence >= 0)
            {
                s[3] = static_cast<uint32_t>(std::min<int64_t>(confidence, 65536));
            }

            const std::size_t lags[3] = {1, 2, 4};
            const uint64_t weights[3] = {4, 2, 1};
            uint64_t dis = 0, drift = 0, flips = 0, wsum = 0;
            std::vector<uint32_t> scratch(3 * Classes);
            for (std::size_t l = 0; l < 3; ++l)
            {
                if (lags[l] > history.size())
                {
                    break;
                }
                const Frame& back = history[history.size() - lags[l]];
                wsum += weights[l];
                dis += weights[l] * ::tinymind::qJensenShannonQ16(p.data(), back.p.data(), Classes, pz, scratch.data());
                if (Features != 0)
                {
                    drift += weights[l] * ::tinymind::qCosineDriftQ16(f.data(), back.f.data(), Features, fz);
                }
                flips += (back.predicted != predicted) ? weights[l] * 65536u : 0u;
            }
            s[0] = wsum ? static_cast<uint32_t>((dis + wsum / 2) / wsum) : 0u;
            s[1] = wsum ? static_cast<uint32_t>((drift + wsum / 2) / wsum) : 0u;
            s[2] = wsum ? static_cast<uint32_t>((flips + wsum / 2) / wsum) : 0u;
            Frame frame = {p, f, predicted};
            history.push_back(frame);
            if (history.size() > 4)
            {
                history.pop_front();
            }
            return s;
        }
    };
}

BOOST_AUTO_TEST_CASE(quncertainty_log2_and_sigmoid_are_within_their_error_bounds)
{
    BOOST_TEST(::tinymind::qLog2Q16(0u) == 0u);
    BOOST_TEST(::tinymind::qLog2Q16(1u) == 0u);
    for (uint32_t e = 0; e < 64u; ++e)
    {
        BOOST_TEST(::tinymind::qLog2Q16(static_cast<uint64_t>(1) << e) == (e << 16));
    }
    double worst = 0.0;
    std::mt19937_64 rng(11u);
    for (int i = 0; i < 200000; ++i)
    {
        const uint64_t x = (i < 100000) ? static_cast<uint64_t>(i + 1) : (rng() >> (rng() % 63u));
        if (x == 0u)
        {
            continue;
        }
        worst = std::max(worst, std::fabs(::tinymind::qLog2Q16(x) / 65536.0 - std::log2(static_cast<double>(x))));
    }
    // The largest errors there are, 3.49 in Q16 below 4000000 and 3.51 of all x.
    const uint64_t farthest[] = { 1089415u, 9581381818951663615u };
    for (const uint64_t x : farthest)
    {
        const double error = std::fabs(::tinymind::qLog2Q16(x) - 65536.0 * std::log2(static_cast<double>(x)));
        BOOST_TEST(error > 3.48);
        worst = std::max(worst, error / 65536.0);
    }
    BOOST_TEST(worst < 6e-5);

    BOOST_TEST(::tinymind::qSigmoidQ16(0) == 32768u);
    worst = 0.0;
    for (int32_t z = -50000; z <= 50000; ++z)
    {
        const uint32_t s = ::tinymind::qSigmoidQ16(z);
        BOOST_TEST_REQUIRE(s + ::tinymind::qSigmoidQ16(-z) == 65536u);
        worst = std::max(worst, std::fabs(s / 65536.0 - 1.0 / (1.0 + std::exp(-z / 4096.0))));
    }
    BOOST_TEST(worst < 8e-4);
    BOOST_TEST(::tinymind::qSigmoidQ16(0x7FFFFFFF) == 65514u);
    BOOST_TEST(::tinymind::qSigmoidQ16(-0x7FFFFFFF) == 22u);
}

BOOST_AUTO_TEST_CASE(quncertainty_jensen_shannon_matches_its_definition)
{
    std::mt19937 rng(12u);
    uint32_t scratch[3 * 40];
    double worst8 = 0.0, worst16 = 0.0;
    for (int trial = 0; trial < 3000; ++trial)
    {
        const std::size_t n = 2u + static_cast<std::size_t>(rng() % 39u);
        const std::vector<int8_t> p = quncertainty_test::randomDistribution<int8_t>(rng, n, -128, 256);
        const std::vector<int8_t> q = (trial % 5 == 0) ? p : quncertainty_test::randomDistribution<int8_t>(rng, n, -128, 256);
        const uint32_t pq = ::tinymind::qJensenShannonQ16(p.data(), q.data(), n, -128, scratch);
        const uint32_t qp = ::tinymind::qJensenShannonQ16(q.data(), p.data(), n, -128, scratch);
        BOOST_TEST_REQUIRE(pq == qp);
        if (trial % 5 == 0)
        {
            BOOST_TEST_REQUIRE(pq == 0u);
        }
        worst8 = std::max(worst8, std::fabs(pq / 65536.0 - quncertainty_test::referenceJensenShannon(p, q, -128)));

        const std::vector<int16_t> p16 = quncertainty_test::randomDistribution<int16_t>(rng, n, 0, 32768);
        const std::vector<int16_t> q16 = quncertainty_test::randomDistribution<int16_t>(rng, n, 0, 32768);
        const uint32_t s16 = ::tinymind::qJensenShannonQ16(p16.data(), q16.data(), n, 0, scratch);
        worst16 = std::max(worst16, std::fabs(s16 / 65536.0 - quncertainty_test::referenceJensenShannon(p16, q16, 0)));
    }
    BOOST_TEST(worst8 < 3e-4);
    BOOST_TEST(worst16 < 3e-4);

    // No class in common: one bit. No mass at all: 0.
    const int8_t a[4] = {127, -128, -128, -128};
    const int8_t b[4] = {-128, 127, -128, -128};
    const int8_t c[4] = {0, 0, -128, -128};
    const int8_t none[4] = {-128, -128, -128, -128};
    BOOST_TEST(::tinymind::qJensenShannonQ16(a, b, 4, -128, scratch) == 65536u);
    // Half the mass moved: H((3/4, 1/4)) - (0 + 1) / 2 bits.
    const double half = (-0.75 * std::log2(0.75) - 0.25 * std::log2(0.25) - 0.5) * 65536.0;
    BOOST_TEST(std::fabs(::tinymind::qJensenShannonQ16(a, c, 4, -128, scratch) - half) <= 4.0);
    BOOST_TEST(::tinymind::qJensenShannonQ16(a, none, 4, -128, scratch) == 0u);
}

BOOST_AUTO_TEST_CASE(quncertainty_cosine_drift_matches_its_definition)
{
    std::mt19937 rng(13u);
    double worst = 0.0;
    for (int trial = 0; trial < 3000; ++trial)
    {
        const std::size_t n = 1u + static_cast<std::size_t>(rng() % 64u);
        std::vector<int8_t> a(n), b(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            a[i] = static_cast<int8_t>(static_cast<int32_t>(rng() % 256u) - 128);
            b[i] = (trial % 3 == 0) ? static_cast<int8_t>(std::max(-128, std::min(127, a[i] + static_cast<int32_t>(rng() % 9u) - 4)))
                                    : static_cast<int8_t>(static_cast<int32_t>(rng() % 256u) - 128);
        }
        const int32_t zero = static_cast<int32_t>(rng() % 21u) - 10;
        const uint32_t d = ::tinymind::qCosineDriftQ16(a.data(), b.data(), n, zero);
        BOOST_TEST_REQUIRE(d <= 65536u);
        worst = std::max(worst, std::fabs(d / 65536.0 - quncertainty_test::referenceCosineDrift(a, b, zero)));
    }
    BOOST_TEST(worst < 2e-5);

    // Long int16 vectors take the path that scales the norms down.
    std::vector<int16_t> big(4096), turned(4096);
    for (std::size_t i = 0; i < big.size(); ++i)
    {
        big[i] = static_cast<int16_t>(30000 - static_cast<int32_t>(rng() % 2000u));
        turned[i] = static_cast<int16_t>((i % 2u) ? big[i] : -big[i]);
    }
    const double expected = quncertainty_test::referenceCosineDrift(big, turned, 0);
    BOOST_TEST(std::fabs(::tinymind::qCosineDriftQ16(big.data(), turned.data(), big.size(), 0) / 65536.0 - expected) < 1e-4);
    BOOST_TEST(::tinymind::qCosineDriftQ16(big.data(), big.data(), big.size(), 0) == 0u);

    const int8_t x[3] = {10, 0, 0};
    const int8_t y[3] = {0, 10, 0};
    const int8_t z[3] = {-10, 0, 0};
    const int8_t zero3[3] = {0, 0, 0};
    BOOST_TEST(::tinymind::qCosineDriftQ16(x, x, 3, 0) == 0u);
    BOOST_TEST(::tinymind::qCosineDriftQ16(x, y, 3, 0) == 32768u);
    BOOST_TEST(::tinymind::qCosineDriftQ16(x, z, 3, 0) == 65536u);
    BOOST_TEST(::tinymind::qCosineDriftQ16(x, zero3, 3, 0) == 32768u);
    BOOST_TEST(::tinymind::qCosineDriftQ16(zero3, zero3, 3, 0) == 0u);
}

BOOST_AUTO_TEST_CASE(quncertainty_temporal_tracker_matches_its_definition)
{
    const std::size_t C = 6;
    const std::size_t F = 5;
    std::mt19937 rng(14u);
    ::tinymind::QTemporalUncertainty<C, F> tracker;
    tracker.init(-128, 3);
    const int32_t weights[4] = {3 * 4096, -2 * 4096 + 17, 5 * 4096, 4096 / 3};
    tracker.setCombiner(weights, -6000);
    quncertainty_test::ReferenceTracker<C, F, int8_t> reference;
    reference.pz = -128;
    reference.fz = 3;

    std::vector<int8_t> f(F);
    for (int frame = 0; frame < 400; ++frame)
    {
        if (frame == 150)
        {
            tracker.reset();
            reference.history.clear();
        }
        // Runs of the same distribution, so lags agree as well as differ.
        static std::vector<int8_t> p;
        if ((frame % 3 == 0) || p.empty())
        {
            p = quncertainty_test::randomDistribution<int8_t>(rng, C, -128, 256);
        }
        for (std::size_t i = 0; i < F; ++i)
        {
            f[i] = static_cast<int8_t>(static_cast<int32_t>(rng() % 256u) - 128);
        }
        std::size_t predicted = 99;
        // Every third frame passes its own confidence, some above 65536.
        const int64_t confidence = (frame % 3 == 1) ? static_cast<int64_t>(rng() % 70000u) : -1;
        const ::tinymind::QTemporalUncertainty<C, F>::Scores s =
            (confidence >= 0) ? tracker.observe(p.data(), f.data(), &predicted, static_cast<uint32_t>(confidence))
                              : tracker.observe(p.data(), f.data(), &predicted);
        const std::array<uint32_t, 4> r = reference.observe(p, f, confidence);
        BOOST_TEST_REQUIRE(predicted == reference.history.back().predicted);
        BOOST_TEST_REQUIRE(s.disagreement == r[0]);
        BOOST_TEST_REQUIRE(s.drift == r[1]);
        BOOST_TEST_REQUIRE(s.flips == r[2]);
        BOOST_TEST_REQUIRE(s.confidence == r[3]);
        if ((frame == 0) || (frame == 150))
        {
            BOOST_TEST_REQUIRE((s.disagreement == 0u && s.drift == 0u && s.flips == 0u));
        }

        // The combiner: round(sum / 65536) half away from zero, plus the bias,
        // then round(255 * sigmoid) against the double logistic.
        const int64_t sum = static_cast<int64_t>(weights[0]) * s.disagreement + static_cast<int64_t>(weights[1]) * s.drift +
                            static_cast<int64_t>(weights[2]) * s.flips + static_cast<int64_t>(weights[3]) * s.confidence;
        const int64_t z = ((sum >= 0) ? ((sum + 32768) >> 16) : -((-sum + 32768) >> 16)) - 6000;
        BOOST_TEST_REQUIRE(tracker.logitQ12(s) == z);
        const double expected = 255.0 / (1.0 + std::exp(-static_cast<double>(z) / 4096.0));
        BOOST_TEST_REQUIRE(std::fabs(tracker.score(s) - expected) <= 0.75);
    }
}

BOOST_AUTO_TEST_CASE(quncertainty_temporal_scores_rise_on_an_unstable_stream)
{
    // The same confident frames, held steady or switching class every frame.
    const int8_t catA[3] = {100, -100, -128};
    const int8_t catB[3] = {-100, 100, -128};
    const int8_t feat[2] = {40, 5};
    const int8_t other[2] = {5, 40};
    ::tinymind::QTemporalUncertainty<3, 2> steady;
    ::tinymind::QTemporalUncertainty<3, 2> unstable;
    steady.init(-128, 0);
    unstable.init(-128, 0);
    uint32_t steadySum = 0, unstableSum = 0;
    for (int frame = 0; frame < 20; ++frame)
    {
        steadySum += steady.update(catA, feat);
        unstableSum += unstable.update((frame % 2) ? catB : catA, (frame % 2) ? other : feat);
    }
    BOOST_TEST(unstableSum > 4u * steadySum);

    // Without features the drift is 0 and the rest still counts.
    ::tinymind::QTemporalUncertainty<3> plain;
    plain.init(-128, 0);
    plain.update(catA, 0);
    const ::tinymind::QTemporalUncertainty<3>::Scores s = plain.observe(catB, 0);
    BOOST_TEST(s.drift == 0u);
    BOOST_TEST(s.flips == 65536u);
    // (0.89, 0.11) against (0.11, 0.89): about half a bit.
    BOOST_TEST(s.disagreement > 30000u);
}
