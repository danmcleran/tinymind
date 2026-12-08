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
