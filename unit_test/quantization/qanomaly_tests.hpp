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

// Tests for cpp/qanomaly.hpp. Included by quantization_unit_test.cpp inside its
// test suite, after <algorithm>, <cmath>, <random> and <vector>.

namespace qanomaly_test
{
    const std::size_t F = 6;
    const std::size_t K = 3;

    // Three well-separated clusters with different spreads.
    const double kCentre[K][F] = {
        {-60.0, -40.0, 10.0, 0.0, 30.0, -20.0},
        {40.0, 50.0, -30.0, 20.0, -10.0, 60.0},
        {0.0, 0.0, 70.0, -70.0, 0.0, 0.0}};
    const double kSpread[K] = {3.0, 6.0, 10.0};

    void sample(std::mt19937& rng, std::size_t cluster, double shift, int8_t* x)
    {
        std::normal_distribution<double> gauss(0.0, 1.0);
        for (std::size_t f = 0; f < F; ++f)
        {
            const double v = kCentre[cluster][f] + shift + kSpread[cluster] * gauss(rng);
            x[f] = static_cast<int8_t>(std::max(-128.0, std::min(127.0, std::round(v))));
        }
    }

    // Probability that a random anomalous sample outscores a random normal one.
    double auc(const std::vector<int32_t>& normal, const std::vector<int32_t>& anomalous)
    {
        double wins = 0.0;
        for (std::size_t i = 0; i < anomalous.size(); ++i)
        {
            for (std::size_t j = 0; j < normal.size(); ++j)
            {
                wins += (anomalous[i] > normal[j]) ? 1.0 : ((anomalous[i] == normal[j]) ? 0.5 : 0.0);
            }
        }
        return wins / (static_cast<double>(anomalous.size()) * normal.size());
    }
}

BOOST_AUTO_TEST_CASE(qanomaly_kmeans_score_is_normalized_nearest_distance)
{
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> value(-128, 127);
    std::uniform_int_distribution<uint32_t> radius(1, 5000);
    int8_t centroids[4 * 5];
    uint32_t inv[4];
    for (std::size_t i = 0; i < 20; ++i)
    {
        centroids[i] = static_cast<int8_t>(value(rng));
    }
    for (int trial = 0; trial < 500; ++trial)
    {
        uint32_t r2[4];
        for (std::size_t k = 0; k < 4; ++k)
        {
            r2[k] = radius(rng);
            inv[k] = static_cast<uint32_t>((static_cast<uint64_t>(1) << 32) / r2[k]);
        }
        inv[trial % 4] = (trial % 7 == 0) ? 0u : inv[trial % 4]; // sometimes a cluster is unused
        const tinymind::QKMeansAnomaly<5, 4> model = {centroids, inv, nullptr};
        int8_t x[5];
        for (std::size_t f = 0; f < 5; ++f)
        {
            x[f] = static_cast<int8_t>(value(rng));
        }
        uint64_t want = UINT64_MAX;
        for (std::size_t k = 0; k < 4; ++k)
        {
            if (inv[k] == 0u)
            {
                continue;
            }
            uint64_t d2 = 0;
            for (std::size_t f = 0; f < 5; ++f)
            {
                const int64_t d = static_cast<int64_t>(x[f]) - centroids[k * 5 + f];
                d2 += static_cast<uint64_t>(d * d);
            }
            want = std::min(want, (d2 * inv[k]) >> 24);
            // Within an LSB of the real ratio in Q8.
            BOOST_TEST(std::fabs(static_cast<double>((d2 * inv[k]) >> 24) - 256.0 * d2 / r2[k]) <= 1.0 + 256.0 * d2 / r2[k] * 1e-6);
        }
        BOOST_TEST(model.score(x) == static_cast<int32_t>(std::min<uint64_t>(want, INT32_MAX)));
    }

    const uint32_t none[4] = {0, 0, 0, 0};
    const tinymind::QKMeansAnomaly<5, 4> empty = {centroids, none, nullptr};
    const int8_t zero[5] = {0, 0, 0, 0, 0};
    BOOST_TEST(empty.score(zero) == INT32_MAX);
}

BOOST_AUTO_TEST_CASE(qanomaly_kmeans_trainer_learns_clusters_and_radii)
{
    using namespace qanomaly_test;
    tinymind::QKMeansAnomalyTrainer<F, K> trainer;
    std::mt19937 rng(2);
    int8_t x[F];
    // Seed one centroid from each cluster, then stream mixed samples.
    for (std::size_t k = 0; k < K; ++k)
    {
        sample(rng, k, 0.0, x);
        trainer.learn(x);
    }
    BOOST_TEST(trainer.seededClusters() == K);
    for (int i = 0; i < 3000; ++i)
    {
        sample(rng, static_cast<std::size_t>(i % 3), 0.0, x);
        trainer.learn(x);
    }
    for (int i = 0; i < 1500; ++i)
    {
        sample(rng, static_cast<std::size_t>(i % 3), 0.0, x);
        trainer.calibrate(x);
    }

    for (std::size_t k = 0; k < K; ++k)
    {
        // Centroid k was seeded from cluster k; within 1.5 LSB of its centre.
        for (std::size_t f = 0; f < F; ++f)
        {
            BOOST_TEST(std::fabs(trainer.centroid(k)[f] - kCentre[k][f]) <= 1.5, "cluster " << k << " feature " << f);
        }
        BOOST_TEST(trainer.calibrationCount(k) == 500u);
    }

    // Normal samples score about 256 (one mean squared radius) whichever
    // cluster they belong to; the normalization is what makes that true for
    // clusters whose spreads differ by more than 3x.
    const tinymind::QKMeansAnomaly<F, K> model = trainer.model();
    for (std::size_t k = 0; k < K; ++k)
    {
        double mean = 0.0;
        for (int i = 0; i < 400; ++i)
        {
            sample(rng, k, 0.0, x);
            mean += model.score(x);
        }
        mean /= 400.0;
        BOOST_TEST(mean > 200.0, "cluster " << k << " mean score " << mean);
        BOOST_TEST(mean < 320.0, "cluster " << k << " mean score " << mean);
    }

    // Samples shifted off every cluster are separated from normal ones.
    std::vector<int32_t> normal;
    std::vector<int32_t> shifted;
    for (int i = 0; i < 300; ++i)
    {
        sample(rng, static_cast<std::size_t>(i % 3), 0.0, x);
        normal.push_back(model.score(x));
        sample(rng, static_cast<std::size_t>(i % 3), 2.5 * kSpread[i % 3], x);
        shifted.push_back(model.score(x));
    }
    BOOST_TEST(auc(normal, shifted) > 0.97);
}

BOOST_AUTO_TEST_CASE(qanomaly_kmeans_trainer_edge_cases)
{
    using namespace qanomaly_test;
    // Fewer samples than clusters: only the seeded clusters score.
    tinymind::QKMeansAnomalyTrainer<F, K> sparse;
    const int8_t a[F] = {10, 10, 10, 10, 10, 10};
    const int8_t b[F] = {12, 10, 10, 10, 10, 10};
    sparse.learn(a);
    BOOST_TEST(sparse.seededClusters() == 1u);
    sparse.calibrate(a);
    sparse.calibrate(b);
    const tinymind::QKMeansAnomaly<F, K> model = sparse.model();
    // r^2 = ceil((0 + 4) / 2) = 2, so b scores 4 / 2 in Q8.
    BOOST_TEST(model.score(b) == 512);
    BOOST_TEST(model.score(a) == 0);

    // learn() after calibration has started is ignored: the model is frozen.
    sparse.learn(b);
    BOOST_TEST(sparse.seededClusters() == 1u);

    // Nothing learned: score is INT32_MAX, and calibrate() does nothing.
    tinymind::QKMeansAnomalyTrainer<F, K> none;
    none.calibrate(a);
    BOOST_TEST(none.model().score(a) == INT32_MAX);

    // A capped count turns the centroid into a moving average that follows a
    // step change; an uncapped one moves only by 1/n.
    tinymind::QKMeansAnomalyTrainer<1, 1> capped;
    tinymind::QKMeansAnomalyTrainer<1, 1> uncapped;
    capped.setMaximumCount(16);
    const int8_t low[1] = {0};
    const int8_t high[1] = {100};
    for (int i = 0; i < 1000; ++i)
    {
        capped.learn(low);
        uncapped.learn(low);
    }
    for (int i = 0; i < 200; ++i)
    {
        capped.learn(high);
        uncapped.learn(high);
    }
    capped.calibrate(high);
    uncapped.calibrate(high);
    BOOST_TEST(capped.centroid(0)[0] >= 99);
    BOOST_TEST(uncapped.centroid(0)[0] <= 20); // 100 * 200 / 1200 = 16.7
}

// Steps smaller than the centroid's own resolution add up. With a cap of 4,096
// the centroid used to stop 8 units short of a new level, and with 16,384 it
// did not move.
BOOST_AUTO_TEST_CASE(qanomaly_kmeans_centroid_follows_slow_drift)
{
    std::mt19937 rng(21u);
    const uint16_t caps[4] = { 16u, 1024u, 16384u, 65535u };
    for (std::size_t c = 0; c < 4; ++c)
    {
        for (int level = 3; level >= -3; level -= 6)
        {
            tinymind::QKMeansAnomalyTrainer<1, 1> trainer;
            trainer.setMaximumCount(caps[c]);
            const int8_t zero[1] = { 0 };
            for (uint32_t i = 0; i < caps[c]; ++i)
            {
                trainer.learn(zero);
            }
            for (uint32_t i = 0; i < 8u * caps[c]; ++i)
            {
                const int8_t x[1] = { static_cast<int8_t>(level + static_cast<int>(rng() % 3u) - 1) };
                trainer.learn(x);
            }
            trainer.calibrate(zero);
            BOOST_TEST(static_cast<int>(trainer.centroid(0)[0]) == level);
        }
    }

    // A cap lowered while learning takes effect at once.
    tinymind::QKMeansAnomalyTrainer<1, 1> lowered;
    const int8_t low[1] = { 0 };
    const int8_t high[1] = { 100 };
    for (int i = 0; i < 1000; ++i)
    {
        lowered.learn(low);
    }
    lowered.setMaximumCount(16);
    for (int i = 0; i < 200; ++i)
    {
        lowered.learn(high);
    }
    lowered.calibrate(high);
    BOOST_TEST(static_cast<int>(lowered.centroid(0)[0]) == 100);
}

// The sums behind the feature weights and the radii stop growing at
// MaximumSamples. By default that is where they could overflow, which no test
// can reach, so this one lowers it.
BOOST_AUTO_TEST_CASE(qanomaly_kmeans_trainer_stops_measuring_at_its_limit)
{
    typedef tinymind::QKMeansAnomalyTrainer<2, 1, 100> Limited;
    const uint32_t safe32 = tinymind::qanomaly_detail::SafeSampleCount<32>::value;
    BOOST_TEST(safe32 == 134217727u);

    Limited limited;
    tinymind::QKMeansAnomalyTrainer<2, 1> unlimited;
    // Feature 0 swings for the first 100 measured samples, feature 1 after.
    for (int i = 0; i < 108 + 1000; ++i)
    {
        const int8_t swing = static_cast<int8_t>((i % 2 == 0) ? 40 : -40);
        const int8_t steady = static_cast<int8_t>((i % 2 == 0) ? 2 : -2);
        const int8_t x[2] = {(i < 108) ? swing : steady, (i < 108) ? steady : swing};
        limited.learn(x);
        unlimited.learn(x);
    }
    BOOST_TEST(limited.learnCount(0) == 1108u);     // the centroid still learns

    const int8_t near[2] = {1, 0};
    const int8_t far[2] = {100, 100};
    for (int i = 0; i < 100; ++i)
    {
        limited.calibrate(near);
        unlimited.calibrate(near);
    }
    BOOST_TEST(limited.featureWeight(0) < limited.featureWeight(1));
    BOOST_TEST(unlimited.featureWeight(0) > unlimited.featureWeight(1));

    const int32_t before = limited.model().score(far);
    for (int i = 0; i < 50; ++i)
    {
        limited.calibrate(far);
        unlimited.calibrate(far);
    }
    BOOST_TEST(limited.calibrationCount(0) == 100u);
    BOOST_TEST(unlimited.calibrationCount(0) == 150u);
    BOOST_TEST(limited.model().score(far) == before);
    BOOST_TEST(unlimited.model().score(far) < before);
}

// Tables outside the ranges the builder keeps to. An offset past 2^30 took a
// 32-bit difference out of range, and a shift past 64 bits is undefined; on
// most hosts the score still came out right, so it takes the sanitizer build
// (make sanitize) to see the old code fail.
BOOST_AUTO_TEST_CASE(qanomaly_gaussian_tables_out_of_range)
{
    const int16_t whitening[1] = {-32768};
    const int32_t bias[1] = {5};
    const int8_t lowest[1] = {-128};
    const int32_t offsets[4] = {INT32_MIN, INT32_MAX, (1 << 22) - (1 << 27), (1 << 22) - (1 << 27) + 1};
    const uint64_t cap = static_cast<uint64_t>(1) << 54;
    const uint64_t inside = static_cast<uint64_t>((1 << 27) - 1) * ((1 << 27) - 1);
    const uint64_t squares[4] = {cap, cap, cap, inside};
    for (int i = 0; i < 4; ++i)
    {
        const uint8_t shifts[2] = {30, 255};
        const tinymind::QGaussianAnomaly<1, 1> m = {whitening, &offsets[i], &shifts[0], bias};
        BOOST_TEST(m.score(lowest) == static_cast<int32_t>((squares[i] + (1u << 29)) >> 30) + 5);
        const tinymind::QGaussianAnomaly<1, 1> far = {whitening, &offsets[i], &shifts[1], bias};
        BOOST_TEST(far.score(lowest) == 5);
    }
}

// A feature that keeps one int8 value while the trainer learns counts as
// varying by the rounding to int8, 1/12 LSB^2, and not as varying by nothing.
// Otherwise it got the largest weight, and one step in it raised an alarm.
BOOST_AUTO_TEST_CASE(qanomaly_kmeans_constant_feature_weight)
{
    // Feature 0 is constant; the others alternate by +-swing, so their
    // variance is swing^2 and the mean over the four is about 3/4 of it.
    const int swings[3] = {1, 2, 10};
    uint16_t weights[3];
    for (int s = 0; s < 3; ++s)
    {
        tinymind::QKMeansAnomalyTrainer<4, 1> trainer;
        for (int phase = 0; phase < 2; ++phase)
        {
            for (int i = 0; i < 2000; ++i)
            {
                const int8_t v = static_cast<int8_t>((i % 2 == 0) ? swings[s] : -swings[s]);
                const int8_t x[4] = {10, v, v, v};
                if (phase == 0)
                {
                    trainer.learn(x);
                }
                else
                {
                    trainer.calibrate(x);
                }
            }
        }
        weights[s] = trainer.featureWeight(0);
        const int8_t oneStep[4] = {11, static_cast<int8_t>(swings[s]), static_cast<int8_t>(swings[s]),
                                   static_cast<int8_t>(swings[s])};
        const int8_t fiveSteps[4] = {15, oneStep[1], oneStep[2], oneStep[3]};
        // A normal sample scores 256; one step in the constant feature adds
        // at most 12 / 3 of that, and five steps 25 times as much.
        const tinymind::QKMeansAnomaly<4, 1> model = trainer.model();
        BOOST_TEST(model.score(oneStep) <= 256 * 5 + 16, "swing " << swings[s] << " scores " << model.score(oneStep));
        BOOST_TEST(model.score(fiveSteps) > model.score(oneStep));
    }
    // 256 * (3 v + 1/12) / 4 / (1/12) for v = 1 and 4, and the cap for 100.
    BOOST_TEST(std::abs(weights[0] - 2368) <= 30);
    BOOST_TEST(std::abs(weights[1] - 9280) <= 100);
    BOOST_TEST(weights[2] == 65535u);

    // Nothing varies: every feature counts the same.
    tinymind::QKMeansAnomalyTrainer<4, 1> still;
    const int8_t same[4] = {1, 2, 3, 4};
    for (int i = 0; i < 100; ++i)
    {
        still.learn(same);
    }
    still.calibrate(same);
    for (std::size_t f = 0; f < 4; ++f)
    {
        BOOST_TEST(still.featureWeight(f) == 256u);
    }
}

BOOST_AUTO_TEST_CASE(qanomaly_kmeans_feature_weighting)
{
    // One cluster; feature 0 swings widely in normal data, feature 1 barely
    // moves. A sample displaced by 6 LSB in the steady feature is an
    // anomaly; one displaced 6 LSB in the swinging feature is not. The plain
    // Euclidean distance cannot tell them apart; the weighted one can.
    std::mt19937 rng(8);
    std::normal_distribution<double> gauss(0.0, 1.0);
    tinymind::QKMeansAnomalyTrainer<2, 1> weighted;
    tinymind::QKMeansAnomalyTrainer<2, 1> plain;
    plain.setFeatureWeighting(false);
    for (int phase = 0; phase < 2; ++phase)
    {
        for (int i = 0; i < 3000; ++i)
        {
            const int8_t x[2] = {static_cast<int8_t>(std::lround(20.0 * gauss(rng))),
                                 static_cast<int8_t>(std::lround(1.0 * gauss(rng)))};
            if (phase == 0)
            {
                weighted.learn(x);
                plain.learn(x);
            }
            else
            {
                weighted.calibrate(x);
                plain.calibrate(x);
            }
        }
    }
    // Variances about 400 and 1.08 (a rounded unit normal), mean about 200:
    // weights near 256 * 200 / 400 = 128 and 256 * 200 / 1.08 = 47,000.
    BOOST_TEST(std::abs(weighted.featureWeight(0) - 128) <= 10);
    BOOST_TEST(std::abs(weighted.featureWeight(1) - 47500) <= 4000);
    const int8_t steadyMoved[2] = {0, 6};
    const int8_t swingingMoved[2] = {6, 0};
    const tinymind::QKMeansAnomaly<2, 1> w = weighted.model();
    const tinymind::QKMeansAnomaly<2, 1> p = plain.model();
    BOOST_TEST(w.score(steadyMoved) > 10 * w.score(swingingMoved));
    BOOST_TEST(w.score(steadyMoved) > 4 * 256);   // far outside the normal radius
    BOOST_TEST(w.score(swingingMoved) < 256);     // well inside it
    BOOST_TEST(p.score(steadyMoved) == p.score(swingingMoved));
    BOOST_TEST(p.score(steadyMoved) < 256);       // Euclidean: looks normal
}

BOOST_AUTO_TEST_CASE(qanomaly_diag_gaussian_matches_float_nll)
{
    using namespace qanomaly_test;
    // Fit a 3-component mixture exactly (known parameters) on a grid with
    // scale 0.05 and zero point 3, then compare scores with the float
    // negative log-likelihood of the best component.
    const float scale = 0.05f;
    const int32_t zp = 3;
    double means[K * F];
    double variances[K * F];
    const double weights[K] = {0.5, 0.3, 0.2};
    for (std::size_t k = 0; k < K; ++k)
    {
        for (std::size_t f = 0; f < F; ++f)
        {
            means[k * F + f] = (kCentre[k][f] - zp) * scale + 0.013 * f; // off-grid on purpose
            variances[k * F + f] = std::pow(kSpread[k] * scale * (1.0 + 0.1 * f), 2.0);
        }
    }
    int8_t qMeans[K * F];
    uint32_t precision[K * F];
    int32_t bias[K];
    tinymind::buildQDiagGaussianAnomaly(K, F, means, variances, weights, scale, zp, 0.25,
                                        qMeans, precision, bias);
    const tinymind::QDiagGaussianAnomaly<F, K> model = {qMeans, precision, bias};

    std::mt19937 rng(4);
    std::uniform_int_distribution<int> value(-128, 127);
    const double pi = 3.14159265358979323846;
    double worst = 0.0;
    for (int trial = 0; trial < 2000; ++trial)
    {
        int8_t x[F];
        if (trial % 2)
        {
            sample(rng, static_cast<std::size_t>(trial % 3), 0.0, x);
        }
        else
        {
            for (std::size_t f = 0; f < F; ++f)
            {
                x[f] = static_cast<int8_t>(value(rng));
            }
        }
        double best = 1e300;
        for (std::size_t k = 0; k < K; ++k)
        {
            double nll = -std::log(weights[k]);
            for (std::size_t f = 0; f < F; ++f)
            {
                // The means as the builder put them on the grid: that half-LSB
                // move is the documented approximation, not under test here.
                const double v = variances[k * F + f];
                const double d = scale * (x[f] - qMeans[k * F + f]);
                nll += d * d / (2.0 * v) + 0.5 * std::log(2.0 * pi * v);
            }
            best = std::min(best, nll);
        }
        const double got = model.score(x) / 256.0;
        // Left: the Q8 rounding of the score and bias (1/256 nat) and the
        // relative rounding of each precision, 0.5 / (2^24 / (2 sigma^2)),
        // below 2e-5 for these spreads.
        const double tolerance = 2.0 / 256.0 + 2e-5 * std::fabs(best);
        worst = std::max(worst, std::fabs(got - best) / tolerance);
        BOOST_TEST(std::fabs(got - best) <= tolerance, "trial " << trial << " got " << got << " want " << best);
    }
    BOOST_TEST(worst <= 1.0);

    // The variance floor caps the precision of a feature that never moved.
    const double flatMean[1] = {0.0};
    const double flatVariance[1] = {0.0};
    const double one[1] = {1.0};
    int8_t m[1];
    uint32_t p[1];
    int32_t b[1];
    tinymind::buildQDiagGaussianAnomaly(1, 1, flatMean, flatVariance, one, 0.1f, 0, 0.25, m, p, b);
    BOOST_TEST(p[0] == 33554432u); // 2^24 / (2 * 0.25)
}

BOOST_AUTO_TEST_CASE(qanomaly_diag_gaussian_integer_score_is_exact)
{
    // Against an exact integer reference of the documented formula, including
    // saturation at INT32_MAX.
    std::mt19937 rng(6);
    std::uniform_int_distribution<int> value(-128, 127);
    std::uniform_int_distribution<uint32_t> prec(1, 4000000000u);
    std::uniform_int_distribution<int32_t> biasValue(-100000, 100000);
    int8_t means[2 * 4];
    uint32_t precision[2 * 4];
    int32_t bias[2];
    for (int trial = 0; trial < 500; ++trial)
    {
        for (std::size_t i = 0; i < 8; ++i)
        {
            means[i] = static_cast<int8_t>(value(rng));
            precision[i] = (trial % 3 == 0) ? prec(rng) : prec(rng) % 200000u + 1u;
        }
        bias[0] = biasValue(rng);
        bias[1] = biasValue(rng);
        const tinymind::QDiagGaussianAnomaly<4, 2> model = {means, precision, bias};
        int8_t x[4];
        for (std::size_t f = 0; f < 4; ++f)
        {
            x[f] = static_cast<int8_t>(value(rng));
        }
        int64_t want = INT64_MAX;
        for (std::size_t k = 0; k < 2; ++k)
        {
            uint64_t q = 0;
            for (std::size_t f = 0; f < 4; ++f)
            {
                const int64_t d = static_cast<int64_t>(x[f]) - means[k * 4 + f];
                q += static_cast<uint64_t>(d * d) * precision[k * 4 + f];
            }
            want = std::min(want, static_cast<int64_t>((q + 32768) >> 16) + bias[k]);
        }
        BOOST_TEST(model.score(x) == static_cast<int32_t>(std::min<int64_t>(want, INT32_MAX)));
    }
}

namespace qanomaly_test
{
    // Solve A x = b for a symmetric positive-definite A (n <= 8) by Gaussian
    // elimination, independently of the builder's Cholesky.
    void solve(std::size_t n, const double* A, const double* b, double* x)
    {
        double m[8][9];
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                m[i][j] = A[i * n + j];
            }
            m[i][n] = b[i];
        }
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = c + 1; r < n; ++r)
            {
                const double f = m[r][c] / m[c][c];
                for (std::size_t j = c; j <= n; ++j)
                {
                    m[r][j] -= f * m[c][j];
                }
            }
        }
        for (std::size_t i = n; i-- > 0;)
        {
            double v = m[i][n];
            for (std::size_t j = i + 1; j < n; ++j)
            {
                v -= m[i][j] * x[j];
            }
            x[i] = v / m[i][i];
        }
    }

    double logDeterminant(std::size_t n, const double* A)
    {
        double m[8][8];
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                m[i][j] = A[i * n + j];
            }
        }
        double ld = 0.0;
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = c + 1; r < n; ++r)
            {
                const double f = m[r][c] / m[c][c];
                for (std::size_t j = c; j < n; ++j)
                {
                    m[r][j] -= f * m[c][j];
                }
            }
            ld += std::log(m[c][c]);
        }
        return ld;
    }
}

BOOST_AUTO_TEST_CASE(qanomaly_full_gaussian_matches_float_nll)
{
    using namespace qanomaly_test;
    // Two components with correlated covariances on a grid with scale 0.05
    // and zero point 3, means off the grid; the score must match the float
    // negative log-likelihood of the best component under the regularized
    // covariance.
    const std::size_t C = 2;
    const float scale = 0.05f;
    const double s = static_cast<double>(scale);
    const int32_t zp = 3;
    const double reg = 0.01;
    const double weights[C] = {0.7, 0.3};
    double means[C * F];
    double covariances[C * F * F];
    std::mt19937 rng(8);
    std::normal_distribution<double> gauss(0.0, 1.0);
    for (std::size_t k = 0; k < C; ++k)
    {
        // Sigma = A A^T + small diagonal, A random, in LSB^2 then real units.
        double A[F * F];
        for (std::size_t i = 0; i < F * F; ++i)
        {
            A[i] = (k + 2.0) * gauss(rng);
        }
        for (std::size_t i = 0; i < F; ++i)
        {
            means[k * F + i] = (kCentre[k][i] - zp) * s + 0.013 * i;
            for (std::size_t j = 0; j < F; ++j)
            {
                double v = (i == j) ? 0.5 : 0.0;
                for (std::size_t m = 0; m < F; ++m)
                {
                    v += A[i * F + m] * A[j * F + m];
                }
                covariances[k * F * F + i * F + j] = v * s * s;
            }
        }
    }
    double workspace[F * (F + 1)];
    int16_t whitening[C * F * (F + 1) / 2];
    int32_t offset[C * F];
    uint8_t shift[C];
    int32_t bias[C];
    BOOST_TEST(tinymind::buildQGaussianAnomaly(C, F, means, covariances, weights, scale, zp, reg, workspace,
                                               whitening, offset, shift, bias));
    const tinymind::QGaussianAnomaly<F, C> model = {whitening, offset, shift, bias};

    std::uniform_int_distribution<int> value(-128, 127);
    const double pi = 3.14159265358979323846;
    double worst = 0.0;
    for (int trial = 0; trial < 2000; ++trial)
    {
        int8_t x[F];
        for (std::size_t f = 0; f < F; ++f)
        {
            x[f] = (trial % 2) ? static_cast<int8_t>(value(rng))
                               : static_cast<int8_t>(std::max(-128.0, std::min(127.0, std::round(
                                     kCentre[trial % 4 / 2][f] + 4.0 * gauss(rng)))));
        }
        double best = 1e300;
        double bestQuadratic = 0.0;
        for (std::size_t k = 0; k < C; ++k)
        {
            double sigma[F * F];
            double d[F];
            double y[F];
            for (std::size_t i = 0; i < F; ++i)
            {
                d[i] = s * (x[i] - zp) - means[k * F + i];
                for (std::size_t j = 0; j < F; ++j)
                {
                    sigma[i * F + j] = covariances[k * F * F + i * F + j] + ((i == j) ? reg * s * s : 0.0);
                }
            }
            solve(F, sigma, d, y);
            double q = 0.0;
            for (std::size_t i = 0; i < F; ++i)
            {
                q += d[i] * y[i];
            }
            const double nll = -std::log(weights[k]) + 0.5 * q + 0.5 * (F * std::log(2.0 * pi) + logDeterminant(F, sigma));
            if (nll < best)
            {
                best = nll;
                bestQuadratic = 0.5 * q;
            }
        }
        const double got = model.score(x) / 256.0;
        // Left: the Q8 rounding of the quadratic term and of the bias, and
        // the int16 rounding of W (half an LSB of 2^s, where W's largest
        // entry is at least 2^14), which moves the quadratic term by a
        // relative amount below 1e-3 for these covariances.
        const double tolerance = 2.0 / 256.0 + 1e-3 * bestQuadratic;
        worst = std::max(worst, std::fabs(got - best) / tolerance);
        BOOST_TEST(std::fabs(got - best) <= tolerance, "trial " << trial << " got " << got << " want " << best);
    }
    BOOST_TEST(worst <= 1.0);
    BOOST_TEST_MESSAGE("full Gaussian: worst error / tolerance " << worst);
}

BOOST_AUTO_TEST_CASE(qanomaly_full_gaussian_sees_broken_correlation)
{
    using namespace qanomaly_test;
    // Two features that move together (correlation 0.95). An anomaly that
    // moves them apart keeps each one inside its normal range, so a diagonal
    // Gaussian barely sees it and the full covariance does.
    const float scale = 1.0f;
    std::mt19937 rng(9);
    std::normal_distribution<double> gauss(0.0, 1.0);
    const double sd = 20.0;
    const double rho = 0.95;
    const double mean[2] = {0.0, 0.0};
    const double covariance[4] = {sd * sd, rho * sd * sd, rho * sd * sd, sd * sd};
    const double variance[2] = {sd * sd, sd * sd};
    const double one[1] = {1.0};
    double workspace[2 * 3];
    int16_t whitening[3];
    int32_t offset[2];
    uint8_t shift[1];
    int32_t bias[1];
    BOOST_TEST(tinymind::buildQGaussianAnomaly(1, 2, mean, covariance, one, scale, 0, 0.01, workspace, whitening,
                                               offset, shift, bias));
    const tinymind::QGaussianAnomaly<2, 1> full = {whitening, offset, shift, bias};
    int8_t dMeans[2];
    uint32_t dPrecision[2];
    int32_t dBias[1];
    tinymind::buildQDiagGaussianAnomaly(1, 2, mean, variance, one, scale, 0, 0.25, dMeans, dPrecision, dBias);
    const tinymind::QDiagGaussianAnomaly<2, 1> diag = {dMeans, dPrecision, dBias};

    std::vector<int32_t> normalFull, normalDiag, anomalyFull, anomalyDiag;
    for (int i = 0; i < 400; ++i)
    {
        const double a = gauss(rng);
        const double b = rho * a + std::sqrt(1.0 - rho * rho) * gauss(rng);
        const int8_t x[2] = {static_cast<int8_t>(std::round(sd * a)), static_cast<int8_t>(std::round(sd * b))};
        normalFull.push_back(full.score(x));
        normalDiag.push_back(diag.score(x));
        // The anomaly: the second feature leaves the first by one standard
        // deviation, up or down, and stays within its usual range.
        const double c = rho * a + std::sqrt(1.0 - rho * rho) * gauss(rng) + ((i % 2) ? 1.0 : -1.0);
        const int8_t y[2] = {static_cast<int8_t>(std::round(sd * a)), static_cast<int8_t>(std::round(sd * c))};
        anomalyFull.push_back(full.score(y));
        anomalyDiag.push_back(diag.score(y));
    }
    const double aucFull = auc(normalFull, anomalyFull);
    const double aucDiag = auc(normalDiag, anomalyDiag);
    BOOST_TEST_MESSAGE("broken correlation: AUC full " << aucFull << ", diagonal " << aucDiag);
    BOOST_TEST(aucFull > 0.95);
    BOOST_TEST(aucDiag < 0.75);
}

BOOST_AUTO_TEST_CASE(qanomaly_full_gaussian_integer_score_is_exact)
{
    // Against an exact integer reference of the documented formula, with
    // large tables that reach the per-row cap and saturate at INT32_MAX.
    std::mt19937 rng(10);
    std::uniform_int_distribution<int> value(-128, 127);
    std::uniform_int_distribution<int> entry(-32768, 32767);
    std::uniform_int_distribution<int32_t> off(-(1 << 30), 1 << 30);
    std::uniform_int_distribution<int> shiftValue(1, 63);
    std::uniform_int_distribution<int32_t> biasValue(-100000, 100000);
    const std::size_t N = 4;
    const std::size_t P = N * (N + 1) / 2;
    int16_t whitening[2 * P];
    int32_t offset[2 * N];
    uint8_t shift[2];
    int32_t bias[2];
    bool sawCap = false;
    bool sawSaturation = false;
    for (int trial = 0; trial < 2000; ++trial)
    {
        for (std::size_t i = 0; i < 2 * P; ++i)
        {
            whitening[i] = static_cast<int16_t>(entry(rng));
        }
        for (std::size_t i = 0; i < 2 * N; ++i)
        {
            offset[i] = (trial % 4 == 0) ? off(rng) : off(rng) % 100000;
        }
        shift[0] = static_cast<uint8_t>((trial % 3 == 0) ? 1 : shiftValue(rng));
        shift[1] = static_cast<uint8_t>((trial % 3 == 0) ? 1 : shiftValue(rng));
        bias[0] = biasValue(rng);
        bias[1] = biasValue(rng);
        const tinymind::QGaussianAnomaly<N, 2> model = {whitening, offset, shift, bias};
        int8_t x[N];
        for (std::size_t f = 0; f < N; ++f)
        {
            x[f] = static_cast<int8_t>(value(rng));
        }
        // Reference: z in int64, z^2 in uint64, the rounded shift in 128-bit
        // free form (the sum stays below 2^63, so adding the half is safe).
        int64_t want = INT64_MAX;
        for (std::size_t k = 0; k < 2; ++k)
        {
            uint64_t q = 0;
            std::size_t e = k * P;
            for (std::size_t i = 0; i < N; ++i)
            {
                int64_t acc = 0;
                for (std::size_t j = 0; j <= i; ++j)
                {
                    acc += static_cast<int64_t>(whitening[e++]) * x[j];
                }
                const int64_t z = acc - offset[k * N + i];
                uint64_t t = static_cast<uint64_t>(z * z);
                if (t > (static_cast<uint64_t>(1) << 54))
                {
                    t = static_cast<uint64_t>(1) << 54;
                    sawCap = true;
                }
                q += t;
            }
            const unsigned sh = shift[k];
            q = (q + (static_cast<uint64_t>(1) << (sh - 1))) >> sh;
            want = std::min(want, static_cast<int64_t>(q) + bias[k]);
        }
        sawSaturation = sawSaturation || (want > INT32_MAX);
        BOOST_TEST(model.score(x) == static_cast<int32_t>(std::min<int64_t>(want, INT32_MAX)));
    }
    BOOST_TEST(sawCap);
    BOOST_TEST(sawSaturation);
}

BOOST_AUTO_TEST_CASE(qanomaly_full_gaussian_builder_edge_cases)
{
    // Features that sum to zero leave the covariance singular: the builder
    // refuses it without regularization and accepts it with.
    const double mean[3] = {0.0, 0.0, 0.0};
    const double covariance[9] = {2.0, -1.0, -1.0, -1.0, 2.0, -1.0, -1.0, -1.0, 2.0};
    const double one[1] = {1.0};
    double workspace[3 * 4];
    int16_t whitening[6];
    int32_t offset[3];
    uint8_t shift[1];
    int32_t bias[1];
    BOOST_TEST(!tinymind::buildQGaussianAnomaly(1, 3, mean, covariance, one, 1.0f, 0, 0.0, workspace, whitening,
                                                offset, shift, bias));
    BOOST_TEST(tinymind::buildQGaussianAnomaly(1, 3, mean, covariance, one, 1.0f, 0, 0.01, workspace, whitening,
                                               offset, shift, bias));
    // A variance far below an LSB needs a row scale under 2^4: refused.
    const double tiny[1] = {1e-9};
    BOOST_TEST(!tinymind::buildQGaussianAnomaly(1, 1, mean, tiny, one, 1.0f, 0, 0.0, workspace, whitening, offset,
                                                shift, bias));
    // One feature, variance 4 LSB^2: W = 1/2 stored as 2^14 at s = 15, and
    // the score at the mean is the bias, ln(sqrt(2 pi) * 2) in Q8.
    const double four[1] = {4.0};
    BOOST_TEST(tinymind::buildQGaussianAnomaly(1, 1, mean, four, one, 1.0f, 0, 0.0, workspace, whitening, offset,
                                               shift, bias));
    BOOST_TEST(whitening[0] == 16384);
    BOOST_TEST(static_cast<int>(shift[0]) == 23);
    BOOST_TEST(bias[0] == static_cast<int32_t>(std::round(256.0 * std::log(std::sqrt(2.0 * 3.14159265358979323846) * 2.0))));
    const tinymind::QGaussianAnomaly<1, 1> model = {whitening, offset, shift, bias};
    const int8_t atMean[1] = {0};
    const int8_t twoSigma[1] = {4};
    BOOST_TEST(model.score(atMean) == bias[0]);
    BOOST_TEST(model.score(twoSigma) == bias[0] + 512); // (4/2)^2 / 2 = 2 nats
}
