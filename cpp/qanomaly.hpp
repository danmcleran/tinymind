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

#include "include/tinymind_platform.hpp"
#include "include/tinymind_isqrt.hpp"
#include "include/tinymind_mean.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Anomaly scores for int8 feature vectors: how far a sample sits from the
 * "normal" data a model was fitted to. The features are any int8 vector on a
 * fixed affine grid -- log-mel bands from qmel.hpp requantized to int8, an
 * int8 network's embedding, or quantized sensor readings.
 *
 *   QKMeansAnomaly        the distance to the nearest of K centroids, in
 *                         units of that cluster's mean squared radius
 *   QKMeansAnomalyTrainer learns those centroids and radii on the device, one
 *                         sample at a time, with no float and no buffered data
 *   QDiagGaussianAnomaly  the negative log-likelihood under a mixture of K
 *                         diagonal Gaussians (hard assignment: the best
 *                         component), fitted on the host (for example by
 *                         scikit-learn's GaussianMixture with covariance_type
 *                         "diag") and built by buildQDiagGaussianAnomaly
 *   QGaussianAnomaly      the same with full covariance matrices
 *                         (covariance_type "full"), built by
 *                         buildQGaussianAnomaly: it also sees a sample that
 *                         breaks the correlations between features while each
 *                         feature stays in its usual range
 *   QReconstructionError  how far an autoencoder's output is from its input:
 *                         the root mean squared error between the two, each
 *                         on its own int8 or int16 grid
 *
 * A higher score is more anomalous. Each model scores a sample with integer
 * arithmetic only; a deployment compares the score with a threshold chosen on
 * normal data (for example the largest score seen on held-out normal samples
 * times a margin).
 *
 * Pure integer at runtime; freestanding-safe. Host builders need
 * TINYMIND_ENABLE_FLOAT and TINYMIND_ENABLE_STD.
 */

namespace tinymind {

    namespace qanomaly_detail {

        inline int32_t saturateToInt32(uint64_t v)
        {
            return (v > static_cast<uint64_t>(INT32_MAX)) ? INT32_MAX : static_cast<int32_t>(v);
        }

        // sum_f w_f (a_f - b_f)^2, or the unweighted sum when w is null. One
        // function for both, so every instantiation a model uses is called.
        template<std::size_t NumFeatures>
        inline uint64_t weightedSquaredDistance(const int8_t* a, const int8_t* b, const uint16_t* w)
        {
            if (w == nullptr)
            {
                uint32_t plain = 0;
                for (std::size_t f = 0; f < NumFeatures; ++f)
                {
                    const int32_t d = static_cast<int32_t>(a[f]) - static_cast<int32_t>(b[f]);
                    plain += static_cast<uint32_t>(d * d);
                }
                return plain;
            }
            uint64_t sum = 0;
            for (std::size_t f = 0; f < NumFeatures; ++f)
            {
                const int32_t d = static_cast<int32_t>(a[f]) - static_cast<int32_t>(b[f]);
                sum += static_cast<uint64_t>(static_cast<uint32_t>(d * d)) * w[f];
            }
            return sum;
        }

        // How many samples a sum over samples and features can take: one
        // squared difference, weighted or in Q16, is below 2^32.
        template<std::size_t NumFeatures>
        struct SafeSampleCount
        {
            static_assert(NumFeatures > 0 && NumFeatures <= UINT32_MAX, "At least one feature, and at most 2^32 - 1.");
            static constexpr uint32_t value = UINT32_MAX / static_cast<uint32_t>(NumFeatures);
        };

        // (d2 * inv) >> 24 without overflowing 64 bits: exact while d2 fits 32
        // bits, and to 16 bits of d2 beyond that, where the score is huge.
        inline uint64_t normalizeDistance(uint64_t d2, uint32_t inv)
        {
            if (d2 <= static_cast<uint64_t>(UINT32_MAX))
            {
                return (d2 * inv) >> 24;
            }
            return ((d2 >> 16) * inv) >> 8;
        }

        // round(a / b) for b > 0, ties away from zero.
        inline int32_t roundedDivide(int32_t a, int32_t b)
        {
            return (a >= 0) ? (a + b / 2) / b : -((-a + b / 2) / b);
        }

    } // namespace qanomaly_detail

    /**
     * K-means anomaly score over NumFeatures int8 features.
     *
     *   score(x) = min over clusters k of  |x - c_k|_w^2 / r_k^2,  in Q8
     *
     * |v|_w^2 = sum_f w_f v_f^2 is a squared distance with a weight per feature
     * (all weights 1 when feature_weight is null). The trainer sets w_f inversely
     * to how much feature f varies within the clusters of normal data, which makes
     * the distance a diagonal Mahalanobis distance: a feature that is normally
     * steady counts for more when it moves than one that normally swings.
     * where r_k^2 is cluster k's mean squared radius (the mean of |x - c_k|^2
     * over the normal samples assigned to it), so a typical member of a
     * cluster scores about 256 and a sample twice as far from every centroid as
     * that cluster's typical member scores about 1024. Normalizing by the
     * radius lets a tight cluster and a loose one share one threshold.
     *
     * centroids      : NumClusters x NumFeatures int8, on the features' grid
     * inv_radius_sq  : NumClusters values floor(2^32 / r_k^2), with r_k^2 in
     *                  the units of the weighted distance (LSB^2 times the
     *                  weights); 0 marks a cluster that is not in use
     * feature_weight : NumFeatures weights (any fixed point; the trainer uses
     *                  Q8), or null for an unweighted distance
     *
     * score() returns INT32_MAX if no cluster is in use. RAM: none; the tables
     * can live in flash, or in a QKMeansAnomalyTrainer that learned them.
     */
    template<std::size_t NumFeatures, std::size_t NumClusters>
    struct QKMeansAnomaly
    {
        static_assert(NumFeatures > 0 && NumClusters > 0, "At least one feature and one cluster.");
        // A weighted distance is below 2^32 * NumFeatures (65025 * 65535 per
        // feature); normalizeDistance keeps it to 2^16 * NumFeatures, whose
        // product with inv_radius_sq (< 2^32) must fit uint64.
        static_assert(NumFeatures <= 65536u, "Too many features for a 64-bit weighted distance.");

        const int8_t* centroids;
        const uint32_t* inv_radius_sq;
        const uint16_t* feature_weight;

        int32_t score(const int8_t* x) const
        {
            uint64_t best = UINT64_MAX;
            for (std::size_t k = 0; k < NumClusters; ++k)
            {
                const uint32_t inv = inv_radius_sq[k];
                if (inv == 0u)
                {
                    continue;
                }
                const uint64_t d2 = qanomaly_detail::weightedSquaredDistance<NumFeatures>(
                    x, centroids + k * NumFeatures, feature_weight);
                const uint64_t normalized = qanomaly_detail::normalizeDistance(d2, inv);
                best = (normalized < best) ? normalized : best;
            }
            return qanomaly_detail::saturateToInt32(best);
        }
    };

    /**
     * Learns a QKMeansAnomaly from normal samples on the device, in two
     * phases, one sample at a time:
     *
     *   learn(x)      online (MacQueen) k-means. The first NumClusters samples
     *                 seed the centroids; after that each sample moves its
     *                 nearest centroid by (x - c) / n, n the number of samples
     *                 that centroid has absorbed. Once n reaches the cap set by
     *                 setMaximumCount(), the step stays 1 / cap: the centroid
     *                 becomes a moving average that follows slow drift. The
     *                 centroids are kept in Q8 (int16), with the remainder of
     *                 each division, so no step is lost however large n is.
     *                 learn() also measures how much each feature varies around
     *                 its centroid (from samples whose centroid has absorbed at
     *                 least 8), which sets the feature weights.
     *   calibrate(x)  the first call rounds the centroids to int8, sets the
     *                 feature weights and freezes both; every call adds the
     *                 weighted |x - c|^2 to the nearest cluster's radius estimate.
     *                 Calibrate on normal samples not used in learn() for an
     *                 honest radius, or on the same ones.
     *
     * Feature weights: w_f = 256 * mean_g(v_g) / v_f in Q8, clamped to 1..65535,
     * where v_f is feature f's mean squared deviation from its centroid during
     * learning, or 1/12 LSB^2 if that is more: rounding to int8 alone has that
     * variance, so a feature that kept one value is not known to vary less.
     * setFeatureWeighting(false) before calibrating gives the plain Euclidean
     * distance instead.
     *
     * Learn and calibrate only on windows of a working sensor (qfeatures.hpp
     * describes a check). A feature that barely moves during learning, as from
     * a stuck sensor, gets a weight of up to 256 (65535 in Q8), and once the
     * sensor works again its normal values score as anomalies. The model stays
     * that way until reset() and a new learning phase.
     *
     * model() then gives the QKMeansAnomaly (it points into this object). A
     * cluster that no calibration sample reached is left out of the score.
     *
     * Passing the learning data several times through learn() (on a host, or
     * from a buffer) brings online k-means closer to batch k-means; one pass is
     * enough for a stationary signal.
     *
     * RAM: NumClusters x NumFeatures x 5 bytes, plus 18 bytes per cluster and
     * 10 bytes per feature.
     *
     * MaximumSamples ends two measurements before their 64-bit sums can
     * overflow: the feature weights take their variances from that many learned
     * samples, and a cluster's radius stops changing after that many
     * calibration samples (calibrationCount() stops there too). The centroids
     * keep learning. The default is the most that always fits, 134 million
     * samples for 32 features.
     */
    template<std::size_t NumFeatures, std::size_t NumClusters,
             uint32_t MaximumSamples = qanomaly_detail::SafeSampleCount<NumFeatures>::value>
    class QKMeansAnomalyTrainer
    {
        static_assert(MaximumSamples > 0u && MaximumSamples <= qanomaly_detail::SafeSampleCount<NumFeatures>::value,
                      "QKMeansAnomalyTrainer: MaximumSamples must be at least 1 and at most (2^32 - 1) / NumFeatures, or the sums over the samples can overflow.");

    public:
        typedef QKMeansAnomaly<NumFeatures, NumClusters> ModelType;

        QKMeansAnomalyTrainer() : mMaximumCount(UINT16_MAX), mWeighting(true)
        {
            reset();
        }

        void reset()
        {
            mSeeded = 0;
            mFrozen = false;
            mResidualCount = 0;
            for (std::size_t f = 0; f < NumFeatures; ++f)
            {
                mResidualSum[f] = 0;
                mWeight[f] = 256;
            }
            for (std::size_t k = 0; k < NumClusters; ++k)
            {
                mCount[k] = 0;
                mCalibrationCount[k] = 0;
                mSumSquaredDistance[k] = 0;
                mInverseRadiusSquared[k] = 0;
                for (std::size_t f = 0; f < NumFeatures; ++f)
                {
                    mCentroidQ8[k][f] = 0;
                    mRemainder[k][f] = 0;
                    mCentroid[k][f] = 0;
                }
            }
        }

        void setFeatureWeighting(bool enabled)
        {
            mWeighting = enabled;
        }

        void setMaximumCount(uint16_t count)
        {
            mMaximumCount = (count == 0) ? 1 : count;
            for (std::size_t k = 0; k < NumClusters; ++k)
            {
                if (mCount[k] > mMaximumCount)
                {
                    for (std::size_t f = 0; f < NumFeatures; ++f)
                    {
                        mRemainder[k][f] = static_cast<int16_t>((static_cast<int32_t>(mRemainder[k][f]) * mMaximumCount) / mCount[k]);
                    }
                    mCount[k] = mMaximumCount;
                }
            }
        }

        void learn(const int8_t* x)
        {
            if (mFrozen)
            {
                return;
            }
            if (mSeeded < NumClusters)
            {
                for (std::size_t f = 0; f < NumFeatures; ++f)
                {
                    mCentroidQ8[mSeeded][f] = static_cast<int16_t>(static_cast<int32_t>(x[f]) * 256);
                }
                mCount[mSeeded] = 1;
                ++mSeeded;
                return;
            }

            std::size_t nearest = 0;
            uint64_t best = UINT64_MAX;
            for (std::size_t k = 0; k < mSeeded; ++k)
            {
                uint64_t d2 = 0;
                for (std::size_t f = 0; f < NumFeatures; ++f)
                {
                    // |d| <= 65,535 fits 32 bits, so the square is one 32x32 -> 64
                    // multiply-accumulate (smlal). A 64-bit d made GCC emit a full
                    // 64x64 multiply per feature: twice the cycles of the step on
                    // the Cortex-M4.
                    const int32_t d = static_cast<int32_t>(x[f]) * 256 - mCentroidQ8[k][f];
                    d2 += static_cast<uint64_t>(static_cast<int64_t>(d) * d);
                }
                if (d2 < best)
                {
                    best = d2;
                    nearest = k;
                }
            }

            // & rather than &&: with a second branch here GCC 13 made the loop
            // below 8% slower on the Cortex-M4.
            const bool settled = ((mCount[nearest] >= 8) & (mResidualCount < MaximumSamples)) != 0;
            if (mCount[nearest] < mMaximumCount)
            {
                ++mCount[nearest];
            }
            const uint16_t n = mCount[nearest];
            for (std::size_t f = 0; f < NumFeatures; ++f)
            {
                const int32_t c = mCentroidQ8[nearest][f];
                const int32_t residual = static_cast<int32_t>(x[f]) * 256 - c;
                if (settled)
                {
                    // Q16 LSB^2.
                    mResidualSum[f] += static_cast<uint64_t>(static_cast<int64_t>(residual) * residual);
                }
                const int32_t step = detail::runningMeanStep<int32_t>(residual, n, mRemainder[nearest][f]);
                mCentroidQ8[nearest][f] = static_cast<int16_t>(c + step);
            }
            mResidualCount += settled ? 1u : 0u;
        }

        void calibrate(const int8_t* x)
        {
            if (!mFrozen)
            {
                freeze();
            }
            const uint16_t* const weights = mWeighting ? mWeight : nullptr;
            std::size_t nearest = NumClusters;
            uint64_t best = UINT64_MAX;
            for (std::size_t k = 0; k < mSeeded; ++k)
            {
                const uint64_t d2 = qanomaly_detail::weightedSquaredDistance<NumFeatures>(x, mCentroid[k], weights);
                if (d2 < best || nearest == NumClusters)
                {
                    best = d2;
                    nearest = k;
                }
            }
            if ((nearest == NumClusters) || (mCalibrationCount[nearest] >= MaximumSamples))
            {
                return;
            }
            mSumSquaredDistance[nearest] += best;
            ++mCalibrationCount[nearest];
            // r^2 = ceil(mean |x - c|^2), at least 1 LSB^2.
            const uint64_t n = mCalibrationCount[nearest];
            uint64_t radiusSquared = (mSumSquaredDistance[nearest] + n - 1) / n;
            radiusSquared = (radiusSquared == 0u) ? 1u : radiusSquared;
            const uint64_t inverse = (static_cast<uint64_t>(1) << 32) / radiusSquared;
            mInverseRadiusSquared[nearest] = (inverse > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(inverse);
        }

        ModelType model() const
        {
            const ModelType m = {&mCentroid[0][0], mInverseRadiusSquared, mWeighting ? mWeight : nullptr};
            return m;
        }

        std::size_t seededClusters() const
        {
            return mSeeded;
        }

        uint16_t learnCount(std::size_t cluster) const
        {
            return mCount[cluster];
        }

        uint32_t calibrationCount(std::size_t cluster) const
        {
            return mCalibrationCount[cluster];
        }

        const int8_t* centroid(std::size_t cluster) const
        {
            return mCentroid[cluster];
        }

        uint16_t featureWeight(std::size_t feature) const
        {
            return mWeight[feature];
        }

    private:
        void freeze()
        {
            for (std::size_t k = 0; k < NumClusters; ++k)
            {
                for (std::size_t f = 0; f < NumFeatures; ++f)
                {
                    int32_t v = qanomaly_detail::roundedDivide(mCentroidQ8[k][f], 256);
                    v = (v < -128) ? -128 : ((v > 127) ? 127 : v);
                    mCentroid[k][f] = static_cast<int8_t>(v);
                }
            }
            if (mResidualCount > 0u)
            {
                // The sums are in Q16, so 1/12 LSB^2 per sample is 65536 / 12.
                const uint64_t least = static_cast<uint64_t>(mResidualCount) * (65536u / 12u);
                uint64_t total = 0;
                for (std::size_t f = 0; f < NumFeatures; ++f)
                {
                    mResidualSum[f] = (mResidualSum[f] < least) ? least : mResidualSum[f];
                    total += mResidualSum[f];
                }
                // w_f = 256 * (total / F) / sum_f, the residual count
                // cancelling.
                const uint64_t meanVariance = total / NumFeatures;
                for (std::size_t f = 0; f < NumFeatures; ++f)
                {
                    // Scale numerator and denominator down together until
                    // the numerator times 256 fits 64 bits. That is at most 9
                    // halvings and takes over 2^23 samples, so the denominator,
                    // at least `least`, stays above 0.
                    uint64_t numerator = meanVariance;
                    uint64_t denominator = mResidualSum[f];
                    while (numerator > (UINT64_MAX >> 9))
                    {
                        numerator >>= 1;
                        denominator >>= 1;
                    }
                    uint64_t w = (numerator * 256u + denominator / 2u) / denominator;
                    w = (w < 1u) ? 1u : ((w > 65535u) ? 65535u : w);
                    mWeight[f] = static_cast<uint16_t>(w);
                }
            }
            mFrozen = true;
        }

        uint64_t mResidualSum[NumFeatures];
        uint32_t mResidualCount;
        uint16_t mWeight[NumFeatures];
        int16_t mCentroidQ8[NumClusters][NumFeatures];
        int16_t mRemainder[NumClusters][NumFeatures];
        int8_t mCentroid[NumClusters][NumFeatures];
        uint64_t mSumSquaredDistance[NumClusters];
        uint32_t mCalibrationCount[NumClusters];
        uint32_t mInverseRadiusSquared[NumClusters];
        uint16_t mCount[NumClusters];
        uint16_t mMaximumCount;
        std::size_t mSeeded;
        bool mFrozen;
        bool mWeighting;
    };

    /**
     * Mixture of NumComponents diagonal Gaussians over NumFeatures int8
     * features, scored by hard assignment:
     *
     *   score(x) = min over k of  sum_f (x_f - mu_kf)^2 / (2 sigma_kf^2) + b_k
     *   b_k      = -ln(pi_k) + sum_f ln(sqrt(2 pi) sigma_kf)
     *
     * which is the negative log-likelihood of x under its most likely
     * component (an upper bound on the mixture's negative log-likelihood),
     * in nats, Q8 (1/256 nat) as int32, saturating at INT32_MAX. The
     * variances are of the real-valued features, so b_k is the real density's
     * normalizer; the quadratic term is the same in any units.
     *
     * means     : NumComponents x NumFeatures int8, on the features' grid
     * precision : NumComponents x NumFeatures, 2^24 / (2 sigma^2) with sigma in
     *             LSBs (Q24 of 1 / (2 sigma^2); a variance of 1/512 LSB^2 is
     *             the smallest it can hold)
     * bias      : NumComponents values b_k in Q8
     *
     * buildQDiagGaussianAnomaly makes all three from a float fit.
     */
    template<std::size_t NumFeatures, std::size_t NumComponents>
    struct QDiagGaussianAnomaly
    {
        static_assert(NumFeatures > 0 && NumComponents > 0, "At least one feature and one component.");
        // Each term is below 2^16 * 2^32; their sum must fit uint64.
        static_assert(NumFeatures <= 65536u, "Too many features for a 64-bit sum.");

        const int8_t* means;
        const uint32_t* precision;
        const int32_t* bias;

        int32_t score(const int8_t* x) const
        {
            int64_t best = INT64_MAX;
            for (std::size_t k = 0; k < NumComponents; ++k)
            {
                const int8_t* mu = means + k * NumFeatures;
                const uint32_t* p = precision + k * NumFeatures;
                uint64_t quadratic = 0; // Q24
                for (std::size_t f = 0; f < NumFeatures; ++f)
                {
                    const int32_t d = static_cast<int32_t>(x[f]) - static_cast<int32_t>(mu[f]);
                    quadratic += static_cast<uint64_t>(static_cast<uint32_t>(d * d)) * p[f];
                }
                // To Q8, rounded; at most 2^48 after the shift, so the sum
                // with the bias cannot overflow int64.
                const int64_t value = static_cast<int64_t>((quadratic + 32768u) >> 16) + bias[k];
                best = (value < best) ? value : best;
            }
            if (best > static_cast<int64_t>(INT32_MAX))
            {
                return INT32_MAX;
            }
            return (best < static_cast<int64_t>(INT32_MIN)) ? INT32_MIN : static_cast<int32_t>(best);
        }
    };

    /**
     * Mixture of NumComponents Gaussians with full covariance matrices over
     * NumFeatures int8 features, scored by hard assignment like
     * QDiagGaussianAnomaly:
     *
     *   score(x) = min over k of  |W_k (x - mu_k)|^2 / 2 + b_k
     *   b_k      = -ln(pi_k) + ln(det(2 pi Sigma_k)) / 2
     *
     * W_k is the inverse of the lower-triangular Cholesky factor of Sigma_k
     * (Sigma_k = L L^T, W_k = L^-1), so |W_k d|^2 = d^T Sigma_k^-1 d, the
     * squared Mahalanobis distance. The score is in nats, Q8, as int32,
     * saturating at INT32_MAX.
     *
     * whitening : NumComponents x WhiteningSize int16, the lower triangle of
     *             each W_k row by row (row i holds its i + 1 entries), all
     *             scaled by 2^s_k with W in 1/LSB
     * offset    : NumComponents x NumFeatures int32, round(sum_j W'_ij mu_j)
     *             with W' the stored int16 row and mu in LSBs on the grid
     *             (real / scale + zero_point), within +-2^30; the mean never
     *             has to be rounded to the grid
     * shift     : NumComponents values 2 s_k - 7, which takes sum_i z_i^2 to
     *             Q8 of the quadratic term, at least 1; 63 or more takes
     *             every sum to 0
     * bias      : NumComponents values b_k in Q8
     *
     * Per component, z_i = sum_j W'_ij x_j - offset_i, and each z_i^2
     * is capped at 2^54 so that the sum cannot overflow, and the sum is
     * rounded to Q8 by one shift. Cost per component: NumFeatures
     * (NumFeatures + 1) / 2 multiply-adds and NumFeatures squares; storage 2
     * bytes per whitening entry plus 4 bytes per feature. buildQGaussianAnomaly
     * makes the tables from a float fit.
     */
    template<std::size_t NumFeatures, std::size_t NumComponents>
    struct QGaussianAnomaly
    {
        static_assert(NumFeatures > 0 && NumComponents > 0, "At least one feature and one component.");
        // |sum_j W'_ij x_j| <= 32768 * 128 * NumFeatures < 2^30.
        static_assert(NumFeatures <= 255u, "Too many features for a 32-bit row sum.");

        static constexpr std::size_t WhiteningSize = NumFeatures * (NumFeatures + 1) / 2;

        const int16_t* whitening;
        const int32_t* offset;
        const uint8_t* shift;
        const int32_t* bias;

        int32_t score(const int8_t* x) const
        {
            const uint64_t cap = static_cast<uint64_t>(1) << 54;
            int64_t best = INT64_MAX;
            for (std::size_t k = 0; k < NumComponents; ++k)
            {
                const int16_t* w = whitening + k * WhiteningSize;
                const int32_t* o = offset + k * NumFeatures;
                uint64_t sum = 0;
                for (std::size_t i = 0; i < NumFeatures; ++i)
                {
                    int32_t acc = 0;
                    for (std::size_t j = 0; j <= i; ++j)
                    {
                        acc += static_cast<int32_t>(w[j]) * static_cast<int32_t>(x[j]);
                    }
                    w += i + 1;
                    // Unsigned, because an offset outside +-2^30 can take the
                    // difference out of int32. It then wraps to a value that is
                    // still 2^30 or more from 0, whose square is capped as the
                    // true one's would be.
                    const int32_t z = static_cast<int32_t>(static_cast<uint32_t>(acc) - static_cast<uint32_t>(o[i]));
                    const uint64_t z2 = static_cast<uint64_t>(static_cast<int64_t>(z) * z);
                    sum += (z2 > cap) ? cap : z2;
                }
                // The sum is below 2^62, so a shift of 63 already gives 0.
                const unsigned s = (shift[k] > 63u) ? 63u : shift[k];
                // (sum + 2^(s-1)) >> s, without overflowing the addition.
                const uint64_t quadratic = (s == 0u) ? sum : (((sum >> (s - 1u)) + 1u) >> 1);
                const int64_t value = static_cast<int64_t>(quadratic) + bias[k];
                best = (value < best) ? value : best;
            }
            if (best > static_cast<int64_t>(INT32_MAX))
            {
                return INT32_MAX;
            }
            return (best < static_cast<int64_t>(INT32_MIN)) ? INT32_MIN : static_cast<int32_t>(best);
        }
    };

    namespace qanomaly_detail {

        template<typename T>
        struct ReconstructionTraits;

        // int8: the difference is kept to 1/16 of an output step and is at
        // most 255 * 8 * 16 + 255 * 16 = 36720, so its square fits int32.
        // The product is at most 255 * 2^23, and 2^15 more for the rounding
        // still fits int32.
        template<>
        struct ReconstructionTraits<int8_t>
        {
            typedef int32_t ProductType;
            typedef uint32_t SquareType;
            static const int32_t fractionBits = 4;
            static const int32_t scoreShift = 8;   // a mean in Q8 to one in Q16, whose root is Q8
            static const uint64_t safeCount = static_cast<uint64_t>(1) << 33;   // values whose sum always fits
        };

        // int16: whole output steps, at most 65535 * 9, so a square is below
        // 2^39 and the product needs 64 bits.
        template<>
        struct ReconstructionTraits<int16_t>
        {
            typedef int64_t ProductType;
            typedef uint64_t SquareType;
            static const int32_t fractionBits = 0;
            static const int32_t scoreShift = 0;
            static const uint64_t safeCount = static_cast<uint64_t>(1) << 25;
        };

    } // namespace qanomaly_detail

    /**
     * Reconstruction error of an autoencoder: a network trained to copy
     * normal data through a narrow layer copies an anomaly badly, so the
     * distance between its input and its output is an anomaly score.
     *
     *   score = floor(sqrt(mean over i of e_i^2))
     *   e_i   = (input_scale / output_scale) (x_i - zx) - (y_i - zy)
     *
     * the root mean squared error in steps of the output's grid: in 1/256 of
     * a step for T = int8_t, whole steps for T = int16_t, 65535 when it is
     * larger. The input and the output are quantized on different grids, so
     * the raw values cannot be subtracted: multiplier brings the input onto
     * the output's grid first. The score fits QScoreHistogram, after a right
     * shift that leaves as many bins as the device can hold, and QAbstentionGate
     * (quncertainty.hpp); being a monotone function of the mean squared error,
     * it ranks samples exactly as the mean squared error does, up to rounding.
     *
     * multiplier        : round(2^20 input_scale / output_scale), in
     *                     [1, 2^23]; buildQReconstructionError makes it, and
     *                     the code generators write the whole object with
     *                     reconstruction=True
     * input_zero_point,
     * output_zero_point : the two grids' zero points, in T's range
     *
     * A value outside its range counts as the nearest one inside it, so that
     * no product or square can overflow.
     *
     * To score a clip of several windows by its mean squared error, pass each
     * window's total on to the next squaredError(), and the last total with
     * the number of values to score(). The total stops at UINT64_MAX,
     * which scores 65535, so a clip has no length limit.
     */
    template<typename T = int8_t>
    struct QReconstructionError
    {
        typedef qanomaly_detail::ReconstructionTraits<T> Traits;

        int32_t multiplier;
        int32_t input_zero_point;
        int32_t output_zero_point;

        // total plus the sum of e_i^2, in 1/256 of a squared output step
        // (int8_t) or squared output steps (int16_t); UINT64_MAX when it does
        // not fit.
        uint64_t squaredError(const T* input, const T* output, std::size_t n, uint64_t total = 0) const
        {
            // One check per call instead of one per value. With a 32-bit size_t
            // the count always fits for int8_t, and the fields of an object
            // that is a constant are checked by the compiler.
            const uint64_t safeCount = Traits::safeCount;
            if ((static_cast<uint64_t>(n) <= safeCount) && fieldsInRange())
            {
                return addLimited(total, sumOfSquares(input, output, n));
            }
            return squaredErrorInBlocks(input, output, n, static_cast<std::size_t>(safeCount), total);
        }

        // squaredError() of any number of values, checking the total after every
        // blockSize of them. A blockSize outside 1 to Traits::safeCount counts
        // as Traits::safeCount.
        TINYMIND_NOINLINE uint64_t squaredErrorInBlocks(const T* input, const T* output, std::size_t n, std::size_t blockSize, uint64_t total = 0) const
        {
            const QReconstructionError<T> usable = {limited(multiplier, 1, HighestMultiplier),
                                                    limited(input_zero_point, -HighestValue - 1, HighestValue),
                                                    limited(output_zero_point, -HighestValue - 1, HighestValue)};
            const uint64_t safeCount = Traits::safeCount;
            const uint64_t block = ((blockSize == 0u) || (static_cast<uint64_t>(blockSize) > safeCount))
                ? safeCount : static_cast<uint64_t>(blockSize);
            while (n > 0u)
            {
                const std::size_t count = (static_cast<uint64_t>(n) < block) ? n : static_cast<std::size_t>(block);
                total = addLimited(total, usable.sumOfSquares(input, output, count));
                input += count;
                output += count;
                n -= count;
            }
            return total;
        }

        // The score of count values whose squaredError() adds up to sum; 0
        // when count is 0.
        static uint16_t score(uint64_t sum, uint64_t count)
        {
            if (count == 0u)
            {
                return 0u;
            }
            if (count > UINT32_MAX)
            {
                if (sum == UINT64_MAX)
                {
                    return 65535u;
                }
                // Halving the sum and the count together keeps their quotient.
                while (count > UINT32_MAX)
                {
                    sum >>= 1;
                    count >>= 1;
                }
            }
            if (sum >= (count << (32 - Traits::scoreShift)))
            {
                return 65535u;
            }
            uint32_t remainder = 0;
            return static_cast<uint16_t>(
                detail::isqrt32(static_cast<uint32_t>((sum << Traits::scoreShift) / static_cast<uint32_t>(count)), remainder));
        }

        uint16_t score(const T* input, const T* output, std::size_t n) const
        {
            return score(squaredError(input, output, n), static_cast<uint64_t>(n));
        }

    private:
        enum : int32_t
        {
            HighestMultiplier = static_cast<int32_t>(1) << 23,
            HighestValue = (static_cast<int32_t>(1) << (8 * sizeof(T) - 1)) - 1
        };

        bool fieldsInRange() const
        {
            return (multiplier >= 1) && (multiplier <= HighestMultiplier) &&
                   (input_zero_point >= -HighestValue - 1) && (input_zero_point <= HighestValue) &&
                   (output_zero_point >= -HighestValue - 1) && (output_zero_point <= HighestValue);
        }

        static int32_t limited(int32_t value, int32_t lowest, int32_t highest)
        {
            return (value < lowest) ? lowest : ((value > highest) ? highest : value);
        }

        static uint64_t addLimited(uint64_t total, uint64_t sum)
        {
            return (sum > (UINT64_MAX - total)) ? UINT64_MAX : (total + sum);
        }

        // The sum of e_i^2 of at most Traits::safeCount values with every
        // field in range; both callers above see to that.
        uint64_t sumOfSquares(const T* input, const T* output, std::size_t n) const
        {
            typedef typename Traits::ProductType ProductType;
            typedef typename Traits::SquareType SquareType;
            const int32_t shift = 20 - Traits::fractionBits;
            const ProductType half = static_cast<ProductType>(1) << (shift - 1);
            uint64_t sum = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const ProductType x = static_cast<ProductType>(static_cast<int32_t>(input[i]) - input_zero_point);
                const int32_t y = (static_cast<int32_t>(output[i]) - output_zero_point) * (1 << Traits::fractionBits);
                const int32_t e = static_cast<int32_t>((x * multiplier + half) >> shift) - y;
                sum += static_cast<SquareType>(static_cast<ProductType>(e) * e);
            }
            return sum;
        }
    };

} // namespace tinymind

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include "qaffine.hpp"

#include <cmath>

namespace tinymind {

    /**
     * Build QDiagGaussianAnomaly tables from a float fit.
     *
     * means, variances : num_components x num_features, in the features' real
     *                    units (scikit-learn: means_ and covariances_ with
     *                    covariance_type "diag")
     * weights          : num_components mixture weights pi_k (weights_)
     * input_scale / input_zero_point : the features' int8 grid,
     *                    real = scale * (q - zero_point)
     * min_variance_lsb2: floor on every variance in LSB^2, so a feature that
     *                    barely moved in the fit does not dominate the score
     *                    (0.25, half an LSB, is a reasonable floor)
     *
     * Means are rounded onto the grid (so a mean is off by up to half an LSB);
     * the bias uses the floored variances. Returns false, with the outputs
     * undefined, if input_scale is not a positive finite number, if a weight
     * is negative, infinite or NaN, if a mean is not finite on the grid, if a
     * floored variance is not a positive finite number, or if
     * min_variance_lsb2 is a NaN. A weight of 0 gives a component that never
     * wins.
     */
    inline bool buildQDiagGaussianAnomaly(std::size_t num_components, std::size_t num_features,
                                          const double* means, const double* variances, const double* weights,
                                          float input_scale, int32_t input_zero_point, double min_variance_lsb2,
                                          int8_t* means_out, uint32_t* precision_out, int32_t* bias_out)
    {
        const double pi = 3.14159265358979323846;
        const double scale = static_cast<double>(input_scale);
        if (!(scale > 0.0) || !std::isfinite(scale) || std::isnan(min_variance_lsb2))
        {
            return false;
        }
        for (std::size_t k = 0; k < num_components; ++k)
        {
            if (!(weights[k] >= 0.0) || !std::isfinite(weights[k]))
            {
                return false;
            }
            double b = -std::log(weights[k]);
            for (std::size_t f = 0; f < num_features; ++f)
            {
                const std::size_t i = k * num_features + f;
                const double meanLsb = means[i] / scale;
                double varianceLsb = variances[i] / (scale * scale);
                varianceLsb = (varianceLsb < min_variance_lsb2) ? min_variance_lsb2 : varianceLsb;
                if (!std::isfinite(meanLsb) || !(varianceLsb > 0.0) || !std::isfinite(varianceLsb))
                {
                    return false;
                }
                means_out[i] = static_cast<int8_t>(detail::roundToRange(std::round(meanLsb) + input_zero_point, -128, 127));
                double p = std::round(16777216.0 / (2.0 * varianceLsb));
                p = (p > 4294967295.0) ? 4294967295.0 : ((p < 1.0) ? 1.0 : p);
                precision_out[i] = static_cast<uint32_t>(p);

                b += 0.5 * std::log(2.0 * pi * varianceLsb * scale * scale);
            }
            bias_out[k] = detail::roundToInt32(b * 256.0);
        }
        return true;
    }

    /**
     * Build QGaussianAnomaly tables from a float fit.
     *
     * means       : num_components x num_features, in the features' real
     *               units (scikit-learn: means_ with covariance_type "full")
     * covariances : num_components x num_features x num_features, row-major,
     *               in real units squared (covariances_)
     * weights     : num_components mixture weights pi_k (weights_)
     * input_scale / input_zero_point : the features' int8 grid,
     *               real = scale * (q - zero_point)
     * regularization_lsb2 : added to every variance, in LSB^2, before the
     *               factorization, so a direction the fit barely saw moving
     *               does not dominate the score (scikit-learn's reg_covar,
     *               in grid units). Features that sum to a constant leave
     *               the covariance singular and need it. 0.01 is a
     *               reasonable value for int8 features.
     * workspace   : num_features x (num_features + 1) doubles
     * whitening_out, offset_out, shift_out, bias_out : the model's tables,
     *               sized as QGaussianAnomaly documents
     *
     * Each W_k is scaled by 2^s_k, the largest power of two (up to 2^30)
     * that keeps all of its entries in int16; a mean far off the grid has its
     * offsets clamped to +-2^30. Returns false, with the outputs undefined,
     * if a regularized covariance is not positive definite and finite, if W_k
     * needs s_k < 4 (a variance below about 2^-22 LSB^2), if input_scale is
     * not a positive finite number, if a weight is negative, infinite or NaN,
     * or if a mean is not finite on the grid. A weight of 0 gives a component
     * that never wins.
     */
    inline bool buildQGaussianAnomaly(std::size_t num_components, std::size_t num_features,
                                      const double* means, const double* covariances, const double* weights,
                                      float input_scale, int32_t input_zero_point, double regularization_lsb2,
                                      double* workspace, int16_t* whitening_out, int32_t* offset_out,
                                      uint8_t* shift_out, int32_t* bias_out)
    {
        const double pi = 3.14159265358979323846;
        const double scale = static_cast<double>(input_scale);
        const std::size_t F = num_features;
        const std::size_t packed = F * (F + 1) / 2;
        double* const L = workspace;          // packed lower triangle, LSB units
        double* const W = workspace + packed; // packed lower triangle, 1/LSB
        if (!(scale > 0.0) || !std::isfinite(scale))
        {
            return false;
        }
        for (std::size_t k = 0; k < num_components; ++k)
        {
            if (!(weights[k] >= 0.0) || !std::isfinite(weights[k]))
            {
                return false;
            }
            const double* sigma = covariances + k * F * F;
            // Cholesky, Sigma / scale^2 + reg I = L L^T.
            double logDeterminant = 0.0; // of the covariance in real units
            for (std::size_t i = 0; i < F; ++i)
            {
                for (std::size_t j = 0; j <= i; ++j)
                {
                    double v = sigma[i * F + j] / (scale * scale);
                    if (i == j)
                    {
                        v += regularization_lsb2;
                    }
                    for (std::size_t m = 0; m < j; ++m)
                    {
                        v -= L[i * (i + 1) / 2 + m] * L[j * (j + 1) / 2 + m];
                    }
                    if (i == j)
                    {
                        if (!(v > 0.0) || !std::isfinite(v))
                        {
                            return false;
                        }
                        L[i * (i + 1) / 2 + i] = std::sqrt(v);
                        logDeterminant += std::log(v * scale * scale);
                    }
                    else
                    {
                        L[i * (i + 1) / 2 + j] = v / L[j * (j + 1) / 2 + j];
                    }
                }
            }
            // W = L^-1, lower triangular, by forward substitution per column.
            for (std::size_t j = 0; j < F; ++j)
            {
                W[j * (j + 1) / 2 + j] = 1.0 / L[j * (j + 1) / 2 + j];
                for (std::size_t i = j + 1; i < F; ++i)
                {
                    double v = 0.0;
                    for (std::size_t m = j; m < i; ++m)
                    {
                        v += L[i * (i + 1) / 2 + m] * W[m * (m + 1) / 2 + j];
                    }
                    W[i * (i + 1) / 2 + j] = -v / L[i * (i + 1) / 2 + i];
                }
            }
            // One scale for the whole matrix: the largest power of two (up
            // to 2^30) that keeps every entry in int16.
            double largest = 0.0;
            for (std::size_t e = 0; e < packed; ++e)
            {
                largest = (std::fabs(W[e]) > largest) ? std::fabs(W[e]) : largest;
            }
            int s = 30;
            while (s >= 4 && std::round(largest * std::ldexp(1.0, s)) > 32767.0)
            {
                --s;
            }
            if (s < 4)
            {
                return false;
            }
            int16_t* const wOut = whitening_out + k * packed;
            for (std::size_t i = 0; i < F; ++i)
            {
                double o = 0.0;
                for (std::size_t j = 0; j <= i; ++j)
                {
                    const double q = std::round(W[i * (i + 1) / 2 + j] * std::ldexp(1.0, s));
                    wOut[i * (i + 1) / 2 + j] = static_cast<int16_t>(q);
                    o += q * (means[k * F + j] / scale + input_zero_point);
                }
                // Every mean enters the row of its own feature, whose diagonal
                // entry may have rounded to 0: 0 times infinity is a NaN.
                if (!std::isfinite(o))
                {
                    return false;
                }
                const int32_t limit = static_cast<int32_t>(1) << 30;
                offset_out[k * F + i] = detail::roundToRange(o, -limit, limit);
            }
            shift_out[k] = static_cast<uint8_t>(2 * s - 7);
            const double b = -std::log(weights[k]) + 0.5 * (static_cast<double>(F) * std::log(2.0 * pi) + logDeterminant);
            bias_out[k] = detail::roundToInt32(b * 256.0);
        }
        return true;
    }

    /**
     * Build a QReconstructionError from the grids of an autoencoder's input
     * and output, real = scale * (q - zero_point). Returns false, leaving
     * out unchanged, when a scale is not a positive finite number, when the
     * input's scale is more than 8 times the output's (the output cannot
     * then cover the input's range, so the network cannot copy it), when it
     * is less than 2^-21 of it, or when a zero point is outside T's range.
     */
    template<typename T>
    inline bool buildQReconstructionError(float input_scale, int32_t input_zero_point,
                                          float output_scale, int32_t output_zero_point,
                                          QReconstructionError<T>& out)
    {
        if (!(input_scale > 0.0f) || !(output_scale > 0.0f) || !std::isfinite(input_scale) ||
            !std::isfinite(output_scale))
        {
            return false;
        }
        const int32_t lowest = -(static_cast<int32_t>(1) << (8 * sizeof(T) - 1));
        if ((input_zero_point < lowest) || (input_zero_point > -(lowest + 1)) ||
            (output_zero_point < lowest) || (output_zero_point > -(lowest + 1)))
        {
            return false;
        }
        const double m = std::floor(1048576.0 * static_cast<double>(input_scale) /
                                    static_cast<double>(output_scale) + 0.5);
        if ((m < 1.0) || (m > 8388608.0))
        {
            return false;
        }
        out.multiplier = static_cast<int32_t>(m);
        out.input_zero_point = input_zero_point;
        out.output_zero_point = output_zero_point;
        return true;
    }

} // namespace tinymind
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
