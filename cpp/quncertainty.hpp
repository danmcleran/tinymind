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

#include <cstddef>
#include <cstdint>

/*
 * Uncertainty gating for int8 (and int16) classifiers: decide, from a model's
 * own output, whether to act on a prediction or to abstain. Everything runs in
 * integer arithmetic with constant memory. The single-frame scores need no
 * trained parameters; the temporal score needs only the four weights and the
 * bias of its combiner.
 *
 *   qMarginUncertainty   the gap between the two largest logits, turned
 *                        around so that a larger score is less certain
 *   qMaxProbUncertainty  the largest softmax probability, turned around the
 *                        same way
 *   QScoreHistogram      counts scores on clean data (on the host or on the
 *                        device) and gives the split-conformal threshold for
 *                        a chosen abstention rate
 *   QStreamingQuantile   tracks a quantile of the scores seen so far, one
 *                        score at a time, with a fixed step
 *   QAbstentionGate      compares a score with a threshold and keeps a moving
 *                        average of how often it abstains
 *   QTemporalUncertainty how much the output and a feature vector change
 *                        over the last four frames, combined with the
 *                        confidence by a logistic map fitted on the host
 *                        (apps/uncertainty), as a score in [0, 255]
 *
 * qLog2Q16, qSigmoidQ16, qJensenShannonQ16 and qCosineDriftQ16 are the
 * integer pieces it is built from.
 *
 * Scores are unsigned and larger means less certain. For int8 storage a score
 * is in [0, 255]; for int16 storage in [0, 65535].
 *
 * Two ways to set the threshold:
 *
 *   * A fixed threshold from clean calibration data (QScoreHistogram). With
 *     calibration and test frames exchangeable, at most the chosen fraction
 *     of clean test frames is rejected. Under a distribution shift the
 *     abstention rate climbs above that fraction, which is itself the drift
 *     signal: QAbstentionGate's moving average reports it.
 *   * A tracked threshold (QStreamingQuantile). It follows the distribution
 *     of the scores the device sees, so the abstention rate stays near the
 *     chosen budget whatever the drift: the device abstains on its least
 *     certain frames rather than on frames less certain than clean data.
 *
 * Rates and fractions are Q16 (65536 = 1).
 *
 * Pure integer; freestanding-safe.
 */

namespace tinymind {

    namespace quncertainty_detail {

        template<typename T>
        struct ScoreTraits;

        template<>
        struct ScoreTraits<int8_t>
        {
            typedef uint8_t ScoreType;
            static const int32_t storageMax = 127;
            static const int32_t scoreMax = 255;
        };

        template<>
        struct ScoreTraits<int16_t>
        {
            typedef uint16_t ScoreType;
            static const int32_t storageMax = 32767;
            static const int32_t scoreMax = 65535;
        };

    } // namespace quncertainty_detail

    /*
     * The two largest of n >= 2 values: the score is scoreMax minus their
     * difference, so 0 when one logit is as far ahead of the rest as the
     * storage allows and scoreMax on a tie. The logits must share one grid
     * (one scale and zero point), as a layer's outputs do. The index of the
     * largest (the first, on a tie) is written to *predicted when it is not
     * null. With n < 2 there is no runner-up: the score is 0.
     */
    template<typename T>
    inline typename quncertainty_detail::ScoreTraits<T>::ScoreType
    qMarginUncertainty(const T* logits, const size_t n, size_t* predicted = 0)
    {
        typedef quncertainty_detail::ScoreTraits<T> Traits;
        typedef typename Traits::ScoreType ScoreType;

        if (n == 0)
        {
            if (predicted)
            {
                *predicted = 0;
            }
            return 0;
        }

        int32_t best = logits[0];
        int32_t second = -Traits::storageMax - 1;
        size_t bestIndex = 0;
        for (size_t i = 1; i < n; ++i)
        {
            const int32_t v = logits[i];
            if (v > best)
            {
                second = best;
                best = v;
                bestIndex = i;
            }
            else if (v > second)
            {
                second = v;
            }
        }
        if (predicted)
        {
            *predicted = bestIndex;
        }
        if (n < 2)
        {
            return 0;
        }
        return static_cast<ScoreType>(Traits::scoreMax - (best - second));
    }

    /*
     * The largest of n probabilities from a softmax: the score is storageMax
     * minus it, so 0 when the top class holds the largest value the storage
     * has. On TFLite's int8 softmax grid (scale 1/256, zero point -128) the
     * score is 255 - 256 * p_max, rounded as the softmax rounded p_max; on its
     * int16 grid (scale 1/32768, zero point 0), 32767 - 32768 * p_max, so the
     * int16 score uses only [0, 32767]. Any grid works: the score only has to
     * order frames, and it falls as p_max rises. *predicted as for the margin.
     */
    template<typename T>
    inline typename quncertainty_detail::ScoreTraits<T>::ScoreType
    qMaxProbUncertainty(const T* probabilities, const size_t n, size_t* predicted = 0)
    {
        typedef quncertainty_detail::ScoreTraits<T> Traits;
        typedef typename Traits::ScoreType ScoreType;

        int32_t best = -Traits::storageMax - 1;
        size_t bestIndex = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const int32_t v = probabilities[i];
            if (v > best)
            {
                best = v;
                bestIndex = i;
            }
        }
        if (predicted)
        {
            *predicted = bestIndex;
        }
        if (n == 0)
        {
            return 0;
        }
        return static_cast<ScoreType>(Traits::storageMax - best);
    }

    /*
     * A histogram of scores in [0, Bins - 1] (a larger score is counted in the
     * last bin), for choosing a threshold on clean data. A score whose bin
     * already holds the largest CountType value is dropped, and so is one
     * past 2^32 - 1 in all, so the counts and the total always agree. 256 bins of uint16_t take 512 bytes, enough for an int8
     * score on the device; on the host any size works.
     */
    template<size_t Bins = 256, typename CountType = uint16_t>
    struct QScoreHistogram
    {
        static_assert(Bins >= 2, "QScoreHistogram needs at least two bins");
        static_assert(Bins <= 65536, "QScoreHistogram holds scores up to 65535");

        CountType counts[Bins];
        uint32_t total;

        QScoreHistogram()
        {
            reset();
        }

        void reset()
        {
            for (size_t i = 0; i < Bins; ++i)
            {
                counts[i] = 0;
            }
            total = 0;
        }

        void add(const uint32_t score)
        {
            const size_t bin = (score < Bins) ? static_cast<size_t>(score) : (Bins - 1);
            const CountType largest = static_cast<CountType>(~static_cast<CountType>(0));
            if ((counts[bin] != largest) && (total != 0xFFFFFFFFu))
            {
                counts[bin] = static_cast<CountType>(counts[bin] + 1);
                ++total;
            }
        }

        /*
         * The split-conformal threshold for abstaining on at most a fraction
         * alpha (Q16) of clean frames: the k-th smallest calibration score,
         * k = ceil((n + 1) * (1 - alpha)). Abstain when a score is above it.
         * With exchangeable frames the chance that a clean test frame scores
         * above it is at most alpha. When k > n (too few calibration scores
         * for that alpha) there is no such score and the threshold is Bins,
         * above every score: never abstain.
         */
        uint32_t conformalThreshold(const uint32_t alphaQ16) const
        {
            const uint64_t keep = (alphaQ16 >= 65536u) ? 0u : (65536u - alphaQ16);
            const uint64_t k = ((static_cast<uint64_t>(total) + 1u) * keep + 65535u) >> 16;
            if (k == 0u)
            {
                return 0u;
            }
            if (k > total)
            {
                return static_cast<uint32_t>(Bins);
            }
            uint64_t seen = 0;
            for (size_t i = 0; i < Bins; ++i)
            {
                seen += counts[i];
                if (seen >= k)
                {
                    return static_cast<uint32_t>(i);
                }
            }
            return static_cast<uint32_t>(Bins);
        }
    };

    /*
     * A running estimate of the score that a fraction exceedQ16 (Q16) of
     * scores lies above, updated one score at a time by the stochastic
     * quantile rule: up by step * (1 - exceed) when a score is above the
     * estimate, down by step * exceed otherwise. At the fixed point a
     * fraction exceed of the scores are above it. step is in score units
     * with 8 fractional bits (256 = one score unit per frame) and exceed has
     * 16, so the estimate is kept with 24: both steps are then exact, and
     * the smallest of them still moves it. A larger step follows a change
     * faster and wanders more. Seed it with a threshold from clean data.
     */
    struct QStreamingQuantile
    {
        int64_t estimate;  // score units, 24 fractional bits, as are the rest
        int64_t up;
        int64_t down;
        int64_t ceiling;   // the largest score

        QStreamingQuantile() : estimate(0), up(0), down(0), ceiling(0)
        {
        }

        /*
         * exceedQ16 in [0, 65536]; stepQ8 in [1, 65536]; maxScore the largest
         * score (255 for int8). Returns false, leaving the tracker unchanged,
         * on an argument outside those ranges or a seed above maxScore.
         */
        bool init(const uint32_t seed, const uint32_t exceedQ16, const uint32_t stepQ8, const uint32_t maxScore)
        {
            if ((exceedQ16 > 65536u) || (stepQ8 == 0u) || (stepQ8 > 65536u) || (maxScore > 65535u) ||
                (seed > maxScore))
            {
                return false;
            }
            up = static_cast<int64_t>(static_cast<uint64_t>(stepQ8) * (65536u - exceedQ16));
            down = static_cast<int64_t>(static_cast<uint64_t>(stepQ8) * exceedQ16);
            ceiling = static_cast<int64_t>(static_cast<uint64_t>(maxScore) << 24);
            estimate = static_cast<int64_t>(static_cast<uint64_t>(seed) << 24);
            return true;
        }

        void update(const uint32_t score)
        {
            const int64_t s = static_cast<int64_t>(static_cast<uint64_t>(score) << 24);
            if (s > estimate)
            {
                estimate += up;
                if (estimate > ceiling)
                {
                    estimate = ceiling;
                }
            }
            else
            {
                estimate -= down;
                if (estimate < 0)
                {
                    estimate = 0;
                }
            }
        }

        // The estimate rounded down to a whole score.
        uint32_t threshold() const
        {
            return static_cast<uint32_t>(estimate >> 24);
        }
    };

    /*
     * Abstain when a score is above the threshold, and keep an exponential
     * moving average of the abstention rate, Q16, with weight 2^-rateShift
     * on each new frame (rateShift 6 averages over roughly 64 frames). A
     * clean-data threshold with a rate well above its alpha means the inputs
     * have drifted.
     */
    struct QAbstentionGate
    {
        uint32_t threshold;
        uint32_t rateQ16;
        uint32_t rateShift;

        QAbstentionGate() : threshold(0), rateQ16(0), rateShift(6)
        {
        }

        // rateShift in [0, 16]; false on anything larger.
        bool init(const uint32_t thresholdScore, const uint32_t shift, const uint32_t initialRateQ16 = 0)
        {
            if ((shift > 16u) || (initialRateQ16 > 65536u))
            {
                return false;
            }
            threshold = thresholdScore;
            rateShift = shift;
            rateQ16 = initialRateQ16;
            return true;
        }

        // True to abstain. Updates the moving average.
        bool abstain(const uint32_t score)
        {
            const bool out = score > threshold;
            // Each step moves the average by the distance to its target
            // divided by 2^rateShift, rounded up, so a run of equal frames
            // takes it all the way to 0 or to 65536.
            const uint32_t round = (1u << rateShift) - 1u;
            if (out)
            {
                rateQ16 += ((65536u - rateQ16) + round) >> rateShift;
            }
            else
            {
                rateQ16 -= (rateQ16 + round) >> rateShift;
            }
            return out;
        }
    };

    namespace quncertainty_detail {

        // log2(1 + k / 64) in Q16, k = 0..63 (k = 64 would be 65536).
        static const uint16_t log2MantissaQ16[64] = {
            0, 1466, 2909, 4331, 5732, 7112, 8473, 9814, 11136, 12440, 13727, 14996, 16248,
            17484, 18704, 19909, 21098, 22272, 23433, 24579, 25711, 26830, 27936, 29029, 30109,
            31178, 32234, 33279, 34312, 35334, 36346, 37346, 38336, 39316, 40286, 41246, 42196,
            43137, 44068, 44990, 45904, 46809, 47705, 48593, 49472, 50344, 51207, 52063, 52911,
            53751, 54584, 55410, 56229, 57040, 57845, 58643, 59434, 60219, 60997, 61769, 62534,
            63294, 64047, 64794};

        // 65536 / (1 + exp(-k / 4)), k = 0..32 (the last entry is z = 8).
        static const uint16_t sigmoidQ16[33] = {
            32768, 36843, 40793, 44511, 47911, 50941, 53581, 55834, 57724, 59287, 60565,
            61598, 62428, 63090, 63615, 64030, 64357, 64614, 64816, 64974, 65097, 65194,
            65269, 65328, 65374, 65410, 65438, 65459, 65476, 65489, 65500, 65508, 65514};

        // floor(sqrt(x)).
        inline uint64_t isqrt64(uint64_t x)
        {
            uint64_t root = 0;
            uint64_t bit = static_cast<uint64_t>(1) << 62;
            while (bit > x)
            {
                bit >>= 2;
            }
            while (bit != 0)
            {
                if (x >= root + bit)
                {
                    x -= root + bit;
                    root = (root >> 1) + bit;
                }
                else
                {
                    root >>= 1;
                }
                bit >>= 2;
            }
            return root;
        }

        /*
         * Copies n values less the zero point (clamped at 0) into masses
         * summing to about 65536, rounded to nearest. Returns their sum, 0
         * when every value is at or below the zero point.
         */
        template<typename T>
        inline uint32_t normalizeMasses(const T* values, const size_t n, const int32_t zeroPoint, uint32_t* masses)
        {
            uint64_t total = 0;
            for (size_t i = 0; i < n; ++i)
            {
                const int32_t v = static_cast<int32_t>(values[i]) - zeroPoint;
                total += (v > 0) ? static_cast<uint64_t>(v) : 0u;
            }
            if (total == 0u)
            {
                return 0u;
            }
            uint32_t sum = 0;
            for (size_t i = 0; i < n; ++i)
            {
                const int32_t v = static_cast<int32_t>(values[i]) - zeroPoint;
                const uint64_t a = (v > 0) ? static_cast<uint64_t>(v) : 0u;
                masses[i] = static_cast<uint32_t>(((a << 16) + (total >> 1)) / total);
                sum += masses[i];
            }
            return sum;
        }

        // Sum of a * log2(a) over masses, log2 in Q16.
        inline uint64_t massLogSum(const uint32_t* masses, const size_t n);

    } // namespace quncertainty_detail

    /*
     * log2(x) in Q16 for x >= 1 (0 for x = 0): the exponent from the leading
     * bit and the mantissa by linear interpolation in a 65-entry table. The
     * error is below 4 in Q16 (6.2e-5 in log2).
     */
    inline uint32_t qLog2Q16(const uint64_t x)
    {
        if (x <= 1u)
        {
            return 0u;
        }
        uint32_t e = 0;
        while ((e < 63u) && ((x >> (e + 1u)) != 0u))
        {
            ++e;
        }
        // Normalize to y in [2^40, 2^41): 40 fractional bits.
        const uint64_t y = (e >= 40u) ? (x >> (e - 40u)) : (x << (40u - e));
        const uint64_t f = y - (static_cast<uint64_t>(1) << 40);
        const uint32_t index = static_cast<uint32_t>(f >> 34);
        const uint32_t rest = static_cast<uint32_t>((f >> 18) & 0xFFFFu);
        const uint32_t lo = quncertainty_detail::log2MantissaQ16[index];
        const uint32_t hi = (index == 63u) ? 65536u : quncertainty_detail::log2MantissaQ16[index + 1u];
        return (e << 16) + lo + (((hi - lo) * rest + 32768u) >> 16);
    }

    inline uint64_t quncertainty_detail::massLogSum(const uint32_t* masses, const size_t n)
    {
        uint64_t sum = 0;
        for (size_t i = 0; i < n; ++i)
        {
            sum += static_cast<uint64_t>(masses[i]) * qLog2Q16(masses[i]);
        }
        return sum;
    }

    /*
     * The entropy of a mass vector in bits, Q16: log2(A) - sum(a log2 a) / A
     * for masses a summing to A. 0 when A is 0.
     */
    inline uint32_t qEntropyQ16(const uint32_t* masses, const size_t n, const uint32_t total)
    {
        if (total == 0u)
        {
            return 0u;
        }
        const uint64_t logTotal = qLog2Q16(total);
        const uint64_t mean = (quncertainty_detail::massLogSum(masses, n) + (total >> 1)) / total;
        return (mean >= logTotal) ? 0u : static_cast<uint32_t>(logTotal - mean);
    }

    /*
     * The Jensen-Shannon divergence between two probability vectors of n
     * classes, in bits, Q16: 0 for identical distributions, 65536 for ones
     * with no class in common. Each vector is read as its values less the
     * zero point (negative ones as 0) divided by their sum, so a softmax
     * output works as stored: zero point -128 on TFLite's int8 grid, 0 on its
     * int16 grid. scratch holds 3 * n masses. When either vector has no mass
     * the divergence is 0.
     */
    template<typename T>
    inline uint32_t qJensenShannonQ16(
        const T* p, const T* q, const size_t n, const int32_t zeroPoint, uint32_t* scratch)
    {
        uint32_t* const a = scratch;
        uint32_t* const b = scratch + n;
        uint32_t* const m = scratch + 2u * n;
        const uint32_t totalA = quncertainty_detail::normalizeMasses(p, n, zeroPoint, a);
        const uint32_t totalB = quncertainty_detail::normalizeMasses(q, n, zeroPoint, b);
        if ((totalA == 0u) || (totalB == 0u))
        {
            return 0u;
        }
        for (size_t i = 0; i < n; ++i)
        {
            m[i] = a[i] + b[i];
        }
        const int64_t mixed = qEntropyQ16(m, n, totalA + totalB);
        const int64_t own = (static_cast<int64_t>(qEntropyQ16(a, n, totalA)) + qEntropyQ16(b, n, totalB) + 1) >> 1;
        const int64_t jsd = mixed - own;
        return (jsd <= 0) ? 0u : ((jsd >= 65536) ? 65536u : static_cast<uint32_t>(jsd));
    }

    /*
     * How far apart two feature vectors point: (1 - cos) / 2 in Q16, 0 for
     * the same direction, 32768 at right angles, 65536 for opposite ones.
     * Values are read less the zero point. When a vector is all zero point
     * the drift is 32768, or 0 when both are.
     */
    template<typename T>
    inline uint32_t qCosineDriftQ16(const T* a, const T* b, const size_t n, const int32_t zeroPoint)
    {
        int64_t dot = 0;
        uint64_t normA = 0;
        uint64_t normB = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const int64_t x = static_cast<int64_t>(a[i]) - zeroPoint;
            const int64_t y = static_cast<int64_t>(b[i]) - zeroPoint;
            dot += x * y;
            normA += static_cast<uint64_t>(x * x);
            normB += static_cast<uint64_t>(y * y);
        }
        if ((normA == 0u) || (normB == 0u))
        {
            return (normA == normB) ? 0u : 32768u;
        }
        // Keep the product of the norms inside 62 bits, and so
        // |dot| * 2^k * 65536 below 2^47.
        while ((normA >= (static_cast<uint64_t>(1) << 31)) || (normB >= (static_cast<uint64_t>(1) << 31)))
        {
            normA >>= 2;
            normB >>= 2;
            dot /= 4;
        }
        // Scale the product up by 4^k into [2^60, 2^62) so the integer
        // square root keeps its precision; the dot product follows by 2^k.
        uint64_t product = normA * normB;
        uint32_t k = 0;
        while (product < (static_cast<uint64_t>(1) << 60))
        {
            product <<= 2;
            ++k;
        }
        const uint64_t length = quncertainty_detail::isqrt64(product);
        int64_t cosQ16 = (dot * (static_cast<int64_t>(1) << k) * 65536) / static_cast<int64_t>(length);
        if (cosQ16 > 65536)
        {
            cosQ16 = 65536;
        }
        else if (cosQ16 < -65536)
        {
            cosQ16 = -65536;
        }
        return static_cast<uint32_t>((65536 - cosQ16) >> 1);
    }

    /*
     * The logistic function of z (Q12, so 4096 is 1) in Q16, by linear
     * interpolation in a table at steps of 1/4 up to |z| = 8 and its value at
     * 8 beyond. The error is below 1e-3.
     */
    inline uint32_t qSigmoidQ16(const int32_t zQ12)
    {
        const uint32_t magnitude = (zQ12 < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(zQ12))
                                              : static_cast<uint32_t>(zQ12);
        uint32_t s;
        if (magnitude >= (32u << 10))
        {
            s = quncertainty_detail::sigmoidQ16[32];
        }
        else
        {
            const uint32_t index = magnitude >> 10;
            const uint32_t rest = magnitude & 1023u;
            const uint32_t lo = quncertainty_detail::sigmoidQ16[index];
            const uint32_t hi = quncertainty_detail::sigmoidQ16[index + 1u];
            s = lo + (((hi - lo) * rest + 512u) >> 10);
        }
        return (zQ12 < 0) ? (65536u - s) : s;
    }

    /*
     * Temporal uncertainty in the manner of TCUQ (Temporal-Consistency
     * Uncertainty Quantification): how much a classifier's output and
     * features change across the last few frames, combined with how sure
     * the current frame is, by a logistic map fitted on the host
     * (apps/uncertainty). Four features, each Q16 in [0, 65536]:
     *
     *   disagreement  Jensen-Shannon divergence between this frame's
     *                 probabilities and those 1, 2 and 4 frames back
     *   drift         cosine drift of the feature vector at the same lags
     *                 (0 when Features is 0)
     *   flips         how often the predicted class differs at those lags
     *   confidence    1 - the largest probability, or a single-frame score
     *                 the caller passes instead (see observe())
     *
     * Lags 1, 2 and 4 are weighted 4, 2 and 1 (1/lag); while fewer than four
     * frames are held only the lags present count, and on the first frame
     * the three temporal features are 0. The score is round(255 * sigmoid(z)),
     * z = bias + sum(weight * feature), weights and bias Q12, so it plugs
     * into QScoreHistogram<256> and QAbstentionGate like the single-frame
     * scores. Without a fitted combiner init() sets weights of 2 and a bias
     * of -4, a score rising with the mean of the four features.
     *
     * Probabilities are a softmax output as stored (T int8_t or int16_t,
     * with its zero point); features any int8 or int16 layer output with
     * its zero point. Memory: four frames of Classes + Features values, and
     * 3 * Classes uint32 of scratch.
     */
    template<size_t Classes, size_t Features = 0, typename T = int8_t>
    struct QTemporalUncertainty
    {
        static_assert(Classes >= 2, "QTemporalUncertainty needs at least two classes");
        // predicted holds each frame's class index in 16 bits.
        static_assert(Classes <= 65536u, "QTemporalUncertainty: at most 65536 classes");

        static const size_t Depth = 4;
        static const size_t FeatureCount = 4;
        static const size_t FeatureStorage = (Features == 0) ? 1 : Features;
        // observe()'s default: the confidence is 1 - p_max.
        static const uint32_t kConfidenceFromProbabilities = 0xFFFFFFFFu;

        struct Scores
        {
            uint32_t disagreement;
            uint32_t drift;
            uint32_t flips;
            uint32_t confidence;
        };

        T probabilities[Depth][Classes];
        T features[Depth][FeatureStorage];
        uint16_t predicted[Depth];
        uint32_t scratch[3 * Classes];
        size_t held;
        size_t newest;
        int32_t probabilityZeroPoint;
        int32_t featureZeroPoint;
        int32_t weightsQ12[FeatureCount];
        int32_t biasQ12;

        QTemporalUncertainty()
        {
            init(0, 0);
        }

        void init(const int32_t probabilityZero, const int32_t featureZero)
        {
            probabilityZeroPoint = probabilityZero;
            featureZeroPoint = featureZero;
            for (size_t i = 0; i < FeatureCount; ++i)
            {
                weightsQ12[i] = 2 * 4096;
            }
            biasQ12 = -4 * 4096;
            reset();
        }

        // A combiner from the host fitter: weights for disagreement, drift,
        // flips and confidence, and the bias, all Q12.
        void setCombiner(const int32_t* weights, const int32_t bias)
        {
            for (size_t i = 0; i < FeatureCount; ++i)
            {
                weightsQ12[i] = weights[i];
            }
            biasQ12 = bias;
        }

        // Forget the history (a new stream).
        void reset()
        {
            held = 0;
            newest = 0;
            for (size_t i = 0; i < 3 * Classes; ++i)
            {
                scratch[i] = 0;
            }
            for (size_t d = 0; d < Depth; ++d)
            {
                predicted[d] = 0;
                for (size_t i = 0; i < Classes; ++i)
                {
                    probabilities[d][i] = 0;
                }
                for (size_t i = 0; i < FeatureStorage; ++i)
                {
                    features[d][i] = 0;
                }
            }
        }

        /*
         * The four features for this frame against the frames held, then
         * this frame joins the history. featureValues may be null when
         * Features is 0. *predictedClass, when not null, gets the first
         * largest probability's index. confidenceQ16, when not
         * kConfidenceFromProbabilities, replaces 1 - p_max as the
         * confidence feature (clamped to 65536): pass a sharper
         * single-frame score, such as the logit margin
         * qMarginUncertainty(logits, n) * 257 for int8 logits. A
         * softmax output on the int8 grid saturates near p_max = 1, so
         * the margin on the logits usually ranks frames better.
         */
        Scores observe(const T* probabilityValues, const T* featureValues, size_t* predictedClass = 0,
                       const uint32_t confidenceQ16 = kConfidenceFromProbabilities)
        {
            static const size_t lags[3] = {1, 2, 4};
            static const uint32_t lagWeights[3] = {4, 2, 1};

            int32_t best = static_cast<int32_t>(probabilityValues[0]);
            size_t bestIndex = 0;
            int64_t total = 0;
            for (size_t i = 0; i < Classes; ++i)
            {
                const int32_t v = static_cast<int32_t>(probabilityValues[i]);
                if (v > best)
                {
                    best = v;
                    bestIndex = i;
                }
                const int32_t mass = v - probabilityZeroPoint;
                total += (mass > 0) ? mass : 0;
            }
            const int32_t bestMass = best - probabilityZeroPoint;
            if (predictedClass)
            {
                *predictedClass = bestIndex;
            }

            Scores s;
            s.confidence = (confidenceQ16 != kConfidenceFromProbabilities)
                               ? ((confidenceQ16 > 65536u) ? 65536u : confidenceQ16)
                           : (total == 0) ? 65536u
                                        : static_cast<uint32_t>(
                                              (static_cast<uint64_t>(total - ((bestMass > 0) ? bestMass : 0)) * 65536u +
                                               static_cast<uint64_t>(total >> 1)) /
                                              static_cast<uint64_t>(total));

            uint64_t disagreement = 0;
            uint64_t drift = 0;
            uint64_t flips = 0;
            uint32_t weightSum = 0;
            for (size_t l = 0; l < 3; ++l)
            {
                if (lags[l] > held)
                {
                    break;
                }
                const size_t slot = (newest + Depth - (lags[l] - 1u)) % Depth;
                weightSum += lagWeights[l];
                disagreement += static_cast<uint64_t>(lagWeights[l]) *
                                qJensenShannonQ16(probabilityValues, probabilities[slot], Classes,
                                                  probabilityZeroPoint, scratch);
                if ((Features != 0) && featureValues)
                {
                    drift += static_cast<uint64_t>(lagWeights[l]) *
                             qCosineDriftQ16(featureValues, features[slot], Features, featureZeroPoint);
                }
                if (predicted[slot] != bestIndex)
                {
                    flips += static_cast<uint64_t>(lagWeights[l]) * 65536u;
                }
            }
            if (weightSum == 0u)
            {
                s.disagreement = 0u;
                s.drift = 0u;
                s.flips = 0u;
            }
            else
            {
                const uint64_t half = weightSum >> 1;
                s.disagreement = static_cast<uint32_t>((disagreement + half) / weightSum);
                s.drift = static_cast<uint32_t>((drift + half) / weightSum);
                s.flips = static_cast<uint32_t>((flips + half) / weightSum);
            }

            newest = (held == 0) ? 0u : ((newest + 1u) % Depth);
            for (size_t i = 0; i < Classes; ++i)
            {
                probabilities[newest][i] = probabilityValues[i];
            }
            if ((Features != 0) && featureValues)
            {
                for (size_t i = 0; i < Features; ++i)
                {
                    features[newest][i] = featureValues[i];
                }
            }
            predicted[newest] = static_cast<uint16_t>(bestIndex);
            if (held < Depth)
            {
                ++held;
            }
            return s;
        }

        // The combiner's logit for a set of features, Q12.
        int32_t logitQ12(const Scores& s) const
        {
            const int64_t sum = static_cast<int64_t>(weightsQ12[0]) * s.disagreement +
                                static_cast<int64_t>(weightsQ12[1]) * s.drift +
                                static_cast<int64_t>(weightsQ12[2]) * s.flips +
                                static_cast<int64_t>(weightsQ12[3]) * s.confidence;
            // Round half away from zero, the same on every compiler.
            const int64_t scaled = (sum >= 0) ? ((sum + 32768) >> 16) : -((-sum + 32768) >> 16);
            int64_t z = scaled + biasQ12;
            if (z > 0x7FFFFFFF)
            {
                z = 0x7FFFFFFF;
            }
            else if (z < -0x7FFFFFFF)
            {
                z = -0x7FFFFFFF;
            }
            return static_cast<int32_t>(z);
        }

        // The score in [0, 255]: larger is less certain.
        uint8_t score(const Scores& s) const
        {
            return static_cast<uint8_t>((qSigmoidQ16(logitQ12(s)) * 255u + 32768u) >> 16);
        }

        // observe() then score().
        uint8_t update(const T* probabilityValues, const T* featureValues, size_t* predictedClass = 0,
                       const uint32_t confidenceQ16 = kConfidenceFromProbabilities)
        {
            return score(observe(probabilityValues, featureValues, predictedClass, confidenceQ16));
        }
    };

#if TINYMIND_CPLUSPLUS < 201703L
    template<size_t Classes, size_t Features, typename T>
    const size_t QTemporalUncertainty<Classes, Features, T>::Depth;
    template<size_t Classes, size_t Features, typename T>
    const size_t QTemporalUncertainty<Classes, Features, T>::FeatureCount;
    template<size_t Classes, size_t Features, typename T>
    const size_t QTemporalUncertainty<Classes, Features, T>::FeatureStorage;
    template<size_t Classes, size_t Features, typename T>
    const uint32_t QTemporalUncertainty<Classes, Features, T>::kConfidenceFromProbabilities;
#endif

} // namespace tinymind
