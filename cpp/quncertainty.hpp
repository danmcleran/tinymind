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
 * integer arithmetic with constant memory; nothing needs extra trained
 * parameters.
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
     * fraction exceed of the scores are above it. The estimate is kept with
     * 8 fractional bits; step is in score units with 8 fractional bits
     * (256 = one score unit per frame). A larger step follows a change
     * faster and wanders more. Seed it with a threshold from clean data.
     */
    struct QStreamingQuantile
    {
        int32_t estimate;  // score units, 8 fractional bits
        int32_t up;
        int32_t down;
        int32_t ceiling;   // the largest score, 8 fractional bits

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
            up = static_cast<int32_t>((static_cast<uint64_t>(stepQ8) * (65536u - exceedQ16) + 32768u) >> 16);
            down = static_cast<int32_t>((static_cast<uint64_t>(stepQ8) * exceedQ16 + 32768u) >> 16);
            ceiling = static_cast<int32_t>(maxScore << 8);
            estimate = static_cast<int32_t>(seed << 8);
            return true;
        }

        void update(const uint32_t score)
        {
            const int32_t s = static_cast<int32_t>(((score > 65535u) ? 65535u : score) << 8);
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
            return static_cast<uint32_t>(estimate) >> 8;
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

} // namespace tinymind
