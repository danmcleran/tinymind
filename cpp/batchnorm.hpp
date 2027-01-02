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

#include "include/tinymind_mean.hpp"
#include "include/tinymind_traits.hpp"
#include "constants.hpp"
#include "include/tinymind_rounding.hpp"

#include <cstddef>
#include <cstdint>

#include "adam.hpp"
#include "widearithmetic.hpp"
#include "include/nnproperties.hpp"

namespace tinymind {
    namespace detail
    {
        // A signed integer of at least 64 bits and at least twice the word.
        template<bool Needs128>
        struct BatchNormSumType
        {
            typedef int64_t Type;
        };

#ifdef __SIZEOF_INT128__
        template<>
        struct BatchNormSumType<true>
        {
            typedef __int128_t Type;
        };
#endif // __SIZEOF_INT128__

        // BatchNorm1D's arithmetic in fixed point. An input can be further
        // from the mean than the format can express, and a variance leaves the
        // format long before that: in Q8.8 an input 11.4 from the mean has a
        // square past 127.99. Both wrapped, which left the whole batch with a
        // wrong sign and scale. The backward pass multiplies a delta by the
        // batch size, which in Q8.8 wraps for 128 samples and a delta of 1.
        // Variances therefore stay in a wider integer until the standard
        // deviation is taken (that always fits), the backward sums stay in
        // one until the input delta is formed, and what is stored in the
        // format is limited to its range. Results that fit are those of
        // QValue's own operators.
        template<typename ValueType, bool IsFloat = tinymind::is_floating_point<ValueType>::value>
        struct BatchNormArithmetic
        {
            typedef WideArithmetic<ValueType> Wide;
            typedef typename Wide::WordType WordType;
            typedef typename Wide::ProductValueType ProductValueType;
            typedef typename Wide::ProductType ProductType;
            typedef typename Wide::SumType SumType;

            // A variance in raw units.
            typedef SumType VarianceType;

            // A sum of deltas in raw units.
            typedef typename BatchNormSumType<(sizeof(ProductType) > sizeof(int64_t))>::Type DeltaSumType;

            static VarianceType fromFormat(ValueType const& variance)
            {
                return (variance.getValue() > 0) ? static_cast<VarianceType>(variance.getValue()) : static_cast<VarianceType>(0);
            }

            // The sum of squared differences from a mean.
            class SquaredDeviations
            {
            public:
                SquaredDeviations() : mSum(0)
                {
                }

                void add(ValueType const& value, ValueType const& mean)
                {
                    mSum = Wide::add(mSum, Wide::square(Wide::magnitude(value, mean)));
                }

                VarianceType over(const size_t count) const
                {
                    return static_cast<VarianceType>(mSum / static_cast<SumType>(count));
                }

            private:
                SumType mSum;
            };

            // 1 / sqrt(variance + epsilon), or the format's largest value.
            static ValueType inverseDeviation(const VarianceType variance, ValueType const& epsilon)
            {
                // A variance is at most a quarter of the format's range
                // squared, so the shifted value fits the product type.
                const ProductType n = static_cast<ProductType>(static_cast<ProductType>(variance + static_cast<VarianceType>(epsilon.getValue()))
                                                               << ValueType::NumberOfFractionalBits);
                if (n == 0)
                {
                    return Wide::narrow(static_cast<SumType>(ValueType::QFormatMaxValue()));
                }

                // Integer square root by Newton's method, as in
                // SquareRootApproximation.
                ProductType x = n;
                ProductType y = static_cast<ProductType>((x >> 1) + (x & 1));
                while (y < x)
                {
                    x = y;
                    y = static_cast<ProductType>((x + n / x) >> 1);
                }

                const ProductType one = static_cast<ProductType>(static_cast<ProductType>(1) << ValueType::NumberOfFractionalBits);

                return Wide::narrow(static_cast<SumType>(static_cast<ProductType>(one << ValueType::NumberOfFractionalBits) / x));
            }

            // (value - mean) * invStd. An unsigned format has no negative
            // values: below the mean the result is 0.
            static ValueType normalize(ValueType const& value, ValueType const& mean, ValueType const& invStd)
            {
                if ((!ValueType::IsSigned) && (value < mean))
                {
                    return ValueType(static_cast<WordType>(0));
                }

                return limit(ValueType::RoundingPolicy::round(static_cast<ProductValueType>(
                    difference(value, mean) * static_cast<ProductValueType>(invStd.getValue()))));
            }

            // gamma * normalized + beta
            static ValueType scaleAndShift(ValueType const& gamma, ValueType const& normalized, ValueType const& beta)
            {
                return limit(static_cast<ProductValueType>(product(gamma, normalized) + static_cast<ProductValueType>(beta.getValue())));
            }

            // What a running statistic loses when it is rounded, in units of
            // the product, and half a unit of the format more, so that it is
            // never negative. Without it a statistic stops changing once
            // alpha times the distance to its input is below half a unit: at
            // a momentum of 1% in Q8.8 that is at a distance of 0.17.
            typedef WordType RestType;

            static RestType noRest()
            {
                return static_cast<RestType>(static_cast<WordType>(1) << (ValueType::NumberOfFractionalBits - 1u));
            }

            // (1 - alpha) * running + alpha * value, rounded to nearest.
            static ValueType blendMean(ValueType const& running, ValueType const& value, ValueType const& alpha,
                                       ValueType const& oneMinusAlpha, RestType& rest)
            {
                return blend(running, static_cast<ProductValueType>(static_cast<ProductValueType>(alpha.getValue()) * static_cast<ProductValueType>(value.getValue())),
                             oneMinusAlpha, rest);
            }

            // The same for a variance in raw units, which can be far past the format.
            static ValueType blendVariance(ValueType const& running, const VarianceType value, ValueType const& alpha,
                                           ValueType const& oneMinusAlpha, RestType& rest)
            {
                const ProductType largest = static_cast<ProductType>(static_cast<ProductType>(1) << ((8 * sizeof(ProductType)) - 2 - ValueType::NumberOfFractionalBits));
                const ValueType positive = (running.getValue() > 0) ? running : ValueType(static_cast<WordType>(0));

                if (value > static_cast<VarianceType>(largest))
                {
                    rest = noRest();
                    return Wide::narrow(Wide::add(
                        Wide::multiply(static_cast<ProductType>(oneMinusAlpha.getValue()), static_cast<ProductType>(positive.getValue())),
                        Wide::multiply(static_cast<ProductType>(alpha.getValue()), static_cast<ProductType>(value))));
                }

                return blend(positive, static_cast<ProductValueType>(static_cast<ProductType>(alpha.getValue()) * static_cast<ProductType>(value)),
                             oneMinusAlpha, rest);
            }

            // (1 - alpha) * (value - mean)^2 in raw units: blended into the
            // variance with the weight alpha, one sample's share of it.
            static VarianceType sampleVariance(ValueType const& value, ValueType const& mean, ValueType const& oneMinusAlpha)
            {
                const WordType distance = Wide::magnitude(value, mean);
                const SumType square = static_cast<SumType>(static_cast<ProductType>(distance) * static_cast<ProductType>(distance));
                const SumType weight = static_cast<SumType>(oneMinusAlpha.getValue());
                const unsigned fraction = ValueType::NumberOfFractionalBits;

                // Exact to the last bit unless the product leaves the type.
                // The square is then so large that its last bits do not count.
                if (square <= static_cast<SumType>(static_cast<SumType>(~static_cast<SumType>(0)) >> (fraction + 1u)))
                {
                    const SumType twice = static_cast<SumType>((square * weight) >> (2u * fraction - 1u));

                    return static_cast<VarianceType>((twice >> 1) + (twice & 1u));
                }

                return static_cast<VarianceType>((square >> fraction) * weight >> fraction);
            }

            static void addDelta(DeltaSumType& sum, ValueType const& delta)
            {
                sum += static_cast<DeltaSumType>(delta.getValue());
            }

            // sum + a * b, kept far enough from the ends of the type for the
            // next product and for inputDelta().
            static void addProduct(DeltaSumType& sum, ValueType const& a, ValueType const& b)
            {
                const DeltaSumType bound = largestDeltaSum() >> 2;
                sum += static_cast<DeltaSumType>(product(a, b));
                sum = (sum > bound) ? bound : ((sum < -bound) ? -bound : sum);
            }

            static ValueType accumulate(ValueType const& gradient, const DeltaSumType sum)
            {
                return limit(static_cast<DeltaSumType>(static_cast<DeltaSumType>(gradient.getValue()) + sum));
            }

            static ValueType multiply(ValueType const& a, ValueType const& b)
            {
                return limit(product(a, b));
            }

            // scale * (count * delta - sumDelta - normalized * sumDeltaXhat)
            static ValueType inputDelta(ValueType const& scale, ValueType const& delta, const size_t count,
                                        const DeltaSumType sumDelta, ValueType const& normalized, const DeltaSumType sumDeltaXhat)
            {
                const DeltaSumType centered = static_cast<DeltaSumType>(delta.getValue()) * static_cast<DeltaSumType>(count) - sumDelta;

                return limit(multiplySum(centered - multiplySum(sumDeltaXhat, normalized), scale));
            }

        private:
            static DeltaSumType largestDeltaSum()
            {
                return static_cast<DeltaSumType>((((static_cast<DeltaSumType>(1) << (8 * sizeof(DeltaSumType) - 2)) - 1) << 1) + 1);
            }

            // sum * factor, rounded by the format's own policy. The sum is
            // split at the binary point: the whole part times the factor is
            // exact, and the fraction times the factor fits the policy's
            // type. A whole part past the bound gives a product past the
            // range of a signed format, whatever the factor (unless it is 0).
            static DeltaSumType multiplySum(const DeltaSumType sum, ValueType const& factor)
            {
                const DeltaSumType bound = largestDeltaSum() >> (8 * sizeof(WordType));
                const DeltaSumType whole = sum >> ValueType::NumberOfFractionalBits;
                const DeltaSumType fraction = sum & static_cast<DeltaSumType>((static_cast<DeltaSumType>(1) << ValueType::NumberOfFractionalBits) - 1);
                const DeltaSumType limited = (whole > bound) ? bound : ((whole < -bound - 1) ? (-bound - 1) : whole);

                return limited * static_cast<DeltaSumType>(factor.getValue())
                     + static_cast<DeltaSumType>(ValueType::RoundingPolicy::round(static_cast<ProductValueType>(
                           static_cast<ProductValueType>(fraction) * static_cast<ProductValueType>(factor.getValue()))));
            }

            static ProductValueType difference(ValueType const& a, ValueType const& b)
            {
                return static_cast<ProductValueType>(static_cast<ProductValueType>(a.getValue()) - static_cast<ProductValueType>(b.getValue()));
            }

            static ProductValueType product(ValueType const& a, ValueType const& b)
            {
                return ValueType::RoundingPolicy::round(static_cast<ProductValueType>(
                    static_cast<ProductValueType>(a.getValue()) * static_cast<ProductValueType>(b.getValue())));
            }

            static ValueType blend(ValueType const& running, const ProductValueType weighted, ValueType const& oneMinusAlpha, RestType& rest)
            {
                const ProductValueType total = static_cast<ProductValueType>(
                    static_cast<ProductValueType>(static_cast<ProductValueType>(oneMinusAlpha.getValue()) * static_cast<ProductValueType>(running.getValue()))
                    + static_cast<ProductValueType>(weighted + static_cast<ProductValueType>(rest)));
                const ProductValueType unit = static_cast<ProductValueType>(static_cast<ProductValueType>(1) << ValueType::NumberOfFractionalBits);

                rest = static_cast<RestType>(total & static_cast<ProductValueType>(unit - 1));

                return limit(static_cast<ProductValueType>(total >> ValueType::NumberOfFractionalBits));
            }

            // The nearest value the format has.
            template<typename IntegerType>
            static ValueType limit(const IntegerType value)
            {
                const IntegerType lowest = static_cast<IntegerType>(ValueType::QFormatMinValue());
                const IntegerType highest = static_cast<IntegerType>(ValueType::QFormatMaxValue());

                return ValueType(static_cast<WordType>((value < lowest) ? lowest : ((value > highest) ? highest : value)));
            }
        };

        template<typename ValueType>
        struct BatchNormArithmetic<ValueType, true>
        {
            typedef ValueType VarianceType;

            static VarianceType fromFormat(ValueType const& variance)
            {
                return variance;
            }

            class SquaredDeviations
            {
            public:
                SquaredDeviations() : mSum(0)
                {
                }

                void add(ValueType const& value, ValueType const& mean)
                {
                    const ValueType diff = value - mean;
                    mSum += diff * diff;
                }

                VarianceType over(const size_t count) const
                {
                    return mSum / static_cast<ValueType>(count);
                }

            private:
                ValueType mSum;
            };

            static ValueType inverseDeviation(const VarianceType variance, ValueType const& epsilon)
            {
                return static_cast<ValueType>(1) / SquareRootApproximation<ValueType>::sqrt(variance + epsilon);
            }

            static ValueType normalize(ValueType const& value, ValueType const& mean, ValueType const& invStd)
            {
                return (value - mean) * invStd;
            }

            static ValueType scaleAndShift(ValueType const& gamma, ValueType const& normalized, ValueType const& beta)
            {
                return gamma * normalized + beta;
            }

            struct RestType
            {
            };

            static RestType noRest()
            {
                return RestType();
            }

            static ValueType blendMean(ValueType const& running, ValueType const& value, ValueType const& alpha, ValueType const& oneMinusAlpha, RestType&)
            {
                return oneMinusAlpha * running + alpha * value;
            }

            static ValueType blendVariance(ValueType const& running, const VarianceType value, ValueType const& alpha, ValueType const& oneMinusAlpha, RestType&)
            {
                return oneMinusAlpha * running + alpha * value;
            }

            static VarianceType sampleVariance(ValueType const& value, ValueType const& mean, ValueType const& oneMinusAlpha)
            {
                const ValueType diff = value - mean;
                return oneMinusAlpha * diff * diff;
            }

            typedef ValueType DeltaSumType;

            static void addDelta(DeltaSumType& sum, ValueType const& delta)
            {
                sum += delta;
            }

            static void addProduct(DeltaSumType& sum, ValueType const& a, ValueType const& b)
            {
                sum += a * b;
            }

            static ValueType accumulate(ValueType const& gradient, const DeltaSumType sum)
            {
                return gradient + sum;
            }

            static ValueType multiply(ValueType const& a, ValueType const& b)
            {
                return a * b;
            }

            static ValueType inputDelta(ValueType const& scale, ValueType const& delta, const size_t count,
                                        const DeltaSumType sumDelta, ValueType const& normalized, const DeltaSumType sumDeltaXhat)
            {
                return scale * (delta * static_cast<ValueType>(count) - sumDelta - normalized * sumDeltaXhat);
            }
        };
    }

    /**
     * 1D batch normalization: each of the Size features is normalized with
     * its own mean and variance, then scaled and shifted by learnable
     * per-feature gamma and beta:
     *
     *   y[n][i] = gamma[i] * (x[n][i] - mean[i]) / sqrt(var[i] + epsilon) + beta[i]
     *
     * Two ways to supply the statistics:
     *
     * Mini-batch (forwardBatch / backwardBatch, 2 <= N <= MaxBatchSize).
     *   In training mode, mean[i] and var[i] (biased) are taken over the N
     *   samples of the batch, which is standard batch normalization. The
     *   running statistics are updated per feature with an exponential
     *   moving average (the variance with the unbiased N/(N-1) estimate),
     *   and backwardBatch() propagates the exact input gradient, including
     *   the terms through the batch mean and variance. In inference mode the
     *   running statistics are used.
     *
     * Single sample (forward / backward, or forwardBatch with N = 1).
     *   One sample has no batch statistics (its per-feature variance is 0),
     *   so this path normalizes with the running statistics in both modes:
     *   training and inference compute the same function. In training mode
     *   the sample then updates the running statistics (an exponentially
     *   weighted mean and variance, Finch 2009), so the normalization tracks
     *   the input distribution as samples stream in. The statistics in use
     *   for a forward pass are those before its own update, and the gradient
     *   treats them as constants: dL/dx = dL/dy * gamma / sqrt(var + epsilon).
     *   This is streaming normalization with learned affine parameters, not
     *   mini-batch batch normalization; it starts from mean 0 and variance 1.
     *
     * Gradient convention: like the rest of tinymind, deltas passed in are
     * -dL/dy, the deltas passed back are -dL/dx, the accumulated gamma/beta
     * gradients are -dL/dgamma and -dL/dbeta, and updateParameters() adds
     * learningRate * gradient.
     *
     * In fixed point, inputs can lie anywhere in the format, however far from
     * the mean, and deltas can be of any size. A normalized value, output,
     * running variance, gradient or input delta that does not fit the format
     * is stored as the format's nearest value.
     *
     * The momentum parameter controls the running average update rate
     * and is specified as an integer percentage to avoid floating-point
     * template parameters.
     *
     * @tparam ValueType        Numeric type (QValue or float/double)
     * @tparam Size             Number of features to normalize
     * @tparam MomentumPercent  Running average momentum as percentage (default 10,
     *                          meaning running_mean = 0.9 * running_mean + 0.1 * batch_mean)
     * @tparam EpsilonPercent   Epsilon for numerical stability as percentage of 1.0
     *                          (default 1, meaning epsilon = 0.01). For fixed-point,
     *                          use a value large enough to represent in the Q format.
     * @tparam MaxBatchSize     Largest N accepted by forwardBatch/backwardBatch
     *                          (default 1: single-sample streaming only). The
     *                          layer stores N * Size normalized values for backward.
     */
    template<
        typename ValueType,
        size_t Size,
        unsigned MomentumPercent = 10,
        unsigned EpsilonPercent = 1,
        size_t MaxBatchSize = 1>
    class BatchNorm1D
    {
    public:
        BatchNorm1D() : mTraining(true), mUsedBatchStatistics(false), mLastBatchSize(0)
        {
            for (size_t i = 0; i < Size; ++i)
            {
                mGamma[i] = one();
                mBeta[i] = zero();
                mRunningMean[i] = zero();
                mRunningVariance[i] = one();
                mMeanRest[i] = Arithmetic::noRest();
                mVarianceRest[i] = Arithmetic::noRest();
                mGammaGradient[i] = zero();
                mBetaGradient[i] = zero();
                mInvStd[i] = zero();
            }
            for (size_t i = 0; i < (MaxBatchSize * Size); ++i)
            {
                mNormalized[i] = zero();
            }
        }

        /**
         * Single-sample forward pass, normalized with the running statistics
         * (see the class comment). In training mode the sample then updates
         * the running statistics.
         *
         * @param input  Array of Size values
         * @param output Array of Size values
         */
        void forward(ValueType const* const input, ValueType* output)
        {
            forwardBatch(input, output, 1);
        }

        /**
         * Mini-batch forward pass over batchSize samples laid out
         * input[n * Size + i]. Training mode with batchSize >= 2 uses batch
         * statistics; otherwise the running statistics (batchSize == 1 is the
         * same as forward()). A batchSize of 0 or above MaxBatchSize is
         * ignored (nothing is written).
         */
        void forwardBatch(ValueType const* const input, ValueType* output, const size_t batchSize)
        {
            if ((batchSize == 0) || (batchSize > MaxBatchSize))
            {
                return;
            }

            const ValueType alpha = momentum();
            const ValueType oneMinusAlpha = one() - alpha;

            if ((!mTraining) || (batchSize == 1))
            {
                // Running statistics: inference, or a single sample (which
                // has no batch statistics).
                for (size_t i = 0; i < Size; ++i)
                {
                    const ValueType invStd = Arithmetic::inverseDeviation(Arithmetic::fromFormat(mRunningVariance[i]), epsilon());
                    mInvStd[i] = invStd;
                    for (size_t sample = 0; sample < batchSize; ++sample)
                    {
                        const size_t index = sample * Size + i;
                        mNormalized[index] = Arithmetic::normalize(input[index], mRunningMean[i], invStd);
                        output[index] = Arithmetic::scaleAndShift(mGamma[i], mNormalized[index], mBeta[i]);
                    }

                    // Single-sample training: the sample then updates the
                    // exponentially weighted mean and variance.
                    if (mTraining)
                    {
                        mRunningVariance[i] = Arithmetic::blendVariance(mRunningVariance[i], Arithmetic::sampleVariance(input[i], mRunningMean[i], oneMinusAlpha),
                                                                        alpha, oneMinusAlpha, mVarianceRest[i]);
                        mRunningMean[i] = Arithmetic::blendMean(mRunningMean[i], input[i], alpha, oneMinusAlpha, mMeanRest[i]);
                    }
                }

                mUsedBatchStatistics = false;
                mLastBatchSize = batchSize;
                return;
            }

            for (size_t i = 0; i < Size; ++i)
            {
                detail::MeanSum<ValueType, MaxBatchSize> sum;
                for (size_t sample = 0; sample < batchSize; ++sample)
                {
                    sum.add(input[sample * Size + i]);
                }
                const ValueType mean = sum.over(batchSize);

                typename Arithmetic::SquaredDeviations squaredDeviations;
                for (size_t sample = 0; sample < batchSize; ++sample)
                {
                    squaredDeviations.add(input[sample * Size + i], mean);
                }

                const ValueType invStd = Arithmetic::inverseDeviation(squaredDeviations.over(batchSize), epsilon());
                mInvStd[i] = invStd;

                for (size_t sample = 0; sample < batchSize; ++sample)
                {
                    const size_t index = sample * Size + i;
                    mNormalized[index] = Arithmetic::normalize(input[index], mean, invStd);
                    output[index] = Arithmetic::scaleAndShift(mGamma[i], mNormalized[index], mBeta[i]);
                }

                mRunningMean[i] = Arithmetic::blendMean(mRunningMean[i], mean, alpha, oneMinusAlpha, mMeanRest[i]);
                mRunningVariance[i] = Arithmetic::blendVariance(mRunningVariance[i], squaredDeviations.over(batchSize - 1), alpha, oneMinusAlpha, mVarianceRest[i]);
            }

            mUsedBatchStatistics = true;
            mLastBatchSize = batchSize;
        }

        /**
         * Single-sample backward pass for the preceding forward(). Accumulates
         * the gamma/beta gradients and writes the input deltas.
         *
         * @param outputDeltas Array of Size values, -dL/dy
         * @param inputDeltas  Array of Size values, -dL/dx
         */
        void backward(ValueType const* const outputDeltas, ValueType* inputDeltas)
        {
            backwardBatch(outputDeltas, inputDeltas, 1);
        }

        /**
         * Backward pass for the preceding forward()/forwardBatch() with the
         * same batchSize (any other batchSize is ignored). With batch
         * statistics, the exact gradient through
         * the batch mean and variance:
         *
         *   g = delta * gamma
         *   dx[n] = invStd / N * (N * g[n] - sum(g) - xhat[n] * sum(g * xhat))
         *
         * With running statistics (constants): dx = delta * gamma * invStd.
         */
        void backwardBatch(ValueType const* const outputDeltas, ValueType* inputDeltas, const size_t batchSize)
        {
            // The stored normalized values belong to the last forward pass.
            if (batchSize != mLastBatchSize)
            {
                return;
            }

            for (size_t i = 0; i < Size; ++i)
            {
                typename Arithmetic::DeltaSumType sumDelta = 0;
                typename Arithmetic::DeltaSumType sumDeltaXhat = 0;
                for (size_t sample = 0; sample < batchSize; ++sample)
                {
                    const size_t index = sample * Size + i;
                    Arithmetic::addDelta(sumDelta, outputDeltas[index]);
                    Arithmetic::addProduct(sumDeltaXhat, outputDeltas[index], mNormalized[index]);
                }

                mGammaGradient[i] = Arithmetic::accumulate(mGammaGradient[i], sumDeltaXhat);
                mBetaGradient[i] = Arithmetic::accumulate(mBetaGradient[i], sumDelta);

                if (mUsedBatchStatistics)
                {
                    const ValueType scale = detail::divideByCount(Arithmetic::multiply(mGamma[i], mInvStd[i]), batchSize);
                    for (size_t sample = 0; sample < batchSize; ++sample)
                    {
                        const size_t index = sample * Size + i;
                        inputDeltas[index] = Arithmetic::inputDelta(scale, outputDeltas[index], batchSize, sumDelta, mNormalized[index], sumDeltaXhat);
                    }
                }
                else
                {
                    const ValueType scale = Arithmetic::multiply(mGamma[i], mInvStd[i]);
                    for (size_t sample = 0; sample < batchSize; ++sample)
                    {
                        const size_t index = sample * Size + i;
                        inputDeltas[index] = Arithmetic::multiply(outputDeltas[index], scale);
                    }
                }
            }
        }

        /**
         * Update learnable parameters (gamma, beta) using SGD.
         *
         * @param learningRate Step size for parameter update
         */
        void updateParameters(const ValueType& learningRate)
        {
            for (size_t i = 0; i < Size; ++i)
            {
                mGamma[i] = detail::RoundedOnce<ValueType>::sumWithProduct(mGamma[i], learningRate, mGammaGradient[i]);
                mBeta[i] = detail::RoundedOnce<ValueType>::sumWithProduct(mBeta[i], learningRate, mBetaGradient[i]);

                mGammaGradient[i] = zero();
                mBetaGradient[i] = zero();
            }
        }

        void setTraining(const bool training)
        {
            mTraining = training;
        }

        bool isTraining() const
        {
            return mTraining;
        }

        ValueType getGamma(const size_t index) const { return mGamma[index]; }
        void setGamma(const size_t index, const ValueType& value) { mGamma[index] = value; }

        ValueType getBeta(const size_t index) const { return mBeta[index]; }
        void setBeta(const size_t index, const ValueType& value) { mBeta[index] = value; }

        ValueType getRunningMean(const size_t index) const { return mRunningMean[index]; }
        void setRunningMean(const size_t index, const ValueType& value)
        {
            mRunningMean[index] = value;
            mMeanRest[index] = Arithmetic::noRest();
        }


        ValueType getRunningVariance(const size_t index) const { return mRunningVariance[index]; }
        void setRunningVariance(const size_t index, const ValueType& value)
        {
            mRunningVariance[index] = value;
            mVarianceRest[index] = Arithmetic::noRest();
        }


        ValueType getGammaGradient(const size_t index) const { return mGammaGradient[index]; }
        ValueType getBetaGradient(const size_t index) const { return mBetaGradient[index]; }

        // Normalized value of feature `index` of the first (or only) sample
        // of the last forward pass.
        ValueType getNormalized(const size_t index) const { return mNormalized[index]; }
        ValueType getNormalized(const size_t sample, const size_t index) const { return mNormalized[sample * Size + index]; }

        static const size_t NumberOfFeatures = Size;
        static const size_t MaximumBatchSize = MaxBatchSize;

    private:
        typedef detail::BatchNormArithmetic<ValueType> Arithmetic;

        ValueType mGamma[Size];
        ValueType mBeta[Size];
        ValueType mRunningMean[Size];
        ValueType mRunningVariance[Size];
        typename Arithmetic::RestType mMeanRest[Size];
        typename Arithmetic::RestType mVarianceRest[Size];
        ValueType mGammaGradient[Size];
        ValueType mBetaGradient[Size];
        ValueType mInvStd[Size];
        ValueType mNormalized[MaxBatchSize * Size];
        bool mTraining;
        bool mUsedBatchStatistics;
        size_t mLastBatchSize;

        // Construct a ValueType representing the integer v. FPU-free for QValue:
        // QValue(int) treats its argument as the raw fixed-point bit pattern,
        // so we must use the (fixed, fractional) constructor instead.
        template<typename T = ValueType>
        static typename tinymind::enable_if<tinymind::is_floating_point<T>::value, T>::type
        fromInteger(const int v)
        {
            return static_cast<T>(v);
        }

        template<typename T = ValueType>
        static typename tinymind::enable_if<!tinymind::is_floating_point<T>::value, T>::type
        fromInteger(const int v)
        {
            return T(static_cast<typename T::FixedPartFieldType>(v), 0u);
        }

        static ValueType zero()
        {
            const ValueType z = fromInteger(0);
            return z;
        }

        static ValueType one()
        {
            static_assert(HoldsWholeNumber<ValueType, 1u>::result, "This Q format cannot represent 1: it needs an integer bit besides the sign.");

            const ValueType o = fromInteger(1);
            return o;
        }

        static ValueType momentum()
        {
            const ValueType m = detail::ConstantRatio<ValueType>::of(MomentumPercent, 100u);
            return m;
        }

        static ValueType epsilon()
        {
            const ValueType e = detail::ConstantRatio<ValueType>::of(EpsilonPercent, 100u);
            return e;
        }

        static_assert(Size > 0, "BatchNorm size must be > 0.");
        static_assert(MaxBatchSize > 0, "BatchNorm maximum batch size must be > 0.");
        static_assert(static_cast<uint64_t>(MaxBatchSize) <= (static_cast<uint64_t>(1) << 28), "BatchNorm maximum batch size must be <= 2^28.");
        static_assert(MomentumPercent > 0 && MomentumPercent <= 100, "Momentum percent must be in (0, 100].");
        static_assert(EpsilonPercent > 0, "Epsilon percent must be > 0.");
    };
}
