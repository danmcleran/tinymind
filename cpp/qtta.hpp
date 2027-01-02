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
#include "include/tinymind_mean.hpp"
#include "qaffine.hpp"
#include "qexactsum.hpp"
#include "qconv2d.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"

#include <cstddef>
#include <cstdint>

/*
 * Forward-only test-time adaptation for int8 convolutions: per-channel
 * statistic recalibration in the manner of FORGE (Rehan et al., "FORGE:
 * Forward-Only Test-Time Adaptation for Integer-Only Vision Models on
 * Microcontrollers", TMLR 2026, arXiv 2609.01683), done entirely in integer
 * arithmetic.
 *
 * A convolution whose BatchNorm was folded into it no longer renormalizes
 * its output when the input distribution moves (a sensor's gain or offset
 * drifts, the lighting changes, the microphone is swapped). FORGE restores
 * that: it keeps a running per-channel mean and variance of the folded
 * conv's output and maps it back onto the statistics the channel had on
 * clean data,
 *
 *     y' = (y - running_mean) * sqrt(target_var / running_var) + target_mean,
 *
 * with no gradients and no weight updates. The paper's reference firmware
 * does this in float on dequantized activations, after a conv that runs
 * without its ReLU clamp. Here it is done the integer way instead:
 *
 *   - The statistics are taken on the int32 accumulator (bias included),
 *     before the requantizer clamps it. A fused ReLU therefore does not
 *     bias them, and imported TFLite or ONNX models, whose ReLU is always
 *     fused, work unchanged.
 *   - The correction is a per-channel affine map of the accumulator,
 *     acc' = a * (acc - running_mean) + target_mean, which folds exactly
 *     into each channel's requantizer and bias:
 *
 *         multiplier' * 2^-shift' = (multiplier * 2^-shift) * a
 *         bias'                   = bias + target_mean / a - running_mean
 *
 *     The layer then runs its usual kernel (SIMD paths included) on the
 *     adapted requantizers and biases; nothing in the forward pass changes.
 *   - The statistics come from a separate scalar pass over every
 *     PixelStep-th output pixel. That costs roughly 1/PixelStep of the
 *     layer's multiply-accumulates while adapting, and nothing otherwise.
 *   - The targets are measured, not taken from BatchNorm's gamma and beta:
 *     QTTACalibrator runs the same estimator over clean frames (on the host
 *     or on the device). The running statistics average per-frame means and
 *     per-frame variances, and the targets do the same, so a clean stream
 *     leaves the layer where it was and no between-frame variance term is
 *     left over at a batch size of 1.
 *
 * Supported layers: QConv2DPerChannel, QDepthwiseConv2D and
 * QPointwiseConv2DPerChannel with int32 accumulators (one requantizer per
 * channel, which is what the importers emit for TFLite and ONNX models).
 *
 * Use, per adapted layer:
 *
 *     // once, from clean data (any number of frames):
 *     tinymind::QTTACalibrator<Conv, 4> calib;
 *     calib.reset();
 *     for (each clean frame) calib.observe(conv, frameInput);
 *
 *     // on the device:
 *     tinymind::QTTAAdapter<Conv, 4> tta;      // in RAM
 *     tta.attach(conv, calib.targets, 7);       // momentum 2^-7
 *     for (each frame)
 *     {
 *         tta.observe(conv, input);             // before conv.forward
 *         tta.update();                         // every frame, or less often
 *         conv.forward(input, output);
 *     }
 *
 * attach() points the layer's requantizers and biases at the adapter's RAM
 * copies, so the layer object itself must be writable. For a layer that is
 * not (a generated model's layers are constexpr), init() takes the source
 * parameters without touching the layer, and the caller runs a copy of the
 * layer pointed at requantizers and biases; the code generators' adapt=
 * option (--adapt in the TFLite importer) writes exactly that. Observe the
 * layers in forward order, each on the input it is about to receive: a
 * layer's statistics are those of its source parameters, so adapting it
 * changes only what the following layers see. reset() returns the layer to
 * its source parameters and the statistics to the targets.
 *
 * FORGE's results (ResNet-20 on CIFAR-10-C at severity 5: 50.4% to 71.3%)
 * were measured with a batch of 64 images per update; with one frame per
 * update its momentum, 0.1 per batch of 64, corresponds to about 1/640 per
 * frame (momentum shift 9). Its reference firmware uses 0.01 per image
 * (about shift 7). Adaptation can hurt a stream that has not shifted; the
 * paper gates it on whether it raises the classifier's mean top-1
 * confidence over a first window of frames, which an application can do
 * with two adapters' outputs or by comparing confidence before and after
 * attach().
 *
 * Numeric range: the accumulators may take any int32 value, whatever the
 * channel's running mean. A variance of 2^55 or more, a standard deviation of
 * about 1.9 * 10^8, does not fit var_q8 and is held at INT64_MAX. The adapted
 * scale a is clamped to [1/16, 8]: a channel whose running variance collapses
 * to zero would otherwise get an unbounded gain. A channel whose target
 * variance is zero (a dead channel) keeps its source parameters.
 *
 * Memory: the adapter holds, per channel, a Requantizer, an int32 bias, two
 * int64 statistics and the two int32 remainders of their updates, without
 * which a small momentum would stop a statistic short of its input; the
 * targets hold two int64 values per channel.
 * Everything is integer; no FPU, <cmath> or heap is needed.
 */

namespace tinymind {

    /**
     * Per-channel clean-data statistics of a layer's int32 accumulator:
     * mean_q16 is the mean of per-frame means with 16 fractional bits, and
     * var_q8 the mean of per-frame variances with 8 fractional bits.
     */
    template<std::size_t Channels>
    struct QTTATargets
    {
        int64_t mean_q16[Channels];
        int64_t var_q8[Channels];
    };

    namespace detail {

        /**
         * Describes how to recompute one channel's accumulator at one output
         * pixel for each supported layer. Specialized below.
         */
        template<typename Layer>
        struct TTALayer;

        template<typename I, typename W, typename O,
                 std::size_t H_, std::size_t W_, std::size_t C_, std::size_t KH_, std::size_t KW_,
                 std::size_t SH_, std::size_t SW_, std::size_t F_,
                 std::size_t PT_, std::size_t PB_, std::size_t PL_, std::size_t PR_>
        struct TTALayer<QConv2DPerChannel<I, W, int32_t, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_> >
        {
            typedef QConv2DPerChannel<I, W, int32_t, O, H_, W_, C_, KH_, KW_, SH_, SW_, F_, PT_, PB_, PL_, PR_> Layer;
            typedef I InputType;
            typedef O OutputType;
            static constexpr std::size_t Channels = F_;
            static constexpr std::size_t OutputPixels = Layer::OutputHeight * Layer::OutputWidth;

            static int32_t accumulate(const Layer& layer, const InputType* input, std::size_t pixel,
                                      std::size_t channel, int32_t bias)
            {
                const std::size_t oh = pixel / Layer::OutputWidth;
                const std::size_t ow = pixel % Layer::OutputWidth;
                const int32_t zeroPoint = static_cast<int32_t>(layer.input_zero_point);
                const W* const filter = layer.weights + channel * Layer::WeightsPerFilter;
                typename ProductSumType<I, W, int32_t, Layer::WeightsPerFilter>::type acc = 0;
                for (std::size_t kh = 0; kh < KH_; ++kh)
                {
                    const std::size_t ihPadded = oh * SH_ + kh;
                    if ((ihPadded < PT_) || (ihPadded - PT_ >= H_))
                    {
                        continue;
                    }
                    const std::size_t ih = ihPadded - PT_;
                    for (std::size_t kw = 0; kw < KW_; ++kw)
                    {
                        const std::size_t iwPadded = ow * SW_ + kw;
                        if ((iwPadded < PL_) || (iwPadded - PL_ >= W_))
                        {
                            continue;
                        }
                        const std::size_t iw = iwPadded - PL_;
                        const InputType* const x = input + (ih * W_ + iw) * C_;
                        const W* const w = filter + (kh * KW_ + kw) * C_;
                        for (std::size_t c = 0; c < C_; ++c)
                        {
                            acc += (static_cast<int32_t>(x[c]) - zeroPoint) * static_cast<int32_t>(w[c]);
                        }
                    }
                }
                return addBias<int32_t>(static_cast<int64_t>(acc), bias);
            }
        };

        template<typename I, typename W, typename O,
                 std::size_t H_, std::size_t W_, std::size_t C_, std::size_t KH_, std::size_t KW_,
                 std::size_t SH_, std::size_t SW_,
                 std::size_t PT_, std::size_t PB_, std::size_t PL_, std::size_t PR_>
        struct TTALayer<QDepthwiseConv2D<I, W, int32_t, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_> >
        {
            typedef QDepthwiseConv2D<I, W, int32_t, O, H_, W_, C_, KH_, KW_, SH_, SW_, PT_, PB_, PL_, PR_> Layer;
            typedef I InputType;
            typedef O OutputType;
            static constexpr std::size_t Channels = C_;
            static constexpr std::size_t OutputPixels = Layer::OutputHeight * Layer::OutputWidth;

            static int32_t accumulate(const Layer& layer, const InputType* input, std::size_t pixel,
                                      std::size_t channel, int32_t bias)
            {
                typedef typename Layer::WeightAccess Access;
                const std::size_t oh = pixel / Layer::OutputWidth;
                const std::size_t ow = pixel % Layer::OutputWidth;
                const int32_t zeroPoint = static_cast<int32_t>(layer.input_zero_point);
                typename ProductSumType<I, W, int32_t, Layer::WeightsPerChannel>::type acc = 0;
                for (std::size_t kh = 0; kh < KH_; ++kh)
                {
                    const std::size_t ihPadded = oh * SH_ + kh;
                    if ((ihPadded < PT_) || (ihPadded - PT_ >= H_))
                    {
                        continue;
                    }
                    const std::size_t ih = ihPadded - PT_;
                    for (std::size_t kw = 0; kw < KW_; ++kw)
                    {
                        const std::size_t iwPadded = ow * SW_ + kw;
                        if ((iwPadded < PL_) || (iwPadded - PL_ >= W_))
                        {
                            continue;
                        }
                        const std::size_t iw = iwPadded - PL_;
                        const int32_t x = static_cast<int32_t>(input[(ih * W_ + iw) * C_ + channel]);
                        const int32_t w = static_cast<int32_t>(
                            Access::at(layer.weights, (channel * KH_ + kh) * KW_ + kw));
                        acc += (x - zeroPoint) * w;
                    }
                }
                return addBias<int32_t>(static_cast<int64_t>(acc), bias);
            }
        };

        template<typename I, typename W, typename O,
                 std::size_t H_, std::size_t W_, std::size_t C_, std::size_t F_>
        struct TTALayer<QPointwiseConv2DPerChannel<I, W, int32_t, O, H_, W_, C_, F_> >
        {
            typedef QPointwiseConv2DPerChannel<I, W, int32_t, O, H_, W_, C_, F_> Layer;
            typedef I InputType;
            typedef O OutputType;
            static constexpr std::size_t Channels = F_;
            static constexpr std::size_t OutputPixels = H_ * W_;

            static int32_t accumulate(const Layer& layer, const InputType* input, std::size_t pixel,
                                      std::size_t channel, int32_t bias)
            {
                const int32_t zeroPoint = static_cast<int32_t>(layer.input_zero_point);
                const InputType* const x = input + pixel * C_;
                const W* const w = layer.weights + channel * C_;
                typename ProductSumType<I, W, int32_t, C_>::type acc = 0;
                for (std::size_t c = 0; c < C_; ++c)
                {
                    acc += (static_cast<int32_t>(x[c]) - zeroPoint) * static_cast<int32_t>(w[c]);
                }
                return addBias<int32_t>(static_cast<int64_t>(acc), bias);
            }
        };

        /** |x| of an int64 as uint64, defined for INT64_MIN. */
        inline uint64_t ttaMagnitude(int64_t x)
        {
            return (x < 0) ? (static_cast<uint64_t>(0) - static_cast<uint64_t>(x)) : static_cast<uint64_t>(x);
        }

        /** x * 2^-k rounded half away from zero, without shifting a negative value. */
        inline int64_t ttaShiftRound(int64_t x, uint32_t k)
        {
            if (k == 0u)
            {
                return x;
            }
            const uint64_t m = (ttaMagnitude(x) + (static_cast<uint64_t>(1) << (k - 1u))) >> k;
            return (x < 0) ? -static_cast<int64_t>(m) : static_cast<int64_t>(m);
        }

        /**
         * One step of a moving average with weight 2^-k: x * 2^-k rounded to
         * nearest, with the remainder kept in rest and added to the next
         * step, as runningMeanStep() does for a division. k is at most 30.
         */
        inline int64_t ttaMovingStep(int64_t x, uint32_t k, int32_t& rest)
        {
            const uint64_t magnitude = ttaMagnitude(x);
            const int64_t n = static_cast<int64_t>(1) << k;
            const int64_t half = n >> 1;
            const int64_t quotient = static_cast<int64_t>(magnitude >> k);
            const int64_t remainder = static_cast<int64_t>(magnitude & static_cast<uint64_t>(n - 1));
            const int64_t sum = ((x < 0) ? -remainder : remainder) + static_cast<int64_t>(rest);
            const int64_t carry = (sum > half) ? 1 : ((sum < -half) ? -1 : 0);

            rest = static_cast<int32_t>(sum - carry * n);

            return ((x < 0) ? -quotient : quotient) + carry;
        }

        /** n / d rounded half away from zero, d > 0. */
        inline int64_t ttaDivRound(int64_t n, uint64_t d)
        {
            const uint64_t m = (ttaMagnitude(n) + d / 2u) / d;
            return (n < 0) ? -static_cast<int64_t>(m) : static_cast<int64_t>(m);
        }

        /** floor(sqrt(x)), bit by bit: no division, so it stays cheap on Cortex-M0+. */
        inline uint64_t ttaSqrt(uint64_t x)
        {
            uint64_t root = 0;
            uint64_t bit = static_cast<uint64_t>(1) << 62;
            while (bit > x)
            {
                bit >>= 2;
            }
            while (bit != 0u)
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

        inline int32_t ttaSaturate32(int64_t x)
        {
            return (x > static_cast<int64_t>(INT32_MAX)) ? INT32_MAX
                 : ((x < static_cast<int64_t>(INT32_MIN)) ? INT32_MIN : static_cast<int32_t>(x));
        }

        /** A Q16 mean limited to those int32 accumulators can have; out of line to keep reset() small. */
        TINYMIND_NOINLINE inline int64_t ttaLimitMean(int64_t mean_q16)
        {
            const int64_t lowest = static_cast<int64_t>(INT32_MIN) * 65536;
            const int64_t highest = static_cast<int64_t>(INT32_MAX) * 65536;
            return (mean_q16 > highest) ? highest : ((mean_q16 < lowest) ? lowest : mean_q16);
        }

        /**
         * The quotient of carries * 2^64 + squares - whole * factor by count,
         * less its lower 32 bits; the rest of the dividend is left in around.
         * The difference is not negative and the quotient fits 64 bits. Only a
         * sum of squares of 2^64 or more gets here, so this is out of line.
         */
        TINYMIND_NOINLINE inline uint64_t ttaWideQuotient(uint64_t squares, uint32_t carries, uint32_t whole,
                                                          uint64_t factor, uint32_t count, uint64_t& around)
        {
            const uint64_t lowProduct = static_cast<uint64_t>(whole) * static_cast<uint32_t>(factor);
            const uint64_t highProduct = static_cast<uint64_t>(whole) * static_cast<uint32_t>(factor >> 32)
                                       + (lowProduct >> 32);
            const uint64_t product = whole * factor;
            const uint64_t difference = squares - product;
            const uint64_t over = carries - (highProduct >> 32) - ((squares < product) ? 1u : 0u);
            const uint64_t high = (over << 32) + (difference >> 32);
            around = ((high % count) << 32) + static_cast<uint32_t>(difference);
            return (high / count) << 32;
        }

        /**
         * The mean (Q16) and variance (Q8) of count deviations, each below
         * 2^32 in magnitude, from their sum and the sum of their squares,
         * which is carries * 2^64 + squares. count is 1 to 2^31. The variance
         * is right to a unit of Q8 however far the mean is from 0, and
         * INT64_MAX when it does not fit.
         */
        inline void ttaMeanAndVariance(int64_t sum, uint64_t squares, uint32_t carries, uint32_t count,
                                       int64_t& mean_q16, int64_t& var_q8)
        {
            const uint64_t half = count / 2u;
            // The mean's magnitude: whole + part / count, or in Q16
            // whole * 2^16 + part_q16.
            const uint64_t sumMag = ttaMagnitude(sum);
            const uint32_t whole = static_cast<uint32_t>(sumMag / count);
            const uint32_t part = static_cast<uint32_t>(sumMag % count);
            const uint64_t part_q16 = (static_cast<uint64_t>(part) * 65536u + half) / count;
            const uint64_t meanMag = static_cast<uint64_t>(whole) * 65536u + part_q16;
            mean_q16 = (sum < 0) ? -static_cast<int64_t>(meanMag) : static_cast<int64_t>(meanMag);

            // Squares around whole instead of 0: their sum is smaller by
            // whole * factor, exactly.
            const uint64_t factor = sumMag + part;
            uint64_t around = squares - whole * factor;
            uint64_t square = (carries == 0u) ? 0u : ttaWideQuotient(squares, carries, whole, factor, count, around);
            square += around / count;
            const uint64_t rest = around % count;

            // From a mean square of 2^55 on, the variance does not fit in Q8.
            if (square >= (static_cast<uint64_t>(1) << 55))
            {
                var_q8 = INT64_MAX;
                return;
            }

            // The variance is that mean square less (part / count)^2.
            const uint64_t square_q8 = square * 256u + (rest * 256u + half) / count;
            const uint64_t part_q8 = (part_q16 * part_q16 + 8388608u) >> 24;
            const uint64_t variance = (square_q8 > part_q8) ? (square_q8 - part_q8) : 0u;
            var_q8 = (variance > static_cast<uint64_t>(INT64_MAX)) ? INT64_MAX : static_cast<int64_t>(variance);
        }

        /**
         * ttaMeanAndVariance() for a constant count, which turns the divisions
         * by a power of two into shifts: on Cortex-M0+ a 64-bit division takes
         * several hundred cycles. Out of line, so layers that sample equally
         * many pixels share one copy.
         */
        template<uint32_t Count>
        TINYMIND_NOINLINE void ttaMeanAndVarianceOf(int64_t sum, uint64_t squares, uint32_t carries,
                                                    int64_t& mean_q16, int64_t& var_q8)
        {
            ttaMeanAndVariance(sum, squares, carries, Count, mean_q16, var_q8);
        }

        /** The output pixels every PixelStep-th of which is sampled. */
        template<typename Layer, std::size_t PixelStep>
        struct TTASampledPixels
        {
            static_assert(PixelStep > 0, "PixelStep must be > 0.");
            static constexpr std::size_t value = (TTALayer<Layer>::OutputPixels - 1) / PixelStep + 1;
            static_assert(value >= 2, "Adaptation needs at least two sampled output pixels: one has no variance.");
            static_assert(static_cast<uint64_t>(value) <= (static_cast<uint64_t>(1) << 31),
                          "Adaptation takes at most 2^31 sampled output pixels: raise PixelStep.");
        };

        /**
         * One channel's statistics over one frame: the mean of the sampled
         * accumulators (Q16) and their variance (Q8). center is any value
         * near the mean; deviations from it are what get squared. It is
         * limited to int32, as the accumulators are, so a deviation is below
         * 2^32 in magnitude.
         */
        template<typename Layer, std::size_t PixelStep>
        TINYMIND_NOINLINE void ttaFrameStatistics(const Layer& layer, const typename TTALayer<Layer>::InputType* input,
                                       std::size_t channel, int32_t bias, int64_t center,
                                       int64_t& mean_q16, int64_t& var_q8)
        {
            typedef TTALayer<Layer> Traits;
            center = static_cast<int64_t>(ttaSaturate32(center));
            int64_t sum = 0;
            uint64_t squares = 0;
            uint32_t carries = 0; // of 2^64 out of squares
            for (std::size_t p = 0; p < Traits::OutputPixels; p += PixelStep)
            {
                const int64_t d = static_cast<int64_t>(Traits::accumulate(layer, input, p, channel, bias)) - center;
                sum += d;
                const uint32_t m = static_cast<uint32_t>(ttaMagnitude(d));
                const uint64_t sq = static_cast<uint64_t>(m) * m;
                squares += sq;
                carries += (squares < sq) ? 1u : 0u;
            }

            int64_t meanDev_q16 = 0;
            ttaMeanAndVarianceOf<static_cast<uint32_t>(TTASampledPixels<Layer, PixelStep>::value)>(
                sum, squares, carries, meanDev_q16, var_q8);
            mean_q16 = center * 65536 + meanDev_q16;
        }

        /**
         * The adapted scale a = sqrt(target_var / running_var) in Q16, clamped
         * to [2^12, 8 * 2^16] (1/16 to 8); 0 when the target variance is not
         * positive (a dead channel keeps its source parameters).
         */
        inline uint64_t ttaScaleQ16(int64_t targetVar, int64_t runningVar)
        {
            const uint64_t minScale = static_cast<uint64_t>(1) << 12;
            const uint64_t maxScale = static_cast<uint64_t>(8) << 16;
            if (targetVar <= 0)
            {
                return 0u;
            }
            uint64_t num = static_cast<uint64_t>(targetVar);
            uint64_t den = (runningVar > 0) ? static_cast<uint64_t>(runningVar) : 0u;
            // Keep num << 32 inside uint64.
            while (num >= (static_cast<uint64_t>(1) << 30))
            {
                num >>= 1;
                den >>= 1;
            }
            // a >= 8: the clamp decides. This also rules out den == 0.
            if (den <= (num >> 6))
            {
                return maxScale;
            }
            const uint64_t a = ttaSqrt(((num << 32) + den / 2u) / den);
            return (a < minScale) ? minScale : ((a > maxScale) ? maxScale : a);
        }

        /**
         * One channel's adapted requantizer and bias: the source multiplier
         * times a (Q16), renormalized, and bias + target_mean / a -
         * running_mean. Shared by every layer type: it depends on the
         * requantizer type only, and is kept out of line so a model with
         * several adapted layers holds one copy (on the L031K6 four inlined
         * copies did not fit the flash).
         */
        template<typename RequantizerType>
        TINYMIND_NOINLINE void ttaAdaptChannel(const RequantizerType& source, int32_t sourceBias, uint64_t a,
                                    int64_t targetMean_q16, int64_t runningMean_q16,
                                    RequantizerType& adapted, int32_t& bias)
        {
            adapted = source;
            bias = sourceBias;
            if ((a == 0u) || (source.multiplier <= 0))
            {
                return;
            }

            // multiplier * a, renormalized into [2^30, 2^31) with the shift
            // adjusted to match: a Q16 product kept at 47 bits until the
            // final rounding.
            uint64_t product = static_cast<uint64_t>(source.multiplier) * a;
            int32_t shift = source.shift;
            while (product >= (static_cast<uint64_t>(1) << 47))
            {
                product = (product + 1u) >> 1;
                --shift;
            }
            while (product < (static_cast<uint64_t>(1) << 46))
            {
                product <<= 1;
                ++shift;
            }
            uint64_t multiplier = (product + (static_cast<uint64_t>(1) << 15)) >> 16;
            if (multiplier == (static_cast<uint64_t>(1) << 31))
            {
                multiplier >>= 1;
                --shift;
            }
            if (shift > 31)
            {
                adapted.multiplier = 0;
                adapted.shift = 0;
            }
            else
            {
                adapted.multiplier = static_cast<int32_t>(multiplier);
                adapted.shift = (shift < -31) ? -31 : shift;
            }

            // bias' = bias + target_mean / a - running_mean, all Q16 until the end.
            targetMean_q16 = ttaLimitMean(targetMean_q16);
            const uint64_t tm = ttaMagnitude(targetMean_q16);
            const uint64_t scaledMag = (tm / a) * 65536u + ((tm % a) * 65536u + a / 2u) / a;
            const int64_t scaled_q16 = (targetMean_q16 < 0) ? -static_cast<int64_t>(scaledMag)
                                                            : static_cast<int64_t>(scaledMag);
            const int64_t delta = ttaShiftRound(scaled_q16 - runningMean_q16, 16u);
            bias = ttaSaturate32(static_cast<int64_t>(sourceBias) + delta);
        }

    } // namespace detail

    /**
     * Measures a layer's clean-data targets: call reset(), then observe()
     * once per clean frame with the layer still on its source requantizers
     * and biases. targets then holds the averages over every frame seen.
     * Use the same PixelStep as the adapter.
     */
    template<typename Layer, std::size_t PixelStep = 1>
    struct QTTACalibrator
    {
        typedef detail::TTALayer<Layer> Traits;
        typedef typename Traits::InputType InputType;
        static constexpr std::size_t Channels = Traits::Channels;

        static_assert(detail::TTASampledPixels<Layer, PixelStep>::value >= 2,
                      "Adaptation needs at least two sampled output pixels: one has no variance.");

        QTTATargets<Channels> targets;
        uint32_t frames;
        int32_t mean_rest[Channels]; // remainders of the two averages
        int32_t var_rest[Channels];

        void reset()
        {
            for (std::size_t c = 0; c < Channels; ++c)
            {
                targets.mean_q16[c] = 0;
                targets.var_q8[c] = 0;
                mean_rest[c] = 0;
                var_rest[c] = 0;
            }
            frames = 0;
        }

        void observe(const Layer& layer, const InputType* input)
        {
            if (frames < 0xFFFFFFFFu)
            {
                ++frames;
            }
            for (std::size_t c = 0; c < Channels; ++c)
            {
                const int32_t bias = (layer.biases != nullptr) ? layer.biases[c] : 0;
                const int64_t center = (frames == 1u)
                    ? static_cast<int64_t>(bias)
                    : detail::ttaShiftRound(targets.mean_q16[c], 16u);
                int64_t mean_q16 = 0;
                int64_t var_q8 = 0;
                detail::ttaFrameStatistics<Layer, PixelStep>(layer, input, c, bias, center, mean_q16, var_q8);
                targets.mean_q16[c] += detail::runningMeanStep(mean_q16 - targets.mean_q16[c], frames, mean_rest[c]);
                targets.var_q8[c] += detail::runningMeanStep(var_q8 - targets.var_q8[c], frames, var_rest[c]);
            }
        }
    };

    /**
     * Adapts one layer at test time. See the file comment for the method and
     * for how to drive it.
     */
    template<typename Layer, std::size_t PixelStep = 1>
    struct QTTAAdapter
    {
        typedef detail::TTALayer<Layer> Traits;
        typedef typename Traits::InputType InputType;
        typedef typename Traits::OutputType OutputType;
        typedef Requantizer<int32_t, OutputType> RequantizerType;
        static constexpr std::size_t Channels = Traits::Channels;

        /** Smallest and largest adapted scale a, in Q16: 1/16 and 8. */
        static constexpr uint64_t MinScaleQ16 = static_cast<uint64_t>(1) << 12;
        static constexpr uint64_t MaxScaleQ16 = static_cast<uint64_t>(8) << 16;

        static_assert(detail::TTASampledPixels<Layer, PixelStep>::value >= 2,
                      "Adaptation needs at least two sampled output pixels: one has no variance.");

        RequantizerType requantizers[Channels]; // what the attached layer uses
        int32_t biases[Channels];
        int64_t mean_q16[Channels];             // running statistics
        int64_t var_q8[Channels];
        int32_t mean_rest[Channels];            // remainders of their updates
        int32_t var_rest[Channels];
        const RequantizerType* source_requantizers;
        const int32_t* source_biases;           // nullptr: all zero
        const QTTATargets<Channels>* targets;
        uint32_t momentum_shift;                // EMA momentum 2^-momentum_shift

        /**
         * Takes the layer's requantizers and biases as the source and
         * resets, leaving the layer alone: for a layer that cannot be
         * changed (a generated model's constexpr layers), run a copy whose
         * requantizers and biases point at this adapter's. The adapter keeps
         * pointers to the source arrays and to targets.
         */
        void init(const Layer& layer, const QTTATargets<Channels>& clean, uint32_t momentumShift)
        {
            source_requantizers = layer.requantizers;
            source_biases = layer.biases;
            targets = &clean;
            momentum_shift = (momentumShift > 30u) ? 30u : momentumShift;
            reset();
        }

        /** init(), then points the layer at this adapter's requantizers and biases. */
        void attach(Layer& layer, const QTTATargets<Channels>& clean, uint32_t momentumShift)
        {
            init(layer, clean, momentumShift);
            layer.requantizers = requantizers;
            layer.biases = biases;
        }

        /**
         * Source parameters back in place; running statistics back to the
         * targets, a mean outside int32 or a negative variance as the nearest
         * a channel can have.
         */
        void reset()
        {
            for (std::size_t c = 0; c < Channels; ++c)
            {
                requantizers[c] = source_requantizers[c];
                biases[c] = sourceBias(c);
                mean_q16[c] = detail::ttaLimitMean(targets->mean_q16[c]);
                var_q8[c] = (targets->var_q8[c] < 0) ? 0 : targets->var_q8[c];
                mean_rest[c] = 0;
                var_rest[c] = 0;
            }
        }

        /**
         * Folds one frame into the running statistics. input is what the
         * layer is about to receive; the accumulators are those of the
         * source biases, whatever the layer currently uses.
         */
        void observe(const Layer& layer, const InputType* input)
        {
            for (std::size_t c = 0; c < Channels; ++c)
            {
                int64_t frameMean_q16 = 0;
                int64_t frameVar_q8 = 0;
                detail::ttaFrameStatistics<Layer, PixelStep>(layer, input, c, sourceBias(c),
                                                             detail::ttaShiftRound(mean_q16[c], 16u),
                                                             frameMean_q16, frameVar_q8);
                mean_q16[c] += detail::ttaMovingStep(frameMean_q16 - mean_q16[c], momentum_shift, mean_rest[c]);
                var_q8[c] += detail::ttaMovingStep(frameVar_q8 - var_q8[c], momentum_shift, var_rest[c]);
            }
        }

        /** Recomputes every channel's requantizer and bias from the running statistics. */
        void update()
        {
            for (std::size_t c = 0; c < Channels; ++c)
            {
                updateChannel(c);
            }
        }

        /**
         * The adapted scale a = sqrt(target_var / running_var) of channel c,
         * in Q16, clamped to [MinScaleQ16, MaxScaleQ16]; 0 for a channel
         * left on its source parameters.
         */
        uint64_t scaleQ16(std::size_t c) const
        {
            return detail::ttaScaleQ16(targets->var_q8[c], var_q8[c]);
        }

    private:
        int32_t sourceBias(std::size_t c) const
        {
            return (source_biases != nullptr) ? source_biases[c] : 0;
        }

        void updateChannel(std::size_t c)
        {
            detail::ttaAdaptChannel(source_requantizers[c], sourceBias(c), scaleQ16(c), targets->mean_q16[c],
                                    mean_q16[c], requantizers[c], biases[c]);
        }
    };

#if TINYMIND_CPLUSPLUS < 201703L
    template<typename L, std::size_t P>
    constexpr std::size_t QTTACalibrator<L, P>::Channels;
    template<typename L, std::size_t P>
    constexpr std::size_t QTTAAdapter<L, P>::Channels;
    template<typename L, std::size_t P>
    constexpr uint64_t QTTAAdapter<L, P>::MinScaleQ16;
    template<typename L, std::size_t P>
    constexpr uint64_t QTTAAdapter<L, P>::MaxScaleQ16;
#endif

} // namespace tinymind
