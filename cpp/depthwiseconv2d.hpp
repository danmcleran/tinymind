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

#include <cstddef>

#include "include/tinymind_rounding.hpp"
#include "layerweights.hpp"
#include "widearithmetic.hpp"

namespace tinymind {
    /**
     * Depthwise 2D convolution: one kernel per input channel with no
     * cross-channel mixing. Output channel count equals input channel
     * count. Pairs with PointwiseConv2D to form a MobileNet-style
     * separable block at a fraction of the MACs of a full Conv2D.
     *
     * NHWC layout (channel-last), VALID padding.
     *
     * Weights are packed per-channel:
     *   [ch0: KH*KW kernel values, bias, ch1: ...]
     *
     * @tparam ValueType   Numeric type (QValue or float/double)
     * @tparam H           Input height
     * @tparam W           Input width
     * @tparam Channels    Input/output channel count
     * @tparam KH          Kernel height
     * @tparam KW          Kernel width
     * @tparam StrideH     Vertical stride (default 1)
     * @tparam StrideW     Horizontal stride (default 1)
     * @tparam IsTrainable Whether the layer keeps a gradient for each weight (default true).
     *                     A layer that only runs takes half the memory with false.
     */
    template<
        typename ValueType,
        size_t H,
        size_t W,
        size_t Channels,
        size_t KH,
        size_t KW,
        size_t StrideH = 1,
        size_t StrideW = 1,
        bool IsTrainable = true>
    class DepthwiseConv2D
    {
    public:
        static const size_t OutputHeight = (H - KH) / StrideH + 1;
        static const size_t OutputWidth  = (W - KW) / StrideW + 1;
        static const size_t OutputSize   = OutputHeight * OutputWidth * Channels;
        static const size_t InputSize    = H * W * Channels;

        static const size_t WeightsPerChannel = KH * KW + 1; // +1 bias
        static const size_t TotalWeights      = Channels * WeightsPerChannel;

        DepthwiseConv2D()
        {
            for (size_t i = 0; i < TotalWeights; ++i)
            {
                mWeights.weights[i] = ValueType(0);
                mWeights.clearGradient(i);
            }
        }

        template<typename RandomNumberGeneratorPolicy>
        void initializeWeights()
        {
            for (size_t i = 0; i < TotalWeights; ++i)
            {
                mWeights.weights[i] = RandomNumberGeneratorPolicy::generateRandomWeight();
                mWeights.clearGradient(i);
            }
        }

        void forward(ValueType const* const input, ValueType* output) const
        {
            for (size_t oh = 0; oh < OutputHeight; ++oh)
            {
                const size_t ihStart = oh * StrideH;
                for (size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    const size_t iwStart = ow * StrideW;
                    const size_t outPixelOffset = (oh * OutputWidth + ow) * Channels;

                    for (size_t c = 0; c < Channels; ++c)
                    {
                        const size_t weightOffset = c * WeightsPerChannel;
                        detail::ExactSum<ValueType> sum(mWeights.weights[weightOffset + KH * KW]); // bias

                        for (size_t kh = 0; kh < KH; ++kh)
                        {
                            const size_t ih = ihStart + kh;
                            for (size_t kw = 0; kw < KW; ++kw)
                            {
                                const size_t iw = iwStart + kw;
                                const size_t inIdx = (ih * W + iw) * Channels + c;
                                sum.add(mWeights.weights[weightOffset + kh * KW + kw], input[inIdx]);
                            }
                        }

                        output[outPixelOffset + c] = sum.value();
                    }
                }
            }
        }

        /**
         * Compute the gradients of the weights from the output's deltas and the
         * input that produced it.
         * Deltas are minus the derivative of the loss: target - output at the
         * end of a network, elsewhere what the next layer passes back.
         */
        void computeGradients(ValueType const* const outputDeltas, ValueType const* const input)
        {
            static_assert(IsTrainable, "DepthwiseConv2D: this layer was declared with IsTrainable = false, so it has no gradients.");

            for (size_t c = 0; c < Channels; ++c)
            {
                const size_t weightOffset = c * WeightsPerChannel;

                for (size_t kh = 0; kh < KH; ++kh)
                {
                    for (size_t kw = 0; kw < KW; ++kw)
                    {
                        detail::ExactSum<ValueType> gradient;
                        for (size_t oh = 0; oh < OutputHeight; ++oh)
                        {
                            for (size_t ow = 0; ow < OutputWidth; ++ow)
                            {
                                gradient.add(outputDeltas[(oh * OutputWidth + ow) * Channels + c],
                                             input[((oh * StrideH + kh) * W + ow * StrideW + kw) * Channels + c]);
                            }
                        }
                        mWeights.gradients[weightOffset + kh * KW + kw] = gradient.value();
                    }
                }

                detail::ExactSum<ValueType> biasGradient;
                for (size_t out = 0; out < OutputHeight * OutputWidth; ++out)
                {
                    biasGradient.add(outputDeltas[out * Channels + c]);
                }
                mWeights.gradients[weightOffset + KH * KW] = biasGradient.value();
            }
        }

        /**
         * The deltas of the input, for the layer in front of this one.
         * @param outputDeltas Array of OutputSize deltas
         * @param inputDeltas  Array of InputSize deltas, overwritten
         */
        void computeInputDeltas(ValueType const* const outputDeltas, ValueType* inputDeltas) const
        {
            for (size_t ih = 0; ih < H; ++ih)
            {
                // The output rows, and below the columns, that read this pixel.
                const size_t firstRow = (ih < KH) ? 0 : (ih - KH) / StrideH + 1;
                for (size_t iw = 0; iw < W; ++iw)
                {
                    const size_t firstColumn = (iw < KW) ? 0 : (iw - KW) / StrideW + 1;
                    for (size_t c = 0; c < Channels; ++c)
                    {
                        detail::ExactSum<ValueType> sum;
                        for (size_t oh = firstRow; oh < OutputHeight && oh * StrideH <= ih; ++oh)
                        {
                            for (size_t ow = firstColumn; ow < OutputWidth && ow * StrideW <= iw; ++ow)
                            {
                                sum.add(mWeights.weights[c * WeightsPerChannel + (ih - oh * StrideH) * KW + iw - ow * StrideW],
                                        outputDeltas[(oh * OutputWidth + ow) * Channels + c]);
                            }
                        }
                        inputDeltas[(ih * W + iw) * Channels + c] = sum.value();
                    }
                }
            }
        }

        /**
         * The whole backward pass: computeGradients(), and computeInputDeltas()
         * unless inputDeltas is nullptr. Call it before updateWeights().
         */
        void backward(ValueType const* const outputDeltas, ValueType const* const input, ValueType* inputDeltas)
        {
            this->computeGradients(outputDeltas, input);
            if (inputDeltas != nullptr)
            {
                this->computeInputDeltas(outputDeltas, inputDeltas);
            }
        }

        /**
         * One step of gradient descent: adds learningRate * gradient to each
         * weight. The gradients are made from deltas, which already point
         * downhill, so the learning rate is positive.
         */
        void updateWeights(const ValueType& learningRate)
        {
            static_assert(IsTrainable, "DepthwiseConv2D: this layer was declared with IsTrainable = false, so it has no gradients.");

            for (size_t i = 0; i < TotalWeights; ++i)
            {
                mWeights.weights[i] = detail::RoundedOnce<ValueType>::sumWithProduct(mWeights.weights[i], learningRate, mWeights.gradients[i]);
            }
        }

        ValueType getWeight(size_t index) const { return mWeights.weights[index]; }
        void setWeight(size_t index, const ValueType& value) { mWeights.weights[index] = value; }
        ValueType getGradient(size_t index) const { return mWeights.gradients[index]; }

        ValueType getChannelWeight(size_t channel, size_t kh, size_t kw) const
        {
            return mWeights.weights[channel * WeightsPerChannel + kh * KW + kw];
        }

        void setChannelWeight(size_t channel, size_t kh, size_t kw, const ValueType& value)
        {
            mWeights.weights[channel * WeightsPerChannel + kh * KW + kw] = value;
        }

        ValueType getChannelBias(size_t channel) const
        {
            return mWeights.weights[channel * WeightsPerChannel + KH * KW];
        }

        void setChannelBias(size_t channel, const ValueType& value)
        {
            mWeights.weights[channel * WeightsPerChannel + KH * KW] = value;
        }

    private:
        detail::LayerWeights<ValueType, TotalWeights, IsTrainable> mWeights;

        static_assert(H >= KH, "Input height must be >= kernel height.");
        static_assert(W >= KW, "Input width must be >= kernel width.");
        static_assert(StrideH > 0, "Vertical stride must be > 0.");
        static_assert(StrideW > 0, "Horizontal stride must be > 0.");
        static_assert(KH > 0 && KW > 0, "Kernel dimensions must be > 0.");
        static_assert(Channels > 0, "Channels must be > 0.");
    };
}
