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
     * 2D convolution layer for spatial feature extraction (images,
     * spectrograms, time-frequency tiles).
     *
     * Layout is NHWC (channel-last) to match CMSIS-NN / TFLite Micro
     * and to give good loop locality when iterating kernel positions
     * across input channels.
     *
     * Padding is VALID only (no zero padding at borders). Output
     * spatial size follows the same formula as Conv1D.
     *
     * Weights are packed per-filter:
     *   [filter0: KH*KW*Cin kernel values, bias, filter1: ...]
     *
     * All dimensions are compile-time template parameters with zero
     * dynamic allocation.
     *
     * @tparam ValueType   Numeric type (QValue or float/double)
     * @tparam H           Input height
     * @tparam W           Input width
     * @tparam InChannels  Input channel count
     * @tparam KH          Kernel height
     * @tparam KW          Kernel width
     * @tparam StrideH     Vertical stride (default 1)
     * @tparam StrideW     Horizontal stride (default 1)
     * @tparam NumFilters  Output channel count (default 1)
     * @tparam IsTrainable Whether the layer keeps a gradient for each weight (default true).
     *                     A layer that only runs takes half the memory with false.
     */
    template<
        typename ValueType,
        size_t H,
        size_t W,
        size_t InChannels,
        size_t KH,
        size_t KW,
        size_t StrideH = 1,
        size_t StrideW = 1,
        size_t NumFilters = 1,
        bool IsTrainable = true>
    class Conv2D
    {
    public:
        static const size_t OutputHeight = (H - KH) / StrideH + 1;
        static const size_t OutputWidth  = (W - KW) / StrideW + 1;
        static const size_t OutputSize   = OutputHeight * OutputWidth * NumFilters;
        static const size_t InputSize    = H * W * InChannels;

        static const size_t WeightsPerFilter = KH * KW * InChannels + 1; // +1 bias
        static const size_t TotalWeights     = NumFilters * WeightsPerFilter;

        Conv2D()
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

        /**
         * Forward pass. Input is NHWC: pixel (h, w, c) lives at
         * input[h*W*InChannels + w*InChannels + c]. Output uses the
         * same convention with NumFilters channels.
         */
        void forward(ValueType const* const input, ValueType* output) const
        {
            for (size_t oh = 0; oh < OutputHeight; ++oh)
            {
                const size_t ihStart = oh * StrideH;
                for (size_t ow = 0; ow < OutputWidth; ++ow)
                {
                    const size_t iwStart = ow * StrideW;
                    const size_t outPixelOffset = (oh * OutputWidth + ow) * NumFilters;

                    for (size_t f = 0; f < NumFilters; ++f)
                    {
                        const size_t weightOffset = f * WeightsPerFilter;
                        detail::ExactSum<ValueType> sum(mWeights.weights[weightOffset + KH * KW * InChannels]); // bias

                        for (size_t kh = 0; kh < KH; ++kh)
                        {
                            const size_t ih = ihStart + kh;
                            for (size_t kw = 0; kw < KW; ++kw)
                            {
                                const size_t iw = iwStart + kw;
                                const size_t inPixelOffset = (ih * W + iw) * InChannels;
                                const size_t kPixelOffset = (kh * KW + kw) * InChannels;

                                for (size_t ci = 0; ci < InChannels; ++ci)
                                {
                                    sum.add(mWeights.weights[weightOffset + kPixelOffset + ci],
                                            input[inPixelOffset + ci]);
                                }
                            }
                        }

                        output[outPixelOffset + f] = sum.value();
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
            static_assert(IsTrainable, "Conv2D: this layer was declared with IsTrainable = false, so it has no gradients.");

            for (size_t f = 0; f < NumFilters; ++f)
            {
                const size_t weightOffset = f * WeightsPerFilter;

                for (size_t kh = 0; kh < KH; ++kh)
                {
                    for (size_t kw = 0; kw < KW; ++kw)
                    {
                        for (size_t ci = 0; ci < InChannels; ++ci)
                        {
                            detail::ExactSum<ValueType> gradient;
                            for (size_t oh = 0; oh < OutputHeight; ++oh)
                            {
                                for (size_t ow = 0; ow < OutputWidth; ++ow)
                                {
                                    gradient.add(outputDeltas[(oh * OutputWidth + ow) * NumFilters + f],
                                                 input[((oh * StrideH + kh) * W + ow * StrideW + kw) * InChannels + ci]);
                                }
                            }
                            mWeights.gradients[weightOffset + (kh * KW + kw) * InChannels + ci] = gradient.value();
                        }
                    }
                }

                detail::ExactSum<ValueType> biasGradient;
                for (size_t out = 0; out < OutputHeight * OutputWidth; ++out)
                {
                    biasGradient.add(outputDeltas[out * NumFilters + f]);
                }
                mWeights.gradients[weightOffset + KH * KW * InChannels] = biasGradient.value();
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
                    for (size_t ci = 0; ci < InChannels; ++ci)
                    {
                        detail::ExactSum<ValueType> sum;
                        for (size_t oh = firstRow; oh < OutputHeight && oh * StrideH <= ih; ++oh)
                        {
                            for (size_t ow = firstColumn; ow < OutputWidth && ow * StrideW <= iw; ++ow)
                            {
                                const size_t kernel = ((ih - oh * StrideH) * KW + iw - ow * StrideW) * InChannels + ci;
                                for (size_t f = 0; f < NumFilters; ++f)
                                {
                                    sum.add(mWeights.weights[f * WeightsPerFilter + kernel],
                                            outputDeltas[(oh * OutputWidth + ow) * NumFilters + f]);
                                }
                            }
                        }
                        inputDeltas[(ih * W + iw) * InChannels + ci] = sum.value();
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
            static_assert(IsTrainable, "Conv2D: this layer was declared with IsTrainable = false, so it has no gradients.");

            for (size_t i = 0; i < TotalWeights; ++i)
            {
                mWeights.weights[i] = detail::RoundedOnce<ValueType>::sumWithProduct(mWeights.weights[i], learningRate, mWeights.gradients[i]);
            }
        }

        ValueType getWeight(const size_t index) const { return mWeights.weights[index]; }
        void setWeight(const size_t index, const ValueType& value) { mWeights.weights[index] = value; }
        ValueType getGradient(const size_t index) const { return mWeights.gradients[index]; }

        /**
         * Access kernel weight at (filter, kh, kw, ci). Pass ci < 0 is
         * not supported; use getFilterBias() for the bias term.
         */
        ValueType getFilterWeight(size_t filter, size_t kh, size_t kw, size_t ci) const
        {
            return mWeights.weights[filter * WeightsPerFilter + (kh * KW + kw) * InChannels + ci];
        }

        void setFilterWeight(size_t filter, size_t kh, size_t kw, size_t ci, const ValueType& value)
        {
            mWeights.weights[filter * WeightsPerFilter + (kh * KW + kw) * InChannels + ci] = value;
        }

        ValueType getFilterBias(size_t filter) const
        {
            return mWeights.weights[filter * WeightsPerFilter + KH * KW * InChannels];
        }

        void setFilterBias(size_t filter, const ValueType& value)
        {
            mWeights.weights[filter * WeightsPerFilter + KH * KW * InChannels] = value;
        }

    private:
        detail::LayerWeights<ValueType, TotalWeights, IsTrainable> mWeights;

        static_assert(H >= KH, "Input height must be >= kernel height.");
        static_assert(W >= KW, "Input width must be >= kernel width.");
        static_assert(StrideH > 0, "Vertical stride must be > 0.");
        static_assert(StrideW > 0, "Horizontal stride must be > 0.");
        static_assert(KH > 0 && KW > 0, "Kernel dimensions must be > 0.");
        static_assert(InChannels > 0, "Input channels must be > 0.");
        static_assert(NumFilters > 0, "Number of filters must be > 0.");
    };
}
