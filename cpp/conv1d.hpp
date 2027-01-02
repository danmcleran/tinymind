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
     * 1D convolution layer for time-series feature extraction.
     *
     * Designed for embedded sensor data processing (accelerometers, IMUs,
     * vibration, ECG). All dimensions are compile-time template parameters
     * with zero dynamic allocation.
     *
     * Output feeds into any tinymind network as input:
     *   Conv1D<double, 100, 3, 1, 4> conv;    // 100 samples, kernel=3, 4 filters
     *   NeuralNetwork<double, 4*98, ...> mlp;  // flattened conv output
     *
     *   conv.forward(sensorData, features);
     *   mlp.feedForward(features);
     *
     * @tparam ValueType     Numeric type (QValue or float/double)
     * @tparam InputLength   Number of input time steps
     * @tparam KernelSize    Convolution kernel width
     * @tparam Stride        Step size between kernel positions (default 1)
     * @tparam NumFilters    Number of output feature channels (default 1)
     * @tparam IsTrainable   Whether the layer keeps a gradient for each weight (default true).
     *                       A layer that only runs takes half the memory with false.
     */
    template<
        typename ValueType,
        size_t InputLength,
        size_t KernelSize,
        size_t Stride = 1,
        size_t NumFilters = 1,
        bool IsTrainable = true>
    class Conv1D
    {
    public:
        static const size_t OutputLength = (InputLength - KernelSize) / Stride + 1;
        static const size_t OutputSize = NumFilters * OutputLength;
        static const size_t InputSize = InputLength;
        static const size_t WeightsPerFilter = KernelSize + 1; // kernel + bias
        static const size_t TotalWeights = NumFilters * WeightsPerFilter;

        Conv1D()
        {
            for (size_t i = 0; i < TotalWeights; ++i)
            {
                mWeights.weights[i] = ValueType(0);
                mWeights.clearGradient(i);
            }
        }

        /**
         * Initialize weights with values from a random number generator.
         */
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
         * Forward pass: convolve input with filters.
         * @param input  Array of InputLength values
         * @param output Array of OutputSize values (NumFilters * OutputLength)
         *               Layout: filter-major [f0_pos0, f0_pos1, ..., f1_pos0, ...]
         */
        void forward(ValueType const* const input, ValueType* output) const
        {
            for (size_t f = 0; f < NumFilters; ++f)
            {
                const size_t weightOffset = f * WeightsPerFilter;
                const size_t outputOffset = f * OutputLength;

                for (size_t pos = 0; pos < OutputLength; ++pos)
                {
                    const size_t inputStart = pos * Stride;
                    detail::ExactSum<ValueType> sum(mWeights.weights[weightOffset + KernelSize]); // bias

                    for (size_t k = 0; k < KernelSize; ++k)
                    {
                        sum.add(mWeights.weights[weightOffset + k], input[inputStart + k]);
                    }

                    output[outputOffset + pos] = sum.value();
                }
            }
        }

        /**
         * Compute the gradients of the weights from the output's deltas and the
         * input that produced it.
         * Deltas are minus the derivative of the loss: target - output at the
         * end of a network, elsewhere what the next layer passes back.
         * @param outputDeltas Array of OutputSize deltas
         * @param input        The same input array used in the forward pass
         */
        void computeGradients(ValueType const* const outputDeltas, ValueType const* const input)
        {
            static_assert(IsTrainable, "Conv1D: this layer was declared with IsTrainable = false, so it has no gradients.");

            for (size_t f = 0; f < NumFilters; ++f)
            {
                const size_t weightOffset = f * WeightsPerFilter;
                ValueType const* const deltas = &outputDeltas[f * OutputLength];

                // Kernel weight gradients
                for (size_t k = 0; k < KernelSize; ++k)
                {
                    detail::ExactSum<ValueType> gradient;
                    for (size_t pos = 0; pos < OutputLength; ++pos)
                    {
                        gradient.add(deltas[pos], input[pos * Stride + k]);
                    }
                    mWeights.gradients[weightOffset + k] = gradient.value();
                }

                // Bias gradient
                detail::ExactSum<ValueType> biasGradient;
                for (size_t pos = 0; pos < OutputLength; ++pos)
                {
                    biasGradient.add(deltas[pos]);
                }
                mWeights.gradients[weightOffset + KernelSize] = biasGradient.value();
            }
        }

        /**
         * The deltas of the input, for the layer in front of this one.
         * @param outputDeltas Array of OutputSize deltas
         * @param inputDeltas  Array of InputSize deltas, overwritten
         */
        void computeInputDeltas(ValueType const* const outputDeltas, ValueType* inputDeltas) const
        {
            for (size_t i = 0; i < InputLength; ++i)
            {
                // The outputs that read input i.
                const size_t first = (i < KernelSize) ? 0 : (i - KernelSize) / Stride + 1;

                detail::ExactSum<ValueType> sum;
                for (size_t pos = first; pos < OutputLength && pos * Stride <= i; ++pos)
                {
                    for (size_t f = 0; f < NumFilters; ++f)
                    {
                        sum.add(mWeights.weights[f * WeightsPerFilter + i - pos * Stride], outputDeltas[f * OutputLength + pos]);
                    }
                }
                inputDeltas[i] = sum.value();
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
            static_assert(IsTrainable, "Conv1D: this layer was declared with IsTrainable = false, so it has no gradients.");

            for (size_t i = 0; i < TotalWeights; ++i)
            {
                mWeights.weights[i] = detail::RoundedOnce<ValueType>::sumWithProduct(mWeights.weights[i], learningRate, mWeights.gradients[i]);
            }
        }

        // Weight accessors for serialization
        ValueType getWeight(const size_t index) const { return mWeights.weights[index]; }
        void setWeight(const size_t index, const ValueType& value) { mWeights.weights[index] = value; }
        ValueType getGradient(const size_t index) const { return mWeights.gradients[index]; }

        /**
         * Get kernel weight for a specific filter and position.
         * @param filter Filter index [0, NumFilters)
         * @param position Kernel position [0, KernelSize) or KernelSize for bias
         */
        ValueType getFilterWeight(const size_t filter, const size_t position) const
        {
            return mWeights.weights[filter * WeightsPerFilter + position];
        }

        void setFilterWeight(const size_t filter, const size_t position, const ValueType& value)
        {
            mWeights.weights[filter * WeightsPerFilter + position] = value;
        }

    private:
        detail::LayerWeights<ValueType, TotalWeights, IsTrainable> mWeights;

        static_assert(InputLength >= KernelSize, "Input length must be >= kernel size.");
        static_assert(Stride > 0, "Stride must be > 0.");
        static_assert(NumFilters > 0, "Number of filters must be > 0.");
        static_assert(KernelSize > 0, "Kernel size must be > 0.");
    };
}
