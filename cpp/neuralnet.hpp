/**
* Copyright (c) 2020 Intel Corporation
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
#include <cstdint>

#include <cstddef>
#include <new>

#include "activationFunctions.hpp"
#include "gradientClipping.hpp"
#include "weightDecay.hpp"
#include "learningRateSchedule.hpp"
#include "adam.hpp"
#include "widearithmetic.hpp"
#include "include/tinymind_mean.hpp"

namespace tinymind {
    namespace detail {
        template<typename...>
        struct make_void { typedef void type; };

        template<typename... Ts>
        using void_t = typename make_void<Ts...>::type;

        template<typename T, typename = void>
        struct gradient_clipping_policy_of
        {
            typedef NullGradientClippingPolicy<typename T::TransferFunctionsValueType> type;
        };

        template<typename T>
        struct gradient_clipping_policy_of<T, void_t<typename T::GradientClippingPolicyType> >
        {
            typedef typename T::GradientClippingPolicyType type;
        };

        template<typename T, typename = void>
        struct weight_decay_policy_of
        {
            typedef NullWeightDecayPolicy<typename T::TransferFunctionsValueType> type;
        };

        template<typename T>
        struct weight_decay_policy_of<T, void_t<typename T::WeightDecayPolicyType> >
        {
            typedef typename T::WeightDecayPolicyType type;
        };

        template<typename T, typename = void>
        struct learning_rate_schedule_policy_of
        {
            typedef FixedLearningRatePolicy<typename T::TransferFunctionsValueType> type;
        };

        template<typename T>
        struct learning_rate_schedule_policy_of<T, void_t<typename T::LearningRateSchedulePolicyType> >
        {
            typedef typename T::LearningRateSchedulePolicyType type;
        };

        template<typename T, typename = void>
        struct optimizer_policy_of
        {
            typedef NullOptimizerPolicy<typename T::TransferFunctionsValueType> type;
        };

        template<typename T>
        struct optimizer_policy_of<T, void_t<typename T::OptimizerPolicyType> >
        {
            typedef typename T::OptimizerPolicyType type;
        };

        template<bool Condition, typename TrueType, typename FalseType>
        struct conditional
        {
            typedef TrueType type;
        };

        template<typename TrueType, typename FalseType>
        struct conditional<false, TrueType, FalseType>
        {
            typedef FalseType type;
        };
    } // namespace detail

    typedef enum
    {
        FeedForwardOutputLayerConfiguration,
        ClassifierOutputLayerConfiguration,
    } outputLayerConfiguration_e;

    typedef enum
    {
        NonRecurrentHiddenLayerConfig,
        RecurrentHiddenLayerConfig,
        GRUHiddenLayerConfig,
        LSTMHiddenLayerConfig,
    } hiddenLayerConfiguration_e;

    static const size_t GRU_NUMBER_OF_GATES = 3;
    static const size_t LSTM_NUMBER_OF_GATES = 4;

    template<size_t LayerSize, hiddenLayerConfiguration_e Config>
    struct GateConnectionCount
    {
        static const size_t value = LayerSize;
    };

    template<size_t LayerSize>
    struct GateConnectionCount<LayerSize, GRUHiddenLayerConfig>
    {
        static const size_t value = LayerSize * GRU_NUMBER_OF_GATES;
    };

    template<size_t LayerSize>
    struct GateConnectionCount<LayerSize, LSTMHiddenLayerConfig>
    {
        static const size_t value = LayerSize * LSTM_NUMBER_OF_GATES;
    };

    /**
     * Mini-batch gradient accumulation.
     *
     * Each connection's gradient field accumulates the per-sample gradients of
     * one batch: the first sample of a batch overwrites it, later samples add
     * to it, and the last sample divides the sum by BatchSize, rounded to
     * nearest. In fixed point the sum is limited to the format, so the mean
     * gradient is at most the format's largest value over BatchSize. The training
     * policy updates the weights only after that last sample
     * (isLastSampleOfBatch), so the weights move once per BatchSize samples by
     * the mean gradient, biases included. endSample() moves on to the next
     * sample of the batch.
     *
     * Accumulating in place needs no buffer sized from the topology, so gated
     * (LSTM/GRU) and recurrent connections are handled like any other.
     */
    template<typename ValueType, size_t NumberOfGradients, size_t BatchSize>
    struct GradientsHolder
    {
        static_assert(BatchSize > 0, "Invalid batch size.");

        GradientsHolder() : mPass(0)
        {
        }

        template<typename LayerType>
        void updateBiasGradients(LayerType& layer, const size_t nextNeuron, const ValueType& gradient)
        {
            ValueType sum = gradient;

            if (0 != this->mPass)
            {
                sum = detail::LimitedAddition<ValueType>::of(layer.getBiasNeuronGradientForConnection(nextNeuron), sum);
            }

            if ((BatchSize - 1) == this->mPass)
            {
                sum = detail::divideByCountNearest(sum, BatchSize);
            }

            layer.setBiasNeuronGradientForConnection(nextNeuron, sum);
        }

        template<typename LayerType>
        void updateGradients(LayerType& layer, const size_t neuron, const size_t nextNeuron, const ValueType& gradient)
        {
            ValueType sum = gradient;

            if (0 != this->mPass)
            {
                sum = detail::LimitedAddition<ValueType>::of(layer.getGradientForNeuronAndConnection(neuron, nextNeuron), sum);
            }

            if ((BatchSize - 1) == this->mPass)
            {
                sum = detail::divideByCountNearest(sum, BatchSize);
            }

            layer.setGradientForNeuronAndConnection(neuron, nextNeuron, sum);
        }

        bool isLastSampleOfBatch() const
        {
            return ((BatchSize - 1) == this->mPass);
        }

        void endSample()
        {
            ++this->mPass;
            if (BatchSize == this->mPass)
            {
                this->mPass = 0;
            }
        }

    private:
        size_t mPass;
    };

    template<typename ValueType, size_t NumberOfGradients>
    struct GradientsHolder<ValueType, NumberOfGradients, 1>
    {
        template<typename LayerType>
        void updateBiasGradients(LayerType& layer, const size_t nextNeuron, const ValueType& gradient)
        {
            layer.setBiasNeuronGradientForConnection(nextNeuron, gradient);
        }

        template<typename LayerType>
        void updateGradients(LayerType& layer, const size_t neuron, const size_t nextNeuron, const ValueType& gradient)
        {
            layer.setGradientForNeuronAndConnection(neuron, nextNeuron, gradient);
        }

        bool isLastSampleOfBatch() const
        {
            return true;
        }

        void endSample()
        {
        }
    };

    template<typename ValueType, size_t NumberOfBiasNeurons>
    struct BiasNeuronConnectionWeightUpdater
    {

    };

    template<typename ValueType>
    struct BiasNeuronConnectionWeightUpdater<ValueType, 1>
    {
        // Bias gradients are clipped by the same policy as weight gradients.
        template<typename GradientClippingPolicy, typename LayerType>
        static void updateBiasConnectionWeights(LayerType& previousLayer, const size_t neuron, const ValueType& learningRate, const ValueType& momentumRate, const ValueType& accelerationRate)
        {
            const ValueType previousDeltaWeight = previousLayer.getBiasNeuronPreviousDeltaWeightForConnection(neuron);
            const ValueType currentDeltaWeight = previousLayer.getBiasNeuronDeltaWeightForConnection(neuron);
            const ValueType gradient = GradientClippingPolicy::clip(previousLayer.getBiasNeuronGradientForConnection(neuron));
            const ValueType newDeltaWeight = detail::MomentumStep<ValueType>::of(learningRate, gradient, momentumRate, currentDeltaWeight, accelerationRate, previousDeltaWeight);
            const ValueType currentWeight = previousLayer.getBiasNeuronWeightForConnection(neuron);

            previousLayer.setBiasNeuronDeltaWeightForConnection(neuron, newDeltaWeight);
            previousLayer.setBiasNeuronWeightForConnection(neuron, detail::LimitedAddition<ValueType>::of(currentWeight, newDeltaWeight));
        }
    };

    template<typename ValueType>
    struct BiasNeuronConnectionWeightUpdater<ValueType, 0>
    {
        template<typename GradientClippingPolicy, typename LayerType>
        static void updateBiasConnectionWeights(LayerType& layer, const size_t neuron, const ValueType& learningRate, const ValueType& momentumRate, const ValueType& accelerationRate)
        {
            (void)layer; // Suppress unused parameter warning
            (void)neuron; // Suppress unused parameter warning
            (void)learningRate; // Suppress unused parameter warning
            (void)momentumRate; // Suppress unused parameter warning
            (void)accelerationRate; // Suppress unused parameter warning
        }
    };

    // Adaptive-optimizer (Adam, RMSprop) counterpart of
    // BiasNeuronConnectionWeightUpdater: hands the clipped bias gradient to
    // the optimizer so biases get the same update rule as weights.
    template<typename ValueType, size_t NumberOfBiasNeurons>
    struct BiasNeuronOptimizerWeightUpdater
    {
    };

    template<typename ValueType>
    struct BiasNeuronOptimizerWeightUpdater<ValueType, 1>
    {
        template<typename GradientClippingPolicy, typename LayerType, typename OptimizerType, typename PreviousLayerType>
        static void updateBiasConnectionWeights(OptimizerType& optimizer, PreviousLayerType& previousLayer, const size_t connection, const ValueType& learningRate)
        {
            const ValueType gradient = GradientClippingPolicy::clip(previousLayer.getBiasNeuronGradientForConnection(connection));
            optimizer.template updateBiasWeights<LayerType>(previousLayer, connection, gradient, learningRate);
        }
    };

    template<typename ValueType>
    struct BiasNeuronOptimizerWeightUpdater<ValueType, 0>
    {
        template<typename GradientClippingPolicy, typename LayerType, typename OptimizerType, typename PreviousLayerType>
        static void updateBiasConnectionWeights(OptimizerType& optimizer, PreviousLayerType& previousLayer, const size_t connection, const ValueType& learningRate)
        {
            (void)optimizer;
            (void)previousLayer;
            (void)connection;
            (void)learningRate;
        }
    };

    template<typename TransferFunctionsPolicy>
    struct NodeDeltasCalculator
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        template<typename LayerType, typename NextLayerType>
        static void calculateAndSetNodeDeltas(LayerType& layer, const NextLayerType& nextLayer)
        {
            for(size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer;++neuron)
            {
                detail::ExactSum<ValueType> sum;
                for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
                {
                    sum.add(layer.getWeightForNeuronAndConnection(neuron, nextNeuron), nextLayer.getNodeDeltaForNeuron(nextNeuron));
                }

                const ValueType nodeDelta = detail::LimitedProduct<ValueType>::of(sum.value(), TransferFunctionsPolicy::hiddenNeuronActivationFunctionDerivative(layer.getActivationDerivativeArgumentForNeuron(neuron)));

                layer.setNodeDeltaForNeuron(neuron, nodeDelta);
            }
        }

        // Compute raw delta for LSTM hidden layer: just the weighted sum of output
        // deltas, WITHOUT multiplying by the activation derivative. The LSTM gate
        // derivatives are handled separately by computeGateDeltas().
        template<typename LayerType, typename NextLayerType>
        static void calculateAndSetRawNodeDeltas(LayerType& layer, const NextLayerType& nextLayer)
        {
            for(size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer;++neuron)
            {
                detail::ExactSum<ValueType> sum;
                for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
                {
                    sum.add(layer.getWeightForNeuronAndConnection(neuron, nextNeuron), nextLayer.getNodeDeltaForNeuron(nextNeuron));
                }
                layer.setNodeDeltaForNeuron(neuron, sum.value());
            }
        }

        // Raw dL/dh for a hidden layer that feeds a gated (LSTM, GRU) layer:
        // each of its outputs reaches every gate of every next-layer neuron
        // through its own weight, so dL/dh = sum over (next neuron, gate) of
        // weight * that gate's delta. Like calculateAndSetRawNodeDeltas, it
        // leaves the layer's own activation derivative to computeGateDeltas().
        template<typename LayerType, typename NextLayerType, size_t GateMultiplier>
        static void calculateAndSetRawNodeDeltasFromGates(LayerType& layer, const NextLayerType& nextLayer)
        {
            for(size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer;++neuron)
            {
                detail::ExactSum<ValueType> sum;
                for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
                {
                    for (size_t gate = 0; gate < GateMultiplier; ++gate)
                    {
                        sum.add(layer.getWeightForNeuronAndConnection(neuron, nextNeuron * GateMultiplier + gate), nextLayer.getGateDeltaForNeuron(nextNeuron, gate));
                    }
                }
                layer.setNodeDeltaForNeuron(neuron, sum.value());
            }
        }

        template<typename LayerType, typename NextLayerType, size_t GateMultiplier>
        static void calculateAndSetNodeDeltasGated(LayerType& layer, const NextLayerType& nextLayer)
        {
            for(size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer;++neuron)
            {
                detail::ExactSum<ValueType> sum;
                for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
                {
                    const ValueType nextDelta = nextLayer.getNodeDeltaForNeuron(nextNeuron);
                    for (size_t gate = 0; gate < GateMultiplier; ++gate)
                    {
                        sum.add(layer.getWeightForNeuronAndConnection(neuron, nextNeuron * GateMultiplier + gate), nextDelta);
                    }
                }

                const ValueType nodeDelta = detail::LimitedProduct<ValueType>::of(sum.value(), TransferFunctionsPolicy::hiddenNeuronActivationFunctionDerivative(layer.getActivationDerivativeArgumentForNeuron(neuron)));

                layer.setNodeDeltaForNeuron(neuron, nodeDelta);
            }
        }
    };

    template<typename TransferFunctionsPolicy, typename OutputLayerType>
    struct OutputLayerNodeDeltasCalculator
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static void calculateOutputLayerNodeDeltas(OutputLayerType& outputLayer, ValueType const* const targetValues)
        {
            ValueType error;
            ValueType outputValueForNeuron;
            ValueType activationFunctionDerivative;
            ValueType nodeDelta;

            for(size_t neuron = 0; neuron < OutputLayerType::NumberOfNeuronsInLayer;++neuron)
            {
                outputValueForNeuron = outputLayer.getOutputValueForNeuron(neuron);
                error = detail::LimitedDifference<ValueType>::of(targetValues[neuron], outputValueForNeuron);
                activationFunctionDerivative = TransferFunctionsPolicy::outputNeuronActivationFunctionDerivative(outputLayer.getActivationDerivativeArgumentForNeuron(neuron));
                nodeDelta = detail::LimitedProduct<ValueType>::of(error, activationFunctionDerivative);
                
                outputLayer.setNodeDeltaForNeuron(neuron, nodeDelta);
            }
        }
    };

    template<typename TransferFunctionsPolicy, typename OutputLayerType>
    struct ClassificationOutputLayerNodeDeltasCalculator
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;
        
        static void calculateOutputLayerNodeDeltas(OutputLayerType& outputLayer, ValueType const* const targetValues)
        {
            ValueType outputValues[OutputLayerType::NumberOfNeuronsInLayer];
            ValueType results[OutputLayerType::NumberOfNeuronsInLayer];

            for(size_t neuron = 0; neuron < OutputLayerType::NumberOfNeuronsInLayer;++neuron)
            {
                outputValues[neuron] = outputLayer.getOutputValueForNeuron(neuron);
            }

            TransferFunctionsPolicy::outputNeuronActivationFunctionDerivative(&outputValues[0], targetValues, &results[0], OutputLayerType::NumberOfNeuronsInLayer);

            for(size_t neuron = 0; neuron < OutputLayerType::NumberOfNeuronsInLayer;++neuron)
            {
                outputLayer.setNodeDeltaForNeuron(neuron, results[neuron]);
            }
        }
    };

    template<typename TransferFunctionsPolicy, typename OutputLayerType, outputLayerConfiguration_e OutputLayerConfiguration>
    struct OutputLayerNodeDeltasCalculatorChooser
    {
    };

    template<typename TransferFunctionsPolicy, typename OutputLayerType>
    struct OutputLayerNodeDeltasCalculatorChooser<TransferFunctionsPolicy, OutputLayerType, FeedForwardOutputLayerConfiguration>
    {
        typedef OutputLayerNodeDeltasCalculator<TransferFunctionsPolicy, OutputLayerType> OutputLayerNodeDeltasCalculatorType;
    };

    template<typename TransferFunctionsPolicy, typename OutputLayerType>
    struct OutputLayerNodeDeltasCalculatorChooser<TransferFunctionsPolicy, OutputLayerType, ClassifierOutputLayerConfiguration>
    {
        typedef ClassificationOutputLayerNodeDeltasCalculator<TransferFunctionsPolicy, OutputLayerType> OutputLayerNodeDeltasCalculatorType;
    };

    template<typename ValueType, typename GradientsManagerType, size_t NumberOfBiasNeurons>
    struct BiasGradientsCalculator
    {
    };
    
    template<typename ValueType, typename GradientsManagerType>
    struct BiasGradientsCalculator<ValueType, GradientsManagerType, 1>
    {
        template<typename LayerType, typename NextLayerType>
        static void calculateAndUpdateGradients(LayerType& layer, const NextLayerType& nextLayer, GradientsManagerType& gradientsManager)
        {
            const ValueType biasNeuronOutputValue = layer.getBiasNeuronOutputValue();
            ValueType nodeDelta;
            ValueType gradient;

            for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
            {
                nodeDelta = nextLayer.getNodeDeltaForNeuron(nextNeuron);
                gradient = detail::LimitedProduct<ValueType>::of(biasNeuronOutputValue, nodeDelta);
                gradientsManager.updateBiasGradients(layer, nextNeuron, gradient);
            }
        }
    };
    
    template<typename ValueType, typename GradientsManagerType>
    struct BiasGradientsCalculator<ValueType, GradientsManagerType, 0>
    {
        template<typename LayerType, typename NextLayerType>
        static void calculateAndUpdateGradients(LayerType& layer, const NextLayerType& nextLayer, GradientsManagerType& gradientsManager)
        {
            (void)layer; // Suppress unused parameter warning
            (void)nextLayer; // Suppress unused parameter warning
            (void)gradientsManager; // Suppress unused parameter warning
        }
    };

    template<typename ValueType, typename GradientsManagerType, outputLayerConfiguration_e OutputLayerConfiguration, size_t NumberOfBiasNeurons>
    struct OutputLayerBiasGradientsCalculator
    {
    };
    
    template<typename ValueType, typename GradientsManagerType>
    struct OutputLayerBiasGradientsCalculator<ValueType, GradientsManagerType, FeedForwardOutputLayerConfiguration, 1>
    {
        template<typename LayerType, typename NextLayerType>
        static void calculateAndUpdateGradients(LayerType& layer, const NextLayerType& nextLayer, GradientsManagerType& gradientsManager)
        {
            const ValueType biasNeuronOutputValue = layer.getBiasNeuronOutputValue();
            ValueType nodeDelta;
            ValueType gradient;

            for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
            {
                nodeDelta = nextLayer.getNodeDeltaForNeuron(nextNeuron);
                gradient = detail::LimitedProduct<ValueType>::of(biasNeuronOutputValue, nodeDelta);
                gradientsManager.updateBiasGradients(layer, nextNeuron, gradient);
            }
        }
    };
    
    template<typename ValueType, typename GradientsManagerType>
    struct OutputLayerBiasGradientsCalculator<ValueType, GradientsManagerType, ClassifierOutputLayerConfiguration, 1>
    {
        template<typename LayerType, typename NextLayerType>
        static void calculateAndUpdateGradients(LayerType& layer, const NextLayerType& nextLayer, GradientsManagerType& gradientsManager)
        {
            const ValueType biasNeuronOutputValue = layer.getBiasNeuronOutputValue();
            ValueType nodeDelta;
            ValueType gradient;

            for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
            {
                nodeDelta = nextLayer.getNodeDeltaForNeuron(nextNeuron);
                gradient = detail::LimitedProduct<ValueType>::of(biasNeuronOutputValue, nodeDelta);
                gradientsManager.updateBiasGradients(layer, nextNeuron, gradient);
            }
        }
    };
    
    template<typename ValueType, typename GradientsManagerType, outputLayerConfiguration_e OutputLayerConfiguration>
    struct OutputLayerBiasGradientsCalculator<ValueType, GradientsManagerType, OutputLayerConfiguration, 0>
    {
        template<typename LayerType, typename NextLayerType>
        static void calculateAndUpdateGradients(LayerType& layer, const NextLayerType& nextLayer, GradientsManagerType& gradientsManager)
        {
            (void)layer;
            (void)nextLayer;
            (void)gradientsManager;
        }
    };

    template<typename ValueType, typename GradientsManagerType, size_t NumberOfBiasNeurons>
    struct GatedBiasGradientsHelper
    {
    };

    template<typename ValueType, typename GradientsManagerType>
    struct GatedBiasGradientsHelper<ValueType, GradientsManagerType, 1>
    {
        template<typename LayerType, typename LstmLayerType, size_t GateMultiplier>
        static void calculate(LayerType& layer, const LstmLayerType& lstmLayer, GradientsManagerType& gradientsManager)
        {
            const ValueType biasOutput = layer.getBiasNeuronOutputValue();
            for (size_t hiddenNeuron = 0; hiddenNeuron < LstmLayerType::NumberOfNeuronsInLayer; ++hiddenNeuron)
            {
                for (size_t gate = 0; gate < GateMultiplier; ++gate)
                {
                    const size_t conn = hiddenNeuron * GateMultiplier + gate;
                    const ValueType gradient = detail::LimitedProduct<ValueType>::of(biasOutput, lstmLayer.getGateDeltaForNeuron(hiddenNeuron, gate));
                    gradientsManager.updateBiasGradients(layer, conn, gradient);
                }
            }
        }
    };

    template<typename ValueType, typename GradientsManagerType>
    struct GatedBiasGradientsHelper<ValueType, GradientsManagerType, 0>
    {
        template<typename LayerType, typename LstmLayerType, size_t GateMultiplier>
        static void calculate(LayerType& layer, const LstmLayerType& lstmLayer, GradientsManagerType& gradientsManager)
        {
            (void)layer;
            (void)lstmLayer;
            (void)gradientsManager;
        }
    };

    template<typename TransferFunctionsPolicy, typename GradientsManagerType>
    struct GradientsCalculator
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        template<typename LayerType, typename NextLayerType>
        static void calculateAndUpdateGradients(LayerType& layer, const NextLayerType& nextLayer, GradientsManagerType& gradientsManager)
        {
            typedef BiasGradientsCalculator<ValueType, GradientsManagerType, LayerType::NumberOfBiasNeuronsInLayer> BiasGradientsCalculatorType;
            ValueType outputValue;
            ValueType nodeDelta;
            ValueType gradient;

            for (size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer; ++neuron)
            {
                outputValue = layer.getOutputValueForNeuron(neuron);
                for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
                {
                    nodeDelta = nextLayer.getNodeDeltaForNeuron(nextNeuron);
                    gradient = detail::LimitedProduct<ValueType>::of(outputValue, nodeDelta);
                    gradientsManager.updateGradients(layer, neuron, nextNeuron, gradient);
                }
            }

            BiasGradientsCalculatorType::calculateAndUpdateGradients(layer, nextLayer, gradientsManager);
        }

        template<typename LayerType, typename LstmLayerType, size_t GateMultiplier>
        static void calculateAndUpdateGradientsGated(LayerType& layer, const LstmLayerType& lstmLayer, GradientsManagerType& gradientsManager)
        {
            ValueType outputValue;
            ValueType gradient;

            for (size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer; ++neuron)
            {
                outputValue = layer.getOutputValueForNeuron(neuron);
                for (size_t hiddenNeuron = 0; hiddenNeuron < LstmLayerType::NumberOfNeuronsInLayer; ++hiddenNeuron)
                {
                    for (size_t gate = 0; gate < GateMultiplier; ++gate)
                    {
                        const size_t conn = hiddenNeuron * GateMultiplier + gate;
                        gradient = detail::LimitedProduct<ValueType>::of(outputValue, lstmLayer.getGateDeltaForNeuron(hiddenNeuron, gate));
                        gradientsManager.updateGradients(layer, neuron, conn, gradient);
                    }
                }
            }

            // Update bias gradients for all gate connections
            GatedBiasGradientsHelper<ValueType, GradientsManagerType, LayerType::NumberOfBiasNeuronsInLayer>::template
                calculate<LayerType, LstmLayerType, GateMultiplier>(layer, lstmLayer, gradientsManager);
        }

        // Recurrent weights of a gated layer: like calculateAndUpdateGradientsGated,
        // but with the delta of the gate's recurrent term. The recurrent layer
        // holds h_{t-1} (see HiddenLayer::latchPreviousOutputs) and has no bias.
        template<typename LayerType, typename LstmLayerType, size_t GateMultiplier>
        static void calculateAndUpdateRecurrentGradientsGated(LayerType& layer, const LstmLayerType& lstmLayer, GradientsManagerType& gradientsManager)
        {
            ValueType outputValue;
            ValueType gradient;

            for (size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer; ++neuron)
            {
                outputValue = layer.getOutputValueForNeuron(neuron);
                for (size_t hiddenNeuron = 0; hiddenNeuron < LstmLayerType::NumberOfNeuronsInLayer; ++hiddenNeuron)
                {
                    for (size_t gate = 0; gate < GateMultiplier; ++gate)
                    {
                        const size_t conn = hiddenNeuron * GateMultiplier + gate;
                        gradient = detail::LimitedProduct<ValueType>::of(outputValue, lstmLayer.getRecurrentGateDeltaForNeuron(hiddenNeuron, gate));
                        gradientsManager.updateGradients(layer, neuron, conn, gradient);
                    }
                }
            }
        }

        template<typename LayerType, typename NextLayerType>
        static void calculateAndUpdateOutputLayerGradients(LayerType& hiddenLayer, const NextLayerType& outputLayer, GradientsManagerType& gradientsManager)
        {
            typedef OutputLayerBiasGradientsCalculator<ValueType, GradientsManagerType, NextLayerType::OutputLayerConfiguration, LayerType::NumberOfBiasNeuronsInLayer> BiasGradientsCalculatorType;
            ValueType outputValue;
            ValueType nodeDelta;
            ValueType gradient;

            for (size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer; ++neuron)
            {
                outputValue = hiddenLayer.getOutputValueForNeuron(neuron);
                
                for (size_t nextNeuron = 0; nextNeuron < NextLayerType::NumberOfNeuronsInLayer; ++nextNeuron)
                {
                    nodeDelta = outputLayer.getNodeDeltaForNeuron(nextNeuron);
                    gradient = detail::LimitedProduct<ValueType>::of(outputValue, nodeDelta);
                    gradientsManager.updateGradients(hiddenLayer, neuron, nextNeuron, gradient);
                }
            }

            BiasGradientsCalculatorType::calculateAndUpdateGradients(hiddenLayer, outputLayer, gradientsManager);
        }
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct BackPropagationParent
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;
        typedef typename detail::gradient_clipping_policy_of<TransferFunctionsPolicy>::type GradientClippingPolicy;
        typedef typename detail::weight_decay_policy_of<TransferFunctionsPolicy>::type WeightDecayPolicy;
        typedef typename detail::learning_rate_schedule_policy_of<TransferFunctionsPolicy>::type LearningRateSchedulePolicy;
        typedef typename detail::optimizer_policy_of<TransferFunctionsPolicy>::type OptimizerPolicy;

        ValueType getAccelerationRate() const
        {
            return this->mAccelerationRate;
        }

        ValueType getLearningRate() const
        {
            return this->mLearningRate;
        }

        ValueType getMomentumRate() const
        {
            return this->mMomentumRate;
        }

        void initialize()
        {
            this->mLearningRate = TransferFunctionsPolicy::initialLearningRate();
            this->mMomentumRate = TransferFunctionsPolicy::initialMomentumRate();
            this->mAccelerationRate = TransferFunctionsPolicy::initialAccelerationRate();
            this->mLearningRateSchedule.initialize(this->mLearningRate);
            this->mOptimizer.initialize();
        }

        void setAccelerationRate(const ValueType& value)
        {
            this->mAccelerationRate = value;
        }

        void setLearningRate(const ValueType& value)
        {
            this->mLearningRate = value;
        }

        void setMomentumRate(const ValueType& value)
        {
            this->mMomentumRate = value;
        }

        void stepLearningRate()
        {
            this->mLearningRate = this->mLearningRateSchedule.step(this->mLearningRate);
        }

        // Called once per weight update (every trainNetwork() with BatchSize 1,
        // the last sample of each batch otherwise), before any weight moves:
        // advances the optimizer's timestep (Adam's bias correction) once per
        // update. It used to advance once per layer.
        void beginTrainingStep()
        {
            this->mOptimizer.step();
        }

        template<typename LayerType, typename PreviousLayerType>
        void updateConnectionWeights(LayerType& layer, PreviousLayerType& previousLayer)
        {
            updateConnectionWeightsImpl<LayerType, PreviousLayerType>(layer, previousLayer, OptimizerIsAdam());
        }

        template<typename LayerType, typename PreviousLayerType, size_t GateMultiplier>
        void updateConnectionWeightsGated(LayerType& layer, PreviousLayerType& previousLayer)
        {
            updateConnectionWeightsGatedImpl<LayerType, PreviousLayerType, GateMultiplier>(layer, previousLayer, OptimizerIsAdam());
        }

    protected:
        BackPropagationParent() : mLearningRate(0), mMomentumRate(0), mAccelerationRate(0)
        {
        }

        ~BackPropagationParent(){}

        ValueType mLearningRate;
        ValueType mMomentumRate;
        ValueType mAccelerationRate;
        LearningRateSchedulePolicy mLearningRateSchedule;
        OptimizerPolicy mOptimizer;

    private:
        // Tag types for compile-time dispatch
        struct AdamTag {};
        struct SgdTag {};
        typedef typename detail::conditional<OptimizerPolicy::IsAdam, AdamTag, SgdTag>::type OptimizerIsAdam;

        // SGD weight update (default)
        template<typename LayerType, typename PreviousLayerType>
        void updateConnectionWeightsImpl(LayerType& layer, PreviousLayerType& previousLayer, SgdTag)
        {
            (void)layer;
            typedef BiasNeuronConnectionWeightUpdater<ValueType, PreviousLayerType::NumberOfBiasNeuronsInLayer> BiasNeuronConnectionWeightUpdaterType;
            ValueType previousDeltaWeight;
            ValueType currentDeltaWeight;
            ValueType newDeltaWeight;
            ValueType currentWeight;
            ValueType gradient;

            for (size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer; ++neuron)
            {
                for (size_t previousNeuron = 0; previousNeuron < PreviousLayerType::NumberOfNeuronsInLayer; ++previousNeuron)
                {
                    previousDeltaWeight = previousLayer.getPreviousDeltaWeightForNeuronAndConnection(previousNeuron, neuron);
                    currentDeltaWeight = previousLayer.getDeltaWeightForNeuronAndConnection(previousNeuron, neuron);
                    gradient = GradientClippingPolicy::clip(previousLayer.getGradientForNeuronAndConnection(previousNeuron, neuron));
                    newDeltaWeight = detail::MomentumStep<ValueType>::of(this->mLearningRate, gradient, this->mMomentumRate, currentDeltaWeight, this->mAccelerationRate, previousDeltaWeight);
                    currentWeight = WeightDecayPolicy::applyDecay(previousLayer.getWeightForNeuronAndConnection(previousNeuron, neuron), this->mLearningRate);

                    previousLayer.setDeltaWeightForNeuronAndConnection(previousNeuron, neuron, newDeltaWeight);
                    previousLayer.setWeightForNeuronAndConnection(previousNeuron, neuron, detail::LimitedAddition<ValueType>::of(currentWeight, newDeltaWeight));
                }

                BiasNeuronConnectionWeightUpdaterType::template updateBiasConnectionWeights<GradientClippingPolicy>(previousLayer, neuron, this->mLearningRate, this->mMomentumRate, this->mAccelerationRate);
            }
        }

        // Adaptive-optimizer (Adam, RMSprop) weight update. The timestep was
        // advanced once for this training step by beginTrainingStep(). Weight
        // decay shrinks each weight before the adaptive step (decoupled, as in
        // AdamW), the same operation the SGD path applies; biases are not
        // decayed, also as in SGD.
        template<typename LayerType, typename PreviousLayerType>
        void updateConnectionWeightsImpl(LayerType& layer, PreviousLayerType& previousLayer, AdamTag)
        {
            (void)layer;
            typedef BiasNeuronOptimizerWeightUpdater<ValueType, PreviousLayerType::NumberOfBiasNeuronsInLayer> BiasNeuronOptimizerWeightUpdaterType;
            ValueType gradient;

            for (size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer; ++neuron)
            {
                for (size_t previousNeuron = 0; previousNeuron < PreviousLayerType::NumberOfNeuronsInLayer; ++previousNeuron)
                {
                    gradient = GradientClippingPolicy::clip(previousLayer.getGradientForNeuronAndConnection(previousNeuron, neuron));
                    previousLayer.setWeightForNeuronAndConnection(previousNeuron, neuron, WeightDecayPolicy::applyDecay(previousLayer.getWeightForNeuronAndConnection(previousNeuron, neuron), this->mLearningRate));
                    this->mOptimizer.template updateWeights<LayerType>(previousLayer, previousNeuron, neuron, gradient, this->mLearningRate);
                }

                BiasNeuronOptimizerWeightUpdaterType::template updateBiasConnectionWeights<GradientClippingPolicy, LayerType>(this->mOptimizer, previousLayer, neuron, this->mLearningRate);
            }
        }

        // SGD gated weight update (default)
        template<typename LayerType, typename PreviousLayerType, size_t GateMultiplier>
        void updateConnectionWeightsGatedImpl(LayerType& layer, PreviousLayerType& previousLayer, SgdTag)
        {
            (void)layer;
            typedef BiasNeuronConnectionWeightUpdater<ValueType, PreviousLayerType::NumberOfBiasNeuronsInLayer> BiasNeuronConnectionWeightUpdaterType;
            ValueType previousDeltaWeight;
            ValueType currentDeltaWeight;
            ValueType newDeltaWeight;
            ValueType currentWeight;
            ValueType gradient;

            for (size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer; ++neuron)
            {
                for (size_t previousNeuron = 0; previousNeuron < PreviousLayerType::NumberOfNeuronsInLayer; ++previousNeuron)
                {
                    for (size_t gate = 0; gate < GateMultiplier; ++gate)
                    {
                        const size_t conn = neuron * GateMultiplier + gate;
                        previousDeltaWeight = previousLayer.getPreviousDeltaWeightForNeuronAndConnection(previousNeuron, conn);
                        currentDeltaWeight = previousLayer.getDeltaWeightForNeuronAndConnection(previousNeuron, conn);

                        gradient = GradientClippingPolicy::clip(previousLayer.getGradientForNeuronAndConnection(previousNeuron, conn));

                        newDeltaWeight = detail::MomentumStep<ValueType>::of(this->mLearningRate, gradient, this->mMomentumRate, currentDeltaWeight, this->mAccelerationRate, previousDeltaWeight);
                        currentWeight = WeightDecayPolicy::applyDecay(previousLayer.getWeightForNeuronAndConnection(previousNeuron, conn), this->mLearningRate);

                        previousLayer.setDeltaWeightForNeuronAndConnection(previousNeuron, conn, newDeltaWeight);
                        previousLayer.setWeightForNeuronAndConnection(previousNeuron, conn, detail::LimitedAddition<ValueType>::of(currentWeight, newDeltaWeight));
                    }
                }

                for (size_t gate = 0; gate < GateMultiplier; ++gate)
                {
                    BiasNeuronConnectionWeightUpdaterType::template updateBiasConnectionWeights<GradientClippingPolicy>(previousLayer, neuron * GateMultiplier + gate, this->mLearningRate, this->mMomentumRate, this->mAccelerationRate);
                }
            }
        }

        // Adaptive-optimizer gated weight update: every gate's weights and
        // bias, with the same decay and clipping as the ungated path above.
        template<typename LayerType, typename PreviousLayerType, size_t GateMultiplier>
        void updateConnectionWeightsGatedImpl(LayerType& layer, PreviousLayerType& previousLayer, AdamTag)
        {
            (void)layer;
            typedef BiasNeuronOptimizerWeightUpdater<ValueType, PreviousLayerType::NumberOfBiasNeuronsInLayer> BiasNeuronOptimizerWeightUpdaterType;
            ValueType gradient;

            for (size_t neuron = 0; neuron < LayerType::NumberOfNeuronsInLayer; ++neuron)
            {
                for (size_t previousNeuron = 0; previousNeuron < PreviousLayerType::NumberOfNeuronsInLayer; ++previousNeuron)
                {
                    for (size_t gate = 0; gate < GateMultiplier; ++gate)
                    {
                        const size_t conn = neuron * GateMultiplier + gate;
                        gradient = GradientClippingPolicy::clip(previousLayer.getGradientForNeuronAndConnection(previousNeuron, conn));
                        previousLayer.setWeightForNeuronAndConnection(previousNeuron, conn, WeightDecayPolicy::applyDecay(previousLayer.getWeightForNeuronAndConnection(previousNeuron, conn), this->mLearningRate));
                        this->mOptimizer.template updateWeights<LayerType>(previousLayer, previousNeuron, conn, gradient, this->mLearningRate);
                    }
                }

                for (size_t gate = 0; gate < GateMultiplier; ++gate)
                {
                    BiasNeuronOptimizerWeightUpdaterType::template updateBiasConnectionWeights<GradientClippingPolicy, LayerType>(this->mOptimizer, previousLayer, neuron * GateMultiplier + gate, this->mLearningRate);
                }
            }
        }

    private:
        BackPropagationParent(const BackPropagationParent&) = delete; // non-copyable
        BackPropagationParent& operator=(const BackPropagationParent&) = delete; // non-assignable
        static_assert(BatchSize > 0, "Invalid batch size.");
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct NullTrainingPolicy
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        ValueType getAccelerationRate() const
        {
            return 0;
        }
        
        ValueType getLearningRate() const
        {
            return 0;
        }

        ValueType getMomentumRate() const
        {
            return 0;
        }

        void initialize()
        {
        }
        
        void setAccelerationRate(const ValueType&)
        {
        }
        
        void setLearningRate(const ValueType&)
        {
        }
        
        void setMomentumRate(const ValueType&)
        {
        }

        template<typename NNType>
        void trainNetwork(NNType& nn, ValueType const* const targetValues)
        {
            (void)nn; // Suppress unused parameter warning
            (void)targetValues; // Suppress unused parameter warning
        }
    };

    template<typename ValueType>
    struct Connection
    {
        typedef ValueType ConnectionValueType;

        static const bool IsTrainable = false;

        Connection() : mWeight(0)
        {
        }

        ValueType getDeltaWeight() const
        {
            return 0;
        }

        ValueType getGradient() const
        {
            return 0;
        }

        ValueType getPreviousDeltaWeight() const
        {
            return 0;
        }

        ValueType getWeight() const
        {
            return this->mWeight;
        }

        void setDeltaWeight(const ValueType&)
        {
        }

        void setGradient(const ValueType&)
        {
        }
        
        void setWeight(const ValueType& value)
        {
            this->mWeight = value;
        }

        void * operator new(size_t, void *p)
        {
            return p;
        }
    protected:
        ValueType mWeight;
    };

    template<typename ValueType>
    struct TrainableConnection : public Connection<ValueType>
    {
        typedef ValueType ConnectionValueType;

        static const bool IsTrainable = true;

        TrainableConnection() : mDeltaWeight(0), mPreviousDeltaWeight(0), mGradient(0)
        {
        }

        ValueType getDeltaWeight() const
        {
            return this->mDeltaWeight;
        }

        ValueType getGradient() const
        {
            return this->mGradient;
        }

        ValueType getPreviousDeltaWeight() const
        {
            return this->mPreviousDeltaWeight;
        }

        void setDeltaWeight(const ValueType& value)
        {
            this->mPreviousDeltaWeight = this->mDeltaWeight;
            this->mDeltaWeight = value;
        }

        void setGradient(const ValueType& value)
        {
            this->mGradient = value;
        }

        // Adam moment accessors: reuse mDeltaWeight as first moment (m)
        // and mPreviousDeltaWeight as second moment (v). These bypass the
        // auto-copy in setDeltaWeight so Adam can update m and v independently.
        ValueType getFirstMoment() const { return this->mDeltaWeight; }
        void setFirstMoment(const ValueType& value) { this->mDeltaWeight = value; }
        ValueType getSecondMoment() const { return this->mPreviousDeltaWeight; }
        void setSecondMoment(const ValueType& value) { this->mPreviousDeltaWeight = value; }

    protected:
        ValueType mDeltaWeight;
        ValueType mPreviousDeltaWeight;
        ValueType mGradient;
    };

    template<typename ValueType, bool IsTrainable>
    struct ConnectionTypeSelector
    {
    };

    template<typename ValueType>
    struct ConnectionTypeSelector<ValueType, true>
    {
        typedef TrainableConnection<ValueType> ConnectionType;
    };

    template<typename ValueType>
    struct ConnectionTypeSelector<ValueType, false>
    {
        typedef Connection<ValueType> ConnectionType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct Neuron
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;

        ValueType getOutputValue() const
        {
            return this->mOutputValue;
        }

        // sum += output * weight, for the neuron that the connection leads to.
        void addOutputValueForConnection(const size_t connection, detail::ExactSum<ValueType>& sum) const
        {
            sum.add(this->mOutputValue, this->getWeightForConnection(connection));
        }
        
        ValueType getWeightForConnection(const size_t connection) const
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            const ConnectionType* pConnection = reinterpret_cast<const ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            return pConnection->getWeight();
        }

        void initializeWeights()
        {
            for (size_t nextNeuron = 0; nextNeuron < NumberOfOutgoingConnections; ++nextNeuron)
            {
                this->setWeightForConnection(nextNeuron, TransferFunctionsPolicy::generateRandomWeight());
            }
        }

        void setWeightForConnection(const size_t connection, const ValueType& weight)
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            ConnectionType* pConnection = reinterpret_cast<ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            pConnection->setWeight(weight);
        }

        void setOutputValue(const ValueType& value)
        {
            this->mOutputValue = value;
        }

        void * operator new(size_t, void *p)
        {
            return p;
        }

    protected: // Don't instantiate class. Only for use by child classses
        Neuron()
        {
            size_t bufferIndex;
            for(size_t index = 0;index < NumberOfOutgoingConnections;++index)
            {
                bufferIndex = index * sizeof(ConnectionType);
                new (&this->mOutgoingConnectionsBuffer[bufferIndex]) ConnectionType();
            }

            this->mOutputValue = static_cast<ValueType>(0);
        }
        
        alignas(ConnectionType) unsigned char mOutgoingConnectionsBuffer[NumberOfOutgoingConnections * sizeof(ConnectionType)];
        ValueType mOutputValue;
        
        static_assert(NumberOfOutgoingConnections > 0, "Invalid number of outgoing connections.");
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct TrainableNeuron : public Neuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef Neuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> ParentType;
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;

        ValueType getDeltaWeightForConnection(const size_t connection) const
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            const ConnectionType* pConnection = reinterpret_cast<const ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            return pConnection->getDeltaWeight();
        }

        ValueType getGradientForConnection(const size_t connection) const
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            const ConnectionType* pConnection = reinterpret_cast<const ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            return pConnection->getGradient();
        }

        ValueType getNodeDelta() const
        {
            return this->mNodeDelta;
        }

        ValueType getPreviousDeltaWeightForConnection(const size_t connection) const
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            const ConnectionType* pConnection = reinterpret_cast<const ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            return pConnection->getPreviousDeltaWeight();
        }

        void initializeWeights()
        {
            ParentType::initializeWeights();

            for (size_t nextNeuron = 0; nextNeuron < NumberOfOutgoingConnections; ++nextNeuron)
            {
                this->setDeltaWeightForConnection(nextNeuron, TransferFunctionsPolicy::initialDeltaWeight());
            }
        }

        void setDeltaWeightForConnection(const size_t connection, const ValueType& deltaWeight)
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            ConnectionType* pConnection = reinterpret_cast<ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            pConnection->setDeltaWeight(deltaWeight);
        }

        ValueType getFirstMomentForConnection(const size_t connection) const
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            const ConnectionType* pConnection = reinterpret_cast<const ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            return pConnection->getFirstMoment();
        }

        void setFirstMomentForConnection(const size_t connection, const ValueType& value)
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            ConnectionType* pConnection = reinterpret_cast<ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            pConnection->setFirstMoment(value);
        }

        ValueType getSecondMomentForConnection(const size_t connection) const
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            const ConnectionType* pConnection = reinterpret_cast<const ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            return pConnection->getSecondMoment();
        }

        void setSecondMomentForConnection(const size_t connection, const ValueType& value)
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            ConnectionType* pConnection = reinterpret_cast<ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            pConnection->setSecondMoment(value);
        }

        void setGradientForConnection(const size_t connection, const ValueType& gradient)
        {
            const size_t bufferIndex = connection * sizeof(ConnectionType);
            ConnectionType* pConnection = reinterpret_cast<ConnectionType*>(&this->mOutgoingConnectionsBuffer[bufferIndex]);
            pConnection->setGradient(gradient);
        }

        void setNodeDelta(const ValueType& value)
        {
            this->mNodeDelta = value;
        }
        
    protected: // Don't instantiate class. Only for use by child classses
        TrainableNeuron()
        {
            this->mNodeDelta = static_cast<ValueType>(0);
        }
        
        ValueType mNodeDelta;

        static_assert(NumberOfOutgoingConnections > 0, "Invalid number of outgoing connections.");
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct InputLayerNeuron : public Neuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename NeuronTransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct TrainableInputLayerNeuron : public TrainableNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename NeuronTransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy,
            bool IsTrainable
            >
    struct InputLayerNeuronTypeSelector
    {
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct InputLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, true>
    {
        typedef TrainableInputLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> InputLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct InputLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, false>
    {
        typedef InputLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> InputLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuron : public Neuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct TrainableHiddenLayerNeuron : public TrainableNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct GruHiddenLayerNeuron : public Neuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename NeuronTransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;

        ValueType getState(void) const { return this->mPreviousOutput; }
        void setState(const ValueType& state) { this->mPreviousOutput = state; }

        void setGateActivations(const ValueType& updateGate, const ValueType& resetGate,
                                const ValueType& candidateActivation, const ValueType& prevOutput,
                                const ValueType& recurrentSum)
        {
            mUpdateGateActivation = updateGate;
            mResetGateActivation = resetGate;
            mCandidateActivation = candidateActivation;
            mPreviousOutput = prevOutput;
            mRecurrentSum = recurrentSum;
        }

        ValueType getUpdateGateActivation() const { return mUpdateGateActivation; }
        ValueType getResetGateActivation() const { return mResetGateActivation; }
        ValueType getCandidateActivation() const { return mCandidateActivation; }
        ValueType getPreviousOutput() const { return mPreviousOutput; }
        ValueType getRecurrentSum() const { return mRecurrentSum; }

    private:
        ValueType mUpdateGateActivation;
        ValueType mResetGateActivation;
        ValueType mCandidateActivation;
        ValueType mPreviousOutput;
        ValueType mRecurrentSum;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct TrainableGruHiddenLayerNeuron : public TrainableNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename NeuronTransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;

        ValueType getState(void) const { return this->mPreviousOutput; }
        void setState(const ValueType& state) { this->mPreviousOutput = state; }

        void setGateActivations(const ValueType& updateGate, const ValueType& resetGate,
                                const ValueType& candidateActivation, const ValueType& prevOutput,
                                const ValueType& recurrentSum)
        {
            mUpdateGateActivation = updateGate;
            mResetGateActivation = resetGate;
            mCandidateActivation = candidateActivation;
            mPreviousOutput = prevOutput;
            mRecurrentSum = recurrentSum;
        }

        ValueType getUpdateGateActivation() const { return mUpdateGateActivation; }
        ValueType getResetGateActivation() const { return mResetGateActivation; }
        ValueType getCandidateActivation() const { return mCandidateActivation; }
        ValueType getPreviousOutput() const { return mPreviousOutput; }
        ValueType getRecurrentSum() const { return mRecurrentSum; }

        ValueType getGateDelta(const size_t gate) const { return mGateDeltas[gate]; }
        void setGateDelta(const size_t gate, const ValueType& delta) { mGateDeltas[gate] = delta; }

    private:
        ValueType mUpdateGateActivation;
        ValueType mResetGateActivation;
        ValueType mCandidateActivation;
        ValueType mPreviousOutput;
        ValueType mRecurrentSum;
        ValueType mGateDeltas[GRU_NUMBER_OF_GATES];
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct LstmHiddenLayerNeuron : public Neuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename NeuronTransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;

        ValueType getState(void) const { return this->mState; }
        void setState(const ValueType& state) { this->mState = state; }

        void setGateActivations(const ValueType& cellCandidate, const ValueType& inputGate,
                                const ValueType& forgetGate, const ValueType& outputGate,
                                const ValueType& prevCellState)
        {
            mCellCandidateActivation = cellCandidate;
            mInputGateActivation = inputGate;
            mForgetGateActivation = forgetGate;
            mOutputGateActivation = outputGate;
            mPreviousCellState = prevCellState;
        }

        ValueType getCellCandidateActivation() const { return mCellCandidateActivation; }
        ValueType getInputGateActivation() const { return mInputGateActivation; }
        ValueType getForgetGateActivation() const { return mForgetGateActivation; }
        ValueType getOutputGateActivation() const { return mOutputGateActivation; }
        ValueType getPreviousCellState() const { return mPreviousCellState; }

    private:
        ValueType mState;
        ValueType mCellCandidateActivation;
        ValueType mInputGateActivation;
        ValueType mForgetGateActivation;
        ValueType mOutputGateActivation;
        ValueType mPreviousCellState;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct TrainableLstmHiddenLayerNeuron : public TrainableNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename NeuronTransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;

        ValueType getState(void) const { return this->mState; }
        void setState(const ValueType& state) { this->mState = state; }

        void setGateActivations(const ValueType& cellCandidate, const ValueType& inputGate,
                                const ValueType& forgetGate, const ValueType& outputGate,
                                const ValueType& prevCellState)
        {
            mCellCandidateActivation = cellCandidate;
            mInputGateActivation = inputGate;
            mForgetGateActivation = forgetGate;
            mOutputGateActivation = outputGate;
            mPreviousCellState = prevCellState;
        }

        ValueType getCellCandidateActivation() const { return mCellCandidateActivation; }
        ValueType getInputGateActivation() const { return mInputGateActivation; }
        ValueType getForgetGateActivation() const { return mForgetGateActivation; }
        ValueType getOutputGateActivation() const { return mOutputGateActivation; }
        ValueType getPreviousCellState() const { return mPreviousCellState; }

        ValueType getGateDelta(const size_t gate) const { return mGateDeltas[gate]; }
        void setGateDelta(const size_t gate, const ValueType& delta) { mGateDeltas[gate] = delta; }

    private:
        ValueType mState;
        ValueType mCellCandidateActivation;
        ValueType mInputGateActivation;
        ValueType mForgetGateActivation;
        ValueType mOutputGateActivation;
        ValueType mPreviousCellState;
        ValueType mGateDeltas[LSTM_NUMBER_OF_GATES];
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy,
            bool IsTrainable,
            hiddenLayerConfiguration_e HiddenLayerConfig = NonRecurrentHiddenLayerConfig
            >
    struct HiddenLayerNeuronTypeSelector
    {
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, true, NonRecurrentHiddenLayerConfig>
    {
        typedef TrainableHiddenLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> HiddenLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, false, NonRecurrentHiddenLayerConfig>
    {
        typedef HiddenLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> HiddenLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, true, RecurrentHiddenLayerConfig>
    {
        typedef TrainableHiddenLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> HiddenLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, false, RecurrentHiddenLayerConfig>
    {
        typedef HiddenLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> HiddenLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, true, GRUHiddenLayerConfig>
    {
        typedef TrainableGruHiddenLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> HiddenLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, false, GRUHiddenLayerConfig>
    {
        typedef GruHiddenLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> HiddenLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, true, LSTMHiddenLayerConfig>
    {
        typedef TrainableLstmHiddenLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> HiddenLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, false, LSTMHiddenLayerConfig>
    {
        typedef LstmHiddenLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> HiddenLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct RecurrentLayerNeuron : public Neuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename NeuronTransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct TrainableRecurrentLayerNeuron : public TrainableNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename NeuronTransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = NumberOfOutgoingConnections;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy,
            bool IsTrainable
            >
    struct RecurrentLayerNeuronTypeSelector
    {
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct RecurrentLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, true>
    {
        typedef TrainableRecurrentLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> RecurrentLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct RecurrentLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, false>
    {
        typedef RecurrentLayerNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> RecurrentLayerNeuronType;
    };

    /** No connection leaves an output neuron: it holds an output value only. */
    template<
            typename ConnectionType,
            typename TransferFunctionsPolicy
            >
    struct OutputLayerNeuron
    {
        typedef ConnectionType NeuronConnectionType;
        typedef TransferFunctionsPolicy NeuronTransferFunctionsPolicy;
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfOutgoingConnectionsFromNeuron = 0;

        OutputLayerNeuron() : mOutputValue(static_cast<ValueType>(0))
        {
        }

        ValueType getOutputValue() const
        {
            return this->mOutputValue;
        }

        void setOutputValue(const ValueType& value)
        {
            this->mOutputValue = value;
        }

        // Draws one number and drops it. An output neuron used to have a
        // weight that nothing read, and without the draw every layer that is
        // initialized later, and a program that shares the generator, would
        // get other numbers from the same seed.
        void initializeWeights()
        {
            (void)TransferFunctionsPolicy::generateRandomWeight();
        }

        void * operator new(size_t, void *p)
        {
            return p;
        }

    private:
        ValueType mOutputValue;
    };

    template<
            typename ConnectionType,
            typename TransferFunctionsPolicy
            >
    struct TrainableOutputLayerNeuron : public OutputLayerNeuron<ConnectionType, TransferFunctionsPolicy>
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        TrainableOutputLayerNeuron() : mNodeDelta(static_cast<ValueType>(0))
        {
        }

        ValueType getNodeDelta() const
        {
            return this->mNodeDelta;
        }

        void setNodeDelta(const ValueType& value)
        {
            this->mNodeDelta = value;
        }

    private:
        ValueType mNodeDelta;
    };

    template<
            typename ConnectionType,
            typename TransferFunctionsPolicy,
            bool IsTrainable
            >
    struct OutputLayerNeuronTypeSelector
    {
    };

    template<
            typename ConnectionType,
            typename TransferFunctionsPolicy
            >
    struct OutputLayerNeuronTypeSelector<ConnectionType, TransferFunctionsPolicy, true>
    {
        typedef TrainableOutputLayerNeuron<ConnectionType, TransferFunctionsPolicy> OutputLayerNeuronType;
    };

    template<
            typename ConnectionType,
            typename TransferFunctionsPolicy
            >
    struct OutputLayerNeuronTypeSelector<ConnectionType, TransferFunctionsPolicy, false>
    {
        typedef OutputLayerNeuron<ConnectionType, TransferFunctionsPolicy> OutputLayerNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct BiasNeuron : public Neuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct TrainableBiasNeuron : public TrainableNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy>
    {
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy,
            bool IsTrainable
            >
    struct BiasNeuronTypeSelector
    {
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct BiasNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, true>
    {
        typedef TrainableBiasNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> BiasNeuronType;
    };

    template<
            typename ConnectionType,
            size_t NumberOfOutgoingConnections,
            typename TransferFunctionsPolicy
            >
    struct BiasNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy, false>
    {
        typedef BiasNeuron<ConnectionType, NumberOfOutgoingConnections, TransferFunctionsPolicy> BiasNeuronType;
    };

    /**
     * Each neuron's pre-activation, kept only for a layer whose activation
     * policy takes its derivative at the pre-activation (GELU; see
     * ActivationDerivativeTakesPreActivation). Otherwise the storage is an
     * empty base class and costs nothing.
     */
    template<typename ValueType, size_t NumberOfNeurons, bool StorePreActivations>
    struct PreActivationStorage
    {
        void setPreActivationForNeuron(const size_t neuron, const ValueType& value)
        {
            (void)neuron;
            (void)value;
        }
    };

    template<typename ValueType, size_t NumberOfNeurons>
    struct PreActivationStorage<ValueType, NumberOfNeurons, true>
    {
        PreActivationStorage()
        {
            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                this->mPreActivations[neuron] = static_cast<ValueType>(0);
            }
        }

        void setPreActivationForNeuron(const size_t neuron, const ValueType& value)
        {
            this->mPreActivations[neuron] = value;
        }

        ValueType getPreActivationForNeuron(const size_t neuron) const
        {
            return this->mPreActivations[neuron];
        }
    private:
        ValueType mPreActivations[NumberOfNeurons];
    };

    // The argument a layer passes to its activation derivative: the neuron's
    // output, or its stored pre-activation.
    template<bool UsePreActivation>
    struct ActivationDerivativeArgumentSelector
    {
        template<typename LayerType>
        static typename LayerType::ValueType get(const LayerType& layer, const size_t neuron)
        {
            return layer.getOutputValueForNeuron(neuron);
        }
    };

    template<>
    struct ActivationDerivativeArgumentSelector<true>
    {
        template<typename LayerType>
        static typename LayerType::ValueType get(const LayerType& layer, const size_t neuron)
        {
            return layer.getPreActivationForNeuron(neuron);
        }
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct Layer
    {
        typedef typename NeuronType::ValueType ValueType;
        typedef typename NeuronType::NeuronTransferFunctionsPolicy TransferFunctionsPolicy;

        static const size_t NumberOfNeuronsInLayer = NumberOfNeurons;

        // Whether the layer has this neuron, and the neuron this connection.
        // The layer's own accessors, which training uses, do not check; the
        // ones of NeuralNetwork do.
        static constexpr bool hasConnection(const size_t neuron, const size_t connection)
        {
            return (neuron < NumberOfNeurons) && (connection < NeuronType::NumberOfOutgoingConnectionsFromNeuron);
        }

        ValueType getGradientForNeuronAndConnection(const size_t neuron, const size_t connection) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getGradientForConnection(connection);
        }

        ValueType getDeltaWeightForNeuronAndConnection(const size_t neuron, const size_t connection) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getDeltaWeightForConnection(connection);
        }

        ValueType getNodeDeltaForNeuron(const size_t neuron) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getNodeDelta();
        }

        ValueType getOutputValueForNeuron(const size_t neuron) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getOutputValue();
        }

        // What the hidden activation's derivative is evaluated at. Layers that
        // keep pre-activations (HiddenLayer, OutputLayer) hide this.
        ValueType getActivationDerivativeArgumentForNeuron(const size_t neuron) const
        {
            return this->getOutputValueForNeuron(neuron);
        }

        // This layer's share of a next neuron's input: the sum of its neurons'
        // outputs times their weights to that neuron, not rounded yet.
        detail::ExactSum<ValueType> getWeightedSumForOutgoingConnection(const size_t connection) const
        {
            detail::ExactSum<ValueType> sum;

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                const size_t bufferIndex = neuron * sizeof(NeuronType);
                const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
                pNeuron->addOutputValueForConnection(connection, sum);
            }

            return sum;
        }

        ValueType getPreviousDeltaWeightForNeuronAndConnection(const size_t neuron, const size_t connection) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getPreviousDeltaWeightForConnection(connection);
        }

        ValueType getWeightForNeuronAndConnection(const size_t neuron, const size_t connection) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getWeightForConnection(connection);
        }

        void initializeWeights()
        {
            size_t bufferIndex;
            NeuronType* pNeuron;
            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
                pNeuron->initializeWeights();
            }
        }

        void setDeltaWeightForNeuronAndConnection(const size_t neuron, const size_t connection, const ValueType& value)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setDeltaWeightForConnection(connection, value);
        }

        ValueType getFirstMomentForNeuronAndConnection(const size_t neuron, const size_t connection) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getFirstMomentForConnection(connection);
        }

        void setFirstMomentForNeuronAndConnection(const size_t neuron, const size_t connection, const ValueType& value)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setFirstMomentForConnection(connection, value);
        }

        ValueType getSecondMomentForNeuronAndConnection(const size_t neuron, const size_t connection) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getSecondMomentForConnection(connection);
        }

        void setSecondMomentForNeuronAndConnection(const size_t neuron, const size_t connection, const ValueType& value)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setSecondMomentForConnection(connection, value);
        }

        void setGradientForNeuronAndConnection(const size_t neuron, const size_t connection, const ValueType& value)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setGradientForConnection(connection, value);
        }

        void setNodeDeltaForNeuron(const size_t neuron, const ValueType& value)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setNodeDelta(value);
        }
        
        void setWeightForNeuronAndConnection(const size_t neuron, const size_t connection, const ValueType& weight)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setWeightForConnection(connection, weight);
        }

        // Copy every outgoing weight of every neuron (all gate connections of
        // a gated layer included) from a layer of the same shape, whose
        // neurons may be trainable or not.
        template<typename OtherNeuronType>
        void copyWeightsFrom(const Layer<OtherNeuronType, NumberOfNeurons>& other)
        {
            static_assert(static_cast<size_t>(OtherNeuronType::NumberOfOutgoingConnectionsFromNeuron) == static_cast<size_t>(NeuronType::NumberOfOutgoingConnectionsFromNeuron),
                          "Weights can only be copied between layers of the same shape.");

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                for (size_t connection = 0; connection < NeuronType::NumberOfOutgoingConnectionsFromNeuron; ++connection)
                {
                    this->setWeightForNeuronAndConnection(neuron, connection, other.getWeightForNeuronAndConnection(neuron, connection));
                }
            }
        }

        void * operator new(size_t, void *p)
        {
            return p;
        }
        NeuronType* getNeuron(const size_t neuron)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            return reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
        }

    protected:
        Layer()
        {
            size_t bufferIndex;

            for(size_t neuronIndex = 0;neuronIndex < NumberOfNeurons;++neuronIndex)
            {
                bufferIndex = neuronIndex * sizeof(NeuronType);
                new (&this->mNeuronsBuffer[bufferIndex]) NeuronType();
            }
        }
        alignas(NeuronType) unsigned char mNeuronsBuffer[NumberOfNeurons * sizeof(NeuronType)];
        static_assert(NumberOfNeurons > 0, "Number neurons must be > 0");
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct LayerWithBias : public Layer<NeuronType, NumberOfNeurons>
    {
        typedef typename NeuronType::NeuronConnectionType ConnectionType;
        typedef typename NeuronType::ValueType ValueType;
        typedef typename NeuronType::NeuronTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef typename BiasNeuronTypeSelector<ConnectionType, NeuronType::NumberOfOutgoingConnectionsFromNeuron, TransferFunctionsPolicy, ConnectionType::IsTrainable>::BiasNeuronType BiasNeuronType;

        static const size_t NumberOfBiasNeuronsInLayer = 1;

        ValueType getBiasNeuronDeltaWeightForConnection(const size_t connection) const
        {
            return this->mBiasNeuron.getDeltaWeightForConnection(connection);
        }

        ValueType getBiasNeuronGradientForConnection(const size_t connection) const
        {
            return this->mBiasNeuron.getGradientForConnection(connection);
        }

        ValueType getBiasNeuronOutputValue() const
        {
            return this->mBiasNeuron.getOutputValue();
        }

        ValueType getBiasNeuronPreviousDeltaWeightForConnection(const size_t connection) const
        {
            return this->mBiasNeuron.getPreviousDeltaWeightForConnection(connection);
        }

        ValueType getBiasNeuronWeightForConnection(const size_t connection) const
        {
            return this->mBiasNeuron.getWeightForConnection(connection);
        }

        // The weighted sum above with the bias neuron's share.
        detail::ExactSum<ValueType> getWeightedSumWithBiasForOutgoingConnection(const size_t connection) const
        {
            detail::ExactSum<ValueType> sum = this->getWeightedSumForOutgoingConnection(connection);
            this->mBiasNeuron.addOutputValueForConnection(connection, sum);

            return sum;
        }

        void initializeNeurons()
        {
            this->mBiasNeuron.setOutputValue(TransferFunctionsPolicy::initialBiasOutputValue());
        }

        void initializeWeights()
        {
            Layer<NeuronType, NumberOfNeurons>::initializeWeights();

            this->mBiasNeuron.initializeWeights();
        }

        void setBiasNeuronDeltaWeightForConnection(const size_t connection, const ValueType& deltaWeight)
        {
            this->mBiasNeuron.setDeltaWeightForConnection(connection, deltaWeight);
        }

        void setBiasNeuronGradientForConnection(const size_t connection, const ValueType& value)
        {
            this->mBiasNeuron.setGradientForConnection(connection, value);
        }

        void setBiasNeuronWeightForConnection(const size_t connection, const ValueType& weight)
        {
            this->mBiasNeuron.setWeightForConnection(connection, weight);
        }

        // Copy the neurons' weights and the bias neuron's weights.
        template<typename OtherNeuronType>
        void copyWeightsFrom(const LayerWithBias<OtherNeuronType, NumberOfNeurons>& other)
        {
            Layer<NeuronType, NumberOfNeurons>::copyWeightsFrom(other);

            for (size_t connection = 0; connection < NeuronType::NumberOfOutgoingConnectionsFromNeuron; ++connection)
            {
                this->mBiasNeuron.setWeightForConnection(connection, other.getBiasNeuronWeightForConnection(connection));
            }
        }

        // Adaptive-optimizer moments of the bias connections (Adam, RMSprop).
        // Like the weights' moments, they reuse the delta-weight storage.
        ValueType getBiasNeuronFirstMomentForConnection(const size_t connection) const
        {
            return this->mBiasNeuron.getFirstMomentForConnection(connection);
        }

        void setBiasNeuronFirstMomentForConnection(const size_t connection, const ValueType& value)
        {
            this->mBiasNeuron.setFirstMomentForConnection(connection, value);
        }

        ValueType getBiasNeuronSecondMomentForConnection(const size_t connection) const
        {
            return this->mBiasNeuron.getSecondMomentForConnection(connection);
        }

        void setBiasNeuronSecondMomentForConnection(const size_t connection, const ValueType& value)
        {
            this->mBiasNeuron.setSecondMomentForConnection(connection, value);
        }

    protected:
        LayerWithBias()
        {
        }

        ~LayerWithBias()
        {
        }

        BiasNeuronType mBiasNeuron;
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct InputLayer : public LayerWithBias<NeuronType, NumberOfNeurons>
    {
        typedef typename NeuronType::NeuronTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfNeuronsInLayer = NumberOfNeurons;
        static const size_t NumberOfBiasNeuronsInLayer = 1;

        /**
         * Feed forward in the InputLayer simply latches the current value for each neuron.
         */
        void feedForward(ValueType const* const values)
        {
            size_t bufferIndex;
            NeuronType* pNeuron;
            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
                pNeuron->setOutputValue(values[neuron]);
            }
        }
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct HiddenLayer : public LayerWithBias<NeuronType, NumberOfNeurons>,
                         public PreActivationStorage<typename NeuronType::ValueType, NumberOfNeurons,
                                                     HiddenActivationDerivativeTakesPreActivation<typename NeuronType::NeuronTransferFunctionsPolicy>::value>
    {
        typedef typename NeuronType::ValueType ValueType;
        typedef typename NeuronType::NeuronTransferFunctionsPolicy TransferFunctionsPolicy;

        static const size_t NumberOfNeuronsInLayer = NumberOfNeurons;
        static const size_t NumberOfBiasNeuronsInLayer = 1;
        static const bool StoresPreActivations = HiddenActivationDerivativeTakesPreActivation<TransferFunctionsPolicy>::value;

        ValueType getActivationDerivativeArgumentForNeuron(const size_t neuron) const
        {
            return ActivationDerivativeArgumentSelector<StoresPreActivations>::get(*this, neuron);
        }

        // Fallback for non-LSTM hidden layers: gate deltas equal the node delta
        void computeGateDeltas() {}

        // Clear h (the layer's outputs), e.g. between independent sequences.
        // Gated layers also clear their cell state.
        void resetState()
        {
            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                this->getNeuron(neuron)->setOutputValue(ValueType{});
            }
        }

        ValueType getGateDeltaForNeuron(const size_t neuron, const size_t gate) const
        {
            (void)gate;
            return this->getNodeDeltaForNeuron(neuron);
        }

        // Delta for a gate's recurrent weights. Gated layers define their own:
        // the call is resolved statically, so this one never sees their gates.
        ValueType getRecurrentGateDeltaForNeuron(const size_t neuron, const size_t gate) const
        {
            (void)gate;
            return this->getNodeDeltaForNeuron(neuron);
        }

        template<typename PreviousLayerType>
        void feedForward(const PreviousLayerType& previousLayer)
        {
            size_t bufferIndex;
            NeuronType* pNeuron;
            ValueType activation;
            ValueType sum;

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                sum = previousLayer.getWeightedSumWithBiasForOutgoingConnection(neuron).value();

                activation = TransferFunctionsPolicy::hiddenNeuronActivationFunction(sum);
                this->setPreActivationForNeuron(neuron, sum);
                
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
                pNeuron->setOutputValue(activation);
            }
        }

        // A neuron's (or gate's) input from the previous layer, its bias and
        // the recurrent layer, rounded once.
        template<typename PreviousLayerType, typename RecurrentLayerType>
        static ValueType weightedSum(const PreviousLayerType& previousLayer, const RecurrentLayerType& recurrentLayer, const size_t connection)
        {
            detail::ExactSum<ValueType> sum = previousLayer.getWeightedSumWithBiasForOutgoingConnection(connection);
            sum.add(recurrentLayer.getWeightedSumForOutgoingConnection(connection));

            return sum.value();
        }

        /**
         * Copy this layer's outputs, h_{t-1}, into the recurrent layer before
         * computing h_t. Every neuron then reads the same h_{t-1}, and after the
         * forward pass the recurrent layer still holds the h_{t-1} that was the
         * step's input, which is what the recurrent weight gradients need.
         */
        template<typename RecurrentLayerType>
        void latchPreviousOutputs(RecurrentLayerType& recurrentLayer) const
        {
            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                recurrentLayer.setOutputValueForOutgoingConnection(neuron, this->getOutputValueForNeuron(neuron));
            }
        }

        template<typename PreviousLayerType, typename RecurrentLayerType>
        void feedForward(const PreviousLayerType& previousLayer, RecurrentLayerType& recurrentLayer)
        {
            size_t bufferIndex;
            NeuronType* pNeuron;
            ValueType activation;
            ValueType sum;

            this->latchPreviousOutputs(recurrentLayer);

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                sum = this->weightedSum(previousLayer, recurrentLayer, neuron);

                activation = TransferFunctionsPolicy::hiddenNeuronActivationFunction(sum);
                this->setPreActivationForNeuron(neuron, sum);
                
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
                pNeuron->setOutputValue(activation);
            }
        }

        ValueType getRecurrentConnectionDeltaWeightForNeuronAtDepth(const size_t neuron, const size_t depth) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getRecurrentConnectionDeltaWeightAtDepth(depth);
        }
        
        ValueType getRecurrentConnectionGradientForNeuronAtDepth(const size_t neuron, const size_t depth) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getRecurrentConnectionGradientAtDepth(depth);
        }
        
        ValueType getRecurrentConnectionWeightForNeuronAtDepth(const size_t neuron, const size_t depth) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getRecurrentConnectionWeightAtDepth(depth);
        }
        
        void setRecurrentConnectionDeltaWeightForNeuronAtDepth(const size_t neuron, const size_t depth, const ValueType& value)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setRecurrentConnectionDeltaWeightAtDepth(depth, value);
        }
        
        void setRecurrentConnectionWeightForNeuronAtDepth(const size_t neuron, const size_t depth, const ValueType& value)
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setRecurrentConnectionWeightAtDepth(depth, value);
        }
    };

    /**
     * Hidden neural net layer with GRU neurons.
     *
     * GRU equations (reset-after variant: the reset gate scales U_h * h_{t-1}):
     *   z_t = sigmoid(W_z * x_t + U_z * h_{t-1})       -- update gate
     *   r_t = sigmoid(W_r * x_t + U_r * h_{t-1})       -- reset gate
     *   h_hat_t = tanh(W_h * x_t + r_t * (U_h * h_{t-1}))  -- candidate
     *   h_t = (1 - z_t) * h_{t-1} + z_t * h_hat_t      -- output
     *
     * This is not PyTorch's nn.GRU convention, so trained PyTorch weights do
     * not map one to one:
     *   - PyTorch computes h_t = (1 - z_t) * h_hat_t + z_t * h_{t-1}, i.e. its
     *     z is tinymind's (1 - z). Mapping z_tinymind = 1 - z_pytorch =
     *     sigmoid(-a) means negating the update gate's weights and biases.
     *   - PyTorch's candidate is tanh(W_in x + b_in + r_t * (W_hn h + b_hn)):
     *     the recurrent bias b_hn sits inside the reset gate. tinymind has a
     *     single bias per gate, outside r_t, so a model with b_hn != 0 cannot
     *     be represented exactly.
     *
     * Each gate has independent weights via GateConnectionCount (3x connections):
     *   n*3 + 0 = update gate
     *   n*3 + 1 = reset gate
     *   n*3 + 2 = candidate
     */
    template<typename NeuronType, size_t NumberOfNeurons>
    struct GruHiddenLayer : public HiddenLayer<NeuronType, NumberOfNeurons>
    {
        typedef typename NeuronType::ValueType ValueType;
        typedef typename NeuronType::NeuronTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef SigmoidActivationPolicy<ValueType> UpdateGateActivationPolicy;
        typedef SigmoidActivationPolicy<ValueType> ResetGateActivationPolicy;
        typedef TanhActivationPolicy<ValueType> CandidateActivationPolicy;

        static const size_t NumberOfNeuronsInLayer = NumberOfNeurons;
        static const size_t NumberOfBiasNeuronsInLayer = 1;

        // Clear h_{t-1} and the h_{t-1} saved for backpropagation.
        void resetState()
        {
            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                this->getNeuron(neuron)->setState(ValueType{});
                this->getNeuron(neuron)->setOutputValue(ValueType{});
            }
        }

        template<typename PreviousLayerType, typename RecurrentLayerType>
        void feedForward(const PreviousLayerType& previousLayer, RecurrentLayerType& recurrentLayer)
        {
            size_t bufferIndex;
            NeuronType* pNeuron;
            ValueType updateGateInput;
            ValueType resetGateInput;
            ValueType candidateInput;
            ValueType updateGateActivation;
            ValueType resetGateActivation;
            ValueType candidateActivation;
            ValueType recurrentSum;
            ValueType output;
            ValueType previousOutput;

            this->latchPreviousOutputs(recurrentLayer);

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);

                previousOutput = pNeuron->getOutputValue();

                const size_t updateGateConn   = neuron * GRU_NUMBER_OF_GATES + 0;
                const size_t resetGateConn    = neuron * GRU_NUMBER_OF_GATES + 1;
                const size_t candidateConn    = neuron * GRU_NUMBER_OF_GATES + 2;

                // Update gate: z_t = sigmoid(W_z * x_t + U_z * h_{t-1})
                updateGateInput = this->weightedSum(previousLayer, recurrentLayer, updateGateConn);

                // Reset gate: r_t = sigmoid(W_r * x_t + U_r * h_{t-1})
                resetGateInput = this->weightedSum(previousLayer, recurrentLayer, resetGateConn);

                // Candidate: h_hat_t = tanh(W_h * x_t + r_t * (U_h * h_{t-1}))
                // First compute the recurrent sum for the candidate gate
                recurrentSum = recurrentLayer.getWeightedSumForOutgoingConnection(candidateConn).value();
                detail::ExactSum<ValueType> candidateSum = previousLayer.getWeightedSumWithBiasForOutgoingConnection(candidateConn);

                // Apply gate activations
                updateGateActivation = UpdateGateActivationPolicy::activationFunction(updateGateInput);
                resetGateActivation = ResetGateActivationPolicy::activationFunction(resetGateInput);

                // Modulate recurrent contribution by reset gate (reset-after variant)
                candidateSum.add(resetGateActivation, recurrentSum);
                candidateInput = candidateSum.value();
                candidateActivation = CandidateActivationPolicy::activationFunction(candidateInput);

                // Save gate activations for backpropagation
                pNeuron->setGateActivations(updateGateActivation, resetGateActivation,
                                            candidateActivation, previousOutput, recurrentSum);

                // h_t = (1 - z_t) * h_{t-1} + z_t * h_hat_t, written without a
                // literal 1 (ValueType(1) is the raw value 2^-F for a QValue).
                output = detail::RoundedOnce<ValueType>::sumWithProduct(previousOutput, updateGateActivation, detail::LimitedDifference<ValueType>::of(candidateActivation, previousOutput));

                pNeuron->setOutputValue(output);
            }
        }

        /**
         * Compute per-gate deltas for GRU backpropagation.
         * Must be called after the standard hidden layer delta (dL/dh_t)
         * has been computed and stored in each neuron's mNodeDelta.
         *
         * Produces 3 gate-input deltas stored in the neuron's mGateDeltas[]:
         *   [0] = dL/d(updateGateInput) = dL/dh_t * (hHat - prevH) * z * (1-z)
         *   [1] = dL/d(resetGateInput)  = dL/d(candidateInput) * recurrentSum * r * (1-r)
         *   [2] = dL/d(candidateInput)  = dL/dh_t * z * (1 - hHat^2)
         */
        void computeGateDeltas()
        {
            size_t bufferIndex;
            NeuronType* pNeuron;

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);

                const ValueType dLdh = pNeuron->getNodeDelta();

                // Retrieve stored gate activations
                const ValueType z = pNeuron->getUpdateGateActivation();
                const ValueType r = pNeuron->getResetGateActivation();
                const ValueType hHat = pNeuron->getCandidateActivation();
                const ValueType prevH = pNeuron->getPreviousOutput();
                const ValueType recurrentSum = pNeuron->getRecurrentSum();

                // dL/d(candidateInput) = dL/dh_t * z_t * (1 - hHat^2)
                const ValueType dLdCandidateInput = detail::RoundedOnce<ValueType>::product(dLdh, z, CandidateActivationPolicy::activationFunctionDerivative(hHat));

                // Update gate: dL/d(updateGateInput) = dL/dh_t * (hHat - prevH) * z * (1-z)
                pNeuron->setGateDelta(0, detail::RoundedOnce<ValueType>::product(dLdh, detail::LimitedDifference<ValueType>::of(hHat, prevH), UpdateGateActivationPolicy::activationFunctionDerivative(z)));

                // Reset gate: dL/d(resetGateInput) = dL/d(candidateInput) * recurrentSum * r * (1-r)
                pNeuron->setGateDelta(1, detail::RoundedOnce<ValueType>::product(dLdCandidateInput, recurrentSum, ResetGateActivationPolicy::activationFunctionDerivative(r)));

                // Candidate: dL/d(candidateInput)
                pNeuron->setGateDelta(2, dLdCandidateInput);
            }
        }

        ValueType getGateDeltaForNeuron(const size_t neuron, const size_t gate) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getGateDelta(gate);
        }

        // The candidate's recurrent term is r_t * (U_h * h_{t-1}), so its
        // weights' delta carries the reset gate: dL/dU_h = dL/d(candidateInput) * r_t * h_{t-1}.
        ValueType getRecurrentGateDeltaForNeuron(const size_t neuron, const size_t gate) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            if (gate == 2)
            {
                return detail::LimitedProduct<ValueType>::of(pNeuron->getGateDelta(gate), pNeuron->getResetGateActivation());
            }
            return pNeuron->getGateDelta(gate);
        }
    };

    /**
     * Hidden neural net layer with LSTM neurons.
     */
    template<typename NeuronType, size_t NumberOfNeurons>
    struct LstmHiddenLayer : public HiddenLayer<NeuronType, NumberOfNeurons>
    {
        typedef typename NeuronType::ValueType ValueType;
        typedef typename NeuronType::NeuronTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef SigmoidActivationPolicy<ValueType> InputGateActivationPolicy;
        typedef SigmoidActivationPolicy<ValueType> ForgetGateActivationPolicy;
        typedef SigmoidActivationPolicy<ValueType> OutputGateActivationPolicy;
        typedef TanhActivationPolicy<ValueType> CellStateActivationPolicy;

        static const size_t NumberOfNeuronsInLayer = NumberOfNeurons;
        static const size_t NumberOfBiasNeuronsInLayer = 1;

        // The candidate's derivative is taken at its output (cHat), which is
        // wrong for a policy whose derivative needs the pre-activation.
        static_assert(!HiddenActivationDerivativeTakesPreActivation<TransferFunctionsPolicy>::value,
                      "LSTM candidate activation must take its derivative at the output (GELU is not supported in LSTM layers).");

        // Clear the cell state c and h.
        void resetState()
        {
            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                this->getNeuron(neuron)->setState(ValueType{});
                this->getNeuron(neuron)->setOutputValue(ValueType{});
            }
        }

        template<typename PreviousLayerType, typename RecurrentLayerType>
        void feedForward(const PreviousLayerType& previousLayer, RecurrentLayerType& recurrentLayer)
        {
            size_t bufferIndex;
            NeuronType* pNeuron;
            ValueType cellCandidateInput;
            ValueType inputGateInput;
            ValueType forgetGateInput;
            ValueType outputGateInput;
            ValueType inputActivation;
            ValueType inputGateActivation;
            ValueType forgetGateActivation;
            ValueType outputGateActivation;
            ValueType output;
            ValueType cellState;
            ValueType previousCellState;

            this->latchPreviousOutputs(recurrentLayer);

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);

                previousCellState = pNeuron->getState();

                // Each gate has independent weights via separate connection indices.
                // For hidden neuron n, connections are:
                //   n*4 + 0 = cell candidate
                //   n*4 + 1 = input gate
                //   n*4 + 2 = forget gate
                //   n*4 + 3 = output gate
                const size_t cellCandidateConn = neuron * LSTM_NUMBER_OF_GATES + 0;
                const size_t inputGateConn     = neuron * LSTM_NUMBER_OF_GATES + 1;
                const size_t forgetGateConn    = neuron * LSTM_NUMBER_OF_GATES + 2;
                const size_t outputGateConn    = neuron * LSTM_NUMBER_OF_GATES + 3;

                // Cell candidate: independent weighted sum
                cellCandidateInput = this->weightedSum(previousLayer, recurrentLayer, cellCandidateConn);

                // Input gate: independent weighted sum
                inputGateInput = this->weightedSum(previousLayer, recurrentLayer, inputGateConn);

                // Forget gate: independent weighted sum
                forgetGateInput = this->weightedSum(previousLayer, recurrentLayer, forgetGateConn);

                // Output gate: independent weighted sum
                outputGateInput = this->weightedSum(previousLayer, recurrentLayer, outputGateConn);

                // Apply gate activations
                inputActivation = TransferFunctionsPolicy::hiddenNeuronActivationFunction(cellCandidateInput);
                inputGateActivation = InputGateActivationPolicy::activationFunction(inputGateInput);
                forgetGateActivation = ForgetGateActivationPolicy::activationFunction(forgetGateInput);
                outputGateActivation = OutputGateActivationPolicy::activationFunction(outputGateInput);

                // Save gate activations for backpropagation
                pNeuron->setGateActivations(inputActivation, inputGateActivation,
                                            forgetGateActivation, outputGateActivation,
                                            previousCellState);

                // Update cell state: c_t = f_t * c_{t-1} + i_t * c_hat_t
                detail::ExactSum<ValueType> cellSum;
                cellSum.add(forgetGateActivation, previousCellState);
                cellSum.add(inputActivation, inputGateActivation);
                cellState = cellSum.value();
                pNeuron->setState(cellState);

                // Compute output: o_t * tanh(c_t)
                output = CellStateActivationPolicy::activationFunction(cellState);
                output = detail::LimitedProduct<ValueType>::of(output, outputGateActivation);

                pNeuron->setOutputValue(output);
            }
        }

        /**
         * Compute per-gate deltas for LSTM backpropagation.
         * Must be called after the standard hidden layer delta (dL/dh_t) has been
         * computed and stored in each neuron's mNodeDelta.
         *
         * For each neuron, decomposes dL/dh_t through the LSTM cell equations:
         *   h_t = o_t * tanh(c_t)
         *   c_t = f_t * c_{t-1} + i_t * c_hat_t
         *
         * Produces 4 gate-input deltas stored in the neuron's mGateDeltas[]:
         *   [0] = dL/d(cellCandidateInput)  = dL/dc_t * i_t * tanh'(cellCandidateInput)
         *   [1] = dL/d(inputGateInput)      = dL/dc_t * c_hat_t * sigmoid'(inputGateInput)
         *   [2] = dL/d(forgetGateInput)     = dL/dc_t * c_{t-1} * sigmoid'(forgetGateInput)
         *   [3] = dL/d(outputGateInput)     = dL/dh_t * tanh(c_t) * sigmoid'(outputGateInput)
         */
        void computeGateDeltas()
        {
            size_t bufferIndex;
            NeuronType* pNeuron;

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);

                const ValueType dLdh = pNeuron->getNodeDelta();

                // Retrieve stored gate activations
                const ValueType cHat = pNeuron->getCellCandidateActivation();  // tanh(cellCandidateInput)
                const ValueType iGate = pNeuron->getInputGateActivation();     // sigmoid(inputGateInput)
                const ValueType fGate = pNeuron->getForgetGateActivation();    // sigmoid(forgetGateInput)
                const ValueType oGate = pNeuron->getOutputGateActivation();    // sigmoid(outputGateInput)
                const ValueType prevC = pNeuron->getPreviousCellState();
                const ValueType cellState = pNeuron->getState();

                // h_t = o_t * tanh(c_t)
                const ValueType tanhC = CellStateActivationPolicy::activationFunction(cellState);

                // dL/do_t = dL/dh_t * tanh(c_t)
                const ValueType dLdo = detail::LimitedProduct<ValueType>::of(dLdh, tanhC);

                // dL/dc_t = dL/dh_t * o_t * (1 - tanh(c_t)^2)
                const ValueType dLdc = detail::RoundedOnce<ValueType>::product(dLdh, oGate, CellStateActivationPolicy::activationFunctionDerivative(tanhC));

                // Gate-input deltas through each activation's derivative, taken
                // from its stored output: sigmoid' = s(1 - s), tanh' = 1 - t^2.
                // The policies supply them, so no literal 1 is needed (for a
                // QValue, ValueType(1) is the raw value 2^-F, not 1.0).

                // Cell candidate: dL/d(cellCandidateInput) = dL/dc_t * i_t * act'(cHat)
                pNeuron->setGateDelta(0, detail::RoundedOnce<ValueType>::product(dLdc, iGate, TransferFunctionsPolicy::hiddenNeuronActivationFunctionDerivative(cHat)));

                // Input gate: dL/d(inputGateInput) = dL/dc_t * cHat * i_t * (1 - i_t)
                pNeuron->setGateDelta(1, detail::RoundedOnce<ValueType>::product(dLdc, cHat, InputGateActivationPolicy::activationFunctionDerivative(iGate)));

                // Forget gate: dL/d(forgetGateInput) = dL/dc_t * c_{t-1} * f_t * (1 - f_t)
                pNeuron->setGateDelta(2, detail::RoundedOnce<ValueType>::product(dLdc, prevC, ForgetGateActivationPolicy::activationFunctionDerivative(fGate)));

                // Output gate: dL/d(outputGateInput) = dL/do_t * o_t * (1 - o_t)
                pNeuron->setGateDelta(3, detail::LimitedProduct<ValueType>::of(dLdo, OutputGateActivationPolicy::activationFunctionDerivative(oGate)));
            }
        }

        ValueType getGateDeltaForNeuron(const size_t neuron, const size_t gate) const
        {
            const size_t bufferIndex = neuron * sizeof(NeuronType);
            const NeuronType* pNeuron = reinterpret_cast<const NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            return pNeuron->getGateDelta(gate);
        }

        // Every LSTM gate adds U * h_{t-1} unscaled, so the recurrent weights
        // take the gate delta itself.
        ValueType getRecurrentGateDeltaForNeuron(const size_t neuron, const size_t gate) const
        {
            return this->getGateDeltaForNeuron(neuron, gate);
        }
    };

    template<typename ValueType>
    struct NullHiddenLayer
    {
        ValueType getBiasNeuronWeightForConnection(const size_t connection) const
        {
            (void)connection; // Suppress unused parameter warning
            return 0;
        }

        ValueType getWeightForNeuronAndConnection(const size_t neuron, const size_t connection) const
        {
            (void)neuron;   // Suppress unused parameter warning
            (void)connection; // Suppress unused parameter warning
            return 0;
        }

        void setBiasNeuronDeltaWeightForConnection(const size_t connection, const ValueType& deltaWeight)
        {
            (void)connection; // Suppress unused parameter warning
            (void)deltaWeight; // Suppress unused parameter warning
        }

        void setBiasNeuronGradientForConnection(const size_t connection, const ValueType& value)
        {
            (void)connection; // Suppress unused parameter warning
            (void)value; // Suppress unused parameter warning
        }

        void setBiasNeuronWeightForConnection(const size_t connection, const ValueType& weight)
        {
            (void)connection; // Suppress unused parameter warning
            (void)weight; // Suppress unused parameter warning
        }

        void setWeightForNeuronAndConnection(const size_t neuron, const size_t connection, const ValueType& weight)
        {
            (void)neuron;   // Suppress unused parameter warning
            (void)connection; // Suppress unused parameter warning
            (void)weight; // Suppress unused parameter warning
        }
    };

    /**
     * Handle recurrent values.
     */
    template<typename NeuronType, size_t NumberOfNeurons, size_t RecurrentConnectionDepth>
    struct RecurrentLayer : public Layer<NeuronType, NumberOfNeurons>
    {
        typedef typename NeuronType::ValueType ValueType;

        static const size_t NumberOfNeuronsInLayer = NumberOfNeurons;
        static const size_t NumberOfBiasNeuronsInLayer = 0;
        static const size_t RecurrentLayerRecurrentConnectionDepth = RecurrentConnectionDepth;

        
        void setOutputValueForOutgoingConnection(const size_t connection, const ValueType& value)
        {
            const size_t bufferIndex = connection * sizeof(NeuronType);
            NeuronType* pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
            pNeuron->setOutputValue(value);
        }

        // Clear the latched h_{t-1}.
        void resetState()
        {
            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                this->setOutputValueForOutgoingConnection(neuron, ValueType{});
            }
        }
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct OutputLayer : public Layer<NeuronType, NumberOfNeurons>,
                         public PreActivationStorage<typename NeuronType::NeuronTransferFunctionsPolicy::TransferFunctionsValueType, NumberOfNeurons,
                                                     OutputActivationDerivativeTakesPreActivation<typename NeuronType::NeuronTransferFunctionsPolicy>::value>
    {
        typedef typename NeuronType::NeuronTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfNeuronsInLayer = NumberOfNeurons;
        static const size_t NumberOfBiasNeuronsInLayer = 0;
        static const outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration;
        static const bool StoresPreActivations = OutputActivationDerivativeTakesPreActivation<TransferFunctionsPolicy>::value;

        ValueType getActivationDerivativeArgumentForNeuron(const size_t neuron) const
        {
            return ActivationDerivativeArgumentSelector<StoresPreActivations>::get(*this, neuron);
        }

        template<typename PreviousLayerType>
        void feedForward(const PreviousLayerType& previousLayer)
        {
            size_t bufferIndex;
            NeuronType* pNeuron;
            ValueType activation;
            ValueType sum;

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                sum = previousLayer.getWeightedSumWithBiasForOutgoingConnection(neuron).value();

                activation = TransferFunctionsPolicy::outputNeuronActivationFunction(sum);
                this->setPreActivationForNeuron(neuron, sum);

                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
                pNeuron->setOutputValue(activation);
            }
        }
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct ClassifierOutputLayer : public Layer<NeuronType, NumberOfNeurons>
    {
        typedef typename NeuronType::NeuronTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        static const size_t NumberOfNeuronsInLayer = NumberOfNeurons;
        static const size_t NumberOfBiasNeuronsInLayer = 0;
        static const outputLayerConfiguration_e OutputLayerConfiguration = ClassifierOutputLayerConfiguration;

        template<typename PreviousLayerType>
        void feedForward(const PreviousLayerType& previousLayer)
        {
            static_assert(NumberOfNeurons <= detail::OutputMaximumClasses<TransferFunctionsPolicy>::value,
                          "Too many outputs for the softmax in this ValueType: it sums one value of up to 1 per class. Use a type with more fixed bits.");
            size_t bufferIndex;
            ValueType values[NumberOfNeurons];
            ValueType results[NumberOfNeurons];
            NeuronType* pNeuron;

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                values[neuron] = previousLayer.getWeightedSumWithBiasForOutgoingConnection(neuron).value();
            }

            TransferFunctionsPolicy::outputNeuronActivationFunction(&values[0], &results[0], NumberOfNeurons);

            for (size_t neuron = 0; neuron < NumberOfNeurons; ++neuron)
            {
                bufferIndex = neuron * sizeof(NeuronType);
                pNeuron = reinterpret_cast<NeuronType*>(&this->mNeuronsBuffer[bufferIndex]);
                pNeuron->setOutputValue(results[neuron]);
            }
        }
    };

    template<typename NeuronType, size_t NumberOfNeurons, outputLayerConfiguration_e outputLayerConfiguration>
    struct OutputLayerTypeSelector
    {
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct OutputLayerTypeSelector<NeuronType, NumberOfNeurons, FeedForwardOutputLayerConfiguration>
    {
        typedef OutputLayer<NeuronType, NumberOfNeurons> OutputLayerType;
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct OutputLayerTypeSelector<NeuronType, NumberOfNeurons, ClassifierOutputLayerConfiguration>
    {
        typedef ClassifierOutputLayer<NeuronType, NumberOfNeurons> OutputLayerType;
    };

    /**
     * Selects the correct last hidden layer type based on hidden layer configuration.
     */
    template<typename NeuronType, size_t NumberOfNeurons, hiddenLayerConfiguration_e HiddenLayerConfig>
    struct LastHiddenLayerTypeSelector
    {
        typedef HiddenLayer<NeuronType, NumberOfNeurons> LastHiddenLayerType;
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct LastHiddenLayerTypeSelector<NeuronType, NumberOfNeurons, GRUHiddenLayerConfig>
    {
        typedef GruHiddenLayer<NeuronType, NumberOfNeurons> LastHiddenLayerType;
    };

    template<typename NeuronType, size_t NumberOfNeurons>
    struct LastHiddenLayerTypeSelector<NeuronType, NumberOfNeurons, LSTMHiddenLayerConfig>
    {
        typedef LstmHiddenLayer<NeuronType, NumberOfNeurons> LastHiddenLayerType;
    };

    struct NullRecurrentLayer
    {
        static const size_t RecurrentLayerRecurrentConnectionDepth = 0;
        static const size_t NumberOfBiasNeuronsInLayer = 0;
        
        void initializeWeights()
        {
        }

        void resetState()
        {
        }

        void copyWeightsFrom(const NullRecurrentLayer&)
        {
        }
    };

    template<typename ConnectionType, size_t NumberOfNeuronsInHiddenLayers, size_t NumberOfOutgoingConnectionsPerNeuron, typename TransferFunctionsPolicy, size_t RecurrentConnectionDepth, bool HasRecurrentLayer>
    struct RecurrentLayerTypeSelector
    {
    };

    template<typename ConnectionType, size_t NumberOfNeuronsInHiddenLayers, size_t NumberOfOutgoingConnectionsPerNeuron, typename TransferFunctionsPolicy, size_t RecurrentConnectionDepth>
    struct RecurrentLayerTypeSelector<ConnectionType, NumberOfNeuronsInHiddenLayers, NumberOfOutgoingConnectionsPerNeuron, TransferFunctionsPolicy, RecurrentConnectionDepth, false>
    {
        typedef NullRecurrentLayer RecurrentLayerType;
    };

    template<typename ConnectionType, size_t NumberOfNeuronsInHiddenLayers, size_t NumberOfOutgoingConnectionsPerNeuron, typename TransferFunctionsPolicy, size_t RecurrentConnectionDepth>
    struct RecurrentLayerTypeSelector<ConnectionType, NumberOfNeuronsInHiddenLayers, NumberOfOutgoingConnectionsPerNeuron, TransferFunctionsPolicy, RecurrentConnectionDepth, true>
    {
        typedef typename RecurrentLayerNeuronTypeSelector<ConnectionType, NumberOfOutgoingConnectionsPerNeuron, TransferFunctionsPolicy, ConnectionType::IsTrainable>::RecurrentLayerNeuronType RecurrentLayerNeuronType;
        typedef RecurrentLayer<RecurrentLayerNeuronType, NumberOfNeuronsInHiddenLayers, RecurrentConnectionDepth> RecurrentLayerType;
    };

    // =========================================================================
    // Heterogeneous Hidden Layer Support
    //
    // The types and templates below enable neural networks where each hidden
    // layer can have a different number of neurons. MultilayerPerceptron is
    // defined below as a backward-compatible alias for NeuralNetwork with
    // uniform hidden layers.
    // =========================================================================

    // Forward declaration
    template<size_t... Sizes>
    struct HiddenLayers;

    namespace detail {
        template<size_t First, size_t... Rest>
        struct FirstOf
        {
            static const size_t value = First;
        };

        template<size_t... Sizes>
        struct LastOf;

        template<size_t S>
        struct LastOf<S>
        {
            static const size_t value = S;
        };

        template<size_t S, size_t... Rest>
        struct LastOf<S, Rest...> : LastOf<Rest...>
        {
        };

        template<size_t... Sizes>
        struct LargestOf;

        template<size_t S>
        struct LargestOf<S>
        {
            static const size_t value = S;
        };

        template<size_t S, size_t... Rest>
        struct LargestOf<S, Rest...>
        {
            static const size_t value = (S > LargestOf<Rest...>::value) ? S : LargestOf<Rest...>::value;
        };

        template<size_t Count, size_t Size, size_t... Accumulated>
        struct UniformHiddenLayersHelper
        {
            typedef typename UniformHiddenLayersHelper<Count - 1, Size, Accumulated..., Size>::type type;
        };

        template<size_t Size, size_t... Accumulated>
        struct UniformHiddenLayersHelper<0, Size, Accumulated...>
        {
            typedef HiddenLayers<Accumulated...> type;
        };

        template<size_t A, size_t B>
        struct PairwiseGradients
        {
            static const size_t value = A * B + B;
        };

        template<size_t A, size_t B, size_t... Rest>
        struct PairwiseGradientsVar
        {
            static const size_t value = A * B + B + PairwiseGradientsVar<B, Rest...>::value;
        };

        template<size_t A, size_t B>
        struct PairwiseGradientsVar<A, B>
        {
            static const size_t value = A * B + B;
        };
        // Computes total gradients for the full chain: Input, HiddenSizes..., Output
        template<size_t NumberOfInputs, size_t NumberOfOutputs, typename HiddenLayersDescriptor>
        struct TotalGradientsForNetwork;

        template<size_t NumberOfInputs, size_t NumberOfOutputs, size_t... Sizes>
        struct TotalGradientsForNetwork<NumberOfInputs, NumberOfOutputs, HiddenLayers<Sizes...> >
        {
            static const size_t value = PairwiseGradientsVar<NumberOfInputs, Sizes..., NumberOfOutputs>::value;
        };
    } // namespace detail

    /**
     * Descriptor type for specifying per-layer hidden neuron counts.
     * Example: HiddenLayers<10, 5, 3> means 3 hidden layers with 10, 5, and 3 neurons.
     */
    template<size_t... Sizes>
    struct HiddenLayers
    {
        static const size_t Count = sizeof...(Sizes);
        static const size_t FirstLayerSize = detail::FirstOf<Sizes...>::value;
        static const size_t LastLayerSize = detail::LastOf<Sizes...>::value;
        static const size_t LargestLayerSize = detail::LargestOf<Sizes...>::value;
    };

    /**
     * Helper alias: generates a HiddenLayers<Size, Size, ..., Size> with Count copies.
     * Example: UniformHiddenLayers<3, 5> = HiddenLayers<5, 5, 5>
     */
    template<size_t Count, size_t Size>
    struct UniformHiddenLayersAlias
    {
        typedef typename detail::UniformHiddenLayersHelper<Count, Size>::type type;
    };

    // =========================================================================
    // Layer Chain: recursive heterogeneous storage for inner hidden layers
    // =========================================================================

    struct EmptyLayerChain
    {
        void initializeWeights() {}
        void initializeNeurons() {}
        void resetState() {}
        void copyWeightsFrom(const EmptyLayerChain&) {}
    };

    template<typename LayerType, typename RestChainType>
    struct LayerChain
    {
        LayerType layer;
        RestChainType rest;

        void initializeWeights()
        {
            layer.initializeWeights();
            rest.initializeWeights();
        }

        void initializeNeurons()
        {
            layer.initializeNeurons();
            rest.initializeNeurons();
        }

        void resetState()
        {
            layer.resetState();
            rest.resetState();
        }

        template<typename OtherLayerType, typename OtherRestChainType>
        void copyWeightsFrom(const LayerChain<OtherLayerType, OtherRestChainType>& other)
        {
            layer.copyWeightsFrom(other.layer);
            rest.copyWeightsFrom(other.rest);
        }
    };

    template<typename ChainType>
    struct ChainFirstLayer;

    template<typename LayerType, typename RestType>
    struct ChainFirstLayer<LayerChain<LayerType, RestType> >
    {
        typedef LayerType type;

        static LayerType& get(LayerChain<LayerType, RestType>& chain)
        {
            return chain.layer;
        }
    };

    // =========================================================================
    // InnerLayerChainBuilder: builds the chain of inner hidden layers from
    // a HiddenLayers descriptor. All layers except the last become "inner"
    // layers stored in the chain.
    // =========================================================================

    template<typename ConnectionType, typename TransferFunctionsPolicy, bool IsTrainable,
             hiddenLayerConfiguration_e HLConfig, typename HiddenLayerSizes>
    struct InnerLayerChainBuilder;

    // Single hidden layer: no inner layers
    template<typename CT, typename TF, bool IT, hiddenLayerConfiguration_e HLC, size_t S0>
    struct InnerLayerChainBuilder<CT, TF, IT, HLC, HiddenLayers<S0> >
    {
        typedef EmptyLayerChain ChainType;
    };

    // Two or more hidden layers: recursive construction
    // Inner layers use the proper layer type based on HLC (e.g., LstmHiddenLayer for LSTM)
    template<typename CT, typename TF, bool IT, hiddenLayerConfiguration_e HLC, size_t S0, size_t S1, size_t... Rest>
    struct InnerLayerChainBuilder<CT, TF, IT, HLC, HiddenLayers<S0, S1, Rest...> >
    {
        // An inner hidden layer (size S0) feeds the next hidden layer (size S1).
        // For LSTM/GRU each target neuron needs one connection per gate, so the
        // per-neuron outgoing-connection count must be gate-multiplied, exactly
        // as the input layer does (GateConnectionCount<FirstLayerSize, ...>).
        // Passing the raw next-layer size here under-provisions the connection
        // buffer by the gate factor and over-reads it at run time.
        static const size_t OutgoingConnectionsToNextLayer = GateConnectionCount<S1, HLC>::value;
        typedef typename HiddenLayerNeuronTypeSelector<CT, OutgoingConnectionsToNextLayer, TF, CT::IsTrainable, HLC>::HiddenLayerNeuronType NeuronType;
        typedef typename LastHiddenLayerTypeSelector<NeuronType, S0, HLC>::LastHiddenLayerType CurrentLayerType;
        typedef typename InnerLayerChainBuilder<CT, TF, IT, HLC, HiddenLayers<S1, Rest...> >::ChainType RestChainType;
        typedef LayerChain<CurrentLayerType, RestChainType> ChainType;
    };

    // =========================================================================
    // RecurrentLayerChainBuilder: builds a parallel chain of recurrent layers
    // for multi-layer recurrent/LSTM networks. Each inner hidden layer gets
    // its own recurrent connection.
    // =========================================================================

    template<typename ConnectionType, typename TransferFunctionsPolicy,
             size_t RecurrentConnectionDepth, bool HasRecurrentLayer,
             hiddenLayerConfiguration_e HLConfig, typename HiddenLayerSizes>
    struct RecurrentLayerChainBuilder;

    // Single hidden layer: no inner recurrent layers needed
    template<typename CT, typename TF, size_t RCD, bool HRL, hiddenLayerConfiguration_e HLC, size_t S0>
    struct RecurrentLayerChainBuilder<CT, TF, RCD, HRL, HLC, HiddenLayers<S0> >
    {
        typedef EmptyLayerChain ChainType;
    };

    // Two or more hidden layers: create recurrent layer for each inner layer
    template<typename CT, typename TF, size_t RCD, hiddenLayerConfiguration_e HLC, size_t S0, size_t S1, size_t... Rest>
    struct RecurrentLayerChainBuilder<CT, TF, RCD, true, HLC, HiddenLayers<S0, S1, Rest...> >
    {
        // The recurrent layer feeds back into its own hidden layer's gates.
        // For LSTM/GRU each target neuron needs one connection per gate, so the
        // per-neuron outgoing-connection count must be gate-multiplied, exactly
        // as the forward and last-recurrent paths do via GateConnectionCount.
        // Passing the raw layer size here (the prior behavior) under-provisions
        // the connection buffer by the gate factor and over-reads it at run time.
        // The recurrent layer itself still has S0 neurons.
        static const size_t RecurrentOutgoingConnections = GateConnectionCount<S0, HLC>::value;
        typedef typename RecurrentLayerNeuronTypeSelector<CT, RecurrentOutgoingConnections, TF, CT::IsTrainable>::RecurrentLayerNeuronType RecurrentNeuronType;
        typedef RecurrentLayer<RecurrentNeuronType, S0, RCD> CurrentRecurrentLayerType;
        typedef typename RecurrentLayerChainBuilder<CT, TF, RCD, true, HLC, HiddenLayers<S1, Rest...> >::ChainType RestChainType;
        typedef LayerChain<CurrentRecurrentLayerType, RestChainType> ChainType;
    };

    // No recurrent layer: empty chain
    template<typename CT, typename TF, size_t RCD, hiddenLayerConfiguration_e HLC, size_t S0, size_t S1, size_t... Rest>
    struct RecurrentLayerChainBuilder<CT, TF, RCD, false, HLC, HiddenLayers<S0, S1, Rest...> >
    {
        typedef EmptyLayerChain ChainType;
    };

    // =========================================================================
    // Chain-based feed-forward helper
    // =========================================================================

    template<typename ChainType>
    struct ChainFeedForwardHelper;

    template<>
    struct ChainFeedForwardHelper<EmptyLayerChain>
    {
        template<typename PrevLayerType, typename LastHiddenLayerType>
        static void feedForward(PrevLayerType& prev, EmptyLayerChain& chain, LastHiddenLayerType& lastHidden)
        {
            (void)chain;
            lastHidden.feedForward(prev);
        }
    };

    template<typename LayerType, typename RestChainType>
    struct ChainFeedForwardHelper<LayerChain<LayerType, RestChainType> >
    {
        template<typename PrevLayerType, typename LastHiddenLayerType>
        static void feedForward(PrevLayerType& prev, LayerChain<LayerType, RestChainType>& chain, LastHiddenLayerType& lastHidden)
        {
            chain.layer.feedForward(prev);
            ChainFeedForwardHelper<RestChainType>::feedForward(chain.layer, chain.rest, lastHidden);
        }
    };

    // =========================================================================
    // Chain-based recurrent feed-forward helper
    // Walks the inner hidden layer chain and recurrent layer chain in
    // parallel, passing each inner layer its corresponding recurrent
    // connection. The last hidden layer gets the main recurrent layer.
    // =========================================================================

    template<typename HiddenChainType, typename RecurrentChainType>
    struct ChainRecurrentFeedForwardHelper;

    // Base case: empty inner chains, feed forward to last hidden layer
    template<>
    struct ChainRecurrentFeedForwardHelper<EmptyLayerChain, EmptyLayerChain>
    {
        template<typename PrevLayerType, typename LastHiddenLayerType, typename RecurrentLayerType>
        static void feedForward(PrevLayerType& prev, EmptyLayerChain& hiddenChain, EmptyLayerChain& recurrentChain, LastHiddenLayerType& lastHidden, RecurrentLayerType& recurrentLayer)
        {
            (void)hiddenChain;
            (void)recurrentChain;
            lastHidden.feedForward(prev, recurrentLayer);
        }
    };

    // Recursive case: feed forward inner LSTM layer with its recurrent connection
    template<typename HiddenLayerType, typename HiddenRestType, typename RecurrentLayerType, typename RecurrentRestType>
    struct ChainRecurrentFeedForwardHelper<LayerChain<HiddenLayerType, HiddenRestType>, LayerChain<RecurrentLayerType, RecurrentRestType> >
    {
        template<typename PrevLayerType, typename LastHiddenLayerType, typename LastRecurrentLayerType>
        static void feedForward(PrevLayerType& prev, LayerChain<HiddenLayerType, HiddenRestType>& hiddenChain, LayerChain<RecurrentLayerType, RecurrentRestType>& recurrentChain, LastHiddenLayerType& lastHidden, LastRecurrentLayerType& lastRecurrentLayer)
        {
            hiddenChain.layer.feedForward(prev, recurrentChain.layer);
            ChainRecurrentFeedForwardHelper<HiddenRestType, RecurrentRestType>::feedForward(hiddenChain.layer, hiddenChain.rest, recurrentChain.rest, lastHidden, lastRecurrentLayer);
        }
    };

    // Mixed case: inner hidden chain but no recurrent chain (non-recurrent inner layers)
    template<typename HiddenLayerType, typename HiddenRestType>
    struct ChainRecurrentFeedForwardHelper<LayerChain<HiddenLayerType, HiddenRestType>, EmptyLayerChain>
    {
        template<typename PrevLayerType, typename LastHiddenLayerType, typename RecurrentLayerType>
        static void feedForward(PrevLayerType& prev, LayerChain<HiddenLayerType, HiddenRestType>& hiddenChain, EmptyLayerChain& recurrentChain, LastHiddenLayerType& lastHidden, RecurrentLayerType& recurrentLayer)
        {
            (void)recurrentChain;
            hiddenChain.layer.feedForward(prev);
            ChainRecurrentFeedForwardHelper<HiddenRestType, EmptyLayerChain>::feedForward(hiddenChain.layer, hiddenChain.rest, recurrentChain, lastHidden, recurrentLayer);
        }
    };

    // =========================================================================
    // Compile-time dispatch for feed-forward: recurrent vs non-recurrent
    // =========================================================================

    template<bool HasRecurrentLayer>
    struct ChainFeedForwardDispatcher;

    template<>
    struct ChainFeedForwardDispatcher<false>
    {
        template<typename ChainType, typename RecurrentChainType, typename InputType, typename InnerChainType, typename InnerRecurrentChainType, typename LastHiddenType, typename RecurrentType>
        static void feedForward(InputType& input, InnerChainType& chain, InnerRecurrentChainType&, LastHiddenType& lastHidden, RecurrentType&)
        {
            ChainFeedForwardHelper<ChainType>::feedForward(input, chain, lastHidden);
        }
    };

    template<>
    struct ChainFeedForwardDispatcher<true>
    {
        template<typename ChainType, typename RecurrentChainType, typename InputType, typename InnerChainType, typename InnerRecurrentChainType, typename LastHiddenType, typename RecurrentType>
        static void feedForward(InputType& input, InnerChainType& chain, InnerRecurrentChainType& recurrentChain, LastHiddenType& lastHidden, RecurrentType& recurrentLayer)
        {
            ChainRecurrentFeedForwardHelper<ChainType, RecurrentChainType>::feedForward(input, chain, recurrentChain, lastHidden, recurrentLayer);
        }
    };

    // =========================================================================
    // Chain-based backward delta calculation
    // Processes from output toward input (right-to-left through the chain).
    // =========================================================================

    template<typename ChainType>
    struct ChainBackwardDeltaCalculator;

    template<>
    struct ChainBackwardDeltaCalculator<EmptyLayerChain>
    {
        template<typename NodeDeltasCalcType, typename NextLayerType>
        static void calculate(EmptyLayerChain& chain, NextLayerType& nextTowardOutput)
        {
            (void)chain;
            (void)nextTowardOutput;
        }
    };

    // Single-element chain
    template<typename LayerType>
    struct ChainBackwardDeltaCalculator<LayerChain<LayerType, EmptyLayerChain> >
    {
        template<typename NodeDeltasCalcType, typename NextLayerType>
        static void calculate(LayerChain<LayerType, EmptyLayerChain>& chain, NextLayerType& nextTowardOutput)
        {
            NodeDeltasCalcType::calculateAndSetNodeDeltas(chain.layer, nextTowardOutput);
        }

        static LayerType& getFirstLayer(LayerChain<LayerType, EmptyLayerChain>& chain)
        {
            return chain.layer;
        }
    };

    // Multi-element chain
    template<typename LayerType, typename RestChainType>
    struct ChainBackwardDeltaCalculator<LayerChain<LayerType, RestChainType> >
    {
        template<typename NodeDeltasCalcType, typename NextLayerType>
        static void calculate(LayerChain<LayerType, RestChainType>& chain, NextLayerType& nextTowardOutput)
        {
            // Process the rest of the chain first (closer to output)
            ChainBackwardDeltaCalculator<RestChainType>::template calculate<NodeDeltasCalcType>(chain.rest, nextTowardOutput);
            // Then calculate this layer's deltas against the first layer of the rest
            typedef typename ChainFirstLayer<RestChainType>::type RestFirstLayerType;
            RestFirstLayerType& firstOfRest = ChainFirstLayer<RestChainType>::get(chain.rest);
            NodeDeltasCalcType::calculateAndSetNodeDeltas(chain.layer, firstOfRest);
        }

        static LayerType& getFirstLayer(LayerChain<LayerType, RestChainType>& chain)
        {
            return chain.layer;
        }
    };

    // =========================================================================
    // Chain-based backward gradient calculation
    // Same right-to-left traversal pattern as delta calculation.
    // =========================================================================

    template<typename ChainType>
    struct ChainBackwardGradientCalculator;

    template<>
    struct ChainBackwardGradientCalculator<EmptyLayerChain>
    {
        template<typename GradCalcType, typename GradientsManagerType, typename NextLayerType>
        static void calculate(EmptyLayerChain& chain, NextLayerType& nextTowardOutput, GradientsManagerType& gm)
        {
            (void)chain;
            (void)nextTowardOutput;
            (void)gm;
        }
    };

    template<typename LayerType>
    struct ChainBackwardGradientCalculator<LayerChain<LayerType, EmptyLayerChain> >
    {
        template<typename GradCalcType, typename GradientsManagerType, typename NextLayerType>
        static void calculate(LayerChain<LayerType, EmptyLayerChain>& chain, NextLayerType& nextTowardOutput, GradientsManagerType& gm)
        {
            GradCalcType::calculateAndUpdateGradients(chain.layer, nextTowardOutput, gm);
        }

        static LayerType& getFirstLayer(LayerChain<LayerType, EmptyLayerChain>& chain)
        {
            return chain.layer;
        }
    };

    template<typename LayerType, typename RestChainType>
    struct ChainBackwardGradientCalculator<LayerChain<LayerType, RestChainType> >
    {
        template<typename GradCalcType, typename GradientsManagerType, typename NextLayerType>
        static void calculate(LayerChain<LayerType, RestChainType>& chain, NextLayerType& nextTowardOutput, GradientsManagerType& gm)
        {
            ChainBackwardGradientCalculator<RestChainType>::template calculate<GradCalcType>(chain.rest, nextTowardOutput, gm);
            typedef typename ChainFirstLayer<RestChainType>::type RestFirstLayerType;
            RestFirstLayerType& firstOfRest = ChainFirstLayer<RestChainType>::get(chain.rest);
            GradCalcType::calculateAndUpdateGradients(chain.layer, firstOfRest, gm);
        }

        static LayerType& getFirstLayer(LayerChain<LayerType, RestChainType>& chain)
        {
            return chain.layer;
        }
    };

    // =========================================================================
    // Chain-based backward weight update
    // =========================================================================

    template<typename ChainType>
    struct ChainBackwardWeightUpdater;

    template<>
    struct ChainBackwardWeightUpdater<EmptyLayerChain>
    {
        template<typename TrainingPolicyType, typename NextLayerType>
        static void update(TrainingPolicyType& tp, EmptyLayerChain& chain, NextLayerType& nextTowardOutput)
        {
            (void)tp;
            (void)chain;
            (void)nextTowardOutput;
        }
    };

    template<typename LayerType>
    struct ChainBackwardWeightUpdater<LayerChain<LayerType, EmptyLayerChain> >
    {
        template<typename TrainingPolicyType, typename NextLayerType>
        static void update(TrainingPolicyType& tp, LayerChain<LayerType, EmptyLayerChain>& chain, NextLayerType& nextTowardOutput)
        {
            tp.updateConnectionWeights(nextTowardOutput, chain.layer);
        }

        static LayerType& getFirstLayer(LayerChain<LayerType, EmptyLayerChain>& chain)
        {
            return chain.layer;
        }
    };

    template<typename LayerType, typename RestChainType>
    struct ChainBackwardWeightUpdater<LayerChain<LayerType, RestChainType> >
    {
        template<typename TrainingPolicyType, typename NextLayerType>
        static void update(TrainingPolicyType& tp, LayerChain<LayerType, RestChainType>& chain, NextLayerType& nextTowardOutput)
        {
            ChainBackwardWeightUpdater<RestChainType>::update(tp, chain.rest, nextTowardOutput);
            typedef typename ChainFirstLayer<RestChainType>::type RestFirstLayerType;
            RestFirstLayerType& firstOfRest = ChainFirstLayer<RestChainType>::get(chain.rest);
            tp.updateConnectionWeights(firstOfRest, chain.layer);
        }

        static LayerType& getFirstLayer(LayerChain<LayerType, RestChainType>& chain)
        {
            return chain.layer;
        }
    };

    // =========================================================================
    // Input layer connectors: handle the input-to-first-hidden connection
    // for delta, gradient, and weight-update passes.
    // =========================================================================

    // The input layer's deltas, minus the derivative of the loss with respect
    // to each input, for a layer in front of the network (getInputDeltas()).
    // The input layer has no activation, so they are the weighted sums alone. A
    // gated (LSTM, GRU) layer reads an input through one weight per gate.
    template<size_t GateMultiplier>
    struct InputLayerDeltas
    {
        template<typename NodeDeltasCalcType, typename InputLayerType, typename HiddenLayerType>
        static void calculate(InputLayerType& input, const HiddenLayerType& hidden)
        {
            NodeDeltasCalcType::template calculateAndSetRawNodeDeltasFromGates<InputLayerType, HiddenLayerType, GateMultiplier>(input, hidden);
        }
    };

    template<>
    struct InputLayerDeltas<1>
    {
        template<typename NodeDeltasCalcType, typename InputLayerType, typename HiddenLayerType>
        static void calculate(InputLayerType& input, const HiddenLayerType& hidden)
        {
            NodeDeltasCalcType::calculateAndSetRawNodeDeltas(input, hidden);
        }
    };

    template<typename InnerChainType, size_t GateMultiplier>
    struct InputLayerDeltaConnector;

    template<size_t GateMultiplier>
    struct InputLayerDeltaConnector<EmptyLayerChain, GateMultiplier>
    {
        template<typename NodeDeltasCalcType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(InputLayerType& input, EmptyLayerChain& chain, LastHiddenLayerType& lastHidden)
        {
            (void)chain;
            InputLayerDeltas<GateMultiplier>::template calculate<NodeDeltasCalcType>(input, lastHidden);
        }
    };

    template<typename LayerType, typename RestChainType, size_t GateMultiplier>
    struct InputLayerDeltaConnector<LayerChain<LayerType, RestChainType>, GateMultiplier>
    {
        template<typename NodeDeltasCalcType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(InputLayerType& input, LayerChain<LayerType, RestChainType>& chain, LastHiddenLayerType& lastHidden)
        {
            (void)lastHidden;
            InputLayerDeltas<GateMultiplier>::template calculate<NodeDeltasCalcType>(input, chain.layer);
        }
    };

    template<typename InnerChainType>
    struct InputLayerGradientConnector;

    template<>
    struct InputLayerGradientConnector<EmptyLayerChain>
    {
        template<typename GradCalcType, typename GradientsManagerType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(InputLayerType& input, EmptyLayerChain& chain, LastHiddenLayerType& lastHidden, GradientsManagerType& gm)
        {
            (void)chain;
            GradCalcType::calculateAndUpdateGradients(input, lastHidden, gm);
        }
    };

    template<typename LayerType, typename RestChainType>
    struct InputLayerGradientConnector<LayerChain<LayerType, RestChainType> >
    {
        template<typename GradCalcType, typename GradientsManagerType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(InputLayerType& input, LayerChain<LayerType, RestChainType>& chain, LastHiddenLayerType& lastHidden, GradientsManagerType& gm)
        {
            (void)lastHidden;
            GradCalcType::calculateAndUpdateGradients(input, chain.layer, gm);
        }
    };

    template<typename InnerChainType>
    struct InputLayerWeightUpdateConnector;

    template<>
    struct InputLayerWeightUpdateConnector<EmptyLayerChain>
    {
        template<typename TrainingPolicyType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(TrainingPolicyType& tp, InputLayerType& input, EmptyLayerChain& chain, LastHiddenLayerType& lastHidden)
        {
            (void)chain;
            tp.updateConnectionWeights(lastHidden, input);
        }
    };

    template<typename LayerType, typename RestChainType>
    struct InputLayerWeightUpdateConnector<LayerChain<LayerType, RestChainType> >
    {
        template<typename TrainingPolicyType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(TrainingPolicyType& tp, InputLayerType& input, LayerChain<LayerType, RestChainType>& chain, LastHiddenLayerType& lastHidden)
        {
            (void)lastHidden;
            tp.updateConnectionWeights(chain.layer, input);
        }
    };

    // =========================================================================
    // Network-level chain calculators
    // =========================================================================

    template<typename NeuralNetworkType>
    struct ChainNetworkDeltasCalculator
    {
        typedef typename NeuralNetworkType::NeuralNetworkValueType ValueType;
        typedef typename NeuralNetworkType::InputLayerType InputLayerType;
        typedef typename NeuralNetworkType::InnerHiddenLayerChainType InnerChainType;
        typedef typename NeuralNetworkType::LastHiddenLayerType LastHiddenLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkOutputLayerType OutputLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef NodeDeltasCalculator<TransferFunctionsPolicy> NodeDeltasCalculatorType;
        typedef typename OutputLayerNodeDeltasCalculatorChooser<
                        TransferFunctionsPolicy,
                        OutputLayerType,
                        NeuralNetworkType::NeuralNetworkOutputLayerConfiguration>::OutputLayerNodeDeltasCalculatorType OutputLayerNodeDeltasCalculatorType;

        static void calculateNetworkDeltas(NeuralNetworkType& nn, ValueType const* const targetValues)
        {
            InputLayerType& inputLayer = nn.getInputLayer();
            InnerChainType& innerChain = nn.getInnerHiddenLayerChain();
            LastHiddenLayerType& lastHiddenLayer = nn.getLastHiddenLayer();
            OutputLayerType& outputLayer = nn.getOutputLayer();

            OutputLayerNodeDeltasCalculatorType::calculateOutputLayerNodeDeltas(outputLayer, targetValues);

            NodeDeltasCalculatorType::calculateAndSetNodeDeltas(lastHiddenLayer, outputLayer);

            ChainBackwardDeltaCalculator<InnerChainType>::template calculate<NodeDeltasCalculatorType>(innerChain, lastHiddenLayer);

            InputLayerDeltaConnector<InnerChainType, 1>::template connect<NodeDeltasCalculatorType>(inputLayer, innerChain, lastHiddenLayer);
        }
    };

    template<typename NeuralNetworkType>
    struct ChainNetworkGradientsCalculator
    {
        typedef typename NeuralNetworkType::InputLayerType InputLayerType;
        typedef typename NeuralNetworkType::InnerHiddenLayerChainType InnerChainType;
        typedef typename NeuralNetworkType::LastHiddenLayerType LastHiddenLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkOutputLayerType OutputLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef typename NeuralNetworkType::GradientsManagerType GradientsManagerType;
        typedef GradientsCalculator<TransferFunctionsPolicy, GradientsManagerType> GradientsCalculatorType;

        static void calculateNetworkGradients(NeuralNetworkType& nn)
        {
            InputLayerType& inputLayer = nn.getInputLayer();
            InnerChainType& innerChain = nn.getInnerHiddenLayerChain();
            LastHiddenLayerType& lastHiddenLayer = nn.getLastHiddenLayer();
            OutputLayerType& outputLayer = nn.getOutputLayer();
            GradientsManagerType& gradientsManager = nn.getGradientsManager();

            GradientsCalculatorType::calculateAndUpdateOutputLayerGradients(lastHiddenLayer, outputLayer, gradientsManager);

            ChainBackwardGradientCalculator<InnerChainType>::template calculate<GradientsCalculatorType>(innerChain, lastHiddenLayer, gradientsManager);

            InputLayerGradientConnector<InnerChainType>::template connect<GradientsCalculatorType>(inputLayer, innerChain, lastHiddenLayer, gradientsManager);
        }
    };

    template<typename NeuralNetworkType>
    struct ChainBackPropConnectionWeightUpdater
    {
        typedef typename NeuralNetworkType::NeuralNetworkOutputLayerType OutputLayerType;
        typedef typename NeuralNetworkType::LastHiddenLayerType LastHiddenLayerType;
        typedef typename NeuralNetworkType::InnerHiddenLayerChainType InnerChainType;
        typedef typename NeuralNetworkType::InputLayerType InputLayerType;

        template<typename TrainingPolicyType>
        static void updateConnectionWeights(TrainingPolicyType& trainingPolicy, NeuralNetworkType& nn)
        {
            OutputLayerType& outputLayer = nn.getOutputLayer();
            LastHiddenLayerType& lastHiddenLayer = nn.getLastHiddenLayer();
            InnerChainType& innerChain = nn.getInnerHiddenLayerChain();
            InputLayerType& inputLayer = nn.getInputLayer();

            trainingPolicy.updateConnectionWeights(outputLayer, lastHiddenLayer);

            ChainBackwardWeightUpdater<InnerChainType>::update(trainingPolicy, innerChain, lastHiddenLayer);

            InputLayerWeightUpdateConnector<InnerChainType>::connect(trainingPolicy, inputLayer, innerChain, lastHiddenLayer);
        }
    };

    // =========================================================================
    // Chain-based recurrent training calculators
    // These mirror the chain-based non-recurrent calculators but include
    // recurrent layer processing for backpropagation through time.
    // =========================================================================

    // Compile-time dispatcher for the last hidden layer's deltas. An ungated
    // (Elman) layer takes dL/dh_t times its activation's derivative. A gated
    // layer (LSTM, GRU) takes the raw dL/dh_t and decomposes it into one delta
    // per gate through the cell equations; the gate deltas are what the input,
    // recurrent and bias gradients use.
    template<size_t GateMultiplier>
    struct LastHiddenLayerDeltaDispatcher
    {
        template<typename NodeDeltasCalcType, typename HiddenLayerType, typename OutputLayerType>
        static void calculate(HiddenLayerType& hiddenLayer, const OutputLayerType& outputLayer)
        {
            NodeDeltasCalcType::calculateAndSetRawNodeDeltas(hiddenLayer, outputLayer);
            hiddenLayer.computeGateDeltas();
        }
    };

    template<>
    struct LastHiddenLayerDeltaDispatcher<1>
    {
        template<typename NodeDeltasCalcType, typename HiddenLayerType, typename OutputLayerType>
        static void calculate(HiddenLayerType& hiddenLayer, const OutputLayerType& outputLayer)
        {
            NodeDeltasCalcType::calculateAndSetNodeDeltas(hiddenLayer, outputLayer);
        }
    };

    // Deltas of an inner (not last) hidden layer of a recurrent stack. Its
    // outputs feed the next hidden layer's gates, so dL/dh sums the next
    // layer's gate deltas; a gated layer then splits dL/dh into its own gate
    // deltas, and an ungated (Elman) layer multiplies by its activation's
    // derivative, as the last hidden layer does.
    template<size_t GateMultiplier>
    struct InnerHiddenLayerDeltaDispatcher
    {
        template<typename NodeDeltasCalcType, typename HiddenLayerType, typename NextLayerType>
        static void calculate(HiddenLayerType& hiddenLayer, const NextLayerType& nextLayer)
        {
            NodeDeltasCalcType::template calculateAndSetRawNodeDeltasFromGates<HiddenLayerType, NextLayerType, GateMultiplier>(hiddenLayer, nextLayer);
            hiddenLayer.computeGateDeltas();
        }
    };

    template<>
    struct InnerHiddenLayerDeltaDispatcher<1>
    {
        template<typename NodeDeltasCalcType, typename HiddenLayerType, typename NextLayerType>
        static void calculate(HiddenLayerType& hiddenLayer, const NextLayerType& nextLayer)
        {
            NodeDeltasCalcType::calculateAndSetNodeDeltas(hiddenLayer, nextLayer);
        }
    };

    // The layer an inner chain element feeds: the next element of the chain,
    // or the last hidden layer after the chain's final element.
    template<typename RestChainType, typename LastHiddenLayerType>
    struct ChainNextHiddenLayer;

    template<typename LastHiddenLayerType>
    struct ChainNextHiddenLayer<EmptyLayerChain, LastHiddenLayerType>
    {
        typedef LastHiddenLayerType type;

        static type& get(EmptyLayerChain& rest, LastHiddenLayerType& lastHidden)
        {
            (void)rest;
            return lastHidden;
        }
    };

    template<typename LayerType, typename RestChainType, typename LastHiddenLayerType>
    struct ChainNextHiddenLayer<LayerChain<LayerType, RestChainType>, LastHiddenLayerType>
    {
        typedef LayerType type;

        static type& get(LayerChain<LayerType, RestChainType>& rest, LastHiddenLayerType& lastHidden)
        {
            (void)lastHidden;
            return rest.layer;
        }
    };

    // Backward pass through the inner hidden layers of a recurrent stack and
    // their recurrent layers, walked in parallel. Every inner layer gets its
    // deltas (gate deltas for LSTM/GRU), the gradients and updates of its
    // weights into the next hidden layer (one per gate) and of its own
    // recurrent weights. Training truncates backpropagation through time to
    // one step, as for the last hidden layer: each layer's h_{t-1} is an input.
    template<typename HiddenChainType, typename RecurrentChainType>
    struct ChainRecurrentBackward;

    template<>
    struct ChainRecurrentBackward<EmptyLayerChain, EmptyLayerChain>
    {
        template<size_t GateMultiplier, typename NodeDeltasCalcType, typename LastHiddenLayerType>
        static void calculateDeltas(EmptyLayerChain& hiddenChain, LastHiddenLayerType& lastHidden)
        {
            (void)hiddenChain;
            (void)lastHidden;
        }

        template<size_t GateMultiplier, typename GradCalcType, typename GradientsManagerType, typename LastHiddenLayerType>
        static void calculateGradients(EmptyLayerChain& hiddenChain, EmptyLayerChain& recurrentChain, LastHiddenLayerType& lastHidden, GradientsManagerType& gm)
        {
            (void)hiddenChain;
            (void)recurrentChain;
            (void)lastHidden;
            (void)gm;
        }

        template<size_t GateMultiplier, typename TrainingPolicyType, typename LastHiddenLayerType>
        static void updateWeights(TrainingPolicyType& tp, EmptyLayerChain& hiddenChain, EmptyLayerChain& recurrentChain, LastHiddenLayerType& lastHidden)
        {
            (void)tp;
            (void)hiddenChain;
            (void)recurrentChain;
            (void)lastHidden;
        }
    };

    template<typename NeuralNetworkType>
    struct ChainRecurrentNetworkDeltasCalculator
    {
        typedef typename NeuralNetworkType::NeuralNetworkValueType ValueType;
        typedef typename NeuralNetworkType::InputLayerType InputLayerType;
        typedef typename NeuralNetworkType::InnerHiddenLayerChainType InnerChainType;
        typedef typename NeuralNetworkType::InnerRecurrentLayerChainType InnerRecurrentChainType;
        typedef typename NeuralNetworkType::LastHiddenLayerType LastHiddenLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkRecurrentLayerType RecurrentLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkOutputLayerType OutputLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef NodeDeltasCalculator<TransferFunctionsPolicy> NodeDeltasCalculatorType;
        typedef typename OutputLayerNodeDeltasCalculatorChooser<
                        TransferFunctionsPolicy,
                        OutputLayerType,
                        NeuralNetworkType::NeuralNetworkOutputLayerConfiguration>::OutputLayerNodeDeltasCalculatorType OutputLayerNodeDeltasCalculatorType;

        static void calculateNetworkDeltas(NeuralNetworkType& nn, ValueType const* const targetValues)
        {
            InputLayerType& inputLayer = nn.getInputLayer();
            InnerChainType& innerChain = nn.getInnerHiddenLayerChain();
            LastHiddenLayerType& lastHiddenLayer = nn.getLastHiddenLayer();
            RecurrentLayerType& recurrentLayer = nn.getRecurrentLayer();
            OutputLayerType& outputLayer = nn.getOutputLayer();

            OutputLayerNodeDeltasCalculatorType::calculateOutputLayerNodeDeltas(outputLayer, targetValues);

            LastHiddenLayerDeltaDispatcher<NeuralNetworkType::HiddenLayerGateMultiplier>::template calculate<NodeDeltasCalculatorType>(lastHiddenLayer, outputLayer);

            NodeDeltasCalculatorType::calculateAndSetNodeDeltas(recurrentLayer, lastHiddenLayer);

            ChainRecurrentBackward<InnerChainType, InnerRecurrentChainType>::template calculateDeltas<NeuralNetworkType::HiddenLayerGateMultiplier, NodeDeltasCalculatorType>(innerChain, lastHiddenLayer);

            InputLayerDeltaConnector<InnerChainType, NeuralNetworkType::HiddenLayerGateMultiplier>::template connect<NodeDeltasCalculatorType>(inputLayer, innerChain, lastHiddenLayer);
        }
    };

    // Compile-time dispatcher: use gated gradient calculation when GateMultiplier > 1
    template<size_t GateMultiplier>
    struct GatedGradientDispatcher
    {
        template<typename GradCalcType, typename LayerType, typename HiddenLayerType, typename GradientsManagerType>
        static void calculate(LayerType& layer, const HiddenLayerType& hiddenLayer, GradientsManagerType& gradientsManager)
        {
            GradCalcType::template calculateAndUpdateGradientsGated<LayerType, HiddenLayerType, GateMultiplier>(layer, hiddenLayer, gradientsManager);
        }

        template<typename GradCalcType, typename LayerType, typename HiddenLayerType, typename GradientsManagerType>
        static void calculateRecurrent(LayerType& layer, const HiddenLayerType& hiddenLayer, GradientsManagerType& gradientsManager)
        {
            GradCalcType::template calculateAndUpdateRecurrentGradientsGated<LayerType, HiddenLayerType, GateMultiplier>(layer, hiddenLayer, gradientsManager);
        }
    };

    template<>
    struct GatedGradientDispatcher<1>
    {
        template<typename GradCalcType, typename LayerType, typename HiddenLayerType, typename GradientsManagerType>
        static void calculate(LayerType& layer, const HiddenLayerType& hiddenLayer, GradientsManagerType& gradientsManager)
        {
            GradCalcType::calculateAndUpdateGradients(layer, hiddenLayer, gradientsManager);
        }

        template<typename GradCalcType, typename LayerType, typename HiddenLayerType, typename GradientsManagerType>
        static void calculateRecurrent(LayerType& layer, const HiddenLayerType& hiddenLayer, GradientsManagerType& gradientsManager)
        {
            GradCalcType::calculateAndUpdateGradients(layer, hiddenLayer, gradientsManager);
        }
    };

    // Compile-time dispatcher: use gated weight update when GateMultiplier > 1
    template<size_t GateMultiplier>
    struct GatedWeightUpdateDispatcher
    {
        template<typename TrainingPolicyType, typename LayerType, typename PreviousLayerType>
        static void update(TrainingPolicyType& trainingPolicy, LayerType& layer, PreviousLayerType& previousLayer)
        {
            trainingPolicy.template updateConnectionWeightsGated<LayerType, PreviousLayerType, GateMultiplier>(layer, previousLayer);
        }
    };

    template<>
    struct GatedWeightUpdateDispatcher<1>
    {
        template<typename TrainingPolicyType, typename LayerType, typename PreviousLayerType>
        static void update(TrainingPolicyType& trainingPolicy, LayerType& layer, PreviousLayerType& previousLayer)
        {
            trainingPolicy.updateConnectionWeights(layer, previousLayer);
        }
    };

    // Gated-aware input layer gradient connector
    template<typename InnerChainType, size_t GateMultiplier>
    struct GatedInputLayerGradientConnector;

    template<size_t GateMultiplier>
    struct GatedInputLayerGradientConnector<EmptyLayerChain, GateMultiplier>
    {
        template<typename GradCalcType, typename GradientsManagerType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(InputLayerType& input, EmptyLayerChain& chain, LastHiddenLayerType& lastHidden, GradientsManagerType& gm)
        {
            (void)chain;
            GatedGradientDispatcher<GateMultiplier>::template calculate<GradCalcType>(input, lastHidden, gm);
        }
    };

    template<typename LayerType, typename RestChainType, size_t GateMultiplier>
    struct GatedInputLayerGradientConnector<LayerChain<LayerType, RestChainType>, GateMultiplier>
    {
        template<typename GradCalcType, typename GradientsManagerType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(InputLayerType& input, LayerChain<LayerType, RestChainType>& chain, LastHiddenLayerType& lastHidden, GradientsManagerType& gm)
        {
            (void)lastHidden;
            GatedGradientDispatcher<GateMultiplier>::template calculate<GradCalcType>(input, chain.layer, gm);
        }
    };

    // Gated-aware input layer weight update connector
    template<typename InnerChainType, size_t GateMultiplier>
    struct GatedInputLayerWeightUpdateConnector;

    template<size_t GateMultiplier>
    struct GatedInputLayerWeightUpdateConnector<EmptyLayerChain, GateMultiplier>
    {
        template<typename TrainingPolicyType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(TrainingPolicyType& tp, InputLayerType& input, EmptyLayerChain& chain, LastHiddenLayerType& lastHidden)
        {
            (void)chain;
            GatedWeightUpdateDispatcher<GateMultiplier>::update(tp, lastHidden, input);
        }
    };

    template<typename LayerType, typename RestChainType, size_t GateMultiplier>
    struct GatedInputLayerWeightUpdateConnector<LayerChain<LayerType, RestChainType>, GateMultiplier>
    {
        template<typename TrainingPolicyType, typename InputLayerType, typename LastHiddenLayerType>
        static void connect(TrainingPolicyType& tp, InputLayerType& input, LayerChain<LayerType, RestChainType>& chain, LastHiddenLayerType& lastHidden)
        {
            (void)lastHidden;
            GatedWeightUpdateDispatcher<GateMultiplier>::update(tp, chain.layer, input);
        }
    };

    template<typename HiddenLayerType, typename HiddenRestType, typename RecurrentLayerType, typename RecurrentRestType>
    struct ChainRecurrentBackward<LayerChain<HiddenLayerType, HiddenRestType>, LayerChain<RecurrentLayerType, RecurrentRestType> >
    {
        typedef LayerChain<HiddenLayerType, HiddenRestType> HiddenChainType;
        typedef LayerChain<RecurrentLayerType, RecurrentRestType> RecurrentChainType;
        typedef ChainRecurrentBackward<HiddenRestType, RecurrentRestType> RestType;

        // Layers nearer the output first: this layer's deltas need the gate
        // deltas of the layer it feeds.
        template<size_t GateMultiplier, typename NodeDeltasCalcType, typename LastHiddenLayerType>
        static void calculateDeltas(HiddenChainType& hiddenChain, LastHiddenLayerType& lastHidden)
        {
            typedef ChainNextHiddenLayer<HiddenRestType, LastHiddenLayerType> NextType;

            RestType::template calculateDeltas<GateMultiplier, NodeDeltasCalcType>(hiddenChain.rest, lastHidden);

            InnerHiddenLayerDeltaDispatcher<GateMultiplier>::template calculate<NodeDeltasCalcType>(hiddenChain.layer, NextType::get(hiddenChain.rest, lastHidden));
        }

        template<size_t GateMultiplier, typename GradCalcType, typename GradientsManagerType, typename LastHiddenLayerType>
        static void calculateGradients(HiddenChainType& hiddenChain, RecurrentChainType& recurrentChain, LastHiddenLayerType& lastHidden, GradientsManagerType& gm)
        {
            typedef ChainNextHiddenLayer<HiddenRestType, LastHiddenLayerType> NextType;

            RestType::template calculateGradients<GateMultiplier, GradCalcType>(hiddenChain.rest, recurrentChain.rest, lastHidden, gm);

            // This layer's weights (and bias) into the next hidden layer's gates
            GatedGradientDispatcher<GateMultiplier>::template calculate<GradCalcType>(hiddenChain.layer, NextType::get(hiddenChain.rest, lastHidden), gm);

            // This layer's recurrent weights, h_{t-1} into its own gates
            GatedGradientDispatcher<GateMultiplier>::template calculateRecurrent<GradCalcType>(recurrentChain.layer, hiddenChain.layer, gm);
        }

        template<size_t GateMultiplier, typename TrainingPolicyType, typename LastHiddenLayerType>
        static void updateWeights(TrainingPolicyType& tp, HiddenChainType& hiddenChain, RecurrentChainType& recurrentChain, LastHiddenLayerType& lastHidden)
        {
            typedef ChainNextHiddenLayer<HiddenRestType, LastHiddenLayerType> NextType;

            RestType::template updateWeights<GateMultiplier>(tp, hiddenChain.rest, recurrentChain.rest, lastHidden);

            GatedWeightUpdateDispatcher<GateMultiplier>::update(tp, NextType::get(hiddenChain.rest, lastHidden), hiddenChain.layer);

            GatedWeightUpdateDispatcher<GateMultiplier>::update(tp, hiddenChain.layer, recurrentChain.layer);
        }
    };

    template<typename NeuralNetworkType>
    struct ChainRecurrentNetworkGradientsCalculator
    {
        typedef typename NeuralNetworkType::InputLayerType InputLayerType;
        typedef typename NeuralNetworkType::InnerHiddenLayerChainType InnerChainType;
        typedef typename NeuralNetworkType::InnerRecurrentLayerChainType InnerRecurrentChainType;
        typedef typename NeuralNetworkType::LastHiddenLayerType LastHiddenLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkRecurrentLayerType RecurrentLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkOutputLayerType OutputLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkTransferFunctionsPolicy TransferFunctionsPolicy;
        typedef typename NeuralNetworkType::GradientsManagerType GradientsManagerType;
        typedef GradientsCalculator<TransferFunctionsPolicy, GradientsManagerType> GradientsCalculatorType;

        static const size_t GateMultiplier = NeuralNetworkType::HiddenLayerGateMultiplier;

        static void calculateNetworkGradients(NeuralNetworkType& nn)
        {
            InputLayerType& inputLayer = nn.getInputLayer();
            InnerChainType& innerChain = nn.getInnerHiddenLayerChain();
            InnerRecurrentChainType& innerRecurrentChain = nn.getInnerRecurrentLayerChain();
            LastHiddenLayerType& lastHiddenLayer = nn.getLastHiddenLayer();
            RecurrentLayerType& recurrentLayer = nn.getRecurrentLayer();
            OutputLayerType& outputLayer = nn.getOutputLayer();
            GradientsManagerType& gradientsManager = nn.getGradientsManager();

            GradientsCalculatorType::calculateAndUpdateOutputLayerGradients(lastHiddenLayer, outputLayer, gradientsManager);

            GatedGradientDispatcher<GateMultiplier>::template calculateRecurrent<GradientsCalculatorType>(recurrentLayer, lastHiddenLayer, gradientsManager);

            ChainRecurrentBackward<InnerChainType, InnerRecurrentChainType>::template calculateGradients<GateMultiplier, GradientsCalculatorType>(innerChain, innerRecurrentChain, lastHiddenLayer, gradientsManager);

            GatedInputLayerGradientConnector<InnerChainType, GateMultiplier>::template connect<GradientsCalculatorType>(inputLayer, innerChain, lastHiddenLayer, gradientsManager);
        }
    };

    template<typename NeuralNetworkType>
    struct ChainRecurrentBackPropConnectionWeightUpdater
    {
        typedef typename NeuralNetworkType::NeuralNetworkOutputLayerType OutputLayerType;
        typedef typename NeuralNetworkType::LastHiddenLayerType LastHiddenLayerType;
        typedef typename NeuralNetworkType::NeuralNetworkRecurrentLayerType RecurrentLayerType;
        typedef typename NeuralNetworkType::InnerHiddenLayerChainType InnerChainType;
        typedef typename NeuralNetworkType::InnerRecurrentLayerChainType InnerRecurrentChainType;
        typedef typename NeuralNetworkType::InputLayerType InputLayerType;

        static const size_t GateMultiplier = NeuralNetworkType::HiddenLayerGateMultiplier;

        template<typename TrainingPolicyType>
        static void updateConnectionWeights(TrainingPolicyType& trainingPolicy, NeuralNetworkType& nn)
        {
            OutputLayerType& outputLayer = nn.getOutputLayer();
            LastHiddenLayerType& lastHiddenLayer = nn.getLastHiddenLayer();
            RecurrentLayerType& recurrentLayer = nn.getRecurrentLayer();
            InnerChainType& innerChain = nn.getInnerHiddenLayerChain();
            InnerRecurrentChainType& innerRecurrentChain = nn.getInnerRecurrentLayerChain();
            InputLayerType& inputLayer = nn.getInputLayer();

            trainingPolicy.updateConnectionWeights(outputLayer, lastHiddenLayer);

            GatedWeightUpdateDispatcher<GateMultiplier>::update(trainingPolicy, lastHiddenLayer, recurrentLayer);

            ChainRecurrentBackward<InnerChainType, InnerRecurrentChainType>::template updateWeights<GateMultiplier>(trainingPolicy, innerChain, innerRecurrentChain, lastHiddenLayer);

            GatedInputLayerWeightUpdateConnector<InnerChainType, GateMultiplier>::connect(trainingPolicy, inputLayer, innerChain, lastHiddenLayer);
        }
    };

    // =========================================================================
    // Chain-based gradients manager
    // =========================================================================

    template<typename NeuralNetworkType, bool IsTrainable>
    struct ChainGradientsManagerSelector;

    template<typename NeuralNetworkType>
    struct ChainGradientsManagerSelector<NeuralNetworkType, true>
    {
        typedef typename NeuralNetworkType::NeuralNetworkValueType ValueType;
        static const size_t NumberOfGradients = NeuralNetworkType::TotalNumberOfGradients;

        struct type
        {
            template<typename LayerType>
            void updateBiasGradients(LayerType& layer, const size_t nextNeuron, const ValueType& gradient)
            {
                this->gradientsHolder.updateBiasGradients(layer, nextNeuron, gradient);
            }

            template<typename LayerType>
            void updateGradients(LayerType& layer, const size_t neuron, const size_t nextNeuron, const ValueType& gradient)
            {
                this->gradientsHolder.updateGradients(layer, neuron, nextNeuron, gradient);
            }

            bool isLastSampleOfBatch() const
            {
                return this->gradientsHolder.isLastSampleOfBatch();
            }

            void endSample()
            {
                this->gradientsHolder.endSample();
            }
        private:
            GradientsHolder<ValueType, NumberOfGradients, NeuralNetworkType::NeuralNetworkBatchSize> gradientsHolder;
        };
    };

    template<typename NeuralNetworkType>
    struct ChainGradientsManagerSelector<NeuralNetworkType, false>
    {
        typedef typename NeuralNetworkType::NeuralNetworkValueType ValueType;

        struct type
        {
            template<typename LayerType>
            void updateBiasGradients(LayerType& layer, const size_t nextNeuron, const ValueType& gradient)
            {
                (void)layer;
                (void)nextNeuron;
                (void)gradient;
            }

            template<typename LayerType>
            void updateGradients(LayerType& layer, const size_t neuron, const size_t nextNeuron, const ValueType& gradient)
            {
                (void)layer;
                (void)neuron;
                (void)nextNeuron;
                (void)gradient;
            }
        };
    };

    // =========================================================================
    // Chain-based training policy
    // =========================================================================

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainBackPropagationPolicy : public BackPropagationParent<TransferFunctionsPolicy, BatchSize>
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        template<typename NNType>
        void trainNetwork(NNType& nn, ValueType const* const targetValues)
        {
            ChainNetworkDeltasCalculator<NNType>::calculateNetworkDeltas(nn, targetValues);

            ChainNetworkGradientsCalculator<NNType>::calculateNetworkGradients(nn);

            // With BatchSize > 1 the weights move once per batch, by the mean
            // gradient, after its last sample.
            if (nn.getGradientsManager().isLastSampleOfBatch())
            {
                // One optimizer step per actual weight update (once per batch).
                this->beginTrainingStep();
                ChainBackPropConnectionWeightUpdater<NNType>::updateConnectionWeights(*this, nn);

                this->stepLearningRate();
            }

            nn.getGradientsManager().endSample();
        }
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainClassifierBackPropagationPolicy : public BackPropagationParent<TransferFunctionsPolicy, BatchSize>
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        template<typename NNType>
        void trainNetwork(NNType& nn, ValueType const* const targetValues)
        {
            ChainNetworkDeltasCalculator<NNType>::calculateNetworkDeltas(nn, targetValues);

            ChainNetworkGradientsCalculator<NNType>::calculateNetworkGradients(nn);

            // With BatchSize > 1 the weights move once per batch, by the mean
            // gradient, after its last sample.
            if (nn.getGradientsManager().isLastSampleOfBatch())
            {
                // One optimizer step per actual weight update (once per batch).
                this->beginTrainingStep();
                ChainBackPropConnectionWeightUpdater<NNType>::updateConnectionWeights(*this, nn);

                this->stepLearningRate();
            }

            nn.getGradientsManager().endSample();
        }
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainBackPropagationThruTimePolicy : public BackPropagationParent<TransferFunctionsPolicy, BatchSize>
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        template<typename NNType>
        void trainNetwork(NNType& nn, ValueType const* const targetValues)
        {
            ChainRecurrentNetworkDeltasCalculator<NNType>::calculateNetworkDeltas(nn, targetValues);

            ChainRecurrentNetworkGradientsCalculator<NNType>::calculateNetworkGradients(nn);

            // With BatchSize > 1 the weights move once per batch, by the mean
            // of the batch's one-step gradients, after its last sample.
            if (nn.getGradientsManager().isLastSampleOfBatch())
            {
                // One optimizer step per actual weight update (once per batch).
                this->beginTrainingStep();
                ChainRecurrentBackPropConnectionWeightUpdater<NNType>::updateConnectionWeights(*this, nn);

                this->stepLearningRate();
            }

            nn.getGradientsManager().endSample();
        }
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainClassifierBackPropagationThruTimePolicy : public BackPropagationParent<TransferFunctionsPolicy, BatchSize>
    {
        typedef typename TransferFunctionsPolicy::TransferFunctionsValueType ValueType;

        template<typename NNType>
        void trainNetwork(NNType& nn, ValueType const* const targetValues)
        {
            ChainRecurrentNetworkDeltasCalculator<NNType>::calculateNetworkDeltas(nn, targetValues);

            ChainRecurrentNetworkGradientsCalculator<NNType>::calculateNetworkGradients(nn);

            // With BatchSize > 1 the weights move once per batch, by the mean
            // of the batch's one-step gradients, after its last sample.
            if (nn.getGradientsManager().isLastSampleOfBatch())
            {
                // One optimizer step per actual weight update (once per batch).
                this->beginTrainingStep();
                ChainRecurrentBackPropConnectionWeightUpdater<NNType>::updateConnectionWeights(*this, nn);

                this->stepLearningRate();
            }

            nn.getGradientsManager().endSample();
        }
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize, bool HasRecurrentLayer, bool IsTrainable, outputLayerConfiguration_e OutputLayerConfiguration>
    struct ChainTrainingPolicySelector
    {
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainTrainingPolicySelector<TransferFunctionsPolicy, BatchSize, false, true, FeedForwardOutputLayerConfiguration>
    {
        typedef ChainBackPropagationPolicy<TransferFunctionsPolicy, BatchSize> TrainingPolicyType;
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainTrainingPolicySelector<TransferFunctionsPolicy, BatchSize, false, true, ClassifierOutputLayerConfiguration>
    {
        typedef ChainClassifierBackPropagationPolicy<TransferFunctionsPolicy, BatchSize> TrainingPolicyType;
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainTrainingPolicySelector<TransferFunctionsPolicy, BatchSize, true, true, FeedForwardOutputLayerConfiguration>
    {
        typedef ChainBackPropagationThruTimePolicy<TransferFunctionsPolicy, BatchSize> TrainingPolicyType;
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainTrainingPolicySelector<TransferFunctionsPolicy, BatchSize, true, true, ClassifierOutputLayerConfiguration>
    {
        typedef ChainClassifierBackPropagationThruTimePolicy<TransferFunctionsPolicy, BatchSize> TrainingPolicyType;
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainTrainingPolicySelector<TransferFunctionsPolicy, BatchSize, false, false, FeedForwardOutputLayerConfiguration>
    {
        typedef NullTrainingPolicy<TransferFunctionsPolicy, BatchSize> TrainingPolicyType;
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainTrainingPolicySelector<TransferFunctionsPolicy, BatchSize, false, false, ClassifierOutputLayerConfiguration>
    {
        typedef NullTrainingPolicy<TransferFunctionsPolicy, BatchSize> TrainingPolicyType;
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainTrainingPolicySelector<TransferFunctionsPolicy, BatchSize, true, false, FeedForwardOutputLayerConfiguration>
    {
        typedef NullTrainingPolicy<TransferFunctionsPolicy, BatchSize> TrainingPolicyType;
    };

    template<typename TransferFunctionsPolicy, size_t BatchSize>
    struct ChainTrainingPolicySelector<TransferFunctionsPolicy, BatchSize, true, false, ClassifierOutputLayerConfiguration>
    {
        typedef NullTrainingPolicy<TransferFunctionsPolicy, BatchSize> TrainingPolicyType;
    };

    // =========================================================================
    // Chain-based hidden layer accessor
    // Provides runtime-indexed access to hidden layers stored in a chain.
    // Used by NeuralNetwork to implement layer-indexed weight get/set methods.
    // A weight of a layer, neuron or connection that does not exist is 0, and
    // setting it does nothing.
    // =========================================================================

    template<typename ChainType>
    struct ChainHiddenLayerAccessor;

    template<>
    struct ChainHiddenLayerAccessor<EmptyLayerChain>
    {
        template<typename ValueType>
        static ValueType getBiasNeuronWeightForConnection(const EmptyLayerChain&, size_t, size_t)
        {
            return ValueType();
        }

        template<typename ValueType>
        static ValueType getWeightForNeuronAndConnection(const EmptyLayerChain&, size_t, size_t, size_t)
        {
            return ValueType();
        }

        template<typename ValueType>
        static void setBiasNeuronWeightForConnection(EmptyLayerChain&, size_t, size_t, const ValueType&)
        {
        }

        template<typename ValueType>
        static void setBiasNeuronDeltaWeightForConnection(EmptyLayerChain&, size_t, size_t, const ValueType&)
        {
        }

        template<typename ValueType>
        static void setWeightForNeuronAndConnection(EmptyLayerChain&, size_t, size_t, size_t, const ValueType&)
        {
        }

        template<typename ValueType>
        static void setDeltaWeightForNeuronAndConnection(EmptyLayerChain&, size_t, size_t, size_t, const ValueType&)
        {
        }
    };

    template<typename LayerType, typename RestChainType>
    struct ChainHiddenLayerAccessor<LayerChain<LayerType, RestChainType> >
    {
        typedef typename LayerType::ValueType ValueType;

        template<typename VT = ValueType>
        static VT getBiasNeuronWeightForConnection(const LayerChain<LayerType, RestChainType>& chain, size_t layerIndex, size_t connection)
        {
            if(layerIndex == 0)
            {
                return LayerType::hasConnection(0, connection) ? chain.layer.getBiasNeuronWeightForConnection(connection) : ValueType();
            }
            return ChainHiddenLayerAccessor<RestChainType>::template getBiasNeuronWeightForConnection<ValueType>(chain.rest, layerIndex - 1, connection);
        }

        template<typename VT = ValueType>
        static VT getWeightForNeuronAndConnection(const LayerChain<LayerType, RestChainType>& chain, size_t layerIndex, size_t neuron, size_t connection)
        {
            if(layerIndex == 0)
            {
                return LayerType::hasConnection(neuron, connection) ? chain.layer.getWeightForNeuronAndConnection(neuron, connection) : ValueType();
            }
            return ChainHiddenLayerAccessor<RestChainType>::template getWeightForNeuronAndConnection<ValueType>(chain.rest, layerIndex - 1, neuron, connection);
        }

        template<typename VT = ValueType>
        static void setBiasNeuronWeightForConnection(LayerChain<LayerType, RestChainType>& chain, size_t layerIndex, size_t connection, const VT& weight)
        {
            if(layerIndex == 0)
            {
                if(LayerType::hasConnection(0, connection))
                {
                    chain.layer.setBiasNeuronWeightForConnection(connection, weight);
                }
                return;
            }
            ChainHiddenLayerAccessor<RestChainType>::template setBiasNeuronWeightForConnection<VT>(chain.rest, layerIndex - 1, connection, weight);
        }

        template<typename VT = ValueType>
        static void setBiasNeuronDeltaWeightForConnection(LayerChain<LayerType, RestChainType>& chain, size_t layerIndex, size_t connection, const VT& deltaWeight)
        {
            if(layerIndex == 0)
            {
                if(LayerType::hasConnection(0, connection))
                {
                    chain.layer.setBiasNeuronDeltaWeightForConnection(connection, deltaWeight);
                }
                return;
            }
            ChainHiddenLayerAccessor<RestChainType>::template setBiasNeuronDeltaWeightForConnection<VT>(chain.rest, layerIndex - 1, connection, deltaWeight);
        }

        template<typename VT = ValueType>
        static void setWeightForNeuronAndConnection(LayerChain<LayerType, RestChainType>& chain, size_t layerIndex, size_t neuron, size_t connection, const VT& weight)
        {
            if(layerIndex == 0)
            {
                if(LayerType::hasConnection(neuron, connection))
                {
                    chain.layer.setWeightForNeuronAndConnection(neuron, connection, weight);
                }
                return;
            }
            ChainHiddenLayerAccessor<RestChainType>::template setWeightForNeuronAndConnection<VT>(chain.rest, layerIndex - 1, neuron, connection, weight);
        }

        template<typename VT = ValueType>
        static void setDeltaWeightForNeuronAndConnection(LayerChain<LayerType, RestChainType>& chain, size_t layerIndex, size_t neuron, size_t connection, const VT& deltaWeight)
        {
            if(layerIndex == 0)
            {
                if(LayerType::hasConnection(neuron, connection))
                {
                    chain.layer.setDeltaWeightForNeuronAndConnection(neuron, connection, deltaWeight);
                }
                return;
            }
            ChainHiddenLayerAccessor<RestChainType>::template setDeltaWeightForNeuronAndConnection<VT>(chain.rest, layerIndex - 1, neuron, connection, deltaWeight);
        }
    };

    // =========================================================================
    // Hidden layer size accessor
    // Provides runtime-indexed access to hidden layer sizes from
    // a HiddenLayers descriptor. Used by setWeights to determine
    // iteration bounds for each layer.
    // =========================================================================

    template<typename HiddenLayersDescriptorType>
    struct HiddenLayerSizeAccessor;

    template<size_t S>
    struct HiddenLayerSizeAccessor<HiddenLayers<S> >
    {
        static constexpr size_t getSize(size_t index)
        {
            return (index == 0) ? S : 0;
        }
    };

    template<size_t S, size_t... Rest>
    struct HiddenLayerSizeAccessor<HiddenLayers<S, Rest...> >
    {
        static constexpr size_t getSize(size_t index)
        {
            if(index == 0)
            {
                return S;
            }
            return HiddenLayerSizeAccessor<HiddenLayers<Rest...> >::getSize(index - 1);
        }
    };

    // =========================================================================
    // NeuralNetwork: MLP with heterogeneous hidden layers
    //
    // Usage:
    //   // Different sizes per hidden layer
    //   NeuralNetwork<double, 2, HiddenLayers<10, 5, 3>, 1, TransferFunctions>
    //
    //   // Uniform hidden layers (equivalent to MultilayerPerceptron<..., 2, 5, ...>)
    //   NeuralNetwork<double, 2, UniformHiddenLayersAlias<2, 5>::type, 1, TransferFunctions>
    // =========================================================================

    template<
            typename ValueType,
            size_t NumberOfInputs,
            typename HiddenLayersDescriptor,
            size_t NumberOfOutputs,
            typename TransferFunctionsPolicy,
            bool IsTrainable = true,
            size_t BatchSize = 1,
            bool HasRecurrentLayer = false,
            hiddenLayerConfiguration_e HiddenLayerConfig = NonRecurrentHiddenLayerConfig,
            size_t RecurrentConnectionDepth = 0,
            outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
            >
    class NeuralNetwork
    {
    public:
        typedef NeuralNetwork<  ValueType,
                                NumberOfInputs,
                                HiddenLayersDescriptor,
                                NumberOfOutputs,
                                TransferFunctionsPolicy,
                                IsTrainable,
                                BatchSize,
                                HasRecurrentLayer,
                                HiddenLayerConfig,
                                RecurrentConnectionDepth,
                                OutputLayerConfiguration> NeuralNetworkType;

        // The same network without anything that only training needs, for a
        // copy that does not train. setWeights() copies from either kind.
        typedef NeuralNetwork<  ValueType,
                                NumberOfInputs,
                                HiddenLayersDescriptor,
                                NumberOfOutputs,
                                TransferFunctionsPolicy,
                                false,
                                1,
                                HasRecurrentLayer,
                                HiddenLayerConfig,
                                RecurrentConnectionDepth,
                                OutputLayerConfiguration> InferenceOnlyType;

        typedef ValueType NeuralNetworkValueType;
        typedef typename ConnectionTypeSelector<ValueType, IsTrainable>::ConnectionType ConnectionType;
        typedef TransferFunctionsPolicy NeuralNetworkTransferFunctionsPolicy;

        // Gate multiplier: 4 for LSTM (one weight set per gate), 1 for non-LSTM
        static const size_t HiddenLayerGateMultiplier = GateConnectionCount<1, HiddenLayerConfig>::value;

        // Input layer: neurons have outgoing connections to the first hidden layer
        // For LSTM networks, each hidden neuron needs 4 connections (one per gate)
        static const size_t InputToHiddenConnections = GateConnectionCount<HiddenLayersDescriptor::FirstLayerSize, HiddenLayerConfig>::value;
        typedef typename InputLayerNeuronTypeSelector<ConnectionType, InputToHiddenConnections, TransferFunctionsPolicy, IsTrainable>::InputLayerNeuronType InputLayerNeuronType;
        typedef InputLayer<InputLayerNeuronType, NumberOfInputs> InputLayerType;

        // Inner hidden layer chain (all hidden layers except the last)
        typedef typename InnerLayerChainBuilder<ConnectionType, TransferFunctionsPolicy, IsTrainable, HiddenLayerConfig, HiddenLayersDescriptor>::ChainType InnerHiddenLayerChainType;

        // Last hidden layer: neurons connect to the output layer
        typedef typename HiddenLayerNeuronTypeSelector<ConnectionType, NumberOfOutputs, TransferFunctionsPolicy, ConnectionType::IsTrainable, HiddenLayerConfig>::HiddenLayerNeuronType LastHiddenLayerNeuronType;
        typedef typename LastHiddenLayerTypeSelector<LastHiddenLayerNeuronType, HiddenLayersDescriptor::LastLayerSize, HiddenLayerConfig>::LastHiddenLayerType LastHiddenLayerType;

        // Recurrent layer for the last hidden layer
        // For LSTM, recurrent neurons need 4x connections (one per gate)
        static const size_t RecurrentToHiddenConnections = GateConnectionCount<HiddenLayersDescriptor::LastLayerSize, HiddenLayerConfig>::value;
        typedef RecurrentLayerTypeSelector< ConnectionType,
                                            HiddenLayersDescriptor::LastLayerSize,
                                            RecurrentToHiddenConnections,
                                            TransferFunctionsPolicy,
                                            RecurrentConnectionDepth,
                                            HasRecurrentLayer> RecurrentLayerTypeSelectorType;
        typedef typename RecurrentLayerTypeSelectorType::RecurrentLayerType NeuralNetworkRecurrentLayerType;

        // Recurrent layer chain for inner hidden layers (multi-layer LSTM)
        typedef typename RecurrentLayerChainBuilder<ConnectionType, TransferFunctionsPolicy, RecurrentConnectionDepth, HasRecurrentLayer, HiddenLayerConfig, HiddenLayersDescriptor>::ChainType InnerRecurrentLayerChainType;

        // Output layer
        typedef typename OutputLayerNeuronTypeSelector<ConnectionType, TransferFunctionsPolicy, IsTrainable>::OutputLayerNeuronType OutputLayerNeuronType;
        typedef typename OutputLayerTypeSelector<OutputLayerNeuronType, NumberOfOutputs, OutputLayerConfiguration>::OutputLayerType NeuralNetworkOutputLayerType;

        // Gradient count: computed over the full chain Input, S0, S1, ..., Sk, Output
        static const size_t TotalNumberOfGradients = detail::TotalGradientsForNetwork<NumberOfInputs, NumberOfOutputs, HiddenLayersDescriptor>::value;

        // Gradients manager
        typedef typename ChainGradientsManagerSelector<NeuralNetworkType, IsTrainable>::type GradientsManagerType;

        // Training policy
        typedef typename ChainTrainingPolicySelector<
                            TransferFunctionsPolicy,
                            BatchSize,
                            HasRecurrentLayer,
                            IsTrainable,
                            OutputLayerConfiguration>::TrainingPolicyType TrainingPolicyType;

        static const size_t NeuralNetworkNumberOfHiddenLayers = HiddenLayersDescriptor::Count;
        static const size_t NumberOfInnerHiddenLayers = HiddenLayersDescriptor::Count - 1;
        static const size_t NumberOfInputLayerNeurons = InputLayerType::NumberOfNeuronsInLayer;
        static const size_t NumberOfHiddenLayerNeurons = LastHiddenLayerType::NumberOfNeuronsInLayer;
        static const size_t LargestHiddenLayerNeurons = HiddenLayersDescriptor::LargestLayerSize;
        static const size_t NumberOfOutputLayerNeurons = NeuralNetworkOutputLayerType::NumberOfNeuronsInLayer;
        static const size_t NeuralNetworkRecurrentConnectionDepth = NeuralNetworkRecurrentLayerType::RecurrentLayerRecurrentConnectionDepth;
        static const size_t NeuralNetworkBatchSize = BatchSize;
        static const bool NeuralNetworkHasRecurrentLayer = HasRecurrentLayer;
        static const bool NeuralNetworkIsTrainable = IsTrainable;
        static const outputLayerConfiguration_e NeuralNetworkOutputLayerConfiguration = OutputLayerConfiguration;

        NeuralNetwork()
        {
            size_t bufferIndex;

            this->mInputLayer.initializeNeurons();

            this->mInnerHiddenLayerChain.initializeNeurons();

            this->mLastHiddenLayer.initializeNeurons();

            this->mTrainingPolicy.initialize();

            if(IsTrainable)
            {
                this->initializeWeights();
            }

            for(size_t learnedValue = 0;learnedValue < NumberOfOutputLayerNeurons;++learnedValue)
            {
                bufferIndex = learnedValue * sizeof(ValueType);
                new (&this->mLearnedValuesBuffer[bufferIndex]) ValueType();
            }
        }

        void initializeWeights()
        {
            this->mInputLayer.initializeWeights();

            this->mInnerHiddenLayerChain.initializeWeights();

            this->mLastHiddenLayer.initializeWeights();

            this->mOutputLayer.initializeWeights();

            this->mRecurrentLayer.initializeWeights();

            // Last, so a single-hidden-layer network (empty chain) draws the
            // same random weights as before the inner layers were initialized.
            this->mInnerRecurrentLayerChain.initializeWeights();
        }

        ValueType calculateError(ValueType const* const targetValues)
        {
            ValueType* pLearnedValues = reinterpret_cast<ValueType*>(&this->mLearnedValuesBuffer[0]);

            getLearnedValues(pLearnedValues);

            return TransferFunctionsPolicy::calculateError(targetValues, pLearnedValues);
        }

        void feedForward(ValueType const* const values)
        {
            this->mInputLayer.feedForward(values);

            ChainFeedForwardDispatcher<HasRecurrentLayer>::template feedForward<InnerHiddenLayerChainType, InnerRecurrentLayerChainType>(this->mInputLayer, this->mInnerHiddenLayerChain, this->mInnerRecurrentLayerChain, this->mLastHiddenLayer, this->mRecurrentLayer);

            this->mOutputLayer.feedForward(this->mLastHiddenLayer);
        }

        ValueType getAccelerationRate() const
        {
            return this->mTrainingPolicy.getAccelerationRate();
        }

        ValueType getLearningRate() const
        {
            return this->mTrainingPolicy.getLearningRate();
        }

        ValueType getMomentumRate() const
        {
            return this->mTrainingPolicy.getMomentumRate();
        }

        NeuralNetworkRecurrentLayerType& getRecurrentLayer()
        {
            return this->mRecurrentLayer;
        }

        const NeuralNetworkRecurrentLayerType& getRecurrentLayer() const
        {
            return this->mRecurrentLayer;
        }

        // Recurrent layers of the inner hidden layers of a recurrent stack,
        // one per inner layer (empty for a single hidden layer).
        InnerRecurrentLayerChainType& getInnerRecurrentLayerChain()
        {
            return this->mInnerRecurrentLayerChain;
        }

        const InnerRecurrentLayerChainType& getInnerRecurrentLayerChain() const
        {
            return this->mInnerRecurrentLayerChain;
        }

        // Recurrent weight of inner hidden layer hiddenLayer (0 .. NumberOfInnerHiddenLayers-1):
        // h_{t-1} of its neuron into connection (neuron' * gates + gate) of the same layer.
        ValueType getInnerRecurrentLayerWeightForNeuronAndConnection(const size_t hiddenLayer, const size_t neuron, const size_t connection) const
        {
            return ChainHiddenLayerAccessor<InnerRecurrentLayerChainType>::template getWeightForNeuronAndConnection<ValueType>(this->mInnerRecurrentLayerChain, hiddenLayer, neuron, connection);
        }

        void setInnerRecurrentLayerWeightForNeuronAndConnection(const size_t hiddenLayer, const size_t neuron, const size_t connection, const ValueType& weight)
        {
            ChainHiddenLayerAccessor<InnerRecurrentLayerChainType>::template setWeightForNeuronAndConnection<ValueType>(this->mInnerRecurrentLayerChain, hiddenLayer, neuron, connection, weight);
        }

        // Number of neurons in hidden layer index (0 = first); 0 if there is
        // no such layer.
        static constexpr size_t getHiddenLayerSize(const size_t hiddenLayer)
        {
            return HiddenLayerSizeAccessor<HiddenLayersDescriptor>::getSize(hiddenLayer);
        }

        /**
         * Clear the recurrent state of every hidden layer: h_{t-1} (and an LSTM's
         * cell state) of the last and of every inner hidden layer, and the
         * recurrent layers that latch it. Use it between independent
         * sequences; the next feedForward then starts from h = 0. On a
         * feed-forward network it only clears the hidden outputs.
         */
        void resetState()
        {
            this->mInnerHiddenLayerChain.resetState();
            this->mInnerRecurrentLayerChain.resetState();
            this->mLastHiddenLayer.resetState();
            this->mRecurrentLayer.resetState();
        }

        GradientsManagerType& getGradientsManager()
        {
            return this->mGradientsManager;
        }

        // These accessors, from here to setInputLayerWeightForNeuronAndConnection(),
        // return 0 for a weight of a layer, neuron or connection that does not
        // exist, and setting such a weight does nothing.
        ValueType getHiddenLayerBiasNeuronWeightForConnection(const size_t hiddenLayer, const size_t connection) const
        {
            if((NeuralNetworkNumberOfHiddenLayers - 1) == hiddenLayer)
            {
                return LastHiddenLayerType::hasConnection(0, connection) ? this->mLastHiddenLayer.getBiasNeuronWeightForConnection(connection) : ValueType();
            }
            else
            {
                return ChainHiddenLayerAccessor<InnerHiddenLayerChainType>::template getBiasNeuronWeightForConnection<ValueType>(this->mInnerHiddenLayerChain, hiddenLayer, connection);
            }
        }

        ValueType getHiddenLayerWeightForNeuronAndConnection(const size_t hiddenLayer, const size_t neuron, const size_t connection) const
        {
            if((NeuralNetworkNumberOfHiddenLayers - 1) == hiddenLayer)
            {
                return LastHiddenLayerType::hasConnection(neuron, connection) ? this->mLastHiddenLayer.getWeightForNeuronAndConnection(neuron, connection) : ValueType();
            }
            else
            {
                return ChainHiddenLayerAccessor<InnerHiddenLayerChainType>::template getWeightForNeuronAndConnection<ValueType>(this->mInnerHiddenLayerChain, hiddenLayer, neuron, connection);
            }
        }

        InputLayerType& getInputLayer()
        {
            return this->mInputLayer;
        }

        const InputLayerType& getInputLayer() const
        {
            return this->mInputLayer;
        }

        InnerHiddenLayerChainType& getInnerHiddenLayerChain()
        {
            return this->mInnerHiddenLayerChain;
        }

        const InnerHiddenLayerChainType& getInnerHiddenLayerChain() const
        {
            return this->mInnerHiddenLayerChain;
        }

        LastHiddenLayerType& getLastHiddenLayer()
        {
            return this->mLastHiddenLayer;
        }

        const LastHiddenLayerType& getLastHiddenLayer() const
        {
            return this->mLastHiddenLayer;
        }

        void getLearnedValues(ValueType* output) const
        {
            for (size_t outputNeuron = 0; outputNeuron < NumberOfOutputLayerNeurons; ++outputNeuron)
            {
                output[outputNeuron] = mOutputLayer.getOutputValueForNeuron(outputNeuron);
            }
        }

        /**
         * The deltas of the network's inputs, for training a layer in front of
         * it: pass them to that layer's backward(). trainNetwork() forms them
         * from the weights as they were before its update. They are minus the
         * derivative of the sample's loss with respect to each input. With a
         * recurrent network they cover the current time step, as its training
         * does.
         * @param deltas Array with room for one delta per input
         */
        template<bool Trains = IsTrainable>
        void getInputDeltas(ValueType* deltas) const
        {
            static_assert(Trains, "This network was declared with IsTrainable = false: it has no deltas.");

            for (size_t input = 0; input < InputLayerType::NumberOfNeuronsInLayer; ++input)
            {
                deltas[input] = this->mInputLayer.getNodeDeltaForNeuron(input);
            }
        }

        // The output layer's pre-activations (the logits) for the last
        // feedForward(), recomputed from the last hidden layer with the same
        // sum the output layer forms, so they match it bit for bit. Rank these
        // rather than getLearnedValues() to pick a class: an output activation
        // that saturates, such as the fixed-point sigmoid table (flat beyond
        // +/-6), gives every confident output the same value, and an argmax
        // over tied values can only take the first.
        void getOutputPreActivations(ValueType* output) const
        {
            for (size_t outputNeuron = 0; outputNeuron < NumberOfOutputLayerNeurons; ++outputNeuron)
            {
                output[outputNeuron] = this->outputPreActivationForNeuron(outputNeuron);
            }
        }

        // The index of the largest output pre-activation for the last
        // feedForward(); ties go to the lower index.
        size_t getPredictedClass() const
        {
            size_t best = 0;
            ValueType bestValue = this->outputPreActivationForNeuron(0);

            for (size_t outputNeuron = 1; outputNeuron < NumberOfOutputLayerNeurons; ++outputNeuron)
            {
                const ValueType value = this->outputPreActivationForNeuron(outputNeuron);
                if (value > bestValue)
                {
                    best = outputNeuron;
                    bestValue = value;
                }
            }

            return best;
        }

        NeuralNetworkOutputLayerType& getOutputLayer()
        {
            return this->mOutputLayer;
        }

        const NeuralNetworkOutputLayerType& getOutputLayer() const
        {
            return this->mOutputLayer;
        }

        ValueType getInputLayerBiasNeuronWeightForConnection(const size_t connection) const
        {
            return InputLayerType::hasConnection(0, connection) ? this->mInputLayer.getBiasNeuronWeightForConnection(connection) : ValueType();
        }

        ValueType getInputLayerWeightForNeuronAndConnection(const size_t neuron, const size_t connection) const
        {
            return InputLayerType::hasConnection(neuron, connection) ? this->mInputLayer.getWeightForNeuronAndConnection(neuron, connection) : ValueType();
        }

        // Setting a rate or training is refused at compile time for a network
        // with IsTrainable = false, where it would do nothing. These are
        // templates so that such a network can still be instantiated explicitly.
        template<bool Trains = IsTrainable>
        void setAccelerationRate(const ValueType& value)
        {
            static_assert(Trains, "This network was declared with IsTrainable = false: it has no acceleration rate.");
            this->mTrainingPolicy.setAccelerationRate(value);
        }

        template<bool Trains = IsTrainable>
        void setLearningRate(const ValueType& value)
        {
            static_assert(Trains, "This network was declared with IsTrainable = false: it has no learning rate.");
            this->mTrainingPolicy.setLearningRate(value);
        }

        template<bool Trains = IsTrainable>
        void setMomentumRate(const ValueType& value)
        {
            static_assert(Trains, "This network was declared with IsTrainable = false: it has no momentum rate.");
            this->mTrainingPolicy.setMomentumRate(value);
        }

        void setHiddenLayerBiasNeuronWeightForConnection(const size_t hiddenLayer, const size_t connection, const ValueType& weight)
        {
            if((NeuralNetworkNumberOfHiddenLayers - 1) == hiddenLayer)
            {
                if(LastHiddenLayerType::hasConnection(0, connection))
                {
                    this->mLastHiddenLayer.setBiasNeuronWeightForConnection(connection, weight);
                }
            }
            else
            {
                ChainHiddenLayerAccessor<InnerHiddenLayerChainType>::setBiasNeuronWeightForConnection(this->mInnerHiddenLayerChain, hiddenLayer, connection, weight);
            }
        }

        void setHiddenLayerBiasDeltaWeightForConnection(const size_t hiddenLayer, const size_t connection, const ValueType& deltaWeight)
        {
            if((NeuralNetworkNumberOfHiddenLayers - 1) == hiddenLayer)
            {
                if(LastHiddenLayerType::hasConnection(0, connection))
                {
                    this->mLastHiddenLayer.setBiasNeuronDeltaWeightForConnection(connection, deltaWeight);
                }
            }
            else
            {
                ChainHiddenLayerAccessor<InnerHiddenLayerChainType>::setBiasNeuronDeltaWeightForConnection(this->mInnerHiddenLayerChain, hiddenLayer, connection, deltaWeight);
            }
        }

        void setHiddenLayerDeltaWeightForNeuronAndConnection(const size_t hiddenLayer, const size_t neuron, const size_t connection, const ValueType& deltaWeight)
        {
            if((NeuralNetworkNumberOfHiddenLayers - 1) == hiddenLayer)
            {
                if(LastHiddenLayerType::hasConnection(neuron, connection))
                {
                    this->mLastHiddenLayer.setDeltaWeightForNeuronAndConnection(neuron, connection, deltaWeight);
                }
            }
            else
            {
                ChainHiddenLayerAccessor<InnerHiddenLayerChainType>::setDeltaWeightForNeuronAndConnection(this->mInnerHiddenLayerChain, hiddenLayer, neuron, connection, deltaWeight);
            }
        }

        void setHiddenLayerWeightForNeuronAndConnection(const size_t hiddenLayer, const size_t neuron, const size_t connection, const ValueType& weight)
        {
            if((NeuralNetworkNumberOfHiddenLayers - 1) == hiddenLayer)
            {
                if(LastHiddenLayerType::hasConnection(neuron, connection))
                {
                    this->mLastHiddenLayer.setWeightForNeuronAndConnection(neuron, connection, weight);
                }
            }
            else
            {
                ChainHiddenLayerAccessor<InnerHiddenLayerChainType>::setWeightForNeuronAndConnection(this->mInnerHiddenLayerChain, hiddenLayer, neuron, connection, weight);
            }
        }

        void setInputLayerBiasWeightForConnection(const size_t connection, const ValueType& weight)
        {
            if(InputLayerType::hasConnection(0, connection))
            {
                this->mInputLayer.setBiasNeuronWeightForConnection(connection, weight);
            }
        }

        void setInputLayerBiasDeltaWeightForConnection(const size_t connection, const ValueType& deltaWeight)
        {
            if(InputLayerType::hasConnection(0, connection))
            {
                this->mInputLayer.setBiasNeuronDeltaWeightForConnection(connection, deltaWeight);
            }
        }

        void setInputLayerDeltaWeightForNeuronAndConnection(const size_t neuron, const size_t connection, const ValueType& deltaWeight)
        {
            if(InputLayerType::hasConnection(neuron, connection))
            {
                this->mInputLayer.setDeltaWeightForNeuronAndConnection(neuron, connection, deltaWeight);
            }
        }

        void setInputLayerWeightForNeuronAndConnection(const size_t neuron, const size_t connection, const ValueType& weight)
        {
            if(InputLayerType::hasConnection(neuron, connection))
            {
                this->mInputLayer.setWeightForNeuronAndConnection(neuron, connection, weight);
            }
        }

        /**
         * Copy every trainable weight of another network of the same type:
         * input, inner hidden and last hidden layer weights with their bias
         * weights (every gate connection of an LSTM/GRU layer), and every
         * recurrent layer's weights. Learning-rate state, momentum and
         * optimizer moments are not copied.
         */
        template<bool OtherIsTrainable, size_t OtherBatchSize>
        void setWeights(const NeuralNetwork<ValueType,
                                            NumberOfInputs,
                                            HiddenLayersDescriptor,
                                            NumberOfOutputs,
                                            TransferFunctionsPolicy,
                                            OtherIsTrainable,
                                            OtherBatchSize,
                                            HasRecurrentLayer,
                                            HiddenLayerConfig,
                                            RecurrentConnectionDepth,
                                            OutputLayerConfiguration>& other)
        {
            this->mInputLayer.copyWeightsFrom(other.mInputLayer);

            this->mInnerHiddenLayerChain.copyWeightsFrom(other.mInnerHiddenLayerChain);

            this->mLastHiddenLayer.copyWeightsFrom(other.mLastHiddenLayer);

            this->mRecurrentLayer.copyWeightsFrom(other.mRecurrentLayer);

            this->mInnerRecurrentLayerChain.copyWeightsFrom(other.mInnerRecurrentLayerChain);
        }

        template<bool Trains = IsTrainable>
        void trainNetwork(ValueType const* const targetValues)
        {
            static_assert(Trains, "This network was declared with IsTrainable = false: it cannot be trained.");
            this->mTrainingPolicy.trainNetwork(*this, targetValues);
        }

    protected:
        // setWeights() reads the layers of a network that differs in
        // trainability or batch size, which is another type.
        template<typename, size_t, typename, size_t, typename, bool, size_t, bool, hiddenLayerConfiguration_e, size_t, outputLayerConfiguration_e>
        friend class NeuralNetwork;

        void feedForwardInputLayer(ValueType const* const values)
        {
            this->mInputLayer.feedForward(values);
        }

        void feedForwardOutputLayer()
        {
            this->mOutputLayer.feedForward(this->mLastHiddenLayer);
        }

        // Mirrors the sum in OutputLayer::feedForward and
        // ClassifierOutputLayer::feedForward.
        ValueType outputPreActivationForNeuron(const size_t outputNeuron) const
        {
            return this->mLastHiddenLayer.getWeightedSumWithBiasForOutgoingConnection(outputNeuron).value();
        }

    protected:
        InputLayerType mInputLayer;
        InnerHiddenLayerChainType mInnerHiddenLayerChain;
        InnerRecurrentLayerChainType mInnerRecurrentLayerChain;
        LastHiddenLayerType mLastHiddenLayer;
        NeuralNetworkOutputLayerType mOutputLayer;
        NeuralNetworkRecurrentLayerType mRecurrentLayer;
        TrainingPolicyType mTrainingPolicy;
        GradientsManagerType mGradientsManager;
    private:
        alignas(ValueType) unsigned char mLearnedValuesBuffer[NumberOfOutputLayerNeurons * sizeof(ValueType)];

        NeuralNetwork(const NeuralNetwork&) = delete; // non-copyable
        NeuralNetwork& operator=(const NeuralNetwork&) = delete; // non-assignable

        static_assert(NumberOfInputs > 0, "Invalid number of inputs.");
        static_assert(HiddenLayersDescriptor::Count > 0, "Must have at least one hidden layer.");
        static_assert(NumberOfOutputs > 0, "Invalid number of outputs.");
        static_assert(NumberOfOutputLayerNeurons == TransferFunctionsPolicy::NumberOfTransferFunctionsOutputNeurons, "TransferFunctionPolicy NumberOfOutputNeurons is incorrect.");
        static_assert(!HasRecurrentLayer || (RecurrentConnectionDepth == 1),
                      "RecurrentConnectionDepth must be 1: a recurrent layer holds only h_{t-1}, one step back. Deeper histories are not implemented.");
    };

    /**
     * Recurrent Neural Network
     *
     * Equivalent of RecurrentMultilayerPerceptron for the NeuralNetwork class.
     * Supports heterogeneous hidden layers via HiddenLayers<S0, S1, ...>.
     */
    template<
            typename ValueType,
            size_t NumberOfInputs,
            typename HiddenLayersDescriptor,
            size_t NumberOfOutputs,
            typename TransferFunctionsPolicy,
            bool IsTrainable = true,
            size_t BatchSize = 1,
            size_t RecurrentConnectionDepth = 1,
            outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
            >
    class RecurrentNeuralNetwork : public NeuralNetwork< ValueType,
                                                          NumberOfInputs,
                                                          HiddenLayersDescriptor,
                                                          NumberOfOutputs,
                                                          TransferFunctionsPolicy,
                                                          IsTrainable,
                                                          BatchSize,
                                                          true,
                                                          RecurrentHiddenLayerConfig,
                                                          RecurrentConnectionDepth,
                                                          OutputLayerConfiguration>
    {
    public:
        typedef NeuralNetwork<  ValueType,
                                NumberOfInputs,
                                HiddenLayersDescriptor,
                                NumberOfOutputs,
                                TransferFunctionsPolicy,
                                IsTrainable,
                                BatchSize,
                                true,
                                RecurrentHiddenLayerConfig,
                                RecurrentConnectionDepth,
                                OutputLayerConfiguration> BaseType;

        // resetState() (from NeuralNetwork) clears h_{t-1} of every hidden layer.

    private:
        static_assert(RecurrentConnectionDepth > 0, "Invalid recurrent connection depth.");
    };

    /**
     * Elman Neural Network
     *
     * Equivalent of ElmanNetwork for the NeuralNetwork class.
     * Single hidden layer with recurrent connection depth of 1.
     */
    template<
            typename ValueType,
            size_t NumberOfInputs,
            size_t NumberOfNeuronsInHiddenLayer,
            size_t NumberOfOutputs,
            typename TransferFunctionsPolicy,
            bool IsTrainable = true,
            size_t BatchSize = 1,
            outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
            >
    class ElmanNeuralNetwork : public RecurrentNeuralNetwork< ValueType,
                                                               NumberOfInputs,
                                                               HiddenLayers<NumberOfNeuronsInHiddenLayer>,
                                                               NumberOfOutputs,
                                                               TransferFunctionsPolicy,
                                                               IsTrainable,
                                                               BatchSize,
                                                               1,
                                                               OutputLayerConfiguration>
    {
    };

    // =========================================================================
    // Backward-compatible aliases
    //
    // MultilayerPerceptron, RecurrentMultilayerPerceptron, and ElmanNetwork
    // are now aliases for the NeuralNetwork family with uniform hidden layers.
    // =========================================================================

    /**
     * MultilayerPerceptron — backward-compatible alias for NeuralNetwork
     * with uniform hidden layers (all hidden layers have the same width).
     */
    template<
            typename ValueType,
            size_t NumberOfInputs,
            size_t NumberOfHiddenLayers,
            size_t NumberOfNeuronsInHiddenLayers,
            size_t NumberOfOutputs,
            typename TransferFunctionsPolicy,
            bool IsTrainable = true,
            size_t BatchSize = 1,
            bool HasRecurrentLayer = false,
            hiddenLayerConfiguration_e HiddenLayerConfig = NonRecurrentHiddenLayerConfig,
            size_t RecurrentConnectionDepth = 0,
            outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
            >
    using MultilayerPerceptron = NeuralNetwork<
            ValueType,
            NumberOfInputs,
            typename UniformHiddenLayersAlias<NumberOfHiddenLayers, NumberOfNeuronsInHiddenLayers>::type,
            NumberOfOutputs,
            TransferFunctionsPolicy,
            IsTrainable,
            BatchSize,
            HasRecurrentLayer,
            HiddenLayerConfig,
            RecurrentConnectionDepth,
            OutputLayerConfiguration>;

    /**
     * RecurrentMultilayerPerceptron — backward-compatible alias for RecurrentNeuralNetwork
     * with uniform hidden layers.
     */
    template<
            typename ValueType,
            size_t NumberOfInputs,
            size_t NumberOfHiddenLayers,
            size_t NumberOfNeuronsInHiddenLayers,
            size_t NumberOfOutputs,
            typename TransferFunctionsPolicy,
            bool IsTrainable = true,
            size_t BatchSize = 1,
            bool HasRecurrentLayer = true,
            hiddenLayerConfiguration_e HiddenLayerConfig = RecurrentHiddenLayerConfig,
            size_t RecurrentConnectionDepth = 1,
            outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
            >
    using RecurrentMultilayerPerceptron = RecurrentNeuralNetwork<
            ValueType,
            NumberOfInputs,
            typename UniformHiddenLayersAlias<NumberOfHiddenLayers, NumberOfNeuronsInHiddenLayers>::type,
            NumberOfOutputs,
            TransferFunctionsPolicy,
            IsTrainable,
            BatchSize,
            RecurrentConnectionDepth,
            OutputLayerConfiguration>;

    /**
     * ElmanNetwork — backward-compatible alias for ElmanNeuralNetwork.
     */
    template<
            typename ValueType,
            size_t NumberOfInputs,
            size_t NumberOfNeuronsInHiddenLayers,
            size_t NumberOfOutputs,
            typename TransferFunctionsPolicy,
            bool IsTrainable = true,
            size_t BatchSize = 1,
            outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
            >
    using ElmanNetwork = ElmanNeuralNetwork<
            ValueType,
            NumberOfInputs,
            NumberOfNeuronsInHiddenLayers,
            NumberOfOutputs,
            TransferFunctionsPolicy,
            IsTrainable,
            BatchSize,
            OutputLayerConfiguration>;

    /**
     * LSTM Neural Network
     *
     * Recurrent neural network with LSTM hidden layer.
     * Supports heterogeneous hidden layers via HiddenLayers<S0, S1, ...>.
     */
    template<
            typename ValueType,
            size_t NumberOfInputs,
            typename HiddenLayersDescriptor,
            size_t NumberOfOutputs,
            typename TransferFunctionsPolicy,
            bool IsTrainable = true,
            size_t BatchSize = 1,
            size_t RecurrentConnectionDepth = 1,
            outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
            >
    class LstmNeuralNetwork : public NeuralNetwork< ValueType,
                                                      NumberOfInputs,
                                                      HiddenLayersDescriptor,
                                                      NumberOfOutputs,
                                                      TransferFunctionsPolicy,
                                                      IsTrainable,
                                                      BatchSize,
                                                      true,
                                                      LSTMHiddenLayerConfig,
                                                      RecurrentConnectionDepth,
                                                      OutputLayerConfiguration>
    {
    public:
        typedef NeuralNetwork<  ValueType,
                                NumberOfInputs,
                                HiddenLayersDescriptor,
                                NumberOfOutputs,
                                TransferFunctionsPolicy,
                                IsTrainable,
                                BatchSize,
                                true,
                                LSTMHiddenLayerConfig,
                                RecurrentConnectionDepth,
                                OutputLayerConfiguration> BaseType;
        typedef typename BaseType::LastHiddenLayerNeuronType LastHiddenLayerNeuronType;

        // resetState() (from NeuralNetwork) clears h_{t-1} and the cell state
        // of every hidden layer.

    private:
        static_assert(RecurrentConnectionDepth > 0, "Invalid recurrent connection depth.");
    };

    /**
     * GRU Neural Network
     *
     * Recurrent neural network with GRU hidden layer.
     * Uses 3 gates (update, reset, candidate) instead of LSTM's 4,
     * resulting in ~25% less memory and compute per hidden neuron.
     * Supports heterogeneous hidden layers via HiddenLayers<S0, S1, ...>.
     */
    template<
            typename ValueType,
            size_t NumberOfInputs,
            typename HiddenLayersDescriptor,
            size_t NumberOfOutputs,
            typename TransferFunctionsPolicy,
            bool IsTrainable = true,
            size_t BatchSize = 1,
            size_t RecurrentConnectionDepth = 1,
            outputLayerConfiguration_e OutputLayerConfiguration = FeedForwardOutputLayerConfiguration
            >
    class GruNeuralNetwork : public NeuralNetwork< ValueType,
                                                     NumberOfInputs,
                                                     HiddenLayersDescriptor,
                                                     NumberOfOutputs,
                                                     TransferFunctionsPolicy,
                                                     IsTrainable,
                                                     BatchSize,
                                                     true,
                                                     GRUHiddenLayerConfig,
                                                     RecurrentConnectionDepth,
                                                     OutputLayerConfiguration>
    {
    public:
        typedef NeuralNetwork<  ValueType,
                                NumberOfInputs,
                                HiddenLayersDescriptor,
                                NumberOfOutputs,
                                TransferFunctionsPolicy,
                                IsTrainable,
                                BatchSize,
                                true,
                                GRUHiddenLayerConfig,
                                RecurrentConnectionDepth,
                                OutputLayerConfiguration> BaseType;
        typedef typename BaseType::LastHiddenLayerNeuronType LastHiddenLayerNeuronType;

        // resetState() (from NeuralNetwork) clears h_{t-1} and the cell state
        // of every hidden layer.

    private:
        static_assert(RecurrentConnectionDepth > 0, "Invalid recurrent connection depth.");
    };
}
