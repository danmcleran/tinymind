/**
* Copyright (c) 2027 Dan McLeran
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

// A complete network in one object file, for measuring how much memory it takes:
// `make size` compiles this file twice, with and without training, and prints
// both. Nothing runs it. Unlike output/xornet.o, which holds the network and its
// constructor only, it contains every function that a program calls.

#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "neuralnet.hpp"
#include "random.hpp"

#ifndef XOR_IS_TRAINABLE
#define XOR_IS_TRAINABLE true
#endif

typedef tinymind::QValue<16, 16, true> ValueType;
typedef tinymind::FixedPointTransferFunctions<
    ValueType,
    tinymind::UniformRandomWeights<ValueType>,
    tinymind::TanhActivationPolicy<ValueType>,
    tinymind::SigmoidActivationPolicy<ValueType> > TransferFunctionsType;
typedef tinymind::MultilayerPerceptron<ValueType, 2, 1, 4, 1, TransferFunctionsType, XOR_IS_TRAINABLE> NeuralNetworkType;

static NeuralNetworkType network;

void xorPredict(ValueType const* const inputs, ValueType* const outputs)
{
    network.feedForward(inputs);
    network.getLearnedValues(outputs);
}

template<bool IsTrainable>
struct XorTrainer
{
    static void train(ValueType const* const targets)
    {
        network.trainNetwork(targets);
    }
};

template<>
struct XorTrainer<false>
{
    static void train(ValueType const* const)
    {
    }
};

void xorTrain(ValueType const* const targets)
{
    XorTrainer<XOR_IS_TRAINABLE>::train(targets);
}
