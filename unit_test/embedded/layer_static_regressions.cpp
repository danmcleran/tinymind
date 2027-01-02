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

// A standalone layer or a network declared with IsTrainable = false cannot
// train, so a call that needs gradients, or that sets a rate, must be refused. LAYER_BAD selects the call;
// layer_static_regressions in the Makefile next to this file compiles each.

#include "qformat.hpp"
#include "neuralnet.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "random.hpp"
#include "kan.hpp"
#include "kanTransferFunctions.hpp"
#include "conv1d.hpp"
#include "conv2d.hpp"
#include "depthwiseconv2d.hpp"
#include "pointwiseconv2d.hpp"
#include "selfattention1d.hpp"

#ifndef LAYER_BAD
#define LAYER_BAD 0
#endif

typedef tinymind::QValue<8, 8, true> Q8_8;
static const bool Trains = (LAYER_BAD == 0);

tinymind::Conv1D<Q8_8, 8, 3, 1, 2, Trains> gConv1;
tinymind::Conv2D<Q8_8, 4, 4, 1, 3, 3, 1, 1, 2, Trains> gConv2;
tinymind::DepthwiseConv2D<Q8_8, 4, 4, 2, 3, 3, 1, 1, Trains> gDepthwise;
tinymind::PointwiseConv2D<Q8_8, 2, 2, 3, 2, Trains> gPointwise;
tinymind::SelfAttention1D<Q8_8, 4, 3, 2, Trains> gAttention;

typedef tinymind::FixedPointTransferFunctions<Q8_8, tinymind::UniformRandomWeights<Q8_8>, tinymind::ReluActivationPolicy<Q8_8>,
                                              tinymind::ReluActivationPolicy<Q8_8> > Functions;
tinymind::NeuralNetwork<Q8_8, 2, tinymind::HiddenLayers<3>, 1, Functions, Trains> gNetwork;
tinymind::KolmogorovArnoldNetwork<Q8_8, 2, 1, 3, 1, tinymind::KanTransferFunctions<Q8_8, tinymind::UniformRandomWeights<Q8_8>, 1>,
                                  Trains, 1, 5, 1> gKan;

void train(const Q8_8* const deltas, const Q8_8* const input, const Q8_8& rate)
{
#if (LAYER_BAD == 0) || (LAYER_BAD == 1)
    gConv1.computeGradients(deltas, input);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 2)
    gConv1.updateWeights(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 3)
    gConv2.computeGradients(deltas, input);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 4)
    gConv2.updateWeights(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 5)
    gDepthwise.computeGradients(deltas, input);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 6)
    gDepthwise.updateWeights(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 7)
    gPointwise.computeGradients(deltas, input);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 8)
    gPointwise.updateWeights(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 9)
    gAttention.computeGradients(deltas);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 10)
    gAttention.updateWeights(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 11)
    gNetwork.trainNetwork(deltas);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 12)
    gNetwork.setLearningRate(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 13)
    gNetwork.setMomentumRate(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 14)
    gNetwork.setAccelerationRate(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 15)
    Q8_8 inputDeltas[2];
    gNetwork.getInputDeltas(inputDeltas);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 16)
    gKan.trainNetwork(deltas);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 17)
    gKan.setLearningRate(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 18)
    gKan.setMomentumRate(rate);
#endif
#if (LAYER_BAD == 0) || (LAYER_BAD == 19)
    gKan.setAccelerationRate(rate);
#endif
    (void)deltas;
    (void)input;
    (void)rate;
}
