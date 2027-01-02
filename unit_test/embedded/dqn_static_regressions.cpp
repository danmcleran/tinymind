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

// What DeepQLearner (cpp/deepqlearn.hpp) cannot work with must not compile.
// DQN_BAD selects the mistake; dqn_static_regressions in the Makefile next to
// this file compiles each.

#include "qformat.hpp"
#include "deepqlearn.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "random.hpp"

#ifndef DQN_BAD
#define DQN_BAD 0
#endif

typedef tinymind::QValue<16, 16, true> Q16;

static const size_t Actions = (DQN_BAD == 4) ? 1 : 2;

typedef tinymind::FixedPointTransferFunctions<Q16, tinymind::UniformRandomWeights<Q16>, tinymind::ReluActivationPolicy<Q16>,
                                              tinymind::LinearActivationPolicy<Q16>, Actions> Functions;

#if DQN_BAD == 2
typedef tinymind::RecurrentNeuralNetwork<Q16, 3, tinymind::HiddenLayers<4>, Actions, Functions> Network;
#elif DQN_BAD == 3
typedef tinymind::FixedPointTransferFunctions<Q16, tinymind::UniformRandomWeights<Q16>, tinymind::ReluActivationPolicy<Q16>,
                                              tinymind::SoftmaxActivationPolicy<Q16>, Actions> SoftmaxFunctions;
typedef tinymind::NeuralNetwork<Q16, 3, tinymind::HiddenLayers<4>, Actions, SoftmaxFunctions, true, 1, false,
                                tinymind::NonRecurrentHiddenLayerConfig, 0, tinymind::ClassifierOutputLayerConfiguration> Network;
#else
typedef tinymind::NeuralNetwork<Q16, 3, tinymind::HiddenLayers<4>, Actions, Functions, (DQN_BAD != 1)> Network;
#endif

typedef tinymind::DeepQLearner<Network, (DQN_BAD == 5) ? 0 : 20, (DQN_BAD == 6) ? 0 : 10> LearnerType;

LearnerType gLearner(tinymind::Constants<Q16>::zero(), 10u);

size_t step(const Q16* const observation, const Q16* const nextObservation)
{
    const size_t action = gLearner.selectAction(observation);

    gLearner.remember(observation, action, tinymind::Constants<Q16>::one(), nextObservation, false);
    gLearner.train();

    return action;
}
