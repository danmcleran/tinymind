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

// Weights from an array (NetworkPropertiesFileManager::setNetworkWeights): an
// array of another length, or of a type that does not say what its elements
// mean, must be refused. WEIGHTS_BAD selects the mistake;
// weights_static_regressions in the Makefile next to this file compiles each.

#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "neuralnet.hpp"
#include "nnproperties.hpp"
#include "random.hpp"

#ifndef WEIGHTS_BAD
#define WEIGHTS_BAD 0
#endif

typedef tinymind::QValue<8, 8, true> Q8_8;
typedef tinymind::FixedPointTransferFunctions<Q8_8, tinymind::UniformRandomWeights<Q8_8>, tinymind::ReluActivationPolicy<Q8_8>,
                                              tinymind::ReluActivationPolicy<Q8_8> > Functions;
typedef tinymind::MultilayerPerceptron<Q8_8, 2, 1, 2, 1, Functions, false> Net;
typedef tinymind::NetworkPropertiesFileManager<Net> Weights;
static_assert(Weights::NumberOfWeights == 9u, "2 x 2 + 2 + 2 + 1");

void load(Net& net)
{
#if WEIGHTS_BAD == 0
    static const int16_t weights[9] = {};
#elif WEIGHTS_BAD == 1
    static const int16_t weights[8] = {};
#elif WEIGHTS_BAD == 2
    static const int16_t weights[10] = {};
#elif WEIGHTS_BAD == 3
    static const uint64_t weights[9] = {};
#endif
#if WEIGHTS_BAD < 4
    Weights::setNetworkWeights(net, weights);
#else
    (void)net;
#endif
}

#if WEIGHTS_BAD == 4
double realFromRaw(const int16_t raw)
{
    return tinymind::detail::ArrayWeight<int16_t, double, false, false>::of(raw);
}
#endif
