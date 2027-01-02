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

// Instantiates each class template with one typical set of arguments, every
// member included, in a file that has only that class's header (and the
// transfer functions a network needs).
//
// header-selfcheck compiles this file once per section below. Its other pass
// includes each header alone, which finds a missing include that a declaration
// needs, but the body of a template is only checked when something uses it:
// qlearn.hpp and neuralnet.hpp needed <new> that way, and a member function of
// NeuralNetwork could not be compiled at all. A new class template gets a
// section.
//
// Left out: TopKMixtureOfExperts for a QValue, which it does not support, and
// networks with IsTrainable = false, whose neurons have no training members
// for the layers' training functions to call.

// No standard header here: it would hide one that a library header lacks.

#if defined(INSTANTIATE_CONV1D)
#include "conv1d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::Conv1D<Q16, 16, 3, 1, 2>;
template class tinymind::Conv1D<double, 16, 3, 1, 2>;

#elif defined(INSTANTIATE_CONV2D)
#include "conv2d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::Conv2D<Q16, 6, 6, 2, 3, 3, 1, 1, 2>;
template class tinymind::Conv2D<double, 6, 6, 2, 3, 3, 1, 1, 2>;

#elif defined(INSTANTIATE_DEPTHWISECONV2D)
#include "depthwiseconv2d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::DepthwiseConv2D<Q16, 6, 6, 2, 3, 3>;
template class tinymind::DepthwiseConv2D<double, 6, 6, 2, 3, 3>;

#elif defined(INSTANTIATE_POINTWISECONV2D)
#include "pointwiseconv2d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::PointwiseConv2D<Q16, 6, 6, 2, 3>;
template class tinymind::PointwiseConv2D<double, 6, 6, 2, 3>;

#elif defined(INSTANTIATE_POOL1D)
#include "pool1d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::MaxPool1D<Q16, 16, 2, 2, 3>;
template class tinymind::AvgPool1D<Q16, 16, 2, 2, 3>;
template class tinymind::MaxPool1D<double, 16, 2, 2, 3>;
template class tinymind::AvgPool1D<double, 16, 2, 2, 3>;

#elif defined(INSTANTIATE_POOL2D)
#include "pool2d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::MaxPool2D<Q16, 6, 6, 2, 2, 2>;
template class tinymind::AvgPool2D<Q16, 6, 6, 2, 2, 2>;
template class tinymind::GlobalAvgPool2D<Q16, 6, 6, 2>;
template class tinymind::MaxPool2D<double, 6, 6, 2, 2, 2>;
template class tinymind::AvgPool2D<double, 6, 6, 2, 2, 2>;
template class tinymind::GlobalAvgPool2D<double, 6, 6, 2>;

#elif defined(INSTANTIATE_BATCHNORM)
#include "batchnorm.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::BatchNorm1D<Q16, 4, 10, 1, 8>;
template class tinymind::BatchNorm1D<double, 4, 10, 1, 8>;

#elif defined(INSTANTIATE_DROPOUT)
#include "dropout.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::Dropout<Q16, 8, 50>;
template class tinymind::Dropout<double, 8, 50>;

#elif defined(INSTANTIATE_SELFATTENTION1D)
#include "selfattention1d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::SelfAttention1D<Q16, 8, 4, 4>;
template class tinymind::SelfAttention1D<double, 8, 4, 4>;

#elif defined(INSTANTIATE_FFT1D)
#include "fft1d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::FFT1D<Q16, 16>;
template class tinymind::FFT1D<double, 16>;

#elif defined(INSTANTIATE_BINARYLAYER)
#include "binarylayer.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::BinaryDense<Q16, 64, 8>;
template class tinymind::BinaryDense<double, 64, 8>;

#elif defined(INSTANTIATE_TERNARYLAYER)
#include "ternarylayer.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::TernaryDense<Q16, 64, 8, 50>;
template class tinymind::TernaryDense<double, 64, 8, 50>;

#elif defined(INSTANTIATE_UPSAMPLE1D)
#include "upsample1d.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::UpsampleNearest1D<Q16, 8, 2, 2>;
template class tinymind::UpsampleLinear1D<Q16, 8, 2, 2>;
template class tinymind::UpsampleNearest1D<double, 8, 2, 2>;
template class tinymind::UpsampleLinear1D<double, 8, 2, 2>;

#elif defined(INSTANTIATE_DENSEHEAD)
#include "densehead.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::DenseHead<Q16, 8, 3>;
template class tinymind::DenseHead<double, 8, 3>;

#elif defined(INSTANTIATE_PROTOTYPEHEAD)
#include "prototypehead.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::PrototypeHead<Q16, 8, 3>;
template class tinymind::PrototypeHead<double, 8, 3>;

#elif defined(INSTANTIATE_MOE)
#include "moe.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::MixtureOfExperts<Q16, 4, 2, 3>;
template class tinymind::MixtureOfExperts<double, 4, 2, 3>;
template class tinymind::TopKMixtureOfExperts<double, 4, 2, 3, 2>;

#elif defined(INSTANTIATE_EARLYSTOPPING)
#include "earlyStopping.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template struct tinymind::EarlyStopping<Q16, 10>;
template struct tinymind::EarlyStopping<double, 10>;

#elif defined(INSTANTIATE_ANFIS)
#include "anfis.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template class tinymind::Anfis<Q16, 2, 3, 9, tinymind::TriangularMembershipFunction<Q16> >;
template class tinymind::Anfis<double, 2, 3, 9, tinymind::TriangularMembershipFunction<double> >;

#elif defined(INSTANTIATE_NEURALNET)
#include "neuralnet.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "random.hpp"
#include "rmsprop.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

typedef tinymind::TanhActivationPolicy<Q16> Tanh;
typedef tinymind::SigmoidActivationPolicy<Q16> Sigmoid;
typedef tinymind::FixedPointTransferFunctions<Q16, tinymind::UniformRandomWeights<Q16>, Tanh, Sigmoid> Sgd;
typedef tinymind::FixedPointTransferFunctions<Q16, tinymind::UniformRandomWeights<Q16>, Tanh, Sigmoid, 1, tinymind::DefaultNetworkInitializer<Q16>, tinymind::MeanSquaredErrorCalculator<Q16, 1>, tinymind::ZeroToleranceCalculator<Q16>, tinymind::GradientClipByValue<Q16>, tinymind::L2WeightDecay<Q16>, tinymind::StepDecaySchedule<Q16>, tinymind::AdamOptimizer<Q16> > Adam;

template class tinymind::NeuralNetwork<Q16, 2, tinymind::HiddenLayers<3>, 1, Sgd>;
template class tinymind::NeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4, 5>, 1, Sgd, true, 4>;
template class tinymind::NeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4>, 1, Adam>;
template class tinymind::RecurrentNeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4>, 1, Sgd>;
template class tinymind::LstmNeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4>, 1, Sgd>;
template class tinymind::GruNeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4>, 1, Adam>;

// The members that train are templates, which an explicit instantiation of the
// class leaves out.
template<typename Network, typename Value>
void train(Network& network, const Value* const targets, Value* const deltas)
{
    network.setLearningRate(targets[0]);
    network.setMomentumRate(targets[0]);
    network.setAccelerationRate(targets[0]);
    network.trainNetwork(targets);
    network.getInputDeltas(deltas);
}
template void train(tinymind::NeuralNetwork<Q16, 2, tinymind::HiddenLayers<3>, 1, Sgd>&, const Q16*, Q16*);
template void train(tinymind::NeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4>, 1, Adam>&, const Q16*, Q16*);
template void train(tinymind::RecurrentNeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4>, 1, Sgd>&, const Q16*, Q16*);
template void train(tinymind::LstmNeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4>, 1, Sgd>&, const Q16*, Q16*);
template void train(tinymind::GruNeuralNetwork<Q16, 2, tinymind::HiddenLayers<3, 4>, 1, Adam>&, const Q16*, Q16*);

#elif defined(INSTANTIATE_NEURALNET_DOUBLE)
#include "neuralnet.hpp"
#include "floatingPointTransferFunctions.hpp"
#include "random.hpp"

typedef tinymind::FloatingPointTransferFunctions<double, tinymind::UniformRandomWeights, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy> Sgd;
typedef tinymind::FloatingPointTransferFunctions<float, tinymind::UniformRandomWeights, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy> SgdFloat;

template class tinymind::NeuralNetwork<double, 2, tinymind::HiddenLayers<3, 4>, 1, Sgd>;
template class tinymind::NeuralNetwork<float, 2, tinymind::HiddenLayers<3>, 1, SgdFloat>;
template class tinymind::LstmNeuralNetwork<double, 2, tinymind::HiddenLayers<3, 4>, 1, Sgd>;
template class tinymind::GruNeuralNetwork<float, 2, tinymind::HiddenLayers<3>, 1, SgdFloat>;

// The members that train are templates, which an explicit instantiation of the
// class leaves out.
template<typename Network, typename Value>
void train(Network& network, const Value* const targets, Value* const deltas)
{
    network.setLearningRate(targets[0]);
    network.setMomentumRate(targets[0]);
    network.setAccelerationRate(targets[0]);
    network.trainNetwork(targets);
    network.getInputDeltas(deltas);
}
template void train(tinymind::NeuralNetwork<double, 2, tinymind::HiddenLayers<3, 4>, 1, Sgd>&, const double*, double*);
template void train(tinymind::NeuralNetwork<float, 2, tinymind::HiddenLayers<3>, 1, SgdFloat>&, const float*, float*);
template void train(tinymind::LstmNeuralNetwork<double, 2, tinymind::HiddenLayers<3, 4>, 1, Sgd>&, const double*, double*);
template void train(tinymind::GruNeuralNetwork<float, 2, tinymind::HiddenLayers<3>, 1, SgdFloat>&, const float*, float*);

#elif defined(INSTANTIATE_KAN)
#include "kan.hpp"
#include "kanTransferFunctions.hpp"
#include "random.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

typedef tinymind::KanTransferFunctions<Q16, tinymind::UniformRandomWeights<Q16>, 1> KanTF;

template class tinymind::KolmogorovArnoldNetwork<Q16, 2, 1, 5, 1, KanTF, true, 1, 5, 1>;
template class tinymind::KolmogorovArnoldNetwork<Q16, 2, 2, 5, 1, KanTF, false, 1, 5, 3>;

// The members that train are templates, which an explicit instantiation of the
// class leaves out.
template<typename Network, typename Value>
void train(Network& network, const Value* const targets)
{
    network.setLearningRate(targets[0]);
    network.setMomentumRate(targets[0]);
    network.setAccelerationRate(targets[0]);
    network.trainNetwork(targets);
}
template void train(tinymind::KolmogorovArnoldNetwork<Q16, 2, 1, 5, 1, KanTF, true, 1, 5, 1>&, const Q16*);

#elif defined(INSTANTIATE_QLEARN)
#include "qlearn.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;

template<typename ValueType>
struct NoRandomActions
{
    size_t getRandomActionDecisionPoint() const { return 0; }
    void setRandomActionDecisionPoint(const size_t) {}
    size_t randInt(const size_t low, const size_t) { return low; }
};

typedef tinymind::QLearningEnvironment<uint8_t, uint8_t, Q16, 4, 2, NoRandomActions> EnvironmentBase;

struct Environment : public EnvironmentBase
{
    Environment(const Q16& rate, const Q16& discount, const size_t randomPoint) : EnvironmentBase(rate, discount, randomPoint) {}
    size_t getValidActionsForState(const uint8_t, uint8_t* actions) const { actions[0] = 0; actions[1] = 1; return 2; }
    void takeAction(experience_t&) {}
};

template class tinymind::QLearner<Environment>;

#elif defined(INSTANTIATE_DEEPQLEARN)
#include "deepqlearn.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "random.hpp"
#include "qformat.hpp"

typedef tinymind::QValue<16, 16, true> Q16;
typedef tinymind::FixedPointTransferFunctions<Q16, tinymind::UniformRandomWeights<Q16>, tinymind::TanhActivationPolicy<Q16>, tinymind::LinearActivationPolicy<Q16>, 2> Functions;
typedef tinymind::NeuralNetwork<Q16, 3, tinymind::HiddenLayers<4, 5>, 2, Functions> Network;

template class tinymind::DeepQLearner<Network, 20, 10>;

#else
#error "Define INSTANTIATE_<SECTION>."
#endif
