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

// Embedded smoke test.
//
// Drives the (FLOAT, STD, QUANT) build matrix configured by
// unit_test/embedded/Makefile:
//
//   FLOAT=0 STD=0            freestanding       - pure QValue pipeline, no
//                                                  hosted deps.
//   FLOAT=1 STD=0            no-stdlib FPU      - QValue + float forward-pass
//                                                  layers (Conv/Pool/Dropout
//                                                  inference). Verifies float
//                                                  ValueType doesn't drag in
//                                                  <cmath>.
//   FLOAT=0 STD=1            no-FPU hosted      - QValue pipeline, stdlib
//                                                  available.
//   FLOAT=1 STD=1            hosted             - everything.
//   FLOAT=0 STD=0 QUANT=1    quant freestanding - inference-only int8
//                                                  pipeline (parallel Q*
//                                                  layers from cpp/q*.hpp).
//                                                  Catches accidental float
//                                                  or stdlib leaks via the
//                                                  quantization headers.
//
// The QValue pipeline runs at every setting; the float pipeline only
// compiles in when FLOAT=1; the quantized pipeline only compiles in when
// QUANT=1. Calibration helpers (qcalibration.hpp) are intentionally NOT
// included here because they live behind FLOAT && STD; the inference
// path must be exercisable with neither.
//
// The point is regression-guarding: fail loudly if a future change
// reintroduces a hosted-only or FPU-only dependency into a header that
// embedded users rely on.

#include "tinymind_platform.hpp"

#include "qformat.hpp"
#include "dual.hpp"
#include "conv1d.hpp"
#include "pool1d.hpp"
#include "upsample1d.hpp"
#include "conv2d.hpp"
#include "depthwiseconv2d.hpp"
#include "pointwiseconv2d.hpp"
#include "pool2d.hpp"
#include "batchnorm.hpp"
#include "dropout.hpp"
#include "binarylayer.hpp"
#include "ternarylayer.hpp"
#include "selfattention1d.hpp"
#include "anfis.hpp"
#include "fft1d.hpp"
#include "adam.hpp"
#include "rmsprop.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "neuralnet.hpp"
#include "nnproperties.hpp"
#include "random.hpp"
#include "networkStats.hpp"
#include "densehead.hpp"
#include "prototypehead.hpp"

#if TINYMIND_ENABLE_QUANTIZATION
#include "qaffine.hpp"
#include "qbridge.hpp"
#include "qconv2d.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"
#include "qpool2d.hpp"
#include "qdense.hpp"
#include "qactivations.hpp"
#include "qadd.hpp"
#include "qmul.hpp"
#include "qconcat.hpp"
#include "qpad.hpp"
#include "qminmax.hpp"
#include "qprelu.hpp"
#include "qresize.hpp"
#include "qlayout.hpp"
#include "qbatchmatmul.hpp"
#include "qlstmsequence.hpp"
#include "qsvdf.hpp"
#include "qtta.hpp"
#include "qbatchnorm.hpp"
#include "qlayernorm.hpp"
#include "qsoftmax.hpp"
#include "qlstm.hpp"
#include "qgru.hpp"
#include "qcfc.hpp"
#include "qfft1d.hpp"
#include "qmel.hpp"
#include "qfeatures.hpp"
#include "qanomaly.hpp"
#include "qrowband.hpp"
#include "quncertainty.hpp"
#include "qmicrofrontend.hpp"
#include "qfomo.hpp"
#include "qdetection.hpp"
#include "qtrain.hpp"
#include "qint4.hpp"
#include "qpalette.hpp"
#include "qweightblob.hpp"
#include "qconvgeneral.hpp"
#include "qconvtranspose2d.hpp"
#include "qattention1d.hpp"
#include "qattention_softmax.hpp"
#include "qcausalattention1d.hpp"
#include "qcausalattention_softmax.hpp"
#include "qcrossattention.hpp"
#include "qkvcache.hpp"
#include "qssm.hpp"
#include "qtree.hpp"
#include "qanfis.hpp"
#include "qmha.hpp"
#endif

#if TINYMIND_ENABLE_FP16
#include "tinymind_fp16.hpp"
#endif

#if TINYMIND_ENABLE_FLOAT
#include "qbridge.hpp"
#endif

#include <cstddef>
#include <cstdint>

namespace {

// Reads a produced value and reports success unconditionally. This is a
// compile-and-link smoke test: for most layers the point is that the pipeline
// builds and runs at a given gate corner, not that the output equals a
// specific number. Taking the argument by value forces the load, so the
// buffer counts as read and the computation cannot be dropped as dead.
//
// The older idiom for this was a self-comparison of the output element,
// which Clang rejects under -Wtautological-compare (GCC does not diagnose it).
template<typename T>
bool valueIsLive(T)
{
    return true;
}

typedef tinymind::QValue<8, 8, true> Q88;

// 1D pipeline.
typedef tinymind::Conv1D<Q88, 16, 3, 1, 4> Conv1Type;       // 16 -> 14, 4 filters
typedef tinymind::MaxPool1D<Q88, Conv1Type::OutputLength, 2, 2, 4> Pool1Type;
// Decoder-side upsampling: restore the pooled length. Nearest exercises the
// no-arithmetic path (holds at FLOAT=0/STD=0); Linear exercises the QValue
// arithmetic path.
typedef tinymind::UpsampleNearest1D<Q88, Pool1Type::OutputLength, 2, 4> UpNearest1Type;
typedef tinymind::UpsampleLinear1D<Q88, Pool1Type::OutputLength, 2, 4> UpLinear1Type;

// 2D pipeline.
typedef tinymind::Conv2D<Q88, 8, 8, 1, 3, 3, 1, 1, 2> Conv2Type;
typedef tinymind::MaxPool2D<Q88, Conv2Type::OutputHeight, Conv2Type::OutputWidth, 2, 2, 2> Pool2Type;
typedef tinymind::DepthwiseConv2D<Q88, Pool2Type::OutputHeight, Pool2Type::OutputWidth, 2, 3, 3, 1, 1> DwType;
typedef tinymind::PointwiseConv2D<Q88, DwType::OutputHeight, DwType::OutputWidth, 2, 4> PwType;
typedef tinymind::GlobalAvgPool2D<Q88, PwType::OutputHeight, PwType::OutputWidth, 4> GapType;

// Small auxiliary layers.
typedef tinymind::BatchNorm1D<Q88, 4> BnType;
typedef tinymind::Dropout<Q88, 4, 25> DropType;
typedef tinymind::SelfAttention1D<Q88, 4, 4, 4> AttType;

// Takagi-Sugeno ANFIS. Triangular and generalized-bell membership functions
// are arithmetic-only (compare, subtract, multiply, divide), so both must hold
// at FLOAT=0 / STD=0. The Gaussian membership function is deliberately not
// instantiated here: it rides the exp lookup table and therefore needs the
// matching TINYMIND_USE_EXP_<F>_<Fr> build macro, which a freestanding target
// need not define.
typedef tinymind::TriangularMembershipFunction<Q88> AnfisTriangleType;
typedef tinymind::GeneralizedBellMembershipFunction<Q88, 2> AnfisBellType;
typedef tinymind::AnfisFullGridRuleTable<2, 2> AnfisGridType;
typedef tinymind::Anfis<Q88, 2, 2, AnfisGridType::NumberOfRules,
                        AnfisTriangleType, true, 1> AnfisFirstOrderType;
typedef tinymind::Anfis<Q88, 2, 2, AnfisGridType::NumberOfRules,
                        AnfisBellType, false, 2> AnfisZerothOrderType;

Q88 input1d[16];
Q88 conv1Out[Conv1Type::OutputSize];
Q88 pool1Out[Pool1Type::OutputSize];
Q88 upNearest1Out[UpNearest1Type::OutputSize];
Q88 upLinear1Out[UpLinear1Type::OutputSize];

Q88 input2d[8 * 8];
Q88 conv2Out[Conv2Type::OutputSize];
Q88 pool2Out[Pool2Type::OutputSize];
Q88 dwOut[DwType::OutputSize];
Q88 pwOut[PwType::OutputSize];
Q88 gapOut[GapType::OutputSize];

Q88 bnIn[4];
Q88 bnOut[4];
Q88 dropOut[4];
Q88 attOut[AttType::OutputSize];

Conv1Type gConv1;
Pool1Type gPool1;
UpNearest1Type gUpNearest1;
UpLinear1Type gUpLinear1;
Conv2Type gConv2;
Pool2Type gPool2;
DwType    gDw;
PwType    gPw;
GapType   gGap;
BnType    gBn;
DropType  gDrop;
AttType   gAtt;

const Q88 anfisTrianglePremise[AnfisFirstOrderType::NumberOfPremiseParameters] = {
    Q88(-1, 0), Q88(0, 0), Q88(1, 0),   Q88(0, 0), Q88(1, 0), Q88(2, 0),  // input 0
    Q88(-1, 0), Q88(0, 0), Q88(1, 0),   Q88(0, 0), Q88(1, 0), Q88(2, 0)}; // input 1
const Q88 anfisBellPremise[AnfisZerothOrderType::NumberOfPremiseParameters] = {
    Q88(1, 0), Q88(0, 0),   Q88(1, 0), Q88(1, 0),   // input 0: {a, c}
    Q88(1, 0), Q88(0, 0),   Q88(1, 0), Q88(1, 0)};  // input 1: {a, c}
const Q88 anfisFirstOrderConsequent[AnfisFirstOrderType::NumberOfConsequentParameters] = {
    Q88(1, 0), Q88(0, 0), Q88(0, 0),
    Q88(0, 0), Q88(1, 0), Q88(0, 0),
    Q88(0, 0), Q88(0, 0), Q88(5, 0),
    Q88(1, 0), Q88(1, 0), Q88(1, 0)};
const Q88 anfisZerothOrderConsequent[AnfisZerothOrderType::NumberOfConsequentParameters] = {
    Q88(1, 0), Q88(-1, 0),
    Q88(2, 0), Q88(-2, 0),
    Q88(3, 0), Q88(-3, 0),
    Q88(4, 0), Q88(-4, 0)};

uint8_t anfisRuleTable[AnfisGridType::RuleTableSize];
Q88 anfisFirstOrderOut[AnfisFirstOrderType::OutputSize];
Q88 anfisZerothOrderOut[AnfisZerothOrderType::OutputSize];

void clearTo(Q88* p, size_t n, int v)
{
    for (size_t i = 0; i < n; ++i)
    {
        p[i] = Q88(v, 0);
    }
}

// Head-only fine-tuning on a frozen embedding. The squared-error DenseHead and
// both PrototypeHead distances are arithmetic only, so they must train and
// predict at FLOAT=0 / STD=0. (The softmax loss rides the exp lookup table and
// needs TINYMIND_USE_EXP_<I>_<F>, which a freestanding target need not define.)
typedef tinymind::DenseHead<Q88, 4, 3, tinymind::SquaredErrorHeadLoss<Q88> > DenseHeadType;
typedef tinymind::PrototypeHead<Q88, 4, 3> EuclideanHeadType;
typedef tinymind::PrototypeHead<Q88, 4, 3, tinymind::ManhattanDistance<Q88> > ManhattanHeadType;

DenseHeadType gDenseHead;
EuclideanHeadType gEuclideanHead;
ManhattanHeadType gManhattanHead;

bool exerciseHeads()
{
    // Three one-hot embeddings, one per class.
    Q88 embeddings[3][4];
    for (size_t c = 0; c < 3; ++c)
    {
        for (size_t i = 0; i < 4; ++i)
        {
            embeddings[c][i] = Q88((i == c) ? 1 : 0, 0);
        }
    }

    gDenseHead.clear();
    gEuclideanHead.clear();
    gManhattanHead.clear();
    const Q88 learningRate(0, 64); // 0.25
    for (size_t step = 0; step < 60; ++step)
    {
        const size_t c = step % 3;
        gDenseHead.trainClass(embeddings[c], c, learningRate);
    }
    for (size_t c = 0; c < 3; ++c)
    {
        gEuclideanHead.learn(embeddings[c], c);
        gManhattanHead.learn(embeddings[c], c);
    }

    bool ok = true;
    for (size_t c = 0; c < 3; ++c)
    {
        ok = ok && (gDenseHead.predict(embeddings[c]) == c);
        ok = ok && (gEuclideanHead.predict(embeddings[c]) == c);
        ok = ok && (gManhattanHead.predict(embeddings[c]) == c);
    }

    return ok;
}

// Exercise the ANFIS inference path. Builds a full-grid rule table, then runs
// both a first-order (linear) and a zeroth-order (constant) Takagi-Sugeno
// consequent. Neither must touch float or the stdlib.
bool exerciseAnfis()
{
    AnfisGridType::generate(anfisRuleTable);

    AnfisFirstOrderType firstOrder(anfisTrianglePremise, anfisRuleTable, anfisFirstOrderConsequent);
    AnfisZerothOrderType zerothOrder(anfisBellPremise, anfisRuleTable, anfisZerothOrderConsequent);

    Q88 anfisIn[2];
    anfisIn[0] = Q88(0, 1u << 7); // 0.5
    anfisIn[1] = Q88(0, 1u << 7);

    firstOrder.forward(anfisIn, anfisFirstOrderOut);
    zerothOrder.forward(anfisIn, anfisZerothOrderOut);

    // Every triangle grade is 0.5 here, so all four rules fire and the total
    // firing strength is 1. The bell membership functions never reach exactly
    // zero, so that system fires everywhere too.
    return (firstOrder.getTotalFiringStrength() != Q88(0, 0)) &&
           (zerothOrder.getTotalFiringStrength() != Q88(0, 0)) &&
           (firstOrder.getDominantRule() < AnfisGridType::NumberOfRules) &&
           valueIsLive(anfisFirstOrderOut[0]) &&
           valueIsLive(anfisZerothOrderOut[1]);
}

// Exercise the QValue path of nnproperties' generic ValueParser /
// ValueConverter. These are the only specializations available with
// TINYMIND_ENABLE_FLOAT=0 and must remain compilable on embedded.
Q88 exerciseValueConverter()
{
    typedef tinymind::ValueConverter<Q88, Q88> ConverterType;
    return ConverterType::convertToDestinationType(Q88(1, 0));
}

// A network whose weights are a constant array: no file system, no float.
bool exerciseWeightsFromArray()
{
    typedef tinymind::FixedPointTransferFunctions<Q88, tinymind::UniformRandomWeights<Q88>, tinymind::ReluActivationPolicy<Q88>,
                                                  tinymind::LinearActivationPolicy<Q88> > Functions;
    typedef tinymind::MultilayerPerceptron<Q88, 2, 1, 2, 1, Functions, false> Net;
    typedef tinymind::NetworkPropertiesFileManager<Net> Weights;
    static_assert(Weights::NumberOfWeights == 9u, "2 x 2 weights and 2 biases, then 2 weights and a bias");
    // Hidden: a and b. Output: 2 * a - b + 0.5.
    static const int16_t weights[Weights::NumberOfWeights] = {256, 0, 0, 256, 0, 0, 512, -256, 128};
    Net net;
    Weights::setNetworkWeights(net, weights);
    const Q88 inputs[2] = {Q88(3, 0), Q88(1, 0)};
    Q88 output[1];
    net.feedForward(inputs);
    net.getLearnedValues(output);
    return output[0].getValue() == ((5 * 256) + 128);
}

// A format narrower than its storage word (24 bits in an int32_t here) must
// keep the bits above its width sign-consistent, or a negative value reads
// back as a large positive one (issue #187). Built in every embedded corner,
// including the arm_crosscompile targets, where size_t is 32 bits: the
// SignExtender mask used to be computed through size_t and lost its upper
// 32 bits there, which the static_assert below pins on the real target.
typedef tinymind::QValue<8, 16, true> NarrowQ8_16;
typedef tinymind::SignExtender<NarrowQ8_16::MultiplicationResultFullWidthValueType, 8, 16, true> NarrowQ8_16Extender;
static_assert(NarrowQ8_16Extender::SignExtensionBits == static_cast<NarrowQ8_16::MultiplicationResultFullWidthValueType>(~static_cast<NarrowQ8_16::MultiplicationResultFullWidthValueType>(0xFFFFFF)),
              "SignExtender must set every bit above the sign bit of the wide intermediate.");

bool exerciseNarrowFormat()
{
    const NarrowQ8_16 minusOne(-1, 0);
    const NarrowQ8_16 zero(0, 0);
    const NarrowQ8_16 half(0, 0x8000);
    const NarrowQ8_16 oneAndHalf(1, 0x8000);

    bool ok = (minusOne.getValue() == -65536);
    ok = ok && (minusOne < zero);
    ok = ok && ((minusOne + half).getValue() == -32768);
    ok = ok && ((minusOne * oneAndHalf).getValue() == -98304);
    ok = ok && (minusOne.getFixedPart() == -1) && (minusOne.getFractionalPart() == 0);

    return ok;
}

#if TINYMIND_ENABLE_QUANTIZATION
// Quantized inference pipeline. Must compile with FLOAT=0, STD=0 (no
// calibration helpers; the deployable inference target carries only
// pre-calibrated multiplier/shift/zero_point triples). Layer dimensions
// are tiny so the static buffers stay small.
typedef int8_t  Q;
typedef int32_t A;

typedef tinymind::QConv2D<Q, Q, A, Q, 8, 8, 1, 3, 3, 1, 1, 2>           QConvType;
typedef tinymind::QMaxPool2D<Q, QConvType::OutputHeight,
                              QConvType::OutputWidth, 2, 2, 2>           QMaxType;
typedef tinymind::QDepthwiseConv2D<Q, Q, A, Q, QMaxType::OutputHeight,
                                    QMaxType::OutputWidth, 2, 3, 3, 1, 1> QDwType;
typedef tinymind::QPointwiseConv2D<Q, Q, A, Q, QDwType::OutputHeight,
                                    QDwType::OutputWidth, 2, 4>           QPwType;
typedef tinymind::QGlobalAvgPool2D<Q, A, QPwType::OutputHeight,
                                    QPwType::OutputWidth, 4>              QGapType;
typedef tinymind::QDense<Q, Q, A, Q, QGapType::OutputSize, 4>             QDenseType;

Q qInput[QConvType::InputSize];
Q qConvOut[QConvType::OutputSize];
Q qMaxOut[QMaxType::OutputSize];
Q qDwOut[QDwType::OutputSize];
Q qPwOut[QPwType::OutputSize];
Q qGapOut[QGapType::OutputSize];
Q qDenseOut[QDenseType::OutputLength];

Q qConvW[QConvType::TotalWeights];
A qConvB[QConvType::NumFilters];
Q qDwW[QDwType::TotalWeights];
A qDwB[QDwType::Channels];
tinymind::Requantizer<A, Q> qDwReq[QDwType::Channels];
Q qPwW[QPwType::TotalWeights];
A qPwB[QPwType::NumFilters];
Q qDenseW[QDenseType::InputLength * QDenseType::OutputLength];

// Quantized ANFIS. The deployable shape: pure integer, no calibration helpers
// (those live behind FLOAT && STD), so every parameter here is the frozen data
// a host would have emitted.
typedef tinymind::QAnfis<Q, Q, uint16_t, A, Q, 2, 2, 4> QAnfisType;

uint16_t qAnfisLut[QAnfisType::GradeLutSize];
const uint8_t qAnfisRules[QAnfisType::RuleTableSize] = {0, 0, 0, 1, 1, 0, 1, 1};
Q qAnfisWeights[QAnfisType::WeightsSize];
A qAnfisBiases[QAnfisType::NumRules];
tinymind::QAnfisRuleScale qAnfisScales[QAnfisType::NumRules];
A qDenseB[QDenseType::OutputLength];

QConvType  gQConv;
QMaxType   gQMax;
QDwType    gQDw;
QPwType    gQPw;
QGapType   gQGap;
QDenseType gQDense;

void clearI8(Q* p, size_t n)
{
    for (size_t i = 0; i < n; ++i) p[i] = 0;
}
void clearI32(A* p, size_t n)
{
    for (size_t i = 0; i < n; ++i) p[i] = 0;
}

// Exercise the int8 ANFIS forward pass. Must hold with FLOAT=0 and STD=0:
// the runtime path is integer-only, and the grade lookup tables make the
// membership function shape irrelevant on device.
bool exerciseQAnfis()
{
    for (size_t k = 0; k < QAnfisType::GradeLutSize; ++k)
    {
        // A crude triangle over the int8 grid; the shape does not matter here,
        // only that some rules fire and some do not.
        const size_t pos = k % 256u;
        qAnfisLut[k] = static_cast<uint16_t>(pos < 128u ? (pos * 512u)
                                                        : ((255u - pos) * 512u));
    }
    for (size_t k = 0; k < QAnfisType::WeightsSize; ++k)
    {
        qAnfisWeights[k] = static_cast<Q>((k % 7u) + 1u);
    }
    for (size_t r = 0; r < QAnfisType::NumRules; ++r)
    {
        qAnfisBiases[r] = static_cast<A>(r);
        qAnfisScales[r].multiplier = 1073741824;   // 0.5 in Q0.31
        qAnfisScales[r].shift = 0;
    }

    QAnfisType anfis;
    anfis.grade_lut = qAnfisLut;
    anfis.rule_table = qAnfisRules;
    anfis.weights = qAnfisWeights;
    anfis.biases = qAnfisBiases;
    anfis.rule_scales = qAnfisScales;
    anfis.output_requantizer.multiplier = 1073741824;
    anfis.output_requantizer.shift = 0;
    anfis.output_requantizer.zero_point = 0;
    anfis.output_requantizer.qmin = -128;
    anfis.output_requantizer.qmax = 127;
    anfis.input_zero_point = 0;

    const Q in[2] = {32, -16};
    const Q out = anfis.forward(in);

    // A rule must fire on this input, the dominant rule must be in range, and
    // the output must land inside the requantizer's saturation bounds.
    return (anfis.firingStrength(in, 0) > 0u) &&
           (anfis.dominantRule(in) < QAnfisType::NumRules) &&
           (out >= anfis.output_requantizer.qmin) &&
           (out <= anfis.output_requantizer.qmax);
}

// Compile-time tree pools for QStaticDecisionTree / QStaticGBDT. Static data
// members need a namespace-scope class.
struct SmokeTreePool
{
    static constexpr tinymind::QTreeNode<int8_t> nodes[3] = {
        { 0, 0, 1, 2, 0 }, { -1, 0, -1, -1, 7 }, { -1, 0, -1, -1, -7 },
    };
    static constexpr int16_t tree_root[1]  = {0};
    static constexpr int16_t tree_class[1] = {0};
    static constexpr int32_t base_score[1] = {0};
};

#if TINYMIND_CPLUSPLUS < 201703L
// C++14: QTreeWalkEval reads the pool at run time, so it needs a definition.
constexpr tinymind::QTreeNode<int8_t> SmokeTreePool::nodes[];
#endif

tinymind::QMicroFrontend<8, 16, 2> gMicroFrontend;

bool exerciseQuantPipeline()
{
    tinymind::Requantizer<A, Q> r;
    r.multiplier = static_cast<int32_t>(1) << 30;
    r.shift = 0;
    r.zero_point = 0;
    r.qmin = -127;
    r.qmax = 127;

    clearI8(qInput, QConvType::InputSize);
    clearI8(qConvW, QConvType::TotalWeights);
    clearI32(qConvB, QConvType::NumFilters);
    clearI8(qDwW, QDwType::TotalWeights);
    clearI32(qDwB, QDwType::Channels);
    for (size_t i = 0; i < QDwType::Channels; ++i) qDwReq[i] = r;
    clearI8(qPwW, QPwType::TotalWeights);
    clearI32(qPwB, QPwType::NumFilters);
    clearI8(qDenseW, QDenseType::InputLength * QDenseType::OutputLength);
    clearI32(qDenseB, QDenseType::OutputLength);

    gQConv.weights = qConvW;
    gQConv.biases  = qConvB;
    gQConv.input_zero_point = 0;
    gQConv.requantizer = r;

    gQDw.weights = qDwW;
    gQDw.biases  = qDwB;
    gQDw.input_zero_point = 0;
    gQDw.requantizers = qDwReq;

    gQPw.weights = qPwW;
    gQPw.biases  = qPwB;
    gQPw.input_zero_point = 0;
    gQPw.requantizer = r;

    gQGap.qmin = -127;
    gQGap.qmax = 127;

    gQDense.weights = qDenseW;
    gQDense.biases  = qDenseB;
    gQDense.input_zero_point = 0;
    gQDense.requantizer = r;

    gQConv.forward(qInput, qConvOut);
    gQMax.forward(qConvOut, qMaxOut);
    gQDw.forward(qMaxOut, qDwOut);
    gQPw.forward(qDwOut, qPwOut);
    tinymind::qreluBuffer<Q>(qPwOut, QPwType::OutputSize, static_cast<Q>(0));
    gQGap.forward(qPwOut, qGapOut);
    gQDense.forward(qGapOut, qDenseOut);

    // Phase 10 composition ops, exercised at the gate to keep them
    // freestanding-clean. Tiny shapes; nothing depends on the output.
    tinymind::QAdd<Q, Q, Q, 4> qadd;
    qadd.input_a_zero_point = 0;
    qadd.input_b_zero_point = 0;
    qadd.left_shift = 20;
    qadd.input_a_multiplier = static_cast<int32_t>(1) << 30;
    qadd.input_a_shift = -1;
    qadd.input_b_multiplier = static_cast<int32_t>(1) << 30;
    qadd.input_b_shift = -1;
    qadd.output_requantizer.multiplier = static_cast<int32_t>(1) << 30;
    qadd.output_requantizer.shift = 20;
    qadd.output_requantizer.zero_point = 0;
    qadd.output_requantizer.qmin = -128;
    qadd.output_requantizer.qmax = 127;
    Q add_a[4] = {1, 2, 3, 4};
    Q add_b[4] = {-1, -2, -3, -4};
    Q add_y[4] = {0, 0, 0, 0};
    qadd.forward(add_a, add_b, add_y);

    tinymind::QMul<Q, Q, Q, 4> qmul;
    qmul.input_a_zero_point = 0;
    qmul.input_b_zero_point = 0;
    qmul.requantizer = r;
    Q mul_y[4] = {0, 0, 0, 0};
    qmul.forward(add_a, add_b, mul_y);

    tinymind::QConcat2_2D<Q, Q, Q, 2, 2, 1, 1> qconcat;
    qconcat.input_a_zero_point = 0;
    qconcat.input_b_zero_point = 0;
    qconcat.requantizer_a = r;
    qconcat.requantizer_b = r;
    Q ca_in[4] = {1, 2, 3, 4};
    Q cb_in[4] = {5, 6, 7, 8};
    Q cc_out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    qconcat.forward(ca_in, cb_in, cc_out);

    tinymind::QPad2D<Q, 2, 2, 1, 1, 1, 1, 1> qpad;
    qpad.pad_value = 0;
    Q pad_in[4] = {1, 2, 3, 4};
    Q pad_out[16];
    qpad.forward(pad_in, pad_out);

    // Per-channel conv smoke.
    typedef tinymind::QConv2DPerChannel<Q, Q, A, Q, 4, 4, 1, 3, 3, 1, 1, 2>
        QConvPCType;
    QConvPCType qcpc;
    Q pc_w[QConvPCType::TotalWeights] = {0};
    A pc_b[QConvPCType::NumFilters] = {0, 0};
    tinymind::Requantizer<A, Q> pc_rq[QConvPCType::NumFilters];
    pc_rq[0] = r; pc_rq[1] = r;
    Q pc_in[QConvPCType::InputSize] = {0};
    Q pc_out[QConvPCType::OutputSize];
    qcpc.weights = pc_w;
    qcpc.biases = pc_b;
    qcpc.input_zero_point = 0;
    qcpc.requantizers = pc_rq;
    qcpc.forward(pc_in, pc_out);

    // Test-time adaptation of the per-channel conv: targets from one frame,
    // then one adapted frame (integer statistics and requantizer rewrite).
    Q tta_in[QConvPCType::InputSize];
    for (std::size_t i = 0; i < QConvPCType::InputSize; ++i)
    {
        pc_w[i % QConvPCType::TotalWeights] = static_cast<Q>(static_cast<int>(i * 37 % 61) - 30);
        tta_in[i] = static_cast<Q>(static_cast<int>(i * 53 % 101) - 50);
    }
    tinymind::QTTACalibrator<QConvPCType, 2> tta_calib;
    tta_calib.reset();
    tta_calib.observe(qcpc, tta_in);
    tinymind::QTTAAdapter<QConvPCType, 2> tta;
    tta.attach(qcpc, tta_calib.targets, 4);
    for (std::size_t i = 0; i < QConvPCType::InputSize; ++i)
    {
        tta_in[i] = static_cast<Q>(tta_in[i] / 2 + 9);
    }
    tta.observe(qcpc, tta_in);
    tta.update();
    Q tta_out[QConvPCType::OutputSize];
    qcpc.forward(tta_in, tta_out);

    // Saturating Q0.31 multiply identity check.
    const int32_t s = tinymind::saturatingRoundingDoublingHighMul(
        static_cast<int32_t>(1) << 30, static_cast<int32_t>(1) << 30);

    // Phase 11 ops: int8 batchnorm, layernorm, softmax. Exercised at the
    // gate so the new headers stay freestanding-clean.
    tinymind::QBatchNormChannelParams bn_params[2];
    bn_params[0].multiplier  = static_cast<int32_t>(1) << 30;
    bn_params[0].shift       = 0;
    bn_params[0].bias_addend = 0;
    bn_params[1].multiplier  = static_cast<int32_t>(1) << 30;
    bn_params[1].shift       = -1;
    bn_params[1].bias_addend = 1;

    tinymind::QBatchNorm2D<Q, Q, 2, 2, 2> qbn;
    qbn.params = bn_params;
    qbn.input_zero_point  = 0;
    qbn.output_zero_point = 0;
    qbn.qmin = -128;
    qbn.qmax = 127;
    Q bn_in[8]  = {1, 2, 3, 4, 5, 6, 7, 8};
    Q bn_out_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    qbn.forward(bn_in, bn_out_buf);

    int16_t ln_gamma[4] = {1 << 14, 1 << 14, 1 << 14, 1 << 14};
    int32_t ln_beta[4]  = {0, 0, 0, 0};
    tinymind::QLayerNorm1D<Q, Q, 1, 4> qln;
    qln.gamma = ln_gamma;
    qln.beta  = ln_beta;
    qln.epsilon_q16 = 1;
    qln.output_multiplier = static_cast<int32_t>(1) << 30;
    qln.output_shift = 0;
    qln.output_zero_point = 0;
    qln.qmin = -128;
    qln.qmax = 127;
    Q ln_in[4]  = {-10, 0, 10, 20};
    Q ln_out_buf[4] = {0, 0, 0, 0};
    qln.forward(ln_in, ln_out_buf);

    int32_t exp_lut[256];
    for (size_t i = 0; i < 256; ++i)
    {
        // Linear ramp stand-in; the calibrated table is built host-side.
        // The freestanding smoke only validates the data path compiles.
        exp_lut[i] = static_cast<int32_t>(i + 1);
    }
    tinymind::QSoftmax1D<Q, Q, 1, 4> qsm;
    qsm.exp_lut = exp_lut;
    qsm.output_zero_point = -128;
    qsm.qmin = -128;
    qsm.qmax = 127;
    Q sm_in[4]  = {-5, -3, 0, 2};
    Q sm_out_buf[4] = {0, 0, 0, 0};
    qsm.forward(sm_in, sm_out_buf);

    // Phase 12 recurrent ops smoke. QLSTM cell-state defaults to int8; the
    // int16 cell-state corner only instantiates when the
    // TINYMIND_ENABLE_INT16_ACCUM gate is on so embedded toolchains without
    // an int16 storage need not pay for that template instantiation.
    typedef tinymind::QLSTMCell<Q, Q, A, Q, Q, Q, 2, 3> QLSTMI8Cell;
    static int8_t lstm_w_input    [QLSTMI8Cell::NumGates * 3 * 2] = {0};
    static int8_t lstm_w_recurrent[QLSTMI8Cell::NumGates * 3 * 3] = {0};
    static int32_t lstm_biases    [QLSTMI8Cell::NumGates * 3]     = {0};
    static int8_t lstm_sigmoid_lut[256] = {0};
    static int8_t lstm_tanh_lut   [256] = {0};
    static int8_t lstm_tanh_cell_lut[256] = {0};
    QLSTMI8Cell qlstm;
    qlstm.w_input     = lstm_w_input;
    qlstm.w_recurrent = lstm_w_recurrent;
    qlstm.biases      = lstm_biases;
    qlstm.input_zero_point  = 0;
    qlstm.hidden_zero_point = 0;
    qlstm.cell_zero_point   = 0;
    for (size_t g = 0; g < QLSTMI8Cell::NumGates; ++g)
    {
        qlstm.input_to_lut_multiplier   [g] = static_cast<int32_t>(1) << 30;
        qlstm.input_to_lut_shift        [g] = 0;
        qlstm.recurrent_to_lut_multiplier[g] = static_cast<int32_t>(1) << 30;
        qlstm.recurrent_to_lut_shift    [g] = 0;
    }
    qlstm.sigmoid_lut             = lstm_sigmoid_lut;
    qlstm.tanh_lut                = lstm_tanh_lut;
    qlstm.tanh_cell_lut           = lstm_tanh_cell_lut;
    qlstm.f_times_c_multiplier    = static_cast<int32_t>(1) << 30;
    qlstm.f_times_c_shift         = 0;
    qlstm.i_times_g_multiplier    = static_cast<int32_t>(1) << 30;
    qlstm.i_times_g_shift         = 0;
    qlstm.cell_qmin               = -128;
    qlstm.cell_qmax               =  127;
    qlstm.cell_to_tanh_multiplier = static_cast<int32_t>(1) << 30;
    qlstm.cell_to_tanh_shift      = 0;
    qlstm.output_requantizer      = r;
    int8_t lstm_x[2] = {1, -1};
    int8_t lstm_h[3] = {0, 0, 0};
    int8_t lstm_c[3] = {0, 0, 0};
    qlstm.forward(lstm_x, lstm_h, lstm_c);

#if TINYMIND_ENABLE_INT16_ACCUM
    typedef tinymind::QLSTMCell<Q, Q, A, Q, Q, int16_t, 2, 3> QLSTMI16Cell;
    QLSTMI16Cell qlstm16;
    qlstm16.w_input     = lstm_w_input;
    qlstm16.w_recurrent = lstm_w_recurrent;
    qlstm16.biases      = lstm_biases;
    qlstm16.input_zero_point  = 0;
    qlstm16.hidden_zero_point = 0;
    qlstm16.cell_zero_point   = 0;
    for (size_t g = 0; g < QLSTMI16Cell::NumGates; ++g)
    {
        qlstm16.input_to_lut_multiplier   [g] = static_cast<int32_t>(1) << 30;
        qlstm16.input_to_lut_shift        [g] = 0;
        qlstm16.recurrent_to_lut_multiplier[g] = static_cast<int32_t>(1) << 30;
        qlstm16.recurrent_to_lut_shift    [g] = 0;
    }
    qlstm16.sigmoid_lut             = lstm_sigmoid_lut;
    qlstm16.tanh_lut                = lstm_tanh_lut;
    qlstm16.tanh_cell_lut           = lstm_tanh_cell_lut;
    qlstm16.f_times_c_multiplier    = static_cast<int32_t>(1) << 30;
    qlstm16.f_times_c_shift         = 0;
    qlstm16.i_times_g_multiplier    = static_cast<int32_t>(1) << 30;
    qlstm16.i_times_g_shift         = 0;
    qlstm16.cell_qmin               = -32768;
    qlstm16.cell_qmax               =  32767;
    qlstm16.cell_to_tanh_multiplier = static_cast<int32_t>(1) << 30;
    qlstm16.cell_to_tanh_shift      = 0;
    qlstm16.output_requantizer      = r;
    int16_t lstm_c16[3] = {0, 0, 0};
    int8_t  lstm_h16[3] = {0, 0, 0};
    qlstm16.forward(lstm_x, lstm_h16, lstm_c16);
#endif

    typedef tinymind::QGRUCell<Q, Q, A, Q, Q, 2, 3> QGRUI8Cell;
    static int8_t gru_w_input    [QGRUI8Cell::NumGates * 3 * 2] = {0};
    static int8_t gru_w_recurrent[QGRUI8Cell::NumGates * 3 * 3] = {0};
    static int32_t gru_biases    [QGRUI8Cell::NumGates * 3]     = {0};
    QGRUI8Cell qgru;
    qgru.w_input     = gru_w_input;
    qgru.w_recurrent = gru_w_recurrent;
    qgru.biases      = gru_biases;
    qgru.input_zero_point  = 0;
    qgru.hidden_zero_point = 0;
    for (size_t g = 0; g < QGRUI8Cell::NumGates; ++g)
    {
        qgru.input_to_lut_multiplier   [g] = static_cast<int32_t>(1) << 30;
        qgru.input_to_lut_shift        [g] = 0;
        qgru.recurrent_to_lut_multiplier[g] = static_cast<int32_t>(1) << 30;
        qgru.recurrent_to_lut_shift    [g] = 0;
    }
    qgru.sigmoid_lut                    = lstm_sigmoid_lut;
    qgru.tanh_lut                       = lstm_tanh_lut;
    qgru.r_times_h_multiplier           = static_cast<int32_t>(1) << 30;
    qgru.r_times_h_shift                = 0;
    qgru.one_minus_z_times_n_multiplier = static_cast<int32_t>(1) << 30;
    qgru.one_minus_z_times_n_shift      = 0;
    qgru.z_times_h_multiplier           = static_cast<int32_t>(1) << 30;
    qgru.z_times_h_shift                = 0;
    qgru.output_qmin                    = -128;
    qgru.output_qmax                    =  127;
    int8_t gru_h[3] = {0, 0, 0};
    qgru.forward(lstm_x, gru_h);

    // QCfC (closed-form continuous-time) cell smoke. 2 inputs, 3 hidden,
    // 4 backbone units. Verifies qcfc.hpp stays freestanding-clean.
    typedef tinymind::QCfCCell<Q, Q, A, Q, 2, 3, 4> QCfCI8Cell;
    static int8_t cfc_w_bin [4 * 2] = {0};
    static int8_t cfc_w_bh  [4 * 3] = {0};
    static int8_t cfc_w_ff1 [3 * 4] = {0};
    static int8_t cfc_w_ff2 [3 * 4] = {0};
    static int8_t cfc_w_ta  [3 * 4] = {0};
    static int8_t cfc_w_tb  [3 * 4] = {0};
    static int32_t cfc_b_bb [4] = {0};
    static int32_t cfc_b_ff1[3] = {0};
    static int32_t cfc_b_ff2[3] = {0};
    static int32_t cfc_b_t  [3] = {0};
    QCfCI8Cell qcfc;
    qcfc.w_backbone_input  = cfc_w_bin;
    qcfc.w_backbone_hidden = cfc_w_bh;
    qcfc.b_backbone        = cfc_b_bb;
    qcfc.w_ff1 = cfc_w_ff1; qcfc.w_ff2 = cfc_w_ff2;
    qcfc.w_time_a = cfc_w_ta; qcfc.w_time_b = cfc_w_tb;
    qcfc.b_ff1 = cfc_b_ff1; qcfc.b_ff2 = cfc_b_ff2; qcfc.b_time = cfc_b_t;
    qcfc.input_zero_point = 0; qcfc.hidden_zero_point = 0;
    qcfc.backbone_input_multiplier  = static_cast<int32_t>(1) << 30;
    qcfc.backbone_input_shift       = 0;
    qcfc.backbone_hidden_multiplier = static_cast<int32_t>(1) << 30;
    qcfc.backbone_hidden_shift      = 0;
    qcfc.ff1_multiplier = static_cast<int32_t>(1) << 30; qcfc.ff1_shift = 0;
    qcfc.ff2_multiplier = static_cast<int32_t>(1) << 30; qcfc.ff2_shift = 0;
    qcfc.time_a_multiplier = static_cast<int32_t>(1) << 30; qcfc.time_a_shift = 0;
    qcfc.time_b_multiplier = static_cast<int32_t>(1) << 30; qcfc.time_b_shift = 0;
    qcfc.sigmoid_lut = lstm_sigmoid_lut; qcfc.tanh_lut = lstm_tanh_lut;
    qcfc.one_minus_t_times_ff1_multiplier = static_cast<int32_t>(1) << 30;
    qcfc.one_minus_t_times_ff1_shift      = 0;
    qcfc.t_times_ff2_multiplier = static_cast<int32_t>(1) << 30;
    qcfc.t_times_ff2_shift      = 0;
    qcfc.output_qmin = -128; qcfc.output_qmax = 127;
    int8_t cfc_h[3] = {0, 0, 0};
    qcfc.forward(lstm_x, cfc_h);

    // Phase 13 attention + FFT smoke. Tiny shapes; nothing depends on the
    // output. Verifies the new headers stay freestanding-clean.
    static const int16_t fft_cos[4] = {32767, 23170, 0, -23170};
    static const int16_t fft_sin[4] = {0, -23170, -32767, -23170};
    tinymind::QFFT1D<8> qfft;
    qfft.twiddle_cos = fft_cos;
    qfft.twiddle_sin = fft_sin;
    int16_t fft_re[8] = {1, 0, 1, 0, 1, 0, 1, 0};
    int16_t fft_im[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    qfft.forward(fft_re, fft_im);
    int32_t fft_mag[8] = {0};
    tinymind::QFFT1D<8>::magnitudeSquared(fft_re, fft_im, fft_mag);

    // Real-input FFT on the same 8-point table.
    tinymind::QRFFT1D<8> qrfft;
    qrfft.twiddle_cos = fft_cos;
    qrfft.twiddle_sin = fft_sin;
    static const int16_t rfft_x[8] = {1, 0, 1, 0, 1, 0, 1, 0};
    int16_t rfft_re[tinymind::QRFFT1D<8>::NumBins] = {0};
    int16_t rfft_im[tinymind::QRFFT1D<8>::NumBins] = {0};
    qrfft.forward(rfft_x, rfft_re, rfft_im);
    int32_t rfft_mag[tinymind::QRFFT1D<8>::NumBins] = {0};
    tinymind::QRFFT1D<8>::magnitudeSquared(rfft_re, rfft_im, rfft_mag);

    // Log-mel and MFCC front end on the same 8-point table: a flat window,
    // two bands, and a 2x2 DCT. Checks the header stays freestanding-clean.
    static const int16_t mel_window[8] = {32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767};
    static const uint16_t mel_start[2] = {1, 2};
    static const uint16_t mel_length[2] = {2, 2};
    static const uint16_t mel_weights[4] = {65535, 32768, 32768, 65535};
    const tinymind::QLogMelSpectrogram<8, 2> qmel = {mel_window, fft_cos, fft_sin, mel_start, mel_length,
                                                     mel_weights, 31785, -32768};
    tinymind::QMelWorkspace<8> mel_ws;
    static const int16_t mel_x[8] = {1000, 0, -1000, 0, 1000, 0, -1000, 0};
    int16_t mel_out[2] = {0, 0};
    qmel.forward(mel_x, 0, mel_out, mel_ws);
    static const int16_t mel_dct[4] = {23170, 23170, 23170, -23170};
    const tinymind::QMfcc<2, 2> qmfcc = {mel_dct};
    int32_t mfcc_out[2] = {0, 0};
    qmfcc.forward(mel_out, mfcc_out);

    // Time-domain statistics and rectangular band energies on the same
    // 8-point table. Checks the header stays freestanding-clean.
    const tinymind::QTimeStats<8> qstats = {};
    tinymind::QTimeStatsResult stats_out;
    qstats.forward(mel_x, stats_out);
    static const uint16_t band_start[2] = {1, 3};
    static const uint16_t band_length[2] = {2, 2};
    const tinymind::QBandEnergies<8, 2> qbands = {mel_window, fft_cos, fft_sin, band_start, band_length, 1, 4, -32768};
    int16_t bands_out[2] = {0, 0};
    tinymind::QSpectralSummary bands_summary;
    qbands.forward(mel_x, bands_out, bands_summary, mel_ws);

    // Anomaly scores: an on-device k-means baseline and a diagonal Gaussian.
    tinymind::QKMeansAnomalyTrainer<4, 2> km_trainer;
    static const int8_t km_a[4] = {10, -5, 3, 0};
    static const int8_t km_b[4] = {-40, 20, 7, 9};
    km_trainer.learn(km_a);
    km_trainer.learn(km_b);
    km_trainer.learn(km_a);
    km_trainer.calibrate(km_a);
    km_trainer.calibrate(km_b);
    const int32_t km_score = km_trainer.model().score(km_b);
    static const int8_t dg_means[4] = {0, 0, 0, 0};
    static const uint32_t dg_precision[4] = {8388608u, 8388608u, 8388608u, 8388608u};
    static const int32_t dg_bias[1] = {0};
    const tinymind::QDiagGaussianAnomaly<4, 1> dg = {dg_means, dg_precision, dg_bias};
    const int32_t dg_score = dg.score(km_a);
    // The full-covariance Gaussian: W = I / 2 in Q15 (s = 15, shift 23).
    static const int16_t fg_whitening[10] = {16384, 0, 16384, 0, 0, 16384, 0, 0, 0, 16384};
    static const int32_t fg_offset[4] = {0, 0, 0, 0};
    static const uint8_t fg_shift[1] = {23u};
    static const int32_t fg_bias[1] = {0};
    const tinymind::QGaussianAnomaly<4, 1> fg = {fg_whitening, fg_offset, fg_shift, fg_bias};
    const int32_t fg_score = fg.score(km_a);
    // An autoencoder's reconstruction error, int8 and 16x8.
    const tinymind::QReconstructionError<int8_t> re8 = {1 << 20, 0, 0};
    const uint16_t re_score = re8.score(km_a, km_b, 4);
    static const int16_t re_x[2] = {100, -300};
    static const int16_t re_y[2] = {130, -260};
    const tinymind::QReconstructionError<int16_t> re16 = {1 << 20, 0, 0};
    const uint16_t re_wide_score = re16.score(re_x, re_y, 2);
    // One band of output rows of a 2x2 max pool, from the two input rows it
    // reads (qrowband.hpp, the building block of row-streamed execution).
    typedef tinymind::QMaxPool2D<int8_t, 4, 2, 1, 2, 2> RbPool;
    static const int8_t rb_rows[4] = {3, -7, 12, 5};
    int8_t rb_out[1] = {0};
    tinymind::QRowBandRun<RbPool, 1>::run(RbPool(), 1, rb_rows, rb_out);

    // Uncertainty gate: a conformal threshold from three clean scores, a
    // tracked quantile and the abstention gate.
    static const int8_t ug_logits[4] = {40, -3, 25, -60};
    size_t ug_class = 9;
    const uint8_t ug_score = tinymind::qMarginUncertainty(ug_logits, 4, &ug_class);
    static const int16_t ug_probs[3] = {1200, 30000, 1567};
    const uint16_t ug_prob_score = tinymind::qMaxProbUncertainty(ug_probs, 3);
    tinymind::QScoreHistogram<256> ug_hist;
    ug_hist.add(200u);
    ug_hist.add(240u);
    ug_hist.add(ug_score);
    const uint32_t ug_threshold = ug_hist.conformalThreshold(16384u);
    tinymind::QStreamingQuantile ug_quantile;
    ug_quantile.init(ug_threshold, 6554u, 256u, 255u);
    ug_quantile.update(255u);
    tinymind::QAbstentionGate ug_gate;
    ug_gate.init(ug_threshold, 4u);
    const bool ug_abstained = ug_gate.abstain(255u);
    static const int8_t ut_a[3] = {100, -100, -128};
    static const int8_t ut_b[3] = {-20, 60, -128};
    static const int8_t ut_fa[2] = {40, 5};
    static const int8_t ut_fb[2] = {5, 40};
    tinymind::QTemporalUncertainty<3, 2> ut_tracker;
    ut_tracker.init(-128, 0);
    const uint8_t ut_first = ut_tracker.update(ut_a, ut_fa);
    size_t ut_class = 9;
    const tinymind::QTemporalUncertainty<3, 2>::Scores ut_s = ut_tracker.observe(ut_b, ut_fb, &ut_class);
    const uint8_t ut_default = ut_tracker.score(ut_s);
    static const int32_t ut_weights[4] = {16384, 4096, 8192, 4096};
    ut_tracker.setCombiner(ut_weights, -12288);
    const uint8_t ut_fitted = ut_tracker.score(ut_s);

    // TFLite Micro's audio front end: an 8-sample window, a 16-point FFT
    // (radix 4, then radix 2), 2 channels, the noise estimate kept between
    // the two frames.
    static const int16_t mf_window[8] = {1024, 2048, 3072, 4096, 4096, 3072, 2048, 1024};
    static const int16_t mf_tw[16] = {32767, 0, 23170, -23170, 0, -32767, -23170, -23170, -32767, 0, -23170, 23170, 0, 32767, 23170, 23170};
    static const int16_t mf_sup[8] = {-12539, -30273, -23170, -23170, -30273, -12539, -32767, 0};
    static const int16_t mf_w[4] = {2048, 2048, 2048, 2048};
    static const int16_t mf_uw[4] = {2048, 2048, 2048, 2048};
    static const int16_t mf_fs[3] = {1, 3, 5};
    static const int16_t mf_ws[3] = {0, 2, 0};
    static const int16_t mf_wd[3] = {2, 2, 2};
    static int16_t mf_lut[125];
    for (int i = 0; i < 125; ++i)
    {
        mf_lut[i] = (i < 3 || (i % 4) == 2) ? 2048 : 0;
    }
    static const tinymind::QMicroFrontendConfig mf_config = {mf_window, 12, mf_tw, mf_sup, 1u, 7u,
        {2u, mf_w, mf_uw, mf_fs, mf_ws, mf_wd},
        {409u, 15975u, 983u, 15401u, 819u, 10, 14, false}, mf_lut, 6, 3, 64u, {256, 333, 666, -128, -128, 127}};
    gMicroFrontend.init(mf_config);
    static const int16_t mf_frame[8] = {120, -90, 30, 150, -140, 20, 80, -110};
    int16_t mf_logs[2] = {0, 0};
    int8_t mf_features[2] = {0, 0};
    gMicroFrontend.processLog(mf_frame, mf_logs);
    gMicroFrontend.process(mf_frame, mf_features);

    // FOMO decoding: a 3 x 3 grid of background and one class, two cells of
    // the class touching diagonally, joined with 8-connectivity.
    typedef tinymind::QFomoDecoder<3, 3, 2, 2> FomoType;
    static const int8_t fomo_scores[18] = {0, -128, 0, 100, 0, -128,  0, -128, 0, -128, 0, 0,
                                           0, -128, 0, -128, 0, -128};
    static FomoType::Workspace fomo_ws;
    const FomoType fomo = {-64, 1, true};
    tinymind::QFomoDetection fomo_found[2];
    const std::size_t fomo_n = fomo.decode(fomo_scores, fomo_found, fomo_ws);

    // Packed int4 dense layer: 3 inputs (odd, so row 1 starts mid-byte) x 2 outputs.
    static const int8_t i4_codes[6] = {-8, 7, 0, 3, -1, 5};
    uint8_t i4_packed[tinymind::int4PackedBytes(6)] = {0, 0, 0};
    tinymind::packInt4(i4_codes, 6, i4_packed);
    static const tinymind::Requantizer<int32_t, int8_t> i4_rq[2] = {{1 << 30, 2, 0, -128, 127}, {1 << 30, 2, 0, -128, 127}};
    const tinymind::QDenseInt4<int8_t, int32_t, int8_t, 3, 2> i4_layer = {i4_packed, nullptr, 0, i4_rq};
    static const int8_t i4_x[3] = {10, -20, 30};
    int8_t i4_out[2] = {0, 0};
    i4_layer.forward(i4_x, i4_out);

    // Palettized dense layer: 3 inputs x 2 outputs, 3-bit indices into one
    // table per output (row 1 starts mid-byte).
    static const uint8_t pal_indices[6] = {0, 7, 3, 1, 2, 6};
    uint8_t pal_packed[tinymind::palettePackedBytes(6, 3)] = {0, 0, 0};
    tinymind::packPaletteIndices(pal_indices, 6, 3, pal_packed);
    static const int8_t pal_values[16] = {-128, -64, -8, 0, 4, 16, 64, 127, -3, -2, -1, 0, 1, 2, 3, 4};
    const tinymind::PaletteTensor pal_tensor = {pal_packed, pal_values};
    const tinymind::QDensePalettized<int8_t, int32_t, int8_t, 3, 2, 3> pal_layer = {pal_tensor, nullptr, 0, i4_rq};
    int8_t pal_out[2] = {0, 0};
    pal_layer.forward(i4_x, pal_out);

    // Detection post-processing: two anchors far apart, one class plus
    // background, fast NMS. The tables are those of encoding 0 everywhere
    // (center offset 0, half size 0.5 * exp(0)), as no <cmath> is available
    // here; both boxes survive.
    static double det_half[256];
    static double det_center[256];
    for (std::size_t k = 0; k < 256u; ++k)
    {
        det_half[k] = 0.5;
        det_center[k] = 0.0;
    }
    static const float det_anchors[8] = {0.25f, 0.25f, 0.2f, 0.2f, 0.75f, 0.75f, 0.2f, 0.2f};
    typedef tinymind::QDetectionPostProcess<2, 2, 1, 2, false> DetPost;
    const DetPost det_post = {{det_center, det_center, det_half, det_half, det_anchors, 1.0f / 256.0f, -128, -51,
                               0.5f}};
    static const int8_t det_boxes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    static const int8_t det_scores[4] = {-128, 100, -128, 90};
    static DetPost::Scratch det_scratch;
    DetPost::OutputType det_out;
    det_post.forward(det_boxes, det_scores, det_out, det_scratch);

    // On-device training in Q16.16: mask a 1x1 layer's saturated outputs,
    // backpropagate to its input, and step its biases and one weight
    // channel; then the same for a padded 3x3 depthwise layer.
    typedef tinymind::QValue<16, 16, true> TrainQ;
    typedef TrainQ::FullWidthFieldType TrainRaw;
    const TrainQ tr_ws[2] = {TrainQ(static_cast<TrainRaw>(655)), TrainQ(static_cast<TrainRaw>(1311))};
    const TrainQ tr_iws[2] = {TrainQ(100, 0), TrainQ(50, 0)};
    const tinymind::QTrainScales<TrainQ> tr_scales = {TrainQ(0, 3277), TrainQ(20, 0), tr_ws, tr_iws};
    static const tinymind::Requantizer<int32_t, int8_t> tr_rq[2] = {{1073741824, 0, -128, -128, 127},
                                                                    {1073741824, 0, -128, -128, 127}};
    int8_t tr_w[6] = {10, -20, 30, -40, 50, -60};
    int32_t tr_b[2] = {100, -100};
    const int8_t tr_x[3] = {-128, 0, 77};
    const int8_t tr_y[2] = {-128, 40};
    TrainQ tr_delta[2] = {TrainQ(0, 16384), TrainQ(-1, 32768)};
    TrainQ tr_in[3];
    const uint16_t tr_channel[1] = {1};
    typedef tinymind::QPointwiseBackward<TrainQ, 1, 3, 2> TrainDense;
    tinymind::qMaskSaturatedDeltas(tr_y, tr_rq, 1, 2, tr_delta);
    TrainDense::inputDeltas(tr_w, tr_scales, tr_delta, tr_in);
    TrainDense::updateBiases(tr_b, tr_scales, tr_delta, TrainQ(0, 6554));
    TrainDense::updateWeights(tr_w, tr_x, -128, tr_scales, tr_delta, TrainQ(0, 6554), tr_channel, 1);

    typedef tinymind::QDepthwiseBackward<TrainQ, 3, 3, 2, 3, 3, 1, 1, 1, 1, 1, 1> TrainDepthwise;
    int8_t tr_dw_w[18] = {0};
    int8_t tr_dw_x[18] = {0};
    TrainQ tr_dw_delta[18];
    TrainQ tr_dw_in[18];
    for (std::size_t k = 0; k < 18u; ++k)
    {
        tr_dw_w[k] = static_cast<int8_t>(k * 7);
        tr_dw_x[k] = static_cast<int8_t>(k * 13);
        tr_dw_delta[k] = TrainQ(static_cast<TrainRaw>(k * 1000));
    }
    TrainDepthwise::inputDeltas(tr_dw_w, tr_scales, tr_dw_delta, tr_dw_in);
    TrainDepthwise::updateBiases(tr_b, tr_scales, tr_dw_delta, TrainQ(0, 6554));
    TrainDepthwise::updateWeights(tr_dw_w, tr_dw_x, -128, tr_scales, tr_dw_delta, TrainQ(0, 6554), nullptr, 0);

    // A padded 3x3 convolution (2 filters over 2 channels), then the deltas
    // of its 3x3 output through a max pool and an average pool.
    typedef tinymind::QConv2DBackward<TrainQ, 3, 3, 2, 3, 3, 1, 1, 2, 1, 1, 1, 1> TrainConv;
    int8_t tr_cv_w[36] = {0};
    for (std::size_t k = 0; k < 36u; ++k)
    {
        tr_cv_w[k] = static_cast<int8_t>(k * 5);
    }
    TrainConv::inputDeltas(tr_cv_w, tr_scales, tr_dw_delta, tr_dw_in);
    TrainConv::updateBiases(tr_b, tr_scales, tr_dw_delta, TrainQ(0, 6554));
    TrainConv::updateWeights(tr_cv_w, tr_dw_x, -128, tr_scales, tr_dw_delta, TrainQ(0, 6554), tr_channel, 1);
    TrainQ tr_pool_in[18];
    tinymind::QMaxPoolBackward<TrainQ, 3, 3, 2, 2, 2, 1, 1, 0, 0, 0, 0>::inputDeltas(tr_dw_x, tr_dw_x, tr_dw_delta,
                                                                                   tr_pool_in);
    tinymind::QAvgPoolBackward<TrainQ, 3, 3, 2, 3, 3, 1, 1, 0, 0, 0, 0>::inputDeltas(tr_dw_delta, tr_pool_in);
    tinymind::qMaskClampedDeltas<int8_t, TrainQ>(tr_dw_x, -128, 127, 18, tr_dw_delta);

    // Weight blob: a header over a 12-byte payload (one requantizer), checked
    // and decoded freestanding.
    uint8_t wb[tinymind::kWeightBlobHeaderSize + 12] = {0};
    const uint8_t wb_rq[12] = {0x00, 0x00, 0x00, 0x40, 0x02, 0, 0, 0, 0, 0x80, 0x7F, 0};
    for (std::size_t i = 0; i < 12; ++i)
    {
        wb[tinymind::kWeightBlobHeaderSize + i] = wb_rq[i];
    }
    const uint32_t wb_fields[4] = {tinymind::kWeightBlobMagic, 0x00200001u, 0x12345678u, 12u};
    for (std::size_t f = 0; f < 4; ++f)
    {
        for (std::size_t b = 0; b < 4; ++b)
        {
            wb[4 * f + b] = static_cast<uint8_t>(wb_fields[f] >> (8 * b));
        }
    }
    const uint32_t wb_payload_crc = tinymind::crc32(wb + tinymind::kWeightBlobHeaderSize, 12);
    for (std::size_t b = 0; b < 4; ++b)
    {
        wb[16 + b] = static_cast<uint8_t>(wb_payload_crc >> (8 * b));
    }
    const uint32_t wb_header_crc = tinymind::crc32(wb, 28);
    for (std::size_t b = 0; b < 4; ++b)
    {
        wb[28 + b] = static_cast<uint8_t>(wb_header_crc >> (8 * b));
    }
    // Broadcast MUL (a squeeze-excite gate over 2 pixels x 3 channels) and
    // an N-input channel concatenation from slices.
    static const int8_t se_map[6] = {10, -20, 30, -40, 50, -60};
    static const int8_t se_gate[3] = {64, 127, -128};
    const tinymind::QMulBroadcast<int8_t, int8_t, int8_t, 6, 3> se_mul = {0, 0, {1 << 30, 7, 0, -128, 127}};
    int8_t se_out[6] = {0, 0, 0, 0, 0, 0};
    se_mul.forward(se_map, se_gate, se_out);
    int8_t cat_out[2 * 5] = {0};
    const tinymind::QConcatSlice<int8_t, 2, 3, 5, 0> cat_a = {};
    const tinymind::QConcatSliceRequantized<int8_t, int8_t, 2, 2, 5, 3> cat_b = {0, {1 << 30, 0, 0, -128, 127}};
    cat_a.forward(se_out, cat_out);
    const tinymind::QAddBroadcast<int8_t, int8_t, int8_t, 6, 3> bc_add = {0, 0, 20, 1 << 30, 0, 1 << 30, 0,
                                                                        {1 << 30, 19, 0, -128, 127}};
    bc_add.forward(se_map, se_gate, se_out);
    // A dilated, grouped convolution: 4x4x2 input, 2 groups, 3x3 dilated by
    // 2 with padding 2, one filter per group.
    static const int8_t gc_x[4 * 4 * 2] = {1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16,
                                          -1, 2, -3, 4, -5, 6, -7, 8, -9, 10, -11, 12, -13, 14, -15, 16};
    static const int8_t gc_w[2 * 9] = {1, 2, 3, 4, 5, 6, 7, 8, 9, -9, -8, -7, -6, -5, -4, -3, -2, -1};
    static const tinymind::Requantizer<int32_t, int8_t> gc_rq[2] = {{1 << 30, 4, 0, -128, 127},
                                                                    {1 << 30, 4, 0, -128, 127}};
    const tinymind::QConv2DGeneral<int8_t, int32_t, int8_t, 4, 4, 2, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2> gconv = {
        gc_w, nullptr, 0, gc_rq};
    int8_t gc_out[4 * 4 * 2] = {0};
    gconv.forward(gc_x, gc_out);
    // A transposed convolution: 4x4x2 to 8x8x2 (3x3, stride 2, pad 1).
    const tinymind::QConvTranspose2D<int8_t, int32_t, int8_t, 4, 4, 2, 3, 3, 2, 2, 2, 1, 1, 8, 8> tconv = {
        gc_w, nullptr, 0, gc_rq};
    static int8_t tc_out[8 * 8 * 2];
    tconv.forward(gc_x, tc_out);
    cat_b.forward(se_gate, cat_out);
    // SUB of a channel vector, PReLU, a channel pad, MAXIMUM, REDUCE_MAX and
    // ARG_MAX over the result.
    const tinymind::QSubBroadcast<int8_t, int8_t, int8_t, 6, 3, true> elt_sub = {
        0, 0, 20, 1 << 30, 0, 1 << 30, 0, {1 << 30, 19, 0, -128, 127}};
    int8_t elt_a[6] = {0, 0, 0, 0, 0, 0};
    elt_sub.forward(se_out, se_gate, elt_a);
    const tinymind::QPRelu<int8_t, int8_t, 6, 3> elt_prelu = {
        0, 0, {1 << 30, 0, 0, -128, 127}, {1 << 30, 7, 0, -128, 127}};
    elt_prelu.forward(elt_a, se_gate, elt_a);
    const tinymind::QPad2D<int8_t, 1, 2, 3, 0, 0, 0, 0, 1, 0> elt_pad = {-5};
    int8_t elt_padded[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    elt_pad.forward(elt_a, elt_padded);
    const tinymind::QMinMaxBroadcast<int8_t, 8, 1, true> elt_max = {};
    elt_max.forward(elt_padded, se_gate, elt_padded);
    const tinymind::QReduceMax<int8_t, 1, 2, 4> elt_reduce = {};
    int8_t elt_reduced[4] = {0, 0, 0, 0};
    elt_reduce.forward(elt_padded, elt_reduced);
    const tinymind::QArgMax<int8_t, int8_t, 1, 4, 1> elt_argmax = {};
    int8_t elt_index[1] = {0};
    elt_argmax.forward(elt_reduced, elt_index);
    // A nearest and a bilinear resize of the padded map.
    static const uint16_t rs_rows[2] = {0, 0};
    static const uint16_t rs_columns[4] = {0, 0, 1, 1};
    const tinymind::QResizeNearest2D<int8_t, 1, 2, 4, 2, 4> rs_nearest = {rs_rows, rs_columns};
    int8_t rs_up[2 * 4 * 4];
    rs_nearest.forward(elt_padded, rs_up);
    const tinymind::QResizeBilinear2D<int8_t, 2, 4, 4, 3, 3, false, true> rs_bilinear = {};
    int8_t rs_out[3 * 3 * 4];
    rs_bilinear.forward(rs_up, rs_out);
    // A slice, a transpose and a product of the two.
    const tinymind::QSlice<int8_t, 3, 3, 4, 1, 2> ly_slice = {};
    int8_t ly_a[3 * 2 * 4];
    ly_slice.forward(rs_out, ly_a);
    const tinymind::QTranspose<int8_t, 1, 3, 2, 4, 0, 3, 2, 1> ly_transpose = {};
    int8_t ly_b[4 * 2 * 3];
    ly_transpose.forward(ly_a, ly_b);
    const tinymind::QBatchMatMul<int8_t, 1, 6, 4, 6, false, false> ly_matmul = {
        0, 0, {1 << 30, 3, 0, -128, 127}};
    int8_t ly_out[6 * 6];
    ly_matmul.forward(ly_a, ly_b, ly_out);
    // An int8 LSTM over the product's six rows (TFLite's UNIDIRECTIONAL_SEQUENCE_LSTM).
    int8_t lstm_wx[4 * 3 * 6];
    int8_t lstm_wh[4 * 3 * 3];
    int32_t lstm_b[4 * 3];
    for (int i = 0; i < 4 * 3 * 6; ++i)
    {
        lstm_wx[i] = static_cast<int8_t>((i * 37) % 251 - 125);
    }
    for (int i = 0; i < 4 * 3 * 3; ++i)
    {
        lstm_wh[i] = static_cast<int8_t>((i * 53) % 241 - 120);
    }
    for (int i = 0; i < 4 * 3; ++i)
    {
        lstm_b[i] = (i * 211) % 997 - 498;
    }
    const tinymind::QLSTMSequence<int8_t, 6, 3, 6> lstm = {lstm_wx, lstm_wh, lstm_b, 0, -3,
        {1 << 30, 1 << 30, 1 << 30, 1 << 30}, {0, 0, 0, 0}, {1 << 30, 1 << 30, 1 << 30, 1 << 30}, {1, 1, 1, 1},
        1 << 30, 14, 1 << 30, 18, 6, 0, 1 << 30, 22, 0};
    int8_t lstm_out[6 * 3];
    lstm.forward(ly_out, lstm_out);
    // An SVDF over the LSTM's six outputs, one frame of three at a time (TFLite's SVDF, int16 state).
    int8_t svdf_wf[4 * 3];
    int16_t svdf_wt[4 * 3];
    for (int i = 0; i < 4 * 3; ++i)
    {
        svdf_wf[i] = static_cast<int8_t>((i * 41) % 239 - 119);
        svdf_wt[i] = static_cast<int16_t>((i * 7919) % 60001 - 30000);
    }
    const int32_t svdf_b[2] = {120, -340};
    typedef tinymind::QSVDF<int8_t, int16_t, 3, 2, 2, 3> SmokeSVDF;
    const SmokeSVDF svdf = {svdf_wf, svdf_wt, svdf_b, -3, 0, -20,
        1 << 30, 2, 1 << 30, 20};
    int16_t svdf_state[SmokeSVDF::StateSize];
    svdf.reset(svdf_state);
    int8_t svdf_out[6 * 2];
    for (int t = 0; t < 6; ++t)
    {
        svdf.forward(lstm_out + 3 * t, svdf_state, svdf_out + 2 * t);
    }
    tinymind::Requantizer<int32_t, int8_t> wb_requantizer = {0, 0, 0, 0, 0};
    const bool wb_ok =
        tinymind::checkWeightBlob(wb, sizeof(wb), 0x12345678u, 12u, nullptr) == tinymind::WeightBlobStatus::Ok &&
        tinymind::weight_blob::readRequantizer(wb + tinymind::kWeightBlobHeaderSize, wb_requantizer);

    // 16x8: int16 activations, int8 weights, int64 accumulator and requantizer,
    // then a 513-entry int16 activation table.
    static const int8_t w16x8[6] = {-128, 127, 3, -7, 64, 1};
    static const int64_t b16x8[2] = {-100000, 250000};
    const tinymind::QDense<int16_t, int8_t, int64_t, int16_t, 3, 2> dense16x8 = {
        w16x8, b16x8, 0, {1 << 30, 6, 0, -32768, 32767}};
    static const int16_t x16x8[3] = {-32768, 32767, 1234};
    int16_t out16x8[2] = {0, 0};
    dense16x8.forward(x16x8, out16x8);
    static int16_t lut16[tinymind::kQActivationLUT16Size];
    for (std::size_t i = 0; i < tinymind::kQActivationLUT16Size; ++i)
    {
        lut16[i] = static_cast<int16_t>(static_cast<int32_t>(i) * 128 - 32768 + ((i == 512) ? -1 : 0));
    }
    const int16_t act16 = tinymind::qApplyLUT16(out16x8[0], lut16);

    typedef tinymind::QAttention1D<Q, Q, A, Q, Q, Q, 2, 4, 3> QAttnLinearType;
    static int8_t att_w[QAttnLinearType::TotalWeights] = {0};
    static int32_t att_b[QAttnLinearType::TotalBiases] = {0};
    QAttnLinearType qattn;
    qattn.weights = att_w;
    qattn.biases  = att_b;
    qattn.input_zero_point = 0;
    qattn.q_zero_point     = 0;
    qattn.k_zero_point     = 0;
    qattn.v_zero_point     = 0;
    qattn.kv_zero_point    = 0;
    qattn.q_requantizer  = r;
    qattn.k_requantizer  = r;
    qattn.v_requantizer  = r;
    qattn.kv_requantizer = r;
    qattn.output_requantizer = r;
    int8_t attn_in[QAttnLinearType::InputSize] = {0};
    int8_t attn_q_scratch [QAttnLinearType::QScratchSize]  = {0};
    int8_t attn_k_scratch [QAttnLinearType::KScratchSize]  = {0};
    int8_t attn_v_scratch [QAttnLinearType::VScratchSize]  = {0};
    int8_t attn_kv_scratch[QAttnLinearType::KVScratchSize] = {0};
    int8_t attn_out[QAttnLinearType::OutputSize] = {0};
    qattn.forward(attn_in,
                  attn_q_scratch, attn_k_scratch, attn_v_scratch,
                  attn_kv_scratch, attn_out);

    typedef tinymind::QAttentionSoftmax1D<Q, Q, A, Q, Q, Q, Q, 2, 4, 3>
        QAttnSoftType;
    QAttnSoftType qattn_sm;
    qattn_sm.weights = att_w;
    qattn_sm.biases  = att_b;
    qattn_sm.input_zero_point = 0;
    qattn_sm.q_zero_point     = 0;
    qattn_sm.k_zero_point     = 0;
    qattn_sm.v_zero_point     = 0;
    qattn_sm.attn_zero_point  = -128;
    qattn_sm.q_requantizer     = r;
    qattn_sm.k_requantizer     = r;
    qattn_sm.v_requantizer     = r;
    qattn_sm.score_requantizer = r;
    qattn_sm.softmax_exp_lut   = exp_lut;
    qattn_sm.attn_qmin         = -128;
    qattn_sm.attn_qmax         =  127;
    qattn_sm.output_requantizer = r;
    int8_t sm_score_scratch[QAttnSoftType::ScoreScratchSize] = {0};
    int8_t sm_attn_scratch [QAttnSoftType::AttnScratchSize]  = {0};
    int8_t sm_out[QAttnSoftType::OutputSize] = {0};
    qattn_sm.forward(attn_in,
                     attn_q_scratch, attn_k_scratch, attn_v_scratch,
                     sm_score_scratch, sm_attn_scratch, sm_out);

    typedef tinymind::QMultiHeadLinearAttention1D<
        Q, Q, A, Q, Q, Q, 2, 4, 3, 2> QMHAType;
    QMHAType qmha;
    for (size_t hi = 0; hi < QMHAType::NumHeads; ++hi)
    {
        qmha.heads[hi] = qattn;
    }
    int8_t mha_head_out[QMHAType::HeadOutScratchSize] = {0};
    int8_t mha_out[QMHAType::OutputSize] = {0};
    qmha.forward(attn_in,
                 attn_q_scratch, attn_k_scratch, attn_v_scratch,
                 attn_kv_scratch, mha_head_out, mha_out);

    // Decoder attention family (causal self + cross). Reuses att_w/att_b
    // (same 3*E*P weight / 3*P bias shape) and the existing exp_lut.
    typedef tinymind::QCausalAttention1D<Q, Q, A, Q, Q, Q, 2, 4, 3> QCausalLinType;
    QCausalLinType qcausal;
    qcausal.weights = att_w; qcausal.biases = att_b;
    qcausal.input_zero_point = 0;
    qcausal.q_zero_point = 0; qcausal.k_zero_point = 0; qcausal.v_zero_point = 0;
    qcausal.kv_zero_point = 0;
    qcausal.q_requantizer = r; qcausal.k_requantizer = r; qcausal.v_requantizer = r;
    qcausal.kv_requantizer = r; qcausal.output_requantizer = r;
    QCausalLinType::KVState causal_state;
    int8_t causal_out[QCausalLinType::OutputSize] = {0};
    qcausal.forward(attn_in, causal_state,
                    attn_q_scratch, attn_k_scratch, attn_v_scratch,
                    attn_kv_scratch, causal_out);

    typedef tinymind::QCausalAttentionSoftmax1D<Q, Q, A, Q, Q, Q, Q, 2, 4, 3>
        QCausalSoftType;
    QCausalSoftType qcausal_sm;
    qcausal_sm.weights = att_w; qcausal_sm.biases = att_b;
    qcausal_sm.input_zero_point = 0;
    qcausal_sm.q_zero_point = 0; qcausal_sm.k_zero_point = 0; qcausal_sm.v_zero_point = 0;
    qcausal_sm.attn_zero_point = -128;
    qcausal_sm.q_requantizer = r; qcausal_sm.k_requantizer = r; qcausal_sm.v_requantizer = r;
    qcausal_sm.score_requantizer = r;
    qcausal_sm.softmax_exp_lut = exp_lut;
    qcausal_sm.attn_qmin = -128; qcausal_sm.attn_qmax = 127;
    qcausal_sm.output_requantizer = r;
    QCausalSoftType::KVCache causal_cache;
    int8_t cs_score[QCausalSoftType::ScoreScratchSize] = {0};
    int8_t cs_attn [QCausalSoftType::AttnScratchSize]  = {0};
    int8_t cs_out[QCausalSoftType::OutputSize] = {0};
    qcausal_sm.forward(attn_in, causal_cache,
                       attn_q_scratch, attn_k_scratch, attn_v_scratch,
                       cs_score, cs_attn, cs_out);

    typedef tinymind::QCrossAttention1D<Q, Q, A, Q, Q, Q, 2, 2, 4, 3> QCrossLinType;
    QCrossLinType qcross;
    qcross.weights = att_w; qcross.biases = att_b;
    qcross.q_input_zero_point = 0; qcross.kv_input_zero_point = 0;
    qcross.q_zero_point = 0; qcross.k_zero_point = 0; qcross.v_zero_point = 0;
    qcross.kv_zero_point = 0;
    qcross.q_requantizer = r; qcross.k_requantizer = r; qcross.v_requantizer = r;
    qcross.kv_requantizer = r; qcross.output_requantizer = r;
    int8_t xk[QCrossLinType::KScratchSize] = {0};
    int8_t xv[QCrossLinType::VScratchSize] = {0};
    int8_t xkv[QCrossLinType::KVScratchSize] = {0};
    int8_t xq[QCrossLinType::QScratchSize] = {0};
    int8_t cross_out[2 * 3] = {0};
    qcross.forward(attn_in, attn_in, xk, xv, xkv, xq, cross_out);

    typedef tinymind::QCrossAttentionSoftmax1D<Q, Q, A, Q, Q, Q, Q, 2, 2, 4, 3>
        QCrossSoftType;
    QCrossSoftType qcross_sm;
    qcross_sm.weights = att_w; qcross_sm.biases = att_b;
    qcross_sm.q_input_zero_point = 0; qcross_sm.kv_input_zero_point = 0;
    qcross_sm.q_zero_point = 0; qcross_sm.k_zero_point = 0; qcross_sm.v_zero_point = 0;
    qcross_sm.attn_zero_point = -128;
    qcross_sm.q_requantizer = r; qcross_sm.k_requantizer = r; qcross_sm.v_requantizer = r;
    qcross_sm.score_requantizer = r;
    qcross_sm.softmax_exp_lut = exp_lut;
    qcross_sm.attn_qmin = -128; qcross_sm.attn_qmax = 127;
    qcross_sm.output_requantizer = r;
    QCrossSoftType::KVCache cross_cache;
    int8_t xcs_score[QCrossSoftType::ScoreScratchSize] = {0};
    int8_t xcs_attn [QCrossSoftType::AttnScratchSize]  = {0};
    int8_t cross_sm_out[2 * 3] = {0};
    qcross_sm.forward(attn_in, attn_in, cross_cache, xq, xcs_score, xcs_attn, cross_sm_out);

    // Diagonal state-space family (LTI + selective). Per-channel integer
    // coefficient arrays; freestanding (no LUT, gate is a clamped affine).
    static const int32_t ssm_mult[3] = {0x40000000, 0x40000000, 0x40000000};
    static const int32_t ssm_shift[3] = {0, 0, 0};
    static const int32_t ssm_gbias[3] = {0, 0, 0};
    typedef tinymind::QStateSpace1D<int8_t, int32_t, int8_t, 4, 3> QSSMType;
    QSSMType qssm;
    qssm.input_zero_point = 0; qssm.output_zero_point = 0; qssm.qmin = -128; qssm.qmax = 127;
    qssm.a_multiplier = ssm_mult; qssm.a_shift = ssm_shift;
    qssm.b_multiplier = ssm_mult; qssm.b_shift = ssm_shift;
    qssm.c_multiplier = ssm_mult; qssm.c_shift = ssm_shift;
    qssm.d_multiplier = nullptr;  qssm.d_shift = nullptr;
    QSSMType::State ssm_state;
    int8_t ssm_in[QSSMType::InputSize] = {0};
    int8_t ssm_out[QSSMType::OutputSize] = {0};
    qssm.forward(ssm_in, ssm_state, ssm_out);

    typedef tinymind::QSelectiveStateSpace1D<int8_t, int32_t, int8_t, 4, 3> QSelSSMType;
    QSelSSMType qsel;
    qsel.input_zero_point = 0; qsel.output_zero_point = 0; qsel.qmin = -128; qsel.qmax = 127;
    qsel.a_multiplier = ssm_mult; qsel.a_shift = ssm_shift;
    qsel.b_multiplier = ssm_mult; qsel.b_shift = ssm_shift;
    qsel.c_multiplier = ssm_mult; qsel.c_shift = ssm_shift;
    qsel.d_multiplier = nullptr;  qsel.d_shift = nullptr;
    qsel.gate_multiplier = ssm_mult; qsel.gate_shift = ssm_shift; qsel.gate_bias = ssm_gbias;
    QSelSSMType::State sel_state;
    int8_t sel_out[QSelSSMType::OutputSize] = {0};
    qsel.forward(ssm_in, sel_state, sel_out);

    // Quantized decision tree + GBDT ensemble (int compare + branch, no LUT).
    static const tinymind::QTreeNode<int8_t> tree_nodes[3] = {
        { 0, 0, 1, 2, 0 }, { -1, 0, -1, -1, 7 }, { -1, 0, -1, -1, -7 },
    };
    tinymind::QDecisionTree<int8_t, int8_t, 3, 2> qtree;
    qtree.nodes = tree_nodes;
    int8_t tree_x[2] = {0, 0};
    const int32_t tree_leaf = qtree.predict(tree_x);

    static const int16_t gbdt_roots[1] = {0};
    static const int16_t gbdt_classes[1] = {0};
    tinymind::QGBDT<int8_t, int8_t, 1, 2, 3, 2> qgbdt;
    qgbdt.nodes = tree_nodes; qgbdt.tree_root = gbdt_roots;
    qgbdt.tree_class = gbdt_classes; qgbdt.base_score = nullptr;
    const std::size_t gbdt_cls = qgbdt.predict(tree_x);

    // Same tree from a compile-time pool, under both evaluation policies.
    const int32_t static_inline_leaf =
        tinymind::QStaticDecisionTree<int8_t, SmokeTreePool, 2, tinymind::QTreeInlineEval>::predict(tree_x);
    const int32_t static_walk_leaf =
        tinymind::QStaticDecisionTree<int8_t, SmokeTreePool, 2, tinymind::QTreeWalkEval>::predict(tree_x);
    const int32_t static_compact_leaf =
        tinymind::QStaticDecisionTree<int8_t, SmokeTreePool, 2, tinymind::QTreeCompactEval>::predict(tree_x);
    int32_t static_gbdt_logit[1];
    tinymind::QStaticGBDT<int8_t, SmokeTreePool, 1, 2, tinymind::QTreeInlineEval>::forward(tree_x, static_gbdt_logit);

    return valueIsLive(qDenseOut[0]) && (s != 0)
        && valueIsLive(add_y[0]) && valueIsLive(mul_y[0])
        && valueIsLive(cc_out[0]) && valueIsLive(pad_out[0])
        && valueIsLive(pc_out[0])
        && valueIsLive(bn_out_buf[0])
        && valueIsLive(ln_out_buf[0])
        && valueIsLive(sm_out_buf[0])
        && valueIsLive(lstm_h[0]) && valueIsLive(lstm_c[0])
        && valueIsLive(gru_h[0])
        && valueIsLive(fft_re[0]) && valueIsLive(fft_mag[0])
        && valueIsLive(rfft_re[0]) && valueIsLive(rfft_mag[0])
        && valueIsLive(mel_out[0]) && valueIsLive(mfcc_out[0])
        && stats_out.mean == 0 && stats_out.rms == 181019 && stats_out.stddev == 181019
        && stats_out.peak == 256000 && stats_out.crest == 362 && stats_out.skewness == 0
        && stats_out.kurtosis == -256 && stats_out.zero_crossings == 4u
        && bands_out[0] == -1077 && bands_out[1] == -6033 && bands_summary.broadband == -1077
        && bands_summary.peak_bin == 2u && bands_summary.centroid == 512u
        && valueIsLive(km_score) && valueIsLive(dg_score) && valueIsLive(fg_score) && valueIsLive(re_score)
        && valueIsLive(re_wide_score) && valueIsLive(rb_out[0])
        && ug_score == 240u && ug_class == 0u && ug_prob_score == 2767u && ug_threshold == 240u
        && ug_quantile.threshold() == 240u && ug_abstained && ug_gate.rateQ16 == 4096u
        && ut_first == 6u && ut_class == 1u && ut_s.disagreement == 15077u && ut_s.drift == 24702u
        && ut_s.flips == 65536u && ut_s.confidence == 23912u && ut_default == 124u && ut_fitted == 168u
        && mf_logs[0] == 499 && mf_logs[1] == 551 && mf_features[0] == 63 && mf_features[1] == 82
        && gMicroFrontend.noise()[0] == 38066u && gMicroFrontend.noise()[1] == 189748u
        && fomo_n == 1u && fomo_found[0].cells == 2u && fomo_found[0].score == 100
        && fomo_found[0].y == 220u && fomo_found[0].x == 476u
        && valueIsLive(i4_out[0])
        && valueIsLive(pal_out[0])
        && det_out.count == 2u && det_out.classes[0] == 0 && det_out.boxes[1].ymin > 0.5f
        && wb_ok && wb_requantizer.shift == 2
        && valueIsLive(cat_out[9])
        && valueIsLive(elt_reduced[3]) && valueIsLive(elt_index[0])
        && valueIsLive(rs_out[35]) && valueIsLive(ly_out[35]) && valueIsLive(lstm_out[17]) && valueIsLive(svdf_out[11]) && valueIsLive(tta_out[3]) && tta.scaleQ16(0) > 65536u
        && valueIsLive(gc_out[31])
        && valueIsLive(tc_out[127])
        && valueIsLive(out16x8[1]) && valueIsLive(act16)
        && valueIsLive(attn_out[0])
        && valueIsLive(sm_out[0])
        && valueIsLive(mha_out[0])
        && valueIsLive(causal_out[0])
        && valueIsLive(cs_out[0])
        && valueIsLive(cross_out[0])
        && valueIsLive(cross_sm_out[0])
        && valueIsLive(ssm_out[0])
        && valueIsLive(sel_out[0])
        && (tree_leaf == 7)
        && (gbdt_cls == 0u)
        && (static_inline_leaf == 7) && (static_walk_leaf == 7) && (static_compact_leaf == 7)
        && (static_gbdt_logit[0] == 7);
}
int32_t gIntegerBridgeSink[2];

// Pure-integer Q <-> int8 bridge. Must compile at QUANT=1 FLOAT=0 STD=0:
// no <cmath>, no quantizeMultiplier (which is FLOAT && STD gated). Params
// are passed as raw int32 triples — host-side helpers
// buildAffineToQValueIntParams / buildQValueToAffineIntParams compute them
// at calibration time and the deployable target consumes them as data.
bool exerciseIntegerBridges()
{
    typedef int8_t I8;

    tinymind::AffineToQValueIntParams<Q88> a2q;
    a2q.multiplier = static_cast<int32_t>(0x40000000); // Q0.31 = 0.5
    a2q.shift = -8;                                    // ratio = 128
    a2q.zero_point = -3;

    const Q88 fromI8 = tinymind::affineToQValueInt<Q88, I8>(static_cast<I8>(10), a2q);

    tinymind::QValueToAffineIntParams<Q88> q2a;
    q2a.multiplier = static_cast<int32_t>(0x40000000);
    q2a.shift = 7;                                     // ratio = 1/256
    q2a.zero_point = -3;
    q2a.qmin = -128;
    q2a.qmax = 127;

    const Q88 qv = Q88(static_cast<Q88::FullWidthValueType>(0x0180)); // 1.5
    const I8 toI8 = tinymind::qValueToAffineInt<Q88, I8>(qv, q2a);

    // Smoke test cares only that the bridge compiled and ran. Use the
    // same array-self-compare idiom the QUANT pipeline above relies on.
    gIntegerBridgeSink[0] = static_cast<int32_t>(fromI8.getValue());
    gIntegerBridgeSink[1] = static_cast<int32_t>(toI8);
    return valueIsLive(gIntegerBridgeSink[0])
        && valueIsLive(gIntegerBridgeSink[1]);
}
#endif // TINYMIND_ENABLE_QUANTIZATION

#if TINYMIND_ENABLE_FLOAT
// Phase 9 bridges. Exercise float -> QValue -> int8 affine -> QValue ->
// float round-trip and (when FP16 is on) fp16/bf16 storage. Must compile
// freestanding at FLOAT=1 STD=0 — no <cmath>, no <type_traits>.
bool exerciseBridges()
{
    typedef int8_t I8;
    const float scale = 0.05f;
    const int32_t zp = -3;

    const I8 q = tinymind::affineQuantize<I8>(1.25f, scale, zp, -128, 127);
    const float deq = tinymind::affineDequantize<I8>(q, scale, zp);

    const Q88 qv = tinymind::floatToQValue<Q88>(0.75f);
    const float as_f = tinymind::qValueToFloat<Q88>(qv);
    const I8 qv_to_i8 = tinymind::qValueToAffine<Q88, I8>(qv, scale, zp, -128, 127);
    const Q88 back = tinymind::affineToQValue<Q88, I8>(qv_to_i8, scale, zp);

    bool ok = valueIsLive(deq) && valueIsLive(as_f) && (back.getValue() == back.getValue());
#if TINYMIND_ENABLE_FP16
    const tinymind::fp16_t h = tinymind::floatToFp16(2.5f);
    const float h_back = tinymind::fp16ToFloat(h);

    const tinymind::bf16_t b = tinymind::floatToBf16(2.5f);
    const float b_back = tinymind::bf16ToFloat(b);

    const I8 h_to_i8 = tinymind::fp16ToAffineI8(h, scale, zp, -128, 127);
    const tinymind::fp16_t h_round = tinymind::affineI8ToFp16(h_to_i8, scale, zp);

    const I8 b_to_i8 = tinymind::bf16ToAffineI8(b, scale, zp, -128, 127);
    const tinymind::bf16_t b_round = tinymind::affineI8ToBf16(b_to_i8, scale, zp);

    // Compare against pre-quant fp16/bf16 bit patterns; bits should be
    // close after the affine round-trip.
    ok = ok && valueIsLive(h_back) && valueIsLive(b_back)
            && (h_round.bits != 0xFFFFu) && (b_round.bits != 0xFFFFu);
#endif
    return ok;
}

// Float pipeline: layers that do not call SquareRootApproximation<float> (so
// they are safe at FLOAT=1, STD=0). This catches accidental <cmath> leaks via
// the float-as-ValueType code paths.
typedef tinymind::Conv1D<float, 16, 3, 1, 4>                                       Conv1FloatType;
typedef tinymind::MaxPool1D<float, Conv1FloatType::OutputLength, 2, 2, 4>          Pool1FloatType;
typedef tinymind::Conv2D<float, 8, 8, 1, 3, 3, 1, 1, 2>                            Conv2FloatType;
typedef tinymind::MaxPool2D<float, Conv2FloatType::OutputHeight,
                                   Conv2FloatType::OutputWidth, 2, 2, 2>           Pool2FloatType;
typedef tinymind::Dropout<float, 4, 25>                                            DropFloatType;

float fInput1d[16];
float fConv1Out[Conv1FloatType::OutputSize];
float fPool1Out[Pool1FloatType::OutputSize];
float fInput2d[8 * 8];
float fConv2Out[Conv2FloatType::OutputSize];
float fPool2Out[Pool2FloatType::OutputSize];
float fDropIn[4];
float fDropOut[4];

Conv1FloatType gConv1f;
Pool1FloatType gPool1f;
Conv2FloatType gConv2f;
Pool2FloatType gPool2f;
DropFloatType  gDropf;

void clearFloat(float* p, size_t n)
{
    for (size_t i = 0; i < n; ++i)
    {
        p[i] = 0.0f;
    }
}
#endif // TINYMIND_ENABLE_FLOAT

// Forward-mode autodiff over a fixed-point input. Dual<QValue> needs only the
// value type's arithmetic, so it must build and run in the freestanding corner
// (no FLOAT, no STD, no <cmath>). f(x)=x*x+x at x=2 -> value 6, deriv 2x+1 = 5,
// both exact in Q8.8.
bool exerciseDual()
{
    tinymind::Dual<Q88> x(Q88(2, 0), Q88(1, 0));
    tinymind::Dual<Q88> y = (x * x) + x;
    return (y.value == Q88(6, 0)) && (y.deriv == Q88(5, 0));
}

} // namespace

int main()
{
    clearTo(input1d, 16, 0);
    clearTo(input2d, 8 * 8, 0);

    gConv1.forward(input1d, conv1Out);
    gPool1.forward(conv1Out, pool1Out);
    gUpNearest1.forward(pool1Out, upNearest1Out);
    gUpLinear1.forward(pool1Out, upLinear1Out);

    gConv2.forward(input2d, conv2Out);
    gPool2.forward(conv2Out, pool2Out);
    gDw.forward(pool2Out, dwOut);
    gPw.forward(dwOut, pwOut);
    gGap.forward(pwOut, gapOut);

    clearTo(bnIn, 4, 0);
    gBn.forward(bnIn, bnOut);

    // Dropout drops in every corner, with no C library behind it: 16 passes
    // of 4 values at 25% leave every value alone once in 10^8 runs.
    size_t dropped = 0;
    for (size_t pass = 0; pass < 16; ++pass)
    {
        gDrop.forward(bnOut, dropOut);
        for (size_t i = 0; i < 4; ++i)
        {
            dropped += gDrop.getMask(i) ? 0u : 1u;
        }
    }
    gDrop.setTraining(false);
    gDrop.forward(bnOut, dropOut);

    Q88 attIn[AttType::InputSize];
    clearTo(attIn, AttType::InputSize, 0);
    gAtt.forward(attIn, attOut);

    const Q88 v = exerciseValueConverter();

    // ValueConverter<Q88,Q88> on Q88(1,0) must round-trip to a non-zero raw value.
    // gapOut[0] must equal itself (rules out ValueType being something exotic).
    bool ok = (v.getValue() != 0) && valueIsLive(gapOut[0]) &&
              (dropped != 0u) && (dropped != 64u);

    ok = ok && exerciseDual();
    ok = ok && exerciseAnfis();
    ok = ok && exerciseHeads();
    ok = ok && exerciseNarrowFormat();
    ok = ok && exerciseWeightsFromArray();

#if TINYMIND_ENABLE_QUANTIZATION
    ok = ok && exerciseQuantPipeline();
    ok = ok && exerciseQAnfis();
    ok = ok && exerciseIntegerBridges();
#endif

#if TINYMIND_ENABLE_FLOAT
    clearFloat(fInput1d, 16);
    clearFloat(fInput2d, 8 * 8);
    clearFloat(fDropIn, 4);

    gConv1f.forward(fInput1d, fConv1Out);
    gPool1f.forward(fConv1Out, fPool1Out);
    gConv2f.forward(fInput2d, fConv2Out);
    gPool2f.forward(fConv2Out, fPool2Out);
    gDropf.setTraining(false);
    gDropf.forward(fDropIn, fDropOut);

    ok = ok && valueIsLive(fPool1Out[0]) && valueIsLive(fPool2Out[0])
            && valueIsLive(fDropOut[0]);

    ok = ok && exerciseBridges();
#endif

    return ok ? 0 : 1;
}
