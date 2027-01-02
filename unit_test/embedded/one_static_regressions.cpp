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

// Q formats that cannot represent 1 (cpp/constants.hpp), driven by the
// one_static_regressions make target.
//
// In a signed format whose only integer bit is the sign, the bit pattern of 1.0
// is -1.0. Every bias was then added with the wrong sign, Q-learning ignored
// every learning rate and discount factor, and the derivative of ReLU and of the
// linear activation was -1, so training moved the weights the wrong way. A few
// layers need a larger whole number, which wraps the same way in a format too
// narrow for it: the cap of a capped ReLU, the grid and the degree of a KAN's
// spline and the limit of the generalized bell membership function. The
// constants of a training policy (a clip bound, a decay, Adam's betas) are
// template integers, and wrapped the same way: a bound of 200 in Q8.8 was -56.
//
// Built clean, it checks the narrowest formats that hold each number, and that a
// Q1.15 type still builds where nothing needs a 1. Each ONE_BAD=n build uses a
// number in a format without it and must be refused with the message in the
// Makefile's list.

#include "qformat.hpp"
#include "constants.hpp"
#include "activationFunctions.hpp"
#include "adam.hpp"
#include "anfis.hpp"
#include "batchnorm.hpp"
#include "binarylayer.hpp"
#include "bspline.hpp"
#include "dualmath.hpp"
#include "fft1d.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "gradientClipping.hpp"
#include "kan.hpp"
#include "kanTransferFunctions.hpp"
#include "learningRateSchedule.hpp"
#include "neuralnet.hpp"
#include "qlearn.hpp"
#include "rmsprop.hpp"
#include "ternarylayer.hpp"
#include "upsample1d.hpp"
#include "weightDecay.hpp"

namespace
{
    typedef tinymind::QValue<1, 15, true> Q1_15;
    typedef tinymind::QValue<1, 15, true, tinymind::TruncatePolicy, tinymind::MinMaxSaturatePolicy> SatQ1_15;
    typedef tinymind::QValue<1, 31, true> Q1_31;
    typedef tinymind::QValue<2, 14, true> Q2_14;
    typedef tinymind::QValue<3, 13, true> Q3_13;
    typedef tinymind::QValue<4, 12, true> Q4_12;
    typedef tinymind::QValue<7, 9, true> Q7_9;
    typedef tinymind::QValue<7, 1, true> Q7_1;
    typedef tinymind::QValue<6, 2, true> Q6_2;
    typedef tinymind::QValue<8, 8, true> Q8_8;
    typedef tinymind::QValue<1, 15, false> UQ1_15;
    typedef tinymind::QValue<0, 16, false> UQ0_16;

    // The rate a learner keeps when it is set to the raw value given.
    template<typename ValueType>
    bool keepsRates(const typename ValueType::FullWidthValueType raw)
    {
        tinymind::DefaultLearningPolicy<ValueType> policy;
        ValueType rate;
        rate.setValue(raw);
        policy.setLearningRate(rate);
        policy.setDiscountFactor(rate);

        return (policy.getLearningRate().getValue() == raw) && (policy.getDiscountFactor().getValue() == raw);
    }

    template<typename ValueType>
    ValueType reluDerivative()
    {
        ValueType half;
        half.setValue(static_cast<typename ValueType::FullWidthValueType>(1) << (ValueType::NumberOfFractionalBits - 1));

        return tinymind::ReluActivationPolicy<ValueType>::activationFunctionDerivative(half);
    }

    template<typename ValueType>
    ValueType linearDerivative()
    {
        return tinymind::LinearActivationPolicy<ValueType>::activationFunctionDerivative(ValueType(0));
    }

    bool reluStillBuildsInQ1_15()
    {
        Q1_15 half;
        half.setValue(1 << 14);

        return tinymind::ReluActivationPolicy<Q1_15>::activationFunction(half) == half;
    }

    template<typename ValueType>
    ValueType fraction(const unsigned numerator, const unsigned bits)
    {
        ValueType value;
        value.setValue(static_cast<typename ValueType::FullWidthValueType>(numerator) << (ValueType::NumberOfFractionalBits - bits));

        return value;
    }

    template<typename ValueType>
    struct ZeroWeights
    {
        static ValueType generateRandomWeight()
        {
            return ValueType(0);
        }
    };

    // 0.5 * 0.5 * 0.5 with an output bias of 0.25 is 0.375.
    template<typename ValueType>
    bool biasIsAdded()
    {
        typedef tinymind::LinearActivationPolicy<ValueType> Linear;
        typedef tinymind::FixedPointTransferFunctions<ValueType, ZeroWeights<ValueType>, Linear, Linear> TransferFunctions;
        static tinymind::MultilayerPerceptron<ValueType, 1, 1, 1, 1, TransferFunctions> network;
        const ValueType input[1] = {fraction<ValueType>(1, 1)};
        ValueType output[1];

        network.setInputLayerWeightForNeuronAndConnection(0, 0, fraction<ValueType>(1, 1));
        network.setInputLayerBiasWeightForConnection(0, ValueType(0));
        network.setHiddenLayerWeightForNeuronAndConnection(0, 0, 0, fraction<ValueType>(1, 1));
        network.setHiddenLayerBiasNeuronWeightForConnection(0, 0, fraction<ValueType>(1, 2));
        network.feedForward(&input[0]);
        network.getLearnedValues(&output[0]);

        return output[0] == fraction<ValueType>(3, 3);
    }

    // The storage an adaptive optimizer reads and writes, for one weight.
    template<typename ValueType>
    struct OneWeight
    {
        ValueType getSecondMomentForNeuronAndConnection(const size_t, const size_t) const { return ValueType(0); }
        void setSecondMomentForNeuronAndConnection(const size_t, const size_t, const ValueType&) {}
        ValueType getWeightForNeuronAndConnection(const size_t, const size_t) const { return weight; }
        void setWeightForNeuronAndConnection(const size_t, const size_t, const ValueType& value) { weight = value; }

        ValueType weight;
    };

    template<typename ValueType>
    bool rmsPropMovesTheWeight()
    {
        tinymind::RmsPropOptimizer<ValueType> optimizer;
        OneWeight<ValueType> layer = {ValueType(0)};
        optimizer.template updateWeights<OneWeight<ValueType> >(layer, 0, 0, fraction<ValueType>(1, 1), fraction<ValueType>(1, 2));

        return ValueType(0) < layer.weight;
    }

    template<typename ValueType>
    bool binaryWeightIsOne()
    {
        static tinymind::BinaryDense<ValueType, 1, 1> layer;
        layer.setLatentWeight(0, 0, fraction<ValueType>(1, 1));
        layer.binarizeWeights();

        return ValueType(0) < layer.getBinaryWeight(0, 0);
    }

    template<typename ValueType>
    bool ternaryWeightIsOne()
    {
        static tinymind::TernaryDense<ValueType, 1, 1> layer;
        layer.setLatentWeight(0, 0, fraction<ValueType>(1, 1));
        layer.ternarizeWeights();

        return ValueType(0) < layer.getTernaryWeightValue(0, 0);
    }

    template<typename ValueType>
    bool batchNormStartsAtOne()
    {
        static tinymind::BatchNorm1D<ValueType, 1> layer;

        return ValueType(0) < layer.getGamma(0);
    }

    // Two outputs per input: the deltas of a constant output add up to 2 of
    // them for each input.
    template<typename ValueType>
    bool upsampleSharesTheDelta()
    {
        static tinymind::UpsampleLinear1D<ValueType, 2, 2> layer;
        const ValueType eighth = fraction<ValueType>(1, 3);
        const ValueType deltas[4] = {eighth, eighth, eighth, eighth};
        ValueType inputDeltas[2];
        layer.backward(&deltas[0], &inputDeltas[0]);

        return (inputDeltas[0] + inputDeltas[1]) == fraction<ValueType>(1, 1);
    }

    // At its center the membership is 1.
    template<typename ValueType>
    bool bellPeaksAtOne()
    {
        const ValueType parameters[2] = {fraction<ValueType>(1, 1), ValueType(0)};

        return tinymind::GeneralizedBellMembershipFunction<ValueType>::evaluate(&parameters[0], ValueType(0)) ==
               fraction<ValueType>(1, 0);
    }

    template<typename ValueType, int Cap>
    bool cappedReluIsIdentityBelowTheCap()
    {
        const ValueType half = fraction<ValueType>(1, 1);

        return tinymind::CappedReluActivationPolicy<ValueType, Cap>::activationFunction(half) == half;
    }

    // Knots 1/GridSize of the range apart.
    template<typename ValueType, size_t GridSize>
    bool knotsAreEvenlySpaced()
    {
        static tinymind::UniformKnotVector<ValueType, GridSize, 1> grid;
        grid.initialize(ValueType(0), fraction<ValueType>(1, 0));

        return (grid.knots[1] == ValueType(0)) && (ValueType(0) < grid.knots[2]) && (grid.knots[2] < grid.knots[3]);
    }

    template<typename ValueType, std::size_t BatchSize = 1>
    std::size_t kanSize()
    {
        typedef tinymind::KanTransferFunctions<ValueType, ZeroWeights<ValueType>, 1> TransferFunctions;
        static tinymind::KolmogorovArnoldNetwork<ValueType, 1, 1, 1, 1, TransferFunctions, BatchSize != 1, BatchSize, 1, 1> network;

        return sizeof(network);
    }

    template<typename ValueType>
    bool twoIsPositive()
    {
        return ValueType(0) < tinymind::DualScalarMath<ValueType>::two();
    }

    // A bound is the value at which clipping starts.
    template<typename ValueType, int Integer, unsigned long long Fraction>
    bool clipsAtTheBound()
    {
        const ValueType largest = ValueType::fromRaw(ValueType::QFormatMaxValue());

        return tinymind::GradientClipByValue<ValueType, Integer, Fraction>::clip(largest) ==
               ValueType(static_cast<typename ValueType::FixedPartFieldType>(Integer), static_cast<typename ValueType::FractionalPartFieldType>(Fraction));
    }

    template<typename ValueType, int Integer, unsigned long long Fraction>
    bool decayShrinksTheWeight()
    {
        const ValueType weight = fraction<ValueType>(1, 1);

        return tinymind::L2WeightDecay<ValueType, Integer, Fraction>::applyDecay(weight, fraction<ValueType>(1, 1)) < weight;
    }

    template<typename ValueType, int Integer, unsigned long long Fraction>
    bool scheduleLowersTheRate()
    {
        tinymind::StepDecaySchedule<ValueType, 1, Integer, Fraction> schedule;
        const ValueType rate = fraction<ValueType>(1, 1);

        return schedule.step(rate) < rate;
    }

    template<typename ValueType, size_t SplineDegree>
    bool constantSplineIsFlat()
    {
        typedef tinymind::UniformKnotVector<ValueType, 2, SplineDegree> Grid;
        static Grid grid;
        ValueType coefficients[2 + SplineDegree];
        grid.initialize(ValueType(0), fraction<ValueType>(1, 0));
        for (size_t i = 0; i < 2 + SplineDegree; ++i)
        {
            coefficients[i] = fraction<ValueType>(1, 1);
        }

        return tinymind::DeBoorEvaluator<ValueType, SplineDegree>::evaluateSplineDerivative(&coefficients[0], &grid.knots[0], 2 + SplineDegree, fraction<ValueType>(1, 2)) == ValueType(0);
    }

    template<typename ValueType>
    bool transformRuns()
    {
        static tinymind::FFT1D<ValueType, 2> fft;
        ValueType re[2] = {ValueType(0), ValueType(0)};
        ValueType im[2] = {ValueType(0), ValueType(0)};
        fft.forward(&re[0], &im[0]);

        return re[0] == ValueType(0);
    }

#if !defined(ONE_BAD)
    const bool bad = false;
#elif ONE_BAD == 1
    const bool bad = keepsRates<Q1_15>(1 << 14);
#elif ONE_BAD == 2
    const bool bad = keepsRates<SatQ1_15>(1 << 14);
#elif ONE_BAD == 3
    const bool bad = keepsRates<Q1_31>(1 << 30);
#elif ONE_BAD == 4
    const bool bad = (reluDerivative<Q1_15>() == Q1_15(0));
#elif ONE_BAD == 5
    const bool bad = (linearDerivative<Q1_31>() == Q1_31(0));
#elif ONE_BAD == 6
    const bool bad = (tinymind::Constants<UQ0_16>::one() == UQ0_16(0));
#elif ONE_BAD == 7
    const bool bad = biasIsAdded<Q1_15>();
#elif ONE_BAD == 8
    const std::size_t bad = tinymind::AdamOptimizer<Q1_15>().getTimestep();
#elif ONE_BAD == 9
    const bool bad = rmsPropMovesTheWeight<Q1_15>();
#elif ONE_BAD == 10
    const bool bad = binaryWeightIsOne<Q1_15>();
#elif ONE_BAD == 11
    const bool bad = ternaryWeightIsOne<Q1_15>();
#elif ONE_BAD == 12
    const bool bad = batchNormStartsAtOne<Q1_15>();
#elif ONE_BAD == 13
    const bool bad = upsampleSharesTheDelta<Q1_15>();
#elif ONE_BAD == 14
    const bool bad = (tinymind::anfis_detail::one<Q1_15>() == Q1_15(0));
#elif ONE_BAD == 15
    const bool bad = (tinymind::EluActivationPolicy<Q1_15>::activationFunctionDerivative(Q1_15(0)) == Q1_15(0));
#elif ONE_BAD == 16
    const bool bad = (tinymind::detail::GeluScale<Q1_15>::value() == Q1_15(0));
#elif ONE_BAD == 17
    const bool bad = cappedReluIsIdentityBelowTheCap<Q3_13, 4>();
#elif ONE_BAD == 18
    const bool bad = bellPeaksAtOne<Q7_9>();
#elif ONE_BAD == 19
    const bool bad = knotsAreEvenlySpaced<Q4_12, 8>();
#elif ONE_BAD == 20
    const std::size_t bad = kanSize<Q2_14>();
#elif ONE_BAD == 21
    const bool bad = twoIsPositive<Q2_14>();
#elif ONE_BAD == 22
    const bool bad = clipsAtTheBound<Q8_8, 128, 0>();
#elif ONE_BAD == 23
    const bool bad = clipsAtTheBound<Q8_8, 1, 256>();
#elif ONE_BAD == 24
    const bool bad = decayShrinksTheWeight<Q8_8, -1, 0>();
#elif ONE_BAD == 25
    const bool bad = scheduleLowersTheRate<Q8_8, 0, 256>();
#elif ONE_BAD == 26
    const std::size_t bad = tinymind::AdamOptimizer<Q8_8, 0, 256>().getTimestep();
#elif ONE_BAD == 27
    const std::size_t bad = tinymind::RmsPropOptimizer<Q8_8, 0, 256>().getTimestep();
#elif ONE_BAD == 28
    const bool bad = constantSplineIsFlat<Q3_13, 4>();
#elif ONE_BAD == 29
    const bool bad = transformRuns<UQ1_15>();
#elif ONE_BAD == 30
    const std::size_t bad = kanSize<Q3_13, 2>();
#elif ONE_BAD == 31
    const bool bad = (tinymind::DefaultNetworkInitializer<Q7_1>::initialLearningRate() == Q7_1(0));
#elif ONE_BAD == 32
    const bool bad = (tinymind::DefaultNetworkInitializer<float>::initialLearningRate() == 0.0f);
#endif
}

int main()
{
    // 0.5 and 1 are rates; 1 + 1 LSB is not.
    const bool ok = keepsRates<Q2_14>(1 << 13) && keepsRates<Q2_14>(1 << 14) && !keepsRates<Q2_14>((1 << 14) + 1) &&
                    keepsRates<UQ1_15>(1u << 15) && !keepsRates<UQ1_15>((1u << 15) + 1u) &&
                    (reluDerivative<Q2_14>().getValue() == (1 << 14)) &&
                    (linearDerivative<Q2_14>().getValue() == (1 << 14)) &&
                    reluStillBuildsInQ1_15() && biasIsAdded<Q2_14>() &&
                    (tinymind::AdamOptimizer<Q2_14>().getTimestep() == 0u) && rmsPropMovesTheWeight<Q8_8>() &&
                    binaryWeightIsOne<Q2_14>() && ternaryWeightIsOne<Q2_14>() && batchNormStartsAtOne<Q2_14>() &&
                    upsampleSharesTheDelta<Q2_14>() && bellPeaksAtOne<Q8_8>() &&
                    cappedReluIsIdentityBelowTheCap<Q3_13, 3>() && knotsAreEvenlySpaced<Q4_12, 7>() &&
                    (kanSize<Q3_13>() > 0u) && twoIsPositive<Q3_13>() &&
                    clipsAtTheBound<Q8_8, 127, 254>() && clipsAtTheBound<Q8_8, 1, 255>() &&
                    decayShrinksTheWeight<Q8_8, 0, 255>() && scheduleLowersTheRate<Q8_8, 0, 255>() &&
                    (tinymind::AdamOptimizer<Q8_8, 0, 255>().getTimestep() == 0u) &&
                    constantSplineIsFlat<Q3_13, 3>() && transformRuns<Q1_15>() &&
                    (tinymind::DefaultNetworkInitializer<Q6_2>::initialLearningRate().getValue() == 1) &&
                    (tinymind::DefaultNetworkInitializer<Q7_1>::initialMomentumRate().getValue() == 1) &&
                    (tinymind::DefaultNetworkInitializer<Q6_2>::initialAccelerationRate().getValue() == 0) && !bad;

    return ok ? 0 : 1;
}
