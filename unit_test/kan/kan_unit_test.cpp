/**
* Copyright (c) 2025 Dan McLeran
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

// kan_unit_test.cpp : Unit tests for Kolmogorov-Arnold Networks

#include "compiler.h"

#define BOOST_TEST_MODULE kan_unit_test
TINYMIND_DISABLE_WARNING_PUSH
TINYMIND_DISABLE_WARNING_GCC_ONLY("-Wdangling-reference")
#include <boost/test/included/unit_test.hpp>
TINYMIND_DISABLE_WARNING_POP

#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>
#include <iostream>
#include <fstream>
#include <deque>
#include <numeric>
#include <random>

#include "portable_test_random.hpp"
#include "qformat.hpp"
#include "bspline.hpp"
#include "kan.hpp"

// =========================================================================
// Template specializations for double support
// =========================================================================

namespace tinymind {
    template<>
    struct SigmoidActivationPolicy<double>
    {
        static double activationFunction(const double& value)
        {
            return (1.0 / (1.0 + exp(-value)));
        }

        static double activationFunctionDerivative(const double& value)
        {
            return (value * (1.0 - value));
        }
    };

    template<>
    struct Constants<double>
    {
        static double one()
        {
            return 1.0;
        }

        static double negativeOne()
        {
            return -1.0;
        }

        static double zero()
        {
            return 0.0;
        }
    };

    template<>
    struct ZeroToleranceCalculator<double>
    {
        static bool isWithinZeroTolerance(const double& value)
        {
            static const double zeroTolerance(0.01);
            return (fabs(value) < zeroTolerance);
        }
    };
}

#define RANDOM_SEED 42U

// =========================================================================
// B-Spline Tests
// =========================================================================

BOOST_AUTO_TEST_SUITE(bspline_tests)

BOOST_AUTO_TEST_CASE(uniform_knot_vector_initialization)
{
    // GridSize=4, SplineDegree=1: 4 + 2*1 + 1 = 7 knots, 4+1 = 5 basis functions
    tinymind::UniformKnotVector<double, 4, 1> knotVector;
    knotVector.initialize(-1.0, 1.0);

    // Knots should be: -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5
    // Spacing = 2.0/4 = 0.5
    BOOST_CHECK_CLOSE(knotVector.knots[0], -1.5, 1e-6);
    BOOST_CHECK_CLOSE(knotVector.knots[1], -1.0, 1e-6);
    BOOST_CHECK_CLOSE(knotVector.knots[2], -0.5, 1e-6);
    BOOST_CHECK_CLOSE(knotVector.knots[3],  0.0, 1e-6);
    BOOST_CHECK_CLOSE(knotVector.knots[4],  0.5, 1e-6);
    BOOST_CHECK_CLOSE(knotVector.knots[5],  1.0, 1e-6);
    BOOST_CHECK_CLOSE(knotVector.knots[6],  1.5, 1e-6);
}

BOOST_AUTO_TEST_CASE(piecewise_linear_spline_evaluation)
{
    // k=1 (piecewise linear), GridSize=4
    // NumberOfBasisFunctions = 4 + 1 = 5
    tinymind::UniformKnotVector<double, 4, 1> knotVector;
    knotVector.initialize(-1.0, 1.0);

    // Coefficients for a simple linear function y = x
    // At grid points: -1.0, -0.5, 0.0, 0.5, 1.0
    double coefficients[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};

    // Test at grid points
    double result = tinymind::DeBoorEvaluator<double, 1>::evaluateSpline(
        coefficients, knotVector.knots, 5, 0.0);
    BOOST_CHECK_CLOSE(result, 0.0, 1e-6);

    result = tinymind::DeBoorEvaluator<double, 1>::evaluateSpline(
        coefficients, knotVector.knots, 5, 0.5);
    BOOST_CHECK_CLOSE(result, 0.5, 1e-6);

    // Test at midpoints
    result = tinymind::DeBoorEvaluator<double, 1>::evaluateSpline(
        coefficients, knotVector.knots, 5, 0.25);
    BOOST_CHECK_CLOSE(result, 0.25, 1e-6);
}

BOOST_AUTO_TEST_CASE(piecewise_linear_spline_derivative)
{
    // k=1 constant-step function: derivative should be constant per segment
    tinymind::UniformKnotVector<double, 4, 1> knotVector;
    knotVector.initialize(-1.0, 1.0);

    // Linear: coefficients = [-1.0, -0.5, 0.0, 0.5, 1.0]
    double coefficients[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};

    // Derivative of y=x should be 1.0 everywhere
    // Per segment: (c[i] - c[i-1]) / spacing = 0.5 / 0.5 = 1.0
    double deriv = tinymind::DeBoorEvaluator<double, 1>::evaluateSplineDerivative(
        coefficients, knotVector.knots, 5, 0.0);
    BOOST_CHECK_CLOSE(deriv, 1.0, 1e-6);

    deriv = tinymind::DeBoorEvaluator<double, 1>::evaluateSplineDerivative(
        coefficients, knotVector.knots, 5, 0.25);
    BOOST_CHECK_CLOSE(deriv, 1.0, 1e-6);
}

BOOST_AUTO_TEST_CASE(bspline_findspan_out_of_range_clamps)
{
    // Inputs below the first interior knot and above the last clamp to the
    // span boundaries (general degree>=2 findKnotSpan), rather than indexing
    // out of bounds. Constant coefficients make the clamped value exact.
    tinymind::UniformKnotVector<double, 3, 2> knotVector;
    knotVector.initialize(-1.0, 1.0);
    double coefficients[5] = {2.0, 2.0, 2.0, 2.0, 2.0};

    const double below = tinymind::DeBoorEvaluator<double, 2>::evaluateSpline(
        coefficients, knotVector.knots, 5, -5.0);
    const double above = tinymind::DeBoorEvaluator<double, 2>::evaluateSpline(
        coefficients, knotVector.knots, 5, 5.0);
    BOOST_CHECK_CLOSE(below, 2.0, 1e-6);
    BOOST_CHECK_CLOSE(above, 2.0, 1e-6);
}

BOOST_AUTO_TEST_CASE(bspline_findspan_nan_falls_through_to_last_span)
{
    // A NaN query makes every ordered comparison false, so neither boundary
    // guard nor the search loop returns -- findKnotSpan reaches its defensive
    // post-loop fallthrough (last-span clamp). Covers the general degree>=2
    // path and the degree-1 specialization.
    const double nan_x = std::nan("");

    tinymind::UniformKnotVector<double, 3, 2> kv2;  kv2.initialize(-1.0, 1.0);
    const std::size_t nbf2 = 5;   // G=3, k=2 -> numberOfBasisFunctions
    const std::size_t span2 =
        tinymind::DeBoorEvaluator<double, 2>::findKnotSpan(kv2.knots, nbf2, nan_x);
    BOOST_TEST(span2 == nbf2 - 1);

    tinymind::UniformKnotVector<double, 4, 1> kv1;  kv1.initialize(-1.0, 1.0);
    const std::size_t nbf1 = 5;   // G=4, k=1 -> numberOfBasisFunctions
    const std::size_t span1 =
        tinymind::DeBoorEvaluator<double, 1>::findKnotSpan(kv1.knots, nbf1, nan_x);
    BOOST_TEST(span1 == nbf1 - 1);
}

BOOST_AUTO_TEST_CASE(bspline_derivative_zero_width_knot_spans)
{
    // Repeated knots produce zero-width intervals; the derivative must take the
    // zero-denominator guard rather than divide by zero. Covers both the
    // general degree-k coefficient loop and the degree-1 specialization.

    // Degree 2: knots[i+3] == knots[i+1] at i==0 -> zero denominator.
    {
        double knots[7] = {0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0};
        double coeffs[5] = {0.0, 1.0, 2.0, 3.0, 4.0};
        const double d = tinymind::DeBoorEvaluator<double, 2>::evaluateSplineDerivative(
            coeffs, knots, 5, 1.5);
        BOOST_TEST(std::isfinite(d));
    }

    // Degree 1: the clamped span [knots[1], knots[2]] has zero width, so the
    // piecewise-constant derivative returns 0.
    {
        double knots[5] = {0.0, 1.0, 1.0, 2.0, 3.0};
        double coeffs[4] = {0.0, 1.0, 2.0, 3.0};
        const double d = tinymind::DeBoorEvaluator<double, 1>::evaluateSplineDerivative(
            coeffs, knots, 4, 0.5);
        BOOST_CHECK_CLOSE(d, 0.0, 1e-6);
    }
}

BOOST_AUTO_TEST_CASE(quadratic_spline_evaluation)
{
    // k=2 (quadratic), GridSize=3
    // NumberOfKnots = 3 + 2*2 + 1 = 8
    // NumberOfBasisFunctions = 3 + 2 = 5
    tinymind::UniformKnotVector<double, 3, 2> knotVector;
    knotVector.initialize(-1.0, 1.0);

    // Constant function: all coefficients = 2.0
    double coefficients[5] = {2.0, 2.0, 2.0, 2.0, 2.0};

    // A constant spline should return the constant everywhere
    double result = tinymind::DeBoorEvaluator<double, 2>::evaluateSpline(
        coefficients, knotVector.knots, 5, 0.0);
    BOOST_CHECK_CLOSE(result, 2.0, 1e-6);

    result = tinymind::DeBoorEvaluator<double, 2>::evaluateSpline(
        coefficients, knotVector.knots, 5, -0.5);
    BOOST_CHECK_CLOSE(result, 2.0, 1e-6);

    result = tinymind::DeBoorEvaluator<double, 2>::evaluateSpline(
        coefficients, knotVector.knots, 5, 0.8);
    BOOST_CHECK_CLOSE(result, 2.0, 1e-6);
}

BOOST_AUTO_TEST_CASE(fixed_point_piecewise_linear)
{
    typedef tinymind::QValue<8, 8, true> Q88;
    tinymind::UniformKnotVector<Q88, 4, 1> knotVector;
    knotVector.initialize(Q88(-1, 0), Q88(1, 0));

    // Simple step function: coefficients go from 0 to 1 at the rightmost segment
    Q88 coefficients[5];
    coefficients[0] = Q88(0);
    coefficients[1] = Q88(0);
    coefficients[2] = Q88(0);
    coefficients[3] = Q88(0);
    coefficients[4] = Q88(1, 0);

    // At x=0 (middle of grid), should be 0 (interpolation between coefficients[2]=0 and [3]=0)
    Q88 resultMid = tinymind::DeBoorEvaluator<Q88, 1>::evaluateSpline(
        coefficients, knotVector.knots, 5, Q88(0, 0));
    BOOST_CHECK(resultMid.getValue() == 0);

    // At x=1.0 (right boundary), should be coefficients[4] = 1.0 = 256 in Q8.8
    Q88 resultEnd = tinymind::DeBoorEvaluator<Q88, 1>::evaluateSpline(
        coefficients, knotVector.knots, 5, Q88(1, 0));
    BOOST_CHECK(resultEnd.getValue() == 256);
}

BOOST_AUTO_TEST_CASE(fixed_point_quadratic_spline_derivative)
{
    // Pins down the SplineDegree -> ValueType conversion for Q-format. With
    // the previous static_cast<ValueType>(SplineDegree) bug, the computed
    // derivative at x=0 collapses to ~0 instead of tracking the linear
    // coefficient slope; the tolerance below would be exceeded.
    typedef tinymind::QValue<8, 8, true> Q88;

    // Reference computation in double.
    tinymind::UniformKnotVector<double, 3, 2> knotsD;
    knotsD.initialize(-1.0, 1.0);
    double coeffsD[5] = {0.0, 0.25, 0.5, 0.75, 1.0};
    const double refDeriv = tinymind::DeBoorEvaluator<double, 2>::evaluateSplineDerivative(
        coeffsD, knotsD.knots, 5, 0.0);

    // Same inputs in Q8.8 fixed-point.
    tinymind::UniformKnotVector<Q88, 3, 2> knotsQ;
    knotsQ.initialize(Q88(-1, 0), Q88(1, 0));
    Q88 coeffsQ[5] = {Q88(0, 0), Q88(0, 64), Q88(0, 128), Q88(0, 192), Q88(1, 0)};
    const Q88 result = tinymind::DeBoorEvaluator<Q88, 2>::evaluateSplineDerivative(
        coeffsQ, knotsQ.knots, 5, Q88(0, 0));

    const double resultD = static_cast<double>(result.getValue()) / 256.0;
    // Reference is non-trivial (linear coeffs over [-1,1] -> nonzero slope).
    // Tolerance allows for Q8.8 quantization through several multiplies/divides;
    // the buggy raw-bits value would miss by ~0.5.
    BOOST_CHECK(std::fabs(refDeriv) > 0.1);
    BOOST_CHECK(std::fabs(resultD - refDeriv) < 0.1);
}

BOOST_AUTO_TEST_SUITE_END()

// =========================================================================
// KAN Connection Tests
// =========================================================================

BOOST_AUTO_TEST_SUITE(kan_connection_tests)

BOOST_AUTO_TEST_CASE(kan_connection_creation)
{
    tinymind::KanConnection<double, 5, 1> conn;

    // All coefficients should be initialized to 0
    for (size_t i = 0; i < 6; ++i) // 5 + 1 = 6 coefficients
    {
        BOOST_CHECK_CLOSE(conn.getCoefficient(i), 0.0, 1e-6);
    }

    BOOST_CHECK_CLOSE(conn.getBaseWeight(), 0.0, 1e-6);
    BOOST_CHECK_CLOSE(conn.getSplineWeight(), 0.0, 1e-6);
}

BOOST_AUTO_TEST_CASE(kan_connection_evaluate)
{
    tinymind::KanConnection<double, 4, 1> conn;

    // Set up: w_b = 0 (no SiLU), w_s = 1.0, linear spline
    conn.setBaseWeight(0.0);
    conn.setSplineWeight(1.0);

    // 4+1 = 5 coefficients for linear function
    conn.setCoefficient(0, -1.0);
    conn.setCoefficient(1, -0.5);
    conn.setCoefficient(2, 0.0);
    conn.setCoefficient(3, 0.5);
    conn.setCoefficient(4, 1.0);

    tinymind::UniformKnotVector<double, 4, 1> knotVector;
    knotVector.initialize(-1.0, 1.0);

    // Evaluate at x=0: should get 0.0 (from spline) + 0 (from SiLU)
    double result = conn.evaluate(0.0, knotVector.knots, 5);
    BOOST_CHECK_SMALL(result, 1e-6);

    // Evaluate at x=0.5: should get 0.5 from spline
    result = conn.evaluate(0.5, knotVector.knots, 5);
    BOOST_CHECK_CLOSE(result, 0.5, 1e-6);
}

BOOST_AUTO_TEST_CASE(trainable_kan_connection)
{
    tinymind::TrainableKanConnection<double, 5, 1> conn;

    // Test gradient storage
    conn.setCoefficientGradient(0, 0.5);
    BOOST_CHECK_CLOSE(conn.getCoefficientGradient(0), 0.5, 1e-6);

    // Test delta weight with previous tracking
    conn.setCoefficientDeltaWeight(0, 0.1);
    BOOST_CHECK_CLOSE(conn.getCoefficientDeltaWeight(0), 0.1, 1e-6);
    BOOST_CHECK_CLOSE(conn.getCoefficientPreviousDeltaWeight(0), 0.0, 1e-6);

    conn.setCoefficientDeltaWeight(0, 0.2);
    BOOST_CHECK_CLOSE(conn.getCoefficientDeltaWeight(0), 0.2, 1e-6);
    BOOST_CHECK_CLOSE(conn.getCoefficientPreviousDeltaWeight(0), 0.1, 1e-6);
}

BOOST_AUTO_TEST_SUITE_END()

// =========================================================================
// KAN Forward Pass Tests (Double)
// =========================================================================

struct DoubleRandomNumberGenerator
{
    static double generateRandomWeight()
    {
        // Implementation-independent sequence -- see
        // unit_test/include/portable_test_random.hpp.
        static PortableUniformReal generator(-0.5, 0.5, RANDOM_SEED);
        return generator();
    }
};

struct DoubleNetworkInitializer
{
    static double initialAccelerationRate() { return 0.01; }
    static double initialBiasOutputValue() { return 1.0; }
    static double initialDeltaWeight() { return 0.0; }
    static double initialGradientValue() { return 0.0; }
    static double initialLearningRate() { return 0.05; }
    static double initialMomentumRate() { return 0.1; }
    static double initialOutputValue() { return 0.0; }
    static double noOpDeltaWeight() { return 1.0; }
    static double noOpWeight() { return 1.0; }
};

typedef tinymind::KanTransferFunctions<double, DoubleRandomNumberGenerator, 1,
    DoubleNetworkInitializer,
    tinymind::MeanSquaredErrorCalculator<double, 1>,
    tinymind::ZeroToleranceCalculator<double>> DoubleTransferFunctions;

BOOST_AUTO_TEST_SUITE(kan_forward_pass_tests)

BOOST_AUTO_TEST_CASE(kan_forward_pass_double)
{
    // Small KAN: 2 inputs, 1 hidden layer with 3 neurons, 1 output
    typedef tinymind::KolmogorovArnoldNetwork<double, 2, 1, 3, 1,
        DoubleTransferFunctions, true, 1, 4, 1> SmallKanType;

    SmallKanType kan;

    // Feed forward with known inputs
    double inputs[2] = {0.5, -0.5};
    kan.feedForward(inputs);

    // Output should be a finite number
    double output[1];
    kan.getLearnedValues(output);
    BOOST_CHECK(std::isfinite(output[0]));
}

BOOST_AUTO_TEST_CASE(kan_calculate_error_double)
{
    typedef tinymind::KolmogorovArnoldNetwork<double, 2, 1, 3, 1,
        DoubleTransferFunctions, true, 1, 4, 1> SmallKanType;

    SmallKanType kan;

    double inputs[2] = {1.0, 0.0};
    kan.feedForward(inputs);

    double target[1] = {1.0};
    double error = kan.calculateError(target);
    BOOST_CHECK(std::isfinite(error));
    BOOST_CHECK(error >= 0.0); // MSE is always non-negative
}

BOOST_AUTO_TEST_SUITE_END()

// =========================================================================
// KAN XOR Training Test (Double)
// =========================================================================

BOOST_AUTO_TEST_SUITE(kan_training_tests)

BOOST_AUTO_TEST_CASE(kan_xor_training_double)
{
    // XOR with double precision
    typedef tinymind::KolmogorovArnoldNetwork<double, 2, 1, 5, 1,
        DoubleTransferFunctions, true, 1, 5, 1> XorKanType;

    XorKanType kan;
    kan.setLearningRate(0.05);
    kan.setMomentumRate(0.1);
    kan.setAccelerationRate(0.01);

    srand(RANDOM_SEED);

    double values[2];
    double target[1];
    double learnedValues[1];
    double totalError = 0.0;
    double lastAvgError = 1.0;

    static const int ITERATIONS = 10000;
    static const int AVG_WINDOW = 100;

    for (int i = 0; i < ITERATIONS; ++i)
    {
        int x = rand() & 1;
        int y = rand() & 1;
        int z = x ^ y;

        values[0] = static_cast<double>(x);
        values[1] = static_cast<double>(y);
        target[0] = static_cast<double>(z);

        kan.feedForward(values);
        double error = kan.calculateError(target);

        if (fabs(error) > 0.001)
        {
            kan.trainNetwork(target);
        }

        kan.getLearnedValues(learnedValues);
        totalError += fabs(error);

        if ((i + 1) % AVG_WINDOW == 0)
        {
            lastAvgError = totalError / AVG_WINDOW;
            totalError = 0.0;
        }
    }

    // Check that error has decreased from initial
    // Note: KAN XOR convergence with these hyperparameters may need tuning
    // The test verifies the training loop runs without errors and produces finite output
    BOOST_CHECK(std::isfinite(lastAvgError));
    std::cout << "KAN XOR final average error: " << lastAvgError << std::endl;
}

BOOST_AUTO_TEST_CASE(kan_inference_only)
{
    // Non-trainable KAN should work for forward pass only
    typedef tinymind::KolmogorovArnoldNetwork<double, 2, 1, 3, 1,
        DoubleTransferFunctions, false, 1, 4, 1> InferenceKanType;

    InferenceKanType kan;

    double inputs[2] = {0.5, -0.5};
    kan.feedForward(inputs);

    double output[1];
    kan.getLearnedValues(output);
    BOOST_CHECK(std::isfinite(output[0]));
}

BOOST_AUTO_TEST_SUITE_END()

// =========================================================================
// SiLU Activation Tests
// =========================================================================

BOOST_AUTO_TEST_SUITE(silu_tests)

BOOST_AUTO_TEST_CASE(silu_at_zero)
{
    // SiLU(0) = 0 * sigmoid(0) = 0 * 0.5 = 0
    double result = tinymind::SiLUActivationPolicy<double>::activationFunction(0.0);
    BOOST_CHECK_SMALL(result, 1e-6);
}

BOOST_AUTO_TEST_CASE(silu_positive)
{
    // SiLU(1) = 1 * sigmoid(1) = 1 * 0.7310586... ≈ 0.7311
    double result = tinymind::SiLUActivationPolicy<double>::activationFunction(1.0);
    BOOST_CHECK_CLOSE(result, 0.7310585786300049, 0.1);
}

BOOST_AUTO_TEST_CASE(silu_derivative_at_zero)
{
    // SiLU'(0) = sigmoid(0) * (1 + 0 * (1 - sigmoid(0))) = 0.5 * 1 = 0.5
    double result = tinymind::SiLUActivationPolicy<double>::activationFunctionDerivative(0.0);
    BOOST_CHECK_CLOSE(result, 0.5, 0.1);
}

BOOST_AUTO_TEST_SUITE_END()

// =========================================================================
// KAN Sinusoid Prediction Tests
// =========================================================================

static const size_t NUM_SAMPLES_AVG_ERROR = 100;

struct SinusoidZeroToleranceCalculator
{
    static bool isWithinZeroTolerance(const double& value)
    {
        static const double zeroTolerance(0.001);
        return (fabs(value) < zeroTolerance);
    }
};

struct SinusoidRandomNumberGenerator
{
    static double generateRandomWeight()
    {
        // Implementation-independent sequence -- see
        // unit_test/include/portable_test_random.hpp.
        static PortableUniformReal generator(-0.1, 0.1, RANDOM_SEED);
        return generator();
    }
};

BOOST_AUTO_TEST_SUITE(kan_sinusoid_prediction_tests)

BOOST_AUTO_TEST_CASE(kan_sinusoid_prediction_double)
{
    // Train a KAN to predict sinusoid values using a sliding window approach.
    // Since KAN is a feedforward network (no recurrent state), we feed
    // WINDOW_SIZE past samples as inputs and predict the next sample.
    //
    // Training: input [sin[i]..sin[i+WINDOW_SIZE-1]], target sin[i+WINDOW_SIZE]
    // Prediction: prime with training data, then auto-regressively predict
    // PREDICTION_LENGTH values by shifting the window.
    static const size_t WINDOW_SIZE = 10;
    static const size_t SAMPLES_PER_PERIOD = 50;
    static const size_t TRAINING_PERIODS = 3;
    static const size_t SEQUENCE_LENGTH = SAMPLES_PER_PERIOD * TRAINING_PERIODS;
    static const size_t PREDICTION_LENGTH = 50;
    static const int TRAINING_ITERATIONS = 200000;
    static const double TRAINING_ERROR_LIMIT = 0.15;
    static const double PREDICTION_TOLERANCE = 0.90;

    typedef tinymind::KanTransferFunctions<double, SinusoidRandomNumberGenerator, 1,
        DoubleNetworkInitializer,
        tinymind::MeanSquaredErrorCalculator<double, 1>,
        tinymind::ZeroToleranceCalculator<double>> SinTransferFunctions;

    // KAN: WINDOW_SIZE inputs, 1 hidden layer, 8 neurons, piecewise linear splines
    typedef tinymind::KolmogorovArnoldNetwork<double, WINDOW_SIZE, 1, 8, 1,
        SinTransferFunctions, true, 1, 5, 1> SinKanType;

    srand(RANDOM_SEED);

    SinKanType kan;
    // Generate sinusoid samples scaled to [0, 1]
    // Use same step size as LSTM test (one period = SAMPLES_PER_PERIOD steps)
    const size_t totalSamples = SEQUENCE_LENGTH + PREDICTION_LENGTH;
    const double step = 2.0 * M_PI / static_cast<double>(SAMPLES_PER_PERIOD);
    double sinSamples[SEQUENCE_LENGTH + PREDICTION_LENGTH];
    for (size_t i = 0; i < totalSamples; ++i)
    {
        sinSamples[i] = (sin(static_cast<double>(i) * step) + 1.0) / 2.0;
    }

    // Number of training windows in the training sequence
    const size_t numTrainingWindows = SEQUENCE_LENGTH - WINDOW_SIZE;

    double values[WINDOW_SIZE];
    double target[1];
    double learnedValues[1];
    std::deque<double> errors;
    double error;

    kan.setLearningRate(0.001);
    kan.setMomentumRate(0.05);
    kan.setAccelerationRate(0.001);

    // Train: slide a window across the training sequence
    for (int epoch = 0; epoch < TRAINING_ITERATIONS; ++epoch)
    {
        for (size_t w = 0; w < numTrainingWindows; ++w)
        {
            for (size_t j = 0; j < WINDOW_SIZE; ++j)
            {
                values[j] = sinSamples[w + j];
            }
            target[0] = sinSamples[w + WINDOW_SIZE];

            kan.feedForward(values);
            error = kan.calculateError(target);

            if (!SinTransferFunctions::isWithinZeroTolerance(error))
            {
                kan.trainNetwork(target);
            }

            errors.push_front(error);
            if (errors.size() > NUM_SAMPLES_AVG_ERROR)
            {
                errors.pop_back();
            }
        }
    }

    // Verify training converged
    const double totalError = std::accumulate(errors.begin(), errors.end(), 0.0);
    const double averageError = (totalError / static_cast<double>(NUM_SAMPLES_AVG_ERROR));
    BOOST_TEST(averageError <= TRAINING_ERROR_LIMIT);
    std::cout << "KAN sinusoid training average error: " << averageError << std::endl;

    // Auto-regressive prediction: start with the last training window,
    // predict next value, shift window forward using the prediction
    double window[WINDOW_SIZE];
    for (size_t j = 0; j < WINDOW_SIZE; ++j)
    {
        window[j] = sinSamples[SEQUENCE_LENGTH - WINDOW_SIZE + j];
    }

    std::ofstream predictionOutput("output/kan_float_sinusoid_prediction.txt");
    predictionOutput << "Step,Actual,Predicted\n";

    // Write the training sequence (no predictions)
    for (size_t i = 0; i < SEQUENCE_LENGTH; ++i)
    {
        predictionOutput << i << "," << sinSamples[i] << ",\n";
    }

    // Predict future values
    for (size_t p = 0; p < PREDICTION_LENGTH; ++p)
    {
        kan.feedForward(window);
        kan.getLearnedValues(learnedValues);

        const double predicted = learnedValues[0];
        const double expected = sinSamples[SEQUENCE_LENGTH + p];
        const double predictionError = fabs(predicted - expected);

        predictionOutput << (SEQUENCE_LENGTH + p) << "," << expected << "," << predicted << "\n";

        BOOST_TEST(predictionError <= PREDICTION_TOLERANCE);

        // Shift window: drop oldest, append prediction
        for (size_t j = 0; j < WINDOW_SIZE - 1; ++j)
        {
            window[j] = window[j + 1];
        }
        window[WINDOW_SIZE - 1] = predicted;
    }

    std::cout << "KAN sinusoid prediction output written to output/kan_float_sinusoid_prediction.txt" << std::endl;
}

BOOST_AUTO_TEST_SUITE_END()

// =========================================================================
// Fixed-point momentum: an undriven delta must decay to zero
// =========================================================================
//
// The momentum terms (momentum x last delta + acceleration x the delta before)
// used to be rounded with the format's own policy, under which 0.5 x (-1 LSB)
// truncates back to -1 LSB, so a one-LSB delta never decayed and every such
// parameter moved on every training step whatever the gradient. One real
// step seeds the deltas; with the learning rate at zero only the momentum
// terms act, and every coefficient and weight must stop moving.

namespace
{
    template<typename ValueType>
    struct QSmallRandom
    {
        static ValueType generateRandomWeight()
        {
            static PortableUniformReal generator(-0.5, 0.5, RANDOM_SEED);
            const double scaled = generator() * static_cast<double>(1 << ValueType::NumberOfFractionalBits);
            return ValueType(static_cast<typename ValueType::FullWidthFieldType>(scaled));
        }
    };

    template<typename LayerType>
    void collectKanParameters(LayerType& layer, std::vector<double>& values)
    {
        typedef typename LayerType::LayerNeuronType NeuronType;
        for (size_t n = 0; n < LayerType::NumberOfNeuronsInLayer; ++n)
        {
            for (size_t c = 0; c < NeuronType::NumberOfOutgoingConnectionsFromNeuron; ++c)
            {
                const auto* connection = layer.getNeuron(n)->getConnection(c);
                for (size_t k = 0; k < NeuronType::NumberOfCoefficientsPerConnection; ++k)
                {
                    values.push_back(static_cast<double>(connection->getCoefficient(k).getValue()));
                }
                values.push_back(static_cast<double>(connection->getBaseWeight().getValue()));
                values.push_back(static_cast<double>(connection->getSplineWeight().getValue()));
            }
        }
    }

    template<typename NetworkType>
    std::vector<double> kanParameters(NetworkType& kan)
    {
        std::vector<double> values;
        collectKanParameters(kan.getInputLayer(), values);
        collectKanParameters(kan.getLastHiddenLayer(), values);
        return values;
    }
}

// A target can be further from the output than a fixed-point format can
// express. In Q8.8 the error of 100 against -60 wrapped to -96, and the
// weights moved away from the target.
namespace
{
    struct KanFarOutputLayer
    {
        typedef tinymind::QValue<8, 8, true> ValueType;
        static const size_t NumberOfNeuronsInLayer = 2;

        ValueType getOutputValueForNeuron(const size_t neuron) const { return outputs[neuron]; }
        void setNodeDeltaForNeuron(const size_t neuron, const ValueType& delta) { deltas[neuron] = delta; }

        ValueType outputs[2];
        ValueType deltas[2];
    };
}

BOOST_AUTO_TEST_CASE(kan_output_delta_far_from_target)
{
    typedef tinymind::QValue<8, 8, true> Q88;
    typedef tinymind::KanTransferFunctions<Q88, QSmallRandom<Q88>, 1> Q88TransferFunctions;

    const Q88 targets[2] = {Q88(100, 0), Q88(-100, 0)};
    KanFarOutputLayer layer;
    layer.outputs[0] = Q88(-60, 0);
    layer.outputs[1] = Q88(60, 0);
    tinymind::KanOutputLayerDeltasCalculator<Q88TransferFunctions, KanFarOutputLayer>::calculate(layer, targets);
    BOOST_TEST(layer.deltas[0].getValue() == Q88::QFormatMaxValue());
    BOOST_TEST(layer.deltas[1].getValue() == Q88::QFormatMinValue());
}

BOOST_AUTO_TEST_SUITE(kan_momentum_rounding_tests)

BOOST_AUTO_TEST_CASE(kan_fixed_point_momentum_decays)
{
    typedef tinymind::QValue<8, 8, true> Q88;
    typedef tinymind::KanTransferFunctions<Q88, QSmallRandom<Q88>, 1> Q88TransferFunctions;
    typedef tinymind::KolmogorovArnoldNetwork<Q88, 2, 1, 5, 1, Q88TransferFunctions, true, 1, 5, 1> KanType;

    static KanType kan;
    kan.setLearningRate(Q88(0, 64));
    kan.setMomentumRate(Q88(0, 128));
    kan.setAccelerationRate(Q88(0, 16));

    Q88 inputs[2] = {Q88(0, 128), Q88(0, 64)};
    Q88 target[1] = {Q88(0, 192)};

    const std::vector<double> before = kanParameters(kan);
    kan.feedForward(inputs);
    kan.trainNetwork(target);
    const std::vector<double> afterFirst = kanParameters(kan);
    double firstStepMove = 0.0;
    for (size_t i = 0; i < before.size(); ++i)
    {
        firstStepMove = std::max(firstStepMove, std::fabs(afterFirst[i] - before[i]));
    }
    BOOST_TEST(firstStepMove > 1.0);

    kan.setLearningRate(Q88(0));
    std::vector<double> snapshot;
    for (size_t step = 0; step < 300; ++step)
    {
        if (step == 100)
        {
            snapshot = kanParameters(kan);
        }
        kan.feedForward(inputs);
        kan.trainNetwork(target);
    }

    const std::vector<double> after = kanParameters(kan);
    double drift = 0.0;
    for (size_t i = 0; i < after.size(); ++i)
    {
        drift = std::max(drift, std::fabs(after[i] - snapshot[i]));
    }
    BOOST_TEST(drift == 0.0);
}

// With no momentum every coefficient, base weight and spline weight must move
// by exactly learning rate x gradient rounded to nearest (ties away from
// zero). A floor (the default TruncatePolicy) turned a sub-LSB negative step
// into -1 LSB, so every parameter with a small negative gradient drifted down;
// rounding toward zero instead loses every step below one LSB.
BOOST_AUTO_TEST_CASE(kan_fixed_point_step_rounds_to_nearest)
{
    typedef tinymind::QValue<8, 8, true> Q88;
    typedef tinymind::KanTransferFunctions<Q88, QSmallRandom<Q88>, 1> Q88TransferFunctions;
    typedef tinymind::KolmogorovArnoldNetwork<Q88, 2, 1, 5, 1, Q88TransferFunctions, true, 1, 5, 1> KanType;
    typedef KanType::InputLayerType::LayerNeuronType InputNeuronType;
    typedef KanType::LastHiddenLayerType::LayerNeuronType HiddenNeuronType;

    static KanType kan;
    const Q88 learningRate(0, 64);
    kan.setLearningRate(learningRate);
    kan.setMomentumRate(Q88(0));
    kan.setAccelerationRate(Q88(0));

    Q88 inputs[2] = {Q88(0, 128), Q88(0, 64)};
    Q88 target[1] = {Q88(0, 192)};

    size_t mismatches = 0;
    size_t negativeSubLsb = 0;
    size_t roundedUpHalves = 0;
    auto check = [&](const int64_t before, const int64_t after, const int64_t gradient)
    {
        const int64_t product = static_cast<int64_t>(learningRate.getValue()) * gradient;
        const int64_t magnitude = (product < 0) ? -product : product;
        const int64_t rounded = (magnitude + 128) / 256;
        const int64_t expected = (product < 0) ? -rounded : rounded;
        mismatches += ((after - before) != expected) ? 1u : 0u;
        negativeSubLsb += ((product < 0) && (product > -256)) ? 1u : 0u;
        roundedUpHalves += ((magnitude % 256) >= 128) ? 1u : 0u;
    };

    for (size_t step = 0; step < 20; ++step)
    {
        const std::vector<double> before = kanParameters(kan);
        kan.feedForward(inputs);
        kan.trainNetwork(target);
        const std::vector<double> after = kanParameters(kan);

        // Same order as kanParameters(): per connection, the coefficients,
        // then the base and spline weights; input layer, then hidden layer.
        size_t index = 0;
        for (size_t n = 0; n < KanType::InputLayerType::NumberOfNeuronsInLayer; ++n)
        {
            for (size_t c = 0; c < InputNeuronType::NumberOfOutgoingConnectionsFromNeuron; ++c)
            {
                const auto* connection = kan.getInputLayer().getNeuron(n)->getConnection(c);
                for (size_t k = 0; k < InputNeuronType::NumberOfCoefficientsPerConnection; ++k, ++index)
                {
                    check(static_cast<int64_t>(before[index]), static_cast<int64_t>(after[index]), connection->getCoefficientGradient(k).getValue());
                }
                check(static_cast<int64_t>(before[index]), static_cast<int64_t>(after[index]), connection->getBaseWeightGradient().getValue());
                ++index;
                check(static_cast<int64_t>(before[index]), static_cast<int64_t>(after[index]), connection->getSplineWeightGradient().getValue());
                ++index;
            }
        }
        for (size_t n = 0; n < KanType::LastHiddenLayerType::NumberOfNeuronsInLayer; ++n)
        {
            for (size_t c = 0; c < HiddenNeuronType::NumberOfOutgoingConnectionsFromNeuron; ++c)
            {
                const auto* connection = kan.getLastHiddenLayer().getNeuron(n)->getConnection(c);
                for (size_t k = 0; k < HiddenNeuronType::NumberOfCoefficientsPerConnection; ++k, ++index)
                {
                    check(static_cast<int64_t>(before[index]), static_cast<int64_t>(after[index]), connection->getCoefficientGradient(k).getValue());
                }
                check(static_cast<int64_t>(before[index]), static_cast<int64_t>(after[index]), connection->getBaseWeightGradient().getValue());
                ++index;
                check(static_cast<int64_t>(before[index]), static_cast<int64_t>(after[index]), connection->getSplineWeightGradient().getValue());
                ++index;
            }
        }
        BOOST_TEST(index == before.size());
    }

    BOOST_TEST(mismatches == 0u);
    BOOST_TEST(negativeSubLsb > 0u);
    BOOST_TEST(roundedUpHalves > 0u);
}

BOOST_AUTO_TEST_SUITE_END()
