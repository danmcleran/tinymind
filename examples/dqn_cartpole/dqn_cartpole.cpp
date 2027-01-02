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

// Learn to balance a pole on a cart, in Q16.16 fixed point, from four measured
// values: the cart's position and speed and the pole's angle and angular speed.
// The states cannot be numbered, so a Q-table, or QLearner, does not apply;
// DeepQLearner (cpp/deepqlearn.hpp) learns from the measurements themselves.
//
// The cart and pole are simulated in double precision, as the real ones would
// be outside the controller. Everything the controller does is fixed point.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>

#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "nnproperties.hpp"
#include "random.hpp"
#include "neuralnet.hpp"
#include "deepqlearn.hpp"

typedef tinymind::QValue<16, 16, true> ValueType;

static const size_t NumberOfMeasurements = 4;
static const size_t NumberOfActions = 2; // push the cart to the left or to the right
static const size_t ReplayCapacity = 5000;
static const size_t TargetPeriod = 500;
static const unsigned MaxStepsPerEpisode = 500;
static const unsigned TrainingSteps = 100000;
static const unsigned TestEpisodes = 100;

typedef tinymind::FixedPointTransferFunctions<ValueType,
                                              tinymind::UniformRandomWeights<ValueType>,
                                              tinymind::ReluActivationPolicy<ValueType>,
                                              tinymind::LinearActivationPolicy<ValueType>,
                                              NumberOfActions> TransferFunctions;
typedef tinymind::NeuralNetwork<ValueType, NumberOfMeasurements, tinymind::HiddenLayers<24>, NumberOfActions, TransferFunctions> NetworkType;
typedef NetworkType::InferenceOnlyType ControllerType;
typedef tinymind::DeepQLearner<NetworkType, ReplayCapacity, TargetPeriod> LearnerType;

static ValueType fromDouble(const double value)
{
    return tinymind::ValueConverter<double, ValueType>::convertToDestinationType(value);
}

// The cart-pole problem of Barto, Sutton and Anderson (1983): a 1 kg cart on a
// track, a 0.1 kg pole of 1 m hinged to it, and a push of 10 N to one side or
// the other every 20 ms. An episode ends when the pole leans by more than 12
// degrees or the cart is more than 2.4 m from the middle.
class CartPole
{
public:
    explicit CartPole(const uint32_t seed) : mPosition(0.0), mSpeed(0.0), mAngle(0.0), mAngularSpeed(0.0), mBits(seed) {}

    void reset()
    {
        mPosition = this->smallRandom();
        mSpeed = this->smallRandom();
        mAngle = this->smallRandom();
        mAngularSpeed = this->smallRandom();
    }

    // Returns true if the pole is still up and the cart still on the track.
    bool push(const size_t action)
    {
        const double gravity = 9.8;
        const double poleMass = 0.1;
        const double totalMass = 1.1;
        const double halfLength = 0.5;
        const double seconds = 0.02;
        const double force = (action == 1u) ? 10.0 : -10.0;
        const double sine = std::sin(mAngle);
        const double cosine = std::cos(mAngle);
        const double common = (force + (poleMass * halfLength * mAngularSpeed * mAngularSpeed * sine)) / totalMass;
        const double angularAcceleration = ((gravity * sine) - (cosine * common)) /
                                           (halfLength * ((4.0 / 3.0) - ((poleMass * cosine * cosine) / totalMass)));
        const double acceleration = common - ((poleMass * halfLength * angularAcceleration * cosine) / totalMass);

        mPosition += seconds * mSpeed;
        mSpeed += seconds * acceleration;
        mAngle += seconds * mAngularSpeed;
        mAngularSpeed += seconds * angularAcceleration;

        return (std::fabs(mPosition) <= 2.4) && (std::fabs(mAngle) <= (12.0 * 3.14159265358979 / 180.0));
    }

    // The measurements, scaled to about -1 to 1.
    void measure(ValueType* const values) const
    {
        values[0] = fromDouble(mPosition / 2.4);
        values[1] = fromDouble(mSpeed / 2.0);
        values[2] = fromDouble(mAngle / 0.21);
        values[3] = fromDouble(mAngularSpeed / 2.0);
    }

    double position() const { return mPosition; }
    double angleInDegrees() const { return mAngle * 180.0 / 3.14159265358979; }

private:
    // Uniform over -0.05 to 0.05.
    double smallRandom()
    {
        mBits ^= mBits << 13;
        mBits ^= mBits >> 17;
        mBits ^= mBits << 5;
        return ((static_cast<double>(mBits) / 4294967296.0) - 0.5) * 0.1;
    }

    double mPosition;
    double mSpeed;
    double mAngle;
    double mAngularSpeed;
    uint32_t mBits;
};

// Too large for the stack of a small device, so static.
static LearnerType& getLearner()
{
    static LearnerType learner(fromDouble(0.99), 100u);
    return learner;
}

struct TestResult
{
    unsigned shortest;
    unsigned longest;
    double mean;
    unsigned balanced;
};

static size_t chooseAction(ControllerType& controller, ValueType const* const measurements)
{
    ValueType qValues[NumberOfActions];

    controller.feedForward(measurements);
    controller.getLearnedValues(qValues);

    return (qValues[1] > qValues[0]) ? 1u : 0u;
}

// Episodes with the best action throughout, and no learning.
static TestResult test(ControllerType& controller, const unsigned episodes, const uint32_t seed)
{
    CartPole cartPole(seed);
    ValueType measurements[NumberOfMeasurements];
    TestResult result = { MaxStepsPerEpisode, 0u, 0.0, 0u };
    unsigned total = 0;

    for (unsigned episode = 0; episode < episodes; ++episode)
    {
        unsigned steps = 0;
        bool up = true;

        cartPole.reset();
        while (up && (steps < MaxStepsPerEpisode))
        {
            cartPole.measure(measurements);
            up = cartPole.push(chooseAction(controller, measurements));
            ++steps;
        }

        total += steps;
        result.shortest = (steps < result.shortest) ? steps : result.shortest;
        result.longest = (steps > result.longest) ? steps : result.longest;
        result.balanced += up ? 1u : 0u;
    }
    result.mean = static_cast<double>(total) / episodes;

    return result;
}

int main(int argc, char* argv[])
{
    // One optional argument: a seed for the weights and for the random choices.
    const uint32_t seed = (argc > 1) ? static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 1u;
    tinymind::UniformRandomWeights<ValueType>::seed(seed);

    LearnerType& learner = getLearner();
    learner.seed(seed + 1000u);
    learner.getNeuralNetwork().setLearningRate(fromDouble(0.02));
    learner.getNeuralNetwork().setMomentumRate(fromDouble(0.0));
    learner.getNeuralNetwork().setAccelerationRate(fromDouble(0.0));

    std::ofstream trainingFile("dqn_cartpole_training.csv");
    std::ofstream testFile("dqn_cartpole_test.csv");
    if (!trainingFile || !testFile)
    {
        std::cerr << "Failed to open an output file." << std::endl;
        return 1;
    }
    trainingFile << "step,mean_steps_balanced" << std::endl;

    // Q-learning with a network does not settle: a controller that balances can
    // be worse some thousand steps later. Every 2,000 steps the current weights
    // are tried out, and the best ones are kept, in a network without anything
    // that only training needs.
    static ControllerType current;
    static ControllerType best;
    double bestMean = 0.0;

    CartPole cartPole(seed + 2000u);
    ValueType measurements[NumberOfMeasurements];
    ValueType nextMeasurements[NumberOfMeasurements];
    unsigned steps = 0;
    unsigned episodes = 0;

    cartPole.reset();
    cartPole.measure(measurements);
    for (unsigned step = 1; step <= TrainingSteps; ++step)
    {
        const size_t action = learner.selectAction(measurements);
        const bool up = cartPole.push(action);

        // The only reward is -1 for letting the pole fall, so a Q value is
        // minus the discounted nearness of the next fall, and lies in [-1, 0].
        cartPole.measure(nextMeasurements);
        learner.remember(measurements, action, fromDouble(up ? 0.0 : -1.0), nextMeasurements, !up);
        learner.train();

        ++steps;
        if (!up || (steps >= MaxStepsPerEpisode))
        {
            // An episode that reached the limit is cut short, not ended, so
            // its last transition was stored with terminal = false.
            cartPole.reset();
            steps = 0;
            ++episodes;
        }
        cartPole.measure(measurements);

        // From all random to 5% over the first 20,000 steps.
        if ((step % 200u) == 0u)
        {
            const unsigned exploration = learner.getExplorationPercent();
            learner.setExplorationPercent((exploration > 5u) ? (exploration - 1u) : 5u);
        }
        if ((step % 2000u) == 0u)
        {
            current.setWeights(learner.getNeuralNetwork());
            const double mean = test(current, 20u, 77u).mean;
            if (mean >= bestMean)
            {
                bestMean = mean;
                best.setWeights(current);
            }
            trainingFile << step << "," << mean << std::endl;
        }
    }

    // Other episodes than the ones that chose the weights.
    const TestResult result = test(best, TestEpisodes, 4242u);
    std::cout << "Trained for " << TrainingSteps << " steps (" << episodes << " episodes)." << std::endl;
    std::cout << "Test, " << TestEpisodes << " episodes of up to " << MaxStepsPerEpisode << " steps: mean " << result.mean
              << ", shortest " << result.shortest << ", longest " << result.longest << ", balanced to the end "
              << result.balanced << std::endl;
    std::cout << "Bytes: network " << sizeof(NetworkType) << ", target network or controller " << sizeof(ControllerType)
              << ", learner " << sizeof(LearnerType) << std::endl;

    // One test episode, step by step.
    testFile << "step,position_m,angle_degrees" << std::endl;
    CartPole shown(99u);
    shown.reset();
    for (unsigned step = 0; step < MaxStepsPerEpisode; ++step)
    {
        testFile << step << "," << shown.position() << "," << shown.angleInDegrees() << std::endl;
        shown.measure(measurements);
        if (!shown.push(chooseAction(best, measurements)))
        {
            break;
        }
    }

    return 0;
}
