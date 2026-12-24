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

// Compile-time class limit of the fixed-point softmax, in a DenseHead
// (cpp/densehead.hpp) and in a network's classifier output layer, driven by the head_static_regressions make target.
//
// Built clean, it trains the largest Q8.8 softmax head, and past the limit it
// predicts, trains with the squared-error loss and trains with a loss policy
// that states no limit. Each HEAD_BAD_* build trains a softmax head with one
// class too many and must fail to compile. The results at the limit are tested
// in unit_test/nn/head_finetune_tests.hpp.

#include "qformat.hpp"
#include "densehead.hpp"
#include "neuralnet.hpp"
#include "fixedPointTransferFunctions.hpp"

namespace
{
    typedef tinymind::QValue<8, 8, true> Q88;
    typedef tinymind::QValue<16, 16, true> Q1616;

    struct LossWithoutLimit
    {
        static void outputDeltas(Q88 const* const logits, Q88 const* const targets, Q88* deltas, const std::size_t count)
        {
            for (std::size_t k = 0; k < count; ++k)
            {
                deltas[k] = targets[k] - logits[k];
            }
        }
    };

    template<typename HeadType, typename ValueType>
    std::size_t trainOnce(const std::size_t classIndex)
    {
        static HeadType head;
        const ValueType input[1] = {ValueType(1, 0)};
        head.trainClass(&input[0], classIndex, ValueType(1, 0));

        return head.predict(&input[0]);
    }

    struct ZeroWeights
    {
        static Q88 generateRandomWeight()
        {
            return Q88(0, 0);
        }
    };

    // With every weight 0 the softmax is uniform.
    template<std::size_t Classes>
    bool classifierIsUniform()
    {
        typedef tinymind::FixedPointTransferFunctions<Q88, ZeroWeights, tinymind::ReluActivationPolicy<Q88>,
                                                      tinymind::SoftmaxActivationPolicy<Q88>, Classes> TransferFunctions;
        static tinymind::NeuralNetwork<Q88, 1, tinymind::HiddenLayers<1>, Classes, TransferFunctions, false, 1, false,
                                       tinymind::NonRecurrentHiddenLayerConfig, 0,
                                       tinymind::ClassifierOutputLayerConfiguration> network;
        const Q88 input[1] = {Q88(1, 0)};
        Q88 output[Classes];
        network.feedForward(&input[0]);
        network.getLearnedValues(&output[0]);

        return (output[0].getValue() == (256 / Classes)) && (output[Classes - 1] == output[0]);
    }

#if defined(HEAD_BAD_NETWORK)
    const bool bad = classifierIsUniform<128>();
#elif defined(HEAD_BAD_TRAIN)
    const std::size_t bad = trainOnce<tinymind::DenseHead<Q88, 1, 128>, Q88>(0);
#elif defined(HEAD_BAD_WIDE)
    const std::size_t bad = trainOnce<tinymind::DenseHead<Q1616, 1, 32768>, Q1616>(0);
#elif defined(HEAD_BAD_DELTAS)
    void callOutputDeltas(const tinymind::DenseHead<Q88, 1, 128>& head, Q88* values)
    {
        head.outputDeltas(values, values, values);
    }
    void (*const bad)(const tinymind::DenseHead<Q88, 1, 128>&, Q88*) = &callOutputDeltas;
#endif
}

int main()
{
#if defined(HEAD_BAD_NETWORK) || defined(HEAD_BAD_TRAIN) || defined(HEAD_BAD_WIDE) || defined(HEAD_BAD_DELTAS)
    (void)bad;
#endif
    static tinymind::DenseHead<Q88, 1, 128> predictOnly;
    const Q88 input[1] = {Q88(1, 0)};
    predictOnly.setBias(127, Q88(1, 0));

    const bool ok = (trainOnce<tinymind::DenseHead<Q88, 1, 127>, Q88>(126) == 126u) &&
                    (trainOnce<tinymind::DenseHead<Q88, 1, 128, tinymind::SquaredErrorHeadLoss<Q88> >, Q88>(127) == 127u) &&
                    (trainOnce<tinymind::DenseHead<Q88, 1, 128, LossWithoutLimit>, Q88>(127) == 127u) &&
                    (predictOnly.predict(&input[0]) == 127u) && classifierIsUniform<127>();

    return ok ? 0 : 1;
}
