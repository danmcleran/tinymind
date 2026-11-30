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

// A scaled-down MobileNetV3 on the UCI optical digits, trained in Keras,
// converted to an int8 TensorFlow Lite model by TFLiteConverter, and run from
// the model.hpp that apps/import_tflite generated from that .tflite file:
// hard-swish, squeeze-excite gates (a broadcast multiply by hard-sigmoid),
// stride-2 and 5x5 depthwise convolutions with SAME padding, and a residual
// add. The layer objects, the activation memory plan and forward() are all
// generated; this file reads the test set, quantizes each digit through the
// input table, calls forward(), and checks every output against the one
// TensorFlow Lite for Microcontrollers computed for the same digit. forward()'s
// hook records the squeeze-excite gates, which the plot shows per digit.
//
// Built with TINYMIND_ENABLE_FLOAT=0 and TINYMIND_ENABLE_STD=0: the generated
// model needs no float and no standard library.
//
//   ./tflite_mobilenet_v3_int8            accuracy, agreement with TFLM, CSVs
//   ./tflite_mobilenet_v3_int8 --golden   int8 outputs of the first 16 test digits
//   ./tflite_mobilenet_v3_int8 --bench    inference time, as CSV

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "model.hpp"
#include "reference.hpp"

namespace
{
    const char* const kTestSet = "../../optical_digits/optdigits.tes";
    const char* const kResultsCsv = "tflite_mobilenet_v3_int8.csv";
    const char* const kGatesCsv = "tflite_mobilenet_v3_int8_gates.csv";
    const char* const kSummaryCsv = "tflite_mobilenet_v3_int8_summary.csv";

    constexpr std::size_t kGates = sizeof(mnv3::kGateLayers) / sizeof(mnv3::kGateLayers[0]);
    constexpr std::size_t kMaxGateChannels = 128;

    alignas(mnv3::kModelArenaAlignment) int8_t arena[mnv3::kModelArenaSize];

    int8_t images[mnv3::kTestCount][mnv3::kModelInputSize];
    uint8_t pixels[mnv3::kTestCount][mnv3::kModelInputSize];
    int labels[mnv3::kTestCount];

    // Sum of each gate's value (in [0, 1]) per actual digit and channel.
    double gateSum[kGates][10][kMaxGateChannels];
    std::size_t digitCount[10];

    // forward()'s hook: after each gate layer, add its output, dequantized,
    // to the current digit's sums.
    struct GateHook
    {
        int label = 0;
        void before(std::size_t) {}
        void after(std::size_t layer, const int8_t* out, std::size_t size)
        {
            for (std::size_t g = 0; g < kGates; ++g)
            {
                if (layer != mnv3::kGateLayers[g])
                {
                    continue;
                }
                const double scale = mnv3::kModelLayerOutputScale[layer];
                const int32_t zp = mnv3::kModelLayerOutputZeroPoint[layer];
                for (std::size_t c = 0; c < size && c < kMaxGateChannels; ++c)
                {
                    gateSum[g][label][c] += scale * (static_cast<int32_t>(out[c]) - zp);
                }
            }
        }
    };

    bool loadTestSet()
    {
        std::FILE* f = std::fopen(kTestSet, "r");
        if (f == nullptr)
        {
            std::fprintf(stderr, "cannot open %s\n", kTestSet);
            return false;
        }
        for (std::size_t n = 0; n < mnv3::kTestCount; ++n)
        {
            for (std::size_t p = 0; p < mnv3::kModelInputSize; ++p)
            {
                int v = 0;
                if (std::fscanf(f, "%d,", &v) != 1 || v < 0 || v > 16)
                {
                    std::fclose(f);
                    std::fprintf(stderr, "%s: bad pixel in row %zu\n", kTestSet, n);
                    return false;
                }
                pixels[n][p] = static_cast<uint8_t>(v);
                // One input channel, so the row-major 8x8 image is already NHWC.
                images[n][p] = mnv3::kPixelToInput[v];
            }
            if (std::fscanf(f, "%d", &labels[n]) != 1 || labels[n] < 0 || labels[n] > 9)
            {
                std::fclose(f);
                std::fprintf(stderr, "%s: bad label in row %zu\n", kTestSet, n);
                return false;
            }
        }
        std::fclose(f);
        return true;
    }

    int argmax(const int8_t* outputs)
    {
        int best = 0;
        for (std::size_t c = 1; c < mnv3::kModelOutputSize; ++c)
        {
            if (outputs[c] > outputs[best])
            {
                best = static_cast<int>(c);
            }
        }
        return best;
    }

    int golden()
    {
        std::printf("# tflite_mobilenet_v3_int8 golden output: int8 outputs of the first 16 test digits\n");
        int8_t outputs[mnv3::kModelOutputSize];
        for (std::size_t n = 0; n < 16; ++n)
        {
            mnv3::forward(images[n], outputs, arena);
            for (std::size_t c = 0; c < mnv3::kModelOutputSize; ++c)
            {
                std::printf("%d%c", static_cast<int>(outputs[c]), c + 1 < mnv3::kModelOutputSize ? ' ' : '\n');
            }
        }
        return 0;
    }

    int bench()
    {
        int8_t outputs[mnv3::kModelOutputSize];
        int checksum = 0;
        const int passes = 10;
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes; ++pass)
        {
            for (std::size_t n = 0; n < mnv3::kTestCount; ++n)
            {
                mnv3::forward(images[n], outputs, arena);
                checksum += outputs[0];
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        std::printf("metric,value\n");
        std::printf("inferences,%d\n", passes * static_cast<int>(mnv3::kTestCount));
        std::printf("us_per_inference,%.3f\n", us / (passes * static_cast<double>(mnv3::kTestCount)));
        std::printf("arena_bytes,%zu\n", mnv3::kModelArenaSize);
        std::printf("checksum,%d\n", checksum);
        return 0;
    }
} // namespace

int main(int argc, char* argv[])
{
    if (!loadTestSet())
    {
        return 1;
    }
    if (argc > 1 && std::strcmp(argv[1], "--golden") == 0)
    {
        return golden();
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
    {
        return bench();
    }
    for (std::size_t g = 0; g < kGates; ++g)
    {
        if (mnv3::kGateChannels[g] > kMaxGateChannels)
        {
            std::fprintf(stderr, "gate %zu has %zu channels, more than %zu\n", g, mnv3::kGateChannels[g],
                         kMaxGateChannels);
            return 1;
        }
    }

    std::FILE* results = std::fopen(kResultsCsv, "w");
    if (results == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", kResultsCsv);
        return 1;
    }
    std::fprintf(results, "index,label,tinymind,tflm,keras,matches_tflm,confidence\n");

    std::size_t correct = 0;
    std::size_t correctTflm = 0;
    std::size_t correctKeras = 0;
    std::size_t sameAsTflm = 0;
    std::size_t outputsDiffering = 0;
    std::size_t sameClassAsKeras = 0;
    int8_t outputs[mnv3::kModelOutputSize];
    GateHook hook;
    for (std::size_t n = 0; n < mnv3::kTestCount; ++n)
    {
        hook.label = labels[n];
        ++digitCount[labels[n]];
        mnv3::forward(images[n], outputs, arena, hook);
        const int8_t* tflm = &mnv3::kTflmOutput[n * mnv3::kModelOutputSize];
        std::size_t differing = 0;
        for (std::size_t c = 0; c < mnv3::kModelOutputSize; ++c)
        {
            differing += (outputs[c] != tflm[c]) ? 1u : 0u;
        }
        outputsDiffering += differing;
        sameAsTflm += (differing == 0) ? 1u : 0u;
        const int predicted = argmax(outputs);
        const int predictedTflm = argmax(tflm);
        const int keras = mnv3::kKerasPrediction[n];
        correct += (predicted == labels[n]) ? 1u : 0u;
        correctTflm += (predictedTflm == labels[n]) ? 1u : 0u;
        correctKeras += (keras == labels[n]) ? 1u : 0u;
        sameClassAsKeras += (predicted == keras) ? 1u : 0u;
        // The softmax output grid is 1/256 with zero point -128.
        const int confidence = static_cast<int>(outputs[predicted]) - mnv3::kModelOutputZeroPoint;
        std::fprintf(results, "%zu,%d,%d,%d,%d,%d,%d\n", n, labels[n], predicted, predictedTflm, keras,
                     differing == 0 ? 1 : 0, confidence);
    }
    std::fclose(results);

    std::FILE* gates = std::fopen(kGatesCsv, "w");
    if (gates == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", kGatesCsv);
        return 1;
    }
    std::fprintf(gates, "gate,layer,digit,channel,mean\n");
    for (std::size_t g = 0; g < kGates; ++g)
    {
        for (int d = 0; d < 10; ++d)
        {
            for (std::size_t c = 0; c < mnv3::kGateChannels[g]; ++c)
            {
                std::fprintf(gates, "%zu,%zu,%d,%zu,%.5f\n", g, mnv3::kGateLayers[g], d, c,
                             digitCount[d] ? gateSum[g][d][c] / static_cast<double>(digitCount[d]) : 0.0);
            }
        }
    }
    std::fclose(gates);

    std::FILE* summary = std::fopen(kSummaryCsv, "w");
    if (summary == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", kSummaryCsv);
        return 1;
    }
    const double total = static_cast<double>(mnv3::kTestCount);
    std::fprintf(summary, "metric,value\n");
    std::fprintf(summary, "layers,%zu\n", mnv3::kModelLayerCount);
    std::fprintf(summary, "arena_bytes,%zu\n", mnv3::kModelArenaSize);
    std::fprintf(summary, "unshared_bytes,%zu\n", mnv3::kModelUnsharedSize);
    std::fprintf(summary, "busiest_layer_bytes,%zu\n", mnv3::kModelPeakLiveSize);
    std::fprintf(summary, "weight_bytes,%zu\n", mnv3::kModelWeightBytes);
    std::fprintf(summary, "accuracy,%.4f\n", correct / total);
    std::fprintf(summary, "accuracy_tflm,%.4f\n", correctTflm / total);
    std::fprintf(summary, "accuracy_keras,%.4f\n", correctKeras / total);
    std::fprintf(summary, "digits_matching_tflm,%zu\n", sameAsTflm);
    std::fprintf(summary, "outputs_differing_from_tflm,%zu\n", outputsDiffering);
    std::fprintf(summary, "same_class_as_keras,%zu\n", sameClassAsKeras);
    std::fclose(summary);

    std::printf("test digits:                    %zu\n", mnv3::kTestCount);
    std::printf("tinymind int8 accuracy:         %.4f\n", correct / total);
    std::printf("TFLM int8 accuracy:             %.4f\n", correctTflm / total);
    std::printf("float (Keras) accuracy:         %.4f\n", correctKeras / total);
    std::printf("same 10 outputs as TFLM:        %zu of %zu digits (%zu of %zu outputs differ)\n", sameAsTflm,
                mnv3::kTestCount, outputsDiffering, mnv3::kTestCount * mnv3::kModelOutputSize);
    std::printf("same class as Keras:            %zu of %zu\n", sameClassAsKeras, mnv3::kTestCount);
    std::printf("layers:                         %zu\n", mnv3::kModelLayerCount);
    std::printf("activation arena:               %zu bytes (unshared %zu, busiest layer %zu)\n",
                mnv3::kModelArenaSize, mnv3::kModelUnsharedSize, mnv3::kModelPeakLiveSize);
    std::printf("weights:                        %zu bytes\n", mnv3::kModelWeightBytes);
    std::printf("wrote %s, %s and %s\n", kResultsCsv, kGatesCsv, kSummaryCsv);
    // The generated model must compute exactly what TFLM computes.
    return outputsDiffering == 0 ? 0 : 1;
}
