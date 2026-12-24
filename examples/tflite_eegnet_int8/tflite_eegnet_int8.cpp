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

// EEGNet with ELU, trained in Keras to tell four kinds of motor imagery apart
// in 2 seconds of EEG, converted by TFLiteConverter and run as int8 code that
// apps/import_tflite generated. There are two models of the same trained
// network:
//
//   published_model.hpp   filters each of 38 electrodes in time, then combines
//                         the electrodes, as EEGNet is published
//   swapped_model.hpp     combines the electrodes first and filters the 16
//                         results in time: the same function in float, with
//                         about a tenth of the work and memory
//
// The driver runs both on 20 test trials and requires every output to equal
// the one TensorFlow Lite for Microcontrollers (TFLM) computed. The trials are
// too few to measure accuracy; --test-set does that on all the test trials,
// from a file that train.py writes and the repository does not hold.
//
// Built with TINYMIND_ENABLE_FLOAT=0 and TINYMIND_ENABLE_STD=0: the generated
// models need no float and no standard library.
//
//   ./tflite_eegnet_int8                     agreement with TFLM, CSVs
//   ./tflite_eegnet_int8 --test-set <file>   agreement and accuracy on every test trial
//   ./tflite_eegnet_int8 --golden            both models' int8 outputs
//   ./tflite_eegnet_int8 --bench             time per trial of both models, as CSV

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "published_model.hpp"
#include "swapped_model.hpp"
#include "reference.hpp"

namespace
{
    namespace P = eegnet_published;
    namespace S = eegnet_swapped;

    const char* const kResultsCsv = "tflite_eegnet_int8.csv";
    const char* const kSummaryCsv = "tflite_eegnet_int8_summary.csv";
    const char* const kTestSetCsv = "tflite_eegnet_int8_test_set.csv";
    const char* const kClassNames[] = {"left fist", "right fist", "rest", "feet"};

    constexpr std::size_t kInputSize = eegnet::kSamples * eegnet::kElectrodes;
    constexpr std::size_t kClasses = eegnet::kClasses;

    static_assert(P::kModelInputSize == kInputSize && S::kModelInputSize == kInputSize, "one trial");
    static_assert(P::kModelOutputSize == kClasses && S::kModelOutputSize == kClasses, "one output per class");
    static_assert(sizeof(kClassNames) / sizeof(kClassNames[0]) == kClasses, "one name per class");

    alignas(P::kModelArenaAlignment) int8_t publishedArena[P::kModelArenaSize];
    alignas(S::kModelArenaAlignment) int8_t swappedArena[S::kModelArenaSize];

    // The models take the same int8 values: [time][electrode][1] for one and
    // [time][1][electrode] for the other is the same order in memory.
    void runBoth(const int8_t* input, int8_t* published, int8_t* swapped)
    {
        P::forward(input, published, publishedArena);
        S::forward(input, swapped, swappedArena);
    }

    std::size_t argmax(const int8_t* outputs)
    {
        std::size_t best = 0;
        for (std::size_t c = 1; c < kClasses; ++c)
        {
            if (outputs[c] > outputs[best])
            {
                best = c;
            }
        }
        return best;
    }

    std::size_t differing(const int8_t* a, const int8_t* b)
    {
        std::size_t count = 0;
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            count += (a[c] != b[c]) ? 1u : 0u;
        }
        return count;
    }

    int golden()
    {
        std::printf("# tflite_eegnet_int8 golden output: int8 outputs of the published order, then of the swapped one\n");
        for (std::size_t t = 0; t < eegnet::kTrials; ++t)
        {
            int8_t published[kClasses];
            int8_t swapped[kClasses];
            runBoth(&eegnet::kInput[t * kInputSize], published, swapped);
            std::printf("%d %d %d %d  %d %d %d %d\n", published[0], published[1], published[2], published[3],
                        swapped[0], swapped[1], swapped[2], swapped[3]);
        }
        return 0;
    }

    template<typename Forward>
    double microseconds(Forward forward, int passes, int& checksum)
    {
        int8_t outputs[kClasses];
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes; ++pass)
        {
            for (std::size_t t = 0; t < eegnet::kTrials; ++t)
            {
                forward(&eegnet::kInput[t * kInputSize], outputs);
                checksum += outputs[0];
            }
        }
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        return elapsed.count() / (static_cast<double>(passes) * static_cast<double>(eegnet::kTrials));
    }

    int bench()
    {
        int checksum = 0;
        const double published = microseconds(
            [](const int8_t* x, int8_t* y) { P::forward(x, y, publishedArena); }, 20, checksum);
        const double swapped = microseconds(
            [](const int8_t* x, int8_t* y) { S::forward(x, y, swappedArena); }, 200, checksum);
        std::printf("metric,value\nus_published,%.2f\nus_swapped,%.2f\nchecksum,%d\n", published, swapped, checksum);
        return 0;
    }

    // Each record: a trial's int8 input, its class, and TFLM's outputs for the
    // published order and for the swapped one.
    int testSet(const char* path)
    {
        std::FILE* file = std::fopen(path, "rb");
        if (file == nullptr)
        {
            std::fprintf(stderr, "cannot read %s; `make regenerate` writes it\n", path);
            return 1;
        }
        static unsigned char record[kInputSize + 1 + 2 * kClasses];
        static int8_t input[kInputSize];
        std::size_t trials = 0;
        std::size_t wrong = 0;
        std::size_t publishedCorrect = 0;
        std::size_t confusion[kClasses][kClasses] = {};
        while (std::fread(record, 1, sizeof(record), file) == sizeof(record))
        {
            int8_t reference[2 * kClasses];
            std::memcpy(input, record, kInputSize);
            std::memcpy(reference, &record[kInputSize + 1], sizeof(reference));
            const std::size_t label = record[kInputSize];
            if (label >= kClasses)
            {
                std::fprintf(stderr, "%s: trial %zu has class %zu\n", path, trials, label);
                std::fclose(file);
                return 1;
            }
            int8_t published[kClasses];
            int8_t swapped[kClasses];
            runBoth(input, published, swapped);
            wrong += differing(published, reference) + differing(swapped, &reference[kClasses]);
            publishedCorrect += (argmax(published) == label) ? 1u : 0u;
            ++confusion[label][argmax(swapped)];
            ++trials;
        }
        std::fclose(file);
        std::FILE* csv = std::fopen(kTestSetCsv, "w");
        if (trials == 0 || csv == nullptr)
        {
            std::fprintf(stderr, trials == 0 ? "%s holds no trials\n" : "cannot write the results of %s\n", path);
            return 1;
        }
        std::size_t correct = 0;
        std::fprintf(csv, "true_class,left_fist,right_fist,rest,feet\n");
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            correct += confusion[c][c];
            std::fprintf(csv, "%s,%zu,%zu,%zu,%zu\n", kClassNames[c], confusion[c][0], confusion[c][1],
                         confusion[c][2], confusion[c][3]);
        }
        std::fclose(csv);
        const double percent = 100.0 / static_cast<double>(trials);
        std::printf("test trials:                    %zu\n", trials);
        std::printf("outputs differing from TFLM:    %zu of %zu\n", wrong, 2 * kClasses * trials);
        std::printf("accuracy, published order:      %.2f%%\n", percent * static_cast<double>(publishedCorrect));
        std::printf("accuracy, electrodes first:     %.2f%%\n", percent * static_cast<double>(correct));
        std::printf("wrote %s\n", kTestSetCsv);
        return wrong == 0 ? 0 : 1;
    }
} // namespace

int main(int argc, char* argv[])
{
    if (argc > 1 && std::strcmp(argv[1], "--golden") == 0)
    {
        return golden();
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
    {
        return bench();
    }
    if (argc > 2 && std::strcmp(argv[1], "--test-set") == 0)
    {
        return testSet(argv[2]);
    }

    std::FILE* results = std::fopen(kResultsCsv, "w");
    std::FILE* summary = std::fopen(kSummaryCsv, "w");
    if (results == nullptr || summary == nullptr)
    {
        std::fprintf(stderr, "cannot write %s and %s\n", kResultsCsv, kSummaryCsv);
        return 1;
    }
    std::fprintf(results, "trial,subject,true_class,published_class,swapped_class,"
                          "left_per256,right_per256,rest_per256,feet_per256\n");
    std::size_t publishedDiffering = 0;
    std::size_t swappedDiffering = 0;
    std::size_t sameClass = 0;
    std::size_t correct = 0;
    for (std::size_t t = 0; t < eegnet::kTrials; ++t)
    {
        // Garbage in the arenas: a trial must not depend on the one before.
        std::memset(publishedArena, 0x5A, sizeof(publishedArena));
        std::memset(swappedArena, 0x5A, sizeof(swappedArena));
        int8_t published[kClasses];
        int8_t swapped[kClasses];
        runBoth(&eegnet::kInput[t * kInputSize], published, swapped);
        publishedDiffering += differing(published, &eegnet::kTflmPublished[t * kClasses]);
        swappedDiffering += differing(swapped, &eegnet::kTflmSwapped[t * kClasses]);
        const std::size_t label = eegnet::kLabel[t];
        sameClass += (argmax(published) == argmax(swapped)) ? 1u : 0u;
        correct += (argmax(swapped) == label) ? 1u : 0u;
        std::fprintf(results, "%zu,%d,%s,%s,%s", t, static_cast<int>(eegnet::kSubject[t]), kClassNames[label],
                     kClassNames[argmax(published)], kClassNames[argmax(swapped)]);
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            std::fprintf(results, ",%d", static_cast<int>(swapped[c]) - static_cast<int>(S::kModelOutputZeroPoint));
        }
        std::fprintf(results, "\n");
    }
    std::fclose(results);

    const std::size_t outputs = eegnet::kTrials * kClasses;
    std::printf("trials:                                  %zu\n", eegnet::kTrials);
    std::printf("published order, differing from TFLM:    %zu of %zu outputs\n", publishedDiffering, outputs);
    std::printf("electrodes first, differing from TFLM:   %zu of %zu outputs\n", swappedDiffering, outputs);
    std::printf("both orders name the same class:         %zu of %zu\n", sameClass, eegnet::kTrials);
    std::printf("electrodes first, correct class:         %zu of %zu (see --test-set for the accuracy)\n", correct,
                eegnet::kTrials);
    std::printf("memory, published order:                 %zu B input + %zu B arena\n", P::kModelInputSize,
                P::kModelArenaSize);
    std::printf("memory, electrodes first:                %zu B input + %zu B arena\n", S::kModelInputSize,
                S::kModelArenaSize);
    std::printf("weights:                                 %zu B and %zu B\n", P::kModelWeightBytes,
                S::kModelWeightBytes);
    std::fprintf(summary, "metric,value\ntrials,%zu\npublished_differing,%zu\nswapped_differing,%zu\n",
                 eegnet::kTrials, publishedDiffering, swappedDiffering);
    std::fprintf(summary, "same_class,%zu\nswapped_correct,%zu\ninput_bytes,%zu\n", sameClass, correct, kInputSize);
    std::fprintf(summary, "published_arena_bytes,%zu\nswapped_arena_bytes,%zu\n", P::kModelArenaSize,
                 S::kModelArenaSize);
    std::fprintf(summary, "published_weight_bytes,%zu\nswapped_weight_bytes,%zu\n", P::kModelWeightBytes,
                 S::kModelWeightBytes);
    std::fclose(summary);
    std::printf("wrote %s and %s\n", kResultsCsv, kSummaryCsv);
    return (publishedDiffering == 0 && swappedDiffering == 0) ? 0 : 1;
}
