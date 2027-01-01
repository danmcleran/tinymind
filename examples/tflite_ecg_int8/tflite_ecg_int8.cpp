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

// A small network, trained in Keras, that sorts heartbeats into three classes
// (N: normal and bundle branch block, S: early beats from above the
// ventricles, V: ventricular), converted by TFLiteConverter and run as int8
// code that apps/import_tflite generated.
//
// The driver runs it on 60 test beats and requires every output to equal the
// one TensorFlow Lite for Microcontrollers (TFLM) computed. Those hold as many
// beats of each class, so they do not show how good the network is; --test-set
// does that on all the test beats, from a file that train.py writes and the
// repository does not hold.
//
// Built with TINYMIND_ENABLE_FLOAT=0 and TINYMIND_ENABLE_STD=0: the generated
// model needs no float and no standard library.
//
//   ./tflite_ecg_int8                     agreement with TFLM, CSVs
//   ./tflite_ecg_int8 --test-set <file>   agreement and results on every test beat
//   ./tflite_ecg_int8 --golden            the model's int8 outputs
//   ./tflite_ecg_int8 --bench             time per beat, as CSV

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "ecg_model.hpp"
#include "reference.hpp"

namespace
{
    namespace R = ecg_reference;

    const char* const kResultsCsv = "tflite_ecg_int8.csv";
    const char* const kSummaryCsv = "tflite_ecg_int8_summary.csv";
    const char* const kSignalsCsv = "tflite_ecg_int8_signals.csv";
    const char* const kTestSetCsv = "tflite_ecg_int8_test_set.csv";
    const char* const kClassNames[] = {"N", "S", "V"};

    constexpr std::size_t kClasses = R::kClasses;

    static_assert(ecg::kModelInputSize == R::kInputs, "one beat");
    static_assert(R::kInputs == 2 * R::kSamples + R::kSpacings, "two values per sample, then the spacing");
    static_assert(ecg::kModelOutputSize == kClasses, "one output per class");
    static_assert(sizeof(kClassNames) / sizeof(kClassNames[0]) == kClasses, "one name per class");

    alignas(ecg::kModelArenaAlignment) int8_t arena[ecg::kModelArenaSize];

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
        std::printf("# tflite_ecg_int8 golden output: int8 outputs for N, S and V\n");
        for (std::size_t b = 0; b < R::kBeats; ++b)
        {
            int8_t outputs[kClasses];
            ecg::forward(&R::kInput[b * R::kInputs], outputs, arena);
            std::printf("%d %d %d\n", outputs[0], outputs[1], outputs[2]);
        }
        return 0;
    }

    int bench()
    {
        constexpr int kPasses = 1000;
        int8_t outputs[kClasses];
        int checksum = 0;
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        for (int pass = 0; pass < kPasses; ++pass)
        {
            for (std::size_t b = 0; b < R::kBeats; ++b)
            {
                ecg::forward(&R::kInput[b * R::kInputs], outputs, arena);
                checksum += outputs[0];
            }
        }
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        std::printf("metric,value\nus_per_beat,%.3f\nchecksum,%d\n",
                    elapsed.count() / (static_cast<double>(kPasses) * static_cast<double>(R::kBeats)), checksum);
        return 0;
    }

    // The samples of every beat, for the plot: the beat and how much it differs
    // from the person's usual beat.
    bool writeSignals()
    {
        std::FILE* csv = std::fopen(kSignalsCsv, "w");
        if (csv == nullptr)
        {
            return false;
        }
        std::fprintf(csv, "beat,sample,signal_q,less_usual_q\n");
        for (std::size_t b = 0; b < R::kBeats; ++b)
        {
            const int8_t* input = &R::kInput[b * R::kInputs];
            for (std::size_t n = 0; n < R::kSamples; ++n)
            {
                std::fprintf(csv, "%zu,%zu,%d,%d\n", b, n, input[2 * n + 1] - static_cast<int>(ecg::kModelInputZeroPoint),
                             input[2 * n] - static_cast<int>(ecg::kModelInputZeroPoint));
            }
        }
        return std::fclose(csv) == 0;
    }

    double percent(const std::size_t part, const std::size_t whole)
    {
        return (whole == 0) ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(whole);
    }

    // Each record: a beat's int8 input, its class, and TFLM's outputs.
    int testSet(const char* path)
    {
        std::FILE* file = std::fopen(path, "rb");
        if (file == nullptr)
        {
            std::fprintf(stderr, "cannot read %s; `make regenerate` writes it\n", path);
            return 1;
        }
        unsigned char record[R::kInputs + 1 + kClasses];
        std::size_t beats = 0;
        std::size_t wrong = 0;
        std::size_t confusion[kClasses][kClasses] = {};
        while (std::fread(record, 1, sizeof(record), file) == sizeof(record))
        {
            int8_t input[R::kInputs];
            int8_t reference[kClasses];
            std::memcpy(input, record, sizeof(input));
            std::memcpy(reference, &record[R::kInputs + 1], sizeof(reference));
            const std::size_t label = record[R::kInputs];
            if (label >= kClasses)
            {
                std::fprintf(stderr, "%s: beat %zu has class %zu\n", path, beats, label);
                std::fclose(file);
                return 1;
            }
            int8_t outputs[kClasses];
            ecg::forward(input, outputs, arena);
            wrong += differing(outputs, reference);
            ++confusion[label][argmax(outputs)];
            ++beats;
        }
        std::fclose(file);
        if (beats == 0)
        {
            std::fprintf(stderr, "%s holds no beats\n", path);
            return 1;
        }
        std::FILE* csv = std::fopen(kTestSetCsv, "w");
        if (csv == nullptr)
        {
            std::fprintf(stderr, "cannot write %s\n", kTestSetCsv);
            return 1;
        }
        std::printf("test beats:                     %zu\n", beats);
        std::printf("outputs differing from TFLM:    %zu of %zu\n", wrong, kClasses * beats);
        std::fprintf(csv, "true_class,as_N,as_S,as_V\n");
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            std::size_t ofClass = 0;
            std::size_t named = 0;
            for (std::size_t k = 0; k < kClasses; ++k)
            {
                ofClass += confusion[c][k];
                named += confusion[k][c];
            }
            std::printf("%s: %6zu beats, %5.1f%% found; %5.1f%% of those named %s are right\n", kClassNames[c], ofClass,
                        percent(confusion[c][c], ofClass), percent(confusion[c][c], named), kClassNames[c]);
            std::fprintf(csv, "%s,%zu,%zu,%zu\n", kClassNames[c], confusion[c][0], confusion[c][1], confusion[c][2]);
        }
        std::fclose(csv);
        std::printf("wrote %s\n", kTestSetCsv);
        return (wrong == 0) ? 0 : 1;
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
    if (results == nullptr || summary == nullptr || !writeSignals())
    {
        std::fprintf(stderr, "cannot write %s, %s and %s\n", kResultsCsv, kSummaryCsv, kSignalsCsv);
        return 1;
    }
    std::fprintf(results, "beat,recording,true_class,named_class,N_per256,S_per256,V_per256\n");
    std::size_t wrong = 0;
    std::size_t correct[kClasses] = {};
    std::size_t beats[kClasses] = {};
    for (std::size_t b = 0; b < R::kBeats; ++b)
    {
        // Garbage in the arena: a beat must not depend on the one before.
        std::memset(arena, 0x5A, sizeof(arena));
        int8_t outputs[kClasses];
        ecg::forward(&R::kInput[b * R::kInputs], outputs, arena);
        wrong += differing(outputs, &R::kTflm[b * kClasses]);
        const std::size_t label = R::kLabel[b];
        const std::size_t named = argmax(outputs);
        ++beats[label];
        correct[label] += (named == label) ? 1u : 0u;
        std::fprintf(results, "%zu,%d,%s,%s", b, static_cast<int>(R::kRecord[b]), kClassNames[label],
                     kClassNames[named]);
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            std::fprintf(results, ",%d", static_cast<int>(outputs[c]) - static_cast<int>(ecg::kModelOutputZeroPoint));
        }
        std::fprintf(results, "\n");
    }
    std::fclose(results);

    std::printf("beats:                     %zu\n", R::kBeats);
    std::printf("differing from TFLM:       %zu of %zu outputs\n", wrong, R::kBeats * kClasses);
    for (std::size_t c = 0; c < kClasses; ++c)
    {
        std::printf("class %s named correctly:   %zu of %zu\n", kClassNames[c], correct[c], beats[c]);
    }
    std::printf("memory:                    %zu B input + %zu B arena\n", ecg::kModelInputSize, ecg::kModelArenaSize);
    std::printf("weights:                   %zu B\n", ecg::kModelWeightBytes);
    std::fprintf(summary, "metric,value\nbeats,%zu\ndiffering,%zu\ninput_bytes,%zu\narena_bytes,%zu\nweight_bytes,%zu\n",
                 R::kBeats, wrong, ecg::kModelInputSize, ecg::kModelArenaSize, ecg::kModelWeightBytes);
    std::fclose(summary);
    std::printf("wrote %s, %s and %s\n", kResultsCsv, kSummaryCsv, kSignalsCsv);
    return (wrong == 0) ? 0 : 1;
}
