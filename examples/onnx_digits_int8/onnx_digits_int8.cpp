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

// A residual int8 CNN on the UCI optical digits, run from the model.hpp that
// apps/import_onnx/tinymind_model_codegen.py generated from an ONNX Runtime
// quantized model (see train.py). The model, its weights and its memory plan
// are all generated; this file only reads the test set, quantizes each digit
// through the input table, and calls forward().
//
// Built with TINYMIND_ENABLE_FLOAT=0 and TINYMIND_ENABLE_STD=0: the generated
// model needs no float and no standard library.
//
//   ./onnx_digits_int8            accuracy, agreement with ONNX Runtime, CSVs
//   ./onnx_digits_int8 --golden   int8 logits of the first 16 test digits
//   ./onnx_digits_int8 --bench    inference time, as CSV
//   ./onnx_digits_int8 --drift    accuracy under a simulated sensor drift, with
//                                 and without test-time adaptation, as CSVs

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "model.hpp"
#include "model_int4.hpp"
#include "model_palette.hpp"
#include "model_blob.hpp"
#include "model_int16x8.hpp"
#include "model_adapt.hpp"
#include "reference.hpp"

namespace
{
    const char* const kTestSet = "../../optical_digits/optdigits.tes";
    const char* const kResultsCsv = "onnx_digits_int8.csv";
    const char* const kPlanCsv = "onnx_digits_int8_plan.csv";
    const char* const kSummaryCsv = "onnx_digits_int8_summary.csv";
    const char* const kLogitsCsv = "onnx_digits_int8_logits.csv";
    const char* const kInt8Blob = "../models/digits_int8.bin";
    const char* const kQatBlob = "../models/digits_qat_int8.bin";
    const char* const kTrainSet = "../../optical_digits/optdigits.tra";
    const char* const kDriftCsv = "onnx_digits_int8_drift.csv";
    const char* const kDriftStreamCsv = "onnx_digits_int8_drift_stream.csv";

    // Two weight-blob slots, as a device keeps the bound blob and the update.
    uint8_t blobSlot[2][digits::blob::kModelBlobSize];
    digits::blob::ModelParams blobParams[2];

    // The test-time adaptive model (model_adapt.hpp).
    digits::tta::ModelCalibration ttaCalibration;
    digits::tta::ModelAdaptationTargets ttaTargets;
    digits::tta::ModelAdaptation ttaAdaptation;

    alignas(digits::kModelArenaAlignment) int8_t arena[digits::kModelArenaSize];
    alignas(digits::int16x8::kModelArenaAlignment) int16_t arena16[digits::int16x8::kModelArenaSize / sizeof(int16_t)];

    int8_t images[digits::kTestCount][digits::kModelInputSize];
    int16_t images16[digits::kTestCount][digits::kModelInputSize];
    uint8_t pixels[digits::kTestCount][digits::kModelInputSize];
    int labels[digits::kTestCount];

    bool loadTestSet()
    {
        std::FILE* f = std::fopen(kTestSet, "r");
        if (f == nullptr)
        {
            std::fprintf(stderr, "cannot open %s\n", kTestSet);
            return false;
        }
        for (std::size_t n = 0; n < digits::kTestCount; ++n)
        {
            for (std::size_t p = 0; p < digits::kModelInputSize; ++p)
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
                images[n][p] = digits::kPixelToInput[v];
                images16[n][p] = digits::kPixelToInput16[v];
            }
            if (std::fscanf(f, "%d", &labels[n]) != 1)
            {
                std::fclose(f);
                std::fprintf(stderr, "%s: missing label in row %zu\n", kTestSet, n);
                return false;
            }
        }
        std::fclose(f);
        return true;
    }

    // Read a blob file into a slot; its size in bytes, or 0.
    std::size_t loadBlob(const char* path, uint8_t* slot)
    {
        std::FILE* f = std::fopen(path, "rb");
        if (f == nullptr)
        {
            std::fprintf(stderr, "cannot open %s\n", path);
            return 0;
        }
        const std::size_t n = std::fread(slot, 1, digits::blob::kModelBlobSize, f);
        std::fclose(f);
        return n;
    }

    template<typename T>
    int argmax(const T* logits)
    {
        int best = 0;
        for (std::size_t c = 1; c < digits::kModelOutputSize; ++c)
        {
            if (logits[c] > logits[best])
            {
                best = static_cast<int>(c);
            }
        }
        return best;
    }

    int golden()
    {
        std::printf("# onnx_digits_int8 golden output: int8 logits of the first 16 test digits\n");
        int8_t logits[digits::kModelOutputSize];
        for (std::size_t n = 0; n < 16; ++n)
        {
            digits::forward(images[n], logits, arena);
            for (std::size_t c = 0; c < digits::kModelOutputSize; ++c)
            {
                std::printf("%d%c", static_cast<int>(logits[c]), c + 1 < digits::kModelOutputSize ? ' ' : '\n');
            }
        }
        return 0;
    }

    // The drift study (--drift). A sensor whose gain and offset have drifted
    // reads a pixel intensity x in [0, 1] as gain * x + offset, clipped to
    // [0, 1]; on the model's input grid (scale 1/255, zero point -128) that is
    // q' = clamp(round(gain * (q + 128)) + offset * 255) - 128. The gain is in
    // thousandths and the offset in input steps (1/255).
    const std::size_t kCalibrationDigits = 256;   // the first training digits
    const uint32_t kDriftMomentumShift = 5;       // EMA momentum 2^-5
    const std::size_t kDriftOrders = 10;          // stream orders per drift
    const std::size_t kQuarter = 4;               // observe one frame in four
    const int32_t kDriftGains[] = {1000, 800, 600, 400};
    const int32_t kDriftOffsets[] = {-26, 0, 26, 51, 77};

    int8_t trainImages[kCalibrationDigits][digits::kModelInputSize];
    std::size_t streamOrder[digits::kTestCount];

    void driftImage(const int8_t* in, int8_t* out, int32_t gainMilli, int32_t offset)
    {
        for (std::size_t p = 0; p < digits::kModelInputSize; ++p)
        {
            const int32_t x = static_cast<int32_t>(in[p]) + 128;
            int32_t y = (x * gainMilli + 500) / 1000 + offset;
            y = (y < 0) ? 0 : ((y > 255) ? 255 : y);
            out[p] = static_cast<int8_t>(y - 128);
        }
    }

    // A shuffle of the test digits (Fisher-Yates over a 32-bit LCG).
    void shuffleStream(uint32_t seed)
    {
        for (std::size_t n = 0; n < digits::kTestCount; ++n)
        {
            streamOrder[n] = n;
        }
        uint32_t state = seed;
        for (std::size_t n = digits::kTestCount - 1; n > 0; --n)
        {
            state = state * 1664525u + 1013904223u;
            const std::size_t k = static_cast<std::size_t>(state >> 8) % (n + 1);
            const std::size_t t = streamOrder[n];
            streamOrder[n] = streamOrder[k];
            streamOrder[k] = t;
        }
    }

    bool loadCalibrationDigits()
    {
        std::FILE* f = std::fopen(kTrainSet, "r");
        if (f == nullptr)
        {
            std::fprintf(stderr, "cannot open %s\n", kTrainSet);
            return false;
        }
        for (std::size_t n = 0; n < kCalibrationDigits; ++n)
        {
            int v = 0;
            for (std::size_t p = 0; p < digits::kModelInputSize; ++p)
            {
                if (std::fscanf(f, "%d,", &v) != 1 || v < 0 || v > 16)
                {
                    std::fclose(f);
                    std::fprintf(stderr, "%s: bad pixel in row %zu\n", kTrainSet, n);
                    return false;
                }
                trainImages[n][p] = digits::kPixelToInput[v];
            }
            if (std::fscanf(f, "%d", &v) != 1)
            {
                std::fclose(f);
                std::fprintf(stderr, "%s: missing label in row %zu\n", kTrainSet, n);
                return false;
            }
        }
        std::fclose(f);
        return true;
    }

    // Accuracy of forwardAdapted() over the test digits in streamOrder, all
    // drifted alike, observing every frame (every == 1) or one in every.
    double adaptedAccuracy(const digits::tta::ModelAdaptationTargets& targets, int32_t gainMilli, int32_t offset,
                           std::size_t every)
    {
        int8_t drifted[digits::kModelInputSize];
        int8_t logits[digits::kModelOutputSize];
        digits::tta::initAdaptation(ttaAdaptation, targets, kDriftMomentumShift);
        std::size_t correct = 0;
        for (std::size_t i = 0; i < digits::kTestCount; ++i)
        {
            const std::size_t n = streamOrder[i];
            driftImage(images[n], drifted, gainMilli, offset);
            digits::tta::forwardAdapted(ttaAdaptation, drifted, logits, arena, (i % every) == 0);
            correct += (argmax(logits) == labels[n]) ? 1u : 0u;
        }
        return correct / static_cast<double>(digits::kTestCount);
    }

    void meanAndDeviation(const double* v, std::size_t n, double& mean, double& deviation)
    {
        mean = 0.0;
        for (std::size_t k = 0; k < n; ++k)
        {
            mean += v[k];
        }
        mean /= static_cast<double>(n);
        double squares = 0.0;
        for (std::size_t k = 0; k < n; ++k)
        {
            squares += (v[k] - mean) * (v[k] - mean);
        }
        deviation = std::sqrt(squares / static_cast<double>(n - 1));
    }

    int drift()
    {
        if (!loadCalibrationDigits())
        {
            return 1;
        }
        // The clean targets, from training digits the test stream never sees.
        int8_t logits[digits::kModelOutputSize];
        digits::tta::resetCalibration(ttaCalibration);
        for (std::size_t n = 0; n < kCalibrationDigits; ++n)
        {
            digits::tta::calibrate(ttaCalibration, trainImages[n], logits, arena);
        }
        digits::tta::calibrationTargets(ttaCalibration, ttaTargets);

        std::FILE* grid = std::fopen(kDriftCsv, "w");
        if (grid == nullptr)
        {
            std::fprintf(stderr, "cannot write %s\n", kDriftCsv);
            return 1;
        }
        std::fprintf(grid, "gain,offset,shipped,adapted_mean,adapted_std,adapted_min,quarter_mean,quarter_std\n");
        std::printf("drift (gain, offset)   shipped   adapted (10 orders)   observing 1 in 4\n");
        for (const int32_t gain : kDriftGains)
        {
            for (const int32_t offset : kDriftOffsets)
            {
                int8_t drifted[digits::kModelInputSize];
                std::size_t shippedCorrect = 0;
                for (std::size_t n = 0; n < digits::kTestCount; ++n)
                {
                    driftImage(images[n], drifted, gain, offset);
                    digits::forward(drifted, logits, arena);
                    shippedCorrect += (argmax(logits) == labels[n]) ? 1u : 0u;
                }
                const double shipped = shippedCorrect / static_cast<double>(digits::kTestCount);
                double every[kDriftOrders];
                double quarter[kDriftOrders];
                double worst = 1.0;
                for (std::size_t k = 0; k < kDriftOrders; ++k)
                {
                    shuffleStream(static_cast<uint32_t>(k + 1));
                    every[k] = adaptedAccuracy(ttaTargets, gain, offset, 1);
                    quarter[k] = adaptedAccuracy(ttaTargets, gain, offset, kQuarter);
                    worst = (every[k] < worst) ? every[k] : worst;
                }
                double everyMean = 0.0;
                double everyDeviation = 0.0;
                double quarterMean = 0.0;
                double quarterDeviation = 0.0;
                meanAndDeviation(every, kDriftOrders, everyMean, everyDeviation);
                meanAndDeviation(quarter, kDriftOrders, quarterMean, quarterDeviation);
                const double g = gain / 1000.0;
                const double o = offset / 255.0;
                std::fprintf(grid, "%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", g, o, shipped, everyMean,
                             everyDeviation, worst, quarterMean, quarterDeviation);
                std::printf("(%.1f, %+.2f)           %.4f    %.4f +- %.4f       %.4f +- %.4f\n", g, o, shipped,
                            everyMean, everyDeviation, quarterMean, quarterDeviation);
            }
        }
        std::fclose(grid);

        // A drift that grows over the stream: the gain falls from 1 to 0.4 and
        // the offset from 0 to -26/255 across the test digits, in file order.
        std::FILE* stream = std::fopen(kDriftStreamCsv, "w");
        if (stream == nullptr)
        {
            std::fprintf(stderr, "cannot write %s\n", kDriftStreamCsv);
            return 1;
        }
        std::fprintf(stream, "index,gain,offset,shipped,adapted,quarter\n");
        digits::tta::ModelAdaptation quarterAdaptation;
        digits::tta::initAdaptation(ttaAdaptation, ttaTargets, kDriftMomentumShift);
        digits::tta::initAdaptation(quarterAdaptation, ttaTargets, kDriftMomentumShift);
        const int32_t last = static_cast<int32_t>(digits::kTestCount) - 1;
        std::size_t shippedCorrect = 0;
        std::size_t adaptedCorrect = 0;
        for (std::size_t n = 0; n < digits::kTestCount; ++n)
        {
            const int32_t i = static_cast<int32_t>(n);
            const int32_t gain = 1000 - (600 * i + last / 2) / last;
            const int32_t offset = -((26 * i + last / 2) / last);
            int8_t drifted[digits::kModelInputSize];
            driftImage(images[n], drifted, gain, offset);
            digits::forward(drifted, logits, arena);
            const int shipped = (argmax(logits) == labels[n]) ? 1 : 0;
            digits::tta::forwardAdapted(ttaAdaptation, drifted, logits, arena);
            const int adapted = (argmax(logits) == labels[n]) ? 1 : 0;
            digits::tta::forwardAdapted(quarterAdaptation, drifted, logits, arena, (n % kQuarter) == 0);
            const int quarter = (argmax(logits) == labels[n]) ? 1 : 0;
            shippedCorrect += static_cast<std::size_t>(shipped);
            adaptedCorrect += static_cast<std::size_t>(adapted);
            std::fprintf(stream, "%zu,%.3f,%.4f,%d,%d,%d\n", n, gain / 1000.0, offset / 255.0, shipped, adapted,
                         quarter);
        }
        std::fclose(stream);
        std::printf("growing drift (gain 1 -> 0.4, offset 0 -> -0.10): shipped %.4f, adapted %.4f\n",
                    shippedCorrect / static_cast<double>(digits::kTestCount),
                    adaptedCorrect / static_cast<double>(digits::kTestCount));
        std::printf("wrote %s and %s\n", kDriftCsv, kDriftStreamCsv);
        return 0;
    }

    int bench()
    {
        int8_t logits[digits::kModelOutputSize];
        int checksum = 0;
        const int passes = 20;
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes; ++pass)
        {
            for (std::size_t n = 0; n < digits::kTestCount; ++n)
            {
                digits::forward(images[n], logits, arena);
                checksum += logits[0];
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        std::printf("metric,value\n");
        std::printf("inferences,%d\n", passes * static_cast<int>(digits::kTestCount));
        std::printf("us_per_inference,%.3f\n", us / (passes * static_cast<double>(digits::kTestCount)));
        std::printf("arena_bytes,%zu\n", digits::kModelArenaSize);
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
    if (argc > 1 && std::strcmp(argv[1], "--drift") == 0)
    {
        return drift();
    }

    std::FILE* results = std::fopen(kResultsCsv, "w");
    if (results == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", kResultsCsv);
        return 1;
    }
    std::fprintf(results, "index,label,tinymind,tinymind_int4,tinymind_16x8,onnxruntime,float,tinymind_palette");
    for (std::size_t p = 0; p < digits::kModelInputSize; ++p)
    {
        std::fprintf(results, ",p%zu", p);
    }
    std::fprintf(results, "\n");

    std::size_t correct = 0;
    std::size_t correctInt4 = 0;
    std::size_t agreeInt4 = 0;
    std::size_t correctPalette = 0;
    std::size_t agreePalette = 0;
    std::size_t agreeOrt = 0;
    std::size_t correctOrt = 0;
    std::size_t correctFloat = 0;
    std::size_t correct16 = 0;
    std::size_t agreeFloat = 0;
    std::size_t agreeFloat16 = 0;
    double error8 = 0.0;
    double error16 = 0.0;
    double worst8 = 0.0;
    double worst16 = 0.0;
    std::FILE* logitsCsv = std::fopen(kLogitsCsv, "w");
    if (logitsCsv == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", kLogitsCsv);
        return 1;
    }
    std::fprintf(logitsCsv, "index,class,reference,int8,int16x8\n");
    int8_t logits[digits::kModelOutputSize];
    int16_t logits16[digits::kModelOutputSize];
    for (std::size_t n = 0; n < digits::kTestCount; ++n)
    {
        digits::forward(images[n], logits, arena);
        const int predicted = argmax(logits);
        digits::int16x8::forward(images16[n], logits16, arena16);
        const int predicted16 = argmax(logits16);
        correct16 += (predicted16 == labels[n]) ? 1u : 0u;
        agreeFloat += (predicted == digits::kFloatPrediction[n]) ? 1u : 0u;
        agreeFloat16 += (predicted16 == digits::kFloatPrediction[n]) ? 1u : 0u;
        if (n < digits::kReferenceLogitCount)
        {
            // Logits in real units, against the int8-weight model run in float.
            for (std::size_t c = 0; c < digits::kModelOutputSize; ++c)
            {
                const double ref = digits::kReferenceLogits[n * digits::kModelOutputSize + c];
                const double v8 = (logits[c] - digits::kModelOutputZeroPoint) *
                                  static_cast<double>(digits::kModelOutputScale);
                const double v16 = logits16[c] * static_cast<double>(digits::int16x8::kModelOutputScale);
                const double e8 = (v8 > ref) ? v8 - ref : ref - v8;
                const double e16 = (v16 > ref) ? v16 - ref : ref - v16;
                error8 += e8;
                error16 += e16;
                worst8 = (e8 > worst8) ? e8 : worst8;
                worst16 = (e16 > worst16) ? e16 : worst16;
                std::fprintf(logitsCsv, "%zu,%zu,%.6f,%.6f,%.6f\n", n, c, ref, v8, v16);
            }
        }
        digits::int4::forward(images[n], logits, arena);
        const int predictedInt4 = argmax(logits);
        correctInt4 += (predictedInt4 == labels[n]) ? 1u : 0u;
        agreeInt4 += (predictedInt4 == predicted) ? 1u : 0u;
        digits::palette::forward(images[n], logits, arena);
        const int predictedPalette = argmax(logits);
        correctPalette += (predictedPalette == labels[n]) ? 1u : 0u;
        agreePalette += (predictedPalette == predicted) ? 1u : 0u;
        const int ort = digits::kOrtPrediction[n];
        const int flt = digits::kFloatPrediction[n];
        correct += (predicted == labels[n]) ? 1u : 0u;
        agreeOrt += (predicted == ort) ? 1u : 0u;
        correctOrt += (ort == labels[n]) ? 1u : 0u;
        correctFloat += (flt == labels[n]) ? 1u : 0u;
        std::fprintf(results, "%zu,%d,%d,%d,%d,%d,%d,%d", n, labels[n], predicted, predictedInt4, predicted16, ort, flt,
                     predictedPalette);
        for (std::size_t p = 0; p < digits::kModelInputSize; ++p)
        {
            std::fprintf(results, ",%d", static_cast<int>(pixels[n][p]));
        }
        std::fprintf(results, "\n");
    }
    std::fclose(results);
    std::fclose(logitsCsv);
    const double referenceCount = static_cast<double>(digits::kReferenceLogitCount * digits::kModelOutputSize);

    // The test-time adaptive model, calibrated on the first 64 digits. Until
    // it observes a frame it runs on the shipped parameters, so its logits
    // are forward()'s; benchmarks/tier1_onboard times it on drifted frames.
    digits::tta::resetCalibration(ttaCalibration);
    for (std::size_t n = 0; n < 64u; ++n)
    {
        digits::tta::calibrate(ttaCalibration, images[n], logits, arena);
    }
    digits::tta::calibrationTargets(ttaCalibration, ttaTargets);
    digits::tta::initAdaptation(ttaAdaptation, ttaTargets, 3u);
    for (std::size_t n = 0; n < digits::kTestCount; ++n)
    {
        int8_t adaptedLogits[digits::kModelOutputSize];
        digits::forward(images[n], logits, arena);
        digits::tta::forwardAdapted(ttaAdaptation, images[n], adaptedLogits, arena, false);
        if (std::memcmp(logits, adaptedLogits, sizeof(logits)) != 0)
        {
            std::fprintf(stderr, "model_adapt.hpp: digit %zu differs from forward() before any frame is observed\n", n);
            return 1;
        }
    }

    // The weight-blob model: bind the int8 model's blob (slot 0), then take
    // an update to the QAT model's weights in slot 1. A corrupted update is
    // refused and slot 0 stays in service; the intact one binds.
    using digits::blob::bindWeights;
    const std::size_t int8BlobSize = loadBlob(kInt8Blob, blobSlot[0]);
    const tinymind::WeightBlobStatus int8Bound = bindWeights(blobSlot[0], int8BlobSize, blobParams[0]);
    if (int8Bound != tinymind::WeightBlobStatus::Ok)
    {
        std::fprintf(stderr, "%s: %s\n", kInt8Blob, tinymind::weightBlobStatusName(int8Bound));
        return 1;
    }
    std::size_t blobAgree = 0;
    for (std::size_t n = 0; n < digits::kTestCount; ++n)
    {
        int8_t blobLogits[digits::kModelOutputSize];
        digits::forward(images[n], logits, arena);
        digits::blob::forward(blobParams[0], images[n], blobLogits, arena);
        blobAgree += (std::memcmp(logits, blobLogits, sizeof(logits)) == 0) ? 1u : 0u;
    }
    const std::size_t qatBlobSize = loadBlob(kQatBlob, blobSlot[1]);
    blobSlot[1][qatBlobSize / 2] = static_cast<uint8_t>(blobSlot[1][qatBlobSize / 2] ^ 0x10u);
    const tinymind::WeightBlobStatus corrupted = bindWeights(blobSlot[1], qatBlobSize, blobParams[1]);
    blobSlot[1][qatBlobSize / 2] = static_cast<uint8_t>(blobSlot[1][qatBlobSize / 2] ^ 0x10u);
    tinymind::WeightBlobHeader update = {0, 0, 0, 0};
    const tinymind::WeightBlobStatus updated = bindWeights(blobSlot[1], qatBlobSize, blobParams[1], &update);
    if (corrupted == tinymind::WeightBlobStatus::Ok || updated != tinymind::WeightBlobStatus::Ok)
    {
        std::fprintf(stderr, "%s: corrupted copy %s, intact copy %s\n", kQatBlob,
                     tinymind::weightBlobStatusName(corrupted), tinymind::weightBlobStatusName(updated));
        return 1;
    }
    std::size_t correctUpdate = 0;
    for (std::size_t n = 0; n < digits::kTestCount; ++n)
    {
        digits::blob::forward(blobParams[1], images[n], logits, arena);
        correctUpdate += (argmax(logits) == labels[n]) ? 1u : 0u;
    }

    std::FILE* plan = std::fopen(kPlanCsv, "w");
    if (plan == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", kPlanCsv);
        return 1;
    }
    std::fprintf(plan, "offset,size,first_layer,last_layer,outputs\n");
    for (std::size_t b = 0; b < digits::kModelBufferCount; ++b)
    {
        const digits::ModelBuffer& buf = digits::kModelBuffers[b];
        std::fprintf(plan, "%zu,%zu,%zu,%zu,%s\n", buf.offset, buf.size, buf.first_layer, buf.last_layer,
                     buf.outputs);
    }
    std::fclose(plan);

    std::FILE* summary = std::fopen(kSummaryCsv, "w");
    if (summary == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", kSummaryCsv);
        return 1;
    }
    std::fprintf(summary, "metric,value\n");
    std::fprintf(summary, "layers,%zu\n", digits::kModelLayerCount);
    std::fprintf(summary, "arena_bytes,%zu\n", digits::kModelArenaSize);
    std::fprintf(summary, "unshared_bytes,%zu\n", digits::kModelUnsharedSize);
    std::fprintf(summary, "busiest_layer_bytes,%zu\n", digits::kModelPeakLiveSize);
    std::fprintf(summary, "weight_bytes_int8,%zu\n", digits::kModelWeightBytes);
    std::fprintf(summary, "weight_bytes_int4,%zu\n", digits::int4::kModelWeightBytes);
    std::fprintf(summary, "weight_bytes_palette,%zu\n", digits::palette::kModelWeightBytes);
    std::fprintf(summary, "blob_bytes,%zu\n", digits::blob::kModelBlobSize);
    std::fprintf(summary, "blob_params_ram_bytes,%zu\n", sizeof(digits::blob::ModelParams));
    std::fprintf(summary, "blob_same_logits,%zu\n", blobAgree);
    std::fprintf(summary, "accuracy_blob_update,%.4f\n", correctUpdate / static_cast<double>(digits::kTestCount));
    std::fprintf(summary, "accuracy_int8,%.4f\n", correct / static_cast<double>(digits::kTestCount));
    std::fprintf(summary, "accuracy_int4,%.4f\n", correctInt4 / static_cast<double>(digits::kTestCount));
    std::fprintf(summary, "accuracy_palette,%.4f\n", correctPalette / static_cast<double>(digits::kTestCount));
    std::fprintf(summary, "accuracy_16x8,%.4f\n", correct16 / static_cast<double>(digits::kTestCount));
    std::fprintf(summary, "arena_bytes_16x8,%zu\n", digits::int16x8::kModelArenaSize);
    std::fprintf(summary, "same_class_as_float_int8,%zu\n", agreeFloat);
    std::fprintf(summary, "same_class_as_float_16x8,%zu\n", agreeFloat16);
    std::fprintf(summary, "mean_logit_error_int8,%.6f\n", error8 / referenceCount);
    std::fprintf(summary, "mean_logit_error_16x8,%.6f\n", error16 / referenceCount);
    std::fprintf(summary, "max_logit_error_int8,%.6f\n", worst8);
    std::fprintf(summary, "max_logit_error_16x8,%.6f\n", worst16);
    std::fclose(summary);

    const double total = static_cast<double>(digits::kTestCount);
    std::printf("test digits:                    %zu\n", digits::kTestCount);
    std::printf("tinymind int8 accuracy:         %.4f\n", correct / total);
    std::printf("ONNX Runtime int8 accuracy:     %.4f\n", correctOrt / total);
    std::printf("float (PyTorch) accuracy:       %.4f\n", correctFloat / total);
    std::printf("same class as ONNX Runtime:     %zu of %zu\n", agreeOrt, digits::kTestCount);
    std::printf("activation arena:               %zu bytes (unshared %zu, busiest layer %zu)\n",
                digits::kModelArenaSize, digits::kModelUnsharedSize, digits::kModelPeakLiveSize);
    std::printf("int4 weights accuracy:          %.4f (same class as int8 on %zu of %zu)\n",
                correctInt4 / total, agreeInt4, digits::kTestCount);
    std::printf("palettized accuracy:            %.4f (same class as int8 on %zu of %zu)\n",
                correctPalette / total, agreePalette, digits::kTestCount);
    std::printf("weights:                        %zu bytes int8, %zu bytes in int4, %zu bytes palettized\n",
                digits::kModelWeightBytes, digits::int4::kModelWeightBytes, digits::palette::kModelWeightBytes);
    std::printf("weight blob:                    %zu bytes, ModelParams %zu bytes of RAM\n",
                digits::blob::kModelBlobSize, sizeof(digits::blob::ModelParams));
    std::printf("blob-bound int8 model:          same logits as model.hpp on %zu of %zu\n", blobAgree,
                digits::kTestCount);
    std::printf("corrupted update:               refused (%s); the bound weights stay\n",
                tinymind::weightBlobStatusName(corrupted));
    std::printf("update to the QAT weights:      model version %u, accuracy %.4f\n",
                static_cast<unsigned>(update.model_version), correctUpdate / total);
    std::printf("16x8 accuracy:                  %.4f (arena %zu bytes, same weights)\n", correct16 / total,
                digits::int16x8::kModelArenaSize);
    std::printf("same class as the float model:  int8 %zu, 16x8 %zu of %zu\n", agreeFloat, agreeFloat16,
                digits::kTestCount);
    std::printf("logit error vs float activations (first %zu digits): mean %.4f int8, %.5f 16x8; "
                "max %.4f int8, %.5f 16x8\n", digits::kReferenceLogitCount, error8 / referenceCount,
                error16 / referenceCount, worst8, worst16);
    std::printf("wrote %s, %s, %s and %s\n", kResultsCsv, kPlanCsv, kSummaryCsv, kLogitsCsv);
    return 0;
}
