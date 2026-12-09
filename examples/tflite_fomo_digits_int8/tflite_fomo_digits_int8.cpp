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

// FOMO-style object detection with a generated int8 model: scenes of 32 x 32
// pixels holding one to four UCI optical digits go through model.hpp's
// forward(), and ModelFomoDecoder (cpp/qfomo.hpp) turns the 8 x 8 grid of
// per-cell class scores into digit centroids. The scenes are rebuilt from
// optdigits.tes with the same generator train.py used; every scene's int8
// outputs must hash to what TFLite Micro gave, and the detections must
// count as train.py counted them on TFLite Micro's outputs.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "model.hpp"
#include "reference.hpp"

namespace
{
    namespace fd = fomo_digits;
    typedef fd::ModelFomoDecoder Decoder;

    constexpr std::size_t kSide = 32;
    constexpr std::size_t kCell = 4;
    constexpr std::size_t kDigit = 8;
    constexpr std::size_t kTestDigits = 1797;
    constexpr std::size_t kMaxDigits = 4;
    const char* const kOutputCsv = "tflite_fomo_digits_int8.csv";
    const char* const kCurveCsv = "tflite_fomo_digits_int8_thresholds.csv";
    const char* const kScenesCsv = "tflite_fomo_digits_int8_scenes.csv";

    struct Truth
    {
        uint8_t cls;
        uint8_t top;
        uint8_t left;
    };

    struct Scene
    {
        uint8_t pixels[kSide * kSide];
        Truth truth[kMaxDigits];
        std::size_t count;
    };

    uint8_t gDigits[kTestDigits][kDigit * kDigit];
    uint8_t gLabels[kTestDigits];
    Scene gScenes[fd::kTestScenes];
    int8_t gOutputs[fd::kTestScenes][fd::kModelOutputSize];
    alignas(fd::kModelArenaAlignment) int8_t gArena[fd::kModelArenaSize];

    // train.py's Lcg: the same scenes from the same seed.
    struct Lcg
    {
        uint32_t state;

        uint32_t next(uint32_t n)
        {
            state = state * 1664525u + 1013904223u;
            return (state >> 8) % n;
        }
    };

    bool loadDigits()
    {
        std::FILE* f = std::fopen("../../optical_digits/optdigits.tes", "r");
        if (f == nullptr)
        {
            std::fprintf(stderr, "cannot open ../../optical_digits/optdigits.tes\n");
            return false;
        }
        std::size_t n = 0;
        for (; n < kTestDigits; ++n)
        {
            for (std::size_t p = 0; p <= kDigit * kDigit; ++p)
            {
                int v;
                if (std::fscanf(f, "%d,", &v) != 1)
                {
                    std::fclose(f);
                    std::fprintf(stderr, "optdigits.tes: short at digit %zu\n", n);
                    return false;
                }
                if (p < kDigit * kDigit)
                {
                    gDigits[n][p] = static_cast<uint8_t>(v);
                }
                else
                {
                    gLabels[n] = static_cast<uint8_t>(v);
                }
            }
        }
        std::fclose(f);
        return true;
    }

    int distance(int a, int b)
    {
        return a > b ? a - b : b - a;
    }

    // train.py's compose(), scene by scene.
    void composeScenes()
    {
        Lcg rng = {fd::kTestLcgSeed};
        for (std::size_t s = 0; s < fd::kTestScenes; ++s)
        {
            Scene& scene = gScenes[s];
            std::memset(scene.pixels, 0, sizeof(scene.pixels));
            for (std::size_t k = 0; k < kSide * kSide / 64u; ++k)
            {
                const uint32_t y = rng.next(kSide);
                const uint32_t x = rng.next(kSide);
                scene.pixels[y * kSide + x] = static_cast<uint8_t>(1u + rng.next(4));
            }
            scene.count = 0;
            const uint32_t digits = 1u + rng.next(kMaxDigits);
            for (uint32_t d = 0; d < digits; ++d)
            {
                const uint32_t idx = rng.next(kTestDigits);
                for (int attempt = 0; attempt < 20; ++attempt)
                {
                    const uint32_t y = rng.next(kSide - kDigit + 1u);
                    const uint32_t x = rng.next(kSide - kDigit + 1u);
                    bool clear = true;
                    for (std::size_t j = 0; j < scene.count; ++j)
                    {
                        if (distance(static_cast<int>(y), scene.truth[j].top) <= static_cast<int>(kDigit) &&
                            distance(static_cast<int>(x), scene.truth[j].left) <= static_cast<int>(kDigit))
                        {
                            clear = false;
                        }
                    }
                    if (!clear)
                    {
                        continue;
                    }
                    for (std::size_t r = 0; r < kDigit; ++r)
                    {
                        for (std::size_t c = 0; c < kDigit; ++c)
                        {
                            uint8_t& p = scene.pixels[(y + r) * kSide + x + c];
                            const uint8_t v = gDigits[idx][r * kDigit + c];
                            p = v > p ? v : p;
                        }
                    }
                    scene.truth[scene.count].cls = static_cast<uint8_t>(gLabels[idx] + 1u);
                    scene.truth[scene.count].top = static_cast<uint8_t>(y);
                    scene.truth[scene.count].left = static_cast<uint8_t>(x);
                    ++scene.count;
                    break;
                }
            }
        }
    }

    uint32_t fnv1a(const int8_t* data, std::size_t n)
    {
        uint32_t h = 2166136261u;
        for (std::size_t i = 0; i < n; ++i)
        {
            h = (h ^ static_cast<uint8_t>(data[i])) * 16777619u;
        }
        return h;
    }

    struct Score
    {
        std::size_t truePositives;
        std::size_t falsePositives;
        double errorSum;
    };

    // train.py's match(): a detection is right when its class is a digit's
    // and its centroid falls in that digit's box, each digit matched once.
    void match(const tinymind::QFomoDetection* found, std::size_t n, const Scene& scene, Score& score,
               bool* matched)
    {
        bool used[kMaxDigits] = {false, false, false, false};
        for (std::size_t k = 0; k < n; ++k)
        {
            const double cy = found[k].y * static_cast<double>(kCell) / 256.0;
            const double cx = found[k].x * static_cast<double>(kCell) / 256.0;
            bool hit = false;
            for (std::size_t j = 0; j < scene.count && !hit; ++j)
            {
                const Truth& t = scene.truth[j];
                if (!used[j] && t.cls == found[k].classIndex && cy >= t.top && cy < t.top + kDigit &&
                    cx >= t.left && cx < t.left + kDigit)
                {
                    used[j] = true;
                    hit = true;
                    score.errorSum += std::hypot(cy - (t.top + kDigit / 2.0), cx - (t.left + kDigit / 2.0));
                }
            }
            score.truePositives += hit ? 1u : 0u;
            score.falsePositives += hit ? 0u : 1u;
            if (matched != nullptr)
            {
                matched[k] = hit;
            }
        }
    }

    int bench()
    {
        static Decoder::Workspace workspace;
        tinymind::QFomoDetection found[Decoder::MaxDetections];
        const Decoder decoder = {fd::kThreshold, 1, false};
        int8_t input[fd::kModelInputSize];
        int8_t output[fd::kModelOutputSize];
        const int passes = 5;
        std::size_t checksum = 0;
        double modelUs = 0.0;
        double decodeUs = 0.0;
        for (int pass = 0; pass < passes; ++pass)
        {
            for (std::size_t s = 0; s < fd::kTestScenes; ++s)
            {
                for (std::size_t p = 0; p < fd::kModelInputSize; ++p)
                {
                    input[p] = fd::kPixelToInput[gScenes[s].pixels[p]];
                }
                const auto a = std::chrono::steady_clock::now();
                fd::forward(input, output, gArena);
                const auto b = std::chrono::steady_clock::now();
                checksum += decoder.decode(output, found, workspace);
                const auto c = std::chrono::steady_clock::now();
                modelUs += std::chrono::duration<double, std::micro>(b - a).count();
                decodeUs += std::chrono::duration<double, std::micro>(c - b).count();
            }
        }
        const double frames = passes * static_cast<double>(fd::kTestScenes);
        std::printf("metric,value\n");
        std::printf("frames,%.0f\n", frames);
        std::printf("us_per_inference,%.3f\n", modelUs / frames);
        std::printf("us_per_decode,%.3f\n", decodeUs / frames);
        std::printf("arena_bytes,%zu\n", fd::kModelArenaSize);
        std::printf("checksum,%zu\n", checksum);
        return 0;
    }

    int golden()
    {
        std::printf("# tflite_fomo_digits_int8 golden output: detections (y x cells class score) of the first 16 scenes\n");
        static Decoder::Workspace workspace;
        tinymind::QFomoDetection found[Decoder::MaxDetections];
        const Decoder decoder = {fd::kThreshold, 1, false};
        for (std::size_t s = 0; s < 16; ++s)
        {
            const std::size_t n = decoder.decode(gOutputs[s], found, workspace);
            for (std::size_t k = 0; k < n; ++k)
            {
                std::printf("%u %u %u %u %d%s", found[k].y, found[k].x, found[k].cells, found[k].classIndex,
                            found[k].score, k + 1 < n ? "  " : "");
            }
            std::printf("\n");
        }
        return 0;
    }
}

int main(int argc, char* argv[])
{
    if (!loadDigits())
    {
        return 1;
    }
    composeScenes();
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
    {
        return bench();
    }

    std::size_t hashMismatches = 0;
    int8_t input[fd::kModelInputSize];
    for (std::size_t s = 0; s < fd::kTestScenes; ++s)
    {
        for (std::size_t p = 0; p < fd::kModelInputSize; ++p)
        {
            input[p] = fd::kPixelToInput[gScenes[s].pixels[p]];
        }
        fd::forward(input, gOutputs[s], gArena);
        hashMismatches += (fnv1a(gOutputs[s], fd::kModelOutputSize) != fd::kTflmOutputHash[s]) ? 1u : 0u;
    }
    if (argc > 1 && std::strcmp(argv[1], "--golden") == 0)
    {
        return golden();
    }

    static Decoder::Workspace workspace;
    tinymind::QFomoDetection found[Decoder::MaxDetections];
    bool matched[Decoder::MaxDetections];

    // Detections at the default threshold, scene by scene.
    std::FILE* csv = std::fopen(kOutputCsv, "w");
    std::FILE* scenes = std::fopen(kScenesCsv, "w");
    if (csv == nullptr || scenes == nullptr)
    {
        std::fprintf(stderr, "cannot write the CSVs\n");
        return 1;
    }
    std::fprintf(csv, "scene,kind,class,y_px,x_px,cells,score,matched\n");
    std::fprintf(scenes, "scene");
    for (std::size_t p = 0; p < kSide * kSide; ++p)
    {
        std::fprintf(scenes, ",p%zu", p);
    }
    std::fprintf(scenes, "\n");
    const Decoder decoder = {fd::kThreshold, 1, false};
    Score score = {0, 0, 0.0};
    std::size_t total = 0;
    std::size_t countMismatches = 0;
    for (std::size_t s = 0; s < fd::kTestScenes; ++s)
    {
        const Scene& scene = gScenes[s];
        const std::size_t n = decoder.decode(gOutputs[s], found, workspace);
        countMismatches += (n != fd::kTflmDetections[s]) ? 1u : 0u;
        match(found, n, scene, score, matched);
        total += scene.count;
        for (std::size_t j = 0; j < scene.count; ++j)
        {
            std::fprintf(csv, "%zu,truth,%d,%.2f,%.2f,0,0,1\n", s, scene.truth[j].cls - 1,
                         scene.truth[j].top + kDigit / 2.0, scene.truth[j].left + kDigit / 2.0);
        }
        for (std::size_t k = 0; k < n; ++k)
        {
            std::fprintf(csv, "%zu,detection,%d,%.2f,%.2f,%u,%.4f,%d\n", s, found[k].classIndex - 1,
                         found[k].y * static_cast<double>(kCell) / 256.0,
                         found[k].x * static_cast<double>(kCell) / 256.0, found[k].cells,
                         (found[k].score + 128) / 256.0, matched[k] ? 1 : 0);
        }
        if (s < 64)
        {
            std::fprintf(scenes, "%zu", s);
            for (std::size_t p = 0; p < kSide * kSide; ++p)
            {
                std::fprintf(scenes, ",%u", scene.pixels[p]);
            }
            std::fprintf(scenes, "\n");
        }
    }
    std::fclose(csv);
    std::fclose(scenes);

    // Precision and recall over thresholds, for the plot.
    std::FILE* curve = std::fopen(kCurveCsv, "w");
    if (curve == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", kCurveCsv);
        return 1;
    }
    std::fprintf(curve, "threshold,precision,recall\n");
    for (int t = -120; t <= 120; t += 8)
    {
        const Decoder d = {static_cast<int8_t>(t), 1, false};
        Score sc = {0, 0, 0.0};
        for (std::size_t s = 0; s < fd::kTestScenes; ++s)
        {
            match(found, d.decode(gOutputs[s], found, workspace), gScenes[s], sc, nullptr);
        }
        const std::size_t predicted = sc.truePositives + sc.falsePositives;
        std::fprintf(curve, "%.4f,%.4f,%.4f\n", (t + 128) / 256.0,
                     predicted ? sc.truePositives / static_cast<double>(predicted) : 1.0,
                     sc.truePositives / static_cast<double>(total));
    }
    std::fclose(curve);

    const double precision = score.truePositives / static_cast<double>(score.truePositives + score.falsePositives);
    const double recall = score.truePositives / static_cast<double>(total);
    std::printf("test scenes:                 %zu (%zu digits)\n", fd::kTestScenes, total);
    std::printf("outputs equal to TFLM's:     %zu of %zu scenes\n", fd::kTestScenes - hashMismatches,
                fd::kTestScenes);
    std::printf("threshold 0.5:               %zu digits found, %zu false detections\n", score.truePositives,
                score.falsePositives);
    std::printf("precision / recall / F1:     %.3f / %.3f / %.3f\n", precision, recall,
                2.0 * precision * recall / (precision + recall));
    std::printf("mean centroid error:         %.2f pixels\n", score.errorSum / score.truePositives);
    std::printf("arena / weights:             %zu / %zu bytes\n", fd::kModelArenaSize, fd::kModelWeightBytes);

    const bool same = hashMismatches == 0 && countMismatches == 0 &&
                      score.truePositives == fd::kTflmTruePositives && score.falsePositives == fd::kTflmFalsePositives;
    if (!same)
    {
        std::fprintf(stderr, "differs from TFLM: %zu output hashes, %zu detection counts\n", hashMismatches,
                     countMismatches);
        return 1;
    }
    return 0;
}
