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


// Anomaly detection with an int8 autoencoder. The generated model has learned
// to copy the optical digits 0 to 4; modelReconstructionError() scores how
// badly it copies an image, and an image that scores above a threshold set on
// held-out normal digits raises an alarm. The anomalies are the digits 5 to 9,
// which the model has never seen, and normal digits with two columns lost, a
// patch inverted or noise on every pixel. The full and the diagonal Gaussian
// of cpp/qanomaly.hpp, fitted to the same training digits, are the baselines.
//
// Every int8 output must hash to what TFLite Micro gave (reference.hpp).
//
//   ./tflite_autoencoder_digits_int8            AUROC, alarms, CSVs
//   ./tflite_autoencoder_digits_int8 --golden   scores of 16 images per set
//   ./tflite_autoencoder_digits_int8 --bench    time per image, as CSV

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "model.hpp"
#include "qanomaly.hpp"
#include "quncertainty.hpp"
#include "reference.hpp"

namespace
{
    namespace ae = autoencoder_digits;

    constexpr std::size_t kSide = 8;
    constexpr std::size_t kPixels = kSide * kSide;
    constexpr std::size_t kSets = 5;
    constexpr int kNormalClasses = 5;     // digits 0 to 4
    constexpr std::size_t kHoldOut = 5;   // every fifth normal training digit sets the threshold
    constexpr int kNoise = 6;
    constexpr uint32_t kAlphaQ16 = 3277u; // at most 5% false alarms
    constexpr uint32_t kScoreShift = 4;   // 1,024 histogram bins of 1/16 output step
    constexpr std::size_t kShown = 5;     // images per set in the images CSV
    const char* const kSetName[kSets] = {"normal digit", "unseen digit", "lost columns", "inverted patch",
                                         "pixel noise"};
    const char* const kDetectorName[3] = {"autoencoder", "full Gaussian", "diagonal Gaussian"};
    const char* const kSummaryCsv = "tflite_autoencoder_digits_int8.csv";
    const char* const kScoresCsv = "tflite_autoencoder_digits_int8_scores.csv";
    const char* const kImagesCsv = "tflite_autoencoder_digits_int8_images.csv";
    const char* const kStreamCsv = "tflite_autoencoder_digits_int8_stream.csv";

    typedef std::vector<uint8_t> Image;   // pixel values 0..16
    typedef std::vector<int64_t> Scores;

    alignas(ae::kModelArenaAlignment) int8_t gArena[ae::kModelArenaSize];

    // train.py's Lcg: the same damage from the same seed.
    struct Lcg
    {
        uint32_t state;

        uint32_t next(uint32_t n)
        {
            state = state * 1664525u + 1013904223u;
            return (state >> 8) % n;
        }
    };

    // Splits a digits file into normal images and the others.
    bool load(const char* path, std::vector<Image>& normal, std::vector<Image>& other)
    {
        std::FILE* f = std::fopen(path, "r");
        if (f == nullptr)
        {
            std::fprintf(stderr, "cannot open %s\n", path);
            return false;
        }
        Image image(kPixels);
        int v = 0;
        std::size_t p = 0;
        while (std::fscanf(f, "%d,", &v) == 1)
        {
            if (p < kPixels)
            {
                image[p++] = static_cast<uint8_t>(v);
            }
            else
            {
                ((v < kNormalClasses) ? normal : other).push_back(image);
                p = 0;
            }
        }
        std::fclose(f);
        return !normal.empty() && !other.empty() && p == 0;
    }

    // train.py's three kinds of damage.
    void damage(std::size_t kind, Lcg& rng, Image& image)
    {
        if (kind == 0)
        {
            const std::size_t c = 1u + rng.next(5);
            for (std::size_t r = 0; r < kSide; ++r)
            {
                image[r * kSide + c] = 0;
                image[r * kSide + c + 1] = 0;
            }
        }
        else if (kind == 1)
        {
            const std::size_t top = rng.next(6);
            const std::size_t left = rng.next(6);
            for (std::size_t r = top; r < top + 3; ++r)
            {
                for (std::size_t c = left; c < left + 3; ++c)
                {
                    image[r * kSide + c] = static_cast<uint8_t>(16 - image[r * kSide + c]);
                }
            }
        }
        else
        {
            for (std::size_t p = 0; p < kPixels; ++p)
            {
                const int v = static_cast<int>(image[p]) + static_cast<int>(rng.next(2 * kNoise + 1)) - kNoise;
                image[p] = static_cast<uint8_t>(std::min(16, std::max(0, v)));
            }
        }
    }

    void quantize(const Image& image, int8_t* x)
    {
        for (std::size_t p = 0; p < kPixels; ++p)
        {
            x[p] = ae::kPixelToInput[image[p]];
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

    uint32_t modelScore(const Image& image)
    {
        int8_t x[kPixels];
        int8_t y[kPixels];
        quantize(image, x);
        ae::forward(x, y, gArena);
        return ae::modelReconstructionError(x, y);
    }

    // The baselines: one Gaussian each over the model's int8 input.
    struct Baselines
    {
        int16_t whitening[kPixels * (kPixels + 1) / 2];
        int32_t offset[kPixels];
        uint8_t shift[1];
        int32_t fullBias[1];
        int8_t mean[kPixels];
        uint32_t precision[kPixels];
        int32_t diagonalBias[1];

        bool fit(const std::vector<Image>& images)
        {
            const double regularization = 0.0025;   // of a variance of pixels in 0..1, as in train.py
            const double n = static_cast<double>(images.size());
            std::vector<double> mu(kPixels, 0.0);
            std::vector<double> sigma(kPixels * kPixels, 0.0);
            for (const Image& image : images)
            {
                for (std::size_t i = 0; i < kPixels; ++i)
                {
                    mu[i] += image[i] / 16.0 / n;
                }
            }
            for (const Image& image : images)
            {
                for (std::size_t i = 0; i < kPixels; ++i)
                {
                    for (std::size_t j = 0; j < kPixels; ++j)
                    {
                        sigma[i * kPixels + j] += (image[i] / 16.0 - mu[i]) * (image[j] / 16.0 - mu[j]) / n;
                    }
                }
            }
            std::vector<double> variance(kPixels);
            for (std::size_t i = 0; i < kPixels; ++i)
            {
                variance[i] = sigma[i * kPixels + i] + regularization;
            }
            const double weight = 1.0;
            const double lsb2 = static_cast<double>(ae::kModelInputScale) * static_cast<double>(ae::kModelInputScale);
            std::vector<double> workspace(kPixels * (kPixels + 1));
            return tinymind::buildQDiagGaussianAnomaly(1, kPixels, mu.data(), variance.data(), &weight,
                                                       ae::kModelInputScale, ae::kModelInputZeroPoint, 0.25, mean,
                                                       precision, diagonalBias) &&
                   tinymind::buildQGaussianAnomaly(1, kPixels, mu.data(), sigma.data(), &weight, ae::kModelInputScale,
                                                   ae::kModelInputZeroPoint, regularization / lsb2, workspace.data(),
                                                   whitening, offset, shift, fullBias);
        }

        tinymind::QGaussianAnomaly<kPixels, 1> full() const
        {
            return {whitening, offset, shift, fullBias};
        }

        tinymind::QDiagGaussianAnomaly<kPixels, 1> diagonal() const
        {
            return {mean, precision, diagonalBias};
        }
    };

    Baselines gBaselines;

    int64_t detectorScore(std::size_t detector, const Image& image)
    {
        if (detector == 0)
        {
            return modelScore(image);
        }
        int8_t x[kPixels];
        quantize(image, x);
        return (detector == 1) ? gBaselines.full().score(x) : gBaselines.diagonal().score(x);
    }

    // The chance that an anomaly scores above a normal image, ties half.
    double auroc(Scores normal, const Scores& anomalous)
    {
        std::sort(normal.begin(), normal.end());
        double sum = 0.0;
        for (const int64_t s : anomalous)
        {
            const double below = static_cast<double>(std::lower_bound(normal.begin(), normal.end(), s) - normal.begin());
            const double upTo = static_cast<double>(std::upper_bound(normal.begin(), normal.end(), s) - normal.begin());
            sum += 0.5 * (below + upTo);
        }
        return sum / (static_cast<double>(normal.size()) * static_cast<double>(anomalous.size()));
    }

    double fractionAbove(const Scores& scores, int64_t threshold)
    {
        const auto above = std::count_if(scores.begin(), scores.end(), [threshold](int64_t s) {
            return s > threshold;
        });
        return static_cast<double>(above) / static_cast<double>(scores.size());
    }

    int bench(const std::vector<Image>& images)
    {
        const int passes = 200;
        uint64_t checksum = 0;
        std::vector<int8_t> x(images.size() * kPixels);
        std::vector<int8_t> y(images.size() * kPixels);
        for (std::size_t i = 0; i < images.size(); ++i)
        {
            quantize(images[i], &x[i * kPixels]);
        }
        typedef std::chrono::steady_clock Clock;
        double ns[4] = {0.0, 0.0, 0.0, 0.0};
        const tinymind::QGaussianAnomaly<kPixels, 1> full = gBaselines.full();
        const tinymind::QDiagGaussianAnomaly<kPixels, 1> diagonal = gBaselines.diagonal();
        for (int pass = 0; pass < passes; ++pass)
        {
            Clock::time_point t[5];
            t[0] = Clock::now();
            for (std::size_t i = 0; i < images.size(); ++i)
            {
                ae::forward(&x[i * kPixels], &y[i * kPixels], gArena);
            }
            t[1] = Clock::now();
            for (std::size_t i = 0; i < images.size(); ++i)
            {
                checksum += ae::modelReconstructionError(&x[i * kPixels], &y[i * kPixels]);
            }
            t[2] = Clock::now();
            for (std::size_t i = 0; i < images.size(); ++i)
            {
                checksum += static_cast<uint32_t>(full.score(&x[i * kPixels]));
            }
            t[3] = Clock::now();
            for (std::size_t i = 0; i < images.size(); ++i)
            {
                checksum += static_cast<uint32_t>(diagonal.score(&x[i * kPixels]));
            }
            t[4] = Clock::now();
            for (std::size_t k = 0; k < 4; ++k)
            {
                ns[k] += std::chrono::duration<double, std::nano>(t[k + 1] - t[k]).count();
            }
        }
        const double frames = passes * static_cast<double>(images.size());
        std::printf("metric,value\n");
        std::printf("images,%.0f\n", frames);
        std::printf("ns_per_inference,%.1f\n", ns[0] / frames);
        std::printf("ns_per_reconstruction_error,%.1f\n", ns[1] / frames);
        std::printf("ns_per_full_gaussian,%.1f\n", ns[2] / frames);
        std::printf("ns_per_diagonal_gaussian,%.1f\n", ns[3] / frames);
        std::printf("checksum,%llu\n", static_cast<unsigned long long>(checksum));
        return 0;
    }

    int golden(const std::vector<Image>* sets)
    {
        std::printf("# tflite_autoencoder_digits_int8 golden output: reconstruction errors of the first 16 images per set\n");
        for (std::size_t s = 0; s < kSets; ++s)
        {
            for (std::size_t i = 0; i < 16; ++i)
            {
                std::printf("%u%c", static_cast<unsigned>(modelScore(sets[s][i])), i + 1 < 16 ? ' ' : '\n');
            }
        }
        return 0;
    }

    // A stream of normal digits with a run of unseen ones in the middle: the
    // gate's moving average of its alarm rate rises and falls with them.
    bool writeStream(const std::vector<Image>* sets, uint32_t threshold)
    {
        std::FILE* csv = std::fopen(kStreamCsv, "w");
        if (csv == nullptr)
        {
            return false;
        }
        std::fprintf(csv, "frame,unseen,score_steps,threshold_steps,alarm,rate\n");
        tinymind::QAbstentionGate gate;
        gate.init(threshold, 5u);
        for (std::size_t i = 0; i < 600; ++i)
        {
            const bool unseen = (i >= 200) && (i < 400);
            const uint32_t score = modelScore(sets[unseen ? 1 : 0][i]);
            const bool alarm = gate.abstain(score >> kScoreShift);
            std::fprintf(csv, "%zu,%d,%.4f,%.4f,%d,%.4f\n", i, unseen ? 1 : 0, score / 256.0,
                         (threshold + 1u) / 16.0, alarm ? 1 : 0, gate.rateQ16 / 65536.0);
        }
        std::fclose(csv);
        return true;
    }

    // The first images of each set, with what the model makes of them.
    bool writeImages(const std::vector<Image>* sets)
    {
        std::FILE* csv = std::fopen(kImagesCsv, "w");
        if (csv == nullptr)
        {
            return false;
        }
        std::fprintf(csv, "set,image,score_steps,kind");
        for (std::size_t p = 0; p < kPixels; ++p)
        {
            std::fprintf(csv, ",p%zu", p);
        }
        std::fprintf(csv, "\n");
        for (std::size_t s = 0; s < kSets; ++s)
        {
            for (std::size_t i = 0; i < kShown; ++i)
            {
                int8_t x[kPixels];
                int8_t y[kPixels];
                quantize(sets[s][i], x);
                ae::forward(x, y, gArena);
                const double steps = ae::modelReconstructionError(x, y) / 256.0;
                std::fprintf(csv, "%s,%zu,%.4f,input", kSetName[s], i, steps);
                for (std::size_t p = 0; p < kPixels; ++p)
                {
                    std::fprintf(csv, ",%.4f", sets[s][i][p] / 16.0);
                }
                std::fprintf(csv, "\n%s,%zu,%.4f,output", kSetName[s], i, steps);
                for (std::size_t p = 0; p < kPixels; ++p)
                {
                    std::fprintf(csv, ",%.4f", static_cast<double>(ae::kModelOutputScale) *
                                                   (y[p] - ae::kModelOutputZeroPoint));
                }
                std::fprintf(csv, "\n");
            }
        }
        std::fclose(csv);
        return true;
    }
}

int main(int argc, char* argv[])
{
    static_assert(ae::kModelInputSize == kPixels && ae::kModelOutputSize == kPixels, "An autoencoder of 8 x 8 images.");
    std::vector<Image> trainNormal;
    std::vector<Image> trainOther;
    std::vector<Image> sets[kSets];
    if (!load("../../optical_digits/optdigits.tra", trainNormal, trainOther) ||
        !load("../../optical_digits/optdigits.tes", sets[0], sets[1]))
    {
        return 1;
    }
    for (std::size_t kind = 0; kind < 3; ++kind)
    {
        Lcg rng = {ae::kDefectSeed[kind]};
        sets[2 + kind] = sets[0];
        for (Image& image : sets[2 + kind])
        {
            damage(kind, rng, image);
        }
    }
    std::vector<Image> fitted;
    std::vector<Image> held;
    for (std::size_t i = 0; i < trainNormal.size(); ++i)
    {
        ((i % kHoldOut == kHoldOut - 1u) ? held : fitted).push_back(trainNormal[i]);
    }
    if (!gBaselines.fit(fitted))
    {
        std::fprintf(stderr, "the full Gaussian's covariance is not positive definite\n");
        return 1;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
    {
        return bench(sets[0]);
    }
    if (argc > 1 && std::strcmp(argv[1], "--golden") == 0)
    {
        return golden(sets);
    }

    // Every output and every score against TFLM's.
    std::size_t images = 0;
    std::size_t hashMismatches = 0;
    std::size_t scoreMismatches = 0;
    for (std::size_t s = 0; s < kSets; ++s)
    {
        if (sets[s].size() != ae::kSetSize[s])
        {
            std::fprintf(stderr, "%s: %zu images, not %zu\n", kSetName[s], sets[s].size(), ae::kSetSize[s]);
            return 1;
        }
        uint64_t sum = 0;
        for (const Image& image : sets[s])
        {
            int8_t x[kPixels];
            int8_t y[kPixels];
            quantize(image, x);
            ae::forward(x, y, gArena);
            hashMismatches += (fnv1a(y, kPixels) != ae::kTflmOutputHash[images]) ? 1u : 0u;
            sum += ae::modelReconstructionError(x, y);
            ++images;
        }
        scoreMismatches += (sum != ae::kScoreSum[s]) ? 1u : 0u;
    }

    // The threshold: what a device does, a histogram of the scores of
    // normal images the model was not trained on.
    tinymind::QScoreHistogram<1024> histogram;
    Scores heldScores[3];
    for (const Image& image : held)
    {
        histogram.add(modelScore(image) >> kScoreShift);
        for (std::size_t d = 0; d < 3; ++d)
        {
            heldScores[d].push_back(detectorScore(d, image));
        }
    }
    const uint32_t threshold = histogram.conformalThreshold(kAlphaQ16);

    std::FILE* summary = std::fopen(kSummaryCsv, "w");
    std::FILE* scoresCsv = std::fopen(kScoresCsv, "w");
    if (summary == nullptr || scoresCsv == nullptr || !writeImages(sets) || !writeStream(sets, threshold))
    {
        std::fprintf(stderr, "cannot write the CSVs\n");
        return 1;
    }
    std::printf("test images:                %zu (%zu normal)\n", images, sets[0].size());
    std::printf("outputs equal to TFLM's:    %zu of %zu images\n", images - hashMismatches, images);
    std::printf("threshold:                  %.2f output steps, from %zu held-out normal digits (5%% level)\n",
                (threshold + 1u) / 16.0, held.size());
    std::printf("arena / weights:            %zu / %zu bytes\n\n", ae::kModelArenaSize, ae::kModelWeightBytes);
    std::printf("AUROC               %-15s%-15s%-15s%-15s\n", kSetName[1], kSetName[2], kSetName[3], kSetName[4]);
    std::printf("%-20s", "autoencoder, float");
    for (std::size_t s = 1; s < kSets; ++s)
    {
        std::printf("%-15.3f", ae::kFloatAuroc[s - 1]);
    }
    std::printf("\n");
    std::fprintf(summary, "detector,set,auroc,flagged\n");
    std::fprintf(scoresCsv, "set,score_steps\n");
    double flagged[3][kSets];
    for (std::size_t d = 0; d < 3; ++d)
    {
        // Each detector's own 5% level: the same conformal rank, exact here.
        Scores sorted = heldScores[d];
        std::sort(sorted.begin(), sorted.end());
        const std::size_t k = static_cast<std::size_t>(((sorted.size() + 1u) * (65536u - kAlphaQ16) + 65535u) >> 16);
        const int64_t level = (d == 0) ? static_cast<int64_t>(((threshold + 1u) << kScoreShift) - 1u) : sorted[k - 1u];
        std::printf("%-20s", d == 0 ? "autoencoder, int8" : kDetectorName[d]);
        Scores normal;
        for (std::size_t s = 0; s < kSets; ++s)
        {
            Scores scores;
            for (const Image& image : sets[s])
            {
                scores.push_back(detectorScore(d, image));
            }
            if (s == 0)
            {
                normal = scores;
            }
            flagged[d][s] = fractionAbove(scores, level);
            const double area = auroc(normal, scores);
            std::fprintf(summary, "%s,%s,%.4f,%.4f\n", kDetectorName[d], kSetName[s], area, flagged[d][s]);
            if (s > 0)
            {
                std::printf("%-15.3f", area);
            }
            for (std::size_t i = 0; d == 0 && i < scores.size(); ++i)
            {
                std::fprintf(scoresCsv, "%s,%.4f\n", kSetName[s], static_cast<double>(scores[i]) / 256.0);
            }
        }
        std::printf("\n");
    }
    std::fclose(summary);
    std::fclose(scoresCsv);
    std::printf("\nflagged             ");
    for (std::size_t s = 0; s < kSets; ++s)
    {
        std::printf("%-15s", kSetName[s]);
    }
    std::printf("\n");
    for (std::size_t d = 0; d < 3; ++d)
    {
        std::printf("%-20s", kDetectorName[d]);
        for (std::size_t s = 0; s < kSets; ++s)
        {
            std::printf("%-14.1f ", 100.0 * flagged[d][s]);
        }
        std::printf("%%\n");
    }
    if (hashMismatches != 0 || scoreMismatches != 0)
    {
        std::fprintf(stderr, "differs from TFLM: %zu output hashes, %zu score sums\n", hashMismatches, scoreMismatches);
        return 1;
    }
    return 0;
}
