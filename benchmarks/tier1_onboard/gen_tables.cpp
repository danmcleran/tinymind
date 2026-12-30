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

// Host side: builds every table the board image needs (the log-mel window,
// twiddles, filterbank and DCT; a k-means model trained here; a diagonal
// Gaussian), reads the first test digits, and writes the output hashes the
// board must reproduce.
// usage: gen_tables <optdigits.tes> <out.h>
#include "tinymind_platform.hpp"
#include "qcalibration.hpp"

#include "tier1_common.hpp"
// The MobileNetV3 example's reference: TFLM's outputs for every test digit.
#include "../../examples/tflite_mobilenet_v3_int8/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{

template<typename T>
void array(FILE* f, const char* type, const char* name, const T* v, size_t n)
{
    std::fprintf(f, "static const %s %s[%zu] = {", type, name, n);
    for (size_t i = 0; i < n; ++i)
    {
        std::fprintf(f, "%s%lld", i ? "," : "", static_cast<long long>(v[i]));
    }
    std::fprintf(f, "};\n");
}

void floats(FILE* f, const char* name, const float* v, size_t n)
{
    std::fprintf(f, "static const float %s[%zu] = {", name, n);
    for (size_t i = 0; i < n; ++i)
    {
        std::fprintf(f, "%s%.9gf", i ? "," : "", static_cast<double>(v[i]));
    }
    std::fprintf(f, "};\n");
}

// A fault classifier's tables: the int8 map from the spread of the inputs
// (1/24 of each feature's standard deviation per step, as
// examples/vibration_faults fits it), and one full-covariance Gaussian per
// condition fitted to synthetic int8 samples around a mean per condition.
// The cost of a call does not depend on the values.
template<size_t F>
bool fitFaultClassifier(const int32_t (*raw)[F], std::vector<int32_t>& center, std::vector<int32_t>& gain,
                        std::vector<int16_t>& whitening, std::vector<int32_t>& offset, std::vector<uint8_t>& shift,
                        std::vector<int32_t>& bias)
{
    const size_t triangle = F * (F + 1) / 2;
    center.assign(F, 0);
    gain.assign(F, 0);
    whitening.assign(t1::kFaultClasses * triangle, 0);
    offset.assign(t1::kFaultClasses * F, 0);
    shift.assign(t1::kFaultClasses, 0);
    bias.assign(t1::kFaultClasses, 0);
    for (size_t f = 0; f < F; ++f)
    {
        double sum = 0.0;
        double sumSquares = 0.0;
        for (size_t s = 0; s < t1::kFrames; ++s)
        {
            sum += raw[s][f];
            sumSquares += static_cast<double>(raw[s][f]) * raw[s][f];
        }
        const double mean = sum / t1::kFrames;
        const double sd = std::sqrt(std::max(sumSquares / t1::kFrames - mean * mean, 1.0));
        center[f] = static_cast<int32_t>(std::lround(mean));
        gain[f] = static_cast<int32_t>(std::lround(65536.0 * 24.0 / sd));
    }
    uint32_t state = 12345u;
    for (size_t c = 0; c < t1::kFaultClasses; ++c)
    {
        const size_t n = 300;
        std::vector<double> mean(F, 0.0);
        std::vector<double> covariance(F * F, 0.0);
        std::vector<double> x(F);
        for (size_t s = 0; s < n; ++s)
        {
            for (size_t f = 0; f < F; ++f)
            {
                const double centre = static_cast<double>(((c * 37 + f * 11) % 160)) / 2.0 - 40.0;
                x[f] = centre + static_cast<double>(static_cast<int32_t>(t1::lcg(state) >> 27) - 16);
            }
            for (size_t a = 0; a < F; ++a)
            {
                mean[a] += x[a] / n;
                for (size_t b = 0; b < F; ++b)
                {
                    covariance[a * F + b] += x[a] * x[b] / n;
                }
            }
        }
        for (size_t a = 0; a < F; ++a)
        {
            for (size_t b = 0; b < F; ++b)
            {
                covariance[a * F + b] -= mean[a] * mean[b];
            }
        }
        const double one[1] = {1.0};
        std::vector<double> workspace(F * (F + 1));
        if (!tinymind::buildQGaussianAnomaly(1, F, mean.data(), covariance.data(), one, 1.0f, 0, 1.0 / 12.0,
                                             workspace.data(), &whitening[c * triangle], &offset[c * F], &shift[c],
                                             &bias[c]))
        {
            return false;
        }
    }
    return true;
}

void doubles(FILE* f, const char* name, const double* v, size_t n)
{
    std::fprintf(f, "static const double %s[%zu] = {", name, n);
    for (size_t i = 0; i < n; ++i)
    {
        std::fprintf(f, "%s%.17g", i ? "," : "", v[i]);
    }
    std::fprintf(f, "};\n");
}

// Center-size anchors (y, x, h, w), `perCell` per cell of each square map, in
// the order an SSD head lays them out: the first a small square, then the
// map's scale at aspect ratios 1, 2, 1/2, 3 and 1/3.
std::vector<float> anchors(const size_t* sides, const size_t* perCell, size_t maps)
{
    static const float kRatios[6] = {1.0f, 1.0f, 2.0f, 0.5f, 3.0f, 1.0f / 3.0f};
    std::vector<float> out;
    for (size_t m = 0; m < maps; ++m)
    {
        const float scale = (maps > 1) ? 0.2f + 0.75f * static_cast<float>(m) / static_cast<float>(maps - 1) : 0.3f;
        for (size_t r = 0; r < sides[m]; ++r)
        {
            for (size_t c = 0; c < sides[m]; ++c)
            {
                for (size_t a = 0; a < perCell[m]; ++a)
                {
                    const float s = (a == 0) ? 0.5f * scale : scale;
                    const float root = std::sqrt(kRatios[a]);
                    out.push_back((static_cast<float>(r) + 0.5f) / static_cast<float>(sides[m]));
                    out.push_back((static_cast<float>(c) + 0.5f) / static_cast<float>(sides[m]));
                    out.push_back(s / root);
                    out.push_back(s * root);
                }
            }
        }
    }
    return out;
}

template<typename Post>
uint32_t hashDetect(const Post& post, const int8_t* boxes, const int8_t* scores, size_t sets)
{
    static typename Post::Scratch scratch;
    typename Post::OutputType out;
    uint32_t h = 0x811C9DC5u;
    for (size_t s = 0; s < sets; ++s)
    {
        post.forward(boxes + s * Post::NumBoxes * 4, scores + s * Post::NumBoxes * Post::NumClassesWithBackground,
                     out, scratch);
        h = t1::hashDetections<Post>(h, out);
    }
    return h;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc != 4)
    {
        std::fprintf(stderr, "usage: gen_tables <optdigits.tes> <out.h> <digits weight blob>\n");
        return 1;
    }
    // The digits model's weight blob, which the blob image binds from flash.
    std::vector<uint8_t> blob;
    {
        FILE* b = std::fopen(argv[3], "rb");
        if (b == nullptr)
        {
            std::fprintf(stderr, "cannot open %s\n", argv[3]);
            return 1;
        }
        int c;
        while ((c = std::fgetc(b)) != EOF)
        {
            blob.push_back(static_cast<uint8_t>(c));
        }
        std::fclose(b);
    }

    // The first kFrames test digits.
    uint8_t pixels[t1::kFrames][64];
    FILE* in = std::fopen(argv[1], "r");
    if (in == nullptr)
    {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    for (size_t n = 0; n < t1::kFrames; ++n)
    {
        for (size_t p = 0; p < 64; ++p)
        {
            int v = 0;
            if (std::fscanf(in, "%d,", &v) != 1 || v < 0 || v > 16)
            {
                std::fprintf(stderr, "bad pixel in row %zu\n", n);
                return 1;
            }
            pixels[n][p] = static_cast<uint8_t>(v);
        }
        int label = 0;
        if (std::fscanf(in, "%d", &label) != 1)
        {
            std::fprintf(stderr, "missing label in row %zu\n", n);
            return 1;
        }
    }
    std::fclose(in);

    // Log-mel front end: 256 samples at 3.2 kHz, 32 bands from 5 to 1600 Hz
    // (examples/vibration_anomaly), and 13 MFCCs.
    std::vector<int16_t> window(t1::kMelN);
    std::vector<int16_t> twCos(t1::kMelN / 2);
    std::vector<int16_t> twSin(t1::kMelN / 2);
    std::vector<uint16_t> bandStart(t1::kBands);
    std::vector<uint16_t> bandLength(t1::kBands);
    std::vector<uint16_t> weights(2 * (t1::kMelN / 2 + 1));
    std::vector<int16_t> dct(t1::kBands * t1::kCoeffs);
    tinymind::buildQHannWindow(t1::kMelN, window.data());
    tinymind::buildQFFTTwiddles(t1::kMelN, twCos.data(), twSin.data());
    const size_t used = tinymind::buildQMelFilterbank(t1::kMelN, 3200.0, t1::kBands, 5.0, 1600.0, bandStart.data(),
                                                      bandLength.data(), weights.data(), weights.size());
    weights.resize(used);
    tinymind::buildQDctMatrix(t1::kBands, t1::kCoeffs, dct.data());
    const t1::Mel mel = {window.data(), twCos.data(), twSin.data(), bandStart.data(), bandLength.data(),
                         weights.data(), t1::kPreemphasis, -32768};
    const t1::Mfcc mfcc = {dct.data()};

    // k-means, trained and calibrated here as a device would.
    static t1::Trainer trainer;
    int8_t x[t1::kFeatures];
    for (uint32_t s = 0; s < 400; ++s)
    {
        t1::makeFeatures(x, 1000u + s);
        trainer.learn(x);
    }
    for (uint32_t s = 0; s < 200; ++s)
    {
        t1::makeFeatures(x, 5000u + s);
        trainer.calibrate(x);
    }
    const t1::KMeans trained = trainer.model();
    std::vector<int8_t> centroids(trained.centroids, trained.centroids + t1::kClusters * t1::kFeatures);
    std::vector<uint32_t> invRadius(trained.inv_radius_sq, trained.inv_radius_sq + t1::kClusters);
    std::vector<uint16_t> featureWeight(trained.feature_weight, trained.feature_weight + t1::kFeatures);
    const t1::KMeans km = {centroids.data(), invRadius.data(), featureWeight.data()};

    // A diagonal Gaussian mixture over the first kComponents clusters.
    std::vector<double> means(t1::kComponents * t1::kFeatures);
    std::vector<double> variances(t1::kComponents * t1::kFeatures, 85.0);
    std::vector<double> mixWeights(t1::kComponents, 1.0 / t1::kComponents);
    for (size_t k = 0; k < t1::kComponents; ++k)
    {
        for (size_t f = 0; f < t1::kFeatures; ++f)
        {
            means[k * t1::kFeatures + f] = static_cast<double>(((k * 37 + f * 11) % 160)) - 80.0;
        }
    }
    std::vector<int8_t> gMeans(t1::kComponents * t1::kFeatures);
    std::vector<uint32_t> gPrecision(t1::kComponents * t1::kFeatures);
    std::vector<int32_t> gBias(t1::kComponents);
    if (!tinymind::buildQDiagGaussianAnomaly(t1::kComponents, t1::kFeatures, means.data(), variances.data(),
                                             mixWeights.data(), 1.0f, 0, 0.25, gMeans.data(), gPrecision.data(),
                                             gBias.data()))
    {
        std::fprintf(stderr, "diagonal Gaussian: the fit is not finite\n");
        return 1;
    }
    const t1::Gaussian gauss = {gMeans.data(), gPrecision.data(), gBias.data()};

    // A full-covariance Gaussian fitted to the trainer's learning samples.
    std::vector<double> fMean(t1::kFeatures, 0.0);
    std::vector<double> fCov(t1::kFeatures * t1::kFeatures, 0.0);
    {
        const uint32_t n = 400;
        for (uint32_t s = 0; s < n; ++s)
        {
            t1::makeFeatures(x, 1000u + s);
            for (size_t i = 0; i < t1::kFeatures; ++i)
            {
                fMean[i] += x[i] / static_cast<double>(n);
                for (size_t j = 0; j < t1::kFeatures; ++j)
                {
                    fCov[i * t1::kFeatures + j] += static_cast<double>(x[i]) * x[j] / n;
                }
            }
        }
        for (size_t i = 0; i < t1::kFeatures; ++i)
        {
            for (size_t j = 0; j < t1::kFeatures; ++j)
            {
                fCov[i * t1::kFeatures + j] -= fMean[i] * fMean[j];
            }
        }
    }
    const double fOne[1] = {1.0};
    std::vector<double> fWorkspace(t1::kFeatures * (t1::kFeatures + 1));
    std::vector<int16_t> fWhitening(t1::FullGaussian::WhiteningSize);
    std::vector<int32_t> fOffset(t1::kFeatures);
    std::vector<uint8_t> fShift(1);
    std::vector<int32_t> fBias(1);
    if (!tinymind::buildQGaussianAnomaly(1, t1::kFeatures, fMean.data(), fCov.data(), fOne, 1.0f, 0, 0.01,
                                         fWorkspace.data(), fWhitening.data(), fOffset.data(), fShift.data(),
                                         fBias.data()))
    {
        std::fprintf(stderr, "full Gaussian: covariance not positive definite\n");
        return 1;
    }
    const t1::FullGaussian full = {fWhitening.data(), fOffset.data(), fShift.data(), fBias.data()};

    static int8_t arena8[digits::kModelArenaSize];
    static int16_t arena16[digits::int16x8::kModelArenaSize / sizeof(int16_t)];
    static tinymind::QMelWorkspace<t1::kMelN> ws;
    static int16_t frame[t1::kMelN];
    const uint32_t hInt8 = t1::hashDigitsInt8(pixels, arena8);
    static digits::tta::ModelCalibration ttaCalib;
    static digits::tta::ModelAdaptationTargets ttaTargets;
    static digits::tta::ModelAdaptation ttaAdapt;
    t1::calibrateDigits(pixels, arena8, ttaCalib, ttaTargets);
    const uint32_t hTta = t1::hashDigitsAdapted(pixels, arena8, ttaTargets, ttaAdapt);
    const uint32_t hInt4 = t1::hashDigitsInt4(pixels, arena8);
    const uint32_t hPalette = t1::hashDigitsPalette(pixels, arena8);
    const uint32_t h16x8 = t1::hashDigits16x8(pixels, arena16);
    uint32_t hf[5];
    t1::hashFeatures(mel, mfcc, km, gauss, full, ws, frame, hf);

    // examples/vibration_faults: 8 log-mel bands and 8 rectangular bands with
    // mel-spaced edges, both from 5 to 1,600 Hz, without pre-emphasis.
    std::vector<uint16_t> narrowStart(t1::kMelNarrow);
    std::vector<uint16_t> narrowLength(t1::kMelNarrow);
    std::vector<uint16_t> narrowWeights(2 * (t1::kMelN / 2 + 1));
    const size_t narrowUsed =
        tinymind::buildQMelFilterbank(t1::kMelN, 3200.0, t1::kMelNarrow, 5.0, 1600.0, narrowStart.data(),
                                      narrowLength.data(), narrowWeights.data(), narrowWeights.size());
    narrowWeights.resize(narrowUsed);
    double edgesHz[t1::kFaultBands + 1];
    for (size_t j = 0; j <= t1::kFaultBands; ++j)
    {
        const double low = tinymind::qmelHzToMel(5.0);
        const double high = tinymind::qmelHzToMel(1600.0);
        edgesHz[j] = tinymind::qmelMelToHz(low + (high - low) * static_cast<double>(j) / t1::kFaultBands);
    }
    uint16_t edges[t1::kFaultBands + 1];
    tinymind::buildQBandEdgesFromHz(t1::kMelN, 3200.0, edgesHz, t1::kFaultBands + 1, edges);
    edges[t1::kFaultBands] = t1::kMelN / 2 + 1;
    std::vector<uint16_t> faultStart(t1::kFaultBands);
    std::vector<uint16_t> faultLength(t1::kFaultBands);
    tinymind::buildQBandsFromEdges(edges, t1::kFaultBands, faultStart.data(), faultLength.data());
    const t1::Mel melPlain = {window.data(), twCos.data(), twSin.data(), bandStart.data(), bandLength.data(),
                              weights.data(), 0, -32768};
    const t1::MelNarrow narrow = {window.data(), twCos.data(), twSin.data(), narrowStart.data(),
                                  narrowLength.data(), narrowWeights.data(), 0, -32768};
    const t1::Bands faultBands = {window.data(), twCos.data(), twSin.data(), faultStart.data(), faultLength.data(),
                                  1, t1::kMelN / 2, -32768};
    // The classifiers' inputs, to fit their int8 maps to.
    static int32_t rawBands[t1::kFrames][t1::kBandFeatures];
    static int32_t rawMel[t1::kFrames][t1::kBands];
    for (uint32_t s = 0; s < t1::kFrames; ++s)
    {
        t1::makeFrame(frame, t1::kMelN, s + 1);
        int16_t logMel[t1::kBands];
        t1::runMel(melPlain, frame, logMel, ws);
        t1::melFeatures(logMel, rawMel[s]);
        int16_t energy[t1::kFaultBands];
        tinymind::QSpectralSummary summary;
        t1::runBands(faultBands, frame, energy, summary, ws);
        t1::bandFeatures(energy, summary, rawBands[s]);
    }
    std::vector<int32_t> cbCenter, cbGain, cbOffset, cbBias, cmCenter, cmGain, cmOffset, cmBias;
    std::vector<int16_t> cbWhitening, cmWhitening;
    std::vector<uint8_t> cbShift, cmShift;
    if (!fitFaultClassifier<t1::kBandFeatures>(rawBands, cbCenter, cbGain, cbWhitening, cbOffset, cbShift, cbBias) ||
        !fitFaultClassifier<t1::kBands>(rawMel, cmCenter, cmGain, cmWhitening, cmOffset, cmShift, cmBias))
    {
        std::fprintf(stderr, "fault classifier: covariance not positive definite\n");
        return 1;
    }
    const t1::BandClassifier bandCls = {cbCenter.data(), cbGain.data(), cbWhitening.data(), cbOffset.data(),
                                        cbShift.data(), cbBias.data()};
    const t1::MelClassifier melCls = {cmCenter.data(), cmGain.data(), cmWhitening.data(), cmOffset.data(),
                                      cmShift.data(), cmBias.data()};
    uint32_t hFaults[6];
    t1::hashFaults(melPlain, narrow, faultBands, bandCls, melCls, ws, frame, rawBands, rawMel, hFaults);

    // The board's learning sequence: warm up, then REPS learn() calls.
    t1::trainerWarmup(trainer);
    for (uint32_t r = 0; r < 33; ++r)
    {
        t1::makeFeatures(x, 1u + r % t1::kFrames);
        t1::runLearn(trainer, x);
    }
    const uint32_t hLearn = t1::hashTrainer(trainer);

    // Detection post-processing: anchors, the half-size table, the inputs and
    // the hashes of the detections (t1::DetFast, DetRegular, DetSsd).
    static const size_t kSmallSides[1] = {8};
    static const size_t kSmallPerCell[1] = {3};
    static const size_t kSsdSides[6] = {19, 10, 5, 3, 2, 1};
    static const size_t kSsdPerCell[6] = {3, 6, 6, 6, 6, 6};
    const std::vector<float> smallAnchors = anchors(kSmallSides, kSmallPerCell, 1);
    const std::vector<float> ssdAnchors = anchors(kSsdSides, kSsdPerCell, 6);
    if (smallAnchors.size() != t1::kDetSmallBoxes * 4 || ssdAnchors.size() != t1::kDetSsdBoxes * 4)
    {
        std::fprintf(stderr, "anchor count\n");
        return 1;
    }
    std::vector<double> halfSize(256);
    std::vector<double> center(256);
    tinymind::buildQDetectionHalfSizeTable(t1::kDetBoxScale, t1::kDetBoxZeroPoint, 5.0f, halfSize.data());
    tinymind::buildQDetectionCenterTable(t1::kDetBoxScale, t1::kDetBoxZeroPoint, 10.0f, center.data());
    const int32_t smallQ = tinymind::qDetectionScoreThreshold(t1::kDetScoreScale, t1::kDetScoreZeroPoint,
                                                              t1::kDetSmallScoreThreshold);
    const int32_t ssdQ = tinymind::qDetectionScoreThreshold(t1::kDetScoreScale, t1::kDetScoreZeroPoint,
                                                            t1::kDetSsdScoreThreshold);
    std::vector<int8_t> smallBoxes(t1::kDetSets * t1::kDetSmallBoxes * 4);
    std::vector<int8_t> smallScores(t1::kDetSets * t1::kDetSmallBoxes * t1::kDetSmallScores);
    for (size_t s = 0; s < t1::kDetSets; ++s)
    {
        t1::makeDetectionInput(&smallBoxes[s * t1::kDetSmallBoxes * 4],
                               &smallScores[s * t1::kDetSmallBoxes * t1::kDetSmallScores], t1::kDetSmallBoxes,
                               t1::kDetSmallScores, 4, 11u + static_cast<uint32_t>(s));
    }
    std::vector<int8_t> ssdBoxes(t1::kDetSsdSets * t1::kDetSsdBoxes * 4);
    std::vector<int8_t> ssdScores(t1::kDetSsdSets * t1::kDetSsdBoxes * t1::kDetSsdScores);
    for (size_t s = 0; s < t1::kDetSsdSets; ++s)
    {
        t1::makeDetectionInput(&ssdBoxes[s * t1::kDetSsdBoxes * 4], &ssdScores[s * t1::kDetSsdBoxes * t1::kDetSsdScores],
                               t1::kDetSsdBoxes, t1::kDetSsdScores, 8, 21u + static_cast<uint32_t>(s));
    }
    const t1::DetFast detFast = t1::makeDetPost<t1::DetFast>(smallAnchors.data(), center.data(), halfSize.data(),
                                                             smallQ);
    const t1::DetRegular detRegular = t1::makeDetPost<t1::DetRegular>(smallAnchors.data(), center.data(),
                                                                      halfSize.data(), smallQ);
    const t1::DetSsd detSsd = t1::makeDetPost<t1::DetSsd>(ssdAnchors.data(), center.data(), halfSize.data(), ssdQ);
    if (!tinymind::qDetectionBoxesAlwaysValid(detFast) || !tinymind::qDetectionBoxesAlwaysValid(detSsd))
    {
        std::fprintf(stderr, "an anchor can decode to an empty box\n");
        return 1;
    }
    const uint32_t hDetFast = hashDetect(detFast, smallBoxes.data(), smallScores.data(), t1::kDetSets);
    const uint32_t hDetRegular = hashDetect(detRegular, smallBoxes.data(), smallScores.data(), t1::kDetSets);
    const uint32_t hDetSsd = hashDetect(detSsd, ssdBoxes.data(), ssdScores.data(), t1::kDetSsdSets);

    FILE* f = std::fopen(argv[2], "w");
    if (f == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    std::fprintf(f, "// Generated by gen_tables.cpp; do not edit.\n#pragma once\n#include <stdint.h>\n");
    std::fprintf(f, "static const uint8_t kDigitPixels[%zu][64] = {", t1::kFrames);
    for (size_t n = 0; n < t1::kFrames; ++n)
    {
        std::fprintf(f, "%s{", n ? "," : "");
        for (size_t p = 0; p < 64; ++p)
        {
            std::fprintf(f, "%s%d", p ? "," : "", pixels[n][p]);
        }
        std::fprintf(f, "}");
    }
    std::fprintf(f, "};\n");
    array(f, "uint8_t", "kDigitsBlob", blob.data(), blob.size());
    // The adaptation targets, as the board's calibrate() must reproduce them
    // (ModelAdaptationTargets is int64 arrays only).
    static_assert(sizeof(ttaTargets) % sizeof(int64_t) == 0, "targets are int64 arrays");
    int64_t ttaWords[sizeof(ttaTargets) / sizeof(int64_t)];
    std::memcpy(ttaWords, &ttaTargets, sizeof(ttaTargets));
    std::fprintf(f, "static const int64_t kTtaTargets[%zu] = {", sizeof(ttaWords) / sizeof(int64_t));
    for (size_t n = 0; n < sizeof(ttaWords) / sizeof(int64_t); ++n)
    {
        std::fprintf(f, "%s%lldLL", n ? "," : "", static_cast<long long>(ttaWords[n]));
    }
    std::fprintf(f, "};\n");
    array(f, "int16_t", "kWindow", window.data(), window.size());
    array(f, "int16_t", "kTwCos", twCos.data(), twCos.size());
    array(f, "int16_t", "kTwSin", twSin.data(), twSin.size());
    array(f, "uint16_t", "kBandStart", bandStart.data(), bandStart.size());
    array(f, "uint16_t", "kBandLength", bandLength.data(), bandLength.size());
    array(f, "uint16_t", "kMelWeights", weights.data(), weights.size());
    array(f, "int16_t", "kDct", dct.data(), dct.size());
    array(f, "int8_t", "kCentroids", centroids.data(), centroids.size());
    array(f, "uint32_t", "kInvRadius", invRadius.data(), invRadius.size());
    array(f, "uint16_t", "kFeatureWeight", featureWeight.data(), featureWeight.size());
    array(f, "int8_t", "kGaussMeans", gMeans.data(), gMeans.size());
    array(f, "uint32_t", "kGaussPrecision", gPrecision.data(), gPrecision.size());
    array(f, "int32_t", "kGaussBias", gBias.data(), gBias.size());
    array(f, "int16_t", "kFullWhitening", fWhitening.data(), fWhitening.size());
    array(f, "int32_t", "kFullOffset", fOffset.data(), fOffset.size());
    array(f, "uint8_t", "kFullShift", fShift.data(), fShift.size());
    array(f, "int32_t", "kFullBias", fBias.data(), fBias.size());
    std::fprintf(f, "#define HASH_FULL_GAUSSIAN 0x%08Xu\n", hf[4]);
    array(f, "uint16_t", "kNarrowStart", narrowStart.data(), narrowStart.size());
    array(f, "uint16_t", "kNarrowLength", narrowLength.data(), narrowLength.size());
    array(f, "uint16_t", "kNarrowWeights", narrowWeights.data(), narrowWeights.size());
    array(f, "uint16_t", "kFaultBandStart", faultStart.data(), faultStart.size());
    array(f, "uint16_t", "kFaultBandLength", faultLength.data(), faultLength.size());
    array(f, "int32_t", "kBandClsCenter", cbCenter.data(), cbCenter.size());
    array(f, "int32_t", "kBandClsGain", cbGain.data(), cbGain.size());
    array(f, "int16_t", "kBandClsWhitening", cbWhitening.data(), cbWhitening.size());
    array(f, "int32_t", "kBandClsOffset", cbOffset.data(), cbOffset.size());
    array(f, "uint8_t", "kBandClsShift", cbShift.data(), cbShift.size());
    array(f, "int32_t", "kBandClsBias", cbBias.data(), cbBias.size());
    array(f, "int32_t", "kMelClsCenter", cmCenter.data(), cmCenter.size());
    array(f, "int32_t", "kMelClsGain", cmGain.data(), cmGain.size());
    array(f, "int16_t", "kMelClsWhitening", cmWhitening.data(), cmWhitening.size());
    array(f, "int32_t", "kMelClsOffset", cmOffset.data(), cmOffset.size());
    array(f, "uint8_t", "kMelClsShift", cmShift.data(), cmShift.size());
    array(f, "int32_t", "kMelClsBias", cmBias.data(), cmBias.size());
    std::fprintf(f, "#define HASH_FAULT_MEL32 0x%08Xu\n#define HASH_FAULT_MEL8 0x%08Xu\n#define HASH_FAULT_BANDS 0x%08Xu\n"
                    "#define HASH_FAULT_STATS 0x%08Xu\n#define HASH_FAULT_BAND_CLS 0x%08Xu\n"
                    "#define HASH_FAULT_MEL_CLS 0x%08Xu\n",
                 hFaults[0], hFaults[1], hFaults[2], hFaults[3], hFaults[4], hFaults[5]);
    std::printf("faults mel32 %08X mel8 %08X bands %08X stats %08X band classifier %08X mel classifier %08X\n",
                hFaults[0], hFaults[1], hFaults[2], hFaults[3], hFaults[4], hFaults[5]);
    floats(f, "kDetSmallAnchors", smallAnchors.data(), smallAnchors.size());
    floats(f, "kDetSsdAnchors", ssdAnchors.data(), ssdAnchors.size());
    doubles(f, "kDetHalfSize", halfSize.data(), halfSize.size());
    doubles(f, "kDetCenter", center.data(), center.size());
    array(f, "int8_t", "kDetSmallBoxEncodings", smallBoxes.data(), smallBoxes.size());
    array(f, "int8_t", "kDetSmallClassScores", smallScores.data(), smallScores.size());
    array(f, "int8_t", "kDetSsdBoxEncodings", ssdBoxes.data(), ssdBoxes.size());
    array(f, "int8_t", "kDetSsdClassScores", ssdScores.data(), ssdScores.size());
    std::fprintf(f, "#define DET_SMALL_THRESHOLD_Q %d\n#define DET_SSD_THRESHOLD_Q %d\n", smallQ, ssdQ);
    std::fprintf(f, "#define HASH_DET_FAST 0x%08Xu\n#define HASH_DET_REGULAR 0x%08Xu\n#define HASH_DET_SSD 0x%08Xu\n",
                 hDetFast, hDetRegular, hDetSsd);
    std::fprintf(f, "#define HASH_PALETTE 0x%08Xu\n", hPalette);
    std::fprintf(f, "#define HASH_TTA 0x%08Xu\n", hTta);
    // On-device training: the logits after one step per digit, per method,
    // with float and with q12.20 deltas.
    {
        static int8_t trainArena[t1::kTrainArenaSize];
        static float d[t1::kTrainDeltaSize];
        static t1::Train_head_q::Value dq[t1::kTrainDeltaSize];
        static t1::Train_head::Params pHead;
        static t1::Train_bias::Params pBias;
        static t1::Train_bias_head::Params pBiasHead;
        static t1::Train_sparse::Params pSparse;
        static t1::Train_last_two::Params pLastTwo;
        static t1::Train_head_q::Params qHead;
        static t1::Train_bias_q::Params qBias;
        static t1::Train_bias_head_q::Params qBiasHead;
        static t1::Train_sparse_q::Params qSparse;
        static t1::Train_last_two_q::Params qLastTwo;
        static t1::Train_all_bias_head::Params pAll;
        static t1::Train_all_bias_head_q::Params qAll;
        const uint32_t ht[12] = {t1::hashTraining<t1::Train_head>(pixels, pHead, trainArena, d),
                                 t1::hashTraining<t1::Train_bias>(pixels, pBias, trainArena, d),
                                 t1::hashTraining<t1::Train_bias_head>(pixels, pBiasHead, trainArena, d),
                                 t1::hashTraining<t1::Train_sparse>(pixels, pSparse, trainArena, d),
                                 t1::hashTraining<t1::Train_last_two>(pixels, pLastTwo, trainArena, d),
                                 t1::hashTraining<t1::Train_head_q>(pixels, qHead, trainArena, dq),
                                 t1::hashTraining<t1::Train_bias_q>(pixels, qBias, trainArena, dq),
                                 t1::hashTraining<t1::Train_bias_head_q>(pixels, qBiasHead, trainArena, dq),
                                 t1::hashTraining<t1::Train_sparse_q>(pixels, qSparse, trainArena, dq),
                                 t1::hashTraining<t1::Train_last_two_q>(pixels, qLastTwo, trainArena, dq),
                                 t1::hashTraining<t1::Train_all_bias_head>(pixels, pAll, trainArena, d),
                                 t1::hashTraining<t1::Train_all_bias_head_q>(pixels, qAll, trainArena, dq)};
        static const char* const kNames[12] = {"HEAD", "BIAS", "BIAS_HEAD", "SPARSE", "LAST_TWO",
                                               "HEAD_Q", "BIAS_Q", "BIAS_HEAD_Q", "SPARSE_Q", "LAST_TWO_Q",
                                               "ALL_BIAS_HEAD", "ALL_BIAS_HEAD_Q"};
        for (int k = 0; k < 12; ++k)
        {
            std::fprintf(f, "#define HASH_TRAIN_%s 0x%08Xu\n", kNames[k], ht[k]);
            std::printf("train %s %08X\n", kNames[k], ht[k]);
        }
    }
    // The MobileNetV3 image's expected hash: TFLM's own outputs for the same
    // kFrames test digits, so a match on the board is a match with TFLM.
    uint32_t hMnv3 = 0x811C9DC5u;
    for (size_t s = 0; s < t1::kFrames; ++s)
    {
        hMnv3 = t1::fnv(hMnv3, &mnv3::kTflmOutput[s * 10], 10);
    }
    std::fprintf(f, "#define HASH_MNV3 0x%08Xu\n", hMnv3);
    // The autoencoder's outputs and reconstruction errors on the same digits.
    static int8_t aeIn[t1::kFrames][64];
    static int8_t aeOut[t1::kFrames][64];
    alignas(autoencoder_digits::kModelArenaAlignment) static int8_t aeArena[autoencoder_digits::kModelArenaSize];
    uint32_t hAe[2];
    t1::hashAutoencoder(pixels, aeIn, aeOut, aeArena, hAe);
    std::fprintf(f, "#define HASH_AUTOENCODER 0x%08Xu\n#define HASH_RECONSTRUCTION 0x%08Xu\n", hAe[0], hAe[1]);
    std::fprintf(f, "#define HASH_INT8 0x%08Xu\n#define HASH_INT4 0x%08Xu\n#define HASH_16X8 0x%08Xu\n"
                    "#define HASH_MEL 0x%08Xu\n#define HASH_MFCC 0x%08Xu\n#define HASH_KMEANS 0x%08Xu\n"
                    "#define HASH_GAUSSIAN 0x%08Xu\n#define HASH_LEARN 0x%08Xu\n",
                 hInt8, hInt4, h16x8, hf[0], hf[1], hf[2], hf[3], hLearn);
    std::fclose(f);
    std::printf("palette %08X\n", hPalette);
    std::printf("detect fast %08X regular %08X ssd %08X (score thresholds %d, %d)\n", hDetFast, hDetRegular, hDetSsd,
                smallQ, ssdQ);
    std::printf("int8 %08X int4 %08X 16x8 %08X mel %08X mfcc %08X kmeans %08X gaussian %08X full gaussian %08X "
                "learn %08X\n",
                hInt8, hInt4, h16x8, hf[0], hf[1], hf[2], hf[3], hf[4], hLearn);
    return 0;
}
