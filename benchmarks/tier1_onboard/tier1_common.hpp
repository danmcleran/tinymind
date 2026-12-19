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

// Shared by the host generator (gen_tables.cpp) and the board image
// (tier1_bench.cpp), so both compute the outputs they compare the same way.
#pragma once

#include "tinymind_platform.hpp"
#include "qmel.hpp"
#include "qanomaly.hpp"
#include "qfeatures.hpp"
#include "qdetection.hpp"

// The generated digits models: int8, int4 weights, palettized weights, and 16x8.
#include "model.hpp"
#include "model_int4.hpp"
#include "model_palette.hpp"
#include "model_int16x8.hpp"
#include "model_adapt.hpp"
#include "reference.hpp"
// The trainable models of examples/int8_on_device_training (namespace adapt).
#include "../../examples/int8_on_device_training/model_head.hpp"
#include "../../examples/int8_on_device_training/model_bias.hpp"
#include "../../examples/int8_on_device_training/model_bias_head.hpp"
#include "../../examples/int8_on_device_training/model_sparse.hpp"
#include "../../examples/int8_on_device_training/model_last_two.hpp"
#include "../../examples/int8_on_device_training/model_head_q.hpp"
#include "../../examples/int8_on_device_training/model_bias_q.hpp"
#include "../../examples/int8_on_device_training/model_bias_head_q.hpp"
#include "../../examples/int8_on_device_training/model_sparse_q.hpp"
#include "../../examples/int8_on_device_training/model_last_two_q.hpp"
#include "../../examples/int8_on_device_training/model_all_bias_head.hpp"
#include "../../examples/int8_on_device_training/model_all_bias_head_q.hpp"
// The autoencoder of examples/tflite_autoencoder_digits_int8.
#include "../../examples/tflite_autoencoder_digits_int8/model.hpp"
#include "../../examples/tflite_autoencoder_digits_int8/reference.hpp"

#include <stddef.h>
#include <stdint.h>

namespace t1
{

constexpr size_t kFrames = 8;     // inputs per workload, cycled through the timed runs
constexpr size_t kMelN = 256;
constexpr size_t kBands = 32;
constexpr size_t kCoeffs = 13;
constexpr size_t kFeatures = 32;
constexpr size_t kClusters = 8;
constexpr size_t kComponents = 4;
constexpr int16_t kPreemphasis = 31785; // 0.97 in Q15

typedef tinymind::QLogMelSpectrogram<kMelN, kBands> Mel;
typedef tinymind::QMfcc<kBands, kCoeffs> Mfcc;
typedef tinymind::QKMeansAnomaly<kFeatures, kClusters> KMeans;
typedef tinymind::QKMeansAnomalyTrainer<kFeatures, kClusters> Trainer;
typedef tinymind::QDiagGaussianAnomaly<kFeatures, kComponents> Gaussian;
typedef tinymind::QGaussianAnomaly<kFeatures, 1> FullGaussian;

inline uint32_t lcg(uint32_t& state)
{
    state = state * 1664525u + 1013904223u;
    return state;
}

// FNV-1a over the bytes of v, low byte first.
template<typename T>
inline uint32_t fnv(uint32_t h, const T* v, size_t n)
{
    for (size_t i = 0; i < n; ++i)
    {
        uint32_t u = static_cast<uint32_t>(v[i]);
        for (size_t b = 0; b < sizeof(T); ++b)
        {
            h = (h ^ (u & 0xFFu)) * 16777619u;
            u >>= 8;
        }
    }
    return h;
}

// Frame `seed` of a vibration-like signal: two tones and noise, at a level
// that falls 6 dB per frame, so quiet frames (small block scales) are timed
// as well as loud ones.
inline void makeFrame(int16_t* x, size_t n, uint32_t seed)
{
    uint32_t state = seed * 7919u;
    const int32_t shift = static_cast<int32_t>(seed % kFrames);
    int32_t a = 0;
    int32_t b = 0;
    for (size_t i = 0; i < n; ++i)
    {
        // Integer oscillators (no float on the board): triangle waves.
        a = (a + 1311) & 0xFFFF;
        b = (b + 4096 + static_cast<int32_t>(seed) * 17) & 0xFFFF;
        const int32_t ta = (a < 32768) ? a - 16384 : 49152 - a;
        const int32_t tb = (b < 32768) ? b - 16384 : 49152 - b;
        const int32_t noise = static_cast<int32_t>(static_cast<int16_t>(lcg(state) >> 16)) >> 3;
        const int32_t v = (ta + (tb >> 1) + noise) >> shift;
        x[i] = static_cast<int16_t>((v > 32767) ? 32767 : ((v < -32768) ? -32768 : v));
    }
}

// Feature vector `seed`: around one of the clusters the host trained, with noise.
inline void makeFeatures(int8_t* x, uint32_t seed)
{
    uint32_t state = seed * 104729u;
    const int32_t cluster = static_cast<int32_t>(seed % kClusters);
    for (size_t f = 0; f < kFeatures; ++f)
    {
        const int32_t centre = ((cluster * 37 + static_cast<int32_t>(f) * 11) % 160) - 80;
        const int32_t noise = static_cast<int32_t>(lcg(state) >> 27) - 16;
        int32_t v = centre + noise;
        v = (v > 127) ? 127 : ((v < -128) ? -128 : v);
        x[f] = static_cast<int8_t>(v);
    }
}

// Each workload in its own noinline function, so the timed region is the
// workload and nothing the compiler merged into it.
__attribute__((noinline)) inline void runDigitsInt8(const int8_t* in, int8_t* out, int8_t* arena)
{
    digits::forward(in, out, arena);
}

__attribute__((noinline)) inline void runDigitsInt4(const int8_t* in, int8_t* out, int8_t* arena)
{
    digits::int4::forward(in, out, arena);
}

__attribute__((noinline)) inline void runDigitsPalette(const int8_t* in, int8_t* out, int8_t* arena)
{
    digits::palette::forward(in, out, arena);
}

__attribute__((noinline)) inline void runDigits16x8(const int16_t* in, int16_t* out, int16_t* arena)
{
    digits::int16x8::forward(in, out, arena);
}

__attribute__((noinline)) inline void runMel(const Mel& mel, const int16_t* frame, int16_t* logMel,
                                             tinymind::QMelWorkspace<kMelN>& ws)
{
    mel.forward(frame, 0, logMel, ws);
}

__attribute__((noinline)) inline void runMfcc(const Mfcc& mfcc, const int16_t* logMel, int32_t* out)
{
    mfcc.forward(logMel, out);
}

__attribute__((noinline)) inline int32_t runKMeans(const KMeans& km, const int8_t* x)
{
    return km.score(x);
}

__attribute__((noinline)) inline int32_t runGaussian(const Gaussian& g, const int8_t* x)
{
    return g.score(x);
}

__attribute__((noinline)) inline int32_t runFullGaussian(const FullGaussian& g, const int8_t* x)
{
    return g.score(x);
}

__attribute__((noinline)) inline void runLearn(Trainer& trainer, const int8_t* x)
{
    trainer.learn(x);
}

inline void digitsInput8(const uint8_t* pixels, int8_t* in)
{
    for (size_t p = 0; p < digits::kModelInputSize; ++p)
    {
        in[p] = digits::kPixelToInput[pixels[p]];
    }
}

inline void digitsInput16(const uint8_t* pixels, int16_t* in)
{
    for (size_t p = 0; p < digits::kModelInputSize; ++p)
    {
        in[p] = digits::kPixelToInput16[pixels[p]];
    }
}

// The trainer sequence both sides run: seed the clusters, then learn
// samples 1..33 cycling through the frames. Returns the samples learned.
inline void trainerWarmup(Trainer& trainer)
{
    trainer.reset();
    int8_t x[kFeatures];
    for (uint32_t s = 0; s < kClusters; ++s)
    {
        makeFeatures(x, 100u + s);
        trainer.learn(x);
    }
}

inline uint32_t hashTrainer(const Trainer& trainer)
{
    uint32_t h = 0x811C9DC5u;
    for (size_t k = 0; k < kClusters; ++k)
    {
        h = fnv(h, trainer.centroid(k), kFeatures);
        const uint16_t c = trainer.learnCount(k);
        h = fnv(h, &c, 1);
    }
    return h;
}

// The adaptive digits model (model_adapt.hpp): calibration on a clean frame,
// and forward() with the four convolutions recalibrated first.
__attribute__((noinline)) inline void runDigitsCalibrate(digits::tta::ModelCalibration& calib, const int8_t* in,
                                                         int8_t* out, int8_t* arena)
{
    digits::tta::calibrate(calib, in, out, arena);
}

// One copy of forwardAdapted() for both forms, so the L031K6 image fits:
// observe false runs the adapted parameters as they are.
__attribute__((noinline)) inline void runDigitsAdapted(digits::tta::ModelAdaptation& adapt, const int8_t* in,
                                                       int8_t* out, int8_t* arena, bool observe)
{
    digits::tta::forwardAdapted(adapt, in, out, arena, observe);
}

// A drifted sensor: the pixel intensity x in [0, 1] read as 0.75 x + 0.1, on
// the input grid (scale 1/255, zero point -128).
inline void driftInput8(const int8_t* in, int8_t* out)
{
    for (size_t p = 0; p < digits::kModelInputSize; ++p)
    {
        const int32_t v = ((static_cast<int32_t>(in[p]) + 128) * 3 + 2) / 4 + 26 - 128;
        out[p] = static_cast<int8_t>((v > 127) ? 127 : v);
    }
}

// The clean-data targets: calibrate() over the kFrames clean frames.
inline void calibrateDigits(const uint8_t (*pixels)[64], int8_t* arena, digits::tta::ModelCalibration& calib,
                            digits::tta::ModelAdaptationTargets& targets)
{
    int8_t in[digits::kModelInputSize];
    int8_t out[digits::kModelOutputSize];
    digits::tta::resetCalibration(calib);
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        digitsInput8(pixels[s], in);
        runDigitsCalibrate(calib, in, out, arena);
    }
    digits::tta::calibrationTargets(calib, targets);
}

// Start adapting toward the targets with momentum 2^-3, then hash
// forwardAdapted()'s outputs over three passes of the drifted frames, every
// other frame observed.
inline uint32_t hashDigitsAdapted(const uint8_t (*pixels)[64], int8_t* arena,
                                  const digits::tta::ModelAdaptationTargets& targets,
                                  digits::tta::ModelAdaptation& adapt)
{
    int8_t in[digits::kModelInputSize];
    int8_t drifted[digits::kModelInputSize];
    int8_t out[digits::kModelOutputSize];
    digits::tta::initAdaptation(adapt, targets, 3u);
    uint32_t h = 0x811C9DC5u;
    for (uint32_t s = 0; s < 3 * kFrames; ++s)
    {
        digitsInput8(pixels[s % kFrames], in);
        driftInput8(in, drifted);
        runDigitsAdapted(adapt, drifted, out, arena, s % 2u == 0u);
        h = fnv(h, out, digits::kModelOutputSize);
    }
    return h;
}

// Each workload's outputs over the kFrames inputs, hashed (FNV-1a).
inline uint32_t hashDigitsInt8(const uint8_t (*pixels)[64], int8_t* arena)
{
    uint32_t h = 0x811C9DC5u;
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        int8_t in[digits::kModelInputSize];
        int8_t out[digits::kModelOutputSize];
        digitsInput8(pixels[s], in);
        runDigitsInt8(in, out, arena);
        h = fnv(h, out, digits::kModelOutputSize);
    }
    return h;
}

inline uint32_t hashDigitsInt4(const uint8_t (*pixels)[64], int8_t* arena)
{
    uint32_t h = 0x811C9DC5u;
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        int8_t in[digits::kModelInputSize];
        int8_t out[digits::kModelOutputSize];
        digitsInput8(pixels[s], in);
        runDigitsInt4(in, out, arena);
        h = fnv(h, out, digits::kModelOutputSize);
    }
    return h;
}

inline uint32_t hashDigitsPalette(const uint8_t (*pixels)[64], int8_t* arena)
{
    uint32_t h = 0x811C9DC5u;
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        int8_t in[digits::kModelInputSize];
        int8_t out[digits::kModelOutputSize];
        digitsInput8(pixels[s], in);
        runDigitsPalette(in, out, arena);
        h = fnv(h, out, digits::kModelOutputSize);
    }
    return h;
}

inline uint32_t hashDigits16x8(const uint8_t (*pixels)[64], int16_t* arena)
{
    uint32_t h = 0x811C9DC5u;
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        int16_t in[digits::kModelInputSize];
        int16_t out[digits::kModelOutputSize];
        digitsInput16(pixels[s], in);
        runDigits16x8(in, out, arena);
        h = fnv(h, out, digits::kModelOutputSize);
    }
    return h;
}

// mel, mfcc, kmeans, gaussian and full gaussian hashes, in that order.
inline void hashFeatures(const Mel& mel, const Mfcc& mfcc, const KMeans& km, const Gaussian& gauss,
                         const FullGaussian& full, tinymind::QMelWorkspace<kMelN>& ws, int16_t* frame, uint32_t* h)
{
    for (int i = 0; i < 5; ++i)
    {
        h[i] = 0x811C9DC5u;
    }
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        int16_t logMel[kBands];
        int32_t coeffs[kCoeffs];
        makeFrame(frame, kMelN, s + 1);
        runMel(mel, frame, logMel, ws);
        h[0] = fnv(h[0], logMel, kBands);
        runMfcc(mfcc, logMel, coeffs);
        h[1] = fnv(h[1], coeffs, kCoeffs);
        int8_t x[kFeatures];
        makeFeatures(x, s + 1);
        const int32_t k = runKMeans(km, x);
        const int32_t g = runGaussian(gauss, x);
        const int32_t fg = runFullGaussian(full, x);
        h[2] = fnv(h[2], &k, 1);
        h[3] = fnv(h[3], &g, 1);
        h[4] = fnv(h[4], &fg, 1);
    }
}

// examples/vibration_faults: the 8-band log-mel front end, 8 rectangular
// bands with the spectral summary, the time-domain statistics, and the fault
// classifier (an int8 map, then one full-covariance Gaussian per condition)
// over the bands and centroid (9 features) and over 32 log-mel bands.
constexpr size_t kMelNarrow = 8;
constexpr size_t kFaultBands = 8;
constexpr size_t kFaultClasses = 4;
constexpr size_t kBandFeatures = kFaultBands + 1;
typedef tinymind::QLogMelSpectrogram<kMelN, kMelNarrow> MelNarrow;
typedef tinymind::QBandEnergies<kMelN, kFaultBands> Bands;
typedef tinymind::QTimeStats<kMelN> TimeStats;

template<size_t F>
struct FaultClassifier
{
    static constexpr size_t Triangle = F * (F + 1) / 2;

    const int32_t* center;
    const int32_t* gain;
    const int16_t* whitening; // kFaultClasses x Triangle
    const int32_t* offset;    // kFaultClasses x F
    const uint8_t* shift;     // kFaultClasses
    const int32_t* bias;      // kFaultClasses

    // The condition with the lowest score, the largest likelihood.
    int32_t classify(const int32_t* raw) const
    {
        int8_t q[F];
        for (size_t f = 0; f < F; ++f)
        {
            const int64_t scaled = static_cast<int64_t>(raw[f] - center[f]) * gain[f];
            int64_t v = (scaled + 32768) >> 16;
            v = (v < -128) ? -128 : ((v > 127) ? 127 : v);
            q[f] = static_cast<int8_t>(v);
        }
        int32_t best = 0;
        int32_t bestScore = INT32_MAX;
        for (size_t c = 0; c < kFaultClasses; ++c)
        {
            const tinymind::QGaussianAnomaly<F, 1> g = {whitening + c * Triangle, offset + c * F, shift + c,
                                                       bias + c};
            const int32_t score = g.score(q);
            if (score < bestScore)
            {
                bestScore = score;
                best = static_cast<int32_t>(c);
            }
        }
        return best;
    }
};

typedef FaultClassifier<kBandFeatures> BandClassifier;
typedef FaultClassifier<kBands> MelClassifier;

__attribute__((noinline)) inline void runMelNarrow(const MelNarrow& mel, const int16_t* frame, int16_t* logMel,
                                                   tinymind::QMelWorkspace<kMelN>& ws)
{
    mel.forward(frame, 0, logMel, ws);
}

__attribute__((noinline)) inline void runBands(const Bands& bands, const int16_t* frame, int16_t* energy,
                                               tinymind::QSpectralSummary& summary,
                                               tinymind::QSpectrumWorkspace<kMelN>& ws)
{
    bands.forward(frame, energy, summary, ws);
}

__attribute__((noinline)) inline void runTimeStats(const int16_t* frame, tinymind::QTimeStatsResult& out)
{
    const TimeStats stats = {};
    stats.forward(frame, out);
}

__attribute__((noinline)) inline int32_t runBandClassifier(const BandClassifier& c, const int32_t* raw)
{
    return c.classify(raw);
}

__attribute__((noinline)) inline int32_t runMelClassifier(const MelClassifier& c, const int32_t* raw)
{
    return c.classify(raw);
}

// The classifiers' inputs, as examples/vibration_faults forms them: the band
// energies less the broadband energy, then the centroid; the log-mel bands
// less their mean.
inline void bandFeatures(const int16_t* energy, const tinymind::QSpectralSummary& summary, int32_t* raw)
{
    for (size_t m = 0; m < kFaultBands; ++m)
    {
        raw[m] = static_cast<int32_t>(energy[m]) - summary.broadband;
    }
    raw[kFaultBands] = static_cast<int32_t>(summary.centroid);
}

inline void melFeatures(const int16_t* logMel, int32_t* raw)
{
    int32_t mean = 0;
    for (size_t m = 0; m < kBands; ++m)
    {
        mean += logMel[m];
    }
    mean /= static_cast<int32_t>(kBands);
    for (size_t m = 0; m < kBands; ++m)
    {
        raw[m] = logMel[m] - mean;
    }
}

// mel (32 bands, no pre-emphasis), mel (8 bands), bands, time statistics and
// the two classifiers' hashes, in that order; rawBands and rawMel receive
// the classifiers' inputs for each frame.
inline void hashFaults(const Mel& mel, const MelNarrow& narrow, const Bands& bands, const BandClassifier& bandCls,
                       const MelClassifier& melCls, tinymind::QMelWorkspace<kMelN>& ws, int16_t* frame,
                       int32_t (*rawBands)[kBandFeatures], int32_t (*rawMel)[kBands], uint32_t* h)
{
    for (int i = 0; i < 6; ++i)
    {
        h[i] = 0x811C9DC5u;
    }
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        makeFrame(frame, kMelN, s + 1);
        int16_t logMel[kBands];
        runMel(mel, frame, logMel, ws);
        h[0] = fnv(h[0], logMel, kBands);
        melFeatures(logMel, rawMel[s]);
        int16_t logNarrow[kMelNarrow];
        runMelNarrow(narrow, frame, logNarrow, ws);
        h[1] = fnv(h[1], logNarrow, kMelNarrow);
        int16_t energy[kFaultBands];
        tinymind::QSpectralSummary summary;
        runBands(bands, frame, energy, summary, ws);
        h[2] = fnv(h[2], energy, kFaultBands);
        h[2] = fnv(h[2], &summary.broadband, 1);
        h[2] = fnv(h[2], &summary.peak_bin, 1);
        h[2] = fnv(h[2], &summary.centroid, 1);
        bandFeatures(energy, summary, rawBands[s]);
        tinymind::QTimeStatsResult stats;
        runTimeStats(frame, stats);
        const int32_t fields[9] = {stats.mean,     stats.rms,      stats.stddev,   stats.peak,
                                   stats.peak_to_peak, stats.crest, stats.skewness, stats.kurtosis,
                                   static_cast<int32_t>(stats.zero_crossings)};
        h[3] = fnv(h[3], fields, 9);
        const int32_t b = runBandClassifier(bandCls, rawBands[s]);
        const int32_t m = runMelClassifier(melCls, rawMel[s]);
        h[4] = fnv(h[4], &b, 1);
        h[5] = fnv(h[5], &m, 1);
    }
}

// Detection post-processing (QDetectionPostProcess). A small detector both
// boards hold, 8 x 8 cells x 3 anchors with 3 classes plus background, in
// the fast and the regular form; and SSD MobileNet v1's shape (F411 only):
// 1,917 anchors over six feature maps, 90 classes plus background, the TF
// Object Detection API's export settings (score threshold 1e-8, so every
// anchor is a candidate; IoU 0.6; 10 detections).
constexpr size_t kDetSets = 4;            // inputs per detection workload
constexpr size_t kDetSmallBoxes = 192;
constexpr size_t kDetSmallScores = 4;     // background + 3 classes
constexpr size_t kDetSsdBoxes = 1917;
constexpr size_t kDetSsdScores = 91;      // background + 90 classes
constexpr size_t kDetSsdSets = 2;
constexpr float kDetBoxScale = 0.06f;
constexpr int32_t kDetBoxZeroPoint = 3;
constexpr float kDetScoreScale = 1.0f / 256.0f;   // a sigmoid's int8 grid
constexpr int32_t kDetScoreZeroPoint = -128;
constexpr float kDetSmallScoreThreshold = 0.5f;
constexpr float kDetSsdScoreThreshold = 1e-8f;
constexpr float kDetIouThreshold = 0.6f;
typedef tinymind::QDetectionPostProcess<kDetSmallBoxes, kDetSmallScores, 3, 10, false> DetFast;
typedef tinymind::QDetectionPostProcess<kDetSmallBoxes, kDetSmallScores, 3, 10, true, 10> DetRegular;
typedef tinymind::QDetectionPostProcess<kDetSsdBoxes, kDetSsdScores, 90, 10, false> DetSsd;

// center: dequantized y / 10 (y_scale = x_scale = 10); halfSize: 0.5 *
// exp(dequantized h / 5) (h_scale = w_scale = 5).
template<typename Post>
Post makeDetPost(const float* anchors, const double* center, const double* halfSize, int32_t scoreThresholdQ)
{
    Post post = {{center, center, halfSize, halfSize, anchors, kDetScoreScale, kDetScoreZeroPoint, scoreThresholdQ,
                  kDetIouThreshold}};
    return post;
}

// An SSD-like frame: small box offsets; a confident background and low
// class scores everywhere, except `objects` runs of 13 neighbouring anchors
// that each score one class high, so that suppression has work to do.
inline void makeDetectionInput(int8_t* boxes, int8_t* scores, size_t n, size_t width, size_t objects, uint32_t seed)
{
    uint32_t st = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n * 4; ++i)
    {
        boxes[i] = static_cast<int8_t>(static_cast<int32_t>((lcg(st) >> 24) % 41u) - 20);
    }
    for (size_t i = 0; i < n; ++i)
    {
        scores[i * width] = static_cast<int8_t>(100 + static_cast<int32_t>((lcg(st) >> 24) % 27u));
        for (size_t c = 1; c < width; ++c)
        {
            scores[i * width + c] = static_cast<int8_t>(-128 + static_cast<int32_t>((lcg(st) >> 24) % 24u));
        }
    }
    for (size_t o = 0; o < objects; ++o)
    {
        const size_t a = (lcg(st) >> 8) % n;
        const size_t c = 1u + (lcg(st) >> 8) % (width - 1u);
        for (size_t k = (a > 6u) ? a - 6u : 0u; k <= a + 6u && k < n; ++k)
        {
            scores[k * width + c] = static_cast<int8_t>(40 + static_cast<int32_t>((lcg(st) >> 24) % 87u));
        }
    }
}

template<typename Post>
uint32_t hashDetections(uint32_t h, const typename Post::OutputType& out)
{
    const uint32_t count = static_cast<uint32_t>(out.count);
    h = fnv(h, &count, 1);
    for (size_t k = 0; k < Post::MaxDetections; ++k)
    {
        uint32_t bits[6];
        const float values[5] = {out.boxes[k].ymin, out.boxes[k].xmin, out.boxes[k].ymax, out.boxes[k].xmax,
                                 out.scores[k]};
        for (size_t v = 0; v < 5; ++v)
        {
            __builtin_memcpy(&bits[v], &values[v], sizeof(uint32_t));
        }
        bits[5] = static_cast<uint32_t>(out.classes[k]);
        h = fnv(h, bits, 6);
    }
    return h;
}

// On-device training (examples/int8_on_device_training): one generated
// trainable model per method behind one interface, with float deltas
// (Train_<method>) or q12.20 ones (Train_<method>_q). A step is forward() and
// backward(); the deltas are fixed (target class s % 10 at 0.9, the rest at
// -0.1) so the host and the board need no softmax, and the masks still come
// from each forward pass. Every float operation is the same on both sides
// with -ffp-contract=off (the image and gen_tables are built with it); the
// q12.20 steps are integer arithmetic.
template<typename V>
struct TrainValue
{
    static V rate() { return static_cast<V>(0.01f); }
    static V target() { return static_cast<V>(0.9f); }
    static V other() { return static_cast<V>(-0.1f); }
};

// q12.20 words: 0.01, 0.9 and -0.1 rounded to nearest.
template<template<typename, unsigned> class R, template<typename> class W>
struct TrainValue<tinymind::QValue<12, 20, true, R, W> >
{
    typedef tinymind::QValue<12, 20, true, R, W> V;
    static V rate() { return V(static_cast<typename V::FullWidthFieldType>(10486)); }
    static V target() { return V(static_cast<typename V::FullWidthFieldType>(943718)); }
    static V other() { return V(static_cast<typename V::FullWidthFieldType>(-104858)); }
};

#define T1_TRAIN_METHOD(NS)                                                                                     \
    struct Train_##NS                                                                                           \
    {                                                                                                           \
        typedef adapt::NS::ModelTrainable Params;                                                               \
        typedef adapt::NS::ModelTrainValue Value;                                                               \
        static const char* name() { return "train_" #NS; }                                                      \
        static size_t deltaSize() { return adapt::NS::kModelDeltaSize; }                                        \
        static size_t trainableBytes() { return adapt::NS::kModelTrainableBytes; }                              \
        static void init(Params& p) { adapt::NS::initTrainable(p); }                                            \
        __attribute__((noinline)) static void forward(const Params& p, const int8_t* in, int8_t* out, int8_t* arena) \
        {                                                                                                       \
            adapt::NS::forward(p, in, out, arena);                                                              \
        }                                                                                                       \
        __attribute__((noinline)) static void backward(Params& p, const int8_t* in, const int8_t* out, int8_t* arena, \
                                                       Value* d)                                                \
        {                                                                                                       \
            adapt::NS::backward(p, in, out, arena, d, TrainValue<Value>::rate());                               \
        }                                                                                                       \
    };
T1_TRAIN_METHOD(head)
T1_TRAIN_METHOD(bias)
T1_TRAIN_METHOD(bias_head)
T1_TRAIN_METHOD(sparse)
T1_TRAIN_METHOD(last_two)
T1_TRAIN_METHOD(head_q)
T1_TRAIN_METHOD(bias_q)
T1_TRAIN_METHOD(bias_head_q)
T1_TRAIN_METHOD(sparse_q)
T1_TRAIN_METHOD(last_two_q)
T1_TRAIN_METHOD(all_bias_head)
T1_TRAIN_METHOD(all_bias_head_q)
#undef T1_TRAIN_METHOD

// The largest kModelDeltaSize and kModelArenaSize of the methods. Training
// through the residual Add (all_bias_head: 1,536 deltas, a 2 KB arena) does
// not fit the L031's 8 KB of RAM; the image built for one method sizes them
// for it alone.
#if defined(TRAIN_ONLY_head) || defined(TRAIN_ONLY_bias) || defined(TRAIN_ONLY_bias_head) || \
    defined(TRAIN_ONLY_sparse) || defined(TRAIN_ONLY_last_two)
constexpr size_t kTrainDeltaSize = 384;
constexpr size_t kTrainArenaSize = 1024;
#else
constexpr size_t kTrainDeltaSize = 1536;
constexpr size_t kTrainArenaSize = 2048;
#endif
static_assert(adapt::head::kModelDeltaSize <= kTrainDeltaSize && adapt::bias::kModelDeltaSize <= kTrainDeltaSize &&
                  adapt::bias_head::kModelDeltaSize <= kTrainDeltaSize &&
                  adapt::sparse::kModelDeltaSize <= kTrainDeltaSize &&
                  adapt::last_two::kModelDeltaSize <= kTrainDeltaSize &&
                  adapt::head::kModelArenaSize <= kTrainArenaSize,
              "delta scratch and arena");

template<typename V>
inline void trainDeltas(uint32_t s, V* d)
{
    for (uint32_t c = 0; c < 10; ++c)
    {
        d[c] = (c == s % 10u) ? TrainValue<V>::target() : TrainValue<V>::other();
    }
}

// One step on each of the kFrames digits, then the hash of the trained
// model's logits on all of them.
template<typename M>
uint32_t hashTraining(const uint8_t (*pixels)[64], typename M::Params& params, int8_t* arena, typename M::Value* d)
{
    M::init(params);
    int8_t in[digits::kModelInputSize];
    int8_t out[digits::kModelOutputSize];
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        digitsInput8(pixels[s], in);
        M::forward(params, in, out, arena);
        trainDeltas(s, d);
        M::backward(params, in, out, arena, d);
    }
    uint32_t h = 0x811C9DC5u;
    for (uint32_t s = 0; s < kFrames; ++s)
    {
        digitsInput8(pixels[s], in);
        M::forward(params, in, out, arena);
        h = fnv(h, out, digits::kModelOutputSize);
    }
    return h;
}

// examples/tflite_autoencoder_digits_int8: the model and its anomaly score,
// on the same digits as the other models. Leaves the inputs and the outputs
// in in and out; h receives the hash of the outputs and that of the scores.
__attribute__((noinline)) inline void runAutoencoder(const int8_t* in, int8_t* out, int8_t* arena)
{
    autoencoder_digits::forward(in, out, arena);
}

__attribute__((noinline)) inline uint16_t runReconstructionError(const int8_t* in, const int8_t* out)
{
    return autoencoder_digits::modelReconstructionError(in, out);
}

inline void hashAutoencoder(const uint8_t (*pixels)[64], int8_t (*in)[64], int8_t (*out)[64], int8_t* arena,
                            uint32_t* h)
{
    h[0] = h[1] = 0x811C9DC5u;
    for (size_t s = 0; s < kFrames; ++s)
    {
        for (size_t p = 0; p < 64; ++p)
        {
            in[s][p] = autoencoder_digits::kPixelToInput[pixels[s][p]];
        }
        runAutoencoder(in[s], out[s], arena);
        const uint16_t score = runReconstructionError(in[s], out[s]);
        h[0] = fnv(h[0], out[s], 64);
        h[1] = fnv(h[1], &score, 1);
    }
}

} // namespace t1
