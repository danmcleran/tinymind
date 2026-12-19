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

// Vibration fault classification: which fault, not only whether one.
//
// The synthetic machine of examples/vibration_anomaly (3,200 samples per
// second, int16) runs normally or with one of three faults: an outer-race
// bearing defect, imbalance, or mechanical looseness. Here each machine of a
// fleet draws its own running speed (20 to 40 Hz), harmonic mix, bearing
// geometry, structural resonance (600 to 1,200 Hz), noise floor and load.
// Classifiers are trained on four machines and tested on four others. Each
// 256-sample frame (hop 128) is classified as one of the four conditions.
//
// Five feature sets are compared, all computed with integer arithmetic:
//
//   logmel32     QLogMelSpectrogram<256, 32>, 5 to 1,600 Hz, less the
//                frame's mean band: the front end of vibration_anomaly
//   logmel8      QLogMelSpectrogram<256, 8>, the same range
//   bands        QBandEnergies<256, 8>: 8 rectangular bands with mel-spaced
//                edges over the same range, less the broadband energy, and
//                the spectral centroid
//   stats        QTimeStats<256>: crest factor, skewness, excess kurtosis and
//                zero crossings
//   bands+stats  both, 13 features
//
// Each feature set is used the same way, in two modes. "absolute" uses the
// features as computed; "baseline" subtracts the machine's own baseline, the
// mean of each feature over 30 s of normal running at commissioning, which a
// device keeps as a running sum. Each feature is then mapped to int8 by an
// affine map fitted to the training frames, 1/24 of the feature's standard
// deviation per step. The classifier is one full-covariance Gaussian per
// condition (QGaussianAnomaly<F, 1>), fitted on the host to that condition's
// training frames; a frame goes to the condition with the lowest score, the
// largest likelihood. Scoring is integer only.
//
// The test run of each machine is 30 s of commissioning (not scored), 60 s
// of normal running, then each fault with its severity growing from 0 to
// full over 60 s, with 30 s of normal running between faults.
//
// Usage: vibration_faults [fleet seed], default 11: the training machines
// are seeds s to s + 3 and the test machines s + 100 to s + 103.
//
// Writes output/vibration_faults.csv (one row per test frame),
// output/vibration_faults_summary.csv (recall by severity) and
// output/vibration_faults_confusion.csv.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "qanomaly.hpp"
#include "qcalibration.hpp"
#include "qfeatures.hpp"
#include "qmel.hpp"

namespace
{
    const double kPi = 3.14159265358979323846;
    const double kRate = 3200.0;
    const std::size_t kN = 256;
    const std::size_t kHop = 128;
    const std::size_t kMelWide = 32;
    const std::size_t kMelNarrow = 8;
    const std::size_t kBands = 8;
    const std::size_t kClasses = 4;
    // Machines in the training fleet, and in the test fleet.
    const unsigned kMachines = 4;
    // int8 steps per standard deviation of a feature over the training frames.
    const double kStepsPerSigma = 24.0;

    // Every frame's features, one flat vector: the 32 log-mel bands less
    // their mean, the 8 log-mel bands less their mean (Q8 nats), the 8 band
    // energies less the broadband energy (Q8 nats), the centroid (Q8 bins),
    // the crest factor, skewness and kurtosis (Q8) and the zero crossings.
    const std::size_t kMelWideAt = 0;
    const std::size_t kMelNarrowAt = kMelWideAt + kMelWide;
    const std::size_t kBandsAt = kMelNarrowAt + kMelNarrow;
    const std::size_t kStatsAt = kBandsAt + kBands + 1;
    const std::size_t kStats = 4;
    const std::size_t kRaw = kStatsAt + kStats;

    struct FeatureSet
    {
        const char* name;
        std::size_t first;
        std::size_t count;
    };

    const std::size_t kSets = 5;
    const FeatureSet kSet[kSets] = {{"logmel32", kMelWideAt, kMelWide},
                                    {"logmel8", kMelNarrowAt, kMelNarrow},
                                    {"bands", kBandsAt, kBands + 1},
                                    {"stats", kStatsAt, kStats},
                                    {"bands+stats", kBandsAt, kBands + 1 + kStats}};

    const std::size_t kModes = 2;
    const char* const kModeName[kModes] = {"absolute", "baseline"};

    enum Condition
    {
        Normal = 0,
        Bearing = 1,
        Imbalance = 2,
        Looseness = 3
    };

    const char* const kConditionName[kClasses] = {"normal", "bearing", "imbalance", "looseness"};

    struct Segment
    {
        Condition condition;
        double seconds;
        double severityFrom;
        double severityTo;
        bool commissioning;
    };

    // Every run starts with 30 s of normal running at commissioning, which
    // gives the machine's baseline.
    // Training run: faults from 20% to full severity.
    const Segment kTrain[] = {{Normal, 30.0, 0.0, 0.0, true},     {Normal, 60.0, 0.0, 0.0, false},
                              {Bearing, 90.0, 0.2, 1.0, false},   {Normal, 15.0, 0.0, 0.0, false},
                              {Imbalance, 90.0, 0.2, 1.0, false}, {Normal, 15.0, 0.0, 0.0, false},
                              {Looseness, 90.0, 0.2, 1.0, false}};
    // Test run: faults from nothing to full severity. The commissioning
    // frames are not scored.
    const Segment kTest[] = {{Normal, 30.0, 0.0, 0.0, true},     {Normal, 60.0, 0.0, 0.0, false},
                             {Bearing, 60.0, 0.0, 1.0, false},   {Normal, 30.0, 0.0, 0.0, false},
                             {Imbalance, 60.0, 0.0, 1.0, false}, {Normal, 30.0, 0.0, 0.0, false},
                             {Looseness, 60.0, 0.0, 1.0, false}};

    // The machine of examples/vibration_anomaly, with the parameters that
    // differ from one machine to the next drawn from its seed: running speed,
    // harmonic mix, bearing geometry (the defect's impact rate), the
    // structural resonance the impacts ring, the noise floor and the load.
    struct Machine
    {
        std::mt19937 rng;
        std::normal_distribution<double> gauss;
        double nominalSpeed; // Hz
        double harmonic[4];
        double harmonicPhase[4];
        double loosePhase[13];
        double impactRatio;  // impacts per revolution
        double resonanceHz;
        double damping;
        double noise;
        double phase;
        double speed;
        double loadDb;
        double ring;
        double ringPrev;
        double impactPhase;

        explicit Machine(unsigned seed) : rng(seed), gauss(0.0, 1.0), phase(0.0), ring(0.0), ringPrev(0.0),
                                          impactPhase(0.0)
        {
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            nominalSpeed = 20.0 + 20.0 * unit(rng);
            harmonic[0] = 1.0;
            harmonic[1] = 0.2 + 0.3 * unit(rng);
            harmonic[2] = 0.05 + 0.2 * unit(rng);
            harmonic[3] = 0.03 + 0.09 * unit(rng);
            for (int h = 0; h < 4; ++h)
            {
                harmonicPhase[h] = 2.0 * kPi * unit(rng);
            }
            for (int h = 0; h < 13; ++h)
            {
                loosePhase[h] = 2.0 * kPi * unit(rng);
            }
            impactRatio = 3.0 + 2.0 * unit(rng);
            resonanceHz = 600.0 + 600.0 * unit(rng);
            damping = 0.97 + 0.02 * unit(rng);
            noise = 0.02 + 0.06 * unit(rng);
            speed = nominalSpeed;
            loadDb = -6.0 + 12.0 * unit(rng);
        }

        int16_t next(Condition condition, double severity)
        {
            // Slow random walks of speed and load.
            speed += 0.0005 * gauss(rng);
            speed = std::max(nominalSpeed - 1.5, std::min(nominalSpeed + 1.5, speed));
            loadDb += 0.002 * gauss(rng);
            loadDb = std::max(-6.0, std::min(6.0, loadDb));

            phase += 2.0 * kPi * speed / kRate;
            if (phase > 4.0 * kPi)
            {
                phase -= 4.0 * kPi;
            }
            double s = 0.0;
            for (int h = 0; h < 4; ++h)
            {
                const double grow = (h == 0 && condition == Imbalance) ? 1.0 + 2.0 * severity : 1.0;
                s += grow * harmonic[h] * std::sin((h + 1) * phase + harmonicPhase[h]);
            }
            if (condition == Looseness)
            {
                s += 0.25 * severity * std::sin(0.5 * phase + loosePhase[0]);
                for (int h = 5; h <= 12; ++h)
                {
                    s += 0.12 * severity * std::sin(h * phase + loosePhase[h]);
                }
            }
            // Outer-race defect: impacts at impactRatio times the shaft speed
            // ring a damped structural resonance.
            double impact = 0.0;
            if (condition == Bearing)
            {
                impactPhase += impactRatio * speed / kRate;
                if (impactPhase >= 1.0)
                {
                    impactPhase -= 1.0;
                    impact = 4.0 * severity;
                }
            }
            const double omega = 2.0 * kPi * resonanceHz / kRate;
            const double nextRing = 2.0 * damping * std::cos(omega) * ring - damping * damping * ringPrev + impact;
            ringPrev = ring;
            ring = nextRing;
            s += 0.3 * ring;
            s += noise * gauss(rng);

            const double amplitude = std::pow(10.0, (loadDb - 20.0) / 20.0) * 32767.0 / 2.0;
            return static_cast<int16_t>(std::max(-32768.0, std::min(32767.0, std::round(s * amplitude))));
        }
    };

    // The front ends, with their host-built tables.
    struct FrontEnds
    {
        int16_t window[kN];
        int16_t twiddleCos[kN / 2];
        int16_t twiddleSin[kN / 2];
        uint16_t wideStart[kMelWide];
        uint16_t wideLength[kMelWide];
        uint16_t wideWeights[2 * (kN / 2 + 1)];
        uint16_t narrowStart[kMelNarrow];
        uint16_t narrowLength[kMelNarrow];
        uint16_t narrowWeights[2 * (kN / 2 + 1)];
        uint16_t edges[kBands + 1];
        uint16_t bandStart[kBands];
        uint16_t bandLength[kBands];
        tinymind::QMelWorkspace<kN> workspace;

        FrontEnds()
        {
            tinymind::buildQHannWindow(kN, window);
            tinymind::buildQFFTTwiddles(kN, twiddleCos, twiddleSin);
            tinymind::buildQMelFilterbank(kN, kRate, kMelWide, 5.0, 1600.0, wideStart, wideLength, wideWeights,
                                          2 * (kN / 2 + 1));
            tinymind::buildQMelFilterbank(kN, kRate, kMelNarrow, 5.0, 1600.0, narrowStart, narrowLength,
                                          narrowWeights, 2 * (kN / 2 + 1));
            // Rectangular bands with mel-spaced edges from 5 to 1,600 Hz: the
            // last band takes the Nyquist bin too.
            double hz[kBands + 1];
            const double low = tinymind::qmelHzToMel(5.0);
            const double high = tinymind::qmelHzToMel(1600.0);
            for (std::size_t j = 0; j <= kBands; ++j)
            {
                hz[j] = tinymind::qmelMelToHz(low + (high - low) * static_cast<double>(j) / kBands);
            }
            tinymind::buildQBandEdgesFromHz(kN, kRate, hz, kBands + 1, edges);
            edges[kBands] = kN / 2 + 1;
            tinymind::buildQBandsFromEdges(edges, kBands, bandStart, bandLength);
        }

        void compute(const int16_t* frame, int32_t* raw)
        {
            const tinymind::QLogMelSpectrogram<kN, kMelWide> wide = {window,    twiddleCos, twiddleSin, wideStart,
                                                                     wideLength, wideWeights, 0,         -32768};
            const tinymind::QLogMelSpectrogram<kN, kMelNarrow> narrow = {
                window, twiddleCos, twiddleSin, narrowStart, narrowLength, narrowWeights, 0, -32768};
            const tinymind::QBandEnergies<kN, kBands> bands = {window, twiddleCos, twiddleSin, bandStart, bandLength,
                                                              1,      kN / 2,     -32768};
            const tinymind::QTimeStats<kN> stats = {};

            int16_t logMel[kMelWide];
            wide.forward(frame, 0, logMel, workspace);
            lessMean(logMel, kMelWide, raw + kMelWideAt);
            narrow.forward(frame, 0, logMel, workspace);
            lessMean(logMel, kMelNarrow, raw + kMelNarrowAt);

            int16_t energy[kBands];
            tinymind::QSpectralSummary summary;
            bands.forward(frame, energy, summary, workspace);
            for (std::size_t m = 0; m < kBands; ++m)
            {
                raw[kBandsAt + m] = static_cast<int32_t>(energy[m]) - summary.broadband;
            }
            raw[kBandsAt + kBands] = static_cast<int32_t>(summary.centroid);

            tinymind::QTimeStatsResult result;
            stats.forward(frame, result);
            raw[kStatsAt + 0] = result.crest;
            raw[kStatsAt + 1] = result.skewness;
            raw[kStatsAt + 2] = result.kurtosis;
            raw[kStatsAt + 3] = static_cast<int32_t>(result.zero_crossings);
        }

        static void lessMean(const int16_t* logMel, std::size_t count, int32_t* out)
        {
            int32_t mean = 0;
            for (std::size_t m = 0; m < count; ++m)
            {
                mean += logMel[m];
            }
            mean /= static_cast<int32_t>(count);
            for (std::size_t m = 0; m < count; ++m)
            {
                out[m] = logMel[m] - mean;
            }
        }
    };

    struct Frame
    {
        unsigned machine;
        double time;
        Condition condition;
        double severity;
        bool commissioning;
        // [0]: as computed; [1]: less the machine's baseline.
        int32_t raw[kModes][kRaw];
    };

    // Runs one machine through a schedule and returns its frames. A frame is
    // kept only when its 256 samples all come from one segment, so that its
    // label is unambiguous. Each frame also gets its features less the
    // machine's baseline: their mean over the commissioning frames, rounded,
    // as a device would keep it.
    std::vector<Frame> runMachine(unsigned seed, const Segment* segments, std::size_t count, FrontEnds& fronts)
    {
        std::vector<Frame> frames;
        Machine machine(seed);
        int16_t buffer[kN];
        std::size_t filled = 0;
        std::size_t sinceFrame = 0;
        double time = 0.0;
        for (std::size_t s = 0; s < count; ++s)
        {
            const Segment& seg = segments[s];
            const std::size_t samples = static_cast<std::size_t>(seg.seconds * kRate);
            for (std::size_t n = 0; n < samples; ++n)
            {
                const double severity =
                    seg.severityFrom + (seg.severityTo - seg.severityFrom) * static_cast<double>(n) / samples;
                const int16_t x = machine.next(seg.condition, severity);
                time += 1.0 / kRate;
                if (filled < kN)
                {
                    buffer[filled++] = x;
                }
                else
                {
                    std::copy(buffer + 1, buffer + kN, buffer);
                    buffer[kN - 1] = x;
                }
                if (filled < kN || ++sinceFrame < kHop)
                {
                    continue;
                }
                sinceFrame = 0;
                if (n + 1 < kN)
                {
                    continue;
                }
                Frame f;
                f.machine = seed;
                f.time = time;
                f.condition = seg.condition;
                f.severity = severity;
                f.commissioning = seg.commissioning;
                fronts.compute(buffer, f.raw[0]);
                frames.push_back(f);
            }
        }
        int64_t sum[kRaw] = {};
        int64_t baselineFrames = 0;
        for (std::size_t i = 0; i < frames.size(); ++i)
        {
            if (frames[i].commissioning)
            {
                for (std::size_t m = 0; m < kRaw; ++m)
                {
                    sum[m] += frames[i].raw[0][m];
                }
                ++baselineFrames;
            }
        }
        for (std::size_t i = 0; i < frames.size(); ++i)
        {
            for (std::size_t m = 0; m < kRaw; ++m)
            {
                const int32_t baseline =
                    static_cast<int32_t>(std::llround(static_cast<double>(sum[m]) / baselineFrames));
                frames[i].raw[1][m] = frames[i].raw[0][m] - baseline;
            }
        }
        return frames;
    }

    // A feature set's int8 map and classifier: q_f = clamp(round((raw_f -
    // center_f) * gain_f / 2^16)), then one full-covariance Gaussian per
    // condition; the frame goes to the condition with the lowest score.
    template<std::size_t F>
    struct Classifier
    {
        typedef tinymind::QGaussianAnomaly<F, 1> Gaussian;
        static const std::size_t Triangle = F * (F + 1) / 2;

        int32_t center[F];
        int32_t gain[F];
        int16_t whitening[kClasses][Triangle];
        int32_t offset[kClasses][F];
        uint8_t shift[kClasses][1];
        int32_t bias[kClasses][1];

        void quantize(const int32_t* raw, int8_t* q) const
        {
            for (std::size_t f = 0; f < F; ++f)
            {
                const int64_t scaled = static_cast<int64_t>(raw[f] - center[f]) * gain[f];
                int64_t v = (scaled + 32768) >> 16;
                v = (v < -128) ? -128 : ((v > 127) ? 127 : v);
                q[f] = static_cast<int8_t>(v);
            }
        }

        int classify(const int8_t* q) const
        {
            int best = 0;
            int32_t bestScore = INT32_MAX;
            for (std::size_t c = 0; c < kClasses; ++c)
            {
                const Gaussian g = {whitening[c], offset[c], shift[c], bias[c]};
                const int32_t score = g.score(q);
                if (score < bestScore)
                {
                    bestScore = score;
                    best = static_cast<int>(c);
                }
            }
            return best;
        }

        bool fit(const std::vector<Frame>& frames, std::size_t first, std::size_t mode)
        {
            // The int8 map: centre and spread of each feature over every
            // training frame.
            std::vector<double> sum(F, 0.0);
            std::vector<double> sumSquares(F, 0.0);
            for (std::size_t i = 0; i < frames.size(); ++i)
            {
                const int32_t* raw = frames[i].raw[mode] + first;
                for (std::size_t f = 0; f < F; ++f)
                {
                    sum[f] += raw[f];
                    sumSquares[f] += static_cast<double>(raw[f]) * raw[f];
                }
            }
            const double n = static_cast<double>(frames.size());
            for (std::size_t f = 0; f < F; ++f)
            {
                const double mean = sum[f] / n;
                const double sd = std::sqrt(std::max(sumSquares[f] / n - mean * mean, 1e-12));
                center[f] = static_cast<int32_t>(std::lround(mean));
                gain[f] = static_cast<int32_t>(std::lround(std::min(65536.0 * kStepsPerSigma / sd, 2147483647.0)));
            }

            // One Gaussian per condition, fitted to its int8 features.
            for (std::size_t c = 0; c < kClasses; ++c)
            {
                std::vector<double> mean(F, 0.0);
                std::vector<double> covariance(F * F, 0.0);
                std::size_t count = 0;
                int8_t q[F];
                for (std::size_t i = 0; i < frames.size(); ++i)
                {
                    if (frames[i].condition != static_cast<Condition>(c))
                    {
                        continue;
                    }
                    quantize(frames[i].raw[mode] + first, q);
                    for (std::size_t a = 0; a < F; ++a)
                    {
                        mean[a] += q[a];
                        for (std::size_t b = 0; b < F; ++b)
                        {
                            covariance[a * F + b] += static_cast<double>(q[a]) * q[b];
                        }
                    }
                    ++count;
                }
                for (std::size_t a = 0; a < F; ++a)
                {
                    mean[a] /= count;
                }
                for (std::size_t a = 0; a < F; ++a)
                {
                    for (std::size_t b = 0; b < F; ++b)
                    {
                        covariance[a * F + b] = covariance[a * F + b] / count - mean[a] * mean[b];
                    }
                }
                const double one[1] = {1.0};
                std::vector<double> workspace(F * (F + 1));
                // 1/12 LSB^2, the variance of rounding to the int8 grid.
                if (!tinymind::buildQGaussianAnomaly(1, F, mean.data(), covariance.data(), one, 1.0f, 0, 1.0 / 12.0,
                                                     workspace.data(), whitening[c], offset[c], shift[c], bias[c]))
                {
                    return false;
                }
            }
            return true;
        }

        int predict(const Frame& frame, std::size_t first, std::size_t mode) const
        {
            int8_t q[F];
            quantize(frame.raw[mode] + first, q);
            return classify(q);
        }

        // Flash for the int8 map and the four Gaussians.
        static std::size_t tableBytes()
        {
            return F * 8 + kClasses * (Triangle * 2 + F * 4 + 1 + 4);
        }
    };

    // Fits a feature set's classifier and predicts every test frame.
    template<std::size_t F>
    bool evaluate(const FeatureSet& set, std::size_t mode, const std::vector<Frame>& train,
                  const std::vector<Frame>& test, std::vector<int>& predicted, std::size_t& tableBytes)
    {
        static Classifier<F> classifier;
        if (!classifier.fit(train, set.first, mode))
        {
            return false;
        }
        predicted.clear();
        for (std::size_t i = 0; i < test.size(); ++i)
        {
            predicted.push_back(classifier.predict(test[i], set.first, mode));
        }
        tableBytes = Classifier<F>::tableBytes();
        return true;
    }

    bool evaluateSet(std::size_t s, std::size_t mode, const std::vector<Frame>& train, const std::vector<Frame>& test,
                     std::vector<int>& predicted, std::size_t& tableBytes)
    {
        switch (s)
        {
        case 0:
            return evaluate<kMelWide>(kSet[s], mode, train, test, predicted, tableBytes);
        case 1:
            return evaluate<kMelNarrow>(kSet[s], mode, train, test, predicted, tableBytes);
        case 2:
            return evaluate<kBands + 1>(kSet[s], mode, train, test, predicted, tableBytes);
        case 3:
            return evaluate<kStats>(kSet[s], mode, train, test, predicted, tableBytes);
        default:
            return evaluate<kBands + 1 + kStats>(kSet[s], mode, train, test, predicted, tableBytes);
        }
    }

    // Severity bins for the fault frames of the test run.
    const std::size_t kBins = 4;
    std::size_t severityBin(double severity)
    {
        const std::size_t b = static_cast<std::size_t>(severity * kBins);
        return (b >= kBins) ? kBins - 1 : b;
    }

    // One feature set's results on one fleet.
    struct Metrics
    {
        double normal;                 // recall on normal running
        double recall[kClasses][kBins]; // recall on each fault by severity bin
        double balanced;               // mean recall: normal, faults >= 25%
        std::size_t confusion[kClasses][kClasses];
    };

    // Trains on machines seed to seed + kMachines - 1, tests on machines
    // seed + 100 onwards, and fills metrics for every mode and set. Writes
    // one row per test frame to csv if it is not null.
    bool runFleet(unsigned seed, FrontEnds& fronts, Metrics (&metrics)[kModes][kSets], std::size_t* tableBytes,
                  std::FILE* csv, std::size_t& trainFrames, std::size_t& testFrames)
    {
        std::vector<Frame> train;
        std::vector<Frame> test;
        for (unsigned m = 0; m < kMachines; ++m)
        {
            const std::vector<Frame> a = runMachine(seed + m, kTrain, sizeof(kTrain) / sizeof(kTrain[0]), fronts);
            train.insert(train.end(), a.begin(), a.end());
            const std::vector<Frame> b =
                runMachine(seed + 100u + m, kTest, sizeof(kTest) / sizeof(kTest[0]), fronts);
            for (std::size_t i = 0; i < b.size(); ++i)
            {
                if (!b[i].commissioning)
                {
                    test.push_back(b[i]);
                }
            }
        }
        trainFrames = train.size();
        testFrames = test.size();

        std::vector<int> predicted[kModes][kSets];
        for (std::size_t mode = 0; mode < kModes; ++mode)
        {
            for (std::size_t s = 0; s < kSets; ++s)
            {
                if (!evaluateSet(s, mode, train, test, predicted[mode][s], tableBytes[s]))
                {
                    std::fprintf(stderr, "a class covariance of %s is not positive definite\n", kSet[s].name);
                    return false;
                }
            }
        }

        if (csv != nullptr)
        {
            std::fprintf(csv, "machine,time_s,condition,severity");
            for (std::size_t mode = 0; mode < kModes; ++mode)
            {
                for (std::size_t s = 0; s < kSets; ++s)
                {
                    std::fprintf(csv, ",%s_%s", kSet[s].name, kModeName[mode]);
                }
            }
            std::fprintf(csv, "\n");
            for (std::size_t i = 0; i < test.size(); ++i)
            {
                std::fprintf(csv, "%u,%.3f,%s,%.4f", test[i].machine, test[i].time,
                             kConditionName[test[i].condition], test[i].severity);
                for (std::size_t mode = 0; mode < kModes; ++mode)
                {
                    for (std::size_t s = 0; s < kSets; ++s)
                    {
                        std::fprintf(csv, ",%s", kConditionName[predicted[mode][s][i]]);
                    }
                }
                std::fprintf(csv, "\n");
            }
        }

        for (std::size_t mode = 0; mode < kModes; ++mode)
        {
            for (std::size_t s = 0; s < kSets; ++s)
            {
                const std::vector<int>& p = predicted[mode][s];
                Metrics& out = metrics[mode][s];
                std::size_t frames[kClasses][kBins] = {};
                std::size_t correct[kClasses][kBins] = {};
                std::size_t normalFrames = 0;
                std::size_t normalCorrect = 0;
                std::size_t above[kClasses] = {};
                std::size_t aboveCorrect[kClasses] = {};
                for (std::size_t t = 0; t < kClasses; ++t)
                {
                    for (std::size_t q = 0; q < kClasses; ++q)
                    {
                        out.confusion[t][q] = 0;
                    }
                }
                for (std::size_t i = 0; i < test.size(); ++i)
                {
                    const Condition c = test[i].condition;
                    const bool hit = p[i] == static_cast<int>(c);
                    if (c == Normal)
                    {
                        ++normalFrames;
                        normalCorrect += hit ? 1u : 0u;
                    }
                    else
                    {
                        const std::size_t b = severityBin(test[i].severity);
                        ++frames[c][b];
                        correct[c][b] += hit ? 1u : 0u;
                        if (test[i].severity >= 0.25)
                        {
                            ++above[c];
                            aboveCorrect[c] += hit ? 1u : 0u;
                        }
                    }
                    // Confusion over normal running and faults at half
                    // severity or more.
                    if (c == Normal || test[i].severity >= 0.5)
                    {
                        ++out.confusion[c][p[i]];
                    }
                }
                out.normal = static_cast<double>(normalCorrect) / normalFrames;
                double sum = out.normal;
                for (int c = Bearing; c <= Looseness; ++c)
                {
                    for (std::size_t b = 0; b < kBins; ++b)
                    {
                        out.recall[c][b] = static_cast<double>(correct[c][b]) / frames[c][b];
                    }
                    sum += static_cast<double>(aboveCorrect[c]) / above[c];
                }
                out.balanced = sum / kClasses;
            }
        }
        return true;
    }
}

int main(int argc, char** argv)
{
    // The fleets reported. The feature counts (8 log-mel bands, 8 bands)
    // were chosen on other fleets (seeds 1001, 2001, 3001, 4001, 5001), so
    // these are not the fleets the choice was made on. An argument runs one
    // fleet instead.
    std::vector<unsigned> fleets;
    if (argc > 1)
    {
        fleets.push_back(static_cast<unsigned>(std::strtoul(argv[1], nullptr, 10)));
    }
    else
    {
        const unsigned kReported[] = {11u, 211u, 411u, 611u, 811u};
        fleets.assign(kReported, kReported + sizeof(kReported) / sizeof(kReported[0]));
    }

    std::FILE* csv = std::fopen("vibration_faults.csv", "w");
    std::FILE* summary = std::fopen("vibration_faults_summary.csv", "w");
    std::FILE* confusion = std::fopen("vibration_faults_confusion.csv", "w");
    if (csv == nullptr || summary == nullptr || confusion == nullptr)
    {
        std::fprintf(stderr, "cannot write the output CSVs\n");
        return 1;
    }

    static FrontEnds fronts;
    std::printf("band edges (FFT bins):");
    for (std::size_t j = 0; j <= kBands; ++j)
    {
        std::printf(" %u", static_cast<unsigned>(fronts.edges[j]));
    }
    std::printf("\n");
    std::vector<Metrics> results[kModes][kSets];
    std::size_t tableBytes[kSets] = {};
    std::fprintf(summary, "fleet,mode,set,features,condition,severity_bin,recall\n");
    for (std::size_t k = 0; k < fleets.size(); ++k)
    {
        static Metrics metrics[kModes][kSets];
        std::size_t trainFrames = 0;
        std::size_t testFrames = 0;
        // Frames of the first fleet only, for the plot.
        if (!runFleet(fleets[k], fronts, metrics, tableBytes, (k == 0) ? csv : nullptr, trainFrames, testFrames))
        {
            return 1;
        }
        std::printf("fleet %u: trained on machines %u to %u (%zu frames), tested on %u to %u (%zu frames); "
                    "balanced accuracy with the baseline:",
                    fleets[k], fleets[k], fleets[k] + kMachines - 1u, trainFrames, fleets[k] + 100u,
                    fleets[k] + 100u + kMachines - 1u, testFrames);
        for (std::size_t s = 0; s < kSets; ++s)
        {
            std::printf(" %s %.1f%%", kSet[s].name, 100.0 * metrics[1][s].balanced);
        }
        std::printf("\n");
        for (std::size_t mode = 0; mode < kModes; ++mode)
        {
            for (std::size_t s = 0; s < kSets; ++s)
            {
                const Metrics& m = metrics[mode][s];
                results[mode][s].push_back(m);
                std::fprintf(summary, "%u,%s,%s,%zu,normal,all,%.4f\n", fleets[k], kModeName[mode], kSet[s].name,
                             kSet[s].count, m.normal);
                for (int c = Bearing; c <= Looseness; ++c)
                {
                    for (std::size_t b = 0; b < kBins; ++b)
                    {
                        std::fprintf(summary, "%u,%s,%s,%zu,%s,%zu,%.4f\n", fleets[k], kModeName[mode],
                                     kSet[s].name, kSet[s].count, kConditionName[c], b, m.recall[c][b]);
                    }
                }
                std::fprintf(summary, "%u,%s,%s,%zu,balanced,25-100,%.4f\n", fleets[k], kModeName[mode],
                             kSet[s].name, kSet[s].count, m.balanced);
            }
        }
    }
    std::fclose(csv);

    std::printf("\nmean over %zu fleet%s: recall on normal running, and on each fault by severity; balanced = mean\n"
                "recall over normal running and the faults at 25%% of full severity or more (worst fleet in\n"
                "brackets)\n",
                fleets.size(), (fleets.size() == 1) ? "" : "s");
    std::printf("%-8s %-11s %4s %7s %-9s %7s %7s %7s %7s %9s %7s\n", "mode", "set", "feat", "normal", "fault",
                "0-25%", "25-50%", "50-75%", "75-100%", "balanced", "(worst)");
    std::fprintf(confusion, "mode,set,true,predicted,frames\n");
    const double n = static_cast<double>(fleets.size());
    for (std::size_t mode = 0; mode < kModes; ++mode)
    {
        for (std::size_t s = 0; s < kSets; ++s)
        {
            const std::vector<Metrics>& r = results[mode][s];
            double normal = 0.0;
            double balanced = 0.0;
            double worst = 1.0;
            double recall[kClasses][kBins] = {};
            std::size_t matrix[kClasses][kClasses] = {};
            for (std::size_t k = 0; k < r.size(); ++k)
            {
                normal += r[k].normal / n;
                balanced += r[k].balanced / n;
                worst = std::min(worst, r[k].balanced);
                for (std::size_t c = 0; c < kClasses; ++c)
                {
                    for (std::size_t b = 0; b < kBins; ++b)
                    {
                        recall[c][b] += r[k].recall[c][b] / n;
                    }
                    for (std::size_t q = 0; q < kClasses; ++q)
                    {
                        matrix[c][q] += r[k].confusion[c][q];
                    }
                }
            }
            std::fprintf(summary, "mean,%s,%s,%zu,normal,all,%.4f\n", kModeName[mode], kSet[s].name, kSet[s].count,
                         normal);
            for (int c = Bearing; c <= Looseness; ++c)
            {
                if (c == Bearing)
                {
                    std::printf("%-8s %-11s %4zu %6.1f%%", kModeName[mode], kSet[s].name, kSet[s].count,
                                100.0 * normal);
                }
                else
                {
                    std::printf("%-8s %-11s %4s %7s", "", "", "", "");
                }
                std::printf(" %-9s", kConditionName[c]);
                for (std::size_t b = 0; b < kBins; ++b)
                {
                    std::fprintf(summary, "mean,%s,%s,%zu,%s,%zu,%.4f\n", kModeName[mode], kSet[s].name,
                                 kSet[s].count, kConditionName[c], b, recall[c][b]);
                    std::printf(" %6.1f%%", 100.0 * recall[c][b]);
                }
                if (c == Looseness)
                {
                    std::printf(" %8.1f%% (%4.1f%%)", 100.0 * balanced, 100.0 * worst);
                }
                std::printf("\n");
            }
            std::fprintf(summary, "mean,%s,%s,%zu,balanced,25-100,%.4f\n", kModeName[mode], kSet[s].name,
                         kSet[s].count, balanced);
            std::fprintf(summary, "worst,%s,%s,%zu,balanced,25-100,%.4f\n", kModeName[mode], kSet[s].name,
                         kSet[s].count, worst);
            for (std::size_t t = 0; t < kClasses; ++t)
            {
                for (std::size_t q = 0; q < kClasses; ++q)
                {
                    std::fprintf(confusion, "%s,%s,%s,%s,%zu\n", kModeName[mode], kSet[s].name, kConditionName[t],
                                 kConditionName[q], matrix[t][q]);
                }
            }
        }
    }
    std::fclose(summary);
    std::fclose(confusion);
    std::printf("classifier tables (int8 map and four Gaussians):");
    for (std::size_t s = 0; s < kSets; ++s)
    {
        std::printf(" %s %zu bytes%s", kSet[s].name, tableBytes[s], (s + 1 < kSets) ? "," : "\n");
    }
    return 0;
}
