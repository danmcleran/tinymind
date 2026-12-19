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

// Board image: cycles per call for the work merged in #295 to #300. One
// workload group per image, so each fits the L031K6's 32 KB of flash and
// reports its own size:
//
//   WORK_INT8      the generated digits model, int8
//   WORK_INT4      the same model with every weight layer on packed int4 weights
//   WORK_PALETTE   the int8 model with every weight layer on 3-bit palettized weights
//   WORK_MNV3      examples/tflite_mobilenet_v3_int8: a 30-layer MobileNetV3
//                  (hard-swish, squeeze-excite, 5x5 depthwise), checked against
//                  TFLM's own outputs
//   WORK_BLOB      the int8 model's code with every trained value bound from its
//                  weight blob in flash (model_blob.hpp), and the bind itself
//   WORK_16X8      the same model with int16 activations (16x8)
//   WORK_TTA       the int8 model's test-time adaptation (model_adapt.hpp,
//                  cpp/qtta.hpp, pixel step 4): forward() on drifted frames,
//                  calibrate() on clean ones, and forwardAdapted() on drifted
//                  ones, observing and not
//   WORK_FEATURES  a 256-sample log-mel frame (32 bands) and its 13 MFCCs,
//                  k-means and Gaussian anomaly scores (32 features), and one
//                  k-means learning step
//   WORK_FAULTS    examples/vibration_faults: 256-sample log-mel frames with
//                  32 and 8 bands (no pre-emphasis), 8 rectangular bands with
//                  the spectral summary (QBandEnergies), the time-domain
//                  statistics (QTimeStats), and the fault classifier over 9
//                  band features and over 32 log-mel bands
//   WORK_AUTOENCODER  examples/tflite_autoencoder_digits_int8: the autoencoder's
//                  forward() and its reconstruction error (QReconstructionError)
//   WORK_DETECT    detection post-processing (QDetectionPostProcess): 192
//                  anchors, 3 classes, fast and regular NMS; with DETECT_SSD
//                  (F411) also SSD MobileNet v1's 1,917 anchors x 90 classes
//   WORK_SPEECH    examples/tflite_micro_speech_int8 (F411): TFLite Micro's
//                  micro_speech front end per 30 ms frame and its keyword model
//                  per second of features, checked against TFLM's own outputs
//   WORK_TRAIN     on-device training of the digits model
//                  (examples/int8_on_device_training): forward() and the
//                  generated backward() (float deltas) for each method
//
// Prints one key=value line per workload over the ST-LINK virtual COM port.
#include <string.h>

#include "board.hpp"
#include "tier1_common.hpp"
#include "tables.h"

#ifndef REPS
#define REPS 33
#endif

#if !defined(WORK_INT8) && !defined(WORK_INT4) && !defined(WORK_PALETTE) && !defined(WORK_BLOB) && \
    !defined(WORK_MNV3) && !defined(WORK_16X8) && !defined(WORK_FEATURES) && !defined(WORK_DETECT) && \
    !defined(WORK_TRAIN) && !defined(WORK_TTA) && !defined(WORK_SPEECH) && !defined(WORK_FAULTS) && \
    !defined(WORK_AUTOENCODER)
#error "define one of WORK_INT8, WORK_INT4, WORK_PALETTE, WORK_BLOB, WORK_MNV3, WORK_16X8, WORK_TTA, WORK_FEATURES, WORK_FAULTS, WORK_AUTOENCODER, WORK_DETECT, WORK_TRAIN, WORK_SPEECH"
#endif

#if defined(WORK_MNV3)
#include "../../examples/tflite_mobilenet_v3_int8/model.hpp"
#include "../../examples/tflite_mobilenet_v3_int8/reference.hpp"
#endif

#if defined(WORK_BLOB)
#include "model_blob.hpp"
#endif

#if defined(WORK_SPEECH)
#include "../../examples/tflite_micro_speech_int8/frontend.hpp"
#include "../../examples/tflite_micro_speech_int8/model.hpp"
#include "../../examples/tflite_micro_speech_int8/reference.hpp"
#include "speech_audio.h"  // build/: the "yes" recording, 16,000 samples
#endif

namespace
{

uint32_t gT[REPS];
#if defined(WORK_FEATURES) || defined(WORK_FAULTS) || defined(WORK_AUTOENCODER)
// Only the anomaly scores and classes return a value to keep; clang reports
// the variable as unused in every other image (gcc does not).
volatile int32_t gSink;
#endif

void sort(uint32_t* a, int n)
{
    for (int i = 1; i < n; ++i)
    {
        const uint32_t x = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > x)
        {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = x;
    }
}

void kv(const char* key, uint32_t value)
{
    board_puts(key);
    board_puts("=");
    board_put_u32(value);
    board_puts(" ");
}

// One line: the median, minimum and maximum of gT, the stack in use at the
// deepest point of one painted call, and whether the outputs matched.
void report(const char* name, uint32_t stack, bool match)
{
    sort(gT, REPS);
    board_puts("work=");
    board_puts(name);
    board_puts(" ");
    kv("med", gT[REPS / 2]);
    kv("min", gT[0]);
    kv("max", gT[REPS - 1]);
    kv("stack", stack);
    kv("match", match ? 1u : 0u);
    board_puts("\n");
}

uint32_t stackOf(void (*fn)())
{
    board_stack_paint();
    fn();
    return board_stack_used();
}

void none()
{
}

#if defined(WORK_INT8) || defined(WORK_INT4) || defined(WORK_PALETTE) || defined(WORK_BLOB)
alignas(digits::kModelArenaAlignment) int8_t gArena[digits::kModelArenaSize];
int8_t gIn[t1::kFrames][digits::kModelInputSize];
int8_t gOut[digits::kModelOutputSize];
#endif
#if defined(WORK_INT8)
const char* const kName = "digits_int8";
void runOne(int s) { t1::runDigitsInt8(gIn[s], gOut, gArena); }
uint32_t hashOutputs() { return t1::hashDigitsInt8(kDigitPixels, gArena); }
const uint32_t kExpect = HASH_INT8;
#elif defined(WORK_INT4)
const char* const kName = "digits_int4";
void runOne(int s) { t1::runDigitsInt4(gIn[s], gOut, gArena); }
uint32_t hashOutputs() { return t1::hashDigitsInt4(kDigitPixels, gArena); }
const uint32_t kExpect = HASH_INT4;
#elif defined(WORK_PALETTE)
const char* const kName = "digits_palette";
void runOne(int s) { t1::runDigitsPalette(gIn[s], gOut, gArena); }
uint32_t hashOutputs() { return t1::hashDigitsPalette(kDigitPixels, gArena); }
const uint32_t kExpect = HASH_PALETTE;
#elif defined(WORK_MNV3)
alignas(mnv3::kModelArenaAlignment) int8_t gArena[mnv3::kModelArenaSize];
int8_t gIn[t1::kFrames][mnv3::kModelInputSize];
int8_t gOut[mnv3::kModelOutputSize];
const char* const kName = "mobilenet_v3";
__attribute__((noinline)) void runMnv3(const int8_t* in, int8_t* out)
{
    mnv3::forward(in, out, gArena);
}
void runOne(int s) { runMnv3(gIn[s], gOut); }
uint32_t hashOutputs()
{
    uint32_t h = 0x811C9DC5u;
    for (uint32_t s = 0; s < t1::kFrames; ++s)
    {
        int8_t out[mnv3::kModelOutputSize];
        runMnv3(gIn[s], out);
        h = t1::fnv(h, out, mnv3::kModelOutputSize);
    }
    return h;
}
const uint32_t kExpect = HASH_MNV3;
#elif defined(WORK_BLOB)
// The blob is the int8 model's weights, so the outputs hash as the int8 image's.
const char* const kName = "digits_blob";
digits::blob::ModelParams gParams;
tinymind::WeightBlobStatus gBound = tinymind::WeightBlobStatus::TooSmall;
__attribute__((noinline)) void runBlob(const int8_t* in, int8_t* out)
{
    digits::blob::forward(gParams, in, out, gArena);
}
__attribute__((noinline)) tinymind::WeightBlobStatus bindBlob()
{
    return digits::blob::bindWeights(kDigitsBlob, sizeof(kDigitsBlob), gParams);
}
void runOne(int s) { runBlob(gIn[s], gOut); }
uint32_t hashOutputs()
{
    uint32_t h = 0x811C9DC5u;
    for (uint32_t s = 0; s < t1::kFrames; ++s)
    {
        int8_t in[digits::kModelInputSize];
        int8_t out[digits::kModelOutputSize];
        t1::digitsInput8(kDigitPixels[s], in);
        runBlob(in, out);
        h = t1::fnv(h, out, digits::kModelOutputSize);
    }
    return (gBound == tinymind::WeightBlobStatus::Ok) ? h : ~h;
}
const uint32_t kExpect = HASH_INT8;
#elif defined(WORK_16X8)
alignas(digits::int16x8::kModelArenaAlignment) int16_t gArena[digits::int16x8::kModelArenaSize / sizeof(int16_t)];
int16_t gIn[t1::kFrames][digits::kModelInputSize];
int16_t gOut[digits::kModelOutputSize];
const char* const kName = "digits_16x8";
void runOne(int s) { t1::runDigits16x8(gIn[s], gOut, gArena); }
uint32_t hashOutputs() { return t1::hashDigits16x8(kDigitPixels, gArena); }
const uint32_t kExpect = HASH_16X8;
#endif

#if !defined(WORK_FEATURES) && defined(TIME_LAYERS)
// The model's seven layers one at a time, in forward()'s order, each in its
// own noinline function: the first two outputs in the arena, the rest in
// gTail. Layer names and sizes are those of examples/onnx_digits_int8.
#if defined(WORK_INT8)
namespace mns = digits;
#elif defined(WORK_INT4)
namespace mns = digits::int4;
#elif defined(WORK_PALETTE)
namespace mns = digits::palette;
#else
namespace mns = digits::int16x8;
#endif
namespace md = mns::model_detail;
#if defined(WORK_16X8)
typedef int16_t Act;
#else
typedef int8_t Act;
#endif
constexpr int kLayers = 7;
const char* const kLayerNames[kLayers] = {"c1_conv", "c2_conv", "add", "maxpool", "dw_conv", "pw_conv", "fc"};
Act gTail[128 + 128 + 256];
Act gLayerOut[digits::kModelOutputSize];
uint32_t gLayerT[kLayers][REPS];
Act* const kA = reinterpret_cast<Act*>(gArena);
Act* const kB = reinterpret_cast<Act*>(gArena) + 512;
Act* const kC = gTail;
Act* const kD = gTail + 128;
Act* const kE = gTail + 256;

__attribute__((noinline)) void layer0(const Act* in) { md::c1_Conv_layer.forward(in, kA); }
__attribute__((noinline)) void layer1(const Act*) { md::c2_Conv_layer.forward(kA, kB); }
__attribute__((noinline)) void layer2(const Act*) { md::Add_layer.forward(kA, kB, kA); }
__attribute__((noinline)) void layer3(const Act*) { md::MaxPool_layer.forward(kA, kC); }
__attribute__((noinline)) void layer4(const Act*) { md::dw_Conv_layer.forward(kC, kD); }
__attribute__((noinline)) void layer5(const Act*) { md::pw_Conv_layer.forward(kD, kE); }
__attribute__((noinline)) void layer6(const Act*) { md::fc_Gemm_layer.forward(kE, gLayerOut); }
void (*const kLayerFns[kLayers])(const Act*) = {layer0, layer1, layer2, layer3, layer4, layer5, layer6};

// Time every layer over REPS inputs; true when the layered output equals
// forward()'s for every input.
bool timeLayers()
{
    static_assert(sizeof(mns::ModelActivationType) == sizeof(Act), "the generated model's activation type");
    bool same = true;
    for (int r = 0; r < REPS; ++r)
    {
        const int s = r % static_cast<int>(t1::kFrames);
        for (int l = 0; l < kLayers; ++l)
        {
            const uint32_t a = board_cycles();
            kLayerFns[l](gIn[s]);
            gLayerT[l][r] = board_cycles() - a;
        }
        runOne(s);
        for (std::size_t c = 0; c < digits::kModelOutputSize; ++c)
        {
            same = same && (gLayerOut[c] == gOut[c]);
        }
    }
    for (int l = 0; l < kLayers; ++l)
    {
        sort(gLayerT[l], REPS);
        board_puts("layer=");
        board_puts(kLayerNames[l]);
        board_puts(" ");
        kv("med", gLayerT[l][REPS / 2]);
        board_puts("\n");
    }
    return same;
}
#endif

#if defined(WORK_DETECT)
// One scratch area for every post-processing step, the largest's size.
#if defined(DETECT_SSD)
constexpr size_t kDetScratch = sizeof(t1::DetSsd::Scratch);
#else
constexpr size_t kDetScratch = sizeof(t1::DetRegular::Scratch) > sizeof(t1::DetFast::Scratch)
                                   ? sizeof(t1::DetRegular::Scratch) : sizeof(t1::DetFast::Scratch);
#endif
alignas(8) uint8_t gDetScratch[kDetScratch];
static_assert(sizeof(t1::DetFast::Scratch) <= kDetScratch && sizeof(t1::DetRegular::Scratch) <= kDetScratch,
              "scratch");
const t1::DetFast kDetFast =
    t1::makeDetPost<t1::DetFast>(kDetSmallAnchors, kDetCenter, kDetHalfSize, DET_SMALL_THRESHOLD_Q);
const t1::DetRegular kDetRegular =
    t1::makeDetPost<t1::DetRegular>(kDetSmallAnchors, kDetCenter, kDetHalfSize, DET_SMALL_THRESHOLD_Q);
t1::DetFast::OutputType gDetOut;   // every form reports at most 10 detections

template<typename Post>
__attribute__((noinline)) void runDetect(const Post& post, const int8_t* boxes, const int8_t* scores)
{
    typename Post::Scratch* scratch = reinterpret_cast<typename Post::Scratch*>(gDetScratch);
    post.forward(boxes, scores, gDetOut, *scratch);
}

void oneFast() { runDetect(kDetFast, kDetSmallBoxEncodings, kDetSmallClassScores); }
void oneRegular() { runDetect(kDetRegular, kDetSmallBoxEncodings, kDetSmallClassScores); }
#if defined(DETECT_SSD)
const t1::DetSsd kDetSsd = t1::makeDetPost<t1::DetSsd>(kDetSsdAnchors, kDetCenter, kDetHalfSize, DET_SSD_THRESHOLD_Q);
static_assert(sizeof(t1::DetSsd::Scratch) >= sizeof(t1::DetRegular::Scratch), "scratch");
void oneSsd() { runDetect(kDetSsd, kDetSsdBoxEncodings, kDetSsdClassScores); }
#endif

// Time `post` over REPS calls cycling through `sets` inputs, then hash its
// detections for every input as the host does and report.
template<typename Post>
void timeDetect(const char* name, const Post& post, const int8_t* boxes, const int8_t* scores, size_t sets,
                void (*one)(), uint32_t expect)
{
    const size_t boxStride = Post::NumBoxes * 4;
    const size_t scoreStride = Post::NumBoxes * Post::NumClassesWithBackground;
    uint32_t h = 0x811C9DC5u;
    uint32_t total = 0;
    for (size_t s = 0; s < sets; ++s)
    {
        runDetect(post, boxes + s * boxStride, scores + s * scoreStride);
        h = t1::hashDetections<Post>(h, gDetOut);
        total += static_cast<uint32_t>(gDetOut.count);
    }
    runDetect(post, boxes, scores);
    for (int r = 0; r < REPS; ++r)
    {
        const size_t s = static_cast<size_t>(r) % sets;
        const uint32_t a = board_cycles();
        runDetect(post, boxes + s * boxStride, scores + s * scoreStride);
        gT[r] = board_cycles() - a;
    }
    report(name, stackOf(one), h == expect);
    kv("detections", total);
    kv("scratch", static_cast<uint32_t>(sizeof(typename Post::Scratch)));
    board_puts("\n");
}
#endif

#if defined(WORK_TRAIN)
alignas(adapt::head::kModelArenaAlignment) int8_t gTrainArena[t1::kTrainArenaSize];
int8_t gTrainIn[digits::kModelInputSize];
int8_t gTrainOut[digits::kModelOutputSize];
#if defined(TRAIN_FIXED)
t1::Train_head_q::Value gDeltas[t1::kTrainDeltaSize];
#else
float gDeltas[t1::kTrainDeltaSize];
#endif
uint32_t gForward[REPS];

const char* joined(char* out, const char* a, const char* b)
{
    char* o = out;
    for (; *a != 0; ++a)
    {
        *o++ = *a;
    }
    for (; *b != 0; ++b)
    {
        *o++ = *b;
    }
    *o = 0;
    return out;
}

template<typename M>
typename M::Params& trainParams()
{
    static typename M::Params params;
    return params;
}

template<typename M>
void oneStep()
{
    typename M::Params& p = trainParams<M>();
    t1::digitsInput8(kDigitPixels[0], gTrainIn);
    M::forward(p, gTrainIn, gTrainOut, gTrainArena);
    t1::trainDeltas(0, gDeltas);
    M::backward(p, gTrainIn, gTrainOut, gTrainArena, gDeltas);
}

// The hash of a few steps against the host's, then REPS steps cycling
// through the digits, forward() and backward() timed apart. Reports the
// backward() line with the method's RAM: the trained parameters, the float
// delta scratch and the arena.
template<typename M>
void timeTrain(uint32_t expect)
{
    typename M::Params& p = trainParams<M>();
    const bool match = t1::hashTraining<M>(kDigitPixels, p, gTrainArena, gDeltas) == expect;
    M::init(p);
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t s = static_cast<uint32_t>(r) % t1::kFrames;
        t1::digitsInput8(kDigitPixels[s], gTrainIn);
        uint32_t a = board_cycles();
        M::forward(p, gTrainIn, gTrainOut, gTrainArena);
        gForward[r] = board_cycles() - a;
        t1::trainDeltas(s, gDeltas);
        a = board_cycles();
        M::backward(p, gTrainIn, gTrainOut, gTrainArena, gDeltas);
        gT[r] = board_cycles() - a;
    }
    const uint32_t stack = stackOf(oneStep<M>);
    uint32_t backward[REPS];
    for (int r = 0; r < REPS; ++r)
    {
        backward[r] = gT[r];
        gT[r] = gForward[r];
    }
    char name[48];
    report(joined(name, M::name(), "_forward"), stack, match);
    for (int r = 0; r < REPS; ++r)
    {
        gT[r] = backward[r];
    }
    report(joined(name, M::name(), "_backward"), stack, match);
    kv("trainable", static_cast<uint32_t>(M::trainableBytes()));
    kv("deltas", static_cast<uint32_t>(M::deltaSize() * sizeof(typename M::Value)));
    kv("arena", static_cast<uint32_t>(sizeof(gTrainArena)));
    board_puts("\n");
}
#endif

#if defined(WORK_FEATURES)
tinymind::QMelWorkspace<t1::kMelN> gWs;
int16_t gFrame[t1::kMelN];
int16_t gLogMel[t1::kBands];
int32_t gCoeffs[t1::kCoeffs];
int8_t gFeat[t1::kFrames][t1::kFeatures];
t1::Trainer gTrainer;
const t1::Mel kMel = {kWindow, kTwCos, kTwSin, kBandStart, kBandLength, kMelWeights, t1::kPreemphasis, -32768};
const t1::Mfcc kMfcc = {kDct};
const t1::KMeans kKMeans = {kCentroids, kInvRadius, kFeatureWeight};
const t1::Gaussian kGauss = {kGaussMeans, kGaussPrecision, kGaussBias};
const t1::FullGaussian kFull = {kFullWhitening, kFullOffset, kFullShift, kFullBias};

void oneMel() { t1::runMel(kMel, gFrame, gLogMel, gWs); }
void oneMfcc() { t1::runMfcc(kMfcc, gLogMel, gCoeffs); }
void oneKMeans() { gSink = t1::runKMeans(kKMeans, gFeat[0]); }
void oneGauss() { gSink = t1::runGaussian(kGauss, gFeat[0]); }
void oneFull() { gSink = t1::runFullGaussian(kFull, gFeat[0]); }
#elif defined(WORK_FAULTS)
tinymind::QMelWorkspace<t1::kMelN> gWs;
int16_t gFrame[t1::kMelN];
int16_t gLogMel[t1::kBands];
int16_t gLogNarrow[t1::kMelNarrow];
int16_t gEnergy[t1::kFaultBands];
tinymind::QSpectralSummary gSummary;
tinymind::QTimeStatsResult gStats;
int32_t gRawBands[t1::kFrames][t1::kBandFeatures];
int32_t gRawMel[t1::kFrames][t1::kBands];
const t1::Mel kMel = {kWindow, kTwCos, kTwSin, kBandStart, kBandLength, kMelWeights, 0, -32768};
const t1::MelNarrow kNarrow = {kWindow, kTwCos, kTwSin, kNarrowStart, kNarrowLength, kNarrowWeights, 0, -32768};
const t1::Bands kBandsFe = {kWindow, kTwCos, kTwSin, kFaultBandStart, kFaultBandLength, 1, t1::kMelN / 2, -32768};
const t1::BandClassifier kBandCls = {kBandClsCenter, kBandClsGain, kBandClsWhitening,
                                     kBandClsOffset, kBandClsShift, kBandClsBias};
const t1::MelClassifier kMelCls = {kMelClsCenter, kMelClsGain, kMelClsWhitening,
                                   kMelClsOffset, kMelClsShift, kMelClsBias};

void oneMel() { t1::runMel(kMel, gFrame, gLogMel, gWs); }
void oneNarrow() { t1::runMelNarrow(kNarrow, gFrame, gLogNarrow, gWs); }
void oneBands() { t1::runBands(kBandsFe, gFrame, gEnergy, gSummary, gWs); }
void oneStats() { t1::runTimeStats(gFrame, gStats); }
void oneBandCls() { gSink = t1::runBandClassifier(kBandCls, gRawBands[0]); }
void oneMelCls() { gSink = t1::runMelClassifier(kMelCls, gRawMel[0]); }

// Times fn over the kFrames frames, regenerating each outside the timed
// region.
template<typename Fn>
void timeFrames(Fn fn)
{
    t1::makeFrame(gFrame, t1::kMelN, 1);
    fn();
    for (int r = 0; r < REPS; ++r)
    {
        t1::makeFrame(gFrame, t1::kMelN, 1u + static_cast<uint32_t>(r) % t1::kFrames);
        const uint32_t a = board_cycles();
        fn();
        gT[r] = board_cycles() - a;
    }
}
#elif defined(WORK_TTA)
alignas(digits::kModelArenaAlignment) int8_t gArena[digits::kModelArenaSize];
int8_t gIn[t1::kFrames][digits::kModelInputSize];
int8_t gDrift[t1::kFrames][digits::kModelInputSize];
int8_t gOut[digits::kModelOutputSize];
#if !defined(TTA_BOARD_SMALL)
digits::tta::ModelCalibration gCalib;
#endif
digits::tta::ModelAdaptationTargets gTargets;
digits::tta::ModelAdaptation gAdapt;

#if !defined(TTA_BOARD_SMALL)
void oneForward() { t1::runDigitsInt8(gDrift[0], gOut, gArena); }
void oneCalibrate() { t1::runDigitsCalibrate(gCalib, gIn[0], gOut, gArena); }
#endif
void oneAdapted() { t1::runDigitsAdapted(gAdapt, gDrift[0], gOut, gArena, true); }
void oneFrozen() { t1::runDigitsAdapted(gAdapt, gDrift[0], gOut, gArena, false); }
#elif defined(WORK_SPEECH)
micro_speech_frontend::Frontend gFrontend;
int8_t gFeatures[49][micro_speech_frontend::kFrontendChannels];
alignas(16) int8_t gArena[micro_speech::kModelArenaSize];
int8_t gScores[4];

void oneFrame() { gFrontend.process(kSpeechAudio, gFeatures[0]); }
void oneKeyword() { micro_speech::forward(&gFeatures[0][0], gScores, gArena); }

uint32_t fnv1a(const int8_t* data, size_t n)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i)
    {
        h = (h ^ static_cast<uint8_t>(data[i])) * 16777619u;
    }
    return h;
}

// The recording's 49 frames through a fresh front end, as the example does.
bool speechFeatures()
{
    gFrontend.init(micro_speech_frontend::kFrontendConfig);
    for (size_t k = 0; k < 49; ++k)
    {
        gFrontend.process(kSpeechAudio + 320 * k, gFeatures[k]);
    }
    return fnv1a(&gFeatures[0][0], sizeof(gFeatures)) == micro_speech_reference::kFeatureHash[0];
}
#elif defined(WORK_AUTOENCODER)
alignas(autoencoder_digits::kModelArenaAlignment) int8_t gArena[autoencoder_digits::kModelArenaSize];
int8_t gIn[t1::kFrames][autoencoder_digits::kModelInputSize];
int8_t gOut[t1::kFrames][autoencoder_digits::kModelOutputSize];

void oneModel() { t1::runAutoencoder(gIn[0], gOut[0], gArena); }
void oneError() { gSink = t1::runReconstructionError(gIn[0], gOut[0]); }
#elif !defined(WORK_DETECT) && !defined(WORK_TRAIN)
void oneModel() { runOne(0); }
#endif

[[noreturn]] void halt()
{
    board_flush();
    for (;;)
    {
        // A side-effect-free infinite loop is undefined behaviour in C++.
        __asm volatile ("" ::: "memory");
    }
}

} // namespace

int main()
{
    board_init();
    board_puts("\n# begin bench\n");

    // Each workload: one untimed call (warms the flash accelerator and
    // branch state), then REPS timed calls cycling through the inputs.
#if defined(WORK_TRAIN)
#if !defined(TRAIN_ONLY_head) && !defined(TRAIN_ONLY_bias) && !defined(TRAIN_ONLY_bias_head) && \
    !defined(TRAIN_ONLY_sparse) && !defined(TRAIN_ONLY_last_two)
#define TRAIN_ALL 1
#else
#define TRAIN_ALL 0
#endif
#if defined(TRAIN_FIXED)
#define T1_TRAIN(NS, HASH) timeTrain<t1::Train_##NS##_q>(HASH##_Q)
#else
#define T1_TRAIN(NS, HASH) timeTrain<t1::Train_##NS>(HASH)
#endif
#if defined(TRAIN_ONLY_head) || TRAIN_ALL
    T1_TRAIN(head, HASH_TRAIN_HEAD);
#endif
#if defined(TRAIN_ONLY_bias) || TRAIN_ALL
    T1_TRAIN(bias, HASH_TRAIN_BIAS);
#endif
#if defined(TRAIN_ONLY_bias_head) || TRAIN_ALL
    T1_TRAIN(bias_head, HASH_TRAIN_BIAS_HEAD);
#endif
#if defined(TRAIN_ONLY_sparse) || TRAIN_ALL
    T1_TRAIN(sparse, HASH_TRAIN_SPARSE);
#endif
#if defined(TRAIN_ONLY_last_two) || TRAIN_ALL
    T1_TRAIN(last_two, HASH_TRAIN_LAST_TWO);
#endif
#if TRAIN_ALL
    T1_TRAIN(all_bias_head, HASH_TRAIN_ALL_BIAS_HEAD);
#endif
#elif defined(WORK_DETECT)
    timeDetect("detect_fast_192x3", kDetFast, kDetSmallBoxEncodings, kDetSmallClassScores, t1::kDetSets, oneFast,
               HASH_DET_FAST);
    timeDetect("detect_regular_192x3", kDetRegular, kDetSmallBoxEncodings, kDetSmallClassScores, t1::kDetSets,
               oneRegular, HASH_DET_REGULAR);
#if defined(DETECT_SSD)
    timeDetect("detect_ssd_1917x90", kDetSsd, kDetSsdBoxEncodings, kDetSsdClassScores, t1::kDetSsdSets, oneSsd,
               HASH_DET_SSD);
#endif
#elif defined(WORK_TTA)
    for (uint32_t s = 0; s < t1::kFrames; ++s)
    {
        t1::digitsInput8(kDigitPixels[s], gIn[s]);
        t1::driftInput8(gIn[s], gDrift[s]);
    }
#if defined(TTA_BOARD_SMALL)
    // The L031K6's flash holds forwardAdapted() alone: the targets come from
    // the host's calibration, and IMG=int8 times forward() (which costs what
    // digits_adapted_unobserved does).
    memcpy(&gTargets, kTtaTargets, sizeof(gTargets));
    const bool targetsMatch = true;
#else
    // The board's own calibration must reproduce the host's targets.
    t1::calibrateDigits(kDigitPixels, gArena, gCalib, gTargets);
    const bool targetsMatch = memcmp(&gTargets, kTtaTargets, sizeof(gTargets)) == 0;
#endif
    // The adapted outputs over three drifted passes, against the host's; the
    // adaptation then carries on in the timed runs.
    const bool match = targetsMatch &&
                       (t1::hashDigitsAdapted(kDigitPixels, gArena, gTargets, gAdapt) == HASH_TTA);
#if !defined(TTA_BOARD_SMALL)
    oneForward();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        t1::runDigitsInt8(gDrift[r % static_cast<int>(t1::kFrames)], gOut, gArena);
        gT[r] = board_cycles() - a;
    }
    report("digits_int8", stackOf(oneForward), match);
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        t1::runDigitsCalibrate(gCalib, gIn[r % static_cast<int>(t1::kFrames)], gOut, gArena);
        gT[r] = board_cycles() - a;
    }
    report("digits_calibrate", stackOf(oneCalibrate), match);
#endif
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        t1::runDigitsAdapted(gAdapt, gDrift[r % static_cast<int>(t1::kFrames)], gOut, gArena, true);
        gT[r] = board_cycles() - a;
    }
    report("digits_adapted", stackOf(oneAdapted), match);
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        t1::runDigitsAdapted(gAdapt, gDrift[r % static_cast<int>(t1::kFrames)], gOut, gArena, false);
        gT[r] = board_cycles() - a;
    }
    report("digits_adapted_unobserved", stackOf(oneFrozen), match);
    kv("adapt_ram", static_cast<uint32_t>(sizeof(gAdapt)));
    kv("targets_ram", static_cast<uint32_t>(sizeof(gTargets)));
#if !defined(TTA_BOARD_SMALL)
    kv("calib_ram", static_cast<uint32_t>(sizeof(gCalib)));
#endif
    board_puts("\n");
#elif defined(WORK_SPEECH)
    // The "yes" recording's features and scores must equal TFLM's (the
    // first entries of the example's reference.hpp).
    const bool featuresMatch = speechFeatures();
    oneKeyword();
    const bool scoresMatch = featuresMatch && memcmp(gScores, micro_speech_reference::kScores[0], 4) == 0;
    // Each timed frame continues the front end's noise estimate, as a
    // stream does.
    for (int r = 0; r < REPS; ++r)
    {
        const int16_t* frame = kSpeechAudio + 320 * (static_cast<uint32_t>(r) % 49u);
        int8_t* row = gFeatures[static_cast<uint32_t>(r) % 49u];
        const uint32_t a = board_cycles();
        gFrontend.process(frame, row);
        gT[r] = board_cycles() - a;
    }
    report("speech_frontend_frame", stackOf(oneFrame), featuresMatch);
    speechFeatures();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        micro_speech::forward(&gFeatures[0][0], gScores, gArena);
        gT[r] = board_cycles() - a;
    }
    report("speech_keyword_model", stackOf(oneKeyword), scoresMatch);
    kv("frontend_ram", static_cast<uint32_t>(sizeof(gFrontend)));
    kv("features_ram", static_cast<uint32_t>(sizeof(gFeatures)));
    kv("arena_ram", static_cast<uint32_t>(sizeof(gArena)));
    board_puts("\n");
#elif defined(WORK_FAULTS)
    uint32_t h[6];
    t1::hashFaults(kMel, kNarrow, kBandsFe, kBandCls, kMelCls, gWs, gFrame, gRawBands, gRawMel, h);

    timeFrames(oneMel);
    report("logmel_256x32", stackOf(oneMel), h[0] == HASH_FAULT_MEL32);
    timeFrames(oneNarrow);
    report("logmel_256x8", stackOf(oneNarrow), h[1] == HASH_FAULT_MEL8);
    timeFrames(oneBands);
    report("bands_256x8", stackOf(oneBands), h[2] == HASH_FAULT_BANDS);
    timeFrames(oneStats);
    report("timestats_256", stackOf(oneStats), h[3] == HASH_FAULT_STATS);

    oneBandCls();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        gSink = t1::runBandClassifier(kBandCls, gRawBands[r % t1::kFrames]);
        gT[r] = board_cycles() - a;
    }
    report("classify_9x4", stackOf(oneBandCls), h[4] == HASH_FAULT_BAND_CLS);
    oneMelCls();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        gSink = t1::runMelClassifier(kMelCls, gRawMel[r % t1::kFrames]);
        gT[r] = board_cycles() - a;
    }
    report("classify_32x4", stackOf(oneMelCls), h[5] == HASH_FAULT_MEL_CLS);
    kv("workspace_ram", static_cast<uint32_t>(sizeof(gWs)));
    board_puts("\n");
#elif defined(WORK_AUTOENCODER)
    uint32_t h[2];
    t1::hashAutoencoder(kDigitPixels, gIn, gOut, gArena, h);
    oneModel();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t s = static_cast<uint32_t>(r) % t1::kFrames;
        const uint32_t a = board_cycles();
        t1::runAutoencoder(gIn[s], gOut[s], gArena);
        gT[r] = board_cycles() - a;
    }
    report("autoencoder_int8", stackOf(oneModel), h[0] == HASH_AUTOENCODER);
    oneError();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t s = static_cast<uint32_t>(r) % t1::kFrames;
        const uint32_t a = board_cycles();
        gSink = t1::runReconstructionError(gIn[s], gOut[s]);
        gT[r] = board_cycles() - a;
    }
    report("reconstruction_error_64", stackOf(oneError), h[1] == HASH_RECONSTRUCTION);
    kv("arena_ram", static_cast<uint32_t>(sizeof(gArena)));
    board_puts("\n");
#elif !defined(WORK_FEATURES)
    for (uint32_t s = 0; s < t1::kFrames; ++s)
    {
#if defined(WORK_16X8)
        t1::digitsInput16(kDigitPixels[s], gIn[s]);
#elif defined(WORK_MNV3)
        for (size_t p = 0; p < mnv3::kModelInputSize; ++p)
        {
            gIn[s][p] = mnv3::kPixelToInput[kDigitPixels[s][p]];
        }
#else
        t1::digitsInput8(kDigitPixels[s], gIn[s]);
#endif
    }
#if defined(WORK_BLOB)
    // The bind: header and payload CRCs, then every field decoded and checked.
    gBound = bindBlob();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        gBound = bindBlob();
        gT[r] = board_cycles() - a;
    }
    report("digits_blob_bind", 0, gBound == tinymind::WeightBlobStatus::Ok);
    kv("blob_bytes", static_cast<uint32_t>(sizeof(kDigitsBlob)));
    kv("params_ram", static_cast<uint32_t>(sizeof(digits::blob::ModelParams)));
    board_puts("\n");
#endif
    const bool match = hashOutputs() == kExpect;
    runOne(0);
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        runOne(r % static_cast<int>(t1::kFrames));
        gT[r] = board_cycles() - a;
    }
    report(kName, stackOf(oneModel), match);
#if defined(TIME_LAYERS)
    const bool layersMatch = timeLayers();
    kv("layers_match", layersMatch ? 1u : 0u);
    board_puts("\n");
#endif
#else
    for (uint32_t s = 0; s < t1::kFrames; ++s)
    {
        t1::makeFeatures(gFeat[s], s + 1);
    }
    uint32_t h[5];
    t1::hashFeatures(kMel, kMfcc, kKMeans, kGauss, kFull, gWs, gFrame, h);

    // The frame is regenerated outside the timed region.
    t1::makeFrame(gFrame, t1::kMelN, 1);
    oneMel();
    for (int r = 0; r < REPS; ++r)
    {
        t1::makeFrame(gFrame, t1::kMelN, 1u + static_cast<uint32_t>(r) % t1::kFrames);
        const uint32_t a = board_cycles();
        t1::runMel(kMel, gFrame, gLogMel, gWs);
        gT[r] = board_cycles() - a;
    }
    report("logmel_256x32", stackOf(oneMel), h[0] == HASH_MEL);

    oneMfcc();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        t1::runMfcc(kMfcc, gLogMel, gCoeffs);
        gT[r] = board_cycles() - a;
    }
    report("mfcc_32x13", stackOf(oneMfcc), h[1] == HASH_MFCC);

    oneKMeans();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        gSink = t1::runKMeans(kKMeans, gFeat[r % t1::kFrames]);
        gT[r] = board_cycles() - a;
    }
    report("kmeans_score_32x8", stackOf(oneKMeans), h[2] == HASH_KMEANS);

    oneGauss();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        gSink = t1::runGaussian(kGauss, gFeat[r % t1::kFrames]);
        gT[r] = board_cycles() - a;
    }
    report("gaussian_score_32x4", stackOf(oneGauss), h[3] == HASH_GAUSSIAN);

    oneFull();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        gSink = t1::runFullGaussian(kFull, gFeat[r % t1::kFrames]);
        gT[r] = board_cycles() - a;
    }
    report("full_gaussian_score_32x1", stackOf(oneFull), h[4] == HASH_FULL_GAUSSIAN);

    // Learning: the clusters are seeded first, so every timed call is a
    // full update (nearest centroid, then a step towards the sample).
    t1::trainerWarmup(gTrainer);
    board_stack_paint();
    for (int r = 0; r < REPS; ++r)
    {
        const uint32_t a = board_cycles();
        t1::runLearn(gTrainer, gFeat[r % t1::kFrames]);
        gT[r] = board_cycles() - a;
    }
    const uint32_t learnStack = board_stack_used();
    report("kmeans_learn_32x8", learnStack, t1::hashTrainer(gTrainer) == HASH_LEARN);
#endif

    // Stack the harness itself uses at the same point, to subtract.
    kv("stack_baseline", stackOf(none));
    kv("static_ram", board_static_ram());
    board_puts("\n# end bench\n");
    halt();
}
