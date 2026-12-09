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

// TensorFlow Lite Micro's micro_speech example on tinymind: the audio front
// end (cpp/qmicrofrontend.hpp, imported from TFLM's audio preprocessor model)
// turns each 30 ms frame of 16 kHz audio into 40 int8 features, and the
// keyword model (imported from micro_speech_quantized.tflite) scores 49
// frames, one second, as silence, unknown, "yes" or "no".
//
// Every feature and every score is checked against TFLM's own interpreter
// (reference.hpp, written by regenerate.py): the four recordings TFLM's test
// uses, each through a fresh front end, and a five-second stream of all four
// through one front end whose noise estimate runs on, scored every 40 ms.
//
// Writes output/tflite_micro_speech_int8_features.csv and
// output/tflite_micro_speech_int8_stream.csv; exits non-zero on any
// difference from TFLM.

#include <chrono>
#include <cstdio>
#include <cstring>

#include "frontend.hpp"
#include "model.hpp"
#include "reference.hpp"

namespace
{
    constexpr std::size_t kWindow = micro_speech_frontend::kFrontendWindowSize;
    constexpr std::size_t kChannels = micro_speech_frontend::kFrontendChannels;
    constexpr std::size_t kStride = 320;  // 20 ms
    constexpr std::size_t kFrames = micro_speech::kModelInputSize / kChannels;
    constexpr std::size_t kSamples = 16000;
    constexpr std::size_t kStreamSamples = 5 * kSamples;
    const char* const kLabels[4] = {"silence", "unknown", "yes", "no"};

    int16_t gAudio[kStreamSamples];
    int8_t gFeatures[micro_speech_reference::kStreamFrames][kChannels];
    int8_t gArena[micro_speech::kModelArenaSize];
    micro_speech_frontend::Frontend gFrontend;

    // The samples of a 16-bit mono WAV file.
    std::size_t readWav(const char* name, int16_t* out, std::size_t capacity)
    {
        char path[64];
        std::snprintf(path, sizeof(path), "../testdata/%s_1000ms.wav", name);
        std::FILE* f = std::fopen(path, "rb");
        if (f == nullptr)
        {
            std::printf("cannot open %s\n", path);
            return 0;
        }
        unsigned char header[12];
        std::size_t samples = 0;
        if (std::fread(header, 1, 12, f) == 12 && std::memcmp(header, "RIFF", 4) == 0 &&
            std::memcmp(header + 8, "WAVE", 4) == 0)
        {
            unsigned char chunk[8];
            while (std::fread(chunk, 1, 8, f) == 8)
            {
                const std::size_t size = static_cast<std::size_t>(chunk[4]) | (static_cast<std::size_t>(chunk[5]) << 8) |
                                         (static_cast<std::size_t>(chunk[6]) << 16) |
                                         (static_cast<std::size_t>(chunk[7]) << 24);
                if (std::memcmp(chunk, "data", 4) == 0)
                {
                    const std::size_t n = (size / 2 < capacity) ? size / 2 : capacity;
                    samples = std::fread(out, sizeof(int16_t), n, f);
                    break;
                }
                std::fseek(f, static_cast<long>(size + (size & 1u)), SEEK_CUR);
            }
        }
        std::fclose(f);
        return samples;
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

    // Features of every frame of audio, through the front end as it stands.
    std::size_t featuresOf(const int16_t* audio, std::size_t samples)
    {
        std::size_t frames = 0;
        for (std::size_t s = 0; s + kWindow <= samples; s += kStride)
        {
            gFrontend.process(audio + s, gFeatures[frames++]);
        }
        return frames;
    }

    std::size_t argmax(const int8_t* scores)
    {
        std::size_t best = 0;
        for (std::size_t i = 1; i < 4; ++i)
        {
            if (scores[i] > scores[best])
            {
                best = i;
            }
        }
        return best;
    }

    // The five-second stream: silence, yes, noise, no, silence.
    bool loadStream()
    {
        static const char* const kStream[5] = {"silence", "yes", "noise", "no", "silence"};
        for (std::size_t k = 0; k < 5; ++k)
        {
            if (readWav(kStream[k], gAudio + k * kSamples, kSamples) != kSamples)
            {
                std::fprintf(stderr, "cannot read %s\n", kStream[k]);
                return false;
            }
        }
        return true;
    }

    // The int8 scores of every 40 ms window of the stream.
    int golden()
    {
        if (!loadStream())
        {
            return 1;
        }
        gFrontend.reset();
        const std::size_t frames = featuresOf(gAudio, kStreamSamples);
        std::printf("# tflite_micro_speech_int8 golden output: int8 scores (silence unknown yes no) of each stream window\n");
        int8_t scores[4];
        for (std::size_t end = kFrames; end <= frames; end += micro_speech_reference::kStreamHop)
        {
            micro_speech::forward(&gFeatures[end - kFrames][0], scores, gArena);
            std::printf("%d %d %d %d\n", scores[0], scores[1], scores[2], scores[3]);
        }
        return 0;
    }

    // Microseconds per front-end frame and per model inference on the host.
    int bench()
    {
        if (!loadStream())
        {
            return 1;
        }
        const int passes = 20;
        std::size_t frames = 0;
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes; ++pass)
        {
            gFrontend.reset();
            frames += featuresOf(gAudio, kStreamSamples);
        }
        const double frontUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();

        int8_t scores[4];
        int checksum = 0;
        std::size_t inferences = 0;
        const std::size_t streamFrames = frames / passes;
        const std::chrono::steady_clock::time_point modelStart = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes; ++pass)
        {
            for (std::size_t end = kFrames; end <= streamFrames; end += micro_speech_reference::kStreamHop)
            {
                micro_speech::forward(&gFeatures[end - kFrames][0], scores, gArena);
                checksum += scores[2];
                ++inferences;
            }
        }
        const double modelUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - modelStart).count();
        std::printf("metric,value\n");
        std::printf("frames,%zu\n", frames);
        std::printf("us_per_frontend_frame,%.3f\n", frontUs / static_cast<double>(frames));
        std::printf("inferences,%zu\n", inferences);
        std::printf("us_per_inference,%.3f\n", modelUs / static_cast<double>(inferences));
        std::printf("frontend_bytes,%zu\n", sizeof(gFrontend));
        std::printf("arena_bytes,%zu\n", micro_speech::kModelArenaSize);
        std::printf("checksum,%d\n", checksum);
        return 0;
    }
}

int main(int argc, char* argv[])
{
    gFrontend.init(micro_speech_frontend::kFrontendConfig);
    if (argc > 1 && std::strcmp(argv[1], "--golden") == 0)
    {
        return golden();
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
    {
        return bench();
    }
    std::size_t mismatches = 0;

    std::FILE* csv = std::fopen("tflite_micro_speech_int8_features.csv", "w");
    if (csv == nullptr)
    {
        return 1;
    }
    std::fprintf(csv, "recording,frame");
    for (std::size_t c = 0; c < kChannels; ++c)
    {
        std::fprintf(csv, ",f%u", static_cast<unsigned>(c));
    }
    std::fprintf(csv, "\n");

    std::printf("recording  silence unknown    yes     no   result   matches TFLM\n");
    for (std::size_t r = 0; r < micro_speech_reference::kRecordings; ++r)
    {
        const char* name = micro_speech_reference::kRecordingNames[r];
        if (readWav(name, gAudio, kSamples) != kSamples)
        {
            return 1;
        }
        gFrontend.reset();
        const std::size_t frames = featuresOf(gAudio, kSamples);
        int8_t scores[4];
        micro_speech::forward(&gFeatures[0][0], scores, gArena);
        const bool same = (frames == kFrames) &&
                          (fnv1a(&gFeatures[0][0], kFrames * kChannels) == micro_speech_reference::kFeatureHash[r]) &&
                          (std::memcmp(scores, micro_speech_reference::kScores[r], 4) == 0);
        mismatches += same ? 0u : 1u;
        std::printf("%-9s", name);
        for (std::size_t i = 0; i < 4; ++i)
        {
            std::printf(" %7.3f", (scores[i] + 128) / 256.0);
        }
        std::printf("   %-8s %s\n", kLabels[argmax(scores)], same ? "yes" : "NO");
        for (std::size_t k = 0; k < frames; ++k)
        {
            std::fprintf(csv, "%s,%u", name, static_cast<unsigned>(k));
            for (std::size_t c = 0; c < kChannels; ++c)
            {
                std::fprintf(csv, ",%d", gFeatures[k][c]);
            }
            std::fprintf(csv, "\n");
        }
    }
    std::fclose(csv);

    // One front end over silence, yes, noise, no, silence; the model on the
    // last 49 frames every 40 ms.
    if (!loadStream())
    {
        return 1;
    }
    gFrontend.reset();
    const std::size_t frames = featuresOf(gAudio, kStreamSamples);
    std::FILE* stream = std::fopen("tflite_micro_speech_int8_stream.csv", "w");
    if (stream == nullptr)
    {
        return 1;
    }
    std::fprintf(stream, "window,end_s,silence,unknown,yes,no\n");
    std::size_t window = 0;
    std::size_t streamMismatches = 0;
    for (std::size_t end = kFrames; end <= frames; end += micro_speech_reference::kStreamHop, ++window)
    {
        int8_t scores[4];
        micro_speech::forward(&gFeatures[end - kFrames][0], scores, gArena);
        if (window >= micro_speech_reference::kStreamWindows ||
            std::memcmp(scores, micro_speech_reference::kStreamScores[window], 4) != 0)
        {
            ++streamMismatches;
        }
        const double endSeconds = static_cast<double>((end - 1) * kStride + kWindow) / 16000.0;
        std::fprintf(stream, "%u,%.3f,%d,%d,%d,%d\n", static_cast<unsigned>(window), endSeconds, scores[0] + 128,
                     scores[1] + 128, scores[2] + 128, scores[3] + 128);
    }
    std::fclose(stream);
    const bool streamSame = (frames == micro_speech_reference::kStreamFrames) &&
                            (window == micro_speech_reference::kStreamWindows) && (streamMismatches == 0);
    mismatches += streamSame ? 0u : 1u;
    std::printf("stream: %u frames, %u windows scored, %s TFLM\n", static_cast<unsigned>(frames),
                static_cast<unsigned>(window), streamSame ? "every score matches" : "DIFFERS FROM");
    return (mismatches == 0) ? 0 : 1;
}
