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

// Host timing of TensorFlow Lite for Microcontrollers on the same int8 MLP and
// KWS models tm_host_bench times, with std::chrono on the build host. Built by
// `make host-bench` against TFLM's x86 Linux libraries, once with the
// reference kernels and once with CMSIS-NN (whose portable C paths are what
// run on x86), at TFLM's default release flags (O2) and at -O3. Prints one
// key=value line: whole-model ns per inference. Exit status is non-zero if
// the outputs do not reproduce the expected hashes, which are tinymind's: the
// two are bit-exact.
#define MLP_DATA_INT8
#define KWS_DATA_INT8
#include "mlp_data.h"
#include "kws_data.h"
#include "mlp_tflite_int8.h"
#include "kws_tflite_int8.h"
#include "backend.hpp"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include <new>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{

constexpr int kReps = 41;       // timed repetitions; the median is reported
constexpr int kLoops = 200;     // KWS inferences per repetition
constexpr int kMlpPasses = 20;  // passes over the MLP test set per repetition

volatile int sink;

uint32_t fnv(uint32_t h, const int8_t* p, int n)
{
    for (int i = 0; i < n; ++i)
    {
        h ^= static_cast<uint8_t>(p[i]);
        h *= 0x01000193u;
    }
    return h;
}

template<typename F>
double medianNs(F f, int perRep)
{
    std::vector<double> samples;
    samples.reserve(kReps);
    f();
    for (int r = 0; r < kReps; ++r)
    {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / perRep);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// One interpreter per model, with exactly the board images' operators.
struct Model
{
    tflite::MicroMutableOpResolver<5> resolver;
    alignas(16) uint8_t arena[32768];
    tflite::MicroInterpreter* interp = nullptr;
    alignas(tflite::MicroInterpreter) uint8_t interpMem[sizeof(tflite::MicroInterpreter)];

    bool setup(const unsigned char* blob, bool kws)
    {
        resolver.AddFullyConnected();
        if (kws)
        {
            resolver.AddConv2D();
            resolver.AddMaxPool2D();
            resolver.AddDepthwiseConv2D();
            resolver.AddAveragePool2D();
        }
        interp = new (interpMem) tflite::MicroInterpreter(tflite::GetModel(blob), resolver, arena, sizeof(arena));
        return interp->AllocateTensors() == kTfLiteOk;
    }

    void run(const int8_t* x, int n)
    {
        std::memcpy(interp->input(0)->data.int8, x, static_cast<std::size_t>(n));
        interp->Invoke();
    }

    const int8_t* out() const
    {
        return interp->output(0)->data.int8;
    }
};

Model mlp;
Model kws;

} // namespace

int main()
{
    if (!mlp.setup(mlp_int8_tflite, false) || !kws.setup(kws_int8_tflite, true))
    {
        std::printf("setup_failed=1\n");
        return 1;
    }
    uint32_t mlpHash = 0x811C9DC5u;
    for (int s = 0; s < MLP_N_TEST; ++s)
    {
        mlp.run(mlp_test_x_i8 + s * MLP_N_IN, MLP_N_IN);
        mlpHash = fnv(mlpHash, mlp.out(), MLP_N_OUT);
    }
    uint32_t kwsHash = 0x811C9DC5u;
    for (int s = 0; s < KWS_N_TEST; ++s)
    {
        kws.run(kws_test_x_i8 + s * KWS_N_IN, KWS_N_IN);
        kwsHash = fnv(kwsHash, kws.out(), KWS_N_OUT);
    }
    const bool hashOk = (mlpHash == TM_MLP_HASH) && (kwsHash == TM_KWS_HASH);

    const double mlpNs = medianNs([] {
        for (int pass = 0; pass < kMlpPasses; ++pass)
        {
            for (int s = 0; s < MLP_N_TEST; ++s)
            {
                mlp.run(mlp_test_x_i8 + s * MLP_N_IN, MLP_N_IN);
                sink = mlp.out()[0];
            }
        }
    }, kMlpPasses * MLP_N_TEST);
    const double kwsNs = medianNs([] {
        for (int l = 0; l < kLoops; ++l)
        {
            kws.run(kws_test_x_i8 + (l % KWS_N_TEST) * KWS_N_IN, KWS_N_IN);
            sink = kws.out()[0];
        }
    }, kLoops);

    std::printf("mlp_ns=%.0f kws_ns=%.0f hash_ok=%d\n", mlpNs, kwsNs, hashOk ? 1 : 0);
    return hashOk ? 0 : 1;
}
