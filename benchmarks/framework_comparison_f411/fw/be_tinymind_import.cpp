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

// tinymind backend for the models the TFLite importer generated for an example
// and that are committed with it. Each has its own expected hash, of the
// outputs TFLite Micro gave on the host (the example's reference.hpp).
// -DMODEL_ECG: the heartbeat classifier of examples/tflite_ecg_int8.
// -DMODEL_EEG: the EEGNet of examples/tflite_eegnet_int8 (motor imagery EEG,
// 107 samples x 38 electrodes -> 4 classes) in the published layer order,
// which filters every electrode in time first, or with -DVARIANT_SWAPPED the
// same network with the electrodes combined first.
// The arena is .bss, so `size` reports each model's RAM. -DPROFILE times each
// layer through the generated model's per-layer hook.
#include "backend.hpp"
#include "board.hpp"
#include "model_select.hpp"
#if defined(MODEL_ECG)
#  include "ecg_model.hpp"
#elif defined(VARIANT_SWAPPED)
#  include "swapped_model.hpp"
#else
#  include "published_model.hpp"
#endif
#include <string.h>

#if TINYMIND_ENABLE_SIMD_ARM_DSP
#  define SIMD_TAG "+dsp"
#else
#  define SIMD_TAG ""
#endif

#if defined(MODEL_ECG)
namespace M = ecg;
#elif defined(VARIANT_SWAPPED)
namespace M = eegnet_swapped;
#else
namespace M = eegnet_published;
#endif

static_assert(M::kModelInputSize == N_IN, "input size");
static_assert(M::kModelOutputSize == N_OUT, "output size");

namespace
{

int8_t gIn[N_IN];
int8_t gOut[N_OUT];
alignas(M::kModelArenaAlignment) int8_t gArena[M::kModelArenaSize];

} // namespace

extern "C"
{

const char* const be_name = "tinymind_int8" SIMD_TAG "/" MODEL_TAG;
const int be_n_test = N_TEST;
const uint8_t* const be_labels = LABELS;
const uint32_t be_expect_hash = TM_HASH;

int be_setup(void)
{
    return 0;
}

void be_load(int s)
{
    memcpy(gIn, X_I8 + s * N_IN, N_IN);
}

__attribute__((noinline)) void be_invoke(void)
{
#if defined(PROFILE) && defined(BENCH_SMALL_RAM)
    // The L031's flash has no room for a second forward(), without the hook.
    uint32_t cycles[1];
    const char* tags[1];
    be_profile(cycles, tags, 1);
#else
    M::forward(gIn, gOut, gArena);
#endif
}

int be_argmax(void)
{
    int best = 0;
    for (int k = 1; k < N_OUT; ++k)
    {
        if (gOut[k] > gOut[best])
        {
            best = k;
        }
    }
    return best;
}

uint32_t be_hash(uint32_t h)
{
    for (int k = 0; k < N_OUT; ++k)
    {
        h ^= static_cast<uint8_t>(gOut[k]);
        h *= 0x01000193u;
    }
    return h;
}

uint32_t be_arena_used(void)
{
    return static_cast<uint32_t>(M::kModelArenaSize);
}

} // extern "C"

#ifdef PROFILE

namespace
{

// Cycles per layer from the generated model's hook. The layers stay inlined
// into forward(), so a layer's count can include work the compiler moved
// across a boundary; the total is the trustworthy number.
struct CycleHook
{
    uint32_t* cycles;
    const char** tags;
    int max;
    int n;
    uint32_t start;

    void before(std::size_t)
    {
        start = board_cycles();
    }
    void after(std::size_t layer, const int8_t*, std::size_t)
    {
        const uint32_t elapsed = board_cycles() - start;
        if (n < max)
        {
            cycles[n] = elapsed;
            tags[n] = M::kModelLayerNames[layer];
        }
        ++n;
    }
};

} // namespace

extern "C" __attribute__((noinline)) int be_profile(uint32_t* c, const char** t, int max)
{
    CycleHook hook = {c, t, max, 0, 0};
    M::forward(gIn, gOut, gArena, hook);
    return hook.n < max ? hook.n : max;
}

#else

extern "C" int be_profile(uint32_t*, const char**, int)
{
    return 0;
}

#endif
