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

// Maps MODEL_MLP / MODEL_KWS / MODEL_MLPERF_KWS / MODEL_MLPERF_IC / MODEL_MLPERF_SWW / MODEL_PERSON /
// MODEL_EEG to generic names used by the backends.
#pragma once

#if defined(MODEL_MLP)
#  include "mlp_data.h"
#  define N_TEST    MLP_N_TEST
#  define N_IN      MLP_N_IN
#  define N_OUT     MLP_N_OUT
#  define LABELS    mlp_test_y
#  if MLP_N_TEST == 360
#    define TM_HASH TM_MLP_HASH
#  elif MLP_N_TEST == 32
#    define TM_HASH TM_MLP_HASH_32
#  else
#    error "no expected tinymind hash for this MLP test-set size (see fw/backend.hpp)"
#  endif
#  define X_I8      mlp_test_x_i8
#  define X_F32     mlp_test_x_f32
#  define MODEL_TAG "mlp"
#elif defined(MODEL_KWS)
#  include "kws_data.h"
#  define N_TEST    KWS_N_TEST
#  define N_IN      KWS_N_IN
#  define N_OUT     KWS_N_OUT
#  define LABELS    nullptr
#  define TM_HASH   TM_KWS_HASH
#  define X_I8      kws_test_x_i8
#  define X_F32     kws_test_x_f32
#  define MODEL_TAG "kws"
#elif defined(MODEL_MLPERF_KWS)
#  include "mlperf_kws_data.h"
#  define N_TEST    MLPERF_KWS_N_TEST
#  define N_IN      MLPERF_KWS_N_IN
#  define N_OUT     MLPERF_KWS_N_OUT
#  define LABELS    nullptr
#  define TM_HASH   TM_MLPERF_KWS_HASH
#  define X_I8      mlperf_kws_test_x_i8
#  define MODEL_TAG "mlperf_kws"
#elif defined(MODEL_MLPERF_IC)
#  include "mlperf_ic_data.h"
#  define N_TEST    MLPERF_IC_N_TEST
#  define N_IN      MLPERF_IC_N_IN
#  define N_OUT     MLPERF_IC_N_OUT
#  define LABELS    nullptr
#  define TM_HASH   TM_MLPERF_IC_HASH
#  define X_I8      mlperf_ic_test_x_i8
#  define MODEL_TAG "mlperf_ic"
#elif defined(MODEL_MLPERF_SWW)
#  include "mlperf_sww_data.h"
#  define N_TEST    MLPERF_SWW_N_TEST
#  define N_IN      MLPERF_SWW_N_IN
#  define N_OUT     MLPERF_SWW_N_OUT
#  define LABELS    nullptr
#  define TM_HASH   TM_MLPERF_SWW_HASH
#  define X_I8      mlperf_sww_test_x_i8
#  define MODEL_TAG "mlperf_sww"
#elif defined(MODEL_PERSON)
#  include "person_data.h"
#  define N_TEST    PERSON_N_TEST
#  define N_IN      PERSON_N_IN
#  define N_OUT     PERSON_N_OUT
#  define LABELS    nullptr
#  define TM_HASH   TM_PERSON_HASH
#  define X_I8      person_test_x_i8
#  define MODEL_TAG "person"
#elif defined(MODEL_EEG)
// examples/tflite_eegnet_int8: its 20 test trials and TFLite Micro's outputs
// for them. -DVARIANT_SWAPPED picks the model with the electrodes combined
// first.
#  include "reference.hpp"
#  define N_TEST    static_cast<int>(eegnet::kTrials)
#  define N_IN      static_cast<int>(eegnet::kSamples * eegnet::kElectrodes)
#  define N_OUT     static_cast<int>(eegnet::kClasses)
#  define LABELS    eegnet::kLabel
#  define X_I8      eegnet::kInput
namespace eegnet
{
    // The harness's FNV-1a hash of a list of int8 outputs.
    template<std::size_t N>
    constexpr uint32_t outputHash(const int8_t (&outputs)[N])
    {
        uint32_t h = 0x811C9DC5u;
        for (std::size_t i = 0; i < N; ++i)
        {
            h = (h ^ static_cast<uint8_t>(outputs[i])) * 0x01000193u;
        }
        return h;
    }
}
#  if defined(VARIANT_SWAPPED)
#    define TM_HASH   eegnet::outputHash(eegnet::kTflmSwapped)
#    define MODEL_TAG "eeg_swapped"
#  else
#    define TM_HASH   eegnet::outputHash(eegnet::kTflmPublished)
#    define MODEL_TAG "eeg"
#  endif
#else
#  error "define MODEL_MLP, MODEL_KWS, MODEL_MLPERF_KWS, MODEL_MLPERF_IC, MODEL_MLPERF_SWW, MODEL_PERSON or MODEL_EEG"
#endif
