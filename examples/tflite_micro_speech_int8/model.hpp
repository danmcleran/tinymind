/**
* Copyright (c) 2026 Dan McLeran
*
* GENERATED FILE - do not edit by hand. Regenerate via tinymind_import_tflite (model code generation).
*/
#pragma once

#include <cstddef>
#include <cstdint>

#include "qaffine.hpp"
#include "qconv2d.hpp"
#include "qdense.hpp"
#include "qsoftmax_fixedpoint.hpp"
#include "weights.hpp"

#if !TINYMIND_ENABLE_QUANTIZATION
#error "a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1"
#endif

namespace micro_speech {
    // Model interface. input and output are caller-owned int8_t buffers in
    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,
    // aligned to kModelArenaAlignment, overlapping neither of them.
    typedef int8_t ModelActivationType;
    constexpr std::size_t kModelInputSize      = 1960;
    constexpr std::size_t kModelOutputSize     = 4;
    constexpr std::size_t kModelArenaSize      = 4004;
    constexpr std::size_t kModelArenaAlignment = 4;
    constexpr float   kModelInputScale      = 0.10171568393707275f;
    constexpr int32_t kModelInputZeroPoint  = -128;
    constexpr float   kModelOutputScale     = 0.00390625f;
    constexpr int32_t kModelOutputZeroPoint = -128;

    // Memory plan: 2 arena buffers in 4004 bytes (unshared: 4004; busiest layer: 4004).
    //   offset    bytes  live      outputs
    //        0     4000    0-1    dwconv1
    //     4000        4    1-2    fc2
    constexpr std::size_t kModelUnsharedSize   = 4004;
    constexpr std::size_t kModelPeakLiveSize   = 4004;
    constexpr std::size_t kModelLayerCount     = 3;
    constexpr std::size_t kModelBufferCount    = 2;
    constexpr const char* kModelLayerNames[3] = {"dwconv1", "fc2", "softmax3"};
    constexpr std::size_t kModelLayerOutputSize[3] = {4000, 4, 4};
    constexpr float kModelLayerOutputScale[3] = {0.08418698608875275f, 0.09173192083835602f, 0.00390625f};
    constexpr int32_t kModelLayerOutputZeroPoint[3] = {-128, 14, -128};
    constexpr std::size_t kModelInputLastReader = 0; // the last layer that reads the input
    struct ModelBuffer
    {
        std::size_t offset;
        std::size_t size;
        std::size_t first_layer;
        std::size_t last_layer;
        const char* outputs; // the layers whose output lives here, in order
    };
    constexpr ModelBuffer kModelBuffers[2] = {
        {0, 4000, 0, 1, "dwconv1"},
        {4000, 4, 1, 2, "fc2"}
    };

    namespace model_detail {

        // [0] Conv dwconv1 <- input
        constexpr tinymind::Requantizer<int32_t, int8_t> dwconv1_requantizers[8] = {
            {1653229999, 10, -128, -128, 127}, {1516545207, 12, -128, -128, 127}, {2000799311, 10, -128, -128, 127},
            {1159928266, 10, -128, -128, 127}, {1498403863, 10, -128, -128, 127}, {1285645282, 10, -128, -128, 127},
            {2146175029, 10, -128, -128, 127}, {1756589032, 10, -128, -128, 127}
        };
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 49, 40, 1, 10, 8, 2, 2, 8, 4, 5, 3, 3> dwconv1_type;
        constexpr dwconv1_type dwconv1_layer = {kdwconv1_Weights, kdwconv1_Biases, -128, dwconv1_requantizers};
        static_assert(dwconv1_type::OutputSize == 4000, "dwconv1: output size");

        // [1] Dense fc2 <- dwconv1
        typedef tinymind::QDense<int8_t, int8_t, int32_t, int8_t, 4000, 4> fc2_type;
        constexpr fc2_type fc2_layer = {kfc2_Weights, kfc2_Biases, -128, {1932201080, 11, 14, -128, 127}};
        static_assert(fc2_type::OutputLength == 4, "fc2: output size");

        // [2] Softmax softmax3 <- fc2
        typedef tinymind::QSoftmaxFixedPoint1D<1, 4> softmax3_type;
        constexpr softmax3_type softmax3_layer = {1575942400, 23, -248};
    } // namespace model_detail

    // A forward() / step() hook: before(layer) runs before layer `layer` (an
    // index into kModelLayerNames), after(layer, out, size) after it, with its
    // output (size values on the grid kModelLayerOutputScale[layer] /
    // kModelLayerOutputZeroPoint[layer]), valid until a later layer reuses its
    // bytes. Use it to time layers or to trace activations. ModelNoHook does
    // nothing and compiles away.
    struct ModelNoHook
    {
        void before(std::size_t) {}
        void after(std::size_t, const int8_t*, std::size_t) {}
    };

    /**
     * Run the model: input (kModelInputSize int8 values on the input grid)
     * to output (kModelOutputSize values on the output grid). arena
     * holds every intermediate activation; its contents need not be
     * kept between calls. hook (see ModelNoHook) is called around
     * every layer.
     */
    template<typename Hook>
    inline void forward(const int8_t* input, int8_t* output, int8_t* arena, Hook& hook)
    {
        hook.before(0);
        model_detail::dwconv1_layer.forward(input, (arena + 0));
        hook.after(0, (arena + 0), 4000);
        hook.before(1);
        model_detail::fc2_layer.forward((arena + 0), (arena + 4000));
        hook.after(1, (arena + 4000), 4);
        hook.before(2);
        model_detail::softmax3_layer.forward((arena + 4000), output);
        hook.after(2, output, 4);
    }

    inline void forward(const int8_t* input, int8_t* output, int8_t* arena)
    {
        ModelNoHook hook;
        forward(input, output, arena, hook);
    }

    /**
     * Run one layer of forward(): calling it for layer 0, 1, ...,
     * kModelLayerCount - 1 in turn computes what forward() does, so the
     * work can be spread across ticks or between other tasks. arena must
     * be left alone between the calls, and input must stay valid until
     * layer kModelInputLastReader has run. A layer index out of range does
     * nothing.
     */
    inline void forwardLayer(std::size_t layer, const int8_t* input, int8_t* output, int8_t* arena)
    {
        (void)input;
        (void)output;
        (void)arena;
        switch (layer)
        {
        case 0:
        {
            model_detail::dwconv1_layer.forward(input, (arena + 0));
            break;
        }
        case 1:
        {
            model_detail::fc2_layer.forward((arena + 0), (arena + 4000));
            break;
        }
        case 2:
        {
            model_detail::softmax3_layer.forward((arena + 4000), output);
            break;
        }
        default:
            break;
        }
    }
    constexpr std::size_t kModelWeightBytes = 16640;
} // namespace micro_speech
