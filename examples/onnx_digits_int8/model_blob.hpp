/**
* Copyright (c) 2026 Dan McLeran
*
* GENERATED FILE - do not edit by hand. Regenerate via tinymind_import_onnx (model code generation).
*/
#pragma once

#include <cstddef>
#include <cstdint>

#include "qaffine.hpp"
#include "qconv2d.hpp"
#include "qdense.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpool2d.hpp"
#include "qadd.hpp"
#include "qpointwiseconv2d.hpp"
#include "qweightblob.hpp"

#if !TINYMIND_ENABLE_QUANTIZATION
#error "a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1"
#endif

namespace digits {
namespace blob {
    // Model interface. input and output are caller-owned int8_t buffers in
    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,
    // aligned to kModelArenaAlignment, overlapping neither of them.
    typedef int8_t ModelActivationType;
    constexpr std::size_t kModelInputSize      = 64;
    constexpr std::size_t kModelOutputSize     = 10;
    constexpr std::size_t kModelArenaSize      = 1024;
    constexpr std::size_t kModelArenaAlignment = 4;
    // The input and output grids are the bound blob's: ModelParams::input_scale,
    // input_zero_point, output_scale and output_zero_point.

    // Memory plan: 5 arena buffers in 1024 bytes (unshared: 2048; busiest layer: 1024).
    //   offset    bytes  live      outputs
    //        0      512    0-3    c1_Conv, Add
    //        0      256    5-6    pw_Conv
    //      256      128    4-5    dw_Conv
    //      512      512    1-2    c2_Conv
    //      512      128    3-4    MaxPool
    constexpr std::size_t kModelUnsharedSize   = 2048;
    constexpr std::size_t kModelPeakLiveSize   = 1024;
    constexpr std::size_t kModelLayerCount     = 7;
    constexpr std::size_t kModelBufferCount    = 5;
    constexpr const char* kModelLayerNames[7] = {"c1_Conv", "c2_Conv", "Add", "MaxPool", "dw_Conv", "pw_Conv", "fc_Gemm"};
    constexpr std::size_t kModelLayerOutputSize[7] = {512, 512, 512, 128, 128, 256, 10};
    constexpr std::size_t kModelInputLastReader = 0; // the last layer that reads the input
    struct ModelBuffer
    {
        std::size_t offset;
        std::size_t size;
        std::size_t first_layer;
        std::size_t last_layer;
        const char* outputs; // the layers whose output lives here, in order
    };
    constexpr ModelBuffer kModelBuffers[5] = {
        {0, 512, 0, 3, "c1_Conv + Add"},
        {0, 256, 5, 6, "pw_Conv"},
        {256, 128, 4, 5, "dw_Conv"},
        {512, 512, 1, 2, "c2_Conv"},
        {512, 128, 3, 4, "MaxPool"}
    };

    namespace model_detail {

        // [0] Conv c1_Conv <- input
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 8, 8, 1, 3, 3, 1, 1, 8, 1, 1, 1, 1> c1_Conv_type;
        static_assert(c1_Conv_type::OutputSize == 512, "c1_Conv: output size");

        // [1] Conv c2_Conv <- c1_Conv
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 8, 8, 8, 3, 3, 1, 1, 8, 1, 1, 1, 1> c2_Conv_type;
        static_assert(c2_Conv_type::OutputSize == 512, "c2_Conv: output size");

        // [2] Add Add <- c1_Conv, c2_Conv
        typedef tinymind::QAdd<int8_t, int8_t, int8_t, 512> Add_type;

        // [3] MaxPool MaxPool <- Add
        typedef tinymind::QMaxPool2D<int8_t, 8, 8, 8, 2, 2, 2, 2> MaxPool_type;
        static_assert(MaxPool_type::OutputSize == 128, "MaxPool: output size");

        // [4] DepthwiseConv dw_Conv <- MaxPool
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 4, 4, 8, 3, 3, 1, 1, 1, 1, 1, 1> dw_Conv_type;
        static_assert(dw_Conv_type::OutputSize == 128, "dw_Conv: output size");

        // [5] Conv pw_Conv <- dw_Conv
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 4, 4, 8, 16> pw_Conv_type;
        static_assert(pw_Conv_type::OutputSize == 256, "pw_Conv: output size");

        // [6] Dense fc_Gemm <- pw_Conv
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 256, 10> fc_Gemm_type;
        static_assert(fc_Gemm_type::OutputSize == 10, "fc_Gemm: output size");
    } // namespace model_detail

    /**
     * Every trained value of the model, filled by bindWeights() from a weight
     * blob: the int8 and uint8 arrays point into the blob, which must stay
     * where it is for as long as these params are used; the rest are copies.
     */
    struct ModelParams
    {
        float input_scale;
        int32_t input_zero_point;
        float output_scale;
        int32_t output_zero_point;
        const int8_t* c1_Conv_weights;
        int32_t c1_Conv_biases[8];
        int8_t c1_Conv_input_zp;
        tinymind::Requantizer<int32_t, int8_t> c1_Conv_requantizers[8];
        const int8_t* c2_Conv_weights;
        int32_t c2_Conv_biases[8];
        int8_t c2_Conv_input_zp;
        tinymind::Requantizer<int32_t, int8_t> c2_Conv_requantizers[8];
        int8_t Add_a_zp;
        int8_t Add_b_zp;
        int32_t Add_left_shift;
        int32_t Add_a_multiplier;
        int32_t Add_a_shift;
        int32_t Add_b_multiplier;
        int32_t Add_b_shift;
        tinymind::Requantizer<int32_t, int8_t> Add_requantizer;
        const int8_t* dw_Conv_weights;
        int32_t dw_Conv_biases[8];
        int8_t dw_Conv_input_zp;
        tinymind::Requantizer<int32_t, int8_t> dw_Conv_requantizers[8];
        const int8_t* pw_Conv_weights;
        int32_t pw_Conv_biases[16];
        int8_t pw_Conv_input_zp;
        tinymind::Requantizer<int32_t, int8_t> pw_Conv_requantizers[16];
        const int8_t* fc_Gemm_weights;
        int32_t fc_Gemm_biases[10];
        int8_t fc_Gemm_input_zp;
        tinymind::Requantizer<int32_t, int8_t> fc_Gemm_requantizers[10];
    };

    constexpr uint32_t kModelLayoutHash = 0x85AF943Du;
    constexpr uint32_t kModelBlobPayloadSize = 4284;
    constexpr std::size_t kModelBlobSize = tinymind::kWeightBlobHeaderSize + 4284;

    /**
     * Check a weight blob (size bytes at blob) and fill params from it. Anything
     * but WeightBlobStatus::Ok leaves params unusable: keep the previous params
     * (a second ModelParams) to fall back to. header, when not nullptr, receives
     * the blob's model version and CRC.
     */
    inline tinymind::WeightBlobStatus bindWeights(const uint8_t* blob, std::size_t size, ModelParams& params,
                                                  tinymind::WeightBlobHeader* header = nullptr)
    {
        const tinymind::WeightBlobStatus status =
            tinymind::checkWeightBlob(blob, size, kModelLayoutHash, kModelBlobPayloadSize, header);
        if (status != tinymind::WeightBlobStatus::Ok)
        {
            return status;
        }
        const uint8_t* const payload = blob + tinymind::kWeightBlobHeaderSize;
        bool ok = true;
        tinymind::weight_blob::readFloat(payload + 0, params.input_scale);
        ok = tinymind::weight_blob::readInt32(payload + 4, -128, 127, params.input_zero_point) && ok;
        tinymind::weight_blob::readFloat(payload + 8, params.output_scale);
        ok = tinymind::weight_blob::readInt32(payload + 12, -128, 127, params.output_zero_point) && ok;
        params.c1_Conv_weights = reinterpret_cast<const int8_t*>(payload + 16);
        tinymind::weight_blob::readInt32s(payload + 88, 8, params.c1_Conv_biases);
        ok = tinymind::weight_blob::readInt8(payload + 120, params.c1_Conv_input_zp) && ok;
        ok = tinymind::weight_blob::readRequantizers(payload + 124, 8, params.c1_Conv_requantizers) && ok;
        params.c2_Conv_weights = reinterpret_cast<const int8_t*>(payload + 220);
        tinymind::weight_blob::readInt32s(payload + 796, 8, params.c2_Conv_biases);
        ok = tinymind::weight_blob::readInt8(payload + 828, params.c2_Conv_input_zp) && ok;
        ok = tinymind::weight_blob::readRequantizers(payload + 832, 8, params.c2_Conv_requantizers) && ok;
        ok = tinymind::weight_blob::readInt8(payload + 928, params.Add_a_zp) && ok;
        ok = tinymind::weight_blob::readInt8(payload + 932, params.Add_b_zp) && ok;
        ok = tinymind::weight_blob::readInt32(payload + 936, 0, 22, params.Add_left_shift) && ok;
        ok = tinymind::weight_blob::readInt32(payload + 940, 0, INT32_MAX, params.Add_a_multiplier) && ok;
        ok = tinymind::weight_blob::readInt32(payload + 944, -31, 31, params.Add_a_shift) && ok;
        ok = tinymind::weight_blob::readInt32(payload + 948, 0, INT32_MAX, params.Add_b_multiplier) && ok;
        ok = tinymind::weight_blob::readInt32(payload + 952, -31, 31, params.Add_b_shift) && ok;
        ok = tinymind::weight_blob::readRequantizer(payload + 956, params.Add_requantizer) && ok;
        params.dw_Conv_weights = reinterpret_cast<const int8_t*>(payload + 968);
        tinymind::weight_blob::readInt32s(payload + 1040, 8, params.dw_Conv_biases);
        ok = tinymind::weight_blob::readInt8(payload + 1072, params.dw_Conv_input_zp) && ok;
        ok = tinymind::weight_blob::readRequantizers(payload + 1076, 8, params.dw_Conv_requantizers) && ok;
        params.pw_Conv_weights = reinterpret_cast<const int8_t*>(payload + 1172);
        tinymind::weight_blob::readInt32s(payload + 1300, 16, params.pw_Conv_biases);
        ok = tinymind::weight_blob::readInt8(payload + 1364, params.pw_Conv_input_zp) && ok;
        ok = tinymind::weight_blob::readRequantizers(payload + 1368, 16, params.pw_Conv_requantizers) && ok;
        params.fc_Gemm_weights = reinterpret_cast<const int8_t*>(payload + 1560);
        tinymind::weight_blob::readInt32s(payload + 4120, 10, params.fc_Gemm_biases);
        ok = tinymind::weight_blob::readInt8(payload + 4160, params.fc_Gemm_input_zp) && ok;
        ok = tinymind::weight_blob::readRequantizers(payload + 4164, 10, params.fc_Gemm_requantizers) && ok;
        return ok ? tinymind::WeightBlobStatus::Ok : tinymind::WeightBlobStatus::ParameterOutOfRange;
    }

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
    inline void forward(const ModelParams& params, const int8_t* input, int8_t* output, int8_t* arena, Hook& hook)
    {
        hook.before(0);
        {
            const model_detail::c1_Conv_type layer = {params.c1_Conv_weights, params.c1_Conv_biases, params.c1_Conv_input_zp, params.c1_Conv_requantizers};
            layer.forward(input, (arena + 0));
        }
        hook.after(0, (arena + 0), 512);
        hook.before(1);
        {
            const model_detail::c2_Conv_type layer = {params.c2_Conv_weights, params.c2_Conv_biases, params.c2_Conv_input_zp, params.c2_Conv_requantizers};
            layer.forward((arena + 0), (arena + 512));
        }
        hook.after(1, (arena + 512), 512);
        hook.before(2);
        {
            const model_detail::Add_type layer = {params.Add_a_zp, params.Add_b_zp, params.Add_left_shift, params.Add_a_multiplier, params.Add_a_shift, params.Add_b_multiplier, params.Add_b_shift, params.Add_requantizer};
            layer.forward((arena + 0), (arena + 512), (arena + 0));
        }
        hook.after(2, (arena + 0), 512);
        hook.before(3);
        {
            const model_detail::MaxPool_type layer = {};
            layer.forward((arena + 0), (arena + 512));
        }
        hook.after(3, (arena + 512), 128);
        hook.before(4);
        {
            const model_detail::dw_Conv_type layer = {params.dw_Conv_weights, params.dw_Conv_biases, params.dw_Conv_input_zp, params.dw_Conv_requantizers};
            layer.forward((arena + 512), (arena + 256));
        }
        hook.after(4, (arena + 256), 128);
        hook.before(5);
        {
            const model_detail::pw_Conv_type layer = {params.pw_Conv_weights, params.pw_Conv_biases, params.pw_Conv_input_zp, params.pw_Conv_requantizers};
            layer.forward((arena + 256), (arena + 0));
        }
        hook.after(5, (arena + 0), 256);
        hook.before(6);
        {
            const model_detail::fc_Gemm_type layer = {params.fc_Gemm_weights, params.fc_Gemm_biases, params.fc_Gemm_input_zp, params.fc_Gemm_requantizers};
            layer.forward((arena + 0), output);
        }
        hook.after(6, output, 10);
    }

    inline void forward(const ModelParams& params, const int8_t* input, int8_t* output, int8_t* arena)
    {
        ModelNoHook hook;
        forward(params, input, output, arena, hook);
    }

    /**
     * Run one layer of forward(): calling it for layer 0, 1, ...,
     * kModelLayerCount - 1 in turn computes what forward() does, so the
     * work can be spread across ticks or between other tasks. arena must
     * be left alone between the calls, and input must stay valid until
     * layer kModelInputLastReader has run. A layer index out of range does
     * nothing.
     */
    inline void forwardLayer(std::size_t layer, const ModelParams& params, const int8_t* input, int8_t* output, int8_t* arena)
    {
        (void)input;
        (void)output;
        (void)arena;
        (void)params;
        switch (layer)
        {
        case 0:
        {
            {
                const model_detail::c1_Conv_type layer = {params.c1_Conv_weights, params.c1_Conv_biases, params.c1_Conv_input_zp, params.c1_Conv_requantizers};
                layer.forward(input, (arena + 0));
            }
            break;
        }
        case 1:
        {
            {
                const model_detail::c2_Conv_type layer = {params.c2_Conv_weights, params.c2_Conv_biases, params.c2_Conv_input_zp, params.c2_Conv_requantizers};
                layer.forward((arena + 0), (arena + 512));
            }
            break;
        }
        case 2:
        {
            {
                const model_detail::Add_type layer = {params.Add_a_zp, params.Add_b_zp, params.Add_left_shift, params.Add_a_multiplier, params.Add_a_shift, params.Add_b_multiplier, params.Add_b_shift, params.Add_requantizer};
                layer.forward((arena + 0), (arena + 512), (arena + 0));
            }
            break;
        }
        case 3:
        {
            {
                const model_detail::MaxPool_type layer = {};
                layer.forward((arena + 0), (arena + 512));
            }
            break;
        }
        case 4:
        {
            {
                const model_detail::dw_Conv_type layer = {params.dw_Conv_weights, params.dw_Conv_biases, params.dw_Conv_input_zp, params.dw_Conv_requantizers};
                layer.forward((arena + 512), (arena + 256));
            }
            break;
        }
        case 5:
        {
            {
                const model_detail::pw_Conv_type layer = {params.pw_Conv_weights, params.pw_Conv_biases, params.pw_Conv_input_zp, params.pw_Conv_requantizers};
                layer.forward((arena + 256), (arena + 0));
            }
            break;
        }
        case 6:
        {
            {
                const model_detail::fc_Gemm_type layer = {params.fc_Gemm_weights, params.fc_Gemm_biases, params.fc_Gemm_input_zp, params.fc_Gemm_requantizers};
                layer.forward((arena + 0), output);
            }
            break;
        }
        default:
            break;
        }
    }
    constexpr std::size_t kModelWeightBytes = 3408;
} // namespace blob
} // namespace digits
