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
#include "qformat.hpp"
#include "qtrain.hpp"
#include "weights.hpp"

#if !TINYMIND_ENABLE_QUANTIZATION
#error "a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1"
#endif

namespace adapt {
namespace all_bias_head_q {
    // Model interface. input and output are caller-owned int8_t buffers in
    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,
    // aligned to kModelArenaAlignment, overlapping neither of them.
    typedef int8_t ModelActivationType;
    typedef tinymind::QValue<12, 20, true, tinymind::RoundUpPolicy> ModelTrainValue;
    constexpr std::size_t kModelInputSize      = 64;
    constexpr std::size_t kModelOutputSize     = 10;
    constexpr std::size_t kModelArenaSize      = 2048;
    constexpr std::size_t kModelArenaAlignment = 4;
    constexpr float   kModelInputScale      = 0.003921568859368563f;
    constexpr int32_t kModelInputZeroPoint  = -128;
    constexpr float   kModelOutputScale     = 0.32083380222320557f;
    constexpr int32_t kModelOutputZeroPoint = 50;

    // Memory plan: 6 arena buffers in 2048 bytes (unshared: 2048; busiest layer: 2048).
    //   offset    bytes  live      outputs
    //        0      512    0-6    c1_Conv
    //      512      512    1-6    c2_Conv
    //     1024      512    2-6    Add
    //     1536      256    5-6    pw_Conv
    //     1792      128    3-6    MaxPool
    //     1920      128    4-6    dw_Conv
    constexpr std::size_t kModelUnsharedSize   = 2048;
    constexpr std::size_t kModelPeakLiveSize   = 2048;
    constexpr std::size_t kModelLayerCount     = 7;
    constexpr std::size_t kModelBufferCount    = 6;
    constexpr const char* kModelLayerNames[7] = {"c1_Conv", "c2_Conv", "Add", "MaxPool", "dw_Conv", "pw_Conv", "fc_Gemm"};
    constexpr std::size_t kModelLayerOutputSize[7] = {512, 512, 512, 128, 128, 256, 10};
    constexpr float kModelLayerOutputScale[7] = {0.017960580065846443f, 0.05620354413986206f, 0.060621194541454315f, 0.060621194541454315f, 0.07558827102184296f, 0.0674242153763771f, 0.32083380222320557f};
    constexpr int32_t kModelLayerOutputZeroPoint[7] = {-128, -128, -128, -128, -128, -128, 50};
    constexpr std::size_t kModelInputLastReader = 0; // the last layer that reads the input
    struct ModelBuffer
    {
        std::size_t offset;
        std::size_t size;
        std::size_t first_layer;
        std::size_t last_layer;
        const char* outputs; // the layers whose output lives here, in order
    };
    constexpr ModelBuffer kModelBuffers[6] = {
        {0, 512, 0, 6, "c1_Conv"},
        {512, 512, 1, 6, "c2_Conv"},
        {1024, 512, 2, 6, "Add"},
        {1536, 256, 5, 6, "pw_Conv"},
        {1792, 128, 3, 6, "MaxPool"},
        {1920, 128, 4, 6, "dw_Conv"}
    };

    namespace model_detail {

        // [0] Conv c1_Conv <- input
        constexpr tinymind::Requantizer<int32_t, int8_t> c1_Conv_requantizers[8] = {
            {1223013959, 9, -128, -128, 127}, {1523593256, 10, -128, -128, 127}, {1077312074, 9, -128, -128, 127},
            {1689086850, 9, -128, -128, 127}, {1797262620, 9, -128, -128, 127}, {1221314614, 9, -128, -128, 127},
            {1397797218, 9, -128, -128, 127}, {1635708787, 9, -128, -128, 127}
        };
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 8, 8, 1, 3, 3, 1, 1, 8, 1, 1, 1, 1> c1_Conv_type;
        static_assert(c1_Conv_type::OutputSize == 512, "c1_Conv: output size");

        // [1] Conv c2_Conv <- c1_Conv
        constexpr tinymind::Requantizer<int32_t, int8_t> c2_Conv_requantizers[8] = {
            {1115667282, 8, -128, -128, 127}, {1084604887, 10, -128, -128, 127}, {1312256952, 8, -128, -128, 127},
            {1499176406, 11, -128, -128, 127}, {1852578656, 11, -128, -128, 127}, {1575148535, 11, -128, -128, 127},
            {1953813635, 9, -128, -128, 127}, {1877412341, 9, -128, -128, 127}
        };
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 8, 8, 8, 3, 3, 1, 1, 8, 1, 1, 1, 1> c2_Conv_type;
        static_assert(c2_Conv_type::OutputSize == 512, "c2_Conv: output size");

        // [2] Add Add <- c1_Conv, c2_Conv
        typedef tinymind::QAdd<int8_t, int8_t, int8_t, 512> Add_type;
        constexpr Add_type Add_layer = {-128, -128, 20, 1372513161, 2, 1073741824, 0, {1990989998, 19, -128, -128, 127}};

        // [3] MaxPool MaxPool <- Add
        typedef tinymind::QMaxPool2D<int8_t, 8, 8, 8, 2, 2, 2, 2> MaxPool_type;
        constexpr MaxPool_type MaxPool_layer = {};
        static_assert(MaxPool_type::OutputSize == 128, "MaxPool: output size");

        // [4] DepthwiseConv dw_Conv <- MaxPool
        constexpr tinymind::Requantizer<int32_t, int8_t> dw_Conv_requantizers[8] = {
            {1313265133, 7, -128, -128, 127}, {1966709800, 9, -128, -128, 127}, {2132588349, 8, -128, -128, 127},
            {1373839068, 7, -128, -128, 127}, {1226852937, 7, -128, -128, 127}, {1769861063, 9, -128, -128, 127},
            {2032657621, 8, -128, -128, 127}, {1201689121, 7, -128, -128, 127}
        };
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 4, 4, 8, 3, 3, 1, 1, 1, 1, 1, 1> dw_Conv_type;
        static_assert(dw_Conv_type::OutputSize == 128, "dw_Conv: output size");

        // [5] Conv pw_Conv <- dw_Conv
        constexpr tinymind::Requantizer<int32_t, int8_t> pw_Conv_requantizers[16] = {
            {1110908696, 6, -128, -128, 127}, {1797043519, 7, -128, -128, 127}, {1573853700, 6, -128, -128, 127},
            {1780047226, 7, -128, -128, 127}, {1097553974, 8, -128, -128, 127}, {2009775858, 7, -128, -128, 127},
            {1463569653, 7, -128, -128, 127}, {1387065814, 7, -128, -128, 127}, {1205505734, 6, -128, -128, 127},
            {1940666946, 7, -128, -128, 127}, {1077167233, 6, -128, -128, 127}, {1317541903, 6, -128, -128, 127},
            {1805791928, 7, -128, -128, 127}, {1921967464, 7, -128, -128, 127}, {1713489867, 7, -128, -128, 127},
            {1461158728, 7, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 4, 4, 8, 16> pw_Conv_type;
        static_assert(pw_Conv_type::OutputSize == 256, "pw_Conv: output size");

        // [6] Dense fc_Gemm <- pw_Conv
        constexpr tinymind::Requantizer<int32_t, int8_t> fc_Gemm_requantizers[10] = {
            {1438750700, 9, 50, -128, 127}, {1438107800, 9, 50, -128, 127}, {1612792698, 9, 50, -128, 127},
            {1551283652, 9, 50, -128, 127}, {1279732126, 8, 50, -128, 127}, {1685203612, 9, 50, -128, 127},
            {1417806567, 9, 50, -128, 127}, {1080739892, 8, 50, -128, 127}, {1555304819, 9, 50, -128, 127},
            {2086414848, 9, 50, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 256, 10> fc_Gemm_type;
        static_assert(fc_Gemm_type::OutputSize == 10, "fc_Gemm: output size");

        // Scales for backward().
        constexpr ModelTrainValue c1_Conv_train_weight_scales[8] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(5342)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(3327)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(4705)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7378)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7850)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(5334)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6105)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7144))};
        constexpr ModelTrainValue c1_Conv_train_inverse_weight_scales[8] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(205829592)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(330445757)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(233667170)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(149034648)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(140064374)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(206115984)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(180092263)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(153898093))};
        constexpr tinymind::QTrainScales<ModelTrainValue> c1_Conv_train_scales = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(4112)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(267386864)), c1_Conv_train_weight_scales, c1_Conv_train_inverse_weight_scales};
        constexpr ModelTrainValue c2_Conv_train_weight_scales[8] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6659)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(1618)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7832)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(1119)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(1382)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(1175)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(5831)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(5603))};
        constexpr ModelTrainValue c2_Conv_train_inverse_weight_scales[8] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(165116967)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(679383249)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(140380737)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(983022931)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(795499171)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(935610040)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(188570286)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(196244154))};
        constexpr tinymind::QTrainScales<ModelTrainValue> c2_Conv_train_scales = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(18833)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(58382079)), c2_Conv_train_weight_scales, c2_Conv_train_inverse_weight_scales};
        constexpr ModelTrainValue dw_Conv_train_weight_scales[8] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6247)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(2339)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(5072)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6535)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(5836)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(2105)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(4834)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(5716))};
        constexpr ModelTrainValue dw_Conv_train_inverse_weight_scales[8] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(176018134)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(470142526)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(216786778)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(168257319)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(188415800)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(522433050)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(227444579)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(192361297))};
        constexpr tinymind::QTrainScales<ModelTrainValue> dw_Conv_train_scales = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(63566)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(17297185)), dw_Conv_train_weight_scales, dw_Conv_train_inverse_weight_scales};
        constexpr ModelTrainValue pw_Conv_train_weight_scales[16] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7560)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6115)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(10711)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6057)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(1867)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6839)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(4980)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(4720)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(8204)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6603)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7331)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(8966)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6145)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6540)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(5830)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(4972))};
        constexpr ModelTrainValue pw_Conv_train_inverse_weight_scales[16] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(145435322)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(179812411)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(102655897)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(181529301)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(588819749)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(160779485)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(220782610)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(232959911)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(134022891)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(166504989)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(149990975)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(122626357)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(178941285)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(168124973)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(188580472)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(221146903))};
        constexpr tinymind::QTrainScales<ModelTrainValue> pw_Conv_train_scales = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(79260)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(13872205)), pw_Conv_train_weight_scales, pw_Conv_train_inverse_weight_scales};
        constexpr ModelTrainValue fc_Gemm_train_weight_scales[10] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6529)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6526)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7319)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7040)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(11615)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7647)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(6434)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(9809)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(7058)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(9468))};
        constexpr ModelTrainValue fc_Gemm_train_inverse_weight_scales[10] = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(168403059)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(168478342)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(150230106)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(156186793)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(94664349)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(143774922)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(170890743)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(112094511)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(155782979)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(116127442))};
        constexpr tinymind::QTrainScales<ModelTrainValue> fc_Gemm_train_scales = {ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(70699)), ModelTrainValue(static_cast<ModelTrainValue::FullWidthFieldType>(15551920)), fc_Gemm_train_weight_scales, fc_Gemm_train_inverse_weight_scales};
    } // namespace model_detail


    // Training (cpp/qtrain.hpp). The trained parameters live in a ModelTrainable in
    // RAM, which forward() reads; initTrainable() fills it with the shipped values.
    // After forward(), backward() takes the deltas (-dL/dz, in real units) of the
    // logits, the output of layer kModelLogitLayer, in the first kModelLogitSize
    // elements of deltas (kModelDeltaSize elements of caller-owned scratch), and
    // takes one SGD step on every trained parameter. The arena and the input
    // must be left as forward() left them.
    constexpr std::size_t kModelTrainFirstLayer = 0;
    constexpr std::size_t kModelLogitLayer      = 6;
    constexpr std::size_t kModelLogitSize       = 10;
    constexpr std::size_t kModelDeltaSize       = 1536;

    struct ModelTrainable
    {
        int32_t c1_Conv_biases[8];
        int32_t c2_Conv_biases[8];
        int32_t dw_Conv_biases[8];
        int32_t pw_Conv_biases[16];
        int32_t fc_Gemm_biases[10];
        int8_t fc_Gemm_weights[2560];
    };

    inline void initTrainable(ModelTrainable& params)
    {
        for (std::size_t c = 0; c < 8; ++c)
        {
            params.c1_Conv_biases[c] = kc1_Conv_Biases[c];
        }
        for (std::size_t c = 0; c < 8; ++c)
        {
            params.c2_Conv_biases[c] = kc2_Conv_Biases[c];
        }
        for (std::size_t c = 0; c < 8; ++c)
        {
            params.dw_Conv_biases[c] = kdw_Conv_Biases[c];
        }
        for (std::size_t c = 0; c < 16; ++c)
        {
            params.pw_Conv_biases[c] = kpw_Conv_Biases[c];
        }
        for (std::size_t c = 0; c < 10; ++c)
        {
            params.fc_Gemm_biases[c] = kfc_Gemm_Biases[c];
        }
        for (std::size_t w = 0; w < 2560; ++w)
        {
            params.fc_Gemm_weights[w] = kfc_Gemm_Weights[w];
        }
    }

    constexpr std::size_t kModelTrainableBytes = 2760;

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
    inline void forward(const ModelTrainable& params, const int8_t* input, int8_t* output, int8_t* arena, Hook& hook)
    {
        hook.before(0);
        {
            const model_detail::c1_Conv_type c1_Conv_layer = {kc1_Conv_Weights, params.c1_Conv_biases, -128, model_detail::c1_Conv_requantizers};
            c1_Conv_layer.forward(input, (arena + 0));
        }
        hook.after(0, (arena + 0), 512);
        hook.before(1);
        {
            const model_detail::c2_Conv_type c2_Conv_layer = {kc2_Conv_Weights, params.c2_Conv_biases, -128, model_detail::c2_Conv_requantizers};
            c2_Conv_layer.forward((arena + 0), (arena + 512));
        }
        hook.after(1, (arena + 512), 512);
        hook.before(2);
        model_detail::Add_layer.forward((arena + 0), (arena + 512), (arena + 1024));
        hook.after(2, (arena + 1024), 512);
        hook.before(3);
        model_detail::MaxPool_layer.forward((arena + 1024), (arena + 1792));
        hook.after(3, (arena + 1792), 128);
        hook.before(4);
        {
            const model_detail::dw_Conv_type dw_Conv_layer = {kdw_Conv_Weights, params.dw_Conv_biases, -128, model_detail::dw_Conv_requantizers};
            dw_Conv_layer.forward((arena + 1792), (arena + 1920));
        }
        hook.after(4, (arena + 1920), 128);
        hook.before(5);
        {
            const model_detail::pw_Conv_type pw_Conv_layer = {kpw_Conv_Weights, params.pw_Conv_biases, -128, model_detail::pw_Conv_requantizers};
            pw_Conv_layer.forward((arena + 1920), (arena + 1536));
        }
        hook.after(5, (arena + 1536), 256);
        hook.before(6);
        {
            const model_detail::fc_Gemm_type fc_Gemm_layer = {params.fc_Gemm_weights, params.fc_Gemm_biases, -128, model_detail::fc_Gemm_requantizers};
            fc_Gemm_layer.forward((arena + 1536), output);
        }
        hook.after(6, output, 10);
    }

    inline void forward(const ModelTrainable& params, const int8_t* input, int8_t* output, int8_t* arena)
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
    inline void forwardLayer(std::size_t layer, const ModelTrainable& params, const int8_t* input, int8_t* output, int8_t* arena)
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
                const model_detail::c1_Conv_type c1_Conv_layer = {kc1_Conv_Weights, params.c1_Conv_biases, -128, model_detail::c1_Conv_requantizers};
                c1_Conv_layer.forward(input, (arena + 0));
            }
            break;
        }
        case 1:
        {
            {
                const model_detail::c2_Conv_type c2_Conv_layer = {kc2_Conv_Weights, params.c2_Conv_biases, -128, model_detail::c2_Conv_requantizers};
                c2_Conv_layer.forward((arena + 0), (arena + 512));
            }
            break;
        }
        case 2:
        {
            model_detail::Add_layer.forward((arena + 0), (arena + 512), (arena + 1024));
            break;
        }
        case 3:
        {
            model_detail::MaxPool_layer.forward((arena + 1024), (arena + 1792));
            break;
        }
        case 4:
        {
            {
                const model_detail::dw_Conv_type dw_Conv_layer = {kdw_Conv_Weights, params.dw_Conv_biases, -128, model_detail::dw_Conv_requantizers};
                dw_Conv_layer.forward((arena + 1792), (arena + 1920));
            }
            break;
        }
        case 5:
        {
            {
                const model_detail::pw_Conv_type pw_Conv_layer = {kpw_Conv_Weights, params.pw_Conv_biases, -128, model_detail::pw_Conv_requantizers};
                pw_Conv_layer.forward((arena + 1920), (arena + 1536));
            }
            break;
        }
        case 6:
        {
            {
                const model_detail::fc_Gemm_type fc_Gemm_layer = {params.fc_Gemm_weights, params.fc_Gemm_biases, -128, model_detail::fc_Gemm_requantizers};
                fc_Gemm_layer.forward((arena + 1536), output);
            }
            break;
        }
        default:
            break;
        }
    }

    /**
     * One SGD step on every trained parameter, from deltas[0, kModelLogitSize): the
     * logits' deltas, -dL/dz in real units (crossEntropyDeltas() writes them for a
     * softmax model). Run it after forward() with the same params, input, output and
     * arena, left as forward() left them. deltas is kModelDeltaSize elements of
     * scratch and is overwritten.
     */
    inline void backward(ModelTrainable& params, const int8_t* input, const int8_t* output, int8_t* arena,
                         ModelTrainValue* deltas, const ModelTrainValue learningRate)
    {
        (void)params;
        (void)input;
        (void)output;
        (void)arena;
        (void)learningRate;
        // [6] Dense fc_Gemm <- pw_Conv
        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>(output, -128, 127, 10, deltas);
        tinymind::QBackward<model_detail::fc_Gemm_type, ModelTrainValue>::inputDeltas(params.fc_Gemm_weights, model_detail::fc_Gemm_train_scales, deltas, (deltas + 10), false);
        tinymind::QBackward<model_detail::fc_Gemm_type, ModelTrainValue>::updateBiases(params.fc_Gemm_biases, model_detail::fc_Gemm_train_scales, deltas, learningRate);
        tinymind::QBackward<model_detail::fc_Gemm_type, ModelTrainValue>::updateWeights(params.fc_Gemm_weights, (arena + 1536), -128, model_detail::fc_Gemm_train_scales, deltas, learningRate, nullptr, 0);
        // [5] Conv pw_Conv <- dw_Conv
        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>((arena + 1536), -128, 127, 256, (deltas + 10));
        tinymind::QBackward<model_detail::pw_Conv_type, ModelTrainValue>::inputDeltas(kpw_Conv_Weights, model_detail::pw_Conv_train_scales, (deltas + 10), (deltas + 266), false);
        tinymind::QBackward<model_detail::pw_Conv_type, ModelTrainValue>::updateBiases(params.pw_Conv_biases, model_detail::pw_Conv_train_scales, (deltas + 10), learningRate);
        // [4] DepthwiseConv dw_Conv <- MaxPool
        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>((arena + 1920), -128, 127, 128, (deltas + 266));
        tinymind::QBackward<model_detail::dw_Conv_type, ModelTrainValue>::inputDeltas(kdw_Conv_Weights, model_detail::dw_Conv_train_scales, (deltas + 266), deltas, false);
        tinymind::QBackward<model_detail::dw_Conv_type, ModelTrainValue>::updateBiases(params.dw_Conv_biases, model_detail::dw_Conv_train_scales, (deltas + 266), learningRate);
        // [3] MaxPool MaxPool <- Add
        tinymind::QMaxPoolBackward<ModelTrainValue, 8, 8, 8, 2, 2, 2, 2, 0, 0, 0, 0>::inputDeltas((arena + 1024), (arena + 1792), deltas, (deltas + 1024), false);
        // [2] Add Add <- c1_Conv, c2_Conv
        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>((arena + 1024), -128, 127, 512, (deltas + 1024));
        for (std::size_t k = 0; k < 512; ++k)
        {
            deltas[k] = (deltas + 1024)[k];
        }
        for (std::size_t k = 0; k < 512; ++k)
        {
            (deltas + 512)[k] = (deltas + 1024)[k];
        }
        // [1] Conv c2_Conv <- c1_Conv
        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>((arena + 512), -128, 127, 512, (deltas + 512));
        tinymind::QBackward<model_detail::c2_Conv_type, ModelTrainValue>::inputDeltas(kc2_Conv_Weights, model_detail::c2_Conv_train_scales, (deltas + 512), deltas, true);
        tinymind::QBackward<model_detail::c2_Conv_type, ModelTrainValue>::updateBiases(params.c2_Conv_biases, model_detail::c2_Conv_train_scales, (deltas + 512), learningRate);
        // [0] Conv c1_Conv <- input
        tinymind::qMaskClampedDeltas<int8_t, ModelTrainValue>((arena + 0), -128, 127, 512, deltas);
        tinymind::QBackward<model_detail::c1_Conv_type, ModelTrainValue>::updateBiases(params.c1_Conv_biases, model_detail::c1_Conv_train_scales, deltas, learningRate);
    }
    constexpr std::size_t kModelWeightBytes = 3408;
} // namespace all_bias_head_q
} // namespace adapt
