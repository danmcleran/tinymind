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
#include "qdepthwiseconv2d.hpp"
#include "qpool2d.hpp"
#include "qsoftmax_fixedpoint.hpp"
#include "qactivations.hpp"
#include "qpointwiseconv2d.hpp"
#include "swapped_weights.hpp"

#if !TINYMIND_ENABLE_QUANTIZATION
#error "a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1"
#endif

namespace eegnet_swapped {
    // Model interface. input and output are caller-owned int8_t buffers in
    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,
    // aligned to kModelArenaAlignment, overlapping neither of them.
    typedef int8_t ModelActivationType;
    constexpr std::size_t kModelInputSize      = 4066;
    constexpr std::size_t kModelOutputSize     = 4;
    constexpr std::size_t kModelArenaSize      = 3424;
    constexpr std::size_t kModelArenaAlignment = 4;
    constexpr float   kModelInputScale      = 0.03921568766236305f;
    constexpr int32_t kModelInputZeroPoint  = -1;
    constexpr float   kModelOutputScale     = 0.00390625f;
    constexpr int32_t kModelOutputZeroPoint = -128;

    // Memory plan: 7 arena buffers in 3424 bytes (unshared: 7444; busiest layer: 3424).
    //   offset    bytes  live      outputs
    //        0     1712    0-1    conv0
    //        0      560    3-4    avgpool5
    //        0      560    5-7    conv7, elu9
    //        0        4    8-9    fc16
    //      560      560    4-5    dwconv6
    //      560       64    7-8    avgpool11
    //     1712     1712    1-3    dwconv1, elu3
    constexpr std::size_t kModelUnsharedSize   = 7444;
    constexpr std::size_t kModelPeakLiveSize   = 3424;
    constexpr std::size_t kModelLayerCount     = 10;
    constexpr std::size_t kModelBufferCount    = 7;
    constexpr const char* kModelLayerNames[10] = {"conv0", "dwconv1", "elu3", "avgpool5", "dwconv6", "conv7", "elu9", "avgpool11", "fc16", "softmax17"};
    constexpr std::size_t kModelLayerOutputSize[10] = {1712, 1712, 1712, 560, 560, 560, 560, 64, 4, 4};
    constexpr float kModelLayerOutputScale[10] = {0.0776735469698906f, 0.43069449067115784f, 0.15548498928546906f, 0.15548498928546906f, 1.0867034196853638f, 0.5622137784957886f, 0.22985516488552094f, 0.22985516488552094f, 0.06730647385120392f, 0.00390625f};
    constexpr int32_t kModelLayerOutputZeroPoint[10] = {6, 37, -122, -122, -3, 25, -124, -124, 11, -128};
    constexpr std::size_t kModelInputLastReader = 0; // the last layer that reads the input
    struct ModelBuffer
    {
        std::size_t offset;
        std::size_t size;
        std::size_t first_layer;
        std::size_t last_layer;
        const char* outputs; // the layers whose output lives here, in order
    };
    constexpr ModelBuffer kModelBuffers[7] = {
        {0, 1712, 0, 1, "conv0"},
        {0, 560, 3, 4, "avgpool5"},
        {0, 560, 5, 7, "conv7 + elu9"},
        {0, 4, 8, 9, "fc16"},
        {560, 560, 4, 5, "dwconv6"},
        {560, 64, 7, 8, "avgpool11"},
        {1712, 1712, 1, 3, "dwconv1 + elu3"}
    };

    namespace model_detail {

        // [0] Conv conv0 <- input
        constexpr tinymind::Requantizer<int32_t, int8_t> conv0_requantizers[16] = {
            {1473653038, 9, 6, -128, 127}, {1113227131, 8, 6, -128, 127}, {1907662250, 9, 6, -128, 127},
            {1845121191, 9, 6, -128, 127}, {1915579259, 9, 6, -128, 127}, {1931678495, 9, 6, -128, 127},
            {1886145032, 9, 6, -128, 127}, {1207308785, 8, 6, -128, 127}, {1331643974, 9, 6, -128, 127},
            {1940283366, 9, 6, -128, 127}, {1791563314, 9, 6, -128, 127}, {1222980078, 8, 6, -128, 127},
            {1438567535, 9, 6, -128, 127}, {1427165461, 9, 6, -128, 127}, {1435405204, 9, 6, -128, 127},
            {1617677867, 9, 6, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 107, 1, 38, 16> conv0_type;
        constexpr conv0_type conv0_layer = {kconv0_Weights, kconv0_Biases, -1, conv0_requantizers};
        static_assert(conv0_type::OutputSize == 1712, "conv0: output size");

        // [1] DepthwiseConv dwconv1 <- conv0
        constexpr tinymind::Requantizer<int32_t, int8_t> dwconv1_requantizers[16] = {
            {2066103911, 9, 37, -128, 127}, {1263878261, 9, 37, -128, 127}, {1390609016, 10, 37, -128, 127},
            {1993882486, 10, 37, -128, 127}, {1887359684, 9, 37, -128, 127}, {2031014902, 10, 37, -128, 127},
            {1370685552, 11, 37, -128, 127}, {1306395931, 11, 37, -128, 127}, {1549299954, 8, 37, -128, 127},
            {1084762010, 7, 37, -128, 127}, {1284708100, 9, 37, -128, 127}, {1340917531, 8, 37, -128, 127},
            {1681874414, 11, 37, -128, 127}, {1158363959, 11, 37, -128, 127}, {1333176864, 9, 37, -128, 127},
            {1222210364, 9, 37, -128, 127}
        };
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 107, 1, 16, 43, 1, 1, 1, 21, 21, 0, 0> dwconv1_type;
        constexpr dwconv1_type dwconv1_layer = {kdwconv1_Weights, kdwconv1_Biases, 6, dwconv1_requantizers};
        static_assert(dwconv1_type::OutputSize == 1712, "dwconv1: output size");

        // [2] Elu elu3 <- dwconv1
        constexpr int8_t elu3_lut[256] = {
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -127, -127, -126, -124, -122, -119, -116, -114, -111, -108, -105, -103, -100,  -97,  -94,
             -92,  -89,  -86,  -83,  -80,  -78,  -75,  -72,  -69,  -67,  -64,  -61,  -58,  -56,  -53,  -50,
             -47,  -44,  -42,  -39,  -36,  -33,  -31,  -28,  -25,  -22,  -20,  -17,  -14,  -11,   -8,   -6,
              -3,    0,    3,    5,    8,   11,   14,   17,   19,   22,   25,   28,   30,   33,   36,   39,
              41,   44,   47,   50,   53,   55,   58,   61,   64,   66,   69,   72,   75,   77,   80,   83,
              86,   89,   91,   94,   97,  100,  102,  105,  108,  111,  113,  116,  119,  122,  125,  127
        };

        // [3] AvgPool2D avgpool5 <- elu3
        typedef tinymind::QAvgPool2D<int8_t, int32_t, 107, 1, 16, 3, 1, 3, 1> avgpool5_type;
        constexpr avgpool5_type avgpool5_layer = {-128, 127};
        static_assert(avgpool5_type::OutputSize == 560, "avgpool5: output size");

        // [4] DepthwiseConv dwconv6 <- avgpool5
        constexpr tinymind::Requantizer<int32_t, int8_t> dwconv6_requantizers[16] = {
            {2079439112, 9, -3, -128, 127}, {1173950898, 8, -3, -128, 127}, {1642053786, 9, -3, -128, 127},
            {1687952337, 9, -3, -128, 127}, {1964905180, 9, -3, -128, 127}, {1241973120, 8, -3, -128, 127},
            {1917399231, 9, -3, -128, 127}, {1091252573, 8, -3, -128, 127}, {1223657552, 8, -3, -128, 127},
            {1382541314, 8, -3, -128, 127}, {1362302097, 8, -3, -128, 127}, {1805692422, 9, -3, -128, 127},
            {1081537854, 8, -3, -128, 127}, {1242884287, 8, -3, -128, 127}, {1529511411, 8, -3, -128, 127},
            {1699880726, 8, -3, -128, 127}
        };
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 35, 1, 16, 16, 1, 1, 1, 7, 8, 0, 0> dwconv6_type;
        constexpr dwconv6_type dwconv6_layer = {kdwconv6_Weights, kdwconv6_Biases, -122, dwconv6_requantizers};
        static_assert(dwconv6_type::OutputSize == 560, "dwconv6: output size");

        // [5] Conv conv7 <- dwconv6
        constexpr tinymind::Requantizer<int32_t, int8_t> conv7_requantizers[16] = {
            {1985811485, 7, 25, -128, 127}, {1518705768, 7, 25, -128, 127}, {1796583658, 7, 25, -128, 127},
            {1449296138, 7, 25, -128, 127}, {1495301897, 7, 25, -128, 127}, {1700162653, 7, 25, -128, 127},
            {1413505373, 7, 25, -128, 127}, {1696066636, 7, 25, -128, 127}, {2028139104, 7, 25, -128, 127},
            {2071145743, 8, 25, -128, 127}, {1490247284, 7, 25, -128, 127}, {1434579743, 7, 25, -128, 127},
            {1633507453, 7, 25, -128, 127}, {1611420676, 7, 25, -128, 127}, {1834185350, 7, 25, -128, 127},
            {1938674438, 7, 25, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 35, 1, 16, 16> conv7_type;
        constexpr conv7_type conv7_layer = {kconv7_Weights, kconv7_Biases, -3, conv7_requantizers};
        static_assert(conv7_type::OutputSize == 560, "conv7: output size");

        // [6] Elu elu9 <- conv7
        constexpr int8_t elu9_lut[256] = {
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -127, -126, -124, -122, -119, -117, -114, -112, -109,
            -107, -104, -102, -100,  -97,  -95,  -92,  -90,  -87,  -85,  -82,  -80,  -78,  -75,  -73,  -70,
             -68,  -65,  -63,  -60,  -58,  -56,  -53,  -51,  -48,  -46,  -43,  -41,  -38,  -36,  -33,  -31,
             -29,  -26,  -24,  -21,  -19,  -16,  -14,  -11,   -9,   -7,   -4,   -2,    1,    3,    6,    8,
              11,   13,   15,   18,   20,   23,   25,   28,   30,   33,   35,   37,   40,   42,   45,   47,
              50,   52,   55,   57,   59,   62,   64,   67,   69,   72,   74,   77,   79,   81,   84,   86,
              89,   91,   94,   96,   99,  101,  103,  106,  108,  111,  113,  116,  118,  121,  123,  125
        };

        // [7] AvgPool2D avgpool11 <- elu9
        typedef tinymind::QAvgPool2D<int8_t, int32_t, 35, 1, 16, 8, 1, 8, 1> avgpool11_type;
        constexpr avgpool11_type avgpool11_layer = {-128, 127};
        static_assert(avgpool11_type::OutputSize == 64, "avgpool11: output size");

        // [8] Dense fc16 <- avgpool11
        constexpr tinymind::Requantizer<int32_t, int8_t> fc16_requantizers[4] = {
            {1157601063, 8, 11, -128, 127}, {1331065093, 8, 11, -128, 127}, {1211220781, 8, 11, -128, 127},
            {2077720554, 9, 11, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 64, 4> fc16_type;
        constexpr fc16_type fc16_layer = {kfc16_Weights, kfc16_Biases, -124, fc16_requantizers};
        static_assert(fc16_type::OutputSize == 4, "fc16: output size");

        // [9] Softmax softmax17 <- fc16
        typedef tinymind::QSoftmaxFixedPoint1D<1, 4> softmax17_type;
        constexpr softmax17_type softmax17_layer = {1156316416, 23, -248};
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
        model_detail::conv0_layer.forward(input, (arena + 0));
        hook.after(0, (arena + 0), 1712);
        hook.before(1);
        model_detail::dwconv1_layer.forward((arena + 0), (arena + 1712));
        hook.after(1, (arena + 1712), 1712);
        hook.before(2);
        for (std::size_t j = 0; j < 1712; ++j)
        {
            (arena + 1712)[j] = tinymind::qApplyLUT((arena + 1712)[j], model_detail::elu3_lut);
        }
        hook.after(2, (arena + 1712), 1712);
        hook.before(3);
        model_detail::avgpool5_layer.forward((arena + 1712), (arena + 0));
        hook.after(3, (arena + 0), 560);
        hook.before(4);
        model_detail::dwconv6_layer.forward((arena + 0), (arena + 560));
        hook.after(4, (arena + 560), 560);
        hook.before(5);
        model_detail::conv7_layer.forward((arena + 560), (arena + 0));
        hook.after(5, (arena + 0), 560);
        hook.before(6);
        for (std::size_t j = 0; j < 560; ++j)
        {
            (arena + 0)[j] = tinymind::qApplyLUT((arena + 0)[j], model_detail::elu9_lut);
        }
        hook.after(6, (arena + 0), 560);
        hook.before(7);
        model_detail::avgpool11_layer.forward((arena + 0), (arena + 560));
        hook.after(7, (arena + 560), 64);
        hook.before(8);
        model_detail::fc16_layer.forward((arena + 560), (arena + 0));
        hook.after(8, (arena + 0), 4);
        hook.before(9);
        model_detail::softmax17_layer.forward((arena + 0), output);
        hook.after(9, output, 4);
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
            model_detail::conv0_layer.forward(input, (arena + 0));
            break;
        }
        case 1:
        {
            model_detail::dwconv1_layer.forward((arena + 0), (arena + 1712));
            break;
        }
        case 2:
        {
            for (std::size_t j = 0; j < 1712; ++j)
            {
                (arena + 1712)[j] = tinymind::qApplyLUT((arena + 1712)[j], model_detail::elu3_lut);
            }
            break;
        }
        case 3:
        {
            model_detail::avgpool5_layer.forward((arena + 1712), (arena + 0));
            break;
        }
        case 4:
        {
            model_detail::dwconv6_layer.forward((arena + 0), (arena + 560));
            break;
        }
        case 5:
        {
            model_detail::conv7_layer.forward((arena + 560), (arena + 0));
            break;
        }
        case 6:
        {
            for (std::size_t j = 0; j < 560; ++j)
            {
                (arena + 0)[j] = tinymind::qApplyLUT((arena + 0)[j], model_detail::elu9_lut);
            }
            break;
        }
        case 7:
        {
            model_detail::avgpool11_layer.forward((arena + 0), (arena + 560));
            break;
        }
        case 8:
        {
            model_detail::fc16_layer.forward((arena + 560), (arena + 0));
            break;
        }
        case 9:
        {
            model_detail::softmax17_layer.forward((arena + 0), output);
            break;
        }
        default:
            break;
        }
    }
    constexpr std::size_t kModelWeightBytes = 2064;
} // namespace eegnet_swapped
