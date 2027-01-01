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
#include "qsoftmax_fixedpoint.hpp"
#include "qconcat.hpp"
#include "qlayout.hpp"
#include "qpointwiseconv2d.hpp"
#include "ecg_weights.hpp"

#if !TINYMIND_ENABLE_QUANTIZATION
#error "a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1"
#endif

namespace ecg {
    // Model interface. input and output are caller-owned int8_t buffers in
    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,
    // aligned to kModelArenaAlignment, overlapping neither of them.
    typedef int8_t ModelActivationType;
    constexpr std::size_t kModelInputSize      = 165;
    constexpr std::size_t kModelOutputSize     = 3;
    constexpr std::size_t kModelArenaSize      = 480;
    constexpr std::size_t kModelArenaAlignment = 4;
    constexpr float   kModelInputScale      = 0.007843137718737125f;
    constexpr int32_t kModelInputZeroPoint  = -1;
    constexpr float   kModelOutputScale     = 0.00390625f;
    constexpr int32_t kModelOutputZeroPoint = -128;

    // Memory plan: 14 arena buffers in 480 bytes (unshared: 1108; busiest layer: 480).
    //   offset    bytes  live      outputs
    //        0      320    1-2    conv5
    //        0      160    3-4    conv7
    //        0       80    5-6    conv9
    //        0       40    7-8    conv11
    //        0        8    9-10   slice17
    //        0       24   12-13   concat20
    //        8        8   10-11   fc18
    //       24       16   11-12   fc19
    //       24        4   13-14   fc21
    //       40        8    8-12   dwconv12
    //       80       40    6-7    dwconv10
    //      160       80    4-5    dwconv8
    //      320      160    0-1    slice0
    //      320      160    2-3    dwconv6
    constexpr std::size_t kModelUnsharedSize   = 1108;
    constexpr std::size_t kModelPeakLiveSize   = 480;
    constexpr std::size_t kModelLayerCount     = 15;
    constexpr std::size_t kModelBufferCount    = 14;
    constexpr const char* kModelLayerNames[15] = {"slice0", "conv5", "dwconv6", "conv7", "dwconv8", "conv9", "dwconv10", "conv11", "dwconv12", "slice17", "fc18", "fc19", "concat20", "fc21", "softmax22"};
    constexpr std::size_t kModelLayerOutputSize[15] = {160, 320, 160, 160, 80, 80, 40, 40, 8, 5, 8, 16, 24, 3, 3};
    constexpr float kModelLayerOutputScale[15] = {0.007843137718737125f, 0.03484601154923439f, 0.05532364174723625f, 0.03322199732065201f, 0.0321432463824749f, 0.030412055552005768f, 0.025150315836071968f, 0.02258908562362194f, 0.01976315677165985f, 0.007843137718737125f, 0.008535961620509624f, 0.01976315677165985f, 0.01976315677165985f, 0.06063080579042435f, 0.00390625f};
    constexpr int32_t kModelLayerOutputZeroPoint[15] = {-1, -128, -128, -128, -128, -128, -128, -128, -128, -1, -128, -128, -128, -43, -128};
    constexpr std::size_t kModelInputLastReader = 9; // the last layer that reads the input
    struct ModelBuffer
    {
        std::size_t offset;
        std::size_t size;
        std::size_t first_layer;
        std::size_t last_layer;
        const char* outputs; // the layers whose output lives here, in order
    };
    constexpr ModelBuffer kModelBuffers[14] = {
        {0, 320, 1, 2, "conv5"},
        {0, 160, 3, 4, "conv7"},
        {0, 80, 5, 6, "conv9"},
        {0, 40, 7, 8, "conv11"},
        {0, 8, 9, 10, "slice17"},
        {0, 24, 12, 13, "concat20"},
        {8, 8, 10, 11, "fc18"},
        {24, 16, 11, 12, "fc19"},
        {24, 4, 13, 14, "fc21"},
        {40, 8, 8, 12, "dwconv12"},
        {80, 40, 6, 7, "dwconv10"},
        {160, 80, 4, 5, "dwconv8"},
        {320, 160, 0, 1, "slice0"},
        {320, 160, 2, 3, "dwconv6"}
    };

    namespace model_detail {

        // [0] Slice slice0 <- input
        typedef tinymind::QSlice<int8_t, 1, 165, 1, 0, 160> slice0_type;
        constexpr slice0_type slice0_layer = {};

        // [1] Conv conv5 <- slice0
        constexpr tinymind::Requantizer<int32_t, int8_t> conv5_requantizers[8] = {
            {1737587070, 7, -128, -128, 127}, {1945070169, 7, -128, -128, 127}, {1916122686, 7, -128, -128, 127},
            {1983072476, 8, -128, -128, 127}, {1329483931, 7, -128, -128, 127}, {1442526056, 7, -128, -128, 127},
            {1539346754, 7, -128, -128, 127}, {1408152685, 7, -128, -128, 127}
        };
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 80, 1, 2, 7, 1, 2, 1, 8, 2, 3, 0, 0> conv5_type;
        constexpr conv5_type conv5_layer = {kconv5_Weights, kconv5_Biases, -1, conv5_requantizers};
        static_assert(conv5_type::OutputSize == 320, "conv5: output size");

        // [2] DepthwiseConv dwconv6 <- conv5
        constexpr tinymind::Requantizer<int32_t, int8_t> dwconv6_requantizers[8] = {
            {1446382467, 7, -128, -128, 127}, {1792862551, 7, -128, -128, 127}, {1877385761, 7, -128, -128, 127},
            {2019948417, 8, -128, -128, 127}, {1151291097, 7, -128, -128, 127}, {1909005778, 7, -128, -128, 127},
            {1134828536, 7, -128, -128, 127}, {1480605921, 8, -128, -128, 127}
        };
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 40, 1, 8, 7, 1, 2, 2, 2, 3, 0, 0> dwconv6_type;
        constexpr dwconv6_type dwconv6_layer = {kdwconv6_Weights, kdwconv6_Biases, -128, dwconv6_requantizers};
        static_assert(dwconv6_type::OutputSize == 160, "dwconv6: output size");

        // [3] Conv conv7 <- dwconv6
        constexpr tinymind::Requantizer<int32_t, int8_t> conv7_requantizers[8] = {
            {1120755784, 6, -128, -128, 127}, {2117145156, 7, -128, -128, 127}, {1817863754, 7, -128, -128, 127},
            {1559613999, 6, -128, -128, 127}, {1103434936, 6, -128, -128, 127}, {1271569156, 6, -128, -128, 127},
            {1129093438, 6, -128, -128, 127}, {1682526482, 6, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 20, 1, 8, 8> conv7_type;
        constexpr conv7_type conv7_layer = {kconv7_Weights, kconv7_Biases, -128, conv7_requantizers};
        static_assert(conv7_type::OutputSize == 160, "conv7: output size");

        // [4] DepthwiseConv dwconv8 <- conv7
        constexpr tinymind::Requantizer<int32_t, int8_t> dwconv8_requantizers[8] = {
            {1914130004, 7, -128, -128, 127}, {1421851079, 5, -128, -128, 127}, {1783544153, 6, -128, -128, 127},
            {1395432143, 6, -128, -128, 127}, {1702814362, 6, -128, -128, 127}, {1225664649, 6, -128, -128, 127},
            {1274786070, 6, -128, -128, 127}, {1744033888, 7, -128, -128, 127}
        };
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 20, 1, 8, 5, 1, 2, 2, 1, 2, 0, 0> dwconv8_type;
        constexpr dwconv8_type dwconv8_layer = {kdwconv8_Weights, kdwconv8_Biases, -128, dwconv8_requantizers};
        static_assert(dwconv8_type::OutputSize == 80, "dwconv8: output size");

        // [5] Conv conv9 <- dwconv8
        constexpr tinymind::Requantizer<int32_t, int8_t> conv9_requantizers[8] = {
            {1161925088, 6, -128, -128, 127}, {1171397837, 6, -128, -128, 127}, {1616104989, 7, -128, -128, 127},
            {2104122033, 8, -128, -128, 127}, {1734222406, 7, -128, -128, 127}, {1491099334, 7, -128, -128, 127},
            {1593399884, 7, -128, -128, 127}, {1894380187, 7, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 10, 1, 8, 8> conv9_type;
        constexpr conv9_type conv9_layer = {kconv9_Weights, kconv9_Biases, -128, conv9_requantizers};
        static_assert(conv9_type::OutputSize == 80, "conv9: output size");

        // [6] DepthwiseConv dwconv10 <- conv9
        constexpr tinymind::Requantizer<int32_t, int8_t> dwconv10_requantizers[8] = {
            {1116423930, 5, -128, -128, 127}, {1075305471, 6, -128, -128, 127}, {1562281054, 6, -128, -128, 127},
            {1297586669, 5, -128, -128, 127}, {1830977252, 7, -128, -128, 127}, {1157055687, 6, -128, -128, 127},
            {1974080431, 6, -128, -128, 127}, {2034996065, 7, -128, -128, 127}
        };
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 10, 1, 8, 5, 1, 2, 2, 1, 2, 0, 0> dwconv10_type;
        constexpr dwconv10_type dwconv10_layer = {kdwconv10_Weights, kdwconv10_Biases, -128, dwconv10_requantizers};
        static_assert(dwconv10_type::OutputSize == 40, "dwconv10: output size");

        // [7] Conv conv11 <- dwconv10
        constexpr tinymind::Requantizer<int32_t, int8_t> conv11_requantizers[8] = {
            {1443605315, 6, -128, -128, 127}, {1870876950, 7, -128, -128, 127}, {1424230233, 6, -128, -128, 127},
            {1157520830, 6, -128, -128, 127}, {1854459584, 6, -128, -128, 127}, {1399155482, 7, -128, -128, 127},
            {1562982546, 7, -128, -128, 127}, {1774024340, 6, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 5, 1, 8, 8> conv11_type;
        constexpr conv11_type conv11_layer = {kconv11_Weights, kconv11_Biases, -128, conv11_requantizers};
        static_assert(conv11_type::OutputSize == 40, "conv11: output size");

        // [8] DepthwiseConv dwconv12 <- conv11
        constexpr tinymind::Requantizer<int32_t, int8_t> dwconv12_requantizers[8] = {
            {1271021135, 4, -128, -128, 127}, {1318246911, 5, -128, -128, 127}, {1597726887, 6, -128, -128, 127},
            {1695372813, 5, -128, -128, 127}, {1283757369, 5, -128, -128, 127}, {1869759326, 5, -128, -128, 127},
            {1561529847, 6, -128, -128, 127}, {1156922740, 5, -128, -128, 127}
        };
        typedef tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 5, 1, 8, 5, 1, 1, 1, 0, 0, 0, 0> dwconv12_type;
        constexpr dwconv12_type dwconv12_layer = {kdwconv12_Weights, kdwconv12_Biases, -128, dwconv12_requantizers};
        static_assert(dwconv12_type::OutputSize == 8, "dwconv12: output size");

        // [9] Slice slice17 <- input
        typedef tinymind::QSlice<int8_t, 1, 165, 1, 160, 5> slice17_type;
        constexpr slice17_type slice17_layer = {};

        // [10] Dense fc18 <- slice17
        constexpr tinymind::Requantizer<int32_t, int8_t> fc18_requantizers[8] = {
            {1364611307, 7, -128, -128, 127}, {1907253498, 7, -128, -128, 127}, {1089923777, 6, -128, -128, 127},
            {1771099425, 7, -128, -128, 127}, {1860375345, 7, -128, -128, 127}, {1544244343, 7, -128, -128, 127},
            {1408340782, 7, -128, -128, 127}, {1097229292, 6, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 5, 8> fc18_type;
        constexpr fc18_type fc18_layer = {kfc18_Weights, kfc18_Biases, -1, fc18_requantizers};
        static_assert(fc18_type::OutputSize == 8, "fc18: output size");

        // [11] Dense fc19 <- fc18
        constexpr tinymind::Requantizer<int32_t, int8_t> fc19_requantizers[16] = {
            {1565833480, 8, -128, -128, 127}, {1970219686, 8, -128, -128, 127}, {1561947729, 8, -128, -128, 127},
            {1298733700, 8, -128, -128, 127}, {1539221345, 8, -128, -128, 127}, {1898991574, 8, -128, -128, 127},
            {2146680070, 9, -128, -128, 127}, {1536396953, 8, -128, -128, 127}, {1382156212, 8, -128, -128, 127},
            {1617262540, 9, -128, -128, 127}, {2091746835, 8, -128, -128, 127}, {1388271932, 8, -128, -128, 127},
            {1622301643, 8, -128, -128, 127}, {1488859504, 8, -128, -128, 127}, {1383161733, 8, -128, -128, 127},
            {2135556096, 9, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 8, 16> fc19_type;
        constexpr fc19_type fc19_layer = {kfc19_Weights, kfc19_Biases, -128, fc19_requantizers};
        static_assert(fc19_type::OutputSize == 16, "fc19: output size");

        // [12] Concat concat20 <- fc19, dwconv12
        constexpr tinymind::QConcatSlice<int8_t, 1, 16, 24, 0> concat20_0_slice = {};
        constexpr tinymind::QConcatSlice<int8_t, 1, 8, 24, 16> concat20_1_slice = {};

        // [13] Dense fc21 <- concat20
        constexpr tinymind::Requantizer<int32_t, int8_t> fc21_requantizers[3] = {
            {1196745959, 8, -43, -128, 127}, {2102373586, 9, -43, -128, 127}, {1313777527, 8, -43, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 24, 3> fc21_type;
        constexpr fc21_type fc21_layer = {kfc21_Weights, kfc21_Biases, -128, fc21_requantizers};
        static_assert(fc21_type::OutputSize == 3, "fc21: output size");

        // [14] Softmax softmax22 <- fc21
        typedef tinymind::QSoftmaxFixedPoint1D<1, 3> softmax22_type;
        constexpr softmax22_type softmax22_layer = {2083258624, 22, -496};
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
        model_detail::slice0_layer.forward(input, (arena + 320));
        hook.after(0, (arena + 320), 160);
        hook.before(1);
        model_detail::conv5_layer.forward((arena + 320), (arena + 0));
        hook.after(1, (arena + 0), 320);
        hook.before(2);
        model_detail::dwconv6_layer.forward((arena + 0), (arena + 320));
        hook.after(2, (arena + 320), 160);
        hook.before(3);
        model_detail::conv7_layer.forward((arena + 320), (arena + 0));
        hook.after(3, (arena + 0), 160);
        hook.before(4);
        model_detail::dwconv8_layer.forward((arena + 0), (arena + 160));
        hook.after(4, (arena + 160), 80);
        hook.before(5);
        model_detail::conv9_layer.forward((arena + 160), (arena + 0));
        hook.after(5, (arena + 0), 80);
        hook.before(6);
        model_detail::dwconv10_layer.forward((arena + 0), (arena + 80));
        hook.after(6, (arena + 80), 40);
        hook.before(7);
        model_detail::conv11_layer.forward((arena + 80), (arena + 0));
        hook.after(7, (arena + 0), 40);
        hook.before(8);
        model_detail::dwconv12_layer.forward((arena + 0), (arena + 40));
        hook.after(8, (arena + 40), 8);
        hook.before(9);
        model_detail::slice17_layer.forward(input, (arena + 0));
        hook.after(9, (arena + 0), 5);
        hook.before(10);
        model_detail::fc18_layer.forward((arena + 0), (arena + 8));
        hook.after(10, (arena + 8), 8);
        hook.before(11);
        model_detail::fc19_layer.forward((arena + 8), (arena + 24));
        hook.after(11, (arena + 24), 16);
        hook.before(12);
        model_detail::concat20_0_slice.forward((arena + 24), (arena + 0));
        model_detail::concat20_1_slice.forward((arena + 40), (arena + 0));
        hook.after(12, (arena + 0), 24);
        hook.before(13);
        model_detail::fc21_layer.forward((arena + 0), (arena + 24));
        hook.after(13, (arena + 24), 3);
        hook.before(14);
        model_detail::softmax22_layer.forward((arena + 24), output);
        hook.after(14, output, 3);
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
            model_detail::slice0_layer.forward(input, (arena + 320));
            break;
        }
        case 1:
        {
            model_detail::conv5_layer.forward((arena + 320), (arena + 0));
            break;
        }
        case 2:
        {
            model_detail::dwconv6_layer.forward((arena + 0), (arena + 320));
            break;
        }
        case 3:
        {
            model_detail::conv7_layer.forward((arena + 320), (arena + 0));
            break;
        }
        case 4:
        {
            model_detail::dwconv8_layer.forward((arena + 0), (arena + 160));
            break;
        }
        case 5:
        {
            model_detail::conv9_layer.forward((arena + 160), (arena + 0));
            break;
        }
        case 6:
        {
            model_detail::dwconv10_layer.forward((arena + 0), (arena + 80));
            break;
        }
        case 7:
        {
            model_detail::conv11_layer.forward((arena + 80), (arena + 0));
            break;
        }
        case 8:
        {
            model_detail::dwconv12_layer.forward((arena + 0), (arena + 40));
            break;
        }
        case 9:
        {
            model_detail::slice17_layer.forward(input, (arena + 0));
            break;
        }
        case 10:
        {
            model_detail::fc18_layer.forward((arena + 0), (arena + 8));
            break;
        }
        case 11:
        {
            model_detail::fc19_layer.forward((arena + 8), (arena + 24));
            break;
        }
        case 12:
        {
            model_detail::concat20_0_slice.forward((arena + 24), (arena + 0));
            model_detail::concat20_1_slice.forward((arena + 40), (arena + 0));
            break;
        }
        case 13:
        {
            model_detail::fc21_layer.forward((arena + 0), (arena + 24));
            break;
        }
        case 14:
        {
            model_detail::softmax22_layer.forward((arena + 24), output);
            break;
        }
        default:
            break;
        }
    }
    constexpr std::size_t kModelWeightBytes = 720;
} // namespace ecg
