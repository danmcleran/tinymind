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
#include "qsoftmax_fixedpoint.hpp"
#include "qpointwiseconv2d.hpp"
#include "qfomo.hpp"
#include "qoverlap.hpp"
#include "weights.hpp"

#if !TINYMIND_ENABLE_QUANTIZATION
#error "a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1"
#endif

namespace fomo_digits {
    // Model interface. input and output are caller-owned int8_t buffers in
    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,
    // aligned to kModelArenaAlignment, overlapping neither of them.
    typedef int8_t ModelActivationType;
    constexpr std::size_t kModelInputSize      = 1024;
    constexpr std::size_t kModelOutputSize     = 704;
    constexpr std::size_t kModelArenaSize      = 8960;
    constexpr std::size_t kModelArenaAlignment = 4;
    constexpr float   kModelInputScale      = 0.003921568859368563f;
    constexpr int32_t kModelInputZeroPoint  = -128;
    constexpr float   kModelOutputScale     = 0.00390625f;
    constexpr int32_t kModelOutputZeroPoint = -128;

    // Memory plan: 5 arena buffers in 8960 bytes (unshared: 17088; busiest layer: 8704).
    //   offset    bytes  live      outputs
    //        0     2048    2-3    conv2
    //      256     8192    1-2    conv1
    //      256      704    4-5    conv4
    //     2048     2048    3-4    conv3
    //     4864     4096    0-1    conv0
    constexpr std::size_t kModelUnsharedSize   = 17088;
    constexpr std::size_t kModelPeakLiveSize   = 8704;
    constexpr std::size_t kModelLayerCount     = 6;
    constexpr std::size_t kModelBufferCount    = 5;
    constexpr const char* kModelLayerNames[6] = {"conv0", "conv1", "conv2", "conv3", "conv4", "softmax5"};
    constexpr std::size_t kModelLayerOutputSize[6] = {4096, 8192, 2048, 2048, 704, 704};
    constexpr float kModelLayerOutputScale[6] = {0.007269707974046469f, 0.02675555646419525f, 0.12717542052268982f, 0.18756750226020813f, 0.9846874475479126f, 0.00390625f};
    constexpr int32_t kModelLayerOutputZeroPoint[6] = {-128, -128, -128, -128, 2, -128};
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
        {0, 2048, 2, 3, "conv2"},
        {256, 8192, 1, 2, "conv1"},
        {256, 704, 4, 5, "conv4"},
        {2048, 2048, 3, 4, "conv3"},
        {4864, 4096, 0, 1, "conv0"}
    };

    namespace model_detail {

        // [0] Conv conv0 <- input
        constexpr tinymind::Requantizer<int32_t, int8_t> conv0_requantizers[16] = {
            {1391696206, 8, -128, -128, 127}, {1280372568, 8, -128, -128, 127}, {1362079604, 8, -128, -128, 127},
            {1241616460, 8, -128, -128, 127}, {1878100721, 8, -128, -128, 127}, {2015343701, 8, -128, -128, 127},
            {1542725227, 8, -128, -128, 127}, {1442704931, 8, -128, -128, 127}, {1663343868, 8, -128, -128, 127},
            {1110031848, 7, -128, -128, 127}, {1940875963, 8, -128, -128, 127}, {2096764878, 8, -128, -128, 127},
            {1134314539, 8, -128, -128, 127}, {1535254894, 8, -128, -128, 127}, {1813437285, 10, -128, -128, 127},
            {1518883548, 8, -128, -128, 127}
        };
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 32, 32, 1, 3, 3, 2, 2, 16, 0, 1, 0, 1> conv0_type;
        constexpr conv0_type conv0_layer = {kconv0_Weights, kconv0_Biases, -128, conv0_requantizers};
        static_assert(conv0_type::OutputSize == 4096, "conv0: output size");

        // [1] Conv conv1 <- conv0
        constexpr tinymind::Requantizer<int32_t, int8_t> conv1_requantizers[32] = {
            {1570573772, 9, -128, -128, 127}, {1729029558, 8, -128, -128, 127}, {1321321178, 9, -128, -128, 127},
            {1110760201, 8, -128, -128, 127}, {1976740483, 9, -128, -128, 127}, {1454124218, 8, -128, -128, 127},
            {1193300483, 8, -128, -128, 127}, {2068052850, 9, -128, -128, 127}, {1386516852, 8, -128, -128, 127},
            {1388257873, 8, -128, -128, 127}, {1955305973, 9, -128, -128, 127}, {1225798784, 8, -128, -128, 127},
            {1461933142, 8, -128, -128, 127}, {1141073496, 8, -128, -128, 127}, {2057647768, 9, -128, -128, 127},
            {1341547200, 8, -128, -128, 127}, {1672407939, 8, -128, -128, 127}, {1516921556, 8, -128, -128, 127},
            {1911357422, 9, -128, -128, 127}, {1143356646, 8, -128, -128, 127}, {2018173702, 9, -128, -128, 127},
            {1480745341, 8, -128, -128, 127}, {2112926236, 9, -128, -128, 127}, {1933270348, 9, -128, -128, 127},
            {2020054810, 10, -128, -128, 127}, {1487416725, 9, -128, -128, 127}, {1895269923, 8, -128, -128, 127},
            {1795366529, 9, -128, -128, 127}, {1704546767, 9, -128, -128, 127}, {1899945149, 9, -128, -128, 127},
            {1311435551, 8, -128, -128, 127}, {1229674797, 8, -128, -128, 127}
        };
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 16, 16, 16, 3, 3, 1, 1, 32, 1, 1, 1, 1> conv1_type;
        constexpr conv1_type conv1_layer = {kconv1_Weights, kconv1_Biases, -128, conv1_requantizers};
        static_assert(conv1_type::OutputSize == 8192, "conv1: output size");

        // [2] Conv conv2 <- conv1
        constexpr tinymind::Requantizer<int32_t, int8_t> conv2_requantizers[32] = {
            {1930689375, 9, -128, -128, 127}, {1127698541, 11, -128, -128, 127}, {1833282104, 9, -128, -128, 127},
            {1224221893, 8, -128, -128, 127}, {1774362347, 9, -128, -128, 127}, {1840934904, 9, -128, -128, 127},
            {1156336384, 11, -128, -128, 127}, {1867003502, 9, -128, -128, 127}, {1689369037, 12, -128, -128, 127},
            {1504346754, 9, -128, -128, 127}, {1610489803, 9, -128, -128, 127}, {1780764455, 12, -128, -128, 127},
            {1320050369, 9, -128, -128, 127}, {1983567657, 9, -128, -128, 127}, {1256483415, 9, -128, -128, 127},
            {1680392621, 9, -128, -128, 127}, {2130970295, 9, -128, -128, 127}, {1934655698, 9, -128, -128, 127},
            {1738249973, 9, -128, -128, 127}, {1374328961, 9, -128, -128, 127}, {1305226259, 8, -128, -128, 127},
            {2068142274, 9, -128, -128, 127}, {1852806946, 9, -128, -128, 127}, {1219822120, 9, -128, -128, 127},
            {1889322501, 9, -128, -128, 127}, {1574934861, 9, -128, -128, 127}, {1725847537, 9, -128, -128, 127},
            {1517329995, 9, -128, -128, 127}, {1802329226, 9, -128, -128, 127}, {1612337458, 9, -128, -128, 127},
            {1084797789, 8, -128, -128, 127}, {1968496446, 9, -128, -128, 127}
        };
        typedef tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 16, 16, 32, 3, 3, 2, 2, 32, 0, 1, 0, 1> conv2_type;
        constexpr conv2_type conv2_layer = {kconv2_Weights, kconv2_Biases, -128, conv2_requantizers};
        static_assert(conv2_type::OutputSize == 2048, "conv2: output size");

        // [3] Conv conv3 <- conv2
        constexpr tinymind::Requantizer<int32_t, int8_t> conv3_requantizers[32] = {
            {1199427412, 7, -128, -128, 127}, {1193525971, 7, -128, -128, 127}, {1096890793, 7, -128, -128, 127},
            {1106537362, 7, -128, -128, 127}, {1285370062, 7, -128, -128, 127}, {1856296635, 8, -128, -128, 127},
            {1675798229, 8, -128, -128, 127}, {1222862987, 7, -128, -128, 127}, {1250908436, 7, -128, -128, 127},
            {1378139651, 7, -128, -128, 127}, {1172535537, 7, -128, -128, 127}, {1165781326, 7, -128, -128, 127},
            {1458765719, 7, -128, -128, 127}, {1793439808, 8, -128, -128, 127}, {1789707959, 7, -128, -128, 127},
            {2114193060, 8, -128, -128, 127}, {2013275890, 8, -128, -128, 127}, {1454978413, 8, -128, -128, 127},
            {1777307287, 7, -128, -128, 127}, {1241856360, 7, -128, -128, 127}, {1437163089, 8, -128, -128, 127},
            {1226105616, 7, -128, -128, 127}, {1294046089, 7, -128, -128, 127}, {1760833345, 7, -128, -128, 127},
            {2001427531, 8, -128, -128, 127}, {1681180422, 8, -128, -128, 127}, {1975175105, 7, -128, -128, 127},
            {2111583022, 8, -128, -128, 127}, {1534986556, 7, -128, -128, 127}, {1937459481, 8, -128, -128, 127},
            {1631280226, 8, -128, -128, 127}, {1284168754, 7, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 8, 8, 32, 32> conv3_type;
        constexpr conv3_type conv3_layer = {kconv3_Weights, kconv3_Biases, -128, conv3_requantizers};
        static_assert(conv3_type::OutputSize == 2048, "conv3: output size");

        // [4] Conv conv4 <- conv3
        constexpr tinymind::Requantizer<int32_t, int8_t> conv4_requantizers[11] = {
            {1590622076, 9, 2, -128, 127}, {1130080697, 8, 2, -128, 127}, {1730091452, 9, 2, -128, 127},
            {1919238939, 9, 2, -128, 127}, {1266069202, 8, 2, -128, 127}, {1172379062, 9, 2, -128, 127},
            {1295073628, 8, 2, -128, 127}, {1809894098, 9, 2, -128, 127}, {1177123017, 8, 2, -128, 127},
            {1482001379, 9, 2, -128, 127}, {1546880296, 9, 2, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 8, 8, 32, 11> conv4_type;
        constexpr conv4_type conv4_layer = {kconv4_Weights, kconv4_Biases, -128, conv4_requantizers};
        static_assert(conv4_type::OutputSize == 704, "conv4: output size");

        // [5] Softmax softmax5 <- conv4
        typedef tinymind::QSoftmaxFixedPoint1D<64, 11> softmax5_type;
        constexpr softmax5_type softmax5_layer = {2114600192, 26, -31};
        // conv1 writes its output 4608 bytes below its input, over it.
        static_assert(tinymind::QOverlap<conv1_type>::supported() && tinymind::QOverlap<conv1_type>::displacement() <= 4608u,
                      "conv1: its kernel may not write over its input this way");
        // conv2 writes its output 256 bytes below its input, over it.
        static_assert(tinymind::QOverlap<conv2_type>::supported() && tinymind::QOverlap<conv2_type>::displacement() <= 256u,
                      "conv2: its kernel may not write over its input this way");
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
        model_detail::conv0_layer.forward(input, (arena + 4864));
        hook.after(0, (arena + 4864), 4096);
        hook.before(1);
        model_detail::conv1_layer.forward((arena + 4864), (arena + 256));
        hook.after(1, (arena + 256), 8192);
        hook.before(2);
        model_detail::conv2_layer.forward((arena + 256), (arena + 0));
        hook.after(2, (arena + 0), 2048);
        hook.before(3);
        model_detail::conv3_layer.forward((arena + 0), (arena + 2048));
        hook.after(3, (arena + 2048), 2048);
        hook.before(4);
        model_detail::conv4_layer.forward((arena + 2048), (arena + 256));
        hook.after(4, (arena + 256), 704);
        hook.before(5);
        model_detail::softmax5_layer.forward((arena + 256), output);
        hook.after(5, output, 704);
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
            model_detail::conv0_layer.forward(input, (arena + 4864));
            break;
        }
        case 1:
        {
            model_detail::conv1_layer.forward((arena + 4864), (arena + 256));
            break;
        }
        case 2:
        {
            model_detail::conv2_layer.forward((arena + 256), (arena + 0));
            break;
        }
        case 3:
        {
            model_detail::conv3_layer.forward((arena + 0), (arena + 2048));
            break;
        }
        case 4:
        {
            model_detail::conv4_layer.forward((arena + 2048), (arena + 256));
            break;
        }
        case 5:
        {
            model_detail::softmax5_layer.forward((arena + 256), output);
            break;
        }
        default:
            break;
        }
    }
    // Centroid detection from the output (cpp/qfomo.hpp): a 8 x 8 grid of 11 class scores
    // per cell, class 0 the background; at most 10 detections, strongest first.
    typedef tinymind::QFomoDecoder<8, 8, 11, 10> ModelFomoDecoder;

    constexpr std::size_t kModelWeightBytes = 15344;
} // namespace fomo_digits
