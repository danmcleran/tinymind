/**
* Copyright (c) 2026 Dan McLeran
*
* GENERATED FILE - do not edit by hand. Regenerate via tinymind_import_tflite (model code generation).
*/
#pragma once

#include <cstddef>
#include <cstdint>

#include "qaffine.hpp"
#include "qdense.hpp"
#include "qactivations.hpp"
#include "qconv2d.hpp"
#include "qpointwiseconv2d.hpp"
#include "qanomaly.hpp"
#include "weights.hpp"

#if !TINYMIND_ENABLE_QUANTIZATION
#error "a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1"
#endif

namespace autoencoder_digits {
    // Model interface. input and output are caller-owned int8_t buffers in
    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,
    // aligned to kModelArenaAlignment, overlapping neither of them.
    typedef int8_t ModelActivationType;
    constexpr std::size_t kModelInputSize      = 64;
    constexpr std::size_t kModelOutputSize     = 64;
    constexpr std::size_t kModelArenaSize      = 112;
    constexpr std::size_t kModelArenaAlignment = 4;
    constexpr float   kModelInputScale      = 0.003921568859368563f;
    constexpr int32_t kModelInputZeroPoint  = -128;
    constexpr float   kModelOutputScale     = 0.00390625f;
    constexpr int32_t kModelOutputZeroPoint = -128;

    // Memory plan: 4 arena buffers in 112 bytes (unshared: 168; busiest layer: 112).
    //   offset    bytes  live      outputs
    //        0       48    0-1    fc0
    //        0       64    3-4    fc3
    //       48        8    1-2    fc1
    //       64       48    2-3    fc2
    constexpr std::size_t kModelUnsharedSize   = 168;
    constexpr std::size_t kModelPeakLiveSize   = 112;
    constexpr std::size_t kModelLayerCount     = 5;
    constexpr std::size_t kModelBufferCount    = 4;
    constexpr const char* kModelLayerNames[5] = {"fc0", "fc1", "fc2", "fc3", "sigmoid4"};
    constexpr std::size_t kModelLayerOutputSize[5] = {48, 8, 48, 64, 64};
    constexpr float kModelLayerOutputScale[5] = {0.023835642263293266f, 0.06951738148927689f, 0.043395861983299255f, 0.10145792365074158f, 0.00390625f};
    constexpr int32_t kModelLayerOutputZeroPoint[5] = {-128, -128, -128, 48, -128};
    constexpr std::size_t kModelInputLastReader = 0; // the last layer that reads the input
    struct ModelBuffer
    {
        std::size_t offset;
        std::size_t size;
        std::size_t first_layer;
        std::size_t last_layer;
        const char* outputs; // the layers whose output lives here, in order
    };
    constexpr ModelBuffer kModelBuffers[4] = {
        {0, 48, 0, 1, "fc0"},
        {0, 64, 3, 4, "fc3"},
        {48, 8, 1, 2, "fc1"},
        {64, 48, 2, 3, "fc2"}
    };

    namespace model_detail {

        // [0] Dense fc0 <- input
        constexpr tinymind::Requantizer<int32_t, int8_t> fc0_requantizers[48] = {
            {1843911103, 10, -128, -128, 127}, {1365980039, 9, -128, -128, 127}, {1694868538, 10, -128, -128, 127},
            {1546772292, 11, -128, -128, 127}, {1826726079, 10, -128, -128, 127}, {1806735794, 10, -128, -128, 127},
            {1617457084, 10, -128, -128, 127}, {2041156276, 10, -128, -128, 127}, {1455643009, 11, -128, -128, 127},
            {1243566394, 11, -128, -128, 127}, {1494972427, 10, -128, -128, 127}, {1509476524, 10, -128, -128, 127},
            {1481294189, 10, -128, -128, 127}, {2086772134, 10, -128, -128, 127}, {1431018509, 11, -128, -128, 127},
            {1814260518, 11, -128, -128, 127}, {1468972842, 10, -128, -128, 127}, {2049142282, 10, -128, -128, 127},
            {1803962375, 10, -128, -128, 127}, {1361317100, 9, -128, -128, 127}, {1337877141, 11, -128, -128, 127},
            {1162562652, 9, -128, -128, 127}, {1435147133, 10, -128, -128, 127}, {1146950586, 9, -128, -128, 127},
            {1971279822, 10, -128, -128, 127}, {1333126510, 11, -128, -128, 127}, {1800645121, 10, -128, -128, 127},
            {1369666925, 11, -128, -128, 127}, {1712150435, 10, -128, -128, 127}, {1518590800, 10, -128, -128, 127},
            {1316554647, 11, -128, -128, 127}, {1300010414, 11, -128, -128, 127}, {1401817159, 9, -128, -128, 127},
            {1263035336, 10, -128, -128, 127}, {1886992269, 10, -128, -128, 127}, {1786875739, 10, -128, -128, 127},
            {1239446699, 9, -128, -128, 127}, {1284048595, 9, -128, -128, 127}, {1423050361, 11, -128, -128, 127},
            {1449270984, 11, -128, -128, 127}, {1358117946, 11, -128, -128, 127}, {1417152423, 11, -128, -128, 127},
            {1942452064, 10, -128, -128, 127}, {1361866830, 11, -128, -128, 127}, {1440039956, 11, -128, -128, 127},
            {1816392725, 10, -128, -128, 127}, {1860400835, 10, -128, -128, 127}, {1302439641, 11, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 64, 48> fc0_type;
        constexpr fc0_type fc0_layer = {kfc0_Weights, kfc0_Biases, -128, fc0_requantizers};
        static_assert(fc0_type::OutputSize == 48, "fc0: output size");

        // [1] Dense fc1 <- fc0
        constexpr tinymind::Requantizer<int32_t, int8_t> fc1_requantizers[8] = {
            {2073964413, 10, -128, -128, 127}, {1986990282, 10, -128, -128, 127}, {1121559451, 8, -128, -128, 127},
            {1081064566, 8, -128, -128, 127}, {2002582725, 8, -128, -128, 127}, {2041734470, 10, -128, -128, 127},
            {1447294412, 8, -128, -128, 127}, {1971757367, 8, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 48, 8> fc1_type;
        constexpr fc1_type fc1_layer = {kfc1_Weights, kfc1_Biases, -128, fc1_requantizers};
        static_assert(fc1_type::OutputSize == 8, "fc1: output size");

        // [2] Dense fc2 <- fc1
        constexpr tinymind::Requantizer<int32_t, int8_t> fc2_requantizers[48] = {
            {1085937309, 7, -128, -128, 127}, {1813709471, 7, -128, -128, 127}, {1858818751, 7, -128, -128, 127},
            {1461797975, 7, -128, -128, 127}, {1290372091, 7, -128, -128, 127}, {1870196852, 7, -128, -128, 127},
            {1322006143, 7, -128, -128, 127}, {2080413673, 7, -128, -128, 127}, {1829504301, 8, -128, -128, 127},
            {1288050950, 7, -128, -128, 127}, {2074848472, 8, -128, -128, 127}, {2110120380, 8, -128, -128, 127},
            {2100984271, 7, -128, -128, 127}, {1973721576, 7, -128, -128, 127}, {1417579423, 7, -128, -128, 127},
            {1379704536, 7, -128, -128, 127}, {1186776830, 6, -128, -128, 127}, {1952822492, 7, -128, -128, 127},
            {1085383167, 7, -128, -128, 127}, {1378048775, 6, -128, -128, 127}, {1321982870, 7, -128, -128, 127},
            {1105385475, 7, -128, -128, 127}, {1425031576, 7, -128, -128, 127}, {1784423523, 7, -128, -128, 127},
            {1370349129, 7, -128, -128, 127}, {2118923285, 7, -128, -128, 127}, {1091202833, 7, -128, -128, 127},
            {1807469868, 7, -128, -128, 127}, {1103557576, 7, -128, -128, 127}, {1304513723, 7, -128, -128, 127},
            {1402720431, 7, -128, -128, 127}, {1242973043, 7, -128, -128, 127}, {1143453619, 7, -128, -128, 127},
            {1772188323, 7, -128, -128, 127}, {1102842575, 7, -128, -128, 127}, {1418019353, 7, -128, -128, 127},
            {1108424180, 7, -128, -128, 127}, {1216580524, 6, -128, -128, 127}, {2047895557, 7, -128, -128, 127},
            {1149964603, 6, -128, -128, 127}, {1879971889, 8, -128, -128, 127}, {1478310779, 7, -128, -128, 127},
            {1288582844, 7, -128, -128, 127}, {1165623692, 6, -128, -128, 127}, {1096308010, 6, -128, -128, 127},
            {1786245373, 7, -128, -128, 127}, {1643971950, 6, -128, -128, 127}, {1913131395, 8, -128, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 8, 48> fc2_type;
        constexpr fc2_type fc2_layer = {kfc2_Weights, kfc2_Biases, -128, fc2_requantizers};
        static_assert(fc2_type::OutputSize == 48, "fc2: output size");

        // [3] Dense fc3 <- fc2
        constexpr tinymind::Requantizer<int32_t, int8_t> fc3_requantizers[64] = {
            {1078152698, 8, 48, -128, 127}, {1133523701, 8, 48, -128, 127}, {1495913079, 7, 48, -128, 127},
            {1306610902, 8, 48, -128, 127}, {1170829556, 8, 48, -128, 127}, {1149193929, 8, 48, -128, 127},
            {1615340717, 7, 48, -128, 127}, {1096618824, 7, 48, -128, 127}, {1890255441, 9, 48, -128, 127},
            {1759566802, 8, 48, -128, 127}, {1092446111, 8, 48, -128, 127}, {1193148882, 8, 48, -128, 127},
            {1444236835, 7, 48, -128, 127}, {1297157367, 8, 48, -128, 127}, {1449098503, 8, 48, -128, 127},
            {1771765318, 8, 48, -128, 127}, {1708666344, 9, 48, -128, 127}, {1442904147, 8, 48, -128, 127},
            {1268571307, 8, 48, -128, 127}, {1463195369, 8, 48, -128, 127}, {1759055122, 8, 48, -128, 127},
            {1198336194, 8, 48, -128, 127}, {1782786412, 8, 48, -128, 127}, {1268333042, 7, 48, -128, 127},
            {1788687973, 9, 48, -128, 127}, {2140884493, 9, 48, -128, 127}, {1401130266, 8, 48, -128, 127},
            {1076717083, 7, 48, -128, 127}, {2085733689, 8, 48, -128, 127}, {1566449639, 8, 48, -128, 127},
            {1090638753, 8, 48, -128, 127}, {1083317344, 8, 48, -128, 127}, {1322813286, 9, 48, -128, 127},
            {1409250784, 8, 48, -128, 127}, {1213723701, 7, 48, -128, 127}, {2121831354, 8, 48, -128, 127},
            {1657621897, 8, 48, -128, 127}, {1821448059, 8, 48, -128, 127}, {2105766826, 9, 48, -128, 127},
            {1606094459, 9, 48, -128, 127}, {1185059679, 8, 48, -128, 127}, {1980433686, 8, 48, -128, 127},
            {1356635384, 8, 48, -128, 127}, {2058292859, 8, 48, -128, 127}, {1900549257, 8, 48, -128, 127},
            {1756361824, 8, 48, -128, 127}, {2137595640, 9, 48, -128, 127}, {1176288968, 9, 48, -128, 127},
            {1256435752, 8, 48, -128, 127}, {1432183512, 8, 48, -128, 127}, {1571512781, 8, 48, -128, 127},
            {1804767064, 9, 48, -128, 127}, {1655477836, 8, 48, -128, 127}, {2016733483, 8, 48, -128, 127},
            {1658302640, 8, 48, -128, 127}, {1108088747, 9, 48, -128, 127}, {1919719339, 9, 48, -128, 127},
            {1974763054, 9, 48, -128, 127}, {1772832804, 8, 48, -128, 127}, {1323239229, 8, 48, -128, 127},
            {1394365211, 8, 48, -128, 127}, {1849907759, 8, 48, -128, 127}, {2011623475, 8, 48, -128, 127},
            {1244812096, 7, 48, -128, 127}
        };
        typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, 48, 64> fc3_type;
        constexpr fc3_type fc3_layer = {kfc3_Weights, kfc3_Biases, -128, fc3_requantizers};
        static_assert(fc3_type::OutputSize == 64, "fc3: output size");

        // [4] Sigmoid sigmoid4 <- fc3
        constexpr int8_t sigmoid4_lut[256] = {
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            -128, -128, -128, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126,
            -126, -126, -126, -125, -125, -125, -124, -124, -124, -123, -123, -122, -122, -121, -120, -119,
            -118, -117, -116, -115, -114, -112, -111, -109, -107, -105, -103, -101,  -98,  -95,  -92,  -89,
             -86,  -82,  -78,  -74,  -70,  -65,  -60,  -55,  -49,  -44,  -38,  -32,  -26,  -19,  -13,   -6,
               0,    6,   13,   19,   26,   32,   38,   44,   49,   55,   60,   65,   70,   74,   78,   82,
              86,   89,   92,   95,   98,  101,  103,  105,  107,  109,  111,  112,  114,  115,  116,  117,
             118,  119,  120,  121,  122,  122,  123,  123,  124,  124,  124,  125,  125,  125,  126,  126,
             126,  126,  126,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,
             127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127,  127
        };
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
        model_detail::fc0_layer.forward(input, (arena + 0));
        hook.after(0, (arena + 0), 48);
        hook.before(1);
        model_detail::fc1_layer.forward((arena + 0), (arena + 48));
        hook.after(1, (arena + 48), 8);
        hook.before(2);
        model_detail::fc2_layer.forward((arena + 48), (arena + 64));
        hook.after(2, (arena + 64), 48);
        hook.before(3);
        model_detail::fc3_layer.forward((arena + 64), (arena + 0));
        hook.after(3, (arena + 0), 64);
        hook.before(4);
        for (std::size_t j = 0; j < 64; ++j)
        {
            output[j] = tinymind::qApplyLUT((arena + 0)[j], model_detail::sigmoid4_lut);
        }
        hook.after(4, output, 64);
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
            model_detail::fc0_layer.forward(input, (arena + 0));
            break;
        }
        case 1:
        {
            model_detail::fc1_layer.forward((arena + 0), (arena + 48));
            break;
        }
        case 2:
        {
            model_detail::fc2_layer.forward((arena + 48), (arena + 64));
            break;
        }
        case 3:
        {
            model_detail::fc3_layer.forward((arena + 64), (arena + 0));
            break;
        }
        case 4:
        {
            for (std::size_t j = 0; j < 64; ++j)
            {
                output[j] = tinymind::qApplyLUT((arena + 0)[j], model_detail::sigmoid4_lut);
            }
            break;
        }
        default:
            break;
        }
    }
    // Reconstruction error of this autoencoder (cpp/qanomaly.hpp), larger is
    // more anomalous: the root mean squared difference between the input given
    // to forward() and the output it wrote, in 1/256 steps of the output grid.
    constexpr tinymind::QReconstructionError<int8_t> kModelReconstruction = {1052688, -128, -128};

    inline uint16_t modelReconstructionError(const int8_t* input, const int8_t* output)
    {
        return kModelReconstruction.score(input, output, kModelInputSize);
    }

    constexpr std::size_t kModelWeightBytes = 6912;
} // namespace autoencoder_digits
