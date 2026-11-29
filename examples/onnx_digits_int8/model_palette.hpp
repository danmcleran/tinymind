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
#include "qpalette.hpp"
#include "weights.hpp"

#if !TINYMIND_ENABLE_QUANTIZATION
#error "a generated tinymind model needs TINYMIND_ENABLE_QUANTIZATION=1"
#endif

namespace digits {
namespace palette {
    // Model interface. input and output are caller-owned int8_t buffers in
    // NHWC order; arena is caller-owned scratch of kModelArenaSize bytes,
    // aligned to kModelArenaAlignment, overlapping neither of them.
    typedef int8_t ModelActivationType;
    constexpr std::size_t kModelInputSize      = 64;
    constexpr std::size_t kModelOutputSize     = 10;
    constexpr std::size_t kModelArenaSize      = 1024;
    constexpr std::size_t kModelArenaAlignment = 4;
    constexpr float   kModelInputScale      = 0.003921568859368563f;
    constexpr int32_t kModelInputZeroPoint  = -128;
    constexpr float   kModelOutputScale     = 0.32083380222320557f;
    constexpr int32_t kModelOutputZeroPoint = 50;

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
    constexpr ModelBuffer kModelBuffers[5] = {
        {0, 512, 0, 3, "c1_Conv + Add"},
        {0, 256, 5, 6, "pw_Conv"},
        {256, 128, 4, 5, "dw_Conv"},
        {512, 512, 1, 2, "c2_Conv"},
        {512, 128, 3, 4, "MaxPool"}
    };

    namespace model_detail {

        // [0] Conv c1_Conv <- input
        // 3-bit palette, one table per channel of 8: 27 index bytes + 64 table bytes, against 72 as int8; 12 of 72 codes moved.
        constexpr uint8_t c1_Conv_palette_indices[27] = {
             64,  83,  31, 193, 154,  20, 223, 104, 107,  11, 247,  37, 196,  38, 177, 234,
            192, 206, 200,  79, 119, 102, 192, 183,  70, 192, 179
        };
        constexpr int8_t c1_Conv_palette_values[64] = {
            -122,  -97,    8,   37,   48,   61,   85,  107,
            -112,  -75,  -65,  -60,   65,   67,  121,  127,
             -93,  -71,  -37,   19,   41,   53,  118,  127,
            -127,  -64,  -51,   18,   68,   94,  101,  127,
             -54,   20,   42,   56,   89,  104,  114,  127,
            -127,  -91,  -21,    0,   20,   23,   34,  104,
             -96,  -67,   34,   36,   52,   68,   81,  127,
            -127,  -96,  -28,   -1,   32,   59,   84,  105
        };
        constexpr tinymind::Requantizer<int32_t, int8_t> c1_Conv_requantizers[8] = {
            {1223013959, 9, -128, -128, 127}, {1523593256, 10, -128, -128, 127}, {1077312074, 9, -128, -128, 127},
            {1689086850, 9, -128, -128, 127}, {1797262620, 9, -128, -128, 127}, {1221314614, 9, -128, -128, 127},
            {1397797218, 9, -128, -128, 127}, {1635708787, 9, -128, -128, 127}
        };
        typedef tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, 8, 8, 1, 3, 3, 1, 1, 8, 1, 1, 1, 1, 3, true, 8> c1_Conv_type;
        constexpr c1_Conv_type c1_Conv_layer = {{c1_Conv_palette_indices, c1_Conv_palette_values}, kc1_Conv_Biases, -128, c1_Conv_requantizers};
        static_assert(c1_Conv_type::OutputSize == 512, "c1_Conv: output size");

        // [1] Conv c2_Conv <- c1_Conv
        // 3-bit palette, one table per channel of 8: 216 index bytes + 64 table bytes, against 576 as int8; 548 of 576 codes moved.
        constexpr uint8_t c2_Conv_palette_indices[216] = {
             51,  72, 236,  70, 218, 100,  99, 102,  96, 105, 149,  84, 181, 149, 145, 112,
             53,   0, 150,   9, 109, 253,   9, 188, 220,  25, 203, 113, 231,  94, 115,  53,
            164,  22,  60,  41,  74,  21,  34,  87, 196, 110,  79, 169, 233, 243, 124, 197,
            106,  21, 249,  45, 172, 248,  42, 185,  38,  77, 134, 220, 170,  34,  89, 134,
            217,  38, 169, 165,  45, 249,  68, 168, 154, 185, 211, 183,  56, 180,  73, 238,
            177,  75,  46, 180,  96, 210,  97,  93,  55, 209,  51,  20, 214, 126, 194, 235,
             78, 146, 181, 137,  40, 123,  65, 230,  32, 109,  82, 105, 151,  72, 109, 154,
            225, 182,  89, 195,  93, 177,  98,  43, 131, 107, 218, 123,  52, 199, 206, 100,
            213, 105,  56,  94,  55, 139, 215,  39,  50, 162, 245,  74, 107,  58, 171, 234,
            156,  33,  10,  75,  39,   8, 150, 242, 228,  89, 214, 195, 202,  87, 128,  68,
             90,   3,  46, 122, 107,  75,  92, 191, 146,  43,  52,   6, 232, 179,   3,  72,
            127,  73, 153, 191, 111, 230, 227,  70, 202, 182,  41, 253, 119,  89,  57,  78,
            154,  87,  84,  74, 216, 177,   1, 200,  75, 207, 102, 174,  74, 216, 241, 156,
            149,   9, 178, 217,  41,  45, 198,  97
        };
        constexpr int8_t c2_Conv_palette_values[64] = {
             -59,  -36,  -14,    5,   36,   58,   87,  113,
            -113,  -82,  -61,  -29,   -8,   11,   31,   58,
             -84,  -54,  -28,   -1,   22,   41,   67,  116,
            -121,  -89,  -56,  -26,    3,   25,   56,   87,
            -115,  -84,  -51,  -25,   -4,   19,   48,   84,
            -105,  -71,  -30,    4,   29,   63,   90,  126,
            -116,  -78,  -37,  -19,    8,   30,   53,   79,
             -66,  -25,    3,   20,   37,   61,   86,  127
        };
        constexpr tinymind::Requantizer<int32_t, int8_t> c2_Conv_requantizers[8] = {
            {1115667282, 8, -128, -128, 127}, {1084604887, 10, -128, -128, 127}, {1312256952, 8, -128, -128, 127},
            {1499176406, 11, -128, -128, 127}, {1852578656, 11, -128, -128, 127}, {1575148535, 11, -128, -128, 127},
            {1953813635, 9, -128, -128, 127}, {1877412341, 9, -128, -128, 127}
        };
        typedef tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, 8, 8, 8, 3, 3, 1, 1, 8, 1, 1, 1, 1, 3, true, 8> c2_Conv_type;
        constexpr c2_Conv_type c2_Conv_layer = {{c2_Conv_palette_indices, c2_Conv_palette_values}, kc2_Conv_Biases, -128, c2_Conv_requantizers};
        static_assert(c2_Conv_type::OutputSize == 512, "c2_Conv: output size");

        // [2] Add Add <- c1_Conv, c2_Conv
        typedef tinymind::QAdd<int8_t, int8_t, int8_t, 512> Add_type;
        constexpr Add_type Add_layer = {-128, -128, 20, 1372513161, 2, 1073741824, 0, {1990989998, 19, -128, -128, 127}};

        // [3] MaxPool MaxPool <- Add
        typedef tinymind::QMaxPool2D<int8_t, 8, 8, 8, 2, 2, 2, 2> MaxPool_type;
        constexpr MaxPool_type MaxPool_layer = {};
        static_assert(MaxPool_type::OutputSize == 128, "MaxPool: output size");

        // [4] DepthwiseConv dw_Conv <- MaxPool
        // 3-bit palette, one table per channel of 8: 27 index bytes + 64 table bytes, against 72 as int8; 16 of 72 codes moved.
        constexpr uint8_t dw_Conv_palette_indices[27] = {
            243,  32, 117, 113, 212,  49, 189,  74, 249, 131,  70, 152, 167, 116,  12,  78,
            238,  36, 229,  87, 145, 254, 137, 153, 139, 118,  43
        };
        constexpr int8_t dw_Conv_palette_values[64] = {
            -127,  -30,  -25,  -20,   16,   49,   90,  104,
            -127,  -99,  -91,  -13,    2,   66,   76,   87,
            -106,  -60,  -33,  -21,   -2,   61,  112,  127,
             -99,  -66,  -43,  -31,  -12,   11,   66,  127,
             -61,  -29,  -21,   -8,   57,  107,  122,  127,
            -127, -101,  -95,  -54,  -33,  -13,   63,  126,
            -127,  -79,   -1,   21,   63,   72,  107,  113,
             -51,  -27,  -12,   -1,   48,   63,   87,  127
        };
        constexpr tinymind::Requantizer<int32_t, int8_t> dw_Conv_requantizers[8] = {
            {1313265133, 7, -128, -128, 127}, {1966709800, 9, -128, -128, 127}, {2132588349, 8, -128, -128, 127},
            {1373839068, 7, -128, -128, 127}, {1226852937, 7, -128, -128, 127}, {1769861063, 9, -128, -128, 127},
            {2032657621, 8, -128, -128, 127}, {1201689121, 7, -128, -128, 127}
        };
        typedef tinymind::QDepthwiseConv2DPalettized<int8_t, int32_t, int8_t, 4, 4, 8, 3, 3, 1, 1, 1, 1, 1, 1, 3, true, 8> dw_Conv_type;
        constexpr dw_Conv_type dw_Conv_layer = {{dw_Conv_palette_indices, dw_Conv_palette_values}, kdw_Conv_Biases, -128, dw_Conv_requantizers};
        static_assert(dw_Conv_type::OutputSize == 128, "dw_Conv: output size");

        // [5] Conv pw_Conv <- dw_Conv
        // 3-bit palette, one table per channel of 8: 48 index bytes + 128 table bytes, against 128 as int8; 0 of 128 codes moved.
        constexpr uint8_t pw_Conv_palette_indices[48] = {
             11, 118, 108, 200,  95,  11,  79, 139,  14,  45,  97, 124, 196,  39, 229, 104,
             29,  13, 211, 170,  88, 119, 224,  98,  43, 139,  30, 206, 136, 202,  71,  64,
            253, 143,  14, 141, 204,  94, 140, 152, 133,  95,  48,  47,  94, 213,  14, 204
        };
        constexpr int8_t pw_Conv_palette_values[128] = {
            -117,  -11,   22,   44,   50,   68,  101,  127,
             -91,  -72,  -31,   15,   35,   66,   96,  127,
            -127,  -52,  -35,  -22,    4,   20,   32,   85,
             -49,  -21,   -3,    9,   20,   43,  111,  127,
            -127, -102, -101,  -95,  -39,   -2,   13,   38,
            -127,  -66,  -28,  -23,   16,   43,  102,    0,
             -79,  -26,   25,   33,   47,   80,  120,  127,
             -99,   -4,   49,   50,   63,   82,  101,  127,
            -127, -104,  -26,  -14,   -7,   20,   45,   70,
            -127,  -39,   21,   49,   57,   58,  122,    0,
            -127,  -38,  -21,  -12,   11,   41,   54,   59,
            -127,  -45,  -37,  -36,    7,   23,   32,   59,
            -127,  -71,  -46,  -33,   22,   23,   76,  100,
            -127, -118,  -62,  -27,  -18,   -4,   25,   86,
            -121,  -98,  -83,  -76,  -48,  -14,   76,  127,
            -127, -111,  -74,   41,   47,   62,   64,   90
        };
        constexpr tinymind::Requantizer<int32_t, int8_t> pw_Conv_requantizers[16] = {
            {1110908696, 6, -128, -128, 127}, {1797043519, 7, -128, -128, 127}, {1573853700, 6, -128, -128, 127},
            {1780047226, 7, -128, -128, 127}, {1097553974, 8, -128, -128, 127}, {2009775858, 7, -128, -128, 127},
            {1463569653, 7, -128, -128, 127}, {1387065814, 7, -128, -128, 127}, {1205505734, 6, -128, -128, 127},
            {1940666946, 7, -128, -128, 127}, {1077167233, 6, -128, -128, 127}, {1317541903, 6, -128, -128, 127},
            {1805791928, 7, -128, -128, 127}, {1921967464, 7, -128, -128, 127}, {1713489867, 7, -128, -128, 127},
            {1461158728, 7, -128, -128, 127}
        };
        typedef tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, 4, 4, 8, 1, 1, 1, 1, 16, 0, 0, 0, 0, 3, true, 8> pw_Conv_type;
        constexpr pw_Conv_type pw_Conv_layer = {{pw_Conv_palette_indices, pw_Conv_palette_values}, kpw_Conv_Biases, -128, pw_Conv_requantizers};
        static_assert(pw_Conv_type::OutputSize == 256, "pw_Conv: output size");

        // [6] Dense fc_Gemm <- pw_Conv
        // 3-bit palette, one table per channel of 8: 960 index bytes + 80 table bytes, against 2560 as int8; 2378 of 2560 codes moved.
        constexpr uint8_t fc_Gemm_palette_indices[960] = {
            177, 104, 196, 142, 184, 155, 170, 186, 173, 182, 212, 156, 172, 201,   4, 174,
             89, 170, 168, 216, 195, 138,  71, 171, 198,  90, 117, 147,  70,   9, 140, 203,
              3, 141, 203, 173, 121,  59, 180,  53, 220, 109, 173, 216, 109,  54, 214, 154,
            143,  56, 236, 150,  89,  37, 197, 104, 141, 178, 181,  25, 116, 168, 252, 121,
            204, 228, 174,  73,  22, 178, 201, 108,  57,  27, 140,  53, 203,  36, 203,  90,
            150, 215,  98, 164, 149, 106, 172,  54,  75,  92, 150, 184, 197, 182, 217, 109,
             89, 151, 130, 113,  61,  53, 141,  70, 164, 114,  70, 218, 137,  88, 164,  73,
            180, 145, 146, 185,  83, 169, 200, 108, 146,  38, 164, 117, 196,  93, 122,  56,
            164, 114,  90, 229, 132, 216,  20,  78,  36, 194, 177,  72, 235,  49, 182, 196,
            105, 200, 140, 138,  50,  90, 133, 198,   4, 174,  66, 162, 169, 216,  68, 110,
             53,  28, 140,  86, 187, 201, 182,  85, 142, 168, 130, 141, 183,  92,  53, 151,
             11, 113, 203, 109, 170, 216, 124, 210, 196, 210, 165, 216,  84, 198,  50, 225,
            175,  56, 164, 178,  84, 155, 146,  73,  36, 158,  91, 166, 135,  88,  85, 147,
             67, 217, 105,  88, 100,  78, 183,  83,  90, 169, 131, 145, 223, 118,  86, 169,
            131, 145, 204, 246, 143, 185, 163, 202,  91, 190,  56, 168, 171,  25,  58, 150,
            169, 235, 165, 143,  75, 235, 196, 216,  60, 110, 178, 136, 173,  59, 218, 233,
            216, 252, 150, 185, 163, 169, 202, 118, 118,  41, 180, 146,  91, 173,  61, 169,
             20,  57, 219,  21, 179, 216, 197, 250, 233,  20, 148, 232, 198,  55,  75,  92,
            143, 171,  99, 213, 216, 245, 123, 187, 251, 222, 127, 255, 131, 234, 149, 167,
             51, 154, 149,  88, 189,  90, 200, 213,  79,  43,  36, 178,  89,  93, 142,  74,
            165, 146,  86, 220, 167, 200, 227, 202,  69, 180, 145,  88,  99, 113, 184, 140,
            188, 235, 164,  78,  63, 245, 126,  41, 203, 117,  78, 246, 146,  56, 230, 182,
            232, 156, 182, 218, 245,  90, 217,  19, 239,  72, 110, 251, 106,  77, 178,  88,
            181,  90, 218, 140,  91, 187, 196, 154,  93, 246, 148, 217, 149,  86,  77,  46,
            141, 203, 116, 146,  73, 229, 142, 202, 172, 114, 182, 147, 122,  41, 210, 173,
             93, 246, 123,  41, 178, 213,  74, 238, 209, 249,  53, 146, 189, 220, 153,  89,
            173, 122,  92, 173, 184, 203,  44, 154,  90, 235, 213, 201,  85, 118, 216, 229,
            178,  89, 156, 206,  73, 116, 175, 104, 245, 182, 215,  43, 169, 218,  94, 206,
            181, 153, 137,  90, 166,  83,  53, 154, 202, 251, 126, 179,  71, 115, 118, 187,
            212, 146,  91, 182, 137,  88, 132, 142,  55,  35, 171,  75, 203, 178,  87,  54,
            149, 102, 140, 110,  72,  99, 165, 104, 101, 143,  50,  80, 124, 169, 116,  93,
             79,  38, 116, 216, 206,  90, 219, 213, 139,  57,  44, 174,  71,  35, 138,  86,
            196, 170, 183, 164, 140, 214, 155, 174,  57,  91, 135,  55,  68, 234, 183, 245,
             86,  41, 164, 114,  77, 166,  90, 169, 138, 113,  90, 246, 115,  57, 251, 146,
             75,  53, 118,  41, 107, 117, 202, 174, 110,  56,  92, 118,  86,  91,  85,  70,
            180,  50,  58,  83, 122,  57,  43,  81,  58, 212,  93,  41, 123,  57,  76, 150,
             73,  54,  74,  73, 166,  82,  68, 200,  82,  73,  36,  82,  87,  23, 106, 113,
             74, 102,  55,   9,  90,  53,  59,  30, 112, 182, 138,  73, 180,  98, 134, 182,
            106, 109, 178, 145, 141,  40, 219, 141,  55,  36,  85,  25,  90,  76, 202, 109,
            139,   8, 125, 154,  86,  11, 136,  72, 212, 114,  40, 210, 180,  86, 163, 113,
            201,  98, 176, 215,  13, 110,  87,  41,  24, 151, 129,   8, 173, 181, 203,  70,
             76, 174,  68, 146, 169, 216, 213, 186, 198, 226, 170, 214, 197, 174, 199, 171,
            155,  41, 155, 218, 107, 118, 155,  59, 189, 218, 235, 246, 205, 106, 157, 150,
            201, 165, 208, 234, 229, 154, 216, 235, 182, 203,  76, 150,  91, 109, 150,  75,
             77, 182, 107, 118, 173, 203,  61, 178,  72, 235, 203, 107,  61, 179,  68, 233,
            125, 187, 147, 117, 204, 182, 119,  75,  60, 154, 219, 158, 123,  43, 173, 186,
            221, 182, 118, 202, 173, 183,  75, 157, 234, 250, 182, 179,  86,  90, 117, 203,
            195, 137, 205, 117, 171,  90, 236, 178,  86, 236, 123, 169, 219, 209, 237, 119,
            210, 235,  62, 183,  91, 156, 216, 219,  84, 141, 204, 236, 181, 203,  52, 173,
            216, 115, 209, 187, 212, 242, 107, 190, 127,  43, 203, 217, 220, 254, 202, 106,
            125, 182, 214, 147, 209, 201,  85, 246,  93, 188, 153,  59,  93, 122, 221, 181,
            219, 120, 158, 183,  88,  92, 141,  91, 125, 146, 219, 173, 140, 216,  53, 114,
            186, 139, 206,  73,  76, 147,  89, 244, 123,  25, 204, 178,  93, 238, 210, 106,
            198, 183,  73,  20, 141, 235,  36,  86, 205, 181, 145,  74, 124, 146,  56, 220,
            238, 250, 182, 183, 210, 219, 189, 107,  77, 146, 221, 117, 215, 235,  62, 187,
             91,  45, 236, 123,  38, 207,  70, 234, 183, 107, 165, 210, 203, 181, 214, 107,
             30, 151, 217, 173, 182,  90, 222,  91, 107,  87, 182, 107, 126, 255,  93, 250,
            143,  61, 100, 182,  93, 174, 151, 203, 213, 214, 237, 182, 155,  75, 205, 150,
             93, 118, 181, 219, 189, 218, 237, 111, 174, 106, 172, 247,  86, 189, 206, 235,
            165, 242, 215, 188, 154,  43, 251, 209, 221,  62, 210, 218, 205, 182, 201,  28
        };
        constexpr int8_t fc_Gemm_palette_values[80] = {
            -115,  -69,  -46,  -22,   -7,   10,   31,   91,
             -93,  -55,  -26,   -9,    4,   23,   49,   94,
             -98,  -60,  -37,  -20,   -3,   13,   28,   46,
            -112,  -68,  -46,  -23,   -7,    6,   20,   45,
            -127,  -62,  -33,  -18,   -3,    6,   19,   39,
            -112,  -61,  -29,  -11,    2,   16,   32,   60,
             -97,  -54,  -25,   -6,    9,   26,   52,  122,
            -127,  -76,  -41,  -24,  -10,    3,   19,   43,
            -120,  -79,  -50,  -27,  -10,    2,   17,   42,
            -127,  -75,  -52,  -31,  -17,   -2,   10,   25
        };
        constexpr tinymind::Requantizer<int32_t, int8_t> fc_Gemm_requantizers[10] = {
            {1438750700, 9, 50, -128, 127}, {1438107800, 9, 50, -128, 127}, {1612792698, 9, 50, -128, 127},
            {1551283652, 9, 50, -128, 127}, {1279732126, 8, 50, -128, 127}, {1685203612, 9, 50, -128, 127},
            {1417806567, 9, 50, -128, 127}, {1080739892, 8, 50, -128, 127}, {1555304819, 9, 50, -128, 127},
            {2086414848, 9, 50, -128, 127}
        };
        typedef tinymind::QDensePalettized<int8_t, int32_t, int8_t, 256, 10, 3, true, 8> fc_Gemm_type;
        constexpr fc_Gemm_type fc_Gemm_layer = {{fc_Gemm_palette_indices, fc_Gemm_palette_values}, kfc_Gemm_Biases, -128, fc_Gemm_requantizers};
        static_assert(fc_Gemm_type::OutputLength == 10, "fc_Gemm: output size");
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
        model_detail::c1_Conv_layer.forward(input, (arena + 0));
        hook.after(0, (arena + 0), 512);
        hook.before(1);
        model_detail::c2_Conv_layer.forward((arena + 0), (arena + 512));
        hook.after(1, (arena + 512), 512);
        hook.before(2);
        model_detail::Add_layer.forward((arena + 0), (arena + 512), (arena + 0));
        hook.after(2, (arena + 0), 512);
        hook.before(3);
        model_detail::MaxPool_layer.forward((arena + 0), (arena + 512));
        hook.after(3, (arena + 512), 128);
        hook.before(4);
        model_detail::dw_Conv_layer.forward((arena + 512), (arena + 256));
        hook.after(4, (arena + 256), 128);
        hook.before(5);
        model_detail::pw_Conv_layer.forward((arena + 256), (arena + 0));
        hook.after(5, (arena + 0), 256);
        hook.before(6);
        model_detail::fc_Gemm_layer.forward((arena + 0), output);
        hook.after(6, output, 10);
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
            model_detail::c1_Conv_layer.forward(input, (arena + 0));
            break;
        }
        case 1:
        {
            model_detail::c2_Conv_layer.forward((arena + 0), (arena + 512));
            break;
        }
        case 2:
        {
            model_detail::Add_layer.forward((arena + 0), (arena + 512), (arena + 0));
            break;
        }
        case 3:
        {
            model_detail::MaxPool_layer.forward((arena + 0), (arena + 512));
            break;
        }
        case 4:
        {
            model_detail::dw_Conv_layer.forward((arena + 512), (arena + 256));
            break;
        }
        case 5:
        {
            model_detail::pw_Conv_layer.forward((arena + 256), (arena + 0));
            break;
        }
        case 6:
        {
            model_detail::fc_Gemm_layer.forward((arena + 0), output);
            break;
        }
        default:
            break;
        }
    }
    constexpr std::size_t kModelWeightBytes = 1678;
} // namespace palette
} // namespace digits
