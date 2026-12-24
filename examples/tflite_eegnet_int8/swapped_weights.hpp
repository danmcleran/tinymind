/**
* Copyright (c) 2026 Dan McLeran
*
* GENERATED FILE - do not edit by hand. Regenerate via tinymind_import_tflite.
*/
#pragma once

#include <cstddef>
#include <cstdint>

namespace eegnet_swapped {
    // Activation calibration per tensor.
    constexpr float   kserving_default_keras_tensor_16_0_Scale     = 0.03921568766236305f;
    constexpr int32_t kserving_default_keras_tensor_16_0_ZeroPoint = -1;
    constexpr float   kfunctional_1_1_spatial_1_convolution1_Scale     = 0.0776735469698906f;
    constexpr int32_t kfunctional_1_1_spatial_1_convolution1_ZeroPoint = 6;
    constexpr float   kfunctional_1_1_temporal_1_BiasAdd_functional_1_1_temporal_1_depthwise_functional_1_1_temporal_1_Squeeze1_Scale     = 0.43069449067115784f;
    constexpr int32_t kfunctional_1_1_temporal_1_BiasAdd_functional_1_1_temporal_1_depthwise_functional_1_1_temporal_1_Squeeze1_ZeroPoint = 37;
    constexpr float   ktfl_quantize_Scale     = 0.15548498928546906f;
    constexpr int32_t ktfl_quantize_ZeroPoint = -122;
    constexpr float   kfunctional_1_1_average_pooling2d_2_1_AvgPool_Scale     = 0.15548498928546906f;
    constexpr int32_t kfunctional_1_1_average_pooling2d_2_1_AvgPool_ZeroPoint = -122;
    constexpr float   kfunctional_1_1_separable_1_separable_conv2d_depthwise1_Scale     = 1.0867034196853638f;
    constexpr int32_t kfunctional_1_1_separable_1_separable_conv2d_depthwise1_ZeroPoint = -3;
    constexpr float   kfunctional_1_1_separable_1_BiasAdd_functional_1_1_separable_1_separable_conv2d_functional_1_1_separable_1_Squeeze1_Scale     = 0.5622137784957886f;
    constexpr int32_t kfunctional_1_1_separable_1_BiasAdd_functional_1_1_separable_1_separable_conv2d_functional_1_1_separable_1_Squeeze1_ZeroPoint = 25;
    constexpr float   ktfl_quantize1_Scale     = 0.22985516488552094f;
    constexpr int32_t ktfl_quantize1_ZeroPoint = -124;
    constexpr float   kfunctional_1_1_average_pooling2d_3_1_AvgPool_Scale     = 0.22985516488552094f;
    constexpr int32_t kfunctional_1_1_average_pooling2d_3_1_AvgPool_ZeroPoint = -124;
    constexpr float   kfunctional_1_1_flatten_1_1_Reshape_Scale     = 0.22985516488552094f;
    constexpr int32_t kfunctional_1_1_flatten_1_1_Reshape_ZeroPoint = -124;
    constexpr float   kfunctional_1_1_dense_1_MatMul_functional_1_1_dense_1_BiasAdd_Scale     = 0.06730647385120392f;
    constexpr int32_t kfunctional_1_1_dense_1_MatMul_functional_1_1_dense_1_BiasAdd_ZeroPoint = 11;
    constexpr float   kStatefulPartitionedCall_1_0_Scale     = 0.00390625f;
    constexpr int32_t kStatefulPartitionedCall_1_0_ZeroPoint = -128;

    // Conv conv0 (reads the model's input)
    constexpr float   kconv0_InputScale      = 0.03921568766236305f;
    constexpr int32_t kconv0_InputZeroPoint  = -1;
    constexpr float   kconv0_OutputScale     = 0.0776735469698906f;
    constexpr int32_t kconv0_OutputZeroPoint = 6;
    constexpr std::size_t kconv0_InputHeight = 107;
    constexpr std::size_t kconv0_InputWidth = 1;
    constexpr std::size_t kconv0_InputChannels = 38;
    constexpr std::size_t kconv0_KernelHeight = 1;
    constexpr std::size_t kconv0_KernelWidth = 1;
    constexpr std::size_t kconv0_StrideH = 1;
    constexpr std::size_t kconv0_StrideW = 1;
    constexpr std::size_t kconv0_NumFilters = 16;
    constexpr std::size_t kconv0_PadTop = 0;
    constexpr std::size_t kconv0_PadLeft = 0;
    constexpr std::size_t kconv0_PadBottom = 0;
    constexpr std::size_t kconv0_PadRight = 0;
    constexpr std::size_t kconv0_OutputHeight = 107;
    constexpr std::size_t kconv0_OutputWidth = 1;
    constexpr bool kconv0_PerChannel = true;
    constexpr float kconv0_WeightScales[16] = { 0.0026546588633209467f, 0.0040107653476297855f, 0.0034364890307188034f, 0.0033238267060369253f, 0.0034507508389651775f, 0.0034797522239387035f, 0.003397727617993951f, 0.004349725320935249f, 0.002398841781541705f, 0.0034952531568706036f, 0.003227346809580922f, 0.004406186286360025f, 0.002591455355286598f, 0.002570915501564741f, 0.002585758687928319f, 0.002914107171818614f };
    constexpr int32_t kconv0_Multipliers[16] = {
        1473653038, 1113227131, 1907662250, 1845121191, 1915579259, 1931678495,
        1886145032, 1207308785, 1331643974, 1940283366, 1791563314, 1222980078,
        1438567535, 1427165461, 1435405204, 1617677867
    };
    constexpr int32_t kconv0_Shifts[16] = {
            9,     8,     9,     9,     9,     9,     9,     8,     9,     9,     9,     8,
            9,     9,     9,     9
    };
    constexpr int8_t kconv0_Weights[608] = {
          102,   -53,    -3,     9,   -69,  -127,   -11,   -47,   -51,    39,   -43,    38,
          -35,   -26,   -12,   -13,    55,   -85,   119,    21,    43,   -62,    72,    88,
           14,   -57,    31,    -3,    78,    34,   -41,    92,    30,    38,    95,  -123,
          -20,   -31,    -5,    24,    56,    -5,     6,   127,    23,    16,    27,    48,
          -39,    13,    -4,    24,   -17,    24,    16,   -47,   -31,   -38,   -46,    -9,
           27,   -25,    20,   -22,     7,   -58,   -57,   -38,    30,   -36,   -57,   -49,
          -53,     3,   -14,    84,   -18,   -75,   -51,    63,    75,  -100,    54,    47,
           -3,    22,    43,     2,   -34,    22,   -27,  -127,    -7,    17,   -44,   -66,
          -39,    29,    -4,   -47,    31,    42,   -26,    49,    35,    70,     1,    49,
          -47,    16,   -38,    21,     7,    28,     9,    34,    88,    -5,    30,    91,
           35,    50,   -19,    34,    19,    14,   -39,    20,   -48,    29,   -23,   -58,
           72,    -5,    -5,   -34,    37,   -61,    33,    34,   -11,    52,  -127,   -53,
          -30,   -25,   -59,    50,  -111,   -46,    15,    15,    10,    34,    66,    18,
           44,   127,   -38,   -46,   -83,   -39,   -60,   -16,   -28,    22,    27,   -49,
          -15,   -40,   -12,   -26,   -42,    59,    90,    49,    48,   -89,   -66,    13,
          -25,    38,     7,   -39,    13,    12,   -16,    42,    10,    23,   -70,   -74,
          127,    81,   -64,    64,    24,   -26,   -29,     4,   -23,   -57,    -3,    46,
          -11,     8,     5,     7,   -55,    29,     6,    22,   -48,    57,   -98,    12,
          -43,   -35,   -22,    65,    31,   -25,    29,   -20,    -6,   -27,   -19,    17,
           15,     0,  -108,    42,    -7,    10,   -13,     7,   -37,   -40,     2,  -110,
          -29,   -13,    24,  -127,    -7,    85,    79,    -9,    33,   -74,    -4,   -10,
           13,   -21,   -27,    39,    25,     9,    31,    44,    -2,    49,   -42,   -85,
           19,    38,    -7,   127,    21,    36,    -9,    69,    30,   -16,     1,     8,
           46,    19,     7,    18,   -27,   -30,     8,    21,   -56,    35,    -9,   -13,
           -7,    -8,    -8,   -18,   -18,    37,   -13,   -38,    18,     7,    -8,   -14,
           32,    53,    27,  -101,   -38,   -27,    59,    77,   -17,    30,    18,     3,
           69,  -107,   -15,   -54,   -40,    71,   -72,    40,   113,   -51,    28,    -6,
         -109,   103,   -44,    51,   -67,    85,    95,   100,   -78,  -127,   -95,    21,
           25,  -107,    80,   -31,   -11,    47,    -7,     4,   -59,    55,   -31,    14,
           15,     9,    -1,  -112,   -48,   -10,    34,    14,   -41,    38,   -25,    36,
          -34,    25,    25,    42,    29,   -19,    29,   -36,   -56,   -65,   -28,     9,
           23,    -3,   -20,   -98,   -40,    48,    77,   127,    55,   -70,     4,    36,
           30,   -95,    46,   -35,   -66,     6,    54,   -22,    -9,    -4,   -39,   -51,
          -73,    40,   -46,    60,    51,   -73,    24,   -13,    -4,     5,    87,    12,
           93,    -3,    24,   -12,    39,    -9,    46,   -57,    -8,  -127,   -25,     4,
           48,    22,   -33,    -4,    36,     0,    17,     9,   -47,    33,    -4,    -7,
            4,   -36,   -25,    17,     9,   -39,   -21,     5,    28,    25,   -23,   -45,
           -3,    41,     1,    41,    58,    16,    29,    13,    85,   -43,    23,  -127,
           -1,   -91,    44,    94,   -46,   -55,   111,   -72,   -59,    69,    28,    47,
          -37,   -27,    -2,    66,   -17,  -114,    36,   -41,    -2,    39,    48,    81,
          -55,    55,   -34,   -69,  -127,   -71,    90,    25,   -42,    66,  -112,   -33,
           -3,    25,   -28,   122,    22,     0,   -43,    32,    35,   -29,    47,     3,
          -44,    -5,    43,    54,   -94,    96,    79,  -112,   -20,   -20,    40,    93,
         -127,   -32,   -82,    45,    47,     2,    69,   -53,    15,   -70,    86,   -71,
          112,    50,    71,    -8,   -73,     1,    -4,    66,   127,   -38,    55,    93,
          -12,   -90,   -64,   -71,   -40,    12,   -65,  -112,    62,   -67,   -39,    30,
           55,   103,   -12,   -16,    -2,    43,     0,   113,    80,   -12,   -47,   -72,
           30,   -48,    75,     5,    11,  -110,    25,   -10,    15,    30,     4,   -27,
           47,   -26,     2,    15,     9,    15,   -67,    -3,    76,   -52,   -82,    94,
           38,    37,   -11,  -127,    10,    60,    66,   -60,   -93,  -101,   -18,    62,
           66,   -94,   -16,    84,   -71,   -11,    55,    -5
    };
    constexpr bool kconv0_HasBias = true;
    constexpr int32_t kconv0_Biases[16] = {
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0
    };

    // DepthwiseConv dwconv1 (reads conv0)
    constexpr float   kdwconv1_InputScale      = 0.0776735469698906f;
    constexpr int32_t kdwconv1_InputZeroPoint  = 6;
    constexpr float   kdwconv1_OutputScale     = 0.43069449067115784f;
    constexpr int32_t kdwconv1_OutputZeroPoint = 37;
    constexpr std::size_t kdwconv1_InputHeight = 107;
    constexpr std::size_t kdwconv1_InputWidth = 1;
    constexpr std::size_t kdwconv1_InputChannels = 16;
    constexpr std::size_t kdwconv1_KernelHeight = 43;
    constexpr std::size_t kdwconv1_KernelWidth = 1;
    constexpr std::size_t kdwconv1_StrideH = 1;
    constexpr std::size_t kdwconv1_StrideW = 1;
    constexpr std::size_t kdwconv1_NumFilters = 16;
    constexpr std::size_t kdwconv1_PadTop = 21;
    constexpr std::size_t kdwconv1_PadLeft = 0;
    constexpr std::size_t kdwconv1_PadBottom = 21;
    constexpr std::size_t kdwconv1_PadRight = 0;
    constexpr std::size_t kdwconv1_OutputHeight = 107;
    constexpr std::size_t kdwconv1_OutputWidth = 1;
    constexpr bool kdwconv1_PerChannel = true;
    constexpr float kdwconv1_WeightScales[16] = { 0.010419539175927639f, 0.006373846437782049f, 0.003506480250507593f, 0.005027660168707371f, 0.00951811671257019f, 0.005121291149407625f, 0.0017281211912631989f, 0.00164706667419523f, 0.01562650501728058f, 0.02188219130039215f, 0.006478893104940653f, 0.013524724170565605f, 0.002120459219440818f, 0.0014604321913793683f, 0.0067233252339065075f, 0.0061637116596102715f };
    constexpr int32_t kdwconv1_Multipliers[16] = {
        2066103911, 1263878261, 1390609016, 1993882486, 1887359684, 2031014902,
        1370685552, 1306395931, 1549299954, 1084762010, 1284708100, 1340917531,
        1681874414, 1158363959, 1333176864, 1222210364
    };
    constexpr int32_t kdwconv1_Shifts[16] = {
            9,     9,    10,    10,     9,    10,    11,    11,     8,     7,     9,     8,
           11,    11,     9,     9
    };
    constexpr int8_t kdwconv1_Weights[688] = {
           45,    41,    20,    17,    17,    13,    10,    -4,   -10,   -19,   -35,   -26,
          -29,   -38,   -37,   -51,   -40,   -14,   -10,    -3,     5,   -16,    19,    79,
          124,   127,    99,    77,    75,    74,    65,    18,    -5,    -8,   -20,   -49,
          -75,   -77,   -72,   -75,   -55,   -51,   -51,    45,    41,    20,    17,    17,
           13,    10,    -4,   -10,   -19,   -35,   -26,   -29,   -38,   -37,   -51,   -40,
          -14,   -10,    -3,     5,   -16,    19,    79,   124,   127,    99,    77,    75,
           74,    65,    18,    -5,    -8,   -20,   -49,   -75,   -77,   -72,   -75,   -55,
          -51,   -51,    44,    28,    28,    25,    14,     3,   -10,   -41,   -66,   -65,
          -77,   -72,   -62,   -55,   -33,   -28,    -8,     4,     5,    22,    32,    35,
           34,    19,    19,    10,    -3,    -6,     0,    -1,   -11,     0,    15,    37,
           65,    98,   127,   123,   104,    82,    55,    21,   -16,    44,    28,    28,
           25,    14,     3,   -10,   -41,   -66,   -65,   -77,   -72,   -62,   -55,   -33,
          -28,    -8,     4,     5,    22,    32,    35,    34,    19,    19,    10,    -3,
           -6,     0,    -1,   -11,     0,    15,    37,    65,    98,   127,   123,   104,
           82,    55,    21,   -16,  -127,  -126,  -117,  -108,   -84,   -56,   -39,   -21,
           -2,     5,    12,    27,    35,    39,    39,    30,    33,    51,    49,    21,
           23,    11,    20,    21,    29,    19,    16,     7,    -9,   -47,   -35,     1,
           30,    60,    56,    38,    33,    38,    48,    20,     8,   -18,   -24,  -127,
         -126,  -117,  -108,   -84,   -56,   -39,   -21,    -2,     5,    12,    27,    35,
           39,    39,    30,    33,    51,    49,    21,    23,    11,    20,    21,    29,
           19,    16,     7,    -9,   -47,   -35,     1,    30,    60,    56,    38,    33,
           38,    48,    20,     8,   -18,   -24,   -48,   -56,   -54,   -70,   -92,  -102,
         -122,  -127,  -110,   -92,   -69,   -60,   -49,   -42,   -25,   -17,   -10,    -3,
            7,     8,    12,    24,    13,     9,    12,     7,    -3,    -7,    -9,   -16,
          -14,   -12,   -24,   -34,   -21,   -18,   -14,   -17,    -8,   -20,   -38,   -49,
          -57,   -48,   -56,   -54,   -70,   -92,  -102,  -122,  -127,  -110,   -92,   -69,
          -60,   -49,   -42,   -25,   -17,   -10,    -3,     7,     8,    12,    24,    13,
            9,    12,     7,    -3,    -7,    -9,   -16,   -14,   -12,   -24,   -34,   -21,
          -18,   -14,   -17,    -8,   -20,   -38,   -49,   -57,    13,    15,    12,    11,
            8,     5,     4,     4,    -2,   -14,    -3,    -4,    -9,    -4,   -11,     2,
            6,     1,   -10,    -8,    10,    23,    -2,    -4,    -5,     0,   -11,   -35,
          -36,    10,    81,    92,    45,   -42,  -122,  -127,   -76,   -41,   -11,    17,
           46,    63,    68,    13,    15,    12,    11,     8,     5,     4,     4,    -2,
          -14,    -3,    -4,    -9,    -4,   -11,     2,     6,     1,   -10,    -8,    10,
           23,    -2,    -4,    -5,     0,   -11,   -35,   -36,    10,    81,    92,    45,
          -42,  -122,  -127,   -76,   -41,   -11,    17,    46,    63,    68,   -56,   -74,
          -86,   -82,   -61,   -33,     5,    55,   100,   114,   127,   126,   108,    77,
           38,    16,   -13,   -25,   -40,   -45,   -53,   -32,   -39,   -25,   -15,   -31,
          -15,   -10,   -20,   -15,    -7,   -13,   -15,   -18,   -20,   -20,   -19,    -8,
           20,    49,     4,   -21,    15,   -56,   -74,   -86,   -82,   -61,   -33,     5,
           55,   100,   114,   127,   126,   108,    77,    38,    16,   -13,   -25,   -40,
          -45,   -53,   -32,   -39,   -25,   -15,   -31,   -15,   -10,   -20,   -15,    -7,
          -13,   -15,   -18,   -20,   -20,   -19,    -8,    20,    49,     4,   -21,    15,
           65,    71,    64,    64,    97,    95,   109,   119,   126,   127,   117,    90,
           64,    20,   -10,   -18,   -45,   -54,   -53,   -48,   -52,   -46,   -63,   -59,
          -52,   -47,   -56,   -33,   -58,   -51,   -45,   -71,   -51,   -47,   -47,   -33,
          -23,   -40,    -9,   -24,   -60,   -89,  -120,    65,    71,    64,    64,    97,
           95,   109,   119,   126,   127,   117,    90,    64,    20,   -10,   -18,   -45,
          -54,   -53,   -48,   -52,   -46,   -63,   -59,   -52,   -47,   -56,   -33,   -58,
          -51,   -45,   -71,   -51,   -47,   -47,   -33,   -23,   -40,    -9,   -24,   -60,
          -89,  -120,   -32,   -31,   -23,   -31,   -24,   -27,   -30,   -29,   -38,   -37,
          -35,   -18,    -1,    39,    79,    97,   127,   125,   116,   100,    71,    45,
            5,   -14,   -19,   -39,   -44,   -51,   -41,   -31,   -36,   -39,   -52,   -73,
          -71,   -57,   -40,    -7,    17,    23,    11,    -3,    -6,   -32,   -31,   -23,
          -31,   -24,   -27,   -30,   -29,   -38,   -37,   -35,   -18,    -1,    39,    79,
           97,   127,   125,   116,   100,    71,    45,     5,   -14,   -19,   -39,   -44,
          -51,   -41,   -31,   -36,   -39,   -52,   -73,   -71,   -57,   -40,    -7,    17,
           23,    11,    -3,    -6
    };
    constexpr bool kdwconv1_HasBias = true;
    constexpr int32_t kdwconv1_Biases[16] = {
         -669,  -162, -2116,   653, -1212,  2123,  4541,  3312,   375,  -442,  -338,  -315,
         1761,  2240,   595,  -183
    };

    // Elu elu3 (reads dwconv1)
    constexpr float   kelu3_InputScale      = 0.43069449067115784f;
    constexpr int32_t kelu3_InputZeroPoint  = 37;
    constexpr float   kelu3_OutputScale     = 0.15548498928546906f;
    constexpr int32_t kelu3_OutputZeroPoint = -122;

    // AvgPool2D avgpool5 (reads elu3)
    constexpr float   kavgpool5_InputScale      = 0.15548498928546906f;
    constexpr int32_t kavgpool5_InputZeroPoint  = -122;
    constexpr float   kavgpool5_OutputScale     = 0.15548498928546906f;
    constexpr int32_t kavgpool5_OutputZeroPoint = -122;
    constexpr std::size_t kavgpool5_InputHeight = 107;
    constexpr std::size_t kavgpool5_InputWidth = 1;
    constexpr std::size_t kavgpool5_InputChannels = 16;
    constexpr std::size_t kavgpool5_KernelHeight = 3;
    constexpr std::size_t kavgpool5_KernelWidth = 1;
    constexpr std::size_t kavgpool5_StrideH = 3;
    constexpr std::size_t kavgpool5_StrideW = 1;
    constexpr std::size_t kavgpool5_OutputHeight = 35;
    constexpr std::size_t kavgpool5_OutputWidth = 1;

    // DepthwiseConv dwconv6 (reads avgpool5)
    constexpr float   kdwconv6_InputScale      = 0.15548498928546906f;
    constexpr int32_t kdwconv6_InputZeroPoint  = -122;
    constexpr float   kdwconv6_OutputScale     = 1.0867034196853638f;
    constexpr int32_t kdwconv6_OutputZeroPoint = -3;
    constexpr std::size_t kdwconv6_InputHeight = 35;
    constexpr std::size_t kdwconv6_InputWidth = 1;
    constexpr std::size_t kdwconv6_InputChannels = 16;
    constexpr std::size_t kdwconv6_KernelHeight = 16;
    constexpr std::size_t kdwconv6_KernelWidth = 1;
    constexpr std::size_t kdwconv6_StrideH = 1;
    constexpr std::size_t kdwconv6_StrideW = 1;
    constexpr std::size_t kdwconv6_NumFilters = 16;
    constexpr std::size_t kdwconv6_PadTop = 7;
    constexpr std::size_t kdwconv6_PadLeft = 0;
    constexpr std::size_t kdwconv6_PadBottom = 8;
    constexpr std::size_t kdwconv6_PadRight = 0;
    constexpr std::size_t kdwconv6_OutputHeight = 35;
    constexpr std::size_t kdwconv6_OutputWidth = 1;
    constexpr bool kdwconv6_PerChannel = true;
    constexpr float kdwconv6_WeightScales[16] = { 0.013218097388744354f, 0.01492459885776043f, 0.010437827557325363f, 0.010729584842920303f, 0.012490054592490196f, 0.015789374709129333f, 0.01218807976692915f, 0.01387324370443821f, 0.015556526370346546f, 0.017576437443494797f, 0.01731913350522518f, 0.011478007771074772f, 0.013749739155173302f, 0.0158009584993124f, 0.019444888457655907f, 0.021610816940665245f };
    constexpr int32_t kdwconv6_Multipliers[16] = {
        2079439112, 1173950898, 1642053786, 1687952337, 1964905180, 1241973120,
        1917399231, 1091252573, 1223657552, 1382541314, 1362302097, 1805692422,
        1081537854, 1242884287, 1529511411, 1699880726
    };
    constexpr int32_t kdwconv6_Shifts[16] = {
            9,     8,     9,     9,     9,     8,     9,     8,     8,     8,     8,     9,
            8,     8,     8,     8
    };
    constexpr int8_t kdwconv6_Weights[256] = {
           -3,   -42,  -105,  -127,  -119,   -86,   -71,   -94,   -43,     6,    33,    12,
            6,    -9,   -16,   -12,    21,     3,    43,   112,   127,    97,    76,    32,
           40,    21,   -23,   -67,   -66,   -48,   -36,   -57,   -94,  -127,  -119,   -83,
          -24,    -3,     4,   -29,   -82,   -66,   -27,   -16,   -59,   -69,   -74,   -79,
           27,    52,    72,    87,    51,    10,    44,   106,   127,   108,    29,   -15,
          -11,     4,    -4,   -34,     6,     0,    11,    55,    48,    54,    15,   -14,
           -3,    42,    91,   127,   108,    82,    83,    43,   127,   102,    60,    11,
          -13,   -24,   -12,    28,    33,    71,    85,    76,    47,    45,    30,     1,
         -127,   -77,   -35,   -12,     3,    20,    44,    -4,   -31,   -90,  -117,   -97,
          -52,   -47,   -36,    -9,   127,   118,    75,    53,    45,    27,    13,    27,
            2,    -4,    -1,     1,    18,    28,    37,    25,   -82,  -123,  -127,   -99,
          -74,   -27,    16,    11,    13,   -19,   -35,   -18,     1,     7,     2,    13,
          -34,  -107,  -127,   -99,   -51,   -57,   -17,    -2,    34,    47,    51,    53,
           27,    42,    50,   101,    42,    55,    28,    13,    -4,     3,    -6,   -21,
          -68,   -70,   -26,     0,   -13,   -29,    22,   127,    13,   -34,   -44,   -23,
          -51,   -65,  -106,  -127,  -111,   -56,    24,    57,    71,    63,    65,    93,
           63,     1,   -57,   -56,   -42,   -10,    59,   106,   127,   102,    68,    90,
           73,    63,    23,   -17,    64,    40,    31,    24,    24,    12,    28,    52,
          115,   127,    78,    17,    -6,   -10,   -15,   -17,   -24,   -18,    -8,     7,
           65,   127,   121,    62,    32,     3,    -6,    -4,   -13,   -42,   -32,   -19,
          -19,   -69,   -59,    -9,    77,   127,    97,    29,     8,    14,    29,    26,
          -10,   -35,   -28,    35
    };
    constexpr bool kdwconv6_HasBias = true;
    constexpr int32_t kdwconv6_Biases[16] = {
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0
    };

    // Conv conv7 (reads dwconv6)
    constexpr float   kconv7_InputScale      = 1.0867034196853638f;
    constexpr int32_t kconv7_InputZeroPoint  = -3;
    constexpr float   kconv7_OutputScale     = 0.5622137784957886f;
    constexpr int32_t kconv7_OutputZeroPoint = 25;
    constexpr std::size_t kconv7_InputHeight = 35;
    constexpr std::size_t kconv7_InputWidth = 1;
    constexpr std::size_t kconv7_InputChannels = 16;
    constexpr std::size_t kconv7_KernelHeight = 1;
    constexpr std::size_t kconv7_KernelWidth = 1;
    constexpr std::size_t kconv7_StrideH = 1;
    constexpr std::size_t kconv7_StrideW = 1;
    constexpr std::size_t kconv7_NumFilters = 16;
    constexpr std::size_t kconv7_PadTop = 0;
    constexpr std::size_t kconv7_PadLeft = 0;
    constexpr std::size_t kconv7_PadBottom = 0;
    constexpr std::size_t kconv7_PadRight = 0;
    constexpr std::size_t kconv7_OutputHeight = 35;
    constexpr std::size_t kconv7_OutputWidth = 1;
    constexpr bool kconv7_PerChannel = true;
    constexpr float kconv7_WeightScales[16] = { 0.003737563965842128f, 0.002858408261090517f, 0.0033814117778092623f, 0.0027277700137346983f, 0.0028143590316176414f, 0.003199934493750334f, 0.0026604069862514734f, 0.0031922252383083105f, 0.0038172302301973104f, 0.0019490872509777546f, 0.0028048455715179443f, 0.002700071781873703f, 0.003074480453506112f, 0.0030329101718962193f, 0.003452183213084936f, 0.00364884571172297f };
    constexpr int32_t kconv7_Multipliers[16] = {
        1985811485, 1518705768, 1796583658, 1449296138, 1495301897, 1700162653,
        1413505373, 1696066636, 2028139104, 2071145743, 1490247284, 1434579743,
        1633507453, 1611420676, 1834185350, 1938674438
    };
    constexpr int32_t kconv7_Shifts[16] = {
            7,     7,     7,     7,     7,     7,     7,     7,     7,     8,     7,     7,
            7,     7,     7,     7
    };
    constexpr int8_t kconv7_Weights[256] = {
          -19,    -1,     4,    29,    13,    -3,    56,   -62,    27,    35,   -13,    14,
         -127,   -73,   -77,    52,   106,    93,   -66,   -46,   -54,    -1,    73,   -38,
           45,   -55,    77,     8,  -100,    12,  -127,     4,   -21,    58,   -57,  -127,
            5,   -48,    19,   -36,    -7,   -76,   100,    70,    26,   -96,   -53,    15,
          102,   121,  -114,   -78,   -78,   -12,    56,   -46,    70,  -127,   105,    73,
          -57,   -58,   -76,    38,   -34,   -19,    52,    16,    87,  -107,   111,   -97,
           80,    94,   -24,  -127,   -72,   -38,    13,    47,    30,    -5,     7,   -67,
          -11,    23,    -9,    -5,    48,   -17,     1,   -14,  -100,   -83,   -28,   127,
            5,     7,    30,   -46,   -35,   -89,    10,   -24,   -34,   -72,    13,    39,
           19,     9,   127,  -123,    67,    -2,    19,     7,   -49,    49,    57,    17,
           86,   -86,    19,    52,   -30,  -127,    24,    77,    23,    12,    -6,   -33,
          -45,   -80,    16,   -35,   -57,  -127,    39,    59,    -4,   -13,    -5,   -65,
           11,   -15,   115,   -13,   -22,  -121,    40,   -56,  -105,   -50,    -2,    69,
           38,   102,   127,  -114,   -89,   -16,    41,    35,    97,   -77,   115,  -118,
          127,    81,   -68,   -91,   -97,   -19,    10,    16,    56,   127,   -57,   -60,
          -26,   -90,    50,   -81,   -71,  -123,    94,    55,     4,   -19,    -8,  -116,
           49,   -67,   127,    28,   -39,   -61,    18,    -4,   -61,    34,    -2,    49,
           47,    37,    31,   -40,    46,   127,    -2,   -27,   -70,   -81,    59,   -60,
          -68,   -75,   127,    55,    13,    12,   -33,  -119,    81,   127,   -36,   -37,
          -67,   -29,    62,   -10,    21,   -62,    23,    29,   -94,    -6,   -73,    11,
           44,   -26,    34,     7,   -39,    66,    32,    49,    52,   -18,     8,    46,
          -55,  -127,    -2,    62
    };
    constexpr bool kconv7_HasBias = true;
    constexpr int32_t kconv7_Biases[16] = {
         1154,   677,  1211,   978,  2220,    16,   -84,  -145,   693,  -253,  2171,   968,
          -67,   674,   708,  -314
    };

    // Elu elu9 (reads conv7)
    constexpr float   kelu9_InputScale      = 0.5622137784957886f;
    constexpr int32_t kelu9_InputZeroPoint  = 25;
    constexpr float   kelu9_OutputScale     = 0.22985516488552094f;
    constexpr int32_t kelu9_OutputZeroPoint = -124;

    // AvgPool2D avgpool11 (reads elu9)
    constexpr float   kavgpool11_InputScale      = 0.22985516488552094f;
    constexpr int32_t kavgpool11_InputZeroPoint  = -124;
    constexpr float   kavgpool11_OutputScale     = 0.22985516488552094f;
    constexpr int32_t kavgpool11_OutputZeroPoint = -124;
    constexpr std::size_t kavgpool11_InputHeight = 35;
    constexpr std::size_t kavgpool11_InputWidth = 1;
    constexpr std::size_t kavgpool11_InputChannels = 16;
    constexpr std::size_t kavgpool11_KernelHeight = 8;
    constexpr std::size_t kavgpool11_KernelWidth = 1;
    constexpr std::size_t kavgpool11_StrideH = 8;
    constexpr std::size_t kavgpool11_StrideW = 1;
    constexpr std::size_t kavgpool11_OutputHeight = 4;
    constexpr std::size_t kavgpool11_OutputWidth = 1;

    // Dense fc16 (reads avgpool11)
    constexpr float   kfc16_InputScale      = 0.22985516488552094f;
    constexpr int32_t kfc16_InputZeroPoint  = -124;
    constexpr float   kfc16_OutputScale     = 0.06730647385120392f;
    constexpr int32_t kfc16_OutputZeroPoint = 11;
    constexpr std::size_t kfc16_NumInputs = 64;
    constexpr std::size_t kfc16_NumOutputs = 4;
    constexpr bool kfc16_PerChannel = true;
    constexpr float kfc16_WeightScales[4] = { 0.000616583158262074f, 0.0007089768187142909f, 0.0006451430963352323f, 0.0005533372168429196f };
    constexpr int32_t kfc16_Multipliers[4] = {
        1157601063, 1331065093, 1211220781, 2077720554
    };
    constexpr int32_t kfc16_Shifts[4] = {
            8,     8,     8,     9
    };
    constexpr int8_t kfc16_Weights[256] = {
          -53,  -107,    25,   -17,  -118,    16,   127,   -21,    75,   120,  -110,    68,
           63,    66,   -55,    -6,    59,    -6,   -45,   -32,     6,    59,    27,   -42,
          -18,    23,    -7,    11,     9,    25,   -24,   -10,    64,   -17,   -70,   -15,
          -66,   -48,     2,    54,   -57,    -4,    12,   -36,   -34,   -38,   -38,    62,
           46,    22,   -54,     6,   -68,   -31,   -17,    33,   -44,    -3,   -46,   -39,
           21,   -57,    10,    42,    59,    57,    20,    46,   -50,   121,    -3,   127,
            4,     7,   -48,   -39,    17,   -56,    44,   119,   -46,   -11,     3,    17,
          -15,    37,    38,   -34,    20,    16,   -26,     9,    16,    -9,   -29,   -20,
          -42,     3,   -80,   -60,    -6,   -23,   -35,   -49,    28,     5,   -78,   -35,
           62,     2,     5,   -31,   -40,   -41,   -51,   -32,     0,     6,   -38,   -45,
           -2,    16,   -54,    -6,    56,    27,    23,   -39,   -21,   -96,   -74,  -105,
           88,   -61,   -42,   -57,  -127,   -24,    79,  -105,     4,   -98,  -111,   -34,
           29,     5,    48,     6,    13,   -23,   -32,    17,    -5,   -14,     9,    -4,
            7,    19,     2,    18,    33,     3,    63,    38,    61,    23,    39,     8,
           27,    14,    56,    39,   -49,    26,    32,   -20,    30,    36,    49,    21,
           57,    -5,    18,   -13,    20,     1,    83,    28,   -61,    25,     3,   -26,
           -7,    93,    42,    60,   -63,   -96,   -98,   -80,    49,  -127,   -54,    71,
         -113,    83,    88,  -125,   -91,     9,   -74,    -5,   -13,   -78,   -28,    48,
            2,   -22,    19,   -17,   -47,   -60,    47,     0,   -94,     0,    14,   -11,
          -53,    33,   -36,   -26,   -46,   -33,   -49,   -17,    34,   -23,   -48,     5,
          -77,   -62,     9,   -16,   -76,    33,    28,    30,     3,   -27,   -97,   -17,
            7,   -34,   -47,    38
    };
    constexpr bool kfc16_HasBias = true;
    constexpr int32_t kfc16_Biases[4] = {
         -970, -2311,  3263,  -151
    };

    // Softmax softmax17 (reads fc16)
    constexpr float   ksoftmax17_InputScale      = 0.06730647385120392f;
    constexpr int32_t ksoftmax17_InputZeroPoint  = 11;
    constexpr float   ksoftmax17_OutputScale     = 0.00390625f;
    constexpr int32_t ksoftmax17_OutputZeroPoint = -128;
    constexpr std::size_t ksoftmax17_Rows = 1;
} // namespace eegnet_swapped
