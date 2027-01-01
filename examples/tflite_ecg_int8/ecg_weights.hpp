/**
* Copyright (c) 2026 Dan McLeran
*
* GENERATED FILE - do not edit by hand. Regenerate via tinymind_import_tflite.
*/
#pragma once

#include <cstddef>
#include <cstdint>

namespace ecg {
    // Activation calibration per tensor.
    constexpr float   kserving_default_keras_tensor_0_Scale     = 0.007843137718737125f;
    constexpr int32_t kserving_default_keras_tensor_0_ZeroPoint = -1;
    constexpr float   kfunctional_1_1_strided_slice_Scale     = 0.007843137718737125f;
    constexpr int32_t kfunctional_1_1_strided_slice_ZeroPoint = -1;
    constexpr float   kfunctional_1_1_reshape_1_Reshape_Scale     = 0.007843137718737125f;
    constexpr int32_t kfunctional_1_1_reshape_1_Reshape_ZeroPoint = -1;
    constexpr float   kfunctional_1_1_re_lu_1_Relu_functional_1_1_batch_normalization_1_batchnorm_add_1_functional_1_1_conv2d_1_convolution_functional_1_1_batch_normalization_1_batchnorm_sub1_Scale     = 0.03484601154923439f;
    constexpr int32_t kfunctional_1_1_re_lu_1_Relu_functional_1_1_batch_normalization_1_batchnorm_add_1_functional_1_1_conv2d_1_convolution_functional_1_1_batch_normalization_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_re_lu_1_2_Relu_functional_1_1_batch_normalization_1_2_batchnorm_add_1_functional_1_1_batch_normalization_1_2_batchnorm_mul_1_functional_1_1_depthwise_conv2d_1_depthwise_functional_1_1_batch_normalization_1_2_batchnorm_mul_functional_1_1_batch_normalization_1_2_batchnorm_sub1_Scale     = 0.05532364174723625f;
    constexpr int32_t kfunctional_1_1_re_lu_1_2_Relu_functional_1_1_batch_normalization_1_2_batchnorm_add_1_functional_1_1_batch_normalization_1_2_batchnorm_mul_1_functional_1_1_depthwise_conv2d_1_depthwise_functional_1_1_batch_normalization_1_2_batchnorm_mul_functional_1_1_batch_normalization_1_2_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_re_lu_2_1_Relu_functional_1_1_batch_normalization_2_1_batchnorm_add_1_functional_1_1_conv2d_1_2_convolution_functional_1_1_batch_normalization_2_1_batchnorm_sub1_Scale     = 0.03322199732065201f;
    constexpr int32_t kfunctional_1_1_re_lu_2_1_Relu_functional_1_1_batch_normalization_2_1_batchnorm_add_1_functional_1_1_conv2d_1_2_convolution_functional_1_1_batch_normalization_2_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_re_lu_3_1_Relu_functional_1_1_batch_normalization_3_1_batchnorm_add_1_functional_1_1_batch_normalization_3_1_batchnorm_mul_1_functional_1_1_depthwise_conv2d_1_2_depthwise_functional_1_1_batch_normalization_3_1_batchnorm_mul_functional_1_1_batch_normalization_3_1_batchnorm_sub1_Scale     = 0.0321432463824749f;
    constexpr int32_t kfunctional_1_1_re_lu_3_1_Relu_functional_1_1_batch_normalization_3_1_batchnorm_add_1_functional_1_1_batch_normalization_3_1_batchnorm_mul_1_functional_1_1_depthwise_conv2d_1_2_depthwise_functional_1_1_batch_normalization_3_1_batchnorm_mul_functional_1_1_batch_normalization_3_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_re_lu_4_1_Relu_functional_1_1_batch_normalization_4_1_batchnorm_add_1_functional_1_1_conv2d_2_1_convolution_functional_1_1_batch_normalization_4_1_batchnorm_sub1_Scale     = 0.030412055552005768f;
    constexpr int32_t kfunctional_1_1_re_lu_4_1_Relu_functional_1_1_batch_normalization_4_1_batchnorm_add_1_functional_1_1_conv2d_2_1_convolution_functional_1_1_batch_normalization_4_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_re_lu_5_1_Relu_functional_1_1_batch_normalization_5_1_batchnorm_add_1_functional_1_1_batch_normalization_5_1_batchnorm_mul_1_functional_1_1_depthwise_conv2d_2_1_depthwise_functional_1_1_batch_normalization_5_1_batchnorm_mul_functional_1_1_batch_normalization_5_1_batchnorm_sub1_Scale     = 0.025150315836071968f;
    constexpr int32_t kfunctional_1_1_re_lu_5_1_Relu_functional_1_1_batch_normalization_5_1_batchnorm_add_1_functional_1_1_batch_normalization_5_1_batchnorm_mul_1_functional_1_1_depthwise_conv2d_2_1_depthwise_functional_1_1_batch_normalization_5_1_batchnorm_mul_functional_1_1_batch_normalization_5_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_re_lu_6_1_Relu_functional_1_1_batch_normalization_6_1_batchnorm_add_1_functional_1_1_conv2d_3_1_convolution_functional_1_1_batch_normalization_6_1_batchnorm_sub1_Scale     = 0.02258908562362194f;
    constexpr int32_t kfunctional_1_1_re_lu_6_1_Relu_functional_1_1_batch_normalization_6_1_batchnorm_add_1_functional_1_1_conv2d_3_1_convolution_functional_1_1_batch_normalization_6_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_re_lu_7_1_Relu_functional_1_1_batch_normalization_7_1_batchnorm_add_1_functional_1_1_batch_normalization_7_1_batchnorm_mul_1_functional_1_1_depthwise_conv2d_3_1_depthwise_functional_1_1_batch_normalization_7_1_batchnorm_mul_functional_1_1_batch_normalization_7_1_batchnorm_sub1_Scale     = 0.01976315677165985f;
    constexpr int32_t kfunctional_1_1_re_lu_7_1_Relu_functional_1_1_batch_normalization_7_1_batchnorm_add_1_functional_1_1_batch_normalization_7_1_batchnorm_mul_1_functional_1_1_depthwise_conv2d_3_1_depthwise_functional_1_1_batch_normalization_7_1_batchnorm_mul_functional_1_1_batch_normalization_7_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_strided_slice_1_Scale     = 0.007843137718737125f;
    constexpr int32_t kfunctional_1_1_strided_slice_1_ZeroPoint = -1;
    constexpr float   kfunctional_1_1_dense_1_MatMul_functional_1_1_dense_1_Relu_functional_1_1_dense_1_BiasAdd_Scale     = 0.008535961620509624f;
    constexpr int32_t kfunctional_1_1_dense_1_MatMul_functional_1_1_dense_1_Relu_functional_1_1_dense_1_BiasAdd_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_dense_1_2_MatMul_functional_1_1_dense_1_2_Relu_functional_1_1_dense_1_2_BiasAdd_Scale     = 0.01976315677165985f;
    constexpr int32_t kfunctional_1_1_dense_1_2_MatMul_functional_1_1_dense_1_2_Relu_functional_1_1_dense_1_2_BiasAdd_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_concatenate_1_concat_Scale     = 0.01976315677165985f;
    constexpr int32_t kfunctional_1_1_concatenate_1_concat_ZeroPoint = -128;
    constexpr float   kfunctional_1_1_classes_1_MatMul_functional_1_1_classes_1_BiasAdd_Scale     = 0.06063080579042435f;
    constexpr int32_t kfunctional_1_1_classes_1_MatMul_functional_1_1_classes_1_BiasAdd_ZeroPoint = -43;
    constexpr float   kStatefulPartitionedCall_1_0_Scale     = 0.00390625f;
    constexpr int32_t kStatefulPartitionedCall_1_0_ZeroPoint = -128;

    // Slice slice0 (reads the model's input)
    constexpr float   kslice0_InputScale      = 0.007843137718737125f;
    constexpr int32_t kslice0_InputZeroPoint  = -1;
    constexpr float   kslice0_OutputScale     = 0.007843137718737125f;
    constexpr int32_t kslice0_OutputZeroPoint = -1;
    constexpr std::size_t kslice0_Outer = 1;
    constexpr std::size_t kslice0_AxisIn = 165;
    constexpr std::size_t kslice0_Inner = 1;
    constexpr std::size_t kslice0_Offset = 0;
    constexpr std::size_t kslice0_Length = 160;

    // Conv conv5 (reads slice0)
    constexpr float   kconv5_InputScale      = 0.007843137718737125f;
    constexpr int32_t kconv5_InputZeroPoint  = -1;
    constexpr float   kconv5_OutputScale     = 0.03484601154923439f;
    constexpr int32_t kconv5_OutputZeroPoint = -128;
    constexpr std::size_t kconv5_InputHeight = 80;
    constexpr std::size_t kconv5_InputWidth = 1;
    constexpr std::size_t kconv5_InputChannels = 2;
    constexpr std::size_t kconv5_KernelHeight = 7;
    constexpr std::size_t kconv5_KernelWidth = 1;
    constexpr std::size_t kconv5_StrideH = 2;
    constexpr std::size_t kconv5_StrideW = 1;
    constexpr std::size_t kconv5_NumFilters = 8;
    constexpr std::size_t kconv5_PadTop = 2;
    constexpr std::size_t kconv5_PadLeft = 0;
    constexpr std::size_t kconv5_PadBottom = 3;
    constexpr std::size_t kconv5_PadRight = 0;
    constexpr std::size_t kconv5_OutputHeight = 40;
    constexpr std::size_t kconv5_OutputWidth = 1;
    constexpr bool kconv5_PerChannel = true;
    constexpr float kconv5_WeightScales[8] = { 0.028084712103009224f, 0.03143827244639397f, 0.030970392748713493f, 0.016026252880692482f, 0.02148851938545704f, 0.02331562526524067f, 0.0248805433511734f, 0.022760046645998955f };
    constexpr int32_t kconv5_Multipliers[8] = {
        1737587070, 1945070169, 1916122686, 1983072476, 1329483931, 1442526056,
        1539346754, 1408152685
    };
    constexpr int32_t kconv5_Shifts[8] = {
            7,     7,     7,     8,     7,     7,     7,     7
    };
    constexpr int8_t kconv5_Weights[112] = {
            1,   -15,     5,   -69,   -86,    82,    18,    28,   115,   -18,   127,    38,
           27,   -34,    -5,   -46,    62,    19,   -64,    46,   -48,    50,   -34,    48,
          127,  -119,    20,   -98,  -127,   -28,    -1,    73,   -88,   -27,   -60,   -23,
          -88,    82,    61,   -53,    33,   -92,   -52,    78,   -12,   100,    77,   -14,
           37,   127,    13,   105,    10,   -22,   114,   -90,  -127,   -46,   -97,   -64,
            4,  -100,  -109,    77,   108,   108,   -72,   -96,    66,   -79,    -9,  -127,
          104,   -21,  -103,   -35,   120,   -68,   -22,    96,   -81,   110,   -72,    56,
           19,   127,    56,    58,   -47,     5,  -126,   -53,   122,    80,    -3,   -39,
            4,   101,    95,   119,   -98,   127,    57,    10,    35,   -57,   -92,   123,
         -104,  -118,    55,  -124
    };
    constexpr bool kconv5_HasBias = true;
    constexpr int32_t kconv5_Biases[8] = {
         -594,  -497,   -71,   636,   126,  -350,  -337,   140
    };

    // DepthwiseConv dwconv6 (reads conv5)
    constexpr float   kdwconv6_InputScale      = 0.03484601154923439f;
    constexpr int32_t kdwconv6_InputZeroPoint  = -128;
    constexpr float   kdwconv6_OutputScale     = 0.05532364174723625f;
    constexpr int32_t kdwconv6_OutputZeroPoint = -128;
    constexpr std::size_t kdwconv6_InputHeight = 40;
    constexpr std::size_t kdwconv6_InputWidth = 1;
    constexpr std::size_t kdwconv6_InputChannels = 8;
    constexpr std::size_t kdwconv6_KernelHeight = 7;
    constexpr std::size_t kdwconv6_KernelWidth = 1;
    constexpr std::size_t kdwconv6_StrideH = 2;
    constexpr std::size_t kdwconv6_StrideW = 2;
    constexpr std::size_t kdwconv6_NumFilters = 8;
    constexpr std::size_t kdwconv6_PadTop = 2;
    constexpr std::size_t kdwconv6_PadLeft = 0;
    constexpr std::size_t kdwconv6_PadBottom = 3;
    constexpr std::size_t kdwconv6_PadRight = 0;
    constexpr std::size_t kdwconv6_OutputHeight = 20;
    constexpr std::size_t kdwconv6_OutputWidth = 1;
    constexpr bool kdwconv6_PerChannel = true;
    constexpr float kdwconv6_WeightScales[8] = { 0.008354125544428825f, 0.010355351492762566f, 0.010843547061085701f, 0.005833485629409552f, 0.006649714428931475f, 0.011026180349290371f, 0.006554628722369671f, 0.004275897983461618f };
    constexpr int32_t kdwconv6_Multipliers[8] = {
        1446382467, 1792862551, 1877385761, 2019948417, 1151291097, 1909005778,
        1134828536, 1480605921
    };
    constexpr int32_t kdwconv6_Shifts[8] = {
            7,     7,     7,     8,     7,     7,     7,     8
    };
    constexpr int8_t kdwconv6_Weights[56] = {
           -1,  -127,   -36,   -74,   -44,   -33,   -14,   -91,   -38,    11,   -31,    66,
          127,    99,   -66,   -64,   -13,    43,   127,   -10,     8,    92,    71,    65,
          -78,  -127,  -102,    64,    56,   107,    40,   123,  -123,   -55,   127,    23,
         -127,   -40,   -33,    20,    51,   -18,    64,   127,    61,     1,    65,    38,
          -58,     8,    89,   101,   -35,  -127,   -91,  -118
    };
    constexpr bool kdwconv6_HasBias = true;
    constexpr int32_t kdwconv6_Biases[8] = {
         1673,  -635,   -84,    89, -1963,   520, -1969,  1791
    };

    // Conv conv7 (reads dwconv6)
    constexpr float   kconv7_InputScale      = 0.05532364174723625f;
    constexpr int32_t kconv7_InputZeroPoint  = -128;
    constexpr float   kconv7_OutputScale     = 0.03322199732065201f;
    constexpr int32_t kconv7_OutputZeroPoint = -128;
    constexpr std::size_t kconv7_InputHeight = 20;
    constexpr std::size_t kconv7_InputWidth = 1;
    constexpr std::size_t kconv7_InputChannels = 8;
    constexpr std::size_t kconv7_KernelHeight = 1;
    constexpr std::size_t kconv7_KernelWidth = 1;
    constexpr std::size_t kconv7_StrideH = 1;
    constexpr std::size_t kconv7_StrideW = 1;
    constexpr std::size_t kconv7_NumFilters = 8;
    constexpr std::size_t kconv7_PadTop = 0;
    constexpr std::size_t kconv7_PadLeft = 0;
    constexpr std::size_t kconv7_PadBottom = 0;
    constexpr std::size_t kconv7_PadRight = 0;
    constexpr std::size_t kconv7_OutputHeight = 20;
    constexpr std::size_t kconv7_OutputWidth = 1;
    constexpr bool kconv7_PerChannel = true;
    constexpr float kconv7_WeightScales[8] = { 0.004896842408925295f, 0.0046251495368778706f, 0.003971334546804428f, 0.006814315915107727f, 0.004821163602173328f, 0.005555781070142984f, 0.004933271557092667f, 0.0073513491079211235f };
    constexpr int32_t kconv7_Multipliers[8] = {
        1120755784, 2117145156, 1817863754, 1559613999, 1103434936, 1271569156,
        1129093438, 1682526482
    };
    constexpr int32_t kconv7_Shifts[8] = {
            6,     7,     7,     6,     6,     6,     6,     6
    };
    constexpr int8_t kconv7_Weights[64] = {
          -41,    41,   100,    55,    98,    95,   -98,   127,  -121,   -22,   -45,  -118,
            0,  -116,  -127,   -22,    72,   127,    65,  -101,   -81,   -14,   -22,    26,
           56,    23,    16,    88,   -76,   -28,  -127,   -36,    79,  -121,  -127,    36,
           15,    98,    55,    93,    78,    37,    57,  -127,   119,   -10,   -57,    48,
           54,   111,  -122,   121,    65,   -87,   -79,   127,    38,    49,   -42,   -40,
           62,    75,   127,   -62
    };
    constexpr bool kconv7_HasBias = true;
    constexpr int32_t kconv7_Biases[8] = {
        -1101,  3259, -1494,  1101, -1390, -1142,  -363,  -980
    };

    // DepthwiseConv dwconv8 (reads conv7)
    constexpr float   kdwconv8_InputScale      = 0.03322199732065201f;
    constexpr int32_t kdwconv8_InputZeroPoint  = -128;
    constexpr float   kdwconv8_OutputScale     = 0.0321432463824749f;
    constexpr int32_t kdwconv8_OutputZeroPoint = -128;
    constexpr std::size_t kdwconv8_InputHeight = 20;
    constexpr std::size_t kdwconv8_InputWidth = 1;
    constexpr std::size_t kdwconv8_InputChannels = 8;
    constexpr std::size_t kdwconv8_KernelHeight = 5;
    constexpr std::size_t kdwconv8_KernelWidth = 1;
    constexpr std::size_t kdwconv8_StrideH = 2;
    constexpr std::size_t kdwconv8_StrideW = 2;
    constexpr std::size_t kdwconv8_NumFilters = 8;
    constexpr std::size_t kdwconv8_PadTop = 1;
    constexpr std::size_t kdwconv8_PadLeft = 0;
    constexpr std::size_t kdwconv8_PadBottom = 2;
    constexpr std::size_t kdwconv8_PadRight = 0;
    constexpr std::size_t kdwconv8_OutputHeight = 10;
    constexpr std::size_t kdwconv8_OutputWidth = 1;
    constexpr bool kdwconv8_PerChannel = true;
    constexpr float kdwconv8_WeightScales[8] = { 0.0067374506033957005f, 0.020018810406327248f, 0.012555615976452827f, 0.009823423810303211f, 0.011987302452325821f, 0.008628311567008495f, 0.008974111638963223f, 0.00613873777911067f };
    constexpr int32_t kdwconv8_Multipliers[8] = {
        1914130004, 1421851079, 1783544153, 1395432143, 1702814362, 1225664649,
        1274786070, 1744033888
    };
    constexpr int32_t kdwconv8_Shifts[8] = {
            7,     5,     6,     6,     6,     6,     6,     7
    };
    constexpr int8_t kdwconv8_Weights[40] = {
           11,   127,   108,   -31,   -33,   127,    25,    83,     4,    55,   115,    11,
          -51,   -36,   127,   107,    56,   127,    52,    79,   103,   -14,   -74,  -127,
          104,  -105,  -127,    -7,    48,   116,   -24,     2,    49,   127,   121,   -98,
           86,   -98,   127,    98
    };
    constexpr bool kdwconv8_HasBias = true;
    constexpr int32_t kdwconv8_Biases[8] = {
         -865, -2751,  -893, -4239,   -20,  1232, -2032,  -540
    };

    // Conv conv9 (reads dwconv8)
    constexpr float   kconv9_InputScale      = 0.0321432463824749f;
    constexpr int32_t kconv9_InputZeroPoint  = -128;
    constexpr float   kconv9_OutputScale     = 0.030412055552005768f;
    constexpr int32_t kconv9_OutputZeroPoint = -128;
    constexpr std::size_t kconv9_InputHeight = 10;
    constexpr std::size_t kconv9_InputWidth = 1;
    constexpr std::size_t kconv9_InputChannels = 8;
    constexpr std::size_t kconv9_KernelHeight = 1;
    constexpr std::size_t kconv9_KernelWidth = 1;
    constexpr std::size_t kconv9_StrideH = 1;
    constexpr std::size_t kconv9_StrideW = 1;
    constexpr std::size_t kconv9_NumFilters = 8;
    constexpr std::size_t kconv9_PadTop = 0;
    constexpr std::size_t kconv9_PadLeft = 0;
    constexpr std::size_t kconv9_PadBottom = 0;
    constexpr std::size_t kconv9_PadRight = 0;
    constexpr std::size_t kconv9_OutputHeight = 10;
    constexpr std::size_t kconv9_OutputWidth = 1;
    constexpr bool kconv9_PerChannel = true;
    constexpr float kconv9_WeightScales[8] = { 0.007998790591955185f, 0.00806400179862976f, 0.005562701728194952f, 0.0036212385166436434f, 0.005969266872853041f, 0.0051324269734323025f, 0.005484549794346094f, 0.006520536728203297f };
    constexpr int32_t kconv9_Multipliers[8] = {
        1161925088, 1171397837, 1616104989, 2104122033, 1734222406, 1491099334,
        1593399884, 1894380187
    };
    constexpr int32_t kconv9_Shifts[8] = {
            6,     6,     7,     8,     7,     7,     7,     7
    };
    constexpr int8_t kconv9_Weights[64] = {
           24,   -22,  -104,    18,    44,  -127,    43,   -47,    10,    41,     9,   -91,
          -78,    41,   127,    28,    68,    76,    46,    46,   127,    61,     8,   106,
          -69,   -44,   -60,   105,    18,  -112,  -127,    26,  -127,   -76,   -63,    69,
           30,   121,   126,    47,  -116,   -82,    79,    11,   127,    97,     4,    90,
          -35,   -81,    -9,   -99,    83,   -94,  -127,    20,   127,    69,    45,   -27,
          -40,  -123,   -29,    48
    };
    constexpr bool kconv9_HasBias = true;
    constexpr int32_t kconv9_Biases[8] = {
         1911, -1436, -5127,  4557, -2417, -1519,  4524,   101
    };

    // DepthwiseConv dwconv10 (reads conv9)
    constexpr float   kdwconv10_InputScale      = 0.030412055552005768f;
    constexpr int32_t kdwconv10_InputZeroPoint  = -128;
    constexpr float   kdwconv10_OutputScale     = 0.025150315836071968f;
    constexpr int32_t kdwconv10_OutputZeroPoint = -128;
    constexpr std::size_t kdwconv10_InputHeight = 10;
    constexpr std::size_t kdwconv10_InputWidth = 1;
    constexpr std::size_t kdwconv10_InputChannels = 8;
    constexpr std::size_t kdwconv10_KernelHeight = 5;
    constexpr std::size_t kdwconv10_KernelWidth = 1;
    constexpr std::size_t kdwconv10_StrideH = 2;
    constexpr std::size_t kdwconv10_StrideW = 2;
    constexpr std::size_t kdwconv10_NumFilters = 8;
    constexpr std::size_t kdwconv10_PadTop = 1;
    constexpr std::size_t kdwconv10_PadLeft = 0;
    constexpr std::size_t kdwconv10_PadBottom = 2;
    constexpr std::size_t kdwconv10_PadRight = 0;
    constexpr std::size_t kdwconv10_OutputHeight = 5;
    constexpr std::size_t kdwconv10_OutputWidth = 1;
    constexpr bool kdwconv10_PerChannel = true;
    constexpr float kdwconv10_WeightScales[8] = { 0.013435287401080132f, 0.006470229476690292f, 0.009400414302945137f, 0.015615439042448997f, 0.005508594214916229f, 0.006962129380553961f, 0.011878255754709244f, 0.006122395861893892f };
    constexpr int32_t kdwconv10_Multipliers[8] = {
        1116423930, 1075305471, 1562281054, 1297586669, 1830977252, 1157055687,
        1974080431, 2034996065
    };
    constexpr int32_t kdwconv10_Shifts[8] = {
            5,     6,     6,     5,     7,     6,     6,     7
    };
    constexpr int8_t kdwconv10_Weights[40] = {
         -120,  -109,   -67,    34,   127,   -90,   -51,  -127,    38,   -48,   -29,    38,
          -35,   -31,  -127,    74,    71,  -127,   -53,    61,  -127,   -73,  -120,   -84,
           12,   -28,    87,   -74,  -127,   -30,  -127,    45,    -7,  -103,  -123,    -5,
           31,    30,    91,   127
    };
    constexpr bool kdwconv10_HasBias = true;
    constexpr int32_t kdwconv10_Biases[8] = {
         1906,  4772,  1693,   146,  5323,  1572,  1694, -3266
    };

    // Conv conv11 (reads dwconv10)
    constexpr float   kconv11_InputScale      = 0.025150315836071968f;
    constexpr int32_t kconv11_InputZeroPoint  = -128;
    constexpr float   kconv11_OutputScale     = 0.02258908562362194f;
    constexpr int32_t kconv11_OutputZeroPoint = -128;
    constexpr std::size_t kconv11_InputHeight = 5;
    constexpr std::size_t kconv11_InputWidth = 1;
    constexpr std::size_t kconv11_InputChannels = 8;
    constexpr std::size_t kconv11_KernelHeight = 1;
    constexpr std::size_t kconv11_KernelWidth = 1;
    constexpr std::size_t kconv11_StrideH = 1;
    constexpr std::size_t kconv11_StrideW = 1;
    constexpr std::size_t kconv11_NumFilters = 8;
    constexpr std::size_t kconv11_PadTop = 0;
    constexpr std::size_t kconv11_PadLeft = 0;
    constexpr std::size_t kconv11_PadBottom = 0;
    constexpr std::size_t kconv11_PadRight = 0;
    constexpr std::size_t kconv11_OutputHeight = 5;
    constexpr std::size_t kconv11_OutputWidth = 1;
    constexpr bool kconv11_PerChannel = true;
    constexpr float kconv11_WeightScales[8] = { 0.009433955885469913f, 0.006113087292760611f, 0.009307339787483215f, 0.007564394734799862f, 0.012118887156248093f, 0.004571738187223673f, 0.005107042845338583f, 0.011593243107199669f };
    constexpr int32_t kconv11_Multipliers[8] = {
        1443605315, 1870876950, 1424230233, 1157520830, 1854459584, 1399155482,
        1562982546, 1774024340
    };
    constexpr int32_t kconv11_Shifts[8] = {
            6,     7,     6,     6,     6,     7,     7,     6
    };
    constexpr int8_t kconv11_Weights[64] = {
          -60,     3,    31,   -19,     2,   -61,    41,  -127,  -108,    79,   102,    28,
          127,    57,   -30,   -17,   127,    20,     0,    13,   -68,    37,    32,   -28,
          115,   -70,   -82,   -54,    94,  -127,    92,  -120,   -27,   127,   -21,    97,
           28,   -84,    57,   -25,  -127,   -63,   -10,    -7,    41,   -70,   -71,  -110,
           95,   -97,   -84,   110,   -96,   127,    -2,   116,   -62,  -127,   -31,    -5,
          -34,   -67,   -54,   -64
    };
    constexpr bool kconv11_HasBias = true;
    constexpr int32_t kconv11_Biases[8] = {
         2903, -2144, -1460,  1510, -2772,  9263,   536,  7253
    };

    // DepthwiseConv dwconv12 (reads conv11)
    constexpr float   kdwconv12_InputScale      = 0.02258908562362194f;
    constexpr int32_t kdwconv12_InputZeroPoint  = -128;
    constexpr float   kdwconv12_OutputScale     = 0.01976315677165985f;
    constexpr int32_t kdwconv12_OutputZeroPoint = -128;
    constexpr std::size_t kdwconv12_InputHeight = 5;
    constexpr std::size_t kdwconv12_InputWidth = 1;
    constexpr std::size_t kdwconv12_InputChannels = 8;
    constexpr std::size_t kdwconv12_KernelHeight = 5;
    constexpr std::size_t kdwconv12_KernelWidth = 1;
    constexpr std::size_t kdwconv12_StrideH = 1;
    constexpr std::size_t kdwconv12_StrideW = 1;
    constexpr std::size_t kdwconv12_NumFilters = 8;
    constexpr std::size_t kdwconv12_PadTop = 0;
    constexpr std::size_t kdwconv12_PadLeft = 0;
    constexpr std::size_t kdwconv12_PadBottom = 0;
    constexpr std::size_t kdwconv12_PadRight = 0;
    constexpr std::size_t kdwconv12_OutputHeight = 1;
    constexpr std::size_t kdwconv12_OutputWidth = 1;
    constexpr bool kdwconv12_PerChannel = true;
    constexpr float kdwconv12_WeightScales[8] = { 0.032363880425691605f, 0.01678319275379181f, 0.010170688852667809f, 0.02158455178141594f, 0.016344090923666954f, 0.023804744705557823f, 0.009940268471837044f, 0.014729302376508713f };
    constexpr int32_t kdwconv12_Multipliers[8] = {
        1271021135, 1318246911, 1597726887, 1695372813, 1283757369, 1869759326,
        1561529847, 1156922740
    };
    constexpr int32_t kdwconv12_Shifts[8] = {
            4,     5,     6,     5,     5,     5,     6,     5
    };
    constexpr int8_t kdwconv12_Weights[40] = {
           -3,   -20,   127,   -23,    -1,    51,   -32,   -47,  -127,   -25,   -82,   -41,
           82,    71,   127,    62,   -14,   -62,  -127,   -22,   -65,     6,    10,    23,
          127,    68,    25,  -127,   -16,   -14,   -60,     9,   127,    -4,    37,     4,
           37,   -48,    82,   127
    };
    constexpr bool kdwconv12_HasBias = true;
    constexpr int32_t kdwconv12_Biases[8] = {
        -1646,  6315,   746, -1481, -2873,  3261, -3118,   668
    };

    // Slice slice17 (reads the model's input)
    constexpr float   kslice17_InputScale      = 0.007843137718737125f;
    constexpr int32_t kslice17_InputZeroPoint  = -1;
    constexpr float   kslice17_OutputScale     = 0.007843137718737125f;
    constexpr int32_t kslice17_OutputZeroPoint = -1;
    constexpr std::size_t kslice17_Outer = 1;
    constexpr std::size_t kslice17_AxisIn = 165;
    constexpr std::size_t kslice17_Inner = 1;
    constexpr std::size_t kslice17_Offset = 160;
    constexpr std::size_t kslice17_Length = 5;

    // Dense fc18 (reads slice17)
    constexpr float   kfc18_InputScale      = 0.007843137718737125f;
    constexpr int32_t kfc18_InputZeroPoint  = -1;
    constexpr float   kfc18_OutputScale     = 0.008535961620509624f;
    constexpr int32_t kfc18_OutputZeroPoint = -128;
    constexpr std::size_t kfc18_NumInputs = 5;
    constexpr std::size_t kfc18_NumOutputs = 8;
    constexpr bool kfc18_PerChannel = true;
    constexpr float kfc18_WeightScales[8] = { 0.005402959883213043f, 0.007551464717835188f, 0.008630757220089436f, 0.007012384478002787f, 0.007365858182311058f, 0.006114188116043806f, 0.00557609973475337f, 0.00868860725313425f };
    constexpr int32_t kfc18_Multipliers[8] = {
        1364611307, 1907253498, 1089923777, 1771099425, 1860375345, 1544244343,
        1408340782, 1097229292
    };
    constexpr int32_t kfc18_Shifts[8] = {
            7,     7,     6,     7,     7,     7,     7,     6
    };
    constexpr int8_t kfc18_Weights[40] = {
          -92,   127,   -45,    56,   111,   127,   -30,   -33,  -124,   -33,    78,   -12,
          127,    97,   -56,   -39,   -73,  -105,  -104,  -127,  -127,    92,  -126,   -96,
          -18,  -127,    49,   -91,  -116,   -16,   -41,   -15,    -9,   -72,   127,  -127,
          -48,    21,    74,    33
    };
    constexpr bool kfc18_HasBias = true;
    constexpr int32_t kfc18_Biases[8] = {
         6976,   124,  4688,  7096,  -283,  -598, -2602,  -475
    };

    // Dense fc19 (reads fc18)
    constexpr float   kfc19_InputScale      = 0.008535961620509624f;
    constexpr int32_t kfc19_InputZeroPoint  = -128;
    constexpr float   kfc19_OutputScale     = 0.01976315677165985f;
    constexpr int32_t kfc19_OutputZeroPoint = -128;
    constexpr std::size_t kfc19_NumInputs = 8;
    constexpr std::size_t kfc19_NumOutputs = 16;
    constexpr bool kfc19_PerChannel = true;
    constexpr float kfc19_WeightScales[16] = { 0.006594465579837561f, 0.008297527208924294f, 0.006578100845217705f, 0.0054695820435881615f, 0.006482389289885759f, 0.007997551932930946f, 0.00452034268528223f, 0.0064704944379627705f, 0.005820913705974817f, 0.0034055288415402174f, 0.00880933552980423f, 0.005846669897437096f, 0.006832279730588198f, 0.0062702917493879795f, 0.005825148429721594f, 0.004496918525546789f };
    constexpr int32_t kfc19_Multipliers[16] = {
        1565833480, 1970219686, 1561947729, 1298733700, 1539221345, 1898991574,
        2146680070, 1536396953, 1382156212, 1617262540, 2091746835, 1388271932,
        1622301643, 1488859504, 1383161733, 2135556096
    };
    constexpr int32_t kfc19_Shifts[16] = {
            8,     8,     8,     8,     8,     8,     9,     8,     8,     9,     8,     8,
            8,     8,     8,     9
    };
    constexpr int8_t kfc19_Weights[128] = {
           26,  -127,   119,   -20,    -8,   -70,    87,   -96,    18,   127,   -95,    51,
           59,    57,   -71,    12,    99,  -101,   127,   -53,   -67,   -70,    85,   -44,
           45,   108,    -8,    53,   126,    94,  -127,   -91,     6,   -49,   127,    16,
         -125,   -27,    -5,   -22,    35,    44,  -127,    86,    92,    89,   -72,     7,
          -48,    15,   -41,     1,    71,    30,   -13,   127,   117,  -127,    50,  -108,
           32,   -32,    41,    45,    -7,  -126,   113,    19,  -127,    -3,   -18,   -62,
          -47,  -127,     6,    -2,   -75,  -121,   -60,    -8,    15,  -127,    31,    -4,
          -57,   -41,    -4,   -65,   127,   -26,   125,  -111,     9,   -21,    71,   -49,
          -17,   -32,    72,   127,    21,   -47,   -31,   -34,    75,   -65,   127,   102,
          -99,   -60,    33,   -13,    10,   -42,   127,    57,   -36,   -27,    64,   -63,
          127,    71,    26,  -105,   110,    17,   -17,    60
    };
    constexpr bool kfc19_HasBias = true;
    constexpr int32_t kfc19_Biases[16] = {
         3958,  2116,  4183, -3353,  4361,  1064, -3143,  4448,  4779,  -898,  3559,  1571,
         5479,  4323,  5134, -1179
    };

    // Concat concat20 (reads fc19, dwconv12)
    constexpr float   kconcat20_InputScale      = 0.01976315677165985f;
    constexpr int32_t kconcat20_InputZeroPoint  = -128;
    constexpr float   kconcat20_OutputScale     = 0.01976315677165985f;
    constexpr int32_t kconcat20_OutputZeroPoint = -128;
    constexpr std::size_t kconcat20_Pixels = 1;
    constexpr std::size_t kconcat20_InputChannels[2] = {
           16,     8
    };
    constexpr std::size_t kconcat20_OutputChannels = 24;
    constexpr float kconcat20_InputScales[2] = { 0.01976315677165985f, 0.01976315677165985f };
    constexpr int32_t kconcat20_InputZeroPoints[2] = {
         -128,  -128
    };

    // Dense fc21 (reads concat20)
    constexpr float   kfc21_InputScale      = 0.01976315677165985f;
    constexpr int32_t kfc21_InputZeroPoint  = -128;
    constexpr float   kfc21_OutputScale     = 0.06063080579042435f;
    constexpr int32_t kfc21_OutputZeroPoint = -43;
    constexpr std::size_t kfc21_NumInputs = 24;
    constexpr std::size_t kfc21_NumOutputs = 3;
    constexpr bool kfc21_PerChannel = true;
    constexpr float kfc21_WeightScales[3] = { 0.006678349804133177f, 0.005866067949682474f, 0.007331435568630695f };
    constexpr int32_t kfc21_Multipliers[3] = {
        1196745959, 2102373586, 1313777527
    };
    constexpr int32_t kfc21_Shifts[3] = {
            8,     9,     8
    };
    constexpr int8_t kfc21_Weights[72] = {
           33,  -121,    65,  -127,    57,  -117,    56,    88,    78,    -3,   111,    72,
           87,   102,    43,   -79,     0,     0,     0,     0,     0,     0,     0,     0,
          -66,   127,  -125,    98,   -78,    87,   -95,   -97,   -95,    56,  -126,   -65,
          106,   -20,   -17,   -18,     0,     0,     0,     0,     0,     0,     0,     0,
          -37,    20,   -27,    40,   -46,    26,    73,    50,   -34,    19,    21,    87,
          -70,  -103,   -80,   127,   -64,    78,    81,  -103,   -58,    57,    67,    49
    };
    constexpr bool kfc21_HasBias = true;
    constexpr int32_t kfc21_Biases[3] = {
         1275, -9521, -1439
    };

    // Softmax softmax22 (reads fc21)
    constexpr float   ksoftmax22_InputScale      = 0.06063080579042435f;
    constexpr int32_t ksoftmax22_InputZeroPoint  = -43;
    constexpr float   ksoftmax22_OutputScale     = 0.00390625f;
    constexpr int32_t ksoftmax22_OutputZeroPoint = -128;
    constexpr std::size_t ksoftmax22_Rows = 1;
} // namespace ecg
