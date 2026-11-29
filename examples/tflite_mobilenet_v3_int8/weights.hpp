/**
* Copyright (c) 2026 Dan McLeran
*
* GENERATED FILE - do not edit by hand. Regenerate via tinymind_import_tflite.
*/
#pragma once

#include <cstddef>
#include <cstdint>

namespace mnv3 {
    // Activation calibration per tensor.
    constexpr float   kserving_default_keras_tensor_0_Scale     = 0.003921568859368563f;
    constexpr int32_t kserving_default_keras_tensor_0_ZeroPoint = -128;
    constexpr float   kfunctional_1_batch_normalization_1_batchnorm_add_1_functional_1_conv2d_1_convolution_functional_1_batch_normalization_1_batchnorm_sub1_Scale     = 0.03300683945417404f;
    constexpr int32_t kfunctional_1_batch_normalization_1_batchnorm_add_1_functional_1_conv2d_1_convolution_functional_1_batch_normalization_1_batchnorm_sub1_ZeroPoint = 10;
    constexpr float   kfunctional_1_activation_1_mul__functional_1_activation_1_Relu6_functional_1_activation_1_add_functional_1_activation_1_truediv_Scale     = 0.016561346128582954f;
    constexpr int32_t kfunctional_1_activation_1_mul__functional_1_activation_1_Relu6_functional_1_activation_1_add_functional_1_activation_1_truediv_ZeroPoint = -105;
    constexpr float   kfunctional_1_activation_1_2_Relu_functional_1_batch_normalization_1_2_batchnorm_add_1_functional_1_batch_normalization_1_2_batchnorm_mul_1_functional_1_depthwise_conv2d_1_depthwise_functional_1_batch_normalization_1_2_batchnorm_mul_functional_1_batch_normalization_1_2_batchnorm_sub1_Scale     = 0.023033147677779198f;
    constexpr int32_t kfunctional_1_activation_1_2_Relu_functional_1_batch_normalization_1_2_batchnorm_add_1_functional_1_batch_normalization_1_2_batchnorm_mul_1_functional_1_depthwise_conv2d_1_depthwise_functional_1_batch_normalization_1_2_batchnorm_mul_functional_1_batch_normalization_1_2_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_global_average_pooling2d_1_Mean_Scale     = 0.0034393882378935814f;
    constexpr int32_t kfunctional_1_global_average_pooling2d_1_Mean_ZeroPoint = -128;
    constexpr float   kfunctional_1_conv2d_1_2_Relu_functional_1_conv2d_1_2_BiasAdd_functional_1_conv2d_1_2_convolution_functional_1_conv2d_1_2_Squeeze1_Scale     = 0.0035145774018019438f;
    constexpr int32_t kfunctional_1_conv2d_1_2_Relu_functional_1_conv2d_1_2_BiasAdd_functional_1_conv2d_1_2_convolution_functional_1_conv2d_1_2_Squeeze1_ZeroPoint = -128;
    constexpr float   kfunctional_1_activation_2_1_Relu6_functional_1_activation_2_1_add_functional_1_conv2d_2_1_BiasAdd_functional_1_conv2d_2_1_convolution_functional_1_conv2d_2_1_Squeeze_1_Scale     = 0.013573048636317253f;
    constexpr int32_t kfunctional_1_activation_2_1_Relu6_functional_1_activation_2_1_add_functional_1_conv2d_2_1_BiasAdd_functional_1_conv2d_2_1_convolution_functional_1_conv2d_2_1_Squeeze_1_ZeroPoint = -128;
    constexpr float   karith_constant_Scale     = 0.0006535947904922068f;
    constexpr int32_t karith_constant_ZeroPoint = -128;
    constexpr float   kfunctional_1_activation_2_1_truediv_Scale     = 0.0022621748503297567f;
    constexpr int32_t kfunctional_1_activation_2_1_truediv_ZeroPoint = -128;
    constexpr float   kfunctional_1_multiply_1_Mul_Scale     = 0.012117226608097553f;
    constexpr int32_t kfunctional_1_multiply_1_Mul_ZeroPoint = -128;
    constexpr float   kfunctional_1_batch_normalization_2_1_batchnorm_add_1_functional_1_conv2d_3_1_convolution_functional_1_batch_normalization_2_1_batchnorm_sub1_Scale     = 0.03996231406927109f;
    constexpr int32_t kfunctional_1_batch_normalization_2_1_batchnorm_add_1_functional_1_conv2d_3_1_convolution_functional_1_batch_normalization_2_1_batchnorm_sub1_ZeroPoint = -11;
    constexpr float   kfunctional_1_activation_3_1_Relu_functional_1_batch_normalization_3_1_batchnorm_add_1_functional_1_conv2d_4_1_convolution_functional_1_batch_normalization_3_1_batchnorm_sub1_Scale     = 0.02183719351887703f;
    constexpr int32_t kfunctional_1_activation_3_1_Relu_functional_1_batch_normalization_3_1_batchnorm_add_1_functional_1_conv2d_4_1_convolution_functional_1_batch_normalization_3_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_activation_4_1_Relu_functional_1_batch_normalization_4_1_batchnorm_add_1_functional_1_batch_normalization_4_1_batchnorm_mul_1_functional_1_depthwise_conv2d_1_2_depthwise_functional_1_batch_normalization_4_1_batchnorm_mul_functional_1_batch_normalization_4_1_batchnorm_sub1_Scale     = 0.025814125314354897f;
    constexpr int32_t kfunctional_1_activation_4_1_Relu_functional_1_batch_normalization_4_1_batchnorm_add_1_functional_1_batch_normalization_4_1_batchnorm_mul_1_functional_1_depthwise_conv2d_1_2_depthwise_functional_1_batch_normalization_4_1_batchnorm_mul_functional_1_batch_normalization_4_1_batchnorm_sub1_ZeroPoint = -128;
    constexpr float   kfunctional_1_batch_normalization_5_1_batchnorm_add_1_functional_1_conv2d_5_1_convolution_functional_1_batch_normalization_5_1_batchnorm_sub1_Scale     = 0.04178498685359955f;
    constexpr int32_t kfunctional_1_batch_normalization_5_1_batchnorm_add_1_functional_1_conv2d_5_1_convolution_functional_1_batch_normalization_5_1_batchnorm_sub1_ZeroPoint = -3;
    constexpr float   kfunctional_1_batch_normalization_6_1_batchnorm_add_1_functional_1_conv2d_6_1_convolution_functional_1_batch_normalization_6_1_batchnorm_sub1_Scale     = 0.049733053892850876f;
    constexpr int32_t kfunctional_1_batch_normalization_6_1_batchnorm_add_1_functional_1_conv2d_6_1_convolution_functional_1_batch_normalization_6_1_batchnorm_sub1_ZeroPoint = -2;
    constexpr float   kfunctional_1_activation_5_1_mul__functional_1_activation_5_1_Relu6_functional_1_activation_5_1_add_functional_1_activation_5_1_truediv_Scale     = 0.026704242452979088f;
    constexpr int32_t kfunctional_1_activation_5_1_mul__functional_1_activation_5_1_Relu6_functional_1_activation_5_1_add_functional_1_activation_5_1_truediv_ZeroPoint = -114;
    constexpr float   kfunctional_1_batch_normalization_7_1_batchnorm_add_1_functional_1_batch_normalization_7_1_batchnorm_mul_1_functional_1_depthwise_conv2d_2_1_depthwise_functional_1_batch_normalization_7_1_batchnorm_mul_functional_1_batch_normalization_7_1_batchnorm_sub1_Scale     = 0.05968177691102028f;
    constexpr int32_t kfunctional_1_batch_normalization_7_1_batchnorm_add_1_functional_1_batch_normalization_7_1_batchnorm_mul_1_functional_1_depthwise_conv2d_2_1_depthwise_functional_1_batch_normalization_7_1_batchnorm_mul_functional_1_batch_normalization_7_1_batchnorm_sub1_ZeroPoint = -12;
    constexpr float   kfunctional_1_activation_6_1_mul__functional_1_activation_6_1_Relu6_functional_1_activation_6_1_add_functional_1_activation_6_1_truediv_Scale     = 0.033997487276792526f;
    constexpr int32_t kfunctional_1_activation_6_1_mul__functional_1_activation_6_1_Relu6_functional_1_activation_6_1_add_functional_1_activation_6_1_truediv_ZeroPoint = -117;
    constexpr float   kfunctional_1_global_average_pooling2d_1_2_Mean_Scale     = 0.0146134402602911f;
    constexpr int32_t kfunctional_1_global_average_pooling2d_1_2_Mean_ZeroPoint = -104;
    constexpr float   kfunctional_1_conv2d_7_1_Relu_functional_1_conv2d_7_1_BiasAdd_functional_1_conv2d_7_1_convolution_functional_1_conv2d_7_1_Squeeze1_Scale     = 0.012864263728260994f;
    constexpr int32_t kfunctional_1_conv2d_7_1_Relu_functional_1_conv2d_7_1_BiasAdd_functional_1_conv2d_7_1_convolution_functional_1_conv2d_7_1_Squeeze1_ZeroPoint = -128;
    constexpr float   kfunctional_1_activation_7_1_Relu6_functional_1_activation_7_1_add_functional_1_conv2d_8_1_BiasAdd_functional_1_conv2d_8_1_convolution_functional_1_conv2d_8_1_Squeeze_1_Scale     = 0.022281194105744362f;
    constexpr int32_t kfunctional_1_activation_7_1_Relu6_functional_1_activation_7_1_add_functional_1_conv2d_8_1_BiasAdd_functional_1_conv2d_8_1_convolution_functional_1_conv2d_8_1_Squeeze_1_ZeroPoint = -128;
    constexpr float   kfunctional_1_activation_7_1_truediv_Scale     = 0.0037135325837880373f;
    constexpr int32_t kfunctional_1_activation_7_1_truediv_ZeroPoint = -128;
    constexpr float   kfunctional_1_multiply_1_2_Mul_Scale     = 0.022144168615341187f;
    constexpr int32_t kfunctional_1_multiply_1_2_Mul_ZeroPoint = -113;
    constexpr float   kfunctional_1_batch_normalization_8_1_batchnorm_add_1_functional_1_conv2d_9_1_convolution_functional_1_batch_normalization_8_1_batchnorm_sub1_Scale     = 0.05827521160244942f;
    constexpr int32_t kfunctional_1_batch_normalization_8_1_batchnorm_add_1_functional_1_conv2d_9_1_convolution_functional_1_batch_normalization_8_1_batchnorm_sub1_ZeroPoint = -1;
    constexpr float   kfunctional_1_add_1_Add_Scale     = 0.05827521160244942f;
    constexpr int32_t kfunctional_1_add_1_Add_ZeroPoint = -1;
    constexpr float   kfunctional_1_batch_normalization_9_1_batchnorm_add_1_functional_1_conv2d_10_1_convolution_functional_1_batch_normalization_9_1_batchnorm_sub1_Scale     = 0.048950184136629105f;
    constexpr int32_t kfunctional_1_batch_normalization_9_1_batchnorm_add_1_functional_1_conv2d_10_1_convolution_functional_1_batch_normalization_9_1_batchnorm_sub1_ZeroPoint = -23;
    constexpr float   kfunctional_1_activation_8_1_mul__functional_1_activation_8_1_Relu6_functional_1_activation_8_1_add_functional_1_activation_8_1_truediv_Scale     = 0.030306775122880936f;
    constexpr int32_t kfunctional_1_activation_8_1_mul__functional_1_activation_8_1_Relu6_functional_1_activation_8_1_add_functional_1_activation_8_1_truediv_ZeroPoint = -116;
    constexpr float   kfunctional_1_global_average_pooling2d_2_1_Mean_Scale     = 0.01684085838496685f;
    constexpr int32_t kfunctional_1_global_average_pooling2d_2_1_Mean_ZeroPoint = -107;
    constexpr float   kfunctional_1_dense_1_MatMul_functional_1_dense_1_BiasAdd_Scale     = 0.06618832051753998f;
    constexpr int32_t kfunctional_1_dense_1_MatMul_functional_1_dense_1_BiasAdd_ZeroPoint = -41;
    constexpr float   kfunctional_1_activation_9_1_mul__functional_1_activation_9_1_Relu6_functional_1_activation_9_1_add_functional_1_activation_9_1_truediv_Scale     = 0.045002371072769165f;
    constexpr int32_t kfunctional_1_activation_9_1_mul__functional_1_activation_9_1_Relu6_functional_1_activation_9_1_add_functional_1_activation_9_1_truediv_ZeroPoint = -120;
    constexpr float   kfunctional_1_dense_1_2_MatMul_functional_1_dense_1_2_BiasAdd_Scale     = 0.22028644382953644f;
    constexpr int32_t kfunctional_1_dense_1_2_MatMul_functional_1_dense_1_2_BiasAdd_ZeroPoint = -41;
    constexpr float   kStatefulPartitionedCall_1_0_Scale     = 0.00390625f;
    constexpr int32_t kStatefulPartitionedCall_1_0_ZeroPoint = -128;

    // Conv conv0 (reads the model's input)
    constexpr float   kconv0_InputScale      = 0.003921568859368563f;
    constexpr int32_t kconv0_InputZeroPoint  = -128;
    constexpr float   kconv0_OutputScale     = 0.03300683945417404f;
    constexpr int32_t kconv0_OutputZeroPoint = 10;
    constexpr std::size_t kconv0_InputHeight = 8;
    constexpr std::size_t kconv0_InputWidth = 8;
    constexpr std::size_t kconv0_InputChannels = 1;
    constexpr std::size_t kconv0_KernelHeight = 3;
    constexpr std::size_t kconv0_KernelWidth = 3;
    constexpr std::size_t kconv0_StrideH = 1;
    constexpr std::size_t kconv0_StrideW = 1;
    constexpr std::size_t kconv0_NumFilters = 16;
    constexpr std::size_t kconv0_PadTop = 1;
    constexpr std::size_t kconv0_PadLeft = 1;
    constexpr std::size_t kconv0_PadBottom = 1;
    constexpr std::size_t kconv0_PadRight = 1;
    constexpr std::size_t kconv0_OutputHeight = 8;
    constexpr std::size_t kconv0_OutputWidth = 8;
    constexpr bool kconv0_PerChannel = true;
    constexpr float kconv0_WeightScales[16] = { 0.01589520089328289f, 0.011860556900501251f, 0.0175895057618618f, 0.012147479690611362f, 0.017348602414131165f, 0.011019433848559856f, 0.01386716403067112f, 0.013240126892924309f, 0.009761307388544083f, 0.009647661820054054f, 0.012439772486686707f, 0.011579851619899273f, 0.01413948554545641f, 0.00837623979896307f, 0.011360633186995983f, 0.014303524047136307f };
    constexpr int32_t kconv0_Multipliers[16] = {
        2076451311, 1549390228, 1148892441, 1586872057, 1133157375, 1439511084,
        1811521045, 1729608769, 1275157179, 1260311220, 1625055390, 1512720616,
        1847095453, 1094220465, 1484083267, 1868524435
    };
    constexpr int32_t kconv0_Shifts[16] = {
            9,     9,     8,     9,     8,     9,     9,     9,     9,     9,     9,     9,
            9,     9,     9,     9
    };
    constexpr int8_t kconv0_Weights[144] = {
         -107,   -23,    -2,   127,    22,  -111,   -65,    21,    94,    65,    11,   -39,
          127,   -47,   -90,   -30,   100,    16,    82,   127,   -62,   -24,    30,    21,
          -78,   -17,    -9,   -30,   -96,   -73,    94,     5,  -127,   -28,   112,    -5,
          -67,  -127,   -40,    57,    47,   109,   -33,   -61,    -4,  -124,    12,    -4,
          -21,   127,     7,    59,    66,  -107,     2,    29,    45,    23,    -2,   -31,
          -56,   -21,  -127,  -107,   107,    49,    16,    38,  -127,   -29,   119,    31,
           81,    61,    45,   -61,    56,    49,  -127,     3,     5,   -85,   -63,  -106,
           54,    46,  -127,   -85,   -66,    85,    13,   109,     2,  -127,    56,   107,
            8,  -113,   -11,  -127,   -78,    77,   -16,   -85,    61,    32,   -13,   -41,
          -25,   -81,   -21,   -18,   -62,    32,    41,   127,    45,   -39,  -125,   -75,
            6,   127,    96,   114,    83,    69,     5,   -68,     8,  -127,   -22,   -15,
          -60,    37,   -75,  -127,   108,    64,    54,    32,   -32,  -121,   -58,    -2
    };
    constexpr bool kconv0_HasBias = true;
    constexpr int32_t kconv0_Biases[16] = {
         4537, -7558, -4584,  7365,  4875,  1990, 11593, -7811, -6070, 24662, -3268, 13011,
        -1668, -14021, 25477,  5958
    };

    // HardSwish hardswish1 (reads conv0)
    constexpr float   khardswish1_InputScale      = 0.03300683945417404f;
    constexpr int32_t khardswish1_InputZeroPoint  = 10;
    constexpr float   khardswish1_OutputScale     = 0.016561346128582954f;
    constexpr int32_t khardswish1_OutputZeroPoint = -105;

    // DepthwiseConv dwconv2 (reads hardswish1)
    constexpr float   kdwconv2_InputScale      = 0.016561346128582954f;
    constexpr int32_t kdwconv2_InputZeroPoint  = -105;
    constexpr float   kdwconv2_OutputScale     = 0.023033147677779198f;
    constexpr int32_t kdwconv2_OutputZeroPoint = -128;
    constexpr std::size_t kdwconv2_InputHeight = 8;
    constexpr std::size_t kdwconv2_InputWidth = 8;
    constexpr std::size_t kdwconv2_InputChannels = 16;
    constexpr std::size_t kdwconv2_KernelHeight = 3;
    constexpr std::size_t kdwconv2_KernelWidth = 3;
    constexpr std::size_t kdwconv2_StrideH = 2;
    constexpr std::size_t kdwconv2_StrideW = 2;
    constexpr std::size_t kdwconv2_NumFilters = 16;
    constexpr std::size_t kdwconv2_PadTop = 0;
    constexpr std::size_t kdwconv2_PadLeft = 0;
    constexpr std::size_t kdwconv2_PadBottom = 1;
    constexpr std::size_t kdwconv2_PadRight = 1;
    constexpr std::size_t kdwconv2_OutputHeight = 4;
    constexpr std::size_t kdwconv2_OutputWidth = 4;
    constexpr bool kdwconv2_PerChannel = true;
    constexpr float kdwconv2_WeightScales[16] = { 0.010696172714233398f, 0.007672396022826433f, 0.0062947263941168785f, 0.007589710410684347f, 0.009221999906003475f, 0.00967325083911419f, 0.009156887419521809f, 0.009749503806233406f, 0.0103961993008852f, 0.008739604614675045f, 0.008509252220392227f, 0.009741045534610748f, 0.008221739903092384f, 0.0064937942661345005f, 0.012254233472049236f, 0.007688233163207769f };
    constexpr int32_t kdwconv2_Multipliers[16] = {
        2114027264, 1516397950, 1244110728, 1500055690, 1822666832, 1911853572,
        1809797783, 1926924463, 2054739518, 1727324617, 1681797001, 1925252742,
        1624972107, 1283455166, 1210983796, 1519528055
    };
    constexpr int32_t kdwconv2_Shifts[16] = {
            7,     7,     7,     7,     7,     7,     7,     7,     7,     7,     7,     7,
            7,     7,     6,     7
    };
    constexpr int8_t kdwconv2_Weights[144] = {
          -26,   -26,   102,    29,   127,    25,    34,   -66,  -108,    18,    79,   -35,
           11,    37,    32,   -36,    27,   127,    67,   -23,   127,  -115,   -59,   -94,
           45,   -72,   124,    66,    86,   127,   -20,    64,   103,   -47,  -120,  -126,
          -65,    50,   124,    29,   -16,   117,   -40,   -46,  -127,    39,  -127,   -53,
           26,    93,    98,   -89,    57,    30,   -95,    16,   -19,    87,   127,   101,
          -23,    56,   -63,   127,     0,    12,   -57,    94,   -12,   -86,   -19,   -48,
          -64,   -73,    46,   109,   -94,    58,  -127,   -66,    47,   -42,  -127,    17,
          -50,  -104,   -49,   -26,   -35,   -62,   -79,  -127,   -28,    -7,   -64,   -12,
          -88,   -31,    57,    30,   111,    44,   -77,   -50,   -67,   -77,  -127,  -126,
           -4,  -127,    31,   117,    88,    37,   -55,    34,   110,    92,    20,   127,
           56,   -68,   -98,   -47,   -43,    54,   -49,    12,   127,   -54,   -63,   -61,
            1,   -93,    53,    34,   100,    10,  -107,   -18,   -77,    -4,    75,   127
    };
    constexpr bool kdwconv2_HasBias = true;
    constexpr int32_t kdwconv2_Biases[16] = {
         -575, -1965,  2828, -2200, -1288,   -27, -2087,   -42,   755,  2751,  3453,  1342,
          268, -3522,  2902,  1468
    };

    // Mean mean3 (reads dwconv2)
    constexpr float   kmean3_InputScale      = 0.023033147677779198f;
    constexpr int32_t kmean3_InputZeroPoint  = -128;
    constexpr float   kmean3_OutputScale     = 0.0034393882378935814f;
    constexpr int32_t kmean3_OutputZeroPoint = -128;
    constexpr std::size_t kmean3_InputHeight = 4;
    constexpr std::size_t kmean3_InputWidth = 4;
    constexpr std::size_t kmean3_InputChannels = 16;

    // Conv conv4 (reads mean3)
    constexpr float   kconv4_InputScale      = 0.0034393882378935814f;
    constexpr int32_t kconv4_InputZeroPoint  = -128;
    constexpr float   kconv4_OutputScale     = 0.0035145774018019438f;
    constexpr int32_t kconv4_OutputZeroPoint = -128;
    constexpr std::size_t kconv4_InputHeight = 1;
    constexpr std::size_t kconv4_InputWidth = 1;
    constexpr std::size_t kconv4_InputChannels = 16;
    constexpr std::size_t kconv4_KernelHeight = 1;
    constexpr std::size_t kconv4_KernelWidth = 1;
    constexpr std::size_t kconv4_StrideH = 1;
    constexpr std::size_t kconv4_StrideW = 1;
    constexpr std::size_t kconv4_NumFilters = 8;
    constexpr std::size_t kconv4_PadTop = 0;
    constexpr std::size_t kconv4_PadLeft = 0;
    constexpr std::size_t kconv4_PadBottom = 0;
    constexpr std::size_t kconv4_PadRight = 0;
    constexpr std::size_t kconv4_OutputHeight = 1;
    constexpr std::size_t kconv4_OutputWidth = 1;
    constexpr bool kconv4_PerChannel = true;
    constexpr float kconv4_WeightScales[8] = { 0.003948085010051727f, 0.0036657284945249557f, 0.0049850051291286945f, 0.00362485577352345f, 0.003659187350422144f, 0.003653809893876314f, 0.004279621876776218f, 0.0042249527759850025f };
    constexpr int32_t kconv4_Multipliers[8] = {
        2124048434, 1972142152, 1340952932, 1950152849, 1968623052, 1965730010,
        1151206740, 1136500899
    };
    constexpr int32_t kconv4_Shifts[8] = {
            8,     8,     7,     8,     8,     8,     7,     7
    };
    constexpr int8_t kconv4_Weights[128] = {
           22,   -37,     3,  -100,  -127,   120,     3,    71,   102,    10,   103,    89,
          -21,   -10,    53,    52,   -40,   -38,    32,    35,  -120,    64,   -78,    39,
          -56,    65,   106,  -127,   -44,   -66,    -1,    -9,   -84,   -37,    94,    97,
          -59,   -45,   -48,   -62,   -63,   102,   127,   -48,    79,   -75,    11,    83,
         -115,    21,   -71,    33,    80,  -102,    66,   127,    43,    58,    26,   -19,
          109,   -78,    69,     4,   -64,    30,   -85,   -37,     5,   -75,   -87,   102,
          100,   126,  -125,   -71,    13,   -16,  -127,    66,     9,  -122,   117,   -20,
         -121,   -45,   106,  -106,   -41,    59,  -118,    78,  -127,    32,   -32,    19,
          -16,    39,    -9,    -6,   -55,   -33,  -127,   -39,    98,    29,    17,   -69,
            6,    26,    19,    54,    44,    64,  -117,    80,    79,   -32,    59,   -66,
          -59,    79,  -105,  -127,    12,  -106,     0,    96
    };
    constexpr bool kconv4_HasBias = true;
    constexpr int32_t kconv4_Biases[8] = {
          988, -1968,  6749, -1854, -1317, -3240, -4723, -5547
    };

    // Conv conv5 (reads conv4)
    constexpr float   kconv5_InputScale      = 0.0035145774018019438f;
    constexpr int32_t kconv5_InputZeroPoint  = -128;
    constexpr float   kconv5_OutputScale     = 0.013573048636317253f;
    constexpr int32_t kconv5_OutputZeroPoint = -128;
    constexpr std::size_t kconv5_InputHeight = 1;
    constexpr std::size_t kconv5_InputWidth = 1;
    constexpr std::size_t kconv5_InputChannels = 8;
    constexpr std::size_t kconv5_KernelHeight = 1;
    constexpr std::size_t kconv5_KernelWidth = 1;
    constexpr std::size_t kconv5_StrideH = 1;
    constexpr std::size_t kconv5_StrideW = 1;
    constexpr std::size_t kconv5_NumFilters = 16;
    constexpr std::size_t kconv5_PadTop = 0;
    constexpr std::size_t kconv5_PadLeft = 0;
    constexpr std::size_t kconv5_PadBottom = 0;
    constexpr std::size_t kconv5_PadRight = 0;
    constexpr std::size_t kconv5_OutputHeight = 1;
    constexpr std::size_t kconv5_OutputWidth = 1;
    constexpr bool kconv5_PerChannel = true;
    constexpr float kconv5_WeightScales[16] = { 0.003352510742843151f, 0.003954177722334862f, 0.004066684283316135f, 0.004517334513366222f, 0.004124104510992765f, 0.0036825642455369234f, 0.002212691819295287f, 0.003905672114342451f, 0.002893252531066537f, 0.002274277852848172f, 0.003758008126169443f, 0.0031893535051494837f, 0.0033720331266522408f, 0.003736702958121896f, 0.0025848313234746456f, 0.004086497705429792f };
    constexpr int32_t kconv5_Multipliers[16] = {
        1908955073, 1125775307, 1157806520, 1286109023, 1174154362, 2096891028,
        1259930123, 1111965504, 1647448590, 1294997862, 2139849571, 1816051616,
        1920071324, 2127718183, 1471830292, 1163447506
    };
    constexpr int32_t kconv5_Shifts[16] = {
           10,     9,     9,     9,     9,    10,    10,     9,    10,    10,    10,    10,
           10,    10,    10,     9
    };
    constexpr int8_t kconv5_Weights[128] = {
           -5,   -64,   -41,    14,     0,    49,    20,  -127,  -127,   -20,    94,    26,
           23,  -109,    43,    53,   -59,   -11,   127,    17,    51,   -32,   111,    93,
           83,    53,  -127,    86,    66,   -91,    53,    49,   -48,   -34,  -127,   100,
          -94,    28,    42,    75,    63,   -24,    65,    16,    85,    10,   -93,   127,
          105,   -30,   127,   -32,   -63,   -46,    56,    17,    -6,   101,  -121,  -112,
          127,     0,    28,    96,  -102,  -106,    46,   120,   127,   100,    44,   -36,
         -118,    68,   126,   -45,  -126,    68,    48,  -127,   -76,    28,   -40,    18,
         -127,   -79,   -63,   -56,    63,   -94,  -127,    62,   -62,   119,  -113,  -116,
          108,   127,   -22,   -41,  -123,  -114,    65,    40,   -93,   -48,    50,    35,
          127,   -70,    94,    15,   111,    67,    41,    29,    77,    30,    33,   127,
           59,   -61,  -127,   -70,    94,    -2,     2,    52
    };
    constexpr bool kconv5_HasBias = true;
    constexpr int32_t kconv5_Biases[16] = {
        255081, 212396, 213707, 192121, 205938, 234356, 392291, 211003, 294458, 379536, 231223, 262948,
        258285, 226451, 333641, 206869
    };

    // Mul mul6 (reads conv5)
    constexpr float   kmul6_InputScale      = 0.013573048636317253f;
    constexpr int32_t kmul6_InputZeroPoint  = -128;
    constexpr float   kmul6_InputBScale     = 0.0006535947904922068f;
    constexpr int32_t kmul6_InputBZeroPoint = -128;
    constexpr float   kmul6_OutputScale     = 0.0022621748503297567f;
    constexpr int32_t kmul6_OutputZeroPoint = -128;
    constexpr std::size_t kmul6_Size = 16;
    constexpr std::size_t kmul6_BroadcastSize = 1;
    constexpr bool kmul6_PerChannel = false;
    constexpr float   kmul6_WeightScale = 0.0f;
    constexpr int32_t kmul6_Multiplier  = 1077952571;
    constexpr int32_t kmul6_Shift       = 7;
    constexpr int8_t kmul6_Weights[1] = {
          127
    };
    constexpr bool kmul6_HasBias = false;

    // Mul mul7 (reads dwconv2, mul6)
    constexpr float   kmul7_InputScale      = 0.023033147677779198f;
    constexpr int32_t kmul7_InputZeroPoint  = -128;
    constexpr float   kmul7_InputBScale     = 0.0022621748503297567f;
    constexpr int32_t kmul7_InputBZeroPoint = -128;
    constexpr float   kmul7_OutputScale     = 0.012117226608097553f;
    constexpr int32_t kmul7_OutputZeroPoint = -128;
    constexpr std::size_t kmul7_Size = 256;
    constexpr std::size_t kmul7_BroadcastSize = 16;

    // Conv conv8 (reads mul7)
    constexpr float   kconv8_InputScale      = 0.012117226608097553f;
    constexpr int32_t kconv8_InputZeroPoint  = -128;
    constexpr float   kconv8_OutputScale     = 0.03996231406927109f;
    constexpr int32_t kconv8_OutputZeroPoint = -11;
    constexpr std::size_t kconv8_InputHeight = 4;
    constexpr std::size_t kconv8_InputWidth = 4;
    constexpr std::size_t kconv8_InputChannels = 16;
    constexpr std::size_t kconv8_KernelHeight = 1;
    constexpr std::size_t kconv8_KernelWidth = 1;
    constexpr std::size_t kconv8_StrideH = 1;
    constexpr std::size_t kconv8_StrideW = 1;
    constexpr std::size_t kconv8_NumFilters = 16;
    constexpr std::size_t kconv8_PadTop = 0;
    constexpr std::size_t kconv8_PadLeft = 0;
    constexpr std::size_t kconv8_PadBottom = 0;
    constexpr std::size_t kconv8_PadRight = 0;
    constexpr std::size_t kconv8_OutputHeight = 4;
    constexpr std::size_t kconv8_OutputWidth = 4;
    constexpr bool kconv8_PerChannel = true;
    constexpr float kconv8_WeightScales[16] = { 0.009433767758309841f, 0.011492978781461716f, 0.014295249246060848f, 0.011041863821446896f, 0.007202418055385351f, 0.008381919004023075f, 0.010788100771605968f, 0.011193434707820415f, 0.009416108019649982f, 0.011596991680562496f, 0.009145822376012802f, 0.011774439364671707f, 0.011761477217078209f, 0.01316717267036438f, 0.007526353932917118f, 0.014295748434960842f };
    constexpr int32_t kconv8_Multipliers[16] = {
        1572561405, 1915821475, 1191472899, 1840622891, 1200606687, 1397223534,
        1798321873, 1865888991, 1569617616, 1933159899, 1524562365, 1962739531,
        1960578807, 1097450567, 1254605161, 1191514505
    };
    constexpr int32_t kconv8_Shifts[16] = {
            8,     8,     7,     8,     8,     8,     8,     8,     8,     8,     8,     8,
            8,     7,     8,     7
    };
    constexpr int8_t kconv8_Weights[256] = {
          -82,    54,    76,  -108,     0,    10,    16,  -116,    72,    87,    17,    30,
         -121,  -127,   -86,  -111,   -80,   -75,   -28,   -85,    25,    39,   125,   -29,
          -37,   -34,    -2,   127,   -70,   -41,   -62,   -56,    98,    49,  -105,    -3,
          -56,   127,    60,   -18,   124,  -122,   -84,    33,    39,   -90,   -45,    63,
           51,    48,   -58,  -124,   -60,   -23,    33,   -48,   -11,    -9,    60,  -127,
          -34,   -73,   -94,  -101,    70,  -115,    79,   103,     5,  -121,    50,   -86,
           35,   115,    46,   -99,   -56,   109,  -127,    91,    78,    37,   127,   -30,
          110,   119,   -20,  -100,    94,   -98,   -76,    43,    82,  -123,   -88,    76,
           67,   -91,    79,   -59,  -105,   -35,    58,   -46,    73,   -74,   -27,     2,
          127,    73,    27,   -61,    77,   -48,    36,    99,    76,    82,    62,   -77,
          -95,  -107,     9,  -108,    -1,   -60,  -127,     7,    10,    49,    92,   120,
          -29,   127,    25,    41,   -70,    36,    57,    27,    94,   -33,    39,   -84,
          -36,   -52,  -100,    -3,    60,     7,   -23,    54,  -127,    48,  -118,   -55,
           77,    91,   -67,    62,   127,  -122,   -44,    27,    98,   -11,    93,    60,
          -10,   112,    27,     5,    90,    77,    18,   -21,    25,   121,   -90,   -74,
           12,    51,    92,    37,  -120,  -127,    69,   -77,   112,    85,   -43,   -82,
         -117,    -2,    80,    29,    80,   110,    38,    39,   -61,  -111,   -79,   127,
           36,   -58,   -32,   -46,    12,  -127,    -2,    41,   -30,   -12,   -65,   -22,
          -22,    62,    10,    95,   -45,   110,  -105,    34,    77,   108,  -107,   122,
          -23,   -96,   -79,    17,     6,   -93,   -71,    54,  -127,    41,    12,   121,
           52,   -42,    75,   -28,   -20,    41,    85,    30,     0,   109,  -127,    69,
          -13,   -19,    44,    44
    };
    constexpr bool kconv8_HasBias = true;
    constexpr int32_t kconv8_Biases[16] = {
         5048,  3763, -1068,  8982, -1974, -3762, -1583,  2922, -9162,  4692, -8275,   639,
         -439,  1547,  2286, -5811
    };

    // Conv conv9 (reads conv8)
    constexpr float   kconv9_InputScale      = 0.03996231406927109f;
    constexpr int32_t kconv9_InputZeroPoint  = -11;
    constexpr float   kconv9_OutputScale     = 0.02183719351887703f;
    constexpr int32_t kconv9_OutputZeroPoint = -128;
    constexpr std::size_t kconv9_InputHeight = 4;
    constexpr std::size_t kconv9_InputWidth = 4;
    constexpr std::size_t kconv9_InputChannels = 16;
    constexpr std::size_t kconv9_KernelHeight = 1;
    constexpr std::size_t kconv9_KernelWidth = 1;
    constexpr std::size_t kconv9_StrideH = 1;
    constexpr std::size_t kconv9_StrideW = 1;
    constexpr std::size_t kconv9_NumFilters = 64;
    constexpr std::size_t kconv9_PadTop = 0;
    constexpr std::size_t kconv9_PadLeft = 0;
    constexpr std::size_t kconv9_PadBottom = 0;
    constexpr std::size_t kconv9_PadRight = 0;
    constexpr std::size_t kconv9_OutputHeight = 4;
    constexpr std::size_t kconv9_OutputWidth = 4;
    constexpr bool kconv9_PerChannel = true;
    constexpr float kconv9_WeightScales[64] = { 0.0030094129033386707f, 0.003194978926330805f, 0.003013113746419549f, 0.00359329697676003f, 0.0029298162553459406f, 0.0035598978865891695f, 0.0027924554888159037f, 0.0033133539836853743f, 0.00302161555737257f, 0.0033967129420489073f, 0.002422179328277707f, 0.0033304591197520494f, 0.003821156919002533f, 0.002759971423074603f, 0.0037993474397808313f, 0.0026516530197113752f, 0.003535090247169137f, 0.003694571554660797f, 0.0033601783215999603f, 0.0037413351237773895f, 0.003590049920603633f, 0.003332022111862898f, 0.003800302278250456f, 0.004094236996024847f, 0.005269758868962526f, 0.0029072545003145933f, 0.0029570686165243387f, 0.0037586737889796495f, 0.0032326248474419117f, 0.0027326936833560467f, 0.0027668627444654703f, 0.002664837520569563f, 0.0033128804061561823f, 0.003073817817494273f, 0.003887670114636421f, 0.0036500615533441305f, 0.004795812536031008f, 0.0034534509759396315f, 0.0028231185860931873f, 0.004065293353050947f, 0.005009084474295378f, 0.0037987278774380684f, 0.003258719341829419f, 0.003631680039688945f, 0.0033668207470327616f, 0.002422145800665021f, 0.0029410587158054113f, 0.0031281658448278904f, 0.003382135881111026f, 0.0035215059760957956f, 0.002400672063231468f, 0.0025373687967658043f, 0.004324675537645817f, 0.0035538803786039352f, 0.0029185235034674406f, 0.0026147786993533373f, 0.0026228330098092556f, 0.002832144033163786f, 0.0035893546883016825f, 0.003306926926597953f, 0.003395151114091277f, 0.0034557387698441744f, 0.0034946203231811523f, 0.0037169507704675198f };
    constexpr int32_t kconv9_Multipliers[64] = {
        1513824117, 1607169341, 1515685751, 1807535157, 1473784638, 1790734422,
        1404688091, 1666715513, 1519962415, 1708647546, 1218428179, 1675319904,
        1922155479, 1388347640, 1911184663, 1333860265, 1778255442, 1858479279,
        1690269546, 1882002744, 1805901791, 1676106136, 1911664975, 2059522872,
        1325422653, 1462435405, 1487493386, 1890724608, 1626106358, 1374626127,
        1391814180, 1340492460, 1666477289, 1546221703, 1955613593, 1836089426,
        1206218108, 1737188463, 1420112540, 2044963360, 1259859170, 1910873004,
        1639232664, 1826842978, 1693610883, 1218411314, 1479439930, 1573560376,
        1701314851, 1771422150, 1207609386, 1276371905, 1087720153, 1787707437,
        1468104048, 1315311386, 1319362943, 1424652608, 1805552068, 1663482512,
        1707861900, 1738339291, 1757897868, 1869736689
    };
    constexpr int32_t kconv9_Shifts[64] = {
            7,     7,     7,     7,     7,     7,     7,     7,     7,     7,     7,     7,
            7,     7,     7,     7,     7,     7,     7,     7,     7,     7,     7,     7,
            6,     7,     7,     7,     7,     7,     7,     7,     7,     7,     7,     7,
            6,     7,     7,     7,     6,     7,     7,     7,     7,     7,     7,     7,
            7,     7,     7,     7,     6,     7,     7,     7,     7,     7,     7,     7,
            7,     7,     7,     7
    };
    constexpr int8_t kconv9_Weights[1024] = {
           48,   -41,    81,    80,    64,    17,    57,   103,  -127,    37,     1,   -94,
           65,    54,    62,    57,   127,    36,   -70,    72,    60,    -9,   -22,   -71,
           -1,    10,   -97,   -39,    44,    75,    17,   -56,   125,     9,    17,   -54,
           34,    65,    15,   -15,   -87,   -26,    -5,  -127,    30,    87,   -84,    61,
           16,   -21,   127,   -65,   -84,    40,     9,  -103,    39,     8,  -104,    37,
           87,   117,    44,   -28,    48,     5,    94,   127,    60,    78,   -20,   106,
           62,     4,   -74,    13,    -5,   -55,    69,   -84,   -79,   -37,   -17,   -35,
          -42,    68,    29,    64,   127,   -48,     3,   -39,    -9,   -86,    61,   -64,
           -7,    12,   -71,  -127,    92,    57,    13,   -22,   122,   -64,    69,   -78,
          -42,   -71,    64,   111,   -56,   -13,    83,   103,   -47,    39,    22,    90,
          108,    42,    32,   102,   -76,    89,   -42,  -127,   122,    39,    16,   -75,
           53,    23,   -80,  -127,   -74,    70,   -33,  -119,    25,    58,    98,   -56,
           -1,  -114,   -62,   -37,   103,    43,   -44,   -56,   -42,  -111,  -127,    -9,
          -45,   -95,     0,    -6,   -25,   -99,   -47,    98,   127,   101,    24,    -1,
          -14,   -55,    84,   -88,   -68,    46,    83,   104,    49,   127,   -40,   115,
           35,    48,    43,   -83,  -103,    55,   -40,   -13,    54,   -67,    58,   -14,
           -8,   107,  -104,    10,    30,   -60,  -127,    22,   -59,    56,   -74,    76,
           97,    56,    29,    21,   -63,    41,   -57,   -83,    73,  -114,   -20,    16,
          -63,   -16,    73,  -127,    22,    15,    20,   126,   -45,     7,     2,   -92,
          120,    78,   -63,   109,   -74,   -20,    20,   -35,    12,   -23,   -42,  -127,
          113,   102,    76,    70,  -127,   117,    93,   -83,   -81,   -92,    60,   -47,
          -17,   -31,   -84,    85,   127,    -6,    44,    -2,   -83,   -99,    28,  -106,
          -42,   108,    52,   -24,     1,   -50,  -101,    94,    50,  -127,    69,    -5,
           26,   -53,   -79,   -18,    86,   -75,   -22,   -70,   -10,    51,    52,   -52,
          -20,   127,   -60,     6,    69,   -73,   -15,   -80,    55,   -52,   105,   -58,
            4,    27,    35,     8,   -16,   -23,    -6,    -7,    42,  -118,   -41,   -48,
           56,    98,  -120,    44,    -9,    13,   127,    77,   -66,    31,  -105,  -127,
          -16,    36,   -17,   -62,    -4,   -71,   -19,    21,   -47,    81,    -5,    56,
          -55,  -127,   -83,    15,    51,    -1,    34,    79,   -61,   -15,   -87,   -44,
          -64,    52,    66,    44,    63,    67,   -96,    57,     3,    45,    -7,   -69,
           23,    72,    67,   -15,   -87,   -57,    31,   127,   -67,    13,    36,   -21,
           65,   -49,   -13,   -50,    54,   -24,   -89,    -8,    66,    63,   127,   -20,
          -32,    28,    35,    14,     2,    32,   -43,     6,   -42,   -21,    19,    70,
          -34,   -12,   -92,  -127,   -67,  -118,  -127,    28,    69,   116,    80,    96,
           66,    35,  -102,   -37,  -111,    18,   107,  -109,   -72,   104,   -12,   -69,
          -72,   -14,   101,   -52,   -34,   -16,   127,    92,   -31,    70,   -40,   109,
           66,    33,   -18,    43,   108,  -105,    70,    19,  -106,   -49,  -126,    53,
           24,   -63,    16,   127,   -63,  -122,  -127,    47,   -89,    51,     1,   -62,
          -80,   -52,   -19,   -99,   -44,   -54,   -37,  -112,    23,   -71,   -43,   -99,
          -33,  -127,   -69,  -108,   -98,  -104,    53,    35,     8,   -35,     2,     3,
           87,    21,   -60,   125,  -127,   -90,   -96,   -10,   -26,    85,   -50,   -16,
           52,    58,    61,   -99,    69,    75,    38,    96,   -13,    21,    53,    95,
           68,    25,    75,    51,   127,   -77,   -50,   -16,   -28,  -127,   -46,   -20,
           66,  -112,   -56,   -73,    32,    50,   -72,    19,    20,  -107,     9,    19,
           63,    -8,    58,   -29,    71,   108,   -15,  -106,     4,    36,  -119,  -127,
           61,   104,    59,   -42,    86,    15,    28,    41,   -88,   -44,   -54,   -91,
          103,  -118,   -19,     1,    23,   125,   -10,   127,    36,   -75,   102,   127,
          -54,    11,   -63,   -30,   -25,   -62,   -19,    96,   -54,   -87,    82,    53,
           75,    61,    36,   -23,    -4,   -20,    82,    75,    15,    58,     1,    74,
           83,   127,    48,   -57,    78,   -23,   -40,   -18,   -12,   127,   125,    61,
          -29,   -22,   -49,    45,    90,   -33,     6,     9,    83,   -43,   -20,    39,
           55,   -93,   -93,   -46,  -103,   -57,   -92,   127,   -83,   -93,   -49,  -108,
           84,     0,   125,   -69,    40,   -59,    43,    87,   -13,  -127,    65,   -40,
          -38,   -14,    65,   -86,   -38,   119,    26,    49,   -37,    45,     4,   -45,
          -66,  -127,    67,   -61,    42,    64,    -9,   -40,    -4,   -44,   -31,   127,
          -29,   -58,     8,   -88,   -28,   -66,    68,    37,    25,  -111,   -16,    96,
            0,    14,    53,    16,    30,   -87,   117,   -41,    68,   -85,    43,    44,
         -104,  -127,   -83,    -7,    39,    77,   -81,   -12,   -11,    53,    77,     7,
          -50,  -127,   -43,   -66,    10,   -59,    12,    10,    99,    44,    30,    19,
           64,   -69,  -127,   -90,    99,    13,   -46,    19,   -23,   -53,    88,   -96,
           10,   -10,  -127,   101,   -90,   -16,    32,   -94,   -32,  -100,   -81,    41,
           69,    11,   107,  -100,    -2,  -127,    48,    45,   -60,    18,   -45,     0,
           27,  -120,   -52,  -114,    29,    20,    36,  -101,   -47,     3,   -81,    54,
          -62,   -20,   -56,   -14,    97,   -88,   -69,  -127,    24,   -20,    78,   -56,
         -127,   -63,    -2,   -42,    -5,   -67,   -59,    78,   -74,    11,    35,   -54,
          -14,    15,    84,   -16,    56,    97,   -57,   -45,     0,    80,   -47,   115,
          -53,    -2,    96,    66,    14,   127,   107,     6,    28,     5,    68,   -24,
          -36,   -93,   -18,    82,  -127,  -125,  -118,   -90,   -21,     5,   109,  -104,
           98,   -29,    23,  -120,   -55,   127,   106,    99,   113,    67,    37,   -44,
           38,   -10,   -56,    43,    11,   102,   -73,    12,    46,   -47,    61,    24,
           47,   -69,   -73,    83,  -127,    29,    58,    49,   105,    90,    -6,   127,
          -30,    29,    19,     5,    45,   -29,  -109,    48,   -96,    85,    62,     6,
          -38,    53,   -77,   -94,    28,  -127,   -40,   -92,    -6,    24,    64,    52,
          -13,    65,    50,   -81,  -117,    42,   -52,    -5,   112,    49,    46,   -84,
            7,    48,    62,   -73,   -97,    40,   127,    36,   -36,  -109,    45,   127,
          -45,   103,   114,   112,  -100,    58,   -50,   -48,  -125,    58,    18,   110,
           57,     1,    75,    52,  -127,  -125,  -121,   103,   105,    57,    35,   122,
          -28,   -89,    60,    11,   102,   -44,   105,     9,   -82,   -96,  -105,   -26,
          -56,   101,    70,  -101,   -87,   -17,   127,   -50,   127,    76,   -30,    -7,
          113,    31,   -40,   -91,   -65,   -35,    18,  -118,   -38,   -60,    52,    52,
           45,   -48,     0,   -41,   -69,   121,   126,   -87,   117,    17,   -18,   126,
           18,    -7,   127,   -94,   121,   -44,   -40,    78,    70,    37,   -62,   -19,
           45,   -80,   -22,   -54,     3,    87,  -127,   -38,   -68,   125,  -127,   119,
          -76,    14,   -10,   100,   -28,   120,  -114,    -9,   -94,     2,   -58,   -53,
           -8,    26,   -42,   -37,   -68,   -88,   127,   -38,   -84,     5,   -75,   -77,
          -40,    57,   -55,  -108
    };
    constexpr bool kconv9_HasBias = true;
    constexpr int32_t kconv9_Biases[64] = {
          398,  -239,   774,  -129,   180,   166, -1044,   403,  -168,  1018,  1836,  -105,
         -351,   191,  -405,   -26,   214,  -156,   147,   230,   995,  1058,   371,  -478,
         -109,  -501,  -401,   212,  -666,   800,  1663,  1152,  -104,   178,   623,  -309,
          254,   505,  -957,  -496,   408,   269,   447, -1480,  -754, -2044,   509,   426,
         1012,  -156, -1638,  1050,   428,    -1,    63,  1163,   797,  1228,  -168,  -200,
          488,   291,   -31,   427
    };

    // DepthwiseConv dwconv10 (reads conv9)
    constexpr float   kdwconv10_InputScale      = 0.02183719351887703f;
    constexpr int32_t kdwconv10_InputZeroPoint  = -128;
    constexpr float   kdwconv10_OutputScale     = 0.025814125314354897f;
    constexpr int32_t kdwconv10_OutputZeroPoint = -128;
    constexpr std::size_t kdwconv10_InputHeight = 4;
    constexpr std::size_t kdwconv10_InputWidth = 4;
    constexpr std::size_t kdwconv10_InputChannels = 64;
    constexpr std::size_t kdwconv10_KernelHeight = 3;
    constexpr std::size_t kdwconv10_KernelWidth = 3;
    constexpr std::size_t kdwconv10_StrideH = 1;
    constexpr std::size_t kdwconv10_StrideW = 1;
    constexpr std::size_t kdwconv10_NumFilters = 64;
    constexpr std::size_t kdwconv10_PadTop = 1;
    constexpr std::size_t kdwconv10_PadLeft = 1;
    constexpr std::size_t kdwconv10_PadBottom = 1;
    constexpr std::size_t kdwconv10_PadRight = 1;
    constexpr std::size_t kdwconv10_OutputHeight = 4;
    constexpr std::size_t kdwconv10_OutputWidth = 4;
    constexpr bool kdwconv10_PerChannel = true;
    constexpr float kdwconv10_WeightScales[64] = { 0.010597326792776585f, 0.011272529140114784f, 0.009085124358534813f, 0.00782039575278759f, 0.007908264175057411f, 0.00657013151794672f, 0.007953797467052937f, 0.008279064670205116f, 0.01198485866189003f, 0.012555306777358055f, 0.006535104475915432f, 0.010572814382612705f, 0.010407374240458012f, 0.006520361639559269f, 0.008527692407369614f, 0.01143529824912548f, 0.008315780200064182f, 0.010297579690814018f, 0.012736803852021694f, 0.0066735101863741875f, 0.008936415426433086f, 0.008056841790676117f, 0.00749248219653964f, 0.0063099730759859085f, 0.011674707755446434f, 0.011184182949364185f, 0.006202158983796835f, 0.007931617088615894f, 0.010268395766615868f, 0.006743546575307846f, 0.00980176217854023f, 0.007331788074225187f, 0.005773625336587429f, 0.007323989178985357f, 0.007143623195588589f, 0.0069943745620548725f, 0.009001975879073143f, 0.0073221223428845406f, 0.01241428405046463f, 0.01086847111582756f, 0.008932627737522125f, 0.007684851996600628f, 0.008026218973100185f, 0.016236264258623123f, 0.007489729672670364f, 0.015186656266450882f, 0.010058103129267693f, 0.007395831868052483f, 0.006127931643277407f, 0.008558343164622784f, 0.015884369611740112f, 0.005218924023211002f, 0.01254303939640522f, 0.009277277626097202f, 0.006130924914032221f, 0.008458606898784637f, 0.008665560744702816f, 0.007217240985482931f, 0.009703407995402813f, 0.011018969118595123f, 0.009050339460372925f, 0.00946012046188116f, 0.01159207709133625f, 0.009499098174273968f };
    constexpr int32_t kdwconv10_Multipliers[64] = {
        1232098916, 1310601362, 2112565195, 1818477681, 1838909737, 1527753570,
        1849497600, 1925132027, 1393420402, 1459743591, 1519608727, 1229248979,
        1210014069, 1516180573, 1982945468, 1329525724, 1933669494, 1197248799,
        1480845361, 1551792226, 2077985887, 1873458510, 1742227898, 1467258892,
        1357360686, 1300329786, 1442188867, 1844339994, 1193855728, 1568077797,
        1139602542, 1704861672, 1342541880, 1703048194, 1661107667, 1626402862,
        2093230668, 1702614098, 1443347574, 1263623529, 2077105135, 1786959673,
        1866337783, 1887710361, 1741587853, 1765677617, 1169406040, 1719753784,
        1424928773, 1990072693, 1846797306, 1213557108, 1458317323, 1078623310,
        1425624799, 1966881005, 2015004011, 1678226022, 1128167386, 1281121189,
        2104476658, 1099881545, 1347753626, 1104413291
    };
    constexpr int32_t kdwconv10_Shifts[64] = {
            6,     6,     7,     7,     7,     7,     7,     7,     6,     6,     7,     6,
            6,     7,     7,     6,     7,     6,     6,     7,     7,     7,     7,     7,
            6,     6,     7,     7,     6,     7,     6,     7,     7,     7,     7,     7,
            7,     7,     6,     6,     7,     7,     7,     6,     7,     6,     6,     7,
            7,     7,     6,     7,     6,     6,     7,     7,     7,     7,     6,     6,
            7,     6,     6,     6
    };
    constexpr int8_t kdwconv10_Weights[576] = {
           17,   -36,    80,   -75,     2,     8,   -81,    94,  -127,    88,  -127,    63,
           40,   -36,    43,    64,    65,     8,    43,  -101,   -10,   -11,   -46,   -73,
           85,    11,  -127,   -63,    38,   127,   -52,    55,    25,   -93,   -38,   -44,
          -99,     6,   121,  -127,   105,     2,   102,   102,   -71,  -122,   -61,   -37,
         -127,    79,    24,    28,    49,   -11,   -24,  -105,   -49,   127,    -1,    66,
          -99,    96,    10,   127,    66,    67,   -44,   -30,   -54,   -61,    29,    11,
           39,   -43,   -51,    88,    70,    27,   -31,     0,  -127,   -11,   -16,   -13,
          127,    50,    -3,    -4,   -34,    -8,    -9,    90,   -38,   127,   -98,    -3,
           97,    45,   -37,     2,    20,   -27,   -41,   108,     3,  -120,   127,   -64,
           11,   -25,    97,    29,   -92,   127,   -40,   -30,    34,   -45,    48,   -13,
           87,   127,    20,   -77,   -82,  -114,  -126,   -67,   127,   126,    95,   -26,
          -15,    24,   -84,    56,   -61,     6,  -127,   -97,   -38,    52,  -105,  -110,
          -80,    42,   -11,     4,   125,  -127,    50,     4,    -1,   -41,    30,    21,
          -82,   -31,   -45,   -46,   127,    57,   -12,   -42,   127,     5,    38,    -6,
           42,   -48,    14,    -7,  -127,    91,    74,   -81,    86,    36,    32,   -31,
          -34,   -65,   -18,    26,    22,  -127,    30,   -68,    22,    14,  -102,    18,
         -110,  -127,  -102,    55,    58,    44,  -127,    89,   -97,    63,    30,  -101,
          -53,    79,   -16,   127,    77,    59,   -59,   -42,    78,   104,    38,    -8,
          -42,     6,   -57,  -127,     5,    71,   -58,  -105,    -6,  -127,   -89,    13,
          -17,    12,    13,    -7,     1,   -54,   -92,    -4,   -25,   -49,   -90,   -92,
         -123,  -127,    94,    37,  -118,  -112,   -38,  -127,    -8,   118,   -36,    62,
           74,   -82,    15,   -78,   124,   -50,   -22,   -50,   127,    63,    85,   -27,
           45,    31,    22,   -16,   127,   122,   -69,    22,    85,   -96,   -44,    27,
           64,  -127,    33,   -52,    36,    22,   -76,  -126,   -45,    86,    14,   127,
           68,  -127,    76,   122,   -67,   -17,    35,    26,     3,  -127,    76,   -68,
          -86,    31,   102,   -90,   -92,    36,   127,    98,   -41,    49,   -89,    65,
          -47,    -1,   -50,    51,    35,  -113,    37,  -127,    22,   103,    64,    93,
          -16,  -119,    10,   120,     9,    -5,    75,    52,   127,   103,    49,   -82,
          -65,  -127,   118,     5,    -3,   -99,    28,    28,  -103,   -12,    62,   -19,
           10,    24,   127,   -17,    16,    27,   -60,   -55,   -26,    79,   127,   123,
          -21,     8,   -78,   125,  -122,    81,  -127,   110,    81,    -5,    51,  -117,
          -26,    -5,   127,   -85,   101,   -29,    45,    93,    -9,    28,   127,   -63,
          -10,    26,    30,  -120,   127,     7,    58,   -85,     6,    33,   -34,   -26,
           26,  -127,   -70,   -47,   127,  -100,    -8,   -35,   104,    61,     1,     2,
            1,   -18,     4,   127,    78,   -64,    -2,   -26,    80,   -11,   -89,   -14,
          -74,   -27,  -127,  -121,   -95,   -53,    19,   -69,   -13,    82,    54,   127,
           94,    97,    37,   113,    71,    46,  -127,    53,    38,   110,   127,     8,
           38,   -21,    48,   -79,   -58,    37,   -93,  -127,    -8,   -84,    20,    16,
           85,    37,   -91,   -75,   -89,  -105,    95,    20,   -85,    26,   127,    36,
           97,     0,   127,   -76,   -31,     6,   -40,    -1,   -29,    32,   -41,   -96,
          126,   -90,   -45,    24,   127,   -92,  -122,    72,   107,   -31,    54,  -102,
         -127,    57,    53,   -56,   -64,   -79,    29,    61,   -17,    29,   -55,   127,
           -5,   -81,   -99,    18,    17,   123,   127,   -52,   -85,  -100,    74,   -44,
           92,    43,    58,  -127,    60,   -34,    19,   127,    22,   -47,   109,    -4,
           32,    20,   -65,    -1,   -42,   109,     1,     6,   -79,   127,    46,    81,
          -53,    -4,   -54,    30,   -57,    27,   -11,   127,   -23,    56,   -50,    50,
         -127,   -17,   -44,     3,   102,  -120,    78,   -62,    94,   -46,    56,   127,
           -6,    35,     6,   -54,  -127,    43,    83,    35,    27,   -32,     2,    70
    };
    constexpr bool kdwconv10_HasBias = true;
    constexpr int32_t kdwconv10_Biases[64] = {
         1173, -1389,  3130,   189, -2432,  4456,    51, -1261,  -732, -1264, -3383, -2657,
         -679, -2020, -1091,  6067,  -835,   138, -1993,  -732,  3291,  5914,   661, -3988,
         3307,  3710,  7858,  3857, -1428, -6990,  1562,  2406, -1874,  1612, -1327, -1151,
        -2397,  1458, -1785, -1342, -1059,  -777, -4202,   337,  2191, -1198,  3887,  2709,
        -6781, -2030,  2567,  -351,   911,  1933,  1767,  1060,   134,  -823, -3192, -2391,
          930,  1308, -3397,  -899
    };

    // Conv conv11 (reads dwconv10)
    constexpr float   kconv11_InputScale      = 0.025814125314354897f;
    constexpr int32_t kconv11_InputZeroPoint  = -128;
    constexpr float   kconv11_OutputScale     = 0.04178498685359955f;
    constexpr int32_t kconv11_OutputZeroPoint = -3;
    constexpr std::size_t kconv11_InputHeight = 4;
    constexpr std::size_t kconv11_InputWidth = 4;
    constexpr std::size_t kconv11_InputChannels = 64;
    constexpr std::size_t kconv11_KernelHeight = 1;
    constexpr std::size_t kconv11_KernelWidth = 1;
    constexpr std::size_t kconv11_StrideH = 1;
    constexpr std::size_t kconv11_StrideW = 1;
    constexpr std::size_t kconv11_NumFilters = 24;
    constexpr std::size_t kconv11_PadTop = 0;
    constexpr std::size_t kconv11_PadLeft = 0;
    constexpr std::size_t kconv11_PadBottom = 0;
    constexpr std::size_t kconv11_PadRight = 0;
    constexpr std::size_t kconv11_OutputHeight = 4;
    constexpr std::size_t kconv11_OutputWidth = 4;
    constexpr bool kconv11_PerChannel = true;
    constexpr float kconv11_WeightScales[24] = { 0.003297007642686367f, 0.003233803901821375f, 0.0031649849843233824f, 0.002359587699174881f, 0.0031461010221391916f, 0.002554472303017974f, 0.0031065051443874836f, 0.0032002488151192665f, 0.002607940696179867f, 0.003298379248008132f, 0.0025771241635084152f, 0.003008080180734396f, 0.00366729567758739f, 0.002973780734464526f, 0.002548307878896594f, 0.002103956649079919f, 0.003085849806666374f, 0.003332417691126466f, 0.0026046501006931067f, 0.003301464719697833f, 0.0025701115373522043f, 0.0029121297411620617f, 0.00393136590719223f, 0.0027391035109758377f };
    constexpr int32_t kconv11_Multipliers[24] = {
        1119765103, 1098299171, 1074926152, 1602776972, 2137025156, 1735154572,
        2110129203, 1086902832, 1771473590, 1120230943, 1750541108, 2043272919,
        1245526298, 2019974627, 1730967316, 1429136654, 2096098828, 1131791444,
        1769238416, 1121278864, 1745777701, 1978097484, 1335212662, 1860567435
    };
    constexpr int32_t kconv11_Shifts[24] = {
            8,     8,     8,     9,     9,     9,     9,     8,     9,     8,     9,     9,
            8,     9,     9,     9,     9,     8,     9,     8,     9,     9,     8,     9
    };
    constexpr int8_t kconv11_Weights[1536] = {
          -98,    11,   -65,    33,    29,   -84,   -21,    53,    55,    79,    43,    -1,
          -97,     7,    83,    15,   -51,   -18,    18,   -29,    53,     3,   -84,    -1,
          -18,   -59,    48,    26,   -76,    21,   -58,   -26,   -13,    41,    52,    -3,
           -8,    45,   -14,    40,  -127,    54,   -38,    77,    44,    93,    89,   -49,
          -26,    -2,   -50,    63,    58,   -64,     5,   -63,   -43,   -39,    98,   -15,
            3,   -33,    91,    75,   -15,    19,    53,    60,   -22,     4,    66,   -15,
           34,    -3,    59,   -40,   -32,   -52,    39,    26,     8,   -18,   -23,   -26,
          -45,   -97,    58,    88,    77,    -7,   -83,   107,    90,   -85,    45,   -88,
           61,    48,   -82,   -52,    63,    86,    52,    71,    37,    65,    -3,    18,
           37,   -53,    48,   -87,    27,   -30,  -127,     6,   -29,   -34,   -19,   -73,
           -1,    29,   -54,   -61,    -9,    58,    29,    43,   -44,   -16,    68,    10,
          -43,    59,    18,   -58,   -39,   -85,    43,   -61,   -34,    70,  -106,   107,
           13,    24,    58,   -43,   -39,    21,   -25,    16,     9,   -47,   -43,     6,
           77,    51,    64,   -56,    11,   -89,    95,    46,    26,    14,   -13,   -71,
            5,   -44,    21,    -2,    68,    30,    24,    -4,   -37,    60,   -36,   -17,
           57,    27,    71,  -127,   -13,   -13,   -34,  -101,    97,   -18,    26,    -8,
           13,     3,    33,   -45,   -54,   124,   -10,   122,    83,    65,    11,   -66,
         -110,   -53,   -67,    24,    14,   -42,   -33,   103,    42,   -58,    35,   -32,
          -11,    69,   -53,   121,   -93,   -96,   -91,   -80,    90,   -40,    84,    10,
          -37,    41,   -16,    32,  -120,    24,    91,    -7,    21,    75,   -99,   -30,
          -16,   104,   127,    26,   -41,    74,    59,    -7,   -52,   -25,   -91,    33,
          -75,    58,   -55,   -95,   -52,   -64,    58,    74,   -60,   -41,    41,    70,
           49,    12,   -27,   -90,   -20,    10,  -101,     0,    85,   -50,   -33,    23,
          -92,    17,    84,   -66,   111,    23,    75,    73,   -87,    44,    65,    45,
          -21,   -65,    -4,    63,  -105,   -96,   -50,    10,  -117,   -22,   -50,   112,
           -2,    46,   -77,   -15,   -76,   -48,   -73,   -44,    58,    91,    10,    47,
            1,   127,    29,    45,    38,    -3,   -45,   -80,   -14,   -61,   -31,   -52,
          -20,    36,   -44,   -38,   -28,    88,   -14,    12,    53,    36,    66,   -29,
          -66,   -25,    19,   127,  -100,   -74,    30,    20,     8,    64,   -61,    96,
          -33,     8,   -20,   -46,    99,   -61,   -86,   -73,    44,    41,    19,   -84,
          -88,   -86,   -60,   -57,   -70,    45,   -29,    90,    76,    46,   -35,   119,
           97,    82,    81,     8,   -70,   -81,     4,    80,    77,   -55,    47,  -102,
         -108,   -63,    24,   -11,   -34,    13,   -66,   -22,    83,  -111,   -28,    19,
         -118,   -12,    47,    49,    -1,   -11,    93,   -90,    26,    10,   -68,    67,
           25,    59,    52,   -98,   -60,    22,   -45,    63,  -127,    36,   -45,   -73,
          -90,  -105,   -83,   102,   -18,    36,   -82,    94,   -61,   -92,   -58,    26,
           18,    30,    48,     7,    45,    20,   -30,   -66,   -30,     4,   -31,   -92,
           54,    35,    36,   -61,    37,    53,    34,  -101,   127,    55,    62,    26,
          -70,   -78,    -5,    89,    25,    46,   -10,    63,    88,   -21,    77,   -50,
            0,   -45,    86,   -10,   -18,    -4,   -40,   -16,     3,    95,  -120,   109,
          -60,   110,    27,    -3,  -121,    34,    42,   -65,   -32,   -27,   -39,   -57,
           75,   -11,   -77,   -24,    66,     5,    -6,   -72,     1,   -14,   -14,   -60,
          -66,    85,     2,    59,   -54,   -44,     3,    21,   -59,    62,   123,   -95,
          -65,    48,   109,    22,  -109,   -57,    98,    34,    56,    81,    71,   -30,
           -3,   -84,   -12,    65,    50,    86,   -91,   -61,   -46,   127,    88,   102,
         -109,    92,    78,     0,   122,    70,    11,  -100,   101,    82,     9,   116,
          -59,     8,    87,    46,   -99,   102,   121,   -63,   -13,  -120,    72,   -27,
            9,   -93,   109,    19,   -31,   -20,    83,   111,   -59,  -113,    42,   -27,
          -50,   -32,    21,   -33,   -57,    44,   -34,    26,    -8,   -69,   -60,   -17,
          -30,    60,   -77,    37,   -69,    46,    23,    -5,    36,    17,  -106,   -73,
            2,   -86,   -57,    52,   -15,    72,    61,    99,    45,   -43,    16,    -6,
          -77,  -102,    95,    30,   -78,    54,   -35,   -56,    19,    75,   -35,    29,
          -33,   -79,   -43,    77,   -16,    -1,  -127,    71,   -93,    83,   -72,    38,
          -28,    -8,     1,    22,    25,   -90,   -85,   -18,     9,    70,    59,   -47,
           30,   -42,   -25,   -67,   127,    74,    -9,   -43,    40,    -5,  -112,   117,
           49,    42,   -37,  -112,    24,   117,    -7,   105,    49,   -81,    26,   -17,
           41,   -50,   -77,    41,   -13,   -51,    33,   -65,   -49,   -27,   -62,    14,
         -100,   -24,   111,   -30,   -80,    -9,    89,    65,   -19,   -48,   -60,   -24,
            0,   -38,    13,   120,    48,   -24,    69,  -105,    35,    27,    81,   -63,
          114,     1,    56,    77,    66,   -20,   -18,    14,   -59,    74,   -35,    12,
           49,    69,   -71,    61,   -21,    -8,    76,    42,    43,   -77,   127,    40,
           11,    21,    60,    45,    46,   -59,   -86,   -35,    41,    75,   -63,   -11,
           -3,   -37,    93,   -74,   -18,   -11,    88,    62,    52,   -26,    53,   -80,
           43,     4,   -77,    66,   -83,    36,     1,    41,    31,    97,   -36,    41,
           33,   -35,   -81,   -10,    14,   -27,    70,    46,   -20,    59,    61,   -35,
           -4,    85,   -19,   109,    -6,   -62,    -7,    33,    -3,  -127,    29,    35,
          -84,     7,    85,    14,   -99,    67,   -37,   -60,    58,   -37,    71,    -8,
           77,   -27,    47,   -19,   -80,  -100,     2,     7,   -52,    -8,    30,   -54,
           -6,    10,   -16,    78,    -5,    16,    -3,    75,    -3,    19,   -53,   -12,
          -36,   -28,   -13,    -4,   127,     5,    80,   -81,   -42,   -80,   -65,   -71,
           93,    79,   -73,   -84,   127,   -55,    59,   -63,   -22,  -107,    -1,    69,
         -114,   -54,    36,    38,   -17,   -23,   -31,    90,    91,   -16,    39,   118,
          -26,    19,    59,   -35,    -2,  -103,   -38,    40,    39,   113,     7,   -42,
           50,   -10,     8,   -40,    70,   -24,   -85,     5,    13,    -2,    68,    17,
          -42,    43,    28,     4,    37,     3,   -74,    64,     5,   -81,   -54,   -89,
           45,   -35,    37,   -15,   -14,   -29,   -50,   -80,   -95,   -45,   -55,   -79,
          -53,   -11,    91,   -23,    18,   -74,    99,  -113,    78,    23,   -93,   -79,
           17,   -39,    76,   -60,   -21,   -57,   -67,  -116,    94,    20,    41,    66,
           -8,   -72,    -8,   -62,  -126,    45,    38,   127,   -93,  -114,    38,   -46,
           20,   -59,   -85,   -30,   -82,   -32,    -2,   -32,   -66,   -80,     4,    -8,
           93,   117,    34,    66,   -68,  -110,   -14,    52,   -92,  -112,    90,   -19,
           87,   -23,  -112,   -62,     7,   -76,    30,  -127,   -48,     4,    47,   123,
           89,   -26,   -68,   123,   -41,    55,   -45,    12,  -119,   -45,     0,   -97,
           69,    -7,   -46,  -106,    64,   -13,    15,   -14,  -113,    26,    27,   -91,
          -18,     0,   -12,   -54,    23,    79,  -122,   -85,  -117,    -6,    86,    80,
           13,    25,    88,     6,   -88,    74,    39,   -21,   -25,    26,    50,    93,
          -67,    41,   -38,    70,    34,   -16,     2,   -86,   -54,   -49,    87,    48,
           72,    56,    81,    10,    16,   -34,   111,   -34,    19,    70,    95,    13,
           63,    40,   -62,    66,   111,    30,    62,    83,   -43,    27,     6,    30,
           -9,    59,    56,   -35,   -41,   -79,   -47,   -50,    89,   -87,    -1,   -84,
         -106,  -127,    75,   -83,    49,   -54,   -98,   -55,   -52,   -26,    32,   -73,
           22,    32,    -6,    15,    10,   -80,    13,   -68,    62,   -16,    -8,    61,
         -127,    33,     7,   -10,    44,    14,    -9,    44,   -69,    53,   -37,   -62,
           -6,    23,    12,   -67,    36,   -20,   -38,    52,    68,    59,   -70,   -68,
          -69,   -32,    -7,    93,   -59,    45,    18,     6,   -62,    -6,    78,    45,
           19,  -117,    73,   -82,    39,   -14,   -51,    14,    82,    31,    47,    66,
          -54,   -59,    32,    10,   -45,   -70,    17,    72,    12,    77,   -34,    36,
            9,    45,   -18,    -1,   -42,   -12,   -79,    -8,   -84,    62,    15,    59,
          -79,    71,    62,   -52,   -85,   -85,   -25,   -89,   -21,    90,    48,   -18,
          -55,    26,    40,    85,   -83,    34,   -51,  -110,    35,    69,    80,    53,
          -63,   -31,   112,    88,    22,   -35,     4,    37,    83,   -88,   -54,   -38,
          127,    -1,   -13,   -65,   -63,   114,    79,   -82,    42,    14,  -103,   -40,
          -15,    32,   114,    10,   106,   -53,   -41,     7,  -105,   104,    55,   -30,
          -48,   -35,     6,   -74,    95,   -59,   -37,   -46,    15,   -22,    35,    26,
           58,    34,   -87,   109,     6,   -64,    61,   -24,    24,    70,   -29,    -3,
           29,    75,    21,   -35,    33,    30,   -60,   -78,  -127,    38,    36,   -28,
          103,    -3,    29,   -33,    -7,    58,   -14,   -71,   -29,   -11,   -32,   -45,
          -34,   105,    86,   -40,    83,  -106,    70,    56,    24,     8,   -80,     4,
          -74,    67,     1,   -75,    25,    27,   -37,   -85,   -66,    72,    13,    43,
           -6,    76,    80,    43,    47,   -63,   -15,   -82,   -53,    49,   -71,    84,
          119,     7,   -68,   -60,    75,   -30,   -88,    39,   -29,   -26,   127,    35,
           90,    -5,   -19,   -39,    81,     6,    82,    42,   114,    26,    -6,   -22,
          -80,   -30,    38,    24,    66,   -69,   -78,    75,   -95,    23,    14,   -48,
           14,    74,   -81,    31,   -46,   -89,    46,  -108,    51,    60,   -33,    18,
          -71,    78,   -76,    44,    53,   -80,    85,   -74,    36,   -54,   -30,   -36,
         -103,    84,   -36,    39,   -13,  -101,   -22,    59,    92,   -14,    67,    80,
          -19,    84,    43,   -48,    27,   -51,  -127,    71,   -62,    37,   -16,    80,
          -74,   -64,    20,    -9,    -2,    57,   -20,     9,    37,   100,     9,   103,
          -36,    53,    68,    65,    -2,    44,    -4,     0,    15,    71,   -17,    15,
           35,    -9,    12,    18,    50,     4,     6,    64,    25,   -17,    91,    45,
          -18,   -41,    77,    18,   -83,   -13,   -62,    83,    24,    -7,    66,   -19,
          -84,    -2,    71,   -95,   -64,   -50,    17,   -74,     0,   127,    32,     6,
           78,    18,   -87,    42,    11,    -5,  -124,    48,    39,   105,    -7,    55,
          -14,    -5,    75,   -40,   -49,    34,   -35,    -2,     3,  -118,     2,   -99,
          -71,   -80,    -4,   -62,   -10,    65,    57,   -51,  -114,    38,    31,   123,
          -23,   -59,   -76,    21,     6,    59,   -23,   -51,    -5,   -28,   -69,   -14,
          101,    -9,   -86,   -91,    67,   -91,   127,   -63,   -68,   -79,   -80,  -106,
         -108,   -82,    55,    96,    53,   -35,   -18,   -60,     9,     7,  -100,   -50
    };
    constexpr bool kconv11_HasBias = true;
    constexpr int32_t kconv11_Biases[24] = {
         -280, -2426,  -157, -1071,   122,  -162, 12156, -1562, -17898,  8427,  -850, -14711,
         1187, -4289, 23048,  7397, -5616,  1425,   404, -1263, -8368,  4650, -11563, 12525
    };

    // Conv conv12 (reads conv11)
    constexpr float   kconv12_InputScale      = 0.04178498685359955f;
    constexpr int32_t kconv12_InputZeroPoint  = -3;
    constexpr float   kconv12_OutputScale     = 0.049733053892850876f;
    constexpr int32_t kconv12_OutputZeroPoint = -2;
    constexpr std::size_t kconv12_InputHeight = 4;
    constexpr std::size_t kconv12_InputWidth = 4;
    constexpr std::size_t kconv12_InputChannels = 24;
    constexpr std::size_t kconv12_KernelHeight = 1;
    constexpr std::size_t kconv12_KernelWidth = 1;
    constexpr std::size_t kconv12_StrideH = 1;
    constexpr std::size_t kconv12_StrideW = 1;
    constexpr std::size_t kconv12_NumFilters = 72;
    constexpr std::size_t kconv12_PadTop = 0;
    constexpr std::size_t kconv12_PadLeft = 0;
    constexpr std::size_t kconv12_PadBottom = 0;
    constexpr std::size_t kconv12_PadRight = 0;
    constexpr std::size_t kconv12_OutputHeight = 4;
    constexpr std::size_t kconv12_OutputWidth = 4;
    constexpr bool kconv12_PerChannel = true;
    constexpr float kconv12_WeightScales[72] = { 0.0027586999349296093f, 0.004234935622662306f, 0.003611477091908455f, 0.0027036177925765514f, 0.0030061136931180954f, 0.002492954023182392f, 0.002784552751109004f, 0.003953208215534687f, 0.004352102056145668f, 0.003896556096151471f, 0.0030321511439979076f, 0.0031400853767991066f, 0.0026938519440591335f, 0.0024486747570335865f, 0.0035648182965815067f, 0.003999471664428711f, 0.0024080679286271334f, 0.0023221441078931093f, 0.004263078328222036f, 0.003698649350553751f, 0.004097041208297014f, 0.00342932203784585f, 0.004511081147938967f, 0.0030865685548633337f, 0.0027535271365195513f, 0.0030354235786944628f, 0.0034877751022577286f, 0.0038761456962674856f, 0.0026795316953212023f, 0.0035809774417430162f, 0.0030510493088513613f, 0.003578595584258437f, 0.003931836690753698f, 0.004889632575213909f, 0.0033868371974676847f, 0.00369513058103621f, 0.0034187689889222383f, 0.0031961160711944103f, 0.0027313667815178633f, 0.0034167044796049595f, 0.0033796571660786867f, 0.003656085580587387f, 0.003411844838410616f, 0.002072475617751479f, 0.003429309232160449f, 0.003976090811192989f, 0.002829095581546426f, 0.004121936857700348f, 0.003183859633281827f, 0.003272673115134239f, 0.003302604891359806f, 0.0034031779505312443f, 0.002909495495259762f, 0.002525188960134983f, 0.004078391473740339f, 0.003396623535081744f, 0.0028086237143725157f, 0.002621274907141924f, 0.003285086015239358f, 0.0028569765854626894f, 0.003244405845180154f, 0.003346917452290654f, 0.004772556480020285f, 0.0035507220309227705f, 0.0038542072288691998f, 0.004726608749479055f, 0.0032164917793124914f, 0.003712818492203951f, 0.0031441813334822655f, 0.0030226006638258696f, 0.003085425589233637f, 0.0028262592386454344f };
    constexpr int32_t kconv12_Multipliers[72] = {
        1274234728, 1956103298, 1668129785, 1248792462, 1388514356, 1151487536,
        1286176062, 1825974305, 2010222101, 1799806871, 1400540972, 1450395451,
        1244281647, 1131035084, 1646578236, 1847343245, 1112278919, 2145181959,
        1969102324, 1708394374, 1892410307, 1583992945, 2083654038, 1425676201,
        1271845429, 1402052499, 1610992230, 1790379372, 1237667170, 1654042094,
        1409269974, 1652941921, 1816102865, 1129252869, 1564369332, 1706769066,
        1579118525, 1476275851, 1261609631, 1578164935, 1561052899, 1688734304,
        1575920282, 1914539796, 1583987030, 1836543703, 1306750253, 1903909528,
        1470614641, 1511637306, 1525462698, 1571917074, 1343886718, 1166376751,
        1883796054, 1568889611, 1297294363, 1210758545, 1517370785, 1319628400,
        1498580744, 1545930529, 1102214331, 1640067216, 1780246064, 1091602776,
        1485687325, 1714939056, 1452287360, 1396129636, 1425148269, 1305440156
    };
    constexpr int32_t kconv12_Shifts[72] = {
            8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     9,     8,     8,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     8,     8,     8,     8,     7,     8,     8,
            8,     8,     8,     8,     8,     8,     8,     9,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,
            8,     8,     7,     8,     8,     7,     8,     8,     8,     8,     8,     8
    };
    constexpr int8_t kconv12_Weights[1728] = {
           12,    89,     3,    24,   -38,    82,    18,   -86,   120,  -127,   -81,   -16,
           66,   -30,  -103,   -84,    12,    88,    20,    74,    31,   -19,    59,    61,
          -19,    -5,   -96,   -21,   -20,   -18,    75,    41,   -70,   -43,   -49,   -26,
           61,  -127,     8,   -39,   -40,   -45,   -16,   -65,   -43,    40,    -5,   101,
           82,    57,     1,    41,   126,   -40,     5,   -43,    -6,    88,    27,    98,
          -80,    31,     0,    37,   -40,    28,  -127,   -52,    17,    46,    81,   100,
           33,   -40,   -60,   127,  -110,   -43,     2,   -11,    26,    45,    25,    40,
           39,  -109,   123,  -111,   -41,    50,   -23,  -107,   127,    99,   -32,   -81,
          -28,   -65,  -118,   -37,    69,    42,   -28,     6,   -62,    -5,    -2,   127,
           77,    79,   -86,   -77,   -33,   -81,   -29,    38,   -75,   -43,    15,    20,
          -74,   -79,    76,  -109,    14,   -75,   122,  -127,   -95,    84,    61,   -59,
          -84,    52,   -20,     5,   -67,   -81,   126,   111,   -60,   114,   -28,    79,
           27,    83,   -56,   -45,    14,    89,    64,    79,    22,   -85,    64,   -48,
          -27,    78,   -25,    -8,  -126,    67,  -127,    82,    54,   -30,   -36,   -88,
          -41,    52,    59,   102,    99,   -72,    71,    64,    81,   -55,   -34,    60,
          -39,    42,     7,  -127,   -27,    48,   -41,   -47,   104,    12,     4,     7,
           36,   -60,   -52,   -98,    55,     8,    54,    -2,    -2,   -94,   -47,     4,
          -69,   -48,    78,   -69,    20,  -105,    33,   -21,   -44,    24,    72,   127,
           66,    -6,   -45,    46,   109,   -26,    67,     6,   -28,   127,    -8,   -48,
          -29,    42,   -10,   -22,    28,   -40,    12,     6,   -31,   -85,   -64,   -14,
           47,  -105,    61,   -46,   127,     8,  -101,   -35,    58,   104,   -55,   103,
            9,   -17,    16,   -58,   110,   -27,    53,    -1,   -92,   -18,   -13,   -81,
           -9,   -85,   122,    13,   -24,   -15,   127,    16,   -26,    49,    -7,   -43,
           24,   -47,   -50,    46,   -36,    28,    14,    20,    44,   -55,   -84,   -10,
          -19,    97,    63,   -75,    79,   100,  -119,  -101,   -74,   -18,    92,    -3,
           80,    59,   -28,    35,   -84,  -111,   -26,   -88,    73,    58,  -127,   -87,
         -127,   -80,   -85,   -47,   126,   -78,    -7,    41,     5,    28,    99,   -17,
         -114,     9,   114,    21,   -40,     6,    17,    49,    84,   127,   113,    46,
          -40,    14,     6,    24,    54,   -53,    75,    51,  -127,    97,   -39,    64,
           85,   -97,   -55,   105,    -1,   120,  -115,    32,    35,   -70,    87,   -83,
          -61,    53,    84,     5,   -54,   -71,     5,    24,    75,    20,  -127,   -61,
          -65,    83,   -15,   -55,   -10,   -22,    16,    81,   -44,    -9,   -10,    30,
           15,   126,    51,    83,    -6,   -42,   -49,    23,    65,    78,   -40,    69,
           69,    40,  -127,  -107,   -51,     9,   -12,    58,   -43,    60,    98,   -34,
           91,  -104,    31,   -31,  -127,   -60,   106,    97,  -115,    17,  -112,   -30,
          -16,   -29,   -47,    83,    59,   -22,   -74,   -88,    32,    51,    35,     7,
           82,   -19,   -52,   -98,   -29,   -31,   127,    38,    -3,    68,    -7,    27,
           -6,    17,   -26,   -24,   -90,   -90,   -47,   124,   -67,    28,   -38,   -70,
          -78,   -61,    44,   -62,    19,    -9,  -109,    49,    80,    56,   -47,   127,
           71,    25,  -105,   -54,   -35,    84,    73,     1,   -70,   -90,    74,     2,
          -30,    77,   -13,   -51,    41,   -91,   -33,  -107,   -84,   -33,    98,   -65,
           40,   -68,  -127,    -9,   -54,    25,    79,  -113,    68,   -82,   -11,   -55,
          -43,   -80,    63,     1,   -35,    59,   115,    -4,   -48,   -41,    35,   -10,
         -127,    93,    23,    46,    78,    40,    81,    20,    42,   -82,   123,    26,
          -20,    44,    36,   -42,   -25,   -67,    81,    27,    56,    10,     4,    -4,
           16,    -7,    33,    79,   -91,   -19,   -43,    42,   -15,   -45,   -35,  -127,
            7,    84,   -26,    18,     6,   127,  -101,   -87,   -31,    87,    81,   -55,
           84,   -70,     4,   -57,   -54,   -19,   -23,  -100,   -93,    24,   -64,   -59,
          -28,    37,   -63,     3,   -89,   127,   -37,   -56,    42,   -57,    16,   -69,
           81,    13,    17,  -100,     7,   -24,    87,    29,    34,  -106,    74,   104,
           25,   -22,   -31,   -44,   -12,   -38,   -77,   -37,    17,   -58,    24,   -51,
          -49,   108,    61,    97,   -46,   -67,   -37,  -113,   107,   -46,    14,   127,
           -1,   -76,   -59,    14,   -65,    64,   115,    77,    25,   -28,   -41,  -127,
          -14,   -18,   -73,    23,   -87,    11,   -27,   -48,    64,   -69,    13,    59,
           -1,    85,   -89,    64,  -105,    49,   -14,    34,    45,    82,    80,   -22,
          -68,   -80,   -59,   -26,   -47,   -55,    42,  -127,    25,    90,   -60,    24,
           61,   -77,   -79,    60,  -110,   109,    59,    62,   -85,  -114,   -43,  -127,
          -22,    53,    43,  -116,    10,    58,    -1,   -80,   -10,    59,   -78,    22,
          -45,   -34,    32,     4,    23,   -90,     3,   -55,   -77,    27,    82,   -41,
          -65,    66,    75,  -127,   -59,   102,   -51,   -12,    40,   -33,   -41,    31,
          127,    19,   -34,   -34,   -35,    -3,    45,   -10,   102,   -59,    99,   -85,
          -73,   -23,    27,    62,    95,    85,   -91,   -76,    29,    16,   -75,   -98,
           67,   -82,   -76,    73,    59,   -61,    28,     7,    71,    11,    38,    75,
          -82,  -126,   -52,   -52,   127,    75,   -38,   -71,    16,   -87,   -25,    53,
           53,    29,   -41,   -76,    44,   -23,    -3,    23,    38,   -64,   -66,   -19,
          -44,   -36,    58,     9,    23,    61,    10,    11,   -78,    71,  -127,    23,
          -11,    51,    64,    12,    48,   -73,   -49,    59,    22,    -5,   -14,   -54,
           41,   -77,    28,  -104,   -55,  -100,   -15,     2,   127,   -42,   -66,    61,
         -106,   110,   -11,    41,    30,   -64,   121,   -87,   127,   -31,    81,   -80,
          -26,   -74,    98,   -30,     8,   -25,    52,   -56,   -94,   -51,    92,   -52,
           39,   -10,   -89,   122,    40,    33,   -62,     5,   -26,   -67,    65,    79,
          -80,    57,    78,   -17,    76,    -5,    22,   127,    29,   -81,    49,    16,
           22,   -81,   -43,  -127,   -62,    45,   -27,   -92,    27,    41,   -10,  -119,
            6,    65,   110,   -46,    87,    13,   -96,   -12,    84,   -37,   -53,   -33,
           32,  -103,   -29,   -43,    61,   -69,    75,   -72,   -14,   -21,    16,   -48,
          107,    68,   -97,  -127,    95,    38,    17,    64,  -121,   -33,   -53,    81,
          -58,   -94,   127,    46,   -31,   -52,   -19,  -110,    53,  -127,  -119,   -15,
         -107,   -31,   -24,   115,   -47,   -55,  -113,   -27,    51,   -72,    75,    79,
          -29,   -78,   -75,    45,   -53,   -86,    40,    54,   -79,    86,  -127,    15,
           29,    73,    33,    93,   -31,    91,  -107,   -20,    30,  -100,   -34,    24,
           36,   -17,   123,   -49,    56,    53,    53,   -56,  -116,   -65,   -95,    14,
           56,   -79,   -31,   -89,    24,   -54,    -7,   -27,    93,   -49,    46,  -127,
           61,    44,    -9,    27,   -56,   -46,    42,    63,   -52,    30,    28,    33,
         -127,   -40,   -15,   -41,   -40,    57,    59,    74,    77,     4,   -53,   -91,
           21,   -53,   -28,   116,     2,   127,  -100,   -85,    45,   112,     9,   -86,
          -13,    82,    38,   -55,    -8,  -107,    27,   -28,   -50,   -83,     8,   -42,
         -114,  -103,   -65,    87,   -28,    53,    81,    14,     3,    39,   110,   114,
          127,   103,   -94,  -108,   -95,   -25,   -70,  -100,   -95,    69,    41,    46,
          -54,   127,    74,    41,  -119,   -11,   -26,    28,   -59,  -105,   -39,   -65,
          -65,    84,     7,     7,    30,   -60,   -25,   -67,   -58,   -56,    55,    -8,
          -51,   -52,   -70,   -15,    80,   127,    92,    88,    40,   112,    33,   -42,
          -75,    83,   -34,    59,   -32,   -52,    43,    96,   -73,    46,    38,    51,
           63,    68,  -123,    59,   122,   -60,    20,    39,    40,  -127,   -62,   -45,
           91,   -97,    66,    35,   -39,  -111,   -98,   -52,   -56,    15,   -21,   -22,
          -82,   -12,   -12,     1,   -48,    34,   -70,    15,    39,  -127,    31,    47,
          -69,    92,    -7,    44,   -47,   -25,   -27,    -2,     6,   -91,    20,    17,
           91,  -100,    59,   -67,   -67,    29,    42,  -127,    29,    45,    54,    59,
           65,    -3,    97,    74,   -15,    22,   127,    -2,    14,   -31,   -78,   -26,
          -18,   110,    45,    85,    64,     1,    82,   119,   -89,    68,   -21,    13,
           -2,   -43,    42,   -12,   -50,    34,  -113,   127,   -61,    52,    24,  -116,
          101,    73,    81,   -16,   -49,    -8,  -116,   -26,   -41,    66,   -24,    49,
           53,   -36,   -97,   127,   -90,    86,    79,     8,   -61,   102,   -46,    96,
           60,     5,    45,   115,    14,   -22,    16,   127,   -61,   -30,    29,   -85,
          120,    44,    83,    29,   -79,   -31,    12,   -83,   -31,    80,    48,   -27,
           -2,    -4,   -74,   -99,   -63,   127,   -87,    91,   113,  -125,   115,    85,
         -123,     7,   -91,    -9,    13,   -60,   -26,    90,    -7,   -60,    67,   -15,
            2,    91,    69,    14,    49,    52,   108,   -63,  -120,  -112,  -127,   -22,
           95,    -5,    61,   -51,    43,   116,    60,  -107,    84,   -34,   -17,    -9,
           15,    25,   101,   -52,    35,   -80,   -51,   -52,     3,    72,    59,   -35,
         -127,     1,    25,     8,    44,   -30,   -34,    35,    39,   110,   -15,    77,
          -86,   -22,    22,   -47,   -63,   -14,   -63,   125,   -59,    -8,  -127,   -41,
           27,    36,    47,     9,   -29,   -59,   -28,   -36,    -2,    70,   -35,   104,
         -127,    81,    77,    29,    93,   -59,    60,    27,   -12,  -103,     4,    26,
          -45,   -19,   121,    39,   -40,   -71,   -87,   -72,   -97,   -31,   127,   -42,
           34,   111,  -109,    78,   -68,   125,     7,  -127,    26,     6,    78,    67,
          -15,    80,    77,    53,    34,   -12,    22,    26,    23,    14,    46,   109,
            0,   127,   -61,    50,   -27,     6,   -82,   -95,    66,   124,    85,    52,
           68,   -36,    46,   -20,    14,   -21,   -60,   -21,   -24,     8,    -8,    53,
         -117,   -21,   117,   -35,    67,    48,   118,    62,   110,    71,   -53,    62,
          -80,    39,   127,     4,    11,   120,    12,   -99,    95,     8,  -102,   -42,
          -55,   -18,    35,   -17,    13,    -1,    61,   -54,    59,   107,    92,    24,
           32,    45,   -50,   -75,   -51,    33,    28,    34,    78,  -127,    56,     9,
          -64,   -85,    54,    69,    25,   -56,   115,    -7,    -1,   -53,     6,    33,
            7,  -104,    65,    53,    -7,   -33,    68,  -127,   -52,    30,    -3,   -31,
          127,   -80,    65,    40,   -26,   -32,    62,    46,     4,   -64,    28,   -32,
          -83,    -4,   -15,   -23,   -33,    35,     7,   -35,     5,   -81,   -63,   119,
          -40,    64,   -34,   -95,   -74,    35,   -59,   -91,   -38,    -5,   -55,    43,
           25,     4,   127,    15,    54,    21,   -70,   -39,     1,   -10,    -8,   106,
          -88,   -10,   -19,    56,    39,    20,    42,   -33,    79,   -32,   -14,   -14,
          -96,   -65,     5,   -29,  -127,    67,    44,   -78,    92,    64,   -19,    47,
           25,    71,    21,    13,   -12,    38,    -7,   -29,  -127,    69,    38,   -98,
          -69,    15,    46,     0,    96,   -29,   -72,   -13,    -3,    37,   -16,   -53,
          -85,   -12,    19,    18,    48,   -35,    37,    67,     5,    39,    32,    53,
          -69,   103,  -120,    52,    15,   -29,     7,   -14,    15,  -127,    60,   -68,
           39,    -7,    15,   -38,   -52,   -28,     3,    80,    79,   -72,    69,    16,
          105,    40,    41,    51,    36,    78,    67,    70,  -127,   -46,   -29,    99,
          -13,    14,   -64,  -112,     4,   -33,    15,   127,   -73,   -21,     2,    54,
           23,   -30,   -27,   101,     0,   -72,    19,   -72,   -11,   -53,  -116,    73,
           81,   -32,    83,   -75,    23,    12,    91,   -44,   -44,    91,    10,   127,
          -95,    40,   106,    -3,    -6,    52,   -77,   -74,   -36,   106,    -9,   -96,
           35,   127,    89,    -1,    48,   -57,   -20,    56,     4,   -81,    -2,   -37,
          -27,   -18,   -96,   -69,    53,    24,    37,    87,   -14,     3,    26,    -7,
          -10,    26,    29,     9,   100,    57,  -109,    14,    46,    81,    62,   -27,
           73,   -77,   -11,   105,    19,   -84,    50,  -127,    70,    62,   115,    73
    };
    constexpr bool kconv12_HasBias = true;
    constexpr int32_t kconv12_Biases[72] = {
         -167,  -828,   771,  -726,  -554,  1189, -1024,   423,  -801, -1466,  -551,   430,
          199,  -830,    14,   365,  -270,  -942,  -287,   476,  -152,   262,   415,  -905,
         -874,   -52,  -332,  -371,    44,  -170, -1288,    35,  -568, -1120,  -284,  -431,
        -1145,  -741,    35,  -445,  -656,   103,   -93,   681,  -430,   -74, -1743,   272,
        -1147,   312,   232,  -434, -1215,  -757, -1584,  -356,   936,   415, -1244, -1477,
        -1559,  -238, -1117,  -422, -1173,  -479,  -223,   441, -2161,   101,  -997, -2401
    };

    // HardSwish hardswish13 (reads conv12)
    constexpr float   khardswish13_InputScale      = 0.049733053892850876f;
    constexpr int32_t khardswish13_InputZeroPoint  = -2;
    constexpr float   khardswish13_OutputScale     = 0.026704242452979088f;
    constexpr int32_t khardswish13_OutputZeroPoint = -114;

    // DepthwiseConv dwconv14 (reads hardswish13)
    constexpr float   kdwconv14_InputScale      = 0.026704242452979088f;
    constexpr int32_t kdwconv14_InputZeroPoint  = -114;
    constexpr float   kdwconv14_OutputScale     = 0.05968177691102028f;
    constexpr int32_t kdwconv14_OutputZeroPoint = -12;
    constexpr std::size_t kdwconv14_InputHeight = 4;
    constexpr std::size_t kdwconv14_InputWidth = 4;
    constexpr std::size_t kdwconv14_InputChannels = 72;
    constexpr std::size_t kdwconv14_KernelHeight = 5;
    constexpr std::size_t kdwconv14_KernelWidth = 5;
    constexpr std::size_t kdwconv14_StrideH = 1;
    constexpr std::size_t kdwconv14_StrideW = 1;
    constexpr std::size_t kdwconv14_NumFilters = 72;
    constexpr std::size_t kdwconv14_PadTop = 2;
    constexpr std::size_t kdwconv14_PadLeft = 2;
    constexpr std::size_t kdwconv14_PadBottom = 2;
    constexpr std::size_t kdwconv14_PadRight = 2;
    constexpr std::size_t kdwconv14_OutputHeight = 4;
    constexpr std::size_t kdwconv14_OutputWidth = 4;
    constexpr bool kdwconv14_PerChannel = true;
    constexpr float kdwconv14_WeightScales[72] = { 0.006539762485772371f, 0.008016408421099186f, 0.005790566559880972f, 0.007839173078536987f, 0.007139920257031918f, 0.006965639069676399f, 0.008420239202678204f, 0.0034145324025303125f, 0.010149437002837658f, 0.009693177416920662f, 0.004595572594553232f, 0.011215098202228546f, 0.007048375904560089f, 0.0068339756689965725f, 0.0059310258366167545f, 0.004127328749746084f, 0.007390654180198908f, 0.00716317119076848f, 0.0066735222935676575f, 0.004883109126240015f, 0.004911554045975208f, 0.006097768433392048f, 0.005533707328140736f, 0.0075199487619102f, 0.007759767584502697f, 0.006917521357536316f, 0.008013715036213398f, 0.008095700293779373f, 0.007029510568827391f, 0.008157726377248764f, 0.007457715924829245f, 0.00834110751748085f, 0.006761742290109396f, 0.007052627392113209f, 0.008871395140886307f, 0.006303665228188038f, 0.006461379583925009f, 0.008403436280786991f, 0.00841306522488594f, 0.007649403531104326f, 0.00585247203707695f, 0.004548352677375078f, 0.005118008702993393f, 0.007105010561645031f, 0.0070764836855232716f, 0.008562572300434113f, 0.010369936004281044f, 0.006847088690847158f, 0.01020283903926611f, 0.005609585903584957f, 0.008473715744912624f, 0.006179188843816519f, 0.008200611919164658f, 0.0070061576552689075f, 0.007172819226980209f, 0.006548310164362192f, 0.007479289546608925f, 0.006099705118685961f, 0.006446743384003639f, 0.0071277315728366375f, 0.006503304000943899f, 0.006083993706852198f, 0.013671383261680603f, 0.005571402609348297f, 0.006680469028651714f, 0.007689846679568291f, 0.007796597201377153f, 0.00736703397706151f, 0.00965119805186987f, 0.008523084223270416f, 0.007158535998314619f, 0.006103334948420525f };
    constexpr int32_t kdwconv14_Multipliers[72] = {
        1608682451, 1971914970, 1424391608, 1928317762, 1756312166, 1713441635,
        2071251221, 1679846436, 1248303836, 1192187364, 1130441205, 1379372087,
        1733793643, 1681054434, 1458942461, 2030520632, 1817988911, 1762031543,
        1641585336, 1201170833, 1208167853, 1499958613, 1361208130, 1849793418,
        1908785214, 1701605407, 1971252438, 1991419569, 1729153056, 2006677045,
        1834485083, 2051786026, 1663286118, 1734839444, 1091114372, 1550606104,
        1589401445, 2067117957, 2069486531, 1881637329, 1439619417, 1118825821,
        1258952569, 1747724910, 1740707731, 2106263006, 1275423542, 1684280039,
        1254871881, 1379873110, 2084405640, 1519986800, 2017226238, 1723408593,
        1764404814, 1610785050, 1839791867, 1500435008, 1585801161, 1753313934,
        1599714216, 1496570239, 1681476535, 1370480598, 1643294127, 1891585731,
        1917844741, 1812178699, 1187024220, 2096549537, 1760891356, 1501327891
    };
    constexpr int32_t kdwconv14_Shifts[72] = {
            8,     8,     8,     8,     8,     8,     8,     9,     7,     7,     8,     7,
            8,     8,     8,     9,     8,     8,     8,     8,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     7,     8,
            8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     7,     8,
            7,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,
            8,     8,     7,     8,     8,     8,     8,     8,     7,     8,     8,     8
    };
    constexpr int8_t kdwconv14_Weights[1800] = {
            7,     3,    -6,   -51,    42,   -69,   -16,    14,   -75,    31,  -103,   -23,
           32,   -12,    19,  -127,   -59,    11,    42,    33,   -86,   -68,  -108,   -74,
           -5,    81,     2,   -19,    22,   -99,    86,   -58,   -25,   -38,   -89,    60,
          -57,    27,   -59,   -78,   127,    58,    71,   -20,   -45,   108,    65,    95,
            7,    65,  -127,   -39,    11,    11,    99,    69,    49,    55,   104,    27,
           76,    40,   -11,    37,   -14,    -6,    -1,    63,    19,  -104,    44,     3,
           39,   -24,    -5,   -63,   -85,  -127,   -66,   -97,   -18,   -29,   -92,   -33,
         -104,    -5,   -13,   -91,   -55,   -83,    35,    10,    -4,   -52,   -35,    48,
           29,    24,   -33,   -66,   -61,   -64,   -43,    10,     6,   111,    64,    27,
            1,   -15,   -65,   -80,   -36,   -60,   -21,    90,    62,    37,    33,    16,
          127,    84,    27,    25,   -28,    67,    19,    29,    51,   -66,   -35,   -60,
          -53,   -60,    -6,    40,    74,   122,   127,    19,   -50,   -78,   -99,   -65,
          -34,    13,    44,    48,    58,    18,   -83,  -127,   -73,   -70,    33,   -43,
          -26,   -79,   -33,   -84,   -59,   -87,   -15,   -65,   -55,   -39,   -30,   -20,
          -18,   -11,     8,   -33,     4,    -7,    -2,  -111,   -51,  -110,   -85,   -96,
          -73,   -11,   -57,  -114,  -127,   -50,     3,   -56,   -86,  -122,    36,   126,
          125,   117,    72,    22,    79,   101,   108,   103,     3,   -44,    36,     5,
           65,    21,     9,    41,    17,     2,    26,    15,    45,    13,    97,    73,
           69,    72,   -19,   -49,    73,    66,    35,   127,   124,     5,    15,   -23,
          -80,     7,    77,   -48,   -19,    49,   -45,   -36,    17,    46,    18,   -73,
           83,    44,  -109,   -26,    60,   127,    22,    87,    34,   -72,    57,    94,
           62,    56,    11,     6,    67,   126,    39,    55,    -1,    28,    45,    41,
           57,   -88,    31,   101,    58,    61,  -127,   -58,   -13,    78,   125,   -27,
          -53,   -51,   -30,   -19,   -59,   -29,    -5,   -24,   -15,     1,    -5,    16,
          -25,    -3,    49,   -19,    29,    -3,     5,    28,    70,   127,   112,   107,
          -77,   -42,   -39,   -56,  -123,   -97,  -127,   -26,   -12,  -107,    18,   -18,
         -116,     3,   -49,   -11,    31,   -30,    13,   -28,    85,   -36,    22,    44,
          -13,    81,    99,   122,    57,   -15,    73,   113,    43,    32,   -36,    53,
           56,   -63,   -15,   -13,    72,   -15,   -16,   -34,    -6,   -78,  -115,  -127,
           51,    83,   -35,   117,    22,    98,   -79,    54,   -49,   -40,   -25,    17,
           33,   127,    32,    71,    20,    12,   -40,   -32,    25,    77,   -36,    37,
           -3,    -7,   -55,    -4,  -100,  -118,  -127,  -111,    40,    37,   -92,  -115,
          -33,    91,    47,   -63,   -51,  -102,    97,    47,    -9,    51,   -31,    80,
           65,    21,    61,     1,    27,   -39,    50,   -62,  -127,    90,    21,    -1,
          -18,   -59,   -17,    -9,   -90,    -2,    11,    47,     9,  -104,    58,   -28,
           26,    49,   -59,    53,   -29,   -32,    13,    15,    59,    34,   -73,  -127,
         -121,   -23,     5,    14,     9,   100,    84,     3,  -109,   -48,   -51,   -62,
           -1,   -35,    -9,   -49,   -81,   -68,     1,    34,    57,   -27,    61,   -18,
           38,   -83,    58,   -72,   -71,  -127,    40,   -38,    30,    20,   107,    30,
           25,    29,   -73,   -80,   -63,     4,   -50,  -112,   -59,   -69,    50,   127,
          -27,    22,    10,    -6,    85,   -86,  -109,   -75,     2,    78,   -68,   -21,
           15,   -49,    63,   -20,   -78,  -102,   -57,    86,  -127,   -85,  -105,   -30,
           12,   -91,  -118,  -103,  -109,   -27,   -65,   -35,   -28,   -19,   -46,   -78,
          -10,   -53,     9,    46,    48,    30,    -6,    27,    16,   -63,    -7,   -43,
           18,   127,     2,    24,    73,    60,    82,    51,    39,    66,    36,    29,
            1,    56,    43,   -11,     3,    81,    32,    70,   -34,   -22,   110,    37,
           56,   127,   105,    47,   -25,   -35,   -12,   -19,   -38,    91,   -33,    10,
          -37,   -78,    78,   -83,    34,    12,  -101,    23,   -61,   -13,   -18,    52,
           26,    89,   117,   -17,   127,   -14,    41,   117,    -6,   110,    81,    -4,
          -67,    78,    78,    17,    34,   -25,    36,    13,    37,   -21,    69,   -89,
          -87,   -64,  -127,   -75,   -37,   -18,   -93,   -21,   -22,   -16,   -27,    30,
          -16,   -59,   -77,    35,    26,    20,     2,  -110,    44,    52,    11,   -67,
           71,   -54,   -45,   -55,   -87,   -87,   -10,    50,   -34,    33,    49,    10,
          -25,    36,   127,    67,   -15,    -8,   -56,  -113,  -111,   -66,    29,   -13,
           36,    90,    64,    60,   104,   -49,   -30,   103,    66,   -37,   -53,   -31,
          -53,   -22,   -18,    45,    37,   -85,   -61,   127,    30,    43,   -24,   -31,
          -50,    84,    71,    22,    23,    32,    52,   -17,   103,    30,     2,   -20,
          -88,    62,    21,   -73,   -70,  -127,    24,   -83,   -56,  -101,   -30,     2,
         -122,   -11,   -41,   -35,   127,    83,    24,    13,   -50,   -29,   -37,    82,
           -1,    -6,    60,   118,    57,    41,    20,   113,    47,    17,   -51,    -8,
          -47,   -33,    44,   111,    43,    34,    69,    84,   127,    54,    69,    27,
           43,    58,    28,     6,    31,     0,   -28,   -45,    11,    -9,   -29,    -7,
           -4,    -9,    32,     0,   -23,   -45,   -20,   -21,   -15,   -44,   -41,     0,
           29,   -11,    27,    12,    29,    15,    58,    25,    44,    79,    35,    56,
           -6,    48,   127,   -20,   107,   -21,    88,    99,   108,    83,    44,    11,
           54,    63,    -4,    14,   -48,    48,    36,   -60,   -79,  -100,    40,   -23,
           13,   -35,    -8,   -93,  -127,   -42,   -30,   -16,   -68,  -127,   -80,   -57,
          -54,  -111,   -29,   -37,   -69,    12,   -82,   -34,    51,   -99,    72,    25,
         -106,    84,   -91,    96,   106,   -97,    75,   -52,    74,   -85,   -10,   -64,
          -89,   -25,   -64,   -65,    49,    42,    -6,   -67,  -127,   -62,   -61,    -5,
           -8,     3,     1,   -30,   -13,   -12,    -6,    18,    25,   -28,    47,     8,
           12,   -19,   -31,    23,    41,    33,    22,    49,    -1,    16,     0,    26,
          105,   -17,    50,    27,    24,   127,   -33,    30,    40,    41,   126,   -80,
         -101,    81,    65,    68,    50,   -24,   100,    90,   -85,    99,    48,   -42,
          -15,     7,   127,    64,   -32,    39,   -82,     7,    95,    44,    81,  -114,
           94,    59,    -8,   -41,   -69,    76,   113,    77,    74,   -23,     3,    33,
          -45,    -4,    -4,    98,   127,    46,    47,     6,    63,   114,    85,    78,
           80,   -52,     6,    32,    16,    60,   -41,    -5,   -40,   -85,  -100,   -52,
          -31,    -1,  -127,  -127,   -39,    37,    62,   -60,   -82,   -26,    39,     8,
            0,   -31,    74,   -14,   -45,   -12,     6,     0,   122,    24,   -52,     7,
           40,    56,    66,    16,   -53,    27,    34,    40,     2,   -27,   100,    21,
           25,   127,    71,   -43,   -21,   -10,    62,   -80,   -23,   -66,   -28,     8,
           45,   -20,   -34,   118,    -7,    72,  -106,    -6,  -127,    58,  -111,    71,
           40,   102,    86,    86,    55,    69,    60,    74,    48,    72,    37,     0,
           26,    13,    24,   -10,   -13,    13,    -9,    41,    65,    55,    83,    25,
         -127,  -110,   -83,   -94,   -96,    14,   108,   101,   120,   127,   -76,   -41,
           37,    54,   127,   -48,   -34,    12,    86,   111,   -67,   -86,   -55,   -92,
           -6,   -54,     6,    38,    93,    -1,    22,    -1,   127,    49,    91,   -36,
           65,    43,    44,    35,   -15,   -17,    77,    61,   105,    -8,    -7,    73,
            8,    26,   -46,    11,    34,    24,    84,   -37,   -40,    35,   -23,   -85,
          -41,   -90,   -72,    17,   -74,    28,   -10,   111,    14,     6,  -117,   -40,
          -52,  -127,  -100,   -52,  -101,   -72,   -43,    29,   -61,   -37,   -10,    14,
           14,   -41,   -93,   -62,   -61,   -63,   -85,   -55,   -22,   -37,   -41,    -1,
          -22,   -51,   -14,   -47,   -13,  -127,   -20,   -61,   -47,   127,    99,    67,
           57,   -27,    17,   -24,   -48,    -2,    -6,   -73,   -96,    18,    20,    -9,
          -34,    18,     2,    13,   -20,   -57,   -32,   -34,   -19,     1,   -73,   -57,
          -21,  -127,     0,   -51,    33,   -34,    19,    97,   -78,     1,   -43,   -11,
           91,   -71,    16,     3,   -32,    67,   -73,    51,   -43,   -23,   101,  -127,
          -94,  -127,   -69,   -16,   -11,     4,   -11,    17,     3,   -99,   -49,   -40,
           -3,    41,   -77,   -52,   -34,   -52,     8,     4,    33,     1,    -4,    52,
           11,   -56,   -81,   -24,  -118,    15,   -12,   -74,    33,   -78,   -20,   -70,
          -89,    -4,  -127,   -22,   -44,   -23,    29,   -31,  -113,   -58,   -79,   -24,
          -61,   -91,   127,   112,     4,   -22,   -33,    83,    60,    25,    15,    45,
           22,     3,    59,     9,    32,   109,    76,    53,    -9,    47,   -20,   -27,
          -17,   -35,   -18,     3,    18,    23,    40,   -60,   -76,   -69,   -39,   -61,
          -10,   -18,   -52,    -1,   -10,   -15,   -46,   -62,   -41,   -38,   -95,  -127,
          -63,   -57,   -82,  -106,  -127,  -105,   -67,   -32,   -43,   -66,     4,    22,
           85,    27,     8,    84,    98,   111,   -55,    45,    47,    75,    86,   -62,
          -12,     4,     3,    67,    32,    -9,    -1,   -35,   -16,    14,     4,    63,
          -45,   -20,    27,     5,    32,   -19,   -13,   127,    42,    65,    12,   -24,
           99,    51,    26,     2,   -57,    94,  -103,    88,    74,     9,   123,   -10,
          103,   -13,    74,   110,  -117,   127,  -108,    11,   104,   -57,    27,   -13,
          -81,    -6,   -10,   -19,   -89,   -49,   -40,   -26,   -27,   -14,    63,   -93,
           -8,    -7,    -4,   127,   -71,    86,     6,    70,    93,   -13,    81,    55,
          106,    69,    97,    64,    37,    25,    88,    45,   127,   110,   102,    96,
          -97,    80,   -19,    99,    19,   -84,   -24,   -97,   -11,    41,   -73,    -6,
          -66,    -2,    13,   -85,   -48,   -69,   -76,   -46,   -12,    33,    54,    29,
           71,    16,    32,    -9,    -7,    18,   124,     4,    -4,    39,   -36,   127,
           -8,    44,    -6,   -59,   123,    46,    57,   -44,   -13,   -67,  -116,     0,
           76,   116,    81,    77,    -1,    -4,    76,  -108,   -51,   -53,    45,    52,
          127,    57,    92,    56,   -22,  -112,    77,   -35,   -58,    85,     7,     6,
           48,    51,    72,  -118,   -96,   -19,   -35,   -12,  -110,  -111,  -127,   -64,
          -88,   -56,   -91,   -47,   -25,   -72,   -49,   -83,   -40,   -81,   -83,   -93,
         -127,   -67,   -86,  -113,     6,   -16,    -8,   -65,   -51,   -80,   -54,    -3,
          -27,   -28,   -66,   -36,   -39,   -21,   -14,   -69,    47,    -5,    47,    62,
          114,    28,    -2,   127,    34,   -25,   -17,    48,    -2,  -105,    86,     1,
          -95,   -53,  -109,   -48,   -84,   -39,   -59,   -72,    68,  -102,   -30,   -53,
           19,   -40,   -39,  -103,   -84,   -45,    -8,    16,   -15,   -49,   -98,    48,
           45,   127,    96,    47,     7,   117,    76,    65,    56,  -113,   -74,   -11,
          -25,    76,   -25,   -41,    -6,   -18,   -31,   -21,   -13,   -23,    25,   -24,
          -67,     5,    -3,   -55,    13,    -9,   -52,    22,   -16,   -64,    46,     3,
         -127,    11,   -54,   -67,   -36,   -71,   -36,   -68,    -7,    39,   -34,     3,
           -1,    20,    50,    27,    83,    16,    67,    77,   114,   127,    91,    -9,
            8,    22,   114,   122,    94,   -40,   -77,   -78,  -120,    93,     8,   -73,
          -30,   -98,    65,   -38,   -58,   -85,  -127,   -37,   -42,   -36,   -84,   -75,
          -10,   -17,    -3,   -93,   -68,   -91,   -93,     4,     5,    86,   -21,    39,
         -102,  -127,   -38,    39,   -92,   -88,    -1,    12,  -122,   -84,   -19,   -75,
           24,   -26,    86,  -110,    27,  -110,    50,   -37,    35,   -16,  -127,    -1,
            0,    45,    14,   -51,    38,   -37,    73,    20,   -91,   -41,   -57,   -46,
          -43,   -66,    23,   -40,     0,     2,   -49,     2,   -32,   -78,   -70,    12,
          -95,   -11,    -3,   -42,   -55,    77,   -10,    37,   -12,    35,    90,    84,
           43,   -30,    23,   -36,   127,    23,    14,    24,   -23,    95,    85,    29,
          127,   -62,    50,    20,   -14,    63,   -46,    76,   -20,    76,    87,   -53,
           43,   -41,    39,    71,   -38,   -43,   -83,   -40,   -34,    39,   -45,   127,
            5,    34,    39,  -110,    83,   -41,    16,   -72,    11,   -33,   -11,    10,
           16,   -49,    19,    18,   -26,    11,    17,     0,    -8,    -3,    79,  -127,
           17,    25,   -95,    89,  -108,    37,   -45,   -62,    59,   -45,    -5,   -32,
          -61,    32,    45,   -93,    13,   -66,    19,    38,   -83,   -25,   -79,    12,
           56,    38,    76,    74,   127,     5,    -3,   -53,   -29,   -55,   -56,   -83,
          -45,   -61,    89,    62,    82,   110,    33,    85,    42,    35,    -2,   -26
    };
    constexpr bool kdwconv14_HasBias = true;
    constexpr int32_t kdwconv14_Biases[72] = {
         2541,  -948, -3810,  4934,  -374, -1748,  3515,  3379, -3306,  -209, -4328,  1051,
         3216,  -681, -2656,  1739,   280,   332,  -733,  1858,  5784, -3357, -1396, -2336,
         2170,  -590, -1476,   933, -3231, -1901, -3050,    81, -1805,  1428, -1727, -2988,
        -2997,  1633, -3733,  -184, -4309, -3898, -4491,   700,  4713,   976,  -438,  5052,
         2629, -4446,  4366, -3622, -1775, -2010, -2945,  -196, -2299, -1227,  4663,  3427,
        -2848, -2320,  1219, -2941,   804,  2707,   392, -2797,  -478,  -346,   937, -1213
    };

    // HardSwish hardswish15 (reads dwconv14)
    constexpr float   khardswish15_InputScale      = 0.05968177691102028f;
    constexpr int32_t khardswish15_InputZeroPoint  = -12;
    constexpr float   khardswish15_OutputScale     = 0.033997487276792526f;
    constexpr int32_t khardswish15_OutputZeroPoint = -117;

    // Mean mean16 (reads hardswish15)
    constexpr float   kmean16_InputScale      = 0.033997487276792526f;
    constexpr int32_t kmean16_InputZeroPoint  = -117;
    constexpr float   kmean16_OutputScale     = 0.0146134402602911f;
    constexpr int32_t kmean16_OutputZeroPoint = -104;
    constexpr std::size_t kmean16_InputHeight = 4;
    constexpr std::size_t kmean16_InputWidth = 4;
    constexpr std::size_t kmean16_InputChannels = 72;

    // Conv conv17 (reads mean16)
    constexpr float   kconv17_InputScale      = 0.0146134402602911f;
    constexpr int32_t kconv17_InputZeroPoint  = -104;
    constexpr float   kconv17_OutputScale     = 0.012864263728260994f;
    constexpr int32_t kconv17_OutputZeroPoint = -128;
    constexpr std::size_t kconv17_InputHeight = 1;
    constexpr std::size_t kconv17_InputWidth = 1;
    constexpr std::size_t kconv17_InputChannels = 72;
    constexpr std::size_t kconv17_KernelHeight = 1;
    constexpr std::size_t kconv17_KernelWidth = 1;
    constexpr std::size_t kconv17_StrideH = 1;
    constexpr std::size_t kconv17_StrideW = 1;
    constexpr std::size_t kconv17_NumFilters = 24;
    constexpr std::size_t kconv17_PadTop = 0;
    constexpr std::size_t kconv17_PadLeft = 0;
    constexpr std::size_t kconv17_PadBottom = 0;
    constexpr std::size_t kconv17_PadRight = 0;
    constexpr std::size_t kconv17_OutputHeight = 1;
    constexpr std::size_t kconv17_OutputWidth = 1;
    constexpr bool kconv17_PerChannel = true;
    constexpr float kconv17_WeightScales[24] = { 0.002665309002622962f, 0.002891839249059558f, 0.002697954885661602f, 0.0033647879026830196f, 0.0024973398540169f, 0.0031265702564269304f, 0.003254103707149625f, 0.0033092210069298744f, 0.0027536540292203426f, 0.0028518361505120993f, 0.002991597168147564f, 0.0027828970924019814f, 0.0028759525157511234f, 0.0023692764807492495f, 0.002553675090894103f, 0.003014699090272188f, 0.003333867061883211f, 0.0027968944050371647f, 0.002578294137492776f, 0.003024018369615078f, 0.0026505731511861086f, 0.002724400721490383f, 0.002664703642949462f, 0.002617914928123355f };
    constexpr int32_t kconv17_Multipliers[24] = {
        1664504336, 1805974078, 1684891921, 2101333859, 1559606414, 1952565253,
        2032210796, 2066631940, 1719676430, 1780991860, 1868273604, 1737938930,
        1796052700, 1479629931, 1594788168, 1882700918, 2082023575, 1746680351,
        1610162937, 1888520874, 1655301692, 1701407532, 1664126284, 1634906401
    };
    constexpr int32_t kconv17_Shifts[24] = {
            8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8
    };
    constexpr int8_t kconv17_Weights[1728] = {
           82,   -39,   -24,     5,   -33,   -65,    69,   -80,   -69,   -11,    10,    31,
          -69,   -83,    54,   -15,   -96,   -94,    39,    40,   -99,    19,   -52,   -19,
           10,   -51,    21,   -25,    54,    79,   -59,     0,     6,    -4,    31,  -119,
          -27,   -31,    56,   -24,   -56,   -57,    69,   -60,   -79,   -15,    22,  -112,
         -109,    30,   -57,   -70,   -43,    44,    66,    12,     8,    61,  -100,   -43,
            5,   -77,   -25,   -15,   -92,    17,   -53,   -23,    -7,  -100,  -127,   -20,
          -74,    79,   -78,   -53,    62,   -46,  -100,    29,     0,  -112,    15,    21,
          -95,     6,    -2,     3,    64,   -45,    25,   -26,    37,    74,   -49,   -66,
          -82,    49,    29,   -67,     1,  -126,   -73,   -55,    12,   -67,   -79,   -16,
         -100,    61,    16,   -28,    53,   -25,    42,   -64,    39,    33,    32,   -54,
          -90,   -31,   -76,    30,    -4,   -51,    65,    46,   -60,    83,  -108,    16,
           -3,   -41,   -73,   -19,  -127,    78,    21,   -44,    71,   -70,   -63,    59,
          -71,   -34,    21,    42,    14,   -51,    69,    40,   -95,   -36,    23,    68,
          -35,   -74,    73,    16,    43,   -52,   -46,   -32,    84,    95,   -78,    17,
          107,  -112,   -17,  -119,   -64,   -29,   -98,    21,   -46,   -56,     2,   108,
           67,    55,   -52,   -32,   -16,    39,    30,   -27,    92,    58,    79,    39,
           21,    13,   -52,    27,   127,    13,   102,   107,   -74,    59,    62,   -95,
            4,   -51,    15,     0,    89,   -26,   -22,   -28,    41,    59,   -40,   -60,
           62,   -22,   -80,     7,    32,   -85,    15,    -9,    60,    66,    95,    31,
           50,    20,    24,    -9,   -28,   -59,   -83,   -20,    14,    39,    49,    15,
          -15,   -10,    31,    19,   -50,   -37,    27,    76,    46,    -6,    47,    51,
           75,     7,   -82,   -52,   -50,   -46,    16,    -6,    36,   -47,    36,    32,
          -30,    50,    81,   -30,    11,   -56,    53,   -83,     0,   -30,   -11,    55,
          -71,   -17,    47,   -62,    38,    68,   -44,    58,   -43,    19,   -42,  -127,
          -34,  -110,   -92,  -119,    -2,   -39,    78,    -8,     4,    14,    69,   -85,
           23,   -90,  -123,   -63,   -39,     7,   -34,    21,    52,     3,    73,   -44,
          -59,    17,   -37,    82,   -86,   -29,    95,    56,   -89,   -64,     9,    -9,
            0,    48,   -17,   -84,    52,   -73,     0,   -17,   -69,   -89,   -64,   -50,
          -36,    90,   -17,    83,   114,   -63,    64,    88,    10,   -22,    79,    69,
         -105,    89,  -107,   -87,    29,    41,   -62,  -127,    70,   -40,   -25,    57,
          -47,   -54,    58,    -2,    93,    26,    75,    -9,   -93,   -27,    64,   -30,
          -18,   -60,   -86,    -5,   -54,    -7,   -48,    41,   -57,    35,   -10,    88,
           28,   -35,    60,     9,   -67,   101,    59,   -41,    28,   -80,    29,   -94,
          -71,   -28,  -104,   -41,  -127,   -76,    69,   -19,    41,   -26,   -98,    83,
           23,    19,    27,   -15,   -41,   -85,     9,    49,   -33,   -11,   -26,   -34,
          -48,    63,    12,    -2,    29,    87,   -72,    19,   -31,   -35,   -33,    97,
           17,    14,   127,     2,    91,   -11,    94,    83,    61,   -32,     7,    26,
           81,    19,   -73,   -61,     7,   -40,    32,   -57,   -42,   -31,   -53,    12,
           53,   -50,     0,    82,    43,    85,   -42,    50,   -69,     4,    43,    25,
          -36,    91,   -56,    55,   -28,   -45,    16,  -119,    39,    -8,    14,    55,
          -18,   -83,    40,     0,    20,    31,    63,    81,   114,    87,   -95,  -100,
           29,   -38,   -20,    62,   -22,    33,    14,   -21,    10,   -14,    89,   125,
           44,    32,    26,   -77,    47,    48,    95,    62,   -51,   -40,    55,    53,
           63,    20,    -2,    -3,   -30,   -88,   -94,    -4,    -9,   -88,   -47,    80,
          -19,   -15,   -93,    17,   -76,    76,   -92,    79,  -127,  -126,   -50,   -31,
           44,    47,   -81,    34,   -53,    28,    41,   -46,     2,   -51,    19,     4,
          -95,   -44,     8,    99,   -79,  -108,    -1,   -26,   -59,   -67,   -23,     4,
           -8,   -32,    48,   -66,    59,   -43,   -38,    86,   -36,    20,    61,   111,
          -44,   -31,  -120,   122,   -36,    71,   -26,   -67,   -46,    -5,   -96,    55,
          115,    61,   -17,    19,    24,     1,   -23,    38,    94,     1,   -78,   -38,
           64,   126,   -47,   106,     9,   -94,    96,   -57,   100,    -9,    15,     5,
           32,   -27,   105,    94,   -46,   -61,    -7,    71,   -20,    47,   -38,   -35,
          -66,   -75,   -65,   -26,    29,    27,   -38,    84,    62,   -96,   -39,   118,
          -11,     3,   -84,   127,    93,   -45,    40,    90,    68,    64,     7,   -25,
          100,    50,    32,   -40,   -62,   107,    20,   -18,  -127,    33,   -98,   -19,
          -61,   -76,    68,   -94,   -29,    86,    44,    -8,   -36,   -31,    37,     2,
           29,    -5,   -61,    55,     9,    29,   -17,   -58,    21,     4,    23,   -16,
          111,    64,    -9,    77,   -47,   -21,  -124,    41,    61,    12,   -29,   -34,
          -27,   -17,    -5,   -32,     2,   109,  -103,    83,    49,    80,    -4,   -73,
           66,    21,    68,     7,    -4,    60,     2,   120,   -48,   -18,    40,    39,
           76,     3,    -6,    37,   -16,   -80,    98,    61,   -36,   -72,    42,    29,
           59,   -22,   -79,    29,   -33,    56,   -57,   -70,    70,    41,   -94,    16,
           52,   118,    -9,    68,   -32,   -79,    23,    80,   127,    44,   -60,    64,
          -81,    80,    85,    42,   -10,   -73,   -72,    63,   -31,     0,   115,   -42,
           52,   -51,   105,   -31,    92,    41,   -23,    20,   -68,   -11,    -9,    -8,
           15,    27,   -37,    23,    -1,   -24,    41,    45,   115,   -27,    40,   -10,
          -81,   -10,    49,  -127,     1,   -40,    85,    96,     7,     5,    -5,    33,
           72,   -25,    57,    23,    28,    73,   -38,   -37,   -40,   -24,    69,   -89,
          -15,   -68,  -110,   -57,   -32,   -96,    22,   -36,   -65,   -28,    55,    -5,
         -118,   -42,    -4,   -16,    55,    43,   -26,    85,    35,   -29,   -14,    72,
         -109,   -14,    30,    32,    16,   -79,   -18,    -2,    34,    59,   -18,   -29,
          -50,    72,   -65,    55,   -33,    15,   -46,   -97,   -63,    26,  -110,   -64,
           59,   103,    45,    77,   -79,   -56,  -100,   -42,   -75,  -102,    -6,    87,
           37,   -62,   -54,   -87,    41,    24,   -73,    -9,   -67,    42,   -25,   104,
          -38,    26,    51,    45,    44,   -12,    38,    47,   -14,   -17,   -43,    58,
         -109,    48,    30,   -11,    -9,   -42,    94,   -79,   -70,   -60,    25,   -80,
           27,   -10,     7,    20,    31,   -10,    45,   -39,   -56,    -2,    31,   -30,
         -127,    99,    24,   -74,    64,   -20,    45,    45,   -47,   -27,   -94,   -95,
          -55,    73,   -96,   -27,   -80,    -5,   -55,   -46,   -56,    11,   -81,  -103,
           67,   -60,  -106,   -20,   -65,   -64,    -7,   -65,    -7,   -16,    34,   -15,
          -21,   -21,   -35,    65,   -94,    19,   -44,   -15,   -32,  -127,   -62,   -24,
           -5,    -2,   -88,    21,   -93,   -18,    32,   -34,   -94,   -71,    33,   -50,
          -79,    53,    41,   -74,   -45,   -71,    80,   -11,   -91,    20,   -69,   -80,
          -84,   -84,     8,    -7,    58,    -5,   -44,  -112,   -29,   -55,   -81,    91,
          -87,    18,    60,   127,   -52,    94,    33,    78,  -112,    17,    -5,    40,
           25,   -33,    62,   -68,    52,    17,   -77,   -67,   -18,   -22,     3,   -80,
           28,   -66,     0,   -66,    -6,   100,    50,    20,  -105,    22,  -105,   -58,
          -85,    51,    31,     5,    22,   -35,    78,    77,   -39,   -82,   -33,   -37,
           66,    -1,    33,    90,   -16,   -23,   -72,    50,   109,    78,    46,    54,
           38,    81,    14,   -33,    63,    11,   105,  -108,    59,   -21,   -57,    98,
            1,   -48,    67,     3,   -84,    86,    57,     9,   -14,   -83,   -84,     4,
           88,   -24,  -108,   -30,   -18,    77,   -47,    48,    21,  -127,    12,    37,
          -10,   -56,   -56,   -32,   -20,    46,   -46,   -80,   -58,   -50,    88,   -66,
           11,    14,   -98,   113,   -32,   -24,    -1,    25,    78,    73,   -12,    44,
          -56,    20,    58,   -22,   -82,    46,     5,   -34,    95,    96,    38,   -17,
           22,    63,    36,    93,   -80,   -62,   -86,   -47,   -85,   -11,    35,    81,
           45,    18,    58,    16,   -22,    -1,    15,   -31,   -22,    45,    62,   -65,
          -39,    36,   -57,   -49,     6,    32,   -98,    96,   -52,   -80,   -18,    81,
           18,    58,    14,    71,    37,   -13,   -14,    38,    22,    30,     2,   -50,
           30,     9,    -1,   -18,    41,    41,    78,   -68,    25,   -77,    41,    60,
          -58,  -127,    63,     5,   -75,   -33,    46,   -66,   -45,    39,   -52,    26,
          -26,    47,    32,   -14,    83,    41,   -27,    51,   -47,     5,     9,   -47,
           33,   -41,   -89,    22,    35,   -17,   -15,  -105,   -56,     3,  -113,   104,
          -92,   -63,   -54,    26,    32,    68,    35,   -24,    74,   -40,    25,   -17,
           51,    56,    87,    28,    68,    43,   -53,    98,    88,    94,   -14,   -76,
           -4,    35,    65,    -4,   -77,    44,   -56,    18,   -79,    -2,    18,   -60,
           78,   -58,     4,   -62,   -25,   -65,     0,    45,    29,    15,    41,    84,
          -47,   -90,    32,    70,   -79,  -127,   -33,    -5,   -13,    22,    67,    46,
          -79,    41,   -53,    36,    47,   -51,    70,    92,   -34,    28,    63,    -7,
          -13,    69,    44,    23,   -44,   114,     9,    -6,   -41,     9,     3,     9,
           82,   -69,     8,   103,   127,    -9,   -82,    82,    18,   -44,   -69,   -20,
         -119,    50,   -67,   -48,    70,    73,   -70,   -92,     7,    11,    82,   -11,
          126,    77,    61,    55,    21,   115,   -29,    94,   -78,   -27,   -70,    79,
          -80,   -90,    35,   103,     5,    63,   -75,    34,   -87,     5,  -114,    98,
            4,    82,  -127,    -3,   -29,   -55,    68,    60,   -24,   -81,   -42,     0,
           87,    22,   -88,   -51,   -64,   -51,    63,    77,    -9,   -35,    48,    46,
           19,   -39,   -31,   116,   -31,    -9,   -46,   107,    -8,   -25,   -28,    33,
           -4,    39,   -28,    63,   -73,   -52,   -19,     9,    56,   -47,   -39,    39,
          -61,   -39,    58,   -65,    59,     1,    -9,    75,   -36,    72,    89,   102,
            4,   -54,   -81,   122,    16,    86,     7,   -19,   -43,   -89,   -51,   -58,
          -31,   -22,    -5,   -23,   -65,    18,   -63,    57,    -7,   -97,    46,   -70,
          -80,  -123,    59,    20,   -61,   -26,   -77,     8,   -72,   -15,   -41,    17,
           26,   -33,   -44,    17,   -16,   -51,     4,    19,   -50,  -116,   -23,    46,
           77,   -37,    43,    29,  -127,    -5,   -19,  -111,    44,    -1,   -37,   -13,
           -8,   -16,    27,  -126,   -90,    18,    62,   -90,    18,     6,    16,   -22,
           40,   -15,   -91,    47,  -103,   -46,   -49,  -100,   -42,   -19,     8,    77,
          -41,    83,  -127,    -5,   -85,    58,   -13,   -92,    78,   117,   -20,    42,
           -2,   -62,    33,     3,    10,   -28,    58,    70,    57,   102,    65,  -114,
           14,   -44,   -40,   -70,    23,   -26,    23,   -16,    45,     8,   -37,    16,
          -56,   108,   -63,     8,    43,   -87,    11,    73,    -4,   -12,  -126,   -59,
           -3,   -81,   -40,    87,    27,    76,   -52,    89,    21,    30,    13,   122,
          116,   -65,    98,    -7,   -53,    41,   116,   104,    60,    76,    70,   -93,
           15,   126,   -38,    40,    12,    93,    31,  -104,   101,   -87,   -30,    44,
          -11,   -85,   -55,  -112,    23,    37,   -12,   -29,   -66,    72,   -14,   -41,
          -65,    34,    71,   -31,   -45,    -5,    50,   -82,   -80,    41,   -30,    57,
          -80,   -30,   -70,   -97,   -38,    81,    76,    -4,    29,    -1,    33,    67,
           43,   -51,    17,   -70,   -10,    45,  -105,   -49,   -49,     5,    12,   127,
           91,    29,     5,   -33,    62,    -1,   -36,    27,  -121,   -62,   -34,   -37,
           18,   -71,  -121,   -89,   -42,  -113,    39,   -66,    11,   -51,    22,     5,
            5,    31,   -43,    67,    -7,    45,    18,    36,     3,   -21,    47,    76,
           78,   -50,    31,    66,    77,    11,   -57,    11,    17,    16,   -56,   -13,
           62,    56,    18,   -27,    27,    26,   -48,    76,    50,    16,   -37,   121,
          -25,     1,   -95,    95,   -11,   -46,  -101,  -127,   -91,     1,    24,   -36,
           -6,    88,    65,   -49,   -19,    33,    80,   -31,  -120,     9,    28,   -64
    };
    constexpr bool kconv17_HasBias = true;
    constexpr int32_t kconv17_Biases[24] = {
        -2357, -1951,  -616,  -688, -3035,    69,  1153,   -98,  2355,  1903,  2637,  -206,
         -836, -2168,   829,  1287,    28,  1011,  1309,  1543, -2173,  2951,   435,   739
    };

    // Conv conv18 (reads conv17)
    constexpr float   kconv18_InputScale      = 0.012864263728260994f;
    constexpr int32_t kconv18_InputZeroPoint  = -128;
    constexpr float   kconv18_OutputScale     = 0.022281194105744362f;
    constexpr int32_t kconv18_OutputZeroPoint = -128;
    constexpr std::size_t kconv18_InputHeight = 1;
    constexpr std::size_t kconv18_InputWidth = 1;
    constexpr std::size_t kconv18_InputChannels = 24;
    constexpr std::size_t kconv18_KernelHeight = 1;
    constexpr std::size_t kconv18_KernelWidth = 1;
    constexpr std::size_t kconv18_StrideH = 1;
    constexpr std::size_t kconv18_StrideW = 1;
    constexpr std::size_t kconv18_NumFilters = 72;
    constexpr std::size_t kconv18_PadTop = 0;
    constexpr std::size_t kconv18_PadLeft = 0;
    constexpr std::size_t kconv18_PadBottom = 0;
    constexpr std::size_t kconv18_PadRight = 0;
    constexpr std::size_t kconv18_OutputHeight = 1;
    constexpr std::size_t kconv18_OutputWidth = 1;
    constexpr bool kconv18_PerChannel = true;
    constexpr float kconv18_WeightScales[72] = { 0.0027862954884767532f, 0.0026937967631965876f, 0.002488652942702174f, 0.0019554467871785164f, 0.002567541552707553f, 0.002897040219977498f, 0.002038249745965004f, 0.002347986213862896f, 0.002190281869843602f, 0.0024412006605416536f, 0.0026271753013134003f, 0.0019713444635272026f, 0.002802605740725994f, 0.0031999151688069105f, 0.0023259527515619993f, 0.003103615017607808f, 0.002818003064021468f, 0.0026582488790154457f, 0.002091575413942337f, 0.002003470668569207f, 0.0024593407288193703f, 0.0025311755016446114f, 0.0036078060511499643f, 0.0023523513227701187f, 0.0030462516006082296f, 0.0025211195461452007f, 0.0017766031669452786f, 0.002330384450033307f, 0.002925415290519595f, 0.002234009327366948f, 0.0027697866316884756f, 0.002209580736234784f, 0.003056611865758896f, 0.0024134102277457714f, 0.0023425789549946785f, 0.0028913659043610096f, 0.0024094043765217066f, 0.0032895575277507305f, 0.0033677280880510807f, 0.002492886036634445f, 0.002732908818870783f, 0.003178355982527137f, 0.0025052104610949755f, 0.002657734788954258f, 0.002787593984976411f, 0.003930155653506517f, 0.0019711481872946024f, 0.00284223142080009f, 0.002333104843273759f, 0.00290193990804255f, 0.0025897419545799494f, 0.0025508992839604616f, 0.003303493605926633f, 0.002716215094551444f, 0.0031713885255157948f, 0.002519400790333748f, 0.0028650823514908552f, 0.0023542374838143587f, 0.0037057125009596348f, 0.0023471927270293236f, 0.0024393002968281507f, 0.00372996274381876f, 0.003011128632351756f, 0.003195594297721982f, 0.0033351348247379065f, 0.003208750858902931f, 0.002841803478077054f, 0.002672421745955944f, 0.0034707344602793455f, 0.0030849555041640997f, 0.0020621055737137794f, 0.00397587101906538f };
    constexpr int32_t kconv18_Multipliers[72] = {
        1768778584, 1710059124, 1579831014, 1241344435, 1629910585, 1839080858,
        1293908888, 1490533846, 1390420965, 1549707655, 1667766907, 1251436498,
        1779132555, 2031350028, 1476546702, 1970217372, 1788906987, 1687492840,
        1327760754, 1271830653, 1561223219, 1606824918, 1145142377, 1493304877,
        1933802288, 1600441259, 1127812052, 1479360005, 1857093742, 1418179755,
        1758298535, 1402672151, 1940379127, 1532065907, 1487101244, 1835478724,
        1529522937, 2088256227, 2137879971, 1582518240, 1734887994, 2017663961,
        1590341954, 1687166489, 1769602887, 1247458351, 1251311899, 1804287480,
        1481086948, 1842191247, 1644003705, 1619345845, 2097103041, 1724290588,
        2013240924, 1599350169, 1818793565, 1494502238, 1176218555, 1490030129,
        1548501278, 1183915749, 1911505746, 2028607080, 2117189320, 2036959046,
        1804015816, 1696489970, 1101634914, 1958372057, 1309052895, 1261968721
    };
    constexpr int32_t kconv18_Shifts[72] = {
            9,     9,     9,     9,     9,     9,     9,     9,     9,     9,     9,     9,
            9,     9,     9,     9,     9,     9,     9,     9,     9,     9,     8,     9,
            9,     9,     9,     9,     9,     9,     9,     9,     9,     9,     9,     9,
            9,     9,     9,     9,     9,     9,     9,     9,     9,     8,     9,     9,
            9,     9,     9,     9,     9,     9,     9,     9,     9,     9,     8,     9,
            9,     8,     9,     9,     9,     9,     9,     9,     8,     9,     9,     8
    };
    constexpr int8_t kconv18_Weights[1728] = {
          -30,    88,   -18,    -4,     0,   103,    10,   127,   -55,    29,   -58,   -89,
          -49,   -11,    93,   -11,   -15,    20,   103,    22,    41,     0,    88,    -2,
          -62,    62,   -38,    73,    22,   -10,  -104,   -44,   -84,   -91,    21,   -37,
         -104,    17,   -73,    24,    -1,     1,  -127,   125,   -65,   -67,    -2,   -42,
          -12,    16,    -5,     6,    41,     5,  -127,    50,   -63,    -5,    20,     9,
          -91,   -75,   -91,    11,    58,   -44,   -46,    94,   -51,    35,    36,    87,
         -110,   -63,   -48,   -88,   -33,    98,    67,    17,   114,    67,   119,    20,
           49,   -86,  -127,   117,   -94,   -68,   -17,    60,   -32,   126,   -69,  -113,
           38,   -10,    24,    63,   -61,   -58,    70,    23,    75,    -6,   111,   127,
           -1,    18,   -41,   -20,    62,    13,   -71,    91,    43,   -30,   -99,   -25,
            4,   -88,    46,   116,    37,     7,   -18,   -42,   -54,   -73,   -43,    25,
           17,   -84,     9,    14,   -14,    21,   -27,   -70,   -56,  -127,   -44,   -54,
           49,    18,   -25,    54,    33,   105,    39,    49,   -72,   -86,    49,   -69,
           37,  -108,   -85,   -41,   -84,    43,   -87,   127,   -21,   -11,    60,   -30,
          -58,    57,    55,    69,   -68,   -67,   -93,   -94,  -118,   -85,    25,  -123,
           -4,    37,     8,  -117,   -71,   113,    85,    40,    89,   -27,    85,   127,
           30,  -127,   -54,   -89,   -91,    39,    43,  -107,    65,    27,    80,    37,
          -60,    28,   -52,    42,  -100,   -14,   -91,    74,    93,   -76,  -107,   -68,
          -74,   -36,   -74,   127,   102,     7,    14,  -105,    18,   -73,   -95,   -40,
           64,   -50,   -28,    54,   -26,  -114,   -20,   -80,    36,    99,   -56,   -13,
           32,    16,    47,   114,   -65,    82,    -3,    86,    26,    28,   121,   -42,
           28,     1,   -57,   -80,   126,     5,   -30,   127,    41,  -108,    -8,    90,
           58,   -60,    -6,   127,    93,    46,   -64,    99,    72,   -46,    89,    69,
          -67,  -100,   -34,    36,   124,    23,    70,   114,    36,    54,   -39,    47,
          -20,    14,   -40,   -39,   -97,   104,   124,    -1,     3,     5,    -8,    53,
          -10,    11,   -60,    27,    57,   -46,    -2,   -53,    40,  -127,    19,   -27,
          -11,   -94,    12,   -10,    65,    19,   -25,   -83,   -14,    12,    41,    53,
           52,    10,   -88,    15,   -40,   127,   -29,    75,   -29,    29,    51,    61,
          -35,    56,   -95,   -58,    52,  -111,     5,    -2,    57,   -10,   -17,   -96,
           17,    44,   -21,     6,  -127,   -40,     6,    -1,    35,   -99,   -33,   -56,
          -50,   -19,   -94,   -58,   -31,   -64,   -11,    32,    21,    83,    25,    39,
           21,    34,  -117,    83,    38,    39,     4,   -65,   -29,   127,    -1,    54,
            5,    65,    -5,   -90,   -26,    39,   -41,    67,   -73,  -127,     3,    64,
           19,    15,   -89,   -64,     9,   -24,    36,   -69,   -90,   -94,   -64,     0,
           15,    33,   -24,  -127,     7,     2,   -53,    11,    62,   -54,   -52,  -103,
          -26,    89,    18,   -40,    51,    63,   -60,    52,   -10,   -49,    99,   -22,
           66,   -86,   -11,  -101,   -93,    16,   -23,   -26,   127,    31,    66,    54,
          124,   -98,    26,  -105,    48,   -29,    64,    55,   -55,    63,    93,   -89,
         -115,    60,   -87,    40,    38,   127,    40,   -13,  -119,   -55,  -118,   -26,
          110,    22,     5,   -33,    93,    65,    64,    97,   -21,    -3,    14,   -76,
           69,     9,   -15,    98,    94,   -13,    62,    34,    37,    71,   -28,  -127,
            5,   -27,   -96,  -113,    99,   -14,    -6,   105,   -63,    59,    65,   -55,
           77,    -1,    13,   -18,   -43,    50,    97,    56,    54,   -55,    23,    32,
          -75,   -69,   -41,     8,     0,    57,   -49,    -4,     2,  -127,   -40,    61,
            4,    -3,    -1,    -8,   -18,     4,    29,    26,   -28,   -22,   127,    53,
          -53,    39,   -43,    69,   -56,    47,   -33,    33,    50,     2,    -5,   -55,
           -2,   107,   -61,  -127,   -94,     3,  -126,  -108,   -23,   -50,   -54,    62,
           92,    37,    37,    11,   -74,    -8,   -84,    87,   -40,   -55,    91,   -27,
            5,    36,   -60,   -44,    39,   -29,    35,   -56,   -87,   -21,   -98,    -2,
         -127,    18,   -30,     4,   -55,   102,   -56,   -95,   -28,   -20,   -74,    -9,
          -46,   -78,    18,   -54,   -17,   -92,   -76,   127,  -112,     8,    20,  -110,
           96,    91,  -105,    70,    40,    45,    74,     1,    40,   -82,   -32,    66,
            9,    24,    17,    71,  -120,   -91,  -111,   -76,    45,    36,  -127,   -56,
          -57,    48,   -73,  -121,   -70,    61,  -105,   -40,    10,   104,    71,    16,
          -18,   -82,    25,   -39,   127,    57,  -104,    32,   -54,   -63,   -87,   -64,
          -42,   -56,    21,    52,    73,     7,   122,    61,    82,   105,   -85,    53,
           50,   -59,   -45,    36,   -49,    92,   -89,   127,    36,     4,     2,   -63,
          -13,   -88,    68,   -86,   -55,   -13,     3,    69,    41,    53,    72,   -53,
           21,    91,   -98,    19,    46,     7,    64,    59,    93,  -104,    -2,   -33,
           23,   -50,    33,   127,    -4,   -65,    26,    94,   107,    29,   103,    77,
           43,     5,   -98,    43,    14,   -68,  -127,   -92,    83,  -105,    94,   -17,
           43,   -69,   -92,   -96,    80,   104,    -3,    59,    -8,    60,    61,    11,
          -58,    65,   -20,   -50,  -113,    94,   -25,  -127,    72,    18,    57,    71,
           23,   -11,   -54,    49,   101,   110,   -10,    50,    29,    22,   -44,   -74,
           61,    -9,   -29,    29,    11,    18,   -91,   -97,    87,    18,     7,    82,
          -76,    71,   -23,    45,   -60,   -49,  -127,   -77,    -7,   -56,   -74,   116,
           -1,    39,   -53,   -78,   -45,   -66,    79,     7,    65,     0,   -49,    52,
           11,   -20,   -12,    43,    63,   -28,   -52,   -48,    14,    13,   -20,   127,
           37,    11,    57,   -41,    32,    76,  -124,  -105,    38,     7,    21,  -127,
           91,  -103,    37,    55,   -15,   -59,   -84,   -21,    -4,   122,    -3,  -112,
           53,   127,    46,    -7,   -56,    15,    67,    58,    22,   -80,    51,   -29,
           20,   -33,    -9,   -95,    49,   -81,    50,   -40,   -35,    20,   -72,     8,
           98,   -57,   -65,    76,  -127,   -58,   -69,   -89,    32,     0,    96,   -34,
           34,    -6,     8,    12,   -36,    65,  -107,   -18,    33,    -8,    73,    14,
           38,    12,    59,   -36,    17,   -32,   -30,     0,   -30,  -111,    33,   -32,
         -127,   -25,   -30,   -80,    59,   -61,   -44,    53,    14,    10,    -6,   -76,
          -26,   -58,   -26,    46,    24,    70,    78,    29,  -127,  -102,   -38,   -15,
          -84,     1,   -66,    70,    16,   -81,   -49,   -27,    95,  -107,    18,    73,
           80,    67,    72,   -26,   -31,    65,   -15,   121,     4,    71,    -8,    49,
           24,     2,   127,   -96,    43,    73,   -85,    -1,   -10,   -71,  -111,   -16,
           18,    51,   -34,    24,   -48,   -22,   -89,    18,    71,    11,    67,    14,
           57,   -45,   -91,    18,    55,    90,    11,   127,    39,    18,    88,   -45,
          -71,   -11,    73,    61,     4,    88,    72,   -37,   -46,    18,   -53,   -98,
           27,    -4,    16,    88,    77,    78,    13,   -36,   -12,   -71,   -50,  -127,
          -28,   127,    12,    -4,    62,   -77,    -2,   -72,    93,    72,    49,    47,
          -33,   -43,    25,   -15,    48,    94,    95,    87,    21,   -50,   -45,    89,
            0,   -38,   -36,    60,  -109,   -15,  -127,   -79,   -74,   -69,    68,    31,
         -101,   -44,    41,   -16,  -121,    35,    57,    79,   -54,   -42,    39,   -18,
          -25,   -45,    36,   113,    76,   -67,   -70,    47,   -96,    -9,   116,   -73,
          -19,     9,    64,    14,   -17,    71,     6,    84,   -88,   -82,   127,    47,
          -59,    13,    26,   -18,    39,   -10,     5,  -127,    13,    35,   -64,   -49,
          -44,   -61,     0,    67,     2,    14,   -37,    56,   -38,    13,    49,    38,
           69,    82,   -25,    72,    38,   112,   -85,    65,    73,   -58,    71,   -33,
          127,   -50,   -18,     3,   -42,  -124,    53,   -63,  -100,   122,   103,    -9,
           66,   -91,    55,   -39,     8,    78,   -17,   127,    54,    23,   -63,    77,
           29,   -49,    33,     0,   -59,   -12,    33,   -21,    39,   -17,   -83,   -15,
          -95,   -41,   -31,    59,   -18,   -61,    24,  -107,     9,    29,    75,    33,
         -112,   -98,   -18,   -11,   -82,   127,    88,    55,    20,    11,    -2,    83,
          -54,   -69,   -29,   -36,   -74,   -82,   127,   -91,   -31,   -42,   109,   -88,
            1,   -44,     5,   -72,   -19,    75,   -15,    41,    33,    91,   -12,   -58,
          -44,   -33,  -101,    53,   -10,    74,  -119,     6,   -16,   -79,   -12,    12,
           60,   103,  -127,    61,    95,     2,    18,    75,    54,    -9,    86,   -24,
         -109,   -49,   -25,   -48,   -54,     1,     3,   104,    71,   -67,    30,    -1,
           13,    46,   -58,   -83,   -81,    39,   -76,   127,    20,    96,    56,    21,
          -30,    44,   -77,   -47,    10,   -21,   -18,    51,   -77,     4,   -75,   -93,
         -127,   -68,   -59,    75,    -5,    -2,   -99,    33,    59,   -52,   -49,     2,
           36,  -103,    53,    87,   -38,  -127,   -85,   -94,    -1,    60,    19,     7,
          -72,   -14,  -122,    20,   -54,    80,   -86,   -67,   -78,   104,   -33,   -19,
          -21,    12,    26,    52,   -31,   -15,   -46,    -4,    63,   -60,    32,  -127,
           17,    -8,    43,   -83,     0,    21,   -47,   -36,    14,    73,    10,     3,
           88,   127,   -15,   -51,  -127,   -80,   -69,    38,     3,   116,     2,   -63,
          -40,    77,   -40,    42,   -23,   111,    55,   -32,   122,    24,   -10,   -56,
           27,    11,  -105,   -30,   -80,  -108,  -114,   -31,    78,    90,  -127,    -4,
           63,   -38,     4,    69,   -11,   116,    30,     2,    89,    13,    49,    -6,
           23,    16,  -127,    29,    39,    17,   -26,  -111,   -31,    21,   111,   -40,
           57,    58,   -19,   -17,     1,    44,   -41,    72,    43,     3,   -82,    46,
           67,   -11,     7,     2,    42,   -35,   -51,   -15,    53,   -13,    59,   -39,
           95,   -55,     8,   -77,    -3,    88,   -44,    13,   -32,    19,   127,    32,
          -62,    83,   -33,   -81,   -49,   -39,    74,    -5,   127,    97,    53,   -96,
          -95,    62,  -125,   -59,    -7,    67,    93,    14,    49,   -14,    63,    40,
          -62,    -3,   -34,    -7,   -76,    42,   -35,   -10,   -60,    70,    20,    -7,
          -46,   -61,     4,     1,    41,  -127,    61,   -47,   104,    53,   -80,   -19,
          -55,     2,    35,   -34,   -35,  -100,   -39,   -97,   -45,  -106,   -35,   -19,
            0,   -32,   -28,    10,   -15,   -80,   -58,    15,    38,   -60,     2,  -127,
          -23,   -36,   -37,   -95,   -22,    11,   -59,     3,     3,    29,  -127,   -66,
           27,    54,    63,   114,    55,    53,   -65,     0,    61,   115,    23,    25,
          -62,   -38,    15,   -24,    -3,   -48,   -50,   -15,     1,   -69,   -63,    11,
           71,    -2,   -39,    40,    88,   -28,    27,    52,    70,    27,   127,    82,
          -15,     6,   -31,   -12,   -23,    32,   -65,   -76,   127,    14,   -54,    13,
          -52,    -6,    17,   -16,   -22,    10,    73,    87,    -1,    21,    44,    -6,
           -1,   106,     4,   -38,    11,    74,     1,    12,     3,     3,   127,    54,
           80,    70,    63,    55,    11,    45,    -2,    62,   -65,   -56,   -44,    48,
           -3,    -1,   -17,    72,    -7,  -127,    40,    -6,   -20,    43,     3,   -60,
          -69,   -41,    22,   -99,    29,   -13,   -84,   -86,   -60,    67,   -43,    75,
          -31,    63,    49,   -30,   -31,  -127,   -13,  -112,     6,   100,   -26,   -33,
          -51,   -34,    50,   -91,   -31,   -24,   -11,    31,    -5,     2,   -69,   -46,
           23,    46,    55,   -44,    51,   -44,    51,   -82,   127,    43,   -22,   -14,
          -14,   -15,     6,     6,    53,    30,  -111,    90,    -7,    43,   -10,   -63,
          -69,    80,   -94,    48,    63,   -45,   -39,    24,   -44,  -127,    11,   -28,
           -7,   -48,   -37,     4,   -13,   -71,   -65,    37,    58,   -74,   -19,   -38,
          -31,   -60,   -13,   -95,   -14,   -88,   -24,    21,    38,   -28,    75,    14,
          -88,    15,   -48,   127,   -25,     8,    67,    -7,   -45,    25,    87,   -22,
            0,   -69,   -54,    -4,   -71,    72,    79,    -1,    12,    81,   -33,   -51,
          -14,    17,    27,   127,    74,    46,   -73,   -27,    -2,    35,    25,    43
    };
    constexpr bool kconv18_HasBias = true;
    constexpr int32_t kconv18_Biases[72] = {
        82331, 86950, 91187, 124826, 92912, 78213, 113222, 99246, 108047, 95904, 88974, 120079,
        80438, 73198, 97729, 75626, 80106, 86129, 113284, 114341, 93820, 89691, 64969, 96908,
        74005, 91832, 131404, 98102, 78826, 102960, 84366, 105303, 75451, 96784, 100756, 80137,
        98026, 71227, 68380, 92122, 87195, 72659, 93793, 86017, 83872, 60871, 119446, 82276,
        101877, 80422, 91038, 89451, 68513, 86241, 76094, 92687, 81620, 95802, 65582, 100445,
        95006, 61740, 77594, 73535, 72331, 73529, 81115, 86356, 68751, 72979, 114054, 59724
    };

    // Mul mul19 (reads conv18)
    constexpr float   kmul19_InputScale      = 0.022281194105744362f;
    constexpr int32_t kmul19_InputZeroPoint  = -128;
    constexpr float   kmul19_InputBScale     = 0.0006535947904922068f;
    constexpr int32_t kmul19_InputBZeroPoint = -128;
    constexpr float   kmul19_OutputScale     = 0.0037135325837880373f;
    constexpr int32_t kmul19_OutputZeroPoint = -128;
    constexpr std::size_t kmul19_Size = 72;
    constexpr std::size_t kmul19_BroadcastSize = 1;
    constexpr bool kmul19_PerChannel = false;
    constexpr float   kmul19_WeightScale = 0.0f;
    constexpr int32_t kmul19_Multiplier  = 1077952540;
    constexpr int32_t kmul19_Shift       = 7;
    constexpr int8_t kmul19_Weights[1] = {
          127
    };
    constexpr bool kmul19_HasBias = false;

    // Mul mul20 (reads hardswish15, mul19)
    constexpr float   kmul20_InputScale      = 0.033997487276792526f;
    constexpr int32_t kmul20_InputZeroPoint  = -117;
    constexpr float   kmul20_InputBScale     = 0.0037135325837880373f;
    constexpr int32_t kmul20_InputBZeroPoint = -128;
    constexpr float   kmul20_OutputScale     = 0.022144168615341187f;
    constexpr int32_t kmul20_OutputZeroPoint = -113;
    constexpr std::size_t kmul20_Size = 1152;
    constexpr std::size_t kmul20_BroadcastSize = 72;

    // Conv conv21 (reads mul20)
    constexpr float   kconv21_InputScale      = 0.022144168615341187f;
    constexpr int32_t kconv21_InputZeroPoint  = -113;
    constexpr float   kconv21_OutputScale     = 0.05827521160244942f;
    constexpr int32_t kconv21_OutputZeroPoint = -1;
    constexpr std::size_t kconv21_InputHeight = 4;
    constexpr std::size_t kconv21_InputWidth = 4;
    constexpr std::size_t kconv21_InputChannels = 72;
    constexpr std::size_t kconv21_KernelHeight = 1;
    constexpr std::size_t kconv21_KernelWidth = 1;
    constexpr std::size_t kconv21_StrideH = 1;
    constexpr std::size_t kconv21_StrideW = 1;
    constexpr std::size_t kconv21_NumFilters = 24;
    constexpr std::size_t kconv21_PadTop = 0;
    constexpr std::size_t kconv21_PadLeft = 0;
    constexpr std::size_t kconv21_PadBottom = 0;
    constexpr std::size_t kconv21_PadRight = 0;
    constexpr std::size_t kconv21_OutputHeight = 4;
    constexpr std::size_t kconv21_OutputWidth = 4;
    constexpr bool kconv21_PerChannel = true;
    constexpr float kconv21_WeightScales[24] = { 0.005153268110007048f, 0.005168952979147434f, 0.004765383433550596f, 0.005356865003705025f, 0.005299611482769251f, 0.005918785464018583f, 0.00661224452778697f, 0.006701522506773472f, 0.004304877482354641f, 0.005549067165702581f, 0.005084981210529804f, 0.006179234944283962f, 0.006332058925181627f, 0.00627913186326623f, 0.006184430327266455f, 0.006592073477804661f, 0.0066687907092273235f, 0.006720603909343481f, 0.004565179347991943f, 0.004928901791572571f, 0.0067964596673846245f, 0.0071739377453923225f, 0.005722129717469215f, 0.004976256750524044f };
    constexpr int32_t kconv21_Multipliers[24] = {
        1076534840, 1079811462, 1991008884, 1119066908, 1107106457, 1236453960,
        1381319864, 1399970331, 1798606435, 1159218579, 2124538960, 1290862723,
        1322788160, 1311731521, 1291948056, 1377106065, 1393132550, 1403956499,
        1907362286, 2059327941, 1419803019, 1498659445, 1195371921, 2079113158
    };
    constexpr int32_t kconv21_Shifts[24] = {
            8,     8,     9,     8,     8,     8,     8,     8,     9,     8,     9,     8,
            8,     8,     8,     8,     8,     8,     9,     9,     8,     8,     8,     9
    };
    constexpr int8_t kconv21_Weights[1728] = {
          -20,    57,    53,    75,   -37,    84,     8,    62,     1,   -31,    80,   -12,
          -86,    63,    53,   -96,    23,   -46,   119,   127,   121,   -11,    88,   -45,
          -57,    42,   -85,    75,  -103,    82,    22,   -35,   -17,    -5,   -48,  -117,
          -55,   -67,  -100,   -33,  -106,   -69,    80,    79,   117,    82,   -86,    77,
          100,   118,    68,   -17,   -14,   -21,   -80,    -4,    31,    -7,    49,    84,
           13,   102,    46,    55,    25,   -65,   -47,    -7,    36,   -58,   -16,    94,
          -43,   -21,    49,    48,   104,    20,    36,    52,    50,   -11,     1,   -52,
          -42,   -73,    33,    32,    -2,    32,   -78,    26,   -17,    78,   -18,   -25,
           34,   -39,     2,    -5,    12,   -57,  -127,    98,   -63,    20,   -53,    94,
         -123,   -65,    81,   -36,    38,   -27,   -38,   -42,   -11,   -61,    40,    53,
          -16,   -91,   104,   -47,    31,   -50,   -24,   -70,   -40,    13,     3,    59,
          -13,   -44,   -97,    -3,    61,    64,   -28,   -50,    61,    44,    -4,    -3,
          -63,   -17,    47,    20,     8,    -2,    34,  -102,   -11,    50,   -81,  -117,
           16,    47,   -59,    70,    49,   -47,   -58,    24,    12,    37,   -72,   -25,
           98,    43,    -8,   -18,    -9,    79,   -45,     2,    34,   -36,   -21,  -114,
          -12,    70,   -29,    62,    44,    54,   -59,     1,     0,   108,   -48,    13,
          -55,    57,     4,    47,    46,    99,  -100,   -56,    61,    -3,    91,  -127,
           85,    54,   -11,    37,   -61,     7,    -3,    88,   -80,    26,    95,    89,
          -61,   -76,    29,    77,   -56,   -49,   -10,  -127,   -19,    -9,     9,    62,
          -54,    47,    68,    67,    -9,    12,    57,    26,   -80,    11,   -24,    65,
           23,   -59,   117,  -104,    95,   -47,    51,    24,   -10,    85,     3,   -37,
           -1,  -122,   -60,   100,    89,    13,   -59,   -20,   -72,   -51,    42,   -23,
           45,   -92,  -110,   -85,    40,    -5,    77,    52,   -95,    79,  -101,    60,
           67,   -80,  -113,    69,  -102,   -75,   -39,    42,   -88,   -27,    50,   -52,
           62,  -112,    46,    69,    14,    73,   109,   -76,   -22,     3,   -55,    77,
           76,    65,    71,    49,    51,    38,    26,   -50,    -2,    -5,   -67,    -4,
           93,   -12,   -61,    62,   -74,    47,   -63,    72,   -87,   -23,   -37,   -27,
          -91,   -77,   -78,   104,   -48,   -29,   -68,   -35,   -64,   -82,   -83,   127,
          119,    18,   -67,    59,    30,    -6,   119,    45,    58,   -51,   -97,    33,
           -5,   -71,    52,    45,   -67,    11,   -94,   -45,   -42,    62,   -75,    81,
           20,     3,    48,   -58,   127,    56,  -100,    -8,   -88,   -44,   -41,    54,
           80,    -6,    -4,    19,    21,   -67,   -49,    63,    73,    55,   -10,   -62,
          -19,   -49,    34,    30,   -45,   102,   -23,    41,    25,    67,  -111,   -22,
          107,    45,    96,    78,  -103,    38,   -46,    81,   -44,    52,    -1,     1,
          -14,    81,  -106,    59,    80,     3,   -83,   -18,    35,  -103,   118,   -82,
          -36,    54,   -69,    13,    80,     9,    -3,   -56,    61,    41,   101,   -43,
          -24,    14,    71,    47,    33,   -97,   -73,   -17,   -48,    -6,   -85,   -50,
          -40,   -43,    45,   -66,    81,   -71,    26,   -71,   -31,    77,    30,    61,
          -88,    18,    72,    21,    52,    16,   -23,   -57,     2,    50,    72,   -38,
           28,    65,    92,    48,   -11,   -15,    60,    59,   -91,   -47,    22,  -127,
          -78,   -75,   -40,    51,    71,   -47,   -29,    24,    31,    14,     1,    -3,
          -55,    81,    41,    -6,   -19,    66,     0,   -20,   -12,    76,   -58,   -85,
           34,   -31,    36,   -41,    20,    70,    10,     6,    26,    72,   -15,     2,
          -64,   -75,    15,    37,    64,   -43,   -72,    45,    86,    48,    29,   -21,
          -15,    49,    12,    -3,    11,   101,   -94,   -95,   -78,  -108,   -18,   -40,
          -12,  -115,   -30,   -87,    35,    12,     3,   -87,    17,   -72,   -57,   -65,
          100,    31,    51,   -61,    20,    33,    72,   -69,    19,   -13,   127,   -56,
           29,   -74,    73,   -10,    37,   -46,    65,  -113,  -104,    17,    47,    22,
           78,    27,    74,   -15,   -51,    28,     7,   -29,     0,   -51,    78,    73,
           -3,    -3,    -6,   -33,    25,     2,   -83,   -11,    74,   -44,    55,   -50,
           13,  -127,   -71,    73,   -65,   -97,    58,    61,   -23,    16,    82,    86,
          -54,   -45,   -23,   -36,   -98,   -40,    -6,  -121,   119,   -13,   -23,   -50,
           97,   -47,    39,   -67,   -50,  -104,   -40,     9,    14,   -70,    26,    70,
          -66,    40,    46,   -89,   -19,    65,   -29,   -27,    66,     4,   -16,    -3,
            3,     2,     0,  -127,    67,   -18,    28,    45,    48,   -78,   -12,   -69,
          -26,    42,   -21,    48,     4,   -81,   -34,    34,    66,    24,   -21,    47,
           80,   -30,    -2,   -31,   -35,    38,    29,    64,    -1,    28,    70,   -71,
            6,    29,   -27,   -41,   -39,    50,    -5,   -33,   -66,   -38,    27,    71,
          -61,   -45,    55,    75,     0,    74,   -83,   -80,   -73,   -72,    63,  -120,
           54,    38,    49,     5,   -85,   100,    35,    76,   -37,    66,     2,    63,
          -24,    63,    61,     5,    42,   -29,   -16,    -3,  -127,   -79,   105,   123,
           10,   -15,   -86,   -54,    37,     5,   -88,   -23,    60,   -71,   -91,    77,
          -50,  -118,    74,    33,    50,   -26,    57,   -40,   -42,    36,    -6,    62,
            5,     2,    79,    73,   -75,   -23,     1,   -58,    81,   -38,     4,   -34,
          -85,   -62,   -20,   -10,     9,    82,   -13,   -63,   -84,    28,    47,   -40,
           27,   -20,   -82,   -98,   -49,    91,   -68,    33,    86,   -67,    91,    65,
           61,    41,    67,   -15,   -80,   -34,   -46,     2,    -4,   -35,    46,   -49,
          -93,   -91,    42,   -39,   -11,  -105,   -31,    14,    35,   -40,    33,   127,
          -94,     4,    68,    29,    19,   -46,   -98,    77,    -9,   -12,    77,    42,
         -123,    -8,   -34,    -2,    -3,    41,    74,   -10,   -63,     7,    82,    -3,
           32,     9,    -9,    26,   -85,   -19,   -35,  -117,   -39,    -7,   -39,    46,
          -68,    -7,   -35,    57,    45,    68,   -64,    55,   -48,   -19,   -70,    36,
           47,    64,   -23,    60,   -90,   -35,   -96,   -22,   -14,    -8,   -58,    51,
          -99,    -9,   -22,   -97,   -67,    85,   113,   -37,   -88,   -30,    64,     8,
          -49,   -18,    50,   -72,    10,    40,    33,   -76,   127,   -21,    83,   -27,
           64,    10,   -12,    51,   -68,  -116,    24,   -43,    71,    80,   -27,     4,
           33,   -14,    86,    36,    -6,   -91,   -83,   -45,    45,   -77,   104,   -50,
           20,    30,   -15,   -56,   -78,    52,   -19,    -3,    75,    40,    72,   103,
           41,   -67,    22,   -45,    36,    58,   -15,   -55,    80,   124,    55,   -13,
           12,   -29,    78,    12,   -74,   -62,   -44,    -6,    10,    -5,   -17,   -50,
           15,    -3,   -39,     7,    39,   -51,    -6,   -78,   -30,   -87,   -51,    22,
          -34,   -10,   -44,    28,   -44,   -13,   -62,     1,     5,   -76,    43,   -79,
           84,     7,    29,   -22,    54,   -26,    83,    33,   122,   -57,    25,    48,
          106,    22,    68,  -127,   -63,   -88,   -50,   -26,   -45,    39,    44,   -12,
           68,  -116,    84,   -11,    35,    58,    33,    76,   -53,    29,   -25,    40,
           33,    89,    33,    40,    48,    31,    19,    49,   -66,    70,   -91,     8,
            8,   -76,   -53,    12,   -46,    60,   -44,    24,   -75,    33,   -21,    -4,
           73,    41,   -83,   -29,    39,    47,  -112,    -3,    38,    69,    -7,   -52,
           -6,    -2,   -70,    87,   -65,   -18,   -38,   -16,    28,    41,    31,    42,
           -6,   -83,     8,    35,    23,    40,    75,    33,    23,     1,    30,   127,
          -17,    18,    70,    12,   -20,   -10,    -6,    45,    33,    36,   -75,    -5,
            8,    51,    35,    65,   113,    33,   -36,   -34,    13,    36,    37,    -8,
          -32,   -38,  -127,   -66,   -90,   -58,   -16,   -18,    80,   -92,    55,    12,
           86,     6,    77,    -5,    28,   -53,   -35,    42,   -28,    40,   -65,   -68,
          -68,    86,    36,   -77,    91,    78,    16,    40,   105,    40,    28,    46,
          -35,    33,    40,     3,  -100,   -15,    65,   -54,   100,    25,   102,   -85,
          -63,    67,     2,  -127,    46,   -80,    74,    47,    23,   -70,    26,   -36,
           54,    42,    -7,    84,    -2,    17,   -37,    20,    22,    39,   -20,    41,
          -10,    20,   -76,     1,    53,     3,   -62,    50,   -77,   -59,    82,    44,
            8,   113,    33,     9,    76,    76,    -5,    12,    48,    31,   106,     7,
           31,   -74,    32,    49,    13,     4,   -12,   -44,    20,    19,   -95,  -114,
          -68,    69,    52,     4,   -96,    84,    98,    27,    29,    56,    77,    34,
          -94,   -43,   -26,    73,   -83,    -3,   -56,   -91,   -47,   -72,   -66,    39,
            4,   -25,    30,    33,   -40,    71,     7,   -42,     5,    -5,   -51,    15,
          -55,    80,    33,    24,    16,    24,    68,    47,    42,   -25,    67,    25,
          -56,    47,   -27,    -4,   127,   -63,    28,    15,   -53,    93,   -86,    37,
           52,    32,   -30,    -1,    36,   123,    21,   -28,   -11,   -28,   -27,   -27,
           43,   -38,    51,    13,   -57,   -36,    17,    84,   -34,     5,   -50,    24,
            8,    49,    52,   -20,  -121,   -30,    74,    12,    77,    92,   -89,    12,
            6,   -77,   -18,    87,   -31,    52,   -36,    -2,   -71,   -33,    -4,    46,
           27,    47,    24,    -4,   127,    79,   -99,    24,  -116,   -55,    55,    51,
          -68,    34,    16,     2,    94,    97,   -60,    48,  -120,   -80,   -74,    -4,
           -3,   103,   -19,     9,   -85,    60,   -14,   -53,   -17,   -27,   -28,    12,
           99,   -14,    45,   -89,   -22,   -47,    43,   -68,  -123,   -15,     1,    76,
          -10,    68,   -23,    61,    50,    11,    26,    25,   119,    87,    14,   -67,
          -83,    12,    54,    10,    62,     8,    67,   -89,    59,    -6,    45,   -56,
           64,    17,   -68,   -82,  -115,     2,     0,    -1,    25,  -107,    38,   -42,
          102,   -37,    72,   -61,    96,    91,   -41,    97,    25,   101,   -32,   -18,
           52,    31,   -26,  -118,   -23,   126,    94,   -10,   -80,    21,   -52,   -70,
            9,    27,   127,   113,    60,  -124,    -6,   -41,   -11,    60,     8,  -108,
           11,    73,   -58,    28,    81,    -3,    69,    34,     1,   -24,    16,   -41,
           73,    94,    40,   -45,   -21,    76,   111,     6,    50,  -104,    41,   -34,
            4,   127,    12,    86,   -70,    28,   -10,    62,   -47,    10,   -33,   -22,
           -2,    75,    47,    78,    58,    78,    23,    70,   -51,    25,     7,   116,
          -10,    79,     9,    36,    -1,   -84,    25,   -11,   -69,   -30,    28,    15,
          -77,   -19,   -25,    70,   105,    35,   -52,    59,    19,   -17,   -96,    62,
           42,   -24,   -18,   -18,   -19,     9,    60,   -27,     3,    33,   -51,     8,
          -48,   -15,   -41,    59,   -22,    21,   -47,   -76,    -2,    38,   -68,   -78,
          -13,   -41,   -59,   -52,   -31,    48,    48,    36,     3,    20,   -24,    25,
           30,   -11,   -43,    75,    19,   -28,   -87,   -32,    20,    74,   -37,    34,
          -91,    16,   -59,   -64,   -28,    11,    25,    63,   -57,    42,   -29,   -46,
          -23,    31,     0,   -48,  -127,    52,    75,    92,    12,    57,    44,    66,
          -29,   -36,    74,   -13,   -64,    22,    10,    69,    22,    38,    34,    55,
          -75,    53,   -40,   -57,    37,   -16,     0,   -12,    12,   -45,   -50,   -89,
           73,   -19,   -74,   -36,  -113,   -60,   -36,    39,    80,    23,   127,   -36,
          -45,     3,   -28,    17,   -93,   -63,    37,   -75,    70,   -55,     0,    45,
           62,   -28,    43,    -5,    57,    33,    87,    56,   108,    42,    25,    22,
          -38,     5,   -11,   -75,   -34,   -27,   -36,    -9,    80,    23,    73,    56,
          -37,   -94,   117,   -18,    29,   -25,    -2,    29,    32,    -2,  -106,   -27,
          -74,   -21,    59,   -48,    10,    56,    84,   -44,   -55,    63,   -13,    43,
           44,  -106,   -45,   -42,   -71,   -62,   -62,    84,    16,    53,    13,    -7,
          -99,    67,    53,    16,   -10,    75,   -93,   -38,    11,   -99,  -107,    17,
           27,   -47,   -46,    63,   -44,  -127,   117,   -53,    66,    30,   -59,   114,
          -73,    14,   -71,   -67,   -14,    36,    56,    17,    28,    -9,   -82,    81
    };
    constexpr bool kconv21_HasBias = true;
    constexpr int32_t kconv21_Biases[24] = {
        -4259,   440,   207,  2601,   258, -1400,  1839,   609,   198,   822,   458,  1718,
         -570,  1250, -2527, -1573, -2321,  -180,  1687, -2768, -5206,  1329, -1337,  2300
    };

    // Add add22 (reads conv11, conv21)
    constexpr float   kadd22_InputScale      = 0.04178498685359955f;
    constexpr int32_t kadd22_InputZeroPoint  = -3;
    constexpr float   kadd22_InputBScale     = 0.05827521160244942f;
    constexpr int32_t kadd22_InputBZeroPoint = -1;
    constexpr float   kadd22_OutputScale     = 0.05827521160244942f;
    constexpr int32_t kadd22_OutputZeroPoint = -1;

    // Conv conv23 (reads add22)
    constexpr float   kconv23_InputScale      = 0.05827521160244942f;
    constexpr int32_t kconv23_InputZeroPoint  = -1;
    constexpr float   kconv23_OutputScale     = 0.048950184136629105f;
    constexpr int32_t kconv23_OutputZeroPoint = -23;
    constexpr std::size_t kconv23_InputHeight = 4;
    constexpr std::size_t kconv23_InputWidth = 4;
    constexpr std::size_t kconv23_InputChannels = 24;
    constexpr std::size_t kconv23_KernelHeight = 1;
    constexpr std::size_t kconv23_KernelWidth = 1;
    constexpr std::size_t kconv23_StrideH = 1;
    constexpr std::size_t kconv23_StrideW = 1;
    constexpr std::size_t kconv23_NumFilters = 96;
    constexpr std::size_t kconv23_PadTop = 0;
    constexpr std::size_t kconv23_PadLeft = 0;
    constexpr std::size_t kconv23_PadBottom = 0;
    constexpr std::size_t kconv23_PadRight = 0;
    constexpr std::size_t kconv23_OutputHeight = 4;
    constexpr std::size_t kconv23_OutputWidth = 4;
    constexpr bool kconv23_PerChannel = true;
    constexpr float kconv23_WeightScales[96] = { 0.0020875760819762945f, 0.0026912251487374306f, 0.0020904014818370342f, 0.0020394676830619574f, 0.0021887568291276693f, 0.0020234151743352413f, 0.002654680050909519f, 0.0022146401461213827f, 0.0023390483111143112f, 0.002511011902242899f, 0.0022385192569345236f, 0.00265363953076303f, 0.002933298470452428f, 0.0029632567893713713f, 0.0018637733301147819f, 0.001968186814337969f, 0.0018075694097205997f, 0.003304707817733288f, 0.0023220584262162447f, 0.002294905250892043f, 0.0024353524204343557f, 0.0022791256196796894f, 0.0027071330696344376f, 0.0022179747465997934f, 0.002023227047175169f, 0.002369262743741274f, 0.0027681984938681126f, 0.0023494530469179153f, 0.002212874824181199f, 0.0023224148899316788f, 0.002337554469704628f, 0.0015785356517881155f, 0.0021810755133628845f, 0.002662380924448371f, 0.0024983074981719255f, 0.0022763123270124197f, 0.003088202327489853f, 0.0024010988418012857f, 0.002082719001919031f, 0.0025681178085505962f, 0.0024156952276825905f, 0.0023156804963946342f, 0.0022486974485218525f, 0.0034125091042369604f, 0.00234219036065042f, 0.002123529789969325f, 0.0019462595228105783f, 0.003002345794811845f, 0.0026973604690283537f, 0.00220844941213727f, 0.001770859700627625f, 0.0018982416950166225f, 0.00213042926043272f, 0.0018945777555927634f, 0.002379907062277198f, 0.0018711284501478076f, 0.0018526167841628194f, 0.0022360747680068016f, 0.001911067171022296f, 0.0020255742128938437f, 0.0015636670868843794f, 0.0021272723097354174f, 0.0031542133074253798f, 0.0027560831513255835f, 0.001951959333382547f, 0.0024103852920234203f, 0.003235169453546405f, 0.0015796766383573413f, 0.001367479795590043f, 0.0026644410099834204f, 0.002275674371048808f, 0.0021575093269348145f, 0.0018400652334094048f, 0.0023368685506284237f, 0.002225207630544901f, 0.002159630414098501f, 0.0022863622289150953f, 0.0024413629435002804f, 0.001599951763637364f, 0.0025316367391496897f, 0.002744798781350255f, 0.0024726036936044693f, 0.0026682717725634575f, 0.003344421973451972f, 0.0035094022750854492f, 0.002025599591434002f, 0.001605346566066146f, 0.0029528355225920677f, 0.0030249746050685644f, 0.0032115615904331207f, 0.0018746939022094011f, 0.00309377396479249f, 0.0020841830410063267f, 0.002130666747689247f, 0.003053156426176429f, 0.0023539592511951923f };
    constexpr int32_t kconv23_Multipliers[96] = {
        1366286171, 1761365124, 1368135351, 1334799970, 1432507401, 1324293852,
        1737446924, 1449447630, 1530870845, 1643418349, 1465076138, 1736765919,
        1919798358, 1939405614, 1219810741, 1288147747, 1183026146, 1081440008,
        1519751229, 1501979897, 1593900391, 1491652373, 1771776611, 1451630075,
        1324170726, 1550645723, 1811742984, 1537680583, 1448292255, 1519984529,
        1529893149, 2066254207, 1427480099, 1742487026, 1635103513, 1489811116,
        2021180531, 1571481955, 1363107287, 1680793279, 1581035063, 1515576973,
        1471737607, 1116717143, 1532927268, 1389817315, 1273796675, 1964988761,
        1765380596, 1445395891, 1159000211, 1242369751, 1394332912, 1239971759,
        1557612264, 1224624553, 1212508954, 1463476258, 1250763826, 1325706909,
        2046791717, 1392266736, 2064383693, 1803813680, 1277527112, 1577559793,
        2117368235, 2067747723, 1789988638, 1743835320, 1489393584, 1412056395,
        1204294159, 1529444226, 1456363885, 1413444614, 1496388621, 1597834185,
        2094287234, 1656916984, 1796428235, 1618280772, 1746342495, 1094436158,
        1148424682, 1325723519, 2101348863, 1932585056, 1979798967, 2101917255,
        1226958086, 2024827081, 1364065478, 1394488343, 1998243532, 1540629824
    };
    constexpr int32_t kconv23_Shifts[96] = {
            8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     7,     8,     8,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     8,     8,     9,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     8,     8,     7,     8,     8,     8,     8,
            8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,     8,
            9,     8,     8,     8,     8,     8,     8,     9,     9,     8,     8,     8,
            8,     8,     8,     8,     8,     8,     9,     8,     8,     8,     8,     7,
            7,     8,     9,     8,     8,     8,     8,     8,     8,     8,     8,     8
    };
    constexpr int8_t kconv23_Weights[2304] = {
           96,    65,   -38,   104,     2,  -100,    -2,   -22,   -84,   -11,   -70,    68,
          -88,    37,  -102,   -52,   -29,   127,   101,     3,    89,     4,   -74,    52,
           32,   -69,    17,   -41,   -13,   -74,   -57,    43,    89,    19,    54,   -61,
           71,     8,   -51,    33,    25,   -37,   -48,    98,   -15,    51,   -52,  -127,
         -117,    53,    99,   -31,    71,   -69,   108,    77,    -3,    -5,    91,   100,
          127,    82,   -93,   -78,    -5,   -48,   116,   -91,  -121,   -39,  -110,   -74,
         -101,   -40,    44,    49,    77,   -53,   -46,    38,   -37,   -75,  -127,    45,
          -59,    58,   -18,    21,     7,   -42,   -43,   122,   -95,   105,    24,    58,
          -39,   -62,   104,   -70,    86,     1,   -67,    -2,   -52,    80,    30,   -52,
          -55,    29,   127,   -39,   -29,     7,    18,   -52,    22,    48,     2,    49,
           68,   -53,  -112,    67,   -91,  -110,    65,    -6,    54,  -127,    -5,  -116,
           97,    12,    23,    39,    32,    16,    -1,    95,  -126,    49,    92,    37,
          -32,    55,    11,    10,   127,    49,   -61,   -60,    70,   -33,    91,    26,
            8,   -10,    83,    44,   -90,   -51,     4,   -11,   -23,   -10,    26,    99,
           82,     2,   -57,    18,    53,   -65,   -51,   -48,   -32,  -107,    33,    18,
           -9,   -53,    32,   -78,  -127,    62,    -2,    82,    69,   -44,   -68,   -45,
          -73,    67,     5,   -38,   -66,    96,    85,    21,    13,   -45,   104,    59,
           93,    57,   -82,   -29,    14,   -43,     9,  -127,   -66,    -4,   -37,   -36,
           49,   -19,   -56,    -4,   -69,     7,   -43,   127,    31,   -16,   -77,    -7,
          -52,    76,    -6,   -54,   -14,   -60,   -43,    55,   -55,   -67,    51,    46,
           -4,   -24,    66,   -50,   -41,    72,   -13,    51,  -100,   125,    62,   -65,
          -75,   -72,   -46,    72,   127,    79,    56,   105,   -80,    -6,     1,   -70,
          -83,    88,   -13,   -18,   -79,    47,   102,   107,    90,   -31,   -67,   -31,
          -52,     6,    14,  -104,   -80,  -124,    51,    23,  -127,   -24,   -82,    65,
          -41,   121,   -58,   -80,    25,    19,   -12,   -25,    31,    73,  -127,    -4,
          -97,   -75,   -21,    83,     6,    32,    55,    10,   -44,   -74,   -26,    76,
           -5,     1,   -64,   -11,    38,     5,    31,   127,   -19,   -25,    15,   -13,
          -36,   104,    46,    85,   -51,    41,   116,    70,   -23,    28,    77,   -48,
           16,  -123,   108,    -8,  -100,    48,   -65,    57,    32,   127,   -29,   -61,
           99,   -82,    55,     9,    79,    16,    30,    23,  -110,   100,  -112,   -51,
         -119,    32,    -3,   -43,    94,   -67,     3,    48,     5,   -36,   -59,   -11,
         -118,    77,    77,    74,    53,   -93,   127,    55,    26,    59,   -22,   -16,
          114,  -107,   -77,    11,  -114,    41,   -22,    -8,    60,    34,    40,   -49,
          -24,   -28,  -121,   -44,   104,  -127,   -78,    23,    45,     0,    11,   -75,
          -33,    32,    25,   111,    -4,   -94,   -14,   -12,   -10,   -49,    59,   -21,
          -24,   -24,     7,   -46,    -9,   127,    -9,    56,    -5,    75,    25,   -39,
           -2,    75,   -56,    12,   120,   -84,   -97,   -94,   -32,    58,   100,   -21,
          -51,  -127,   -76,   -76,   123,   -11,   -77,   -57,    95,   -18,   -18,   -37,
          -22,   -28,   -17,    63,  -108,    -8,    98,    -7,   -63,   -71,   -19,   127,
            7,   -59,    37,   -92,   -58,    29,   -25,   -31,    18,  -113,   -39,    55,
           26,   -49,    12,    94,   -31,    40,     3,    62,     9,   -14,   -61,   -82,
           13,   127,    -2,    89,  -106,   -67,   -71,    52,   -35,    22,    77,    71,
           27,    41,    76,   -65,    -6,   -60,   -51,   102,  -103,   -76,   -80,   -63,
           15,   127,   -47,   -34,   -84,   -38,    74,     8,     5,   -43,    20,    -3,
           28,    57,   -40,    38,   -35,   116,    46,    62,    73,    48,   127,    27,
          -36,    35,   -32,   -35,   -50,    15,   -47,  -103,   -65,  -101,   -91,    27,
         -116,    67,   -29,    72,    35,   -21,   108,    -9,    53,    58,    29,    18,
          -34,    23,    45,   127,    78,   -78,   -52,   -36,   -12,    53,    23,   123,
         -116,    43,    28,    92,   127,   -85,   -28,   -55,    95,  -121,    51,   -96,
          -82,   -53,    52,    54,   -47,    49,   -34,   -68,   -18,    13,   115,    99,
           64,  -121,   -41,    74,    63,   -97,  -120,    64,    77,   120,   -48,   -62,
           21,   -36,    96,   -13,    21,    52,   101,    87,   -45,    32,  -127,   -55,
          -10,    54,    21,    58,    15,    38,    63,    16,     8,    10,    60,   107,
           10,   -51,  -123,    32,   -33,    -7,   -34,   -25,  -107,    37,  -127,   -57,
          -19,    34,   -43,   101,    11,  -117,    21,    23,   -39,  -127,    -5,   -43,
          -47,   -48,   -39,    55,   -83,    35,   -83,    20,   -17,    48,    81,    78,
           77,    27,   103,  -100,   -97,   -91,   103,   -33,   127,    31,   -15,   -57,
          105,   -87,   -52,    86,    42,    54,  -113,    63,    79,   -37,    24,    48,
           10,   -26,   -48,    59,    27,   102,    24,    19,     0,   -74,   -30,   -79,
           62,    11,     7,   -41,  -127,    23,   -31,     0,   -46,   -62,   -90,   -66,
         -104,    86,    -4,   -27,    39,    71,    23,    14,   -25,    48,    60,     5,
         -127,    11,    47,    22,    76,   -62,   -11,    28,   -28,    88,     3,    26,
           81,    84,   -32,    94,    21,   -87,    -4,   -74,   -83,   -65,  -123,   127,
         -125,   -39,   -15,   -74,   -72,    98,   103,    62,   115,   -85,   -81,    27,
           -3,    35,   124,   -25,   -81,   127,    59,    13,    -3,   -65,    47,   -35,
           47,   -23,   -30,    -4,  -101,   -39,    50,   -63,    52,    69,   -89,   -54,
           62,   -17,    35,   -69,    25,    22,    46,   -35,    79,    16,    62,   -60,
          127,   -47,    40,    48,  -105,    32,   -26,    11,   -34,    25,    24,    29,
           72,   -50,    26,    -1,   127,    10,    -8,    73,    11,    22,    94,    30,
            9,    36,    82,   -57,   -48,   -10,    58,  -112,     9,    79,     8,    12,
            4,    88,   -61,    26,    77,   -84,    43,    69,     6,   -39,   -77,    51,
          -12,    78,   -35,    90,   -10,    48,    79,    41,   -53,   -10,     2,   127,
          -92,    53,    26,   -59,   -21,   -71,   -12,     6,   -37,    36,  -127,    26,
           23,    72,     9,   106,     1,    26,   -17,   -49,  -119,     9,   -12,   -45,
          -52,   -30,   -41,    65,   -76,   -12,   -39,    57,   -17,   -33,   -33,   -24,
          -80,   -39,    24,   -37,    42,   127,   -43,    75,   -84,    77,  -117,   -89,
          -84,   -36,   -67,    79,    60,   -71,   -83,   -41,   119,    96,   -40,   -40,
          -29,  -108,    38,   -30,   -10,   -58,  -105,   -64,   -85,    -5,   127,    99,
          -16,   -68,    59,   -17,     1,    46,   -61,     3,    65,    16,    16,    -3,
           62,   -93,    22,   -12,    -3,   -29,    45,  -127,   -18,   104,   -69,    26,
           70,   -12,    15,   -86,   -41,    77,   -30,   -82,   -76,     6,     8,   -81,
           87,    75,   -49,   102,   -75,    26,  -113,   127,    35,    52,   -25,    30,
           51,    19,    -7,    45,     9,   -38,    16,   -79,    40,   -81,   101,   -89,
           38,     7,    -5,    -4,   -20,    93,   -65,   -94,   -13,   127,    11,    77,
           -6,   -38,    -4,   -20,   -82,  -109,   127,   -95,    33,   -66,    54,    30,
          105,   -16,   -24,    73,   125,    33,    -3,     3,   -84,     1,    77,   -61,
          104,     4,     5,   -19,    65,    60,   -11,    -4,   -39,   -21,  -112,    37,
           -2,   -71,   -20,   -46,  -127,   -62,    49,    19,     4,   -19,     2,    40,
           -8,   -19,    29,    -7,    46,   -54,   -86,   -98,   -60,  -101,   -43,    28,
          -51,   -37,   -98,  -127,   -77,    62,   -31,    38,    78,    36,  -110,   120,
         -127,   -75,   -37,    61,   -16,    76,    11,   -63,   -87,    69,   -81,  -102,
           18,   -42,    22,    91,    63,   -38,   -94,    43,    40,   -13,   -51,   -64,
          -68,   -37,    21,   -25,    42,   -41,   -73,    10,   -83,  -114,   -96,    23,
           69,   -94,     1,    52,  -122,     0,   -76,   127,   -44,    51,   -82,   -95,
           22,   -18,   -45,    38,    -8,    32,    15,   -26,   -59,   -18,   -77,   -41,
           37,    60,    -7,    23,  -127,   -28,    -1,    56,    63,   -37,   -39,    -8,
           37,   -97,    17,  -108,    43,    39,    -8,    86,    76,   -23,   -66,   -22,
          123,    74,    45,    76,  -127,    30,   -37,    34,    -2,   -31,   -42,   -10,
           -4,   -39,    67,   -71,   -13,    57,    76,    80,    11,    87,  -127,   -16,
          -96,   -33,    -2,    15,    30,   -22,   112,   -68,   -78,   -52,   -95,   110,
           -6,    23,  -105,  -127,   -93,    25,  -104,   -65,   116,    61,   -23,    25,
          110,    18,    30,   -95,    97,   -68,    15,   -51,   -16,   -53,     3,   -41,
            8,   127,   -90,   -50,   -43,    19,   -67,    68,    39,   -51,   -35,    30,
          -45,    80,    -1,   -45,   -13,    21,   -48,    63,    95,  -111,    26,   -17,
            7,   -10,   127,    14,    66,    29,    -8,    88,    -8,    10,   110,   -30,
          106,   -16,    75,   -57,  -101,    44,   -30,  -111,   -58,    78,    20,   -36,
          -75,    39,    91,    -9,    26,   104,   -37,   -79,   -70,    87,    20,   -66,
         -127,   -12,    10,    70,   106,   -26,   -43,    42,    75,    76,   -44,    46,
           23,    39,    23,    29,  -127,   -18,   105,   -44,   -50,    47,    82,    34,
           54,     5,   -87,   -50,   -78,    46,    29,   -15,   -44,    47,     0,   -79,
           79,    82,   -82,   -51,    30,   -53,  -110,    59,   -14,     3,   127,    24,
          -21,   -31,    -5,   -66,   106,   -53,   -68,   -50,    -5,   -74,   -27,   -92,
          -33,   -85,    22,     7,  -100,    36,   -71,    -9,    14,    29,   -91,     5,
          -23,   -74,  -123,  -119,   -67,    67,    30,   104,   -22,   -33,  -127,   -44,
         -127,    -7,    75,    -7,     5,   111,   -31,   -53,   -27,    17,    -1,   -30,
         -100,    53,    74,    55,    21,   -31,   -46,   109,    68,    74,   -17,   -76,
           92,    47,    53,   -57,   -37,   -94,   -38,    44,   -23,   -40,  -107,    34,
           58,    23,   -59,    13,     4,   -58,    61,   127,    69,   -93,     4,  -101,
          -13,    12,  -109,    15,    -7,   -67,  -105,    40,    34,   -84,   101,    22,
          -99,   -24,   -84,    80,   -73,   -39,  -114,   127,    -9,   -23,   -66,    15,
         -113,    99,   109,  -112,    19,   120,   -11,   -48,    25,    70,     9,   -90,
         -127,    27,   107,   -74,    98,  -127,   -71,   -60,    87,     7,    20,    14,
           36,   -85,    77,    29,    37,   -45,   -66,    91,     8,    91,    11,    -2,
           66,    41,   127,   -22,    33,    27,    74,   -75,    80,   125,    65,   -33,
          -28,    63,   -60,   -58,    46,    -3,   -39,   127,    23,   -38,   -42,     1,
           -1,    16,    12,   -28,   -89,   -53,    43,   -81,   -37,   -35,   -11,   -24,
          -17,    40,   -56,    63,     7,    21,   -30,   -39,   -24,   -86,   -49,   -40,
           -7,    55,   -86,   -72,  -127,    67,   -26,    -6,   -47,   -32,   -23,     5,
          112,   -69,   -55,   -63,    98,    44,  -127,    -3,    44,    21,   -24,   -37,
          -72,    34,   -24,    10,    -5,  -117,   -28,   -33,   -24,   -19,    48,   -54,
          -46,   -77,    53,    23,    43,   -83,   -59,    81,   -64,   -27,   -11,    20,
          -58,    42,    89,  -108,    29,   104,   -19,    56,   -74,    85,  -127,   -53,
          -72,    72,   -38,   -12,    47,   -19,    48,   -77,    27,     0,   -65,   -40,
          -50,  -127,   -29,   -26,    59,    15,   -42,    85,     2,    68,   -90,   -61,
            4,   -84,   -87,   -13,   -76,     5,    78,   -88,   120,    30,   127,  -124,
           58,     0,   -79,   108,  -125,    92,  -109,   -42,   -82,    59,   -61,    29,
          120,   -47,  -101,   -80,    88,   -66,  -100,     7,    79,    73,    35,     6,
          -74,    92,    63,   -40,   -27,  -127,   -81,   -16,    29,    26,    93,     9,
          -40,   -32,   -19,   -61,   -50,   -56,    75,   -28,    20,    45,   -49,   106,
           73,   -96,   -39,    86,   127,   -55,    62,   -57,    18,    -1,    40,    45,
          -16,    83,   -22,    13,   -14,    54,   -58,   101,   -65,   -14,   -95,   -48,
         -127,    14,   -14,    40,    80,   -58,    30,    11,    60,   -19,    57,   -59,
           28,    52,   127,    25,   -12,    42,   -65,    12,     7,    51,   -87,  -109,
          -89,   -62,    73,   -46,    13,    25,    54,   108,    39,    18,   -33,   -81,
           55,   -42,   -94,     1,   -21,   -25,  -122,   -24,    68,    -2,     5,    -8,
          -70,   -44,   -99,    35,     1,  -127,   -96,    47,    76,   -34,     3,   -85,
           22,     1,    82,   -38,   -15,   -32,    -5,    31,   -61,   127,    11,     5,
          -31,    -3,    84,    27,    31,   -29,    41,  -111,    11,    73,    65,    80,
          -35,    18,   -74,    40,    78,   -64,    96,    79,    71,   -60,   -97,   -70,
          -23,    84,   -25,    66,   -22,   -23,     4,    33,   -70,    18,   127,    15,
          -47,   -41,    20,   105,   -95,   -39,     0,   -41,   -42,   -45,   112,   -87,
         -112,    49,   -94,    93,    35,   127,    16,   -73,  -108,    94,   -76,   -62,
          -58,    23,  -127,   112,    79,   -62,    -8,   -39,   -56,   -37,   121,   -54,
         -114,    47,    71,    37,   -23,     8,   -79,   -62,  -107,   104,   102,    -1,
           35,   -14,   -11,   -41,   -73,    -5,    23,   -92,    39,   -55,   -30,   -48,
           79,   -62,   -86,    78,    31,   -61,  -127,    55,   100,    18,     4,   -17,
           52,    87,   -67,  -117,   112,   -46,   -67,   -28,   112,   -45,   -58,     5,
          114,    18,   101,   -82,     8,   -53,   -52,  -118,   -52,    53,   127,    20,
           12,    31,    66,    72,  -114,    20,    48,    27,   -93,    10,    26,    45,
           82,  -127,   -36,   -56,    34,    84,    -3,   -20,    24,   -28,    16,    -3,
          -54,    14,    34,    29,   -96,    -6,    52,     9,   -13,   -19,    79,    79,
          -47,    46,   -68,   -28,    -9,   -35,    82,  -127,   -53,   -54,  -100,    27,
           44,    77,   -68,   -50,   -98,  -127,   124,   -95,    50,    27,   -38,   -29,
          -48,   -18,     8,   -48,    99,   -35,    32,    29,   -95,    62,    65,    98,
           28,     8,    68,    50,   -27,  -127,    48,    25,   -65,   105,     8,   115,
           90,   -75,   -49,     0,    92,    31,    81,    -2,    54,    12,    52,    35,
          -37,    25,    43,   -19,  -127,   -31,    94,   -21,    64,    76,   -36,    38,
           21,   -53,   -53,    83,    54,     7,    92,    95,   -32,    25,    20,   -13,
           38,    37,   -67,    -1,   -17,    70,    29,    -1,   -59,    -9,   -42,   -59,
           10,   -62,    27,     1,  -127,   -55,   -84,   -42,     5,   -38,    34,   -35,
           10,     0,  -119,   -83,   -39,    81,   -33,    98,   127,   -51,    40,    61,
           32,    69,  -104,    52,    49,   -17,    -5,    38,   -11,    -5,    46,   -16,
           81,    38,   -81,   -71,    -2,    54,    40,    69,   127,    27,   127,    18,
          -11,    23,    -9,   -90,    26,   -50,  -101,   -51,   -11,  -111,    52,   -54,
          -73,   -18,    42,    29,  -127,    37,   -32,     4,   -62,    34,   -74,    32,
          -17,   -26,     1,    41,   120,    42,   -36,    67,    20,    49,    16,    -2,
          -30,    35,    11,   -19,   -64,   -82,    71,   -89,    45,   -14,   -36,   127,
           17,   -49,   -53,    23,    90,   -30,    83,    13,    17,    57,    19,    -5,
          -43,    46,  -127,    19,     9,    54,    -6,    -6,    15,    -4,    66,   -44,
          -53,   -63,   -23,    -4,   103,   -70,     5,   -53,    28,    11,    93,   -14,
           17,    22,   -45,   -51,    76,    56,   -93,  -101,    52,    56,    71,   -43,
          127,   -18,   124,   -25,   -84,   -44,   -76,   -57,    59,    16,   100,    70,
           22,   -57,    50,   -26,  -127,   -12,    32,   -29,   -49,    34,    54,     8,
          -39,   -56,   -55,    69,     5,    10,    20,    95,   -37,   104,     5,   -60,
           97,     9,    29,  -114,    29,   -29,     9,   127,    65,    37,     7,   -55,
          -81,    46,   -96,    -4,   -64,    12,    37,    42,    91,  -115,    84,    55,
           73,   -32,  -103,    18,   -21,    54,    61,   -79,   -21,  -127,   -17,   -23,
          108,   -69,    39,   -14,  -127,   -56,     6,    70,    84,   -20,   -35,   -19,
          -13,   -77,    26,    46,   -85,    64,   -69,    33,     0,    26,   -30,  -103,
          -34,    70,   -50,   127,    -1,    12,  -100,    37,    19,     6,   -42,    37,
          -79,   107,   -89,    -4,   -27,   -52,    27,   -24,   -78,  -127,    32,   -41,
          -22,    92,    25,    26,   -40,    94,    71,    50,  -124,    -8,    99,    16
    };
    constexpr bool kconv23_HasBias = true;
    constexpr int32_t kconv23_Biases[96] = {
           23,  1004,  1089,   -31,   577,  1652,   348,   989,   541,   889,   819,   794,
          641,   529,  1118,  1100,    32,   315,   528,   347,   660,   943,   338,  1478,
          807,   892,   532,   257,   526,   448,   371,   949,   613,   972,  1035,  1100,
          265,   434,   890,   504,   894,   384,   517,   673,   695,  -699,   545,   609,
          733,  1060,  1239,   347,   591,   834,   931,   161,   243,   229,  1511,  1489,
          472,   447,   649,   923,  1110,   556,   404,   794,  -439,   271,   801,  1416,
         1086,  1645,  1030,   320,   132,  1056,  1183,  1144,   713,  1351,  1178,  1085,
          662,   223,  -364,   420,   516,   431,   781,   208,  1131,   620,   784,    26
    };

    // HardSwish hardswish24 (reads conv23)
    constexpr float   khardswish24_InputScale      = 0.048950184136629105f;
    constexpr int32_t khardswish24_InputZeroPoint  = -23;
    constexpr float   khardswish24_OutputScale     = 0.030306775122880936f;
    constexpr int32_t khardswish24_OutputZeroPoint = -116;

    // Mean mean25 (reads hardswish24)
    constexpr float   kmean25_InputScale      = 0.030306775122880936f;
    constexpr int32_t kmean25_InputZeroPoint  = -116;
    constexpr float   kmean25_OutputScale     = 0.01684085838496685f;
    constexpr int32_t kmean25_OutputZeroPoint = -107;
    constexpr std::size_t kmean25_InputHeight = 4;
    constexpr std::size_t kmean25_InputWidth = 4;
    constexpr std::size_t kmean25_InputChannels = 96;

    // Dense fc26 (reads mean25)
    constexpr float   kfc26_InputScale      = 0.01684085838496685f;
    constexpr int32_t kfc26_InputZeroPoint  = -107;
    constexpr float   kfc26_OutputScale     = 0.06618832051753998f;
    constexpr int32_t kfc26_OutputZeroPoint = -41;
    constexpr std::size_t kfc26_NumInputs = 96;
    constexpr std::size_t kfc26_NumOutputs = 64;
    constexpr bool kfc26_PerChannel = true;
    constexpr float kfc26_WeightScales[64] = { 0.002649502130225301f, 0.0030647877138108015f, 0.002958299359306693f, 0.0028558068443089724f, 0.002668556058779359f, 0.0026072317268699408f, 0.0029901154339313507f, 0.002528699114918709f, 0.002605314366519451f, 0.0027187843807041645f, 0.0023113249335438013f, 0.0028194307815283537f, 0.0025886958464980125f, 0.0027315213810652494f, 0.0029142999555915594f, 0.003182569984346628f, 0.0027514086104929447f, 0.002732133725658059f, 0.002835129853338003f, 0.002729993313550949f, 0.0025443697813898325f, 0.00258406950160861f, 0.0025876793079078197f, 0.0027366250287741423f, 0.0024057808332145214f, 0.0025856238789856434f, 0.0025849107187241316f, 0.003149904776364565f, 0.002708618063479662f, 0.0023115978110581636f, 0.0027482272125780582f, 0.002759820083156228f, 0.0023252784740179777f, 0.002875490114092827f, 0.0027100087609142065f, 0.0024959708098322153f, 0.002662448910996318f, 0.003313146997243166f, 0.0028108120895922184f, 0.002606241265311837f, 0.003147246316075325f, 0.0023252058308571577f, 0.0030323322862386703f, 0.0022452734410762787f, 0.002539129462093115f, 0.0025307328905910254f, 0.0028350551147013903f, 0.002324121305719018f, 0.002620333805680275f, 0.002563318470492959f, 0.0027708644047379494f, 0.0026381409261375666f, 0.002871807897463441f, 0.00243374309502542f, 0.002730408450588584f, 0.00291362009011209f, 0.002474571345373988f, 0.0024790919851511717f, 0.002955120522528887f, 0.0028962562792003155f, 0.002800115616992116f, 0.0026306703221052885f, 0.0027100220322608948f, 0.0023706969805061817f };
    constexpr int32_t kfc26_Multipliers[64] = {
        1482439430, 1714798452, 1655216490, 1597870265, 1493100412, 1458788453,
        1673018100, 1414848183, 1457715659, 1521203973, 1293223801, 1577517267,
        1448417328, 1528330532, 1630598110, 1780699543, 1539457759, 1528673148,
        1586301153, 1527475553, 1423616175, 1445828813, 1447848558, 1531186105,
        1346073410, 1446698512, 1446299487, 1762422829, 1515515754, 1293376481,
        1537677715, 1544164114, 1301031034, 1608883374, 1516293871, 1396536165,
        1489683364, 1853759501, 1572694969, 1458234274, 1760935378, 1300990389,
        1696639114, 1256266920, 1420684131, 1415986113, 1586259335, 1300383579,
        1466119279, 1434218274, 1550343592, 1476082652, 1606823114, 1361718749,
        1527707829, 1630217714, 1384562818, 1387092189, 1653437879, 1620502380,
        1566710119, 1471902728, 1516301297, 1326443425
    };
    constexpr int32_t kfc26_Shifts[64] = {
           10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,
           10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,
           10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,
           10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,
           10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,    10,
           10,    10,    10,    10
    };
    constexpr int8_t kfc26_Weights[6144] = {
           17,    40,    63,   -49,    29,    74,    97,    96,    95,    32,   -40,    33,
          -96,   -61,   -17,   -88,   -16,    76,    -6,     9,   -17,   -58,    84,   -51,
          118,   -29,    81,    66,   -66,   105,    11,  -103,     9,   112,    56,  -121,
           53,    95,   -13,    63,    59,   126,    11,   -54,     6,   -57,   -65,     8,
          -38,   -71,     2,    64,    53,   -73,   -12,    35,    52,    82,   -82,    57,
          -18,   -44,    60,     8,    -2,    58,   -24,   127,    76,   -86,   -24,   -56,
           20,    59,   -75,    81,    67,    38,    76,    66,   100,   -24,   -37,   -81,
           24,    34,    49,   -31,   -78,   121,   121,    55,   -56,    60,    44,    51,
           48,   -28,   116,    18,   110,    44,   115,   -74,    65,    26,   -45,    44,
           83,    68,   -54,    15,  -125,   -13,    68,    25,   -19,    -4,   -42,   127,
           66,   -17,     1,    11,   -15,   -20,    61,    61,     1,    37,   118,   113,
           86,  -112,   101,   109,   -19,    51,    -3,    16,   -31,   -42,   -56,   -51,
          -24,   100,     3,   -34,   -33,    60,   -86,   -37,  -116,    -2,   -38,    -1,
           45,    76,    33,   -33,    50,    66,   -54,    20,     3,    67,   -69,    53,
          -30,   122,   -11,    13,    30,   -56,    77,    13,    36,    50,    57,   -37,
          -65,   -15,   -32,   -36,    22,   -16,    35,  -113,    18,   -22,     1,     5,
          -78,    28,    -6,   -62,   -44,    54,   -61,    27,    54,   -33,   -14,    33,
          -12,   -11,    64,   -75,    46,   -87,    39,    84,    75,    63,    42,   -24,
          -51,   -40,   -21,    19,    24,    91,    76,   -14,    89,    55,    47,   -22,
          -42,   -51,    32,    11,    58,    18,    23,   118,   -47,    41,    64,    70,
           89,     5,    55,   -17,    52,    35,    58,   -71,    -3,    36,     6,    13,
           90,   -26,     7,    23,   -45,   -74,   -17,    56,    12,   -39,    -3,   -74,
           27,     2,    44,   -67,    29,    88,    11,     3,   -33,     3,   -64,    61,
          127,   -34,    40,    45,    41,    27,    92,   -33,   -19,    87,    -5,    17,
           35,    40,    28,   -90,   109,   -12,   -81,   -69,    18,   -11,    28,    -8,
           15,    -8,    69,     3,   -45,   -19,     9,    78,   -25,   -58,   -57,    66,
          -60,    18,    96,   -90,   -25,   -71,    -6,   -63,    46,   103,    42,    -1,
           67,    -2,    64,   121,    52,   -25,    45,   -81,    28,     6,   -48,   -46,
          -40,   107,    -3,   -30,    93,    81,   101,   -21,    83,   -31,   -13,    -5,
           68,    90,    25,   -94,   -71,   -59,   -14,    29,   -35,   109,   -26,    78,
         -115,   127,   -29,    19,   -90,    -3,    42,    73,    99,    52,    99,    97,
          -68,   -63,   -15,    37,    83,   -30,    17,    52,   -25,   -29,    -4,   -18,
          -80,   -43,   -41,   -16,   -85,   109,    66,   -65,   -12,    14,   -69,   -20,
          -16,    52,     8,     6,    82,   -39,    67,    46,    28,    -3,   -31,   121,
           72,    72,   -22,    -1,    74,  -108,   -49,    -4,  -100,    77,    39,    39,
           -8,   -96,    83,    54,    31,    23,   127,   -58,   -58,   -68,   -66,     4,
          -43,   -81,    31,    33,    38,   -28,    16,     5,     5,    -4,   -27,    44,
          -97,     0,   -32,    42,    36,    17,    13,     3,   105,   115,   -76,   -54,
           57,   -15,    56,   -63,    27,    71,    67,     4,    32,    37,   124,    93,
          -36,    91,    48,    11,   118,   115,    64,    -5,     1,    55,   -51,   -31,
          116,   -49,    49,   100,    82,    25,   -34,   -19,    75,    29,    58,    58,
           23,    37,    66,    -7,   -40,    68,     0,    -9,   -31,    81,    12,   -31,
           21,    59,    90,    29,  -111,   -11,    29,   105,    98,   -56,    53,    -8,
          -37,    90,    50,    91,   -73,    14,    67,    25,    76,    41,    66,    86,
          -94,    62,   -49,   -28,    90,    80,    78,   -67,   -32,    74,   -12,    12,
          -20,   -68,   -22,    77,   -42,   107,    58,    -5,   -52,  -117,   -14,    33,
          -49,   -24,    61,   127,    62,   -88,    44,   123,   120,   -50,    44,   106,
           44,   -93,   -47,    71,    26,    -7,   -55,    25,   -87,    29,    41,     1,
         -116,   106,  -127,    55,   -14,    75,    -1,    75,   -77,    50,    71,   -82,
           58,   -20,    82,   -39,   113,    92,    22,    -3,    10,   -26,   -89,   -60,
          -29,    55,    16,   -23,    68,    25,   -24,   -68,    44,    67,     4,  -100,
          -45,    55,    39,   -31,   120,     7,    78,   -68,    28,    23,   102,    13,
           89,   -76,    67,     3,    -9,     7,    27,    14,    40,    92,    47,    92,
          -11,     2,   -36,    46,    55,   -26,   109,    67,     4,   -26,    28,    97,
           62,    24,   -60,    43,    -6,   119,    34,    13,   -84,    37,   -18,    -6,
           80,    58,   -30,    23,   -12,   -37,    75,    72,   -33,    54,   111,   -17,
          -70,    11,   -53,     9,   -48,   -26,    59,   -23,    71,    58,    68,    45,
           64,    21,   -20,    96,   -66,   -35,    56,   -14,   -52,  -104,    22,    75,
           -8,    32,    31,    74,   -26,   -51,    62,    17,    22,  -102,    45,    10,
           85,    91,    48,     3,    35,   -36,   -19,   -87,   -78,   127,   -34,   -89,
         -106,    57,   -24,   -10,   -96,    83,    51,    -4,   -58,    81,   -68,    74,
            6,   -48,   -77,   -96,   -25,    40,    52,    48,   -62,    18,    17,   -18,
           -6,    48,    13,   103,   104,    62,     3,    19,    97,    -4,   -63,    72,
           55,    39,   -40,    46,    17,    41,   -76,    82,    -2,   -64,   123,     9,
          -54,    38,   -29,    69,    -9,    -2,    61,    66,   -30,    -2,   -85,  -108,
         -101,   -21,    82,   -17,   -35,    33,   127,   -84,    30,   -45,    70,    45,
           46,    69,   -95,   -30,   -24,   -84,    37,    29,    29,    57,    55,   -77,
          -43,     7,   114,    17,   -31,    41,   -50,    -7,    33,   -55,    -4,   -65,
          -44,   -99,   108,    42,   -52,   -62,    34,    95,   -50,   -93,   -28,    66,
           41,   125,     1,   -99,     7,    23,   -68,    14,    24,    51,    28,   -74,
           28,    40,    50,   -25,   109,    48,    71,    18,   -82,    80,    21,   -38,
          -39,    42,    63,  -105,    26,    21,    64,   -26,    78,   -92,    15,   -70,
           58,    33,   -37,    57,     3,   117,   -49,    58,    -3,   -15,    45,    10,
           59,    76,   -16,    44,    11,   115,    42,    39,    51,    -3,   -11,   -21,
          109,     7,   -16,   110,    12,    23,   -22,    -5,    46,   -81,   -80,    10,
          -19,   109,   -34,   -21,    68,    47,    75,   -69,   -11,     1,    84,    57,
           60,    20,   -42,    34,   -26,    32,   -17,   -48,    72,    53,    67,    91,
          -78,   -92,   -30,    12,    33,    72,   125,     4,   -15,     0,    72,   109,
           78,   -60,   -21,    96,   107,    73,    41,   -20,     3,    34,   -53,    48,
          -87,    44,     9,    86,    30,   -37,    43,    34,   -64,   -28,     6,   127,
          -59,    28,    33,   -42,     6,   -19,    39,   -24,  -121,    31,   123,   -18,
         -112,    55,    67,    16,    18,    94,    65,   -45,   -13,     3,   -72,    -9,
           10,    69,    65,  -114,    62,    17,    91,   -85,   -32,    38,   118,   -83,
          -16,   115,    26,    94,    49,   122,   -19,    28,   -23,    15,    71,   -67,
           30,   -46,    82,  -106,   127,    42,    40,    15,    72,    19,    -4,   -71,
           44,    36,   -55,   -96,    90,   122,   -29,    46,    17,   -97,    12,   118,
           28,    27,  -124,    65,    23,   -96,   107,    77,  -107,   -31,    91,   -11,
         -103,   -73,    38,    37,   -31,    73,    51,   114,   -39,  -106,    11,   -43,
          -12,    52,    31,   -50,    -7,    17,   -78,   114,    59,     2,   -86,    46,
           26,  -106,   -36,  -112,    76,   -25,    94,   127,   -46,    -7,   115,     7,
          -26,    58,    96,    -2,    10,    63,  -116,    73,    72,   -11,   -81,    34,
           40,    40,    -3,    48,    10,    38,    56,   105,   121,   -26,    17,    20,
           -6,    20,   -25,    62,    21,   -41,   107,    34,   116,   -57,    52,    20,
          -23,  -108,   -28,   120,     0,    52,     2,     8,   -91,   -33,   -13,    59,
           53,  -103,   -73,    68,   -47,    15,   -80,    38,    -6,   -62,    20,     8,
           95,   -70,   -71,   -29,    23,    21,   -57,    58,   -27,   116,    49,   -19,
          -53,    -8,    68,   -76,   -14,   -48,    30,   -73,    96,   -57,   -51,    42,
          -78,   -47,    36,    11,    -9,   -46,   -12,    29,   -12,   -52,    99,    65,
           52,   -54,    96,   -24,    58,    86,   -26,  -115,   127,   124,    55,  -108,
           69,   -42,   -70,     5,   -36,    14,   -34,   -37,   -50,   -23,    -8,    27,
           38,   -21,   -12,   -80,    50,     2,   116,   -53,    10,   -82,   -89,   -34,
           31,    10,    44,    -1,    38,   -52,    35,    70,   -64,   102,  -120,     0,
          -63,    53,   -45,    79,    61,     8,   -22,   110,   -18,    14,    39,    85,
           78,    53,   -11,    35,     7,    38,   -40,     2,   -99,    34,   -11,    22,
          -19,    39,   108,    19,   -70,    34,   -23,  -120,    45,    94,   -11,   103,
          112,    54,   -57,   101,   -31,  -106,   -46,    -6,    77,    14,    83,   102,
           89,   -90,   -40,   -10,    81,   -72,   105,   -62,   -39,    20,  -106,    87,
           49,   -86,    60,     5,   -12,   -23,    56,   -87,   -26,     6,   -76,   -78,
          -45,    84,    46,    84,   -77,    39,    31,    34,   -56,   -26,    67,    34,
          -28,   -54,    52,   -88,    23,   -70,    56,   -44,    44,    34,    86,   -12,
            7,    59,   115,   -23,    34,    32,     6,    43,   103,   122,    94,     5,
          -32,    71,     8,     7,    80,   127,    41,   -11,    87,    38,    41,    75,
           12,     9,    57,   -35,     1,    10,    72,    80,    -3,   -43,   -30,   -14,
           21,   -31,    -4,    52,   -82,     0,   -61,   -62,   -13,    67,  -113,    10,
           80,    17,    10,   -39,    76,     9,   -75,    26,    40,   127,    96,    42,
           20,  -102,   -16,    89,   103,    87,    58,    57,    19,     6,   -16,    90,
           11,    23,    63,   -81,    69,   -42,   -48,   -46,   -41,   -48,    79,   -84,
          -70,    52,   -19,     0,    26,   -82,     8,    53,    22,    66,    -5,    30,
           19,   124,    50,   -78,   -46,    79,   106,    34,   -19,    80,    93,    78,
           74,    22,   -21,    45,    30,   -29,    62,   -67,   -26,    38,   -33,     3,
          -37,   -21,   -77,     1,    51,    32,    34,    78,   -77,     1,   -84,   -65,
           29,    70,   -28,    -2,   -23,    76,    24,   -58,    32,     4,   -51,    84,
          127,   -30,    -2,    69,    38,    53,   -20,    13,   -62,    93,    50,    85,
           45,   -38,    65,    59,    11,    -3,    47,    10,    66,    58,   100,    41,
           31,   -95,   -41,   -32,    31,    70,    10,   -81,   -32,    47,   -53,    82,
          -23,    45,    57,    55,   -16,    -8,    76,    81,    -9,   -32,   -53,    39,
          -40,    38,    94,   -22,    22,   -13,    29,   -35,     7,    94,   -32,   -75,
           57,    14,    -6,    -5,   -16,   -34,    45,     7,   -47,    12,    61,    41,
           85,     1,   -35,    70,    25,     2,   -97,   -83,   -64,   -32,   111,    69,
          -15,    22,   127,    95,   -15,   -18,   -26,   -82,    46,    22,   -96,    20,
          -70,    73,    31,   -64,    22,    -6,     5,   -38,    41,   -67,    -9,     4,
           67,    24,     2,   -43,    38,     8,   -53,    36,    24,   -10,   -19,    -8,
          -22,    50,   -32,    44,    56,    44,   -39,   -48,    31,    80,    10,    30,
           86,     5,   -50,   -61,    18,    30,    44,   -27,     1,    14,    84,    51,
           49,   117,    74,    37,    46,   -70,   -33,   -30,   -54,    23,     3,   101,
          -73,    -8,   -66,    97,   -18,   -19,   -77,    65,    23,   -80,    66,    -9,
           51,    44,    56,    85,    34,    86,    13,    48,   -52,    75,    14,    89,
           28,    59,   -20,    64,   -76,   -27,     9,    73,   -31,   112,   -74,   -39,
          -42,    31,    38,   104,    38,    33,   -36,   116,   -48,   -68,   -52,    80,
           11,    67,   -13,   -92,    94,  -100,   -46,   127,    94,   -52,    73,     2,
           48,    64,   -31,    80,    34,    30,   -58,   -20,    78,   -66,   108,    39,
          -51,    -2,    78,     1,    43,    42,    -8,   -84,   -69,    76,    53,    79,
           10,   -66,    40,   -20,   -94,    62,    -9,    -8,     2,   -28,    75,   -28,
          -12,   -19,    -3,   -20,    25,   -41,   -58,    29,    78,    61,    61,    13,
          123,   -91,    55,    14,   -73,    67,    50,    91,    97,    14,   -70,    43,
           67,   -26,   -26,    16,   -69,   100,   -38,    17,    -5,    42,    43,    66,
            5,    99,     9,    11,   -47,   -22,   -71,   104,    41,   -90,    78,   118,
           47,   -19,     9,    32,    19,    21,    23,    78,    -4,   -32,   -12,    18,
          -61,    75,    66,   -49,    28,   -92,    25,   -46,   -12,   -92,   -15,    35,
         -112,    41,    76,    76,    33,    -6,    38,   -21,   -60,    77,   -59,    62,
          -85,    -5,    31,   -12,    82,   -58,    55,    49,   127,    35,    74,    93,
          -78,   -29,   -85,   -36,    56,   -18,    17,    -5,    44,   -21,   -75,    70,
           14,   -22,    56,    57,   100,    46,     1,   -47,    34,    31,   -21,    39,
          -34,   107,   -22,    80,   -52,    26,    -6,   -98,   108,    46,     5,     3,
           97,    73,   -14,   127,   -59,   -60,    67,   -18,  -100,    61,   105,   122,
          -12,   -83,    57,   -39,   -80,    82,   -39,    19,    36,   -84,   -44,    58,
           87,   -66,    -4,   -23,    33,   -31,   -38,   -18,     5,    17,     3,     2,
           -6,    27,   110,    50,   -23,    17,  -123,   -13,    75,   -56,    61,    39,
           15,    94,   125,    38,    85,   -52,    61,   -90,   -57,   -37,    24,  -104,
          -39,     0,    -8,   -92,    -9,    53,     0,  -110,    80,   -48,    44,    72,
          -43,    27,     1,    55,    53,   -11,  -113,   -77,    33,   -27,    40,    30,
          -44,    22,   114,    81,   103,   107,   -18,   -60,   -69,   -10,    19,     2,
          -19,    -7,    62,  -107,     3,    45,    84,   -13,   -21,   -64,    -6,   -49,
           38,    93,  -127,    92,   -52,   -22,    -2,   -77,   -67,     1,    33,   -25,
          -61,    17,    67,     8,   104,   -16,     6,   -49,    85,    82,    23,    13,
          -57,    87,   -87,    31,   -16,    15,    19,   -86,    32,   -95,    -4,    24,
          -65,   -77,  -101,    20,    -7,   -43,    -8,     6,   -47,   -56,    77,    53,
          -70,    16,    15,   100,    -3,  -110,  -118,    94,   -61,   -24,   113,   -40,
           69,   -78,    29,   -88,   -90,   101,   -75,   -31,    65,   -52,    87,   -17,
           45,   -70,    64,   -76,   -34,    24,    14,    13,   -95,   -27,    36,    57,
         -104,   -60,   107,   -68,    10,    25,   -77,    -5,     3,    -3,   -44,    29,
          -18,    35,   -43,    98,   -67,    93,   127,    52,   -47,    18,    21,    -2,
           25,     1,    91,   -67,    27,     0,    37,    20,    55,   -50,    43,    21,
          -45,    -2,   -98,    20,   -18,   -99,   -12,   125,    -9,    70,   -80,  -122,
          -73,    20,     9,    20,   -90,    98,   -43,    33,   121,    97,   112,    93,
           69,    18,    20,    63,    76,    81,    16,    85,   -76,    29,   -81,    25,
           91,    36,    75,   -38,  -102,    11,    66,   110,   -37,   114,   -88,   124,
           17,    75,   -40,    73,    11,   -26,   -31,   -74,    55,   102,   -18,   -97,
           43,    64,    15,   -20,   -49,   -31,   -74,    84,   -39,    11,    16,    62,
           78,    84,    37,   -56,    63,  -121,  -115,    59,   -45,   -91,    18,    96,
           54,   -19,    52,   112,   -65,  -117,   -29,    91,    87,   -15,    45,   127,
           -6,   -64,   117,    84,    83,    84,  -110,   -73,    93,  -100,    71,   -16,
            3,   -87,    94,   -96,    -2,    55,    37,   -22,     3,   -16,   -55,   -83,
           69,    23,    80,   -22,   -75,   -38,    38,   -74,   106,   -49,    13,    16,
         -104,    39,   -82,    33,   109,   -89,    52,   -77,    12,    11,    20,   -70,
          -31,    26,    47,    97,    18,   -36,   118,     3,   -41,   -77,    81,    38,
           98,    27,   -70,   -49,     1,     1,    78,    27,   -69,    83,    27,    22,
          -71,   -95,   115,   -22,    36,   -31,   -31,    10,    13,   -12,   -48,  -122,
          -22,    26,    43,    12,   -13,   106,  -113,    84,    -2,     0,  -104,   -35,
          107,    94,    10,   -14,    54,   -77,    40,   -40,    -8,    51,    16,    31,
          -21,    72,     4,   -39,    54,   -21,   -12,   -47,   -36,    54,   -71,   -71,
           46,   -10,    35,    54,    10,   127,   -13,   -56,    83,  -115,   -61,   -51,
            6,    52,    48,    35,   -27,    39,    26,  -107,  -100,   -87,     8,    14,
           68,   -67,    58,    96,    49,   -81,    79,   -71,  -108,   -47,   -76,    72,
            3,   -44,   -79,   -23,    24,   -72,     2,   -72,   -24,     1,   -18,    41,
          -44,    -2,   113,     9,   -40,    31,   -76,    67,    69,   -81,   -68,  -127,
         -119,    85,    52,   -14,   -26,    72,   -27,   101,   -80,    84,   -32,    27,
           -4,     4,   -23,  -120,   -23,    -4,     2,    17,   -40,   -16,    31,   -24,
           44,     2,   -45,   -90,   -59,   -29,    96,   -78,   -85,   100,    -8,   -23,
          -98,   -34,    64,    -2,    88,    -5,   124,    45,    25,   -90,  -122,   -48,
           90,   -72,    85,    81,   -37,   -16,    19,    87,    50,    89,    18,    47,
           -9,    67,    29,    -1,   -31,    35,   -50,    12,    35,    30,   113,    48,
           46,    -4,    74,    -7,   -22,    -9,   -13,    -3,    78,   -88,    74,   102,
          -66,    20,   -67,   -56,   -57,   -36,   -64,    86,    66,   -29,    22,   -50,
           44,    83,   -69,    37,    65,   -47,    90,    62,   -11,  -102,   -43,    44,
           22,   -99,   127,   117,    43,   -53,    28,   -69,   -33,   -87,    35,   -76,
           77,   -66,   -41,    39,   -17,     7,   -66,   -10,   113,   -15,   -65,   -61,
           27,    29,   -36,   -28,   -28,   -83,   -78,  -104,     2,   -17,    39,    75,
           10,    -2,    81,   -29,    29,     4,   -17,    19,   109,    92,   -15,    35,
          -12,     8,    57,   -35,   108,   -35,   125,   -23,   -37,   -43,    41,   -46,
          -25,   -45,    41,   -25,    16,    -9,    12,   -28,     8,    -1,   -15,   -17,
           -1,    11,    53,    31,  -105,   -32,    53,   -80,   -25,   -14,   -72,  -111,
          -12,   -30,   127,    53,  -105,   -61,   -19,   117,   -70,   -72,    89,   -15,
           50,   -39,    29,    -2,    64,   -23,    40,   -62,    42,    52,    -6,   -48,
           34,    21,    46,   -73,    19,    -2,    75,    82,    60,    56,     9,     8,
           -5,    99,    71,   -59,    14,    21,   -19,    22,   -39,    15,     8,   -48,
           15,     6,   -24,     5,   -37,    50,   -23,    -4,   -28,   -52,    49,    66,
           60,   -93,   -90,   -15,    39,    33,   113,    10,   -78,   -12,   -28,   111,
           80,    30,    29,   -24,    63,   -36,    79,    38,   -41,   -57,   -65,    32,
           68,   -70,    24,   -66,   -49,   -47,    84,    29,    85,   -52,   -23,    32,
          -97,     1,    67,     7,  -102,    61,    32,    56,   -21,    29,    14,     1,
            2,   -91,   -44,    56,   -73,   -21,   113,   -23,   -62,   103,    17,    64,
           75,    68,    19,   -53,    34,    57,   -12,    64,     3,   106,    88,   113,
            5,   -22,    21,    43,   127,    12,   -46,    26,    63,     4,   -86,   -26,
          -79,   -15,   114,    13,   -28,    58,    52,   -93,    48,    31,     9,    74,
           22,    49,    60,   -62,   -37,   -43,   -28,    80,   104,    73,   113,    80,
           58,  -106,    29,    86,   -80,    33,    12,   -41,   -11,    24,    99,    88,
           29,   -17,    57,   -28,   -66,    89,    74,    36,   -86,   -56,   -34,   -28,
          -59,    47,    -4,   -15,     1,     4,    64,   -74,    37,   -85,   -37,    50,
          -10,   -44,   -21,    94,   -17,    29,  -112,   102,   -65,    18,   -23,   -36,
          -96,   -10,    86,    58,   105,  -127,     6,   -23,   105,    77,   -50,    52,
            2,    70,    -7,   -62,     4,   -33,    -7,   -11,     2,   -15,   -53,   106,
          -56,   -12,    58,   -18,    89,    64,    46,    52,   126,   107,   -11,   102,
          -70,    62,   -46,    -2,    -3,   -51,    32,   -17,    43,     3,     3,  -100,
           -8,   -28,   103,     0,   -64,    31,   -39,   -75,    76,    88,    98,  -111,
          -98,   -87,   -50,    23,   -74,    54,   -25,    85,    -1,   -82,    33,    40,
          127,    37,    -9,    30,    73,   -69,    70,    55,   -72,   -82,   -16,   -47,
            5,    93,    28,    98,    10,    80,   -99,   -25,    84,  -119,    12,   -22,
          -30,    97,    38,   -26,    47,    48,    93,    78,    68,   -20,    31,   -25,
          -14,     5,   -34,    13,  -119,   -59,    74,  -105,   109,    -3,    27,   -59,
          -30,    61,   -24,    -1,   -31,     4,    89,    69,    11,     8,   -42,   -32,
          -62,   -32,    22,   -24,    87,   -43,    -9,   -18,    65,    45,     2,     2,
          -80,    41,   -19,    10,    76,   -11,   -85,   -94,   -65,    54,    64,   -23,
           24,   -64,    10,    65,    72,     4,    75,   115,    54,    56,    49,   -21,
          110,   -52,    77,     1,    20,   -55,    60,   -11,    77,     7,    54,    39,
            6,    16,    32,    59,    61,   -64,   -75,     9,     3,    53,   -24,     3,
           98,    75,    23,   -28,    15,    97,    18,    36,  -119,   -14,    -9,    42,
          127,    91,    85,    -9,    45,    18,   101,    32,    81,     5,    43,  -101,
          -67,    88,   -92,    71,   113,    33,    24,    -1,   -59,   -19,    79,    17,
           85,     7,    11,   -36,    44,   -57,   -22,   -38,    92,    70,   -60,    85,
           -7,    33,     4,   -33,   101,   -21,   102,   -62,    71,   127,    83,   -83,
          -34,    31,    16,    18,   122,   -18,   -32,   107,    24,    -3,    17,   111,
          114,    82,    -6,    -8,   -30,   102,   -43,     9,   -50,     8,    -6,    43,
           69,    31,   -44,    10,    94,    34,    24,    85,    17,    19,     1,    40,
           -3,     0,    50,   -89,    16,    72,   -23,   -24,   -60,    30,   -33,    -1,
          110,    11,   -16,    14,   -65,    13,    26,    65,    84,    37,   126,   -86,
           43,   -78,   -80,   -37,   -51,   -41,   -41,    20,    32,    59,   -56,    51,
           90,   -46,   -45,   -41,    30,    46,   -22,   -41,   112,    13,    77,    43,
           41,   -67,    22,    78,    33,    39,   -21,    63,    69,    21,   -51,    12,
           59,   -92,    27,   -87,    88,   -52,   -76,    62,    46,    13,   -19,    28,
           17,   -74,    91,   110,    15,   -30,   -43,    -7,   -11,    28,    94,   -17,
           91,  -127,    29,   -13,   103,   -38,    62,   -40,    51,   -86,     1,    72,
           38,    24,   -53,     2,   -13,   103,    13,    62,   -35,   -61,   -90,    44,
           37,   -28,    20,   -77,   -90,   -30,   -10,   -75,    -6,     7,    49,   -80,
          -17,   -24,   127,     3,   -21,     6,  -108,   -18,    96,     3,   122,    75,
           54,   -26,    83,    57,    14,    14,    36,    39,   -10,   -52,    51,    35,
         -104,    -7,    16,   -89,     0,   -60,    12,    41,    25,   -35,    13,    35,
           53,   -19,   -33,    20,   -15,   -71,    83,   -63,   -79,    63,   -61,     7,
          -16,    48,    47,    18,    17,    92,    93,   -33,   -23,   -38,     4,   -54,
           27,    58,    -1,   -52,   -77,   -20,    -8,    -8,     3,     6,    89,    30,
           10,    83,   -58,    64,   -57,    31,   -86,   102,   101,    86,    89,   103,
           30,   -48,   -12,    68,    52,    38,     2,   105,   -11,   -67,   -50,   -50,
            2,   113,   -38,    -3,    52,    77,    66,    52,    40,    88,   -63,   -29,
           68,   113,   -72,    56,   -40,    28,   -68,   -81,    69,     2,    78,    70,
           44,    53,   -43,    45,    80,   -33,     1,    13,   -88,   -30,    20,   121,
           66,   -87,    36,   -95,    15,    10,     4,    82,   -49,    21,    16,   -38,
          104,     8,   -49,    66,    36,   -98,   -88,   -13,   -74,   -37,    63,    68,
          -58,    18,    67,     7,   121,    29,   -82,    51,    29,   -82,    28,   -55,
           90,   -55,   127,    26,    14,    60,   105,   -81,   -46,    64,  -106,   -95,
           92,    23,    31,  -108,  -123,    57,    62,   -60,   -11,    28,    88,    72,
           17,   -29,    36,   117,    14,     3,     1,   -21,   -69,   127,    66,    94,
          111,    12,   -71,    -4,   -60,   -18,   -44,   -82,   109,    -2,    27,    29,
          101,   -29,   -61,    28,   -57,    21,    60,    39,    26,    43,    36,    47,
           92,   -77,     5,   -81,   116,     2,  -119,    36,   -33,    71,   -27,    75,
          114,     1,  -111,   -31,   -63,    74,   -58,   -97,  -111,    45,    24,    14,
          109,    24,    -8,   -24,    37,    -6,   -20,   -28,    62,   -54,    58,    61,
           72,     3,   121,   -35,    36,    -4,   -51,   -50,    26,   -15,   -21,    77,
          -11,   106,    15,    22,   -91,    79,   -79,   -70,   -21,   -88,    90,   -43,
           -2,    89,    -5,  -114,   -53,    68,   -19,    16,    88,    82,    13,   -79,
          -30,   -66,    75,   -56,   127,   -66,    29,    -3,   -34,   -87,   113,   -64,
          -14,    56,    84,   -87,    85,     9,   -67,    41,     5,    79,    34,   -61,
         -110,   -41,    83,    57,   -45,     7,    90,   -53,    -2,   -16,   -95,   -96,
           23,   -11,    32,    19,   -32,   -13,    59,    15,   -47,   -67,    67,    68,
          -37,    -3,    42,   -48,    43,    -1,   -69,     8,   -23,    -5,   -38,    34,
           -9,   -21,   -66,   -77,   -41,    26,    66,   -25,   -28,    24,    92,    -8,
           19,    61,   -15,   -48,    34,   115,    36,   -11,    94,   -25,   -74,    31,
           57,   -13,   -16,     2,    38,   -82,     4,    86,     2,    30,   -36,    10,
           34,   -64,   -42,    71,   -62,    32,   102,    37,   -55,    17,   -34,     1,
            7,   -22,     2,    60,    11,    27,    54,    72,    -3,  -127,   -65,     7,
          -41,     4,   -18,   -47,   -42,   -29,   -42,    46,    92,    23,   -28,     1,
          -90,   -41,   -26,    32,   -68,    -7,     6,   -23,    64,    27,    45,    80,
           24,   -48,   -20,   -29,    24,    -1,    90,  -115,   -44,   -53,     6,    42,
           44,    15,   -19,   -42,    27,    49,   -24,    75,    -7,    67,    44,    42,
           35,   -22,    -8,    50,   -14,   -14,     6,   -64,   -46,   -25,    11,    10,
           94,    41,    70,    -2,    11,    36,   -66,    30,   -54,    77,    73,    68,
           10,    77,    57,    25,    82,   -39,     7,    59,   -35,    44,   -55,   -41,
          -96,     1,    52,   -73,   -31,   -13,   -60,   127,    14,   -80,    23,    43,
          -18,    86,    14,    44,   -78,   -84,   -31,   -29,    61,    -5,   -33,   -45,
            4,    79,    75,    58,   -81,    48,    -9,    29,    75,   -52,    23,   -43,
            2,    34,    56,    57,   -32,   104,    67,   -37,    -3,    -8,    65,     9,
           15,   -11,    14,   -56,   -46,   -53,     5,    76,   -25,    74,    26,     5,
          -17,    39,    -3,   -12,    48,     5,    10,   -12,    55,   -82,   -53,   -43,
          -57,    80,   -82,    46,   113,    39,    30,    -5,   -37,    -7,    98,    -3,
          -21,    38,    64,    67,     6,    69,    97,  -127,    19,    54,   -63,   -17,
           14,   -23,   -94,   -19,    15,   -54,    42,    42,   -20,     5,   -16,    67,
          -30,    14,    75,    10,   -34,    69,   -42,   -75,    71,    46,    55,   -86,
          -73,    23,    29,   -83,   108,    77,   -42,    70,     8,   -22,   -30,   -94,
          106,   110,     8,   -81,    61,    12,    38,   -60,    63,   -44,    37,    71,
          -72,    65,    51,   -39,    69,  -106,    63,   -54,   -36,    14,    50,   -77,
           18,   -36,   -51,     3,   -69,    99,    64,     4,    17,   -54,   -75,     6,
          -19,    66,   -11,   -12,   -18,    21,  -117,   -11,   -13,    -9,    48,    -5,
           22,     5,   101,   -70,    23,    11,   -58,   -35,   -34,    48,   -97,   -27,
          -45,    70,   -11,    77,    61,    61,     9,   -67,    56,    52,   -63,   -30,
           41,    17,   -19,     5,    81,   -20,    56,   -71,   -13,    83,    11,    21,
           35,    28,   -34,   -77,    -2,    30,    76,    -1,    60,    -3,    48,   -40,
          -77,    60,   -34,   -25,   -80,    10,    69,   -12,   -19,     7,   -24,    63,
            6,    34,   -62,   106,   -23,    48,   -57,    18,   -14,    19,    22,   127,
          -75,   -43,   -41,    93,    17,   -71,   -74,    41,   -54,   -42,   110,   -31,
          -59,  -103,   -33,   -43,   -25,   -12,    81,   -98,    52,   -83,    -4,    93,
          -65,   -26,     6,   -99,    68,   -47,    50,   -15,   -20,  -107,    91,    83,
           23,    39,    27,    22,   -56,    64,     8,  -107,    81,     2,    30,  -123,
           26,    22,   -30,   127,   119,   120,    74,   -68,    74,   -28,    -9,   104,
          -26,    12,    -7,   -49,   111,    24,   115,    42,    -4,    30,   -11,   -72,
           33,   -62,   -39,    90,   -17,    11,   -11,    90,   -90,   -62,   -89,   -42,
         -113,    18,   -65,   124,   -29,   -27,   -61,   112,   -14,   -97,    21,   -43,
           11,    40,    22,   -47,   -74,   -62,    99,   -13,   -63,   -12,     6,    11,
           11,    -4,   -12,    38,  -101,   118,     4,    22,   -11,   -22,   -57,    12,
           -4,    47,   -75,     5,    -1,    49,    54,    -7,    41,   -18,   -64,    32,
           74,   -35,    85,    28,     6,   -27,   -26,   -52,   -44,    81,  -104,    58,
           44,    23,   102,   -37,    76,   103,    19,   -68,    38,    35,    38,   -14,
          -68,   -11,     6,   -72,   -74,   -25,     8,   -44,   -27,   -73,   -37,    11,
          -63,   -89,   -19,    22,   -24,  -107,    88,   102,   -25,    48,   -59,   -37,
           29,   -38,    67,    96,    37,    -4,    59,    14,    -8,    75,    -2,   127,
          -23,    -9,   -68,    -9,   117,    90,   -16,    37,     8,    -3,    49,    25,
           -1,     6,   -97,    57,    -9,    21,    11,    35,    13,     1,    14,   -37,
         -102,    28,     7,   103,   -47,   -25,   -13,   -36,     9,    19,     1,   122,
           60,    14,    79,   -47,   -62,   -51,    80,   -97,  -103,   -45,   -61,    -6,
          -57,    56,    73,    91,    -9,   -14,   101,  -127,   -42,    74,   -68,   -51,
          -67,  -101,   -16,   -23,    -2,   -39,    22,   -16,    58,    42,    30,    -9,
          -63,   -47,     7,   -64,   -58,    38,    35,    45,    -2,   -48,    88,    21,
          -74,    40,    66,   -26,   104,    -6,    19,   -16,     6,   -67,   -47,    59,
          -66,    73,   -10,    -6,     7,    99,   -34,   -55,   -67,   -96,   -26,    83,
           31,    15,    89,    45,   -72,    44,   -87,    95,    30,    74,    76,    20,
           58,    19,    25,   -11,   -60,     5,   -55,    71,   -64,    66,    52,  -118,
          -69,   -12,    15,    28,    62,   104,   -55,    85,     8,   -25,   -71,    87,
           76,    26,   -17,   -48,    75,  -106,   -55,    18,   107,   -66,    88,    14,
           56,   -15,   -47,    20,   -54,    38,   104,   -78,   111,    32,    53,    65,
          -68,   -34,   -21,   -26,    30,    89,    11,  -100,   -71,   -28,    65,    67,
          -27,   -10,   -61,    17,   -79,   -31,   -29,    62,    66,   -12,   122,    50,
            6,    48,   -69,    26,     1,  -127,  -109,    35,   -15,    22,    27,    72,
         -105,    98,   -51,  -100,    64,    96,   -12,    71,    26,    33,    13,  -121,
          -77,   -32,    52,   -30,    98,    68,    36,   -74,    49,  -112,    20,   -43,
           29,    59,   -46,    53,    72,   -43,   -81,   -65,     4,    65,    82,   -50,
           17,    58,    55,   -18,    60,   120,    43,   -31,   -54,     3,    21,   -50,
           91,    60,    65,   -69,   -19,    -1,   -46,    59,   -36,   -20,    45,    39,
           38,    98,   -72,   -62,    28,    89,    24,    23,     5,   -10,   -17,    52,
            4,   -36,    39,   -30,    87,   127,    34,    82,   -80,    77,    54,    20,
          -43,    87,    46,    36,    54,   -11,    29,   -12,    12,    48,   -27,   -83,
          -98,   127,     1,    -3,  -106,    71,   -66,   -60,    48,    90,   112,    38,
           48,    10,    93,   -37,   119,    -1,   -11,    44,   -24,   -14,    -7,     1,
         -111,     6,   -67,    48,    33,   -43,   -81,   -20,   -79,    53,   -58,   -10,
           62,    15,   -11,   -71,   -45,   -89,    38,   -59,   -42,    33,    11,   -82,
          -23,   -46,    90,    50,   -71,    -8,    20,   100,    16,   -56,    67,    38,
          -42,    14,    70,   -83,     2,   -36,   -26,    23,    18,    87,    -8,    56,
           47,    11,    78,   -88,   -30,    58,   105,     6,   -38,    56,    68,    56,
          -31,    21,    63,    22,    17,    26,   -49,    57,   118,    42,    78,   -71,
          -95,   -55,   -72,   114,   -49,    67,    58,    30,    35,   -64,  -126,   -23,
          -59,   -18,   -14,   -47,     9,   102,    13,   -22,   122,   -87,    83,    42,
           90,   -58,   -14,   118,    44,    99,    -7,   -64,   -21,     0,   -11,    25,
          -51,     8,    89,   -18,    -6,    -4,    48,    59,   123,    11,    -8,   -43,
           59,   -33,     2,    34,    63,   -24,   -78,    32,   -35,    -5,   -17,   121,
          -55,     0,     1,    60,   -12,   -69,    49,    69,     9,  -112,     7,   -34,
           57,   -24,   -18,    -6,    31,    29,    44,   -79,   -28,    65,  -114,     6,
           75,   -16,     3,    36,   -37,   -15,    95,   -19,    14,   127,    17,   103,
           14,    64,   -32,    53,   -42,    -6,   -38,    45,  -111,    80,    81,   -14,
           53,   -14,   -13,   -16,   -20,    61,    15,   116,    27,    47,   -18,   -87,
           45,    74,    25,    88,    21,    45,    -6,   110,   -16,   -12,    30,   -20,
          -28,    64,    13,     8,    21,     3,   -95,    89,   127,    -6,    91,    99,
           37,    46,   -74,   -37,    -9,   -55,    27,    16,     3,   -12,    59,   120,
          -54,   -45,   -29,    83,   -76,    46,    57,   -13,   -91,  -117,    63,    20,
           32,  -118,   -21,   -41,   -22,    23,  -108,    95,   -64,    16,     6,    11,
           63,   -33,  -106,    84,    -6,   -40,   -45,    10,    71,   113,   -20,     7,
           -7,   -42,    82,    26,   -10,   -43,    79,   -80,    69,    76,   -60,   -55,
           44,    88,    81,    67,  -127,   -80,   -47,   -83,   -33,    23,    -1,    -9,
          -27,   122,     2,    32,   -18,    39,    80,   -37,    26,    86,   123,   -53,
            7,   -98,    40,     5,    12,   -25,    32,    56,    61,   -75,   -23,   -60,
          -28,    78,    -8,    47,    18,   -23,   -69,    71,  -101,    48,   -18,   -23,
           58,    23,    74,   -52,    16,    24,   -50,   -47,    19,    50,     2,    20,
           -2,    31,    -2,   -94,    44,   -84,    29,    63,   -59,   -13,   113,   -67,
           45,   -41,   -56,   -84,    13,   -31,    12,  -111,    44,    -4,    32,  -115,
           -7,    83,    76,   -12,    15,   -25,   -85,    -5,    75,   101,    33,    77,
          109,    99,    86,    89,    -9,   -18,   -25,   -12,   -23,    69,   113,     1,
          -74,    78,    33,   -50,    -2,   100,   -81,    67,    24,     6,     7,    -3,
           97,    31,   -66,   -37,    25,   -97,   -51,    49,    -9,   -63,    87,    -8,
          -17,    50,    77,   108,   -25,   -36,    14,    98,    22,    -6,    82,    30,
          -77,   -56,    90,    94,   -29,    94,   -81,   -68,   -60,    33,    40,    64,
            4,    69,   -16,     4,   -95,   -55,   -54,    23,   127,   -32,    62,    15,
           76,    93,   -42,    55,    81,   -51,   -41,   -21,   115,    48,   -49,    56,
            3,   -40,    33,   121,    17,   -43,    87,   -37,    45,   -30,   103,   -12,
          119,    52,     8,    97,     9,   -17,    20,   -88,    66,   -30,   -26,   123,
           -3,   -11,   -62,   102,    46,    22,    97,    26,    24,    -8,    -2,    56,
           10,    27,   -31,   -91,    48,    10,   -12,   -96,   -34,    31,    36,   -48,
          -73,    -4,    61,   -12,  -115,   121,   -58,    57,   -47,   118,    49,    52,
          110,   -45,     2,   -60,    17,     3,    39,   -48,   -38,    52,    55,    90,
           -8,    96,   100,    -6,    57,   -45,    62,   -62,   -15,   127,   -45,   117,
          -18,    38,    40,    89,    31,   120,   -41,    65,   -34,  -117,   106,    95,
          -44,   -59,    70,  -107,    75,   -52,    78,    59,    42,  -104,    11,     0,
          -99,   -93,    98,   -58,     5,    46,    27,    21,   -38,   -29,     6,    30,
          -61,     7,   -17,    -5,   -94,    49,    -3,   -44,    89,   121,   127,  -112,
          -26,   -21,   -46,    65,   -30,   108,   -20,    69,    24,    43,   -77,    35,
           44,   -18,    80,   -99,   102,   -23,    80,   -51,    -3,   -14,   -11,  -103,
          -31,    76,    52,    47,   -47,     7,   -24,    20,   -48,   -29,   -16,     2,
          -59,    97,   -75,   -38,   -34,   -25,    12,   -21,   106,    -2,   -39,    37,
           50,  -102,    58,   -65,    18,    72,    32,    -5,     1,    59,    -7,   -60,
           77,    13,    95,    30,   -75,   -28,     8,   -11,   -43,    65,   -70,    99,
           54,    42,   -47,     5,   120,  -106,    48,   -56,   -39,    73,   113,   -27,
         -101,    -7,    74,   -68,    18,   -30,  -101,     5,   -77,   -97,   -52,   -53,
          -91,   -54,   -71,  -108,   -43,   -59,   -55,    53,   -22,    -2,   -86,    39,
           75,     0,   -30,   -17,   -92,   -87,    27,    19,    61,    10,   122,    83,
           53,    78,    46,    25,   127,   -53,   -74,    -5,    93,   -97,    26,    20,
          123,   -50,    59,   -15,   -48,   -63,     3,   -35,    20,   -71,    29,   -61,
           58,    85,    31,   -28,   -85,    55,    35,   -36,    67,   -33,    31,   -79,
          -54,   114,    43,   -33,    81,    75,   -35,    -8,   -78,    54,    61,     7,
          -46,    62,    10,    33,   -17,     0,   -95,  -114,    77,    92,   -53,   -34,
           25,    31,   -70,    13,    -6,    76,   -13,   -44,    49,    85,    52,    33,
           17,   104,   -28,     6,   127,   -34,   -39,   -10,   -21,    62,    22,    90,
           86,     4,    -6,   -16,    -8,    73,    25,   -80,   -19,   108,    56,    49,
           15,    58,    21,   -22,     4,     1,   -26,   -24,   -20,   -70,    56,    99,
            1,    60,   -22,   -46,    10,    86,    16,    45,   -93,     4,   -49,    59,
           41,   -50,   -83,     3,  -124,   -87,   -29,   105,    83,    16,    99,    51,
          -77,    -4,    38,    90,   118,   -43,   -48,   -35,    -6,    45,    60,    26,
           74,    60,    70,   109,   -40,    14,     1,   -86,    19,    98,   -48,    21,
          -16,    78,    58,   -89,     0,   -21,    77,   -13,    12,    38,    71,    -6,
           53,   -25,   -25,    93,     6,   -62,   -56,    10,   -13,     9,   -37,   -21,
           56,   127,   -28,   -35,    53,   100,   -88,   -42,   -61,   114,   -11,   -76,
          112,    24,   101,     1,    52,    89,    48,   -71,    -8,    -3,    55,    12,
          -51,   108,     6,    35,   -16,   -36,   -30,     8,    45,    32,    21,    -2,
           12,   -30,   -37,    61,   -39,    20,    -8,   -14,    22,    -3,    55,    36,
          -16,    -1,    -8,    61,    29,    30,    28,   -71,     7,    70,    39,    98,
           99,   -25,     3,    92,    66,   -36,    32,    76,    20,    59,    48,   -15,
          -97,    33,     9,   -51,    -4,    42,    92,   -41,    -6,   -66,   -50,   -27,
          -29,   -67,    24,    33,   -36,  -104,    -2,    34,     2,   -48,   -65,    34,
          -28,    75,    72,    35,   -46,   -81,   -16,    49,    14,  -104,    -5,    84,
          -16,    38,   108,    20,    29,   -56,   -90,    25,    98,    60,   127,    43,
           -1,   -56,    48,   -82,   -57,   -32,    35,    13,    55,     2,    94,    16,
           65,    54,   107,   -41,    23,    82,    30,   -56,    28,  -102,   -31,   -42,
           42,   125,    77,  -124,    14,     3,   -31,    60,    12,   -75,    75,    45,
          -84,   -56,   107,   -12,    31,   110,    90,    76,   -53,    23,    87,   -90,
          -92,    31,    26,   -56,    72,    28,   -90,   105,    76,    36,    88,  -127,
          -49,   103,    21,   124,    16,    36,   -31,    61,    88,   100,    26,    26,
           14,    62,   101,    39,    62,    46,    96,    94,    14,   -57,   -13,    77,
            8,    72,   -54,    12,    80,     2,   115,   103,     2,     3,  -103,   110,
           93,    17,   -95,     2,    66,    66,   -36,    93,   112,   -30,    68,   -96,
          115,   -54,    59,   -54,   -76,   -82,   -36,    68,    -9,    80,    27,   -24,
          123,   -64,    19,    46,   -33,   100,    66,   -41,   -63,    34,    57,    52,
           80,    -3,   -14,    96,   -76,    90,   -29,    54,    65,   -22,   -35,    27,
          121,    64,    -7,    81,   -61,    -4,   105,    63,   -26,    -8,   -29,    76,
           63,    51,    47,   -70,    41,    76,   -10,   -32,    66,    30,    64,    51,
          -76,    30,   -28,    45,    23,    17,     5,   -30,   -10,   -19,   -28,    -6,
          -43,   -48,   -33,    46,    12,    60,   -29,   -84,   -26,    23,    57,   -43,
          -37,    54,    55,    34,    85,   -37,    -7,    14,   -13,   127,   -54,    31,
          -74,    38,   -74,    10,    37,    79,    64,     1,   -42,   -35,   -41,   107,
           18,   -97,   -91,    17,    68,   -92,    70,    25,    29,    21,    -8,   109,
           14,    23,   -65,    76,   -51,   -68,    46,    40,     7,    67,    58,    82,
           56,   -39,   -10,   -22,    -2,    34,    21,    55,   -29,   -59,    11,    87,
          -39,    12,    21,   -55,   -22,   -91,  -114,    70,     8,   -19,    22,    60,
            6,   -36,    16,    52,   -85,   113,     8,   -28,   -63,    83,    -6,   -22,
           70,    31,    -4,   -49,    -7,   -18,    46,   -58,    16,   -35,   127,    70,
           -8,    -2,   -35,   -42,   -64,    49,    70,  -101,    48,   -20,   -53,   -77,
           88,    12,   -48,    -2,   -27,    23,   -46,   -72,    83,   -11,    64,   -12,
          -40,   -19,   -82,   -38,     7,   -31,     0,    55,   -47,   -18,    44,    40,
           28,    10,    16,    16,     0,   -76,    76,   -93,    58,    -8,    91,   -11,
           46,    61,   -70,  -104,    -5,   -90,    70,    -7,    14,   -44,    66,   -10,
           10,   -82,    94,    28,    76,   -78,   -37,    41,    -8,   -29,  -114,   -83,
          -33,    56,     5,    21,    17,    54,   -62,   127,   -73,    83,    59,   -26,
          120,     9,     1,  -112,    96,    22,    90,   -89,    92,    42,   111,    97,
          100,    91,   -13,    -9,    22,    66,    23,   -70,   -16,    61,     1,    21,
          -32,   -40,    61,    43,     9,    24,    89,   -11,    47,   -69,    -6,   -95,
           72,    -9,   -62,     0,    -3,   -41,   -50,    24,   -56,   -39,     6,   -33,
          -18,    33,    35,   -69,    53,    95,    44,     8,   -24,   -52,    -6,   -89,
          -19,   127,   -11,    29,    97,   -89,     1,    89,   -24,   -45,   -37,   -25,
           84,   116,    46,    34,   -19,   -53,   111,   -80,   -33,    59,    97,    -8,
          -51,     9,    -6,    -9,   -84,   -22,    91,   -62,    37,    10,    10,   -29,
          -59,    84,   -87,    10,   -64,    89,    27,   -91,   -84,     9,    48,    33,
           -2,     5,   -86,    53,  -112,    39,   -83,    91,   -59,    74,    58,    19,
          -69,    26,  -104,    72,    71,   -50,   -58,    52,   -24,   -34,    61,    41,
          -51,    45,    79,   -81,   -49,     5,    50,    -1,    78,    85,    69,    63,
          -76,    26,   -56,   -91,    83,    20,    60,   102,   -42,    28,   127,    29,
          -46,    62,     0,    30,     6,   -21,    15,   -56,   -41,     3,    34,   -12,
          -99,   -55,    74,    76,  -110,     4,   -12,    13,   -50,   -52,   -37,  -107,
          -92,   -24,    89,   -32,    65,   -71,    75,   102,    16,     7,   -17,   -51,
          -24,     4,    75,     6,    51,   -76,   -68,    85,    44,    58,   -71,   -34,
           92,   -12,   -19,   -30,    66,   -16,    41,    89,    42,    45,   -25,   -51,
          -34,    60,    86,     1,    28,    97,   -37,    -5,    12,   -35,     1,   -19,
          -73,   102,    32,   -32,  -121,    38,   -49,    40,   127,    25,    35,    55,
          -66,    75,   -97,   -23,    43,   -60,   -59,    60,   109,   105,   -12,    69,
           14,   -20,    33,   -54,    27,   -10,   -47,    23,    -7,   -39,    43,    67,
           89,   -80,    40,   -65,    11,   -43,    92,   -39,   -64,   -92,   -79,     2,
           96,    58,    88,   109,  -100,  -108,   -18,    65,   -24,    14,   -13,   110,
          -81,    60,    21,    70,    36,   -53,   -59,    64,    20,    -9,   118,   -71,
           99,    39,   124,   -53,    31,    79,    -5,   -81,    52,    13,    23,    63,
          -26,    58,    84,   -95,   -40,   -49,   -26,   -64,   118,   -64,    -2,    52
    };
    constexpr bool kfc26_HasBias = true;
    constexpr int32_t kfc26_Biases[64] = {
         1641,  1916,  2045,  2627,  1229,  1687,  1638,  -312,   956,  1706,   907,  2386,
         1984,  1692,  3200,  1908,  1296,  2670,  2783,  2152,  -209,  2524,  1708,   578,
          287,  1577,  -371,  1205,  1616,  2081,  2163,  2260,  1955,  1278,  2248,  1002,
         1695,   240,   845,   557,  1917,  2148,  2203, -1509,  1994,  1246,  2203,  1223,
         2919,  2452,  2355,   464,  2135,  1187,  2158,  2149,   570,  2168,  1525,  1725,
          816,  1632,   353,  1470
    };

    // HardSwish hardswish27 (reads fc26)
    constexpr float   khardswish27_InputScale      = 0.06618832051753998f;
    constexpr int32_t khardswish27_InputZeroPoint  = -41;
    constexpr float   khardswish27_OutputScale     = 0.045002371072769165f;
    constexpr int32_t khardswish27_OutputZeroPoint = -120;

    // Dense fc28 (reads hardswish27)
    constexpr float   kfc28_InputScale      = 0.045002371072769165f;
    constexpr int32_t kfc28_InputZeroPoint  = -120;
    constexpr float   kfc28_OutputScale     = 0.22028644382953644f;
    constexpr int32_t kfc28_OutputZeroPoint = -41;
    constexpr std::size_t kfc28_NumInputs = 64;
    constexpr std::size_t kfc28_NumOutputs = 10;
    constexpr bool kfc28_PerChannel = true;
    constexpr float kfc28_WeightScales[10] = { 0.003500406863167882f, 0.0032343571074306965f, 0.0037651192396879196f, 0.003437014762312174f, 0.00358379352837801f, 0.0031474088318645954f, 0.0036040570121258497f, 0.003740135580301285f, 0.003973195794969797f, 0.003334797453135252f };
    constexpr int32_t kfc28_Multipliers[10] = {
        1572519260, 1452999335, 1691438382, 1544041056, 1609979801, 1413938779,
        1619082949, 1680214748, 1784914484, 1498121055
    };
    constexpr int32_t kfc28_Shifts[10] = {
           10,    10,    10,    10,    10,    10,    10,    10,    10,    10
    };
    constexpr int8_t kfc28_Weights[640] = {
           64,    40,  -120,   -65,    67,    82,   -94,   118,    52,    81,   -87,   -64,
            8,    80,   -80,   105,   -73,   -42,    88,   123,   -41,   -36,    23,    20,
          -40,    51,   -35,    26,   107,     6,  -127,   -86,    -4,   -21,    94,    22,
         -108,     7,  -121,    28,   -54,     6,   123,    92,   -91,   -60,   -31,    72,
          -63,   -54,  -110,    60,  -105,  -127,  -110,  -104,    -2,   -75,   115,   -31,
         -124,   -29,    39,    47,    74,  -122,   -47,   -46,    70,  -104,    46,    54,
           82,    21,    13,    42,    -4,    43,   -98,   -74,   -55,   -46,   -99,    21,
           28,   -19,    87,    47,     9,    22,   108,     2,   -53,    66,    67,   -30,
           50,    -5,    81,   -23,   105,    -2,    95,     3,   -76,   -75,   -90,    85,
          -39,    73,   127,    11,   -48,     3,    73,    -9,   -30,    95,   -78,   -65,
          117,    60,  -125,    26,    97,    73,   102,    98,  -127,     8,   -21,   100,
           64,   -32,   -81,    16,    18,   -32,  -102,   -17,    50,   115,   105,   -47,
            1,    36,    80,   -43,   -44,   103,   -72,   -60,    24,   -54,    41,    95,
           13,   -57,    14,   -69,   -33,   109,  -112,   -67,    57,   -38,    56,   -86,
           45,   -35,   103,    12,    43,    21,    94,   -87,   -45,    16,    53,    -6,
          -42,   -67,  -103,   -40,    63,   -68,   -17,   -49,   -89,    82,    26,    59,
           12,   -36,   -66,   -53,   -91,    62,   -40,   -94,    28,    54,  -112,   120,
         -116,   -71,    -1,    18,   -15,   105,   106,  -100,   -45,   -19,    36,   -20,
           54,    52,   -45,    81,   -88,    13,   -80,   -78,    44,    14,  -102,   -92,
          -47,   109,    94,    20,   -51,   -64,   -51,   -72,   101,   -92,   -65,   -19,
          127,   -78,    79,  -111,   -15,    -7,   -43,  -108,   -14,    52,    64,    55,
          -15,    43,   -94,   -76,    72,    59,   -15,    57,    56,   -18,   -49,  -104,
           95,  -103,    91,  -113,    20,   -84,    98,    66,    -6,   -65,    27,    93,
          -71,   -28,   -58,    76,    67,   -70,    -1,   -99,   -49,    83,    35,    48,
          -22,   -40,    23,   -48,    28,   -46,    35,   102,   -66,    13,   -95,    34,
           -5,    82,  -127,     9,  -102,    90,  -124,   -39,    66,   -35,    12,    44,
            3,    27,     9,   -19,    72,   -83,     8,   -85,    -1,  -115,  -110,    79,
          -39,    88,    77,    77,   -50,    88,    94,   -58,   -66,  -119,   -75,    33,
          117,   -13,   -62,   -36,   108,   -33,    -8,  -111,   -80,  -114,   -88,  -109,
          -63,   -80,   -82,    14,  -127,   102,   -14,   -19,   -64,   -77,    88,    56,
          112,    -3,   -46,    84,    63,   100,    46,   -91,    32,   -87,    70,    12,
          -43,   -60,   125,    61,   -94,    12,    52,  -122,    -6,    93,   -47,   -66,
          -47,    10,    14,    13,   -35,    14,   -22,   123,   -23,   -17,   -78,   -72,
          -52,    91,   -79,    12,    42,     5,  -105,   -24,   -29,   -23,   -99,   102,
           64,   -59,   -27,   115,   -98,   -54,   -91,    84,    77,    89,   -13,    64,
          -60,    64,    22,    51,   -95,    -6,   -62,    39,   -99,   -69,    42,   -22,
         -105,    16,   -15,   106,  -103,   -68,    -6,    78,    48,  -124,    46,   127,
          122,   -20,   -93,   -90,    86,   -40,    41,    67,  -123,    47,  -116,    62,
          -97,   -41,   -29,    77,   116,    14,   -30,  -110,   -52,  -101,    19,  -106,
           17,    51,    -8,   -75,   -94,    62,    -3,   -96,    97,    74,   -59,  -103,
           38,    67,   -41,   -96,    43,   -72,   -29,   -69,   -23,   111,     6,     3,
           25,  -127,   -76,   -17,   -69,     8,    62,  -104,    98,    -6,   -52,     3,
           34,    72,   -69,    -3,   -73,   -78,    66,     0,   -49,    -5,    16,   -81,
          -43,   -63,   -30,   -84,   -12,    -3,   -80,   -14,   -23,    14,    41,    25,
           27,    84,    10,    78,   -45,   -77,    93,   -69,   -91,    70,   -32,  -127,
           12,    71,    38,    18,    55,   -26,   105,    52,   -50,   -67,    48,     6,
          -71,   -32,   -64,   -29,    20,   -61,    50,    -9,    13,    37,    90,   -21,
          -81,    46,   103,    42,    72,   -87,   -13,    80,     1,   -70,   -68,    80,
          101,  -127,    98,   -40,     7,   -37,   114,   -31,    -3,    37,   -38,    86,
           54,  -117,    83,    87,  -109,    19,  -101,   -77,  -101,    26,   -35,    21,
         -101,   -78,   -91,    15,   -68,    39,    88,    91,    65,  -121,    26,   -54,
           66,   -38,  -115,  -100,     5,    85,   113,   -64,   -20,    59,    28,    93,
           53,   -18,   -61,  -110,    26,   -85,    39,   -77,  -106,    72,   -30,   -23,
          -71,     7,   -51,   -52
    };
    constexpr bool kfc28_HasBias = true;
    constexpr int32_t kfc28_Biases[10] = {
         -353,  -532,   103,    22,    24,  -140,  -239,    15,   321,   343
    };

    // Softmax softmax29 (reads fc28)
    constexpr float   ksoftmax29_InputScale      = 0.22028644382953644f;
    constexpr int32_t ksoftmax29_InputZeroPoint  = -41;
    constexpr float   ksoftmax29_OutputScale     = 0.00390625f;
    constexpr int32_t ksoftmax29_OutputZeroPoint = -128;
} // namespace mnv3
