"""
Copyright (c) 2026 Dan McLeran

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

TensorFlow Lite (.tflite) importer: an int8 (or 16x8) model, as TensorFlow's
TFLiteConverter writes it with full-integer quantization, becomes the same
layer records the ONNX importer produces, so tinymind_model_codegen writes its
weights.hpp and model.hpp (constexpr layers, a static arena plan and
forward()).

The generated model computes what TensorFlow Lite for Microcontrollers
computes, bit for bit, when TFLM is built with double rounding (README.md,
"Rounding"): every constant is derived the way TFLM's kernels derive it
(requantizer multipliers from the float scales in double, the fused activation
clamps, MEAN's 1/area multiplier, the fixed-point LOGISTIC and TANH evaluated
into 256-entry tables), and the tests compare the generated program with TFLM's
own interpreter on every op below.

Reading the model needs only numpy (tflite_flatbuffer.py decodes the
flatbuffer); TensorFlow is needed only to produce models and to run the tests.

Supported operators (int8 activations, int8 weights with zero point 0, int32
biases, batch 1):

    CONV_2D             -> QConv2D / QConv2DPerChannel (SAME or VALID padding,
                           strides, fused NONE / RELU / RELU6 / RELU_N1_TO_1)
    DEPTHWISE_CONV_2D   -> QDepthwiseConv2D (depth multiplier 1); with a depth
                           multiplier over one input channel, QConv2D
    CONV_2D / DEPTHWISE_CONV_2D with dilation, groups (a filter depth that
      divides the input's) or a depth multiplier above 1, and the
      SPACE_TO_BATCH_ND -> CONV_2D -> BATCH_TO_SPACE_ND the converter writes
      for a Keras dilated convolution
                        -> QConv2DGeneral, TensorFlow Lite's results
    FULLY_CONNECTED     -> QDense, or QConv2DPerChannel 1x1 for per-channel
                           weights; the input is flattened in NHWC order, as
                           TFLite flattens it, so no column permutation
    ADD                 -> QAdd, or QAddBroadcast for a constant or broadcast
                           operand (a scalar or a [1, 1, 1, C] channel vector)
    MUL                 -> QMulBroadcast: element-wise, by a constant scalar,
                           or by a [1, 1, 1, C] channel vector
    SUB                 -> QSubBroadcast: element-wise, minus a constant scalar
                           or channel vector, or a [1, 1, 1, C] vector minus a
                           map (operands swapped, Reversed)
    MAXIMUM / MINIMUM   -> QMinMaxBroadcast, every operand on the output's grid
    LEAKY_RELU          -> a 256-entry table of TFLM's results
    DEQUANTIZE -> ELU -> QUANTIZE (the converter keeps ELU in float)
                        -> one 256-entry table of TFLM's results
    PRELU               -> QPRelu, a slope per channel, per element or one
    PAD / PADV2         -> QPad2D over H, W and the channels
    RESIZE_NEAREST_NEIGHBOR -> QResizeNearest2D with TFLite's float32 index
                           tables, computed on the host
    RESIZE_BILINEAR     -> QResizeBilinear2D, TFLite's integer kernel
    SPLIT / SPLIT_V     -> one QSlice per output
    TRANSPOSE           -> QTranspose, up to five dimensions once size-1
                           dimensions are dropped and dimensions that stay
                           together are merged (at most four remain)
    BATCH_MATMUL        -> QBatchMatMul: two activations, or an activation
                           and a constant right operand; adj_x / adj_y, and a
                           batch of one broadcast
    UNIDIRECTIONAL_SEQUENCE_LSTM -> QLSTMSequence, TFLM's integer LSTM:
                           int16 gates (Q3.12) and cell state (a power-of-two
                           scale), TFLM's int16 sigmoid and tanh, an optional
                           cell clip; no peephole, projection, layer norm or
                           CIFG, a batch of one sequence
    SVDF                -> QSVDF, TFLM's integer kernel: int8 or int16 time
                           weights and state, one frame per call, the state
                           kept by the caller between calls (ModelState);
                           TFLM's int8 kernel applies no fused activation
    STRIDED_SLICE / SLICE along one axis, strides of 1, on one grid
                        -> QSlice (a Keras LSTM without return_sequences
                           reads its last step this way)
    REDUCE_MAX          -> QReduceMax over a contiguous run of axes
    ARG_MAX             -> QArgMax over one axis of at most 128 values, as the
                           model's output (int8 indices on scale 1, zero point 0)
    CONCATENATION       -> one QConcatSlice per input, along the channels
    TRANSPOSE_CONV      -> QConvTranspose2D (TFLM's padding; the output shape
                           a constant or Keras' run-time shape computation)
    HARD_SWISH          -> a 256-entry table of TFLM's fixed-point results
    GELU                -> a 256-entry table, built as TensorFlow Lite's int8
                           GELU kernel builds it (TFLM has no GELU kernel),
                           exact or with the tanh approximation
    MAX_POOL_2D         -> QMaxPool2D, SAME padding included (padded taps
                           are no taps)
    AVERAGE_POOL_2D     -> QAvgPool2D / QGlobalAvgPool2D; with SAME padding
                           each window divides by its own tap count, as TFLM
    MEAN over H and W   -> TFLM's integer mean (a window sum and one
                           requantizer), what Keras' GlobalAveragePooling2D
                           converts to
    SOFTMAX             -> QSoftmaxFixedPoint1D (the model's output only; over
                           the last axis, one row per position of the others)
    LOGISTIC / TANH     -> 256-entry tables holding TFLM's fixed-point results
    RELU                -> qrelu, when input and output share a grid
    RESHAPE / SQUEEZE / EXPAND_DIMS -> no layer; the output aliases the input
    QUANTIZE / DEQUANTIZE at the model's input / output
                        -> dropped: a float model boundary becomes the int8
                           tensor behind it, and model.hpp's kModelInputScale /
                           kModelInputZeroPoint say how to quantize the input
    SHAPE / STRIDED_SLICE / PACK feeding a RESHAPE's shape operand
                        -> ignored (Keras' Flatten computes its shape at run
                           time; the reshape is a no-op on a batch of one)
    TFLM_DECODE (TFLite Micro's compression tool, LUT method)
                        -> decoded on the host. A Conv, DepthwiseConv or
                           FULLY_CONNECTED whose weights came from a lookup
                           table runs palettized (qpalette.hpp) with the same
                           index width, so the model keeps TFLM's compressed
                           size and decodes each weight as it reads it. The
                           Huffman and pruning methods are refused, and so is
                           a table layout TFLM's kernel would read otherwise
                           than the metadata gives it (one table on a
                           per-channel tensor, or tables along another axis
                           than the quantized dimension).

A 16x8 model (EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8:
int16 activations with zero point 0, int8 weights, int64 or int32 biases)
becomes records with activation_bits 16, which the code generator runs on
int16 activations with the model's own grids: CONV_2D, DEPTHWISE_CONV_2D
(depth multiplier 1, int64 biases: TFLM reads an int32 one as int64),
FULLY_CONNECTED, ADD (same shapes), MAX_POOL_2D, AVERAGE_POOL_2D, MEAN,
SOFTMAX (TFLM's float-built tables), LOGISTIC and TANH (TFLM's int16 kernels,
qSigmoidInt16 / qTanhInt16), RELU and the reshapes. Its other operators are
refused.

Anything else raises ValueError naming the operator: a model mixing int8 and
int16 activations, uint8 tensors, other broadcasts than a scalar or a channel
vector, a softmax that is not the model's output, ops on more than one
subgraph, and every operator not listed.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "import_onnx"))

import tflite_flatbuffer as fb  # noqa: E402
import tinymind_import_onnx as ti  # noqa: E402
import tinymind_model_codegen as cg  # noqa: E402

GENERATOR = "tinymind_import_tflite"

TFLM_DECODE = "TFLM_DECODE"
DECODE_TYPE_LUT = 0
DECODE_TYPE_NAMES = {0: "LUT", 1: "Huffman", 2: "pruning"}
DECODE_DCM_BYTES = 16          # the Decode Common Metadata ahead of the value tables
LUT_PER_TENSOR_AXIS = 0xF

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


# ----------------------------------------------------------------------------
# TFLite (TFLM) integer arithmetic, mirrored exactly.
# ----------------------------------------------------------------------------


def tflite_round(x: float) -> int:
    """TfLiteRound / std::round: ties away from zero."""
    return ti.lround(x)


def quantize_multiplier_tflite(real: float) -> tuple[int, int]:
    """TFLM QuantizeMultiplier: real = q * 2^(shift - 31), shift > 0 = left.
    Returns (q, shift) with TFLite's sign convention."""
    if real == 0.0:
        return 0, 0
    frac, shift = math.frexp(real)
    q = tflite_round(frac * float(1 << 31))
    if q == (1 << 31):
        q //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    if shift > 30:
        return INT32_MAX, 30
    return int(q), int(shift)


def _wrap32(x: int) -> int:
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def _srdhm(a: int, b: int) -> int:
    """SaturatingRoundingDoublingHighMul (int32)."""
    if a == b == INT32_MIN:
        return INT32_MAX
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else 1 - (1 << 30)
    v = ab + nudge
    q = abs(v) >> 31
    return q if v >= 0 else -q


def _rdbpot(x: int, exponent: int) -> int:
    """RoundingDivideByPOT (int32)."""
    if exponent == 0:
        return x
    mask = (1 << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> exponent) + (1 if remainder > threshold else 0)


def _srmbpot(x: int, exponent: int) -> int:
    """SaturatingRoundingMultiplyByPOT<exponent> (int32)."""
    if exponent == 0:
        return x
    if exponent < 0:
        return _rdbpot(x, -exponent)
    threshold = (1 << (31 - exponent)) - 1
    if x > threshold:
        return INT32_MAX
    if x < -threshold:
        return INT32_MIN
    return _wrap32(x << exponent)


def multiply_by_quantized_multiplier(x: int, multiplier: int, shift: int, single: bool = False) -> int:
    """TFLM MultiplyByQuantizedMultiplier (int32 x, TFLite shift sign). single:
    as a TFLM built with TFLITE_SINGLE_ROUNDING=1 computes it, one rounding
    (ties up) for the multiply and the right shift together."""
    left = shift if shift > 0 else 0
    right = -shift if shift < 0 else 0
    if single and right > 0:
        return (x * multiplier + (1 << (30 + right))) >> (31 + right)
    return _rdbpot(_srdhm(_wrap32(x * (1 << left)), multiplier), right)


# gemmlowp-style fixed point (tensorflow/lite/micro/kernels/internal/
# fixedpoint.h) on raw int32 values; a value with I integer bits has 31 - I
# fractional bits. Products of an I-bit and a J-bit value have I + J bits.

def _fp_mul(a: int, b: int) -> int:
    return _srdhm(a, b)


def _fp_one(integer_bits: int) -> int:
    return INT32_MAX if integer_bits == 0 else 1 << (31 - integer_bits)


def _rounding_half_sum(a: int, b: int) -> int:
    s = a + b
    sign = 1 if s >= 0 else -1
    v = s + sign
    q = abs(v) // 2
    return q if v >= 0 else -q


def _exp_on_interval_between_negative_one_quarter_and_0_excl(a: int) -> int:
    constant_term = 1895147668        # exp(-1/8), 0 integer bits
    constant_1_over_3 = 715827883
    x = _wrap32(a + (1 << 28))        # a + 1/8
    x2 = _fp_mul(x, x)
    x3 = _fp_mul(x2, x)
    x4 = _fp_mul(x2, x2)
    x4_over_4 = _srmbpot(x4, -2)
    poly = _srmbpot(_wrap32(_fp_mul(_wrap32(x4_over_4 + x3), constant_1_over_3) + x2), -1)
    return _wrap32(constant_term + _fp_mul(constant_term, _wrap32(x + poly)))


_EXP_BARREL = ((-2, 1672461947), (-1, 1302514674), (0, 790015084), (1, 290630308),
               (2, 39332535), (3, 720401), (4, 242))


def _exp_on_negative_values(a: int, integer_bits: int) -> int:
    """exp(a) for a <= 0 with `integer_bits` integer bits; result 0 bits."""
    frac_bits = 31 - integer_bits
    one_quarter = 1 << (frac_bits - 2)
    mask = one_quarter - 1
    a_mod = _wrap32((a & mask) - one_quarter)
    result = _exp_on_interval_between_negative_one_quarter_and_0_excl(
        _srmbpot(a_mod, integer_bits))   # Rescale<0>
    remainder = _wrap32(a_mod - a)
    for exponent, multiplier in _EXP_BARREL:
        if integer_bits > exponent:
            shift = frac_bits + exponent
            if remainder & (1 << shift):
                result = _fp_mul(result, multiplier)
    if integer_bits > 5:
        if a < -(1 << (36 - integer_bits)):
            result = 0
    if a == 0:
        result = INT32_MAX
    return result


def _newton_reciprocal_loop(half_denominator: int) -> int:
    """The three Newton-Raphson steps shared by one_over_one_plus_x and
    one_minus_x_over_one_plus_x; returns x with 2 integer bits."""
    c48_17 = 1515870810
    c_neg32_17 = -1010580540
    x = _wrap32(c48_17 + _fp_mul(half_denominator, c_neg32_17))
    one_f2 = _fp_one(2)
    for _ in range(3):
        half_denominator_times_x = _fp_mul(half_denominator, x)
        one_minus = _wrap32(one_f2 - half_denominator_times_x)
        x = _wrap32(x + _srmbpot(_fp_mul(x, one_minus), 2))   # Rescale<2> from 4 bits
    return x


def _one_over_one_plus_x_for_x_in_0_1(a: int) -> int:
    x = _newton_reciprocal_loop(_rounding_half_sum(a, INT32_MAX))
    return _srmbpot(x, 1)                 # Rescale<0>(ExactMulByPot<-1>(x)): 1 bit -> 0


def _one_minus_x_over_one_plus_x_for_x_in_0_1(a: int) -> int:
    x = _newton_reciprocal_loop(_rounding_half_sum(a, INT32_MAX))
    return _srmbpot(_wrap32(x - _fp_one(2)), 2)


def fixed_point_logistic(a: int, integer_bits: int) -> int:
    """logistic(a) for a raw value with `integer_bits` integer bits; raw
    result with 0 integer bits."""
    if a == 0:
        return 1 << 30
    abs_input = a if a > 0 else _wrap32(-a)
    positive = _one_over_one_plus_x_for_x_in_0_1(_exp_on_negative_values(_wrap32(-abs_input), integer_bits))
    return positive if a > 0 else _wrap32(INT32_MAX - positive)


def fixed_point_tanh(a: int, integer_bits: int) -> int:
    """tanh(a), raw in and out as fixed_point_logistic."""
    if a == 0:
        return 0
    n = a if a < 0 else _wrap32(-a)
    # neg_tanh_on_negative_values: ExactMulByPot<1> keeps the raw value and
    # adds one integer bit.
    t = _one_minus_x_over_one_plus_x_for_x_in_0_1(_exp_on_negative_values(n, integer_bits + 1))
    return _wrap32(-t) if a < 0 else t


def _input_params_q4(input_scale: float) -> tuple[int, int, int]:
    """TFLM's int8 LOGISTIC / TANH input parameters: (multiplier, left
    shift, input range radius) for 4 integer bits."""
    real = float(np.float32(input_scale)) * float(1 << (31 - 4))
    frac, left = math.frexp(real)
    multiplier = tflite_round(frac * float(1 << 31))
    max_rescaled = 1.0 * ((1 << 4) - 1) * float(1 << (31 - 4)) / float(1 << left) if left >= 0 \
        else 1.0 * ((1 << 4) - 1) * float(1 << (31 - 4)) * float(1 << -left)
    return multiplier, left, int(math.floor(max_rescaled))


def logistic_lut(input_scale: float, input_zero_point: int) -> list:
    """TFLM's int8 LOGISTIC (output scale 1/256, zero point -128) for every
    int8 input; entry k is the output for input k - 128."""
    multiplier, left, radius = _input_params_q4(input_scale)
    lut = []
    for q in range(-128, 128):
        x = q - input_zero_point
        if x <= -radius:
            lut.append(-128)
        elif x >= radius:
            lut.append(127)
        else:
            q4 = multiply_by_quantized_multiplier(x, multiplier, left)
            out = _rdbpot(fixed_point_logistic(q4, 4), 31 - 8) - 128
            lut.append(max(-128, min(127, out)))
    return lut


def tanh_lut(input_scale: float, input_zero_point: int) -> list:
    """TFLM's int8 TANH (output scale 1/128, zero point 0), as logistic_lut."""
    multiplier, left, radius = _input_params_q4(input_scale)
    lut = []
    for q in range(-128, 128):
        x = q - input_zero_point
        if x <= -radius:
            lut.append(-128)
        elif x >= radius:
            lut.append(127)
        else:
            q4 = multiply_by_quantized_multiplier(x, multiplier, left)
            out = _rdbpot(fixed_point_tanh(q4, 4), 31 - 7)
            lut.append(max(-128, min(127, out)))
    return lut


def _i16(x: int) -> int:
    return ((x + 32768) & 0xFFFF) - 32768


def _trunc_div(a: int, b: int) -> int:
    """C integer division: truncation toward zero."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _srdhm16(a: int, b: int) -> int:
    """SaturatingRoundingDoublingHighMul (int16)."""
    if a == b == -32768:
        return 32767
    ab = a * b
    nudge = (1 << 14) if ab >= 0 else 1 - (1 << 14)
    return _i16(_trunc_div(ab + nudge, 1 << 15))


def _sdhm16(a: int, b: int) -> int:
    """TFLM's SaturatingDoublingHighMul (int16): truncating, like SQDMULH."""
    if a == b == -32768:
        return 32767
    return _i16(_trunc_div(a * b, 1 << 15))


def _sls16(value: int, amount: int) -> int:
    """TFLM's SaturatingLeftShift (int16)."""
    return max(-32768, min(32767, value * (1 << amount)))


def _downscale_int16(multiplier: int) -> int:
    """TFLM's DownScaleInt32ToInt16Multiplier."""
    if multiplier >= INT32_MAX - (1 << 15):
        return 32767
    return (multiplier + (1 << 15)) >> 16


def hard_swish_lut(input_scale: float, input_zero_point: int, output_scale: float, output_zero_point: int) -> list:
    """TFLM's int8 HARD_SWISH (reference_ops::HardSwish with the parameters
    HardSwishPrepare computes) for every int8 input; entry k is the output
    for input k - 128. The op is element-wise on one int8 value, so the
    table is the op."""
    f = np.float32
    hires_input_scale = f(f(1.0 / 128.0) * f(input_scale))
    reluish_scale = f(3.0 / 32768.0)
    out_mult, out_exp = quantize_multiplier_tflite(float(hires_input_scale) / float(f(output_scale)))
    out_m16 = _downscale_int16(out_mult)
    if out_exp > 0:
        raise ValueError("HARD_SWISH: the output scale is below the input's 1/128 (TFLM refuses it too)")
    rel_mult, rel_exp = quantize_multiplier_tflite(float(hires_input_scale) / float(reluish_scale))
    rel_m16 = _downscale_int16(rel_mult)
    lut = []
    for q in range(-128, 128):
        hires = _i16((q - input_zero_point) * (1 << 7))
        preshift = _srdhm16(hires, out_m16)
        reluish = hires
        if rel_exp > 0:
            reluish = _sls16(reluish, rel_exp - 1)
        reluish = _srdhm16(reluish, rel_m16)
        if rel_exp > 0:
            reluish = _sls16(reluish, 1)
        if rel_exp < 0:
            reluish = _i16(_rdbpot(reluish, -rel_exp))
        reluish = (reluish + (1 << 15)) >> 1
        out = _sdhm16(reluish, preshift)
        out = _i16(_rdbpot(out, -out_exp)) + output_zero_point
        lut.append(max(-128, min(127, out)))
    return lut


def leaky_relu_lut(input_scale: float, input_zero_point: int, output_scale: float, output_zero_point: int,
                   alpha: float, single: bool = False) -> list:
    """TFLM's int8 LEAKY_RELU (reference_ops::QuantizeLeakyRelu with the
    parameters LeakyReluPrepare computes) for every int8 input; entry k is the
    output for input k - 128. The multipliers' ratios are taken in double
    from the float32 scales and alpha, as TFLM has done since tflite-micro
    #3274 (2026-10-13; it took them in float32 before). single: for a TFLM
    that rounds its rescaling once."""
    f = np.float32
    s_in, s_out, a = float(f(input_scale)), float(f(output_scale)), float(f(alpha))
    return leaky_relu_table(input_zero_point, output_zero_point, quantize_multiplier_tflite(s_in * a / s_out),
                            quantize_multiplier_tflite(s_in / s_out), single)


def leaky_relu_table(input_zero_point: int, output_zero_point: int, alpha_multiplier: tuple,
                     identity_multiplier: tuple, single: bool = False) -> list:
    """QuantizeLeakyRelu for every int8 input, given the alpha and identity
    (multiplier, shift) pairs: a negative alpha's multiplier is made positive
    and the product negated, as the kernel does."""
    alpha_mult, alpha_shift = alpha_multiplier
    negative = alpha_mult < 0
    alpha_mult = -alpha_mult if negative else alpha_mult
    lut = []
    for q in range(-128, 128):
        x = q - input_zero_point
        if x >= 0:
            out = output_zero_point + multiply_by_quantized_multiplier(x, *identity_multiplier, single)
        else:
            v = multiply_by_quantized_multiplier(x, alpha_mult, alpha_shift, single)
            out = output_zero_point + (-v if negative else v)
        lut.append(max(-128, min(127, out)))
    return lut


def activation_range(act: int, scale: float, zero_point: int, label: str, bits: int = 8) -> tuple[int, int]:
    """TFLite CalculateActivationRangeQuantized for an int8 (or int16) output."""
    qmin, qmax = (-128, 127) if bits == 8 else (-32768, 32767)

    def q(v: float) -> int:
        return zero_point + tflite_round(v / float(np.float32(scale)))

    if act == fb.ACT_NONE:
        return qmin, qmax
    if act == fb.ACT_RELU:
        return max(qmin, q(0.0)), qmax
    if act == fb.ACT_RELU6:
        return max(qmin, q(0.0)), min(qmax, q(6.0))
    if act == fb.ACT_RELU_N1_TO_1:
        return max(qmin, q(-1.0)), min(qmax, q(1.0))
    raise ValueError(f"{label}: fused activation {fb.ACT_NAMES.get(act, act)} is not supported")


def relu_lut(input_scale: float, input_zero_point: int, output_scale: float, output_zero_point: int,
             single: bool = False, high: int = 127) -> list:
    """TFLM's int8 RELU onto another grid (ReluQuantized) for every int8
    input; entry k is the output for input k - 128. high: the largest output,
    TFLite's RELU6 limit for a RELU6. single: for a TFLM that rounds its
    rescaling once."""
    f = np.float32
    multiplier = quantize_multiplier_tflite(float(f(input_scale)) / float(f(output_scale)))

    def rescaled(q: int) -> int:
        return output_zero_point + multiply_by_quantized_multiplier(q - input_zero_point, *multiplier, single)
    return [max(-128, output_zero_point, min(high, rescaled(q))) for q in range(-128, 128)]


def checked_log2(x: float) -> tuple[bool, int]:
    """TFLite's CheckedLog2, in float32 as there: whether x is within 1e-3 of
    a power of two in the log domain, and that power's exponent."""
    f = np.float32
    x_log2 = f(np.log(f(x))) * f(f(1.0) / f(np.log(f(2.0))))
    rounded = tflite_round(float(x_log2))
    return abs(float(f(x_log2 - f(rounded)))) < float(f(1e-3)), int(rounded)


def sigmoid16_params(input_scale: float, max_pot_shift: int) -> tuple[int, int]:
    """TFLM's int16 LOGISTIC (max_pot_shift 0) / TANH (1) preparation, as
    qactivations.hpp's buildQSigmoidInt16Params / buildQTanhInt16Params
    compute it: (multiplier, right shift) for qSigmoidInt16 / qTanhInt16."""
    pot, log2 = checked_log2(input_scale)
    pot_shift = (15 - 3) + log2
    if pot and 0 <= pot_shift <= max_pot_shift:
        return 3 << pot_shift, 0
    m = float(np.float32(input_scale)) * 4096.0 * 3.0
    shift = 0
    while m <= 32767.0 / 2.0 and shift <= 30:
        shift += 1
        m *= 2.0
    return int(m), shift


def sigmoid16_reference(x: int, multiplier: int, shift: int, tanh: bool) -> int:
    """qSigmoidInt16 / qTanhInt16 (TFLM's int16 LOGISTIC / TANH) in Python."""
    v = (x * multiplier + ((1 << (shift - 1)) if shift > 0 else 0)) >> shift
    mag = abs(v)
    table = SIGMOID16_TABLE
    if not tanh:
        i = mag >> 9
        r = (0x7FFF << 10) if i >= 255 else (table[i] << 9) + (mag & 0x1FF) * (table[i + 1] - table[i])
        r = r + (1 << 9) if v >= 0 else (1 << 25) - r + (1 << 9) - 1
        return r >> 10
    i = mag >> 8
    r = (0xFFFF << 8) if i >= 255 else (table[i] << 8) + (mag & 0xFF) * (table[i + 1] - table[i])
    r = r - (1 << 23) + (1 << 7) if v >= 0 else -r + (1 << 23) + (1 << 7) - 1
    return r >> 8


def _sigmoid16_table() -> list:
    """qactivations.hpp's kQSigmoidInt16Table (buildQSigmoidInt16Table)."""
    def at(x):
        return 65536.0 / (1.0 + math.exp(-x))
    t = []
    for i in range(255):
        x = i / 24.0
        a, b, mid = at(x), at(x + 1.0 / 24.0), at(x + 1.0 / 48.0)
        t.append(min(65535, math.floor(a - ((a + b) / 2.0 - mid) / 2.0 + 0.5)))
    return t + [65535]


SIGMOID16_TABLE = _sigmoid16_table()


def mean_requantizer(input_scale: float, output_scale: float, count: int) -> tuple[int, int]:
    """TFLM's int8 MEAN: the input / output multiplier with 1 / count folded
    in (reference_ops::QuantizedMeanOrSum). Returns (multiplier, shift) in
    tinymind's sign (shift > 0 shifts right)."""
    multiplier, shift = quantize_multiplier_tflite(float(np.float32(input_scale)) / float(np.float32(output_scale)))
    k = count.bit_length() - 1
    k = min(k, 32)
    k = min(k, 31 + shift)
    multiplier = (multiplier << k) // count
    return int(multiplier), -(shift - k)


# ----------------------------------------------------------------------------
# Model -> layer records.
# ----------------------------------------------------------------------------

FIXED_BATCH = ("convert the model with a fixed batch size of 1 (README, \"A fixed batch size\"), which fixes "
               "every size")

_SHAPE_OPS = ("SHAPE", "STRIDED_SLICE", "PACK", "CONCATENATION")
_NAME_STEM = {"CONV_2D": "conv", "DEPTHWISE_CONV_2D": "dwconv", "FULLY_CONNECTED": "fc", "ADD": "add",
              "MAX_POOL_2D": "maxpool", "AVERAGE_POOL_2D": "avgpool", "MEAN": "mean", "SOFTMAX": "softmax",
              "LOGISTIC": "sigmoid", "TANH": "tanh", "RELU": "relu", "MUL": "mul", "CONCATENATION": "concat",
              "HARD_SWISH": "hardswish", "TRANSPOSE_CONV": "tconv", "GELU": "gelu",
              "CUSTOM:TFLite_Detection_PostProcess": "detection", "SUB": "sub", "MAXIMUM": "max",
              "MINIMUM": "min", "LEAKY_RELU": "leakyrelu", "ELU": "elu", "PRELU": "prelu", "PAD": "pad", "PADV2": "pad",
              "RESIZE_NEAREST_NEIGHBOR": "resize", "RESIZE_BILINEAR": "resize",
              "SPLIT": "split", "SPLIT_V": "split", "TRANSPOSE": "transpose", "BATCH_MATMUL": "matmul",
              "REDUCE_MAX": "reducemax", "ARG_MAX": "argmax", "STRIDED_SLICE": "slice", "SLICE": "slice",
              "UNIDIRECTIONAL_SEQUENCE_LSTM": "lstm", "SVDF": "svdf", "TILE": "tile", "RELU6": "relu"}


def _as_4d(shape: list, label: str, what: str) -> list:
    """A shape of rank 1 to 4 with leading 1s added up to rank 4."""
    if not 1 <= len(shape) <= 4:
        raise ValueError(f"{label}: {what} has rank {len(shape)}; ranks 1 to 4 are supported")
    return [1] * (4 - len(shape)) + list(shape)


def _same_pads(in_size: int, kernel: int, stride: int) -> tuple[int, int, int]:
    out = (in_size + stride - 1) // stride
    total = max((out - 1) * stride + kernel - in_size, 0)
    return total // 2, total - total // 2, out


DETECTION_POSTPROCESS = "TFLite_Detection_PostProcess"


def softmax_geometry(shape) -> dict:
    """A softmax record's rows (every position of the axes before the last)
    and, over a [1, H, W, C] map, its grid (Height, Width)."""
    geometry = {"Rows": int(np.prod(shape[:-1]))}
    if len(shape) == 4 and int(shape[0]) == 1:
        geometry.update(Height=int(shape[1]), Width=int(shape[2]))
    return geometry


def detection_record(op, name: str, label: str, T, heads: list, qparams, source):
    """The DetectionPostProcess record of a TFLite_Detection_PostProcess
    operator whose box encodings and class scores are the int8 tensors heads
    (behind the DEQUANTIZEs TFLite Micro needs). Refuses what TFLite Micro's
    kernel does not compute as QDetectionPostProcess does."""
    o = op.options
    box, cls = heads
    anchors = op.inputs[2]
    for key in ("max_detections", "max_classes_per_detection", "nms_score_threshold", "nms_iou_threshold",
                "num_classes", "y_scale", "x_scale", "h_scale", "w_scale"):
        if key not in o:
            raise ValueError(f"{label}: option {key!r} is missing")
    bshape, cshape = list(T[box].shape), list(T[cls].shape)
    if len(bshape) != 3 or bshape[0] != 1 or bshape[2] < 4:
        raise ValueError(f"{label}: box encodings {T[box].name!r} have shape {bshape}, not [1, anchors, >= 4]")
    n = bshape[1]
    num_classes = int(o["num_classes"])
    if len(cshape) != 3 or cshape[0] != 1 or cshape[1] != n or not 0 <= cshape[2] - num_classes <= 1:
        raise ValueError(f"{label}: class scores {T[cls].name!r} have shape {cshape}, not [1, {n}, "
                         f"{num_classes} or {num_classes + 1}]")
    if T[anchors].data is None or T[anchors].type != fb.FLOAT32 or list(T[anchors].shape) != [n, 4]:
        raise ValueError(f"{label}: anchors {T[anchors].name!r} are not a constant float32 [{n}, 4] tensor")
    max_det = int(o["max_detections"])
    regular = bool(o.get("use_regular_nms") or False)
    per_class = o.get("detections_per_class")
    per_class = 100 if per_class is None else int(per_class)
    if max_det < 1 or (regular and per_class < 1):
        raise ValueError(f"{label}: max_detections {max_det} / detections_per_class {per_class} must be positive")
    if not regular and int(o["max_classes_per_detection"]) != 1:
        raise ValueError(f"{label}: max_classes_per_detection {o['max_classes_per_detection']} is not supported; "
                         "TFLite Micro's fast form writes a second class per detection at the wrong output offset")
    if not 0.0 < np.float32(o["nms_iou_threshold"]) <= 1.0:
        raise ValueError(f"{label}: nms_iou_threshold {o['nms_iou_threshold']} is outside (0, 1]")
    if n > 65535:
        raise ValueError(f"{label}: {n} anchors; QDetectionPostProcess indexes at most 65535")
    for k, t in enumerate(op.outputs):
        want = [1, max_det, 4] if k == 0 else ([1, max_det] if k < 3 else [1])
        if T[t].type != fb.FLOAT32 or list(T[t].shape) != want:
            raise ValueError(f"{label}: output {T[t].name!r} is not float32 {want}")
    sb, zb = qparams(box, label)
    sc, zc = qparams(cls, label)
    rec = ti.OnnxQuantizedLayer(
        op_type="DetectionPostProcess", name=name, input_name=T[box].name, input_scale=sb, input_zp=zb,
        input_b_name=T[cls].name, input_b_scale=sc, input_b_zp=zc, output_scale=1.0, output_zp=0,
        output_name=T[op.outputs[0]].name, sources=[source(box, label), source(cls, label)],
        geometry={"NumBoxes": n, "BoxStride": bshape[2], "NumClassesWithBackground": cshape[2],
                  "NumClasses": num_classes, "MaxDetections": max_det, "RegularNms": regular,
                  "DetectionsPerClass": per_class, "ScoreThreshold": float(np.float32(o["nms_score_threshold"])),
                  "IouThreshold": float(np.float32(o["nms_iou_threshold"])),
                  "YScale": float(np.float32(o["y_scale"])), "XScale": float(np.float32(o["x_scale"])),
                  "HScale": float(np.float32(o["h_scale"])), "WScale": float(np.float32(o["w_scale"])),
                  "Anchors": np.asarray(T[anchors].data, np.float32).reshape(-1).tolist()})
    bad = cg.detection_invalid_anchor(rec)
    if bad is not None:
        raise ValueError(f"{label}: anchor {bad} can decode to an empty or non-finite box for some int8 encoding, "
                         "which makes TFLite Micro fail the operator; tinymind proves on the host that no box can")
    return rec


def decode_lut(encoded, ancillary, out, label: str):
    """Decode one TFLM_DECODE LUT output on the host, as TFLite Micro's
    DecodeStateLut does: a big-endian stream of bitwidth-wide indices (the
    first in the top bits of byte 0), one per element of the output in its
    own order, each looked up in the value table of its channel. The 16-byte
    Decode Common Metadata gives the decode type (byte 0), its version
    (byte 1), the LUT version (byte 4), the channel axis (byte 5 bits 7-4,
    15 for one table) and bitwidth (bits 2-0), and the table stride
    (byte 6); the tables follow it, in the output's element type. Returns
    the decoded array, the bitwidth and whether there is a table per
    channel."""
    anc = np.asarray(ancillary, dtype=np.uint8).reshape(-1)
    if anc.size < DECODE_DCM_BYTES:
        raise ValueError(f"{label}: ancillary data of {anc.size} bytes, shorter than its 16-byte header")
    kind = int(anc[0])
    if kind != DECODE_TYPE_LUT:
        what = DECODE_TYPE_NAMES.get(kind, f"custom type {kind}")
        raise ValueError(f"{label}: {what} decoding is not supported; only TFLite Micro's LUT compression")
    if int(anc[1]) != 1 or int(anc[4]) != 1:
        raise ValueError(f"{label}: LUT metadata version {int(anc[1])}/{int(anc[4])}; only version 1 is supported")
    axis, bits, stride = int(anc[5]) >> 4, int(anc[5]) & 0x07, int(anc[6])
    if not 1 <= bits <= 7 or stride < 1 or stride > (1 << bits):
        raise ValueError(f"{label}: LUT bitwidth {bits} with a table stride of {stride}")
    dtype = fb._NUMPY_TYPES.get(out.type)
    if dtype is None:
        raise ValueError(f"{label}: decodes to a {out.type_name} tensor")
    shape = [int(d) for d in out.shape]
    n = int(np.prod(shape)) if shape else 1
    stream = np.unpackbits(np.asarray(encoded, dtype=np.uint8).reshape(-1))
    if stream.size < n * bits:
        raise ValueError(f"{label}: {stream.size // 8} index bytes for {n} {bits}-bit indices")
    idx = stream[:n * bits].reshape(n, bits).astype(np.int64) @ (1 << np.arange(bits - 1, -1, -1))
    if axis != LUT_PER_TENSOR_AXIS and axis >= len(shape):
        raise ValueError(f"{label}: LUT channel axis {axis} of a rank-{len(shape)} tensor")
    # TFLite Micro's kernel does not read the axis field: it takes one table
    # per quantization scale, along the quantized dimension (the first or
    # the last). Where the two disagree TFLM decodes other weights than the
    # compressor encoded, so neither answer can be called the model's.
    scales = len(out.scales)
    if scales > 1:
        kernel_axis = len(shape) - 1 if out.quantized_dimension == len(shape) - 1 else 0
    else:
        kernel_axis = LUT_PER_TENSOR_AXIS
    if axis != kernel_axis:
        def where(a):
            return "one table" if a == LUT_PER_TENSOR_AXIS else f"a table per slice of axis {a}"
        raise ValueError(f"{label}: tensor {out.name!r} is compressed with {where(axis)}, but TFLite Micro's "
                         f"kernel decodes it with {where(kernel_axis)} (it follows the tensor's "
                         f"{scales} quantization scale{'s' if scales != 1 else ''}, not the metadata), so TFLM "
                         "runs other weights than were encoded; compress it along the quantized dimension")
    if axis == LUT_PER_TENSOR_AXIS:
        channel = np.zeros(n, dtype=np.int64)
    else:
        channel = np.unravel_index(np.arange(n), shape)[axis].astype(np.int64)
    tables = anc[DECODE_DCM_BYTES:].tobytes()
    width = np.dtype(dtype).itemsize
    count = len(tables) // width
    values = np.frombuffer(tables[:count * width], dtype=dtype)
    if (idx >= stride).any():
        raise ValueError(f"{label}: an index reaches past its {stride}-entry value table")
    pos = channel * stride + idx
    if pos.size and int(pos.max()) >= values.size:
        raise ValueError(f"{label}: the value tables hold {values.size} entries, fewer than the indices need")
    return values[pos].reshape(shape), bits, axis != LUT_PER_TENSOR_AXIS


def parse_tflite_model(model) -> list:
    """Parse a .tflite model (path, bytes or a decoded TfliteModel) into
    tinymind layer records (tinymind_import_onnx.OnnxQuantizedLayer)."""
    m = model if isinstance(model, fb.TfliteModel) else fb.read_tflite(model)
    if m.subgraph_count != 1:
        raise ValueError(f"the model has {m.subgraph_count} subgraphs; only single-subgraph models are supported")
    T = m.tensors
    ops = m.operators
    detection = [op for op in ops if op.op == "CUSTOM:" + DETECTION_POSTPROCESS]
    if len(detection) > 1:
        raise ValueError(f"the model has {len(detection)} {DETECTION_POSTPROCESS} operators; at most one is supported")
    detection = detection[0] if detection else None
    n_out = 4 if detection is not None else 1
    if len(m.inputs) != 1 or len(m.outputs) != n_out:
        raise ValueError(f"the model has {len(m.inputs)} inputs and {len(m.outputs)} outputs; "
                         "only one input and one output (four after a detection post-processing step) are "
                         "supported")
    free = [axis for axis, size in enumerate(T[m.inputs[0]].signature) if axis > 0 and size < 0]
    if free:
        raise ValueError(f"model input {T[m.inputs[0]].name!r}: axis {free[0]} has no fixed size; a tinymind model has "
                         "one size. Convert the model with a fixed input shape")
    if detection is not None and (ops[-1] is not detection or sorted(m.outputs) != sorted(detection.outputs)):
        raise ValueError(f"{DETECTION_POSTPROCESS} must be the last operator and write the model's four outputs")

    # TFLite Micro's compression tool replaces a constant by an encoded tensor
    # and its ancillary data, decoded at run time by a TFLM_DECODE operator.
    # Decoding on the host gives the constant back; the LUT index width is
    # kept so the weight layers can stay compressed (palettized).
    skip: set[int] = set()
    lut_bits: dict[int, tuple] = {}
    for op in ops:
        if op.op != "CUSTOM:" + TFLM_DECODE:
            continue
        label = f"operator {op.index} ({op.op})"
        if len(op.inputs) != 2 * len(op.outputs) or not op.outputs:
            raise ValueError(f"{label}: {len(op.inputs)} inputs for {len(op.outputs)} outputs; "
                             "expected an encoded tensor and its ancillary data per output")
        for k, t_out in enumerate(op.outputs):
            enc, anc = T[op.inputs[2 * k]], T[op.inputs[2 * k + 1]]
            if enc.data is None or anc.data is None:
                raise ValueError(f"{label}: decodes a tensor that is not a constant")
            decoded, bits, per_channel = decode_lut(enc.data, anc.data, T[t_out], label)
            T[t_out].data = decoded
            lut_bits[t_out] = (bits, per_channel)
        skip.add(op.index)

    consumers: dict[int, list] = {}
    for op in ops:
        if op.index in skip:
            continue
        for t in op.inputs:
            if t >= 0:
                consumers.setdefault(t, []).append(op)

    model_in, model_out = m.inputs[0], m.outputs[0]

    # A float boundary: QUANTIZE right after the input, DEQUANTIZE right
    # before the output. The int8 tensor behind each one is the boundary.
    if T[model_in].type == fb.FLOAT32:
        users = consumers.get(model_in, [])
        if len(users) != 1 or users[0].op != "QUANTIZE" or T[users[0].outputs[0]].type not in (fb.INT8, fb.INT16):
            raise ValueError("the model's input is float and is not quantized to int8 (or int16) by a single "
                             "QUANTIZE")
        skip.add(users[0].index)
        model_in = users[0].outputs[0]
    if detection is not None:
        # TFLite Micro's kernel takes float heads: an int8 model dequantizes
        # them just before it. The int8 tensors behind the DEQUANTIZEs are
        # what the post-processing step reads.
        model_out = None
        det_heads = []
        for t in detection.inputs[:2]:
            producer = [op for op in ops if t in op.outputs]
            if len(producer) != 1 or producer[0].op != "DEQUANTIZE" or len(consumers.get(t, [])) != 1:
                raise ValueError(f"{DETECTION_POSTPROCESS}: input {T[t].name!r} is not the float output of a "
                                 "DEQUANTIZE that only it reads")
            skip.add(producer[0].index)
            det_heads.append(producer[0].inputs[0])
    elif T[model_out].type == fb.FLOAT32:
        producer = [op for op in ops if model_out in op.outputs]
        if len(producer) != 1 or producer[0].op != "DEQUANTIZE":
            raise ValueError("the model's output is float and is not produced by a DEQUANTIZE")
        skip.add(producer[0].index)
        model_out = producer[0].inputs[0]

    # Run-time shape computations (Keras' Flatten): int32 tensors derived
    # from SHAPE that feed only a RESHAPE's shape operand.
    shape_tensors: set[int] = set()
    for op in ops:
        if op.index in skip:
            continue
        if op.op == "SHAPE" or (op.op in _SHAPE_OPS and all(
                t < 0 or t in shape_tensors or T[t].data is not None for t in op.inputs)
                and all(T[t].type == fb.INT32 for t in op.outputs)):
            if op.op == "SHAPE" or any(t in shape_tensors for t in op.inputs):
                shape_tensors.update(op.outputs)
                skip.add(op.index)

    # Dilated convolutions: TFLiteConverter writes a Keras dilated Conv2D or
    # DepthwiseConv2D as SPACE_TO_BATCH_ND -> CONV_2D / DEPTHWISE_CONV_2D ->
    # BATCH_TO_SPACE_ND (the block shape is the dilation). SPACE_TO_BATCH_ND
    # pads with the zero point, so the three are one dilated convolution whose
    # padding taps contribute nothing, which QConv2DGeneral computes.
    dilated: dict[int, dict] = {}
    for op in ops:
        if op.op != "SPACE_TO_BATCH_ND" or op.index in skip:
            continue
        users = consumers.get(op.outputs[0], [])
        if len(users) != 1 or users[0].op not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            continue
        conv = users[0]
        after = consumers.get(conv.outputs[0], [])
        if len(after) != 1 or after[0].op != "BATCH_TO_SPACE_ND":
            continue
        b2s = after[0]
        consts = [T[op.inputs[1]].data, T[op.inputs[2]].data, T[b2s.inputs[1]].data, T[b2s.inputs[2]].data]
        if any(c is None for c in consts):
            continue
        block, pads, block_b, crops = (np.asarray(c).astype(np.int64) for c in consts)
        if block.size != 2 or list(block.reshape(-1)) != list(block_b.reshape(-1)):
            continue
        dilated[conv.index] = {"x": op.inputs[0], "y": b2s.outputs[0], "block": [int(v) for v in block.reshape(-1)],
                               "pads": pads.reshape(2, 2), "crops": crops.reshape(2, 2)}
        skip.update({op.index, b2s.index})

    # ELU: TFLiteConverter has no quantized form of it and writes DEQUANTIZE ->
    # ELU -> QUANTIZE, which a table over the int8 input computes exactly.
    # A DEQUANTIZE that another operator reads as well stays, and is refused
    # below like any other inside the graph.
    float_elu: dict[int, tuple] = {}   # ELU operator -> its int8 input and output tensors
    for op in ops:
        if op.op != "DEQUANTIZE" or op.index in skip:
            continue
        users = consumers.get(op.outputs[0], [])
        after = [consumers.get(u.outputs[0], []) for u in users]
        if (not users or op.outputs[0] in m.outputs or any(u.op != "ELU" or u.outputs[0] in m.outputs for u in users)
                or any(len(a) != 1 or a[0].op != "QUANTIZE" for a in after)):
            continue
        skip.add(op.index)
        for elu, a in zip(users, after):
            float_elu[elu.index] = (op.inputs[0], a[0].outputs[0])
            skip.add(a[0].index)

    layers: list = []
    origin: dict[int, int] = {model_in: -1}   # tensor -> producing record (-1: model input)

    # A 16x8 model (TFLite's EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8):
    # every activation int16 with zero point 0, int8 weights, int64 (or
    # int32) biases.
    wide = T[model_in].type == fb.INT16
    bits = 16 if wide else 8
    act_type = fb.INT16 if wide else fb.INT8
    full_range = (-32768, 32767) if wide else (-128, 127)

    def qparams(t: int, label: str) -> tuple[float, int]:
        tensor = T[t]
        if tensor.type != act_type:
            if tensor.type in (fb.INT8, fb.INT16):
                raise ValueError(f"{label}: tensor {tensor.name!r} is {tensor.type_name} in a model whose input "
                                 f"is {fb.TENSOR_TYPE_NAMES[act_type]}; mixed activation types are not supported")
            raise ValueError(f"{label}: tensor {tensor.name!r} is {tensor.type_name}; only int8 activations, or "
                             "int16 ones with int8 weights (16x8), are supported (convert with full-integer "
                             "quantization)")
        if len(tensor.scales) != 1 or len(tensor.zero_points) != 1:
            raise ValueError(f"{label}: tensor {tensor.name!r} needs one scale and zero point, "
                             f"has {len(tensor.scales)}")
        if wide and int(tensor.zero_points[0]) != 0:
            raise ValueError(f"{label}: int16 tensor {tensor.name!r} has zero point {tensor.zero_points[0]}; "
                             "a 16x8 model's are 0")
        return float(tensor.scales[0]), int(tensor.zero_points[0])

    def refuse_wide(label: str, what: str) -> None:
        if wide:
            raise ValueError(f"{label}: {what} is not supported in a 16x8 model (int16 activations)")

    def source(t: int, label: str) -> int:
        if t not in origin:
            if T[t].data is not None:
                raise ValueError(f"{label}: a constant activation operand ({T[t].name!r}) is not supported")
            raise ValueError(f"{label}: reads tensor {T[t].name!r}, which no supported layer produced")
        return origin[t]

    def nhwc(t: int, label: str) -> tuple[int, int, int]:
        shape = T[t].shape
        if len(shape) != 4 or shape[0] != 1:
            raise ValueError(f"{label}: expected a [1, H, W, C] tensor, {T[t].name!r} has shape {shape}")
        return shape[1], shape[2], shape[3]

    def weights(t: int, label: str):
        tensor = T[t]
        if tensor.data is None:
            raise ValueError(f"{label}: weights {tensor.name!r} are not a constant")
        if tensor.type != fb.INT8:
            raise ValueError(f"{label}: weights {tensor.name!r} are {tensor.type_name}, not int8")
        if any(z != 0 for z in tensor.zero_points):
            raise ValueError(f"{label}: weights {tensor.name!r} have a nonzero zero point; tinymind weights "
                             "are symmetric")
        if not tensor.scales:
            raise ValueError(f"{label}: weights {tensor.name!r} are not quantized")
        return tensor.data, [float(s) for s in tensor.scales], tensor.quantized_dimension

    def bias(op, label: str, count: int):
        if len(op.inputs) < 3 or op.inputs[2] < 0:
            return None
        tensor = T[op.inputs[2]]
        if wide and tensor.data is not None and tensor.type == fb.INT64:
            # 16x8: TFLite's default int64 bias; an int32 one (the
            # converter's int32 bias option) makes TFLM accumulate in int32.
            b = tensor.data.reshape(-1).astype(np.int64)
        elif tensor.data is None or tensor.type != fb.INT32:
            raise ValueError(f"{label}: bias {tensor.name!r} is not an int32 constant"
                             + (" or an int64 one" if wide else ""))
        else:
            b = tensor.data.reshape(-1).astype(np.int32)
        if b.size != count:
            raise ValueError(f"{label}: bias has {b.size} values for {count} outputs")
        return b

    def requantizers(in_scale: float, w_scales: list, out_scale: float) -> tuple[list, list]:
        mults, shifts = [], []
        for s in w_scales:
            q, sh = quantize_multiplier_tflite(in_scale * s / out_scale)
            mults.append(q)
            shifts.append(-sh)
        return mults, shifts

    def broadcast_pair(op, label: str, a: int, b: int, y: int) -> tuple:
        """The operands of a two-input element-wise op as (a, b, reversed,
        len(a), len(b)), the broadcast operand b. TFLM broadcasts by shape; a
        kernel pairing a[i] with b[i % len(b)] computes the same for a
        scalar and for a vector along the last (channel) axis. reversed: the
        operands were swapped to put the broadcast one, or of two of one size
        the constant, second."""
        na, nb, ny = (int(np.prod(T[t].shape)) for t in (a, b, y))
        reversed_ = False
        if na < nb or (na == nb and T[a].data is not None):
            a, b, na, nb, reversed_ = b, a, nb, na, True
        if T[a].data is not None:
            raise ValueError(f"{label}: {op.op} of " + ("two constants" if T[b].data is not None else
                             "a constant with more values than the activation") + " is not supported")
        sa_shape, sb_shape = list(T[a].shape), list(T[b].shape)
        if na != ny:
            raise ValueError(f"{label}: an output of {ny} values from {na} and {nb}")
        trailing = [d for d in sb_shape if d != 1]
        if nb != na and not (nb == 1 or (len(trailing) == 1 and sa_shape and sa_shape[-1] == nb
                                          and sb_shape[-1] == nb)):
            raise ValueError(f"{label}: broadcasting {sa_shape} and {sb_shape} is supported for a scalar or "
                             "a vector along the last axis only")
        if nb == na and [d for d in sa_shape if d != 1] != [d for d in sb_shape if d != 1]:
            raise ValueError(f"{label}: operands of shapes {sa_shape} and {sb_shape} are not supported")
        return a, b, reversed_, na, nb

    def add_record(op, rec) -> None:
        if wide:
            rec.activation_bits = 16
        if (rec.op_type in ("Conv", "DepthwiseConv", "Dense") and len(op.inputs) > 1
                and op.inputs[1] in lut_bits):
            rec.weight_lut_bits, rec.weight_lut_per_channel = lut_bits[op.inputs[1]]
        origin[op.outputs[0]] = len(layers)
        layers.append(rec)

    for op in ops:
        if op.index in skip:
            continue
        name = f"{_NAME_STEM.get(op.op, op.op.lower())}{op.index}"
        label = f"operator {op.index} ({op.op})"
        o = op.options

        # A size that is known only when the model runs is written as 1, and
        # as -1 in the signature. Every layer after it would be too small.
        for t in op.outputs if op is not detection else []:
            if t >= 0 and any(size < 0 for size in T[t].signature[1:]):
                raise ValueError(f"{label}: the size of its output {T[t].name!r} is not fixed in the model "
                                 f"({T[t].signature}): {FIXED_BATCH}")

        if op.op in ("RESHAPE", "SQUEEZE", "EXPAND_DIMS"):
            src = op.inputs[0]
            if src not in origin:
                raise ValueError(f"{label}: reshapes a tensor no supported layer produced")
            if T[op.outputs[0]].type != T[src].type:
                raise ValueError(f"{label}: changes the tensor type")
            n_in, n_out = (int(np.prod(T[t].shape)) for t in (src, op.outputs[0]))
            if n_in != n_out:
                raise ValueError(f"{label}: reshapes {n_in} values, {T[src].shape}, to {n_out}, {T[op.outputs[0]].shape}: "
                                 f"the model does not hold the size it gets when it runs. {FIXED_BATCH}")
            if len(op.inputs) > 1 and op.inputs[1] >= 0:
                st = op.inputs[1]
                if st not in shape_tensors and T[st].data is None:
                    raise ValueError(f"{label}: its shape operand is computed by an unsupported op")
            in_q, out_q = qparams(src, label), qparams(op.outputs[0], label)
            if in_q != out_q:
                raise ValueError(f"{label}: requantizes ({in_q} -> {out_q})")
            origin[op.outputs[0]] = origin[src]
            continue

        if op.op in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            x, wt, y = op.inputs[0], op.inputs[1], op.outputs[0]
            depthwise = op.op == "DEPTHWISE_CONV_2D"
            dh, dw = o["dilation_h_factor"], o["dilation_w_factor"]
            folded = dilated.get(op.index)
            if folded is not None:
                # SPACE_TO_BATCH_ND -> this -> BATCH_TO_SPACE_ND: a stride-1
                # VALID convolution over the blocked input is a dilated one
                # over the original, padded as SPACE_TO_BATCH_ND padded it.
                if (dh, dw) != (1, 1) or (o["stride_h"], o["stride_w"]) != (1, 1) or o["padding"] != fb.PADDING_VALID:
                    raise ValueError(f"{label}: a SPACE_TO_BATCH_ND around a strided, padded or dilated "
                                     "convolution is not supported")
                s_blocked, z_blocked = qparams(x, label)
                x, y = folded["x"], folded["y"]
                dh, dw = folded["block"]
            s_in, z_in = qparams(x, label)
            if folded is not None and (np.float32(s_blocked) != np.float32(s_in) or z_blocked != z_in):
                raise ValueError(f"{label}: SPACE_TO_BATCH_ND changes the grid")
            s_out, z_out = qparams(y, label)
            h, w, c = nhwc(x, label)
            oh_t, ow_t, f = nhwc(y, label)
            wq, ws, qdim = weights(wt, label, )
            groups = 1
            multiplier = False
            if depthwise:
                if wq.shape[0] != 1 or wq.shape[3] % c != 0:
                    raise ValueError(f"{label}: depthwise weights {list(wq.shape)} for {c} input channels")
                kh, kw = wq.shape[1], wq.shape[2]
                if len(ws) > 1 and qdim != 3:
                    raise ValueError(f"{label}: per-channel scales on axis {qdim}, expected 3")
                n_out = wq.shape[3]
                if n_out == c:
                    tm_w = np.ascontiguousarray(np.transpose(wq[0], (2, 0, 1)))
                else:
                    # Depth multiplier M: output channel c * M + m reads input
                    # channel c, a grouped convolution with C groups (OHWI, one
                    # input channel per filter).
                    # With one input channel that is a plain convolution
                    # (one group), which QConv2D runs.
                    groups = c
                    multiplier = True
                    tm_w = np.ascontiguousarray(np.transpose(wq[0], (2, 0, 1))[..., None])
            else:
                f_w, kh, kw, wc = wq.shape
                if f_w != f or wc == 0 or c % wc != 0 or f % (c // wc) != 0:
                    raise ValueError(f"{label}: weights {list(wq.shape)} do not match input channels {c} "
                                     f"and output channels {f}")
                groups = c // wc
                if len(ws) > 1 and qdim != 0:
                    raise ValueError(f"{label}: per-channel scales on axis {qdim}, expected 0")
                tm_w = np.ascontiguousarray(wq)
                n_out = f
            if len(ws) not in (1, n_out):
                raise ValueError(f"{label}: {len(ws)} weight scales for {n_out} output channels")
            sh, sw = o["stride_h"], o["stride_w"]
            eh, ew = dh * (kh - 1) + 1, dw * (kw - 1) + 1     # the dilated kernel's extent
            if folded is not None:
                pt, pl = int(folded["pads"][0][0]), int(folded["pads"][1][0])
                oh, ow = oh_t, ow_t
                pb, pr = oh - 1 + eh - h - pt, ow - 1 + ew - w - pl
                if pb < 0 or pr < 0:
                    raise ValueError(f"{label}: SPACE_TO_BATCH_ND / BATCH_TO_SPACE_ND crops beyond the input")
            elif o["padding"] == fb.PADDING_SAME:
                pt, pb, oh = _same_pads(h, eh, sh)
                pl, pr, ow = _same_pads(w, ew, sw)
            else:
                pt = pb = pl = pr = 0
                oh, ow = (h - eh) // sh + 1, (w - ew) // sw + 1
            if (oh, ow) != (oh_t, ow_t):
                raise ValueError(f"{label}: computed output {oh}x{ow}, the model says {oh_t}x{ow_t}")
            act_min, act_max = activation_range(o["fused_activation_function"], s_out, z_out, label, bits)
            mults, shifts = requantizers(s_in, ws, s_out)
            geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c, "KernelHeight": kh,
                        "KernelWidth": kw, "StrideH": sh, "StrideW": sw, "NumFilters": n_out,
                        "PadTop": pt, "PadLeft": pl, "PadBottom": pb, "PadRight": pr,
                        "OutputHeight": oh, "OutputWidth": ow}
            general = (dh, dw) != (1, 1) or groups != 1
            if general and depthwise and groups == 1:
                # A dilated depthwise convolution: QConv2DGeneral with one
                # group per channel and one input channel per filter.
                groups = c
                tm_w = np.ascontiguousarray(tm_w[..., None])
            if general or multiplier:
                refuse_wide(label, "a dilated or grouped convolution, or a depth multiplier above 1,")
            if general:
                # QConv2DGeneral (only these records carry the keys, so other
                # models' headers are unchanged).
                geometry.update({"DilationH": dh, "DilationW": dw, "Groups": groups})
            b_q = bias(op, label, n_out)
            if wide and depthwise and b_q is not None and b_q.dtype == np.int32:
                # TFLM's int16 DEPTHWISE_CONV_2D reads its bias as int64
                # whatever the tensor's type, so an int32 bias gives it
                # undefined results to match.
                raise ValueError(f"{label}: TFLite Micro reads the int32 bias of an int16 depthwise convolution as "
                                 "int64; convert the 16x8 model with int64 biases (the converter's default)")
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="DepthwiseConv" if depthwise and not general and not multiplier else "Conv", name=name, input_name=T[x].name,
                input_scale=s_in, input_zp=z_in, output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                weight=tm_w.astype(np.int8), weight_scale=ws[0], weight_scales=ws, per_channel=len(ws) > 1,
                bias=b_q, bias_scale=s_in * ws[0], multipliers=mults, shifts=shifts,
                geometry=geometry, sources=[source(x, label)], act_min=act_min, act_max=act_max))
            if folded is not None:
                origin[y] = len(layers) - 1
            continue

        if op.op == "FULLY_CONNECTED":
            x, wt, y = op.inputs[0], op.inputs[1], op.outputs[0]
            if o["weights_format"] != 0:
                raise ValueError(f"{label}: shuffled weights are not supported")
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            wq, ws, qdim = weights(wt, label)
            if wq.ndim != 2:
                raise ValueError(f"{label}: weights have shape {list(wq.shape)}, expected [out, in]")
            n_out, n_in = wq.shape
            rows, rest = divmod(int(np.prod(T[x].shape)), n_in)
            if rest or int(np.prod(T[y].shape)) != rows * n_out or (rows > 1 and T[x].shape[-1] != n_in):
                raise ValueError(f"{label}: input {T[x].shape} is not rows of {n_in} values")
            if len(ws) not in (1, n_out) or (len(ws) > 1 and qdim != 0):
                raise ValueError(f"{label}: {len(ws)} weight scales on axis {qdim} for {n_out} outputs")
            act_min, act_max = activation_range(o["fused_activation_function"], s_out, z_out, label, bits)
            mults, shifts = requantizers(s_in, ws, s_out)
            if rows > 1:
                # The same dense layer on each row (a Keras Dense on a
                # sequence): a 1x1 convolution with the same sums, bias and
                # rescaling.
                refuse_wide(label, "a dense layer on a sequence")
                add_record(op, ti.OnnxQuantizedLayer(
                    op_type="Conv", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                    output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                    weight=np.ascontiguousarray(wq).astype(np.int8).reshape(n_out, 1, 1, n_in), weight_scale=ws[0],
                    weight_scales=ws, per_channel=len(ws) > 1, bias=bias(op, label, n_out), bias_scale=s_in * ws[0],
                    multipliers=mults, shifts=shifts,
                    geometry={"InputHeight": rows, "InputWidth": 1, "InputChannels": n_in, "KernelHeight": 1,
                              "KernelWidth": 1, "StrideH": 1, "StrideW": 1, "NumFilters": n_out, "PadTop": 0,
                              "PadLeft": 0, "PadBottom": 0, "PadRight": 0, "OutputHeight": rows, "OutputWidth": 1},
                    sources=[source(x, label)], act_min=act_min, act_max=act_max))
                continue
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Dense", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                weight=np.ascontiguousarray(wq).astype(np.int8), weight_scale=ws[0], weight_scales=ws,
                per_channel=len(ws) > 1, bias=bias(op, label, n_out), bias_scale=s_in * ws[0],
                multipliers=mults, shifts=shifts, geometry={"NumInputs": n_in, "NumOutputs": n_out},
                sources=[source(x, label)], act_min=act_min, act_max=act_max))
            continue

        if op.op in ("ADD", "MUL"):
            a, b, y = op.inputs[0], op.inputs[1], op.outputs[0]
            # The order of the operands makes no difference here.
            a, b, _, na, nb = broadcast_pair(op, label, a, b, y)
            sa, za = qparams(a, label)
            sb, zb = qparams(b, label)
            so, zo = qparams(y, label)
            act_min, act_max = activation_range(o["fused_activation_function"], so, zo, label, bits)
            constant = T[b].data is not None
            if op.op == "MUL":
                refuse_wide(label, "MUL")
            if constant or nb != na:
                refuse_wide(label, "a broadcast or constant ADD")
            extra = {}
            if op.op == "MUL":
                q, sh = quantize_multiplier_tflite(sa * sb / so)
                extra = {"multipliers": [q], "shifts": [-sh]}
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Add" if op.op == "ADD" else "Mul", name=name, input_name=T[a].name, input_scale=sa,
                input_zp=za, output_scale=so, output_zp=zo, output_name=T[y].name, input_b_name=T[b].name,
                input_b_scale=sb, input_b_zp=zb,
                weight=(np.asarray(T[b].data).astype(np.int8).reshape(-1) if constant else None),
                # An element-wise ADD of two activations keeps no geometry, as
                # before broadcasts were imported (its weights.hpp is unchanged).
                geometry=({} if op.op == "ADD" and nb == na and not constant
                          else {"Size": na, "BroadcastSize": nb}),
                sources=[source(a, label)] + ([] if constant else [source(b, label)]),
                act_min=act_min, act_max=act_max, **extra))
            continue

        if op.op == "TRANSPOSE_CONV":
            refuse_wide(label, "TRANSPOSE_CONV")
            # Inputs: output shape, weights [F][KH][KW][C], input, bias.
            shape_t, wt, x = op.inputs[0], op.inputs[1], op.inputs[2]
            y = op.outputs[0]
            if T[shape_t].data is None and shape_t not in shape_tensors:
                raise ValueError(f"{label}: the output shape is neither a constant nor a shape computation")
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            h, w, c = nhwc(x, label)
            oh, ow, f = nhwc(y, label)
            # Keras computes the shape at run time (SHAPE -> STRIDED_SLICE ->
            # PACK, with the batch); a batch of one gives the output tensor's.
            if T[shape_t].data is not None and \
                    [int(v) for v in np.asarray(T[shape_t].data).reshape(-1)] != [1, oh, ow, f]:
                raise ValueError(f"{label}: the output shape operand does not match the output tensor")
            wq, ws, qdim = weights(wt, label)
            f_w, kh, kw, wc = wq.shape
            if f_w != f or wc != c:
                raise ValueError(f"{label}: weights {list(wq.shape)} do not match {c} input and {f} output channels")
            if len(ws) > 1 and qdim != 0:
                raise ValueError(f"{label}: per-channel scales on axis {qdim}, expected 0")
            if len(ws) not in (1, f):
                raise ValueError(f"{label}: {len(ws)} weight scales for {f} output channels")
            sh, sw = o["stride_h"], o["stride_w"]

            # TFLM's padding: the convolution padding of the output size
            # (ComputePaddingHeightWidth over the output's height and width).
            def tpad(size, k, st):
                out = (size + st - 1) // st if o["padding"] == fb.PADDING_SAME else (size + st - k) // st
                total = (out - 1) * st + k - size
                return total // 2 if total > 0 else 0

            pt, pl = tpad(oh, kh, sh), tpad(ow, kw, sw)
            act_min, act_max = activation_range(o["fused_activation_function"], s_out, z_out, label, bits)
            mults, shifts = requantizers(s_in, ws, s_out)
            n_bias = op.inputs[3] if len(op.inputs) > 3 else -1
            if n_bias >= 0:
                bq = T[n_bias].data
                if bq is None:
                    raise ValueError(f"{label}: the bias is not a constant")
                bias_q = np.asarray(bq).astype(np.int32).reshape(-1)
            else:
                bias_q = None
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="ConvTranspose", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                weight=np.ascontiguousarray(wq).astype(np.int8), weight_scale=ws[0], weight_scales=ws,
                per_channel=len(ws) > 1, bias=bias_q, bias_scale=s_in * ws[0], multipliers=mults, shifts=shifts,
                geometry={"InputHeight": h, "InputWidth": w, "InputChannels": c, "KernelHeight": kh,
                          "KernelWidth": kw, "StrideH": sh, "StrideW": sw, "NumFilters": f,
                          "PadTop": pt, "PadLeft": pl, "OutputHeight": oh, "OutputWidth": ow},
                sources=[source(x, label)], act_min=act_min, act_max=act_max))
            continue

        if op.op == "CONCATENATION":
            refuse_wide(label, "CONCATENATION")
            y = op.outputs[0]
            shape = list(T[y].shape)
            axis = o["axis"] % len(shape)
            # Along the last axis, one slice per input in every pixel. Along
            # an outer axis with only 1s before it (SSD's [1, anchors, 4]
            # heads joined along the anchors), the inputs are laid end to
            # end, which is the same slice copy over one "pixel".
            if axis != len(shape) - 1 and int(np.prod(shape[:axis])) != 1:
                raise ValueError(f"{label}: concatenation along axis {o['axis']} is not supported; only the last "
                                 "(channel) axis, or one with only 1s before it")
            if o["fused_activation_function"] != fb.ACT_NONE:
                raise ValueError(f"{label}: a fused activation on a concatenation is not supported")
            so, zo = qparams(y, label)
            pixels = int(np.prod(shape[:axis]))
            channels, scales, zps, srcs = [], [], [], []
            for t in op.inputs:
                if T[t].data is not None:
                    raise ValueError(f"{label}: a constant concatenation operand is not supported")
                si, zi = qparams(t, label)
                ts = list(T[t].shape)
                if len(ts) != len(shape) or ts[:axis] != shape[:axis] or ts[axis + 1:] != shape[axis + 1:]:
                    raise ValueError(f"{label}: input {T[t].shape} does not match the output {shape} but along "
                                     f"axis {axis}")
                channels.append(int(np.prod(ts[axis:])))
                scales.append(si)
                zps.append(zi)
                srcs.append(source(t, label))
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Concat", name=name, input_name=T[op.inputs[0]].name, input_scale=scales[0],
                input_zp=zps[0], output_scale=so, output_zp=zo, output_name=T[y].name,
                geometry={"Pixels": pixels, "InputChannels": channels, "OutputChannels": int(np.prod(shape[axis:])),
                          "InputScales": scales, "InputZeroPoints": zps},
                sources=srcs))
            continue

        if op.op == "HARD_SWISH":
            refuse_wide(label, "HARD_SWISH")
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="HardSwish", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, sources=[source(x, label)],
                lut=hard_swish_lut(s_in, z_in, s_out, z_out)))
            continue

        if op.op == "GELU":
            refuse_wide(label, "GELU")
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Gelu", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, sources=[source(x, label)],
                lut=ti.gelu_lut(s_in, z_in, s_out, z_out, bool(o["approximate"]))))
            continue

        if op.op in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if np.float32(s_in) != np.float32(s_out) or z_in != z_out:
                raise ValueError(f"{label}: pooling that changes the grid is not supported")
            h, w, c = nhwc(x, label)
            oh_t, ow_t, _ = nhwc(y, label)
            kh, kw, sh, sw = o["filter_height"], o["filter_width"], o["stride_h"], o["stride_w"]
            pt = pb = pl = pr = 0
            if o["padding"] == fb.PADDING_SAME:
                # TFLite's SAME padding: the odd row or column after.
                pt, pb, _ = _same_pads(h, kh, sh)
                pl, pr, _ = _same_pads(w, kw, sw)
                if pt >= kh or pb >= kh or pl >= kw or pr >= kw:
                    raise ValueError(f"{label}: a padding of a whole window or more is not supported")
            oh, ow = (h + pt + pb - kh) // sh + 1, (w + pl + pr - kw) // sw + 1
            if (oh, ow) != (oh_t, ow_t):
                raise ValueError(f"{label}: computed output {oh}x{ow}, the model says {oh_t}x{ow_t}")
            act_min, act_max = activation_range(o["fused_activation_function"], s_out, z_out, label, bits)
            geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c, "KernelHeight": kh,
                        "KernelWidth": kw, "StrideH": sh, "StrideW": sw, "OutputHeight": oh, "OutputWidth": ow}
            if pt or pb or pl or pr:
                # Only a padded pool records its pads, so an unpadded model's
                # weights.hpp is what it was before padded pools were imported.
                geometry.update({"PadTop": pt, "PadBottom": pb, "PadLeft": pl, "PadRight": pr})
            clamped = op.op == "MAX_POOL_2D" and (act_min, act_max) != full_range
            if clamped:
                refuse_wide(label, "a fused activation that clamps a max pool")
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="MaxPool" if op.op == "MAX_POOL_2D" else "AvgPool2D", name=name, input_name=T[x].name,
                input_scale=s_in, input_zp=z_in, output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                geometry=geometry, sources=[source(x, label)], act_min=-128 if clamped else act_min,
                act_max=127 if clamped else act_max))
            if clamped:
                # QMaxPool2D has no clamp: a table after it.
                add_record(op, ti.OnnxQuantizedLayer(
                    op_type="Lookup", name=f"{name}_clamp", input_name=T[y].name, input_scale=s_out, input_zp=z_out,
                    output_scale=s_out, output_zp=z_out, output_name=T[y].name, sources=[len(layers) - 1],
                    lut=[max(act_min, min(act_max, q)) for q in range(-128, 128)]))
            continue

        if op.op == "MEAN":
            x, ax, y = op.inputs[0], op.inputs[1], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if T[ax].data is None:
                raise ValueError(f"{label}: the axes are not a constant")
            shape = list(T[x].shape)
            axes = sorted({int(v) % len(shape) for v in T[ax].data.reshape(-1)})
            if len(shape) == 4 and shape[0] == 1 and axes == [1, 2]:
                h, w, c = shape[1:]
            elif (axes and axes == list(range(axes[0], axes[-1] + 1))
                  and int(np.prod(shape[:axes[0]])) == 1):
                # Over the first axes that are not 1, such as the steps of a
                # [1, T, C] sequence: a column of rows of all the values of
                # the axes behind them.
                h, w = int(np.prod(shape[axes[0]:axes[-1] + 1])), 1
                c = int(np.prod(shape[axes[-1] + 1:]))
            else:
                raise ValueError(f"{label}: MEAN over axes {axes} of {shape} is not supported; only over axes next to "
                                 "each other with no axis larger than 1 before them")
            mult, shift = mean_requantizer(s_in, s_out, h * w)
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Mean", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                multipliers=[mult], shifts=[shift],
                geometry={"InputHeight": h, "InputWidth": w, "InputChannels": c},
                sources=[source(x, label)], act_min=full_range[0], act_max=full_range[1]))
            continue

        if op.op == "SOFTMAX":
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if wide:
                # TFLM: zero point 0 and a scale within 0.1% of 2^-15.
                if abs(float(np.float32(s_out)) - 1.0 / 32768) > 0.001 / 32768:
                    raise ValueError(f"{label}: an int16 softmax output must have scale 1/32768")
            elif np.float32(s_out) != np.float32(1.0 / 256) or z_out != -128:
                raise ValueError(f"{label}: an int8 softmax output must have scale 1/256 and zero point -128")
            # TFLite's softmax runs over the last axis, each row on its own:
            # a [1, H, W, C] map (FOMO's per-cell class scores) is H x W rows.
            shape = T[x].shape
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Softmax", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, sources=[source(x, label)],
                beta=float(o["beta"]), geometry=softmax_geometry(shape)))
            continue

        if op.op in ("LOGISTIC", "TANH") and wide:
            # TFLM's int16 LOGISTIC / TANH: a 256-entry sigmoid table on a
            # rescaled input, output scale 2^-15 (qSigmoidInt16 / qTanhInt16).
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            pot, log2 = checked_log2(s_out)
            if not pot or log2 != -15:
                raise ValueError(f"{label}: an int16 {op.op} output must have scale 2^-15")
            mult, shift = sigmoid16_params(s_in, 0 if op.op == "LOGISTIC" else 1)
            if not 0 < mult <= 32767:
                raise ValueError(f"{label}: input scale {s_in:g} is too large for TFLM's int16 {op.op}")
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Sigmoid" if op.op == "LOGISTIC" else "Tanh", name=name, input_name=T[x].name,
                input_scale=s_in, input_zp=z_in, output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                sources=[source(x, label)], multipliers=[mult], shifts=[shift], act_min=full_range[0],
                act_max=full_range[1]))
            continue

        if op.op in ("LOGISTIC", "TANH"):
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if op.op == "LOGISTIC":
                if np.float32(s_out) != np.float32(1.0 / 256) or z_out != -128:
                    raise ValueError(f"{label}: an int8 LOGISTIC output must have scale 1/256 and zero point -128")
                lut = logistic_lut(s_in, z_in)
            else:
                if np.float32(s_out) != np.float32(1.0 / 128) or z_out != 0:
                    raise ValueError(f"{label}: an int8 TANH output must have scale 1/128 and zero point 0")
                lut = tanh_lut(s_in, z_in)
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Sigmoid" if op.op == "LOGISTIC" else "Tanh", name=name, input_name=T[x].name,
                input_scale=s_in, input_zp=z_in, output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                sources=[source(x, label)], lut=lut))
            continue

        if op.op in ("RELU", "RELU6"):
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if np.float32(s_in) != np.float32(s_out) or z_in != z_out or op.op == "RELU6":
                # TFLM's RELU6 clamps the stored values and does not rescale
                # them to the output's grid, so its results are wrong when
                # the grids differ, as the converter writes them. The table
                # holds TFLite's results.
                refuse_wide(label, "a RELU6, or a RELU that changes the grid,")
                high = 127 if op.op == "RELU" else activation_range(fb.ACT_RELU6, s_out, z_out, label)[1]
                lut, lut_single = (relu_lut(s_in, z_in, s_out, z_out, k, high) for k in (False, True))
                add_record(op, ti.OnnxQuantizedLayer(
                    op_type="Lookup", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                    output_scale=s_out, output_zp=z_out, output_name=T[y].name, sources=[source(x, label)],
                    lut=lut, lut_single=None if lut_single == lut else lut_single))
                continue
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Relu", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, sources=[source(x, label)]))
            continue

        if op.op in ("SUB", "MAXIMUM", "MINIMUM"):
            refuse_wide(label, op.op)
            a, b, y = op.inputs[0], op.inputs[1], op.outputs[0]
            a, b, reversed_, na, nb = broadcast_pair(op, label, a, b, y)
            sa, za = qparams(a, label)
            sb, zb = qparams(b, label)
            so, zo = qparams(y, label)
            constant = T[b].data is not None
            geometry = {"Size": na, "BroadcastSize": nb}
            if op.op == "SUB":
                act_min, act_max = activation_range(o["fused_activation_function"], so, zo, label, bits)
                if reversed_:
                    geometry["Reversed"] = True
                op_type = "Sub"
            else:
                # TFLite runs MAXIMUM / MINIMUM on the stored values, which is
                # exact only when every operand shares the output's grid.
                if any(np.float32(s) != np.float32(so) or z != zo for s, z in ((sa, za), (sb, zb))):
                    raise ValueError(f"{label}: {op.op} operands on different grids from the output's are not "
                                     "supported (TFLite compares the stored values)")
                act_min, act_max = full_range
                op_type = "Maximum" if op.op == "MAXIMUM" else "Minimum"
            add_record(op, ti.OnnxQuantizedLayer(
                op_type=op_type, name=name, input_name=T[a].name, input_scale=sa, input_zp=za,
                output_scale=so, output_zp=zo, output_name=T[y].name, input_b_name=T[b].name,
                input_b_scale=sb, input_b_zp=zb,
                weight=(np.asarray(T[b].data).astype(np.int8).reshape(-1) if constant else None),
                geometry=geometry, sources=[source(a, label)] + ([] if constant else [source(b, label)]),
                act_min=act_min, act_max=act_max))
            continue

        if op.op == "LEAKY_RELU":
            refuse_wide(label, "LEAKY_RELU")
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            lut, lut_single = (leaky_relu_lut(s_in, z_in, s_out, z_out, float(o["alpha"]), k) for k in (False, True))
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="LeakyRelu", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, sources=[source(x, label)],
                lut=lut, lut_single=None if lut_single == lut else lut_single))
            continue

        if op.op == "ELU":
            refuse_wide(label, "ELU")
            if op.index not in float_elu:
                raise ValueError(f"{label}: an ELU is supported only between a DEQUANTIZE and a QUANTIZE, as "
                                 "TFLiteConverter writes it")
            x, y = float_elu[op.index]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Elu", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, sources=[source(x, label)],
                lut=ti.elu_lut_tflite(s_in, z_in, s_out, z_out)))
            origin[y] = len(layers) - 1
            continue

        if op.op == "PRELU":
            refuse_wide(label, "PRELU")
            x, al, y = op.inputs[0], op.inputs[1], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            ta = T[al]
            if ta.data is None or ta.type != fb.INT8 or len(ta.scales) != 1 or len(ta.zero_points) != 1:
                raise ValueError(f"{label}: alpha {ta.name!r} is not a per-tensor quantized int8 constant")
            n = int(np.prod(T[x].shape))
            nb = int(np.prod(ta.shape)) if len(ta.shape) else 1
            xs, as_ = list(T[x].shape), list(ta.shape)
            if list(T[y].shape) != xs:
                raise ValueError(f"{label}: output {T[y].shape} differs from input {xs}")
            # alpha broadcasts against the input; in[i] meets alpha[i % NB]
            # when alpha, less its leading 1s, is the input's trailing axes
            # (one slope per channel, per pixel and channel, or a scalar).
            core = list(as_)
            while core and core[0] == 1:
                core = core[1:]
            if nb != 1 and (n % nb != 0 or (core and xs[len(xs) - len(core):] != core)):
                raise ValueError(f"{label}: alpha of shape {as_} does not broadcast along the trailing axes of "
                                 f"{xs}")
            sal, zal = float(ta.scales[0]), int(ta.zero_points[0])
            m1, s1 = quantize_multiplier_tflite(float(np.float32(s_in)) / float(np.float32(s_out)))
            m2, s2 = quantize_multiplier_tflite(float(np.float32(s_in)) * float(np.float32(sal))
                                                / float(np.float32(s_out)))
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="PRelu", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, input_b_name=ta.name,
                input_b_scale=sal, input_b_zp=zal, weight=np.asarray(ta.data).astype(np.int8).reshape(-1),
                multipliers=[m1, m2], shifts=[-s1, -s2], geometry={"Size": n, "BroadcastSize": nb},
                sources=[source(x, label)]))
            continue

        if op.op in ("PAD", "PADV2"):
            refuse_wide(label, op.op)
            x, pt_, y = op.inputs[0], op.inputs[1], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if np.float32(s_in) != np.float32(s_out) or z_in != z_out:
                raise ValueError(f"{label}: a pad that changes the grid is not supported")
            if T[pt_].data is None:
                raise ValueError(f"{label}: the paddings are not a constant")
            rank = len(T[x].shape)
            pads = np.asarray(T[pt_].data).astype(np.int64).reshape(-1, 2)
            if pads.shape[0] != rank:
                raise ValueError(f"{label}: {pads.shape[0]} padding rows for a rank-{rank} input")
            if (pads < 0).any():
                raise ValueError(f"{label}: negative paddings are not supported")
            shape4 = _as_4d(list(T[x].shape), label, "the input")
            pads4 = [[0, 0]] * (4 - rank) + pads.tolist()
            if shape4[0] != 1 or pads4[0] != [0, 0]:
                raise ValueError(f"{label}: padding the batch axis is not supported")
            pad_value = z_out
            if op.op == "PADV2" and len(op.inputs) > 2 and op.inputs[2] >= 0:
                tc = T[op.inputs[2]]
                if tc.data is None or tc.type != fb.INT8 or tc.data.size != 1:
                    raise ValueError(f"{label}: the pad value is not an int8 scalar constant")
                pad_value = int(np.asarray(tc.data).reshape(-1)[0])
            h, w, c = shape4[1:]
            geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                        "PadTop": int(pads4[1][0]), "PadBottom": int(pads4[1][1]),
                        "PadLeft": int(pads4[2][0]), "PadRight": int(pads4[2][1]),
                        "PadChannelFront": int(pads4[3][0]), "PadChannelBack": int(pads4[3][1]),
                        "PadValue": pad_value}
            out4 = [h + geometry["PadTop"] + geometry["PadBottom"], w + geometry["PadLeft"] + geometry["PadRight"],
                    c + geometry["PadChannelFront"] + geometry["PadChannelBack"]]
            if int(np.prod(T[y].shape)) != int(np.prod(out4)):
                raise ValueError(f"{label}: computed output {out4}, the model says {T[y].shape}")
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Pad", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, geometry=geometry,
                sources=[source(x, label)]))
            continue

        if op.op in ("RESIZE_NEAREST_NEIGHBOR", "RESIZE_BILINEAR"):
            refuse_wide(label, op.op)
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if np.float32(s_in) != np.float32(s_out) or z_in != z_out:
                raise ValueError(f"{label}: a resize that changes the grid is not supported")
            shape, oshape = list(T[x].shape), list(T[y].shape)
            if len(shape) != 4 or len(oshape) != 4 or shape[0] != 1 or oshape[0] != 1 or shape[3] != oshape[3]:
                raise ValueError(f"{label}: resizing {shape} to {oshape} is not supported; only the H and W of "
                                 "a [1, H, W, C] tensor")
            ts = op.inputs[1]
            if T[ts].data is not None and [int(v) for v in np.asarray(T[ts].data).reshape(-1)] != oshape[1:3]:
                raise ValueError(f"{label}: the size tensor disagrees with the output shape {oshape}")
            align = bool(op.options.get("align_corners", False))
            half = bool(op.options.get("half_pixel_centers", False))
            if op.op == "RESIZE_BILINEAR":
                if align and half:
                    raise ValueError(f"{label}: align_corners and half_pixel_centers cannot both be set "
                                     "(TFLite Micro refuses it too)")
                for i, o in ((shape[1], oshape[1]), (shape[2], oshape[2])):
                    if ti.bilinear_reads_past_input(i, o, align, half):
                        raise ValueError(f"{label}: resizing {i} to {o} reads past the input in TFLite's kernel")
            geometry = {"InputHeight": shape[1], "InputWidth": shape[2], "InputChannels": shape[3],
                        "OutputHeight": oshape[1], "OutputWidth": oshape[2], "AlignCorners": align,
                        "HalfPixelCenters": half}
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="ResizeNearest" if op.op == "RESIZE_NEAREST_NEIGHBOR" else "ResizeBilinear",
                name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in, output_scale=s_out,
                output_zp=z_out, output_name=T[y].name, geometry=geometry, sources=[source(x, label)]))
            continue

        if op.op == "TILE":
            # Keras' nearest UpSampling2D: each row, or each pixel, written n
            # times in a row, which is a nearest resize of a one-column map.
            refuse_wide(label, op.op)
            x, mu, y = op.inputs[0], op.inputs[1], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if np.float32(s_in) != np.float32(s_out) or z_in != z_out:
                raise ValueError(f"{label}: a TILE that changes the grid is not supported")
            if T[mu].data is None:
                raise ValueError(f"{label}: the multiples are not a constant")
            shape = list(T[x].shape)
            times = [int(v) for v in np.asarray(T[mu].data).reshape(-1)]
            repeated = [k for k, n in enumerate(times) if n != 1]
            if len(times) != len(shape) or any(n < 1 for n in times) or len(repeated) > 1:
                raise ValueError(f"{label}: tiling {shape} by {times} is not supported; only along one axis")
            axis = repeated[0] if repeated else 0
            outer = int(np.prod(shape[:axis]))
            inner = int(np.prod(shape[axis:]))
            if outer != 1 and shape[axis] != 1:
                raise ValueError(f"{label}: tiling {shape} by {times} is not supported; only an axis of size 1, or the "
                                 "first axis larger than 1")
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="ResizeNearest", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                geometry={"InputHeight": outer, "InputWidth": 1, "InputChannels": inner,
                          "OutputHeight": outer * times[axis], "OutputWidth": 1, "AlignCorners": False,
                          "HalfPixelCenters": False}, sources=[source(x, label)]))
            continue

        if op.op in ("SPLIT", "SPLIT_V"):
            refuse_wide(label, op.op)
            if op.op == "SPLIT":
                ax, x = op.inputs[0], op.inputs[1]
            else:
                x, ax = op.inputs[0], op.inputs[2]
            s_in, z_in = qparams(x, label)
            if T[ax].data is None:
                raise ValueError(f"{label}: the axis is not a constant")
            shape = list(T[x].shape)
            axis = int(np.asarray(T[ax].data).reshape(-1)[0]) % len(shape)
            outer, inner = int(np.prod(shape[:axis])), int(np.prod(shape[axis + 1:]))
            offset = 0
            for k, y in enumerate(op.outputs):
                s_out, z_out = qparams(y, label)
                if np.float32(s_in) != np.float32(s_out) or z_in != z_out:
                    raise ValueError(f"{label}: a split that changes the grid is not supported")
                oshape = list(T[y].shape)
                if len(oshape) != len(shape) or oshape[:axis] + oshape[axis + 1:] != shape[:axis] + shape[axis + 1:]:
                    raise ValueError(f"{label}: output {k} has shape {oshape}, from {shape} split along {axis}")
                length = oshape[axis]
                origin[y] = len(layers)
                layers.append(ti.OnnxQuantizedLayer(
                    op_type="Slice", name=f"{name}_{k}", input_name=T[x].name, input_scale=s_in,
                    input_zp=z_in, output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                    geometry={"Outer": outer, "AxisIn": shape[axis], "Inner": inner, "Offset": offset,
                              "Length": length},
                    sources=[source(x, label)]))
                offset += length
            if offset != shape[axis]:
                raise ValueError(f"{label}: the outputs cover {offset} of the axis's {shape[axis]} values")
            continue

        if op.op == "TRANSPOSE":
            refuse_wide(label, op.op)
            x, tp, y = op.inputs[0], op.inputs[1], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if np.float32(s_in) != np.float32(s_out) or z_in != z_out:
                raise ValueError(f"{label}: a transpose that changes the grid is not supported")
            if T[tp].data is None:
                raise ValueError(f"{label}: the permutation is not a constant")
            dims, perm = transpose_canonical(list(T[x].shape), [int(v) for v in np.asarray(T[tp].data).reshape(-1)])
            if len(dims) > 4:
                raise ValueError(f"{label}: a transpose that still has {len(dims)} dimensions after dropping "
                                 "the size-1 ones and merging the ones that stay together is not supported "
                                 "(at most 4)")
            pad = 4 - len(dims)
            dims4 = [1] * pad + dims
            perm4 = list(range(pad)) + [p + pad for p in perm]
            geometry = {f"D{k}": dims4[k] for k in range(4)}
            geometry.update({f"P{k}": perm4[k] for k in range(4)})
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Transpose", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name, geometry=geometry,
                sources=[source(x, label)]))
            continue

        if op.op == "BATCH_MATMUL":
            refuse_wide(label, op.op)
            lhs, rhs, y = op.inputs[0], op.inputs[1], op.outputs[0]
            if T[lhs].data is not None:
                raise ValueError(f"{label}: a constant left operand is not supported")
            constant = T[rhs].data is not None
            if constant and T[rhs].type != fb.INT8:
                raise ValueError(f"{label}: the constant right operand is not int8")
            sl, zl = qparams(lhs, label)
            if constant:
                if len(T[rhs].scales) != 1 or len(T[rhs].zero_points) != 1:
                    raise ValueError(f"{label}: the constant right operand is not quantized per tensor")
                sr, zr = float(T[rhs].scales[0]), int(T[rhs].zero_points[0])
            else:
                sr, zr = qparams(rhs, label)
            so, zo = qparams(y, label)
            adj_x, adj_y = bool(o.get("adj_x", False)), bool(o.get("adj_y", False))
            ls, rs, ys = list(T[lhs].shape), list(T[rhs].shape), list(T[y].shape)
            if len(ls) < 2 or len(rs) < 2:
                raise ValueError(f"{label}: operands of shapes {ls} and {rs} are not matrices")
            m, kl = (ls[-1], ls[-2]) if adj_x else (ls[-2], ls[-1])
            kr, n = (rs[-1], rs[-2]) if adj_y else (rs[-2], rs[-1])
            if kl != kr:
                raise ValueError(f"{label}: inner dimensions {kl} and {kr} differ")
            rank = max(len(ls), len(rs))
            lb = [1] * (rank - len(ls)) + ls[:-2]
            rb = [1] * (rank - len(rs)) + rs[:-2]
            ob = [max(a, b) for a, b in zip(lb, rb)]
            batches = int(np.prod(ob)) if ob else 1
            flags = {}
            for side, b in (("Lhs", lb), ("Rhs", rb)):
                if b == ob:
                    flags[f"{side}Broadcast"] = False
                elif int(np.prod(b)) == 1:
                    flags[f"{side}Broadcast"] = True
                else:
                    raise ValueError(f"{label}: broadcasting batch dimensions {lb} and {rb} is supported only "
                                     "when each operand has all of them or none")
            if int(np.prod(ys)) != batches * m * n:
                raise ValueError(f"{label}: computed {batches} x {m} x {n} outputs, the model says {ys}")
            if kl > 33025:
                raise ValueError(f"{label}: an inner dimension of {kl} could overflow the int32 sum")
            q, sh = quantize_multiplier_tflite(sl * sr / so)
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="BatchMatMul", name=name, input_name=T[lhs].name, input_scale=sl, input_zp=zl,
                output_scale=so, output_zp=zo, output_name=T[y].name, input_b_name=T[rhs].name,
                input_b_scale=sr, input_b_zp=zr,
                weight=(np.asarray(T[rhs].data).astype(np.int8).reshape(-1) if constant else None),
                multipliers=[q], shifts=[-sh],
                geometry={"Batches": batches, "M": m, "K": kl, "N": n, "AdjX": adj_x, "AdjY": adj_y, **flags},
                sources=[source(lhs, label)] + ([] if constant else [source(rhs, label)])))
            continue

        if op.op in ("STRIDED_SLICE", "SLICE"):
            refuse_wide(label, op.op)
            x, y = op.inputs[0], op.outputs[0]
            s_in, z_in = qparams(x, label)
            s_out, z_out = qparams(y, label)
            if np.float32(s_in) != np.float32(s_out) or z_in != z_out:
                raise ValueError(f"{label}: a slice that changes the grid is not supported")
            if any(T[t].data is None for t in op.inputs[1:]):
                raise ValueError(f"{label}: the slice bounds are not constants")
            shape = list(T[x].shape)
            rank = len(shape)
            begin = [int(v) for v in np.asarray(T[op.inputs[1]].data).reshape(-1)]
            spans = []
            if op.op == "SLICE":
                size = [int(v) for v in np.asarray(T[op.inputs[2]].data).reshape(-1)]
                for d in range(rank):
                    b = begin[d]
                    spans.append((b, shape[d] if size[d] < 0 else b + size[d]))
            else:
                end = [int(v) for v in np.asarray(T[op.inputs[2]].data).reshape(-1)]
                strides = [int(v) for v in np.asarray(T[op.inputs[3]].data).reshape(-1)]
                if o.get("ellipsis_mask", 0) or o.get("new_axis_mask", 0) or o.get("offset", False):
                    raise ValueError(f"{label}: ellipsis, new-axis and offset slices are not supported")
                if any(v != 1 for v in strides):
                    raise ValueError(f"{label}: strides {strides} are not supported (only 1)")
                for d in range(rank):
                    n = shape[d]

                    def bound(v):
                        v = v + n if v < 0 else v
                        return min(max(v, 0), n)
                    b = 0 if (o["begin_mask"] >> d) & 1 else bound(begin[d])
                    if (o["shrink_axis_mask"] >> d) & 1:
                        e = b + 1
                    else:
                        e = n if (o["end_mask"] >> d) & 1 else bound(end[d])
                    spans.append((b, e))
            if any(not 0 <= b < e <= n for (b, e), n in zip(spans, shape)):
                raise ValueError(f"{label}: an empty or out-of-range slice {spans} of {shape}")
            cut = [d for d in range(rank) if spans[d] != (0, shape[d])]
            if len(cut) > 1:
                raise ValueError(f"{label}: a slice along {len(cut)} axes is not supported (one at most)")
            axis = cut[0] if cut else 0
            b, e = spans[axis]
            if int(np.prod(T[y].shape)) != int(np.prod(shape[:axis])) * (e - b) * int(np.prod(shape[axis + 1:])):
                raise ValueError(f"{label}: the output {T[y].shape} is not the slice {spans} of {shape}")
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="Slice", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                geometry={"Outer": int(np.prod(shape[:axis])), "AxisIn": shape[axis],
                          "Inner": int(np.prod(shape[axis + 1:])), "Offset": b, "Length": e - b},
                sources=[source(x, label)]))
            continue

        if op.op == "SVDF":
            refuse_wide(label, op.op)
            if len(op.inputs) != 5 or min(op.inputs) < 0:
                raise ValueError(f"{label}: an SVDF needs its input, feature and time weights, bias and state "
                                 "(TFLM refuses one without a bias)")
            x, wf_t, wt_t, b_t, st_t = op.inputs
            y = op.outputs[0]
            if o.get("asymmetric_quantize_inputs", False):
                raise ValueError(f"{label}: a hybrid (float input) SVDF is not supported")
            s_x, z_x = qparams(x, label)
            s_y, z_y = qparams(y, label)
            xs, ys = list(T[x].shape), list(T[y].shape)
            if len(xs) != 2 or xs[0] != 1:
                raise ValueError(f"{label}: the input {xs} is not [1, features] (a batch of one frame)")
            wf, wf_scales, _ = weights(wf_t, label)
            if wf.ndim != 2 or wf.shape[1] != xs[1] or len(wf_scales) != 1:
                raise ValueError(f"{label}: feature weights {list(wf.shape)} with {len(wf_scales)} scales, "
                                 f"expected [filters, {xs[1]}] per tensor")
            n_filter = wf.shape[0]
            rank = int(o.get("rank", 0))
            if rank <= 0 or n_filter % rank:
                raise ValueError(f"{label}: rank {rank} does not divide {n_filter} filters")
            n_unit = n_filter // rank
            wt, st = T[wt_t], T[st_t]
            if wt.data is None or wt.type not in (fb.INT8, fb.INT16) or len(wt.scales) != 1 \
                    or int(wt.zero_points[0]) != 0 or wt.data.ndim != 2 or wt.data.shape[0] != n_filter:
                raise ValueError(f"{label}: time weights {wt.name!r} are not [{n_filter}, memory] int8 or int16 "
                                 "constants with one scale and zero point 0")
            n_mem = wt.data.shape[1]
            if st.type != wt.type:
                raise ValueError(f"{label}: the state is {st.type_name} and the time weights {wt.type_name}; "
                                 "TFLM keeps both in one type")
            if not st.is_variable or st.data is not None or len(st.scales) != 1 \
                    or int(np.prod(st.shape)) != n_filter * n_mem:
                raise ValueError(f"{label}: the state {st.name!r} is not a variable tensor of "
                                 f"{n_filter * n_mem} values with one scale")
            bt = T[b_t]
            if bt.data is None or bt.type != fb.INT32 or bt.data.size != n_unit:
                raise ValueError(f"{label}: bias {bt.name!r} is not {n_unit} int32 constants")
            if ys != [1, n_unit]:
                raise ValueError(f"{label}: the output {ys} is not [1, {n_unit}]")
            s_s, z_s = float(st.scales[0]), int(st.zero_points[0])
            # TFLM's preparation: each float32 scale widened to double, the
            # product and quotient taken in double, then QuantizeMultiplier.
            # TFLM before tflite-micro #3274 (2026-10-13) took them in float32,
            # which rounds some ratios one multiplier step differently.
            m1, sh1 = quantize_multiplier_tflite(float(s_x) * float(wf_scales[0]) / float(s_s))
            m2, sh2 = quantize_multiplier_tflite(float(s_s) * float(wt.scales[0]) / float(s_y))
            state_bits = 16 if wt.type == fb.INT16 else 8
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="SVDF", name=name, input_name=T[x].name, input_scale=s_x, input_zp=z_x,
                output_scale=s_y, output_zp=z_y, output_name=T[y].name,
                weight=np.asarray(wf).astype(np.int8), weight_scale=wf_scales[0], weight_scales=[wf_scales[0]],
                bias=bt.data.reshape(-1).astype(np.int32), multipliers=[m2], shifts=[-sh2],
                time_weight=np.asarray(wt.data).astype(np.int16 if state_bits == 16 else np.int8),
                geometry={"NumInputs": xs[1], "NumUnits": n_unit, "Rank": rank, "MemorySize": n_mem,
                          "StateBits": state_bits, "StateZeroPoint": z_s,
                          "FeatureMultiplier": m1, "FeatureShift": -sh1},
                sources=[source(x, label)]))
            continue

        if op.op == "UNIDIRECTIONAL_SEQUENCE_LSTM":
            refuse_wide(label, op.op)
            ins = list(op.inputs) + [-1] * (24 - len(op.inputs))
            x, y = ins[0], op.outputs[0]
            if any(ins[k] < 0 for k in range(1, 9)):
                raise ValueError(f"{label}: an LSTM without an input gate (CIFG) is not supported")
            for ks, what in (((9, 10, 11), "peephole connections"), ((16, 17), "a projection layer"),
                             ((20, 21, 22, 23), "layer normalization")):
                if any(ins[k] >= 0 for k in ks):
                    raise ValueError(f"{label}: an LSTM with {what} is not supported")
            if o.get("fused_activation_function", 0) != fb.ACT_TANH:
                raise ValueError(f"{label}: an LSTM whose cell activation is "
                                 f"{fb.ACT_NAMES.get(o.get('fused_activation_function'), '?')} is not supported "
                                 "(only TANH)")
            hs, cs = ins[18], ins[19]
            if hs < 0 or cs < 0:
                raise ValueError(f"{label}: the LSTM has no hidden or cell state tensor")
            s_x, z_x = qparams(x, label)
            s_y, z_y = qparams(y, label)
            s_h, z_h = qparams(hs, label)
            if np.float32(s_h) != np.float32(s_y) or z_h != z_y:
                raise ValueError(f"{label}: the hidden state and the output are on different grids")
            cell = T[cs]
            if cell.type != fb.INT16 or len(cell.scales) != 1 or int(cell.zero_points[0]) != 0:
                raise ValueError(f"{label}: the cell state is not int16 with one scale and zero point 0")
            s_c = float(cell.scales[0])
            pot, power = checked_log2(s_c)
            if not pot:
                raise ValueError(f"{label}: the cell state scale {s_c} is not a power of two")
            left = 12 + power
            cell_tanh = (3 << left, 0) if left >= 0 else (3, -left)
            if cell_tanh[0] > 32767 or cell_tanh[1] > 30:
                raise ValueError(f"{label}: a cell state scale of 2^{power} is out of range")
            xs = list(T[x].shape)
            if len(xs) != 3:
                raise ValueError(f"{label}: the input {xs} is not [batch, time, features]")
            batch, steps = (xs[1], xs[0]) if o.get("time_major", False) else (xs[0], xs[1])
            if batch != 1:
                raise ValueError(f"{label}: a batch of {batch} sequences is not supported (batch 1)")
            n_in, n_hid = xs[2], T[hs].shape[-1]
            wx, wh, bs, im, ish, rm, rsh = [], [], [], [], [], [], []
            for g in range(4):     # TFLite's tensor order is the gate order i, f, g (cell), o
                for t, lst, cols, scales_m, scales_s, s_act in ((ins[1 + g], wx, n_in, im, ish, s_x),
                                                                (ins[5 + g], wh, n_hid, rm, rsh, s_h)):
                    wq, ws, _ = weights(t, label)
                    if list(wq.shape) != [n_hid, cols] or len(ws) != 1:
                        raise ValueError(f"{label}: gate weights {T[t].name!r} are {list(wq.shape)} with "
                                         f"{len(ws)} scales, expected [{n_hid}, {cols}] per tensor")
                    lst.append(np.asarray(wq).astype(np.int8))
                    # TFLM's FULLY_CONNECTED preparation into the gates' Q3.12
                    # (scale 2^-12): the float32 scales' product in double,
                    # since tflite-micro #3274 (2026-10-13; float32 before).
                    q, sh = quantize_multiplier_tflite(float(s_act) * float(ws[0]) / 2.0 ** -12)
                    scales_m.append(q)
                    scales_s.append(-sh)
                bt = T[ins[12 + g]]
                if bt.data is None or bt.type != fb.INT32 or bt.data.size != n_hid:
                    raise ValueError(f"{label}: gate bias {bt.name!r} is not {n_hid} int32 constants")
                bs.append(bt.data.reshape(-1).astype(np.int32))
            sc = float(np.float32(s_c))

            def inter(a: float, b: float, out: float) -> tuple[int, int]:
                q, sh = quantize_multiplier_tflite(a * b / out)
                return q, -sh
            fc_m, fc_s = inter(2.0 ** -15, sc, sc)
            ig_m, ig_s = inter(2.0 ** -15, 2.0 ** -15, sc)
            out_m, out_s = inter(2.0 ** -15, 2.0 ** -15, float(np.float32(s_h)))
            clip = 0
            cell_clip = float(np.float32(o.get("cell_clip", 0.0)))
            if cell_clip > 0:
                clip = int(min(max(cell_clip / sc, -32768.0), 32767.0))   # static_cast<int16_t>: truncates
                if clip <= 0:
                    raise ValueError(f"{label}: a cell clip of {cell_clip} rounds to 0 on the cell state's grid")
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="LSTMSequence", name=name, input_name=T[x].name, input_scale=s_x, input_zp=z_x,
                output_scale=s_y, output_zp=z_y, output_name=T[y].name,
                weight=np.concatenate([np.stack(wx).reshape(-1), np.stack(wh).reshape(-1)]).astype(np.int8),
                weight_scale=float(T[ins[1]].scales[0]), weight_scales=[float(T[ins[1]].scales[0])],
                bias=np.concatenate(bs).astype(np.int32), multipliers=[out_m], shifts=[out_s],
                geometry={"NumInputs": n_in, "NumHidden": n_hid, "TimeSteps": steps,
                          "InputMultipliers": im, "InputShifts": ish,
                          "RecurrentMultipliers": rm, "RecurrentShifts": rsh,
                          "ForgetCellMultiplier": fc_m, "ForgetCellShift": fc_s,
                          "InputCellMultiplier": ig_m, "InputCellShift": ig_s,
                          "CellTanhMultiplier": cell_tanh[0], "CellTanhShift": cell_tanh[1],
                          "CellClip": clip},
                sources=[source(x, label)]))
            continue

        if op.op in ("REDUCE_MAX", "ARG_MAX"):
            refuse_wide(label, op.op)
            x, ax, y = op.inputs[0], op.inputs[1], op.outputs[0]
            s_in, z_in = qparams(x, label)
            if T[ax].data is None:
                raise ValueError(f"{label}: the axes are not a constant")
            shape = list(T[x].shape)
            axes = sorted({int(v) % len(shape) for v in np.asarray(T[ax].data).reshape(-1)})
            if not axes or axes != list(range(axes[0], axes[-1] + 1)):
                raise ValueError(f"{label}: reducing over axes {axes} is not supported; only a contiguous run "
                                 "of axes")
            outer = int(np.prod(shape[:axes[0]]))
            middle = int(np.prod(shape[axes[0]:axes[-1] + 1]))
            inner = int(np.prod(shape[axes[-1] + 1:]))
            if op.op == "REDUCE_MAX":
                s_out, z_out = qparams(y, label)
                if np.float32(s_in) != np.float32(s_out) or z_in != z_out:
                    raise ValueError(f"{label}: a REDUCE_MAX that changes the grid is not supported "
                                     "(TFLite Micro refuses it too)")
                add_record(op, ti.OnnxQuantizedLayer(
                    op_type="ReduceMax", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                    output_scale=s_out, output_zp=z_out, output_name=T[y].name,
                    geometry={"Outer": outer, "Reduce": middle, "Inner": inner}, sources=[source(x, label)]))
                continue
            if len(axes) != 1:
                raise ValueError(f"{label}: ARG_MAX over {len(axes)} axes")
            if T[y].type not in (fb.INT32, fb.INT64):
                raise ValueError(f"{label}: output {T[y].name!r} is {T[y].type_name}, not int32 or int64")
            if y != model_out:
                raise ValueError(f"{label}: ARG_MAX must write the model's output; its indices are not an "
                                 "activation a later layer could read")
            if middle > 128:
                raise ValueError(f"{label}: ARG_MAX over {middle} values; the int8 output holds indices up to 127")
            add_record(op, ti.OnnxQuantizedLayer(
                op_type="ArgMax", name=name, input_name=T[x].name, input_scale=s_in, input_zp=z_in,
                output_scale=1.0, output_zp=0, output_name=T[y].name,
                geometry={"Outer": outer, "Axis": middle, "Inner": inner}, sources=[source(x, label)]))
            continue

        if op is detection:
            refuse_wide(label, DETECTION_POSTPROCESS)
            add_record(op, detection_record(op, name, label, T, det_heads, qparams, source))
            continue

        if op.op in ("QUANTIZE", "DEQUANTIZE"):
            raise ValueError(f"{label}: a {op.op} inside the graph (a change of grid between layers) is not "
                             "supported; only at a float input or output")
        raise ValueError(f"{label}: unsupported operator {op.op}")

    if not layers:
        raise ValueError("the model has no supported layers")
    if detection is not None:
        if layers[-1].op_type != "DetectionPostProcess":
            raise ValueError(f"{DETECTION_POSTPROCESS} is not the last layer")
    elif model_out not in origin or origin[model_out] != len(layers) - 1:
        raise ValueError("the model's output is not written by its last layer")
    ti.unique_names(layers)
    ti.set_model_input_size(layers, int(np.prod(T[model_in].shape)))
    return layers


transpose_canonical = ti.transpose_canonical

def model_io(model) -> dict:
    """The tensors at the model's boundary: whether the input / output are
    float (behind QUANTIZE / DEQUANTIZE) and their int8 grids."""
    m = model if isinstance(model, fb.TfliteModel) else fb.read_tflite(model)
    return {"float_input": m.tensors[m.inputs[0]].type == fb.FLOAT32,
            "float_output": m.tensors[m.outputs[0]].type == fb.FLOAT32}


def import_tflite_model(model_path: str, weights_path: str, namespace: str,
                        meta: Optional[dict] = None) -> list:
    """Parse a .tflite model and write its weights.hpp. Returns the records.
    Refuses, or for a 16x8 layer or an SVDF warns about, a layer whose int32
    accumulator some input overflows, as the code generator does."""
    layers = parse_tflite_model(model_path)
    cg.check_weighted_sums(layers)
    ti.emit_weights_header(weights_path, namespace, layers, meta, generator=GENERATOR)
    return layers


def import_tflite_model_with_code(model_path: str, weights_path: str, model_header_path: str,
                                  namespace: str, alignment: int = 4, in_place: bool = True,
                                  int4_dense: bool = False, int4_conv: bool = False,
                                  nested_namespace: Optional[str] = None, streaming: bool = False,
                                  palette_bits: Optional[int] = None, palette_per_channel: bool = True,
                                  weights_blob: bool = False, trainable: Optional[dict] = None,
                                  train_value_type: str = "float", adapt: Optional[list] = None,
                                  adapt_pixel_step: int = 1, overlap=True, overlap_band_rows: int = 1,
                                  lut_palettes: bool = True, uncertainty: bool = False,
                                  fomo: Optional[int] = None, row_stream=False,
                                  reconstruction: bool = False, include_dir: str = ""):
    """Parse a .tflite model and write weights.hpp and model.hpp. Returns
    (layers, GeneratedModel). int4_dense / int4_conv requantize those layers'
    weights to packed int4 as for an ONNX model (the result then no longer
    matches TFLM bit for bit). palette_bits stores the weight layers as
    palettized int8 (qpalette.hpp), still bit-exact with TFLM when every
    output channel already holds at most 2^palette_bits distinct codes (a
    weight-clustered model), and otherwise clustered first. streaming:
    model.hpp runs the model one input frame per step() call (see the code
    generator's plan_stream). weights_blob: model.hpp keeps no trained value
    and binds them from a weight blob (GeneratedModel.blob). trainable:
    layers to train on the device, with a generated backward() (see the code
    generator's plan_training). adapt: convolution and depthwise layers to
    adapt at test time, with generated calibrate() and forwardAdapted() (see
    the code generator's plan_adaptation). overlap: let convolutions and
    pools write their output over an input that dies with them (see the code
    generator's plan_memory and cpp/qoverlap.hpp); "all" also depthwise and
    pointwise layers, run in bands of overlap_band_rows output rows
    (cpp/qbanded.hpp). lut_palettes: a weight layer whose weights the model
    stores compressed (TFLite Micro's LUT method) runs palettized with the
    same index width; False stores them decoded (see the code generator's
    emit_model_header). uncertainty: also write modelUncertainty(), the
    output's uncertainty score (cpp/quncertainty.hpp). fomo: the output is a
    per-cell class map; also write ModelFomoDecoder (cpp/qfomo.hpp) keeping
    at most fomo detections. row_stream: run the first layers as one
    row-streamed stage, whose activations never exist in full (True picks
    the stage that gives the smallest arena; see the code generator's
    emit_model_header and cpp/qrowband.hpp). reconstruction: the model is an
    autoencoder; also write modelReconstructionError(), the root mean squared
    error between its input and its output (cpp/qanomaly.hpp). include_dir:
    "tinymind" includes the library as <tinymind/...> (see the code
    generator's emit_model_header)."""
    # Not import_tflite_model(): emit_model_header() checks the sums too, and
    # one import should warn once.
    layers = parse_tflite_model(model_path)
    ti.emit_weights_header(weights_path, namespace, layers, generator=GENERATOR)
    # A 16x8 model's records carry their int16 grids; generate them as such.
    bits = 16 if layers[0].activation_bits == 16 else 8
    generated = cg.emit_model_header(model_header_path, namespace, layers, os.path.basename(weights_path),
                                     activation_bits=bits,
                                     alignment=alignment, in_place=in_place, int4_dense=int4_dense,
                                     int4_conv=int4_conv, nested_namespace=nested_namespace,
                                     generator=GENERATOR, streaming=streaming, palette_bits=palette_bits,
                                     palette_per_channel=palette_per_channel, weights_blob=weights_blob,
                                     trainable=trainable, train_value_type=train_value_type,
                                     adapt=adapt, adapt_pixel_step=adapt_pixel_step, overlap=overlap,
                                     overlap_band_rows=overlap_band_rows, lut_palettes=lut_palettes,
                                     uncertainty=uncertainty, fomo=fomo, row_stream=row_stream,
                                     reconstruction=reconstruction, include_dir=include_dir)
    return layers, generated


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Import an int8 .tflite model into tinymind: write weights.hpp "
                                             "and model.hpp (layers, arena plan, forward()).")
    ap.add_argument("model", help="the .tflite file")
    ap.add_argument("--namespace", required=True, help="C++ namespace for the generated model")
    ap.add_argument("--out-dir", default=".", help="where to write the headers (default: .)")
    ap.add_argument("--weights", default="weights.hpp", help="weights header file name")
    ap.add_argument("--model-header", default="model.hpp", help="model header file name")
    ap.add_argument("--alignment", type=int, default=4, help="arena alignment in bytes")
    ap.add_argument("--int4-dense", action="store_true", help="requantize dense layers to packed int4")
    ap.add_argument("--int4-conv", action="store_true", help="requantize convolutions to packed int4")
    ap.add_argument("--palette-bits", type=int, default=None,
                    help="store the weight layers as BITS-bit indices into int8 value tables (1 to 7), "
                         "clustering each output channel's codes when they take more values")
    ap.add_argument("--palette-per-tensor", action="store_true",
                    help="with --palette-bits, one value table per layer instead of one per output channel")
    ap.add_argument("--weights-blob", action="store_true",
                    help="keep no trained value in model.hpp: it binds them at run time from a weight blob, "
                         "written to --blob")
    ap.add_argument("--blob", default="weights.bin", help="weight blob file name (default: weights.bin)")
    ap.add_argument("--blob-for", default=None, metavar="HASH",
                    help="write only the weight blob, for code generated with --weights-blob whose "
                         "kModelLayoutHash is HASH (refused when this model's architecture differs)")
    ap.add_argument("--model-version", type=lambda v: int(v, 0), default=0,
                    help="the model version stored in the blob's header")
    ap.add_argument("--streaming", action="store_true",
                    help="write step(), which takes one input frame per call, instead of forward()")
    ap.add_argument("--nested-namespace", default=None,
                    help="put the model in NAMESPACE::NESTED (to share one weights header between two models)")
    ap.add_argument("--train", action="append", default=None, metavar="LAYER=WHAT",
                    help="train LAYER on the device: WHAT is bias, weights, or a comma-separated list of output "
                         "channels (their weights and every bias); model.hpp then has a backward(). Repeatable")
    ap.add_argument("--train-value-type", default="float", metavar="TYPE",
                    help="the type backward() computes deltas in: float (default), double, or qI.F, a signed "
                         "fixed-point QValue of 16 or 32 bits such as q12.20 (no floating point on the target)")
    ap.add_argument("--adapt", action="append", default=None, metavar="LAYER[,LAYER...]",
                    help="adapt these convolution or depthwise layers at test time (cpp/qtta.hpp): model.hpp "
                         "then has calibrate(), initAdaptation() and forwardAdapted(). Repeatable")
    ap.add_argument("--adapt-pixel-step", type=int, default=1, metavar="N",
                    help="with --adapt, take the statistics from every N-th output pixel (default: 1)")
    ap.add_argument("--no-overlap", action="store_true",
                    help="keep every layer's output apart from its input in the arena (by default a convolution "
                         "or pool whose input dies with it may write over that input)")
    ap.add_argument("--overlap-all", action="store_true",
                    help="also let depthwise and pointwise layers write over their dying input, running them in "
                         "bands of rows (smaller arena, slower layers; see cpp/qbanded.hpp)")
    ap.add_argument("--overlap-band-rows", type=int, default=1, metavar="N",
                    help="with --overlap-all, output rows per band (default: 1)")
    ap.add_argument("--row-stream", nargs="?", const="auto", default=None, metavar="N",
                    help="run the first layers as one row-streamed stage (cpp/qrowband.hpp), whose activations "
                         "live in windows of a few rows: smaller arena, slower layers. Without N, the stage "
                         "that gives the smallest arena; with N, the first N layers")
    ap.add_argument("--uncertainty", action="store_true",
                    help="also write modelUncertainty(output, predicted), the output's uncertainty score "
                         "(cpp/quncertainty.hpp): the largest probability turned around after a softmax, "
                         "the gap between the two largest outputs turned around otherwise")
    ap.add_argument("--fomo", type=int, default=None, metavar="N",
                    help="the output is a per-cell softmax over classes (FOMO; class 0 background): also write "
                         "ModelFomoDecoder (cpp/qfomo.hpp), which turns it into at most N centroid detections")
    ap.add_argument("--reconstruction", action="store_true",
                    help="the model is an autoencoder: also write modelReconstructionError(input, output), the "
                         "root mean squared error between its input and its output (cpp/qanomaly.hpp), as an "
                         "anomaly score")
    ap.add_argument("--decode-luts", action="store_true",
                    help="store weights the model keeps LUT-compressed (TFLite Micro's DECODE) as plain int8 "
                         "instead of palettized: more flash, but those convolutions may then overlap their "
                         "input in the arena")
    ap.add_argument("--include-dir", default="", metavar="DIR",
                    help="include the library's headers as <DIR/name.hpp>: 'tinymind' for a project that has the "
                         "tinymind/ directory on its include path and not the headers' own")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    adapt = [n for item in args.adapt for n in item.split(",") if n] if args.adapt else None
    trainable = cg.parse_train_args(args.train) if args.train else None
    palette_per_channel = not args.palette_per_tensor
    if args.blob_for is not None:
        layers = parse_tflite_model(args.model)
        blob = cg.weights_blob(layers, args.palette_bits, palette_per_channel, model_version=args.model_version,
                               layout_hash=int(args.blob_for, 0))
        with open(os.path.join(args.out_dir, args.blob), "wb") as f:
            f.write(blob.data)
        print(f"{args.blob}: {len(blob.data)} bytes for layout {blob.layout_hash:#010x}, "
              f"model version {blob.model_version}")
        return 0
    layers, gen = import_tflite_model_with_code(
        args.model, os.path.join(args.out_dir, args.weights), os.path.join(args.out_dir, args.model_header),
        args.namespace, alignment=args.alignment, int4_dense=args.int4_dense, int4_conv=args.int4_conv,
        nested_namespace=args.nested_namespace, streaming=args.streaming, palette_bits=args.palette_bits,
        palette_per_channel=palette_per_channel, weights_blob=args.weights_blob, trainable=trainable,
        train_value_type=args.train_value_type, adapt=adapt, adapt_pixel_step=args.adapt_pixel_step,
        overlap=False if args.no_overlap else ("all" if args.overlap_all else True),
        overlap_band_rows=args.overlap_band_rows, lut_palettes=not args.decode_luts,
        uncertainty=args.uncertainty, fomo=args.fomo, reconstruction=args.reconstruction,
        include_dir=args.include_dir,
        row_stream=(False if args.row_stream is None
                    else (True if args.row_stream == "auto" else int(args.row_stream))))
    if gen.blob is not None:
        blob = cg.weights_blob(layers, args.palette_bits, palette_per_channel, model_version=args.model_version)
        with open(os.path.join(args.out_dir, args.blob), "wb") as f:
            f.write(blob.data)
        print(f"{args.blob}: {len(blob.data)} bytes, layout hash {blob.layout_hash:#010x}")
    print(f"{len(layers)} layers: {[l.op_type for l in layers]}")
    print(f"input {gen.input_size} values, output {gen.output_size}, arena {gen.plan.arena_size} B "
          f"(unshared {gen.plan.unshared_size} B), weights {gen.weight_bytes} B")
    luts = sum(1 for l in layers if l.weight_lut_bits is not None)
    if luts:
        print(f"LUT-compressed weight layers: {luts}, {len(gen.palette_layers)} of them run palettized")
    if gen.train is not None:
        print(f"trainable: backward() from layer {gen.train.logits} down to layer {gen.train.first}, "
              f"{gen.train.delta_size} delta values of scratch")
    if gen.row_stream:
        print(f"row-streamed stage: layers 0 to {gen.row_stream - 1}, windows of "
              f"{[gen.row_windows[j] for j in sorted(gen.row_windows)]} rows")
    if gen.stream is not None:
        print(f"streaming: one {gen.input_size}-value frame per step(), window {gen.stream.frames[-1]} frames, "
              f"state {gen.stream.state_size} B, output valid from frame {gen.stream.receptive_frames}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
