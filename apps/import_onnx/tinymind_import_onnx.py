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

ONNX Runtime PTQ -> tinymind int8 importer (Phase 15).

Reads a model quantized by onnxruntime.quantization.quantize_static and emits
a tinymind-format weights.hpp. Both of ONNX Runtime's output formats are read:

  QDQ (ONNX Runtime's default): float Conv / Gemm / MatMul nodes whose inputs
      come from DequantizeLinear and whose outputs feed QuantizeLinear. The
      int8 weights, int32 biases and every (scale, zero_point) are read from
      those Q/DQ nodes.
  QOperator: QLinearConv / QGemm / QLinearMatMul (+ QLinearAdd bias) /
      QLinearSigmoid / QLinearAdd / QLinearAveragePool /
      QLinearGlobalAveragePool / QLinearSoftmax nodes that carry the same
      values as inputs, and MaxPool on the int8 tensor.

Mapping onto tinymind's int8 layers:

    Conv (group 1, dilation 1)  -> QConv2D, or QConv2DPerChannel when the
                                   weights are quantized per output channel
    Conv with group = channels  -> QDepthwiseConv2D (one filter per channel,
      (depthwise, multiplier 1)    weights [C][KH][KW], one requantizer per
                                   channel)
    ConvTranspose (QDQ, group 1, explicit pads, output_padding)
                                -> QConvTranspose2D
    Conv with dilations, or with group other than 1 and depthwise (a grouped
      convolution, a depthwise one with a depth multiplier, a dilated one)
                                -> QConv2DGeneral (OHWI weights over C / group
                                   input channels per filter)
    MaxPool (pads, auto_pad)    -> QMaxPool2D (padded taps are no taps);
                                   input and output share one grid
    AveragePool with padding and count_include_pad = 0 (the default)
                                -> an "AvgPool2D" record: QAvgPool2D's padded
                                   form, each window divided by its own tap
                                   count; input and output share one grid
    AveragePool / GlobalAveragePool (unpadded, or count_include_pad = 1),
    ReduceMean over H and W
                                -> an "AveragePool" record: a QDepthwiseConv2D
                                   whose weights are all AVG_POOL_WEIGHT (less
                                   for a window past 131,586 taps) and
                                   whose requantizer scales the window sum by
                                   input_scale / (weight * area *
                                   output_scale), so the
                                   average and the change of grid ONNX Runtime
                                   gives the output round once (QAvgPool2D and
                                   QGlobalAvgPool2D keep the input's grid)
    Add of two activations      -> an "Add" record with both inputs' (scale,
                                   zero_point), for QAdd (buildQAddParams)
    Gemm / MatMul [+ Add bias]  -> QDense, or (per channel) QConv2DPerChannel
                                   with a 1x1 kernel over a 1x1xN input,
                                   which is a dense layer with one
                                   requantizer per output
    Sub (ONNX Runtime leaves it in float between DequantizeLinear inputs
      and a QuantizeLinear)     -> a "Sub" record for QSubBroadcast (TFLite's
                                   integer SUB, within one step), or a
                                   "Lookup" table for a scalar constant
    Max / Min (float, as Sub)   -> a "Maximum" / "Minimum" record on the
                                   output's grid, behind a "Lookup" table
                                   for each activation on another grid;
                                   quantizing keeps the order of two values,
                                   so this is exact
    PRelu (float, constant slope) -> a "PRelu" record for QPRelu
    LeakyRelu / QLinearLeakyRelu -> a 256-entry table of ONNX Runtime's float
                                   evaluation
    Elu (any alpha)             -> the same
    Pad (constant)              -> a "Pad" record for QPad
    Resize (nearest)            -> a "ResizeNearest" record carrying ONNX
                                   Runtime's index for each output row and
                                   column (every coordinate transformation
                                   and rounding mode), exact
    Resize (linear, QDQ form)   -> a "ResizeBilinear" record for TFLite's
                                   integer kernel, within one step
    Split / Slice (one axis)    -> "Slice" records for QSlice
    Transpose                   -> a "Transpose" record for QTranspose
    MatMul of two activations / QLinearMatMul with an activation B
                                -> a "BatchMatMul" record for QBatchMatMul
                                   (TFLite's integer BATCH_MATMUL, within
                                   one step), with Transpose records that
                                   move a 4-D operand with channels to
                                   NCHW and the result back to NHWC
    ReduceMax (float, a grid of its own) -> a "ReduceMax" record on the
                                   input's grid and a "Lookup" table onto
                                   the output's, exact
    ArgMax (the model's output) -> an "ArgMax" record for QArgMax, exact
      (the axes of a 4-D map mapped from NCHW to tinymind's NHWC; a move
      whose QuantizeLinear changes the grid is followed by a "Lookup"
      requantization table, and the integer shape arithmetic torch exports
      for pads and sizes is folded first)
    Relu / Sigmoid / Tanh / Softmax -> activation-only records carrying the
                                   input and output (scale, zero_point) the
                                   graph uses (build the int8 LUTs from them)
    Flatten / Reshape-to-2D / Identity -> no layer; a dense layer fed by a
                                   flattened NCHW tensor gets its weight
                                   columns permuted to tinymind's NHWC order

Layouts emitted: conv weights OHWI [F][KH][KW][C] (ONNX stores OIHW), dense
weights [out][in] (MatMul stores [in][out]), int32 biases at scale
input_scale * weight_scale. Feed the network NHWC input (ONNX models take
NCHW). ONNX Runtime fuses a Relu that follows a Conv or Gemm into that
layer's output range: the output zero point sits at the bottom of the int8
range, so the requantizer's clamp applies the Relu and no separate layer is
emitted.

Every layer must read the model's input or an earlier layer's output, in the
(scale, zero_point) that layer wrote it in; each record's `sources` lists the
layers it reads (-1 for the model's input), which is all a residual network
needs to wire its buffers.

Anything else is refused with ValueError rather than skipped: an op this
module does not map, a weight zero point other than 0 (tinymind weights are
symmetric), uint8 tensors, a group that does not divide the channels,
dilated pooling, ceil_mode average pooling with
count_include_pad = 1, a padding of a whole pooling window, a padded
count_include_pad = 0 AveragePool that changes the grid, Gemm with transA /
alpha / beta other than the defaults, an Add or Mul broadcast other than a
scalar or a [1, C, 1, 1] vector, a Softmax
over another axis than the last, a compute layer whose output is not
quantized, and a tensor requantized between two layers.

The onnx package is imported lazily inside parse_onnx_model, so the emitter
half of this module works without it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


# ----------------------------------------------------------------------------
# Shared helpers (mirror tinymind_import.py / cpp/qaffine.hpp).
# ----------------------------------------------------------------------------


def lround(x: float) -> int:
    """std::lround semantics: ties round away from zero."""
    if x < 0.0:
        return -lround(-x)
    whole = math.floor(x)
    return int(whole) + (1 if x - whole >= 0.5 else 0)  # x + 0.5 would itself round


def quantize_multiplier(ratio: float) -> tuple[int, int]:
    """Mirror cpp/qaffine.hpp::quantizeMultiplier (and tinymind_import.py).

    Decomposes a positive ratio into the Q0.31 (multiplier, shift) pair a
    Requantizer takes. shift > 0 right-shifts after the multiply; shift < 0
    left-shifts before it. The pair always satisfies -31 <= shift <= 31.
    """
    if ratio == 0.0:
        return 0, 0
    mantissa, exponent = math.frexp(ratio)
    q = lround(mantissa * float(1 << 31))
    if q == (1 << 31):
        q >>= 1
        exponent += 1
    shift = -int(exponent)
    if shift > 31:
        return 0, 0
    return int(q), max(shift, -31)


COPYRIGHT_BLOCK = """/**
* Copyright (c) 2026 Dan McLeran
*
* GENERATED FILE - do not edit by hand. Regenerate via tinymind_import_onnx.
*/"""


def copyright_block(generator: str = "tinymind_import_onnx") -> str:
    """COPYRIGHT_BLOCK naming the tool that writes the file."""
    return COPYRIGHT_BLOCK.replace("tinymind_import_onnx.", generator + ".")


# ----------------------------------------------------------------------------
# Parsed model representation.
# ----------------------------------------------------------------------------


@dataclass
class OnnxQuantizedLayer:
    """One tinymind layer recovered from a quantized ONNX graph.

    op_type      : "Conv" / "DepthwiseConv" / "Dense" for weight layers;
                   "AveragePool" for an average pool, weighted like a
                   depthwise convolution (every weight AVG_POOL_WEIGHT,
                   weight scale 1 / (AVG_POOL_WEIGHT * window area));
                   "MaxPool" and "Add" (two inputs);
                   "Relu" / "Sigmoid" / "Tanh" / "Softmax" / "HardSigmoid" /
                   "HardSwish" / "Gelu" / "Elu" for activation-only records.
    name         : C++-safe layer name (from the ONNX node name).
    input_name / output_name : ONNX tensor names of the quantized input and
                   output.
    input_scale / input_zp / output_scale / output_zp : per-tensor
                   activation quantization.
    weight       : int8 numpy array in tinymind layout -- OHWI
                   [F][KH][KW][C] for Conv, [C][KH][KW] for DepthwiseConv
                   and AveragePool, [out][in] for Dense.
    weight_scales: one scale per output channel when per_channel, else a
                   single-element list. weight_scale is weight_scales[0].
    bias         : int32 numpy array at scale input_scale * weight_scales[o],
                   or None.
    multipliers / shifts : the Requantizer (multiplier, shift) per output
                   channel (one entry when per-tensor), for ratio
                   input_scale * weight_scale / output_scale.
    geometry     : Conv, DepthwiseConv and AveragePool: H, W, C, KH, KW,
                   StrideH, StrideW, F (= C for the last two), PadTop,
                   PadBottom, PadLeft, PadRight, OutH, OutW. MaxPool: H, W,
                   C, KH, KW, StrideH, StrideW, OutH, OutW.
                   Dense: NumInputs, NumOutputs.
    input_b_name / input_b_scale / input_b_zp : an Add's second input.
    sources      : the index of the layer each input comes from (input, then
                   input_b for an Add); -1 for the model's input.
    act_min / act_max : the output clamp of a requantizing layer (Conv,
                   DepthwiseConv, Dense, Add, AvgPool2D), -128 / 127 unless a
                   fused activation narrows it (TFLite's fused RELU / RELU6).
    lut          : Sigmoid / Tanh only: the 256 outputs, indexed by input + 128,
                   when the source runtime defines them (TFLite's fixed-point
                   kernels) rather than tinymind's float-built tables.
    lut_single   : with lut, the outputs when the source runtime rounds its
                   int32 rescaling once (TINYMIND_SINGLE_ROUNDING=1), or None
                   where they are the same.
    beta         : Softmax only: the softmax's beta.
    time_weight  : SVDF only: the time weights, [filters][memory], int8 or
                   int16 (the type of the layer's state).
    activation_bits : 8, or 16 for a record of a 16x8 model whose int16
                   grids, clamps and int64 (or int32) biases come from the
                   source (the TFLite importer's), not from widening an int8
                   record; multipliers / shifts then hold the source runtime's
                   own parameters (for Sigmoid / Tanh, TFLite Micro's input
                   multiplier and shift).
    weight_lut_bits : Conv, DepthwiseConv and Dense: the index width (1 to 7)
                   when the source stored the weights as a lookup table
                   (TFLite Micro's DECODE LUT compression), else None. The
                   code generator then emits palettized layers with that
                   index width when the codes fit it losslessly.
    weight_lut_per_channel : with weight_lut_bits, whether the source kept
                   one value table per channel (True) or one for the tensor.
    model_input_size : on a layer that reads the model's input, how many
                   values the input has, for layers whose geometry does not
                   say it (a table, a concatenation).
    """

    op_type: str
    name: str
    input_name: str
    input_scale: float
    input_zp: int
    output_scale: float
    output_zp: int
    output_name: str = ""
    weight: object = None
    weight_scale: float = 0.0
    weight_scales: list = field(default_factory=list)
    per_channel: bool = False
    bias: object = None
    bias_scale: float = 0.0
    multipliers: list = field(default_factory=list)
    shifts: list = field(default_factory=list)
    geometry: dict = field(default_factory=dict)
    input_b_name: str = ""
    input_b_scale: float = 0.0
    input_b_zp: int = 0
    sources: list = field(default_factory=list)
    act_min: int = -128
    act_max: int = 127
    lut: object = None
    lut_single: object = None   # lut with one rounding, where it differs
    beta: float = 1.0
    inputs: list = field(default_factory=list)   # Concat: (name, scale, zero point) per input
    activation_bits: int = 8
    time_weight: object = None   # SVDF only: the time weights [filters][memory], int8 or int16
    weight_lut_bits: object = None   # Conv / DepthwiseConv / Dense: the source's LUT index width
    weight_lut_per_channel: bool = True
    model_input_size: object = None   # the model's input values, on the layers that read them


def set_model_input_size(layers: list, size: int) -> None:
    for layer in layers:
        if -1 in layer.sources:
            layer.model_input_size = size


# The weight an average pool's depthwise record gives every tap. With weight
# 1 the requantizer's ratio, about 1 / area, is often above 1/4: its shift is
# then 0 or 1, and the requantizer's rounding doubling multiply rounds the
# result to half a step before the shift rounds it again (round(round(x / 2)
# / 2) is not round(x / 4)). A weight of 64 puts the ratio below 1/4, where
# the multiply is exact for power-of-two areas and rounds at 2^-31 for the
# others, so the average rounds once. The window sum is at most
# area * 255 * weight, which with 64 fits int32 up to 131,586 taps; a larger
# window takes a smaller weight (avg_pool_weight).
AVG_POOL_WEIGHT = 64


def avg_pool_weight(area: int) -> int:
    """The tap weight of an average pool over area taps: AVG_POOL_WEIGHT, or
    the largest power of two whose window sum fits int32 for any input. The
    ratio of a window that large is far below 1/4 with any weight. Past
    8,421,504 taps not even weight 1 fits, which raises."""
    weight = AVG_POOL_WEIGHT
    while weight and area * 255 * weight >= 1 << 31:
        weight //= 2
    if not weight:
        raise ValueError(f"an average pool over {area} values is not supported: its sum can overflow int32")
    return weight


def sanitize(name: str) -> str:
    """Map an ONNX name to a C++ identifier: "/0/Conv", the first layer of a
    PyTorch nn.Sequential, is layer_0_Conv."""
    out = []
    for ch in name:
        out.append(ch if ((ch.isascii() and ch.isalnum()) or ch == "_") else "_")
    text = "".join(out).strip("_")
    if not text:
        return "layer"
    return f"layer_{text}" if text[0].isdigit() else text


def unique_names(layers: list) -> None:
    """Renames layers so that no two have the same C++ name: "fc.1" and
    "fc_1" are both fc_1, and the second becomes fc_1_2."""
    taken = {sanitize(layer.name) for layer in layers}
    seen = set()
    for layer in layers:
        name = sanitize(layer.name)
        if name in seen:
            k = 2
            while f"{name}_{k}" in taken:
                k += 1
            name = f"{name}_{k}"
            taken.add(name)
            layer.name = name
        seen.add(name)


def bias_to_int32(real: float, scale: float, name: str, channel: int) -> int:
    """A bias on the accumulator's grid. Raises when it does not fit int32,
    which takes weights that are nearly zero next to the bias: the scale is
    input scale * weight scale. Clamping it would import a layer whose output
    is wrong for every input.

    A bias that the source model stores at the int32 limit can come back a
    little past it, because a DequantizeLinear's scale is a float32. That
    much is clamped."""
    q = lround(real / scale)
    if abs(q) > (1 << 31) + (1 << 9):
        raise ValueError(f"{name}: the bias of output channel {channel} ({real:g}) does not fit int32 at scale "
                         f"{scale:g}; the layer's weights are too small next to it")
    return max(-(1 << 31), min((1 << 31) - 1, q))


def _finish_weight_layer(op_type, name, input_name, input_scale, input_zp,
                         output_name, output_scale, output_zp,
                         weight_q, weight_scales, bias_float, geometry):
    """Common tail: quantize the bias, build requantizers, fill the record."""
    import numpy as np

    out_channels = weight_q.shape[0]
    scales = [float(s) for s in weight_scales]
    per_channel = len(scales) > 1
    if per_channel and len(scales) != out_channels:
        raise ValueError(f"{name}: {len(scales)} weight scales for {out_channels} output channels")
    channel_scales = scales if per_channel else scales * out_channels

    bias_q = None
    if bias_float is not None:
        bias_float = np.asarray(bias_float, dtype=np.float64).reshape(-1)
        if bias_float.shape[0] != out_channels:
            raise ValueError(f"{name}: bias has {bias_float.shape[0]} values for {out_channels} outputs")
        bias_q = np.array([bias_to_int32(b, input_scale * s, name, o)
                           for o, (b, s) in enumerate(zip(bias_float.tolist(), channel_scales))], dtype=np.int32)

    multipliers, shifts = [], []
    for s in (scales if per_channel else scales[:1]):
        m, sh = quantize_multiplier(input_scale * s / output_scale)
        multipliers.append(m)
        shifts.append(sh)

    return OnnxQuantizedLayer(
        op_type=op_type, name=name, input_name=input_name,
        input_scale=input_scale, input_zp=input_zp,
        output_scale=output_scale, output_zp=output_zp, output_name=output_name,
        weight=weight_q.astype(np.int8), weight_scale=scales[0], weight_scales=scales,
        per_channel=per_channel, bias=bias_q, bias_scale=input_scale * scales[0],
        multipliers=multipliers, shifts=shifts, geometry=geometry)

# Operators that treat every value of a [N, C, L] tensor alike, or take a
# constant that broadcasts to it.
_ONE_D_ELEMENTWISE = ("QuantizeLinear", "DequantizeLinear", "Identity", "Relu", "Sigmoid", "Tanh", "HardSigmoid",
                      "HardSwish", "LeakyRelu", "Elu", "Gelu", "Clip", "Add", "Sub", "Mul", "Max", "Min", "PRelu",
                      "QLinearAdd", "QLinearMul", "QLinearSigmoid", "QLinearLeakyRelu", "QLinearConcat", "Concat",
                      "Split", "Slice", "Pad", "Softmax", "QLinearSoftmax", "ReduceMean", "ReduceMax",
                      "GlobalAveragePool", "QLinearGlobalAveragePool")
_ONE_D_POOLS = ("MaxPool", "AveragePool", "QLinearAveragePool")


def one_d_to_maps(graph, inits: dict, shapes: dict, folded: set) -> None:
    """Turns the 1D operators of a graph (PyTorch's Conv1d, MaxPool1d, ...)
    into 2D ones over maps of height 1, which is how tinymind runs them: each
    [N, C, L] tensor becomes [N, C, 1, L] in `shapes`, and each operator that
    reads one gets its kernel, pads and axes for four dimensions. Edits the
    nodes and the constants in place; `folded` are the tensors whose nodes
    were evaluated already. Raises ValueError for an operator with
    no such form. A graph without 1D operators stays as it is."""
    import numpy as np
    import onnx

    made_by = {out: node for node in graph.node for out in node.output}

    def label(node):
        return sanitize(node.name if node.name else node.output[0])

    def constant(tensor):
        """The initializer behind a tensor, through a DequantizeLinear."""
        while tensor not in inits and tensor in made_by and made_by[tensor].op_type in ("DequantizeLinear", "Identity"):
            tensor = made_by[tensor].input[0]
        return tensor if tensor in inits else None

    def weight(node):
        index = {"Conv": 1, "ConvTranspose": 1, "QLinearConv": 3}.get(node.op_type)
        name = constant(node.input[index]) if index is not None else None
        return name if name is not None and np.ndim(inits[name]) == 3 else None

    def attribute(node, name):
        return next((onnx.helper.get_attribute_value(a) for a in node.attribute if a.name == name), None)

    def set_attribute(node, name, value):
        kept = [a for a in node.attribute if a.name != name]
        del node.attribute[:]
        node.attribute.extend(kept + [onnx.helper.make_attribute(name, value)])

    def is_one_d(node):
        return weight(node) is not None or (node.op_type in _ONE_D_POOLS
                                            and len(attribute(node, "kernel_shape") or []) == 1)

    if not any(is_one_d(node) for node in graph.node):
        return

    def set_input(node, index, values):
        name = f"{node.output[0]}::input{index}"
        inits[name] = np.asarray(values, dtype=np.int64)
        node.input[index] = name

    def new_axis(axis):
        return {0: 0, 1: 1, 2: 3}[int(axis) % 3]

    def axes_input(node, index):
        """Maps the axes in a constant input, or in the attribute of older
        opsets."""
        if len(node.input) > index and node.input[index]:
            if node.input[index] not in inits:
                raise ValueError(f"{label(node)}: the axes must be constant")
            axes = np.asarray(inits[node.input[index]]).reshape(-1)
            set_input(node, index, [new_axis(v) for v in axes])
        elif attribute(node, "axes") is not None:
            set_attribute(node, "axes", [new_axis(v) for v in attribute(node, "axes")])
        else:
            return False
        return True

    maps = set()
    for name, shape in shapes.items():
        if len(shape) == 3:
            maps.add(name)
            shape.insert(2, 1)

    for node in graph.node:
        op = node.op_type
        if is_one_d(node):
            data = node.input[0]
            if data not in maps:
                raise ValueError(f"{label(node)}: a 1D {op} reads a tensor that is not a [N, C, L] map; a 1D model's "
                                 "input has those three dimensions, and a tensor cannot be reshaped into one")
            name = weight(node)
            if name is not None:
                inits[name] = np.expand_dims(inits[name], 2)
            for key, fill in (("kernel_shape", 1), ("strides", 1), ("dilations", 1), ("output_padding", 0)):
                if attribute(node, key) is not None:
                    set_attribute(node, key, [fill] + list(attribute(node, key)))
            if attribute(node, "pads") is not None:
                begin, end = attribute(node, "pads")
                set_attribute(node, "pads", [0, begin, 0, end])
            maps.add(node.output[0])
            continue
        if node.output[0] in folded or not any(tensor in maps for tensor in node.input):
            continue
        if op == "Flatten":
            axis = attribute(node, "axis")
            set_attribute(node, "axis", 1 if axis is None else int(axis) % 3)
            continue
        if op == "Reshape":
            continue        # to 2D, or refused
        if op == "Squeeze":
            # [N, C, 1] to [N, C], as after a global pooling. A Flatten does
            # the same, and only a length of 1 can be squeezed.
            node.op_type = "Flatten"
            del node.input[1:]
            del node.attribute[:]
            set_attribute(node, "axis", 1)
            continue
        if op not in _ONE_D_ELEMENTWISE:
            raise ValueError(f"{label(node)}: {op} of a [N, C, L] map is not supported")
        if op in ("Add", "Sub", "Mul", "Max", "Min", "PRelu", "QLinearAdd", "QLinearMul"):
            for tensor in node.input:
                name = constant(tensor)
                if name is not None and np.ndim(inits[name]) in (2, 3):
                    inits[name] = np.expand_dims(inits[name], -2)
        elif op in ("Concat", "QLinearConcat", "Split"):
            set_attribute(node, "axis", new_axis(attribute(node, "axis") or 0))
        elif op in ("Softmax", "QLinearSoftmax"):
            set_attribute(node, "axis", new_axis(-1 if attribute(node, "axis") is None else attribute(node, "axis")))
        elif op in ("ReduceMean", "ReduceMax"):
            if not axes_input(node, 1):
                raise ValueError(f"{label(node)}: {op} over every axis of a [N, C, L] map is not supported")
            if 3 in reduced_axes(node, inits):
                # Over L: over H and L, the same values.
                both = sorted(set(reduced_axes(node, inits)) | {2})
                if len(node.input) > 1 and node.input[1]:
                    set_input(node, 1, both)
                else:
                    set_attribute(node, "axes", both)
            keep = attribute(node, "keepdims")
            if keep is not None and not keep:
                continue        # [N, C], not a map
        elif op == "Slice":
            if not axes_input(node, 3):
                raise ValueError(f"{label(node)}: a Slice without axes of a [N, C, L] map is not supported")
        elif op == "Pad":
            if len(node.input) > 3 and node.input[3]:
                axes_input(node, 3)
            elif len(node.input) > 1:
                if node.input[1] not in inits:
                    raise ValueError(f"{label(node)}: the pads must be constant")
                pads = [int(v) for v in np.asarray(inits[node.input[1]]).reshape(-1)]
                set_input(node, 1, pads[:2] + [0] + pads[2:5] + [0] + pads[5:])
            else:
                raise ValueError(f"{label(node)}: a Pad of a [N, C, L] map needs its pads as an input (opset 11 on)")
        maps.update(node.output)


def reduced_axes(node, inits: dict) -> list:
    """The axes of a ReduceMean or ReduceMax that gives them."""
    import numpy as np
    import onnx
    if len(node.input) > 1 and node.input[1]:
        return [int(v) for v in np.asarray(inits[node.input[1]]).reshape(-1)]
    return next(list(onnx.helper.get_attribute_value(a)) for a in node.attribute if a.name == "axes")


def parse_onnx_model(model_path: str) -> list[OnnxQuantizedLayer]:
    """Parse a QDQ- or QOperator-format quantized ONNX model.

    Returns the tinymind layers in execution order. Raises ValueError for
    anything that cannot be mapped exactly (see the module docstring); a
    layer is never dropped silently.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(model_path)
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    inits[node.output[0]] = numpy_helper.to_array(a.t)
    # A QuantizeLinear of a constant (ONNX Runtime quantizes a Constant node
    # at run time, as for an Add of a scalar) is a constant too: evaluate it
    # as ONNX Runtime does, rounding half to even, and saturating.
    for node in graph.node:
        if (node.op_type == "QuantizeLinear" and node.input[0] in inits and node.input[1] in inits
                and (len(node.input) < 3 or not node.input[2] or node.input[2] in inits)):
            scale = np.asarray(inits[node.input[1]], dtype=np.float32)
            if scale.size != 1:
                continue
            zp_arr = inits[node.input[2]] if len(node.input) > 2 and node.input[2] else np.int8(0)
            dtype = np.asarray(zp_arr).dtype
            info = np.iinfo(dtype)
            x = np.asarray(inits[node.input[0]], dtype=np.float32)
            q = np.rint(x / scale.reshape(())) + int(np.asarray(zp_arr).reshape(-1)[0])
            inits[node.output[0]] = np.clip(q, info.min, info.max).astype(dtype)

    folded = fold_shape_arithmetic(model, inits)

    producer = {}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for out in node.output:
            producer[out] = node
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)

    def attrs(node):
        return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}

    def scalar_scale(tensor, what):
        arr = np.asarray(inits[tensor], dtype=np.float64).reshape(-1)
        if arr.size != 1:
            raise ValueError(f"{what}: per-channel activation scale is not supported")
        return float(arr[0])

    def zero_point(tensor, what, allow_int32=False):
        if tensor is None or tensor == "":
            return np.zeros(1, dtype=np.int64)
        arr = np.asarray(inits[tensor])
        if arr.dtype == np.uint8:
            raise ValueError(f"{what}: uint8 tensors are not supported; quantize with "
                             "activation_type=QuantType.QInt8 and weight_type=QuantType.QInt8")
        if arr.dtype != np.int8 and not (allow_int32 and arr.dtype == np.int32):
            raise ValueError(f"{what}: unsupported zero-point type {arr.dtype}")
        return arr.astype(np.int64).reshape(-1)

    def node_label(node):
        return sanitize(node.name if node.name else node.output[0])

    # Shapes, tracked in ONNX's NCHW convention. flat_chw[t] = (C, H, W) when
    # tensor t is a flattened 4D tensor, so the dense layer it feeds can
    # permute its weight columns to tinymind's NHWC flattening order.
    shapes: dict[str, list] = {}
    flat_chw: dict[str, tuple] = {}
    for vi in graph.input:
        if vi.name in inits:
            continue
        dims = []
        for axis, d in enumerate(vi.type.tensor_type.shape.dim):
            if d.HasField("dim_value") and d.dim_value > 0:
                dims.append(d.dim_value)
            elif axis == 0:
                dims.append(1)      # the batch
            else:
                raise ValueError(f"model input {vi.name}: axis {axis} has no fixed size"
                                 f"{f' ({d.dim_param})' if d.dim_param else ''}; a tinymind model has one size. Fix "
                                 "the shape first, for example with onnxruntime.tools.make_dynamic_shape_fixed")
        shapes[vi.name] = dims
    if len(shapes) != 1:
        raise ValueError(f"the model has {len(shapes)} inputs ({', '.join(shapes)}); a tinymind model has one")
    if len(graph.output) != 1:
        raise ValueError(f"the model has {len(graph.output)} outputs ({', '.join(o.name for o in graph.output)}); a "
                         "tinymind model has one, its last layer's")
    one_d_to_maps(graph, inits, shapes, folded)

    def same_shape(dst, src):
        if src in shapes:
            shapes[dst] = list(shapes[src])
        if src in flat_chw:
            flat_chw[dst] = flat_chw[src]

    def channels_last(tensor):
        """The channel count C of a [C, H, W] map, flattened or not, whose
        values tinymind holds in another order than ONNX (H, W, C instead of
        C, H, W); None when the two orders are the same. The order depends on
        C and H * W only."""
        shape = shapes.get(tensor) or []
        chw = tuple(shape[1:]) if len(shape) == 4 else flat_chw.get(tensor)
        if chw is None or chw[0] == 1 or chw[1] * chw[2] == 1:
            return None
        return int(chw[0])

    def same_order(label, kind, a, b):
        """Refuses an element-wise op of two activations of one size whose
        values tinymind holds in different orders."""
        if channels_last(a) != channels_last(b):
            raise ValueError(f"{label}: a {kind} of a map, which tinymind holds in H, W, C order, and a tensor in "
                             "another order is not supported")

    def flatten_to_2d(dst, src):
        shape = shapes.get(src)
        if shape is None:
            raise ValueError(f"cannot flatten {src}: its shape is unknown")
        if len(shape) == 4:
            flat_chw[dst] = (shape[1], shape[2], shape[3])
        elif src in flat_chw:
            flat_chw[dst] = flat_chw[src]
        shapes[dst] = [shape[0], int(np.prod(shape[1:]))]

    def explicit_pads(a, label, h, w, kh, kw, strides):
        """ONNX pads [top, left, bottom, right] from a node's pads or
        auto_pad: SAME_UPPER puts the odd row or column of padding at the
        end (TensorFlow's SAME), SAME_LOWER at the start."""
        auto_pad = a.get("auto_pad", b"NOTSET")
        auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else auto_pad
        if auto_pad == "NOTSET":
            return list(a.get("pads", [0, 0, 0, 0]))
        if auto_pad == "VALID":
            return [0, 0, 0, 0]
        if auto_pad not in ("SAME_UPPER", "SAME_LOWER"):
            raise ValueError(f"{label}: auto_pad={auto_pad} is not supported")
        out = []
        for size, k, s in ((h, kh, strides[0]), (w, kw, strides[1])):
            total = max(((size + s - 1) // s - 1) * s + k - size, 0)
            small, large = total // 2, total - total // 2
            out.append((small, large) if auto_pad == "SAME_UPPER" else (large, small))
        return [out[0][0], out[1][0], out[0][1], out[1][1]]

    def conv_geometry(node, x_name, weight_oihw):
        """(geometry, output shape, depthwise) of a Conv. A dilated or grouped
        Conv (other than depthwise, one filter per channel, undilated) gets
        DilationH / DilationW / Groups in its geometry, for QConv2DGeneral."""
        a = attrs(node)
        group = a.get("group", 1)
        dh, dw = (list(a.get("dilations", [1, 1])) + [1, 1])[:2]
        strides = a.get("strides", [1, 1])
        x_shape = shapes.get(x_name)
        if x_shape is None or len(x_shape) != 4:
            raise ValueError(f"{node.name}: Conv input shape is unknown or not 4D")
        _, c, h, w = x_shape
        f, wc, kh, kw = weight_oihw.shape
        eh, ew = dh * (kh - 1) + 1, dw * (kw - 1) + 1     # the dilated kernel's extent
        pads = explicit_pads(a, node.name, h, w, eh, ew, strides)
        if group < 1 or c % group != 0 or f % group != 0 or wc * group != c:
            raise ValueError(f"{node.name}: weight {list(weight_oihw.shape)} and group={group} do not match "
                             f"{c} input channels")
        depthwise = group != 1 and group == c and f == c and (dh, dw) == (1, 1)
        oh = (h + pads[0] + pads[2] - eh) // strides[0] + 1
        ow = (w + pads[1] + pads[3] - ew) // strides[1] + 1
        if oh < 1 or ow < 1:
            raise ValueError(f"{node.name}: a {eh}x{ew} kernel does not fit its {h}x{w} input; the output is empty")
        geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                    "KernelHeight": kh, "KernelWidth": kw,
                    "StrideH": strides[0], "StrideW": strides[1], "NumFilters": f,
                    "PadTop": pads[0], "PadLeft": pads[1], "PadBottom": pads[2], "PadRight": pads[3],
                    "OutputHeight": oh, "OutputWidth": ow}
        if not depthwise and ((dh, dw) != (1, 1) or group != 1):
            geometry.update({"DilationH": dh, "DilationW": dw, "Groups": group})
        return geometry, [x_shape[0], f, oh, ow], depthwise

    def conv_transpose_geometry(node, x_name, weight_io):
        """(geometry, output shape) of a ConvTranspose: output size
        (in - 1) * stride + kernel - pad_begin - pad_end + output_padding, an
        output pixel reached from input pixel i through tap k at
        i * stride - pad_begin + k."""
        a = attrs(node)
        label = node_label(node)
        if a.get("group", 1) != 1:
            raise ValueError(f"{label}: grouped ConvTranspose is not supported")
        if any(d != 1 for d in a.get("dilations", [1, 1])):
            raise ValueError(f"{label}: dilated ConvTranspose is not supported")
        auto_pad = a.get("auto_pad", b"NOTSET")
        auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else auto_pad
        if auto_pad not in ("NOTSET", "VALID") or "output_shape" in a:
            raise ValueError(f"{label}: ConvTranspose with auto_pad or output_shape is not supported; "
                             "export explicit pads")
        x_shape = shapes.get(x_name)
        if x_shape is None or len(x_shape) != 4:
            raise ValueError(f"{label}: ConvTranspose input shape is unknown or not 4D")
        _, c, h, w = x_shape
        wc, f, kh, kw = weight_io.shape
        if wc != c:
            raise ValueError(f"{label}: weight has {wc} input channels, input has {c}")
        sh, sw = a.get("strides", [1, 1])
        pads = list(a.get("pads", [0, 0, 0, 0])) if auto_pad == "NOTSET" else [0, 0, 0, 0]
        opad = list(a.get("output_padding", [0, 0]))
        oh = (h - 1) * sh + kh - pads[0] - pads[2] + opad[0]
        ow = (w - 1) * sw + kw - pads[1] - pads[3] + opad[1]
        return {"InputHeight": h, "InputWidth": w, "InputChannels": c, "KernelHeight": kh, "KernelWidth": kw,
                "StrideH": sh, "StrideW": sw, "NumFilters": f, "PadTop": pads[0], "PadLeft": pads[1],
                "OutputHeight": oh, "OutputWidth": ow}, [x_shape[0], f, oh, ow]

    def pool_geometry(node, x_name, global_pool=False):
        """(geometry, output shape) of a pooling node, its padding in
        PadTop / PadLeft / PadBottom / PadRight."""
        a = attrs(node)
        label = node_label(node)
        x_shape = shapes.get(x_name)
        if x_shape is None or len(x_shape) != 4:
            raise ValueError(f"{label}: pooling input shape is unknown or not 4D")
        if a.get("channels_last", 0) != 0:
            raise ValueError(f"{label}: channels_last pooling is not supported")
        _, c, h, w = x_shape
        pads = [0, 0, 0, 0]
        if global_pool:
            kh, kw, sh, sw = h, w, 1, 1
        else:
            if any(d != 1 for d in a.get("dilations", [1, 1])):
                raise ValueError(f"{label}: dilated pooling is not supported")
            kh, kw = a["kernel_shape"]
            sh, sw = a.get("strides", [1, 1])
            pads = explicit_pads(a, label, h, w, kh, kw, (sh, sw))
            if a.get("ceil_mode", 0) != 0:
                # ceil_mode rounds the output size up, so the last window may
                # run past the padded input; ONNX Runtime (as PyTorch) drops a
                # window that would start in the end padding. The overhang is
                # more end padding, whose taps are no taps.
                for axis, (size, k, st) in enumerate(((h, kh, sh), (w, kw, sw))):
                    lo, hi = pads[axis], pads[axis + 2]
                    out = -(-(size + lo + hi - k) // st) + 1
                    if (out - 1) * st >= size + lo:
                        out -= 1
                    pads[axis + 2] = max(hi, (out - 1) * st + k - size - lo)
            if pads[0] >= kh or pads[2] >= kh or pads[1] >= kw or pads[3] >= kw:
                raise ValueError(f"{label}: a padding of a whole window or more is not supported")
        oh = (h + pads[0] + pads[2] - kh) // sh + 1
        ow = (w + pads[1] + pads[3] - kw) // sw + 1
        if oh < 1 or ow < 1:
            raise ValueError(f"{label}: a {kh}x{kw} window does not fit its {h}x{w} input; the output is empty")
        return {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                "KernelHeight": kh, "KernelWidth": kw, "StrideH": sh, "StrideW": sw,
                "NumFilters": c, "PadTop": pads[0], "PadLeft": pads[1], "PadBottom": pads[2], "PadRight": pads[3],
                "OutputHeight": oh, "OutputWidth": ow}, [x_shape[0], c, oh, ow]

    def oihw_to_ohwi(weight):
        return np.ascontiguousarray(np.transpose(weight, (0, 2, 3, 1)))

    def conv_weight(weight_oihw, depthwise):
        """(tinymind weight layout, record op_type) of a Conv's weights."""
        if depthwise:
            return np.ascontiguousarray(weight_oihw[:, 0, :, :]), "DepthwiseConv"
        return oihw_to_ohwi(weight_oihw), "Conv"

    def dense_from_out_in(weight_out_in, x_name, label):
        """Permute the input columns of a [out][in] dense weight from NCHW
        flattening order to NHWC when the input is a flattened 4D tensor."""
        x_shape = shapes.get(x_name)
        n_in = weight_out_in.shape[1]
        if x_shape is not None and int(np.prod(x_shape[1:])) != n_in:
            raise ValueError(f"{label}: dense layer expects {n_in} inputs, its input has shape {x_shape}")
        if x_name in flat_chw:
            c, h, w = flat_chw[x_name]
            if c * h * w != n_in:
                raise ValueError(f"{label}: flattened input {c}x{h}x{w} does not match {n_in} weights")
            # tinymind index (y*W + x)*C + ch  <-  ONNX index ch*H*W + y*W + x
            perm = np.arange(n_in).reshape(c, h, w).transpose(1, 2, 0).reshape(-1)
            weight_out_in = weight_out_in[:, perm]
        return np.ascontiguousarray(weight_out_in)

    def check_weight_zero_points(zp, label):
        if np.any(zp != 0):
            raise ValueError(f"{label}: weight zero point {zp.tolist()} is not 0; tinymind's int8 "
                             "layers use symmetric weights (quantize with weight_type=QuantType.QInt8, "
                             "which is symmetric)")

    def weight_scales_for(scales, axis, n_out, out_axis, label):
        scales = np.asarray(scales, dtype=np.float64).reshape(-1)
        if scales.size == 1:
            return [float(scales[0])]
        if axis != out_axis or scales.size != n_out:
            raise ValueError(f"{label}: per-channel weight scales must run along the output channels")
        return [float(s) for s in scales]

    layers: list[OnnxQuantizedLayer] = []

    # ---------------------------------------------------------------- QDQ
    def dq_source(tensor):
        """(quantized tensor, scale tensor, zp tensor, axis) for a DQ output."""
        node = producer.get(tensor)
        if node is None or node.op_type != "DequantizeLinear":
            return None
        zp = node.input[2] if len(node.input) > 2 else ""
        return node.input[0], node.input[1], zp, attrs(node).get("axis", 1)

    def dq_activation(tensor, label):
        src = dq_source(tensor)
        if src is None or src[0] in inits:
            raise ValueError(f"{label}: input {tensor} is not a dequantized activation")
        return src[0], scalar_scale(src[1], label), int(zero_point(src[2], label)[0])

    def dq_constant(tensor, label, allow_int32=False):
        """Float value of a constant input: an initializer or the DQ of one.
        Returns (float array, raw quantized array or None, scales, zp, axis)."""
        if tensor in inits:
            return np.asarray(inits[tensor], dtype=np.float64), None, None, None, None
        src = dq_source(tensor)
        if src is None or src[0] not in inits:
            raise ValueError(f"{label}: {tensor} is not a constant")
        q = np.asarray(inits[src[0]])
        scales = np.asarray(inits[src[1]], dtype=np.float64)
        zp = zero_point(src[2], label, allow_int32=allow_int32)
        axis = src[3]
        if scales.size == 1:
            real = (q.astype(np.float64) - zp[0]) * scales.reshape(-1)[0]
        else:
            shape = [1] * q.ndim
            shape[axis % q.ndim] = -1
            real = (q.astype(np.float64) - zp.reshape(shape)) * scales.reshape(shape)
        return real, q, scales, zp, axis

    def quantized_output(tensor, label):
        """(scale, zp, quantized tensor name) of the QuantizeLinear consuming tensor."""
        users = consumers.get(tensor, [])
        qs = [n for n in users if n.op_type == "QuantizeLinear"]
        if len(users) != 1 or len(qs) != 1:
            return None
        q = qs[0]
        return scalar_scale(q.input[1], label), int(zero_point(q.input[2], label)[0]), q.output[0]

    skip_nodes: set[int] = set()

    def is_constant(tensor):
        if tensor in inits:
            return True
        src = dq_source(tensor)
        return src is not None and src[0] in inits

    def bias_add_after(tensor):
        """(Add node, constant operand) when tensor feeds a bias Add, directly
        or through a QuantizeLinear -> DequantizeLinear pair; else (None, None)."""
        hop = tensor
        for _ in range(2):
            users = consumers.get(hop, [])
            if len(users) != 1:
                return None, None
            user = users[0]
            if user.op_type == "Add":
                other = user.input[1] if user.input[0] == hop else user.input[0]
                if is_constant(other):
                    return user, other
                return None, None
            if user.op_type != "QuantizeLinear":
                return None, None
            dq_users = consumers.get(user.output[0], [])
            if len(dq_users) != 1 or dq_users[0].op_type != "DequantizeLinear":
                return None, None
            hop = dq_users[0].output[0]
        return None, None

    def parse_qdq_weight_node(node):
        label = node_label(node)
        x_q, x_scale, x_zp = dq_activation(node.input[0], label)
        _, w_q, w_scales, w_zp, w_axis = dq_constant(node.input[1], label)
        if w_q is None:
            raise ValueError(f"{label}: weights are float, not quantized")
        if w_q.dtype != np.int8:
            raise ValueError(f"{label}: weights must be int8, got {w_q.dtype}")
        check_weight_zero_points(w_zp, label)
        bias = None
        if node.op_type in ("Conv", "Gemm", "ConvTranspose") and len(node.input) > 2 and node.input[2]:
            bias = dq_constant(node.input[2], label, allow_int32=True)[0].reshape(-1)
        a = attrs(node)
        out_tensor = node.output[0]
        if node.op_type == "Conv":
            geometry, out_shape, depthwise = conv_geometry(node, x_q, w_q)
            scales = weight_scales_for(w_scales, w_axis, w_q.shape[0], 0, label)
            weight, kind = conv_weight(w_q, depthwise)
        elif node.op_type == "ConvTranspose":
            geometry, out_shape = conv_transpose_geometry(node, x_q, w_q)
            # Weights [C_in][C_out][KH][KW], per-channel along C_out (axis 1).
            scales = weight_scales_for(w_scales, w_axis, w_q.shape[1], 1, label)
            weight, kind = np.ascontiguousarray(np.transpose(w_q, (1, 2, 3, 0))), "ConvTranspose"
        else:
            if node.op_type == "Gemm":
                if a.get("transA", 0) != 0 or a.get("alpha", 1.0) != 1.0 or a.get("beta", 1.0) != 1.0:
                    raise ValueError(f"{label}: Gemm with transA/alpha/beta other than 0/1/1 is not supported")
                trans_b = a.get("transB", 0)
            else:
                trans_b = 0
            if trans_b:
                w_out_in, out_axis = w_q, 0
            else:
                w_out_in, out_axis = w_q.T, 1
            scales = weight_scales_for(w_scales, w_axis, w_out_in.shape[0], out_axis, label)
            weight = dense_from_out_in(w_out_in, x_q, label)
            if node.op_type == "MatMul":
                # A bias Add after the MatMul (Linear on a 3D input, or a
                # hand-built graph) folds into this layer's bias. ONNX Runtime
                # may quantize the MatMul output before the Add (Q -> DQ ->
                # Add); the folded layer then rounds once where ONNX Runtime
                # rounds twice, so it can differ from it by one more LSB.
                add, other = bias_add_after(out_tensor)
                if add is not None:
                    bias = dq_constant(other, label, allow_int32=True)[0].reshape(-1)
                    out_tensor = add.output[0]
                    skip_nodes.add(id(add))
            geometry = {"NumInputs": weight.shape[1], "NumOutputs": weight.shape[0]}
            out_shape = [shapes.get(x_q, [1])[0], weight.shape[0]]
            kind = "Dense"
        q_out = quantized_output(out_tensor, label)
        if q_out is None:
            raise ValueError(f"{label}: output {out_tensor} is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        shapes[y_name] = out_shape
        layers.append(_finish_weight_layer(kind, label, x_q, x_scale, x_zp, y_name, y_scale, y_zp,
                                           weight, scales, bias, geometry))

    def softmax_geometry(node, x_name, label):
        """The rows a Softmax runs over (and a 4-D map's grid): tinymind's softmax normalizes each
        row of the last axis in its NHWC layout. A 4-D map's channel axis
        (ONNX's axis 1) is that axis, one row per pixel; any other axis of a
        4-D map is refused, as is a rank-3 tensor of more than one row."""
        shape = shapes.get(x_name, [])
        rank = len(shape)
        axis = attrs(node).get("axis", -1)
        if rank and axis < 0:
            axis += rank
        if rank == 4:
            if axis != 1:
                raise ValueError(f"{label}: Softmax over axis {axis} of a 4-D map is not supported; "
                                 "only over its channels (axis 1)")
            geometry = {"Rows": int(shape[0] * shape[2] * shape[3])}
            if int(shape[0]) == 1:
                geometry.update(Height=int(shape[2]), Width=int(shape[3]))
            return geometry
        if rank and axis != rank - 1:
            raise ValueError(f"{label}: Softmax over axis {axis} is not supported; only the last axis")
        rows = int(np.prod(shape[:-1])) if rank else 1
        if rank == 3 and rows != 1:
            raise ValueError(f"{label}: Softmax over a rank-3 tensor of {rows} rows is not supported")
        return {"Rows": rows}

    def parse_qdq_activation(node):
        label = node_label(node)
        x_q, x_scale, x_zp = dq_activation(node.input[0], label)
        geometry = {}
        if node.op_type == "Softmax":
            geometry = softmax_geometry(node, x_q, label)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: {node.op_type} output is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        same_shape(y_name, x_q)
        lut = None
        if node.op_type in ("HardSigmoid", "HardSwish"):
            a = attrs(node)
            alpha = a.get("alpha", 0.2 if node.op_type == "HardSigmoid" else 1.0 / 6.0)
            beta = a.get("beta", 0.5)
            lut = hard_activation_lut(node.op_type, alpha, beta, x_scale, x_zp, y_scale, y_zp)
        elif node.op_type == "LeakyRelu":
            lut = leaky_relu_lut(attrs(node).get("alpha", 0.01), x_scale, x_zp, y_scale, y_zp)
        elif node.op_type == "Elu":
            lut = elu_lut(attrs(node).get("alpha", 1.0), x_scale, x_zp, y_scale, y_zp)
        elif node.op_type == "Gelu":
            approximate = attrs(node).get("approximate", b"none")
            approximate = approximate.decode() if isinstance(approximate, bytes) else str(approximate)
            if approximate not in ("none", "tanh"):
                raise ValueError(f"{label}: Gelu approximate={approximate!r} is not supported")
            lut = gelu_lut(x_scale, x_zp, y_scale, y_zp, approximate == "tanh")
        layers.append(OnnxQuantizedLayer(op_type=node.op_type, name=label, input_name=x_q,
                                         input_scale=x_scale, input_zp=x_zp, output_name=y_name,
                                         output_scale=y_scale, output_zp=y_zp, lut=lut, geometry=geometry))

    # ---------------------------------------------------------- QOperator
    def qop_activation_params(node, s_idx, z_idx, label):
        return scalar_scale(node.input[s_idx], label), int(zero_point(node.input[z_idx], label)[0])

    def parse_qop_weight_node(node):
        label = node_label(node)
        if node.op_type == "QLinearConv":
            x, xs, xz, w, ws, wz, ys, yz = node.input[:8]
            b = node.input[8] if len(node.input) > 8 and node.input[8] else None
        elif node.op_type == "QGemm":
            x, xs, xz, w, ws, wz = node.input[:6]
            b = node.input[6] if len(node.input) > 6 and node.input[6] else None
            if len(node.input) < 9 or not node.input[7]:
                raise ValueError(f"{label}: QGemm with a float output is not supported")
            ys, yz = node.input[7], node.input[8]
        else:  # QLinearMatMul
            x, xs, xz, w, ws, wz, ys, yz = node.input[:8]
            b = None
        if w not in inits:
            raise ValueError(f"{label}: weight input {w} is not a constant")
        x_scale = scalar_scale(xs, label)
        x_zp = int(zero_point(xz, label)[0])
        w_q = np.asarray(inits[w])
        if w_q.dtype != np.int8:
            raise ValueError(f"{label}: weights must be int8, got {w_q.dtype}")
        check_weight_zero_points(zero_point(wz, label), label)
        w_scales = np.asarray(inits[ws], dtype=np.float64).reshape(-1)
        y_scale = scalar_scale(ys, label)
        y_zp = int(zero_point(yz, label)[0])
        y_name = node.output[0]
        a = attrs(node)
        if node.op_type == "QLinearConv":
            geometry, out_shape, depthwise = conv_geometry(node, x, w_q)
            scales = weight_scales_for(w_scales, 0, w_q.shape[0], 0, label)
            bias = None
            if b is not None:
                bq = np.asarray(inits[b], dtype=np.float64).reshape(-1)
                bias = bq * x_scale * np.asarray(scales if len(scales) > 1 else scales * len(bq))
            weight, kind = conv_weight(w_q, depthwise)
        else:
            if node.op_type == "QGemm":
                if a.get("transA", 0) != 0 or a.get("alpha", 1.0) != 1.0:
                    raise ValueError(f"{label}: QGemm with transA/alpha other than 0/1 is not supported")
                trans_b = a.get("transB", 0)
            else:
                trans_b = 0
            if trans_b:
                w_out_in, out_axis = w_q, 0
            else:
                w_out_in, out_axis = w_q.T, 1
            n_out = w_out_in.shape[0]
            # QOperator weight scales carry no axis attribute; per-channel
            # scales always run along the output channels.
            scales = weight_scales_for(w_scales, out_axis, n_out, out_axis, label)
            weight = dense_from_out_in(w_out_in, x, label)
            channel_scales = np.asarray(scales if len(scales) > 1 else scales * n_out)
            bias = None
            if b is not None:
                bias = np.asarray(inits[b], dtype=np.float64).reshape(-1) * x_scale * channel_scales
            if node.op_type == "QLinearMatMul":
                users = consumers.get(y_name, [])
                if len(users) == 1 and users[0].op_type == "QLinearAdd":
                    add = users[0]
                    # QLinearAdd(A, As, Az, B, Bs, Bz, Cs, Cz)
                    if add.input[0] == y_name:
                        c_q, c_s, c_z = add.input[3], add.input[4], add.input[5]
                    else:
                        c_q, c_s, c_z = add.input[0], add.input[1], add.input[2]
                    if c_q not in inits:
                        raise ValueError(f"{label}: QLinearAdd after QLinearMatMul is not a constant bias")
                    bias = ((np.asarray(inits[c_q], dtype=np.float64).reshape(-1)
                             - zero_point(c_z, label)[0]) * scalar_scale(c_s, label))
                    y_scale = scalar_scale(add.input[6], label)
                    y_zp = int(zero_point(add.input[7], label)[0])
                    y_name = add.output[0]
            geometry = {"NumInputs": weight.shape[1], "NumOutputs": weight.shape[0]}
            out_shape = [shapes.get(x, [1])[0], weight.shape[0]]
            kind = "Dense"
        shapes[y_name] = out_shape
        layers.append(_finish_weight_layer(kind, label, x, x_scale, x_zp, y_name, y_scale, y_zp,
                                           weight, scales, bias, geometry))
        return y_name

    # ------------------------------------------- pooling, Add, QLinearSoftmax
    def int8_grid(tensor, label):
        """(scale, zp) of an int8 tensor a QOperator graph hands on as is:
        written by a layer recorded above or by a QuantizeLinear, possibly
        through Flatten / Reshape / Identity."""
        t = tensor
        while True:
            for layer in reversed(layers):
                if layer.output_name == t:
                    return layer.output_scale, layer.output_zp
            node = producer.get(t)
            if node is None:
                break
            if node.op_type == "QuantizeLinear":
                zp = node.input[2] if len(node.input) > 2 else ""
                return scalar_scale(node.input[1], label), int(zero_point(zp, label)[0])
            if node.op_type not in ("Identity", "Flatten", "Reshape"):
                break
            t = node.input[0]
        raise ValueError(f"{label}: the quantization of {tensor} is unknown")

    def parse_maxpool(node):
        label = node_label(node)
        if dq_source(node.input[0]) is not None:  # QDQ: DQ -> MaxPool -> Q
            x, x_scale, x_zp = dq_activation(node.input[0], label)
            q_out = quantized_output(node.output[0], label)
            if q_out is None:
                raise ValueError(f"{label}: MaxPool output is not quantized by a single QuantizeLinear")
            y_scale, y_zp, y_name = q_out
        else:  # QOperator: MaxPool on the int8 tensor itself
            x = node.input[0]
            x_scale, x_zp = int8_grid(x, label)
            y_scale, y_zp, y_name = x_scale, x_zp, node.output[0]
        if np.float32(x_scale) != np.float32(y_scale) or x_zp != y_zp:
            raise ValueError(f"{label}: MaxPool that changes the grid is not supported")
        geometry, out_shape = pool_geometry(node, x)
        del geometry["NumFilters"]
        if not any(geometry[k] for k in ("PadTop", "PadLeft", "PadBottom", "PadRight")):
            # Only a padded pool records its pads, so an unpadded model's
            # weights.hpp is what it was before padded pools were imported.
            for k in ("PadTop", "PadLeft", "PadBottom", "PadRight"):
                del geometry[k]
        shapes[y_name] = out_shape
        layers.append(OnnxQuantizedLayer(op_type="MaxPool", name=label, input_name=x,
                                         input_scale=x_scale, input_zp=x_zp, output_name=y_name,
                                         output_scale=y_scale, output_zp=y_zp, geometry=geometry))

    def parse_avgpool(node):
        label = node_label(node)
        global_pool = node.op_type in ("GlobalAveragePool", "QLinearGlobalAveragePool", "ReduceMean")
        keepdims = True
        if node.op_type == "ReduceMean":
            # PyTorch's x.mean((2, 3)): a global average pool.
            axes, keepdims = reduce_axes(node, label)
            shape = shapes.get(node.input[0]) or []
            if len(shape) != 4 or sorted(int(k) % 4 for k in axes) != [2, 3]:
                raise ValueError(f"{label}: ReduceMean over axes {sorted(axes)} of {shape} is not supported; only over "
                                 "the H and W of a [1, C, H, W] map")
        if node.op_type.startswith("QLinear"):  # (X, Xs, Xz, Ys, Yz)
            x = node.input[0]
            x_scale, x_zp = qop_activation_params(node, 1, 2, label)
            y_scale, y_zp = qop_activation_params(node, 3, 4, label)
            y_name = node.output[0]
        else:
            x, x_scale, x_zp = dq_activation(node.input[0], label)
            q_out = quantized_output(node.output[0], label)
            if q_out is None:
                raise ValueError(f"{label}: {node.op_type} output is not quantized by a single QuantizeLinear")
            y_scale, y_zp, y_name = q_out
        geometry, out_shape = pool_geometry(node, x, global_pool)
        if not keepdims:
            out_shape = out_shape[:2]
        c, kh, kw = geometry["InputChannels"], geometry["KernelHeight"], geometry["KernelWidth"]
        shapes[y_name] = out_shape
        padded = any(geometry[k] for k in ("PadTop", "PadLeft", "PadBottom", "PadRight"))
        if attrs(node).get("ceil_mode", 0) and attrs(node).get("count_include_pad", 0):
            # ONNX Runtime divides a window that runs past the padded input by
            # its clipped size; the depthwise form divides every window by the
            # whole kernel.
            raise ValueError(f"{label}: ceil_mode average pooling with count_include_pad=1 is not supported")
        if padded and not attrs(node).get("count_include_pad", 0):
            # Each window averages its input taps only (count_include_pad =
            # 0, ONNX's default), so a border window has its own divisor:
            # QAvgPool2D's padded form, which needs the grid unchanged.
            if np.float32(x_scale) != np.float32(y_scale) or x_zp != y_zp:
                raise ValueError(f"{label}: a padded AveragePool with count_include_pad=0 that changes the "
                                 "grid is not supported")
            del geometry["NumFilters"]
            layers.append(OnnxQuantizedLayer(op_type="AvgPool2D", name=label, input_name=x,
                                             input_scale=x_scale, input_zp=x_zp, output_name=y_name,
                                             output_scale=y_scale, output_zp=y_zp, geometry=geometry))
            return
        # count_include_pad = 1: padding counts as zero (the zero point), as
        # the depthwise layer pads.
        # The window sum of (x - x_zp) * weight, rescaled by
        # x_scale / (weight * area * y_scale): the average, in the output's
        # grid.
        try:
            weight = avg_pool_weight(kh * kw)
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from None
        layers.append(_finish_weight_layer("AveragePool", label, x, x_scale, x_zp, y_name, y_scale, y_zp,
                                           np.full((c, kh, kw), weight, dtype=np.int8),
                                           [1.0 / (weight * kh * kw)], None, geometry))

    def binary_record(kind, label, a, a_scale, a_zp, b, b_scale, b_zp, b_const, y_name, y_scale, y_zp):
        """An Add or Mul of activation a and b (an activation, or b_const:
        the int8 values of a constant), b possibly broadcast: a scalar, or a
        [1, C, 1, 1] vector over a [1, C, H, W] map (a squeeze-excite gate)."""
        sa = shapes.get(a)
        sb = list(b_const.shape) if b_const is not None else shapes.get(b)
        if sa is None or sb is None:
            raise ValueError(f"{label}: {kind} operand shapes are unknown ({a}: {sa}, {b}: {sb})")
        na, nb = int(np.prod(sa)), int(np.prod(sb))
        if nb > na and b_const is None:
            a, a_scale, a_zp, b, b_scale, b_zp = b, b_scale, b_zp, a, a_scale, a_zp
            sa, sb, na, nb = sb, sa, nb, na
        if nb > na:
            raise ValueError(f"{label}: a {kind} whose constant operand is the larger is not supported")
        b_values = None
        if b_const is not None:
            b_values = np.asarray(b_const).astype(np.int64)
        if nb == na:
            if list(sa) != list(sb):
                raise ValueError(f"{label}: {kind} of shapes {sa} and {sb} is not supported")
            if b_values is not None:
                b_values = nhwc_constant(b_values, a, na)
            else:
                same_order(label, kind, a, b)
        elif nb != 1:
            channel_vector = (len(sa) == 4 and len(sb) in (3, 4) and int(sa[1]) == nb
                              and [int(d) for d in sb[-2:]] == [1, 1])
            if not channel_vector:
                raise ValueError(f"{label}: {kind} broadcasting {sb} over {sa} is supported for a scalar or a "
                                 "[1, C, 1, 1] channel vector only")
        same_shape(y_name, a)
        extra = {}
        if kind == "Mul":
            m, sh = quantize_multiplier(a_scale * b_scale / y_scale)
            extra = {"multipliers": [m], "shifts": [sh]}
        plain = kind == "Add" and nb == na and b_const is None
        layers.append(OnnxQuantizedLayer(
            op_type=kind, name=label, input_name=a, input_scale=a_scale, input_zp=a_zp, output_name=y_name,
            output_scale=y_scale, output_zp=y_zp, input_b_name=b if b_const is None else "",
            input_b_scale=b_scale, input_b_zp=b_zp,
            weight=None if b_values is None else np.clip(b_values, -128, 127).astype(np.int8).reshape(-1),
            # A plain element-wise Add keeps no geometry, as before broadcasts
            # were imported (its weights.hpp is unchanged).
            geometry={} if plain else {"Size": na, "BroadcastSize": nb}, **extra))

    def mul_record(label, a, a_scale, a_zp, b, b_scale, b_zp, b_const, y_name, y_scale, y_zp):
        binary_record("Mul", label, a, a_scale, a_zp, b, b_scale, b_zp, b_const, y_name, y_scale, y_zp)

    def parse_qdq_mul(node, kind="Mul"):
        label = node_label(node)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: {kind} output is not quantized by a single QuantizeLinear")
        operands = []
        for t in node.input[:2]:
            if is_constant(t):
                real, q, scales, zp, _ = dq_constant(t, label)
                if q is None or np.asarray(scales).size != 1 or np.asarray(q).dtype != np.int8:
                    raise ValueError(f"{label}: a {kind} constant must be a per-tensor int8 DequantizeLinear")
                operands.append((None, float(np.asarray(scales).reshape(-1)[0]), int(zp[0]), q))
            else:
                x, xs, xz = dq_activation(t, label)
                operands.append((x, xs, xz, None))
        if operands[0][3] is not None:
            operands.reverse()
        (a, sa, za, qa), (b, sb, zb, qb) = operands
        if qa is not None:
            raise ValueError(f"{label}: a {kind} of two constants is not supported")
        binary_record(kind, label, a, sa, za, b, sb, zb, qb, q_out[2], q_out[0], q_out[1])

    def parse_qop_mul(node, kind="Mul"):
        label = node_label(node)
        a, b = node.input[0], node.input[3]  # (A, As, Az, B, Bs, Bz, Cs, Cz)
        a_scale, a_zp = qop_activation_params(node, 1, 2, label)
        b_scale, b_zp = qop_activation_params(node, 4, 5, label)
        y_scale, y_zp = qop_activation_params(node, 6, 7, label)
        if a in inits:
            a, b = b, a
            a_scale, a_zp, b_scale, b_zp = b_scale, b_zp, a_scale, a_zp
        if a in inits:
            raise ValueError(f"{label}: a QLinear{kind} of two constants is not supported")
        b_const = np.asarray(inits[b]) if b in inits else None
        if b_const is not None and b_const.dtype != np.int8:
            raise ValueError(f"{label}: a QLinear{kind} constant must be int8")
        binary_record(kind, label, a, a_scale, a_zp, b, b_scale, b_zp, b_const, node.output[0], y_scale, y_zp)

    def concat_record(label, node, ins, y_name, y_scale, y_zp):
        """ins: (tensor, scale, zero point) per input, concatenated along the
        channel axis of NCHW maps."""
        axis = attrs(node).get("axis", 1)
        shape0 = shapes.get(ins[0][0])
        if shape0 is None or len(shape0) != 4:
            raise ValueError(f"{label}: Concat is supported over 4D NCHW maps only")
        if axis % 4 != 1:
            raise ValueError(f"{label}: Concat along axis {axis} is not supported; only the channel axis (1)")
        channels = []
        for t, _, _ in ins:
            st = shapes.get(t)
            if t in inits or is_constant(t):
                raise ValueError(f"{label}: a constant Concat operand is not supported")
            if st is None or len(st) != 4 or st[0] != shape0[0] or st[2:] != shape0[2:]:
                raise ValueError(f"{label}: Concat input {t} has shape {st}, unlike {shape0} but for channels")
            channels.append(int(st[1]))
        shapes[y_name] = [shape0[0], sum(channels), shape0[2], shape0[3]]
        layers.append(OnnxQuantizedLayer(
            op_type="Concat", name=label, input_name=ins[0][0], input_scale=ins[0][1], input_zp=ins[0][2],
            output_name=y_name, output_scale=y_scale, output_zp=y_zp, inputs=list(ins),
            geometry={"Pixels": int(shape0[2] * shape0[3]), "InputChannels": channels,
                      "OutputChannels": sum(channels), "InputScales": [float(v[1]) for v in ins],
                      "InputZeroPoints": [int(v[2]) for v in ins]}))

    def parse_qdq_concat(node):
        label = node_label(node)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: Concat output is not quantized by a single QuantizeLinear")
        ins = [dq_activation(t, label) for t in node.input]
        concat_record(label, node, ins, q_out[2], q_out[0], q_out[1])

    def parse_qop_concat(node):
        label = node_label(node)  # (Ys, Yz, X1, X1s, X1z, X2, ...)
        y_scale, y_zp = qop_activation_params(node, 0, 1, label)
        if (len(node.input) - 2) % 3 != 0:
            raise ValueError(f"{label}: QLinearConcat inputs are not (X, scale, zero point) triples")
        ins = []
        for k in range(2, len(node.input), 3):
            xs, xz = qop_activation_params(node, k + 1, k + 2, label)
            ins.append((node.input[k], xs, xz))
        concat_record(label, node, ins, node.output[0], y_scale, y_zp)

    def parse_qop_softmax(node):
        label = node_label(node)  # (X, Xs, Xz, Ys, Yz)
        geometry = softmax_geometry(node, node.input[0], label)
        xs, xz = qop_activation_params(node, 1, 2, label)
        ys, yz = qop_activation_params(node, 3, 4, label)
        same_shape(node.output[0], node.input[0])
        layers.append(OnnxQuantizedLayer(op_type="Softmax", name=label, input_name=node.input[0],
                                         input_scale=xs, input_zp=xz, output_name=node.output[0],
                                         output_scale=ys, output_zp=yz, geometry=geometry))

    # -------------------------------------- float ops between DQ and Q
    # ONNX Runtime leaves Sub, Max, Min and PRelu in float in both formats:
    # DequantizeLinear -> op -> QuantizeLinear, every step in float32.
    def float_operands(node, label):
        """The two operands of a float binary op: (tensor, scale, zp, None)
        for a dequantized activation, (None, None, None, float32 values) for
        a constant (an initializer, or the DequantizeLinear of one, evaluated
        in float32 as ONNX Runtime does)."""
        if len(node.input) != 2:
            raise ValueError(f"{label}: a {node.op_type} of {len(node.input)} inputs is not supported (two)")
        out = []
        for t in node.input:
            if is_constant(t):
                if t in inits:
                    k = np.asarray(inits[t], dtype=np.float32)
                else:
                    _, q, scales, zp, axis = dq_constant(t, label)
                    if np.asarray(scales).size != 1:
                        raise ValueError(f"{label}: a per-axis quantized {node.op_type} constant is not supported")
                    k = ((np.asarray(q).astype(np.float32) - np.float32(zp.reshape(-1)[0]))
                         * np.float32(np.asarray(scales).reshape(-1)[0]))
                out.append((None, None, None, k))
            else:
                out.append(dq_activation(t, label) + (None,))
        if out[0][3] is not None and out[1][3] is not None:
            raise ValueError(f"{label}: a {node.op_type} of two constants is not supported")
        return out

    def broadcast_layout(label, kind, sa, sb, a, b=None):
        """(len(a), len(b)) for an element-wise op whose operand b is the
        same shape as a, a scalar, or a channel vector ([1, C, 1, 1] or
        [C, 1, 1]) over an NCHW map; tinymind pairs a[i] with b[i % len(b)]
        over NHWC, which is a channel vector's broadcast. b is the operand's
        tensor, or None for a constant."""
        na, nb = int(np.prod(sa)), int(np.prod(sb))
        if nb == na:
            if [d for d in sa if d != 1] != [d for d in sb if d != 1]:
                raise ValueError(f"{label}: {kind} of shapes {sa} and {sb} is not supported")
            if b is not None:
                same_order(label, kind, a, b)
        elif nb != 1:
            channel_vector = (len(sa) == 4 and int(sa[1]) == nb and len(sb) in (3, 4)
                              and [int(d) for d in sb[-2:]] == [1, 1])
            if not channel_vector:
                raise ValueError(f"{label}: {kind} broadcasting {sb} over {sa} is supported for a scalar or a "
                                 "[1, C, 1, 1] channel vector only")
        return na, nb

    def nhwc_constant(values, a, na):
        """A constant operand's values in the order in which tinymind holds
        activation a, of na values: one value for each of a map's, flattened
        or not, moved from C, H, W to H, W, C order; a scalar or channel
        vector as is."""
        v = np.asarray(values).reshape(-1)
        c = channels_last(a)
        if v.size == na and c is not None:
            v = v.reshape(shapes[a][0], c, -1).transpose(0, 2, 1).reshape(-1)
        return v

    lookup_count = [0]

    def lookup_record(label, src, s_in, z_in, y_scale, y_zp, lut, what):
        """A 256-entry table layer from src's grid; returns the tensor it
        writes, named after the op it serves."""
        lookup_count[0] += 1
        name = f"{label}_{what}"
        out = f"{label}::{what}{lookup_count[0]}"
        same_shape(out, src)
        layers.append(OnnxQuantizedLayer(op_type="Lookup", name=name, input_name=src, input_scale=s_in,
                                         input_zp=z_in, output_name=out, output_scale=y_scale,
                                         output_zp=y_zp, lut=lut,
                                         geometry={"Size": int(np.prod(shapes[src]))} if src in shapes else {}))
        return out

    def parse_float_minmax(node):
        """Max / Min onto the output's grid: QuantizeLinear never reorders
        two values, so Q(max(x, y)) = max(Q(x), Q(y)); each activation
        operand on another grid passes through a table to the output grid
        first, a constant is quantized onto it, and the comparison runs on
        one grid, which is ONNX Runtime's result for every input."""
        label = node_label(node)
        kind = "Maximum" if node.op_type == "Max" else "Minimum"
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: {node.op_type} output is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        ops_ = float_operands(node, label)
        if ops_[0][3] is not None or (ops_[1][3] is None and int(np.prod(shapes.get(ops_[0][0], [1])))
                                      < int(np.prod(shapes.get(ops_[1][0], [1])))):
            ops_.reverse()   # commutative: the activation, or the larger one, first
        (a, sa_, za, _), (b, sb_, zb, k) = ops_
        shape_a = shapes.get(a)
        shape_b = list(k.shape) if k is not None else shapes.get(b)
        if shape_a is None or shape_b is None:
            raise ValueError(f"{label}: {node.op_type} operand shapes are unknown")
        na, nb = broadcast_layout(label, node.op_type, shape_a, shape_b, a, b)
        if np.float32(sa_) != np.float32(y_scale) or za != y_zp:
            a = lookup_record(label, a, sa_, za, y_scale, y_zp, requantize_lut(sa_, za, y_scale, y_zp), "a")
        weight = None
        if k is not None:
            weight = np.clip(np.rint(nhwc_constant(k, a, na) / np.float32(y_scale)) + y_zp,
                             -128, 127).astype(np.int8)
        elif np.float32(sb_) != np.float32(y_scale) or zb != y_zp:
            b = lookup_record(label, b, sb_, zb, y_scale, y_zp, requantize_lut(sb_, zb, y_scale, y_zp), "b")
        same_shape(y_name, a)
        layers.append(OnnxQuantizedLayer(
            op_type=kind, name=label, input_name=a, input_scale=y_scale, input_zp=y_zp, output_name=y_name,
            output_scale=y_scale, output_zp=y_zp, input_b_name="" if k is not None else b,
            input_b_scale=y_scale, input_b_zp=y_zp, weight=weight, geometry={"Size": na, "BroadcastSize": nb}))

    def parse_float_sub(node):
        """Sub of two activations, or of an activation and a constant. A
        scalar constant is a table of ONNX Runtime's float result, exact;
        otherwise QSubBroadcast, TFLite's integer SUB, within one step of
        ONNX Runtime's float arithmetic, with a constant operand quantized
        symmetrically to int8 at its own scale."""
        label = node_label(node)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: Sub output is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        ops_ = float_operands(node, label)
        reversed_ = False
        if ops_[0][3] is not None or (ops_[1][3] is None and int(np.prod(shapes.get(ops_[0][0], [1])))
                                      < int(np.prod(shapes.get(ops_[1][0], [1])))):
            ops_.reverse()
            reversed_ = True    # the result is b - a
        (a, sa_, za, _), (b, sb_, zb, k) = ops_
        shape_a = shapes.get(a)
        shape_b = list(k.shape) if k is not None else shapes.get(b)
        if shape_a is None or shape_b is None:
            raise ValueError(f"{label}: Sub operand shapes are unknown")
        na, nb = broadcast_layout(label, "Sub", shape_a, shape_b, a, b)
        same_shape(y_name, a)
        if k is not None and k.size == 1:
            kv = np.float32(k.reshape(-1)[0])
            x = (np.arange(-128, 128, dtype=np.float32) - np.float32(za)) * np.float32(sa_)
            r = (kv - x) if reversed_ else (x - kv)
            lut = [int(v) for v in np.clip(np.rint(r / np.float32(y_scale)) + y_zp, -128, 127)]
            layers.append(OnnxQuantizedLayer(op_type="Lookup", name=label, input_name=a, input_scale=sa_,
                                             input_zp=za, output_name=y_name, output_scale=y_scale,
                                             output_zp=y_zp, lut=lut, geometry={"Size": na}))
            return
        weight, b_scale, b_zp = None, sb_, zb
        if k is not None:
            kv = nhwc_constant(k, a, na).astype(np.float64)
            peak = float(np.max(np.abs(kv)))
            b_scale, b_zp = (peak / 127.0 if peak > 0 else 1.0), 0
            weight = np.clip(np.rint(kv / b_scale), -127, 127).astype(np.int8)
        geometry = {"Size": na, "BroadcastSize": nb}
        if reversed_:
            geometry["Reversed"] = True
        layers.append(OnnxQuantizedLayer(
            op_type="Sub", name=label, input_name=a, input_scale=sa_, input_zp=za, output_name=y_name,
            output_scale=y_scale, output_zp=y_zp, input_b_name="" if k is not None else b,
            input_b_scale=b_scale, input_b_zp=b_zp, weight=weight, geometry=geometry))

    def parse_float_prelu(node):
        """PRelu with a constant slope (a scalar or one per channel):
        QPRelu, TFLite's integer PRELU, with the slope quantized
        symmetrically to int8, within one step of ONNX Runtime's float
        arithmetic."""
        label = node_label(node)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: PRelu output is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        x, xs, xz = dq_activation(node.input[0], label)
        if not is_constant(node.input[1]):
            raise ValueError(f"{label}: a PRelu slope that is not a constant is not supported")
        (_, _, _, _), (_, _, _, slope) = float_operands(node, label)
        shape_x = shapes.get(x)
        if shape_x is None:
            raise ValueError(f"{label}: PRelu input shape is unknown")
        n, nb = broadcast_layout(label, "PRelu", shape_x, list(slope.shape), x)
        sv = nhwc_constant(slope, x, n).astype(np.float64)
        peak = float(np.max(np.abs(sv)))
        s_al = peak / 127.0 if peak > 0 else 1.0
        alpha = np.clip(np.rint(sv / s_al), -127, 127).astype(np.int8)
        m1, sh1 = quantize_multiplier(xs / y_scale)
        m2, sh2 = quantize_multiplier(xs * s_al / y_scale)
        same_shape(y_name, x)
        layers.append(OnnxQuantizedLayer(
            op_type="PRelu", name=label, input_name=x, input_scale=xs, input_zp=xz, output_name=y_name,
            output_scale=y_scale, output_zp=y_zp, input_b_name="", input_b_scale=s_al, input_b_zp=0,
            weight=alpha, multipliers=[m1, m2], shifts=[sh1, sh2], geometry={"Size": n, "BroadcastSize": nb}))

    def parse_qop_leaky_relu(node):
        label = node_label(node)  # (X, Xs, Xz, Ys, Yz)
        xs, xz = qop_activation_params(node, 1, 2, label)
        ys, yz = qop_activation_params(node, 3, 4, label)
        same_shape(node.output[0], node.input[0])
        layers.append(OnnxQuantizedLayer(
            op_type="LeakyRelu", name=label, input_name=node.input[0], input_scale=xs, input_zp=xz,
            output_name=node.output[0], output_scale=ys, output_zp=yz,
            lut=leaky_relu_lut(attrs(node).get("alpha", 0.01), xs, xz, ys, yz)))

    # ------------------------------------------- layout ops (Pad, Resize, ...)
    # They move values without changing them. In QDQ form ONNX Runtime puts
    # them between a DequantizeLinear and a QuantizeLinear, usually of the
    # same grid; in QOperator form it runs Pad, Resize, Split and Transpose
    # on the int8 tensor itself and leaves Slice in float, quantized onto a
    # grid of its own.
    # A float tensor that is an int8 tensor's values moved by layout ops
    # in float (DequantizeLinear -> Slice -> Transpose -> QuantizeLinear):
    # float_moved[t] = (the int8 tensor a record writes, scale, zp).
    float_moved: dict[str, tuple] = {}
    LAYOUT_OPS = ("Pad", "Resize", "Split", "Slice", "Transpose", "ReduceMax")

    def quantized_after_moves(tensor, label):
        """quantized_output, through a float Flatten, Reshape or Identity
        (a ReduceMax flattened for a Gemm): those move nothing, and the
        parser follows them on both sides."""
        t = tensor
        while True:
            users = consumers.get(t, [])
            if len(users) == 1 and users[0].op_type in ("Flatten", "Reshape", "Identity"):
                t = users[0].output[0]
                continue
            return quantized_output(t, label)

    def in_float(node):
        return dq_source(node.input[0]) is not None or node.input[0] in float_moved

    def grid_preserving_io(node, label, what):
        """(input tensor, scale, zp, [(output tensor, raw output, scale, zp)
        per output]); raw is the op's own output name, and the output tensor
        is None for an output nothing reads. An output that only another
        layout op reads, in float, stays on the input's grid."""
        if in_float(node):
            if node.input[0] in float_moved:
                x, xs, xz = float_moved[node.input[0]]
            else:
                x, xs, xz = dq_activation(node.input[0], label)
            outs = []
            for o in node.output:
                users = consumers.get(o, [])
                if not users:
                    outs.append((None, o, xs, xz))
                    continue
                if len(users) == 1 and users[0].op_type in LAYOUT_OPS:
                    float_moved[o] = (f"{o}::int8", xs, xz)
                    outs.append((f"{o}::int8", o, xs, xz))
                    continue
                q = quantized_after_moves(o, label)
                if q is None:
                    raise ValueError(f"{label}: {what} output {o} is not quantized by a single QuantizeLinear")
                outs.append((q[2], o, q[0], q[1]))
        else:
            x = node.input[0]
            xs, xz = int8_grid(x, label)
            outs = [(o if consumers.get(o) else None, o, xs, xz) for o in node.output]
        return x, xs, xz, outs

    def append_moved(layer, y, ys, yz, shape):
        """Append a layer that moves int8 values in its input's grid, writing
        y. When y's QuantizeLinear puts it on another grid (ONNX Runtime ran
        the op in float), the layer writes an intermediate tensor and a
        Lookup table requantizes it: QuantizeLinear(DequantizeLinear(v)) of
        each moved value, which is ONNX Runtime's result exactly."""
        if np.float32(ys) == np.float32(layer.input_scale) and yz == layer.input_zp:
            layer.output_name = y
            layers.append(layer)
            return
        mid = f"{y}::input_grid"
        shapes[mid] = list(shape)
        layer.output_name = mid
        layers.append(layer)
        layers.append(OnnxQuantizedLayer(
            op_type="Lookup", name=f"{layer.name}_requantize", input_name=mid, input_scale=layer.input_scale,
            input_zp=layer.input_zp, output_name=y, output_scale=ys, output_zp=yz,
            lut=requantize_lut(layer.input_scale, layer.input_zp, ys, yz), geometry={"Size": int(np.prod(shape))}))

    def memory_layout(tensor, label, what):
        """(dimensions in tinymind's memory order, ONNX axis -> memory axis)
        of a tensor: a 4-D NCHW map is held as NHWC; a lower rank as is,
        unless it is a flattened [C, H, W] map, which tinymind holds in H, W,
        C order and ONNX indexes in C, H, W order."""
        shape = shapes.get(tensor)
        if shape is None:
            raise ValueError(f"{label}: the shape of the {what} input is unknown")
        chw = flat_chw.get(tensor)
        if chw is not None and chw[0] != 1 and chw[1] * chw[2] != 1:
            raise ValueError(f"{label}: a {what} of a flattened [C, H, W] map, which tinymind holds in "
                             "H, W, C order, is not supported")
        if len(shape) == 4:
            return [shape[0], shape[2], shape[3], shape[1]], {0: 0, 1: 3, 2: 1, 3: 2}
        if 1 <= len(shape) <= 3:
            return list(shape), {d: d for d in range(len(shape))}
        raise ValueError(f"{label}: a {what} of a rank-{len(shape)} tensor is not supported")

    def const_ints(tensor, label, what):
        if tensor not in inits:
            raise ValueError(f"{label}: the {what} is not a constant")
        return [int(v) for v in np.asarray(inits[tensor]).reshape(-1)]

    def set_shape(names, shape):
        for n in names:
            if n is not None:
                shapes[n] = list(shape)

    def parse_pad(node):
        label = node_label(node)
        a = attrs(node)
        mode = a.get("mode", b"constant")
        mode = mode.decode() if isinstance(mode, bytes) else str(mode)
        if mode != "constant":
            raise ValueError(f"{label}: Pad mode={mode} is not supported (constant only)")
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "Pad")
        shape = shapes.get(node.input[0])
        mem, axis_of = memory_layout(node.input[0], label, "Pad")
        rank = len(shape)
        pads = const_ints(node.input[1], label, "pads") if len(node.input) > 1 and node.input[1] \
            else list(a.get("pads", []))
        axes = list(range(rank))
        if len(node.input) > 3 and node.input[3]:
            axes = [v % rank for v in const_ints(node.input[3], label, "axes")]
        if len(pads) != 2 * len(axes):
            raise ValueError(f"{label}: {len(pads)} pads for {len(axes)} axes")
        if any(v < 0 for v in pads):
            raise ValueError(f"{label}: negative pads (a crop) are not supported")
        before, after = [0] * rank, [0] * rank
        for i, ax in enumerate(axes):
            before[ax], after[ax] = pads[i], pads[i + len(axes)]
        mb, me = [0] * rank, [0] * rank
        for d in range(rank):
            mb[axis_of[d]], me[axis_of[d]] = before[d], after[d]
        pad4 = 4 - rank
        mem4, mb4, me4 = [1] * pad4 + mem, [0] * pad4 + mb, [0] * pad4 + me
        if mem4[0] != 1 or mb4[0] or me4[0]:
            raise ValueError(f"{label}: padding the batch axis, or a batch of more than one, is not supported")
        cv = node.input[2] if len(node.input) > 2 and node.input[2] else ""
        if in_float(node):
            # A float pad value, quantized by the QuantizeLinear after the Pad.
            value = 0.0
            if cv:
                if not is_constant(cv):
                    raise ValueError(f"{label}: the pad value is not a constant")
                value = float(np.asarray(dq_constant(cv, label)[0], dtype=np.float32).reshape(-1)[0])
            pad_value = int(np.clip(np.rint(np.float32(value) / np.float32(xs)) + xz, -128, 127))
            if value != 0.0 and (np.float32(ys) != np.float32(xs) or yz != xz or raw in float_moved):
                # Padded in the input's grid then requantized, the value
                # would round twice; 0 is exact on every grid.
                raise ValueError(f"{label}: a Pad with value {value} that is not quantized onto the input's "
                                 "grid is not supported")
        else:
            # Padding the int8 tensor itself: the value is int8 (0 without one).
            pad_value = 0
            if cv:
                v = np.asarray(inits.get(cv, np.zeros(2)))
                if v.dtype != np.int8 or v.size != 1:
                    raise ValueError(f"{label}: the pad value is not an int8 scalar constant")
                pad_value = int(v.reshape(-1)[0])
        h, w, c = mem4[1:]
        geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                    "PadTop": mb4[1], "PadBottom": me4[1], "PadLeft": mb4[2], "PadRight": me4[2],
                    "PadChannelFront": mb4[3], "PadChannelBack": me4[3], "PadValue": pad_value}
        out_shape = [shape[d] + before[d] + after[d] for d in range(rank)]
        set_shape((raw, y), out_shape)
        append_moved(OnnxQuantizedLayer(op_type="Pad", name=label, input_name=x, input_scale=xs, input_zp=xz,
                                        output_scale=xs, output_zp=xz, geometry=geometry),
                     y or raw, ys, yz, out_shape)

    def parse_resize(node):
        label = node_label(node)
        a = attrs(node)

        def text(key, default):
            v = a.get(key, default)
            return v.decode() if isinstance(v, bytes) else str(v)
        mode = text("mode", "nearest")
        transform = text("coordinate_transformation_mode", "half_pixel")
        nearest_mode = text("nearest_mode", "round_prefer_floor")
        if mode not in ("nearest", "linear"):
            raise ValueError(f"{label}: Resize mode={mode} is not supported (nearest and linear)")
        if a.get("antialias", 0) or a.get("exclude_outside", 0) or "axes" in a:
            raise ValueError(f"{label}: Resize with antialias, exclude_outside or axes is not supported")
        if text("keep_aspect_ratio_policy", "stretch") != "stretch":
            raise ValueError(f"{label}: keep_aspect_ratio_policy other than stretch is not supported")
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "Resize")
        shape = shapes.get(node.input[0])
        if shape is None or len(shape) != 4 or shape[0] != 1:
            raise ValueError(f"{label}: resizing {shape} is not supported; only the H and W of a [1, C, H, W] map")
        scales_t = node.input[2] if len(node.input) > 2 and node.input[2] else ""
        if len(node.input) == 2:    # opset 10: (X, scales)
            scales_t = node.input[1]
        sizes_t = node.input[3] if len(node.input) > 3 and node.input[3] else ""
        if sizes_t:
            out = const_ints(sizes_t, label, "sizes")
            if len(out) != 4:
                raise ValueError(f"{label}: {len(out)} sizes for a rank-4 input")
            ratio = [float(np.float32(o) / np.float32(i)) for i, o in zip(shape, out)]
        elif scales_t and scales_t in inits and np.asarray(inits[scales_t]).size == 4:
            ratio = [float(v) for v in np.asarray(inits[scales_t], dtype=np.float32).reshape(-1)]
            out = [int(np.float32(i) * np.float32(r)) for i, r in zip(shape, ratio)]
        else:
            raise ValueError(f"{label}: the Resize scales or sizes are not a constant")
        if out[0] != shape[0] or out[1] != shape[1]:
            raise ValueError(f"{label}: resizing {shape} to {out} is not supported; only H and W")
        h, w, c = shape[2], shape[3], shape[1]
        geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                    "OutputHeight": out[2], "OutputWidth": out[3]}
        if mode == "nearest":
            geometry.update({"AlignCorners": False, "HalfPixelCenters": False,
                             "RowIndices": ort_nearest_indices(h, out[2], ratio[2], transform, nearest_mode),
                             "ColumnIndices": ort_nearest_indices(w, out[3], ratio[3], transform, nearest_mode)})
            kind = "ResizeNearest"
        else:
            flags = {"align_corners": (True, False), "asymmetric": (False, False), "half_pixel": (False, True),
                     "pytorch_half_pixel": (False, True)}
            if transform not in flags or (transform == "pytorch_half_pixel" and min(out[2], out[3]) < 2):
                raise ValueError(f"{label}: a linear Resize with coordinate_transformation_mode={transform} "
                                 "is not supported")
            if not in_float(node):
                raise ValueError(f"{label}: a linear Resize in QOperator form is not supported: ONNX Runtime "
                                 "interpolates the int8 tensor in float and truncates toward zero, which "
                                 "TFLite's kernel does not; quantize in QDQ form, where it rounds to nearest")
            if np.float32(ys) != np.float32(xs) or yz != xz or raw in float_moved:
                raise ValueError(f"{label}: a linear Resize whose result is not quantized onto its input's grid "
                                 "is not supported")
            align, half = flags[transform]
            for i, o, r in ((h, out[2], ratio[2]), (w, out[3], ratio[3])):
                if not sizes_t and o != i * r:
                    raise ValueError(f"{label}: a linear Resize by {r}, which does not give a whole output "
                                     f"size from {i}, is not supported")
                if bilinear_reads_past_input(i, o, align, half):
                    raise ValueError(f"{label}: resizing {i} to {o} reads past the input in TFLite's kernel")
            geometry.update({"AlignCorners": align, "HalfPixelCenters": half})
            kind = "ResizeBilinear"
        set_shape((raw, y), out)
        append_moved(OnnxQuantizedLayer(op_type=kind, name=label, input_name=x, input_scale=xs, input_zp=xz,
                                        output_scale=xs, output_zp=xz, geometry=geometry), y or raw, ys, yz, out)

    def slice_record(name, x, xs, xz, y, ys, yz, mem, axis, offset, length, shape):
        append_moved(OnnxQuantizedLayer(
            op_type="Slice", name=name, input_name=x, input_scale=xs, input_zp=xz,
            output_scale=xs, output_zp=xz,
            geometry={"Outer": int(np.prod(mem[:axis])), "AxisIn": mem[axis],
                      "Inner": int(np.prod(mem[axis + 1:])), "Offset": offset, "Length": length}),
            y, ys, yz, shape)

    def parse_split(node):
        label = node_label(node)
        a = attrs(node)
        x, xs, xz, outs = grid_preserving_io(node, label, "Split")
        shape = shapes.get(node.input[0])
        mem, axis_of = memory_layout(node.input[0], label, "Split")
        axis = a.get("axis", 0) % len(shape)
        n = len(node.output)
        if len(node.input) > 1 and node.input[1]:
            parts = const_ints(node.input[1], label, "split")
        elif "split" in a:
            parts = [int(v) for v in a["split"]]
        else:   # equal parts; opset 18's num_outputs makes the last one smaller
            step = -(-shape[axis] // n)
            parts = [min(step, shape[axis] - k * step) for k in range(n)]
        if len(parts) != n or sum(parts) != shape[axis] or min(parts) < 1:
            raise ValueError(f"{label}: split {parts} of an axis of {shape[axis]} into {n} outputs")
        offset = 0
        for k, ((y, raw, ys, yz), length) in enumerate(zip(outs, parts)):
            out_shape = list(shape)
            out_shape[axis] = length
            set_shape((raw, y), out_shape)
            if y is not None:
                slice_record(f"{label}_{k}", x, xs, xz, y, ys, yz, mem, axis_of[axis], offset, length, out_shape)
            offset += length

    def parse_slice(node):
        label = node_label(node)
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "Slice")
        shape = shapes.get(node.input[0])
        mem, axis_of = memory_layout(node.input[0], label, "Slice")
        rank = len(shape)
        if len(node.input) > 1:
            starts = const_ints(node.input[1], label, "starts")
            ends = const_ints(node.input[2], label, "ends")
            axes = const_ints(node.input[3], label, "axes") if len(node.input) > 3 and node.input[3] \
                else list(range(len(starts)))
            steps = const_ints(node.input[4], label, "steps") if len(node.input) > 4 and node.input[4] \
                else [1] * len(starts)
        else:   # opset < 10: attributes
            a = attrs(node)
            starts, ends = list(a["starts"]), list(a["ends"])
            axes = list(a.get("axes", range(len(starts))))
            steps = [1] * len(starts)
        if any(v != 1 for v in steps):
            raise ValueError(f"{label}: a Slice with steps {steps} is not supported (1 only)")
        spans = [(0, d) for d in shape]
        for st, en, ax in zip(starts, ends, axes):
            ax %= rank
            dim = shape[ax]
            st = min(max(st + dim if st < 0 else st, 0), dim)
            en = min(max(en + dim if en < 0 else en, 0), dim)
            spans[ax] = (st, en)
        if any(not 0 <= b < e <= d for (b, e), d in zip(spans, shape)):
            raise ValueError(f"{label}: an empty slice {spans} of {shape}")
        cut = [d for d in range(rank) if spans[d] != (0, shape[d])]
        if len(cut) > 1:
            raise ValueError(f"{label}: a Slice along {len(cut)} axes is not supported (one at most)")
        axis = cut[0] if cut else 0
        b, e = spans[axis]
        out_shape = list(shape)
        out_shape[axis] = e - b
        set_shape((raw, y), out_shape)
        slice_record(label, x, xs, xz, y or raw, ys, yz, mem, axis_of[axis], b, e - b, out_shape)

    def parse_transpose(node):
        label = node_label(node)
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "Transpose")
        shape = shapes.get(node.input[0])
        mem, axis_of = memory_layout(node.input[0], label, "Transpose")
        rank = len(shape)
        perm = [int(v) for v in attrs(node).get("perm", list(range(rank))[::-1])]
        if sorted(perm) != list(range(rank)):
            raise ValueError(f"{label}: {perm} is not a permutation of {rank} dimensions")
        out_shape = [shape[p] for p in perm]
        # Output memory axis k is ONNX output axis m_out[k], which reads ONNX
        # input axis perm[...], held at memory axis axis_of[...].
        m_out = [0, 2, 3, 1] if rank == 4 else list(range(rank))
        mem_perm = [axis_of[perm[m_out[k]]] for k in range(rank)]
        dims, p = transpose_canonical(mem, mem_perm)
        if len(dims) > 4:
            raise ValueError(f"{label}: a transpose that still has {len(dims)} dimensions after dropping the "
                             "size-1 ones and merging the ones that stay together is not supported (at most 4)")
        pad = 4 - len(dims)
        dims4 = [1] * pad + dims
        perm4 = list(range(pad)) + [v + pad for v in p]
        geometry = {f"D{k}": dims4[k] for k in range(4)}
        geometry.update({f"P{k}": perm4[k] for k in range(4)})
        set_shape((raw, y), out_shape)
        append_moved(OnnxQuantizedLayer(op_type="Transpose", name=label, input_name=x, input_scale=xs,
                                        input_zp=xz, output_scale=xs, output_zp=xz, geometry=geometry),
                     y or raw, ys, yz, out_shape)

    def reduced_layout(label, what, tensor, axes, keepdims):
        """(outer, reduced, inner, output shape) of a reduction over the ONNX
        axes of tensor, in tinymind's memory order: the reduced axes must be
        one run there (size-1 axes between them are taken along), and a
        result of rank below 4 must keep its axes in ONNX's order, since
        only a 4-D tensor is held as NHWC."""
        shape = shapes.get(tensor)
        mem, axis_of = memory_layout(tensor, label, what)
        rank = len(shape)
        reduced = sorted({a % rank for a in axes})
        lo = min(axis_of[a] for a in reduced)
        hi = max(axis_of[a] for a in reduced)
        inside = {axis_of[a] for a in reduced}
        if any(mem[d] != 1 for d in range(lo, hi + 1) if d not in inside):
            raise ValueError(f"{label}: a {what} over axes {reduced} of {shape}, which are not adjacent in "
                             "tinymind's NHWC order, is not supported")
        keep = [a for a in range(rank) if a not in reduced]
        out_shape = [1 if a in reduced else shape[a] for a in range(rank)] if keepdims else \
            [shape[a] for a in keep]
        if len(out_shape) != 4:
            order = [a for a in keep if shape[a] != 1]
            if order != sorted(order, key=lambda a: axis_of[a]):
                raise ValueError(f"{label}: a {what} whose result {out_shape} would be held in another order "
                                 "than ONNX's is not supported (keepdims=1 keeps a map's NHWC order)")
        return (int(np.prod(mem[:lo])), int(np.prod(mem[lo:hi + 1])), int(np.prod(mem[hi + 1:])), out_shape)

    def reduce_axes(node, label):
        a = attrs(node)
        rank = len(shapes.get(node.input[0]) or [])
        if len(node.input) > 1 and node.input[1]:
            axes = const_ints(node.input[1], label, "axes")
        else:
            axes = list(a.get("axes", []))
        if not axes:
            if a.get("noop_with_empty_axes", 0):
                raise ValueError(f"{label}: a {node.op_type} with no axes and noop_with_empty_axes is not "
                                 "supported")
            axes = list(range(rank))
        return axes, bool(a.get("keepdims", 1))

    def parse_reduce_max(node):
        """ReduceMax keeps its input's grid, as a move does: ONNX Runtime
        leaves it in float and quantizes the result onto a grid of its own,
        so the max runs on the input's grid and a Lookup table requantizes
        it (QuantizeLinear never reorders two values, so this is exact)."""
        label = node_label(node)
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "ReduceMax")
        axes, keepdims = reduce_axes(node, label)
        outer, middle, inner, out_shape = reduced_layout(label, "ReduceMax", node.input[0], axes, keepdims)
        set_shape((raw, y), out_shape)
        append_moved(OnnxQuantizedLayer(op_type="ReduceMax", name=label, input_name=x, input_scale=xs,
                                        input_zp=xz, output_scale=xs, output_zp=xz,
                                        geometry={"Outer": outer, "Reduce": middle, "Inner": inner}),
                     y or raw, ys, yz, out_shape)

    graph_outputs = {o.name for o in graph.output}

    def parse_argmax(node):
        """ArgMax over one axis, as the model's output: the index of the
        first largest int8 value, which is the first largest dequantized
        one (dequantizing never reorders two values)."""
        label = node_label(node)
        a = attrs(node)
        if a.get("select_last_index", 0):
            raise ValueError(f"{label}: ArgMax with select_last_index=1 is not supported (the first index)")
        t = node.output[0]
        while len(consumers.get(t, [])) == 1 and consumers[t][0].op_type == "Identity":
            t = consumers[t][0].output[0]
        if t not in graph_outputs or consumers.get(t):
            raise ValueError(f"{label}: ArgMax must write the model's output; its indices are not an "
                             "activation a later layer could read")
        if in_float(node):
            x, xs, xz = float_moved[node.input[0]] if node.input[0] in float_moved else \
                dq_activation(node.input[0], label)
        else:
            x = node.input[0]
            xs, xz = int8_grid(x, label)
        outer, middle, inner, out_shape = reduced_layout(label, "ArgMax", node.input[0], [a.get("axis", 0)],
                                                         bool(a.get("keepdims", 1)))
        if middle > 128:
            raise ValueError(f"{label}: ArgMax over {middle} values; the int8 output holds indices up to 127")
        shapes[node.output[0]] = out_shape
        layers.append(OnnxQuantizedLayer(op_type="ArgMax", name=label, input_name=x, input_scale=xs,
                                         input_zp=xz, output_name=node.output[0], output_scale=1.0, output_zp=0,
                                         geometry={"Outer": outer, "Axis": middle, "Inner": inner}))

    def to_onnx_order(label, tensor, scale, zp, mem, what):
        """The int8 tensor in ONNX's order: a 4-D map with more than one
        channel goes through a Transpose record from NHWC to NCHW."""
        if len(mem) != 4 or mem[3] == 1:
            return tensor
        dims, p = transpose_canonical(mem, [0, 3, 1, 2])
        pad = 4 - len(dims)
        geometry = {f"D{k}": ([1] * pad + dims)[k] for k in range(4)}
        geometry.update({f"P{k}": (list(range(pad)) + [v + pad for v in p])[k] for k in range(4)})
        out = f"{label}::{what}_nchw"
        layers.append(OnnxQuantizedLayer(op_type="Transpose", name=f"{label}_{what}_nchw", input_name=tensor,
                                         input_scale=scale, input_zp=zp, output_name=out, output_scale=scale,
                                         output_zp=zp, geometry=geometry))
        return out

    def parse_activation_matmul(node):
        """MatMul of two activations (QDQ: DequantizeLinear inputs and a
        QuantizeLinear; QOperator: QLinearMatMul): QBatchMatMul, TFLite's
        integer BATCH_MATMUL, within one step of ONNX Runtime. An operand
        that is a 4-D map with channels is moved to ONNX's NCHW order by a
        Transpose record, and the result moved back to NHWC."""
        label = node_label(node)
        if node.op_type == "QLinearMatMul":
            a_t, as_, az, b_t, bs, bz, ys_t, yz_t = node.input[:8]
            sa, za = scalar_scale(as_, label), int(zero_point(az, label)[0])
            sb, zb = scalar_scale(bs, label), int(zero_point(bz, label)[0])
            ys, yz = scalar_scale(ys_t, label), int(zero_point(yz_t, label)[0])
            ta, tb, y = a_t, b_t, node.output[0]
            sa_t, sb_t = a_t, b_t
        else:
            ta, sa, za = dq_activation(node.input[0], label)
            tb, sb, zb = dq_activation(node.input[1], label)
            q_out = quantized_output(node.output[0], label)
            if q_out is None:
                raise ValueError(f"{label}: MatMul output is not quantized by a single QuantizeLinear")
            ys, yz, y = q_out
            sa_t, sb_t = node.input[0], node.input[1]
        la, lb = shapes.get(sa_t), shapes.get(sb_t)
        if la is None or lb is None or len(la) < 2 or len(lb) < 2:
            raise ValueError(f"{label}: MatMul of shapes {la} and {lb} is not supported (matrices or batches "
                             "of them)")
        mem_a, _ = memory_layout(sa_t, label, "MatMul")
        mem_b, _ = memory_layout(sb_t, label, "MatMul")
        m, k = la[-2], la[-1]
        kb, n = lb[-2], lb[-1]
        if k != kb:
            raise ValueError(f"{label}: inner dimensions {k} and {kb} differ")
        if k > 33025:
            raise ValueError(f"{label}: an inner dimension of {k} could overflow the int32 sum")
        rank = max(len(la), len(lb))
        ba = [1] * (rank - len(la)) + la[:-2]
        bb = [1] * (rank - len(lb)) + lb[:-2]
        ob = [max(p, q) for p, q in zip(ba, bb)]
        flags = {}
        for side, bd in (("Lhs", ba), ("Rhs", bb)):
            if bd == ob:
                flags[f"{side}Broadcast"] = False
            elif int(np.prod(bd)) == 1:
                flags[f"{side}Broadcast"] = True
            else:
                raise ValueError(f"{label}: broadcasting batch dimensions {ba} and {bb} is supported only when "
                                 "each operand has all of them or none")
        out_shape = ob + [m, n]
        ta = to_onnx_order(label, ta, sa, za, mem_a, "a")
        tb = to_onnx_order(label, tb, sb, zb, mem_b, "b")
        q, sh = quantize_multiplier(sa * sb / ys)
        back = len(out_shape) == 4 and out_shape[1] != 1
        out = f"{y}::nchw" if back else y
        shapes[out] = out_shape
        layers.append(OnnxQuantizedLayer(
            op_type="BatchMatMul", name=label, input_name=ta, input_scale=sa, input_zp=za, output_name=out,
            output_scale=ys, output_zp=yz, input_b_name=tb, input_b_scale=sb, input_b_zp=zb,
            multipliers=[q], shifts=[sh],
            geometry={"Batches": int(np.prod(ob)) if ob else 1, "M": m, "K": k, "N": n, "AdjX": False,
                      "AdjY": False, **flags}))
        shapes[y] = out_shape
        if back:
            c, h, w = out_shape[1:]
            dims, p = transpose_canonical([1, c, h, w], [0, 2, 3, 1])
            pad = 4 - len(dims)
            geometry = {f"D{j}": ([1] * pad + dims)[j] for j in range(4)}
            geometry.update({f"P{j}": (list(range(pad)) + [v + pad for v in p])[j] for j in range(4)})
            layers.append(OnnxQuantizedLayer(op_type="Transpose", name=f"{label}_nhwc", input_name=out,
                                             input_scale=ys, input_zp=yz, output_name=y, output_scale=ys,
                                             output_zp=yz, geometry=geometry))

    # ------------------------------------------------------------- walk
    for node in graph.node:
        if id(node) in skip_nodes or (node.output and node.output[0] in folded):
            continue
        op = node.op_type
        if op in ("QuantizeLinear", "DequantizeLinear"):
            same_shape(node.output[0], node.input[0])
            continue
        if op == "Constant":
            continue
        if op in ("Identity",):
            same_shape(node.output[0], node.input[0])
            continue
        if op == "Flatten":
            if attrs(node).get("axis", 1) != 1:
                raise ValueError(f"{node_label(node)}: Flatten with axis != 1 is not supported")
            flatten_to_2d(node.output[0], node.input[0])
            continue
        if op == "Reshape":
            target = np.asarray(inits.get(node.input[1], [])).reshape(-1)
            if target.size != 2:
                raise ValueError(f"{node_label(node)}: only a Reshape to 2D (a flatten) is supported")
            flatten_to_2d(node.output[0], node.input[0])
            rows, columns = shapes[node.output[0]]
            first = shapes[node.input[0]][0] if int(target[0]) == 0 and not attrs(node).get("allowzero", 0) \
                else int(target[0])
            if first not in (rows, -1) or int(target[1]) not in (columns, -1):
                raise ValueError(f"{node_label(node)}: a Reshape of {shapes[node.input[0]]} to {target.tolist()} is "
                                 f"not a flatten ([{rows}, {columns}])")
            continue
        if op == "MatMul" and not is_constant(node.input[1]):
            parse_activation_matmul(node)
            continue
        if op == "QLinearMatMul" and node.input[3] not in inits:
            parse_activation_matmul(node)
            continue
        if op in ("Conv", "Gemm", "MatMul", "ConvTranspose"):
            parse_qdq_weight_node(node)
            continue
        if op in ("QLinearConv", "QGemm", "QLinearMatMul"):
            parse_qop_weight_node(node)
            if op == "QLinearMatMul":
                users = consumers.get(node.output[0], [])
                if len(users) == 1 and users[0].op_type == "QLinearAdd":
                    skip_nodes.add(id(users[0]))
            continue
        if op in ("Relu", "Sigmoid", "Tanh", "Softmax", "HardSigmoid", "HardSwish", "Gelu", "LeakyRelu",
                  "Elu"):
            parse_qdq_activation(node)
            continue
        if op == "QLinearLeakyRelu":
            parse_qop_leaky_relu(node)
            continue
        if op in ("Max", "Min"):
            parse_float_minmax(node)
            continue
        if op == "Sub":
            parse_float_sub(node)
            continue
        if op == "PRelu":
            parse_float_prelu(node)
            continue
        if op == "Pad":
            parse_pad(node)
            continue
        if op == "Resize":
            parse_resize(node)
            continue
        if op == "Split":
            parse_split(node)
            continue
        if op == "Slice":
            parse_slice(node)
            continue
        if op == "Transpose":
            parse_transpose(node)
            continue
        if op == "ReduceMax":
            parse_reduce_max(node)
            continue
        if op == "ArgMax":
            parse_argmax(node)
            continue
        if op == "Mul":
            parse_qdq_mul(node)
            continue
        if op == "QLinearMul":
            parse_qop_mul(node)
            continue
        if op == "Concat":
            parse_qdq_concat(node)
            continue
        if op == "QLinearConcat":
            parse_qop_concat(node)
            continue
        if op == "MaxPool":
            parse_maxpool(node)
            continue
        if op in ("AveragePool", "GlobalAveragePool", "QLinearAveragePool", "QLinearGlobalAveragePool", "ReduceMean"):
            parse_avgpool(node)
            continue
        if op == "Add":
            parse_qdq_mul(node, "Add")
            continue
        if op == "QLinearAdd":
            parse_qop_mul(node, "Add")
            continue
        if op == "QLinearSoftmax":
            parse_qop_softmax(node)
            continue
        if op == "QLinearSigmoid":
            label = node_label(node)
            xs, xz = qop_activation_params(node, 1, 2, label)
            ys, yz = qop_activation_params(node, 3, 4, label)
            same_shape(node.output[0], node.input[0])
            layers.append(OnnxQuantizedLayer(op_type="Sigmoid", name=label, input_name=node.input[0],
                                             input_scale=xs, input_zp=xz, output_name=node.output[0],
                                             output_scale=ys, output_zp=yz))
            continue
        raise ValueError(f"unsupported ONNX op {op} (node {node.name or node.output[0]}); "
                         "tinymind_import_onnx maps Conv (depthwise too), Gemm, MatMul(+Add), Add, "
                         "Mul, Sub, Max, Min, Concat, MaxPool, AveragePool, GlobalAveragePool, ReduceMean over H and W, Relu, Sigmoid, "
                         "Tanh, Softmax, HardSigmoid, HardSwish, LeakyRelu, PRelu, Elu, Gelu (opset 20), Pad, "
                         "Resize, Split, Slice, Transpose, ReduceMax, ArgMax, MatMul of two activations, "
                         "Flatten, Reshape-to-2D and their QOperator forms")
    for o in graph.output:
        if len(shapes.get(o.name) or []) != 4 and channels_last(o.name) is not None:
            raise ValueError(f"model output {o.name} is a flattened [C, H, W] map, which tinymind holds in H, W, C "
                             "order, unlike ONNX; end the model before the Flatten, at the map, whose output is NHWC")
    unique_names(layers)
    check_layer_graph(graph, inits, layers)
    set_model_input_size(layers, next(int(np.prod(shapes[vi.name])) for vi in graph.input if vi.name not in inits))
    return layers


def hard_activation_lut(kind: str, alpha: float, beta: float, in_scale: float, in_zp: int,
                        out_scale: float, out_zp: int) -> list:
    """The 256-entry int8 table of ONNX's HardSigmoid (max(0, min(1, alpha
    * x + beta))) or HardSwish (x times that) as ONNX Runtime evaluates it
    between a DequantizeLinear and a QuantizeLinear: float32 throughout,
    rounded half to even onto the output grid. Entry k is the output for the
    int8 input k - 128."""
    import numpy as np
    f = np.float32
    lut = []
    for idx in range(256):
        x = f(f(idx - 128 - in_zp) * f(in_scale))
        g = f(max(f(0.0), min(f(1.0), f(f(f(alpha) * x) + f(beta)))))
        y = g if kind == "HardSigmoid" else f(x * g)
        q = int(np.rint(f(y / f(out_scale)))) + int(out_zp)
        lut.append(max(-128, min(127, q)))
    return lut


def transpose_canonical(shape: list, perm: list) -> tuple[list, list]:
    """The same transpose with the size-1 dimensions dropped and the
    dimensions that stay adjacent and in order merged: (dims, perm) of the
    smallest equivalent rank. The copy is the same element for element.
    Shared by the ONNX and TFLite importers."""
    import numpy as np
    if sorted(perm) != list(range(len(shape))):
        raise ValueError(f"Transpose: {perm} is not a permutation of {len(shape)} dimensions")
    keep = [d for d in range(len(shape)) if shape[d] != 1]
    renum = {d: i for i, d in enumerate(keep)}
    dims = [shape[d] for d in keep]
    p = [renum[d] for d in perm if d in renum]
    # Merge output positions k, k + 1 that read input dimensions j, j + 1.
    groups = []
    for d in p:
        if groups and groups[-1][-1] + 1 == d:
            groups[-1].append(d)
        else:
            groups.append([d])
    order = sorted(range(len(groups)), key=lambda g: groups[g][0])
    new_dims = [int(np.prod([dims[d] for d in groups[g]])) for g in order]
    rank_of = {g: i for i, g in enumerate(order)}
    return new_dims, [rank_of[g] for g in range(len(groups))]


def bilinear_reads_past_input(in_size: int, out_size: int, align_corners: bool, half_pixel: bool) -> bool:
    """Whether TFLite's integer bilinear kernel (QResizeBilinear2D) reads
    past the end of the input when resizing in_size to out_size: it does
    not clamp the lower tap, so such sizes are refused."""
    import numpy as np
    if align_corners and out_size > 1:
        sc = ((1 << 10) * (in_size - 1) + (out_size - 1) // 2) // (out_size - 1)
    else:
        sc = ((1 << 10) * in_size + out_size // 2) // out_size
    last = (out_size - 1) * sc + ((sc // 2 - (1 << 9)) if half_pixel else 0)
    return int(np.trunc(last / (1 << 10))) > in_size - 1


def ort_nearest_indices(in_size: int, out_size: int, scale: float, transform: str, nearest_mode: str) -> list:
    """The input index ONNX Runtime's nearest Resize reads for each output
    coordinate, evaluated in float32 as it evaluates it: the coordinate
    transformation, then the rounding nearest_mode names, then a clamp to
    the input. scale is ONNX Runtime's float32 output/input ratio."""
    import numpy as np
    f = np.float32
    s, lo, lr = f(scale), f(in_size), f(out_size)
    out = []
    for xi in range(out_size):
        x = f(xi)
        if transform == "half_pixel":
            v = f(f(f(x + f(0.5)) / s) - f(0.5))
        elif transform == "pytorch_half_pixel":
            v = f(f(f(x + f(0.5)) / s) - f(0.5)) if out_size > 1 else f(0.0)
        elif transform == "tf_half_pixel_for_nn":
            v = f(f(x + f(0.5)) / s)
        elif transform == "align_corners":
            v = f(0.0) if out_size == 1 else f(f(x * f(lo - f(1))) / f(lr - f(1)))
        elif transform == "asymmetric":
            v = f(x / s)
        else:
            raise ValueError(f"coordinate_transformation_mode={transform} is not supported for a nearest Resize")
        fl = math.floor(float(v))
        if nearest_mode == "round_prefer_floor":
            index = fl if float(v) == fl + 0.5 else lround(float(v))
        elif nearest_mode == "round_prefer_ceil":
            index = lround(float(v))
        elif nearest_mode == "floor":
            index = fl
        elif nearest_mode == "ceil":
            index = math.ceil(float(v))
        else:
            raise ValueError(f"nearest_mode={nearest_mode} is not supported")
        out.append(min(max(index, 0), in_size - 1))
    return out


# Ops whose integer results the shape arithmetic torch exports (a Pad's
# pads, a Resize's sizes) is made of.
FOLDABLE_OPS = ("Shape", "ConstantOfShape", "Concat", "Slice", "Reshape", "Transpose", "Cast", "Gather",
                "Unsqueeze", "Squeeze", "Add", "Sub", "Mul", "Div", "Floor", "Ceil", "Neg", "Range", "Expand",
                "Identity", "Min", "Max", "Equal", "Where", "ReduceProd", "Size")


def fold_shape_arithmetic(model, inits: dict) -> set:
    """Evaluate the integer shape arithmetic in a graph, as
    onnxruntime.quantization's quant_pre_process would before quantizing:
    each node in FOLDABLE_OPS whose inputs are all constants and whose
    outputs are int32 or int64, and each Shape of a tensor whose shape
    shape inference knows. A shape that depends on folded values (the
    output of a Pad whose pads were computed) is known only once they are,
    so folding and shape inference alternate until nothing more folds.
    Their outputs go into inits; returns the folded nodes' first output
    names, by which the parser skips them (a node's Python wrapper, and so
    its id(), does not outlive the loop that made it)."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    folded: set = set()
    folded_values: list = []
    nodes = list(model.graph.node)
    while True:
        work = onnx.ModelProto()
        work.CopyFrom(model)
        del work.graph.node[:]
        work.graph.node.extend(n for n in nodes if n.output[0] not in folded)
        work.graph.initializer.extend(numpy_helper.from_array(np.asarray(inits[t]), t) for t in folded_values)
        static: dict[str, list] = {}
        try:
            inferred = onnx.shape_inference.infer_shapes(work)
            infos = list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)
        except Exception:  # noqa: BLE001 - a graph shape inference cannot read keeps its shape arithmetic
            infos = list(model.graph.input)
        for vi in infos:
            tt = vi.type.tensor_type
            if tt.HasField("shape"):
                static[vi.name] = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else None
                                   for d in tt.shape.dim]
        for vi in model.graph.input:   # a dynamic batch is 1, as the parser takes it
            if static.get(vi.name) and static[vi.name][0] is None:
                static[vi.name][0] = 1
        progress = False
        for node in nodes:
            if node.op_type not in FOLDABLE_OPS or node.output[0] in folded:
                continue
            ins = [t for t in node.input if t]
            if node.op_type == "Shape":
                if not ins or any(d is None for d in static.get(ins[0], [None])):
                    continue
                a = {x.name: onnx.helper.get_attribute_value(x) for x in node.attribute}
                shape = np.array(static[ins[0]], dtype=np.int64)
                outs = [shape[a.get("start", 0):a.get("end", len(shape))]]
            else:
                if not all(t in inits for t in ins):
                    continue
                try:
                    outs = ReferenceEvaluator(node).run(None, {t: inits[t] for t in ins})
                except Exception:  # noqa: BLE001 - a node the reference cannot run is left to the parser
                    continue
                if not all(np.asarray(o).dtype in (np.int32, np.int64) for o in outs):
                    continue
            for name, v in zip(node.output, outs):
                inits[name] = np.asarray(v)
                folded_values.append(name)
            folded.add(node.output[0])
            progress = True
        if not progress:
            return folded

def float_lut(fn, in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """The 256-entry int8 table of fn as ONNX Runtime evaluates it between a
    DequantizeLinear and a QuantizeLinear: each int8 input dequantized in
    float32, fn in float32, divided by the output scale and rounded half to
    even onto the output grid. Entry k is the output for the input k - 128."""
    import numpy as np
    f = np.float32
    x = (np.arange(-128, 128, dtype=np.float32) - f(in_zp)) * f(in_scale)
    y = np.asarray(fn(x), dtype=np.float32)
    return [int(v) for v in np.clip(np.rint(y / f(out_scale)) + int(out_zp), -128, 127)]


def requantize_lut(in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """DequantizeLinear then QuantizeLinear onto another grid, as a table."""
    return float_lut(lambda x: x, in_scale, in_zp, out_scale, out_zp)


def leaky_relu_lut(alpha: float, in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """LeakyRelu's table: ONNX Runtime fuses DequantizeLinear -> LeakyRelu ->
    QuantizeLinear into QLinearLeakyRelu, whose table is this float32
    evaluation (checked against ONNX Runtime for every input in the tests)."""
    import numpy as np
    a = np.float32(alpha)
    return float_lut(lambda x: np.where(x >= 0, x, x * a), in_scale, in_zp, out_scale, out_zp)


def elu_lut(alpha: float, in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """Elu's table: ONNX Runtime leaves Elu in float between a
    DequantizeLinear and a QuantizeLinear, and this is its float32 evaluation
    of the three (checked against ONNX Runtime for every input in the
    tests)."""
    import numpy as np
    a = np.float32(alpha)
    return float_lut(lambda x: np.where(x >= 0, x, a * (np.exp(np.minimum(x, 0)) - np.float32(1))),
                     in_scale, in_zp, out_scale, out_zp)


def elu_lut_tflite(in_scale: float, in_zp: int, out_scale: float, out_zp: int, alpha: float = 1.0) -> list:
    """Mirror qactivations.hpp::buildQEluLUT, which holds what TFLite Micro
    computes for DEQUANTIZE -> ELU -> QUANTIZE: ELU of every dequantized int8
    input in float32, expm1 taken in double and rounded to float32, divided by
    out_scale and rounded half away from zero onto the output grid. Entry k is
    the output for the int8 input k - 128."""
    import numpy as np
    f = np.float32
    s_in, s_out, a = f(in_scale), f(out_scale), f(alpha)
    lut = []
    for idx in range(256):
        x = f(s_in * f(idx - 128 - in_zp))
        y = f(a * f(math.expm1(float(x)))) if x < 0 else x
        r = float(f(y / s_out))
        q = float(lround(r)) + int(out_zp)
        lut.append(int(max(-128.0, min(127.0, q))))
    return lut


def gelu_lut(in_scale: float, in_zp: int, out_scale: float, out_zp: int, approximate: bool) -> list:
    """Mirror qactivations.hpp::buildQGeluLUT, which builds the table
    TensorFlow Lite's int8 GELU kernel builds: GELU (erf, or the tanh
    approximation) of every dequantized int8 input in float32, erf / tanh
    taken in double and rounded to float32, times 1 / out_scale and rounded
    half away from zero onto the output grid. Entry k is the output for the
    int8 input k - 128."""
    import numpy as np
    f = np.float32
    s_in, inv = f(in_scale), f(f(1.0) / f(out_scale))
    k, c, h = f(math.sqrt(2.0 / math.pi)), f(0.044715), f(math.sqrt(0.5))
    lut = []
    for idx in range(256):
        x = f(s_in * f(idx - 128 - in_zp))
        if approximate:
            inner = f(k * f(x + f(f(f(c * x) * x) * x)))
            g = f(math.tanh(float(inner)))
        else:
            g = f(math.erf(float(f(x * h))))
        y = f(f(f(0.5) * x) * f(f(1.0) + g))
        r = float(f(y * inv))
        q = float(lround(r)) + int(out_zp)
        lut.append(int(max(-128.0, min(127.0, q))))
    return lut


def check_layer_graph(graph, inits, layers: list[OnnxQuantizedLayer]) -> None:
    """Fill each layer's `sources`, and raise ValueError unless every layer
    reads the model's input or an earlier layer's output, in the (scale,
    zero_point) that layer wrote it in. Q / DQ / Flatten / Reshape / Identity
    move a tensor without changing its values, so a layer reading their output
    reads the tensor they were given; a QuantizeLinear that gives the tensor
    another grid on the way is a requantization, which no record carries."""
    import numpy as np

    moved = {node.output[0]: node.input[0] for node in graph.node
             if node.op_type in ("QuantizeLinear", "DequantizeLinear", "Identity", "Flatten", "Reshape")}

    def origin(tensor):
        while tensor in moved:
            tensor = moved[tensor]
        return tensor

    model_inputs = {origin(vi.name) for vi in graph.input if vi.name not in inits}
    written: dict[str, int] = {}
    for i, layer in enumerate(layers):
        reads = [(layer.input_name, layer.input_scale, layer.input_zp)]
        if layer.op_type in ("Add", "Mul", "Sub", "Maximum", "Minimum", "BatchMatMul") and layer.weight is None:
            reads.append((layer.input_b_name, layer.input_b_scale, layer.input_b_zp))
        if layer.op_type == "Concat":
            reads = list(layer.inputs)
        layer.sources = []
        for tensor, scale, zp in reads:
            src = origin(tensor)
            if src in written:
                prev = layers[written[src]]
                if np.float32(prev.output_scale) != np.float32(scale) or prev.output_zp != zp:
                    raise ValueError(f"{layer.name}: reads {prev.name}'s output in another grid (scale "
                                     f"{scale}, zero point {zp}; written as {prev.output_scale}, "
                                     f"{prev.output_zp}); a requantization between layers is not supported")
                layer.sources.append(written[src])
            elif src in model_inputs:
                layer.sources.append(-1)
            else:
                raise ValueError(f"{layer.name}: reads {tensor}, which no supported layer writes")
        written[origin(layer.output_name)] = i
    output = graph.output[0].name
    if layers and written.get(origin(output)) != len(layers) - 1:
        raise ValueError(f"the model's output {output} is not written by its last layer")


# ----------------------------------------------------------------------------
# Emitter.
# ----------------------------------------------------------------------------


def library_include(header: str, include_dir: str = "") -> str:
    """The #include line for a library header: "header", or
    <include_dir/header>."""
    return f"#include <{include_dir}/{header}>" if include_dir else f'#include "{header}"'


def _fmt_int_array(name: str, values, cpp_type: str, per_line: int = 12) -> str:
    vs = list(values)
    lines: list[str] = []
    for i in range(0, len(vs), per_line):
        chunk = ", ".join(f"{v:>5d}" for v in vs[i:i + per_line])
        lines.append("        " + chunk + ("," if i + per_line < len(vs) else ""))
    body = "\n".join(lines)
    return f"    constexpr {cpp_type} {name}[{len(vs)}] = {{\n{body}\n    }};\n"


def _fmt_float_array(name: str, values) -> str:
    body = ", ".join(f"{float(v)!r}f" for v in values)
    return f"    constexpr float {name}[{len(values)}] = {{ {body} }};\n"


def _sanitize(name: str) -> str:
    return sanitize(name)


def emit_weights_header(path: str,
                        namespace: str,
                        layers: list[OnnxQuantizedLayer],
                        meta: Optional[dict[str, int]] = None,
                        generator: str = "tinymind_import_onnx") -> None:
    """Write a tinymind-format weights.hpp from parsed ONNX layers.

    Per layer `k<name>_...`:
      InputScale / InputZeroPoint / OutputScale / OutputZeroPoint
      Conv geometry (InputHeight ... OutputWidth) or NumInputs / NumOutputs
      PerChannel, WeightScale(s), Multiplier(s) / Shift(s) for the
      Requantizer, int8 Weights (OHWI or [out][in]), int32 Biases + HasBias.
    An Add also gets InputBScale / InputBZeroPoint (its second input); a
    MaxPool its geometry. Each layer's comment names the layers it reads.
    The per-tensor k<tensor>_Scale / k<tensor>_ZeroPoint block is kept for
    callers of the earlier header layout.
    """
    parts: list[str] = []
    parts.append(copyright_block(generator))
    parts.append("\n#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\n")
    parts.append(f"namespace {namespace} {{\n")
    if meta is not None:
        for k, v in meta.items():
            parts.append(f"    constexpr std::size_t {k} = {v};\n")
        parts.append("\n")

    parts.append("    // Activation calibration per tensor.\n")
    seen: set[str] = set()
    for layer in layers:
        tensors = [(layer.input_name, layer.input_scale, layer.input_zp),
                   (layer.output_name or layer.name, layer.output_scale, layer.output_zp)]
        if layer.input_b_name:
            tensors.insert(1, (layer.input_b_name, layer.input_b_scale, layer.input_b_zp))
        for tensor, scale, zp in tensors:
            nm = sanitize(tensor)
            if nm in seen:
                continue
            seen.add(nm)
            parts.append(f"    constexpr float   k{nm}_Scale     = {scale!r}f;\n")
            parts.append(f"    constexpr int32_t k{nm}_ZeroPoint = {zp};\n")

    for layer in layers:
        nm = sanitize(layer.name)
        reads = ", ".join("the model's input" if j < 0 else sanitize(layers[j].name) for j in layer.sources)
        parts.append(f"\n    // {layer.op_type} {nm}" + (f" (reads {reads})" if reads else "") + "\n")
        parts.append(f"    constexpr float   k{nm}_InputScale      = {layer.input_scale!r}f;\n")
        parts.append(f"    constexpr int32_t k{nm}_InputZeroPoint  = {layer.input_zp};\n")
        if layer.input_b_name:
            parts.append(f"    constexpr float   k{nm}_InputBScale     = {layer.input_b_scale!r}f;\n")
            parts.append(f"    constexpr int32_t k{nm}_InputBZeroPoint = {layer.input_b_zp};\n")
        parts.append(f"    constexpr float   k{nm}_OutputScale     = {layer.output_scale!r}f;\n")
        parts.append(f"    constexpr int32_t k{nm}_OutputZeroPoint = {layer.output_zp};\n")
        for key, value in layer.geometry.items():
            if isinstance(value, (list, tuple)):
                # Per-input values (a concatenation's channels and grids).
                if all(hasattr(v, "__index__") for v in value):  # ints, numpy ints included
                    ctype = "std::size_t" if all(v >= 0 for v in value) else "int32_t"
                    parts.append(_fmt_int_array(f"k{nm}_{key}", [int(v) for v in value], ctype))
                else:
                    parts.append(_fmt_float_array(f"k{nm}_{key}", [float(v) for v in value]))
                continue
            if isinstance(value, bool):
                parts.append(f"    constexpr bool k{nm}_{key} = {'true' if value else 'false'};\n")
            elif isinstance(value, float):
                parts.append(f"    constexpr float k{nm}_{key} = {value!r}f;\n")
            elif value < 0:
                parts.append(f"    constexpr int32_t k{nm}_{key} = {value};\n")
            else:
                parts.append(f"    constexpr std::size_t k{nm}_{key} = {value};\n")
        if (layer.act_min, layer.act_max) != (-128, 127):
            parts.append(f"    constexpr int32_t k{nm}_ActivationMin = {layer.act_min};\n")
            parts.append(f"    constexpr int32_t k{nm}_ActivationMax = {layer.act_max};\n")
        if layer.weight is None:
            continue
        if layer.op_type == "LSTMSequence":
            # Input weights [4][H][I], recurrent weights [4][H][H] and
            # biases [4][H], gate-major in the order i, f, g, o.
            n_in = layer.geometry["NumInputs"] * layer.geometry["NumHidden"] * 4
            w = layer.weight.reshape(-1).tolist()
            parts.append(_fmt_int_array(f"k{nm}_Weights", w[:n_in], "int8_t"))
            parts.append(_fmt_int_array(f"k{nm}_RecurrentWeights", w[n_in:], "int8_t"))
            parts.append(_fmt_int_array(f"k{nm}_Biases", layer.bias.tolist(), "int32_t"))
            continue
        if layer.op_type == "SVDF":
            # Feature weights [filters][inputs], time weights [filters][memory]
            # (the state's type, oldest first) and biases [units].
            st = "int16_t" if layer.geometry["StateBits"] == 16 else "int8_t"
            parts.append(_fmt_int_array(f"k{nm}_Weights", layer.weight.reshape(-1).tolist(), "int8_t"))
            parts.append(_fmt_int_array(f"k{nm}_TimeWeights", layer.time_weight.reshape(-1).tolist(), st))
            parts.append(_fmt_int_array(f"k{nm}_Biases", layer.bias.tolist(), "int32_t"))
            continue
        if layer.op_type in ("Add", "Sub", "Maximum", "Minimum", "BatchMatMul"):
            # A constant operand: int8 values on its own grid.
            parts.append(_fmt_int_array(f"k{nm}_Constant", layer.weight.reshape(-1).tolist(), "int8_t"))
            continue
        if layer.op_type == "PRelu":
            # The slopes, on the InputB grid; the positive and the negative
            # branch's multipliers and shifts.
            parts.append(_fmt_int_array(f"k{nm}_Multipliers", layer.multipliers, "int32_t", per_line=6))
            parts.append(_fmt_int_array(f"k{nm}_Shifts", layer.shifts, "int32_t"))
            parts.append(_fmt_int_array(f"k{nm}_Alpha", layer.weight.reshape(-1).tolist(), "int8_t"))
            continue
        parts.append(f"    constexpr bool k{nm}_PerChannel = {'true' if layer.per_channel else 'false'};\n")
        if layer.per_channel:
            parts.append(_fmt_float_array(f"k{nm}_WeightScales", layer.weight_scales))
            parts.append(_fmt_int_array(f"k{nm}_Multipliers", layer.multipliers, "int32_t", per_line=6))
            parts.append(_fmt_int_array(f"k{nm}_Shifts", layer.shifts, "int32_t"))
        else:
            parts.append(f"    constexpr float   k{nm}_WeightScale = {layer.weight_scale!r}f;\n")
            parts.append(f"    constexpr int32_t k{nm}_Multiplier  = {layer.multipliers[0]};\n")
            parts.append(f"    constexpr int32_t k{nm}_Shift       = {layer.shifts[0]};\n")
        parts.append(_fmt_int_array(f"k{nm}_Weights", layer.weight.reshape(-1).tolist(), "int8_t"))
        parts.append(f"    constexpr bool k{nm}_HasBias = {'true' if layer.bias is not None else 'false'};\n")
        if layer.bias is not None:
            bias_type = "int64_t" if str(getattr(layer.bias, "dtype", "")) == "int64" else "int32_t"
            parts.append(_fmt_int_array(f"k{nm}_Biases", layer.bias.tolist(), bias_type))
    parts.append(f"}} // namespace {namespace}\n")
    with open(path, "w") as f:
        f.write("".join(parts))


def import_onnx_model(model_path: str,
                      output_path: str,
                      namespace: str,
                      meta: Optional[dict[str, int]] = None) -> list[OnnxQuantizedLayer]:
    """Top-level: parse the ONNX model, write the tinymind weights.hpp.
    Refuses a layer whose int32 accumulator some input overflows."""
    # Imported here because the code generator imports this module.
    import tinymind_model_codegen as cg

    layers = parse_onnx_model(model_path)
    if not layers:
        raise ValueError(f"{model_path}: no quantized layers found")
    cg.check_weighted_sums(layers)
    emit_weights_header(output_path, namespace, layers, meta)
    return layers
